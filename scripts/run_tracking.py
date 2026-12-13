"""Build a deterministic run summary and publish it to local Trackio."""

import argparse
import fcntl
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

from audit_experiments import claimed_auc, configuration_json, read_journal
from audit_score import score_oof
from audit_trace import ResourceProfile, as_dict, read_events
from ml_metrics import sha256

PROJECT = "nano-swe"
TRACKIO_DIR = Path(__file__).resolve().parents[1] / "runs" / ".trackio"
EXPERIMENT_PROMPT = """

## Журнал ML-экспериментов

Исполнители, ведите /workspace/experiments.jsonl, дописывая по одной JSON-строке
после каждой попытки обучения или оценки. Сохраняйте предыдущие строки.
Пример записи эксперимента:
{"type":"experiment","experiment_id":"E0","iteration":1,"role":"baseline","status":"completed","ml_model":"LightGBM","feature_set":"raw-v1","params":{"seed":42},"hypothesis":"baseline","oof_auc":0.94,"model_fits":5}

Используйте уникальный experiment_id в пределах запуска, role baseline или trial
и status completed, failed или not_run. Каждый реально начатый fit, включая
неудачный, считается отдельно. Для ансамбля из готовых предсказаний без обучения
указывайте 0. При отсутствии измерения оставляйте null. У одинаковой конфигурации
используйте те же ml_model, feature_set и params, включая параметры валидации.

Если сохранили OOF как CSV с ID и предсказанием в колонке таргета, укажите в записи
`oof_path` с путём относительно /workspace. Для baseline и итогового решения хост
сможет пересчитать AUC по этим ID.

В конце каждой итерации укажите выбранный по OOF эксперимент.
В поле iteration ставьте номер текущей итерации из контекста запуска.
Пример для первой итерации:
{"type":"iteration_result","iteration":1,"selected_experiment_id":"E0"}
В selected_experiment_id можно сослаться на корректный завершённый эксперимент
текущей или любой предыдущей итерации. Запишите итоговый ансамбль отдельным
экспериментом, если он ещё отсутствует в журнале.
"""

EXPERIMENT_COLUMNS = (
    "experiment_id",
    "iteration",
    "role",
    "status",
    "ml_model",
    "feature_set",
    "params",
    "hypothesis",
    "oof_auc",
    "model_fits",
    "config_key",
)


def json_object(path):
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: expected a JSON object")
    return data


def knowledge_digest(directory):
    if directory is None:
        return None
    try:
        files = [
            (path.relative_to(directory).as_posix(), sha256(path))
            for path in sorted(directory.rglob("*"))
            if path.name != ".DS_Store" and not path.is_symlink() and path.is_file()
        ]
        return hashlib.sha256(json.dumps(files, ensure_ascii=False).encode()).hexdigest()
    except OSError:
        return None


def trace_summary(path):
    profile = ResourceProfile()
    config, models = {}, set()
    invalid = 0
    if path.is_file():
        with path.open("rb") as stream:
            for line, row in read_events(stream):
                if row is None:
                    invalid += 1
                    continue
                if row.get("event") == "run_config":
                    config = as_dict(row.get("config")).copy()
                if row.get("event") == "model_request":
                    model = as_dict(row.get("request")).get("model")
                    if isinstance(model, str):
                        models.add(model)
                profile.add(line, row)
    if len(models) == 1:
        config.setdefault("model", next(iter(models)))
    resources = profile.result(path.name, invalid)
    for key in ("first_event", "last_event"):
        resources.pop(key)
    if not path.is_file():
        resources = dict.fromkeys(resources)
    resources["invalid_trace_lines"] = invalid if path.is_file() else None
    return config, resources


def oof_metric(directory, journal, experiment, task):
    if experiment is None:
        return None, {"origin": "unknown"}
    line, entry = experiment
    claimed = claimed_auc(entry)
    source = {"origin": "claimed", **journal.evidence(line), "experiment_id": entry["experiment_id"]}
    if isinstance(path := entry.get("oof_path"), str) and path:
        score = score_oof(directory, Path("workspace") / path, task=task)
        if score["status"] == "pass":
            return score["value"], {
                "origin": "computed",
                "experiment": source,
                "claimed_value": claimed,
                "predictions": score["predictions"],
                "targets": score["targets"],
            }
        source["recalculation"] = {key: score[key] for key in ("status", "reason")}
    if claimed is None:
        source["origin"] = "unknown"
    return claimed, source


def build_summary(directory):
    metadata = json_object(directory / "run.json")
    evaluation = json_object(directory / "evaluation.json")
    config, resources = trace_summary(directory / "trace.jsonl")
    journal = read_journal(directory)
    source = Path(metadata.get("input_dir") or "")
    task = metadata.get("task")
    if not task and source.name == "input" and source.parent.name.startswith("holdout-"):
        task = source.parent.parent.name
    elif not task and source.name == "workspace" and source.parent.name.startswith("task-"):
        task = source.parent.name

    experiments, by_id, selections = [], defaultdict(list), defaultdict(list)
    for line, row in journal.experiments:
        item = {key: row.get(key) for key in EXPERIMENT_COLUMNS}
        canonical = configuration_json(row)
        item.update(
            config_key=hashlib.sha256(canonical.encode()).hexdigest()[:16] if canonical else None,
            evidence=journal.evidence(line),
        )
        experiments.append(item)
        by_id[row["experiment_id"]].append((line, row))
    for _, row in journal.selections:
        selections[row["iteration"]].append(row["selected_experiment_id"])

    def selected(iteration):
        ids = selections.get(iteration, [])
        entries = by_id.get(ids[0], []) if len(ids) == 1 else []
        if len(entries) == 1:
            line, row = entries[0]
            if row.get("status") == "completed" and type(row.get("iteration")) is int and row["iteration"] <= iteration:
                return line, row
        return None

    baselines = [
        entry
        for entry in journal.experiments
        if entry[1].get("role") == "baseline"
        and entry[1].get("status") == "completed"
        and len(by_id[entry[1]["experiment_id"]]) == 1
    ]
    baseline = baselines[0] if len(baselines) == 1 else None
    count = config.get("iterations")
    iteration_numbers = range(1, count + 1) if type(count) is int and count > 0 else sorted(selections)
    final = selected(max(iteration_numbers, default=0))
    results, sources = {}, {}
    for name, experiment in (("baseline_oof_auc", baseline), ("final_oof_auc", final)):
        results[name], sources[name] = oof_metric(directory, journal, experiment, task)
    for name, record, pointer in (
        ("baseline_holdout_auc", as_dict(evaluation.get("baseline")), "/baseline/holdout_auc"),
        ("final_holdout_auc", evaluation, "/holdout_auc"),
    ):
        results[name] = record.get("holdout_auc") if record.get("status") == "scored" else None
        sources[name] = (
            {"origin": "unknown"}
            if results[name] is None
            else {
                "origin": "host_holdout",
                "source": "evaluation.json",
                "json_pointer": pointer,
                "submission_sha256": record.get("submission_sha256"),
            }
        )
    for split in ("oof", "holdout"):
        names = [f"final_{split}_auc", f"baseline_{split}_auc"]
        first, second = (results[name] for name in names)
        delta = first - second if first is not None and second is not None else None
        results[f"{split}_auc_delta"] = delta
        sources[f"{split}_auc_delta"] = {"origin": "computed" if delta is not None else "unknown", "inputs": names}
        if split == "oof" and delta is not None:
            sources[f"{split}_auc_delta"]["protocol_comparability"] = "not_checked"
    results.update(baseline_auc=results["baseline_oof_auc"], holdout_auc=results["final_holdout_auc"])
    sources.update(baseline_auc=sources["baseline_oof_auc"], holdout_auc=sources["final_holdout_auc"])
    for iteration in iteration_numbers:
        entry = selected(iteration)
        key = f"iteration_{iteration}_auc"
        results[key] = claimed_auc(entry[1]) if entry else None
        sources[key] = (
            {"origin": "unknown"}
            if results[key] is None
            else {
                "origin": "claimed",
                **journal.evidence(entry[0]),
            }
        )
    for iteration, entry in as_dict(evaluation.get("iterations")).items():
        key = f"iteration_{iteration}_holdout_auc"
        results[key] = entry.get("holdout_auc") if entry.get("status") == "scored" else None
        sources[key] = (
            {"origin": "unknown"}
            if results[key] is None
            else {
                "origin": "host_holdout",
                "source": "evaluation.json",
                "json_pointer": f"/iterations/{iteration}/holdout_auc",
            }
        )

    fits = [row["model_fits"] for row in experiments if row["status"] != "not_run"]
    resources["model_fits"] = sum(fits) if fits and all(type(value) is int and value >= 0 for value in fits) else None
    resources["iterations"] = count
    seconds = resources["observed_wall_seconds"]
    resources["duration_minutes"] = metadata.get("duration_minutes", seconds / 60 if seconds is not None else None)
    exit_code = metadata.get("launcher_exit_code")
    status = metadata.get("status") if exit_code is None else ("succeeded" if exit_code == 0 else "failed")
    knowledge_status = "unknown"
    if "knowledge_dir" in metadata:
        knowledge_status = "mounted" if metadata["knowledge_dir"] is not None else "absent"
    return {
        "run_id": metadata.get("run_id", directory.name),
        "task": task,
        "status": status,
        **{
            key: metadata.get(key)
            for key in ("run_name", "agent_version", "git_commit", "git_tag", "git_dirty", "description")
        },
        "holdout_version": evaluation.get("holdout_version"),
        "evaluation_status": evaluation.get("status"),
        "config": {
            **dict.fromkeys(("model", "architecture", "iterations", "planner_steps", "executor_steps")),
            **config,
            **{
                key: metadata.get(key)
                for key in (
                    "knowledge_version",
                    "knowledge_sha256",
                    "knowledge_inventory_size",
                    "prompt_sha256",
                    "agents_config_sha256",
                )
            },
            "knowledge_base_status": knowledge_status,
        },
        "results": results,
        "metric_sources": sources,
        "resources": resources,
        "quality": {
            "failed_experiments": sum(row["status"] == "failed" for row in experiments) if journal.source else None
        },
        "journal": {
            "source": journal.source,
            "invalid_lines": journal.invalid_lines,
            "ignored_records": journal.ignored_records,
        },
        "experiments": experiments,
    }


def publish_directory(directory, *, write=False):
    path = directory / "summary.json"
    summary = ({} if write else json_object(path)) or build_summary(directory)
    payload = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if write:
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(path)
    publish(summary, hashlib.sha256(payload.encode()).hexdigest())


def publish(summary, summary_hash):
    os.environ.setdefault("TRACKIO_DIR", str(TRACKIO_DIR))
    os.environ["TRACKIO_STORAGE_MODE"] = "sqlite"
    os.environ["TRACKIO_RECORD_PROVENANCE"] = "0"
    for name in ("TRACKIO_SPACE_ID", "TRACKIO_SERVER_URL"):
        os.environ.pop(name, None)
    import trackio

    def recorded():
        try:
            return next((run for run in trackio.Api().runs(PROJECT) if run.name == summary["run_id"]), None)
        except ValueError:  # Project does not exist on the first write.
            return None

    existing = recorded()
    if existing and (existing.config or {}).get("summary_sha256") == summary_hash:
        return
    config = {
        **summary["config"],
        **{
            key: summary[key]
            for key in (
                "run_id",
                "run_name",
                "task",
                "agent_version",
                "git_commit",
                "git_tag",
                "git_dirty",
                "description",
                "status",
                "holdout_version",
                "evaluation_status",
            )
        },
        "summary_sha256": summary_hash,
    }
    metrics = {}
    for section in ("results", "resources", "quality"):
        for key, value in summary[section].items():
            if value is not None:
                metrics[f"{section}/{key}"] = int(value) if isinstance(value, bool) else value
    if summary["experiments"]:
        rows = [
            [
                json.dumps(row.get(key), ensure_ascii=False) if isinstance(row.get(key), (dict, list)) else row.get(key)
                for key in EXPERIMENT_COLUMNS
            ]
            for row in summary["experiments"]
        ]
        metrics["experiments"] = trackio.Table(columns=list(EXPERIMENT_COLUMNS), data=rows)
    if summary["description"]:
        metrics["description"] = trackio.Markdown(summary["description"])
    trackio.init(
        project=PROJECT,
        name=summary["run_id"],
        group=summary["task"],
        config=config,
        resume="allow",
        auto_log_cpu=False,
        auto_log_gpu=False,
        capture_console=False,
    )
    try:
        trackio.log(metrics)
    finally:
        trackio.finish()
    saved = recorded()
    if not saved or (saved.config or {}).get("summary_sha256") != summary_hash:
        raise RuntimeError("Trackio did not confirm the write. Retry using the saved run directory.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--write-summary", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    directory = args.run_directory.resolve()
    if not (directory / "run.json").is_file():
        parser.error("Expected a run directory containing run.json")
    if args.write_summary:
        with (directory / ".tracking.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            publish_directory(directory, write=True)
    else:
        publish_directory(directory)


if __name__ == "__main__":
    main()
