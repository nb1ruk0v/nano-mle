"""Build a local run summary and record it in the local Trackio project."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import shlex
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from audit_experiments import configuration_json
from audit_report import AUDIT_STATUSES, METRIC_NAMES, SCHEMA_VERSION
from audit_trace import read_events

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

В конце каждой итерации укажите выбранный по OOF эксперимент.
В поле iteration ставьте номер текущей итерации из контекста запуска.
Пример для первой итерации:
{"type":"iteration_result","iteration":1,"selected_experiment_id":"E0"}
В selected_experiment_id можно сослаться на корректный завершённый эксперимент
текущей или любой предыдущей итерации. Запишите итоговый ансамбль отдельным
экспериментом, если он ещё отсутствует в журнале.
"""

EXPERIMENT_COLUMNS = (
    "experiment_id", "iteration", "role", "status", "ml_model", "feature_set",
    "params", "hypothesis", "oof_auc", "model_fits", "config_key",
)


def json_object(path):
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: expected a JSON object")
    return data


def json_lines(path):
    if path.is_file():
        with path.open("rb") as stream:
            for line_number, row in read_events(stream):
                if row is None:
                    print(f"{path.name}:{line_number}: invalid JSON object, skipping", file=sys.stderr)
                else:
                    yield row


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def total(values):
    return math.fsum(values) if values and all(finite_number(value) for value in values) else None


def count_sleep(command):
    count = 0
    for line in command.splitlines():
        try:
            lexer = shlex.shlex(line, posix=False, punctuation_chars=True)
            lexer.whitespace_split = True
            start = True
            for token in lexer:
                if token in {";", "&&", "||", "|", "&", "(", "then", "do", "else", "!"}:
                    start = True
                elif start:
                    count += Path(token.strip("'\"")).name == "sleep"
                    start = False
        except ValueError:
            continue
    return count


def trace_summary(path):
    calls = sleep_commands = 0
    tokens, costs, models = [], [], set()
    start = end = None
    config = {}
    for row in json_lines(path):
        stamp = row.get("timestamp")
        if isinstance(stamp, str):
            start = start or stamp
            end = stamp
        match row.get("event"):
            case "run_config":
                config = row["config"]
            case "model_request":
                calls += 1
                model = row.get("request", {}).get("model")
                if isinstance(model, str):
                    models.add(model)
            case "model_response":
                usage = row.get("response", {}).get("usage") or {}
                tokens.append(usage.get("total_tokens"))
                costs.append(usage.get("cost"))
            case "command_result":
                sleep_commands += count_sleep(row.get("command", ""))
    if len(models) == 1:
        config.setdefault("model", next(iter(models)))
    duration = None
    if start and end and start != end:
        try:
            duration = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 60
        except ValueError:
            pass
    token_sum = total(tokens) if len(tokens) == calls else None
    return config, {
        "llm_calls": calls if path.is_file() else None,
        "total_tokens": int(token_sum) if token_sum is not None else None,
        "cost_usd": total(costs) if len(costs) == calls else None,
        "duration_minutes": duration,
    }, sleep_commands if path.is_file() else None


def read_experiments(path):
    experiments, selections = {}, {}
    for row in json_lines(path):
        iteration = row.get("iteration")
        if type(iteration) is not int or iteration < 1:
            continue
        if row.get("type") == "iteration_result":
            selected = row.get("selected_experiment_id")
            if isinstance(selected, str):
                selections[iteration] = selected
        elif row.get("type") == "experiment":
            exp_id = row.get("experiment_id")
            status = row.get("status")
            if not isinstance(exp_id, str) or not exp_id or status not in ("completed", "failed", "not_run"):
                continue
            entry = {key: row.get(key) for key in EXPERIMENT_COLUMNS if key != "config_key"}
            auc = entry["oof_auc"]
            entry["oof_auc"] = auc if status == "completed" and finite_number(auc) and 0 <= auc <= 1 else None
            fits = entry["model_fits"]
            entry["model_fits"] = fits if type(fits) is int and fits >= 0 else None
            canonical = configuration_json(row)
            entry["config_key"] = hashlib.sha256(canonical.encode()).hexdigest()[:16] if canonical else None
            experiments[exp_id] = entry
    return experiments, selections


def build_summary(directory, *, leakage_detected=None):
    metadata = json_object(directory / "run.json")
    evaluation = json_object(directory / "evaluation.json")
    config, resources, sleep_commands = trace_summary(directory / "trace.jsonl")
    journal = directory / "experiments.jsonl"
    if not journal.is_file():
        journal = directory / "workspace" / "experiments.jsonl"
    experiments, selections = read_experiments(journal)
    attempts = [entry for entry in experiments.values() if entry["status"] != "not_run"]
    baseline = next(
        (entry["oof_auc"] for entry in attempts if entry["role"] == "baseline" and entry["oof_auc"] is not None),
        None,
    )
    count = config.get("iterations")
    if type(count) is int and count > 0:
        iteration_numbers = range(1, count + 1)
        resources["iterations"] = count
    else:
        iteration_numbers = sorted({1, 2} | selections.keys())

    results = {
        "baseline_auc": baseline,
        "holdout_auc": evaluation.get("holdout_auc") if evaluation.get("status") == "scored" else None,
    }
    for iteration in iteration_numbers:
        selected = experiments.get(selections.get(iteration))
        results[f"iteration_{iteration}_auc"] = (
            selected["oof_auc"] if selected and selected["iteration"] <= iteration else None
        )
    for iteration, entry in evaluation.get("iterations", {}).items():
        results[f"iteration_{iteration}_holdout_auc"] = (
            entry.get("holdout_auc") if entry.get("status") == "scored" else None
        )
    fits = [entry["model_fits"] for entry in attempts]
    resources["model_fits"] = sum(fits) if experiments and None not in fits else None
    if metadata.get("duration_minutes") is not None:
        resources["duration_minutes"] = metadata["duration_minutes"]
    keys = [entry["config_key"] for entry in attempts]
    repeated = sum(count - 1 for count in Counter(keys).values()) if experiments and None not in keys else None
    source = Path(metadata.get("input_dir") or "")
    task = metadata.get("task")
    if not task and source.name == "input" and source.parent.name.startswith("holdout-"):
        task = source.parent.parent.name
    elif not task and source.name == "workspace" and source.parent.name.startswith("task-"):
        task = source.parent.name
    launcher_exit_code = metadata.get("launcher_exit_code")
    status = metadata.get("status")
    if launcher_exit_code is not None:
        status = "succeeded" if launcher_exit_code == 0 else "failed"
    knowledge_status = "unknown"
    if "knowledge_dir" in metadata:
        knowledge_status = "mounted" if metadata["knowledge_dir"] is not None else "absent"
    return {
        "run_id": metadata.get("run_id", directory.name),
        "run_name": metadata.get("run_name"),
        "agent_version": metadata.get("agent_version"),
        "git_commit": metadata.get("git_commit"),
        "git_tag": metadata.get("git_tag"),
        "git_dirty": metadata.get("git_dirty"),
        "task": task,
        "description": metadata.get("description"),
        "status": status,
        "holdout_version": evaluation.get("holdout_version"),
        "evaluation_status": evaluation.get("status"),
        "config": {
            **dict.fromkeys(("model", "architecture", "iterations", "planner_steps", "executor_steps")),
            **config,
            "knowledge_version": metadata.get("knowledge_version"),
            "knowledge_base_status": knowledge_status,
            "knowledge_inventory_size": metadata.get("knowledge_inventory_size"),
        },
        "results": results,
        "resources": resources,
        "quality": {
            "leakage_detected": leakage_detected,
            "repeated_experiments": repeated,
            "failed_experiments": sum(entry["status"] == "failed" for entry in attempts) if experiments else None,
            "sleep_commands": sleep_commands,
        },
        "experiments": list(experiments.values()),
    }


def write_summary(directory, *, leakage_detected=None):
    summary = build_summary(directory, leakage_detected=leakage_detected)
    payload = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path = directory / "summary.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)
    return summary, hashlib.sha256(payload.encode()).hexdigest()


def published_audit(directory, run_id):
    metadata = json_object(directory / "run.json")
    status = metadata.get("audit_status")
    if status not in AUDIT_STATUSES:
        return {"audit_status": status} if status in ("failed", "skipped") else {}
    try:
        report = json_object(directory / "audit/evaluation.json")
        metrics = report.get("metrics")
        if (
            report.get("schema_version") != SCHEMA_VERSION or report.get("run_id") != run_id
            or report.get("evaluation_status") != status
            or not (directory / "audit/evaluation.md").is_file()
            or not isinstance(metrics, dict) or metrics.keys() != set(METRIC_NAMES)
            or any(value is not None and (type(value) is not int or value < 0) for value in metrics.values())
        ):
            raise ValueError("Invalid or incomplete final report")
    except (OSError, ValueError) as exc:
        print(f"Не удалось прочитать результаты аудита для {run_id}: {exc}", file=sys.stderr)
        return {"audit_status": "failed"}
    return {
        "audit_status": status,
        "audit_schema_version": SCHEMA_VERSION,
        "audit_metrics": metrics,
    }


def publish(summary, summary_hash, *, audit=None):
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

    audit = audit or {}
    fingerprint_key = "summary_sha256"
    fingerprint = summary_hash
    if audit:
        fingerprint_key = "publication_sha256"
        payload = json.dumps([summary_hash, audit], sort_keys=True, allow_nan=False)
        fingerprint = hashlib.sha256(payload.encode()).hexdigest()
    existing = recorded()
    if existing and (existing.config or {}).get(fingerprint_key) == fingerprint:
        return
    config = {
        **summary["config"],
        **{key: summary[key] for key in (
            "run_id", "run_name", "task", "agent_version", "git_commit", "git_tag", "git_dirty",
            "description", "status", "holdout_version", "evaluation_status",
        )},
        "summary_sha256": summary_hash,
        **{key: audit[key] for key in ("audit_status", "audit_schema_version") if key in audit},
        fingerprint_key: fingerprint,
    }
    metrics = {}
    for section in ("results", "resources", "quality"):
        for key, value in summary[section].items():
            if value is not None:
                metrics[f"{section}/{key}"] = int(value) if isinstance(value, bool) else value
    metrics.update({f"audit/{key}": value for key, value in audit.get("audit_metrics", {}).items() if value is not None})
    if summary["experiments"]:
        rows = [
            [json.dumps(row[key], ensure_ascii=False) if isinstance(row[key], (dict, list)) else row[key]
             for key in EXPERIMENT_COLUMNS]
            for row in summary["experiments"]
        ]
        metrics["experiments"] = trackio.Table(columns=list(EXPERIMENT_COLUMNS), data=rows)
    if summary["description"]:
        metrics["description"] = trackio.Markdown(summary["description"])
    trackio.init(
        project=PROJECT, name=summary["run_id"], group=summary["task"], config=config,
        resume="allow", auto_log_cpu=False, auto_log_gpu=False, capture_console=False,
    )
    try:
        trackio.log(metrics)
    finally:
        trackio.finish()
    saved = recorded()
    if not saved or (saved.config or {}).get(fingerprint_key) != fingerprint:
        raise RuntimeError("Trackio did not confirm the write. Retry using the saved run directory.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--leakage-detected", choices=("yes", "no"), help="Result of a host-side audit")
    args = parser.parse_args()
    directory = args.run_directory.resolve()
    if not (directory / "run.json").is_file():
        parser.error("Expected a run directory containing run.json")
    with (directory / ".tracking.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = directory / "summary.json"
        previous = json_object(path)
        leakage = previous.get("quality", {}).get("leakage_detected")
        if args.leakage_detected is not None:
            leakage = args.leakage_detected == "yes"
        summary, summary_hash = write_summary(directory, leakage_detected=leakage)
        publish(summary, summary_hash, audit=published_audit(directory, summary["run_id"]))


if __name__ == "__main__":
    main()
