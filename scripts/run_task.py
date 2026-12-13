"""Run the agent on the host and its shell commands in an isolated container."""

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
import math
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import uuid
from time import perf_counter

from audit_progress import run_with_audit_progress
from audit_report import REPORT_SIZE_LIMIT, parse_report, render_report, validate_report
from holdout import load_split, score_submission, sha256
from run_tracking import EXPERIMENT_PROMPT, json_lines, json_object, write_summary

REPO = Path(__file__).resolve().parents[1]
AUDIT_INPUTS = ("summary.json", "trace.jsonl", "prompt.txt")
AUDIT_TOOLKIT = (
    ("audit.py", "audit"),
    ("audit_experiments.py", "audit_experiments.py"),
    ("audit_report.py", "audit_report.py"),
    ("audit_score.py", "audit_score.py"),
    ("audit_trace.py", "audit_trace.py"),
    ("ml_metrics.py", "ml_metrics.py"),
)
AUDIT_TASK = (
    "Проведи ретроспективный аудит запуска. Входы находятся в /audit-input, "
    "запиши и проверь /workspace/evaluation.json."
)


def new_run_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]


def agent_version_metadata(repo: Path, version_override: str | None = None) -> dict:
    with (repo / "pyproject.toml").open("rb") as file:
        project_version = tomllib.load(file)["project"]["version"]
    metadata = {
        "agent_version": version_override or project_version,
        "git_commit": None,
        "git_tag": None,
        "git_dirty": None,
    }

    def git(*args):
        try:
            return subprocess.run(
                ["git", "--no-optional-locks", "-C", str(repo), *args],
                capture_output=True, text=True, check=True, timeout=5,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    root = git("rev-parse", "--show-toplevel")
    if root is None or Path(root).resolve() != repo.resolve():
        return metadata
    commit = git("rev-parse", "--verify", "HEAD")
    if commit is None:
        return metadata
    release = f"v{project_version}"
    tag = git("tag", "--points-at", commit, "--list", project_version)
    if not tag:
        tag = git("tag", "--points-at", commit, "--list", release)
    status = git("status", "--porcelain=v1", "--untracked-files=normal", "--ignore-submodules=none")
    metadata.update(git_commit=commit, git_tag=tag or None, git_dirty=None if status is None else bool(status))
    return metadata


def knowledge_inventory_size(directory):
    if directory is None:
        return None
    try:
        with (directory / "index.jsonl").open(encoding="utf-8") as file:
            ids = set()
            for line in file:
                if not line.strip():
                    continue
                entry = json.loads(line)
                key = entry.get("id") if isinstance(entry, dict) else None
                if not isinstance(key, str) or not key.strip():
                    return None
                ids.add(key)
            return len(ids)
    except (OSError, ValueError):
        return None


def copy_input(source, name, io_timeout=600):
    def ownership(info):
        if not (info.isfile() or info.isdir()):
            raise ValueError(f"Only regular files and directories are allowed: {info.name}")
        info.uid = info.gid = 10001
        info.uname = info.gname = "agent"
        info.mode = 0o755 if info.isdir() or info.mode & 0o100 else 0o644
        return info

    with tempfile.TemporaryFile() as archive:
        with tarfile.open(fileobj=archive, mode="w") as tar:
            for path in source.iterdir():
                tar.add(path, arcname=path.name, filter=ownership)
        archive.seek(0)
        subprocess.run(
            ["docker", "exec", "-i", name, "tar", "--no-same-owner", "-xf", "-", "-C", "/workspace"],
            stdin=archive,
            check=True,
            timeout=io_timeout,
        )


def docker(*args):
    try:
        return subprocess.run(["docker", *args], check=True, capture_output=True, text=True, timeout=120)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Docker {args[0]} failed: {exc.stderr.strip()}") from exc


def export_output(name, output, max_export_gb=20, io_timeout=600):
    with tempfile.TemporaryFile() as archive:
        subprocess.run(
            ["docker", "exec", name, "tar", "-cf", "-", "-C", "/workspace", "."],
            stdout=archive,
            check=True,
            timeout=io_timeout,
        )
        archive.seek(0)
        with tarfile.open(fileobj=archive) as tar:
            members = tar.getmembers()
            if sum(member.size for member in members) > max_export_gb * 1024**3:
                raise ValueError(f"Export exceeds {max_export_gb} GiB")
            # Never extract arbitrary device nodes or links into the host filesystem.
            if any(not (member.isfile() or member.isdir()) for member in members):
                raise ValueError("Export contains links or special files; only regular files are supported")
            tar.extractall(output, members=members, filter="data")


def container_args(
    name, image, *, knowledge_dir=REPO / "knowledge",
    memory="6g", cpus=4, pids_limit=1024, tmp_size="1g", shm_size="1g",
):
    args = [
        "run",
        "-d",
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges=true",
        "--memory",
        memory,
        "--memory-swap",
        memory,
        "--cpus",
        str(cpus),
        "--pids-limit",
        str(pids_limit),
        "--shm-size",
        shm_size,
        "--log-driver",
        "none",
        "--tmpfs",
        f"/tmp:rw,nosuid,nodev,size={tmp_size},mode=1777",
        "--mount",
        "type=volume,destination=/workspace",
    ]
    if knowledge_dir is not None:
        args.extend(["--mount", f"type=bind,source={knowledge_dir},destination=/knowledge,readonly"])
    return [*args, image]


def evaluate_submission(split, submission):
    try:
        auc = score_submission(split, submission)
        return {"status": "scored", "holdout_auc": auc, "submission_sha256": sha256(submission)}
    except (OSError, ValueError, csv.Error) as exc:
        return {"status": "error", "holdout_auc": None, "reason": str(exc)}


def evaluate_run(split, destination, *, exported, agent_exit_code):
    workspace = destination / "workspace"
    iterations = {}
    result = {
        "run_id": destination.name,
        "holdout_version": split.version,
        "holdout_auc": None,
        "rows": split.rows,
        "iterations": iterations,
    }
    if agent_exit_code != 0 or not exported:
        reason = "Агент не завершился успешно" if agent_exit_code != 0 else "Не удалось экспортировать workspace"
        result.update(status="skipped", reason=reason)
    else:
        result.update(evaluate_submission(split, workspace / "submission.csv"))

    if exported:
        config = next(
            (
                row["config"]
                for row in json_lines(destination / "trace.jsonl")
                if row.get("event") == "run_config"
            ),
            {},
        )
        count = config.get("iterations")
        if type(count) is int and count > 0:
            for number in range(1, count + 1):
                submission = workspace / f"submission_iter{number}.csv"
                if submission.exists():
                    evaluation = evaluate_submission(split, submission)
                else:
                    evaluation = {"status": "missing", "holdout_auc": None, "reason": f"Нет файла {submission.name}"}
                iterations[str(number)] = evaluation

    (destination / "evaluation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def read_audit_output(name, filename, timeout):
    limit = REPORT_SIZE_LIMIT
    result = subprocess.run(
        [
            "docker", "exec", name, "bash", "-c",
            'test -f "$1" && test ! -L "$1" && head -c "$2" -- "$1"',
            "read-audit-output", f"/workspace/{filename}", str(limit + 1),
        ],
        capture_output=True, timeout=timeout,
    )
    if result.returncode or not result.stdout.strip():
        raise ValueError(f"Evaluation Agent не создал непустой {filename}")
    if len(result.stdout) > limit:
        raise ValueError(f"Файл аудита {filename} превышает 2 MiB")
    return result.stdout


def audit_run(destination, name, args, resources, *, exported):
    with (destination / ".tracking.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = json_object(destination / "summary.json")
        summary, _ = write_summary(
            destination, leakage_detected=previous.get("quality", {}).get("leakage_detected"),
        )
    return run_auditor(destination, destination / "audit", name, args, resources, summary, exported=exported)


def run_auditor(source_run, audit_dir, name, args, resources, summary, *, exported):
    audit_dir.mkdir()
    audit_name = f"{name}-audit"
    container = container_args(audit_name, args.image, knowledge_dir=None, **resources)
    inputs = (*AUDIT_INPUTS, "workspace") if exported else AUDIT_INPUTS
    for path in inputs:
        container[-1:-1] = [
            "--mount", f"type=bind,source={source_run / path},destination=/audit-input/{path},readonly",
        ]
    for source, target in AUDIT_TOOLKIT:
        container[-1:-1] = [
            "--mount", f"type=bind,source={REPO / 'scripts' / source},destination=/usr/local/bin/{target},readonly",
        ]
    env = dict(
        os.environ,
        NANO_SWE_CONTAINER=audit_name,
        PYTHONUNBUFFERED="1",
        NANO_SWE_COMMAND_TIMEOUT=str(min(args.command_timeout, 60)),
    )
    try:
        print(f"[Аудит] Запуск контейнера · подробный лог {audit_dir / 'agent.log'}", flush=True)
        docker(*container)
        trace_path = audit_dir / "trace.jsonl"
        with (audit_dir / "agent.log").open("w", encoding="utf-8") as log:
            returncode = run_with_audit_progress(
                [
                    sys.executable, str(REPO / "src/main.py"), "--evaluate", "--prompt", AUDIT_TASK,
                    "--trace-file", str(trace_path),
                ],
                cwd=REPO, env=env, log=log, trace_path=trace_path, timeout=args.audit_timeout,
            )
        if returncode:
            raise RuntimeError(f"Evaluation Agent завершился с кодом {returncode}. См. {audit_dir / 'agent.log'}")
        print("[Аудит] Проверка отчёта на хосте", flush=True)
        report = parse_report(read_audit_output(audit_name, "evaluation.json", args.io_timeout))
        report["metrics"] = validate_report(report, source_run, summary, exported=exported)
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        markdown = audit_dir / "evaluation.md.tmp"
        pending = audit_dir / "evaluation.json.tmp"
        markdown.write_text(render_report(report), encoding="utf-8")
        pending.write_text(payload, encoding="utf-8")
        markdown.replace(audit_dir / "evaluation.md")
        pending.replace(audit_dir / "evaluation.json")
        print(f"[Аудит] Отчёт сохранён · {audit_dir / 'evaluation.md'}", flush=True)
        return report["evaluation_status"]
    finally:
        try:
            docker("rm", "-f", "-v", audit_name)
        except Exception as exc:
            print(f"Проверьте удаление контейнера {audit_name}: {exc}", file=sys.stderr)


def replay_audit(args, resources):
    source_run = args.audit_only.resolve(strict=True)
    for filename in AUDIT_INPUTS:
        path = source_run / filename
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Нужен непустой файл {path}")
    summary = json_object(source_run / "summary.json")
    if (
        not {"run_id", "task", "config"} <= summary.keys()
        or not isinstance(summary["config"], dict)
        or "knowledge_base_status" not in summary["config"]
    ):
        raise ValueError("summary.json должен содержать run_id, task и config.knowledge_base_status")
    workspace = source_run / "workspace"
    if workspace.is_symlink():
        raise ValueError(f"Workspace должен быть обычным каталогом: {workspace}")
    exported = workspace.is_dir()
    replay_id = new_run_id()
    destination = args.runs_dir.resolve() / "audit-replays" / replay_id
    if destination.is_relative_to(source_run):
        raise ValueError("Каталог результатов аудита должен быть вне исходного запуска")
    metadata = {
        "replay_id": replay_id,
        "source_run": str(source_run),
        "source_run_id": summary["run_id"],
        "inputs_sha256": {name: sha256(source_run / name) for name in AUDIT_INPUTS},
        "toolkit_sha256": {name: sha256(REPO / "scripts" / name) for name, _ in AUDIT_TOOLKIT},
        "workspace_available": exported,
        "description": args.description,
        "image": args.image,
        "resources": {**resources, "audit_timeout": args.audit_timeout},
        **agent_version_metadata(REPO, args.agent_version),
        "audit_status": "interrupted",
    }
    destination.mkdir(parents=True)
    print(f"Результаты повторного аудита: {destination}", flush=True)
    started = perf_counter()
    try:
        metadata["audit_status"] = run_auditor(
            source_run, destination / "audit", f"nano-mle-{replay_id.lower()}",
            args, resources, summary, exported=exported,
        )
    except Exception as exc:
        metadata.update(audit_status="failed", audit_error=str(exc))
        print(f"Не удалось завершить повторный аудит: {exc}", file=sys.stderr)
    finally:
        metadata["audit_duration_seconds"] = perf_counter() - started
        (destination / "replay.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
    return int(metadata["audit_status"] == "failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--prompt")
    task.add_argument("--prompt-file", type=Path)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input-dir", type=Path, help="Dedicated directory of task files; all contents are copied")
    inputs.add_argument(
        "--holdout-dir", type=Path, help="Prepared split. Uses its own task.txt and scores submissions on the host"
    )
    inputs.add_argument("--audit-only", type=Path, help="Run the auditor against a saved research run")
    parser.add_argument("--runs-dir", type=Path, default=REPO / "runs")
    parser.add_argument(
        "--knowledge-dir", type=Path,
        help="Directory mounted read-only at /knowledge (default: repository knowledge, omitted for holdout runs)",
    )
    parser.add_argument("--image", default="nano-mle-sandbox:local")
    parser.add_argument("--memory", default="6g", help="RAM limit, Docker units (default: 6g); no extra swap")
    parser.add_argument("--cpus", type=float, default=4, help="CPU quota (default: 4)")
    parser.add_argument("--pids-limit", type=int, default=1024, help="Process/thread limit (default: 1024)")
    parser.add_argument("--tmp-size", default="1g", help="RAM-backed /tmp limit (default: 1g)")
    parser.add_argument("--shm-size", default="1g", help="Shared memory limit (default: 1g)")
    parser.add_argument("--command-timeout", type=int, default=1800, help="Seconds per shell command (default: 1800)")
    parser.add_argument("--audit-timeout", type=int, default=3600, help="Seconds for the Evaluation Agent (default: 3600)")
    parser.add_argument("--io-timeout", type=int, default=600, help="Seconds per file transfer (default: 600)")
    parser.add_argument("--max-export-gb", type=int, default=20, help="Maximum extracted output in GiB (default: 20)")
    parser.add_argument("--task", help="Task label for the run summary")
    parser.add_argument("--run-name", help="Optional human-readable label for the run")
    parser.add_argument("--description", help="Short human-readable description of this run")
    parser.add_argument("--agent-version", help="Override the version label recorded for this run")
    parser.add_argument("--knowledge-version", help="Version label of the knowledge supplied to the agent")
    args = parser.parse_args()
    if (
        not math.isfinite(args.cpus)
        or args.cpus <= 0
        or min(args.pids_limit, args.command_timeout, args.audit_timeout, args.io_timeout, args.max_export_gb) < 1
    ):
        parser.error("Лимиты CPU, процессов, времени и экспорта должны быть положительными")
    resources = {key: getattr(args, key) for key in ("memory", "cpus", "pids_limit", "tmp_size", "shm_size")}
    if args.audit_only is not None:
        setup_options = (args.prompt, args.prompt_file, args.knowledge_dir, args.task, args.knowledge_version)
        if any(value is not None for value in setup_options):
            parser.error("--audit-only использует prompt, метаданные задачи и workspace сохранённого запуска")
        try:
            return replay_audit(args, resources)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    split = None
    knowledge_dir = args.knowledge_dir
    if args.holdout_dir is not None:
        if args.prompt is not None or args.prompt_file is not None:
            parser.error("--holdout-dir использует подготовленный task.txt")
        try:
            split = load_split(args.holdout_dir)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"Некорректный holdout: {exc}")
        source = split.input_dir
        args.prompt_file = source / "task.txt"
    else:
        if args.prompt is None and args.prompt_file is None:
            parser.error("Нужен --prompt или --prompt-file")
        source = args.input_dir.resolve(strict=True)
        knowledge_dir = knowledge_dir or REPO / "knowledge"
    if knowledge_dir is not None:
        knowledge_dir = knowledge_dir.resolve()
        if not knowledge_dir.is_dir():
            parser.error("--knowledge-dir должен быть существующим каталогом")
        if split and (
            split.root.parent.is_relative_to(knowledge_dir) or knowledge_dir.is_relative_to(split.root.parent)
        ):
            parser.error("--knowledge-dir пересекается с каталогом holdout или исходных данных")
    if not source.is_dir():
        parser.error("--input-dir должен быть каталогом")
    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
    if not prompt.strip():
        parser.error("Нужна непустая задача")
    if split:
        prompt = prompt.rstrip() + EXPERIMENT_PROMPT
    for path in source.rglob("*"):
        if (
            path.is_symlink()
            or path.name in {".git", ".ssh", ".aws", ".venv"}
            or (path.name == ".env" or path.name.startswith(".env.") and path.name != ".env.example")
        ):
            parser.error(f"Уберите из входного каталога секреты/служебные файлы/ссылки: {path}")
    run_id = new_run_id()
    destination = args.runs_dir.resolve() / run_id
    if destination.is_relative_to(source):
        parser.error("Каталог результатов не должен находиться внутри --input-dir")
    if split and knowledge_dir is not None and destination.is_relative_to(knowledge_dir):
        parser.error("Результаты holdout должны быть вне --knowledge-dir")
    docker("info", "--format", "{{.ServerVersion}}")
    destination.mkdir(parents=True)
    prompt_path = destination / "prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")
    name = f"nano-mle-{run_id.lower()}"
    metadata = {
        "run_id": run_id,
        "run_name": args.run_name,
        "task": args.task,
        "description": args.description,
        "knowledge_version": args.knowledge_version,
        "container": name,
        "image": args.image,
        "input_dir": str(source),
        "status": "starting",
    }
    metadata["knowledge_dir"] = str(knowledge_dir) if knowledge_dir is not None else None
    metadata["knowledge_inventory_size"] = knowledge_inventory_size(knowledge_dir)
    metadata["resources"] = dict(
        resources, command_timeout=args.command_timeout, io_timeout=args.io_timeout, max_export_gb=args.max_export_gb
    )
    print(f"Логи и результат: {destination}", flush=True)
    child = None
    agent_started = None
    exported = False
    interrupted = False
    exit_code = 1
    try:
        docker(*container_args(name, args.image, knowledge_dir=knowledge_dir, **resources))
        copy_input(source, name, args.io_timeout)
        env = dict(
            os.environ,
            NANO_SWE_CONTAINER=name,
            PYTHONUNBUFFERED="1",
            NANO_SWE_COMMAND_TIMEOUT=str(args.command_timeout),
        )
        metadata.update(agent_version_metadata(REPO, args.agent_version))
        with (destination / "agent.log").open("w", encoding="utf-8") as log:
            agent_started = perf_counter()
            child = subprocess.Popen(
                [
                    sys.executable,
                    str(REPO / "src/main.py"),
                    "--prompt-file",
                    str(prompt_path),
                    "--trace-file",
                    str(destination / "trace.jsonl"),
                ],
                cwd=REPO,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for line in child.stdout:
                log.write(line)
                log.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
            exit_code = child.wait()
        metadata.update(status="finished", exit_code=exit_code)
    except BaseException as exc:
        interrupted = not isinstance(exc, Exception)
        metadata.update(status="error", error=str(exc))
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        if agent_started is not None:
            metadata["duration_minutes"] = (perf_counter() - agent_started) / 60
        try:
            output = destination / "workspace"
            output.mkdir()
            export_output(name, output, args.max_export_gb, args.io_timeout)
            exported = True
        except Exception as exc:
            metadata["export_error"] = str(exc)
            print(f"Не удалось сохранить workspace: {exc}", file=sys.stderr)
            exit_code = 1
        finally:
            try:
                docker("rm", "-f", "-v", name)
            except Exception as exc:
                metadata["cleanup_error"] = str(exc)
                print(f"Проверьте удаление контейнера {name}: {exc}", file=sys.stderr)
                exit_code = 1
            if split:
                try:
                    evaluation = evaluate_run(
                        split, destination, exported=exported, agent_exit_code=metadata.get("exit_code")
                    )
                    for number, iteration in evaluation["iterations"].items():
                        if iteration["status"] == "scored":
                            print(f"Итерация {number} · Holdout ROC-AUC: {iteration['holdout_auc']:.6f}", flush=True)
                        else:
                            print(f"Итерация {number} · {iteration['reason']}", file=sys.stderr)
                    if evaluation["status"] == "scored":
                        print(f"Holdout ROC-AUC: {evaluation['holdout_auc']:.6f}", flush=True)
                    elif evaluation["status"] == "error":
                        print(f"Не удалось оценить holdout: {evaluation['reason']}", file=sys.stderr)
                        exit_code = 1
                except OSError as exc:
                    metadata["evaluation_error"] = str(exc)
                    print(f"Не удалось сохранить оценку holdout: {exc}", file=sys.stderr)
                    exit_code = 1
            metadata["launcher_exit_code"] = exit_code
            run_path = destination / "run.json"
            run_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            trace = destination / "trace.jsonl"
            if interrupted or not trace.is_file() or trace.stat().st_size == 0:
                metadata["audit_status"] = "skipped"
            else:
                print(f"Аудит запуска {run_id}", flush=True)
                try:
                    metadata["audit_status"] = audit_run(destination, name, args, resources, exported=exported)
                except Exception as exc:
                    metadata.update(audit_status="failed", audit_error=str(exc))
                    print(f"Не удалось завершить аудит для {run_id}: {exc}", file=sys.stderr)
            pending = run_path.with_suffix(".json.tmp")
            pending.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            pending.replace(run_path)
            try:
                subprocess.run(
                    [sys.executable, str(REPO / "scripts/run_tracking.py"), str(destination)],
                    cwd=REPO, check=True, timeout=60,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"Не удалось записать Trackio для {run_id}: {exc}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
