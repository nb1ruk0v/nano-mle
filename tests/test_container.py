import json
import os
from pathlib import Path
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import threading
import tomllib
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import environment  # noqa: E402
from audit_report import METRIC_NAMES  # noqa: E402


class EnvironmentTests(unittest.TestCase):
    def test_missing_container_never_runs_shell(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(subprocess, "run") as run:
            with self.assertRaises(RuntimeError):
                environment.run("echo unsafe")
            run.assert_not_called()

    def test_bash_command_is_passed_as_one_argument(self):
        command = "  printf '%s\\n' '$HOME ```'\n"
        with patch.dict(os.environ, {"NANO_SWE_CONTAINER": "test-box"}):
            with patch.object(subprocess, "run") as run:
                environment.run(command)
                args, kwargs = run.call_args
                self.assertEqual(args[0][-1], command)
                self.assertEqual(args[0][:2], ["docker", "exec"])
                self.assertFalse(kwargs.get("shell", False))

    def test_command_timeout_reaches_container_and_host(self):
        with patch.dict(os.environ, {"NANO_SWE_CONTAINER": "test-box", "NANO_SWE_COMMAND_TIMEOUT": "3600"}):
            with patch.object(subprocess, "run") as run:
                environment.run("sleep 300")
                args, kwargs = run.call_args
                self.assertIn("3600s", args[0])
                self.assertEqual(kwargs["timeout"], 3615)

    def test_command_output_escapes_invalid_utf8_in_both_streams(self):
        child = [
            sys.executable,
            "-c",
            "import sys\n"
            "sys.stdout.buffer.write('Отчёт\\n'.encode('utf-8') + b'\\x93NUMPY')\n"
            "sys.stderr.buffer.write(b'warning: \\xff\\n')\n"
            "sys.exit(7)\n",
        ]
        run_process = subprocess.run

        def run_test_child(_args, **kwargs):
            return run_process(child, **kwargs)

        with patch.dict(os.environ, {"NANO_SWE_CONTAINER": "test-box"}):
            with patch.object(subprocess, "run", side_effect=run_test_child):
                result = environment.run("cat ens_best_name.npy")

        self.assertEqual(result.returncode, 7)
        self.assertEqual(result.stdout, "Отчёт\n\\x93NUMPY")
        self.assertEqual(result.stderr, "warning: \\xff\n")


@unittest.skipUnless(os.getenv("RUN_DOCKER_TESTS") == "1", "Requires Docker and built sandbox image")
class ContainerIntegrationTests(unittest.TestCase):
    def test_launcher_logs_exports_and_cleans_up(self):
        with (REPO / "agents.toml").open("rb") as file:
            config = tomllib.load(file)
        iterations = config["iterations"]
        plan_calls = {1: "research_plan.md"}
        plan_calls.update({3 * i - 1: f"research_plan_v{i}.md" for i in range(2, iterations + 1)})
        report = {
            "schema_version": "1.0", "evaluation_status": "partial",
            "coverage": {
                "trace_events_total": None, "iterations_analyzed": [], "experiments_analyzed": [],
                "experiments_not_analyzed": [], "limitations": ["Smoke test only"],
                "knowledge_base_status": "mounted", "knowledge_inventory_size": None,
                "metric_coverage": {**dict.fromkeys(METRIC_NAMES, "partial"), "major_issues": "complete"},
            },
            "findings": [], "experiment_assessments": [], "knowledge_assessments": [], "iteration_assessments": [],
            "strengths": [], "executive_summary": "Smoke test",
        }
        write_report = (
            "import json; from pathlib import Path; "
            "summary = json.loads(Path('/audit-input/summary.json').read_text()); "
            f"report = {report!r}; "
            "report.update(run_id=summary['run_id'], task=summary['task']); "
            "Path('evaluation.json').write_text(json.dumps(report))"
        )
        # The command checks isolation as well as writable copied files.
        check_workspace = (
            "```bash\n"
            "test $(id -u) = 10001 && "
            'test -z "$OPENAI_API_KEY" && '
            "test ! -e /var/run/docker.sock && "
            "test ! -e /host-marker && "
            "! touch /root-write 2>/dev/null && "
            "test $(cat /knowledge/reference.txt) = reference && "
            "! touch /knowledge/new-file 2>/dev/null && "
            "! sh -c 'echo changed > /knowledge/reference.txt' 2>/dev/null && "
            "printf 'updated\\n' >> input.txt && "
            "printf 'sandbox-ok\\n' | tee result.txt\n```"
        )

        class Handler(BaseHTTPRequestHandler):
            calls = 0
            audit_calls = 0
            requests = []

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if "независимый Evaluation Agent" in request["messages"][0]["content"]:
                    Handler.audit_calls += 1
                    content = (
                        "```bash\ntest -s /audit-input/trace.jsonl && "
                        "test -s /audit-input/workspace/result.txt && "
                        "! touch /audit-input/workspace/result.txt 2>/dev/null && "
                        "! touch /usr/local/bin/audit 2>/dev/null && "
                        "audit overview && "
                        "audit experiments show E0 && "
                        "audit score E0 --target-column label --predictions workspace/oof.csv && "
                        f"python -c {shlex.quote(write_report)} && "
                        "audit report validate /workspace/evaluation.json\n```"
                        if Handler.audit_calls % 2 == 1
                        else "DONE"
                    )
                else:
                    Handler.requests.append(request)
                    Handler.calls += 1
                    content = check_workspace if Handler.calls == 3 else "DONE"
                    if plan := plan_calls.get(Handler.calls):
                        content = f"```bash\nprintf plan > {plan}\n```"
                body = json.dumps(
                    {
                        "id": "test",
                        "object": "chat.completion",
                        "created": 0,
                        "model": "test",
                        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
                        "choices": [
                            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
                        ],
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "input"
                source.mkdir()
                (source / "input.txt").write_text("original\n")
                (source / "train.csv").write_text("id,label\na,0\nb,1\n")
                (source / "oof.csv").write_text("id,label\nb,0.9\na,0.1\n")
                (source / "experiments.jsonl").write_text(
                    '{"type":"experiment","experiment_id":"E0","oof_auc":1.0}\n'
                )
                knowledge = root / "knowledge"
                knowledge.mkdir()
                (knowledge / "reference.txt").write_text("reference\n")
                (knowledge / "index.jsonl").write_text('{"id":"test"}\n{"id":"test"}\n', encoding="utf-8")
                env = dict(
                    os.environ,
                    OPENAI_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
                    OPENAI_API_KEY="host-only-secret",
                    MODEL_NAME="test",
                    TRACKIO_DIR=str(root / "trackio"),
                )
                result = subprocess.run(
                    [
                        sys.executable,
                        str(REPO / "scripts/run_task.py"),
                        "--input-dir",
                        str(source),
                        "--knowledge-dir",
                        str(knowledge),
                        "--runs-dir",
                        str(root / "runs"),
                        "--prompt",
                        "Smoke test",
                        "--memory",
                        "1g",
                        "--cpus",
                        "1",
                        "--command-timeout",
                        "120",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                (run_dir,) = (root / "runs").iterdir()
                self.assertTrue(
                    (run_dir / "workspace/result.txt").exists(),
                    (run_dir / "agent.log").read_text() + str(list((run_dir / "workspace").iterdir())),
                )
                self.assertEqual((run_dir / "workspace/result.txt").read_text(), "sandbox-ok\n")
                self.assertEqual((run_dir / "workspace/input.txt").read_text(), "original\nupdated\n")
                self.assertEqual((source / "input.txt").read_text(), "original\n")
                self.assertEqual((knowledge / "reference.txt").read_text(), "reference\n")
                self.assertFalse((knowledge / "new-file").exists())
                self.assertIn("sandbox-ok", (run_dir / "agent.log").read_text())
                trace_text = (run_dir / "trace.jsonl").read_text()
                events = [json.loads(line) for line in trace_text.splitlines()]
                config_event, *events = events
                self.assertEqual(config_event["event"], "run_config")
                self.assertEqual(config_event["config"]["iterations"], iterations)
                llm_events = ["model_request", "model_response"]
                command_events = llm_events + ["command_start", "command_result"] + llm_events
                expected = []
                for i, plan in enumerate(plan_calls.values(), start=1):
                    self.assertEqual((run_dir / "workspace" / plan).read_text(), "plan")
                    expected.extend((f"planner{i}", event) for event in command_events)
                    executor_events = command_events if i == 1 else llm_events
                    expected.extend((f"executor{i}", event) for event in executor_events)
                self.assertEqual([(event["agent"], event["event"]) for event in events], expected)
                for event in events:
                    if event["event"] == "model_request":
                        role = event["agent"]
                        i = int(role.removeprefix("planner").removeprefix("executor"))
                        system_prompt = event["request"]["messages"][0]["content"]
                        self.assertIn(f"Итерация {i} из {iterations}.", system_prompt)
                        self.assertEqual("Последняя итерация." in system_prompt, i == iterations)
                requests = [event["request"] for event in events if event["event"] == "model_request"]
                self.assertEqual(requests, Handler.requests)
                self.assertEqual(requests[0]["messages"][0]["role"], "system")
                self.assertEqual(requests[0]["messages"][1]["content"], "Smoke test")
                self.assertIn("Сейчас шаг 2 из ", requests[1]["messages"][-1]["content"])
                self.assertEqual(events[1]["response"]["usage"]["total_tokens"], 110)
                self.assertEqual(events[9]["stdout"], "sandbox-ok\n")
                self.assertEqual(events[3]["exit_code"], 0)
                self.assertEqual(events[-1]["response"]["choices"][0]["message"]["content"], "DONE")
                self.assertNotIn("host-only-secret", trace_text)
                metadata = json.loads((run_dir / "run.json").read_text())
                self.assertEqual(metadata["exit_code"], 0)
                self.assertEqual(metadata["resources"]["memory"], "1g")
                self.assertEqual(metadata["resources"]["command_timeout"], 120)
                summary = json.loads((run_dir / "summary.json").read_text())
                self.assertEqual(summary["run_id"], metadata["run_id"])
                calls = 3 * iterations + 1
                self.assertEqual(summary["resources"]["llm_calls"], calls)
                self.assertEqual(summary["resources"]["total_tokens"], 110 * calls)
                self.assertEqual(summary["resources"]["iterations"], iterations)
                self.assertIsNone(summary["results"][f"iteration_{iterations}_auc"])
                self.assertEqual(summary["status"], "succeeded")
                self.assertEqual(Handler.audit_calls, 2)
                self.assertEqual(metadata["audit_status"], "partial")
                self.assertFalse((run_dir / "evaluation.json").exists())
                audit = json.loads((run_dir / "audit/evaluation.json").read_text())
                self.assertEqual(audit["metrics"]["major_issues"], 0)
                self.assertEqual(audit["metrics"]["knowledge_available"], 1)
                self.assertIsNone(audit["metrics"]["minor_issues"])
                self.assertIn("Smoke test", (run_dir / "audit/evaluation.md").read_text())
                audit_events = [json.loads(line) for line in (run_dir / "audit/trace.jsonl").read_text().splitlines()]
                self.assertEqual({event["agent"] for event in audit_events}, {"evaluation"})
                command_result = next(event for event in audit_events if event["event"] == "command_result")
                self.assertEqual(command_result["exit_code"], 0, command_result["stderr"])
                self.assertIn('"status": "pass"', command_result["stdout"])
                self.assertIn('"alignment": "matched_by_id"', command_result["stdout"])
                self.assertIn("ожидание ответа модели", result.stdout)
                self.assertIn("выход 10", result.stdout)
                self.assertIn("выполняется audit overview", result.stdout)
                self.assertIn("Проверка отчёта на хосте", result.stdout)
                self.assertIn("Trackio metrics logged to", result.stdout)
                with sqlite3.connect(root / "trackio" / "nano-swe.db") as connection:
                    (saved_metrics,) = connection.execute(
                        "SELECT metrics FROM metrics WHERE run_name = ?", (metadata["run_id"],),
                    ).fetchone()
                logged = json.loads(saved_metrics)
                self.assertEqual(logged["audit/major_issues"], 0)
                self.assertEqual(logged["audit/knowledge_available"], 1)
                self.assertEqual(logged["resources/llm_calls"], calls)
                self.assertNotIn("audit/minor_issues", logged)
                for name in (metadata["container"], f"{metadata['container']}-audit"):
                    check = subprocess.run(["docker", "inspect", name], capture_output=True)
                    self.assertNotEqual(check.returncode, 0)

                saved_paths = (
                    "run.json", "summary.json", "trace.jsonl", "workspace/result.txt",
                    "audit/trace.jsonl", "audit/evaluation.json", "audit/evaluation.md",
                )
                originals = {path: (run_dir / path).read_bytes() for path in saved_paths}
                research_calls = Handler.calls
                replay_root = root / "replays"
                replay_result = subprocess.run(
                    [
                        sys.executable, str(REPO / "scripts/run_task.py"),
                        "--audit-only", str(run_dir), "--runs-dir", str(replay_root),
                        "--memory", "1g", "--cpus", "1",
                    ],
                    env=env, capture_output=True, text=True, timeout=180,
                )
                self.assertEqual(replay_result.returncode, 0, replay_result.stdout + replay_result.stderr)
                self.assertIn("ожидание ответа модели", replay_result.stdout)
                self.assertIn("Отчёт сохранён", replay_result.stdout)
                self.assertEqual(Handler.calls, research_calls)
                self.assertEqual(Handler.audit_calls, 4)
                (replay,) = (replay_root / "audit-replays").iterdir()
                replay_metadata = json.loads((replay / "replay.json").read_text())
                self.assertEqual(replay_metadata["source_run_id"], metadata["run_id"])
                self.assertEqual(replay_metadata["audit_status"], "partial")
                replay_report = json.loads((replay / "audit/evaluation.json").read_text())
                self.assertEqual(replay_report["run_id"], metadata["run_id"])
                self.assertTrue((replay / "audit/trace.jsonl").is_file())
                self.assertEqual({path: (run_dir / path).read_bytes() for path in saved_paths}, originals)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
