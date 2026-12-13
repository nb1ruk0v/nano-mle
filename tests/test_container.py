import json
import os
from pathlib import Path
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
from holdout import prepare_split  # noqa: E402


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
    def test_research_finishes_on_host_and_preserves_baseline(self):
        with (REPO / "agents.toml").open("rb") as file:
            config = tomllib.load(file)
        iterations = config["iterations"]

        class Handler(BaseHTTPRequestHandler):
            requests = []

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                Handler.requests.append(request)
                system = request["messages"][0]["content"]
                first = "Сейчас шаг 1 из " in request["messages"][-1]["content"]
                second = "Сейчас шаг 2 из " in request["messages"][-1]["content"]
                if "Ты — Staff Data Scientist" in system and first:
                    iteration = next(i for i in range(1, iterations + 1) if f"Итерация {i} из " in system)
                    plan = "research_plan.md" if iteration == 1 else f"research_plan_v{iteration}.md"
                    command = f"printf plan > {plan}"
                elif "Ты — ML Engineer" in system and "Итерация 1 из " in system and first:
                    command = (
                        'test $(id -u) = 10001 && test -z "$OPENAI_API_KEY" && '
                        "test ! -e /var/run/docker.sock && ! touch /root-write 2>/dev/null && "
                        "test ! -e holdout_targets.csv && test $(cat /knowledge/reference.txt) = reference && "
                        "! touch /knowledge/new-file 2>/dev/null && "
                        "cp sample_submission.csv submission_baseline.csv && printf sandbox-ok > result.txt"
                    )
                elif "Ты — ML Engineer" in system and "Итерация 1 из " in system and second:
                    command = "cp sample_submission.csv submission.csv && printf overwritten > submission_baseline.csv"
                else:
                    command = None
                content = f"```bash\n{command}\n```" if command else "DONE"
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
                source = root / "task" / "source"
                source.mkdir(parents=True)
                (source / "train.csv").write_text("id,is_fraud\n" + "".join(f"{i},{i % 2}\n" for i in range(20)))
                (source / "task.txt").write_text("Smoke test\n")
                split = source.parent / "holdout-v1"
                prepare_split(source, split, task="task-001", target="is_fraud")
                knowledge = root / "knowledge"
                knowledge.mkdir()
                (knowledge / "reference.txt").write_text("reference\n")
                env = dict(
                    os.environ,
                    OPENAI_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
                    OPENAI_API_KEY="host-only-secret",
                    TRACKIO_DIR=str(root / "trackio"),
                )
                result = subprocess.run(
                    [
                        sys.executable,
                        str(REPO / "scripts/run_task.py"),
                        "--holdout-dir",
                        str(split),
                        "--knowledge-dir",
                        str(knowledge),
                        "--runs-dir",
                        str(root / "runs"),
                        "--memory",
                        "1g",
                        "--cpus",
                        "1",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                (run,) = (root / "runs").iterdir()
                self.assertEqual(len(Handler.requests), 3 * iterations + 2)
                self.assertTrue(all(r.get("provider") == config.get("provider") for r in Handler.requests))
                self.assertTrue(
                    all("независимый Evaluation Agent" not in r["messages"][0]["content"] for r in Handler.requests)
                )
                self.assertEqual((run / "workspace/result.txt").read_text(), "sandbox-ok")
                self.assertEqual((run / "workspace/submission_baseline.csv").read_text(), "overwritten")
                self.assertEqual(
                    (run / "submission_baseline.csv").read_bytes(), (split / "input/sample_submission.csv").read_bytes()
                )
                trace = (run / "trace.jsonl").read_text()
                self.assertNotIn("host-only-secret", trace)
                self.assertEqual(trace.count('"event": "baseline_saved"'), 1)
                summary = json.loads((run / "summary.json").read_text())
                self.assertEqual(summary["results"]["baseline_holdout_auc"], 0.5)
                self.assertEqual(summary["results"]["final_holdout_auc"], 0.5)
                self.assertEqual(summary["results"]["holdout_auc_delta"], 0)
                self.assertEqual(summary["resources"]["llm_calls"], len(Handler.requests))
                self.assertFalse((run / "audit").exists())
                with sqlite3.connect(root / "trackio/nano-swe.db") as connection:
                    (metrics,) = connection.execute(
                        "SELECT metrics FROM metrics WHERE run_name = ?", (run.name,)
                    ).fetchone()
                self.assertEqual(json.loads(metrics)["results/baseline_holdout_auc"], 0.5)
                metadata = json.loads((run / "run.json").read_text())
                check = subprocess.run(["docker", "inspect", metadata["container"]], capture_output=True)
                self.assertNotEqual(check.returncode, 0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
