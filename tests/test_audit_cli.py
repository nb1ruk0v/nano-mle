import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CLI = Path(__file__).resolve().parents[1] / "scripts/audit.py"


class AuditTraceTests(unittest.TestCase):
    def setUp(self):
        self.run = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.trace = self.run / "trace.jsonl"

    def audit(self, *args, exit_code=0):
        original = self.trace.read_bytes()
        result = subprocess.run(
            [sys.executable, str(CLI), "--run", str(self.run), *args],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, exit_code, result.stderr)
        self.assertEqual(self.trace.read_bytes(), original)
        return json.loads(result.stdout) if result.stdout else None

    def write_events(self, rows):
        self.trace.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_timeline_preserves_lines_and_pages_stdout(self):
        command = "cat > train.py <<'PY'\n" + "x" * 2500 + "\nPY\npython train.py E1"
        stdout = "loading data\n" + "a" * 2500 + "\nOOF 0.944 · saved predictions"
        stderr = "Traceback (most recent call last):\n" + "b" * 1000 + "\nValueError: invalid fold"
        self.trace.write_bytes(
            b'{"event":"model_request","request":{"messages":["history"]}}\n'
            b'\n{invalid}\n{"event":"new_event"}\n'
            + json.dumps({"event": "command_result", "exit_code": 1, "command": command, "stdout": stdout,
                          "stderr": stderr}).encode()
            + b'\n{"event":"protocol_error"}\n'
        )
        errors = self.audit("timeline", "--errors", "--limit", "1")
        self.assertEqual(errors["invalid_lines"], 1)
        self.assertEqual(errors["events"][0]["line_number"], 5)
        self.assertEqual(errors["matched"], 1)
        event = errors["events"][0]
        for field, start, end, limit in (
            ("command", "cat > train.py", "python train.py E1", 700),
            ("stdout", "loading data", "OOF 0.944 · saved predictions", 500),
            ("stderr", "Traceback", "ValueError: invalid fold", 500),
        ):
            with self.subTest(field=field):
                self.assertEqual(len(event[field]), limit)
                head, tail = event[field].split("\n...[truncated]...\n")
                self.assertTrue(head.startswith(start))
                self.assertTrue(tail.endswith(end))
                self.assertGreater(len(tail), len(head))
        self.assertNotIn("request", self.audit("event", "1"))
        self.audit("event", "3", exit_code=3)
        self.audit("event", "40", exit_code=3)
        page = self.audit("event", "5", "--field", "stdout")
        self.assertEqual(len(page["text"]), 2000)
        self.assertEqual(page["next_offset"], 2000)
        page = self.audit("event", "5", "--field", "stdout", "--offset", "2000")
        self.assertEqual(page["text"], stdout[2000:])
        self.assertIsNone(page["next_offset"])

    def test_resources_pair_retries_and_overlapping_calls(self):
        usage = {
            "prompt_tokens": 10,
            "prompt_tokens_details": {"cached_tokens": 6},
            "completion_tokens": 2,
            "completion_tokens_details": {"reasoning_tokens": 1},
            "total_tokens": 12,
            "cost": 0.001,
        }

        def llm(kind, agent, attempt, seconds, **fields):
            return dict(
                event=kind,
                agent=agent,
                step=1,
                attempt=attempt,
                timestamp=f"2026-01-01T00:00:{seconds:02d}+00:00",
                **fields,
            )

        self.write_events(
            [
                llm("model_request", "planner1", 1, 0),
                llm("model_request", "executor2", 1, 1),
                llm(
                    "model_response",
                    "planner1",
                    1,
                    2,
                    response={"choices": [{"finish_reason": "length", "message": {"content": None}}], "usage": usage},
                ),
                llm("model_retry", "planner1", 1, 2),
                llm("model_request", "planner1", 2, 3),
                llm("model_response", "executor2", 1, 4, response={"choices": [], "usage": usage}),
                llm("model_error", "executor2", 1, 4),
                llm(
                    "model_response",
                    "planner1",
                    2,
                    5,
                    response={"choices": [{"message": {"content": "DONE"}}], "usage": usage},
                ),
            ]
        )
        result = self.audit("resources", "--by", "iteration")
        total = result["total"]
        self.assertEqual(total["llm_calls"], 3)
        self.assertEqual(total["successful_llm_calls"], 1)
        self.assertEqual(total["empty_responses"], 2)
        self.assertEqual(total["retry_requests"], 1)
        self.assertEqual(total["truncated_completions"], 1)
        self.assertEqual(total["failed_llm_calls"], 0)
        self.assertEqual(total["model_error_events"], 1)
        self.assertEqual(total["total_tokens"], 36)
        self.assertEqual(total["uncached_input_tokens"], 12)
        self.assertEqual(total["llm_latency_seconds_sum"], 7)
        self.assertEqual(total["observed_wall_seconds"], 5)
        self.assertEqual([group["iteration"] for group in result["groups"]], [1, 2])

    def test_resources_incomplete_or_ambiguous_usage_is_unknown(self):
        key = {"agent": "planner1", "step": 1, "attempt": 1}
        response = dict(key, event="model_response", response={"usage": {"total_tokens": 12}})
        self.write_events([dict(key, event="model_request"), response, response])
        total = self.audit("resources")["total"]
        self.assertEqual(total["llm_calls"], 1)
        self.assertEqual(total["unknown_llm_outcomes"], 1)
        self.assertIsNone(total["total_tokens"])
        self.assertIsNone(total["cost_usd"])
        self.write_events([dict(key, event="model_request"), dict(key, event="model_error")])
        total = self.audit("resources")["total"]
        self.assertEqual(total["failed_llm_calls"], 1)
        self.assertIsNone(total["total_tokens"])
