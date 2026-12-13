import json
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_progress import AuditProgress  # noqa: E402


class AuditProgressTests(unittest.TestCase):
    def test_reads_whole_events_once_and_shows_waiting_time(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "trace.jsonl"
        request = {
            "event": "model_request",
            "step": 18,
            "attempt": 9,
            "request": {"messages": ["private test context"]},
        }
        path.write_text(json.dumps(request) + "\n")
        output = StringIO()
        with patch("sys.stdout", output), patch("audit_progress.perf_counter", return_value=0) as clock:
            progress = AuditProgress(path)
            progress.refresh()
            clock.return_value = 30
            progress.refresh()
            retry = json.dumps({"event": "model_retry", "step": 18, "attempt": 9, "delay_seconds": 512})
            with path.open("a") as stream:
                stream.write(retry)
            progress.refresh()
            self.assertNotIn("512", output.getvalue())
            with path.open("a") as stream:
                stream.write("\n")
            progress.refresh()
            progress.refresh()

        text = output.getvalue()
        self.assertIn("Шаг 18, попытка 9", text)
        self.assertIn("прошло 30 с", text)
        self.assertEqual(text.count("повтор через 512 с"), 1)
        self.assertNotIn("private test context", text)
