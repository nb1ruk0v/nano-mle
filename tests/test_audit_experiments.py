import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CLI = Path(__file__).resolve().parents[1] / "scripts/audit.py"


class ExperimentInspectorTests(unittest.TestCase):
    def setUp(self):
        self.run = Path(self.enterContext(tempfile.TemporaryDirectory()))
        workspace = self.run / "workspace"
        workspace.mkdir()
        self.journal = workspace / "experiments.jsonl"

    def audit(self, *args):
        original = self.journal.read_bytes()
        stdout = subprocess.check_output(
            [sys.executable, str(CLI), "--run", str(self.run), "experiments", *args],
            text=True,
        )
        self.assertEqual(self.journal.read_bytes(), original)
        return json.loads(stdout)

    def test_journal_preserves_source_lines_and_duplicate_ids(self):
        base = {
            "type": "experiment",
            "status": "completed",
            "experiment_id": "E0",
            "iteration": 1,
            "ml_model": "model",
            "feature_set": "raw",
            "params": {"seed": 1},
        }
        selection = {"type": "iteration_result", "iteration": 2, "selected_experiment_id": "E0"}
        self.journal.write_text(
            f"{json.dumps(base)}\n\nmalformed\n{json.dumps(dict(base, iteration=2))}\n{json.dumps(selection)}\n"
        )
        result = self.audit("--iteration", "2")
        self.assertEqual(result["invalid_lines"], 1)
        self.assertEqual(result["experiments"]["items"][0]["evidence"]["line_number"], 4)
        self.assertEqual(result["iteration_selections"]["items"][0]["evidence"]["line_number"], 5)
        self.assertEqual([row["evidence"]["line_number"] for row in self.audit()["experiments"]["items"]], [1, 4])
