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
        result = self.audit("list", "--iteration", "2")
        self.assertEqual(result["invalid_lines"], 1)
        self.assertEqual(result["experiments"]["items"][0]["evidence"]["line_number"], 4)
        self.assertEqual(result["iteration_selections"]["items"][0]["evidence"]["line_number"], 5)
        matches = self.audit("show", "E0")
        self.assertEqual(matches["status"], "unknown")
        self.assertEqual(matches["records"]["total"], 2)
        self.assertEqual([row["evidence"]["line_number"] for row in matches["records"]["items"]], [1, 4])
        duplicates = self.audit("duplicates")
        self.assertEqual(duplicates["duplicate_ids"]["total"], 1)
        self.assertEqual(duplicates["matching_declared_configurations"]["total"], 1)
        self.assertEqual(duplicates["execution_equivalence"], "unknown")
        self.assertEqual(self.audit("diff", "E0", "E1")["status"], "unknown")

    def test_diff_distinguishes_changed_from_unset_and_marks_comparability_unknown(self):
        base = {"type": "experiment", "experiment_id": "E0", "params": {"seed": 1}, "oof_auc": 0.7}
        trial = dict(base, experiment_id="E1", params={"seed": 2, "added": None}, oof_auc=0.8)
        self.journal.write_text(json.dumps(base) + "\n" + json.dumps(trial) + "\n")
        result = self.audit("diff", "E0", "E1")
        self.assertEqual(result["params"]["seed"]["right"], 2)
        self.assertFalse(result["params"]["added"]["left_present"])
        self.assertTrue(result["params"]["added"]["right_present"])
        self.assertEqual(result["metric_comparability"], "unknown")
        self.assertAlmostEqual(result["claimed_auc_delta_right_minus_left"], 0.1)
