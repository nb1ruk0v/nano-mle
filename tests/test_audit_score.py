import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CLI = Path(__file__).resolve().parents[1] / "scripts/audit.py"
METRIC_SOURCE = "workspace/train.csv"
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class AuditScoreTests(unittest.TestCase):
    def setUp(self):
        self.run = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.workspace = self.run / "workspace"
        self.workspace.mkdir()
        self.train = self.workspace / "train.csv"
        self.train.write_text("id,is_fraud,feature\na,0,999\nb,1,999\nc,0,999\nd,1,999\n")
        (self.run / "summary.json").write_text(json.dumps({"task": "task-001"}))
        (self.workspace / "experiments.jsonl").write_text('{"type":"experiment","experiment_id":"E0","oof_auc":0.8}\n')

    def audit(self, *args, exit_code=0):
        original = self.train.read_bytes()
        result = subprocess.run(
            [sys.executable, str(CLI), "--run", str(self.run), "score", "E0", *args],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, exit_code, result.stderr or result.stdout)
        self.assertEqual(self.train.read_bytes(), original)
        return json.loads(result.stdout) if result.stdout else None

    def test_csv_joins_by_id_and_calculates_fold_values(self):
        (self.workspace / "pred.csv").write_text("id,score\nd,0.9\nc,0.2\nb,0.7\na,0.1\n")
        (self.workspace / "folds.csv").write_text("id,fold\nd,1\nc,1\na,0\nb,0\n")
        result = self.audit(
            "--predictions",
            "workspace/pred.csv",
            "--prediction-column",
            "score",
            "--folds",
            "workspace/folds.csv",
        )
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["alignment"], "matched_by_id")
        self.assertFalse(result["row_order_matches"])
        self.assertEqual(result["value"], 1.0)
        self.assertEqual(result["targets"]["source"], METRIC_SOURCE)
        self.assertEqual(len(result["predictions"]["sha256"]), 64)
        self.assertEqual(result["claimed_metric"]["evidence"]["line_number"], 1)
        self.assertEqual(result["artifact_binding"], "unknown")
        self.assertEqual(result["fold_provenance"], "unknown")
        self.assertEqual([row["value"] for row in result["folds"]["results"]["items"]], [1.0, 1.0])

    def test_equal_length_with_wrong_ids_is_a_failure(self):
        (self.workspace / "pred.csv").write_text("id,is_fraud\na,0.1\nb,0.7\nz,0.2\nd,0.9\n")
        result = self.audit("--predictions", "workspace/pred.csv", exit_code=1)
        self.assertEqual(result["prediction_rows"], result["target_rows"])
        self.assertEqual(result["missing_ids"], 1)
        self.assertEqual(result["extra_ids"], 1)
        self.assertEqual(result["alignment"], "fail")
        self.assertIsNone(result["value"])

    def test_fold_id_mismatch_does_not_invalidate_pooled_value(self):
        (self.workspace / "pred.csv").write_text("id,is_fraud\na,0.1\nb,0.7\nc,0.2\nd,0.9\n")
        (self.workspace / "folds.csv").write_text("id,fold\na,0\nb,0\nc,1\nz,1\n")
        result = self.audit("--predictions", "workspace/pred.csv", "--folds", "workspace/folds.csv", exit_code=1)
        self.assertEqual(result["value"], 1.0)
        self.assertEqual(result["folds"]["status"], "fail")
        self.assertEqual(result["folds"]["missing_ids"], 1)

    def test_invalid_predictions_and_decision_score_range(self):
        path = self.workspace / "pred.csv"
        for rows, reason in [
            ("a,0.1\na,0.3\nb,0.7\nd,0.9\n", "duplicate ID"),
            ("a,0.1\nc,NaN\nb,0.7\nd,0.9\n", "not finite"),
            ("a,0.1\nc,Inf\nb,0.7\nd,0.9\n", "not finite"),
        ]:
            with self.subTest(reason=reason):
                path.write_text("id,is_fraud\n" + rows)
                self.assertIn(reason, self.audit("--predictions", "workspace/pred.csv", exit_code=1)["reason"])
        path.write_text("id,is_fraud\na,-3\nb,2\nc,-2\nd,4\n")
        self.audit("--predictions", "workspace/pred.csv", exit_code=1)
        self.assertEqual(
            self.audit("--predictions", "workspace/pred.csv", "--prediction-type", "decision_score")["value"],
            1.0,
        )

    def test_unavailable_artifact_is_unknown_and_paths_are_confined(self):
        self.assertEqual(self.audit()["status"], "unknown")
        self.assertEqual(self.audit("--predictions", "workspace/absent.npy")["status"], "unknown")
        (self.workspace / "pred.csv").symlink_to(self.run / "summary.json")
        self.assertIn("escapes", self.audit("--predictions", "workspace/pred.csv", exit_code=1)["reason"])
        self.audit("--predictions", "workspace/../private/targets.csv", exit_code=1)
        self.audit("--split", "holdout", exit_code=2)

    @unittest.skipUnless(HAS_NUMPY, "NumPy needed to create NPY fixtures")
    def test_npy_is_conditional_and_rejects_pickled_or_wrong_shape_input(self):
        import numpy as np

        path = self.workspace / "oof.npy"
        path_arg = ("--predictions", "workspace/oof.npy")
        np.save(path, np.array([0.1, 0.9, 0.2, 0.7]))
        unknown = self.audit(*path_arg)
        self.assertEqual(unknown["alignment"], "unknown")
        self.assertIsNone(unknown["conditional_value"])
        conditional = self.audit(*path_arg, "--assume-row-order")
        self.assertEqual(conditional["status"], "unknown")
        self.assertIsNone(conditional["value"])
        self.assertEqual(conditional["conditional_value"], 1.0)
        np.save(path, np.array([0.1, 0.9]))
        self.assertEqual(self.audit(*path_arg, exit_code=1)["row_coverage"], "fail")
        np.save(path, np.array([[0.1, 0.9], [0.2, 0.7]]))
        self.assertIn("one-dimensional", self.audit(*path_arg, exit_code=1)["reason"])
        np.save(path, np.array([{"unsafe": True}], dtype=object))
        self.assertEqual(self.audit(*path_arg, exit_code=1)["status"], "fail")
