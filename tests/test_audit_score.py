import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_score import score_oof  # noqa: E402


class AuditScoreTests(unittest.TestCase):
    def setUp(self):
        self.run = Path(self.enterContext(tempfile.TemporaryDirectory()))
        workspace = self.run / "workspace"
        workspace.mkdir()
        (workspace / "train.csv").write_text("id,is_fraud,feature\na,0,9\nb,1,9\nc,0,9\nd,1,9\n")
        self.csv = workspace / "oof.csv"

    def score(self, name="oof.csv", **options):
        return score_oof(self.run, "workspace/" + name, task="task-001", **options)

    def test_csv_joins_by_id_and_rejects_mismatches(self):
        self.csv.write_text("id,is_fraud\nd,0.9\nc,0.2\nb,0.7\na,0.1\n")
        result = self.score()
        self.assertEqual(result["value"], 1)
        self.assertFalse(result["row_order_matches"])
        self.assertEqual(len(result["predictions"]["sha256"]), 64)
        self.csv.write_text("id,is_fraud\na,0.1\nb,0.7\nz,0.2\nd,0.9\n")
        result = self.score()
        self.assertEqual((result["status"], result["missing_ids"], result["extra_ids"]), ("fail", 1, 1))
        self.assertIsNone(result["value"])

    def test_nonfinite_duplicate_and_out_of_range_scores(self):
        for rows in ("a,0.1\na,0.3", "a,0.1\nc,NaN", "a,0.1\nc,Inf", "a,0.1\nc,-2"):
            self.csv.write_text("id,is_fraud\n" + rows + "\nb,0.7\nd,0.9\n")
            self.assertEqual(self.score()["status"], "fail")
        self.assertEqual(self.score(probability=False)["value"], 1)

    def test_unavailable_artifact_is_unknown_and_paths_are_confined(self):
        self.assertEqual(self.score()["status"], "unknown")
        path = self.run / "outside.csv"
        path.write_text("secret")
        self.csv.symlink_to(path)
        self.assertIn("escapes", self.score()["reason"])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy needed to create NPY fixtures")
    def test_npy_is_conditional_and_rejects_pickled_data(self):
        import numpy as np

        path = self.run / "workspace/oof.npy"
        np.save(path, np.array([0.1, 0.9, 0.2, 0.7]))
        self.assertIsNone(self.score("oof.npy")["conditional_value"])
        result = self.score("oof.npy", assume_row_order=True)
        self.assertEqual(result["alignment"], "unknown")
        self.assertIsNone(result["value"])
        self.assertEqual(result["conditional_value"], 1)
        np.save(path, np.array([{"unsafe": True}], dtype=object))
        self.assertEqual(self.score("oof.npy")["status"], "fail")
