import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from holdout import load_split, prepare_split, score_submission  # noqa: E402
from run_task import container_args, evaluate_run  # noqa: E402


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source = root / "workspace"
        source.mkdir()
        (source / "task.txt").write_text("Predict fraud.\n", encoding="utf-8")
        self.train = source / "train.csv"
        self.train.write_text(
            "id,feature,is_fraud\n"
            + "".join(f"{i:03d},data,{('True' if i < 10 else '0.0')}\n" for i in range(20)),
            encoding="utf-8",
        )
        self.original = self.train.read_bytes()
        destination = root / "holdout-v1"
        prepare_split(source, destination, task="task-001", target="is_fraud")
        self.split = load_split(destination)
        self.run_dir = root / "test-run"
        (self.run_dir / "workspace").mkdir(parents=True)
        self.submission = self.run_dir / "workspace" / "submission.csv"
        self.labels = self.read_rows(self.split.targets_file)

    @staticmethod
    def read_rows(path):
        with path.open(newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))

    def write_submission(self, rows, path=None):
        with (path or self.submission).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["is_fraud", "id"])
            writer.writerows(rows)

    def test_prepared_split_contains_only_public_inputs(self):
        self.assertEqual(self.train.read_bytes(), self.original)
        self.assertEqual(self.split.rows, 3)
        self.assertEqual(self.split.root.joinpath("private").stat().st_mode & 0o777, 0o700)
        self.assertEqual(self.split.targets_file.stat().st_mode & 0o777, 0o600)
        public = self.split.input_dir
        train = self.read_rows(public / "train.csv")
        test = self.read_rows(public / "test.csv")
        template = self.read_rows(public / "sample_submission.csv")
        self.assertEqual(len(train), 17)
        self.assertEqual({row["is_fraud"] for row in self.labels}, {"0", "1"})
        self.assertNotIn("is_fraud", test[0])
        self.assertEqual([row["id"] for row in test], [row["id"] for row in self.labels])
        self.assertEqual(template, [{"id": row["id"], "is_fraud": "0"} for row in test])
        self.assertFalse({row["id"] for row in train} & {row["id"] for row in test})
        args = container_args("test", "image", knowledge_dir=None)
        self.assertEqual(args.count("--mount"), 1)
        self.assertIn("type=volume,destination=/workspace", args)

        (public / "train.csv").write_bytes(self.original)
        with self.assertRaisesRegex(ValueError, "train.csv"):
            load_split(self.split.root)

    def test_scores_by_id_and_handles_ties(self):
        self.write_submission([(row["is_fraud"], row["id"]) for row in reversed(self.labels)])
        self.assertEqual(score_submission(self.split, self.submission), 1.0)
        positives = [row["id"] for row in self.labels if row["is_fraud"] == "1"]
        negatives = [row["id"] for row in self.labels if row["is_fraud"] == "0"]
        self.write_submission([(0.6, positives[0]), (0.3, positives[1]), (0.6, negatives[0])])
        self.assertEqual(score_submission(self.split, self.submission), 0.25)
        self.write_submission([(0.5, row["id"]) for row in self.labels])
        result = evaluate_run(self.split, self.run_dir, exported=True, agent_exit_code=0)
        self.assertEqual(result["holdout_auc"], 0.5)
        self.assertEqual(result["status"], "scored")
        self.assertEqual(json.loads((self.run_dir / "evaluation.json").read_text()), result)

    def test_generic_input_cannot_export_prepared_holdout_labels(self):
        launcher = Path(__file__).resolve().parents[1] / "scripts/run_task.py"
        result = subprocess.run(
            [sys.executable, str(launcher), "--input-dir", str(self.split.root), "--prompt", "test",
             "--knowledge-dir", str(self.split.input_dir)],
            text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("holdout_targets.csv", result.stderr)

    def test_invalid_submission_and_failed_agent_do_not_get_scores(self):
        first = self.labels[0]["id"]
        rows = [(0.5, row["id"]) for row in self.labels]
        for invalid in [rows[:-1], [*rows, (0.5, first)], [("NaN", first), *rows[1:]], [(2, first), *rows[1:]]]:
            with self.subTest(rows=invalid):
                self.write_submission(invalid)
                result = evaluate_run(self.split, self.run_dir, exported=True, agent_exit_code=0)
                self.assertEqual(result["status"], "error")
                self.assertIsNone(result["holdout_auc"])
        self.write_submission(rows)
        result = evaluate_run(self.split, self.run_dir, exported=True, agent_exit_code=1)
        self.assertEqual(result["status"], "skipped")
        self.assertIsNone(result["holdout_auc"])

    def test_scores_only_frozen_baseline_and_final_submission(self):
        rows = [(row["is_fraud"], row["id"]) for row in self.labels]
        baseline = self.run_dir / "submission_baseline.csv"
        self.write_submission(rows, baseline)
        self.write_submission([(0.5, row_id) for _, row_id in rows], self.submission.with_name(baseline.name))
        self.write_submission(rows, self.submission.with_name("submission_iter1.csv"))
        self.write_submission([(0.5, row_id) for _, row_id in rows])

        result = evaluate_run(self.split, self.run_dir, exported=True, agent_exit_code=0)
        self.assertEqual(result["holdout_auc"], 0.5)
        self.assertEqual(result["baseline"]["holdout_auc"], 1.0)
        self.assertNotIn("iterations", result)
        self.assertNotEqual(result["baseline"]["submission_sha256"], result["submission_sha256"])
        baseline.unlink()
        result = evaluate_run(self.split, self.run_dir, exported=True, agent_exit_code=0)
        self.assertEqual(result["baseline"]["status"], "missing")
        self.assertIsNone(result["baseline"]["holdout_auc"])
