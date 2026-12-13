import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_tracking import build_summary, publish  # noqa: E402
from run_task import agent_version_metadata  # noqa: E402


class RunTrackingTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.directory / "workspace").mkdir()

    def write_json(self, filename, data):
        (self.directory / filename).write_text(json.dumps(data), encoding="utf-8")

    def write_jsonl(self, filename, rows):
        (self.directory / filename).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_summary_uses_selected_experiment_and_host_evaluation(self):
        self.write_json(
            "run.json",
            {
                "task": "fraud_1",
                "description": "Control",
                "launcher_exit_code": 0,
                "duration_minutes": 10,
                "agent_version": "0.1.0",
                "git_commit": "a" * 40,
                "git_tag": "v0.1.0",
                "git_dirty": False,
            },
        )
        self.write_json("evaluation.json", {"status": "scored", "holdout_version": "v1", "holdout_auc": 0.8})
        self.write_json("workspace/evaluation.json", {"status": "scored", "holdout_auc": 1})
        experiment = {"type": "experiment", "ml_model": "LGBM", "feature_set": "raw", "params": {"seed": 42}}
        self.write_jsonl(
            "workspace/experiments.jsonl",
            [
                dict(
                    experiment,
                    experiment_id="base",
                    iteration=1,
                    role="baseline",
                    status="completed",
                    oof_auc=0.7,
                    model_fits=5,
                ),
                dict(experiment, experiment_id="retry", iteration=2, role="trial", status="failed", model_fits=1),
                {"type": "iteration_result", "iteration": 1, "selected_experiment_id": "base"},
                {"type": "iteration_result", "iteration": 2, "selected_experiment_id": "base"},
            ],
        )
        self.write_jsonl(
            "trace.jsonl",
            [
                {"event": "run_config", "config": {"iterations": 2, "planner_steps": 25}},
                {"event": "model_request", "step": 1, "attempt": 1, "request": {"model": "llm"}},
                {
                    "event": "model_response",
                    "step": 1,
                    "attempt": 1,
                    "response": {"usage": {"total_tokens": 15, "cost": 0.003}},
                },
                {"event": "command_result", "command": 'echo "sleep 999" && sleep 1'},
            ],
        )
        summary = build_summary(self.directory)
        self.assertEqual(summary["description"], "Control")
        self.assertEqual(summary["agent_version"], "0.1.0")
        self.assertEqual(summary["git_commit"], "a" * 40)
        self.assertEqual(summary["git_tag"], "v0.1.0")
        self.assertIs(summary["git_dirty"], False)
        self.assertEqual(summary["results"]["baseline_oof_auc"], 0.7)
        self.assertEqual(summary["results"]["final_oof_auc"], 0.7)
        self.assertEqual(summary["results"]["oof_auc_delta"], 0)
        self.assertEqual(summary["results"]["final_holdout_auc"], 0.8)
        self.assertIsNone(summary["results"]["baseline_holdout_auc"])
        self.assertIsNone(summary["results"]["holdout_auc_delta"])
        self.assertEqual(summary["metric_sources"]["baseline_oof_auc"]["origin"], "claimed")
        self.assertEqual(summary["metric_sources"]["final_holdout_auc"]["origin"], "host_holdout")
        self.assertEqual(summary["resources"]["total_tokens"], 15)
        self.assertEqual(summary["resources"]["cost_usd"], 0.003)
        self.assertEqual(summary["resources"]["duration_minutes"], 10)
        self.assertEqual(summary["resources"]["model_fits"], 6)
        self.assertEqual(summary["quality"]["failed_experiments"], 1)
        self.assertEqual(summary["config"]["model"], "llm")

    def test_incomplete_measurements_stay_unknown(self):
        self.write_json("run.json", {"launcher_exit_code": 2})
        self.write_json("evaluation.json", {"status": "error", "holdout_auc": 0.8})
        self.write_jsonl(
            "trace.jsonl",
            [
                {"event": "model_request", "request": {"model": "llm"}},
                {"event": "model_request", "request": {"model": "llm"}},
                {"event": "model_response", "response": {"usage": {"total_tokens": 15, "cost": 0.003}}},
            ],
        )
        summary = build_summary(self.directory)
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["resources"]["llm_calls"], 2)
        self.assertIsNone(summary["resources"]["total_tokens"])
        self.assertIsNone(summary["resources"]["cost_usd"])
        self.assertIsNone(summary["resources"]["model_fits"])
        self.assertIsNone(summary["results"]["holdout_auc"])
        self.assertIsNone(summary["quality"]["failed_experiments"])
        self.assertIsNone(summary["git_commit"])

    def test_oof_recalculation_and_holdout_deltas_have_provenance(self):
        self.write_json("run.json", {"task": "task-001"})
        self.write_json(
            "evaluation.json",
            {
                "status": "scored",
                "holdout_auc": 0.9,
                "baseline": {"status": "scored", "holdout_auc": 0.8},
            },
        )
        (self.directory / "workspace/train.csv").write_text("id,is_fraud\na,0\nb,1\n")
        (self.directory / "workspace/valid.csv").write_text("id,is_fraud\nb,0.9\na,0.1\n")
        self.write_jsonl(
            "workspace/experiments.jsonl",
            [
                {
                    "type": "experiment",
                    "experiment_id": "E0",
                    "role": "baseline",
                    "status": "completed",
                    "iteration": 1,
                    "oof_auc": 0.8,
                },
                {
                    "type": "experiment",
                    "experiment_id": "E1",
                    "role": "trial",
                    "status": "completed",
                    "iteration": 1,
                    "oof_auc": 0.9,
                    "oof_path": "valid.csv",
                },
                {"type": "iteration_result", "iteration": 1, "selected_experiment_id": "E1"},
            ],
        )
        summary = build_summary(self.directory)
        self.assertAlmostEqual(summary["results"]["oof_auc_delta"], 0.2)
        self.assertAlmostEqual(summary["results"]["holdout_auc_delta"], 0.1)
        source = summary["metric_sources"]["final_oof_auc"]
        self.assertEqual(source["origin"], "computed")
        self.assertEqual(source["claimed_value"], 0.9)
        self.assertEqual(source["predictions"]["source"], "workspace/valid.csv")

    def test_summary_and_trackio_cover_all_configured_iterations(self):
        self.write_jsonl("trace.jsonl", [{"event": "run_config", "config": {"iterations": 4}}])
        self.write_json(
            "evaluation.json",
            {
                "status": "skipped",
                "iterations": {
                    "1": {"status": "scored", "holdout_auc": 0.78},
                    "2": {"status": "missing"},
                    "3": {"status": "scored", "holdout_auc": 0.81},
                    "4": {"status": "error"},
                },
            },
        )
        self.write_jsonl(
            "workspace/experiments.jsonl",
            [
                {
                    "type": "experiment",
                    "experiment_id": "base",
                    "iteration": 1,
                    "role": "baseline",
                    "status": "completed",
                    "oof_auc": 0.8,
                    "model_fits": 5,
                },
                {"type": "iteration_result", "iteration": 1, "selected_experiment_id": "base"},
                {"type": "iteration_result", "iteration": 3, "selected_experiment_id": "base"},
            ],
        )
        summary = build_summary(self.directory)
        self.assertEqual(
            {key: value for key, value in summary["results"].items() if key.startswith("iteration_")},
            {
                "iteration_1_auc": 0.8,
                "iteration_2_auc": None,
                "iteration_3_auc": 0.8,
                "iteration_4_auc": None,
                "iteration_1_holdout_auc": 0.78,
                "iteration_2_holdout_auc": None,
                "iteration_3_holdout_auc": 0.81,
                "iteration_4_holdout_auc": None,
            },
        )

        trackio = Mock()
        saved = Mock(config={"summary_sha256": "hash"})
        saved.name = summary["run_id"]
        trackio.Api.return_value.runs.side_effect = [[], [saved]]
        with patch.dict(sys.modules, {"trackio": trackio}), patch.dict("os.environ"):
            publish(summary, "hash")
        metrics = trackio.log.call_args.args[0]
        self.assertEqual(metrics["resources/iterations"], 4)
        self.assertEqual(metrics["results/iteration_3_auc"], 0.8)
        self.assertEqual(metrics["results/iteration_1_holdout_auc"], 0.78)
        self.assertEqual(metrics["results/iteration_3_holdout_auc"], 0.81)
        self.assertNotIn("results/iteration_2_holdout_auc", metrics)


class AgentVersionTests(unittest.TestCase):
    def setUp(self):
        self.repo = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.repo / "pyproject.toml").write_text('[project]\nversion = "0.1.0"\n', encoding="utf-8")

    def git(self, *args):
        return subprocess.check_output(
            [
                "git",
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "tag.gpgsign=false",
                *args,
            ],
            cwd=self.repo,
            text=True,
        ).strip()

    def test_exact_release_commit_and_local_changes(self):
        self.git("init", "--quiet")
        self.git("add", "pyproject.toml")
        self.git("commit", "--quiet", "-m", "Release 0.1.0")
        self.git("tag", "-a", "v0.1.0", "-m", "Release 0.1.0")
        commit = self.git("rev-parse", "HEAD")
        self.assertEqual(
            agent_version_metadata(self.repo),
            {
                "agent_version": "0.1.0",
                "git_commit": commit,
                "git_tag": "v0.1.0",
                "git_dirty": False,
            },
        )

        (self.repo / "agents.toml").write_text("# local configuration\n", encoding="utf-8")
        self.assertEqual(
            agent_version_metadata(self.repo, "local-test"),
            {
                "agent_version": "local-test",
                "git_commit": commit,
                "git_tag": "v0.1.0",
                "git_dirty": True,
            },
        )
        self.git("add", "agents.toml")
        self.git("commit", "--quiet", "-m", "Change agent configuration")
        self.assertEqual(
            agent_version_metadata(self.repo),
            {
                "agent_version": "0.1.0",
                "git_commit": self.git("rev-parse", "HEAD"),
                "git_tag": None,
                "git_dirty": False,
            },
        )

    def test_sources_without_git(self):
        self.assertEqual(
            agent_version_metadata(self.repo),
            {
                "agent_version": "0.1.0",
                "git_commit": None,
                "git_tag": None,
                "git_dirty": None,
            },
        )
