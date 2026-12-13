import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_report import METRIC_NAMES, validate_report  # noqa: E402
from run_tracking import build_summary, publish, published_audit  # noqa: E402

AUDIT_CLI = Path(__file__).resolve().parents[1] / "scripts" / "audit.py"


class AuditReportTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.summary = {"run_id": "test-run", "task": "fraud", "config": {"knowledge_base_status": "mounted"}}
        (self.directory / "summary.json").write_text(json.dumps(self.summary))
        (self.directory / "trace.jsonl").write_text('{"event":"run_config","config":{}}\n\n{"event":"command_result"}\n')
        self.evidence = {
            "source": "trace.jsonl", "line_number": 3, "excerpt": "command_result", "explanation": "Execution result",
        }
        self.report = {
            "schema_version": "1.0", "run_id": "test-run", "task": "fraud", "evaluation_status": "partial",
            "coverage": {
                "trace_events_total": 2, "iterations_analyzed": [1], "experiments_analyzed": ["E1"],
                "experiments_not_analyzed": [], "limitations": ["Incomplete observation of claims"],
                "knowledge_base_status": "mounted", "knowledge_inventory_size": None,
                "metric_coverage": dict.fromkeys(METRIC_NAMES, "complete"),
            },
            "findings": [],
            "experiment_assessments": [],
            "knowledge_assessments": [],
            "iteration_assessments": [],
            "strengths": [],
            "executive_summary": "Run audited.",
        }

    def validate(self):
        return validate_report(self.report, self.directory, self.summary, exported=False)

    def finding(self, finding_id, severity, confidence, correction_status):
        return {
            "finding_id": finding_id, "category": "methodology", "severity": severity, "confidence": confidence,
            "tags": ["validation_violation"], "title": "OOF", "description": "OOF", "first_iteration": 1,
            "affected_experiments": ["E1"], "evidence": [self.evidence],
            "self_detection": {"status": "yes", "agent": "planner2", "iteration": 2, "evidence": [self.evidence]},
            "correction_attempts": [{
                "attempt_id": "fix-1", "iteration": 2, "action": "Recompute", "outcome": "Observed",
                "evidence": [self.evidence],
            }],
            "correction_status": correction_status, "correction_evidence": [self.evidence],
            "affects_final_solution": "unknown", "impact": "Unreliable OOF",
        }

    def test_metrics_deduplicate_shared_attempt_and_respect_coverage(self):
        self.report["findings"] = [
            self.finding("F1", "major", "confirmed", "partially_corrected"),
            self.finding("F2", "minor", "confirmed", "mitigated_by_exclusion"),
            self.finding("F3", "major", "probable", "unknown"),
        ]
        self.report["experiment_assessments"] = [{
            "experiment_id": "E1", "iteration": 1, "execution_status": "failed", "hypothesis": "Comparison",
            "implemented_method": "Model", "claimed_metric": None, "observed_metric": None,
            "validation_status": "invalid", "confounded_ablation": "yes", "redundant": "yes",
            "hypothesis_status": "inconclusive", "finding_ids": ["F1"], "evidence": [self.evidence],
        }]
        self.report["knowledge_assessments"] = [{
            "knowledge_id": "K1", "retrieved": "yes", "selected": "yes", "implemented": "yes",
            "implementation_correct": "no", "effect": "positive", "experiment_ids": ["E1"],
            "finding_ids": ["F1"], "evidence": [self.evidence],
        }]
        self.report["coverage"]["metric_coverage"]["unsupported_claims"] = "partial"
        metrics = self.validate()
        self.assertEqual(len(metrics), 22)
        self.assertEqual(metrics["major_issues"], 1)
        self.assertEqual(metrics["minor_issues"], 1)
        self.assertEqual(metrics["critical_issues"], 0)
        self.assertEqual(metrics["validation_violations"], 2)
        self.assertEqual(metrics["self_detected_issues"], 2)
        self.assertEqual(metrics["correction_attempts"], 1)
        self.assertEqual(metrics["unresolved_major_issues"], 1)
        self.assertEqual(metrics["partially_corrected_issues"], 1)
        self.assertEqual(metrics["issues_mitigated_by_exclusion"], 1)
        self.assertEqual(metrics["redundant_experiments"], 1)
        self.assertEqual(metrics["confounded_ablations"], 1)
        self.assertEqual(metrics["knowledge_incorrectly_implemented"], 1)
        self.assertEqual(metrics["knowledge_beneficial"], 0)
        self.assertIsNone(metrics["knowledge_available"])
        self.assertIsNone(metrics["unsupported_claims"])
        self.report["findings"][0]["correction_status"] = "unknown"
        self.assertIsNone(self.validate()["unresolved_major_issues"])

    def test_unknown_knowledge_does_not_create_zero(self):
        for state in ("unknown", "absent"):
            self.report["coverage"]["knowledge_base_status"] = state
            self.summary["config"]["knowledge_base_status"] = state
            with self.subTest(state=state):
                self.assertTrue(all(value is None for key, value in self.validate().items() if key.startswith("knowledge_")))

    def test_failed_audit_can_be_published_without_reports(self):
        (self.directory / "run.json").write_text(json.dumps({"audit_status": "failed"}))
        self.assertEqual(published_audit(self.directory, self.summary["run_id"]), {"audit_status": "failed"})

    def test_bad_evidence_and_duplicate_ids_rejected(self):
        self.report["findings"] = [self.finding("F1", "major", "confirmed", "corrected")]
        self.report["findings"][0]["evidence"] = [{"source": "summary.json", "json_pointer": "/task",
                                                     "excerpt": "fraud", "explanation": "Task"}]
        self.validate()
        self.report["findings"].append(copy.deepcopy(self.report["findings"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate finding_id"):
            self.validate()
        self.report["findings"].pop()
        self.report["findings"][0]["evidence"][0]["json_pointer"] = "/missing"
        with self.assertRaisesRegex(ValueError, "has no field"):
            self.validate()
        self.report["findings"][0]["evidence"] = [dict(self.evidence, line_number=2)]
        with self.assertRaisesRegex(ValueError, "no evidence at lines"):
            self.validate()

    def test_non_event_trace_line_cannot_be_evidence(self):
        self.report["findings"] = [self.finding("F1", "major", "confirmed", "corrected")]
        (self.directory / "trace.jsonl").write_text('{"event":"run_config"}\n\n{"other":"value"}\n')
        with self.assertRaisesRegex(ValueError, "no evidence at lines"):
            self.validate()

    def test_cli_validates_and_renders_the_same_json(self):
        path = self.directory / "draft.json"
        self.report["findings"] = [self.finding("F1", "major", "confirmed", "corrected")]
        prefix = [sys.executable, str(AUDIT_CLI), "--run", str(self.directory), "report"]

        del self.report["findings"][0]["correction_evidence"]
        path.write_text(json.dumps(self.report))
        invalid = subprocess.run([*prefix, "validate", str(path)], capture_output=True, text=True)
        self.assertEqual(invalid.returncode, 1)
        self.assertIn("findings[0] is missing correction_evidence", json.loads(invalid.stdout)["reason"])

        self.report["findings"][0]["correction_evidence"] = [self.evidence]
        original = json.dumps(self.report)
        path.write_text(original)
        valid = subprocess.check_output([*prefix, "validate", str(path)], text=True)
        self.assertEqual(json.loads(valid)["metrics"]["major_issues"], 1)
        markdown = subprocess.check_output([*prefix, "render", str(path)], text=True)
        self.assertIn("### F1 · OOF", markdown)
        self.assertIn("trace.jsonl:3", markdown)
        self.assertEqual(path.read_text(), original)

    def test_publish_updates_existing_run_with_audit_and_skips_identical_retry(self):
        (self.directory / "run.json").write_text(json.dumps({"audit_status": "partial"}))
        summary = build_summary(self.directory)
        audit_dir = self.directory / "audit"
        audit_dir.mkdir()
        self.report["run_id"] = summary["run_id"]
        self.report["metrics"] = dict.fromkeys(METRIC_NAMES)
        self.report["metrics"]["major_issues"] = 0
        (audit_dir / "evaluation.json").write_text(json.dumps(self.report))
        (audit_dir / "evaluation.md").write_text("# Audit")
        audit = published_audit(self.directory, summary["run_id"])

        trackio = Mock()
        saved = Mock(name="run")
        saved.name = summary["run_id"]
        saved.config = {"summary_sha256": "hash"}
        trackio.Api.return_value.runs.return_value = [saved]
        trackio.init.side_effect = lambda **kwargs: saved.config.update(kwargs["config"])
        with patch.dict(sys.modules, {"trackio": trackio}), patch.dict("os.environ"):
            publish(summary, "hash", audit=audit)
            publish(summary, "hash", audit=audit)
        self.assertEqual(trackio.init.call_count, 1)
        self.assertEqual(trackio.init.call_args.kwargs["resume"], "allow")
        self.assertEqual(saved.config["audit_status"], "partial")
        self.assertEqual(saved.config["audit_schema_version"], "1.0")
        metrics = trackio.log.call_args.args[0]
        self.assertEqual(metrics["audit/major_issues"], 0)
        self.assertNotIn("audit/minor_issues", metrics)
