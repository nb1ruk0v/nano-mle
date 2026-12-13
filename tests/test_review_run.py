import json
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from openai.types.chat import ChatCompletion

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import review_run  # noqa: E402


class ReviewRunTests(unittest.TestCase):
    def test_single_request_keeps_artifacts_and_usage_outside_source(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        run = root / "saved"
        workspace = run / "workspace"
        knowledge = root / "knowledge"
        workspace.mkdir(parents=True)
        knowledge.mkdir()
        (run / "run.json").write_text(json.dumps({"knowledge_dir": str(knowledge)}))
        (run / "summary.json").write_text('{"run_id":"saved","config":{}}')
        (run / "trace.jsonl").write_text('{"event":"command_result","step":1,"command":"ls","exit_code":0}\n')
        (workspace / "research_plan.md").write_text("Apply FE-001")
        (workspace / "REPORT_v1.md").write_text("Research report")
        (workspace / "train_model.py").write_text("# Model code")
        (workspace / "train.csv").write_text("private-test-marker")
        (knowledge / "index.jsonl").write_text('{"id":"FE-001","path":"card.md"}\n')
        (knowledge / "card.md").write_text("Full text of the relevant card")
        (root / "holdout_targets.csv").write_text("never-send-marker")
        originals = {path: path.read_bytes() for path in run.rglob("*") if path.is_file()}
        output = root / "reviews"
        response = ChatCompletion.model_validate(
            {
                "id": "test",
                "object": "chat.completion",
                "created": 0,
                "model": "test",
                "usage": {"prompt_tokens": 30, "completion_tokens": 3, "total_tokens": 33},
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "# Review"}}
                ],
            }
        )
        args = ["review_run.py", "--run", str(run), "--output-dir", str(output)]
        with patch.object(sys, "argv", args), patch.object(review_run, "OpenAI") as client, redirect_stdout(StringIO()) as log:
            create = client.return_value.__enter__.return_value.chat.completions.create
            create.return_value = response
            review_run.main()
        self.assertEqual(client.call_args.kwargs["max_retries"], 0)
        create.assert_called_once()
        settings = tomllib.loads((review_run.REPO / "agents.toml").read_text())
        self.assertEqual(create.call_args.kwargs.get("extra_body", {}).get("provider"), settings.get("provider"))
        self.assertEqual(create.call_args.kwargs["reasoning_effort"], settings["reviewer"]["reasoning_effort"])
        self.assertIn("Подготовка контекста", log.getvalue())
        self.assertIn("Отчёт сохранён", log.getvalue())
        self.assertIn("33 всего", log.getvalue())
        context = create.call_args.kwargs["messages"][1]["content"]
        for text in ("Apply FE-001", "Full text of the relevant card", "# Model code", "Research report", "timeline"):
            self.assertIn(text, context)
        self.assertNotIn("private-test-marker", context)
        self.assertNotIn("never-send-marker", context)
        self.assertIn("Исключённый", review_run.prepare_context(run, 10))
        (review,) = output.iterdir()
        self.assertEqual((review / "review.md").read_text(), "# Review\n")
        metrics = json.loads((review / "resources.json").read_text())
        self.assertEqual((metrics["llm_calls"], metrics["total_tokens"]), (1, 33))
        self.assertEqual({path: path.read_bytes() for path in run.rglob("*") if path.is_file()}, originals)
