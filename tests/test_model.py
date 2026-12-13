import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import httpx
from openai import OpenAI
from openai.types.chat import ChatCompletion

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model import make_chat  # noqa: E402


def response(content, *, empty_choices=False):
    return ChatCompletion.model_validate({
        "id": "test", "object": "chat.completion", "created": 0, "model": "test",
        "choices": [] if empty_choices else [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
        ],
    })


class ModelRetryTests(unittest.TestCase):
    def test_provider_routing_reaches_http_body_and_trace(self):
        requests = []

        def handle(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json=response("DONE").model_dump())

        provider = {"only": ["cloudflare"], "allow_fallbacks": False}
        trace = Mock()
        with OpenAI(
            base_url="https://test.invalid", api_key="test",
            http_client=httpx.Client(transport=httpx.MockTransport(handle)),
        ) as client:
            self.assertEqual(make_chat("test", client, provider=provider, trace=trace)([]), "DONE")
            self.assertEqual(make_chat("test", client)([]), "DONE")

        self.assertEqual(requests[0]["provider"], provider)
        self.assertNotIn("provider", requests[1])
        traced_request = trace.call_args_list[0].kwargs["request"]
        self.assertEqual(traced_request, requests[0])

    @patch("model.sleep")
    def test_empty_responses_retry_same_request_and_step(self, sleep):
        client = Mock()
        client.chat.completions.create.side_effect = [
            response(None), response(""), response(" \n"), response("DONE"), response("DONE"),
        ]
        trace = Mock()
        chat = make_chat("test", client, trace=trace)
        messages = [{"role": "user", "content": "task"}]
        self.assertEqual(chat(messages), "DONE")
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [2, 4, 8])
        calls = client.chat.completions.create.call_args_list
        self.assertTrue(all(call == calls[0] for call in calls))
        self.assertEqual(chat(messages), "DONE")
        requests = [call.kwargs for call in trace.call_args_list if call.args[0] == "model_request"]
        self.assertEqual([event["step"] for event in requests], [1, 1, 1, 1, 2])
        self.assertEqual([event["attempt"] for event in requests], [1, 2, 3, 4, 1])

    @patch("model.sleep")
    def test_exhaustion_is_bounded_and_logged(self, sleep):
        client = Mock()
        client.chat.completions.create.return_value = response(None, empty_choices=True)
        trace = Mock()
        with self.assertRaisesRegex(RuntimeError, "10 попытках"):
            make_chat("test", client, trace=trace)([])
        self.assertEqual(client.chat.completions.create.call_count, 10)
        self.assertEqual(sleep.call_count, 9)
        self.assertEqual(trace.call_args.args[0], "model_error")
        self.assertEqual(trace.call_args.kwargs["reason"], "empty_response_limit")

    @patch("model.sleep")
    def test_capped_retry_delays_allow_recovery_on_ninth_attempt(self, sleep):
        client = Mock()
        client.chat.completions.create.side_effect = [response(None)] * 8 + [response("DONE")]
        trace = Mock()
        chat = make_chat("test", client, trace=trace, max_empty_response_retry_delay_seconds=8)

        self.assertEqual(chat([]), "DONE")
        self.assertEqual(client.chat.completions.create.call_count, 9)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [2, 4, 8, 8, 8, 8, 8, 8])

    @patch("model.sleep")
    def test_other_errors_are_not_retried_by_empty_response_handler(self, sleep):
        client = Mock()
        client.chat.completions.create.side_effect = ValueError("invalid request")
        with self.assertRaisesRegex(ValueError, "invalid request"):
            make_chat("test", client)([])
        self.assertEqual(client.chat.completions.create.call_count, 1)
        sleep.assert_not_called()
