"""Verify the Ollama client without requiring a running model."""

import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from harness.ollama_client import _ollama_json


class OllamaClientTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(
            "os.environ",
            {"ADK_MODEL": "ollama_chat/test-model", "OLLAMA_HOST": "localhost:11434"},
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)

    @patch("harness.ollama_client.urlopen")
    def test_request_contains_schema_and_preserves_full_context(self, urlopen):
        response = io.BytesIO(b'{"message": {"content": "{\\"answer\\": \\"yes\\"}"}}')
        urlopen.return_value.__enter__.return_value = response
        schema = {"type": "object"}

        result = _ollama_json("Answer from evidence.", {"question": "Q"}, schema)

        self.assertEqual(result, {"answer": "yes"})
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://localhost:11434/api/chat")
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(payload["format"], schema)
        self.assertFalse(payload["truncate"])
        self.assertFalse(payload["shift"])
        self.assertEqual(payload["options"]["temperature"], 0)
        self.assertEqual(payload["messages"][0]["content"], "Answer from evidence.")
        self.assertEqual(json.loads(payload["messages"][1]["content"]), {"question": "Q"})

    @patch("harness.ollama_client.urlopen")
    def test_connection_and_model_errors_are_reported(self, urlopen):
        urlopen.side_effect = URLError("unavailable")
        with self.assertRaisesRegex(RuntimeError, "Unable to contact Ollama"):
            _ollama_json("instruction", {}, {})

        urlopen.side_effect = HTTPError(
            "http://localhost", 400, "bad request", {}, io.BytesIO(b"context too large")
        )
        with self.assertRaisesRegex(RuntimeError, "context too large"):
            _ollama_json("instruction", {}, {})

    @patch("harness.ollama_client.urlopen")
    def test_invalid_structured_model_response_is_rejected(self, urlopen):
        urlopen.return_value.__enter__.return_value = io.BytesIO(
            b'{"message": {"content": "not json"}}'
        )
        with self.assertRaisesRegex(ValueError, "invalid structured response"):
            _ollama_json("instruction", {}, {})

    @patch("harness.ollama_client.urlopen")
    def test_extracts_first_json_object_when_model_wraps_output(self, urlopen):
        urlopen.return_value.__enter__.return_value = io.BytesIO(
            b'{"message": {"content": "Here is the result:\\n```json\\n{\\"answer\\": \\"yes\\"}\\n```"}}'
        )
        self.assertEqual(_ollama_json("instruction", {}, {}), {"answer": "yes"})

    @patch("harness.ollama_client.urlopen")
    def test_retries_once_with_stricter_instruction_after_invalid_json(self, urlopen):
        responses = [
            io.BytesIO(b'{"message": {"content": "not json"}}'),
            io.BytesIO(b'{"message": {"content": "{\\"answer\\": \\"retry-ok\\"}"}}'),
        ]
        urlopen.return_value.__enter__.side_effect = responses

        result = _ollama_json("instruction", {}, {})

        self.assertEqual(result, {"answer": "retry-ok"})
        self.assertEqual(urlopen.call_count, 2)
        first_payload = json.loads(urlopen.call_args_list[0].args[0].data)
        second_payload = json.loads(urlopen.call_args_list[1].args[0].data)
        self.assertEqual(first_payload["messages"][0]["content"], "instruction")
        self.assertIn("Return STRICT JSON only", second_payload["messages"][0]["content"])


if __name__ == "__main__":
    unittest.main()
