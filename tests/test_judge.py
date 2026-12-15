from http.client import IncompleteRead
from io import BytesIO
import json
import unittest
from unittest.mock import patch

from jevgate.judge import JudgeError, LLMJudgeBackend
from jevgate.primitives import Choice


class JudgeTests(unittest.TestCase):
    def test_openai_compatible_request_and_response_contract(self):
        backend = LLMJudgeBackend(
            model="test-model", base_url="https://example.invalid/v1", api_key="fake",
        )
        content = json.dumps({"probabilities": {"search": 0.8, "email": 0.2}})
        response = {"choices": [{"message": {"content": content}}]}
        with patch("jevgate.judge.urlopen", return_value=BytesIO(json.dumps(response).encode())) as send:
            result = Choice(backend).decide("find the policy", ("search", "email"))

        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.invalid/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer fake")
        self.assertEqual(json.loads(request.data)["model"], "test-model")
        self.assertEqual(result.value, "search")
        self.assertAlmostEqual(result.probabilities["search"], 0.8)

    def test_rejects_a_response_with_missing_labels(self):
        backend = LLMJudgeBackend(model="test-model")
        content = json.dumps({"probabilities": {"search": 1.0}})
        response = {"choices": [{"message": {"content": content}}]}
        with patch("jevgate.judge.urlopen", return_value=BytesIO(json.dumps(response).encode())):
            with self.assertRaises(JudgeError):
                Choice(backend).decide("find policy", ("search", "email"))

    def test_wraps_transport_errors(self):
        backend = LLMJudgeBackend(model="test-model")
        with patch("jevgate.judge.urlopen", side_effect=IncompleteRead(b"{", 2)):
            with self.assertRaises(JudgeError):
                Choice(backend).decide("find policy", ("search", "email"))
