import sys
import types
import unittest
from unittest.mock import patch

from gemini_rules import (
    GeminiInterpretation,
    GeminiInterpretationError,
    interpret_commands,
)


class GeminiRulesTests(unittest.TestCase):
    def test_interprets_marathi_command_as_a_rule(self):
        client = _FakeClient(
            {
                "results": [
                    {
                        "command_index": 0,
                        "rules": [{"item": "Dal Fry", "old": "₹120", "new": "₹150"}],
                        "clarification": "",
                    }
                ]
            }
        )
        with patch.dict(sys.modules, _fake_genai_modules(client)):
            rules, unclear = interpret_commands(
                ["दाल फ्राय किंमत 120 वरून 150 करा"],
                "Dal Fry ₹120",
                "private-test-key",
            )

        self.assertEqual(rules, ["Dal Fry : ₹120 = ₹150"])
        self.assertEqual(unclear, [])
        self.assertIn("दाल फ्राय", client.request["contents"])
        self.assertNotIn("private-test-key", client.request["contents"])

    def test_rejects_price_not_in_command_or_source(self):
        client = _FakeClient(
            {
                "results": [
                    {
                        "command_index": 0,
                        "rules": [{"item": "Dal Fry", "old": "₹120", "new": "₹999"}],
                        "clarification": "",
                    }
                ]
            }
        )
        with patch.dict(sys.modules, _fake_genai_modules(client)):
            with self.assertRaises(GeminiInterpretationError):
                interpret_commands(
                    ["increase Dal Fry price"],
                    "Dal Fry ₹120",
                    "private-test-key",
                )

    def test_reports_ambiguous_commands_for_clarification(self):
        client = _FakeClient(
            {
                "results": [
                    {
                        "command_index": 0,
                        "rules": [],
                        "clarification": "Which menu item should I change?",
                    }
                ]
            }
        )
        with patch.dict(sys.modules, _fake_genai_modules(client)):
            rules, unclear = interpret_commands(
                ["change the price"],
                "Dal Fry ₹120",
                "private-test-key",
            )

        self.assertEqual(rules, [])
        self.assertEqual(unclear[0]["index"], 0)
        self.assertTrue(unclear[0]["reason"])


class _FakeClient:
    def __init__(self, value):
        self.models = self
        self.response = types.SimpleNamespace(
            parsed=GeminiInterpretation.model_validate(value)
        )
        self.request = None

    def generate_content(self, **request):
        self.request = request
        return self.response


def _fake_genai_modules(client):
    google_module = types.ModuleType("google")
    google_module.__path__ = []
    genai_module = types.ModuleType("google.genai")
    genai_module.__path__ = []
    genai_module.Client = lambda **kwargs: client
    types_module = types.ModuleType("google.genai.types")

    class GenerateContentConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    types_module.GenerateContentConfig = GenerateContentConfig
    genai_module.types = types_module
    google_module.genai = genai_module
    return {
        "google": google_module,
        "google.genai": genai_module,
        "google.genai.types": types_module,
    }


if __name__ == "__main__":
    unittest.main()
