from __future__ import annotations

import json
import tempfile
import unittest

import pandas as pd

from clean_llm_response import Step_6_1_Clean_LLM_Response


class UpstreamResponseCompatibilityTests(unittest.TestCase):
    def test_local_envelope_preserves_step_six_contract(self) -> None:
        content = json.dumps(
            {
                "Exploitation": "active",
                "Automatable": "yes",
                "Technical_Impact": "total",
                "Mission_Wellbeing": "high",
            },
            separators=(",", ":"),
        )
        raw = json.dumps(
            {
                "provider": "local-ray",
                "choices": [{"message": {"content": content}}],
                "usage": {
                    "prompt_tokens": 123,
                    "completion_tokens": 17,
                    "total_tokens": 140,
                },
            },
            separators=(",", ":"),
        )
        frame = pd.DataFrame(
            [{"llm-response": content, "llm-raw-response": raw}]
        )

        with tempfile.TemporaryDirectory() as temporary:
            cleaned = Step_6_1_Clean_LLM_Response(frame, temporary)

        self.assertEqual(cleaned.at[0, "llm-Exploitation"], "active")
        self.assertEqual(cleaned.at[0, "llm-Automatable"], "yes")
        self.assertEqual(cleaned.at[0, "llm-Technical_Impact"], "total")
        self.assertEqual(cleaned.at[0, "llm-Mission_Wellbeing"], "high")
        self.assertNotEqual(cleaned.at[0, "llm-ssvc-decision"], "unknown")
        self.assertEqual(cleaned.at[0, "prompt_tokens"], 123)
        self.assertEqual(cleaned.at[0, "completion_tokens"], 17)
        self.assertEqual(cleaned.at[0, "total_tokens"], 140)

    def test_json_envelope_handles_null_and_apostrophes(self) -> None:
        content = json.dumps(
            {
                "Exploitation": "none",
                "Automatable": "no",
                "Technical_Impact": "partial",
                "Mission_Wellbeing": "low",
            },
            separators=(",", ":"),
        )
        raw = json.dumps(
            {
                "provider": "local-ray",
                "choices": [
                    {
                        "message": {
                            "content": content,
                            "analysis": "The operator's note stays intact.",
                        }
                    }
                ],
                "finish_reason": None,
                "usage": {
                    "prompt_tokens": 71,
                    "completion_tokens": 9,
                    "total_tokens": 80,
                },
            },
            separators=(",", ":"),
        )
        frame = pd.DataFrame(
            [{"llm-response": content, "llm-raw-response": raw}]
        )

        with tempfile.TemporaryDirectory() as temporary:
            cleaned = Step_6_1_Clean_LLM_Response(frame, temporary)

        self.assertEqual(cleaned.at[0, "prompt_tokens"], 71)
        self.assertEqual(cleaned.at[0, "completion_tokens"], 9)
        self.assertEqual(cleaned.at[0, "total_tokens"], 80)

    def test_legacy_python_literal_envelope_still_extracts_usage(self) -> None:
        content = json.dumps(
            {
                "Exploitation": "poc",
                "Automatable": "no",
                "Technical_Impact": "partial",
                "Mission_Wellbeing": "medium",
            },
            separators=(",", ":"),
        )
        raw = repr(
            {
                "choices": [{"message": {"content": "operator's note"}}],
                "finish_reason": None,
                "usage": {
                    "prompt_tokens": 44,
                    "completion_tokens": 6,
                    "total_tokens": 50,
                },
            }
        )
        frame = pd.DataFrame(
            [{"llm-response": content, "llm-raw-response": raw}]
        )

        with tempfile.TemporaryDirectory() as temporary:
            cleaned = Step_6_1_Clean_LLM_Response(frame, temporary)

        self.assertEqual(cleaned.at[0, "prompt_tokens"], 44)
        self.assertEqual(cleaned.at[0, "completion_tokens"], 6)
        self.assertEqual(cleaned.at[0, "total_tokens"], 50)


if __name__ == "__main__":
    unittest.main()
