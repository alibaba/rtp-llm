"""Unit tests for ChatCompletionRequest strict JSON types and shared reasoning_effort validation."""

import json
import unittest

from pydantic import ValidationError

from rtp_llm.openai.api_datatype import ChatCompletionRequest
from rtp_llm.openai.reasoning_effort import (
    normalize_ernie55_reasoning_effort,
    normalize_hy4_reasoning_effort,
    normalize_inkling2_reasoning_effort,
    normalize_v41_reasoning_effort,
    validate_reasoning_effort_for_model,
)


class ChatCompletionRequestReasoningEffortTest(unittest.TestCase):
    def test_strict_json_types_preserved_and_non_scalar_types_rejected(self):
        for stream in (True, False):
            for value in (
                None,
                1,
                50,
                100,
                0.0,
                0.5,
                1.0,
                "minimal",
                "low",
                "medium",
                "high",
                "xhigh",
                "max",
                "none",
                "no_think",
            ):
                with self.subTest(stream=stream, value=value):
                    request = ChatCompletionRequest.model_validate_json(
                        json.dumps(
                            {
                                "messages": [],
                                "reasoning_effort": value,
                                "stream": stream,
                            }
                        )
                    )
                    self.assertIs(type(request.reasoning_effort), type(value))
            for value in (True, False, {}, []):
                with self.subTest(stream=stream, value=value):
                    with self.assertRaises(ValidationError):
                        ChatCompletionRequest.model_validate_json(
                            json.dumps(
                                {
                                    "messages": [],
                                    "reasoning_effort": value,
                                    "stream": stream,
                                }
                            )
                        )

    def test_validate_reasoning_effort_for_model_dispatch_and_rejections(self):
        valid_cases = (
            (
                "deepseek_v4",
                ("none", "minimal", "low", "medium", "high", "xhigh", "max", None),
            ),
            (
                "deepseek_v41",
                (
                    None,
                    1,
                    50,
                    100,
                    "none",
                    "minimal",
                    "low",
                    "medium",
                    "high",
                    "xhigh",
                    "max",
                ),
            ),
            ("deepseek_v41_dspark", (None, 25, "high")),
            (
                "inkling2",
                (
                    None,
                    0,
                    0.0,
                    0.5,
                    0.99,
                    "none",
                    "minimal",
                    "low",
                    "medium",
                    "high",
                    "xhigh",
                    "max",
                ),
            ),
            ("inkling2_loop", (None, 0.25, "medium")),
            (
                "hy_v4_flash",
                (
                    None,
                    1,
                    89,
                    90,
                    100,
                    "no_think",
                    "none",
                    "minimal",
                    "low",
                    "medium",
                    "high",
                    "xhigh",
                    "max",
                ),
            ),
            ("hy_v4_flash_dfly", (None, 50, "max")),
            ("hy_v4", (None, 50, "high")),
            ("hy_v4_dfly", (None, 95, "no_think")),
            ("hy_v4_vl", (None, "low")),
            (
                "ernie5_5",
                (
                    None,
                    1,
                    33,
                    34,
                    66,
                    67,
                    100,
                    "none",
                    "minimal",
                    "low",
                    "medium",
                    "high",
                    "xhigh",
                    "max",
                ),
            ),
            ("ernie5_5_moe", (None, 50, "medium")),
            ("qwen_2", (None, "low", "high")),
        )
        for model_type, values in valid_cases:
            for value in values:
                with self.subTest(model_type=model_type, value=value):
                    validate_reasoning_effort_for_model(value, model_type)

        invalid_cases = (
            ("deepseek_v4", (50, 1.0, True)),
            ("deepseek_v41", (0, 101, 1.0, True, "1", "HIGH", "no_think")),
            ("deepseek_v41_dspark", (1.0, 0, True)),
            ("inkling2", (-0.01, 1.0, 100, True, False, "1", "HIGH", "no_think")),
            ("inkling2_loop", (1.0, True)),
            ("hy_v4_flash", (0, 101, 1.0, True, "1", "HIGH")),
            ("ernie5_5", (0, 101, 1.0, True, "1", "HIGH", "invalid_tier", "no_think")),
            ("ernie5_5_moe", (1.0, "no_think")),
            ("qwen_2", (50, 1.0, True)),
        )
        for model_type, values in invalid_cases:
            for value in values:
                with self.subTest(model_type=model_type, value=value):
                    with self.assertRaises(ValueError):
                        validate_reasoning_effort_for_model(value, model_type)

    def test_normalizer_mappings(self):
        self.assertEqual(normalize_v41_reasoning_effort(None), 75)
        self.assertEqual(normalize_v41_reasoning_effort("none"), 75)
        self.assertEqual(normalize_v41_reasoning_effort("max"), 100)
        self.assertEqual(normalize_v41_reasoning_effort(37), 37)

        self.assertAlmostEqual(normalize_inkling2_reasoning_effort(None), 0.9)
        self.assertAlmostEqual(normalize_inkling2_reasoning_effort("none"), 0.0)
        self.assertAlmostEqual(normalize_inkling2_reasoning_effort("max"), 0.99)
        self.assertAlmostEqual(normalize_inkling2_reasoning_effort(0), 0.0)
        self.assertAlmostEqual(normalize_inkling2_reasoning_effort(0.42), 0.42)

        self.assertEqual(normalize_hy4_reasoning_effort(None), "high")
        self.assertEqual(normalize_hy4_reasoning_effort("none"), "no_think")
        self.assertEqual(normalize_hy4_reasoning_effort(89), "high")
        self.assertEqual(normalize_hy4_reasoning_effort(90), "max")

        self.assertEqual(normalize_ernie55_reasoning_effort(None), "high")
        self.assertEqual(normalize_ernie55_reasoning_effort("none"), "none")
        self.assertEqual(normalize_ernie55_reasoning_effort(33), "low")
        self.assertEqual(normalize_ernie55_reasoning_effort(66), "medium")
        self.assertEqual(normalize_ernie55_reasoning_effort(67), "high")


if __name__ == "__main__":
    unittest.main()
