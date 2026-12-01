import json
import os
import unittest
from unittest.mock import patch

from rtp_llm.metrics.mint_slo_context import (
    mint_slo_metrics_enabled,
    parse_mint_slo_context,
)

HEADER = "x-dashscope-inner-request-slo-context"
# Compact value carried by Mint inside ds_header_attributes.
MINT_SAMPLE = (
    '{"v":1,"traffic":"original","request_model":"glm-5.3",'
    '"request_product_form":"api","ptu_overflow":"not_applicable",'
    '"request_stream_mode":"http","request_modality":"text",'
    '"request_input_token_length_bucket":"0-8k"}'
)
EXPECTED = {
    "traffic": "original",
    "request_model": "glm-5.3",
    "request_product_form": "api",
    "ptu_overflow": "not_applicable",
    "request_stream_mode": "http",
    "request_modality": "text",
    "request_input_token_length_bucket": "0-8k",
}
FALLBACK = {"traffic": "unknown", "request_model": "local_model"}


class MintSloContextTest(unittest.TestCase):
    def test_mint_body_and_metadata_carriers(self):
        body = json.loads(json.dumps({HEADER.upper(): MINT_SAMPLE}))
        md = [(HEADER, MINT_SAMPLE)]
        for attrs, metadata in [(body, ()), ({}, md), (body, md + md)]:
            with self.subTest(attrs=attrs, metadata=metadata):
                tags = parse_mint_slo_context(attrs, metadata, "local_model")
                self.assertEqual(tags, EXPECTED)
                with self.assertRaises(TypeError):
                    tags["traffic"] = "overwritten"

    def test_replica_markers_across_all_occurrences(self):
        for name in (
            "x-ds-replicated",
            "x-ds-replicated-v2",
            "x-ds-replicated-physical",
            "x-ds-intra-cluster-replicated",
            "x-ds-is-replicated-traffic",
            "x-ds-replicated-warmup",
            "x-dashscope-shadow",
        ):
            for value in (True, " True\t"):
                with self.subTest(name=name, value=value):
                    attrs = [
                        (name.upper(), value),
                        (name, False),
                        (HEADER, MINT_SAMPLE),
                    ]
                    tags = parse_mint_slo_context(attrs, [(name, "false")], "")
                    self.assertEqual(tags, {**EXPECTED, "traffic": "replica"})
                    tags = parse_mint_slo_context(
                        {}, [(name, value), (name, "false")], ""
                    )
                    self.assertEqual(
                        tags, {"traffic": "replica", "request_model": "unknown"}
                    )

    def test_replication_false_values_and_stop_header(self):
        for value in (None, False, 1, "1", "yes", "on", [], {}):
            with self.subTest(value=value):
                tags = parse_mint_slo_context(
                    {HEADER: MINT_SAMPLE},
                    [("x-ds-stop-replication", True), ("x-dashscope-shadow", value)],
                    "",
                )
                self.assertEqual(tags, EXPECTED)

    def test_conflicting_and_invalid_duplicates(self):
        for other in (None, {}, 42, '{"v":1,"traffic":"replica"}', ""):
            for first, second in ((MINT_SAMPLE, other), (other, MINT_SAMPLE)):
                with self.subTest(first=first, second=second):
                    tags = parse_mint_slo_context(
                        {HEADER: first}, [(HEADER.upper(), second)], "local_model"
                    )
                    self.assertEqual(tags, FALLBACK)
                    tags = parse_mint_slo_context(
                        [(HEADER, first), (HEADER, second)],
                        [("x-ds-replicated", "true")],
                        "local_model",
                    )
                    self.assertEqual(tags, {**FALLBACK, "traffic": "replica"})

    def test_missing_or_invalid_context_omits_business_fields(self):
        self.assertEqual(parse_mint_slo_context({}, (), "local_model"), FALLBACK)
        for raw in (
            None,
            {"v": 1},
            "",
            "not-json",
            "null",
            "true",
            "1",
            "[]",
            "{}",
            '{"traffic":"original"}',
            '{"v":"1"}',
            '{"v":true}',
            '{"v":1.0}',
            '{"v":2}',
            '{"v":1,"other":NaN}',
            '{"v":1,"other":"\ud800"}',
            "[" * 1800 + "]" * 1800,
        ):
            with self.subTest(raw=raw):
                self.assertEqual(
                    parse_mint_slo_context({HEADER: raw}, (), "local_model"), FALLBACK
                )

    def test_inner_utf8_byte_limit(self):
        raw = json.dumps(
            {"v": 1, "traffic": "original", "extra": "世"}, ensure_ascii=False
        )
        exact = raw + " " * (4096 - len(raw.encode()))
        self.assertEqual(
            parse_mint_slo_context({HEADER: exact, "other": "a" * 8192}, (), "")[
                "traffic"
            ],
            "original",
        )
        self.assertEqual(
            parse_mint_slo_context({HEADER: exact + " "}, (), "local_model"), FALLBACK
        )

    def test_model_validation_and_local_fallback(self):
        for model in ("m" * 128, "A.b-C_0"):
            with self.subTest(model=model):
                raw = json.dumps({"v": 1, "request_model": model})
                self.assertEqual(
                    parse_mint_slo_context({HEADER: raw}, (), "")["request_model"],
                    model,
                )
                self.assertEqual(
                    parse_mint_slo_context({}, (), model)["request_model"], model
                )
        for model in ("m" * 129, "unknown", "", "a b", "a=b", "m\n", "中", None, {}):
            with self.subTest(model=model):
                raw = json.dumps({"v": 1, "request_model": model})
                self.assertEqual(
                    parse_mint_slo_context({HEADER: raw}, (), "local_model")[
                        "request_model"
                    ],
                    "local_model",
                )
                self.assertEqual(
                    parse_mint_slo_context({}, (), model)["request_model"], "unknown"
                )

    def test_valid_context_downgrades_only_the_invalid_field(self):
        allowed = {
            "traffic": ("original", "replica", "unknown"),
            "request_product_form": ("api", "tpm", "ptu", "prime", "fast", "unknown"),
            "ptu_overflow": ("true", "false", "not_applicable", "unknown"),
            "request_stream_mode": ("http", "sse", "ws", "unknown"),
            "request_modality": ("text", "multimodal", "unknown"),
            "request_input_token_length_bucket": (
                "0-8k",
                "8-32k",
                "32k-128k",
                "128k+",
                "unknown",
            ),
        }
        for field, values in allowed.items():
            for value in (*values, [], {}, 3, False, "illegal", None):
                with self.subTest(field=field, value=value):
                    payload = {"v": 1, **EXPECTED, "new_extension": 123}
                    if value is None:
                        del payload[field]
                    else:
                        payload[field] = value
                    tags = parse_mint_slo_context({HEADER: json.dumps(payload)}, (), "")
                    self.assertEqual(
                        tags,
                        {**EXPECTED, field: value if value in values else "unknown"},
                    )

    def test_process_switch(self):
        key = "RTP_MINT_SLO_METRICS_ENABLED"
        with patch.dict(os.environ):
            os.environ.pop(key, None)
            self.assertFalse(mint_slo_metrics_enabled())
            for value in ("0", "false", "typo"):
                os.environ[key] = value
                self.assertFalse(mint_slo_metrics_enabled())
            for value in ("1", " True ", "yes", "on"):
                os.environ[key] = value
                self.assertTrue(mint_slo_metrics_enabled())


if __name__ == "__main__":
    unittest.main()
