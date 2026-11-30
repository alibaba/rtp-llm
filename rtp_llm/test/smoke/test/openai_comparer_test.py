import copy
import json
import unittest

from smoke.common_def import QueryStatus, SmokeException, Tracer
from smoke.openai_comparer import OpenaiComparer

GRAPH_STATUS = "generation_prefill_cuda_graph_status"
REPLAYED = "replayed"
FALLBACK = "input_tokens_exceed_capture_limit"


class OpenaiComparerGraphStatusTest(unittest.TestCase):
    def setUp(self):
        # The OpenAI graph smoke goldens require the status via compare_config,
        # without specifying result.aux_info (which contains runtime metrics).
        self.golden = {
            "id": "chat-test",
            "object": "chat.completion",
            "created": 0,
            "model": "test",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "same output"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        qr_info = {
            "query": {
                "messages": [{"role": "user", "content": "test"}],
                "stream": False,
            },
            "result": self.golden,
            "compare_config": {"required_aux_info": {GRAPH_STATUS: REPLAYED}},
        }
        self.comparer = OpenaiComparer(None, "", qr_info, Tracer(), False)
        self.query = self.comparer.format_query(qr_info["query"])

    def _response(self, aux_info):
        payload = copy.deepcopy(self.golden)
        payload["aux_info"] = aux_info
        return payload

    def _parse(self, payload):
        return self.comparer.format_result(
            self.comparer.curl_response_to_json(self.query, json.dumps(payload))
        )

    def _compare(self, expected_status, actual_payload):
        self.comparer.qr_info["compare_config"]["required_aux_info"] = {
            GRAPH_STATUS: expected_status
        }
        expected = self._parse(self.golden)
        self.assertIsNone(expected.aux_info)
        self.comparer.compare_result(expected, self._parse(actual_payload))

    def _assert_compare_failed(self, expected_status, actual_payload, diff_field):
        with self.assertRaises(SmokeException) as raised:
            self._compare(expected_status, actual_payload)
        self.assertEqual(raised.exception.error_status, QueryStatus.COMPARE_FAILED)
        self.assertIn("required aux_info", raised.exception.message)
        self.assertIn(diff_field, raised.exception.message)

    def test_graph_status_survives_json_and_pydantic_parsing(self):
        for status in (REPLAYED, FALLBACK):
            with self.subTest(status=status):
                result = self._parse(self._response({GRAPH_STATUS: status}))
                self.assertEqual(result.model_dump()["aux_info"][GRAPH_STATUS], status)

    def test_matching_required_status_is_accepted_without_golden_aux_info(self):
        for status in (REPLAYED, FALLBACK):
            with self.subTest(status=status):
                self._compare(status, self._response({GRAPH_STATUS: status}))

    def test_mismatched_required_status_is_rejected_without_golden_aux_info(self):
        for expected, actual in (
            (REPLAYED, FALLBACK),
            (FALLBACK, REPLAYED),
            (REPLAYED, "not_requested"),
            (FALLBACK, "not_requested"),
        ):
            with self.subTest(expected=expected, actual=actual):
                self._assert_compare_failed(
                    expected, self._response({GRAPH_STATUS: actual}), GRAPH_STATUS
                )

    def test_missing_required_status_is_rejected(self):
        for expected in (REPLAYED, FALLBACK):
            with self.subTest(expected=expected):
                self._assert_compare_failed(expected, self._response({}), GRAPH_STATUS)

    def test_missing_or_null_aux_info_is_rejected(self):
        for expected in (REPLAYED, FALLBACK):
            for actual in (self.golden, self._response(None)):
                with self.subTest(expected=expected, actual=actual):
                    self._assert_compare_failed(expected, actual, "missing")

    def test_legacy_golden_without_required_status_remains_compatible(self):
        for compare_config in ({}, {"required_aux_info": {}}):
            self.comparer.qr_info["compare_config"] = compare_config
            for status in (REPLAYED, FALLBACK):
                with self.subTest(compare_config=compare_config, actual_status=status):
                    self.comparer.compare_result(
                        self._parse(self.golden),
                        self._parse(self._response({GRAPH_STATUS: status})),
                    )

    def test_legacy_golden_without_compare_config_remains_compatible(self):
        del self.comparer.qr_info["compare_config"]
        self.comparer.compare_result(
            self._parse(self.golden),
            self._parse(self._response({GRAPH_STATUS: REPLAYED})),
        )

    def test_verified_draft_counter_is_ignored_only_when_absent_from_raw_golden(self):
        field = "speculative_verified_draft_tokens"
        self.comparer.qr_info["result"] = self._response({})
        expected = self._parse(self._response({}))
        actual = self._parse(self._response({field: 11}))
        diffs = []
        self.comparer._compare_aux_info(expected.aux_info, actual.aux_info, diffs)
        self.assertEqual(diffs, [])
        for value in (0, 11, -1):
            with self.subTest(value=value):
                self.comparer.qr_info["result"] = self._response({field: value})
                expected = self._parse(self._response({field: value}))
                matching = self._parse(self._response({field: value}))
                diffs = []
                self.comparer._compare_aux_info(
                    expected.aux_info, matching.aux_info, diffs
                )
                self.assertEqual(diffs, [])
                different = self._parse(self._response({field: value + 1}))
                self.comparer._compare_aux_info(
                    expected.aux_info, different.aux_info, diffs
                )
                self.assertTrue(any(field in item for item in diffs))

    def test_cache_timings_can_vary_for_the_same_response(self):
        expected = self._parse(self._response({}))
        for aux in (
            {
                "prefill_batch": {
                    "batch_id": 7,
                    "batch_size": 2,
                    "input_tokens": 81,
                    "hit_tokens": 8,
                    "compute_tokens": 73,
                    "actual_ms": 12.3,
                },
                "cache_timing": {"memory_cache_load_us": 123},
            },
            {
                "cache_timing": {"memory_cache_load_us": 123},
                "decode_cache_timing": {"local_cache_match_us": 2},
                "pd_cache_load_time_us": 189,
            },
        ):
            actual = self._parse(self._response(aux))
            diffs = []
            self.comparer._compare_aux_info(expected.aux_info, actual.aux_info, diffs)
            self.assertEqual(diffs, [])


if __name__ == "__main__":
    unittest.main()
