import copy
import json
import unittest

from smoke.common_def import QueryStatus, SmokeException, Tracer
from smoke.openai_comparer import OpenaiComparer

from rtp_llm.config.generate_config import RoleAddr
from rtp_llm.utils.base_model_datatypes import AuxInfo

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

    def test_missing_or_null_required_aux_info_is_rejected(self):
        for expected in (REPLAYED, FALLBACK):
            for actual, field in (
                (self._response({}), GRAPH_STATUS),
                (self.golden, "missing"),
                (self._response(None), "missing"),
            ):
                with self.subTest(expected=expected, actual=actual):
                    self._assert_compare_failed(expected, actual, field)

    def test_legacy_golden_without_required_status_remains_compatible(self):
        for compare_config in (None, {}, {"required_aux_info": {}}):
            if compare_config is None:
                self.comparer.qr_info.pop("compare_config", None)
            else:
                self.comparer.qr_info["compare_config"] = compare_config
            for status in (REPLAYED, FALLBACK):
                with self.subTest(compare_config=compare_config, actual_status=status):
                    self.comparer.compare_result(
                        self._parse(self.golden),
                        self._parse(self._response({GRAPH_STATUS: status})),
                    )

    def test_aux_step_and_address_differences_are_checked_by_default(self):
        expected = AuxInfo(
            step_output_len=1,
            role_addrs=[RoleAddr(role="DECODE", ip="192.0.2.1", http_port=80, grpc_port=81)],
        )
        actual = AuxInfo(
            step_output_len=2,
            role_addrs=[RoleAddr(role="DECODE", ip="192.0.2.2", http_port=80, grpc_port=81)],
        )
        for config in (
            {},
            {"ignore_aux_info_fields": ["step_output_len", "role_addrs.ip"]},
            {},
        ):
            with self.subTest(config=config):
                self.comparer.qr_info["compare_config"] = config
                diffs = []
                self.comparer._compare_aux_info(expected, actual, diffs)
                if config:
                    self.assertEqual(diffs, [])
                else:
                    self.assertTrue(any("step_output_len" in diff for diff in diffs))
                    self.assertTrue(any("role_addrs" in diff for diff in diffs))

    def test_actual_reuse_len_in_legacy_and_explicit_goldens(self):
        for golden_aux, reported, should_pass in (
            ({"reuse_len": 128}, 128, True),
            ({"reuse_len": 128}, 0, False),
            ({"reuse_len": 96, "writeback_first_use_len": 32}, 128, True),
            ({"reuse_len": 128, "actual_reuse_len": 0}, 128, False),
        ):
            with self.subTest(golden_aux=golden_aux, reported=reported):
                golden = self._response(golden_aux)
                self.comparer.qr_info["result"] = golden
                self.comparer.qr_info.pop("compare_config", None)
                expected = self._parse(golden)
                actual = self._parse(self._response({**golden_aux, "actual_reuse_len": reported}))
                if should_pass:
                    self.comparer.compare_result(expected, actual)
                else:
                    with self.assertRaises(SmokeException) as raised:
                        self.comparer.compare_result(expected, actual)
                    self.assertIn("aux_info.actual_reuse_len", raised.exception.message)

    def test_query_aux_exceptions_do_not_hide_cache_reuse_differences(self):
        self.comparer.qr_info["compare_config"] = {
            "ignore_aux_info_fields": ["step_output_len", "role_addrs.ip"]
        }
        diffs = []
        self.comparer._compare_aux_info(AuxInfo(reuse_len=0), AuxInfo(reuse_len=8), diffs)
        self.assertTrue(any("reuse_len" in diff for diff in diffs))


class OpenaiComparerMinimumAuxInfoTest(unittest.TestCase):
    def setUp(self):
        self.golden = {
            "id": "chat-test",
            "object": "chat.completion",
            "created": 0,
            "model": "test",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "OK"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        self.qr_info = {
            "grammar_constraint_only": True,
            "query": {
                "messages": [{"role": "user", "content": "test"}],
                "response_format": {"type": "regex", "pattern": "OK"},
                "stream": False,
            },
            "result": self.golden,
            "compare_config": {"minimum_aux_info": {"input_len": 8}},
        }
        self.comparer = OpenaiComparer(None, "", self.qr_info, Tracer(), False)
        self.query = self.comparer.format_query(self.qr_info["query"])

    def _parse(self, aux_info):
        payload = copy.deepcopy(self.golden)
        payload["aux_info"] = aux_info
        return self.comparer.format_result(
            self.comparer.curl_response_to_json(self.query, json.dumps(payload))
        )

    def test_grammar_only_honors_minimum_aux_info(self):
        expected = self._parse(None)
        self.comparer.compare_result(expected, self._parse({"input_len": 8}))

        for aux_info in (None, {}, {"input_len": 7}):
            with self.subTest(aux_info=aux_info):
                with self.assertRaises(SmokeException) as raised:
                    self.comparer.compare_result(expected, self._parse(aux_info))
                self.assertEqual(
                    raised.exception.error_status, QueryStatus.COMPARE_FAILED
                )
                self.assertIn("minimum aux_info", raised.exception.message)

    def test_streaming_curl_response_skips_done_sentinel(self):
        qr_info = copy.deepcopy(self.qr_info)
        qr_info["query"]["stream"] = True
        comparer = OpenaiComparer(None, "", qr_info, Tracer(), False)
        query = comparer.format_query(qr_info["query"])
        chunk1 = {
            "id": "chat-stream",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test",
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": "O"}, "finish_reason": None}
            ],
        }
        chunk2 = {
            "id": "chat-stream",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test",
            "choices": [
                {"index": 0, "delta": {"content": "K"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        }
        stream_lines = [
            f"data: {json.dumps(chunk1)}".encode("utf-8"),
            b"",
            f"data: {json.dumps(chunk2)}".encode("utf-8"),
            b"",
            b"data: [DONE]",
        ]
        parsed = comparer.curl_response_to_json(query, stream_lines)
        self.assertEqual(parsed["choices"][0]["delta"]["content"], "OK")
        self.assertEqual(parsed["choices"][0]["finish_reason"], "stop")
        self.assertEqual(parsed["usage"]["completion_tokens"], 2)


if __name__ == "__main__":
    unittest.main()
