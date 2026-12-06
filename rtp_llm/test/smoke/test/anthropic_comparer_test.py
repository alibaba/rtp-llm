import json
import unittest

from smoke.anthropic_comparer import AnthropicComparer
from smoke.common_def import QueryStatus, SmokeException, Tracer


def _sse_bytes(events):
    lines = []
    for name, payload in events:
        lines.extend(
            [
                f"event: {name}".encode("utf-8"),
                f"data: {json.dumps(payload)}".encode("utf-8"),
                b"",
            ]
        )
    return lines


def _basic_golden(**overrides):
    data = {
        "id": "msg_golden_123",
        "type": "message",
        "role": "assistant",
        "model": "qwen2.5",
        "content": [{"type": "text", "text": "Paris"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 14, "output_tokens": 2, "cache_read_input_tokens": 0},
    }
    data.update(overrides)
    return data


def _make_comparer(qr_info, path="/v1/messages"):
    c = AnthropicComparer(None, path, qr_info, Tracer(), False)
    return c, c.format_query(qr_info["query"])


class AnthropicComparerTest(unittest.TestCase):
    def test_non_streaming_compare_model_stop_sequence_and_save_dump(self):
        golden = _basic_golden()
        qr_info = {
            "query": {
                "model": "qwen2.5",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "Capital of France?"}],
            },
            "result": golden,
        }
        comparer, query = _make_comparer(qr_info)
        actual = comparer.format_result(
            comparer.curl_response_to_json(
                query, json.dumps({**golden, "id": "msg_other_runtime_id"})
            )
        )
        expect = comparer.format_result(qr_info["result"])
        comparer.compare_result(expect, actual)

        saved = comparer._dump_result_for_save(actual)
        self.assertEqual(
            (
                saved["content"][0]["type"],
                "stop_sequence" in saved,
                saved["stop_sequence"],
            ),
            ("text", True, None),
        )

        for bad_override in (
            {"content": [{"type": "text", "text": "Lyon"}]},
            {"stop_sequence": "<STOP>"},
            {"model": "other-model"},
            {"stop_reason": "max_tokens"},
            {
                "usage": {
                    "input_tokens": 14,
                    "output_tokens": 99,
                    "cache_read_input_tokens": 0,
                }
            },
        ):
            with self.subTest(bad_override=bad_override):
                mismatch = comparer.format_result(
                    comparer.curl_response_to_json(
                        query, json.dumps(_basic_golden(**bad_override))
                    )
                )
                with self.assertRaises(SmokeException) as ctx:
                    comparer.compare_result(expect, mismatch)
                self.assertEqual(ctx.exception.error_status, QueryStatus.COMPARE_FAILED)

    def test_compare_config_options_and_error_responses(self):
        qr_info = {
            "query": {
                "model": "qwen2.5",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "JSON"}],
            },
            "compare_config": {
                "skip_choices": True,
                "skip_usage": True,
                "expected_stop_reason": "stop_sequence",
                "expected_stop_sequence": "<STOP>",
                "required_substrings": ['"ok": true'],
                "forbidden_substrings": ["FORBIDDEN"],
                "require_json_object_content": True,
                "expected_json": {"ok": True},
            },
            "result": {},
        }
        comparer, query = _make_comparer(qr_info)
        expect = comparer.format_result(qr_info["result"])
        good = comparer.format_result(
            comparer.curl_response_to_json(
                query,
                json.dumps(
                    _basic_golden(
                        content=[{"type": "text", "text": '{"ok": true}'}],
                        stop_reason="stop_sequence",
                        stop_sequence="<STOP>",
                        usage={"input_tokens": 99, "output_tokens": 99},
                    )
                ),
            )
        )
        comparer.compare_result(expect, good)

        empty = comparer.format_result(
            comparer.curl_response_to_json(
                query,
                json.dumps(
                    _basic_golden(
                        content=[{"type": "text", "text": "   "}],
                        stop_reason="stop_sequence",
                        stop_sequence="<STOP>",
                    )
                ),
            )
        )
        with self.assertRaises(SmokeException):
            comparer.compare_result(expect, empty)

        err_qr = {
            "expected_status_code": 400,
            "query": {
                "model": "qwen2.5",
                "max_tokens": 8,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
            "result": {
                "type": "error",
                "error": {"type": "invalid_request_error", "message": "bad input"},
            },
        }
        err_cmp, err_query = _make_comparer(err_qr)
        err_actual = err_cmp.format_result(
            err_cmp.curl_response_to_json(err_query, json.dumps(err_qr["result"]))
        )
        err_cmp.compare_result(err_cmp.format_result(err_qr["result"]), err_actual)

    def test_streaming_sse_reconstruction_and_strict_validation(self):
        events = [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_live",
                        "type": "message",
                        "role": "assistant",
                        "model": "qwen3",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": 20,
                            "output_tokens": 0,
                            "cache_read_input_tokens": 4,
                        },
                    },
                },
            ),
            ("ping", {"type": "ping"}),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "thinking", "thinking": ""},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": "Step 1"},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "signature_delta", "signature": ""},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "text_delta", "text": "Checking"},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 1}),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 2,
                    "content_block": {
                        "type": "tool_use",
                        "id": "toolu_999",
                        "name": "weather",
                        "input": {},
                    },
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 2,
                    "delta": {"type": "input_json_delta", "partial_json": '{"city": '},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 2,
                    "delta": {"type": "input_json_delta", "partial_json": '"Paris"}'},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 2}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                    "usage": {"output_tokens": 11},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
        golden = _basic_golden(
            id="msg_smoke",
            model="qwen3",
            stop_reason="tool_use",
            usage={
                "input_tokens": 20,
                "output_tokens": 11,
                "cache_read_input_tokens": 4,
            },
            content=[
                {"type": "thinking", "thinking": "Step 1", "signature": ""},
                {"type": "text", "text": "Checking"},
                {
                    "type": "tool_use",
                    "id": "toolu_other",
                    "name": "weather",
                    "input": {"city": "Paris"},
                },
            ],
        )
        qr_info = {
            "query": {
                "model": "qwen3",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "Weather?"}],
            },
            "result": golden,
        }
        comparer, query = _make_comparer(qr_info)
        comparer.compare_result(
            comparer.format_result(golden),
            comparer.format_result(
                comparer.curl_response_to_json(query, _sse_bytes(events))
            ),
        )

    def test_streaming_rejects_malformed_lines_and_protocol_violations(self):
        comparer, query = _make_comparer(
            {
                "query": {
                    "max_tokens": 8,
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
                "result": {},
            }
        )
        for raw_bad in (
            [b"not-an-sse-line"],
            [b"event: message_start", b"event: ping", b"data: {}"],
        ):
            with self.assertRaises(ValueError):
                comparer.curl_response_to_json(query, raw_bad)

        mk_start = lambda out_tok=0: (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "m",
                    "type": "message",
                    "role": "assistant",
                    "model": "q",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 5, "output_tokens": out_tok},
                },
            },
        )
        start_ev = mk_start(0)
        cb_start = (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        )
        msg_delta = lambda n=1: (
            "message_delta",
            {"type": "message_delta", "delta": {}, "usage": {"output_tokens": n}},
        )
        msg_stop = ("message_stop", {"type": "message_stop"})
        bad_streams = [
            (ValueError, [cb_start]),
            (ValueError, [mk_start(3), msg_delta(1), msg_stop]),
            (
                ValueError,
                [
                    start_ev,
                    cb_start,
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "text_delta"},
                        },
                    ),
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    msg_delta(1),
                    msg_stop,
                ],
            ),
            (ValueError, [start_ev, msg_delta(1), msg_delta(2), msg_stop]),
            (
                SmokeException,
                [
                    start_ev,
                    (
                        "error",
                        {
                            "type": "error",
                            "error": {"type": "api_error", "message": "failed"},
                        },
                    ),
                ],
            ),
        ]
        for exc_cls, bad_events in bad_streams:
            with self.subTest(bad_events=bad_events[0][0]), self.assertRaises(exc_cls):
                comparer.curl_response_to_json(query, _sse_bytes(bad_events))

    def test_count_tokens_compare_with_query_params(self):
        qr_info = {
            "query": {
                "model": "qwen2.5",
                "messages": [{"role": "user", "content": "hello"}],
            },
            "result": {"input_tokens": 15},
        }
        comparer, query = _make_comparer(
            qr_info, path="/v1/messages/count_tokens?beta=1"
        )
        self.assertTrue(comparer.is_count_tokens)
        comparer.compare_result(
            comparer.format_result(qr_info["result"]),
            comparer.format_result(
                comparer.curl_response_to_json(query, '{"input_tokens": 15}')
            ),
        )


if __name__ == "__main__":
    unittest.main()
