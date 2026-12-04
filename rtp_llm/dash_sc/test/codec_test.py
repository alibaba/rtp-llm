"""Unit tests for ``rtp_llm.dash_sc.codec`` (request parsing + response builders)."""

from __future__ import annotations

import json
import struct
from unittest import TestCase, main
from unittest.mock import patch

import torch

from rtp_llm.config.generate_config import GenerateConfig
from rtp_llm.dash_sc import codec
from rtp_llm.dash_sc.client import build_model_infer_request
from rtp_llm.dash_sc.codec import (
    DASH_ERROR_ABORT,
    DASH_ERROR_CAPACITY,
    DASH_ERROR_TIMEOUT,
    DashErrorSpec,
    DashScInputIdsError,
    DashScParameterError,
    DashScRequestControls,
    LLMFinishReason,
    MultimodalPart,
    ParsedInputIds,
    SamplingParams,
    StreamResponseBuilder,
    build_dash_error_response,
    is_logging_consent_allowed,
    parse_dash_sc_grpc_request,
    parse_input_ids_from_request,
    parse_multimodal_parts_from_request,
    parse_request_controls,
    parse_sampling_params,
    prepend_to_generated_ids_tensor,
)
from rtp_llm.dash_sc.inference.servicer import _make_generate_input, stream_log_tag
from rtp_llm.dash_sc.proto import predict_v2_pb2
from rtp_llm.server.request_headers import dashscope_greennet_metadata
from rtp_llm.utils.base_model_datatypes import (
    AuxInfo,
    GenerateOutput,
    GenerateOutputs,
    MMUrlType,
)


def _unpack_int32_le(raw: bytes) -> list[int]:
    return list(struct.unpack("<%di" % (len(raw) // 4), raw))


def _unpack_int64_le(raw: bytes) -> list[int]:
    return [int(x) for x in struct.unpack("<%dq" % (len(raw) // 8), raw)]


class LoggingConsentTest(TestCase):
    def test_consent_rules(self) -> None:
        external = "X-DashScope-LoggingConsent"
        inner = "X-DashScope-Inner-LoggingConsent"
        cases = [
            ({}, True),
            ({external: "all"}, True),
            ({inner: "ALL"}, True),
            ({external: "aLl", inner.lower(): "All"}, True),
            ({external: None, inner: None}, True),
            ({external: "all", inner: "none"}, False),
            ({external: "none", inner: "all"}, False),
        ]
        for name in (external, inner):
            for value in (
                "none",
                "input",
                "output",
                "",
                "unknown",
                "null",
                "None",
                " all ",
            ):
                cases.append(({name: value}, False))
        for headers, allowed in cases:
            with self.subTest(headers=headers):
                self.assertEqual(is_logging_consent_allowed(headers.items()), allowed)

    def test_request_parser_resolves_consent_once(self) -> None:
        for attributes, metadata, allowed in (
            ({}, (), True),
            (
                {
                    "X-DashScope-LoggingConsent": "ALL",
                    "x-dashscope-inner-loggingconsent": "all",
                },
                (("x-dashscope-inner-loggingconsent", "ALL"),),
                True,
            ),
            (
                {
                    "X-DashScope-LoggingConsent": "all",
                    "X-DashScope-Inner-LoggingConsent": "none",
                },
                (("x-dashscope-inner-loggingconsent", "all"),),
                False,
            ),
            (
                {
                    "X-DashScope-LoggingConsent": "none",
                    "X-DashScope-Inner-LoggingConsent": "all",
                },
                (),
                False,
            ),
            ({"X-DashScope-Inner-LoggingConsent": None}, (), True),
            (
                {"X-DashScope-LoggingConsent": "all"},
                (("x-dashscope-inner-loggingconsent", "none"),),
                False,
            ),
            ({}, (("x-dashscope-loggingconsent", "none"),), False),
            (
                {},
                (
                    ("x-dashscope-loggingconsent", "output"),
                    ("x-dashscope-loggingconsent", "all"),
                ),
                False,
            ),
        ):
            with self.subTest(attributes=attributes, metadata=metadata):
                request = build_model_infer_request(
                    request_id="consent",
                    model_name="default",
                    input_ids=[1, 2],
                    sampling=SamplingParams(max_new_tokens=2),
                )
                request.parameters["ds_header_attributes"].string_param = json.dumps(
                    {**attributes, "X-DashScope-Inner-Timeout": "3"}
                )
                with patch.object(
                    codec,
                    "parse_ds_header_attributes",
                    wraps=codec.parse_ds_header_attributes,
                ) as parse_headers, patch.object(
                    codec,
                    "is_logging_consent_allowed",
                    wraps=codec.is_logging_consent_allowed,
                ) as check_consent, patch.object(
                    codec,
                    "parse_sampling_params",
                    wraps=codec.parse_sampling_params,
                ) as parse_sampling, patch.object(
                    codec,
                    "parse_request_controls",
                    wraps=codec.parse_request_controls,
                ) as parse_controls:
                    _, _, controls = parse_dash_sc_grpc_request(
                        request, invocation_metadata=metadata
                    )
                self.assertEqual(controls.log_input_output, allowed)
                self.assertEqual(controls.timeout_ms, 3000)
                parse_headers.assert_called_once()
                check_consent.assert_called_once()
                parse_controls.assert_called_once()
                parse_sampling.assert_called_once()
                self.assertIs(
                    parse_sampling.call_args.args[1], parse_controls.call_args.args[1]
                )

    def test_sampling_errors_keep_precedence_over_invalid_controls(self) -> None:
        for timeout in (float("inf"), float("nan")):
            with self.subTest(timeout=timeout):
                request = build_model_infer_request(
                    request_id="consent",
                    model_name="default",
                    input_ids=[1, 2],
                    sampling=SamplingParams(max_new_tokens=2),
                )
                request.parameters["ds_header_attributes"].string_param = json.dumps(
                    {"x-dashscope-inner-timeout": timeout}
                )
                request.parameters["response_format"].string_param = "{"
                with self.assertRaisesRegex(
                    DashScParameterError, "invalid response_format"
                ):
                    parse_dash_sc_grpc_request(request)


def _tool_call_structural_tag() -> dict:
    return {
        "format": {
            "type": "triggered_tags",
            "triggers": ["<｜DSML｜invoke"],
            "tags": [
                {
                    "type": "tag",
                    "begin": '<｜DSML｜invoke name="get_weather">',
                    "content": {
                        "type": "json_schema",
                        "json_schema": {"type": "object"},
                    },
                    "end": "</｜DSML｜invoke>",
                }
            ],
        }
    }


def _dashscope_sequence_tool_call_structural_tag() -> dict:
    return {
        "format": {
            "type": "sequence",
            "elements": [
                {"type": "const_string", "value": "<｜DSML｜tool_calls>\n"},
                {
                    "type": "tags_with_separator",
                    "tags": [
                        {
                            "type": "tag",
                            "begin": '<｜DSML｜invoke name="get_weather">',
                            "content": {
                                "type": "json_schema",
                                "json_schema": {"type": "object"},
                            },
                            "end": "</｜DSML｜invoke>",
                        }
                    ],
                    "separator": "\n",
                    "at_least_one": True,
                    "stop_after_first": True,
                },
                {"type": "const_string", "value": "\n</｜DSML｜tool_calls>"},
            ],
        }
    }


def _dashscope_sequence_as_tag_structural_tag() -> dict:
    tag = _dashscope_sequence_tool_call_structural_tag()
    begin, content, end = tag["format"]["elements"]
    return {
        "format": {
            "type": "tag",
            "begin": begin["value"],
            "content": content,
            "end": end["value"],
        }
    }


def _add_tensor(
    req: predict_v2_pb2.ModelInferRequest,
    name: str,
    datatype: str,
    shape: list[int],
    raw: bytes,
) -> None:
    inp = req.inputs.add()
    inp.name = name
    inp.datatype = datatype
    inp.shape[:] = shape
    req.raw_input_contents.append(raw)


class DashScGrpcRequestTest(TestCase):
    def test_parse_input_ids_int32(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        raw = struct.pack("<3i", 10, 20, 30)
        _add_tensor(req, "input_ids", "INT32", [3], raw)
        self.assertEqual(parse_input_ids_from_request(req), [10, 20, 30])

    def test_parse_input_ids_int64(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        raw = struct.pack("<2q", 7, -1)
        _add_tensor(req, "input_ids", "INT64", [2], raw)
        self.assertEqual(parse_input_ids_from_request(req), [7, -1])

    def test_parse_input_ids_missing_tensor(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        self.assertIsNone(parse_input_ids_from_request(req))

    def test_parse_input_ids_raw_index_mismatch(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        inp = req.inputs.add()
        inp.name = "input_ids"
        inp.datatype = "INT32"
        inp.shape.append(1)
        self.assertIsNone(parse_input_ids_from_request(req))

    def test_parse_input_ids_bad_length(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        _add_tensor(req, "input_ids", "INT32", [2], b"\x01\x02\x03")
        self.assertIsNone(parse_input_ids_from_request(req))

    def test_parse_sampling_defaults(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        sp = parse_sampling_params(req)
        self.assertIsInstance(sp, SamplingParams)
        self.assertEqual(sp.max_new_tokens, 32000)
        self.assertEqual(sp.top_k, 0)
        self.assertEqual(sp.top_p, 1.0)
        self.assertEqual(sp.stop_words_list, ())

    def test_parse_sampling_scalars(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        _add_tensor(req, "max_new_tokens", "INT32", [1], struct.pack("<i", 128))
        _add_tensor(req, "num_return_sequences", "INT32", [1], struct.pack("<i", 2))
        _add_tensor(req, "top_p", "FP32", [1], struct.pack("<f", 0.9))
        _add_tensor(req, "top_k", "INT32", [1], struct.pack("<i", 50))
        _add_tensor(req, "temperature", "FP32", [1], struct.pack("<f", 0.7))
        _add_tensor(req, "min_new_tokens", "INT32", [1], struct.pack("<i", 3))
        _add_tensor(req, "seed", "INT64", [1], struct.pack("<q", 999))
        _add_tensor(req, "repetition_penalty", "FP32", [1], struct.pack("<f", 1.1))
        _add_tensor(req, "frequency_penalty", "FP32", [1], struct.pack("<f", 0.2))
        _add_tensor(req, "presence_penalty", "FP32", [1], struct.pack("<f", 0.3))
        sp = parse_sampling_params(req)
        self.assertEqual(sp.max_new_tokens, 128)
        self.assertEqual(sp.num_return_sequences, 2)
        self.assertAlmostEqual(sp.top_p, 0.9)
        self.assertEqual(sp.top_k, 50)
        self.assertAlmostEqual(sp.temperature, 0.7)
        self.assertEqual(sp.min_new_tokens, 3)
        self.assertEqual(sp.random_seed, 999)
        self.assertAlmostEqual(sp.repetition_penalty, 1.1)
        self.assertAlmostEqual(sp.frequency_penalty, 0.2)
        self.assertAlmostEqual(sp.presence_penalty, 0.3)

    def test_parse_sampling_dashscope_aliases(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        _add_tensor(req, "n", "INT32", [1], struct.pack("<i", 1))
        _add_tensor(req, "min_length", "INT32", [1], struct.pack("<i", 2))
        sp = parse_sampling_params(req)
        self.assertEqual(sp.num_return_sequences, 1)
        self.assertEqual(sp.min_new_tokens, 2)

    def test_nested_gateway_logprobs_reach_generate_config(self) -> None:
        for options, expected_k, enabled in (
            ({"logprobs": True, "top_logprobs": 5}, 5, True),
            ({"logprobs": True}, 0, True),
            ({"logprobs": False, "top_logprobs": 0}, 0, False),
            ({}, 0, False),
        ):
            with self.subTest(options=options):
                request = predict_v2_pb2.ModelInferRequest()
                _add_tensor(request, "input_ids", "INT32", [1, 1], struct.pack("<i", 7))
                request.parameters["ds_header_attributes"].string_param = json.dumps(
                    {
                        "body": {
                            "parameters": {
                                "enable_thinking": True,
                                "max_tokens": 64,
                                "temperature": 0,
                                "top_p": 1,
                                "stream": True,
                                "stream_options": {"include_usage": True},
                                **options,
                            }
                        }
                    }
                )
                _, sampling, controls = parse_dash_sc_grpc_request(request)
                config = sampling.to_generate_config(request_controls=controls)
                self.assertTrue(controls.enable_thinking)
                self.assertEqual(config.return_logprobs, enabled)
                self.assertEqual(config.top_logprobs, expected_k)
                self.assertEqual(config.logprobs_include_reasoning, enabled)

    def test_gateway_payload_logprobs_and_fanout(self) -> None:
        for enabled, n in ((True, 1), (True, 2), (False, 2)):
            with self.subTest(enabled=enabled, n=n):
                request = predict_v2_pb2.ModelInferRequest()
                request.parameters["payload"].string_param = json.dumps(
                    {
                        "parameters": {
                            "logprobs": enabled,
                            "top_logprobs": 5 if enabled else 0,
                            "n": n,
                        }
                    }
                )
                if enabled and n > 1:
                    with self.assertRaises(DashScParameterError):
                        parse_sampling_params(request)
                else:
                    config = parse_sampling_params(request).to_generate_config()
                    self.assertEqual(config.return_logprobs, enabled)
                    self.assertEqual(config.top_logprobs, 5 if enabled else 0)
                    self.assertEqual(config.num_return_sequences, 1 if enabled else 0)

    def test_client_round_trip_preserves_logprobs(self) -> None:
        sampling = SamplingParams(return_logprobs=True, top_logprobs=5)
        request = build_model_infer_request(
            request_id="logprobs",
            model_name="model",
            input_ids=[7],
            sampling=sampling,
        )
        self.assertEqual(parse_sampling_params(request), sampling)

    def test_logprobs_wire_controls_and_validation(self) -> None:
        request = predict_v2_pb2.ModelInferRequest()
        _add_tensor(request, "logprobs", "BOOL", [1, 1], bytes([1]))
        _add_tensor(request, "top_logprobs", "INT32", [1, 1], struct.pack("<i", 5))
        config = parse_sampling_params(request).to_generate_config()
        self.assertTrue(config.return_logprobs)
        self.assertEqual(config.top_logprobs, 5)

        for enabled, count in ((False, 1), (True, -1), (True, 21)):
            with self.subTest(enabled=enabled, count=count):
                request = predict_v2_pb2.ModelInferRequest()
                request.parameters["return_logprobs"].bool_param = enabled
                request.parameters["top_logprobs"].int64_param = count
                with self.assertRaises(DashScParameterError):
                    parse_sampling_params(request)

    def test_parse_sampling_response_format_parameters(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["response_format"].string_param = json.dumps(
            {"type": "json_object"}
        )
        sp = parse_sampling_params(req)
        self.assertEqual(json.loads(sp.response_format), {"type": "json_object"})
        self.assertEqual(
            sp.to_generate_config().response_format.model_dump(exclude_none=True),
            {"type": "json_object"},
        )

        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["json_format"].bool_param = True
        config = parse_sampling_params(req).to_generate_config()
        self.assertEqual(config.response_format.type, "json_object")
        config.finalize_response_format()
        self.assertEqual(
            config.json_schema, {"anyOf": [{"type": "object"}, {"type": "array"}]}
        )

    def test_build_model_infer_request_carries_response_format(self) -> None:
        req = build_model_infer_request(
            request_id="test",
            model_name="default",
            input_ids=[1, 2, 3],
            sampling=SamplingParams(
                max_new_tokens=16,
                response_format=json.dumps({"type": "json_object"}),
            ),
        )

        sp = parse_sampling_params(req)

        self.assertEqual(json.loads(sp.response_format), {"type": "json_object"})
        self.assertEqual(
            sp.to_generate_config().response_format.model_dump(exclude_none=True),
            {"type": "json_object"},
        )

    def test_build_model_infer_request_carries_structural_tag_response_format(
        self,
    ) -> None:
        response_format = {
            "type": "structural_tag",
            "format": _dashscope_sequence_tool_call_structural_tag()["format"],
        }
        normalized_response_format = {
            "type": "structural_tag",
            "format": _dashscope_sequence_as_tag_structural_tag()["format"],
        }
        req = build_model_infer_request(
            request_id="test",
            model_name="default",
            input_ids=[1, 2, 3],
            sampling=SamplingParams(
                max_new_tokens=16,
                response_format=json.dumps(response_format, ensure_ascii=False),
            ),
        )

        sp = parse_sampling_params(req)
        config = sp.to_generate_config()

        self.assertIsNone(sp.response_format)
        self.assertIsNone(config.response_format)
        self.assertEqual(
            json.loads(sp.structural_tag),
            {"format": normalized_response_format["format"]},
        )
        self.assertEqual(
            config.structural_tag,
            {"format": normalized_response_format["format"]},
        )

    def test_parse_sampling_response_format_array_compat(self) -> None:
        cases = [
            [{"type": "json_object"}, {"type": "json_schema", "json_schema": {}}],
            [json.dumps({"type": "json_object"})],
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                req = predict_v2_pb2.ModelInferRequest()
                req.parameters["response_format"].string_param = json.dumps(payload)
                sp = parse_sampling_params(req)
                self.assertEqual(
                    json.loads(sp.response_format), {"type": "json_object"}
                )

    def test_parse_sampling_bad_response_format_json_is_rejected(self) -> None:
        cases = [
            "not-json",
            json.dumps(["not-json"], ensure_ascii=False),
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                req = predict_v2_pb2.ModelInferRequest()
                req.parameters["response_format"].string_param = payload

                with self.assertRaisesRegex(DashScParameterError, "response_format"):
                    parse_sampling_params(req)

    def _assert_guided_json_response_format(self, response_format, schema) -> None:
        self.assertEqual(
            json.loads(response_format),
            {"type": "json_schema", "json_schema": {"schema": schema}},
        )

    def test_parse_sampling_guided_json_list_sets_response_format_json_schema(
        self,
    ) -> None:
        schema = {
            "type": "object",
            "properties": {
                "人物": {"type": "array", "items": {"type": "string"}},
                "其他实体": {
                    "type": "array",
                    "items": {"type": "string"},
                    "enum": ["我国", "社会主义事业", "两个文明建设"],
                },
            },
            "required": ["人物", "其他实体"],
        }
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["guided_json"].string_param = json.dumps(
            [schema], ensure_ascii=False
        )

        sp = parse_sampling_params(req)
        config = sp.to_generate_config()

        self._assert_guided_json_response_format(sp.response_format, schema)
        self.assertEqual(config.response_format.json_schema.schema_, schema)
        self.assertIsNone(config.json_schema)

    def test_parse_sampling_guided_json_list_string_sets_response_format_json_schema(
        self,
    ) -> None:
        schema = {
            "type": "object",
            "properties": {"地点": {"type": "array", "items": {"type": "string"}}},
            "required": ["地点"],
        }
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["guided_json"].string_param = json.dumps(
            [json.dumps(schema, ensure_ascii=False)], ensure_ascii=False
        )

        sp = parse_sampling_params(req)
        config = sp.to_generate_config()

        self._assert_guided_json_response_format(sp.response_format, schema)
        self.assertEqual(config.response_format.json_schema.schema_, schema)
        self.assertIsNone(config.json_schema)

    def test_parse_sampling_guided_json_overrides_response_format(self) -> None:
        schema = {"type": "array", "items": {"type": "string"}}
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["response_format"].string_param = json.dumps(
            {"type": "json_object"}
        )
        req.parameters["guided_json"].string_param = json.dumps([schema])

        sp = parse_sampling_params(req)
        config = sp.to_generate_config()

        self._assert_guided_json_response_format(sp.response_format, schema)
        self.assertEqual(config.response_format.json_schema.schema_, schema)
        self.assertIsNone(config.json_schema)

    def test_parse_sampling_guided_json_from_nested_dash_parameters(self) -> None:
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["ds_header_attributes"].string_param = json.dumps(
            {"parameters": {"guided_json": [schema]}}
        )

        sp = parse_sampling_params(req)
        config = sp.to_generate_config()

        self._assert_guided_json_response_format(sp.response_format, schema)
        self.assertEqual(config.response_format.json_schema.schema_, schema)
        self.assertIsNone(config.json_schema)

    def test_parse_sampling_response_format_from_nested_dash_parameters(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["ds_header_attributes"].string_param = json.dumps(
            {
                "parameters": {
                    "response_format": [{"type": "json_object"}],
                    "enable_thinking": False,
                }
            }
        )

        sp = parse_sampling_params(req)
        op = parse_request_controls(req)

        self.assertEqual(json.loads(sp.response_format), {"type": "json_object"})
        self.assertIs(op.enable_thinking, False)

    def test_build_model_infer_request_preserves_json_controls(self) -> None:
        req = build_model_infer_request(
            request_id="r-json",
            model_name="m",
            input_ids=[1, 2, 3],
            sampling=SamplingParams(
                response_format='{"type":"json_object"}',
                json_format=True,
            ),
            enable_thinking=False,
            force_sp_accept=True,
        )

        sp = parse_sampling_params(req)
        op = parse_request_controls(req)

        self.assertEqual(json.loads(sp.response_format), {"type": "json_object"})
        self.assertTrue(sp.json_format)
        self.assertIs(op.enable_thinking, False)
        self.assertTrue(op.force_sp_accept)

    def test_parse_sampling_tool_call_structural_tag_parameter(self) -> None:
        tag = _tool_call_structural_tag()
        for response_format in (None, {"type": "text"}):
            with self.subTest(response_format=response_format):
                req = predict_v2_pb2.ModelInferRequest()
                req.parameters["tool_call_structural_tag"].string_param = json.dumps(
                    tag, ensure_ascii=False
                )
                if response_format is not None:
                    req.parameters["response_format"].string_param = json.dumps(
                        response_format
                    )

                sp = parse_sampling_params(req)
                config = sp.to_generate_config()

                self.assertEqual(json.loads(sp.structural_tag), tag)
                self.assertEqual(config.structural_tag, tag)
                self.assertIsNone(config.response_format)
                config.finalize_response_format()
                self.assertEqual(
                    config.structural_tag, {"type": "structural_tag", **tag}
                )

    def test_parse_sampling_normalizes_dashscope_sequence_structural_tag(self) -> None:
        tag = _dashscope_sequence_tool_call_structural_tag()
        normalized = _dashscope_sequence_as_tag_structural_tag()
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["tool_call_structural_tag"].string_param = json.dumps(
            tag, ensure_ascii=False
        )

        sp = parse_sampling_params(req)

        self.assertEqual(json.loads(sp.structural_tag), normalized)
        self.assertEqual(sp.to_generate_config().structural_tag, normalized)

    def test_parse_sampling_tool_call_structural_tag_unwraps_dashscope_list(
        self,
    ) -> None:
        tag = _tool_call_structural_tag()
        ignored = {
            "format": {
                "type": "triggered_tags",
                "triggers": ["<ignored>"],
                "tags": [
                    {
                        "type": "tag",
                        "begin": "<ignored>",
                        "end": "</ignored>",
                    }
                ],
            }
        }
        cases = [
            {
                "tool_call_structural_tag": json.dumps(
                    [json.dumps(tag, ensure_ascii=False)], ensure_ascii=False
                )
            },
            {
                "tool_call_structural_tag": json.dumps(
                    [tag, ignored], ensure_ascii=False
                )
            },
            {
                "ds_header_attributes": json.dumps(
                    {
                        "parameters": {
                            "tool_call_structural_tag": [
                                json.dumps(tag, ensure_ascii=False)
                            ]
                        }
                    },
                    ensure_ascii=False,
                )
            },
        ]

        for params in cases:
            with self.subTest(params=tuple(params)):
                req = predict_v2_pb2.ModelInferRequest()
                for name, value in params.items():
                    req.parameters[name].string_param = value

                sp = parse_sampling_params(req)

                self.assertEqual(json.loads(sp.structural_tag), tag)

    def test_parse_sampling_empty_tool_call_structural_tag_list_is_ignored(
        self,
    ) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["tool_call_structural_tag"].string_param = "[]"

        sp = parse_sampling_params(req)

        self.assertIsNone(sp.structural_tag)

    def test_parse_sampling_bad_tool_call_structural_tag_json_is_rejected(
        self,
    ) -> None:
        cases = [
            "not-json",
            json.dumps(["not-json"], ensure_ascii=False),
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                req = predict_v2_pb2.ModelInferRequest()
                req.parameters["tool_call_structural_tag"].string_param = payload

                with self.assertRaisesRegex(
                    DashScParameterError, "tool_call_structural_tag"
                ):
                    parse_sampling_params(req)

    def test_parse_sampling_structural_tag_top_level_shape_validation(
        self,
    ) -> None:
        cases = [
            {},
            {"foo": "bar"},
            {"structures": []},
        ]
        for tag in cases:
            with self.subTest(tag=tag):
                req = predict_v2_pb2.ModelInferRequest()
                req.parameters["tool_call_structural_tag"].string_param = json.dumps(
                    tag, ensure_ascii=False
                )

                with self.assertRaisesRegex(
                    DashScParameterError, "invalid tool_call_structural_tag"
                ):
                    parse_sampling_params(req)

    def test_parse_sampling_structural_tag_alias_and_nested_dash_parameters(
        self,
    ) -> None:
        tag = {
            "format": {
                "type": "triggered_tags",
                "triggers": ["<tool_call>"],
                "tags": [
                    {
                        "type": "tag",
                        "begin": "<tool_call>",
                        "content": {"type": "json_schema", "json_schema": {}},
                        "end": "</tool_call>",
                    }
                ],
            }
        }
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["ds_header_attributes"].string_param = json.dumps(
            {"parameters": {"structural_tag": tag}}, ensure_ascii=False
        )

        sp = parse_sampling_params(req)
        self.assertEqual(json.loads(sp.structural_tag), tag)

        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["structural_tag"].string_param = json.dumps(
            tag, ensure_ascii=False
        )
        sp = parse_sampling_params(req)
        self.assertEqual(sp.to_generate_config().structural_tag, tag)

    def test_build_model_infer_request_carries_tool_call_structural_tag(self) -> None:
        tag = _tool_call_structural_tag()
        req = build_model_infer_request(
            request_id="r-structural-tag",
            model_name="m",
            input_ids=[1, 2, 3],
            sampling=SamplingParams(
                max_new_tokens=16,
                structural_tag=json.dumps(tag, ensure_ascii=False),
            ),
        )

        self.assertIn("tool_call_structural_tag", req.parameters)
        sp = parse_sampling_params(req)
        self.assertEqual(json.loads(sp.structural_tag), tag)
        self.assertEqual(sp.to_generate_config().structural_tag, tag)

    def test_parse_sampling_max_completion_tokens_parameter_alias_wins(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["max_tokens"].int64_param = 200
        req.parameters["max_completion_tokens"].int64_param = 100
        sp = parse_sampling_params(req)
        self.assertEqual(sp.max_new_tokens, 100)
        self.assertTrue(sp.max_new_tokens_from_completion_alias)
        self.assertEqual(sp.max_total_tokens, 200)

        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["max_tokens"].int64_param = 64
        sp = parse_sampling_params(req)
        self.assertEqual(sp.max_new_tokens, 64)
        self.assertFalse(sp.max_new_tokens_from_completion_alias)

    def test_parse_sampling_top_p_as_int32(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        _add_tensor(req, "top_p", "INT32", [1], struct.pack("<i", 1))
        sp = parse_sampling_params(req)
        self.assertEqual(sp.top_p, 1.0)

    def test_parse_sampling_max_new_tokens_negative_keeps_signal_repro_p3(
        self,
    ) -> None:
        """P3 repro: a negative ``max_new_tokens`` is silently clamped to 0,
        which the backend later rejects with ``FtRuntimeException`` (HTTP 500).
        Expected: codec preserves the signed value so the caller can decide
        between rejecting up-front or substituting a server default."""
        req = predict_v2_pb2.ModelInferRequest()
        _add_tensor(req, "max_new_tokens", "INT32", [1], struct.pack("<i", -1))
        sp = parse_sampling_params(req)
        self.assertEqual(sp.max_new_tokens, -1)

    def test_parse_sampling_openai_compat_max_new_tokens_negative_uses_default(
        self,
    ) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["ds_header_attributes"].string_param = json.dumps(
            {"x-envoy-original-path": "/compatible-mode/v1/chat/completions"}
        )
        _add_tensor(req, "max_new_tokens", "INT32", [1], struct.pack("<i", -1))

        sp = parse_sampling_params(req)

        self.assertEqual(sp.max_new_tokens, 32000)
        self.assertFalse(sp.max_new_tokens_from_completion_alias)

    def test_parse_sampling_max_completion_tokens_non_positive_preserves_error_repro(
        self,
    ) -> None:
        """Non-positive max_completion_tokens must be rejected before enqueue."""
        for value in (-1, 0):
            with self.subTest(value=value):
                req = predict_v2_pb2.ModelInferRequest()
                req.parameters["max_completion_tokens"].int64_param = value
                sp = parse_sampling_params(req)
                self.assertEqual(sp.max_new_tokens, value)
                self.assertTrue(sp.max_new_tokens_from_completion_alias)

    def test_parse_sampling_max_completion_tokens_non_positive_blocks_legacy_aliases(
        self,
    ) -> None:
        for value in (-1, 0):
            with self.subTest(value=value):
                req = predict_v2_pb2.ModelInferRequest()
                _add_tensor(
                    req,
                    "max_completion_tokens",
                    "INT32",
                    [1],
                    struct.pack("<i", value),
                )
                _add_tensor(
                    req,
                    "max_new_tokens",
                    "INT32",
                    [1],
                    struct.pack("<i", -1),
                )

                sp = parse_sampling_params(req)

                self.assertEqual(sp.max_new_tokens, value)
                self.assertTrue(sp.max_new_tokens_from_completion_alias)

    def test_default_thinking_budget_follows_max_new_tokens(self) -> None:
        generate_config = SamplingParams(max_new_tokens=123).to_generate_config(
            request_controls=DashScRequestControls(enable_thinking=True)
        )

        self.assertEqual(generate_config.max_new_tokens, 123)
        self.assertEqual(generate_config.max_thinking_tokens, 123)

    def test_default_thinking_budget_follows_resolved_completion_alias(self) -> None:
        sampling = SamplingParams(
            max_new_tokens=100,
            max_new_tokens_from_completion_alias=True,
            max_total_tokens=80,
        )

        generate_config = sampling.to_generate_config(
            request_controls=DashScRequestControls(enable_thinking=True)
        )

        self.assertEqual(generate_config.max_new_tokens, 80)
        self.assertEqual(generate_config.max_thinking_tokens, 80)

    def test_completion_alias_thinking_budget_keeps_backend_limit(
        self,
    ) -> None:
        sampling = SamplingParams(
            max_new_tokens=100,
            max_new_tokens_from_completion_alias=True,
        )
        request_controls = DashScRequestControls(
            enable_thinking=True, max_new_think_tokens=10
        )

        generate_config = sampling.to_generate_config(request_controls=request_controls)

        self.assertEqual(generate_config.max_new_tokens, 100)
        self.assertEqual(generate_config.max_thinking_tokens, 10)

    def test_completion_alias_thinking_budget_respects_max_tokens_cap(
        self,
    ) -> None:
        sampling = SamplingParams(
            max_new_tokens=100,
            max_new_tokens_from_completion_alias=True,
            max_total_tokens=105,
        )
        request_controls = DashScRequestControls(
            enable_thinking=True, max_new_think_tokens=10
        )

        generate_config = sampling.to_generate_config(request_controls=request_controls)

        self.assertEqual(generate_config.max_new_tokens, 100)
        self.assertEqual(generate_config.max_thinking_tokens, 10)

    def test_explicit_max_new_tokens_thinking_budget_keeps_backend_limit(
        self,
    ) -> None:
        sampling = SamplingParams(max_new_tokens=100)
        request_controls = DashScRequestControls(
            enable_thinking=True, max_new_think_tokens=10
        )

        generate_config = sampling.to_generate_config(request_controls=request_controls)

        self.assertEqual(generate_config.max_new_tokens, 100)
        self.assertEqual(generate_config.max_thinking_tokens, 10)

    def test_parse_sampling_max_new_think_tokens_zero(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        _add_tensor(req, "max_new_think_tokens", "INT32", [1], struct.pack("<i", 0))
        sp = parse_sampling_params(req)
        self.assertEqual(sp.max_new_think_tokens, 0)
        # The servicer later turns zero budget into no-thinking while retaining
        # think boundary ids for C++ static masking.
        self.assertEqual(sp.to_generate_config().max_thinking_tokens, 0)

    def test_parse_sampling_max_think_length_priority_and_negative(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        _add_tensor(req, "max_new_think_tokens", "INT32", [1], struct.pack("<i", 0))
        _add_tensor(req, "max_think_length", "INT32", [1], struct.pack("<i", -1))
        sp = parse_sampling_params(req)
        # raw value stored; to_generate_config maps negative → INT32_MAX
        self.assertEqual(sp.max_new_think_tokens, -1)
        self.assertEqual(sp.to_generate_config().max_thinking_tokens, 2_147_483_647)

    def test_build_request_writes_thinking_controls(self) -> None:
        req = build_model_infer_request(
            request_id="test",
            model_name="default",
            input_ids=[1, 2],
            sampling=SamplingParams(max_new_tokens=3, max_new_think_tokens=7),
            enable_thinking=False,
        )

        ids, sp, op = parse_dash_sc_grpc_request(req)

        self.assertIsInstance(ids, ParsedInputIds)
        assert ids is not None
        self.assertEqual(ids.values, [1, 2])
        self.assertIsNotNone(sp)
        self.assertIsNotNone(op)
        self.assertEqual(sp.max_new_think_tokens, 7)
        self.assertIs(op.enable_thinking, False)

    def test_parse_sampling_legacy_top_k_parameter(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        p = predict_v2_pb2.InferParameter()
        p.int64_param = 88
        req.parameters["top_k"].CopyFrom(p)
        sp = parse_sampling_params(req)
        self.assertEqual(sp.top_k, 88)

    def test_parse_sampling_stop_words_list_2d(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        flat = [1, 2, 3, 4]
        raw = struct.pack("<%di" % len(flat), *flat)
        _add_tensor(req, "stop_words_list", "INT32", [2, 2], raw)
        sp = parse_sampling_params(req)
        self.assertEqual(sp.stop_words_list, ((1, 2), (3, 4)))
        self.assertEqual(sp.stop_words_list_py(), [[1, 2], [3, 4]])

    def test_sampling_params_n_alias(self) -> None:
        sp = SamplingParams(num_return_sequences=5)
        self.assertEqual(sp.n, 5)

    def test_parse_request_controls_default(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        op = parse_request_controls(req)
        self.assertEqual(op, DashScRequestControls(return_input_ids=False))

    def test_request_can_disable_pd_separation(self) -> None:
        req = build_model_infer_request(
            request_id="local-prefill",
            model_name="default",
            input_ids=[100, 101],
            sampling=SamplingParams(max_new_tokens=1),
        )
        req.parameters["can_use_pd_separation"].bool_param = False

        _, sampling, other = parse_dash_sc_grpc_request(req)
        self.assertIsNotNone(sampling)
        self.assertIsNotNone(other)
        self.assertFalse(
            sampling.to_generate_config(request_controls=other).can_use_pd_separation
        )

    def test_parse_request_controls_bool(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        _add_tensor(req, "return_input_ids", "BOOL", [1], b"\x01")
        op = parse_request_controls(req)
        self.assertTrue(op.return_input_ids)

    def test_external_request_id_aliases_and_body_fallback(self) -> None:
        external_id = "dash-" + "x" * 200
        for name in ("X-DashScope-RequestId", "x-dashscope-request-id"):
            for attrs in ({name: external_id}, {"parameters": {name: external_id}}):
                with self.subTest(attrs=attrs):
                    req = predict_v2_pb2.ModelInferRequest(id="body-id")
                    req.parameters["ds_header_attributes"].string_param = json.dumps(
                        attrs
                    )
                    headers = parse_request_controls(req).request_headers
                    self.assertEqual(
                        dashscope_greennet_metadata(headers),
                        (("x-dashscope-request-id", external_id),),
                    )
            self.assertEqual(
                dashscope_greennet_metadata(
                    {name: external_id, "authorization": "secret"}
                ),
                (("x-dashscope-request-id", external_id),),
            )
        req = predict_v2_pb2.ModelInferRequest(id="body-id")
        self.assertEqual(
            dashscope_greennet_metadata(parse_request_controls(req).request_headers),
            (("x-dashscope-request-id", "body-id"),),
        )
        self.assertEqual(
            dashscope_greennet_metadata({"X-DashScope-RequestId": " "}), ()
        )

    def test_parse_request_controls_int32(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        _add_tensor(req, "return_input_ids", "INT32", [1], struct.pack("<i", 0))
        op = parse_request_controls(req)
        self.assertFalse(op.return_input_ids)

    def test_parse_request_controls_thinking_controls(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["ds_header_attributes"].string_param = json.dumps(
            # This retired header is deliberately ignored. Clients must use
            # request.parameters["enable_thinking"] instead.
            {
                "x-ds-llm-thinking": "false",
                "x-dashscope-inner-timeout": 1800,
                "x-ds-request-priority": "10",
                "user_id": "u1",
                "x-dashscope-apikeyid": "ak1",
            }
        )
        _add_tensor(req, "max_new_think_tokens", "INT32", [1], struct.pack("<i", 0))
        op = parse_request_controls(req)
        self.assertFalse(op.return_input_ids)
        self.assertIsNone(op.enable_thinking)
        self.assertEqual(op.max_new_think_tokens, 0)
        self.assertEqual(op.timeout_ms, 1_800_000)
        self.assertEqual(op.traffic_reject_priority, 10)
        self.assertEqual(
            op.request_headers, {"user_id": "u1", "x-dashscope-apikeyid": "ak1"}
        )

    def test_parse_workspace_region_from_ds_header_attributes(self) -> None:
        meta = json.dumps(
            {
                "model_logging_policy": "default",
                "region": "cn-beijing",
                "service_site": "asia-pacific-china",
            }
        )
        req = self._tpm_request(
            {
                "x-dashscope-inner-workspace-meta": meta,
                "x-dashscope-inner-gateway-region": "different-gateway",
                "workspace_id": "ws-example",
                "x-dashscope-workspace": "ws-example",
            }
        )
        controls = parse_request_controls(req)
        self.assertEqual(
            controls.request_headers,
            {
                "region": "cn-beijing",
                "x-dashscope-inner-workspace-meta": meta,
                "x-dashscope-workspace": "ws-example",
            },
        )
        generate_input = _make_generate_input(
            request_id=1,
            input_ids_list=[1],
            generate_config=GenerateConfig(),
            invocation_metadata=(),
            request_headers=controls.request_headers,
        )
        self.assertEqual(generate_input.headers, controls.request_headers)
        self.assertNotIn(
            "region",
            parse_request_controls(self._tpm_request({})).request_headers,
        )

    def test_gateway_inspection_policy_reaches_vit(self):
        from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import MultimodalInputsPB
        from rtp_llm.server.request_headers import write_inspection_context

        for policy, expected in (
            ({"input": "disable", "gateway_check": False}, False),
            ({"input": "high", "gateway_check": False}, True),
            ({"input": "cip", "gateway_check": True}, False),
        ):
            req = self._tpm_request(
                {
                    "model": "gateway-model",
                    "X-DashScope-Service": "gateway-service",
                    "Authorization": "private",
                    "X-DashScope-Inner-Gateway-DataInspection": policy,
                    "X-DashScope-DataInspection": '{"input":"disable"}',
                }
            )
            req.model_name = "different-top-level-model"
            wire = MultimodalInputsPB()
            write_inspection_context(wire, parse_request_controls(req).request_headers)
            self.assertEqual(wire.input_inspection_enabled.value, expected)
            self.assertEqual(wire.inspection_headers["model"], "gateway-model")
            self.assertEqual(
                wire.inspection_headers["x-dashscope-service"], "gateway-service"
            )
            self.assertNotIn("authorization", wire.inspection_headers)
            self.assertEqual(
                json.loads(
                    wire.inspection_headers["x-dashscope-inner-gateway-datainspection"]
                ),
                policy,
            )

    def test_parse_workspace_region_ignores_other_sources(self) -> None:
        meta = json.dumps({"region": "cn-beijing"})
        req = self._tpm_request(
            {
                "x_dashscope_inner_workspace_meta": meta,
                "x-dashscope-inner-gateway-region": "cn-beijing",
            }
        )
        req.parameters["header"].string_param = json.dumps(
            {"attributes": {"x_dashscope_inner_workspace_meta": meta}}
        )
        controls = parse_request_controls(
            req, invocation_metadata=(("x-dashscope-inner-workspace-meta", meta),)
        )
        self.assertNotIn("region", controls.request_headers)
        self.assertEqual(controls.request_headers, {})

    def test_parse_workspace_region_invalid_values(self) -> None:
        for value in (
            None,
            "",
            "not-json",
            "null",
            "[]",
            "{}",
            '{"region": 123}',
            '{"region": " "}',
        ):
            with self.subTest(value=value):
                controls = parse_request_controls(
                    self._tpm_request({"x-dashscope-inner-workspace-meta": value})
                )
                self.assertNotIn("region", controls.request_headers)
                self.assertEqual(
                    set(controls.request_headers)
                    - {"x-dashscope-inner-workspace-meta"},
                    set(),
                )

    def test_parse_enable_estimated_usage(self) -> None:
        for value, expected in (
            ("true", True),
            ("false", False),
            ("1", True),
            ("0", False),
            (None, None),
        ):
            with self.subTest(value=value):
                attrs = {}
                if value is not None:
                    attrs["x-dashscope-inner-enableestimatedusage"] = value
                op = parse_request_controls(self._tpm_request(attrs))
                self.assertEqual(op.enable_estimated_usage, expected)

        op = parse_request_controls(
            predict_v2_pb2.ModelInferRequest(),
            invocation_metadata=(("x-dashscope-inner-enableestimatedusage", "true"),),
        )
        self.assertTrue(op.enable_estimated_usage)

    def test_parse_support_frontend_estimated_usage(self) -> None:
        for value, expected in (
            ("true", True),
            ("false", False),
            ("1", True),
            ("0", False),
            (None, False),
        ):
            with self.subTest(value=value):
                attrs = {}
                if value is not None:
                    attrs["x-dashscope-inner-support-frontend-estimatedusage"] = value
                op = parse_request_controls(self._tpm_request(attrs))
                self.assertEqual(op.support_frontend_estimated_usage, expected)

    def test_estimated_usage_prefers_exact_lowercase_in_each_source(self) -> None:
        for header, field in (
            ("x-dashscope-inner-enableestimatedusage", "enable_estimated_usage"),
            (
                "x-dashscope-inner-support-frontend-estimatedusage",
                "support_frontend_estimated_usage",
            ),
        ):
            mixed = header.title()
            for canonical, alias in (("false", "true"), ("true", "false")):
                for pairs in (
                    [(header, canonical), (mixed, alias)],
                    [(mixed, alias), (header, canonical)],
                ):
                    for attrs, metadata in (
                        (dict(pairs), ()),
                        ({"body": {"parameters": dict(pairs)}}, ()),
                        ({}, pairs),
                    ):
                        with self.subTest(
                            header=header, attrs=attrs, metadata=metadata
                        ):
                            controls = parse_request_controls(
                                self._tpm_request(attrs), invocation_metadata=metadata
                            )
                            self.assertEqual(
                                getattr(controls, field), canonical == "true"
                            )

    def test_estimated_usage_keeps_source_priority_and_metadata_order(self) -> None:
        header = "x-dashscope-inner-enableestimatedusage"
        for attrs, metadata, expected in (
            ({header.title(): "false", header.upper(): "true"}, (), True),
            ({"body": {header.title(): "false", header.upper(): "true"}}, (), False),
            ({header.title(): "true"}, [(header, "false")], True),
            ({"body": {header: "true"}}, [(header.title(), "false")], False),
            ({}, [(header.title(), "true"), (header.upper(), "false")], True),
            (
                {},
                [(header.title(), "true"), (header, "false"), (header, "true")],
                False,
            ),
        ):
            with self.subTest(attrs=attrs, metadata=metadata):
                controls = parse_request_controls(
                    self._tpm_request(attrs), invocation_metadata=metadata
                )
                self.assertEqual(controls.enable_estimated_usage, expected)

    def _tpm_request(self, attrs):
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["ds_header_attributes"].string_param = json.dumps(attrs)
        return req

    def test_request_identity_survives_empty_case_aliases(self) -> None:
        for empty in ("", None, " \t "):
            with self.subTest(empty=empty):
                attrs = {
                    "x-dashscope-service": "recorded-service",
                    "X-DashScope-Service": empty,
                    "x-dashscope-uid": "recorded-uid",
                    "X-DashScope-Uid": empty,
                    "parameters": {"enable_thinking": True},
                    "PARAMETERS": None,
                }
                request = predict_v2_pb2.ModelInferRequest()
                request.parameters["ds_header_attributes"].string_param = json.dumps(
                    attrs
                )
                controls = parse_request_controls(request)
                expected = (
                    ("x-dashscope-uid", "recorded-uid"),
                    ("x-dashscope-service", "recorded-service"),
                )
                self.assertEqual(dict(expected), controls.request_headers)
                self.assertEqual(
                    dashscope_greennet_metadata(controls.request_headers), expected
                )
                self.assertEqual(dashscope_greennet_metadata(attrs), expected)
                self.assertIsNone(
                    codec.parse_ds_header_attributes(request)["parameters"]
                )

    def test_request_identity_keeps_last_nonempty_value_without_fallback(self) -> None:
        for override in ("last-service", "", None):
            with self.subTest(override=override):
                attrs = {
                    "x-dashscope-service": "first-service" if override else "",
                    "X-DashScope-Service": override,
                }
                request = predict_v2_pb2.ModelInferRequest()
                request.parameters["ds_header_attributes"].string_param = json.dumps(
                    attrs
                )
                expected = (
                    (("x-dashscope-service", "last-service"),) if override else ()
                )
                self.assertEqual(dashscope_greennet_metadata(attrs), expected)
                self.assertEqual(
                    parse_request_controls(request).request_headers, dict(expected)
                )

    def test_parse_request_controls_enable_thinking_only_from_parameter(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["enable_thinking"].bool_param = True
        req.parameters["ds_header_attributes"].string_param = json.dumps(
            {
                "x-ds-llm-thinking": "false",
                "parameters": {"enable_thinking": False},
            }
        )

        op = parse_request_controls(req)

        self.assertIs(op.enable_thinking, True)

    def test_parse_request_controls_reasoning_effort_max_alias(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["reasoning_effort"].string_param = "max"
        op = parse_request_controls(req)
        self.assertEqual(op.reasoning_effort, "xhigh")

    def test_parse_request_controls_reasoning_effort_from_dashscope_attrs(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["ds_header_attributes"].string_param = json.dumps(
            {"parameters": {"reasoning_effort": {"effort": "max"}}}
        )
        op = parse_request_controls(req)
        self.assertEqual(op.reasoning_effort, "xhigh")

        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["ds_header_attributes"].string_param = json.dumps(
            {"body": {"reasoning_effort": "max"}}
        )
        op = parse_request_controls(req)
        self.assertEqual(op.reasoning_effort, "xhigh")

    def test_parse_request_controls_dashscope_body_thinking_aliases(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        req.parameters["enable_thinking"].bool_param = False
        req.parameters["thinking_budget"].int64_param = 100
        op = parse_request_controls(req)
        self.assertIs(op.enable_thinking, False)
        self.assertEqual(op.max_new_think_tokens, 100)

    def test_parse_dash_sc_grpc_request_ok(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        _add_tensor(req, "input_ids", "INT32", [2], struct.pack("<2i", 1, 2))
        _add_tensor(req, "top_k", "INT32", [1], struct.pack("<i", 10))
        _add_tensor(req, "return_input_ids", "BOOL", [1], b"\x01")
        ids, sp, op = parse_dash_sc_grpc_request(req)
        self.assertIsInstance(ids, ParsedInputIds)
        assert ids is not None
        self.assertEqual(ids.values, [1, 2])
        self.assertEqual(ids.tensor.tolist(), [1, 2])
        self.assertIsNotNone(sp)
        self.assertIsNotNone(op)
        assert sp is not None and op is not None
        self.assertEqual(sp.top_k, 10)
        self.assertTrue(op.return_input_ids)

    def test_parse_dash_sc_grpc_request_no_input_ids(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        ids, sp, op = parse_dash_sc_grpc_request(req)
        self.assertIsNone(ids)
        self.assertIsNone(sp)
        self.assertIsNone(op)

    def test_inference_input_ids_from_int32_wire_buffer(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        _add_tensor(req, "input_ids", "INT32", [3], struct.pack("<3i", 7, 8, 9))

        parsed, _, _ = parse_dash_sc_grpc_request(req)

        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.tensor.dtype, torch.int32)
        self.assertEqual(parsed.tensor.tolist(), [7, 8, 9])
        self.assertIsNone(parsed._values)
        self.assertEqual(list(parsed.sequence), [7, 8, 9])
        parsed.tensor[0] = 99
        self.assertEqual(parsed.values, [7, 8, 9])
        self.assertEqual(parse_input_ids_from_request(req), [7, 8, 9])

    def test_inference_input_ids_from_int64_converts_to_engine_dtype(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        _add_tensor(req, "input_ids", "INT64", [2], struct.pack("<2q", 10, 11))

        parsed, _, _ = parse_dash_sc_grpc_request(req)

        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.tensor.dtype, torch.int32)
        self.assertEqual(parsed.tensor.tolist(), [10, 11])
        self.assertIsNone(parsed._values)
        self.assertEqual(list(parsed.sequence), [10, 11])

    def test_inference_input_ids_from_int64_accepts_int32_boundaries(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        _add_tensor(
            req,
            "input_ids",
            "INT64",
            [2],
            struct.pack("<2q", -(2**31), 2**31 - 1),
        )

        parsed, _, _ = parse_dash_sc_grpc_request(req)

        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.tensor.tolist(), [-(2**31), 2**31 - 1])

    def test_inference_input_ids_from_int64_rejects_int32_overflow(self) -> None:
        for value in (-(2**40), 2**40):
            with self.subTest(value=value):
                req = predict_v2_pb2.ModelInferRequest()
                _add_tensor(req, "input_ids", "INT64", [1], struct.pack("<q", value))
                with self.assertRaisesRegex(
                    DashScInputIdsError, "outside the INT32 range"
                ):
                    parse_dash_sc_grpc_request(req)

    def test_inference_input_ids_rejects_misaligned_wire_buffer(self) -> None:
        req = predict_v2_pb2.ModelInferRequest()
        _add_tensor(req, "input_ids", "INT32", [1], b"\x01\x02\x03")
        parsed, _, _ = parse_dash_sc_grpc_request(req)
        self.assertIsNone(parsed)

    def test_sampling_to_generate_config(self) -> None:
        sp = SamplingParams(
            max_new_tokens=64,
            top_k=1,
            max_new_think_tokens=128,
            stop_words_list=((42,),),
        )
        gc = sp.to_generate_config(
            request_controls=DashScRequestControls(return_input_ids=True)
        )
        self.assertEqual(gc.max_new_tokens, 64)
        self.assertEqual(gc.top_k, 1)
        self.assertEqual(gc.max_thinking_tokens, 128)
        self.assertEqual(gc.stop_words_list, [[42]])
        self.assertTrue(gc.return_input_ids)


class DashScMultimodalRequestTest(TestCase):
    @staticmethod
    def _set_payload(
        request: predict_v2_pb2.ModelInferRequest,
        payload: object,
        key: str = "payload",
    ) -> None:
        request.parameters[key].string_param = json.dumps(payload)

    def test_parses_openai_image_video_and_audio_parts(self) -> None:
        request = predict_v2_pb2.ModelInferRequest()
        self._set_payload(
            request,
            {
                "input": {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": "http://x.png"},
                                },
                                {
                                    "type": "video_url",
                                    "video_url": {"url": "http://y.mp4"},
                                },
                                {
                                    "type": "audio_url",
                                    "audio_url": {"url": "http://z.wav"},
                                },
                            ],
                        }
                    ]
                }
            },
        )

        self.assertEqual(
            parse_multimodal_parts_from_request(request),
            [
                MultimodalPart("http://x.png", MMUrlType.IMAGE),
                MultimodalPart("http://y.mp4", MMUrlType.VIDEO),
                MultimodalPart("http://z.wav", MMUrlType.AUDIO),
            ],
        )

    def test_parses_nested_dashscope_payload_wrapper(self) -> None:
        request = predict_v2_pb2.ModelInferRequest()
        self._set_payload(
            request,
            {
                "payload": {
                    "input": {
                        "messages": [
                            {
                                "role": "user",
                                "content": [{"image": "http://nested.png"}],
                            }
                        ]
                    }
                }
            },
        )

        self.assertEqual(
            parse_multimodal_parts_from_request(request),
            [MultimodalPart("http://nested.png", MMUrlType.IMAGE)],
        )

    def test_parses_dashscope_native_string_video(self) -> None:
        request = predict_v2_pb2.ModelInferRequest()
        self._set_payload(
            request,
            [
                {
                    "role": "user",
                    "content": [
                        {"image": "http://x.png", "max_pixels": 4096},
                        {
                            "video": "http://video.mp4",
                            "fps": 2,
                            "max_frames": 32,
                        },
                    ],
                }
            ],
            key="__messages__",
        )

        self.assertEqual(
            parse_multimodal_parts_from_request(request),
            [
                MultimodalPart("http://x.png", MMUrlType.IMAGE, max_pixels=4096),
                MultimodalPart(
                    "http://video.mp4",
                    MMUrlType.VIDEO,
                    fps=2,
                    max_frames=32,
                ),
            ],
        )

    def test_rejects_dashscope_native_video_frame_list(self) -> None:
        request = predict_v2_pb2.ModelInferRequest()
        self._set_payload(
            request,
            [
                {
                    "role": "user",
                    "content": [
                        {"video": ["http://f1.jpg", "http://f2.jpg"]},
                    ],
                }
            ],
            key="__messages__",
        )

        with self.assertRaisesRegex(
            DashScParameterError, "video frame lists are not supported"
        ):
            parse_multimodal_parts_from_request(request)

    def test_inline_preprocess_values_override_nested_values(self) -> None:
        request = predict_v2_pb2.ModelInferRequest()
        self._set_payload(
            request,
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": "http://x.png",
                                "preprocess_config": {
                                    "min_pixels": 100,
                                    "max_pixels": 200,
                                },
                                "min_pixels": 300,
                            }
                        ],
                    }
                ]
            },
        )

        self.assertEqual(
            parse_multimodal_parts_from_request(request),
            [
                MultimodalPart(
                    "http://x.png",
                    MMUrlType.IMAGE,
                    min_pixels=300,
                    max_pixels=200,
                )
            ],
        )

    def test_int32_max_inline_preprocess_value_overrides_oversized_nested_value(
        self,
    ) -> None:
        request = predict_v2_pb2.ModelInferRequest()
        self._set_payload(
            request,
            [
                {
                    "content": [
                        {
                            "image": "http://x.png",
                            "max_pixels": 2**31 - 1,
                            "preprocess_config": {"max_pixels": 2**31},
                        }
                    ]
                }
            ],
        )
        (part,) = parse_multimodal_parts_from_request(request)
        self.assertEqual(part.max_pixels, 2**31 - 1)

    def test_preserves_mixed_part_order_and_filters_invalid_config(self) -> None:
        request = predict_v2_pb2.ModelInferRequest()
        self._set_payload(
            request,
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {
                                "type": "image_url",
                                "image_url": "http://x.png",
                                "max_pixels": -1,
                            },
                            {
                                "type": "video_url",
                                "video_url": "http://v.mp4",
                                "preprocess_config": {
                                    "fps": True,
                                    "max_frames": 0,
                                    "min_frames": 3,
                                },
                            },
                            {
                                "image": "http://native.png",
                                "video": "http://native.mp4",
                            },
                        ],
                    }
                ]
            },
        )

        self.assertEqual(
            parse_multimodal_parts_from_request(request),
            [
                MultimodalPart("http://x.png", MMUrlType.IMAGE),
                MultimodalPart(
                    "http://v.mp4",
                    MMUrlType.VIDEO,
                    min_frames=3,
                ),
                MultimodalPart("http://native.png", MMUrlType.IMAGE),
                MultimodalPart("http://native.mp4", MMUrlType.VIDEO),
            ],
        )

    def test_nested_enable_thinking_is_a_compatibility_fallback(self) -> None:
        request = predict_v2_pb2.ModelInferRequest()
        request.parameters["ds_header_attributes"].string_param = json.dumps(
            {"body": {"parameters": {"enable_thinking": False}}}
        )

        self.assertIs(parse_request_controls(request).enable_thinking, False)

    def test_missing_payload_is_text_only(self) -> None:
        request = predict_v2_pb2.ModelInferRequest()
        self.assertEqual(parse_multimodal_parts_from_request(request), [])

    def test_rejects_empty_or_non_string_payload(self) -> None:
        for field, value in (
            ("int64_param", 1),
            ("string_param", ""),
        ):
            with self.subTest(field=field):
                request = predict_v2_pb2.ModelInferRequest()
                setattr(request.parameters["payload"], field, value)
                with self.assertRaisesRegex(
                    DashScParameterError, "must be a non-empty JSON string"
                ):
                    parse_multimodal_parts_from_request(request)

    def test_rejects_invalid_payload_json(self) -> None:
        request = predict_v2_pb2.ModelInferRequest()
        request.parameters["payload"].string_param = "not-json"
        with self.assertRaisesRegex(DashScParameterError, "failed to parse"):
            parse_multimodal_parts_from_request(request)

    def test_payload_takes_precedence_over_legacy_messages(self) -> None:
        request = predict_v2_pb2.ModelInferRequest()
        self._set_payload(
            request,
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": "http://payload.png"}
                        ],
                    }
                ]
            },
            key="payload",
        )
        self._set_payload(
            request,
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": "http://legacy.png"}
                        ],
                    }
                ]
            },
            key="__messages__",
        )

        self.assertEqual(
            parse_multimodal_parts_from_request(request),
            [MultimodalPart("http://payload.png", MMUrlType.IMAGE)],
        )

    def test_rejects_invalid_openai_multimodal_urls(self) -> None:
        for part in (
            {"type": "image_url", "image_url": ""},
            {"type": "video_url", "video_url": {"url": None}},
            {"type": "audio_url"},
        ):
            with self.subTest(part=part):
                request = predict_v2_pb2.ModelInferRequest()
                self._set_payload(
                    request,
                    {"messages": [{"role": "user", "content": [part]}]},
                )
                with self.assertRaisesRegex(
                    DashScParameterError, "requires a non-empty URL string"
                ):
                    parse_multimodal_parts_from_request(request)

    def test_rejects_invalid_dashscope_multimodal_urls(self) -> None:
        for part in (
            {"image": ""},
            {"video": None},
            {"audio": {"url": "http://audio"}},
        ):
            with self.subTest(part=part):
                request = predict_v2_pb2.ModelInferRequest()
                self._set_payload(
                    request,
                    [{"role": "user", "content": [part]}],
                    key="__messages__",
                )
                with self.assertRaisesRegex(
                    DashScParameterError, "requires a non-empty URL string"
                ):
                    parse_multimodal_parts_from_request(request)


class StreamLogprobsTest(TestCase):
    def builder(self, *, enabled=True, top_k=2):
        config = SamplingParams(
            return_logprobs=enabled, top_logprobs=top_k
        ).to_generate_config()
        return StreamResponseBuilder(
            dash_sc_request_id="stream",
            model_name="glm_5",
            request_log_tag="stream",
            generate_config=config,
        )

    def assert_frame(self, infer, token_ids, scores, top_ids, top_scores):
        outputs = {
            item.name: (item, raw)
            for item, raw in zip(infer.outputs, infer.raw_output_contents)
        }
        self.assertEqual(len(outputs), len(infer.outputs))
        self.assertEqual(len(outputs), len(infer.raw_output_contents))
        self.assertEqual(_unpack_int32_le(outputs["generated_ids"][1]), token_ids)
        top_k = len(top_ids[0])
        for name, dtype, shape, element, values in (
            ("token_logprobs", "FP32", [1, len(scores)], "f", scores),
            (
                "top_logprob_token_ids",
                "INT32",
                [1, len(scores), top_k],
                "i",
                [value for row in top_ids for value in row],
            ),
            (
                "top_logprobs",
                "FP32",
                [1, len(scores), top_k],
                "f",
                [value for row in top_scores for value in row],
            ),
        ):
            metadata, raw = outputs[name]
            self.assertEqual(metadata.datatype, dtype)
            self.assertEqual(list(metadata.shape), shape)
            self.assertEqual(raw, struct.pack(f"<{len(values)}{element}", *values))
        expected = []
        for token, score, ids, values in zip(token_ids, scores, top_ids, top_scores):
            row = {str(token): score}
            row.update({str(key): value for key, value in zip(ids, values)})
            expected.append(row)
        self.assertEqual(
            json.loads(infer.parameters["logprobs"].string_param), expected
        )

    def test_each_stream_frame_uses_its_own_sampled_rows(self) -> None:
        builder = self.builder()
        first = GenerateOutput(
            output_ids=torch.tensor([7]),
            token_logprobs=torch.tensor([-0.25]),
            top_logprob_token_ids=torch.tensor([[7, 70]]),
            top_logprobs=torch.tensor([[-0.25, -1.25]]),
        )
        # The final MTP verification row does not correspond to an emitted ID.
        second = GenerateOutput(
            output_ids=torch.tensor([8, 9]),
            token_logprobs=torch.tensor([-0.5, -0.75, -0.125]),
            top_logprob_token_ids=torch.tensor([[8, 80], [9, 90], [10, 100]]),
            top_logprobs=torch.tensor([[-0.5, -1.5], [-0.75, -1.75], [-0.125, -1.125]]),
            logprobs_offset=0,
            logprobs_count=3,
        )
        first_frame = builder.build(GenerateOutputs(generate_outputs=[first]))
        second_frame = builder.build(GenerateOutputs(generate_outputs=[second]))
        self.assert_frame(
            first_frame.infer_response, [7], [-0.25], [[7, 70]], [[-0.25, -1.25]]
        )
        self.assert_frame(
            second_frame.infer_response,
            [8, 9],
            [-0.5, -0.75],
            [[8, 80], [9, 90]],
            [[-0.5, -1.5], [-0.75, -1.75]],
        )

        # An empty terminal frame must not replay the template's logprobs.
        terminal = GenerateOutput(
            output_ids=torch.empty(0, dtype=torch.int32), finished=True
        )
        final_frame = builder.build(GenerateOutputs(generate_outputs=[terminal]))
        self.assert_no_logprobs(final_frame.infer_response)

    def test_compact_reasoning_offset_keeps_sampled_suffix_aligned(self) -> None:
        output = GenerateOutput(
            output_ids=torch.tensor([10, 11, 12]),
            token_logprobs=torch.tensor([-0.5]),
            top_logprob_token_ids=torch.tensor([[12]]),
            top_logprobs=torch.tensor([[-0.5]]),
            logprobs_offset=2,
            logprobs_count=1,
        )
        frame = self.builder(top_k=1).build(GenerateOutputs(generate_outputs=[output]))
        self.assert_frame(
            frame.infer_response,
            [10, 11, 12],
            [0.0, 0.0, -0.5],
            [[10], [11], [12]],
            [[0.0], [0.0], [-0.5]],
        )

    def assert_no_logprobs(self, infer):
        names = {item.name for item in infer.outputs}
        self.assertTrue(
            names.isdisjoint(
                {"token_logprobs", "top_logprob_token_ids", "top_logprobs"}
            )
        )
        self.assertNotIn("logprobs", infer.parameters)

    def test_disabled_request_ignores_backend_scores(self) -> None:
        output = GenerateOutput(
            output_ids=torch.tensor([7]),
            token_logprobs=torch.tensor([-0.25]),
            top_logprob_token_ids=torch.tensor([[7]]),
            top_logprobs=torch.tensor([[-0.25]]),
        )
        frame = self.builder(enabled=False, top_k=0).build(
            GenerateOutputs(generate_outputs=[output])
        )
        self.assert_no_logprobs(frame.infer_response)


class BuildStreamResponseFromGenerateOutputsTest(TestCase):
    def test_prompt_cache_usage_preserves_pd_prefill_and_zero(self) -> None:
        # The PD bridge publishes the prompt-cache count in reuse_len. Decode
        # KV acquired during handoff remains a separate diagnostic counter.
        cases = (
            AuxInfo(
                input_len=347211,
                pd_sep=True,
                reuse_len=343040,
                prefill_total_reuse_len=343040,
                decode_total_reuse_len=347136,
            ),
            AuxInfo(
                input_len=347211,
                pd_sep=True,
                reuse_len=0,
                prefill_total_reuse_len=0,
                decode_total_reuse_len=347136,
            ),
            AuxInfo(input_len=8192, reuse_len=4096),
        )
        for is_streaming in (True, False):
            builder = StreamResponseBuilder(
                dash_sc_request_id="cache-usage",
                model_name="default",
                request_log_tag="cache-usage",
                is_streaming=is_streaming,
            )
            for aux in cases:
                with self.subTest(is_streaming=is_streaming, aux=aux):
                    go = GenerateOutputs(
                        generate_outputs=[
                            GenerateOutput(
                                output_ids=torch.tensor([7], dtype=torch.int32),
                                finished=True,
                                aux_info=aux,
                            )
                        ]
                    )
                    # Reuse one builder to exercise template patching from a
                    # nonzero cache count to zero, then back to nonzero.
                    responses = (
                        builder.build(go),
                        codec.build_stream_response_from_generate_outputs(
                            "cache-usage",
                            "default",
                            go,
                            "cache-usage",
                            is_streaming=is_streaming,
                        ),
                    )
                    for response in responses:
                        infer = response.infer_response
                        by_name = {
                            output.name: raw
                            for output, raw in zip(
                                infer.outputs, infer.raw_output_contents
                            )
                        }
                        self.assertEqual(
                            _unpack_int32_le(by_name["prompt_cached_token_num"]),
                            [aux.reuse_len],
                        )
                        cached = infer.parameters["prompt_cached_token_num"]
                        self.assertTrue(cached.HasField("int64_param"))
                        self.assertEqual(cached.int64_param, aux.reuse_len)
                        self.assertEqual(
                            _unpack_int32_le(by_name["prompt_token_num"]),
                            [aux.input_len],
                        )
                        self.assertEqual(
                            infer.parameters["prompt_token_num"].int64_param,
                            aux.input_len,
                        )
                        self.assertEqual(
                            infer.parameters["incremental_output"].int64_param,
                            int(is_streaming),
                        )

    def _image_accounting_builder(self, **options):
        return StreamResponseBuilder(
            dash_sc_request_id="media",
            model_name="test-model",
            request_log_tag="media",
            **options,
        )

    @staticmethod
    def _image_accounting_output(lengths):
        return GenerateOutputs(
            generate_outputs=[
                GenerateOutput(
                    output_ids=torch.tensor([7]),
                    finished=False,
                    aux_info=AuxInfo(input_len=20, multimodal_lengths=lengths),
                )
            ]
        )

    def test_reports_backend_image_tokens_on_first_response(self):
        builder = self._image_accounting_builder()
        frame = builder.build(
            self._image_accounting_output(
                {int(MMUrlType.IMAGE): 17, int(MMUrlType.VIDEO): 90}
            )
        )
        self.assertEqual(
            frame.infer_response.parameters["image_tokens"].int64_param, 17
        )

    def test_unknown_image_tokens_not_fabricated_and_later_metadata_is_used(self):
        builder = self._image_accounting_builder()
        first = builder.build(self._image_accounting_output({}))
        self.assertNotIn("image_tokens", first.infer_response.parameters)
        second = builder.build(
            self._image_accounting_output({int(MMUrlType.IMAGE): 17})
        )
        third = builder.build(self._image_accounting_output({}))
        self.assertEqual(
            second.infer_response.parameters["image_tokens"].int64_param, 17
        )
        self.assertEqual(
            third.infer_response.parameters["image_tokens"].int64_param, 17
        )
        self.assertNotIn("image_tokens", first.infer_response.parameters)

    def test_explicit_zero_takes_precedence_over_backend_image_tokens(self):
        builder = self._image_accounting_builder(image_tokens=0)
        frame = builder.build(self._image_accounting_output({int(MMUrlType.IMAGE): 17}))
        self.assertIn("image_tokens", frame.infer_response.parameters)
        self.assertEqual(frame.infer_response.parameters["image_tokens"].int64_param, 0)

    def test_unknown_backend_image_key_or_invalid_length_does_not_emit_zero(self):
        for lengths in (
            {int(MMUrlType.VIDEO): 20},
            {"1": 20},
            {int(MMUrlType.IMAGE): -1},
            {int(MMUrlType.IMAGE): False},
        ):
            with self.subTest(lengths=lengths):
                builder = self._image_accounting_builder()
                frame = builder.build(self._image_accounting_output(lengths))
                self.assertNotIn("image_tokens", frame.infer_response.parameters)

    def test_empty_generate_outputs_raises(self) -> None:
        go = GenerateOutputs(generate_outputs=[])
        builder = StreamResponseBuilder(
            dash_sc_request_id="r1",
            model_name="m",
            request_log_tag=stream_log_tag(request_id_numeric=1, trace_id="r1"),
        )
        with self.assertRaises(ValueError) as ctx:
            builder.build(go)
        self.assertIn("non-empty", str(ctx.exception))

    def test_basic_generated_ids_finish_aux(self) -> None:
        out = GenerateOutput(
            output_ids=torch.tensor([7, 8, 9], dtype=torch.int32),
            finished=True,
            aux_info=AuxInfo(
                input_len=10,
                reuse_len=4,
                cost_time=12.5,
                first_token_cost_time=3.5,
                wait_time=1.25,
            ),
        )
        go = GenerateOutputs(generate_outputs=[out])
        resp = StreamResponseBuilder(
            dash_sc_request_id="req-a",
            model_name="mdl",
            request_log_tag=stream_log_tag(request_id_numeric=99, trace_id="req-a"),
            return_input_ids=False,
        ).build(go)
        self.assertFalse(resp.error_message)
        infer = resp.infer_response
        self.assertEqual(infer.id, "req-a")
        self.assertEqual(infer.model_name, "mdl")
        by_name = {
            infer.outputs[i].name: infer.raw_output_contents[i]
            for i in range(len(infer.outputs))
        }
        self.assertEqual(_unpack_int32_le(by_name["generated_ids"]), [7, 8, 9])
        self.assertEqual(list(infer.outputs[0].shape), [1, 3])
        self.assertEqual(
            _unpack_int64_le(by_name["finish_reason"]),
            [LLMFinishReason.STOP],
        )
        self.assertEqual(_unpack_int32_le(by_name["prompt_token_num"]), [10])
        self.assertEqual(_unpack_int32_le(by_name["prompt_cached_token_num"]), [4])
        self.assertIn("prompt_token_num", infer.parameters)
        self.assertIn("prompt_cached_token_num", infer.parameters)
        self.assertTrue(infer.parameters["prompt_token_num"].HasField("int64_param"))
        self.assertTrue(
            infer.parameters["prompt_cached_token_num"].HasField("int64_param")
        )
        self.assertEqual(
            infer.parameters["prompt_cached_token_num"].int64_param,
            4,
        )
        self.assertEqual(infer.parameters["prompt_token_num"].int64_param, 10)
        self.assertEqual(infer.parameters["engine_cost_time_us"].int64_param, 12500)
        self.assertEqual(
            infer.parameters["engine_first_token_cost_time_us"].int64_param, 3500
        )
        self.assertEqual(infer.parameters["engine_wait_time_us"].int64_param, 1250)

    def test_dash_error_response_uses_inner_error_fields(self) -> None:
        resp = build_dash_error_response(
            "req-error",
            "glm",
            error_spec=DashErrorSpec(
                error_no=8,
                finish_reason=LLMFinishReason.STOP_ENGINE_PARAM,
                status_code=400,
                status_name="InvalidParameter",
            ),
            status_message="invalid\nmax_new_tokens",
        )

        self.assertFalse(resp.error_message)
        infer = resp.infer_response
        self.assertEqual(infer.id, "req-error")
        self.assertEqual(infer.model_name, "glm")
        self.assertEqual(infer.parameters["error_no"].int64_param, 8)
        payload = json.loads(infer.parameters["error_msg"].string_param)
        self.assertEqual(payload["status_code"], 400)
        self.assertIsInstance(payload["status_code"], int)
        self.assertEqual(payload["status_name"], "InvalidParameter")
        self.assertIn("max_new_tokens", payload["status_message"])
        self.assertEqual(infer.parameters["status_code"].int64_param, 400)
        self.assertEqual(
            infer.parameters["status_name"].string_param, "InvalidParameter"
        )
        self.assertIn("max_new_tokens", infer.parameters["status_message"].string_param)
        by_name = {
            infer.outputs[i].name: infer.raw_output_contents[i]
            for i in range(len(infer.outputs))
        }
        self.assertEqual(
            _unpack_int64_le(by_name["finish_reason"]),
            [LLMFinishReason.STOP_ENGINE_PARAM],
        )
        self.assertEqual(by_name["finished"], b"\x01")
        self.assertNotIn("generated_ids", by_name)
        self.assertNotIn("token_ids", by_name)

    def test_dash_error_status_code_is_json_number(self) -> None:
        for status_code in (400, 413, 422, 500, 503, 504):
            with self.subTest(status_code=status_code):
                resp = build_dash_error_response(
                    "req-error",
                    "glm",
                    error_spec=DashErrorSpec(
                        error_no=8,
                        finish_reason=LLMFinishReason.STOP_ENGINE_PARAM,
                        status_code=status_code,
                        status_name="InvalidParameter",
                    ),
                    status_message="invalid max_new_tokens",
                )
                error_msg = resp.infer_response.parameters["error_msg"].string_param

                self.assertIn(f'"status_code":{status_code}', error_msg)
                self.assertNotIn(f'"status_code":"{status_code}"', error_msg)
                self.assertEqual(json.loads(error_msg)["status_code"], status_code)

    def test_capacity_error_uses_use_parameter_status(self) -> None:
        """DASH_ERROR_CAPACITY must use finish_reason=USE_PARAMETER_STATUS so
        the DashScope api-server passes the explicit status_code=503 through
        verbatim instead of re-deriving HTTP from the finish_reason code."""
        self.assertEqual(
            DASH_ERROR_CAPACITY.finish_reason, LLMFinishReason.USE_PARAMETER_STATUS
        )
        self.assertEqual(DASH_ERROR_CAPACITY.status_code, 503)
        self.assertEqual(DASH_ERROR_CAPACITY.error_no, LLMFinishReason.TASK_LIST_FULL)
        self.assertEqual(DASH_ERROR_CAPACITY.status_name, "ServiceUnavailable")

        resp = build_dash_error_response(
            "req-cap",
            "mdl",
            error_spec=DASH_ERROR_CAPACITY,
            status_message="engine task list full",
        )
        infer = resp.infer_response
        self.assertEqual(infer.parameters["error_no"].int64_param, 5)
        payload = json.loads(infer.parameters["error_msg"].string_param)
        self.assertEqual(payload["status_code"], 503)
        self.assertEqual(payload["status_name"], "ServiceUnavailable")
        self.assertEqual(infer.parameters["status_code"].int64_param, 503)
        self.assertEqual(
            infer.parameters["status_name"].string_param, "ServiceUnavailable"
        )
        self.assertEqual(
            infer.parameters["status_message"].string_param,
            "engine task list full",
        )
        by_name = {
            infer.outputs[i].name: infer.raw_output_contents[i]
            for i in range(len(infer.outputs))
        }
        self.assertEqual(
            _unpack_int64_le(by_name["finish_reason"]),
            [LLMFinishReason.USE_PARAMETER_STATUS],
        )

    def test_timeout_and_abort_specs_use_use_parameter_status(self) -> None:
        """DASH_ERROR_TIMEOUT and DASH_ERROR_ABORT must also use
        USE_PARAMETER_STATUS so their 504/499 codes survive the api-server."""
        for spec, expected_code in (
            (DASH_ERROR_TIMEOUT, 504),
            (DASH_ERROR_ABORT, 499),
        ):
            with self.subTest(spec=spec):
                self.assertEqual(
                    spec.finish_reason, LLMFinishReason.USE_PARAMETER_STATUS
                )
                self.assertEqual(spec.status_code, expected_code)

    def test_finish_reason_length_override_repro_p1(self) -> None:
        """P1 repro: when generation finishes because ``max_new_tokens`` was
        reached, the wire protocol currently has no way to signal 'length' —
        ``finished=True`` always maps to 0 (stop), so dashscope-serving
        collapses every cutoff into ``finish_reason='stop'``.

        The response builder accepts a ``finish_reason_override`` the caller can
        set when cumulative output reaches the per-request budget."""
        out = GenerateOutput(
            output_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            finished=True,
            aux_info=AuxInfo(input_len=4, reuse_len=0, output_len=3),
        )
        resp = StreamResponseBuilder(
            dash_sc_request_id="r",
            model_name="m",
            request_log_tag=stream_log_tag(request_id_numeric=1, trace_id="r"),
        ).build(
            GenerateOutputs(generate_outputs=[out]),
            finish_reason_override=LLMFinishReason.LENGTH,
        )
        infer = resp.infer_response
        by_name = {
            infer.outputs[i].name: infer.raw_output_contents[i]
            for i in range(len(infer.outputs))
        }
        self.assertEqual(
            _unpack_int64_le(by_name["finish_reason"]),
            [LLMFinishReason.LENGTH],
        )

    def test_not_finished_finish_reason_two(self) -> None:
        out = GenerateOutput(
            output_ids=torch.tensor([1], dtype=torch.int32),
            finished=False,
            aux_info=None,
        )
        go = GenerateOutputs(generate_outputs=[out])
        resp = StreamResponseBuilder(
            dash_sc_request_id="r",
            model_name="m",
            request_log_tag=stream_log_tag(request_id_numeric=0, trace_id="r"),
        ).build(go)
        infer = resp.infer_response
        by_name = {
            infer.outputs[i].name: infer.raw_output_contents[i]
            for i in range(len(infer.outputs))
        }
        self.assertEqual(
            _unpack_int64_le(by_name["finish_reason"]),
            [LLMFinishReason.STREAMING],
        )
        self.assertEqual(_unpack_int32_le(by_name["prompt_token_num"]), [0])
        self.assertEqual(_unpack_int32_le(by_name["prompt_cached_token_num"]), [0])
        self.assertEqual(infer.parameters["prompt_token_num"].int64_param, 0)
        self.assertEqual(infer.parameters["prompt_cached_token_num"].int64_param, 0)

    def test_missing_aux_info_uses_request_prompt_len_for_usage(self) -> None:
        out = GenerateOutput(
            output_ids=torch.tensor([1], dtype=torch.int32),
            finished=False,
            aux_info=None,
        )
        go = GenerateOutputs(generate_outputs=[out])
        resp = StreamResponseBuilder(
            dash_sc_request_id="r",
            model_name="m",
            request_log_tag=stream_log_tag(request_id_numeric=0, trace_id="r"),
            request_input_ids=[10, 11, 12],
        ).build(go)
        infer = resp.infer_response
        by_name = {
            infer.outputs[i].name: infer.raw_output_contents[i]
            for i in range(len(infer.outputs))
        }
        self.assertEqual(_unpack_int32_le(by_name["prompt_token_num"]), [3])
        self.assertEqual(_unpack_int32_le(by_name["prompt_cached_token_num"]), [0])
        self.assertEqual(infer.parameters["prompt_token_num"].int64_param, 3)
        self.assertEqual(infer.parameters["prompt_cached_token_num"].int64_param, 0)

    def test_output_ids_2d_uses_first_row(self) -> None:
        out = GenerateOutput(
            output_ids=torch.tensor([[100, 101]], dtype=torch.int32),
            finished=True,
        )
        go = GenerateOutputs(generate_outputs=[out])
        resp = StreamResponseBuilder(
            dash_sc_request_id="r",
            model_name="m",
            request_log_tag=stream_log_tag(request_id_numeric=1, trace_id="r"),
        ).build(go)
        infer = resp.infer_response
        by_name = {
            infer.outputs[i].name: infer.raw_output_contents[i]
            for i in range(len(infer.outputs))
        }
        self.assertEqual(_unpack_int32_le(by_name["generated_ids"]), [100, 101])

    def test_return_input_ids_prepends_prompt_tensor(self) -> None:
        out = GenerateOutput(
            output_ids=torch.tensor([5], dtype=torch.int32),
            finished=True,
        )
        go = GenerateOutputs(generate_outputs=[out])
        resp = StreamResponseBuilder(
            dash_sc_request_id="r",
            model_name="m",
            request_log_tag=stream_log_tag(request_id_numeric=1, trace_id="r"),
            request_input_ids=[1, 2, 3],
            return_input_ids=True,
        ).build(go)
        infer = resp.infer_response
        names = [infer.outputs[i].name for i in range(len(infer.outputs))]
        self.assertEqual(
            names,
            [
                "prompt_token_ids",
                "generated_ids",
                "finish_reason",
                "finished",
                "prompt_token_num",
                "prompt_cached_token_num",
            ],
        )
        by_name = {
            infer.outputs[i].name: infer.raw_output_contents[i]
            for i in range(len(infer.outputs))
        }
        self.assertEqual(_unpack_int32_le(by_name["prompt_token_ids"]), [1, 2, 3])
        self.assertEqual(list(infer.outputs[0].shape), [1, 3])

    def test_missing_output_ids_empty_generated(self) -> None:
        out = GenerateOutput(output_ids=None, finished=False, aux_info=AuxInfo())
        go = GenerateOutputs(generate_outputs=[out])
        resp = StreamResponseBuilder(
            dash_sc_request_id="r",
            model_name="m",
            request_log_tag=stream_log_tag(request_id_numeric=1, trace_id="r"),
        ).build(go)
        infer = resp.infer_response
        by_name = {
            infer.outputs[i].name: infer.raw_output_contents[i]
            for i in range(len(infer.outputs))
        }
        self.assertEqual(by_name["generated_ids"], struct.pack("<i", 0))
        self.assertEqual(list(infer.outputs[0].shape), [1, 0])

    def test_updates_dynamic_fields_without_mutating_prior_frames(self) -> None:
        generate_config = SamplingParams(
            max_new_tokens=64, max_new_think_tokens=32
        ).to_generate_config()
        static = {
            "dash_sc_request_id": "req-cached",
            "model_name": "mdl",
            "request_log_tag": stream_log_tag(
                request_id_numeric=99, trace_id="req-cached"
            ),
            "request_input_ids": [10, 11, 12],
            "return_input_ids": True,
            "is_streaming": True,
            "generate_config": generate_config,
            "eos_token_id": 151643,
            "max_token_id": 151936,
        }
        builder = StreamResponseBuilder(**static)
        cases = (
            (
                GenerateOutput(
                    output_ids=torch.tensor([1, 2]),
                    finished=False,
                    aux_info=AuxInfo(input_len=3, reuse_len=1, cost_time=1.0),
                ),
                None,
                None,
                LLMFinishReason.STREAMING,
            ),
            (
                GenerateOutput(
                    output_ids=torch.tensor([3, 4, 5]),
                    finished=False,
                    aux_info=AuxInfo(input_len=4, reuse_len=2, cost_time=2.0),
                ),
                7,
                None,
                LLMFinishReason.STREAMING,
            ),
            (
                GenerateOutput(
                    output_ids=torch.tensor([6]),
                    finished=True,
                    aux_info=AuxInfo(input_len=5, reuse_len=3, cost_time=3.0),
                ),
                None,
                LLMFinishReason.LENGTH,
                LLMFinishReason.LENGTH,
            ),
        )

        frames = []
        for output, think_len, finish_override, expected_finish_reason in cases:
            go = GenerateOutputs(generate_outputs=[output])
            token_ids = output.output_ids.tolist()
            frame = builder.build(
                go,
                token_ids=token_ids,
                generate_think_token_num=think_len,
                finish_reason_override=finish_override,
            )
            frames.append(frame)
            infer = frame.infer_response
            by_name = {
                infer.outputs[i].name: infer.raw_output_contents[i]
                for i in range(len(infer.outputs))
            }
            self.assertEqual(_unpack_int32_le(by_name["generated_ids"]), token_ids)
            self.assertEqual(
                _unpack_int64_le(by_name["finish_reason"]),
                [expected_finish_reason],
            )
            self.assertEqual(
                by_name["finished"], b"\x01" if output.finished else b"\x00"
            )
            self.assertEqual(
                _unpack_int32_le(by_name["prompt_token_num"]),
                [output.aux_info.input_len],
            )
            self.assertEqual(
                _unpack_int32_le(by_name["prompt_cached_token_num"]),
                [output.aux_info.reuse_len],
            )
            self.assertEqual(
                infer.parameters["prompt_token_num"].int64_param,
                output.aux_info.input_len,
            )
            self.assertEqual(
                infer.parameters["prompt_cached_token_num"].int64_param,
                output.aux_info.reuse_len,
            )
            self.assertEqual(
                infer.parameters["engine_cost_time_us"].int64_param,
                int(output.aux_info.cost_time * 1000),
            )
            if think_len is None:
                self.assertNotIn("generate_think_token_num", infer.parameters)
            else:
                self.assertEqual(
                    infer.parameters["generate_think_token_num"].int64_param,
                    think_len,
                )

        first_by_name = {
            frames[0]
            .infer_response.outputs[i]
            .name: (frames[0].infer_response.raw_output_contents[i])
            for i in range(len(frames[0].infer_response.outputs))
        }
        self.assertEqual(_unpack_int32_le(first_by_name["generated_ids"]), [1, 2])

    def test_image_tokens_in_stream_usage(self) -> None:
        image_output = GenerateOutput(
            aux_info=AuxInfo(
                input_len=3662, multimodal_lengths={MMUrlType.IMAGE: 3636}
            ),
        )
        finished_output = GenerateOutput(
            finished=True, aux_info=AuxInfo(input_len=3662)
        )
        for with_heartbeat in (False, True):
            with self.subTest(with_heartbeat=with_heartbeat):
                builder = StreamResponseBuilder(
                    dash_sc_request_id="image",
                    model_name="m",
                    request_log_tag="image",
                )
                if with_heartbeat:
                    heartbeat = builder.build(
                        GenerateOutputs(generate_outputs=[GenerateOutput()])
                    )
                image_frame = builder.build(
                    GenerateOutputs(generate_outputs=[image_output]),
                    token_ids=[1],
                )
                final_frame = builder.build(
                    GenerateOutputs(generate_outputs=[finished_output])
                )
                if with_heartbeat:
                    self.assertNotIn(
                        "image_tokens", heartbeat.infer_response.parameters
                    )
                for frame in (image_frame, final_frame):
                    self.assertEqual(
                        frame.infer_response.parameters["image_tokens"].int64_param,
                        3636,
                    )

    def test_explicit_image_tokens_take_precedence_over_aux_usage(self) -> None:
        builder = StreamResponseBuilder(
            dash_sc_request_id="image",
            model_name="m",
            request_log_tag="image",
            image_tokens=4,
        )
        output = GenerateOutput(
            aux_info=AuxInfo(multimodal_lengths={MMUrlType.IMAGE: 8})
        )
        frame = builder.build(GenerateOutputs(generate_outputs=[output]), token_ids=[1])
        self.assertEqual(frame.infer_response.parameters["image_tokens"].int64_param, 4)

    def test_stream_response_builder_removes_template_dynamic_parameter(self) -> None:
        output = GenerateOutput(
            output_ids=torch.tensor([1]),
            finished=False,
            aux_info=AuxInfo(input_len=1, reuse_len=0),
        )
        go = GenerateOutputs(generate_outputs=[output])
        static = {
            "dash_sc_request_id": "r",
            "model_name": "m",
            "request_log_tag": stream_log_tag(request_id_numeric=1, trace_id="r"),
        }
        builder = StreamResponseBuilder(**static)
        builder.build(go, token_ids=[1], generate_think_token_num=4)

        actual = builder.build(go, token_ids=[2], generate_think_token_num=None)
        infer = actual.infer_response
        self.assertNotIn("generate_think_token_num", infer.parameters)
        by_name = {
            infer.outputs[i].name: infer.raw_output_contents[i]
            for i in range(len(infer.outputs))
        }
        self.assertEqual(_unpack_int32_le(by_name["generated_ids"]), [2])


class FakeFirstPacketTest(TestCase):
    def _builder(self, **overrides):
        static = {
            "dash_sc_request_id": "fake-1",
            "model_name": "default",
            "request_log_tag": "fake-1",
        }
        static.update(overrides)
        return StreamResponseBuilder(**static)

    def test_multimodal_metadata_and_accounting(self) -> None:
        response = self._builder().build_fake_first_packet(
            prompt_token_num=1200,
            split_sizes=(600, 400),
            feature_hashes=tuple(range(1000)),
        )
        infer = response.infer_response
        self.assertEqual(infer.id, "fake-1")
        self.assertEqual(infer.model_name, "default")
        self.assertTrue(infer.parameters["estimated_usage"].bool_param)
        self.assertEqual(infer.parameters["prompt_token_num"].int64_param, 1200)
        self.assertEqual(infer.parameters["image_tokens"].int64_param, 1000)
        self.assertEqual(infer.parameters["incremental_output"].int64_param, 1)
        metadata = json.loads(infer.parameters["multimodal_metadata"].string_param)
        self.assertEqual(metadata["version"], 1)
        self.assertEqual([item["item_id"] for item in metadata["items"]], ["m0", "m1"])
        self.assertEqual(
            [item["llm_sequence_length"] for item in metadata["items"]], [600, 400]
        )
        self.assertTrue(all(len(item["mm_key"]) == 32 for item in metadata["items"]))
        self.assertNotEqual(
            metadata["items"][0]["mm_key"], metadata["items"][1]["mm_key"]
        )
        by_name = {
            output.name: raw
            for output, raw in zip(infer.outputs, infer.raw_output_contents)
        }
        generated = next(out for out in infer.outputs if out.name == "generated_ids")
        self.assertEqual(list(generated.shape), [1, 0])
        self.assertEqual(_unpack_int32_le(by_name["prompt_token_num"]), [1200])
        self.assertEqual(_unpack_int32_le(by_name["prompt_cached_token_num"]), [0])
        self.assertEqual(
            _unpack_int64_le(by_name["finish_reason"]),
            [int(LLMFinishReason.STREAMING)],
        )
        self.assertEqual(by_name["finished"], b"\x00")

    def test_text_only_metadata_is_empty(self) -> None:
        response = self._builder(is_streaming=False).build_fake_first_packet(
            prompt_token_num=7
        )
        infer = response.infer_response
        self.assertEqual(infer.parameters["image_tokens"].int64_param, 0)
        self.assertEqual(infer.parameters["incremental_output"].int64_param, 0)
        metadata = json.loads(infer.parameters["multimodal_metadata"].string_param)
        self.assertEqual(metadata, {"version": 1, "items": []})

    def test_fake_packet_does_not_initialize_template(self) -> None:
        builder = self._builder()
        builder.build_fake_first_packet(
            prompt_token_num=3, split_sizes=(2,), feature_hashes=(1, 2)
        )
        self.assertIsNone(builder._template)
        go = GenerateOutputs(
            generate_outputs=[
                GenerateOutput(
                    output_ids=torch.tensor([9]),
                    finished=True,
                    aux_info=AuxInfo(input_len=3, reuse_len=0),
                )
            ]
        )
        response = builder.build(go)
        self.assertEqual(
            response.infer_response.parameters["prompt_token_num"].int64_param, 3
        )


class PrependToGeneratedIdsTensorTest(TestCase):
    def _build_infer_with_generated_ids(self, ids: list[int]):
        out = GenerateOutput(
            output_ids=torch.tensor(ids, dtype=torch.int32) if ids else None,
            finished=True,
            aux_info=AuxInfo(input_len=0, reuse_len=0),
        )
        go = GenerateOutputs(generate_outputs=[out])
        resp = StreamResponseBuilder(
            dash_sc_request_id="r",
            model_name="m",
            request_log_tag=stream_log_tag(request_id_numeric=1, trace_id="r"),
        ).build(go)
        return resp.infer_response

    def test_prepend_list_success(self) -> None:
        infer = self._build_infer_with_generated_ids([7, 8, 9])
        self.assertTrue(prepend_to_generated_ids_tensor(infer, [100, 200]))
        by_name = {
            infer.outputs[i].name: infer.raw_output_contents[i]
            for i in range(len(infer.outputs))
        }
        self.assertEqual(
            _unpack_int32_le(by_name["generated_ids"]), [100, 200, 7, 8, 9]
        )
        gen_out = next(o for o in infer.outputs if o.name == "generated_ids")
        self.assertEqual(list(gen_out.shape), [1, 5])

    def test_prepend_empty_list_noop(self) -> None:
        infer = self._build_infer_with_generated_ids([7, 8, 9])
        self.assertFalse(prepend_to_generated_ids_tensor(infer, []))
        by_name = {
            infer.outputs[i].name: infer.raw_output_contents[i]
            for i in range(len(infer.outputs))
        }
        self.assertEqual(_unpack_int32_le(by_name["generated_ids"]), [7, 8, 9])

    def test_prepend_to_empty_tensor_noop(self) -> None:
        infer = self._build_infer_with_generated_ids([])
        self.assertFalse(prepend_to_generated_ids_tensor(infer, [100]))
        gen_out = next(o for o in infer.outputs if o.name == "generated_ids")
        self.assertEqual(list(gen_out.shape), [1, 0])

    def test_prepend_without_generated_ids_output_returns_false(self) -> None:
        resp = predict_v2_pb2.ModelStreamInferResponse()
        self.assertFalse(prepend_to_generated_ids_tensor(resp.infer_response, [100]))


class StreamLogTagTest(TestCase):
    def test_stream_log_tag_format(self) -> None:
        self.assertEqual(
            stream_log_tag(request_id_numeric=-1, trace_id="tid"),
            "request_id=-1 trace_id=tid",
        )


if __name__ == "__main__":
    main()
