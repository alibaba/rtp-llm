import asyncio
import base64
import json
from unittest import TestCase, main

from pydantic import ValidationError
from rtp_llm.anthropic import (
    AnthropicCountTokensRequest,
    AnthropicMessage,
    AnthropicMessagesRequest,
    AnthropicOutputTextBlock,
    AnthropicStreamTranslator,
    AnthropicTranslationError,
    AnthropicUsage,
    build_anthropic_usage,
    exception_to_anthropic_http,
    translate_anthropic_request,
    translate_openai_response,
)
from rtp_llm.anthropic.translator import _parse_tool_arguments
from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import ThinkingMode
from rtp_llm.openai.api_datatype import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    ChatMessage,
    ContentPartTypeEnum,
    DebugInfo,
    DeltaMessage,
    FinisheReason,
    FunctionCall,
    PromptTokensDetails,
    RoleEnum,
    ToolCall,
    UsageInfo,
)
from rtp_llm.openai.renderers.v41_recipe import resolve_thinking
from rtp_llm.openai.renderers.v41_stream import V41StreamParser
from rtp_llm.utils.concurrency_controller import ConcurrencyException


def _parse_sse_events(raw_events):
    parsed = []
    for raw in raw_events:
        lines = [line for line in raw.strip().split("\n") if line]
        assert (
            len(lines) == 2
            and lines[0].startswith("event: ")
            and lines[1].startswith("data: ")
        )
        parsed.append(
            (lines[0][len("event: ") :], json.loads(lines[1][len("data: ") :]))
        )
    return parsed


def _stream_chunk(delta, *, finish_reason=None, matched_stop=None, usage=None):
    return ChatCompletionStreamResponse(
        choices=[
            ChatCompletionResponseStreamChoice(
                index=0,
                delta=delta,
                finish_reason=finish_reason,
                matched_stop_sequence=matched_stop,
            )
        ],
        usage=usage,
    )


def _tc(index, tc_id, name, arguments):
    return ToolCall(
        index=index,
        id=tc_id,
        type="function",
        function=FunctionCall(name=name, arguments=arguments),
    )


class AnthropicTranslatorTest(TestCase):
    @staticmethod
    async def _collect_stream(translator, gen):
        return [ev async for ev in translator.stream(gen)]

    def _run_stream(self, chunks, **translator_kw):
        async def _gen():
            for ch in chunks:
                yield ch

        return _parse_sse_events(
            asyncio.run(
                self._collect_stream(AnthropicStreamTranslator(**translator_kw), _gen())
            )
        )

    def test_request_validation_and_constraints(self):
        self.assertIsNone(
            AnthropicCountTokensRequest(
                model="claude-test", messages=[{"role": "user", "content": "hi"}]
            ).max_tokens
        )
        with self.assertRaises(ValidationError):
            AnthropicMessagesRequest(
                model="claude-test", messages=[{"role": "user", "content": "hi"}]
            )

        hi_msg = [{"role": "user", "content": "hi"}]
        bad_payloads = [
            *[
                {"max_tokens": v, "messages": hi_msg}
                for v in (0, -5, True, 2_147_483_648)
            ],
            *[
                {"max_tokens": 16, "messages": m}
                for m in (
                    [],
                    [{"role": "system", "content": "nope"}],
                    [{"role": "assistant", "content": "first cannot be assistant"}],
                    [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": "tu_1",
                                    "name": "f",
                                    "input": {},
                                }
                            ],
                        }
                    ],
                    [
                        {"role": "user", "content": "hi"},
                        {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "tu_1",
                                    "content": "ok",
                                }
                            ],
                        },
                    ],
                    [
                        {"role": "user", "content": "hi"},
                        {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "url",
                                        "url": "https://example.com/a.png",
                                    },
                                }
                            ],
                        },
                    ],
                )
            ],
            *[
                {"max_tokens": 64, "messages": hi_msg, "thinking": t}
                for t in (
                    {"type": "enabled", "budget_tokens": 64},
                    {"type": "enabled", "budget_tokens": -10},
                    {"type": "enabled", "budget_tokens": 2_147_483_648},
                    {"type": "disabled", "budget_tokens": 32},
                    {"type": "adaptive", "budget_tokens": 0},
                    {"type": "adaptive", "budget_tokens": -1},
                )
            ],
            *[
                {"max_tokens": 64, "messages": hi_msg, **kw}
                for kw in (
                    {"temperature": 1.1},
                    {"temperature": 2.0},
                    {"temperature": -0.1},
                    {"temperature": float("nan")},
                    {"top_p": 1.1},
                    {"top_p": -0.1},
                    {"top_k": -1},
                    {"top_k": 2_147_483_648},
                    {"seed": 2**63},
                    {"seed": -(2**63) - 1},
                    {"stop_sequences": [""]},
                    {"stop_sequences": ["x" * 1025]},
                    {"stop_sequences": [f"s{i}" for i in range(17)]},
                    {"output_config": {"format": {"type": "json_schema"}}},
                    {
                        "output_config": {
                            "format": {"type": "json_schema", "schema": {}}
                        }
                    },
                    {"output_config": {"format": {"type": "invalid"}}},
                    {"tool_choice": {"type": "any"}},
                    {
                        "tools": [
                            {"name": "weather", "input_schema": {"type": "object"}}
                        ],
                        "tool_choice": {"type": "tool", "name": "missing"},
                    },
                )
            ],
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValidationError):
                    AnthropicMessagesRequest(model="m", **payload)

    def test_image_source_security_validation(self):
        bad_sources = [
            {"type": "url", "url": "/etc/passwd"},
            {"type": "url", "url": "file:///etc/passwd"},
            {"type": "url", "url": "oss://internal-bucket/secret.png"},
            {"type": "url", "url": "data:image/png;base64,QUJD"},
            {"type": "url", "url": "https:///no-host.png"},
            {"type": "url", "url": "https://example.com/" + "a" * 9000},
            {"type": "base64", "media_type": "text/plain", "data": "QUJD"},
            {"type": "base64", "media_type": "image/png,evil", "data": "QUJD"},
            {"type": "base64", "media_type": "image/png", "data": "not-valid-b64!"},
            {"type": "base64", "media_type": "image/png", "data": "   "},
        ]
        for source in bad_sources:
            with self.subTest(source=source):
                with self.assertRaises(ValidationError):
                    AnthropicMessagesRequest(
                        model="m",
                        max_tokens=32,
                        messages=[
                            {
                                "role": "user",
                                "content": [{"type": "image", "source": source}],
                            }
                        ],
                    )

        good_b64 = base64.b64encode(b"png-bytes").decode("ascii")
        req = AnthropicMessagesRequest(
            model="m",
            max_tokens=32,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": f" {good_b64[:4]}\n{good_b64[4:]} ",
                            },
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "url",
                                "url": "https://example.com/a.png",
                            },
                        },
                    ],
                }
            ],
        )
        parts = translate_anthropic_request(req).messages[0].content
        self.assertEqual(
            (parts[0].image_url.url, parts[1].image_url.url),
            (f"data:image/png;base64,{good_b64}", "https://example.com/a.png"),
        )

    def test_translate_multiturn_tool_and_system_and_thinking_and_multimodal(self):
        req = AnthropicMessagesRequest(
            model="qwen3-test",
            max_tokens=512,
            system=[
                {
                    "type": "text",
                    "text": "System part 1",
                    "cache_control": {"type": "ephemeral"},
                },
                {"type": "text", "text": "System part 2"},
            ],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect image:"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "QUJD",
                            },
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "url",
                                "url": "https://example.com/a.jpg",
                            },
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "Checking tools",
                            "signature": "sig",
                        },
                        {"type": "redacted_thinking", "data": "opaque"},
                        {"type": "text", "text": "Let me look that up."},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "get_weather",
                            "input": {"city": "Hangzhou"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [{"type": "text", "text": '{"temp": 22}'}],
                            "cache_control": {"type": "ephemeral"},
                        },
                        {"type": "text", "text": "Summarize now."},
                    ],
                },
            ],
            tools=[
                {
                    "name": "get_weather",
                    "description": "Lookup city weather",
                    "input_schema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            tool_choice={
                "type": "tool",
                "name": "get_weather",
                "disable_parallel_tool_use": True,
            },
            thinking={"type": "enabled", "budget_tokens": 128},
            temperature=0.0,
            top_p=0.9,
            top_k=1,
            stop_sequences=["DONE"],
            output_config={
                "format": {"type": "json_schema", "schema": {"type": "object"}},
                "effort": "high",
            },
            metadata={"user_id": "user-42"},
            service_tier="auto",
        )
        oai = translate_anthropic_request(req)
        self.assertEqual(
            (
                oai.model,
                oai.max_tokens,
                oai.temperature,
                oai.top_p,
                oai.top_k,
                oai.stop,
                oai.user,
            ),
            ("qwen3-test", 512, 0.0, 0.9, 1, ["DONE"], "user-42"),
        )
        self.assertEqual(
            (
                oai.enable_thinking,
                oai.thinking_budget,
                oai.chat_template_kwargs,
                oai.extra_configs,
            ),
            (True, 128, {"enable_thinking": True}, None),
        )
        self.assertEqual(
            (
                oai.get_explicit_thinking_mode(),
                oai.parallel_tool_calls,
                oai.reasoning_effort,
            ),
            (ThinkingMode.ENABLED, False, "high"),
        )
        self.assertEqual(
            oai.tool_choice, {"type": "function", "function": {"name": "get_weather"}}
        )
        self.assertEqual(
            (oai.response_format.type, oai.response_format.json_schema.schema_),
            ("json_schema", {"type": "object"}),
        )
        self.assertEqual(resolve_thinking(oai.model_dump(), False), (True, 75))

        self.assertEqual(
            [m.role for m in oai.messages],
            [
                RoleEnum.system,
                RoleEnum.user,
                RoleEnum.assistant,
                RoleEnum.tool,
                RoleEnum.user,
            ],
        )
        self.assertEqual(oai.messages[0].content, "System part 1\n\nSystem part 2")
        self.assertIsInstance(oai.messages[1].content, list)
        self.assertEqual(
            (
                oai.messages[1].content[1].image_url.url,
                oai.messages[1].content[2].image_url.url,
            ),
            ("data:image/png;base64,QUJD", "https://example.com/a.jpg"),
        )
        self.assertEqual(
            (
                oai.messages[2].reasoning_content,
                oai.messages[2].content,
                oai.messages[2].tool_calls[0].id,
            ),
            ("Checking tools", "Let me look that up.", "toolu_1"),
        )
        self.assertEqual(
            json.loads(oai.messages[2].tool_calls[0].function.arguments),
            {"city": "Hangzhou"},
        )
        self.assertEqual(
            (
                oai.messages[3].tool_call_id,
                oai.messages[3].content,
                oai.messages[4].content,
            ),
            ("toolu_1", '{"temp": 22}', "Summarize now."),
        )

        # Thinking disabled + tool_choice none omits tools
        oai_dis = translate_anthropic_request(
            AnthropicMessagesRequest(
                model="m",
                max_tokens=32,
                messages=[
                    {"role": "user", "content": [{"type": "text", "text": "only text"}]}
                ],
                tools=[{"name": "t", "input_schema": {"type": "object"}}],
                thinking={"type": "disabled"},
                tool_choice={"type": "none"},
                output_config={"format": {"type": "text"}},
            )
        )
        self.assertEqual(
            (
                oai_dis.enable_thinking,
                oai_dis.thinking_budget,
                oai_dis.chat_template_kwargs,
                oai_dis.get_explicit_thinking_mode(),
            ),
            (False, 0, {"enable_thinking": False}, ThinkingMode.DISABLED),
        )
        self.assertEqual(resolve_thinking(oai_dis.model_dump(), True), (False, 75))
        self.assertEqual(
            (
                oai_dis.messages[0].content,
                oai_dis.tool_choice,
                oai_dis.tools,
                oai_dis.response_format.type,
            ),
            ("only text", "none", None, "text"),
        )

        # Thinking adaptive: must NOT put "thinking_mode": "adaptive" into chat_template_kwargs
        oai_ad = translate_anthropic_request(
            AnthropicMessagesRequest(
                model="m",
                max_tokens=128,
                messages=[{"role": "user", "content": "hi"}],
                thinking={"type": "adaptive", "budget_tokens": 32},
                tools=[{"name": "t", "input_schema": {"type": "object"}}],
                tool_choice={"type": "any", "disable_parallel_tool_use": False},
            )
        )
        self.assertEqual(
            (
                oai_ad.thinking,
                oai_ad.enable_thinking,
                oai_ad.thinking_budget,
                oai_ad.chat_template_kwargs,
            ),
            (None, None, 32, None),
        )
        self.assertEqual(
            (oai_ad.extra_configs.thinking_mode, oai_ad.get_explicit_thinking_mode()),
            (ThinkingMode.ADAPTIVE, ThinkingMode.ADAPTIVE),
        )
        self.assertEqual(resolve_thinking(oai_ad.model_dump(), False), (False, 75))
        self.assertEqual(
            (oai_ad.tool_choice, oai_ad.parallel_tool_calls), ("required", True)
        )

    def test_translate_user_assistant_and_count_tokens_edge_cases(self):
        count_req = AnthropicCountTokensRequest(
            model="m",
            system=[{"type": "text", "text": ""}],
            messages=[
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "hmm"},
                        {"type": "redacted_thinking", "data": "secret"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_err",
                            "is_error": True,
                            "content": "timeout",
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_empty_err",
                            "is_error": True,
                            "content": None,
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_img_err",
                            "is_error": True,
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "url",
                                        "url": "https://example.com/err.png",
                                    },
                                }
                            ],
                        },
                        {"type": "text", "text": ""},
                    ],
                },
            ],
            tools=[{"name": "f", "input_schema": {"type": "object"}}],
            tool_choice={"type": "auto", "disable_parallel_tool_use": True},
        )
        oai = translate_anthropic_request(count_req)
        self.assertEqual((oai.max_tokens, oai.parallel_tool_calls), (None, False))
        self.assertIsNone(oai.top_p)
        self.assertEqual(
            [m.role for m in oai.messages],
            [
                RoleEnum.user,
                RoleEnum.assistant,
                RoleEnum.tool,
                RoleEnum.tool,
                RoleEnum.tool,
            ],
        )
        self.assertEqual(
            (oai.messages[1].content, oai.messages[1].reasoning_content), ("", "hmm")
        )
        self.assertEqual(
            (oai.messages[2].content, oai.messages[3].content),
            ("[Tool Error]: timeout", "[Tool Error]"),
        )
        self.assertEqual(
            (
                oai.messages[4].content[0].type,
                oai.messages[4].content[0].text,
                oai.messages[4].content[1].type,
            ),
            (ContentPartTypeEnum.text, "[Tool Error]: ", ContentPartTypeEnum.image_url),
        )

    def test_translate_openai_response_variants_and_stop_sequences(self):
        resp = ChatCompletionResponse(
            model="backend-model",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    finish_reason=FinisheReason.tool_calls,
                    message=ChatMessage(
                        role=RoleEnum.assistant,
                        reasoning_content="step 1",
                        content="Done.",
                        tool_calls=[_tc(0, "call_abc", "calc", '{"x": 1}')],
                    ),
                )
            ],
            usage=UsageInfo(
                prompt_tokens=100,
                completion_tokens=25,
                total_tokens=125,
                prompt_tokens_details=PromptTokensDetails(cached_tokens=40),
            ),
        )
        msg = translate_openai_response(resp, model="claude-req")
        wire = msg.to_wire_dict()
        self.assertTrue(
            msg.id.startswith("msg_")
            and "stop_sequence" in wire
            and wire["stop_sequence"] is None
        )
        self.assertEqual(
            (msg.model, msg.stop_reason, msg.stop_sequence),
            ("claude-req", "tool_use", None),
        )
        self.assertEqual(
            (
                msg.usage.input_tokens,
                msg.usage.cache_read_input_tokens,
                msg.usage.output_tokens,
            ),
            (60, 40, 25),
        )
        self.assertEqual(
            [b.type for b in msg.content], ["thinking", "text", "tool_use"]
        )

        # Length precedence, choice matched_stop_sequence without DebugInfo, and DebugInfo fallback
        for finish_reason, matched_stop, debug_info, exp_reason, exp_stop in (
            (FinisheReason.length, "<STOP>", None, "max_tokens", None),
            (FinisheReason.stop, "<STOP>", None, "stop_sequence", "<STOP>"),
            (
                FinisheReason.stop,
                None,
                DebugInfo(raw_output=["hello<STOP>"]),
                "stop_sequence",
                "<STOP>",
            ),
        ):
            r = ChatCompletionResponse(
                choices=[
                    ChatCompletionResponseChoice(
                        index=0,
                        message=ChatMessage(role=RoleEnum.assistant, content="hello"),
                        finish_reason=finish_reason,
                        matched_stop_sequence=matched_stop,
                    )
                ],
                usage=UsageInfo(prompt_tokens=3, completion_tokens=2),
                debug_info=debug_info,
            )
            m = translate_openai_response(r, model="m", stop_sequences=["<STOP>"])
            self.assertEqual((m.stop_reason, m.stop_sequence), (exp_reason, exp_stop))

    def test_v41_stream_parser_tracks_matched_stop_sequence(self):
        parser = V41StreamParser(thinking=False, stop=("DONE",))
        self.assertEqual([d.text for d in parser.feed("AnswerDONEignored")], ["Answer"])
        self.assertEqual((parser.stopped, parser.matched_stop), (True, "DONE"))

    def test_streaming_state_machine_and_tool_continuation_and_stop_sequences(self):
        events = self._run_stream(
            [
                _stream_chunk(DeltaMessage(role=RoleEnum.assistant, content="")),
                _stream_chunk(
                    DeltaMessage(
                        reasoning_content="Let me think", content="Calling tools:"
                    ),
                    usage=UsageInfo(
                        prompt_tokens=30,
                        completion_tokens=8,
                        total_tokens=38,
                        prompt_tokens_details=PromptTokensDetails(cached_tokens=10),
                    ),
                ),
                _stream_chunk(
                    DeltaMessage(tool_calls=[_tc(0, "toolu_a", "fn_a", '{"city": ')]),
                    usage=UsageInfo(
                        prompt_tokens=30, completion_tokens=16, total_tokens=46
                    ),
                ),
                _stream_chunk(
                    DeltaMessage(
                        tool_calls=[
                            _tc(0, None, "fn_a", '"NYC"}'),
                            _tc(1, "toolu_b", "fn_b", '{"n": 2}'),
                        ]
                    ),
                    finish_reason=FinisheReason.tool_calls,
                    usage=UsageInfo(
                        prompt_tokens=30, completion_tokens=24, total_tokens=54
                    ),
                ),
            ],
            model="claude-stream",
        )
        starts = [p for n, p in events if n == "content_block_start"]
        stops = [p for n, p in events if n == "content_block_stop"]
        self.assertEqual(
            ([s["index"] for s in starts], [s["index"] for s in stops]),
            ([0, 1, 2, 3], [0, 1, 2, 3]),
        )
        self.assertEqual(
            [s["content_block"]["type"] for s in starts],
            ["thinking", "text", "tool_use", "tool_use"],
        )

        # Streaming stop_sequences without DebugInfo
        stop_ev = self._run_stream(
            [
                _stream_chunk(
                    DeltaMessage(content="Hi"),
                    finish_reason=FinisheReason.stop,
                    matched_stop="STOP",
                    usage=UsageInfo(prompt_tokens=4, completion_tokens=2),
                )
            ],
            model="m",
            stop_sequences=["STOP"],
        )
        self.assertEqual(
            stop_ev[-2][1]["delta"],
            {"stop_reason": "stop_sequence", "stop_sequence": "STOP"},
        )

        # Continuation with empty tc.id == "" keeps active tool block open
        empty_id_ev = self._run_stream(
            [
                _stream_chunk(
                    DeltaMessage(tool_calls=[_tc(0, "call_1", "fn", '{"x":')]),
                    usage=UsageInfo(prompt_tokens=5, completion_tokens=2),
                ),
                _stream_chunk(
                    DeltaMessage(tool_calls=[_tc(0, "", None, " 1}")]),
                    finish_reason=FinisheReason.tool_calls,
                    usage=UsageInfo(prompt_tokens=5, completion_tokens=4),
                ),
            ],
            model="m",
        )
        e_starts = [p for n, p in empty_id_ev if n == "content_block_start"]
        self.assertEqual(
            (len(e_starts), e_starts[0]["content_block"]["id"]), (1, "call_1")
        )
        self.assertEqual(
            "".join(
                p["delta"]["partial_json"]
                for n, p in empty_id_ev
                if n == "content_block_delta"
            ),
            '{"x": 1}',
        )

        # Multi-chunk legacy delta.function_call reuses one synthesized toolu_ ID
        leg_ev = self._run_stream(
            [
                _stream_chunk(
                    DeltaMessage(
                        function_call=FunctionCall(name="calc", arguments='{"a":')
                    ),
                    usage=UsageInfo(prompt_tokens=4, completion_tokens=2),
                ),
                _stream_chunk(
                    DeltaMessage(
                        function_call=FunctionCall(name=None, arguments=" 1}")
                    ),
                    finish_reason=FinisheReason.function_call,
                    usage=UsageInfo(prompt_tokens=4, completion_tokens=4),
                ),
            ],
            model="m",
        )
        l_starts = [p for n, p in leg_ev if n == "content_block_start"]
        self.assertEqual(
            (len(l_starts), l_starts[0]["content_block"]["name"]), (1, "calc")
        )
        self.assertTrue(l_starts[0]["content_block"]["id"].startswith("toolu_"))
        self.assertEqual(
            "".join(
                p["delta"]["partial_json"]
                for n, p in leg_ev
                if n == "content_block_delta"
            ),
            '{"a": 1}',
        )

    def test_streaming_tool_continuation_with_same_chunk_text_does_not_split_tool_block(
        self,
    ):
        # Active tool_use followed by a chunk containing both argument continuation and
        # trailing text + a new tool call must flush the active tool_use args first.
        events = self._run_stream(
            [
                _stream_chunk(
                    DeltaMessage(tool_calls=[_tc(0, "call_1", "fn_a", '{"city": ')]),
                    usage=UsageInfo(prompt_tokens=10, completion_tokens=4),
                ),
                _stream_chunk(
                    DeltaMessage(
                        content="Between",
                        tool_calls=[
                            _tc(0, None, "fn_a", '"NYC"}'),
                            _tc(1, "call_2", "fn_b", '{"n": 2}'),
                        ],
                    ),
                    finish_reason=FinisheReason.tool_calls,
                    usage=UsageInfo(prompt_tokens=10, completion_tokens=12),
                ),
            ],
            model="m",
        )
        starts = [p for n, p in events if n == "content_block_start"]
        self.assertEqual(
            [(s["index"], s["content_block"]["type"]) for s in starts],
            [(0, "tool_use"), (1, "text"), (2, "tool_use")],
        )
        self.assertEqual(
            (starts[0]["content_block"]["id"], starts[0]["content_block"]["name"]),
            ("call_1", "fn_a"),
        )
        self.assertEqual(
            (starts[2]["content_block"]["id"], starts[2]["content_block"]["name"]),
            ("call_2", "fn_b"),
        )
        deltas_by_idx = {}
        for name, payload in events:
            if name == "content_block_delta":
                deltas_by_idx.setdefault(payload["index"], []).append(payload["delta"])
        self.assertEqual(
            "".join(d["partial_json"] for d in deltas_by_idx[0]),
            '{"city": "NYC"}',
        )
        self.assertEqual(
            "".join(d["text"] for d in deltas_by_idx[1]),
            "Between",
        )
        self.assertEqual(
            "".join(d["partial_json"] for d in deltas_by_idx[2]),
            '{"n": 2}',
        )

        # Active tool_use + reasoning_content + content + legacy function_call continuation
        for make_second_delta in (
            lambda: DeltaMessage(
                reasoning_content="Wait",
                content="Done.",
                tool_calls=[_tc(0, "", None, ' "Paris"}')],
            ),
            lambda: DeltaMessage(
                reasoning_content="Wait",
                content="Done.",
                function_call=FunctionCall(name=None, arguments=' "Paris"}'),
            ),
        ):
            ev2 = self._run_stream(
                [
                    _stream_chunk(
                        DeltaMessage(
                            tool_calls=[_tc(0, "call_leg", "weather", '{"city":')]
                        ),
                        usage=UsageInfo(prompt_tokens=5, completion_tokens=2),
                    ),
                    _stream_chunk(
                        make_second_delta(),
                        finish_reason=FinisheReason.tool_calls,
                        usage=UsageInfo(prompt_tokens=5, completion_tokens=8),
                    ),
                ],
                model="m",
            )
            st2 = [p for n, p in ev2 if n == "content_block_start"]
            self.assertEqual(
                [(s["index"], s["content_block"]["type"]) for s in st2],
                [(0, "tool_use"), (1, "thinking"), (2, "text")],
            )
            d2 = {}
            for name, payload in ev2:
                if name == "content_block_delta":
                    d2.setdefault(payload["index"], []).append(payload["delta"])
            self.assertEqual(
                "".join(d["partial_json"] for d in d2[0]),
                '{"city": "Paris"}',
            )
            self.assertEqual(
                "".join(d["thinking"] for d in d2[1] if d["type"] == "thinking_delta"),
                "Wait",
            )
            self.assertEqual("".join(d["text"] for d in d2[2]), "Done.")

        # Non-continuation new tool index alongside text still emits text before the new tool.
        ev3 = self._run_stream(
            [
                _stream_chunk(
                    DeltaMessage(tool_calls=[_tc(0, "call_1", "fn_a", '{"a": 1}')]),
                    usage=UsageInfo(prompt_tokens=4, completion_tokens=2),
                ),
                _stream_chunk(
                    DeltaMessage(
                        content="Next:",
                        tool_calls=[_tc(1, "call_2", "fn_b", '{"b": 2}')],
                    ),
                    finish_reason=FinisheReason.tool_calls,
                    usage=UsageInfo(prompt_tokens=4, completion_tokens=6),
                ),
            ],
            model="m",
        )
        st3 = [p for n, p in ev3 if n == "content_block_start"]
        self.assertEqual(
            [(s["index"], s["content_block"]["type"]) for s in st3],
            [(0, "tool_use"), (1, "text"), (2, "tool_use")],
        )

    def test_streaming_empty_zero_chunk_and_length_and_cancel(self):
        events = self._run_stream([], model="m")
        self.assertEqual(
            [n for n, _ in events],
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ],
        )

        async def cancel_gen():
            yield _stream_chunk(
                DeltaMessage(content="x"),
                usage=UsageInfo(prompt_tokens=2, completion_tokens=1),
            )
            raise asyncio.CancelledError("cancelled")

        with self.assertRaises(asyncio.CancelledError):
            asyncio.run(
                self._collect_stream(AnthropicStreamTranslator(model="m"), cancel_gen())
            )

    def test_streaming_reports_prompt_usage_when_it_arrives_after_content(self):
        events = self._run_stream(
            [
                _stream_chunk(DeltaMessage(reasoning_content="think")),
                _stream_chunk(
                    DeltaMessage(content="answer"),
                    usage=UsageInfo(
                        prompt_tokens=10,
                        completion_tokens=3,
                        prompt_tokens_details=PromptTokensDetails(cached_tokens=2),
                    ),
                ),
            ],
            model="m",
        )
        self.assertEqual(events[-2][0], "message_delta")
        self.assertEqual(
            events[-2][1]["usage"],
            {"input_tokens": 8, "cache_read_input_tokens": 2, "output_tokens": 3},
        )

    def test_usage_and_tool_arg_helpers(self):
        self.assertEqual(
            build_anthropic_usage(None, output_tokens_override=3),
            AnthropicUsage(input_tokens=0, output_tokens=3, cache_read_input_tokens=0),
        )
        clamped = build_anthropic_usage(
            UsageInfo(
                prompt_tokens=5,
                completion_tokens=2,
                prompt_tokens_details=PromptTokensDetails(cached_tokens=20),
            )
        )
        self.assertEqual(
            (clamped.input_tokens, clamped.cache_read_input_tokens), (0, 20)
        )
        for raw, exp in (
            (None, {}),
            ("  ", {}),
            ("{bad", {}),
            ("[1, 2]", {"value": [1, 2]}),
            ({"a": 1}, {"a": 1}),
        ):
            self.assertEqual(_parse_tool_arguments(raw), exp)

    def test_exception_mapping_sanitizes_internal_details(self):
        cases = [
            (
                ConcurrencyException("secret internal limit detail"),
                429,
                "overloaded_error",
                None,
                "secret",
            ),
            (
                AnthropicTranslationError("bad translated field"),
                400,
                "invalid_request_error",
                "bad translated field",
                None,
            ),
            (
                FtRuntimeException(ExceptionType.INVALID_PARAMS, "bad param"),
                400,
                "invalid_request_error",
                None,
                None,
            ),
            (
                FtRuntimeException(ExceptionType.UNSUPPORTED_OPERATION, "unsupported"),
                400,
                "invalid_request_error",
                None,
                None,
            ),
            (
                FtRuntimeException(
                    ExceptionType.RESOURCE_EXHAUSTED, "secret host 10.0.0.1 full"
                ),
                529,
                "overloaded_error",
                None,
                "10.0.0.1",
            ),
            (
                FtRuntimeException(
                    ExceptionType.GENERATE_TIMEOUT, "secret backend 1.2.3.4 timed out"
                ),
                504,
                "api_error",
                None,
                "1.2.3.4",
            ),
            (
                FtRuntimeException(
                    ExceptionType.CANCELLED_ERROR, "secret internal cancel"
                ),
                499,
                "api_error",
                None,
                "secret",
            ),
            (
                ValueError("secret internal parse error /mnt/model"),
                500,
                "api_error",
                "Internal server error",
                None,
            ),
            (
                RuntimeError("boom /internal/traceback"),
                500,
                "api_error",
                "Internal server error",
                None,
            ),
            (
                FtRuntimeException(
                    ExceptionType.EXECUTION_EXCEPTION, "CUDA error at secret path"
                ),
                500,
                "api_error",
                "Internal server error",
                None,
            ),
        ]
        for exc, exp_code, exp_type, exp_msg, forbidden in cases:
            with self.subTest(exc=type(exc).__name__):
                code, body = exception_to_anthropic_http(exc)
                self.assertEqual((code, body["error"]["type"]), (exp_code, exp_type))
                if exp_msg is not None:
                    self.assertEqual(body["error"]["message"], exp_msg)
                if forbidden is not None:
                    self.assertNotIn(forbidden, body["error"]["message"])

        wire = AnthropicMessage(
            id="msg_1",
            model="m",
            content=[AnthropicOutputTextBlock(text="ok")],
            stop_reason="end_turn",
            stop_sequence=None,
            usage=AnthropicUsage(input_tokens=1, output_tokens=1),
        ).to_wire_dict()
        self.assertEqual(
            (wire["stop_sequence"], wire["stop_reason"]), (None, "end_turn")
        )


if __name__ == "__main__":
    main()
