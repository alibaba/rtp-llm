"""Golden prompt rendering and streaming parser tests for Inkling2Renderer."""

from __future__ import annotations

import asyncio
import json
import random
import unittest
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers.utils.chat_template_utils import _compile_jinja_template

from rtp_llm.config.exceptions import FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig, ThinkingMode
from rtp_llm.config.py_config_modules import GenerateEnvConfig
from rtp_llm.openai.api_datatype import (
    AudioURL,
    ChatCompletionRequest,
    ChatMessage,
    ContentPart,
    ContentPartTypeEnum,
    FinisheReason,
    FunctionCall,
    GPTFunctionDefinition,
    GPTToolDefinition,
    ImageURL,
    MMPreprocessConfigPart,
    RoleEnum,
    ThinkingConfig,
    ToolCall,
)
from rtp_llm.openai.openai_endpoint import OpenaiEndpoint
from rtp_llm.openai.renderer_factory_register import (
    _renderer_factory,
    ensure_renderer_registered,
)
from rtp_llm.openai.renderers.custom_renderer import RendererParams
from rtp_llm.openai.renderers.inkling2_renderer import (
    BEGIN_OF_TEXT_TOKEN,
    CONTENT_IMAGE_TOKEN,
    CONTENT_INVOKE_TOOL_JSON_TOKEN,
    CONTENT_INVOKE_TOOL_TEXT_TOKEN,
    CONTENT_TEXT_TOKEN,
    CONTENT_THINKING_TOKEN,
    CONTENT_TOOL_ERROR_TOKEN,
    CONTENT_XML_TOKEN,
    END_MESSAGE_TOKEN,
    END_MESSAGE_TOKEN_ID,
    EOS_TOKEN,
    EOS_TOKEN_ID,
    IMAGE_PLACEHOLDER_TOKEN,
    IMAGE_PLACEHOLDER_TOKEN_ID,
    MESSAGE_MODEL_TOKEN,
    MESSAGE_SYSTEM_TOKEN,
    MESSAGE_TOOL_TOKEN,
    MESSAGE_USER_TOKEN,
    Inkling2Renderer,
    Inkling2StreamParser,
)
from rtp_llm.utils.base_model_datatypes import (
    AuxInfo,
    GenerateOutput,
    GenerateOutputs,
    MMUrlType,
)

# Authoritative Inkling-2 chat_template.jinja used as golden oracle in unit tests.
INKLING2_CHAT_TEMPLATE_JINJA = (
    '{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7,'
    ' "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}\n'
    '{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>",'
    ' "system": "<|message_system|>", "tool": "<|message_tool|>"} -%}\n'
    r"""
{%- macro emit_thinking_effort() -%}
    {%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
    {%- if eff is string -%}
        {%- set key = eff | trim -%}
        {%- if key not in effort_map -%}
            {{- raise_exception("Unknown reasoning_effort: " ~ eff) -}}
        {%- endif -%}
        {%- set num = effort_map[key] -%}
    {%- else -%}
        {%- set num = eff | float -%}
    {%- endif -%}
    {%- if num < 0.0 or num > 0.99 -%}
        {{- raise_exception("reasoning_effort must be in [0.0, 0.99]") -}}
    {%- endif -%}
    {{- "<|message_system|><|content_text|>Thinking effort level: " -}}
    {%- if num == 0.0 -%}0{%- else -%}{{ num }}{%- endif -%}
    {{- "<|end_message|>" -}}
{%- endmacro -%}

{%- if tools -%}
    {%- set tool_state = namespace(specs=[]) -%}
    {%- for tool in tools -%}
        {%- set fn = tool.function if tool.function is defined else tool -%}
        {%- set spec = {
            "description": (fn.description if fn.description is defined and fn.description else ""),
            "name": fn.name,
            "parameters": (fn.parameters if fn.parameters is defined and fn.parameters else {}),
            "type": (tool.type if tool.type is defined and tool.type else "function"),
        } -%}
        {%- set tool_state.specs = tool_state.specs + [spec] -%}
    {%- endfor -%}
    {{- "<|message_system|>tool_declare<|content_xml|>" -}}
    {{- tool_state.specs | tojson(sort_keys=true, separators=(",", ":")) -}}
    {{- "<|end_message|>" -}}
{%- endif -%}

{%- set state = namespace(effort_emitted=false) -%}
{%- for message in messages -%}
    {%- if message.role not in role_token -%}
        {{- raise_exception("Unknown message role: " ~ message.role) -}}
    {%- endif -%}
    {%- if not state.effort_emitted and message.role != "system" -%}
        {{- emit_thinking_effort() -}}
        {%- set state.effort_emitted = true -%}
    {%- endif -%}

    {%- set header = namespace(text=role_token[message.role]) -%}
    {%- if message.role == "tool" -%}
        {%- if message.name is defined and message.name -%}
            {%- set header.text = header.text ~ message.name -%}
        {%- elif message.tool_call_id is defined and message.tool_call_id -%}
            {%- for prev in messages -%}
                {%- if prev.role == "assistant" and prev.tool_calls -%}
                    {%- for tc in prev.tool_calls -%}
                        {%- if tc.id is defined and tc.id == message.tool_call_id and tc.function.name is defined -%}
                            {%- set header.text = header.text ~ tc.function.name -%}
                        {%- endif -%}
                    {%- endfor -%}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
    {%- elif message.role == "assistant" and message.name is defined and message.name -%}
        {%- set header.text = header.text ~ message.name -%}
    {%- endif -%}
    {%- set rtok = header.text -%}
    {%- set rendered -%}

    {%- if message.role == "assistant" and message.reasoning_content is defined and message.reasoning_content -%}
        {{- rtok ~ "<|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}
    {%- endif -%}

"""
    "    {%- if message.content is string and (message.content or not"
    ' (message.role == "assistant" and (message.tool_calls or message.reasoning_content))) -%}\n'
    r"""        {{- rtok ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}
    {%- elif message.content -%}
        {%- for part in message.content -%}
            {%- if part is string -%}
                {{- rtok ~ "<|content_text|>" ~ part ~ "<|end_message|>" -}}
            {%- elif part.type is not defined or part.type in ("text", "input_text") -%}
                {%- set text_part = (part.text if part.text is defined and part.text is string else "") -%}
                {{- rtok ~ "<|content_text|>" ~ text_part ~ "<|end_message|>" -}}
            {%- elif part.type in ("image", "input_image", "image_url") -%}
                {%- if message.role not in ("user", "tool") -%}
                    {{- raise_exception("Image content is only supported for user and tool messages") -}}
                {%- endif -%}
                {{- rtok ~ "<|content_image|><|unused_200054|><|end_message|>" -}}
            {%- elif part.type in ("audio", "input_audio", "audio_url") -%}
                {{- raise_exception("Inkling 2 does not accept audio input") -}}
            {%- else -%}
                {{- raise_exception("Unsupported content part type: " ~ part.type) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}

    {%- if message.role == "assistant" and message.tool_calls -%}
        {%- for tc in message.tool_calls -%}
            {%- set fn = tc.function -%}
            {%- if fn.name is not defined or fn.name is not string -%}
                {{- raise_exception("tool call function name must be a string") -}}
            {%- endif -%}
            {%- if message.name is defined and message.name and message.name != fn.name -%}
                {{- raise_exception("assistant name " ~ message.name ~ " does not match its tool call " ~ fn.name) -}}
            {%- endif -%}
            {%- set args = fn.arguments if fn.arguments is defined and fn.arguments else {} -%}
            {%- if args is string -%}
"""
    '                {{- raise_exception("tool call arguments must be a parsed object,'
    ' not a JSON string; canonicalize upstream") -}}\n'
    r"""            {%- endif -%}
            {%- if args is not mapping -%}
                {{- raise_exception("tool call arguments must be an object") -}}
            {%- endif -%}
            {{- "<|message_model|>" ~ fn.name ~ "<|content_invoke_tool_json|>" -}}
            {{- '{"name":' ~ (fn.name | tojson(sort_keys=true, separators=(",", ":"))) ~ ',"args":' -}}
            {{- "{" -}}
            {%- for key, value in args | dictsort(case_sensitive=true) -%}
                {{- (key | tojson) ~ ":" ~ (value | tojson(separators=(",", ":"))) -}}
                {%- if not loop.last -%},{%- endif -%}
            {%- endfor -%}
            {{- "}}<|end_message|>" -}}
        {%- endfor -%}
    {%- endif -%}

    {%- if message.role == "assistant" -%}
        {{- "<|content_model_end_sampling|>" -}}
    {%- endif -%}
    {%- endset -%}
    {%- if message.role == "assistant" -%}
        {%- generation -%}{{- rendered -}}{%- endgeneration -%}
    {%- else -%}
        {{- rendered -}}
    {%- endif -%}
{%- endfor -%}

{%- if not state.effort_emitted -%}
    {{- emit_thinking_effort() -}}
{%- endif -%}"""
)


class _StubInkling2Tokenizer:
    """Deterministic special-token-aware stub tokenizer for isolated renderer tests."""

    SPECIAL_TOKENS: Dict[str, int] = {
        "<|endoftext|>": 199999,
        MESSAGE_USER_TOKEN: 200000,
        MESSAGE_MODEL_TOKEN: 200001,
        MESSAGE_SYSTEM_TOKEN: 200002,
        MESSAGE_TOOL_TOKEN: 200003,
        CONTENT_TEXT_TOKEN: 200004,
        CONTENT_IMAGE_TOKEN: 200005,
        EOS_TOKEN: EOS_TOKEN_ID,
        CONTENT_THINKING_TOKEN: 200008,
        END_MESSAGE_TOKEN: END_MESSAGE_TOKEN_ID,
        CONTENT_TOOL_ERROR_TOKEN: 200022,
        CONTENT_XML_TOKEN: 200024,
        BEGIN_OF_TEXT_TOKEN: 200028,
        CONTENT_INVOKE_TOOL_JSON_TOKEN: 200049,
        IMAGE_PLACEHOLDER_TOKEN: IMAGE_PLACEHOLDER_TOKEN_ID,
        CONTENT_INVOKE_TOOL_TEXT_TOKEN: 200057,
    }

    def __init__(self) -> None:
        self.chat_template = None
        self.eos_token_id = EOS_TOKEN_ID
        self.eos_token = EOS_TOKEN
        self.pad_token_id = 199999
        self._id_to_special = {v: k for k, v in self.SPECIAL_TOKENS.items()}
        self._specials_sorted = sorted(
            self.SPECIAL_TOKENS.keys(), key=len, reverse=True
        )
        self._byte_offset = 100

    def convert_tokens_to_ids(self, token: str) -> Optional[int]:
        return self.SPECIAL_TOKENS[token] if token in self.SPECIAL_TOKENS else None

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids: List[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for sp in self._specials_sorted:
                if text.startswith(sp, i):
                    ids.append(self.SPECIAL_TOKENS[sp])
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                for b in text[i].encode("utf-8"):
                    ids.append(self._byte_offset + b)
                i += 1
        return ids

    def decode(self, token_ids: Any, skip_special_tokens: bool = False) -> str:
        if type(token_ids) is int:
            token_ids = [token_ids]
        parts: List[str] = []
        byte_buf = bytearray()

        def _flush_bytes() -> None:
            if byte_buf:
                parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in token_ids:
            if tid in self._id_to_special:
                _flush_bytes()
                if not skip_special_tokens:
                    parts.append(self._id_to_special[tid])
            elif self._byte_offset <= tid < self._byte_offset + 256:
                byte_buf.append(tid - self._byte_offset)
        _flush_bytes()
        return "".join(parts)

    def tokenize(self, text: str) -> List[int]:
        return self.encode(text, add_special_tokens=False)


def _make_renderer(
    model_type: str = "inkling2",
) -> Tuple[Inkling2Renderer, _StubInkling2Tokenizer]:
    tok = _StubInkling2Tokenizer()
    params = RendererParams(
        model_type=model_type,
        max_seq_len=32768,
        eos_token_id=EOS_TOKEN_ID,
        stop_word_ids_list=[],
    )
    renderer = Inkling2Renderer(tok, params, GenerateEnvConfig())  # type: ignore[arg-type]
    return renderer, tok


def _make_token_stream(
    tok: _StubInkling2Tokenizer,
    chunks: List[str],
    input_len: int = 16,
    append_eos: bool = True,
):
    async def _gen():
        total_out = 0
        all_chunks = list(chunks) + ([EOS_TOKEN] if append_eos else [])
        for chunk in all_chunks:
            ids = tok.encode(chunk, add_special_tokens=False)
            if not ids:
                continue
            total_out += len(ids)
            aux = AuxInfo(input_len=input_len, output_len=total_out, reuse_len=0)
            out = GenerateOutput(
                output_ids=torch.tensor([ids], dtype=torch.int32),
                aux_info=aux,
            )
            yield GenerateOutputs(generate_outputs=[out])

    return _gen()


class Inkling2RendererRegistrationAndStopWordsTest(unittest.TestCase):
    def test_registered_for_both_small_and_mini(self) -> None:
        for name in ("inkling2", "inkling2_loop"):
            self.assertTrue(ensure_renderer_registered(name))
            self.assertIs(_renderer_factory[name], Inkling2Renderer)

    def test_stop_words_exclude_end_message_and_include_eos(self) -> None:
        renderer, _ = _make_renderer()
        extra_ids = renderer.get_all_extra_stop_word_ids_list()
        self.assertIn([EOS_TOKEN_ID], extra_ids)
        self.assertNotIn([END_MESSAGE_TOKEN_ID], extra_ids)
        self.assertIn(EOS_TOKEN, renderer.extra_stop_words)
        self.assertNotIn(END_MESSAGE_TOKEN, renderer.extra_stop_words)


class Inkling2PromptRenderingGoldenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.jinja_tpl = _compile_jinja_template(INKLING2_CHAT_TEMPLATE_JINJA)

    def _assert_matches_jinja(
        self,
        request: ChatCompletionRequest,
        jinja_messages: List[Dict[str, Any]],
        jinja_tools: Optional[List[Dict[str, Any]]] = None,
        jinja_reasoning_effort: Any = None,
    ) -> str:
        renderer, tok = _make_renderer()
        rendered = renderer.render_chat(request)
        kwargs: Dict[str, Any] = {"messages": jinja_messages}
        if jinja_tools is not None:
            kwargs["tools"] = jinja_tools
        if jinja_reasoning_effort is not None:
            kwargs["reasoning_effort"] = jinja_reasoning_effort
        expected = self.jinja_tpl.render(**kwargs)
        self.assertEqual(rendered.rendered_prompt, expected)
        # Never prepend <|begin_of_text|>
        self.assertNotIn(BEGIN_OF_TEXT_TOKEN, rendered.rendered_prompt)
        self.assertNotIn(200028, rendered.input_ids)
        self.assertEqual(
            rendered.input_ids, tok.encode(expected, add_special_tokens=False)
        )
        return rendered.rendered_prompt

    def test_single_turn_default_and_system_placement(self) -> None:
        req = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="Hello")]
        )
        self._assert_matches_jinja(req, [{"role": "user", "content": "Hello"}])

        # Multiple leading system messages precede thinking effort; user follows effort
        req_sys = ChatCompletionRequest(
            messages=[
                ChatMessage(role=RoleEnum.system, content="Sys A"),
                ChatMessage(role=RoleEnum.system, content="Sys B"),
                ChatMessage(role=RoleEnum.user, content="Hi"),
            ]
        )
        prompt = self._assert_matches_jinja(
            req_sys,
            [
                {"role": "system", "content": "Sys A"},
                {"role": "system", "content": "Sys B"},
                {"role": "user", "content": "Hi"},
            ],
        )
        self.assertLess(
            prompt.index("Sys B"), prompt.index("Thinking effort level: 0.9")
        )
        self.assertLess(prompt.index("Thinking effort level: 0.9"), prompt.index("Hi"))

        # System-only messages emit thinking effort at the end
        req_only_sys = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.system, content="Only sys")]
        )
        prompt_only_sys = self._assert_matches_jinja(
            req_only_sys, [{"role": "system", "content": "Only sys"}]
        )
        self.assertTrue(
            prompt_only_sys.endswith("Thinking effort level: 0.9<|end_message|>")
        )

    def test_reasoning_effort_enums_floats_and_zero_rendering(self) -> None:
        cases = [
            ("none", "0"),
            ("minimal", "0.1"),
            ("low", "0.2"),
            ("medium", "0.7"),
            ("high", "0.9"),
            ("xhigh", "0.99"),
            ("max", "0.99"),
            (0, "0"),
            (0.0, "0"),
            (0.35, "0.35"),
            (0.99, "0.99"),
        ]
        for eff, expected_val in cases:
            req = ChatCompletionRequest(
                messages=[ChatMessage(role=RoleEnum.user, content="Q")],
                reasoning_effort=eff,
            )
            prompt = self._assert_matches_jinja(
                req,
                [{"role": "user", "content": "Q"}],
                jinja_reasoning_effort=eff,
            )
            self.assertIn(
                f"Thinking effort level: {expected_val}<|end_message|>", prompt
            )

        # Invalid effort values raise FtRuntimeException
        renderer, _ = _make_renderer()
        for bad in (-0.01, 1.0, "invalid"):
            req_bad = ChatCompletionRequest(
                messages=[ChatMessage(role=RoleEnum.user, content="Q")],
                reasoning_effort=bad,
            )
            with self.assertRaises(FtRuntimeException):
                renderer.render_chat(req_bad)

        # thinking=disabled maps to 0 when reasoning_effort is omitted
        req_disabled = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="Q")],
            thinking=ThinkingConfig(type="disabled"),
        )
        self.assertEqual(
            renderer.resolve_thinking_mode(req_disabled), ThinkingMode.DISABLED
        )
        self.assertIn(
            "Thinking effort level: 0<|end_message|>",
            renderer.render_chat(req_disabled).rendered_prompt,
        )

    def test_multiturn_tools_reasoning_history_and_unicode(self) -> None:
        weather_tool = GPTToolDefinition(
            type="function",
            function=GPTFunctionDefinition(
                name="get_weather",
                description="Get weather for 城市",
                parameters={
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string"},
                    },
                    "required": ["city"],
                },
            ),
        )
        req = ChatCompletionRequest(
            messages=[
                ChatMessage(role=RoleEnum.system, content="You are helpful."),
                ChatMessage(role=RoleEnum.user, content="Weather in Beijing?"),
                ChatMessage(
                    role=RoleEnum.assistant,
                    content="",
                    reasoning_content="Need to call get_weather.",
                    tool_calls=[
                        ToolCall(
                            id="call_abc",
                            type="function",
                            function=FunctionCall(
                                name="get_weather",
                                # Standard OpenAI JSON-string arguments; nested dict order preserved
                                arguments='{"z": 1, "city": "北京 <CN>", "Meta": {"b": 2, "a": 1}}',
                            ),
                        )
                    ],
                ),
                ChatMessage(
                    role=RoleEnum.tool,
                    tool_call_id="call_abc",
                    content='{"temp": 25}',
                ),
                ChatMessage(
                    role=RoleEnum.assistant,
                    reasoning_content="25C is pleasant.",
                    content="It is 25°C in Beijing.",
                ),
                ChatMessage(role=RoleEnum.user, content="Thanks!"),
            ],
            tools=[weather_tool],
            reasoning_effort="medium",
        )
        jinja_tools = [weather_tool.model_dump(exclude_none=True, mode="json")]
        jinja_messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Weather in Beijing?"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Need to call get_weather.",
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": {
                                "z": 1,
                                "city": "北京 <CN>",
                                "Meta": {"b": 2, "a": 1},
                            },
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_abc", "content": '{"temp": 25}'},
            {
                "role": "assistant",
                "reasoning_content": "25C is pleasant.",
                "content": "It is 25°C in Beijing.",
            },
            {"role": "user", "content": "Thanks!"},
        ]
        prompt = self._assert_matches_jinja(
            req,
            jinja_messages,
            jinja_tools=jinja_tools,
            jinja_reasoning_effort="medium",
        )
        # Verify tool reply resolved fn.name from tool_call_id
        self.assertIn(f"{MESSAGE_TOOL_TOKEN}get_weather{CONTENT_TEXT_TOKEN}", prompt)
        # Verify assistant history reasoning_content preserved
        self.assertIn(
            f"{CONTENT_THINKING_TOKEN}Need to call get_weather.{END_MESSAGE_TOKEN}",
            prompt,
        )
        # Verify tool_choice="none" suppresses tool declaration
        req_no_tools = req.model_copy(update={"tool_choice": "none"})
        renderer, _ = _make_renderer()
        self.assertNotIn(
            "tool_declare", renderer.render_chat(req_no_tools).rendered_prompt
        )

    def test_multimodal_images_in_user_and_tool_and_rejections(self) -> None:
        req = ChatCompletionRequest(
            messages=[
                ChatMessage(
                    role=RoleEnum.user,
                    content=[
                        ContentPart(
                            type=ContentPartTypeEnum.image_url,
                            image_url=ImageURL(url="https://example.com/a.png"),
                            preprocess_config=MMPreprocessConfigPart(max_pixels=65536),
                        ),
                        ContentPart(
                            type=ContentPartTypeEnum.text,
                            text="Compare with tool image.",
                        ),
                    ],
                ),
                ChatMessage(
                    role=RoleEnum.assistant,
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="tc_1",
                            type="function",
                            function=FunctionCall(name="render_plot", arguments={}),
                        )
                    ],
                ),
                ChatMessage(
                    role=RoleEnum.tool,
                    tool_call_id="tc_1",
                    content=[
                        ContentPart(
                            type=ContentPartTypeEnum.image_url,
                            image_url=ImageURL(url="https://example.com/b.png"),
                        ),
                        ContentPart(type=ContentPartTypeEnum.text, text="Rendered."),
                    ],
                ),
            ]
        )
        jinja_messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/a.png"},
                    },
                    {"type": "text", "text": "Compare with tool image."},
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_1",
                        "type": "function",
                        "function": {"name": "render_plot", "arguments": {}},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "tc_1",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/b.png"},
                    },
                    {"type": "text", "text": "Rendered."},
                ],
            },
        ]
        self._assert_matches_jinja(req, jinja_messages)

        renderer, _ = _make_renderer()
        rendered = renderer.render_chat(req)
        self.assertEqual(len(rendered.multimodal_inputs), 2)
        self.assertEqual(rendered.multimodal_inputs[0].url, "https://example.com/a.png")
        self.assertEqual(rendered.multimodal_inputs[0].mm_type, MMUrlType.IMAGE)
        self.assertEqual(
            rendered.multimodal_inputs[0].mm_preprocess_config.max_pixels, 65536
        )
        self.assertEqual(rendered.multimodal_inputs[1].url, "https://example.com/b.png")
        self.assertEqual(rendered.multimodal_inputs[1].mm_type, MMUrlType.IMAGE)
        self.assertEqual(
            rendered.rendered_prompt.count(
                f"{CONTENT_IMAGE_TOKEN}{IMAGE_PLACEHOLDER_TOKEN}{END_MESSAGE_TOKEN}"
            ),
            2,
        )

        # Reject image in assistant/system role
        bad_img = ChatCompletionRequest(
            messages=[
                ChatMessage(
                    role=RoleEnum.system,
                    content=[
                        ContentPart(
                            type=ContentPartTypeEnum.image_url,
                            image_url=ImageURL(url="https://example.com/x.png"),
                        )
                    ],
                )
            ]
        )
        with self.assertRaises(FtRuntimeException):
            renderer.render_chat(bad_img)

        # Reject audio input
        bad_audio = ChatCompletionRequest(
            messages=[
                ChatMessage(
                    role=RoleEnum.user,
                    content=[
                        ContentPart(
                            type=ContentPartTypeEnum.audio_url,
                            audio_url=AudioURL(url="https://example.com/a.wav"),
                        )
                    ],
                )
            ]
        )
        with self.assertRaises(FtRuntimeException):
            renderer.render_chat(bad_audio)


class Inkling2StreamingParserTest(unittest.TestCase):
    def _parse_chunked(self, text: str, chunk_size: int) -> Dict[str, Any]:
        parser = Inkling2StreamParser()
        events = []
        for i in range(0, len(text), chunk_size):
            events.extend(parser.feed(text[i : i + chunk_size]))
        events.extend(parser.finish())
        content = "".join(e.text for e in events if e.kind == "content") or None
        reasoning = "".join(e.text for e in events if e.kind == "reasoning") or None
        tools = [
            {
                "index": e.tool_index,
                "name": e.tool_name,
                "arguments": e.tool_arguments,
            }
            for e in events
            if e.kind == "tool_call"
        ] or None
        return {
            "content": content,
            "reasoning_content": reasoning,
            "tool_calls": tools,
            "stopped": parser.stopped,
        }

    def test_thinking_text_and_multiple_tool_calls_across_chunk_sizes(self) -> None:
        sample = (
            f"{MESSAGE_MODEL_TOKEN}{CONTENT_THINKING_TOKEN}Step 1: a < b & check <tag>.\n"
            f"Step 2: call tools.{END_MESSAGE_TOKEN}"
            f"{MESSAGE_MODEL_TOKEN}{CONTENT_TEXT_TOKEN}Checking now... {END_MESSAGE_TOKEN}"
            f"{MESSAGE_MODEL_TOKEN}get_weather{CONTENT_INVOKE_TOOL_JSON_TOKEN}"
            f'{{"name":"get_weather","args":{{"city":"Tokyo","units":"c"}}}}{END_MESSAGE_TOKEN}'
            f"{MESSAGE_MODEL_TOKEN}get_time{CONTENT_INVOKE_TOOL_JSON_TOKEN}"
            f'{{"name":"get_time","args":{{"tz":"Asia/Tokyo"}}}}{END_MESSAGE_TOKEN}'
            f"{EOS_TOKEN}trailing_ignored"
        )
        for chunk_size in (1, 2, 3, 7, 19, len(sample)):
            res = self._parse_chunked(sample, chunk_size)
            self.assertTrue(res["stopped"], f"chunk_size={chunk_size}")
            self.assertEqual(
                res["reasoning_content"],
                "Step 1: a < b & check <tag>.\nStep 2: call tools.",
            )
            # Preserves trailing space (strip=False per response_template)
            self.assertEqual(res["content"], "Checking now... ")
            self.assertEqual(
                res["tool_calls"],
                [
                    {
                        "index": 0,
                        "name": "get_weather",
                        "arguments": '{"city":"Tokyo","units":"c"}',
                    },
                    {
                        "index": 1,
                        "name": "get_time",
                        "arguments": '{"tz":"Asia/Tokyo"}',
                    },
                ],
            )

    def test_repeated_blocks_and_tool_error_variants(self) -> None:
        sample = (
            f"{MESSAGE_MODEL_TOKEN}{CONTENT_THINKING_TOKEN}T1{END_MESSAGE_TOKEN}"
            f"{MESSAGE_MODEL_TOKEN}{CONTENT_THINKING_TOKEN}T2{END_MESSAGE_TOKEN}"
            f"{MESSAGE_MODEL_TOKEN}{CONTENT_TEXT_TOKEN}A{END_MESSAGE_TOKEN}"
            f"{MESSAGE_MODEL_TOKEN}{CONTENT_TOOL_ERROR_TOKEN}B{END_MESSAGE_TOKEN}"
            f"{MESSAGE_MODEL_TOKEN}{CONTENT_INVOKE_TOOL_TEXT_TOKEN}C{END_MESSAGE_TOKEN}"
            f"{EOS_TOKEN}"
        )
        parsed = Inkling2StreamParser.parse_complete(sample)
        self.assertEqual(parsed["reasoning_content"], "T1T2")
        self.assertEqual(parsed["content"], "ABC")
        self.assertIsNone(parsed["tool_calls"])

    def test_end_to_end_render_response_stream_and_complete_collection(self) -> None:
        renderer, tok = _make_renderer()
        req = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="Weather?")],
            stream=True,
        )
        # Split chunks directly inside special tag boundaries to stress streaming parser
        raw_chunks = [
            "<|message_",
            "model|><|content_think",
            "ing|>Let's ",
            "check.<|end_",
            "message|><|message_model|>get_weather<|content_invoke_tool_js",
            'on|>{"name":"get_weather","args":{"city":"NYC"}}<|end_mes',
            "sage|>",
        ]
        gen_cfg = GenerateConfig(is_streaming=True, max_new_tokens=512)

        async def _run():
            stream = renderer.render_response_stream(
                _make_token_stream(tok, raw_chunks, append_eos=True),
                req,
                gen_cfg,
            )
            return await OpenaiEndpoint._collect_complete_response(
                stream, debug_info=None
            )

        resp = asyncio.run(_run())
        self.assertEqual(len(resp.choices), 1)
        choice = resp.choices[0]
        self.assertEqual(choice.message.reasoning_content, "Let's check.")
        self.assertIsNone(choice.message.content)
        self.assertIsNotNone(choice.message.tool_calls)
        assert choice.message.tool_calls is not None
        self.assertEqual(len(choice.message.tool_calls), 1)
        self.assertEqual(choice.message.tool_calls[0].function.name, "get_weather")
        self.assertEqual(
            json.loads(choice.message.tool_calls[0].function.arguments),
            {"city": "NYC"},
        )
        self.assertEqual(choice.finish_reason, FinisheReason.tool_calls)

    def test_non_streaming_text_only_and_length_truncation(self) -> None:
        renderer, tok = _make_renderer()
        req = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="Hi")],
            reasoning_effort="none",
        )
        # Multiple <|end_message|> blocks must NOT stop early; only EOS stops
        raw = (
            f"{MESSAGE_MODEL_TOKEN}{CONTENT_TEXT_TOKEN}Part 1.{END_MESSAGE_TOKEN}"
            f"{MESSAGE_MODEL_TOKEN}{CONTENT_TEXT_TOKEN} Part 2.{END_MESSAGE_TOKEN}"
        )
        gen_cfg = GenerateConfig(is_streaming=False, max_new_tokens=256)

        async def _run_complete():
            stream = renderer.render_response_stream(
                _make_token_stream(tok, [raw], append_eos=True),
                req,
                gen_cfg,
            )
            return await OpenaiEndpoint._collect_complete_response(
                stream, debug_info=None
            )

        resp = asyncio.run(_run_complete())
        self.assertEqual(resp.choices[0].message.content, "Part 1. Part 2.")
        self.assertIsNone(resp.choices[0].message.reasoning_content)
        self.assertEqual(resp.choices[0].finish_reason, FinisheReason.stop)

        # Length truncation mid-thinking flushes partial reasoning and keeps finish_reason=length
        truncated = f"{MESSAGE_MODEL_TOKEN}{CONTENT_THINKING_TOKEN}Partial thought"
        trunc_ids = tok.encode(truncated, add_special_tokens=False)
        gen_cfg_len = GenerateConfig(is_streaming=True, max_new_tokens=len(trunc_ids))

        async def _run_trunc():
            stream = renderer.render_response_stream(
                _make_token_stream(tok, [truncated], append_eos=False),
                req,
                gen_cfg_len,
            )
            return await OpenaiEndpoint._collect_complete_response(
                stream, debug_info=None
            )

        resp_trunc = asyncio.run(_run_trunc())
        self.assertEqual(
            resp_trunc.choices[0].message.reasoning_content, "Partial thought"
        )
        self.assertEqual(resp_trunc.choices[0].finish_reason, FinisheReason.length)

    def test_think_off_structured_output_prefills_content_header_and_streams(
        self,
    ) -> None:
        renderer, tok = _make_renderer()
        req = ChatCompletionRequest(
            messages=[
                ChatMessage(
                    role=RoleEnum.system,
                    content="Answer with a single JSON object only.",
                ),
                ChatMessage(
                    role=RoleEnum.user,
                    content='Return JSON with city="Beijing", weather="sunny".',
                ),
            ],
            reasoning_effort="none",
            response_format={"type": "json_object"},  # type: ignore[arg-type]
        )
        rendered = renderer.render_chat(req)
        self.assertTrue(
            rendered.rendered_prompt.endswith(
                f"{END_MESSAGE_TOKEN}{MESSAGE_MODEL_TOKEN}{CONTENT_TEXT_TOKEN}"
            ),
            rendered.rendered_prompt,
        )

        # Unconstrained think-off chat stays verbatim without trailing header.
        req_plain = ChatCompletionRequest(
            messages=req.messages,
            reasoning_effort="none",
            response_format={"type": "text"},  # type: ignore[arg-type]
        )
        self.assertTrue(
            renderer.render_chat(req_plain).rendered_prompt.endswith(END_MESSAGE_TOKEN)
        )

        # Think-on structured output also stays verbatim (model emits thinking first).
        req_think_on = ChatCompletionRequest(
            messages=req.messages,
            reasoning_effort="low",
            response_format={"type": "json_object"},  # type: ignore[arg-type]
        )
        self.assertTrue(
            renderer.render_chat(req_think_on).rendered_prompt.endswith(
                END_MESSAGE_TOKEN
            )
        )

        # Both streaming and non-streaming parse raw JSON chunks immediately as content.
        raw_chunks = ['{"city":"Bei', 'jing","weather":"sunny"}']
        for is_stream in (True, False):
            gen_cfg = GenerateConfig(is_streaming=is_stream, max_new_tokens=64)

            async def _run(cfg: GenerateConfig = gen_cfg):
                stream = renderer.render_response_stream(
                    _make_token_stream(tok, raw_chunks, append_eos=True),
                    req,
                    cfg,
                )
                return await OpenaiEndpoint._collect_complete_response(
                    stream, debug_info=None
                )

            resp = asyncio.run(_run())
            self.assertEqual(
                resp.choices[0].message.content,
                '{"city":"Beijing","weather":"sunny"}',
            )
            self.assertIsNone(resp.choices[0].message.reasoning_content)
            self.assertEqual(resp.choices[0].finish_reason, FinisheReason.stop)

    def test_untagged_eos_disable_thinking_precedence_reasoning_tokens_and_logprobs(
        self,
    ) -> None:
        renderer, tok = _make_renderer()

        # 1. disable_thinking must take precedence over reasoning_effort
        for req_off in (
            ChatCompletionRequest(
                messages=[ChatMessage(role=RoleEnum.user, content="Hi")],
                enable_thinking=False,
                reasoning_effort="high",
            ),
            ChatCompletionRequest(
                messages=[ChatMessage(role=RoleEnum.user, content="Hi")],
                thinking=ThinkingConfig(type="disabled"),
                reasoning_effort="max",
            ),
            ChatCompletionRequest(
                messages=[ChatMessage(role=RoleEnum.user, content="Hi")],
                chat_template_kwargs={"thinking_mode": "disabled", "reasoning_effort": "high"},
            ),
        ):
            self.assertEqual(renderer._resolve_reasoning_effort(req_off), 0.0)
            self.assertEqual(renderer.resolve_thinking_mode(req_off), ThinkingMode.DISABLED)

        # 2. Untagged answer on EOS / EOF emits content without leaking partial special tags
        for payload in (
            f"{MESSAGE_MODEL_TOKEN}{CONTENT_THINKING_TOKEN}T{END_MESSAGE_TOKEN}Direct ans{EOS_TOKEN}",
            f"{MESSAGE_MODEL_TOKEN}{CONTENT_THINKING_TOKEN}T{END_MESSAGE_TOKEN}{MESSAGE_MODEL_TOKEN}Direct ans{EOS_TOKEN}",
            "Direct ans",
        ):
            parsed = Inkling2StreamParser.parse_complete(payload)
            self.assertEqual(parsed["content"], "Direct ans")

        p_trunc = Inkling2StreamParser()
        evs_trunc = p_trunc.feed(f"{MESSAGE_MODEL_TOKEN}<|content_") + p_trunc.finish()
        self.assertEqual([e for e in evs_trunc if e.kind == "content"], [])

        # 3. Randomized 1-4 char streaming-vs-non-streaming parity with reasoning_tokens + compact logprobs
        raw = (
            f"{MESSAGE_MODEL_TOKEN}{CONTENT_THINKING_TOKEN}Think step 1{END_MESSAGE_TOKEN}"
            f"{MESSAGE_MODEL_TOKEN}{CONTENT_TEXT_TOKEN}Done.{END_MESSAGE_TOKEN}"
            f"{MESSAGE_MODEL_TOKEN}get_weather{CONTENT_INVOKE_TOOL_JSON_TOKEN}"
            '{"name":"get_weather","args":{"city":"NYC"}}'
            f"{END_MESSAGE_TOKEN}"
        )

        async def _run(chunks: List[str], is_streaming: bool):
            req = ChatCompletionRequest(
                messages=[ChatMessage(role=RoleEnum.user, content="Weather?")],
                logprobs=True,
                stream=is_streaming,
            )

            async def _gen():
                total_out = 0
                all_chunks = list(chunks) + [EOS_TOKEN]
                for idx, chunk in enumerate(all_chunks):
                    ids = tok.encode(chunk, add_special_tokens=False)
                    if not ids:
                        continue
                    total_out += len(ids)
                    aux = AuxInfo(input_len=16, output_len=total_out, reuse_len=0)
                    out = GenerateOutput(
                        output_ids=torch.tensor([ids], dtype=torch.int32),
                        finished=(idx == len(all_chunks) - 1),
                        aux_info=aux,
                        token_logprobs=torch.full((len(ids),), -0.25),
                        top_logprob_token_ids=torch.empty(
                            (len(ids), 0), dtype=torch.int32
                        ),
                        top_logprobs=torch.empty((len(ids), 0)),
                        logprobs_offset=0,
                        logprobs_count=len(ids),
                    )
                    yield GenerateOutputs(generate_outputs=[out])

            stream = renderer.render_response_stream(
                _gen(), req, GenerateConfig(is_streaming=is_streaming, max_new_tokens=512)
            )
            return await OpenaiEndpoint._collect_complete_response(stream, None)

        non_stream_resp = asyncio.run(_run([raw], False))
        rng = random.Random(505)
        rand_chunks: List[str] = []
        pos = 0
        while pos < len(raw):
            step = rng.randint(1, 4)
            rand_chunks.append(raw[pos : pos + step])
            pos += step
        stream_resp = asyncio.run(_run(rand_chunks, True))
        for resp in (non_stream_resp, stream_resp):
            choice = resp.choices[0]
            self.assertEqual(choice.message.reasoning_content, "Think step 1")
            self.assertEqual(choice.message.content, "Done.")
            assert choice.message.tool_calls is not None
            self.assertEqual(len(choice.message.tool_calls), 1)
            self.assertEqual(
                json.loads(choice.message.tool_calls[0].function.arguments),
                {"city": "NYC"},
            )
            assert resp.usage.completion_tokens_details is not None
            assert resp.usage.completion_tokens_details.reasoning_tokens is not None
            self.assertGreater(resp.usage.completion_tokens_details.reasoning_tokens, 0)
            assert choice.logprobs is not None
            assert choice.logprobs.content is not None
            self.assertGreater(len(choice.logprobs.content), 0)


if __name__ == "__main__":
    unittest.main()
