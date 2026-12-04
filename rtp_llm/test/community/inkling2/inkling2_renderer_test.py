"""Golden prompt rendering and streaming parser tests for Inkling2Renderer."""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any, Dict, List, Optional, Tuple

import torch

from rtp_llm.config.generate_config import GenerateConfig
from rtp_llm.config.py_config_modules import GenerateEnvConfig
from rtp_llm.openai.api_datatype import (
    ChatCompletionRequest,
    ChatMessage,
    FinisheReason,
    FunctionCall,
    GPTFunctionDefinition,
    GPTToolDefinition,
    RoleEnum,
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
)
from rtp_llm.utils.base_model_datatypes import (
    AuxInfo,
    GenerateOutput,
    GenerateOutputs,
)


class _StubInkling2Tokenizer:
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
        self._specials_sorted = sorted(self.SPECIAL_TOKENS.keys(), key=len, reverse=True)
        self._byte_offset = 100

    def convert_tokens_to_ids(self, token: str) -> Optional[int]:
        return self.SPECIAL_TOKENS[token] if token in self.SPECIAL_TOKENS else None

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        del add_special_tokens
        ids: List[int] = []
        i = 0
        while i < len(text):
            matched = next((sp for sp in self._specials_sorted if text.startswith(sp, i)), None)
            if matched is not None:
                ids.append(self.SPECIAL_TOKENS[matched])
                i += len(matched)
            else:
                ids.extend(self._byte_offset + b for b in text[i].encode("utf-8"))
                i += 1
        return ids

    def decode(self, token_ids: Any, skip_special_tokens: bool = False) -> str:
        if type(token_ids) is int:
            token_ids = [token_ids]
        parts: List[str] = []
        byte_buf = bytearray()
        for tid in token_ids:
            if tid in self._id_to_special:
                if byte_buf:
                    parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                if not skip_special_tokens:
                    parts.append(self._id_to_special[tid])
            elif self._byte_offset <= tid < self._byte_offset + 256:
                byte_buf.append(tid - self._byte_offset)
        if byte_buf:
            parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def tokenize(self, text: str) -> List[int]:
        return self.encode(text, add_special_tokens=False)


def _make_renderer(model_type: str = "inkling2") -> Tuple[Inkling2Renderer, _StubInkling2Tokenizer]:
    tok = _StubInkling2Tokenizer()
    params = RendererParams(model_type=model_type, max_seq_len=32768, eos_token_id=EOS_TOKEN_ID, stop_word_ids_list=[])
    return Inkling2Renderer(tok, params, GenerateEnvConfig()), tok  # type: ignore[arg-type]


def _make_token_stream(tok: _StubInkling2Tokenizer, chunks: List[str], input_len: int = 16, append_eos: bool = True):
    async def _gen():
        total_out = 0
        for chunk in list(chunks) + ([EOS_TOKEN] if append_eos else []):
            ids = tok.encode(chunk, add_special_tokens=False)
            if not ids:
                continue
            total_out += len(ids)
            out = GenerateOutput(output_ids=torch.tensor([ids], dtype=torch.int32), aux_info=AuxInfo(input_len=input_len, output_len=total_out, reuse_len=0))
            yield GenerateOutputs(generate_outputs=[out])

    return _gen()


class Inkling2RendererTest(unittest.TestCase):
    def test_registered_for_both_small_and_mini(self) -> None:
        for name in ("inkling2", "inkling2_loop"):
            self.assertTrue(ensure_renderer_registered(name))
            self.assertIs(_renderer_factory[name], Inkling2Renderer)

    def test_multiturn_tools_reasoning_history_and_unicode(self) -> None:
        weather_tool = GPTToolDefinition(
            type="function",
            function=GPTFunctionDefinition(
                name="get_weather",
                description="Get weather for 城市",
                parameters={"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}, "required": ["city"]},
            ),
        )
        req = ChatCompletionRequest(
            messages=[
                ChatMessage(role=RoleEnum.system, content="You are helpful."),
                ChatMessage(role=RoleEnum.user, content="Weather in Beijing?"),
                ChatMessage(
                    role=RoleEnum.assistant, content="", reasoning_content="Need to call get_weather.",
                    tool_calls=[ToolCall(id="call_abc", type="function", function=FunctionCall(name="get_weather", arguments='{"z": 1, "city": "北京 <CN>", "Meta": {"b": 2, "a": 1}}'))],
                ),
                ChatMessage(role=RoleEnum.tool, tool_call_id="call_abc", content='{"temp": 25}'),
                ChatMessage(role=RoleEnum.assistant, reasoning_content="25C is pleasant.", content="It is 25°C in Beijing."),
                ChatMessage(role=RoleEnum.user, content="Thanks!"),
            ],
            tools=[weather_tool],
            reasoning_effort="medium",
        )
        renderer, tok = _make_renderer()
        rendered = renderer.render_chat(req)
        expected = (
            '<|message_system|>tool_declare<|content_xml|>[{"description":"Get weather for 城市","name":"get_weather",'
            '"parameters":{"properties":{"city":{"type":"string"},"unit":{"type":"string"}},"required":["city"],"type":"object"},"type":"function"}]<|end_message|>'
            "<|message_system|><|content_text|>You are helpful.<|end_message|>"
            "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>"
            "<|message_user|><|content_text|>Weather in Beijing?<|end_message|>"
            "<|message_model|><|content_thinking|>Need to call get_weather.<|end_message|>"
            '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"Meta":{"b":2,"a":1},"city":"北京 <CN>","z":1}}<|end_message|><|content_model_end_sampling|>'
            '<|message_tool|>get_weather<|content_text|>{"temp": 25}<|end_message|>'
            "<|message_model|><|content_thinking|>25C is pleasant.<|end_message|>"
            "<|message_model|><|content_text|>It is 25°C in Beijing.<|end_message|><|content_model_end_sampling|>"
            "<|message_user|><|content_text|>Thanks!<|end_message|>"
        )
        self.assertEqual(rendered.rendered_prompt, expected)
        self.assertEqual(rendered.input_ids, tok.encode(expected, add_special_tokens=False))
        self.assertNotIn(BEGIN_OF_TEXT_TOKEN, rendered.rendered_prompt)
        req_no_tools = req.model_copy(update={"tool_choice": "none"})
        self.assertNotIn("tool_declare", renderer.render_chat(req_no_tools).rendered_prompt)

    def test_end_to_end_render_response_stream_and_complete_collection(self) -> None:
        renderer, tok = _make_renderer()
        req = ChatCompletionRequest(messages=[ChatMessage(role=RoleEnum.user, content="Weather?")], stream=True)
        raw_chunks = [
            "<|message_", "model|><|content_think", "ing|>Let's ", "check.<|end_",
            'message|><|message_model|>get_weather<|content_invoke_tool_js',
            'on|>{"name":"get_weather","args":{"city":"NYC"}}<|end_mes', "sage|>",
        ]
        gen_cfg = GenerateConfig(is_streaming=True, max_new_tokens=512)

        async def _run():
            stream = renderer.render_response_stream(_make_token_stream(tok, raw_chunks, append_eos=True), req, gen_cfg)
            return await OpenaiEndpoint._collect_complete_response(stream, debug_info=None)

        resp = asyncio.run(_run())
        self.assertEqual(len(resp.choices), 1)
        choice = resp.choices[0]
        self.assertEqual(choice.message.reasoning_content, "Let's check.")
        self.assertIsNone(choice.message.content)
        assert choice.message.tool_calls is not None
        self.assertEqual(len(choice.message.tool_calls), 1)
        self.assertEqual(choice.message.tool_calls[0].function.name, "get_weather")
        self.assertEqual(json.loads(choice.message.tool_calls[0].function.arguments), {"city": "NYC"})
        self.assertEqual(choice.finish_reason, FinisheReason.tool_calls)


if __name__ == "__main__":
    unittest.main()
