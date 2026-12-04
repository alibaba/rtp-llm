"""Unit tests for LongCat-2.5 OpenAI ChatRenderer (multimodal, thinking, tool calls)."""

import json
import os
import shutil
import tempfile
from typing import AsyncGenerator, List, Optional
from unittest import IsolatedAsyncioTestCase, main

import torch
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from rtp_llm.config.generate_config import GenerateConfig, ThinkingMode
from rtp_llm.config.py_config_modules import GenerateEnvConfig, RenderConfig
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.openai.api_datatype import (
    ChatCompletionRequest, ChatMessage, FinisheReason, GPTFunctionDefinition, GPTToolDefinition, RoleEnum, ToolCall,
)
from rtp_llm.openai.openai_endpoint import OpenaiEndpoint
from rtp_llm.openai.renderer_factory import ChatRendererFactory
from rtp_llm.openai.renderers.custom_renderer import RendererParams
from rtp_llm.openai.renderers.longcat_renderer import LongCatRenderer
from rtp_llm.utils.base_model_datatypes import AuxInfo, GenerateOutput, GenerateOutputs

LONGCAT_JINJA_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'system' -%}<longcat_system>{{ message['content'] }}\n"
    "{%- elif message['role'] == 'user' -%}<longcat_user>{{ message['content'] }}"
    "{%- elif message['role'] == 'assistant' -%}<longcat_assistant>{{ message['content'] or '' }}</longcat_s>"
    "{%- endif -%}{%- endfor -%}{%- if add_generation_prompt -%}<longcat_assistant>{%- endif -%}"
)

_PARSER_TAGS = [
    "<longcat_think>", "</longcat_think>", "<longcat_tool_call>", "</longcat_tool_call>",
    "<longcat_arg_key>", "</longcat_arg_key>", "<longcat_arg_value>", "</longcat_arg_value>",
    "<longcat_system>", "<longcat_user>", "<longcat_assistant>",
]
_WORDS = ["get_weather", "city", "Beijing", "reasoning", "answer", "\n", " ", "hello"]


def _build_synthetic_tokenizer(out_dir: str, chat_template: Optional[str]) -> str:
    os.makedirs(out_dir, exist_ok=True)
    vocab = {"<pad>": 0, "<longcat_s>": 1, "</longcat_s>": 2, "<unk>": 3}
    for word in _WORDS + _PARSER_TAGS:
        vocab[word] = len(vocab)
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"[ \n]"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens([AddedToken(t, special=True) for t in ["<pad>", "<longcat_s>", "</longcat_s>", "<unk>"]])
    tok.add_tokens([AddedToken(t, special=False, normalized=False) for t in _PARSER_TAGS])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<longcat_s>", eos_token="</longcat_s>", pad_token="<pad>", unk_token="<unk>")
    fast.chat_template = chat_template
    fast.save_pretrained(out_dir)
    return out_dir


async def _fake_output_generator(output_ids: List[int], seq_len: int) -> AsyncGenerator[GenerateOutputs, None]:
    for idx in range(len(output_ids)):
        aux = AuxInfo()
        aux.input_len, aux.output_len = seq_len, idx + 1
        outputs = GenerateOutputs()
        outputs.generate_outputs.append(GenerateOutput(
            hidden_states=None, output_ids=torch.tensor([output_ids[idx : idx + 1]], dtype=torch.int),
            finished=torch.full((1,), idx == len(output_ids) - 1, dtype=torch.bool), aux_info=aux, loss=None, logits=None,
        ))
        yield outputs


class LongCatRendererTest(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="lc_renderer_test_")
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)
        self.tok_jinja = BaseTokenizer(_build_synthetic_tokenizer(os.path.join(self.tmp_dir, "tok_jinja"), LONGCAT_JINJA_TEMPLATE))

    def _make_renderer(self, tokenizer: BaseTokenizer, *, think_mode: str = "disabled", via_factory: bool = False) -> LongCatRenderer:
        params = RendererParams(model_type="longcat_2_5", max_seq_len=2048, eos_token_id=2, stop_word_ids_list=[[2]])
        gen_env_cfg = GenerateEnvConfig()
        gen_env_cfg.think_mode = think_mode
        if via_factory:
            renderer = ChatRendererFactory.get_renderer(tokenizer, params, generate_env_config=gen_env_cfg, render_config=RenderConfig())
            self.assertIsInstance(renderer, LongCatRenderer)
            return renderer
        return LongCatRenderer(tokenizer, params, gen_env_cfg, render_config=RenderConfig())

    async def _run_render(self, renderer: LongCatRenderer, request: ChatCompletionRequest, raw_out: str, gen_cfg_fn):
        rendered = renderer.render_chat(request)
        out_ids = self.tok_jinja.tokenizer.encode(raw_out, add_special_tokens=False) + [2]
        resps = []
        for is_streaming in (True, False):
            out_gen = _fake_output_generator(out_ids, seq_len=len(rendered.input_ids))
            if not is_streaming:
                out_gen = await renderer._merge_non_streaming_outputs(out_gen)
            complete_gen = OpenaiEndpoint._complete_stream_response(renderer.render_response_stream(out_gen, request, gen_cfg_fn(is_streaming)), None)
            async for _ in complete_gen:
                pass
            resps.append(await complete_gen.gen_complete_response_once())
        return resps

    async def test_thinking_parsing(self) -> None:
        renderer = self._make_renderer(self.tok_jinja, think_mode="enabled", via_factory=True)
        request = ChatCompletionRequest(messages=[ChatMessage(role=RoleEnum.user, content="hello")], extra_configs=GenerateConfig(thinking_mode=ThinkingMode.ENABLED))
        for resp in await self._run_render(renderer, request, "<longcat_think>reasoning</longcat_think>answer", lambda s: GenerateConfig(thinking_mode=ThinkingMode.ENABLED, is_streaming=s)):
            self.assertEqual(len(resp.choices), 1)
            msg = resp.choices[0].message
            self.assertEqual((msg.reasoning_content.strip(), msg.content.strip()), ("reasoning", "answer"))

    async def test_tool_call_parsing(self) -> None:
        renderer = self._make_renderer(self.tok_jinja, via_factory=True)
        tools = [GPTToolDefinition(function=GPTFunctionDefinition(name="get_weather", description="Get weather for a city.", parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}))]
        request = ChatCompletionRequest(messages=[ChatMessage(role=RoleEnum.user, content="hello")], tools=tools)
        raw_out = "<longcat_tool_call>get_weather\n<longcat_arg_key>city</longcat_arg_key>\n<longcat_arg_value>Beijing</longcat_arg_value>\n</longcat_tool_call>"
        for resp in await self._run_render(renderer, request, raw_out, lambda s: GenerateConfig(is_streaming=s)):
            self.assertEqual(len(resp.choices), 1)
            choice = resp.choices[0]
            self.assertEqual(choice.finish_reason, FinisheReason.tool_calls)
            self.assertEqual(len(choice.message.tool_calls), 1)
            tc = choice.message.tool_calls[0]
            self.assertIsInstance(tc, ToolCall)
            self.assertEqual((tc.function.name, json.loads(tc.function.arguments)), ("get_weather", {"city": "Beijing"}))


if __name__ == "__main__":
    main()
