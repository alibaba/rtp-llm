import json
import os
import shutil
import tempfile
from typing import AsyncGenerator, List, Optional
from unittest import IsolatedAsyncioTestCase, main
import torch
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from rtp_llm.config.exceptions import FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig, ThinkingMode
from rtp_llm.config.py_config_modules import GenerateEnvConfig, RenderConfig
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.openai.api_datatype import (ChatCompletionRequest, ChatMessage, ContentPart, ContentPartTypeEnum,
    FinisheReason, FunctionCall, GPTFunctionDefinition, GPTToolDefinition, ImageURL, MMPreprocessConfigPart, RoleEnum,
    ThinkingConfig, ToolCall)
from rtp_llm.openai.openai_endpoint import OpenaiEndpoint
from rtp_llm.openai.reasoning_effort import (normalize_hy4_reasoning_effort, validate_reasoning_effort_for_model,)
from rtp_llm.openai.renderer_factory import ChatRendererFactory
from rtp_llm.openai.renderers.custom_renderer import RendererParams
from rtp_llm.openai.renderers.hy4flash_renderer import (_ARG_KEY_END, _ARG_KEY_START, _ARG_VALUE_END,
    _ARG_VALUE_START, _TOOLCALLS_END, _TOOLCALLS_START, _TOOL_END, _TOOL_START, Hy4FlashRenderer,
    Hy4ReasoningDetector, Hy4ToolDetector)
from rtp_llm.openai.renderers.sglang_helpers.entrypoints.openai.protocol import (Function, Tool,)
from rtp_llm.utils.base_model_datatypes import (AuxInfo, GenerateOutput, GenerateOutputs, MMUrlType,)
_HYTK = ":opensource"
_SPECIAL_TOKEN_MAP = {120000: f"<｜hy_start{_HYTK}｜>", 120001: f"<｜hy_middle{_HYTK}｜>", 120025: f"<｜hy_end{_HYTK}｜>",
    120029: f"<think{_HYTK}>", 120030: f"</think{_HYTK}>", 120033: f"<tool_call{_HYTK}>",
    120034: f"</tool_call{_HYTK}>", 120035: f"<tool_calls{_HYTK}>", 120036: f"</tool_calls{_HYTK}>",
    120037: f"<tool_response{_HYTK}>", 120038: f"</tool_response{_HYTK}>", 120039: f"<｜reasoning_mode{_HYTK}｜>",
    120040: f"<arg_key{_HYTK}>", 120041: f"</arg_key{_HYTK}>", 120042: f"<arg_value{_HYTK}>",
    120043: f"</arg_value{_HYTK}>", 120118: f"<｜hy_image▁start{_HYTK}｜>", 120119: f"<｜hy_image▁end{_HYTK}｜>",
    120120: f"<｜hy_image▁pad{_HYTK}｜>", 120122: f"<｜hy_video▁start{_HYTK}｜>", 120123: f"<｜hy_video▁end{_HYTK}｜>",
    120124: f"<｜hy_video▁pad{_HYTK}｜>"}
_HY4_MODEL_PATH = os.environ.get(
    "HY4FLASH_CKPT_PATH",
    "/mnt/fuse/smoke-test/hf/Tencent-Hunyuan--Hy4-flash-FP8--02b4409ce1b001a6fea1cf13f58b7b84be00c1eb",
)
_WORDS = ["system", "user", "assistant", "tool", "hello", "world", "Describe", "Watch", "and", "then", "get_weather",
    "get_time", "city", "Hangzhou", "count", "flag", "reasoning", "answer", "reasoning_effort:high",
    "reasoning_effort:max", "reasoning_effort:no_think", "\n", " ", "1", "true"]
def _load_real_jinja_template() -> Optional[str]:
    path = os.path.join(_HY4_MODEL_PATH, "chat_template.jinja")
    if os.path.exists(path):
        with open(path, "r") as f:
            return f.read()
    return None
def _build_synthetic_tokenizer(out_dir: str, chat_template: Optional[str]) -> str:
    os.makedirs(out_dir, exist_ok=True)
    vocab = {"<pad>": 0, "<unk>": 1}
    next_id = 2
    for word in _WORDS:
        if word not in vocab:
            vocab[word] = next_id
            next_id += 1
    for tid, tok_str in sorted(_SPECIAL_TOKEN_MAP.items()):
        vocab[tok_str] = tid
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"[ \n]"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens(
        [AddedToken("<pad>", special=True), AddedToken("<unk>", special=True)]
        + [AddedToken(t, special=True) for _, t in sorted(_SPECIAL_TOKEN_MAP.items())]
    )
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token=f"<｜hy_start{_HYTK}｜>",
        eos_token=f"<｜hy_end{_HYTK}｜>", pad_token="<pad>", unk_token="<unk>")
    fast.chat_template = chat_template
    fast.save_pretrained(out_dir)
    return out_dir
async def _fake_output_generator(chunks: List[List[int]], seq_len: int,) -> AsyncGenerator[GenerateOutputs, None]:
    total = 0
    for idx, chunk in enumerate(chunks):
        total += len(chunk)
        token_tensor = torch.tensor([chunk], dtype=torch.int)
        finished = torch.full((1,), idx == len(chunks) - 1, dtype=torch.bool)
        aux = AuxInfo()
        aux.input_len = seq_len
        aux.output_len = total
        outputs = GenerateOutputs()
        outputs.generate_outputs.append(
            GenerateOutput(hidden_states=None, output_ids=token_tensor, finished=finished, aux_info=aux, loss=None,
                logits=None)
        )
        yield outputs
def _sample_tools() -> List[GPTToolDefinition]:
    return [
        GPTToolDefinition(
            type="function",
            function=GPTFunctionDefinition(
                name="get_weather",
                description="Fetch weather forecast",
                parameters={
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "count": {"type": "integer"},
                        "flag": {"type": "boolean"}, "meta": {"type": "object"}},
                    "required": ["city"],
                },
            ),
        ),
        GPTToolDefinition(
            type="function",
            function=GPTFunctionDefinition(name="get_time", description="Fetch current UTC time",
                parameters={"type": "object", "properties": {}}),
        ),
    ]
def _sample_sglang_tools() -> List[Tool]:
    return [
        Tool(
            type="function",
            function=Function(name=t.function.name, description=t.function.description,
                parameters=t.function.parameters),
        )
        for t in _sample_tools()
    ]
class Hy4FlashRendererTest(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="hy4_renderer_test_")
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)
        jinja_tpl = _load_real_jinja_template()
        jinja_dir = _build_synthetic_tokenizer(os.path.join(self.tmp_dir, "tok_jinja"), jinja_tpl)
        plain_dir = _build_synthetic_tokenizer(os.path.join(self.tmp_dir, "tok_none"), None)
        self.tok_jinja = BaseTokenizer(jinja_dir)
        self.tok_none = BaseTokenizer(plain_dir)
    def _make_renderer(
        self,
        tokenizer: BaseTokenizer,
        *,
        model_type: str = "hy_v4_flash",
        think_mode: int = 1,
        via_factory: bool = False,
    ) -> Hy4FlashRenderer:
        params = RendererParams(model_type=model_type, max_seq_len=4096, eos_token_id=120025,
            stop_word_ids_list=[[120025]])
        gen_env = GenerateEnvConfig()
        gen_env.think_mode = think_mode
        render_cfg = RenderConfig()
        if via_factory:
            renderer = ChatRendererFactory.get_renderer(tokenizer, params, generate_env_config=gen_env,
                render_config=render_cfg)
            match renderer:
                case Hy4FlashRenderer():
                    return renderer
                case _:
                    self.fail(f"Expected Hy4FlashRenderer, got {renderer}")
        return Hy4FlashRenderer(tokenizer, params, gen_env, render_config=render_cfg)
    def test_factory_registration_and_reasoning_format(self) -> None:
        for mtype in ("hy_v4_flash", "hy_v4_flash_dfly", "hy_v4", "hy_v4_dfly", "hy_v4_vl",):
            renderer = self._make_renderer(self.tok_none, model_type=mtype, via_factory=True)
            fmt = renderer.get_reasoning_format()
            self.assertEqual(fmt.tag_begin, f"<think{_HYTK}>")
            self.assertEqual(fmt.tag_end, f"</think{_HYTK}>")
    def test_split_chunk_reasoning_and_tool_detectors(self) -> None:
        r_det = Hy4ReasoningDetector(stream_reasoning=True, force_reasoning=True)
        full_reason_stream = f"reasoning</think{_HYTK}>answer"
        r_parts: List[str] = []
        n_parts: List[str] = []
        for idx in range(0, len(full_reason_stream), 2):
            res = r_det.parse_streaming_increment(full_reason_stream[idx : idx + 2])
            r_parts.append(res.reasoning_text)
            n_parts.append(res.normal_text)
        flushed = r_det.flush("")
        r_parts.append(flushed.reasoning_text)
        n_parts.append(flushed.normal_text)
        self.assertEqual("".join(r_parts), "reasoning")
        self.assertEqual("".join(n_parts), "answer")
        t_det = Hy4ToolDetector()
        sglang_tools = _sample_sglang_tools()
        xml_stream = (
            f"pre{_TOOLCALLS_START}"
            f"{_TOOL_START}get_weather"
            f"{_ARG_KEY_START}city{_ARG_KEY_END}{_ARG_VALUE_START}Hangzhou{_ARG_VALUE_END}"
            f"{_ARG_KEY_START}count{_ARG_KEY_END}{_ARG_VALUE_START}1{_ARG_VALUE_END}"
            f"{_ARG_KEY_START}flag{_ARG_KEY_END}{_ARG_VALUE_START}true{_ARG_VALUE_END}"
            f"{_TOOL_END}"
            f"{_TOOL_START}get_time{_TOOL_END}"
            f"{_TOOLCALLS_END}post"
        )
        t_normals: List[str] = []
        collected: dict[int, dict[str, str]] = {}
        for idx in range(0, len(xml_stream), 3):
            res = t_det.parse_streaming_increment(xml_stream[idx : idx + 3], sglang_tools)
            if res.normal_text:
                t_normals.append(res.normal_text)
            for item in res.calls:
                slot = collected.setdefault(item.tool_index, {"name": "", "args": ""})
                if item.name:
                    slot["name"] = item.name
                if item.parameters:
                    slot["args"] += item.parameters
        end_res = t_det.flush("", sglang_tools)
        if end_res.normal_text:
            t_normals.append(end_res.normal_text)
        self.assertEqual("".join(t_normals), "prepost")
        self.assertEqual(collected[0]["name"], "get_weather")
        self.assertEqual(json.loads(collected[0]["args"]), {"city": "Hangzhou", "count": 1, "flag": True},)
        self.assertEqual(collected[1]["name"], "get_time")
        self.assertEqual(json.loads(collected[1]["args"]), {})
    async def test_streaming_and_non_streaming_end_to_end(self) -> None:
        renderer = self._make_renderer(self.tok_jinja, think_mode=1, via_factory=True)
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            tools=_sample_tools(),
        )
        rendered = renderer.render_chat(request)
        raw_out = (
            f"reasoning</think{_HYTK}>"
            f"{_TOOLCALLS_START}"
            f"{_TOOL_START}get_weather"
            f"{_ARG_KEY_START}city{_ARG_KEY_END}{_ARG_VALUE_START}Hangzhou{_ARG_VALUE_END}"
            f"{_ARG_KEY_START}count{_ARG_KEY_END}{_ARG_VALUE_START}1{_ARG_VALUE_END}"
            f"{_TOOL_END}"
            f"{_TOOLCALLS_END}"
        )
        out_ids = self.tok_jinja.tokenizer.encode(raw_out, add_special_tokens=False) + [120025]
        for is_streaming in (True, False):
            gen_cfg = GenerateConfig(thinking_mode=ThinkingMode.ENABLED, is_streaming=is_streaming)
            chunks = [[tid] for tid in out_ids] if is_streaming else [out_ids]
            out_gen = _fake_output_generator(chunks, seq_len=len(rendered.input_ids))
            stream_gen = renderer.render_response_stream(out_gen, request, gen_cfg)
            complete_gen = OpenaiEndpoint._complete_stream_response(stream_gen, None)
            async for _ in complete_gen:
                pass
            response = await complete_gen.gen_complete_response_once()
            self.assertEqual(len(response.choices), 1)
            choice = response.choices[0]
            self.assertEqual(choice.finish_reason, FinisheReason.tool_calls)
            self.assertEqual(choice.message.reasoning_content, "reasoning")
            self.assertIsNotNone(choice.message.tool_calls)
            assert choice.message.tool_calls is not None
            self.assertEqual(len(choice.message.tool_calls), 1)
            tc = choice.message.tool_calls[0]
            self.assertEqual(tc.function.name, "get_weather")
            self.assertEqual(json.loads(tc.function.arguments), {"city": "Hangzhou", "count": 1})
if __name__ == "__main__":
    main()
