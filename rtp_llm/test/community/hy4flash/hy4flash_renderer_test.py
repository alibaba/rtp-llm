"""Unit tests for Hy4-Flash OpenAI renderer, thinking/tool parsers, and Mint V4.1 compatibility."""

import json
import os
import random
import shutil
import tempfile
from typing import AsyncGenerator, List, Optional
from unittest import IsolatedAsyncioTestCase, main

import torch
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig, ThinkingMode
from rtp_llm.config.py_config_modules import GenerateEnvConfig, RenderConfig
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.openai.api_datatype import (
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
from rtp_llm.openai.reasoning_effort import (
    normalize_hy4_reasoning_effort,
    validate_reasoning_effort_for_model,
)
from rtp_llm.openai.renderer_factory import ChatRendererFactory
from rtp_llm.openai.renderers.custom_renderer import RendererParams
from rtp_llm.openai.renderers.hy4flash_renderer import (
    _ARG_KEY_END,
    _ARG_KEY_START,
    _ARG_VALUE_END,
    _ARG_VALUE_START,
    _HY_END,
    _THINK_END,
    _THINK_START,
    _TOOL_END,
    _TOOL_START,
    _TOOLCALLS_END,
    _TOOLCALLS_START,
    Hy4FlashRenderer,
    Hy4ReasoningDetector,
    Hy4ToolDetector,
)
from rtp_llm.openai.renderers.sglang_helpers.entrypoints.openai.protocol import (
    Function,
    Tool,
)
from rtp_llm.utils.base_model_datatypes import (
    AuxInfo,
    GenerateOutput,
    GenerateOutputs,
    MMUrlType,
)

_HYTK = ":opensource"
_SPECIAL_TOKEN_MAP = {
    120000: f"<｜hy_start{_HYTK}｜>",
    120001: f"<｜hy_middle{_HYTK}｜>",
    120025: f"<｜hy_end{_HYTK}｜>",
    120029: f"<think{_HYTK}>",
    120030: f"</think{_HYTK}>",
    120033: f"<tool_call{_HYTK}>",
    120034: f"</tool_call{_HYTK}>",
    120035: f"<tool_calls{_HYTK}>",
    120036: f"</tool_calls{_HYTK}>",
    120037: f"<tool_response{_HYTK}>",
    120038: f"</tool_response{_HYTK}>",
    120039: f"<｜reasoning_mode{_HYTK}｜>",
    120040: f"<arg_key{_HYTK}>",
    120041: f"</arg_key{_HYTK}>",
    120042: f"<arg_value{_HYTK}>",
    120043: f"</arg_value{_HYTK}>",
    120118: f"<｜hy_image▁start{_HYTK}｜>",
    120119: f"<｜hy_image▁end{_HYTK}｜>",
    120120: f"<｜hy_image▁pad{_HYTK}｜>",
    120122: f"<｜hy_video▁start{_HYTK}｜>",
    120123: f"<｜hy_video▁end{_HYTK}｜>",
    120124: f"<｜hy_video▁pad{_HYTK}｜>",
}

_HY4_MODEL_PATH = os.environ.get(
    "HY4FLASH_CKPT_PATH",
    "/mnt/fuse/smoke-test/hf/Tencent-Hunyuan--Hy4-flash-FP8--02b4409ce1b001a6fea1cf13f58b7b84be00c1eb",
)

_WORDS = [
    "system",
    "user",
    "assistant",
    "tool",
    "hello",
    "world",
    "Describe",
    "Watch",
    "and",
    "then",
    "get_weather",
    "get_time",
    "city",
    "Hangzhou",
    "count",
    "flag",
    "reasoning",
    "answer",
    "reasoning_effort:high",
    "reasoning_effort:max",
    "reasoning_effort:no_think",
    "\n",
    " ",
    "1",
    "true",
]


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
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token=f"<｜hy_start{_HYTK}｜>",
        eos_token=f"<｜hy_end{_HYTK}｜>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    fast.chat_template = chat_template
    fast.save_pretrained(out_dir)
    return out_dir


async def _fake_output_generator(
    chunks: List[List[int]],
    seq_len: int,
) -> AsyncGenerator[GenerateOutputs, None]:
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
            GenerateOutput(
                hidden_states=None,
                output_ids=token_tensor,
                finished=finished,
                aux_info=aux,
                loss=None,
                logits=None,
            )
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
                    "properties": {
                        "city": {"type": "string"},
                        "count": {"type": "integer"},
                        "flag": {"type": "boolean"},
                        "meta": {"type": "object"},
                    },
                    "required": ["city"],
                },
            ),
        ),
        GPTToolDefinition(
            type="function",
            function=GPTFunctionDefinition(
                name="get_time",
                description="Fetch current UTC time",
                parameters={"type": "object", "properties": {}},
            ),
        ),
    ]


def _sample_sglang_tools() -> List[Tool]:
    return [
        Tool(
            type="function",
            function=Function(
                name=t.function.name,
                description=t.function.description,
                parameters=t.function.parameters,
            ),
        )
        for t in _sample_tools()
    ]


class Hy4FlashRendererTest(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="hy4_renderer_test_")
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)
        jinja_tpl = _load_real_jinja_template()
        jinja_dir = _build_synthetic_tokenizer(
            os.path.join(self.tmp_dir, "tok_jinja"), jinja_tpl
        )
        plain_dir = _build_synthetic_tokenizer(
            os.path.join(self.tmp_dir, "tok_none"), None
        )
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
        params = RendererParams(
            model_type=model_type,
            max_seq_len=4096,
            eos_token_id=120025,
            stop_word_ids_list=[[120025]],
        )
        gen_env = GenerateEnvConfig()
        gen_env.think_mode = think_mode
        render_cfg = RenderConfig()
        if via_factory:
            renderer = ChatRendererFactory.get_renderer(
                tokenizer,
                params,
                generate_env_config=gen_env,
                render_config=render_cfg,
            )
            match renderer:
                case Hy4FlashRenderer():
                    return renderer
                case _:
                    self.fail(f"Expected Hy4FlashRenderer, got {renderer}")
        return Hy4FlashRenderer(tokenizer, params, gen_env, render_config=render_cfg)

    def test_factory_registration_and_reasoning_format(self) -> None:
        for mtype in (
            "hy_v4_flash",
            "hy_v4_flash_dfly",
            "hy_v4",
            "hy_v4_dfly",
            "hy_v4_vl",
        ):
            renderer = self._make_renderer(
                self.tok_none, model_type=mtype, via_factory=True
            )
            fmt = renderer.get_reasoning_format()
            self.assertEqual(fmt.tag_begin, f"<think{_HYTK}>")
            self.assertEqual(fmt.tag_end, f"</think{_HYTK}>")

    def test_reasoning_effort_normalization_and_mint_v41_compatibility(self) -> None:
        self.assertEqual(normalize_hy4_reasoning_effort(None), "high")
        self.assertEqual(normalize_hy4_reasoning_effort("no_think"), "no_think")
        self.assertEqual(normalize_hy4_reasoning_effort("none"), "no_think")
        self.assertEqual(normalize_hy4_reasoning_effort("minimal"), "no_think")
        self.assertEqual(normalize_hy4_reasoning_effort("low"), "high")
        self.assertEqual(normalize_hy4_reasoning_effort("medium"), "high")
        self.assertEqual(normalize_hy4_reasoning_effort("high"), "high")
        self.assertEqual(normalize_hy4_reasoning_effort("xhigh"), "max")
        self.assertEqual(normalize_hy4_reasoning_effort("max"), "max")
        self.assertEqual(normalize_hy4_reasoning_effort(50), "high")
        self.assertEqual(normalize_hy4_reasoning_effort(95), "max")

        validate_reasoning_effort_for_model(75, "hy_v4_flash")
        validate_reasoning_effort_for_model("minimal", "hy_v4_flash")
        for bad in (True, False, 0, 101, "invalid"):
            with self.assertRaises(ValueError):
                validate_reasoning_effort_for_model(bad, "hy_v4_flash")

        renderer = self._make_renderer(self.tok_jinja, think_mode=1)
        # Mint V4.1 thinking.type="disabled" and integer effort should render cleanly.
        req_disabled = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            thinking=ThinkingConfig(type="disabled"),
        )
        self.assertEqual(
            renderer.resolve_thinking_mode(req_disabled), ThinkingMode.DISABLED
        )
        prompt_dis = renderer.render_chat(req_disabled).rendered_prompt
        self.assertIn("reasoning_effort:no_think", prompt_dis)
        self.assertTrue(
            prompt_dis.endswith(
                f"<｜hy_start{_HYTK}｜>assistant<｜hy_middle{_HYTK}｜><think{_HYTK}></think{_HYTK}>"
            )
        )

        req_numeric = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            reasoning_effort=95,
            thinking=ThinkingConfig(type="enabled"),
        )
        self.assertEqual(
            renderer.resolve_thinking_mode(req_numeric), ThinkingMode.ENABLED
        )
        # The mounted checkpoint's chat_template only accepts no_think/high, so the
        # ``max`` prompt shape is verified through the template-less renderer path.
        renderer_plain = self._make_renderer(self.tok_none, think_mode=1)
        prompt_max = renderer_plain.render_chat(req_numeric).rendered_prompt
        self.assertIn("reasoning_effort:max", prompt_max)
        self.assertTrue(
            prompt_max.endswith(
                f"<｜hy_start{_HYTK}｜>assistant<｜hy_middle{_HYTK}｜><think{_HYTK}>"
            )
        )

        # Named tool_choice and tool_choice="required" must be accepted without 400.
        tools = _sample_tools()
        for choice in (
            "required",
            {"type": "function", "function": {"name": "get_weather"}},
        ):
            req_tool = ChatCompletionRequest(
                messages=[ChatMessage(role=RoleEnum.user, content="hello")],
                tools=tools,
                tool_choice=choice,
            )
            renderer.apply_chat_completion_constraints(req_tool, GenerateConfig())

        req_none_tools = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            tools=tools,
            tool_choice="none",
        )
        prompt_no_tools = renderer.render_chat(req_none_tools).rendered_prompt
        self.assertNotIn("<tools>", prompt_no_tools)

    def test_tools_tojson_and_history_tool_calls_jinja_and_fallback(self) -> None:
        tools = _sample_tools()
        req = ChatCompletionRequest(
            messages=[
                ChatMessage(role=RoleEnum.system, content="sys"),
                ChatMessage(role=RoleEnum.user, content="hello"),
                ChatMessage(
                    role=RoleEnum.assistant,
                    content="",
                    reasoning_content="reasoning",
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            type="function",
                            function=FunctionCall(
                                name="get_weather",
                                arguments='{"city": "Hangzhou", "count": 1, "flag": true}',
                            ),
                        )
                    ],
                ),
                ChatMessage(
                    role=RoleEnum.tool,
                    tool_call_id="call_1",
                    content='{"temp": 20}',
                ),
            ],
            tools=tools,
        )
        for renderer in (
            self._make_renderer(self.tok_jinja, think_mode=1),
            self._make_renderer(self.tok_none, think_mode=1),
        ):
            prompt = renderer.render_chat(req).rendered_prompt
            # String fields in tools schema must remain valid quoted JSON (not unquoted get_weather).
            self.assertIn('"name": "get_weather"', prompt)
            self.assertIn(f"<tool_call{_HYTK}>get_weather", prompt)
            self.assertIn(
                f"<arg_key{_HYTK}>city</arg_key{_HYTK}><arg_value{_HYTK}>Hangzhou</arg_value{_HYTK}>",
                prompt,
            )
            self.assertIn(
                f"<arg_key{_HYTK}>count</arg_key{_HYTK}><arg_value{_HYTK}>1</arg_value{_HYTK}>",
                prompt,
            )
            self.assertIn(
                f"<arg_key{_HYTK}>flag</arg_key{_HYTK}><arg_value{_HYTK}>true</arg_value{_HYTK}>",
                prompt,
            )
            self.assertIn(
                f"<tool_response{_HYTK}>" + '{"temp": 20}' + f"</tool_response{_HYTK}>",
                prompt,
            )

    def test_multimodal_urls_and_system_rejection(self) -> None:
        img_url = "https://example.com/a.png"
        vid_url = "https://example.com/b.mp4"
        req = ChatCompletionRequest(
            messages=[
                ChatMessage(
                    role=RoleEnum.user,
                    content=[
                        ContentPart(type=ContentPartTypeEnum.text, text="Describe "),
                        ContentPart(
                            type=ContentPartTypeEnum.image_url,
                            image_url=ImageURL(url=img_url),
                            preprocess_config=MMPreprocessConfigPart(max_pixels=1024),
                        ),
                        ContentPart(type=ContentPartTypeEnum.text, text=" and "),
                        ContentPart(
                            type=ContentPartTypeEnum.video_url,
                            video_url=ImageURL(url=vid_url),
                            preprocess_config=MMPreprocessConfigPart(fps=2),
                        ),
                    ],
                )
            ]
        )
        for renderer in (
            self._make_renderer(self.tok_jinja),
            self._make_renderer(self.tok_none),
        ):
            rendered = renderer.render_chat(req)
            self.assertEqual(
                [m.url for m in rendered.multimodal_inputs], [img_url, vid_url]
            )
            self.assertEqual(
                [MMUrlType(int(m.mm_type)) for m in rendered.multimodal_inputs],
                [MMUrlType.IMAGE, MMUrlType.VIDEO],
            )
            self.assertEqual(
                rendered.multimodal_inputs[0].mm_preprocess_config.max_pixels, 1024
            )
            self.assertEqual(rendered.multimodal_inputs[1].mm_preprocess_config.fps, 2)
            # Token IDs must keep exact image [120118, 120120, 120119] & video [120122, 120124, 120123] triples.
            img_idx = rendered.input_ids.index(120118)
            self.assertEqual(
                rendered.input_ids[img_idx : img_idx + 3], [120118, 120120, 120119]
            )
            vid_idx = rendered.input_ids.index(120122)
            self.assertEqual(
                rendered.input_ids[vid_idx : vid_idx + 3], [120122, 120124, 120123]
            )

            sys_img_req = ChatCompletionRequest(
                messages=[
                    ChatMessage(
                        role=RoleEnum.system,
                        content=[
                            ContentPart(
                                type=ContentPartTypeEnum.image_url,
                                image_url=ImageURL(url=img_url),
                            )
                        ],
                    )
                ]
            )
            with self.assertRaises(FtRuntimeException):
                renderer.render_chat(sys_img_req)

    def test_real_checkpoint_tokenizer_parity_if_present(self) -> None:
        if not os.path.exists(os.path.join(_HY4_MODEL_PATH, "tokenizer.json")):
            self.skipTest(f"{_HY4_MODEL_PATH} unavailable")
        real_tok = BaseTokenizer(_HY4_MODEL_PATH)
        renderer = self._make_renderer(real_tok, think_mode=1, via_factory=True)
        req = ChatCompletionRequest(
            messages=[
                ChatMessage(
                    role=RoleEnum.user,
                    content=[
                        ContentPart(type=ContentPartTypeEnum.text, text="Look "),
                        ContentPart(
                            type=ContentPartTypeEnum.image_url,
                            image_url=ImageURL(url="https://example.com/x.jpg"),
                        ),
                        ContentPart(
                            type=ContentPartTypeEnum.video_url,
                            video_url=ImageURL(url="https://example.com/y.mp4"),
                        ),
                    ],
                )
            ],
            tools=_sample_tools(),
        )
        rendered = renderer.render_chat(req)
        img_pos = rendered.input_ids.index(120118)
        self.assertEqual(
            rendered.input_ids[img_pos : img_pos + 3], [120118, 120120, 120119]
        )
        vid_pos = rendered.input_ids.index(120122)
        self.assertEqual(
            rendered.input_ids[vid_pos : vid_pos + 3], [120122, 120124, 120123]
        )
        self.assertEqual(
            rendered.input_ids[:2],
            [120000, real_tok.encode("system", add_special_tokens=False)[0]],
        )

    def test_split_chunk_reasoning_and_tool_detectors(self) -> None:
        # Verify partial-tag buffering under arbitrary 2-char slicing.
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
            res = t_det.parse_streaming_increment(
                xml_stream[idx : idx + 3], sglang_tools
            )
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
        self.assertEqual(
            json.loads(collected[0]["args"]),
            {"city": "Hangzhou", "count": 1, "flag": True},
        )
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
        out_ids = self.tok_jinja.tokenizer.encode(raw_out, add_special_tokens=False) + [
            120025
        ]
        # Deliver 1 token per chunk in streaming, full sequence in non-streaming.
        for is_streaming in (True, False):
            gen_cfg = GenerateConfig(
                thinking_mode=ThinkingMode.ENABLED, is_streaming=is_streaming
            )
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
            self.assertEqual(
                json.loads(tc.function.arguments), {"city": "Hangzhou", "count": 1}
            )

    def test_incomplete_arg_key_never_stalls_and_randomized_parity(self) -> None:
        sglang_tools = _sample_sglang_tools()
        broken_then_valid = (
            f"{_TOOLCALLS_START}"
            f"{_TOOL_START}get_weather"
            f"{_ARG_KEY_START}city{_ARG_KEY_END}{_ARG_VALUE_START}Hangzhou{_ARG_VALUE_END}"
            f"{_ARG_KEY_START}dangling"
            f"{_TOOL_END}"
            f"{_TOOL_START}get_time{_TOOL_END}"
            f"{_TOOLCALLS_END}done"
        )
        rng = random.Random(303)
        for chunk_mode in ("1char", "rand"):
            det = Hy4ToolDetector()
            normals: List[str] = []
            calls_by_idx: dict[int, dict[str, str]] = {}
            pos = 0
            while pos < len(broken_then_valid):
                step = 1 if chunk_mode == "1char" else rng.randint(1, 4)
                res = det.parse_streaming_increment(
                    broken_then_valid[pos : pos + step], sglang_tools
                )
                pos += step
                if res.normal_text:
                    normals.append(res.normal_text)
                for c in res.calls:
                    slot = calls_by_idx.setdefault(c.tool_index, {"name": "", "args": ""})
                    if c.name:
                        slot["name"] = c.name
                    if c.parameters:
                        slot["args"] += c.parameters
            end_res = det.flush("", sglang_tools)
            if end_res.normal_text:
                normals.append(end_res.normal_text)
            self.assertEqual("".join(normals), "done")
            self.assertEqual(calls_by_idx[0]["name"], "get_weather")
            self.assertEqual(json.loads(calls_by_idx[0]["args"]), {"city": "Hangzhou"})
            self.assertEqual(calls_by_idx[1]["name"], "get_time")
            self.assertEqual(json.loads(calls_by_idx[1]["args"]), {})

    async def test_continuation_stop_order_logprobs_and_char_parity(self) -> None:
        class _CharTok:
            def __init__(self) -> None:
                self.chat_template = None
                self.special = {
                    _HY_END: 120025,
                    _THINK_START: 120029,
                    _THINK_END: 120030,
                    _TOOL_START: 120033,
                    _TOOL_END: 120034,
                    _TOOLCALLS_START: 120035,
                    _TOOLCALLS_END: 120036,
                    _ARG_KEY_START: 120040,
                    _ARG_KEY_END: 120041,
                    _ARG_VALUE_START: 120042,
                    _ARG_VALUE_END: 120043,
                }
                self.rev = {v: k for k, v in self.special.items()}
                self.sorted_sp = sorted(self.special.keys(), key=len, reverse=True)

            def convert_tokens_to_ids(self, tok: str) -> Optional[int]:
                return self.special[tok] if tok in self.special else None

            def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
                del add_special_tokens
                out: List[int] = []
                i = 0
                while i < len(text):
                    hit = ""
                    for sp in self.sorted_sp:
                        if text.startswith(sp, i):
                            hit = sp
                            break
                    if hit:
                        out.append(self.special[hit])
                        i += len(hit)
                    else:
                        out.append(200 + ord(text[i]))
                        i += 1
                return out

            def decode(self, ids: List[int], **kwargs) -> str:
                del kwargs
                parts: List[str] = []
                for tid in ids:
                    if tid in self.rev:
                        parts.append(self.rev[tid])
                    elif tid >= 200:
                        parts.append(chr(tid - 200))
                return "".join(parts)

        char_tok = _CharTok()
        renderer = self._make_renderer(char_tok, think_mode=1, via_factory=True)  # type: ignore[arg-type]

        # 1. Assistant continuation does not end with <think:opensource> -> force_reasoning=False.
        cont_req = ChatCompletionRequest(
            messages=[
                ChatMessage(role=RoleEnum.user, content="Hi"),
                ChatMessage(role=RoleEnum.assistant, content="Prefill "),
            ]
        )
        cont_parser = renderer._create_reasoning_parser(cont_req)
        assert cont_parser is not None
        self.assertFalse(cont_parser.detector._in_reasoning)

        # 2. _flush_buffer stop-word ordering + compact logprobs + 1-4 char streaming parity.
        req = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="Weather?")],
            tools=_sample_tools(),
            stop=["STOP_HERE"],
            logprobs=True,
        )
        raw = (
            f"plan{_THINK_END}"
            f"{_TOOLCALLS_START}{_TOOL_START}get_weather"
            f"{_ARG_KEY_START}city{_ARG_KEY_END}{_ARG_VALUE_START}Paris{_ARG_VALUE_END}"
            f"{_TOOL_END}{_TOOLCALLS_END}AnswerSTOP_HEREtail"
        )
        ids = char_tok.encode(raw)

        async def _run(chunks: List[List[int]], is_streaming: bool):
            async def _gen():
                total = 0
                for idx, ch in enumerate(chunks):
                    total += len(ch)
                    yield GenerateOutputs(
                        generate_outputs=[
                            GenerateOutput(
                                output_ids=torch.tensor([ch], dtype=torch.int32),
                                finished=idx == len(chunks) - 1,
                                aux_info=AuxInfo(input_len=8, output_len=total),
                                token_logprobs=torch.full((len(ch),), -0.3),
                                top_logprob_token_ids=torch.empty(
                                    (len(ch), 0), dtype=torch.int32
                                ),
                                top_logprobs=torch.empty((len(ch), 0)),
                                logprobs_offset=0,
                                logprobs_count=len(ch),
                            )
                        ]
                    )

            stream = renderer.render_response_stream(
                _gen(),
                req,
                GenerateConfig(
                    thinking_mode=ThinkingMode.ENABLED,
                    is_streaming=is_streaming,
                    stop_words_str=["STOP_HERE"],
                ),
            )
            return await OpenaiEndpoint._collect_complete_response(stream, None)

        non_stream_resp = await _run([ids], False)
        rng = random.Random(404)
        chunks: List[List[int]] = []
        pos = 0
        while pos < len(ids):
            step = rng.randint(1, 4)
            chunks.append(ids[pos : pos + step])
            pos += step
        stream_resp = await _run(chunks, True)
        for resp in (non_stream_resp, stream_resp):
            choice = resp.choices[0]
            self.assertEqual(choice.message.reasoning_content, "plan")
            self.assertEqual(choice.message.content, "Answer")
            assert choice.message.tool_calls is not None
            self.assertEqual(len(choice.message.tool_calls), 1)
            self.assertEqual(
                json.loads(choice.message.tool_calls[0].function.arguments),
                {"city": "Paris"},
            )
            assert choice.logprobs is not None
            assert choice.logprobs.content is not None
            self.assertGreater(len(choice.logprobs.content), 0)

        # 3. Direct _flush_buffer stop-word ordering check inside open thinking block.
        statuses = await renderer._create_status_list(1, req)
        st = statuses[0]
        st.delta_output_string = "partial_thoughtSTOP_HERE_leaked"
        st.output = GenerateOutput(
            output_ids=torch.tensor([[200]], dtype=torch.int32),
            finished=True,
            aux_info=AuxInfo(input_len=4, output_len=1),
            token_logprobs=torch.full((1,), -0.2),
            top_logprob_token_ids=torch.empty((1, 0), dtype=torch.int32),
            top_logprobs=torch.empty((1, 0)),
            logprobs_offset=0,
            logprobs_count=1,
        )
        renderer._accumulate_compact_logprobs(
            st, st.output.output_ids, renderer._compact_payload(st.output)
        )
        st.reasoning_logprob_text = "partial_thoughtSTOP_HERE_leaked"
        from rtp_llm.openai.renderers.custom_renderer import ThinkStatus

        ts = ThinkStatus(
            enable_think_mode=True,
            is_streaming=True,
        )
        flushed = await renderer._flush_buffer([st], ["STOP_HERE"], True, [ts])
        self.assertEqual(flushed.choices[0].delta.reasoning_content, "partial_thought")
        self.assertIsNone(flushed.choices[0].delta.content)
        self.assertEqual(st.finish_reason, FinisheReason.stop)

    def test_missing_media_payload_raises_invalid_params(self) -> None:
        renderer = self._make_renderer(self.tok_jinja, think_mode=1)
        for ptype in (ContentPartTypeEnum.image_url, ContentPartTypeEnum.video_url):
            bad_part = ContentPart.model_construct(
                type=ptype,
                image_url=None,
                video_url=None,
            )
            req = ChatCompletionRequest(
                messages=[ChatMessage(role=RoleEnum.user, content=[bad_part])]
            )
            with self.assertRaises(FtRuntimeException) as ctx:
                renderer.render_chat(req)
            self.assertEqual(
                ctx.exception.exception_type, ExceptionType.INVALID_PARAMS
            )


if __name__ == "__main__":
    main()
