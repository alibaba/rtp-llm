"""Unit tests for LongCat-2.5 OpenAI ChatRenderer (multimodal, thinking, tool calls)."""

import json
import os
import random
import shutil
import tempfile
from typing import AsyncGenerator, Callable, List, Optional
from unittest import IsolatedAsyncioTestCase, main

import torch
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig, ThinkingMode
from rtp_llm.config.py_config_modules import GenerateEnvConfig, RenderConfig
from rtp_llm.frontend.tokenizer_factory.tokenizer_factory import TokenizerFactory
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.frontend.tokenizer_factory.tokenizers.longcat_tokenizer import (
    LongCatTokenizer,
)
from rtp_llm.openai.api_datatype import (
    ChatCompletionRequest,
    ChatMessage,
    ContentPart,
    ContentPartTypeEnum,
    FinisheReason,
    GPTFunctionDefinition,
    GPTToolDefinition,
    ImageURL,
    RoleEnum,
    ToolCall,
)
from rtp_llm.openai.openai_endpoint import OpenaiEndpoint
from rtp_llm.openai.renderer_factory import ChatRendererFactory
from rtp_llm.openai.renderers.custom_renderer import RendererParams
from rtp_llm.openai.renderers.longcat_renderer import (
    LongCatRenderer,
    LongCatToolDetector,
    _parse_xml_argument_value,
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

LONGCAT_JINJA_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'system' -%}"
    "<longcat_system>{{ message['content'] }}\n"
    "{%- elif message['role'] == 'user' -%}"
    "<longcat_user>"
    "{%- if message['content'] is string -%}"
    "{{ message['content'] }}"
    "{%- else -%}"
    "{%- for part in message['content'] -%}"
    "{%- if part['type'] == 'text' -%}"
    "{{ part['text'] }}"
    "{%- elif part['type'] in ['image', 'image_url'] -%}"
    "<longcat_img_start><longcat_img_end>"
    "{%- elif part['type'] in ['video', 'video_url'] -%}"
    "<longcat_video_start><longcat_video_end>"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- elif message['role'] == 'assistant' -%}"
    "<longcat_assistant>{{ message['content'] or '' }}</longcat_s>"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<longcat_assistant>{%- endif -%}"
)

_SPECIAL_TOKEN_MAP = {
    214: "<longcat_video_pad>",
    215: "<longcat_video_end>",
    216: "<longcat_video_start>",
    221: "<longcat_img_pad>",
    222: "<longcat_img_end>",
    223: "<longcat_img_start>",
}

_PARSER_TAGS = [
    "<longcat_think>",
    "</longcat_think>",
    "<longcat_tool_call>",
    "</longcat_tool_call>",
    "<longcat_arg_key>",
    "</longcat_arg_key>",
    "<longcat_arg_value>",
    "</longcat_arg_value>",
    "<longcat_system>",
    "<longcat_user>",
    "<longcat_assistant>",
]

_WORDS = [
    "get_weather",
    "city",
    "Beijing",
    "reasoning",
    "answer",
    "\n",
    " ",
    "Describe",
    "Watch",
    "and",
    "hello",
    "then",
    "summarize",
]


def _build_synthetic_tokenizer(out_dir: str, chat_template: Optional[str]) -> str:
    os.makedirs(out_dir, exist_ok=True)
    vocab = {
        "<pad>": 0,
        "<longcat_s>": 1,
        "</longcat_s>": 2,
        "<unk>": 3,
    }
    next_id = 4
    for word in _WORDS:
        vocab[word] = next_id
        next_id += 1
    for tag in _PARSER_TAGS:
        vocab[tag] = next_id
        next_id += 1
    for idx in range(next_id, 224):
        vocab[
            (
                _SPECIAL_TOKEN_MAP[idx]
                if idx in _SPECIAL_TOKEN_MAP
                else f"<lc_special_{idx}>"
            )
        ] = idx

    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"[ \n]"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens(
        [
            AddedToken(t, special=True)
            for t in ["<pad>", "<longcat_s>", "</longcat_s>", "<unk>"]
            + [
                (
                    _SPECIAL_TOKEN_MAP[i]
                    if i in _SPECIAL_TOKEN_MAP
                    else f"<lc_special_{i}>"
                )
                for i in range(199, 224)
            ]
        ]
    )
    tok.add_tokens(
        [AddedToken(t, special=False, normalized=False) for t in _PARSER_TAGS]
    )

    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<longcat_s>",
        eos_token="</longcat_s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    fast.chat_template = chat_template
    fast.save_pretrained(out_dir)
    return out_dir


async def _fake_output_generator(
    output_ids: List[int],
    eos_id: int,
    seq_len: int,
    output_gen: Callable[..., GenerateOutput] = GenerateOutput,
) -> AsyncGenerator[GenerateOutputs, None]:
    for idx in range(len(output_ids)):
        token_tensor = torch.tensor([output_ids[idx : idx + 1]], dtype=torch.int)
        finished = torch.full((1,), idx == (len(output_ids) - 1), dtype=torch.bool)
        aux = AuxInfo()
        aux.input_len = seq_len
        aux.output_len = idx + 1
        outputs = GenerateOutputs()
        outputs.generate_outputs.append(
            output_gen(
                hidden_states=None,
                output_ids=token_tensor,
                finished=finished,
                aux_info=aux,
                loss=None,
                logits=None,
            )
        )
        yield outputs


class LongCatRendererTest(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="lc_renderer_test_")
        self.addCleanup(shutil.rmtree, self.tmp_dir, ignore_errors=True)
        jinja_dir = _build_synthetic_tokenizer(
            os.path.join(self.tmp_dir, "tok_jinja"), LONGCAT_JINJA_TEMPLATE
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
        think_mode: str = "disabled",
        via_factory: bool = False,
    ) -> LongCatRenderer:
        params = RendererParams(
            model_type="longcat_2_5",
            max_seq_len=2048,
            eos_token_id=2,
            stop_word_ids_list=[[2]],
        )
        gen_env_cfg = GenerateEnvConfig()
        gen_env_cfg.think_mode = think_mode
        render_cfg = RenderConfig()
        if via_factory:
            renderer = ChatRendererFactory.get_renderer(
                tokenizer,
                params,
                generate_env_config=gen_env_cfg,
                render_config=render_cfg,
            )
            self.assertIsInstance(renderer, LongCatRenderer)
            return renderer
        return LongCatRenderer(
            tokenizer,
            params,
            gen_env_cfg,
            render_config=render_cfg,
        )

    def _assert_multimodal_render(self, renderer: LongCatRenderer) -> None:
        img_url = "https://example.com/sample.png"
        vid_url = "https://example.com/sample.gif"
        request = ChatCompletionRequest(
            messages=[
                ChatMessage(
                    role=RoleEnum.user,
                    content=[
                        ContentPart(type=ContentPartTypeEnum.text, text="Describe "),
                        ContentPart(
                            type=ContentPartTypeEnum.image_url,
                            image_url=ImageURL(url=img_url),
                        ),
                        ContentPart(type=ContentPartTypeEnum.text, text=" and "),
                        ContentPart(
                            type=ContentPartTypeEnum.video_url,
                            video_url=ImageURL(url=vid_url),
                        ),
                    ],
                )
            ]
        )
        rendered = renderer.render_chat(request)
        self.assertIn("<longcat_img_start><longcat_img_end>", rendered.rendered_prompt)
        self.assertIn(
            "<longcat_video_start><longcat_video_end>", rendered.rendered_prompt
        )
        ids = rendered.input_ids
        self.assertIn(223, ids)
        self.assertIn(222, ids)
        img_s = ids.index(223)
        self.assertEqual(
            ids[img_s + 1],
            222,
            f"Expected adjacent [223, 222] with zero extra tokens, got {ids}",
        )
        self.assertIn(216, ids)
        self.assertIn(215, ids)
        vid_s = ids.index(216)
        self.assertEqual(
            ids[vid_s + 1],
            215,
            f"Expected adjacent [216, 215] with zero extra tokens, got {ids}",
        )
        self.assertEqual(
            [m.url for m in rendered.multimodal_inputs],
            [img_url, vid_url],
        )
        self.assertEqual(
            [MMUrlType(int(m.mm_type)) for m in rendered.multimodal_inputs],
            [MMUrlType.IMAGE, MMUrlType.VIDEO],
        )

    def test_multimodal_image_and_video_jinja_and_fallback(self) -> None:
        renderer_jinja = self._make_renderer(self.tok_jinja, via_factory=True)
        self._assert_multimodal_render(renderer_jinja)

        renderer_fallback = self._make_renderer(self.tok_none, via_factory=False)
        self._assert_multimodal_render(renderer_fallback)

    async def test_thinking_parsing(self) -> None:
        renderer = self._make_renderer(
            self.tok_jinja, think_mode="enabled", via_factory=True
        )
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            extra_configs=GenerateConfig(thinking_mode=ThinkingMode.ENABLED),
        )
        rendered = renderer.render_chat(request)
        raw_out = "<longcat_think>reasoning</longcat_think>answer"
        out_ids = self.tok_jinja.tokenizer.encode(raw_out, add_special_tokens=False) + [
            2
        ]

        for is_streaming in (True, False):
            gen_cfg = GenerateConfig(
                thinking_mode=ThinkingMode.ENABLED, is_streaming=is_streaming
            )
            out_gen = _fake_output_generator(
                out_ids, eos_id=2, seq_len=len(rendered.input_ids)
            )
            if not is_streaming:
                out_gen = await renderer._merge_non_streaming_outputs(out_gen)
            stream_gen = renderer.render_response_stream(
                out_gen,
                request,
                gen_cfg,
            )
            complete_gen = OpenaiEndpoint._complete_stream_response(stream_gen, None)
            async for _ in complete_gen:
                pass
            response = await complete_gen.gen_complete_response_once()

            self.assertEqual(len(response.choices), 1)
            msg = response.choices[0].message
            self.assertIsNotNone(msg.reasoning_content)
            self.assertEqual(msg.reasoning_content.strip(), "reasoning")
            self.assertEqual(msg.content.strip(), "answer")

    async def test_tool_call_parsing(self) -> None:
        renderer = self._make_renderer(self.tok_jinja, via_factory=True)
        tools = [
            GPTToolDefinition(
                function=GPTFunctionDefinition(
                    name="get_weather",
                    description="Get weather for a city.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                        },
                        "required": ["city"],
                    },
                )
            )
        ]
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            tools=tools,
        )
        rendered = renderer.render_chat(request)
        raw_out = (
            "<longcat_tool_call>get_weather\n"
            "<longcat_arg_key>city</longcat_arg_key>\n"
            "<longcat_arg_value>Beijing</longcat_arg_value>\n"
            "</longcat_tool_call>"
        )
        out_ids = self.tok_jinja.tokenizer.encode(raw_out, add_special_tokens=False) + [
            2
        ]

        for is_streaming in (True, False):
            out_gen = _fake_output_generator(
                out_ids, eos_id=2, seq_len=len(rendered.input_ids)
            )
            if not is_streaming:
                out_gen = await renderer._merge_non_streaming_outputs(out_gen)
            stream_gen = renderer.render_response_stream(
                out_gen,
                request,
                GenerateConfig(is_streaming=is_streaming),
            )
            complete_gen = OpenaiEndpoint._complete_stream_response(stream_gen, None)
            async for _ in complete_gen:
                pass
            response = await complete_gen.gen_complete_response_once()

            self.assertEqual(len(response.choices), 1)
            choice = response.choices[0]
            self.assertEqual(choice.finish_reason, FinisheReason.tool_calls)
            msg = choice.message
            self.assertIsNotNone(msg.tool_calls)
            self.assertEqual(len(msg.tool_calls), 1)
            tc = msg.tool_calls[0]
            self.assertIsInstance(tc, ToolCall)
            self.assertEqual(tc.function.name, "get_weather")
            self.assertEqual(json.loads(tc.function.arguments), {"city": "Beijing"})

    def test_longcat_tokenizer_suppresses_spurious_eos_injection(self) -> None:
        tok_dir = _build_synthetic_tokenizer(
            os.path.join(self.tmp_dir, "tok_eos_guard"), LONGCAT_JINJA_TEMPLATE
        )
        tj_path = os.path.join(tok_dir, "tokenizer.json")
        with open(tj_path) as f:
            tj = json.load(f)
        tj["post_processor"] = {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": False,
            "use_regex": True,
        }
        with open(tj_path, "w") as f:
            json.dump(tj, f)

        tc_path = os.path.join(tok_dir, "tokenizer_config.json")
        with open(tc_path) as f:
            tc = json.load(f)
        tc["tokenizer_class"] = "BloomTokenizer"
        tc["add_eos_token"] = True
        with open(tc_path, "w") as f:
            json.dump(tc, f)

        tok = TokenizerFactory.create(tok_dir, tok_dir, "longcat_2_5")
        self.assertIsInstance(tok, LongCatTokenizer)
        self.assertNotEqual(tok.encode("<longcat_user>hello<longcat_assistant>")[-1], 2)

        mid_ids = tok.encode("hello</longcat_s>answer")
        self.assertIn(2, mid_ids[:-1])
        self.assertNotEqual(mid_ids[-1], 2)

        renderer = self._make_renderer(BaseTokenizer(tok_dir), via_factory=True)
        rendered = renderer.render_chat(
            ChatCompletionRequest(
                messages=[ChatMessage(role=RoleEnum.user, content="hello")]
            )
        )
        self.assertNotEqual(rendered.input_ids[-1], 2)

    def test_detector_untyped_date_nested_last_arg_and_bounded_eval(self) -> None:
        sglang_tools = [
            Tool(
                type="function",
                function=Function(
                    name="record",
                    description="Record item",
                    parameters={
                        "type": "object",
                        "properties": {
                            "date": {},
                            "payload": {"type": "object"},
                        },
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="ping",
                    description="No-arg ping",
                    parameters={"type": "object", "properties": {}},
                ),
            ),
        ]
        xml = (
            "<longcat_tool_call>record\n"
            "<longcat_arg_key>date</longcat_arg_key>\n"
            "<longcat_arg_value>2026-12-05</longcat_arg_value>\n"
            "<longcat_arg_key>payload</longcat_arg_key>\n"
            '<longcat_arg_value>{"inner": 1}</longcat_arg_value>\n'
            "</longcat_tool_call>"
            "<longcat_tool_call>ping\n</longcat_tool_call>"
        )
        non_stream = LongCatToolDetector().detect_and_parse(xml, sglang_tools)
        self.assertEqual(len(non_stream.calls), 2)
        self.assertEqual(non_stream.calls[0].name, "record")
        self.assertEqual(
            json.loads(non_stream.calls[0].parameters),
            {"date": "2026-12-05", "payload": {"inner": 1}},
        )
        self.assertEqual(non_stream.calls[1].name, "ping")
        self.assertEqual(json.loads(non_stream.calls[1].parameters), {})

        # Bounded literal_eval & strict NaN/Infinity rejection
        val_nan, ok_nan = _parse_xml_argument_value("NaN", None)
        self.assertFalse(ok_nan)
        self.assertEqual(val_nan, "NaN")
        val_big, ok_big = _parse_xml_argument_value("(" * 70 + "1," + ")" * 70, None)
        self.assertFalse(ok_big)
        val_set, ok_set = _parse_xml_argument_value("{1, 2}", None)
        self.assertFalse(ok_set)

        # Streaming across 1-char splits: never emits bare '2' for '2026-12-05' and closes outer '}' after nested object
        rng = random.Random(2026)
        for trial in range(4):
            det = LongCatToolDetector()
            args_by_idx: dict[int, str] = {}
            names_by_idx: dict[int, str] = {}
            normals: List[str] = []
            pos = 0
            while pos < len(xml):
                step = 1 if trial == 0 else rng.randint(1, 4)
                res = det.parse_streaming_increment(
                    xml[pos : pos + step], sglang_tools
                )
                pos += step
                if res.normal_text:
                    normals.append(res.normal_text)
                for c in res.calls:
                    if c.name:
                        names_by_idx[c.tool_index] = c.name
                    if c.parameters:
                        if c.tool_index == 0 and c.parameters == "2":
                            self.fail("Emitted unquoted leading digit for untyped date")
                        prev = args_by_idx[c.tool_index] if c.tool_index in args_by_idx else ""
                        args_by_idx[c.tool_index] = prev + c.parameters
            end_res = det.finish(sglang_tools)
            if end_res.normal_text:
                normals.append(end_res.normal_text)
            self.assertEqual("".join(normals), "")
            self.assertEqual(names_by_idx[0], "record")
            self.assertEqual(
                json.loads(args_by_idx[0]),
                {"date": "2026-12-05", "payload": {"inner": 1}},
            )
            self.assertEqual(names_by_idx[1], "ping")
            self.assertEqual(json.loads(args_by_idx[1]), {})

    async def test_randomized_streaming_parity_and_logprobs(self) -> None:
        class _CharTok:
            def __init__(self) -> None:
                self.chat_template = None
                self.special = {
                    "</longcat_s>": 2,
                    "<longcat_think>": 100,
                    "</longcat_think>": 101,
                    "<longcat_tool_call>": 102,
                    "</longcat_tool_call>": 103,
                    "<longcat_arg_key>": 104,
                    "</longcat_arg_key>": 105,
                    "<longcat_arg_value>": 106,
                    "</longcat_arg_value>": 107,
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
        renderer = self._make_renderer(char_tok, think_mode="enabled", via_factory=True)  # type: ignore[arg-type]
        tools = [
            GPTToolDefinition(
                function=GPTFunctionDefinition(
                    name="book",
                    description="Book slot",
                    parameters={
                        "type": "object",
                        "properties": {
                            "day": {},
                            "count": {"type": "integer"},
                            "active": {"type": "boolean"},
                            "items": {"type": "array"},
                            "note": {"type": "null"},
                            "meta": {"type": "object"},
                        },
                    },
                )
            )
        ]
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="Book 2026-12-05")],
            tools=tools,
            logprobs=True,
        )
        raw = (
            "<longcat_think>plan</longcat_think>"
            "Ready"
            "<longcat_tool_call>book\n"
            "<longcat_arg_key>day</longcat_arg_key>\n"
            "<longcat_arg_value>2026-12-05</longcat_arg_value>\n"
            "<longcat_arg_key>count</longcat_arg_key>\n"
            "<longcat_arg_value>42</longcat_arg_value>\n"
            "<longcat_arg_key>active</longcat_arg_key>\n"
            "<longcat_arg_value>true</longcat_arg_value>\n"
            "<longcat_arg_key>items</longcat_arg_key>\n"
            "<longcat_arg_value>[1, 2]</longcat_arg_value>\n"
            "<longcat_arg_key>note</longcat_arg_key>\n"
            "<longcat_arg_value>null</longcat_arg_value>\n"
            "<longcat_arg_key>meta</longcat_arg_key>\n"
            '<longcat_arg_value>{"k": 1}</longcat_arg_value>\n'
            "</longcat_tool_call>"
        )
        ids = char_tok.encode(raw) + [2]

        async def _run_compact(chunks: List[List[int]], is_streaming: bool):
            async def _gen():
                total = 0
                for idx, ch in enumerate(chunks):
                    total += len(ch)
                    aux = AuxInfo(input_len=8, output_len=total)
                    yield GenerateOutputs(
                        generate_outputs=[
                            GenerateOutput(
                                output_ids=torch.tensor([ch], dtype=torch.int32),
                                finished=idx == len(chunks) - 1,
                                aux_info=aux,
                                token_logprobs=torch.full((len(ch),), -0.5),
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
                _gen(), request, GenerateConfig(is_streaming=is_streaming)
            )
            return await OpenaiEndpoint._collect_complete_response(stream, None)

        non_stream_resp = await _run_compact([ids], False)
        rng = random.Random(77)
        chunks: List[List[int]] = []
        pos = 0
        while pos < len(ids):
            step = rng.randint(1, 4)
            chunks.append(ids[pos : pos + step])
            pos += step
        stream_resp = await _run_compact(chunks, True)
        for resp in (non_stream_resp, stream_resp):
            choice = resp.choices[0]
            self.assertEqual(choice.message.reasoning_content, "plan")
            self.assertEqual(choice.message.content, "Ready")
            assert choice.message.tool_calls is not None
            self.assertEqual(len(choice.message.tool_calls), 1)
            self.assertEqual(
                json.loads(choice.message.tool_calls[0].function.arguments),
                {
                    "day": "2026-12-05",
                    "count": 42,
                    "active": True,
                    "items": [1, 2],
                    "note": None,
                    "meta": {"k": 1},
                },
            )
            assert choice.logprobs is not None
            assert choice.logprobs.content is not None
            self.assertGreater(len(choice.logprobs.content), 0)

    def test_streaming_xml_closing_tag_prefix_and_typed_literals(self) -> None:
        tools = [
            Tool(
                type="function",
                function=Function(
                    name="eval_expr",
                    description="Evaluate expression with options",
                    parameters={
                        "type": "object",
                        "properties": {
                            "expr": {"type": "string"},
                            "prefix_lt": {"type": "string"},
                            "flag": {"type": "boolean"},
                            "tags": {"type": "array"},
                            "limit": {"type": "integer"},
                        },
                    },
                ),
            )
        ]
        xml = (
            "<longcat_tool_call>eval_expr\n"
            "<longcat_arg_key>expr</longcat_arg_key>\n"
            "<longcat_arg_value>x <</longcat_arg_value>\n"
            "<longcat_arg_key>prefix_lt</longcat_arg_key>\n"
            "<longcat_arg_value></lo</longcat_arg_value>\n"
            "<longcat_arg_key>flag</longcat_arg_key>\n"
            "<longcat_arg_value>True</longcat_arg_value>\n"
            "<longcat_arg_key>tags</longcat_arg_key>\n"
            "<longcat_arg_value>['a', 'b']</longcat_arg_value>\n"
            "<longcat_arg_key>limit</longcat_arg_key>\n"
            "<longcat_arg_value>7</longcat_arg_value>\n"
            "</longcat_tool_call>"
        )
        non_stream = LongCatToolDetector().detect_and_parse(xml, tools)
        expected = {
            "expr": "x <",
            "prefix_lt": "</lo",
            "flag": True,
            "tags": ["a", "b"],
            "limit": 7,
        }
        self.assertEqual(len(non_stream.calls), 1)
        self.assertEqual(json.loads(non_stream.calls[0].parameters), expected)

        det = LongCatToolDetector()
        parts: List[str] = []
        for ch in xml:
            res = det.parse_streaming_increment(ch, tools)
            for item in res.calls:
                parts.append(item.parameters)
        self.assertEqual(json.loads("".join(parts)), expected)

    def test_missing_media_payload_raises_invalid_params(self) -> None:
        tok_dir = tempfile.mkdtemp(prefix="longcat_missing_media_")
        self.addCleanup(lambda: shutil.rmtree(tok_dir, ignore_errors=True))
        tok_file = os.path.join(tok_dir, "tokenizer.json")
        vocab = {
            "<unk>": 0,
            "<longcat_s>": 1,
            "</longcat_s>": 2,
            "<longcat_user>": 3,
            "<longcat_assistant>": 4,
            "hello": 5,
        }
        tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
        tk.pre_tokenizer = pre_tokenizers.Split(
            Regex(r"\s+|\S+"), behavior="isolated"
        )
        tk.save(tok_file)
        hf_tok = PreTrainedTokenizerFast(tokenizer_file=tok_file, unk_token="<unk>")
        hf_tok.save_pretrained(tok_dir)
        renderer = self._make_renderer(BaseTokenizer(tok_dir))

        bad_part = ContentPart.model_construct(
            type=ContentPartTypeEnum.image_url,
            image_url=None,
        )
        req = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content=[bad_part])]
        )
        with self.assertRaises(FtRuntimeException) as ctx:
            renderer.render_chat(req)
        self.assertEqual(ctx.exception.exception_type, ExceptionType.INVALID_PARAMS)


if __name__ == "__main__":
    main()
