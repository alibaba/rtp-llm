import asyncio
from concurrent.futures import ThreadPoolExecutor
import re
import threading
import unittest
from unittest.mock import patch

from jinja2 import Environment
import torch

from rtp_llm.config.generate_config import GenerateConfig
from rtp_llm.config.py_config_modules import GenerateEnvConfig, RenderConfig
from rtp_llm.frontend.tokenizer_factory.tokenizers.qwen_tokenizer import (
    _QWEN35_DEFAULT_CHAT_TEMPLATE,
)
from rtp_llm.openai.api_datatype import (
    ChatCompletionRequest,
    ChatMessage,
    RoleEnum,
)
from rtp_llm.openai.renderers import qwen35_renderer as qwen35_mod
from rtp_llm.openai.renderers.custom_renderer import RendererParams
from rtp_llm.openai.renderers.qwen35_renderer import Qwen35Renderer, Qwen4Renderer
from rtp_llm.utils.base_model_datatypes import (
    AuxInfo,
    GenerateInput,
    GenerateOutput,
    GenerateOutputs,
)


_SPECIAL_MAP = {
    "<|im_start|>": 248045,
    "<|im_end|>": 248046,
    "<think>": 248068,
    "</think>": 248069,
}
_SPECIAL_RE = re.compile(r"(<\|im_start\|>|<\|im_end\|>|<think>|</think>)")


class _DeterministicSegmentTokenizer:
    path = ""
    chat_template = _QWEN35_DEFAULT_CHAT_TEMPLATE

    def __init__(self, *, add_bos: bool = True, add_eos: bool = False) -> None:
        self.add_bos = add_bos
        self.add_eos = add_eos
        self.calls: list[tuple[str, bool]] = []
        self._lock = threading.Lock()

    def apply_chat_template(self, messages, **kwargs):
        env = Environment()
        env.globals["raise_exception"] = self._raise_exception
        template = env.from_string(self.chat_template)
        return template.render(messages=messages, **kwargs)

    def _raise_exception(self, message):
        raise ValueError(message)

    def encode(self, prompt: str, add_special_tokens: bool = True):
        with self._lock:
            self.calls.append((prompt, add_special_tokens))
        ids: list[int] = [1] if (self.add_bos and add_special_tokens) else []
        for part in _SPECIAL_RE.split(prompt):
            if not part:
                continue
            if part in _SPECIAL_MAP:
                ids.append(_SPECIAL_MAP[part])
            else:
                ids.extend(1000 + b for b in part.encode("utf-8"))
        if self.add_eos and add_special_tokens:
            ids.append(2)
        return ids

    def decode(self, token_ids):
        return ""


class _NoKwargMockTokenizer:
    path = ""
    chat_template = _QWEN35_DEFAULT_CHAT_TEMPLATE

    def apply_chat_template(self, messages, **kwargs):
        env = Environment()
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(
            ValueError(msg)
        )
        return env.from_string(self.chat_template).render(messages=messages, **kwargs)

    def encode(self, prompt: str):
        return [100 + b for b in prompt.encode("utf-8")]

    def decode(self, token_ids):
        return ""


class _NonAdditiveMockTokenizer(_DeterministicSegmentTokenizer):
    def __init__(self) -> None:
        super().__init__(add_bos=False, add_eos=True)


def _make_renderer(tokenizer, cls=Qwen35Renderer):
    return cls(
        tokenizer,
        RendererParams(
            model_type="qwen35_dense",
            max_seq_len=262144,
            eos_token_id=248046,
            stop_word_ids_list=[],
        ),
        GenerateEnvConfig(),
        RenderConfig(),
    )


def _long_text(tag: str, min_chars: int = 5000) -> str:
    unit = f"{tag}-payload-line-0123456789\n"
    return unit * ((min_chars // len(unit)) + 1)


class Qwen35PrefixCacheTest(unittest.TestCase):
    def test_prefix_cache_hit_and_miss_on_multiturn_and_mutation(self):
        tok = _DeterministicSegmentTokenizer(add_bos=True)
        renderer = _make_renderer(tok)

        sys_msg = ChatMessage(role=RoleEnum.system, content=_long_text("sys", 4500))
        u1 = ChatMessage(role=RoleEnum.user, content="Turn 1 query " + ("A" * 512))
        req1 = ChatCompletionRequest(messages=[sys_msg, u1])

        res1 = renderer.render_chat(req1)
        self.assertGreaterEqual(len(res1.rendered_prompt), 4096)
        self.assertEqual(res1.input_ids, tok.encode(res1.rendered_prompt))
        self.assertEqual(len(renderer._prefix_cache), 1)

        # Turn 2: append assistant + user -> hits Turn 1 cached prefix, never re-encodes sys+u1.
        a1 = ChatMessage(
            role=RoleEnum.assistant,
            content="answer 1",
            reasoning_content="think 1",
        )
        u2 = ChatMessage(
            role=RoleEnum.user, content="<tool_response>\nres 1\n</tool_response>"
        )
        tok.calls.clear()
        res2 = renderer.render_chat(
            ChatCompletionRequest(messages=[sys_msg, u1, a1, u2])
        )
        self.assertEqual(res2.input_ids, tok.encode(res2.rendered_prompt))
        # First two calls during res2 render are mid [best_cut:last_cut] and suffix [last_cut:].
        # Neither should contain the Turn 1 system message text.
        render_calls = tok.calls[:2]
        self.assertTrue(all("sys-payload-line" not in text for text, _ in render_calls))
        self.assertTrue(all(add_spec is False for _, add_spec in render_calls))
        self.assertEqual(len(renderer._prefix_cache), 2)

        # Middle-message mutation: altering u1 changes the digest at end(u1) and misses end(u2),
        # while end(sys) is not cached -> cleanly re-encodes and produces exact IDs.
        mutated_u1 = ChatMessage(
            role=RoleEnum.user, content="Turn 1 MUTATED " + ("B" * 512)
        )
        tok.calls.clear()
        res_mut = renderer.render_chat(
            ChatCompletionRequest(messages=[sys_msg, mutated_u1, a1, u2])
        )
        expected_mut = tok.encode(res_mut.rendered_prompt)
        self.assertEqual(res_mut.input_ids, expected_mut)

    def test_think_stripped_multiturn_hits_earlier_prefix(self):
        tok = _DeterministicSegmentTokenizer(add_bos=True)
        renderer = _make_renderer(tok)

        sys_msg = ChatMessage(role=RoleEnum.system, content=_long_text("sys", 4600))
        u1 = ChatMessage(role=RoleEnum.user, content="Initial user question")
        res1 = renderer.render_chat(ChatCompletionRequest(messages=[sys_msg, u1]))
        self.assertEqual(res1.input_ids, tok.encode(res1.rendered_prompt))
        self.assertEqual(len(renderer._prefix_cache), 1)

        # Turn 2 (tool response): a1 retains <think> in _QWEN35_DEFAULT_CHAT_TEMPLATE.
        a1 = ChatMessage(
            role=RoleEnum.assistant,
            reasoning_content="deep reasoning step",
            content="running tool",
        )
        t1 = ChatMessage(
            role=RoleEnum.user,
            content="<tool_response>\ntool output 1\n</tool_response>",
        )
        res2 = renderer.render_chat(
            ChatCompletionRequest(messages=[sys_msg, u1, a1, t1])
        )
        self.assertEqual(res2.input_ids, tok.encode(res2.rendered_prompt))

        # Turn 3 (new regular user query): template strips <think> from a1, so end(t1) misses,
        # yet end(u1) from Turn 1 still matches and avoids re-encoding sys+u1!
        a2 = ChatMessage(
            role=RoleEnum.assistant,
            reasoning_content="more reasoning",
            content="done",
        )
        u2 = ChatMessage(role=RoleEnum.user, content="Follow-up non-tool user question")
        tok.calls.clear()
        res3 = renderer.render_chat(
            ChatCompletionRequest(messages=[sys_msg, u1, a1, t1, a2, u2])
        )
        expected3 = tok.encode(res3.rendered_prompt)
        self.assertEqual(res3.input_ids, expected3)
        # Only mid ([end(u1):end(u2)]) and suffix ([end(u2):]) were encoded on Turn 3.
        self.assertTrue(
            all("sys-payload-line" not in text for text, _ in tok.calls[:2])
        )
        self.assertTrue(all(add_spec is False for _, add_spec in tok.calls[:2]))

    def test_short_prompt_and_multimodal_bypass_cache(self):
        tok = _DeterministicSegmentTokenizer(add_bos=True)
        renderer = _make_renderer(tok)

        short_req = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hi")]
        )
        res_short = renderer.render_chat(short_req)
        self.assertEqual(res_short.input_ids, tok.encode(res_short.rendered_prompt))
        self.assertEqual(len(renderer._prefix_cache), 0)

        mm_req = ChatCompletionRequest(
            messages=[
                ChatMessage(role=RoleEnum.system, content=_long_text("mm", 4500)),
                ChatMessage(
                    role=RoleEnum.user,
                    content=[
                        {"type": "image_url", "image_url": {"url": "http://img/1.png"}},
                        {"type": "text", "text": "describe"},
                    ],
                ),
            ]
        )
        res_mm = renderer.render_chat(mm_req)
        self.assertEqual(len(res_mm.multimodal_inputs), 1)
        self.assertEqual(res_mm.input_ids, tok.encode(res_mm.rendered_prompt))
        self.assertEqual(len(renderer._prefix_cache), 0)

    def test_lru_eviction_by_entries_and_total_tokens(self):
        tok = _DeterministicSegmentTokenizer(add_bos=False)
        renderer = _make_renderer(tok)

        with patch.object(qwen35_mod, "_PREFIX_CACHE_MAX_ENTRIES", 2):
            r1 = ChatCompletionRequest(
                messages=[
                    ChatMessage(role=RoleEnum.user, content=_long_text("k1", 4500))
                ]
            )
            r2 = ChatCompletionRequest(
                messages=[
                    ChatMessage(role=RoleEnum.user, content=_long_text("k2", 4500))
                ]
            )
            r3 = ChatCompletionRequest(
                messages=[
                    ChatMessage(role=RoleEnum.user, content=_long_text("k3", 4500))
                ]
            )
            renderer.render_chat(r1)
            k1 = next(iter(renderer._prefix_cache.keys()))
            renderer.render_chat(r2)
            # Touch r1 so r2 becomes LRU, then insert r3 -> r2 must be evicted, r1 kept.
            renderer.render_chat(r1)
            renderer.render_chat(r3)
            self.assertEqual(len(renderer._prefix_cache), 2)
            self.assertIn(k1, renderer._prefix_cache)

        # Total token budget eviction
        renderer._prefix_cache.clear()
        renderer._prefix_cache_total_tokens = 0
        with patch.object(qwen35_mod, "_PREFIX_CACHE_MAX_TOTAL_TOKENS", 6000):
            renderer.render_chat(
                ChatCompletionRequest(
                    messages=[
                        ChatMessage(role=RoleEnum.user, content=_long_text("t1", 4500))
                    ]
                )
            )
            renderer.render_chat(
                ChatCompletionRequest(
                    messages=[
                        ChatMessage(role=RoleEnum.user, content=_long_text("t2", 4500))
                    ]
                )
            )
            self.assertEqual(len(renderer._prefix_cache), 1)
            self.assertLessEqual(renderer._prefix_cache_total_tokens, 6000)

    def test_thread_safety_concurrent_render_chat(self):
        tok = _DeterministicSegmentTokenizer(add_bos=True)
        renderer = _make_renderer(tok)
        sys_msg = ChatMessage(role=RoleEnum.system, content=_long_text("thr", 4500))
        requests = [
            ChatCompletionRequest(
                messages=[
                    sys_msg,
                    ChatMessage(role=RoleEnum.user, content=f"conv {i % 4} turn {i}"),
                ]
            )
            for i in range(24)
        ]

        def worker(req: ChatCompletionRequest) -> tuple[list[int], str]:
            out = renderer.render_chat(req)
            return out.input_ids, out.rendered_prompt

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(worker, requests))

        for got_ids, prompt in results:
            self.assertEqual(got_ids, tok.encode(prompt))

    def test_self_check_disables_cache_on_incompatible_mock_tokenizers(self):
        for bad_tok in (_NoKwargMockTokenizer(), _NonAdditiveMockTokenizer()):
            with self.subTest(tokenizer=type(bad_tok).__name__):
                renderer = _make_renderer(bad_tok)
                req = ChatCompletionRequest(
                    messages=[
                        ChatMessage(role=RoleEnum.user, content=_long_text("bad", 4500))
                    ]
                )
                out = renderer.render_chat(req)
                self.assertEqual(out.input_ids, bad_tok.encode(out.rendered_prompt))
                self.assertFalse(renderer._prefix_cache_tokenizer_ok)
                self.assertEqual(len(renderer._prefix_cache), 0)

        # Swapping tokenizer clears old cache and re-validates.
        tok = _DeterministicSegmentTokenizer(add_bos=True)
        renderer = _make_renderer(tok, cls=Qwen4Renderer)
        req = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content=_long_text("q4", 4500))]
        )
        out = renderer.render_chat(req)
        self.assertEqual(out.input_ids, tok.encode(out.rendered_prompt))
        self.assertEqual(len(renderer._prefix_cache), 1)
        renderer.tokenizer = _NoKwargMockTokenizer()
        out_bad = renderer.render_chat(req)
        self.assertEqual(
            out_bad.input_ids, renderer.tokenizer.encode(out_bad.rendered_prompt)
        )
        self.assertEqual(len(renderer._prefix_cache), 0)

    def test_generate_choice_creates_int32_tensor_and_caches_token_list(self):
        tok = _DeterministicSegmentTokenizer(add_bos=False)
        renderer = _make_renderer(tok)
        captured: list[GenerateInput] = []

        class _FakeVisitor:
            async def enqueue(self, gen_input: GenerateInput):
                captured.append(gen_input)

                async def _one():
                    yield GenerateOutputs(
                        generate_outputs=[
                            GenerateOutput(
                                output_ids=torch.tensor([[1100]], dtype=torch.int32),
                                finished=True,
                                aux_info=AuxInfo(
                                    input_len=len(input_ids), output_len=1
                                ),
                            )
                        ]
                    )

                return _one()

        # Include an ID > 2^24 (16_777_216) to prove no float32 rounding occurred.
        input_ids = [10, 20, 20_000_001, 42]
        req = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hi")]
        )

        async def run():
            gen = renderer.generate_choice(
                1, input_ids, [], GenerateConfig(), _FakeVisitor(), req
            )
            async for _ in gen:
                pass

        asyncio.run(run())
        self.assertEqual(len(captured), 1)
        gi = captured[0]
        self.assertEqual(gi.token_ids.dtype, torch.int32)
        self.assertEqual(gi.token_ids.shape, (1, 4))
        self.assertEqual(gi.token_ids.reshape(-1).tolist(), input_ids)
        self.assertIs(gi.get_token_ids_list(), gi.get_token_ids_list())
        self.assertEqual(gi.get_token_ids_list(), input_ids)

        # In-place mutation invalidates cache via tensor._version.
        gi.token_ids[0, 1] = 999
        self.assertEqual(gi.get_token_ids_list(), [10, 999, 20_000_001, 42])

        # Tensor replacement invalidates cache via identity check.
        gi.token_ids = torch.tensor([[5, 6]], dtype=torch.int32)
        self.assertEqual(gi.get_token_ids_list(), [5, 6])

        # update_prefix invalidates cache as well.
        gi.token_ids = torch.tensor([5, 6], dtype=torch.int32)
        _ = gi.get_token_ids_list()
        gi.update_prefix(torch.tensor([1, 2], dtype=torch.int32))
        self.assertEqual(gi.get_token_ids_list(), [1, 2, 5, 6])

    def test_prefix_cache_max_entries_and_single_render_for_thinking_parser(self):
        self.assertGreaterEqual(qwen35_mod._PREFIX_CACHE_MAX_ENTRIES, 512)
        self.assertEqual(qwen35_mod._PREFIX_CACHE_MAX_ENTRIES, 512)

        from unittest.mock import patch

        from rtp_llm.openai.renderers.qwen3_code_renderer import Qwen3CoderRenderer
        from rtp_llm.openai.renderers.sglang_helpers.reasoning_parser import (
            ReasoningParser,
        )

        class _ThinkSuffixTokenizer(_DeterministicSegmentTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                base = super().apply_chat_template(messages, **kwargs)
                return base + "<think>\n"

        # 1) Qwen35Renderer / Qwen4Renderer: render_chat caches rendered thinking state
        #    so _create_reasoning_parser in thinking mode does not call render_chat again.
        for cls in (Qwen35Renderer, Qwen4Renderer):
            tok = _ThinkSuffixTokenizer(add_bos=True)
            gen_cfg = GenerateEnvConfig()
            gen_cfg.think_mode = "enabled"
            renderer = cls(
                tok,
                RendererParams(
                    model_type="qwen35_dense",
                    max_seq_len=262144,
                    eos_token_id=248046,
                    stop_word_ids_list=[],
                ),
                gen_cfg,
                RenderConfig(),
            )
            req = ChatCompletionRequest(
                messages=[ChatMessage(role=RoleEnum.user, content="hello")]
            )
            with patch.object(
                renderer, "_render_messages", wraps=renderer._render_messages
            ) as mock_render_msgs, patch.object(
                renderer, "render_chat", wraps=renderer.render_chat
            ) as mock_render_chat:
                rendered = renderer.render_chat(req)
                self.assertTrue(
                    rendered.rendered_prompt.endswith(renderer.think_start_tag)
                )
                parser = renderer._create_reasoning_parser(req)
                self.assertIsInstance(parser, ReasoningParser)
                # Direct call on the same request after render_chat hits the cache.
                self.assertEqual(mock_render_chat.call_count, 1)
                self.assertEqual(mock_render_msgs.call_count, 1)

                # Cache miss on a fresh request without prior render_chat still renders once cleanly.
                fresh_req = ChatCompletionRequest(
                    messages=[ChatMessage(role=RoleEnum.user, content="fresh")]
                )
                parser2 = renderer._create_reasoning_parser(fresh_req)
                self.assertIsInstance(parser2, ReasoningParser)
                self.assertEqual(mock_render_chat.call_count, 2)
                self.assertEqual(mock_render_msgs.call_count, 2)

        # 2) Qwen3CoderRenderer base class: render_chat followed by generate_choice status
        #    creation executes render_chat once and detects qwen3-thinking vs qwen3 accurately.
        coder_gen_cfg = GenerateEnvConfig()
        coder_gen_cfg.think_mode = "enabled"
        coder_tok = _ThinkSuffixTokenizer(add_bos=True)
        coder_renderer = Qwen3CoderRenderer(
            coder_tok,
            RendererParams(
                model_type="qwen3_coder",
                max_seq_len=32768,
                eos_token_id=248046,
                stop_word_ids_list=[],
            ),
            coder_gen_cfg,
            RenderConfig(),
        )
        coder_req = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="code")]
        )
        with patch.object(
            coder_renderer, "render_chat", wraps=coder_renderer.render_chat
        ) as mock_coder_render, patch.object(
            coder_renderer, "_build_prompt", wraps=coder_renderer._build_prompt
        ) as mock_coder_build:
            rendered_coder = coder_renderer.render_chat(coder_req)
            self.assertTrue(
                rendered_coder.rendered_prompt.endswith(coder_renderer.think_start_tag)
            )
            status_list = asyncio.run(coder_renderer._create_status_list(1, coder_req))
            self.assertEqual(mock_coder_render.call_count, 1)
            self.assertEqual(mock_coder_build.call_count, 1)
            self.assertIsNotNone(status_list[0].reasoning_parser)

            # Non-thinking suffix selects plain qwen3 parser on single render as well.
            class _PlainSuffixTokenizer(_DeterministicSegmentTokenizer):
                chat_template = (
                    "{% for message in messages %}"
                    "<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n"
                    "{% endfor %}<|im_start|>assistant\n"
                )

            non_think_tok = _PlainSuffixTokenizer(add_bos=True)
            coder_renderer_plain = Qwen3CoderRenderer(
                non_think_tok,
                RendererParams(
                    model_type="qwen3_coder",
                    max_seq_len=32768,
                    eos_token_id=248046,
                    stop_word_ids_list=[],
                ),
                coder_gen_cfg,
                RenderConfig(),
            )
            plain_req = ChatCompletionRequest(
                messages=[ChatMessage(role=RoleEnum.user, content="plain")]
            )
            with patch.object(
                coder_renderer_plain,
                "render_chat",
                wraps=coder_renderer_plain.render_chat,
            ) as mock_plain_render:
                rendered_plain = coder_renderer_plain.render_chat(plain_req)
                self.assertFalse(
                    rendered_plain.rendered_prompt.endswith(
                        coder_renderer_plain.think_start_tag
                    )
                )
                parser_plain = coder_renderer_plain._create_reasoning_parser(plain_req)
                self.assertIsNotNone(parser_plain)
                self.assertEqual(mock_plain_render.call_count, 1)


if __name__ == "__main__":
    unittest.main()
