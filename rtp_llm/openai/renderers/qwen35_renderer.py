from collections import OrderedDict
import hashlib
import json
import threading
from typing import Any, List, Optional, Tuple

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import ThinkingMode
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.openai.api_datatype import ChatCompletionRequest
from rtp_llm.openai.renderer_factory_register import register_renderer
from rtp_llm.openai.renderers.basic_renderer import PromptWithMMInput
from rtp_llm.openai.renderers.custom_renderer import RenderedInputs, RendererParams
from rtp_llm.openai.renderers.qwen3_code_renderer import Qwen3CoderRenderer
from rtp_llm.openai.renderers.qwen_vl_renderer import Qwen2VLRenderer

_PREFIX_CACHE_MIN_PROMPT_CHARS = 4096
_PREFIX_CACHE_MAX_ENTRIES = 512
_PREFIX_CACHE_MAX_TOTAL_TOKENS = 16_000_000
_PREFIX_BOUNDARY_DELIM = b"<|im_end|>\n<|im_start|>"
_PREFIX_BOUNDARY_STEP = len(b"<|im_end|>\n")
_PREFIX_CACHE_INIT_LOCK = threading.Lock()


def _encode_int_list(tokenizer: Any, text: str, **kwargs: Any) -> Optional[List[int]]:
    ids = tokenizer.encode(text, **kwargs)
    if not isinstance(ids, (list, tuple)):
        return None
    out = list(ids)
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in out):
        return None
    return out


def _is_prefix_cache_compatible(tokenizer: Any) -> bool:
    """Verify segment concatenation across <|im_end|>\\n<|im_start|> boundaries."""
    try:
        p_user = "<|im_start|>user\nhi<|im_end|>\n"
        p_sys = "<|im_start|>system\nsys<|im_end|>\n"
        s_asst = "<|im_start|>assistant\n"
        s_think = "<|im_start|>assistant\n<think>\n"
        s_tool = "<|im_start|>tool\n"

        u_ids = _encode_int_list(tokenizer, p_user)
        if u_ids is None:
            return False
        for suffix in (s_asst, s_think, s_tool):
            suf_ids = _encode_int_list(tokenizer, suffix, add_special_tokens=False)
            full_ids = _encode_int_list(tokenizer, p_user + suffix)
            if suf_ids is None or full_ids is None or u_ids + suf_ids != full_ids:
                return False

        sys_ids = _encode_int_list(tokenizer, p_sys)
        mid_user_ids = _encode_int_list(tokenizer, p_user, add_special_tokens=False)
        think_ids = _encode_int_list(tokenizer, s_think, add_special_tokens=False)
        full_multi = _encode_int_list(tokenizer, p_sys + p_user + s_think)
        if (
            sys_ids is None
            or mid_user_ids is None
            or think_ids is None
            or full_multi is None
        ):
            return False
        return sys_ids + mid_user_ids + think_ids == full_multi
    except Exception:
        return False


class Qwen35Renderer(Qwen3CoderRenderer, Qwen2VLRenderer):
    # QwenRenderer adds these for its legacy tokenizer.  In Qwen3.5 they decode
    # as ordinary text, so they must not become generation stop sequences.
    _LEGACY_EXTRA_STOP_WORD_IDS = ((37763, 367, 25), (151643,))

    # Rendering and tokenization use only request-local state; offload to worker threads
    # so large chat prompts do not stall the FastAPI/uvicorn asyncio loop.
    render_chat_in_thread = True

    def __init__(
        self,
        tokenizer: BaseTokenizer,
        renderer_params: RendererParams,
        generate_env_config,
        render_config=None,
        ckpt_path=None,
        misc_config=None,
        vit_config=None,
    ) -> None:
        super().__init__(
            tokenizer,
            renderer_params,
            generate_env_config,
            render_config,
            ckpt_path,
            misc_config,
            vit_config,
        )
        self.extra_stop_word_ids_list = [
            stop_word_ids
            for stop_word_ids in self.extra_stop_word_ids_list
            if tuple(stop_word_ids) not in self._LEGACY_EXTRA_STOP_WORD_IDS
        ]
        self._init_prefix_cache()

    def _init_prefix_cache(self) -> None:
        self._prefix_cache_lock = threading.Lock()
        self._prefix_cache: OrderedDict[Tuple[bytes, int], List[int]] = OrderedDict()
        self._prefix_cache_total_tokens = 0
        self._prefix_cache_tokenizer_ref: Any = None
        self._prefix_cache_tokenizer_ok: Optional[bool] = None

    def _ensure_prefix_cache(self) -> None:
        if hasattr(self, "_prefix_cache_lock"):
            return
        with _PREFIX_CACHE_INIT_LOCK:
            if not hasattr(self, "_prefix_cache_lock"):
                self._init_prefix_cache()

    def _get_prefix_cache_compatibility(self, tokenizer: Any) -> bool:
        with self._prefix_cache_lock:
            if self._prefix_cache_tokenizer_ref is tokenizer:
                return bool(self._prefix_cache_tokenizer_ok)
        compatible = _is_prefix_cache_compatible(tokenizer)
        with self._prefix_cache_lock:
            if self._prefix_cache_tokenizer_ref is not tokenizer:
                self._prefix_cache.clear()
                self._prefix_cache_total_tokens = 0
                self._prefix_cache_tokenizer_ref = tokenizer
                self._prefix_cache_tokenizer_ok = compatible
            return bool(self._prefix_cache_tokenizer_ok)

    @staticmethod
    def _scan_prefix_boundaries(
        prompt_bytes: bytes,
    ) -> List[Tuple[int, bytes]]:
        mv = memoryview(prompt_bytes)
        boundaries: List[Tuple[int, bytes]] = []
        hasher = hashlib.blake2b(digest_size=16)
        search_pos = 0
        prev_cut = 0
        while True:
            idx = prompt_bytes.find(_PREFIX_BOUNDARY_DELIM, search_pos)
            if idx < 0:
                break
            cut = idx + _PREFIX_BOUNDARY_STEP
            hasher.update(mv[prev_cut:cut])
            boundaries.append((cut, hasher.digest()))
            prev_cut = cut
            search_pos = idx + len(_PREFIX_BOUNDARY_DELIM)
        return boundaries

    def _lookup_longest_prefix(
        self, tok: Any, boundaries: List[Tuple[int, bytes]]
    ) -> Tuple[int, Optional[List[int]]]:
        with self._prefix_cache_lock:
            if self._prefix_cache_tokenizer_ref is not tok:
                return 0, None
            for cut, digest in reversed(boundaries):
                key = (digest, cut)
                hit = self._prefix_cache.get(key)
                if hit is not None:
                    self._prefix_cache.move_to_end(key)
                    return cut, hit
        return 0, None

    def _store_prefix_cache_entry(
        self, tok: Any, last_digest: bytes, last_cut: int, prefix_ids: List[int]
    ) -> None:
        if len(prefix_ids) > _PREFIX_CACHE_MAX_TOTAL_TOKENS:
            return
        last_key = (last_digest, last_cut)
        with self._prefix_cache_lock:
            if self._prefix_cache_tokenizer_ref is not tok:
                return
            if last_key in self._prefix_cache:
                old = self._prefix_cache.pop(last_key)
                self._prefix_cache_total_tokens -= len(old)
            self._prefix_cache[last_key] = prefix_ids
            self._prefix_cache_total_tokens += len(prefix_ids)
            while len(self._prefix_cache) > _PREFIX_CACHE_MAX_ENTRIES or (
                self._prefix_cache_total_tokens > _PREFIX_CACHE_MAX_TOTAL_TOKENS
                and len(self._prefix_cache) > 1
            ):
                _, evicted = self._prefix_cache.popitem(last=False)
                self._prefix_cache_total_tokens -= len(evicted)

    def _encode_prompt_with_prefix_cache(self, prompt: str) -> List[int]:
        if len(prompt) < _PREFIX_CACHE_MIN_PROMPT_CHARS:
            return self.tokenizer.encode(prompt)
        self._ensure_prefix_cache()
        tok = self.tokenizer
        if not self._get_prefix_cache_compatibility(tok):
            return tok.encode(prompt)

        prompt_bytes = prompt.encode("utf-8")
        boundaries = self._scan_prefix_boundaries(prompt_bytes)
        if not boundaries:
            return tok.encode(prompt)

        best_cut, cached_prefix_ids = self._lookup_longest_prefix(tok, boundaries)
        last_cut, last_digest = boundaries[-1]
        if best_cut == 0:
            prefix_ids = list(tok.encode(prompt_bytes[:last_cut].decode("utf-8")))
        elif last_cut > best_cut:
            assert cached_prefix_ids is not None
            mid_ids = list(
                tok.encode(
                    prompt_bytes[best_cut:last_cut].decode("utf-8"),
                    add_special_tokens=False,
                )
            )
            prefix_ids = cached_prefix_ids + mid_ids
        else:
            assert cached_prefix_ids is not None
            prefix_ids = cached_prefix_ids

        suffix_ids = list(
            tok.encode(
                prompt_bytes[last_cut:].decode("utf-8"),
                add_special_tokens=False,
            )
        )
        if last_cut > best_cut:
            self._store_prefix_cache_entry(tok, last_digest, last_cut, prefix_ids)
        return prefix_ids + suffix_ids

    def _format_tool_call_arguments(self, arguments: Any) -> Any:
        if isinstance(arguments, dict):
            return arguments
        if not isinstance(arguments, str):
            return {}
        try:
            parsed_arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return {}
        return parsed_arguments if isinstance(parsed_arguments, dict) else {}

    def _render_messages(
        self, request: ChatCompletionRequest, add_vision_id: bool
    ) -> PromptWithMMInput:
        mode = request.get_explicit_thinking_mode()
        enable_thinking = None if mode is None else mode != ThinkingMode.DISABLED
        return Qwen2VLRenderer._render_messages(
            self, request, add_vision_id, enable_thinking
        )

    def render_chat(self, request: ChatCompletionRequest) -> RenderedInputs:
        prompt_and_mm_input = self._render_messages(
            request,
            request.extra_configs.add_vision_id if request.extra_configs else True,
        )
        if not prompt_and_mm_input.urls:
            input_ids = self._encode_prompt_with_prefix_cache(
                prompt_and_mm_input.prompt
            )
        else:
            input_ids = self.tokenizer.encode(prompt_and_mm_input.prompt)
        self._record_rendered_prompt_thinking(request, prompt_and_mm_input.prompt)
        return RenderedInputs(
            input_ids=input_ids,
            input_urls=prompt_and_mm_input.urls,
            rendered_prompt=prompt_and_mm_input.prompt,
            input_urls_type=prompt_and_mm_input.mm_types,
            preprocess_configs=prompt_and_mm_input.preprocess_configs,
        )


class Qwen4Renderer(Qwen35Renderer):
    def _render_messages(
        self, request: ChatCompletionRequest, add_vision_id: bool
    ) -> PromptWithMMInput:
        return Qwen2VLRenderer._render_messages(
            self,
            request,
            add_vision_id,
            self.resolve_thinking_mode(request) != ThinkingMode.DISABLED,
        )

    def render_chat(self, request: ChatCompletionRequest) -> RenderedInputs:
        for message in request.messages:
            if isinstance(message.content, list) and any(
                part.type not in ("text", "image_url", "video_url")
                for part in message.content
            ):
                raise FtRuntimeException(
                    ExceptionType.UNSUPPORTED_OPERATION,
                    "Qwen3.8-Flash-Next supports text, image_url and video_url inputs",
                )
        return super().render_chat(request)


register_renderer("qwen35_moe", Qwen35Renderer)
register_renderer("qwen35_dense", Qwen35Renderer)
register_renderer("qwen35_dense_mtp", Qwen35Renderer)
register_renderer("qwen35_moe_mtp", Qwen35Renderer)
register_renderer("qwen4_exp", Qwen4Renderer)
register_renderer("qwen4_exp_mtp", Qwen4Renderer)
