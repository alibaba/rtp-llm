import json
import os
from typing import Any

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import ThinkingMode
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.openai.api_datatype import ChatCompletionRequest
from rtp_llm.openai.renderer_factory_register import register_renderer
from rtp_llm.openai.renderers.basic_renderer import PromptWithMMInput
from rtp_llm.openai.renderers.custom_renderer import RenderedInputs, RendererParams
from rtp_llm.openai.renderers.qwen3_code_renderer import Qwen3CoderRenderer
from rtp_llm.openai.renderers.qwen_vl_renderer import Qwen2VLRenderer


# Matches the Qwen split rules used by the checkpoint. Other pre-tokenizers
# can merge across the boundaries below and must use whole-prompt encoding.
_QWEN_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _can_split_prompt(backend) -> bool:
    from tokenizers.models import BPE

    if not isinstance(backend.model, BPE) or backend.model.dropout:
        return False
    if not all((backend.normalizer, backend.pre_tokenizer, backend.post_processor)):
        return False
    split = json.loads(backend.pre_tokenizer.__getstate__())
    return (
        split == {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": _QWEN_SPLIT},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        }
        and json.loads(backend.normalizer.__getstate__()) == {"type": "NFC"}
        and json.loads(backend.post_processor.__getstate__()).get("type") == "ByteLevel"
        and all(
            not (tok.lstrip or tok.rstrip or tok.single_word or any(c.isspace() for c in tok.content))
            for tok in backend.get_added_tokens_decoder().values()
        )
    )


def _split_prompt(text: str) -> list[str]:
    # An isolated space between words starts the next Qwen pre-token. A line
    # break before a letter finishes the previous one. NFC cannot compose
    # across either boundary. Keep the space with the word on its right.
    pieces = []
    start = 0
    for i in range(1, 4):
        mid = len(text) * i // 4
        for j in range(mid, min(mid + 192, len(text) - 1)):
            if (text[j] == " " and text[j - 1].isalpha() and text[j + 1].isalpha()) or (
                text[j - 1] == "\n" and text[j].isalpha()
            ):
                pieces.append(text[start:j])
                start = j
                break
    pieces.append(text[start:])
    return pieces


class Qwen35Renderer(Qwen3CoderRenderer, Qwen2VLRenderer):
    # QwenRenderer adds these for its legacy tokenizer.  In Qwen3.5 they decode
    # as ordinary text, so they must not become generation stop sequences.
    _LEGACY_EXTRA_STOP_WORD_IDS = ((37763, 367, 25), (151643,))

    def __init__(
        self,
        tokenizer: BaseTokenizer,
        renderer_params: RendererParams,
        generate_env_config,
        render_config=None,
        ckpt_path=None,
        misc_config=None,
        vit_config=None,
    ):
        super().__init__(
            tokenizer,
            renderer_params,
            generate_env_config,
            render_config,
            ckpt_path,
            misc_config,
            vit_config,
        )
        self.legacy_tokenizers_v1 = getattr(render_config, "qwen_prompt_tokenizers_v1", None)
        self._prompt_backend = None
        self._split_long_pd_prompts = False
        if (
            renderer_params.model_type == "atom_qwen4_exp"
            and os.getenv("ROLE_TYPE", "PDFUSION").upper() in ("PREFILL", "DECODE", "PDFUSION")
        ):
            import torch
            from transformers import PreTrainedTokenizerFast

            hf = getattr(tokenizer, "tokenizer", None)
            if (
                torch.version.hip
                and type(hf) is PreTrainedTokenizerFast
                and getattr(tokenizer.encode, "__func__", None) is BaseTokenizer.encode
                and hasattr(hf.backend_tokenizer, "encode_batch_fast")
            ):
                self._prompt_backend = hf.backend_tokenizer
                self._split_long_pd_prompts = os.getenv("ROLE_TYPE", "").upper() == "DECODE"
                self.render_chat_in_thread = True
        self.extra_stop_word_ids_list = [
            stop_word_ids
            for stop_word_ids in self.extra_stop_word_ids_list
            if tuple(stop_word_ids) not in self._LEGACY_EXTRA_STOP_WORD_IDS
        ]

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
        backend = self._prompt_backend
        # The renderer consumes IDs only. Keep HF's default state handling
        # when another caller configured padding, truncation or special tokens.
        if (
            backend is not None
            and not self.tokenizer.uses_compiled_encoder
            and backend.padding is None
            and backend.truncation is None
            and backend.encode_special_tokens
            == self.tokenizer.tokenizer.split_special_tokens
        ):
            prompt = prompt_and_mm_input.prompt
            if (
                self._split_long_pd_prompts
                and len(prompt) >= 8192
                and _can_split_prompt(backend)
            ):
                encodings = backend.encode_batch_fast(_split_prompt(prompt))
                input_ids = [token for encoding in encodings for token in encoding.ids]
            else:
                input_ids = backend.encode_batch_fast([prompt])[0].ids
        else:
            input_ids = self.tokenizer.encode(prompt_and_mm_input.prompt)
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
