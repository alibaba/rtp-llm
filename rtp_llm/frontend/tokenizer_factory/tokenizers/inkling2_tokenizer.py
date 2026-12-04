"""Tokenizer wrapper and registration for Inkling-2 checkpoints."""

from __future__ import annotations

import functools
import os
import re
from typing import Any, Dict

from rtp_llm.frontend.tokenizer_factory.tokenizer_factory_register import (
    _tokenizer_factory,
    register_tokenizer,
)
from rtp_llm.frontend.tokenizer_factory.tokenizers.base_tokenizer import BaseTokenizer

# Inkling-2 chat_template.jinja uses HuggingFace's training-only `{% generation %}`
# block tag; Jinja's inference sandbox does not load AssistantTrackerExtension.
_GENERATION_TAG_RE = re.compile(r"\{%-?\s*(?:end)?generation\s*-?%\}")


@functools.singledispatch
def _sanitize_chat_template(template: Any) -> Any:
    return template


@_sanitize_chat_template.register(str)
def _(template: str) -> str:
    return _GENERATION_TAG_RE.sub("", template)


@_sanitize_chat_template.register(dict)
def _(template: Dict[str, Any]) -> Dict[str, Any]:
    return {k: _sanitize_chat_template(v) for k, v in template.items()}


def _make_hf_fast_tokenizer_cls(base_cls: Any) -> Any:
    class _Inkling2HFTokenizer(base_cls):
        """Guard for transformers>=5.2 ``fix_mistral_regex`` kwarg collision."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            fix_flag = kwargs.pop("fix_mistral_regex", None)
            super().__init__(*args, **kwargs)
            if fix_flag is not None:
                self.init_kwargs["fix_mistral_regex"] = fix_flag
                self.fix_mistral_regex = fix_flag

    _Inkling2HFTokenizer.__name__ = base_cls.__name__
    _Inkling2HFTokenizer.__qualname__ = base_cls.__qualname__
    return _Inkling2HFTokenizer


class Inkling2Tokenizer(BaseTokenizer):
    """Inkling-2 tokenizer preserving ``tokenizer.json``, special tokens, and Jinja template."""

    def init_tokenizer(self, tokenizer_path: str, config_json: Dict[str, Any]) -> None:
        tokenizer_config = self._load_tokenizer_config(tokenizer_path)
        if "fix_mistral_regex" not in tokenizer_config:
            try:
                super().init_tokenizer(tokenizer_path, config_json)
            except TypeError as exc:
                if "fix_mistral_regex" not in str(exc):
                    raise
                self._init_with_mistral_regex_guard(tokenizer_path, tokenizer_config)
        else:
            self._init_with_mistral_regex_guard(tokenizer_path, tokenizer_config)

        raw_tpl = self.tokenizer.chat_template
        if raw_tpl:
            sanitized = _sanitize_chat_template(raw_tpl)
            if sanitized != raw_tpl:
                self.tokenizer.chat_template = sanitized

    def _init_with_mistral_regex_guard(
        self, tokenizer_path: str, tokenizer_config: Dict[str, Any]
    ) -> None:
        from transformers import PreTrainedTokenizerFast

        tokenizer_json_path = os.path.join(tokenizer_path, "tokenizer.json")
        tokenizer_obj = None
        if os.path.exists(tokenizer_json_path):
            from tokenizers import Tokenizer as TokenizerFast

            tokenizer_obj = TokenizerFast.from_file(tokenizer_json_path)

        extra_kwargs = self._transformers_v5_kwargs(tokenizer_config, tokenizer_obj)
        extra_kwargs.update(self._additional_kwargs(tokenizer_config))

        hf_cls = _make_hf_fast_tokenizer_cls(PreTrainedTokenizerFast)
        self.tokenizer = hf_cls.from_pretrained(
            tokenizer_path,
            trust_remote_code=True,
            local_files_only=os.path.isdir(tokenizer_path),
            verbose=False,
            use_fast=True,
            **extra_kwargs,
        )
        self._fix_post_processor(tokenizer_obj, extra_kwargs)


for _model_name in (
    "inkling2",
    "inkling2_loop",
    "inkling2_mtp",
    "inkling2_loop_mtp",
):
    if _model_name not in _tokenizer_factory:
        register_tokenizer(_model_name, Inkling2Tokenizer)


__all__ = ["Inkling2Tokenizer"]
