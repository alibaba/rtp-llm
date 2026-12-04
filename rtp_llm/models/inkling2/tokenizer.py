"""Backwards-compatible re-export shim for :class:`Inkling2Tokenizer`."""

from rtp_llm.frontend.tokenizer_factory.tokenizers.inkling2_tokenizer import (
    Inkling2Tokenizer,
    _make_hf_fast_tokenizer_cls,
    _sanitize_chat_template,
)

__all__ = [
    "Inkling2Tokenizer",
    "_make_hf_fast_tokenizer_cls",
    "_sanitize_chat_template",
]
