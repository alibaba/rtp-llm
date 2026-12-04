"""Compatibility imports for the shared multimodal preprocessing result."""

from rtp_llm.multimodal.mm_preprocess_result import (
    ImageSourceIdentity,
    MMPreprocessResult,
    is_single_image_input,
)

__all__ = ["ImageSourceIdentity", "MMPreprocessResult", "is_single_image_input"]
