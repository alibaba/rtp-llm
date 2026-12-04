"""Unified Inkling-2 model description package for RTP-LLM."""

from rtp_llm.models_py.model_desc.inkling2.model import (
    Inkling2DecoderLayer,
    Inkling2GraphOwner,
    Inkling2Model,
)
from rtp_llm.models_py.model_desc.inkling2.mtp_model import (
    Inkling2MtpLayer,
    Inkling2MtpModel,
)

__all__ = [
    "Inkling2DecoderLayer",
    "Inkling2GraphOwner",
    "Inkling2Model",
    "Inkling2MtpLayer",
    "Inkling2MtpModel",
]
