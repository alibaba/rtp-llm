"""Shared CUDA-graph warmup-forward and stream-capture probes."""

from __future__ import annotations

import os
from typing import Optional

_WARMUP_ENV = "RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD"


def cuda_graph_warmup_forward_enabled() -> bool:
    try:
        from rtp_llm.ops.compute_ops import cuda_graph_warmup_forward_enabled as enabled
    except ImportError:
        return os.environ.get(_WARMUP_ENV, "0") == "1"
    return enabled()


def stream_is_capturing(device: Optional[object] = None) -> bool:
    """Return whether the active stream on ``device`` is CUDA-graph capturing."""
    import torch

    if not torch.cuda.is_available():
        return False
    if not isinstance(device, torch.device):
        return bool(torch.cuda.is_current_stream_capturing())
    if device.type != "cuda":
        return False
    if device.index is None:
        return bool(torch.cuda.is_current_stream_capturing())
    with torch.cuda.device(device):
        return bool(torch.cuda.is_current_stream_capturing())
