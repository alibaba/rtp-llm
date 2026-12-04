"""PPU overrides for DSV4 FP8 linear construction."""

import torch

from rtp_llm.models_py.modules.dsv4.utils import _v4_fp8_linear as _base_v4_fp8_linear


def _v4_fp8_linear(w: torch.Tensor, s: torch.Tensor, *, platform_provider=None):
    """Build a PPU FP8 linear via ``platform_provider``."""
    assert s is not None, "expected non-null FP8 scale"
    return platform_provider.build_fp8_linear(_base_v4_fp8_linear, w, s)
