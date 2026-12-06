"""Shared DSV4 utility functions."""

import torch

from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
from rtp_llm.models_py.modules.factory.linear import LinearFactory

_V4_FP8_BLOCK_CFG = Fp8BlockWiseQuantConfig()


def _repack_v4_fp8_scale_to_int32(scale: torch.Tensor) -> torch.Tensor:
    """Repack V4 UE8M0 scale ``[N/128, K/128]`` into DeepGEMM int32 (lazy deep_gemm)."""
    from deep_gemm.utils.layout import get_mn_major_tma_aligned_packed_ue8m0_tensor

    assert scale.dtype == torch.float8_e8m0fnu, f"unexpected scale dtype {scale.dtype}"
    assert scale.dim() == 2, f"unexpected scale dim {scale.dim()}"
    idx = torch.arange(scale.shape[0] * 128, device=scale.device) // 128
    return get_mn_major_tma_aligned_packed_ue8m0_tensor(
        scale.float().index_select(-2, idx)
    )


def _v4_fp8_linear(w: torch.Tensor, s: torch.Tensor):
    assert s is not None, "expected non-null FP8 scale"
    if s.dtype == torch.float8_e8m0fnu:
        s = _repack_v4_fp8_scale_to_int32(s)
    return LinearFactory.create_linear_from_weights(
        {"_w": w, "_s": s}, "_w", "_s", quant_config=_V4_FP8_BLOCK_CFG
    )
