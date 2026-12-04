"""DSv4 decode SWA FP8 pool write."""

from __future__ import annotations

from typing import Optional

import torch

from rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton import (
    quantize_and_insert_k_cache,
)


def decode_write_swa_fp8(
    kv: torch.Tensor,
    slot_mapping: Optional[torch.Tensor],
    swa_pool_3d: Optional[torch.Tensor],
    bsz: int,
    q_len: int,
    head_dim: int,
) -> None:
    if slot_mapping is None or slot_mapping.numel() == 0 or swa_pool_3d is None:
        return
    kf = kv.reshape(bsz * q_len, head_dim)
    if kf.dtype != torch.bfloat16:
        kf = kf.to(torch.bfloat16)
    assert (
        kf.stride(0) == head_dim and kf.stride(1) == 1
    ), f"bad KV stride {kf.stride()}"
    quantize_and_insert_k_cache(kf, swa_pool_3d, slot_mapping[: bsz * q_len])
