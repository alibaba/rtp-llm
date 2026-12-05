"""DSv4 decode FlashMLA attention kernel dispatch."""

from __future__ import annotations

from typing import Any, Optional

import torch

from rtp_llm.models_py.modules.dsv4.fp8.decode.fp8_sparse_attn_decode_op import (
    SparseAttnV4DecodeFp8Op,
)


def attn_fp8_swa_paged(
    *,
    q: torch.Tensor,
    swa_pool_3d: torch.Tensor,
    attn_sink: torch.Tensor,
    swa_topk_3d: torch.Tensor,
    swa_block_table: torch.Tensor,
    sched_meta: Any,
    fp8_op: SparseAttnV4DecodeFp8Op,
    topk_length: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return fp8_op.forward(
        q,
        swa_pool_3d,
        attn_sink,
        swa_topk_3d,
        sched_meta,
        block_table=swa_block_table,
        topk_length=topk_length,
    )


def attn_fp8_dual_paged(
    *,
    q: torch.Tensor,
    swa_pool_3d: torch.Tensor,
    cmp_pool_3d: torch.Tensor,
    attn_sink: torch.Tensor,
    swa_topk_3d: torch.Tensor,
    cmp_topk_3d: torch.Tensor,
    swa_block_table: torch.Tensor,
    sched_meta: Any,
    fp8_op: SparseAttnV4DecodeFp8Op,
    topk_length: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return fp8_op.forward(
        q,
        swa_pool_3d,
        attn_sink,
        swa_topk_3d,
        sched_meta,
        block_table=swa_block_table,
        topk_length=topk_length,
        extra_k_cache=cmp_pool_3d,
        extra_topk_idxs=cmp_topk_3d,
        extra_topk_length=extra_topk_length,
    )
