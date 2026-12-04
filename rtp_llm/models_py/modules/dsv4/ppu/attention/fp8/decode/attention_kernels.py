"""PPU overrides; unchanged behavior is inherited from the shared DSV4 implementation."""

from __future__ import annotations

from typing import Any, Optional

import torch

from rtp_llm.models_py.modules.dsv4.fp8.decode import attention_kernels as _base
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
    platform_provider: Any = None,
    topk_length: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Validate PPU SWA pool constraints when bound, then run SWA FlashMLA."""
    if platform_provider is not None:
        platform_provider.validate_swa_pool(
            q=q,
            swa_pool_3d=swa_pool_3d,
            swa_topk_3d=swa_topk_3d,
            attn_sink=attn_sink,
            topk_length=topk_length,
        )
    return _base.attn_fp8_swa_paged(
        q=q,
        swa_pool_3d=swa_pool_3d,
        attn_sink=attn_sink,
        swa_topk_3d=swa_topk_3d,
        swa_block_table=swa_block_table,
        sched_meta=sched_meta,
        fp8_op=fp8_op,
        topk_length=topk_length,
    )


def attn_fp8_dual_paged(
    *,
    q: torch.Tensor,
    swa_pool_3d: torch.Tensor,
    cmp_pool_3d: torch.Tensor,
    compress_ratio: Optional[int] = None,
    cmp_tokens_per_block: Optional[int] = None,
    attn_sink: torch.Tensor,
    swa_topk_3d: torch.Tensor,
    cmp_topk_3d: torch.Tensor,
    swa_block_table: torch.Tensor,
    sched_meta: Any,
    fp8_op: SparseAttnV4DecodeFp8Op,
    platform_provider: Any = None,
    topk_length: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Validate PPU dual-pool constraints when bound, then run dual FlashMLA."""
    if platform_provider is not None:
        platform_provider.validate_dual_pool(
            q=q,
            swa_pool_3d=swa_pool_3d,
            swa_topk_3d=swa_topk_3d,
            cmp_pool_3d=cmp_pool_3d,
            cmp_topk_3d=cmp_topk_3d,
            attn_sink=attn_sink,
            topk_length=topk_length,
            extra_topk_length=extra_topk_length,
            compress_ratio=compress_ratio,
            cmp_tokens_per_block=cmp_tokens_per_block,
        )
    return _base.attn_fp8_dual_paged(
        q=q,
        swa_pool_3d=swa_pool_3d,
        cmp_pool_3d=cmp_pool_3d,
        attn_sink=attn_sink,
        swa_topk_3d=swa_topk_3d,
        cmp_topk_3d=cmp_topk_3d,
        swa_block_table=swa_block_table,
        sched_meta=sched_meta,
        fp8_op=fp8_op,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
    )
