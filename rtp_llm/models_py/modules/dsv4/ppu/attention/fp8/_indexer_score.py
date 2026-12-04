"""PPU overrides; unchanged behavior is inherited from the shared DSV4 implementation."""

from __future__ import annotations

from typing import Any, Optional

import torch

from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_score as _base
from rtp_llm.models_py.modules.dsv4.fp8._indexer_quant_triton import INDEXER_HEAD_DIM


def fp8_paged_indexer_score(
    q_fp8: torch.Tensor,
    w_fold: torch.Tensor,
    kv_pool_uint8: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    block_size: int,
    max_ctx_len: int,
    *,
    query_chunk_size: Optional[int] = None,
) -> torch.Tensor:
    """Chunk along ``next_n`` when requested, delegating each slice to DSV4 FP8."""
    if query_chunk_size is not None:
        if query_chunk_size <= 0:
            raise ValueError("query_chunk_size must be positive")
        batch, next_n, heads, _ = q_fp8.shape
        if next_n > query_chunk_size:
            assert (
                w_fold.dtype == torch.float32
                and w_fold.dim() == 2
                and context_lens.dtype == torch.int32
                and context_lens.dim() == 2
            )
            weights = w_fold.view(batch, next_n, heads)
            parts = [
                _base.fp8_paged_indexer_score(
                    q_fp8[:, start:end].contiguous(),
                    weights[:, start:end].contiguous().view(-1, heads),
                    kv_pool_uint8,
                    block_table,
                    context_lens[:, start:end].contiguous(),
                    block_size,
                    max_ctx_len,
                ).view(batch, end - start, max_ctx_len)
                for start in range(0, next_n, query_chunk_size)
                for end in (min(start + query_chunk_size, next_n),)
            ]
            return torch.cat(parts, dim=1).view(batch * next_n, max_ctx_len)
    return _base.fp8_paged_indexer_score(
        q_fp8,
        w_fold,
        kv_pool_uint8,
        block_table,
        context_lens,
        block_size,
        max_ctx_len,
    )


def fp8_mqa_indexer_score(
    q_fp8: torch.Tensor,
    w_fold: torch.Tensor,
    k_quant: torch.Tensor,
    k_scale: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    *,
    clean_logits: bool = False,
    max_seqlen_k: int = 0,
    platform_provider: Any = None,
) -> torch.Tensor:
    """Route DeepGEMM FP8 MQA logits through ``platform_provider`` when active."""
    if platform_provider is None or not _base.supports_mqa_logits(q_fp8.device):
        return _base.fp8_mqa_indexer_score(
            q_fp8,
            w_fold,
            k_quant,
            k_scale,
            cu_seqlen_ks,
            cu_seqlen_ke,
            clean_logits=clean_logits,
            max_seqlen_k=max_seqlen_k,
        )
    M = q_fp8.shape[0]
    assert q_fp8.dtype == torch.float8_e4m3fn == k_quant.dtype
    assert q_fp8.dim() == 3 and k_quant.dim() == 2
    assert q_fp8.shape[-1] == INDEXER_HEAD_DIM == k_quant.shape[-1]
    assert w_fold.dtype == torch.float32 == k_scale.dtype
    assert w_fold.dim() == 2 and k_scale.dim() == 1
    assert w_fold.shape[0] == M and k_scale.shape[0] == k_quant.shape[0]
    assert cu_seqlen_ks.dtype == torch.int32 == cu_seqlen_ke.dtype
    assert cu_seqlen_ks.dim() == 1 == cu_seqlen_ke.dim()
    assert cu_seqlen_ks.shape[0] == M == cu_seqlen_ke.shape[0]
    import deep_gemm

    return platform_provider.run_fp8_mqa_logits(
        deep_gemm.fp8_mqa_logits,
        q_fp8.contiguous(),
        (k_quant.contiguous(), k_scale.contiguous()),
        w_fold.contiguous(),
        cu_seqlen_ks.contiguous(),
        cu_seqlen_ke.contiguous(),
        clean_logits,
        max_seqlen_k,
    )
