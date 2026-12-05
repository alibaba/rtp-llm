"""DSV4 FP8 sparse attention decode op (single- or dual-pool FlashMLA)."""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch

_FLASH_MLA_AVAILABLE = False
try:
    if torch.version.cuda and tuple(map(int, torch.version.cuda.split(".")[:2])) >= (
        12,
        9,
    ):
        from rtp_llm.models_py.utils.flash_mla_legacy import (  # type: ignore[import-not-found]
            get_mla_metadata,
        )

        _FLASH_MLA_AVAILABLE = True
except (ImportError, ValueError) as e:
    get_mla_metadata = None  # type: ignore[assignment]
    logging.warning("[dsv4-fp8] flash_mla wheel unavailable (%s)", e)


class SparseAttnV4DecodeFp8Op:
    """FP8 sparse attention decode op wrapping ``flash_mla_with_kvcache``."""

    def __init__(self, n_heads: int, head_dim: int, softmax_scale: float) -> None:
        self.n_heads, self.head_dim, self.softmax_scale = (
            n_heads,
            head_dim,
            softmax_scale,
        )

    def forward(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        sched_meta: Any,
        cache_seqlens: Optional[torch.Tensor] = None,
        block_table: Optional[torch.Tensor] = None,
        topk_length: Optional[torch.Tensor] = None,
        extra_k_cache: Optional[torch.Tensor] = None,
        extra_topk_idxs: Optional[torch.Tensor] = None,
        extra_topk_length: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del cache_seqlens, block_table
        assert (
            _FLASH_MLA_AVAILABLE and topk_idxs is not None
        ), "FlashMLA wheel and topk_idxs required"
        B, ql = q.shape[:2]
        t3d = (
            topk_idxs.squeeze(2).contiguous()
            if topk_idxs.dim() == 4
            else topk_idxs.contiguous()
        )
        e3d = (
            None
            if extra_topk_idxs is None
            else (
                extra_topk_idxs.squeeze(2).contiguous()
                if extra_topk_idxs.dim() == 4
                else extra_topk_idxs.contiguous()
            )
        )
        from rtp_llm.models_py.utils.flash_mla_legacy import (  # type: ignore[import-not-found]
            flash_mla_with_kvcache,
        )

        ek = extra_k_cache.unsqueeze(-2) if extra_k_cache is not None else None
        out, _ = flash_mla_with_kvcache(
            q=q,
            k_cache=kv_cache.unsqueeze(-2),
            block_table=None,
            head_dim_v=self.head_dim,
            cache_seqlens=None,
            tile_scheduler_metadata=sched_meta,
            num_splits=None,
            is_fp8_kvcache=True,
            indices=t3d,
            softmax_scale=self.softmax_scale,
            topk_length=topk_length,
            attn_sink=attn_sink,
            extra_k_cache=ek,
            extra_indices_in_kvcache=e3d,
            extra_topk_length=extra_topk_length,
        )
        return out.view(B, ql, q.shape[2], self.head_dim).contiguous()
