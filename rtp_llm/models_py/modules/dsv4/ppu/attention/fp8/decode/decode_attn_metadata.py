"""PPU decode attention metadata re-exports and scheduler-metadata helper."""

from __future__ import annotations

from typing import Any, Optional

import torch

from rtp_llm.models_py.modules.dsv4.fp8.decode import decode_attn_metadata as _base

RICH_SWA_BUCKET = None
RICH_CSA_BUCKET = "csa_kv"
RICH_HCA_BUCKET = "hca_kv"
RICH_SCHED_BUCKETS = (RICH_SWA_BUCKET, RICH_CSA_BUCKET, RICH_HCA_BUCKET)
RICH_SWA_PAGE = 128
RICH_SWA_INDEX_WIDTH = 128
RICH_CSA_INDEX_WIDTH = 512
RICH_HCA_INDEX_WIDTH = 64

DSv4DecodeAttnMetadataFP8 = _base.DSv4DecodeAttnMetadataFP8
allocate_decode_metadata_fp8 = _base.allocate_decode_metadata_fp8
build_decode_metadata_fp8 = _base.build_decode_metadata_fp8


def get_or_build_sched_meta(
    metadata: DSv4DecodeAttnMetadataFP8,
    *,
    batch_size: int,
    q_len: int,
    num_heads: int,
    topk: int,
    extra_attn_type: Optional[str] = None,
    extra_index_width: Optional[int] = None,
    platform_provider: Any = None,
) -> Any:
    """Lazy-build and cache FlashMLA ``sched_meta`` keyed by PPU geometry."""
    from rtp_llm.models_py.utils.flash_mla_legacy import (
        get_mla_metadata,  # type: ignore[import-not-found]
    )

    try:
        capturing = (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
    except Exception:
        capturing = False
    prev_capturing = metadata._sched_meta_capturing
    if capturing and not prev_capturing:
        metadata.sched_meta_cache.clear()
    if prev_capturing != capturing:
        metadata._sched_meta_capturing = capturing

    key = (
        platform_provider.scheduler_key(
            batch_size, q_len, topk, extra_attn_type, extra_index_width
        )
        if platform_provider is not None
        else (batch_size, extra_attn_type)
    )
    sched_meta = metadata.sched_meta_cache.get(key)
    if sched_meta is None:
        sched_meta, _ = get_mla_metadata(
            cache_seqlens=None,
            num_q_tokens_per_head_k=batch_size * q_len * num_heads,
            topk=topk,
            num_heads_q=num_heads,
            num_heads_k=1,
            is_fp8_kvcache=True,
        )
        metadata.sched_meta_cache[key] = sched_meta
    return sched_meta
