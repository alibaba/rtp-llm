"""V4.1 prefill checkpoint writes using the native page formats."""

import torch

from rtp_llm.models_py.modules.dsv4.fp8.sparse_save import iter_sparse_save_slots
from rtp_llm.models_py.modules.dsv41.attn_type import SWA_KV
from rtp_llm.models_py.modules.dsv41.fp8 import _v41_swa_triton as swa_codec


def write_swa_checkpoint(attn, targets, kv, positions, requests, entries, block_tokens):
    """Snapshot each endpoint's live SWA ring before later rows wrap it."""
    with targets.writer():
        for _, slots in iter_sparse_save_slots(
            targets,
            positions,
            requests,
            entries_per_block=entries,
            tokens_per_block=block_tokens,
        ):
            if attn._swa_cp_byte_sliced():
                compact = attn._build_swa_cp_byte_compaction(
                    slots, entries, "v41.swa.checkpoint", "skip_minus_one"
                )
                swa_codec.quantize_and_insert_k_cache_cp_byte_sliced(
                    kv,
                    attn._pool_raw_u8(SWA_KV),
                    slots,
                    entries,
                    attn._cp_ctx.cp_rank,
                    attn._cp_ctx.cp_size,
                    compact,
                )
            else:
                swa_codec.quantize_and_insert_swa_k_cache(
                    kv, attn._pool_view_3d_fp8(SWA_KV), slots
                )


def copy_global_checkpoint(
    targets, pool, kernel_table, physical, kernel, ratio, cp_size, cp_rank
):
    """Copy completed FP4 rows including their scales from this rank's FULL page.

    The source pool is append-only. A physical checkpoint ID expands to the
    same consecutive kernel IDs as an ordinary physical page. Limit the last
    kernel page to closed compression groups preceding the exclusive endpoint.
    """
    if physical <= 0 or kernel <= 0 or physical % kernel or kernel % ratio:
        raise ValueError("invalid V4.1 compressed checkpoint geometry")
    # Global rows interleave payload and scales. Indexer pages store all
    # 64-byte payloads first, then their separate four-byte scale plane.
    pages = pool.flatten(1)
    if pool.shape[-1] == 68:
        planes = ((0, 64), (pool.shape[1] * 64, 4))
    elif pool.shape[-1] == 288:
        planes = ((0, 288),)
    else:
        raise ValueError("unsupported V4.1 FP4 checkpoint page format")
    per_physical = physical // kernel
    with targets.writer():
        for request, end, destination in targets.rows():
            stripe = (end - 1) // (physical * cp_size)
            local_tokens = min(physical, end - (stripe * cp_size + cp_rank) * physical)
            closed = max(local_tokens, 0) // ratio
            for index in range((closed * ratio + kernel - 1) // kernel):
                count = min(closed - index * (kernel // ratio), kernel // ratio)
                source = (
                    kernel_table[request, stripe * per_physical + index]
                    .long()
                    .reshape(1)
                )
                torch._assert_async(
                    (source > 0).all(), "missing V4.1 compressed checkpoint source"
                )
                for offset, row_bytes in planes:
                    plane = pages[:, offset : offset + count * row_bytes]
                    plane[destination * per_physical + index].copy_(
                        plane.index_select(0, source)[0]
                    )
