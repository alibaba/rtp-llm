"""DeepSeek V4.1 shared global attention over RTP's typed CP/PD pools.

The initial eager implementation deliberately shares the established SWA and
FlashMLA kernels with V4. Global compression is non-overlapping (ratio 1/2),
and index keys are projected from its normalized, pre-RoPE latent. Only source
layers write global pools; consumers reuse source KV and index selections.
"""

from __future__ import annotations

import os
from bisect import bisect_left

import torch
import torch.nn.functional as F

from rtp_llm.device.device_type import is_cuda
from rtp_llm.models_py.modules.dsv4.fp8._cp_slot_mapping import (
    cp_kv_slot_mapping,
    cp_state_slot_mapping,
)
from rtp_llm.models_py.modules.dsv41._cp_collectives import (
    SUPPORTED_CP_SIZES,
    try_all_gather_into,
)
from rtp_llm.models_py.modules.dsv41._prefill_stream import prefill_stream_is_capturing
from rtp_llm.models_py.modules.dsv41._profiler import record_function_range
from rtp_llm.models_py.modules.dsv41._rope_only_triton import rope_only_inplace
from rtp_llm.models_py.modules.dsv41.attn_type import (
    CSA_KV,
    CSA_STATE,
    HCA_KV,
    INDEXER_KV,
    INDEXER_KV_C2,
    sm90_indexer_mode,
    SWA_KV,
)
from rtp_llm.models_py.modules.dsv41.bounded_replay import (
    enabled as bounded_replay_enabled,
)
from rtp_llm.models_py.modules.dsv41.chunk_env import (
    FLASH_MLA_SPARSE_Q_CHUNK as _FLASH_MLA_SPARSE_Q_CHUNK,
)
from rtp_llm.models_py.modules.dsv41.cp import (
    _cp_restore_gathered_full_2d,
    build_cp_full_prefill_positions,
)
from rtp_llm.models_py.modules.dsv41.fp8 import _v41_deepselect as prefill_deepselect
from rtp_llm.models_py.modules.dsv41.fp8 import (
    _v41_indexer_q_triton as indexer_q_fusion,
)
from rtp_llm.models_py.modules.dsv41.fp8 import (
    _v41_prefill_candidates as prefill_candidates,
)
from rtp_llm.models_py.modules.dsv41.fp8 import _v41_prefill_global as prefill_global
from rtp_llm.models_py.modules.dsv41.fp8 import (
    _v41_prefill_index_plan as prefill_index_plan,
)
from rtp_llm.models_py.modules.dsv41.fp8 import _v41_prefill_indexer as prefill_indexer
from rtp_llm.models_py.modules.dsv41.fp8 import (
    _v41_prefill_kv_workspace as prefill_kv_workspace,
)
from rtp_llm.models_py.modules.dsv41.fp8 import (
    _v41_prefill_metadata as prefill_metadata,
)
from rtp_llm.models_py.modules.dsv41.fp8 import _v41_prefill_topk as prefill_topk
from rtp_llm.models_py.modules.dsv41.fp8 import (
    _v41_sparse_prefill_indexer as sparse_prefill_indexer,
)
from rtp_llm.models_py.modules.dsv41.fp8 import _v41_swa_triton as swa_codec
from rtp_llm.models_py.modules.dsv41.fp8._kv_cache_utils import (
    require_pool_tokens_per_block,
)
from rtp_llm.models_py.modules.dsv41.fp8._v41_fp4_triton import (
    FP4_GLOBAL_ENTRY_BYTES,
    FP4_INDEXER_ENTRY_BYTES,
)
from rtp_llm.models_py.modules.dsv41.fp8._v41_producer_metadata import (
    _RAW_TILE_ROWS as _PRODUCE_GLOBAL_TILE_ROWS,
)
from rtp_llm.models_py.modules.dsv41.fp8.attention import (
    _CACHE_TAG_BY_NAME,
    AttentionFP8,
    _get_cp_comm_stream,
)
from rtp_llm.models_py.modules.dsv41.kv_cache_utils import indexer_region_for_ratio
from rtp_llm.models_py.modules.dsv41.rope import apply_rotary_emb, precompute_freqs_cis
from rtp_llm.models_py.modules.dsv41.utils import _v4_fp8_linear
from rtp_llm.models_py.utils.memory import dispose_tensor

# Bound one source AllGather receive independently of total Prefill rows.
_CP_SOURCE_RECEIVE_BYTES = 320 * 1024**2
_CP_SOURCE_BROADCAST_BYTES = 64 * 1024**2


def _unpack_source_cohort(cohort):
    if len(cohort) == 4:
        local_start, local_end, global_start, global_end = cohort
        return local_start, local_end, global_start, global_end, None
    return cohort


def _decode_global_metadata_views(metadata, rows, batch, *, sm90=False):
    """Reuse only the canonical producer's synchronized int64 companions.

    The raw tensors remain authoritative for legacy/custom metadata. Canonical
    dense and packed preparation update both widths together before replay.
    """
    from rtp_llm.models_py.modules.dsv41.fp8.decode.decode_attn_metadata import (
        DSv4DecodeAttnMetadataFP8,
    )

    requests = metadata.req_id_per_token[:rows]
    starts = metadata.start_pos[:batch]
    if sm90 and isinstance(metadata, DSv4DecodeAttnMetadataFP8):
        request_long = metadata.req_id_per_token_long
        # Packed prefixes are accepted as int64 upstream before start_pos
        # truncates to int32. Keep the original cast for every packed start.
        start_long = None if metadata.is_packed else metadata.decode_seq_start_per_req
        pairs = ((requests, request_long, rows), (starts, start_long, batch))
        result = []
        for source, companion, count in pairs:
            if (
                source.is_cuda
                and source.dtype == torch.int32
                and source.ndim == 1
                and source.shape == (count,)
                and source.is_contiguous()
                and isinstance(companion, torch.Tensor)
                and companion.device == source.device
                and companion.dtype == torch.int64
                and companion.ndim == 1
                and companion.numel() >= count
                and companion.is_contiguous()
            ):
                result.append(companion[:count])
            else:
                result.append(source.long())
        return result[0], result[1]
    return requests.long(), starts.long()


def _prefill_x_cohort_plan(cp_ctx, projected_row_bytes):
    """Group zigzag rows by AG receive budget, independent of compressor tiles."""
    lengths = cp_ctx.input_lengths_global_host
    chunks = cp_ctx.chunk_lengths_per_req
    cp_size = cp_ctx.cp_size
    if lengths is None or chunks is None or not lengths or len(lengths) != len(chunks):
        raise ValueError("CP source cohorts require the full zigzag layout")
    if (
        not 1 <= cp_size < _PRODUCE_GLOBAL_TILE_ROWS
        or getattr(cp_ctx, "gather_restore_positions", None) is not None
        or getattr(cp_ctx, "swa_replay_start", None) is not None
        or getattr(cp_ctx, "swa_replay_starts_host", None) is not None
    ):
        raise ValueError("CP source cohorts require the full zigzag layout")
    if (
        sum(lengths) != cp_ctx.seq_len_full
        or sum(chunks) != cp_ctx.chunk_length
        or getattr(cp_ctx, "padded_seq_len", cp_size * cp_ctx.chunk_length)
        != cp_size * cp_ctx.chunk_length
        or any(
            length <= 0 or chunk != 2 * ((length + 2 * cp_size - 1) // (2 * cp_size))
            for length, chunk in zip(lengths, chunks)
        )
    ):
        raise ValueError("CP source cohorts require the full zigzag layout")
    if projected_row_bytes <= 0:
        raise ValueError("CP source projection row width must be positive")
    limit = _CP_SOURCE_RECEIVE_BYTES // (cp_size * projected_row_bytes)
    if limit == 0:
        raise ValueError("CP source projection exceeds the AG receive budget")
    broadcast_bytes = min(_CP_SOURCE_BROADCAST_BYTES, _CP_SOURCE_RECEIVE_BYTES)
    broadcast_limit = min(
        _PRODUCE_GLOBAL_TILE_ROWS, broadcast_bytes // projected_row_bytes
    )
    if broadcast_limit == 0:
        raise ValueError("CP source projection exceeds the broadcast receive budget")
    cohorts = []
    local = global_row = first_local = first_global = 0
    for length, chunk in zip(lengths, chunks):
        if chunk > limit:
            if local > first_local:
                cohorts.append((first_local, local, first_global, global_row, None))
            half = chunk // 2
            if half <= limit:
                front = min(length, cp_size * half)
                cohorts.append((local, local + half, global_row, global_row + front, None))
                cohorts.append(
                    (
                        local + half,
                        local + chunk,
                        global_row + front,
                        global_row + length,
                        None,
                    )
                )
            else:
                # A long request's zigzag halves contain one contiguous
                # global segment per rank. Broadcast each segment directly from
                # its single owner rank instead of all-gathering cp_size copies.
                for segment in range(2 * cp_size):
                    owner = segment if segment < cp_size else 2 * cp_size - 1 - segment
                    begin = segment * half
                    real_end = min(length, begin + half)
                    for offset in range(0, max(0, real_end - begin), broadcast_limit):
                        count = min(broadcast_limit, real_end - begin - offset)
                        local_begin = (
                            local + (half if segment >= cp_size else 0) + offset
                        )
                        global_begin = global_row + begin + offset
                        cohorts.append(
                            (
                                local_begin,
                                local_begin + count,
                                global_begin,
                                global_begin + count,
                                owner,
                            )
                        )
            local += chunk
            global_row += length
            first_local, first_global = local, global_row
        else:
            if local - first_local + chunk > limit:
                cohorts.append((first_local, local, first_global, global_row, None))
                first_local, first_global = local, global_row
            local += chunk
            global_row += length
    if local > first_local:
        cohorts.append((first_local, local, first_global, global_row, None))
    return tuple(cohorts)


def _prefill_source_tile_ranges(cohorts):
    """Split communication cohorts only when the compressor consumes them."""
    for cohort in cohorts:
        _, _, begin, end, _ = _unpack_source_cohort(cohort)
        for start in range(begin, end, _PRODUCE_GLOBAL_TILE_ROWS):
            yield start, min(start + _PRODUCE_GLOBAL_TILE_ROWS, end)


def _prefill_projected_x_cohorts(
    x, cp_ctx, cohorts, weights, *, direct_map=False, resources=None
):
    """Gather bounded cohorts for the compressor's global-row mapping."""
    from rtp_llm.ops.compute_ops import rtp_llm_ops

    from ._v41_cp_async import launch
    from ._v41_producer_metadata import restore_projected_cohort

    if (
        x.ndim != 2
        or x.shape[0] != cp_ctx.chunk_length
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        raise ValueError("CP source projection requires contiguous BF16 local rows")
    norm_cohorts = tuple(_unpack_source_cohort(c) for c in cohorts)
    width = weights[0].shape[0] * len(weights)
    projected_dtype = torch.bfloat16 if len(weights) == 1 else torch.float32
    max_local_rows = _CP_SOURCE_RECEIVE_BYTES // (
        cp_ctx.cp_size * width * projected_dtype.itemsize
    )
    groups = []
    first = 0
    while first < len(norm_cohorts):
        stop = first + 1
        if norm_cohorts[first][4] is None:
            while (
                stop < len(norm_cohorts)
                and norm_cohorts[stop][4] is None
                and norm_cohorts[stop][0] == norm_cohorts[stop - 1][1]
                and norm_cohorts[stop][1] - norm_cohorts[first][0] <= max_local_rows
            ):
                stop += 1
        groups.append((first, stop))
        first = stop

    def project_rows(local_start, local_rows, out_2d):
        if projected_dtype == torch.bfloat16:
            torch.mm(x[local_start : local_start + local_rows], weights[0].T, out=out_2d)
        else:
            rtp_llm_ops.cublas_gemm_bf16_bf16_fp32_packed(
                x[local_start : local_start + local_rows], weights, out_2d
            )

    def group_shape(group):
        first, stop = group
        local_rows = norm_cohorts[stop - 1][1] - norm_cohorts[first][0]
        owner = norm_cohorts[first][4]
        return (
            (cp_ctx.cp_size * local_rows, width)
            if owner is None
            else (local_rows, width)
        )

    def project(group, slot_storage=None):
        first, stop = group
        local_start = norm_cohorts[first][0]
        local_rows = norm_cohorts[stop - 1][1] - local_start
        owner = norm_cohorts[first][4]
        shape = (
            (cp_ctx.cp_size * local_rows, width)
            if owner is None
            else (local_rows, width)
        )
        elems = shape[0] * width
        buf = (
            torch.empty(shape, device=x.device, dtype=projected_dtype)
            if slot_storage is None
            else slot_storage[:elems].view(shape)
        )
        if owner is None:
            send = buf[
                cp_ctx.cp_rank * local_rows : (cp_ctx.cp_rank + 1) * local_rows
            ]
            project_rows(local_start, local_rows, send)
            return send, buf, None
        if cp_ctx.cp_rank == owner:
            project_rows(local_start, local_rows, buf)
        return None, buf, owner

    def transport(group, slot_storage=None):
        send, buf, owner = project(group, slot_storage=slot_storage)
        if owner is None:
            _gather_prefill_x_cohort(send, cp_ctx, buf)
        else:
            _broadcast_prefill_x_cohort(buf, cp_ctx, owner)
        return buf

    # Project the first group on the compute stream, then overlap its
    # AllGather/Broadcast with QKV/SWA. Later groups overlap current-group compression.
    asynchronous = not prefill_stream_is_capturing()
    borrowed = None
    if (
        asynchronous
        and resources is not None
        and cp_ctx.cp_size in SUPPORTED_CP_SIZES
        and len(groups) == 1
        and norm_cohorts[groups[0][0]][4] is None
    ):
        from rtp_llm.models_py.distributed.collective_torch import Group
        from rtp_llm.models_py.modules.dsv41._cp_collectives import (
            gather_inplace,
            projected_gather_buffer,
        )

        first, stop = groups[0]
        local_rows = norm_cohorts[stop - 1][1] - norm_cohorts[first][0]
        borrowed = resources.enter_context(
            projected_gather_buffer(
                x,
                Group.TP,
                numel=cp_ctx.cp_size * local_rows * width,
                dtype=projected_dtype,
            )
        )
    slot_bufs = []
    if borrowed is None and groups:
        max_elems = max(group_shape(g)[0] * width for g in groups)
        num_slots = 2 if (asynchronous and len(groups) > 1) else 1
        slot_bufs = [
            torch.empty((max_elems,), device=x.device, dtype=projected_dtype)
            for _ in range(num_slots)
        ]
    if asynchronous:
        if borrowed is not None:
            first_send, first_gathered, _ = project(
                groups[0], slot_storage=borrowed.view(-1)
            )
            borrowed = first_gathered
            initial = launch(
                x.device, lambda: gather_inplace(first_gathered, first_send, Group.TP)
            )
            # If QKV or metadata preparation raises before the first tile is
            # requested, the generator has not entered and cannot join this.
            # Join on the consumer stream before releasing the borrowed window.
            resources.callback(initial.wait)
        else:
            first_send, first_buf, first_owner = project(
                groups[0], slot_storage=slot_bufs[0]
            )

            def run_first():
                if first_owner is None:
                    _gather_prefill_x_cohort(first_send, cp_ctx, first_buf)
                else:
                    _broadcast_prefill_x_cohort(first_buf, cp_ctx, first_owner)
                return first_buf

            initial = launch(x.device, run_first, inputs=(slot_bufs[0],))
    else:
        initial = None

    def tiles(initial_pending, borrowed, slot_bufs):
        pending = initial_pending
        del initial_pending
        try:
            for index, group in enumerate(groups):
                cur_slot = index & 1 if len(slot_bufs) > 1 else 0
                next_slot = (index + 1) & 1 if len(slot_bufs) > 1 else 0
                gathered = (
                    pending.wait()
                    if pending is not None
                    else transport(group, slot_storage=slot_bufs[cur_slot])
                )
                if borrowed is not None:
                    gathered = borrowed
                pending = (
                    launch(
                        x.device,
                        lambda g=groups[index + 1], s=slot_bufs[next_slot]: transport(
                            g, slot_storage=s
                        ),
                        inputs=(x, *weights, slot_bufs[next_slot]),
                    )
                    if asynchronous and index + 1 < len(groups)
                    else None
                )
                first, stop = group
                local_start = norm_cohorts[first][0]
                local_rows = norm_cohorts[stop - 1][1] - local_start
                owner = norm_cohorts[first][4]
                if owner is not None:
                    for global_start, global_end in _prefill_source_tile_ranges(
                        norm_cohorts[first:stop]
                    ):
                        rows = global_end - global_start
                        rel = global_start - norm_cohorts[first][2]
                        yield global_start, gathered[rel : rel + rows], rows, None
                else:
                    for global_start, global_end in _prefill_source_tile_ranges(
                        norm_cohorts[first:stop]
                    ):
                        rows = global_end - global_start
                        if direct_map:
                            source_map = (
                                cp_ctx.unpad_restore,
                                global_start,
                                local_start,
                                cp_ctx.chunk_length,
                                local_rows,
                            )
                            yield global_start, gathered, rows, source_map
                        else:
                            restored = restore_projected_cohort(
                                gathered,
                                cp_ctx.unpad_restore,
                                global_start,
                                local_start,
                                cp_ctx.chunk_length,
                                local_rows,
                                rows,
                            )
                            yield global_start, restored, rows, None
                            del restored
                del gathered
        finally:
            if pending is not None:
                pending.wait()

    return tiles(initial, borrowed, slot_bufs)


def _prefill_request_row_slices(common):
    """Build host query boundaries before entering the attention layer loop.

    CP packs each request's two zigzag halves, including padding, together.
    Global unpadded input lengths therefore cannot describe local query rows.
    Non-CP metadata can require one device read here; layers only use slices.
    """
    if common.batch_size == 1:
        return (slice(0, common.seqlen),)
    if common.cp_on:
        lengths = getattr(common.cp_ctx, "chunk_lengths_per_req", None)
    else:
        lengths = common.input_lengths
        if lengths is not None:
            lengths = lengths.detach().cpu().tolist()
    if lengths is None:
        return None
    slices = []
    start = 0
    for length in lengths:
        stop = start + length
        slices.append(slice(start, stop))
        start = stop
    return tuple(slices)


def _gather_prefill_x_cohort(x: torch.Tensor, cp_ctx, buffer):
    """Gather a projected cohort on the CP stream before its consumer runs."""
    from rtp_llm.models_py.distributed import collective_torch
    from rtp_llm.models_py.distributed.collective_torch import Group

    process_group = collective_torch._get_group(Group.TP)
    current = torch.cuda.current_stream(x.device)
    stream = _get_cp_comm_stream(x.device)
    if current == stream:
        if not try_all_gather_into(buffer, x, process_group):
            torch.distributed.all_gather_into_tensor(buffer, x, group=process_group)
        return
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        if not try_all_gather_into(buffer, x, process_group):
            torch.distributed.all_gather_into_tensor(buffer, x, group=process_group)
    current.wait_stream(stream)


def _broadcast_prefill_x_cohort(buffer: torch.Tensor, cp_ctx, owner: int):
    """Broadcast a single-owner projected cohort on the CP stream."""
    from rtp_llm.models_py.distributed import collective_torch
    from rtp_llm.models_py.distributed.collective_torch import Group

    process_group = collective_torch._get_group(Group.TP)
    src = torch.distributed.get_global_rank(process_group, owner)
    if not buffer.is_cuda:
        torch.distributed.broadcast(buffer, src=src, group=process_group)
        return
    current = torch.cuda.current_stream(buffer.device)
    stream = _get_cp_comm_stream(buffer.device)
    if current == stream:
        torch.distributed.broadcast(buffer, src=src, group=process_group)
        return
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        torch.distributed.broadcast(buffer, src=src, group=process_group)
    current.wait_stream(stream)


def rms_norm(x, weight, eps):
    """Preserve the BF16 normalization boundary used by V4.1."""
    # Match the main CUDA RMSNorm path while retaining the FP32 boundary
    # for compressor projections and non-CUDA reference execution.
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim >= 2
        and x.numel() > 0
        and x.is_contiguous()
        and weight.is_cuda
        and weight.device == x.device
        and weight.dtype == torch.bfloat16
        and weight.ndim == 1
        and weight.shape[0] == x.shape[-1]
        and weight.is_contiguous()
    ):
        flat = x.view(-1, x.shape[-1])
        import flashinfer

        return flashinfer.norm.rmsnorm(flat, weight, eps=eps).view(x.shape)
    xf = x.float()
    return (
        xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight.float()
    ).to(x.dtype)


def compress_pairs(values, scores, norm_weight, eps):
    """Pool consecutive non-overlapping pairs independently for each channel."""
    weights = torch.softmax(scores.float(), dim=-2)
    latent = (values.float() * weights).sum(-2)
    return rms_norm(latent, norm_weight, eps).to(torch.bfloat16)


def rope_only(x, freqs, rope_dim):
    apply_rotary_emb(x[..., -rope_dim:].unsqueeze(0), freqs)
    return x


def _prefill_q_rope(x, freqs, rope_dim, *, rope_view=None):
    """Rotate the BF16 projection in place without an FP32 Q-sized temporary."""
    if x.numel() == 0 or rope_dim == 0:
        return x
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and freqs.device == x.device
        and freqs.dtype == torch.complex64
        and freqs.shape == (x.shape[0], rope_dim // 2)
        and 0 < rope_dim <= x.shape[-1]
        and rope_dim % 2 == 0
    ):
        rope_only_inplace(x[..., -rope_dim:] if rope_view is None else rope_view, freqs)
        return x
    return rope_only(x, freqs, rope_dim)


def fp8_roundtrip(x):
    scale = (x.float().abs().amax(-1, keepdim=True) / 448.0).clamp_min(1e-12)
    return (x.float() / scale).to(torch.float8_e4m3fn).float() * scale


def fp4_roundtrip(x):
    """Fake-quantize the trailing 128-dim to the indexer MX FP4 form.

    Keeps the non-paged decode fallback numerically identical to the
    DeepGEMM paged scorer (same group-32 UE8M0 quantization of Q).
    """
    from rtp_llm.models_py.modules.dsv41.fp8._v41_prefill_indexer import _fp4_rows_torch

    shape = x.shape
    values = _fp4_rows_torch(x.reshape(-1, shape[-1]).float().contiguous())[2]
    return values.view(shape)


def select_candidate_blocks(logits, visible, block_size, topk_blocks):
    """V4.1 candidate max-pooling, including the newest visible block."""
    nblocks = (logits.shape[1] + block_size - 1) // block_size
    padded = F.pad(
        logits, (0, nblocks * block_size - logits.shape[1]), value=-torch.inf
    )
    scores = padded.view(logits.shape[0], nblocks, block_size).amax(-1).float()
    newest = ((visible - 1).clamp_min(0) // block_size).long()
    scores.scatter_(
        1, newest[:, None], torch.where(visible > 0, torch.inf, -torch.inf)[:, None]
    )
    values, ids = scores.topk(min(topk_blocks, nblocks), dim=-1)
    return torch.where(values > -torch.inf, ids, -1).int()


def mask_candidate_logits(logits, candidates, block_size):
    nblocks = (logits.shape[1] + block_size - 1) // block_size
    allowed = torch.zeros(
        logits.shape[0], nblocks + 1, dtype=torch.bool, device=logits.device
    )
    ids = torch.where(candidates >= 0, candidates, nblocks).long()
    allowed.scatter_(1, ids, True)
    columns = torch.arange(logits.shape[1], device=logits.device) // block_size
    return logits.masked_fill_(~allowed[:, columns], -torch.inf)


def _apply_prefill_candidates(
    shared, logits, visible, rows, block_size, topk, publish, *, mask_tail=False
):
    """Publish candidates once and reuse their bounded bitmap across HCA sources.

    Single-request chunks use row slices, so output/bitmap views need no
    gather or scatter. Ragged requests retain their original row mapping.
    If the complete bitmap would exceed its budget, consumers rebuild only
    the current scoring chunk's bitmap from the same stored candidate IDs.
    """
    retained = shared.get("ced_candidate_rows") if publish else None
    if (
        retained is not None
        and isinstance(rows, slice)
        and rows.start is not None
        and rows.stop is not None
        and rows.step in (None, 1)
    ):
        first = bisect_left(retained, rows.start)
        if first == len(retained) or retained[first] >= rows.stop:
            # Keep intersecting chunks intact, including their TopK tie shape.
            return
    candidates = shared["candidates"]
    cache = shared.get("prefill_candidate_mask")
    flags = (
        cache[1][rows]
        if cache is not None and cache[0] is candidates and cache[2] == block_size
        else None
    )
    if publish:
        result = prefill_candidates.select_candidates(
            logits,
            visible,
            block_size,
            topk,
            out=candidates[rows],
            flags=flags,
            build_bitmap=not shared.get("prefill_sparse_candidates", False),
            mask_tail=mask_tail,
        )
        if result is None:
            if mask_tail:
                from ._v41_grouped_prefill_score import _mask_tail_kernel

                _mask_tail_kernel[(logits.shape[0],)](
                    logits, visible, logits.shape[1], logits.stride(0), 256
                )
            block_ids = select_candidate_blocks(
                logits.float(), visible, block_size, topk
            )
            candidates[rows, : block_ids.shape[1]] = block_ids
            # A partially initialized bitmap must never reach a consumer.
            shared.pop("prefill_candidate_mask", None)
        elif not isinstance(rows, slice):
            candidates[rows] = result[0]
            if flags is not None:
                cache[1][rows] = result[1]
    else:
        if flags is None:
            flags = prefill_candidates.build_flags(
                candidates[rows], logits.shape[1], block_size
            )
        if flags is None or not prefill_candidates.mask_candidates(
            logits, flags, block_size
        ):
            mask_candidate_logits(logits, candidates[rows], block_size)


def _prefill_sparse_plan(shared, key, candidates, visible, key_count, block_size):
    """Forward-local, byte-bounded reuse across the four HCA index sources.

    ``key`` identifies request, row range, logical K width and compression.
    The candidate tensor itself identifies the current L20 publication.
    Requests and their prefix positions are invariant within one forward.
    Plans beyond the aggregate limit are rebuilt for that chunk, not retained.
    """
    source = shared["candidates"]
    cache = shared.get("prefill_sparse_plans")
    if cache is None or cache[0] is not source:
        cache = [source, {}, 0]
        shared["prefill_sparse_plans"] = cache
    if key in cache[1]:
        return cache[1][key]
    plan = sparse_prefill_indexer.prepare_plan(
        candidates, visible, key_count, block_size
    )
    if plan is None:
        raise RuntimeError("sparse prefill preparation rejected a supported request")
    limit = max(
        0, int(os.environ.get("DSV41_SPARSE_PREFILL_PLAN_MAX_BYTES", 256 * 1024**2))
    )
    if cache[2] + plan.nbytes <= limit:
        cache[1][key] = plan
        cache[2] += plan.nbytes
    return plan


class AttentionV41FP8(AttentionFP8):
    def __init__(self, *args, v41_config, shared_attention, **kwargs):
        ratio = int(kwargs["compress_ratio"])
        if ratio not in (0, 1, 2):
            raise ValueError(f"V4.1 compression ratio must be 0, 1 or 2, got {ratio}")
        # The inherited constructor owns projections and SWA, not the V4
        # compressor/indexer (their checkpoint topology differs from V4.1).
        kwargs["compress_ratio"] = 0
        super().__init__(*args, **kwargs)
        self.compress_ratio = ratio
        self.skip_post_q_norm = True
        self.v41_config = v41_config
        # Unsupported configurations still use dense selection; set 0 to opt out.
        self.decode_sparse_mqa = os.environ.get("DSV41_DECODE_SPARSE_MQA", "1") == "1"
        # Read once: changing this policy in a running cache namespace is unsafe.
        # SWA-only DSpark draft layers have no global-source/CED boundary.
        kv_sources = v41_config.get("kv_source_layer_ids", [])
        self.swa_bounded_replay = (
            bool(kv_sources)
            and bounded_replay_enabled()
            and self.layer_id >= max(kv_sources)
        )
        # Store a plain dict: registering source modules would create cycles.
        self._shared_attention = shared_attention
        shared_attention.setdefault("layers", {})[self.layer_id] = self
        self.index_topk = int(kwargs["index_topk"])
        self.index_n_heads = int(kwargs["index_n_heads"])
        self.index_head_dim = int(kwargs["index_head_dim"])
        self.is_kv_source = self.layer_id in v41_config.get("kv_source_layer_ids", [])
        self.is_index_source = self.layer_id in v41_config.get(
            "index_source_layer_ids", []
        )
        self.kv_source_layer_id = None
        self.index_source_layer_id = None
        if ratio:
            self.kv_source_layer_id = max(
                i for i in v41_config["kv_source_layer_ids"] if i <= self.layer_id
            )
            self.index_source_layer_id = max(
                i for i in v41_config["index_source_layer_ids"] if i <= self.layer_id
            )
            self._rope_base = kwargs["compress_rope_theta"]
            self._rope_o_seq_len = kwargs["original_seq_len"]
            self.freqs_cis = precompute_freqs_cis(
                self._rope_dim,
                self._rope_max_seq_len,
                self._rope_o_seq_len,
                self._rope_base,
                self._rope_factor,
                self._rope_beta_fast,
                self._rope_beta_slow,
            )
        from rtp_llm.utils.model_weight import W

        w = kwargs["layer_weights"]
        self._qb_weight_owner = w if self.is_index_source else None
        if self.is_kv_source:
            self.global_wkv = w[W.v4_compressor_wkv]
            self.global_norm = w[W.v4_compressor_norm]
            self.global_wgate = w[W.v4_compressor_wgate] if ratio == 2 else None
            self.index_wk = w[W.v41_indexer_wk]
            self.index_k_norm = w[W.v41_indexer_k_norm]
        if self.is_index_source:
            self.index_wq = _v4_fp8_linear(
                w[W.v4_indexer_wq_b_w], w[W.v4_indexer_wq_b_s]
            )
            self.index_weights = w[W.v4_indexer_weights_proj_w]
        self._pool_spec[CSA_STATE] = (torch.float32, 2 * self.head_dim)
        from rtp_llm.models_py.modules.dsv41.kv_cache_layout import use_v4_kv_cache

        self._use_v4_kv_cache = use_v4_kv_cache(self.wo_a_w.device)
        self._swa_codec = swa_codec
        if self._use_v4_kv_cache:
            from . import _v41_sm90_v4_cache

            self._swa_codec = _v41_sm90_v4_cache
        self._pool_spec[SWA_KV] = (torch.uint8, self._swa_codec.ENTRY_BYTES)
        # Hopper uses V4 planar FP8 pools for native paged decode. Blackwell
        # retains the compact V4.1 records. INDEX_K remains FP4 on both.
        global_bytes = 584 if self._use_v4_kv_cache else FP4_GLOBAL_ENTRY_BYTES
        self._pool_spec[CSA_KV] = (torch.uint8, global_bytes)
        self._pool_spec[HCA_KV] = (torch.uint8, global_bytes)
        self._indexer_mode = sm90_indexer_mode()
        indexer_entry_bytes = 132 if self._indexer_mode == "fp8_dg" else FP4_INDEXER_ENTRY_BYTES
        self._pool_spec[INDEXER_KV] = (torch.uint8, indexer_entry_bytes)
        self._pool_spec[INDEXER_KV_C2] = (torch.uint8, indexer_entry_bytes)
        self._wo_a_groups_v41 = torch.nn.ModuleList()
        self._sm90_wo_a = None
        if (
            is_cuda()
            and self.wo_a_w.is_cuda
            and torch.cuda.get_device_capability(self.wo_a_w.device) == (9, 0)
        ):
            from ._v41_sm90_output_projection import Sm90GroupedOutputProjection

            # One prepared weight set for every group and both phases. Do not
            # also construct eight independent projection adapters.
            self._sm90_wo_a = Sm90GroupedOutputProjection(
                self._wo_a_stk_w, self._wo_a_stk_s
            )
            from ._sm90_small_m_fp8_gemm import attach_sm90_small_m_fp8_gemm

            for _sm90_dense in (
                self.wq_a_wkv,
                self.wq_a,
                self.wkv,
                self.wq_b,
                self.wo_b,
                getattr(self, "index_wq", None),
            ):
                attach_sm90_small_m_fp8_gemm(_sm90_dense)
        else:
            scale_block = self.wo_a_w.shape[1] // self.wo_a_s.shape[1]
            for group in range(self.n_groups):
                begin, end = group * self.o_lora_rank, (group + 1) * self.o_lora_rank
                self._wo_a_groups_v41.append(
                    _v4_fp8_linear(
                        self.wo_a_w[begin:end].contiguous(),
                        self.wo_a_s[
                            begin // scale_block : end // scale_block
                        ].contiguous(),
                    )
                )

        # Construction may run under torch.device("meta"). Prepare derived
        # weights only after the authoritative device/RoPE initialization.
        self._mega_attention = None

    def init_rope_cache(self, device=None):
        super().init_rope_cache(device=device)
        from ._v41_full_projection import prepare as prepare_full_projection
        from ._v41_mega_attention import prepare

        prepare_full_projection(self)
        if self._mega_attention is not None:
            # Reinitialization must refresh the buffers captured by existing
            # graphs, including the shared Main/Indexer Q-B weight slices.
            self._mega_attention.reload_weights(self)
        else:
            self._mega_attention = prepare(self, shared=self._shared_attention)
            if self._mega_attention is not None:
                from ._v41_merged_qb import MergedQB

                merged = MergedQB.create(
                    self, self._mega_attention, self._qb_weight_owner
                )
                self._mega_attention.merged_qb = merged
                if merged is not None:
                    self._qb_weight_owner = None

        from ._v41_front_gemm import prepare as prepare_front

        prepare_front(self)

    def _mega_position_chunks(self, positions, rows, chunk):
        # All layers consume the same absolute query positions. Keep conversion
        # and chunk views within this forward, including during graph capture.
        cache = self._shared_attention.setdefault("mega_positions", {})
        key = (
            positions.data_ptr(),
            positions.shape,
            positions.stride(),
            positions.dtype,
            positions.device,
            rows,
            chunk,
        )
        entry = cache.get(key)
        if entry is None:
            converted = positions.reshape(-1)[:rows].to(dtype=torch.int32).contiguous()
            if converted.numel() != rows:
                raise ValueError(
                    "Mega attention requires one absolute position per query"
                )
            chunks = (converted,) if rows <= chunk else converted.split(chunk)
            entry = (positions, chunks)
            cache[key] = entry
        return entry[1]

    def can_fuse_prefill_attn_norm_input_quant(self, x, norm_weight) -> bool:
        # Small eager inputs regressed in the standalone wrapper benchmark.
        if x.ndim != 2 or x.shape[0] < 32768 or x.shape[1] != 5120:
            return False
        linear = getattr(self, "wq_a_wkv", None)
        if linear is None:
            return False
        from rtp_llm.models_py.modules.dsv41._v41_fused_qkv import (
            is_supported as projection_supported,
        )
        from rtp_llm.models_py.modules.dsv41.fp8._v41_norm_quant import (
            is_supported as norm_supported,
        )

        return norm_supported(x, norm_weight) and projection_supported(
            linear, x, self.q_norm, self.q_lora_rank
        )

    def _try_fused_qr_kv(self, x, shared_input_quant=None, *, common=None):
        if common is not None and _FLASH_MLA_SPARSE_Q_CHUNK % 4 == 0:
            from rtp_llm.models_py.modules.dsv41._v41_query_quant import (
                try_project_prefill_quantized_qkv,
            )
            from rtp_llm.utils.hot_hook_runtime import runtime as hot_hook_runtime

            ws = getattr(common, "workspace", None)
            quant_kernel = (
                ws.fp8_quant_kernel
                if ws is not None and hasattr(ws, "fp8_quant_kernel")
                else os.environ.get("DSV4_FP8_QUANT_KERNEL", "auto")
            )
            result = try_project_prefill_quantized_qkv(
                self,
                x,
                shared_input_quant,
                quant_kernel=quant_kernel,
                emit_norm=hot_hook_runtime().enabled,
            )
            if result is not None:
                return result
        return super()._try_fused_qr_kv(x, shared_input_quant)

    def prefill_fused_attn_norm_input_quant(self, x, norm_weight, norm_eps):
        from rtp_llm.models_py.modules.dsv41.fp8._v41_norm_quant import (
            rmsnorm_group32_quant,
        )

        with record_function_range("dsv41.prefill.qkv.fused_attn_norm_input_quant"):
            result = rmsnorm_group32_quant(x, norm_weight, norm_eps, out_norm=x)
        norm, quantized, scales = result
        return norm, (quantized, scales)

    def _project_output(self, o, freqs, out=None, *, workspace=None):
        from rtp_llm.models_py.modules.dsv41.fp8 import _v41_output_projection

        if o.ndim != 3 or o.shape[1:] != (self.n_heads, self.head_dim):
            o = o.reshape(-1, self.n_heads, self.head_dim)
        sm90_wo_a = getattr(self, "_sm90_wo_a", None)
        if sm90_wo_a is not None:
            with record_function_range("dsv41.wo_a.sm90_grouped_w8a8"):
                projected = sm90_wo_a(o, freqs)
            return self.wo_b(projected, out=out)
        if _v41_output_projection.is_supported(
            o, freqs, self._wo_a_stk_w, self._wo_a_stk_s
        ):
            from rtp_llm.models_py.modules.dsv41.utils import V41MXFP8Linear

            if type(self.wo_b) is V41MXFP8Linear:
                quantized = _v41_output_projection._try_grouped_output_quant_supported(
                    o, freqs, self._wo_a_stk_w, self._wo_a_stk_s, workspace
                )
                if quantized is not None:
                    return self.wo_b.forward_quantized(*quantized, out=out)

            projected = _v41_output_projection.grouped_output_projection(
                o, freqs, self._wo_a_stk_w, self._wo_a_stk_s, workspace=workspace
            )
            return self.wo_b(projected, out=out)
        apply_rotary_emb(
            o[..., -self.rope_head_dim :].unsqueeze(0), freqs, inverse=True
        )
        grouped = o.reshape(o.shape[0], self.n_groups, -1)
        projected = torch.stack(
            [
                linear(grouped[:, g].contiguous())
                for g, linear in enumerate(self._wo_a_groups_v41)
            ],
            dim=1,
        )
        return self.wo_b(projected.flatten(1), out=out)

    def _prefill_output_proj_into(self, o, freqs_cis, *, out, workspace=None):
        self._project_output(o, freqs_cis, out=out, workspace=workspace)

    def _ensure_freqs_cis_bound(self):
        # V4.1 has no independent compressor module or nested index compressor.
        return

    def _swa_entries_per_block(self):
        from ._kv_cache_utils import pool_entry_count

        if self._kv_cache is not None:
            entries = pool_entry_count(
                self._kv_cache, getattr(self, "_swa_cache_region", SWA_KV)
            )
            if entries is not None:
                return entries
        if self._swa_cp_byte_sliced():
            raw = self._pool_raw_u8(SWA_KV)
            if raw is not None:
                return (
                    raw.shape[1]
                    * self._cp_ctx.cp_size
                    // getattr(self, "_swa_codec", swa_codec).ENTRY_BYTES
                )
        return self._pool_entries_per_block(SWA_KV)

    def _decode_write_swa_fp8(self, kv, bsz, q_len, attn_metadata):
        slots = attn_metadata.pool_write_slot_mappings.get(SWA_KV)
        pool = self._pool_view_3d_fp8(SWA_KV)
        if slots is not None and pool is not None:
            getattr(self, "_swa_codec", swa_codec).quantize_and_insert_swa_k_cache(
                kv.reshape(-1, self.head_dim), pool, slots[: bsz * q_len]
            )

    def _prefill_write_swa_fp8_paged(self, common, kv_full):
        from rtp_llm.models_py.modules.dsv41.cp import cp_swa_replay_starts

        meta = common.swa_meta
        if meta is None or meta.slot_mapping is None:
            return
        kv = kv_full.reshape(-1, self.head_dim).to(torch.bfloat16)
        slots, compaction = meta.slot_mapping, meta.slot_compaction
        replay_start = getattr(common.cp_ctx, "swa_replay_start", None)
        if (
            replay_start is not None
            and getattr(common.cp_ctx, "swa_replay_starts_host", None) is None
        ):
            slots = slots[replay_start:]
            if compaction is not None:
                compaction = compaction._replace(
                    compact_slots=compaction.compact_slots[replay_start:]
                )
        elif cp_swa_replay_starts(common.cp_ctx) is not None:
            positions = common.cp_ctx.gather_restore_positions
            # CED consumers share the immutable write plan. Select its replay
            # rows once, rather than launching two gathers on every layer.
            # Keep the inputs alive so tensor-id reuse cannot alias the entry.
            # The enclosing cache is cleared at forward/CED boundaries.
            cache = self._shared_attention.setdefault("prefill_meta_common", {})
            replay_slots = cache.setdefault("replay_slots", {})
            key = (id(slots), id(compaction), id(positions))
            entry = replay_slots.get(key)
            if entry is None:
                selected_slots = slots.index_select(0, positions)
                selected_compaction = (
                    None
                    if compaction is None
                    else compaction._replace(
                        compact_slots=compaction.compact_slots.index_select(
                            0, positions
                        )
                    )
                )
                entry = (
                    slots,
                    compaction,
                    positions,
                    selected_slots,
                    selected_compaction,
                )
                replay_slots[key] = entry
            slots, compaction = entry[3:]
        if self._swa_cp_byte_sliced():
            raw = self._pool_raw_u8(SWA_KV)
            if raw is not None:
                getattr(
                    self, "_swa_codec", swa_codec
                ).quantize_and_insert_k_cache_cp_byte_sliced(
                    kv,
                    raw,
                    slots,
                    full_entries_per_block=self._swa_entries_per_block(),
                    cp_rank=common.cp_ctx.cp_rank,
                    cp_size=common.cp_ctx.cp_size,
                    compaction=compaction,
                )
        else:
            pool = self._pool_view_3d_fp8(SWA_KV)
            if pool is not None:
                getattr(self, "_swa_codec", swa_codec).quantize_and_insert_swa_k_cache(
                    kv, pool, slots
                )

    def _v41_prefill_meta_cache_key(self, ratio: int, args, kwargs):
        """Per-forward cache key for the broadcast V4.1 prefill meta build.

        ``build_and_propagate_prefill_meta_fp8`` builds one meta per
        compress-ratio bucket (V4.1 buckets: 0 / 2 / 1). The bucket builds
        receive identical inputs; only the RoPE kind differs (base for ratio 0,
        compressed for ratio 1/2 — every compressed layer's table is built from
        the same model-level rope parameters, so value-identical). Keying on the
        rope parameters plus the per-forward input identities lets the second
        and third bucket builds return the first build's result instead of
        re-running the SWA planner chain (whose byte-sliced slot compaction
        synchronizes via ``nonzero``/``unique``).

        The cache entry pins the input tensors, so ``id()`` recycling cannot
        alias a live key; the entry is dropped by
        ``build_and_propagate_prefill_meta_fp8`` at the start of every forward
        and by ``_begin_forward`` before the layer loop runs.
        """

        def opt(name, index):
            if name in kwargs:
                return kwargs[name]
            if index < len(args):
                return args[index]
            return None

        x = args[0] if args else kwargs.get("x")
        positions = args[1] if len(args) > 1 else kwargs.get("positions")
        if ratio:
            rope_key = (
                "cmp",
                self._rope_base,
                self._rope_max_seq_len,
                self._rope_o_seq_len,
                self._rope_factor,
                self._rope_beta_fast,
                self._rope_beta_slow,
            )
        else:
            rope_key = (
                "base",
                self._rope_dim,
                self._rope_max_seq_len,
                self._rope_factor,
                self._rope_beta_fast,
                self._rope_beta_slow,
            )
        tensors = (
            opt("sp_per_req", 2),
            opt("cu_seqlens", 3),
            opt("input_lengths", 5),
            opt("prefix_lengths", 6),
            opt("position_ids", 7),
            opt("req_id_per_token", 8),
        )
        cp_ctx = getattr(self, "_cp_ctx", None)
        kv_cache = getattr(self, "_kv_cache", None)
        block_tables = getattr(self, "_block_tables_by_type", None)
        return (
            rope_key,
            getattr(self, "_swa_cache_region", SWA_KV),
            int(x.shape[0]) if x is not None else -1,
            str(x.device) if x is not None else "",
            int(positions) if isinstance(positions, int) else id(positions),
            opt("batch_size", 4) or 1,
            opt("max_seqlen_q", 9) or 0,
            tuple(None if t is None else id(t) for t in tensors),
            0 if cp_ctx is None else id(cp_ctx),
            0 if kv_cache is None else id(kv_cache),
            0 if block_tables is None else id(block_tables),
        )

    def _build_shared_prefill_meta(self, *args, **kwargs):
        # Every V4.1 layer needs the full SWA prefix metadata, including global
        # layers. Build through the mature SWA planner with this layer's RoPE.
        ratio = self.compress_ratio
        # Only compressed bounded consumers bypass prefix concat. Pure SWA
        # still reads combined_indices even if bounded replay was requested.
        kwargs["swa_write_only"] = (
            bool(getattr(self, "swa_bounded_replay", False)) and ratio != 0
        )
        kwargs["swa_query_meta"] = True
        reuse_common = kwargs.get("reuse_common_meta")
        cache = self._shared_attention.setdefault("prefill_meta_common", {})
        key = self._v41_prefill_meta_cache_key(ratio, args, kwargs)
        if reuse_common is None and key in cache:
            return cache[key]
        common = super()._build_shared_prefill_meta(*args, **kwargs)
        if reuse_common is not None:
            # Parent rechecks this layer's RoPE table but strips SWA Group-2
            # for V4. V4.1 consumes the full same-region broadcast metadata.
            common = common._replace(swa_meta=reuse_common.swa_meta)
        common = common._replace(request_row_slices=_prefill_request_row_slices(common))
        cache[key] = common
        return common

    def _project_prefill_q(self, qr, freqs_cis, workspace, qr_quantized=None):
        rows = qr.shape[0] if qr is not None else qr_quantized[0].shape[0]
        q_out, q, q_rope = workspace.prefill_q_head_views(
            rows, self.n_heads, self.head_dim, self.rope_head_dim
        )
        if rows == 0:
            return q
        with record_function_range("dsv41.prefill.q_lora_b_rope"):
            use_quant_qb = False
            if qr_quantized is not None:
                from rtp_llm.models_py.modules.dsv41.utils import V41MXFP8Linear

                use_quant_qb = isinstance(self.wq_b, V41MXFP8Linear)
            if use_quant_qb:
                projected = self.wq_b.forward_quantized(*qr_quantized, out=q_out)
            else:
                projected = self._lin(self.wq_b, qr, out=q_out)
            if projected is not q_out:
                q = projected.view(rows, self.n_heads, self.head_dim)
                q_rope = None
            return _prefill_q_rope(q, freqs_cis, self.rope_head_dim, rope_view=q_rope)

    def _prefill_sparse_attention(
        self,
        qkv,
        common,
        *,
        kv,
        indices,
        topk_length,
        profile_name,
        out=None,
    ):
        """Project Q into reusable chunk storage immediately before its MLA call.

        ``out`` may be a caller-owned, full-row BF16 buffer whose previous
        consumer has completed.  V4.1's prefill query input is such a buffer:
        after sparse-index construction it is dead, so reusing it avoids a
        second ``[rows, dim]`` allocation for the final attention output.
        """
        qr_q = getattr(qkv, "qr_quantized", None)
        q_ref = qkv.qr if qkv.qr is not None else qr_q[0]
        rows = q_ref.shape[0]
        if out is not None:
            expected = (rows, self.dim)
            if (
                not isinstance(out, torch.Tensor)
                or tuple(out.shape) != expected
                or out.dtype != torch.bfloat16
                or out.device != q_ref.device
                or not out.is_contiguous()
            ):
                raise ValueError(
                    "prefill output buffer must be contiguous BF16 [rows, dim]"
                )
        if rows == 0:
            if out is None:
                out = torch.empty(
                    (0, self.dim), dtype=torch.bfloat16, device=q_ref.device
                )
            self._prefill_output_all_reduce(out)
            return out
        if out is None:
            out = torch.empty(
                (rows, self.dim), dtype=torch.bfloat16, device=q_ref.device
            )
        chunk = _FLASH_MLA_SPARSE_Q_CHUNK
        freqs_chunks, index_chunks, length_chunks = common.workspace.attention_metadata(
            common.freqs_cis, indices, topk_length, rows, chunk
        )
        if qkv.qr is not None:
            qr_chunks = (qkv.qr,) if rows <= chunk else qkv.qr.split(chunk)
        else:
            n_chunks = (rows + chunk - 1) // chunk
            qr_chunks = (None,) * n_chunks
        if qr_q is not None and (rows <= chunk or chunk % 4 == 0):
            from rtp_llm.models_py.modules.dsv41._v41_query_quant import (
                split_quantized_query,
            )

            qr_q_chunks = split_quantized_query(qr_q, rows, chunk)
        else:
            qr_q_chunks = (None,) * len(qr_chunks)
        out_chunks = (out,) if rows <= chunk else out.split(chunk)
        mega = getattr(self, "_mega_attention", None)
        use_quant_query = (
            mega is not None
            and qr_q is not None
            and (rows <= chunk or chunk % 4 == 0)
            and hasattr(mega, "supports_quantized_query")
            and mega.supports_quantized_query(qr_q)
        )
        if (
            mega is not None
            and (
                use_quant_query or (qkv.qr is not None and mega.supports_query(qkv.qr))
            )
            and mega.supports_prefill(kv, indices, topk_length)
        ):
            positions = (
                common.cp_ctx.global_positions if common.cp_on else common.position_ids
            )
            position_chunks = self._mega_position_chunks(positions, rows, chunk)
            for qr, qr_q_chunk, target, indices_chunk, lengths, pos in zip(
                qr_chunks,
                qr_q_chunks,
                out_chunks,
                index_chunks,
                length_chunks,
                position_chunks,
            ):
                chunk_rows = qr.shape[0] if qr is not None else qr_q_chunk[0].shape[0]
                q_out, _, _ = common.workspace.prefill_q_head_views(
                    chunk_rows, self.n_heads, self.head_dim, self.rope_head_dim
                )
                with record_function_range("dsv41.prefill.q_lora_b_mega"):
                    if use_quant_query:
                        q = mega.project_q(
                            self.wq_b, qr, qr_quantized=qr_q_chunk, out=q_out
                        )
                    else:
                        q = mega.project_q(self.wq_b, qr, out=q_out)
                with record_function_range("dsv41.prefill.mega_attention"):
                    pair = mega.prefill(q, kv, indices_chunk, pos, lengths)
                with record_function_range("dsv4.fp8.attn.prefill.output_proj"):
                    mega.project_output(
                        pair,
                        self.wo_b,
                        out=target,
                        prefill_wo_a=common.workspace.wo_a_prefill,
                    )
            self._prefill_output_all_reduce(out)
            return out
        from rtp_llm.models_py.modules.dsv41.flash_mla import flash_mla_sparse_fwd

        for qr, qr_q_chunk, target, freqs, indices_chunk, lengths in zip(
            qr_chunks,
            qr_q_chunks,
            out_chunks,
            freqs_chunks,
            index_chunks,
            length_chunks,
        ):
            q = (
                self._project_prefill_q(qr, freqs, common.workspace)
                if qr_q_chunk is None
                else self._project_prefill_q(
                    qr, freqs, common.workspace, qr_quantized=qr_q_chunk
                )
            )
            with record_function_range(profile_name):
                o, _, _ = flash_mla_sparse_fwd(
                    q=q,
                    kv=kv,
                    indices=indices_chunk,
                    sm_scale=self.softmax_scale,
                    attn_sink=self.attn_sink,
                    topk_length=lengths,
                )
            with record_function_range("dsv4.fp8.attn.prefill.output_proj"):
                # FlashMLA has submitted the final Q read on this stream. Its
                # separate output tensor remains live while output quantization
                # overwrites the now-dead Q workspace, before the next chunk.
                self._prefill_output_proj_into(
                    o, freqs, out=target, workspace=common.workspace
                )
            dispose_tensor(o)
        self._prefill_output_all_reduce(out)
        return out

    def _prefill_output_buffer(self, x, rows):
        """Return the dead normalized input when it can safely hold attention output."""
        if (
            isinstance(x, torch.Tensor)
            and x.ndim == 2
            and tuple(x.shape) == (rows, self.dim)
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x._base is None
        ):
            return x
        return None

    def _begin_forward(self):
        if self.layer_id == min(self._shared_attention["layers"]):
            for key in (
                "prefill_pool_ready",
                "prefill_state_ready",
                "decode_sparse_plan_ready",
            ):
                pending = self._shared_attention.pop(key, None)
                if pending is not None:
                    # Direct callers also order a new forward after an
                    # interrupted consumer, without a host-side event wait.
                    pending.wait()
            self._shared_attention["global"] = {}
            self._shared_attention["topk"] = {}
            self._shared_attention.pop("decode_global_slots", None)
            self._shared_attention["candidates"] = None
            self._shared_attention.pop("candidate_mask", None)
            self._shared_attention.pop("decode_sparse_plan", None)
            self._shared_attention.pop("decode_valid_requests", None)
            self._shared_attention.pop("decode_packed_request_ids", None)
            self._shared_attention.pop("decode_input_lengths", None)
            self._shared_attention.pop("decode_indexer_metadata", None)
            self._shared_attention.pop("prefill_candidate_mask", None)
            self._shared_attention.pop("prefill_sparse_candidates", None)
            self._shared_attention.pop("prefill_sparse_plans", None)
            self._shared_attention.pop("prefill_score_bounds", None)
            # ``_prefill_chunk_meta`` caches per-source-group chunk offsets for
            # the duration of one forward; drop them with the rest of the
            # per-forward shared state.
            self._shared_attention.pop("prefill_chunk_meta", None)
            self._shared_attention.pop("prefill_kv_workspace", None)
            # The layer-invariant sparse index plan (global/SWA gather indices
            # + per-row lengths) is cached per index-source group and dropped
            # with the rest of the per-forward shared state.
            self._shared_attention.pop("prefill_index_plan", None)
            # Per-forward broadcast prefill-meta cache (see
            # ``_build_shared_prefill_meta``): dropped with the rest of the
            # per-forward shared state so a later forward can never observe a
            # stale entry.
            self._shared_attention.pop("prefill_meta_common", None)
            self._shared_attention.pop("decode_rope_metadata", None)
            self._shared_attention.pop("mega_positions", None)
            self._shared_attention.pop("source_pool_views", None)
            # Per-forward compressed-index → global-slot translations, one per
            # index-source group (see ``_decode_global_slots``).  Dropped with
            # the rest of the per-forward shared state so a later forward can
            # never observe a stale entry.
            self._shared_attention.pop("decode_cmp_global_slots", None)

    def _owner(self):
        return self._shared_attention["layers"][self.kv_source_layer_id]

    def _global_region(self):
        return CSA_KV if self.compress_ratio == 2 else HCA_KV

    def _indexer_region(self):
        from rtp_llm.models_py.modules.dsv41.kv_cache_utils import (
            indexer_region_for_ratio,
        )

        return indexer_region_for_ratio(self._kv_cache, self.compress_ratio)

    def _bind_indexer_table(self, tables, cache):
        from rtp_llm.models_py.modules.dsv41.kv_cache_utils import (
            indexer_region_for_ratio,
        )

        tag = indexer_region_for_ratio(cache, self.compress_ratio)
        if tag == INDEXER_KV:
            return tables
        if tag not in tables:
            raise RuntimeError(f"V4.1 attention missing block table for {tag}")
        shared = getattr(self, "_shared_attention", None)
        if shared is None:
            return {**tables, INDEXER_KV: tables[tag]}
        # Preserve table identity for the forward-local prefill metadata cache.
        # A changed input mapping/cache or replaced tensor invalidates the view;
        # live in-place CUDA graph updates keep the same tensor identities.
        bindings = shared.setdefault("indexer_table_bindings", {})
        layout = tuple((key, id(value)) for key, value in tables.items())
        cached = bindings.get(tag)
        if (
            cached is not None
            and cached[0] is tables
            and cached[1] is cache
            and cached[2] == layout
        ):
            return cached[3]
        bound = {**tables, INDEXER_KV: tables[tag]}
        bindings[tag] = (tables, cache, layout, bound)
        return bound

    def _source_pool(self, region):
        if self._kv_cache is None:
            return None
        physical_region = (
            self._indexer_region()
            if region == INDEXER_KV and getattr(self, "_use_v4_kv_cache", False)
            else region
        )
        layer_id = self.layer_id if region == SWA_KV else self.kv_source_layer_id
        tag = (
            getattr(self, "_swa_cache_region", SWA_KV)
            if region == SWA_KV
            else (
                indexer_region_for_ratio(self._kv_cache, self.compress_ratio)
                if region == INDEXER_KV
                else region
            )
        )
        base = self._kv_cache.get_layer_cache(layer_id, tag).kv_cache_base
        if base is None or base.numel() == 0:
            return None
        dtype, width = self._pool_spec[region]
        views = self._shared_attention.setdefault("source_pool_views", {})
        key = (layer_id, physical_region, dtype, width)
        layout = (base.shape, base.stride(), base.data_ptr(), base.dtype, base.device)
        cached = views.get(key)
        if cached is not None and cached[0] is base and cached[1] == layout:
            return cached[2]
        stride_bytes = base.shape[1] * base.element_size()
        from ._kv_cache_utils import pool_entry_count

        logical_entries = pool_entry_count(self._kv_cache, tag)
        capacity = stride_bytes // (width * dtype.itemsize)
        eb = min(logical_entries, capacity) if logical_entries else capacity
        raw = base if base.dtype == torch.uint8 else base.view(torch.uint8)
        if dtype == torch.uint8:
            pool = raw.as_strided((base.shape[0], eb, width), (stride_bytes, width, 1))
        else:
            pool = raw.view(dtype).view(-1, width)
        # Keep the backing tensor alive; rebinding or resizing invalidates the view.
        views[key] = (base, layout, pool)
        return pool

    def _source_entries(self, region, pool):
        if region == CSA_STATE:
            raw = self._kv_cache.get_layer_cache(
                self.kv_source_layer_id,
                (
                    getattr(self, "_swa_cache_region", SWA_KV)
                    if region == SWA_KV
                    else region
                ),
            ).kv_cache_base
            return raw.shape[1] * raw.element_size() // (2 * self.head_dim * 4)
        return pool.shape[1]

    def _slots(self, region, positions, req_ids, *, state_end=None):
        pool = self._source_pool(region)
        if pool is None or self._block_tables_by_type is None:
            return None
        bt = self._block_tables_by_type[region]
        eb = self._source_entries(region, pool)
        tpb = require_pool_tokens_per_block(
            self._kv_cache,
            region=(
                indexer_region_for_ratio(self._kv_cache, self.compress_ratio)
                if region == INDEXER_KV
                else region
            ),
        )
        cp = self._cp_ctx
        sharded = cp is not None and cp.cp_size > 1 and cp.kv_cache_sharded
        slots = prefill_metadata.try_slot_mapping(
            positions,
            req_ids,
            bt,
            eb,
            tpb,
            self.compress_ratio,
            cp.cp_size if sharded else 1,
            cp.cp_rank if sharded else 0,
            owner_tokens_per_block=(
                self._kv_cache.get_seq_size_per_block(self._global_region())
                if sharded
                else tpb
            ),
            state=region == CSA_STATE,
            seq_ends=state_end,
        )
        if slots is not None:
            return slots
        if region == CSA_STATE:
            return cp_state_slot_mapping(
                positions,
                bt,
                req_ids,
                eb,
                tpb,
                cp.cp_size if sharded else 1,
                cp.cp_rank if sharded else 0,
                seq_end_per_req=state_end,
            )
        ratio = self.compress_ratio
        if sharded:
            return cp_kv_slot_mapping(
                positions,
                bt,
                req_ids,
                tpb,
                eb,
                ratio,
                cp.cp_size,
                cp.cp_rank,
                owner_tokens_per_block=self._kv_cache.get_seq_size_per_block(
                    self._global_region()
                ),
            )
        col = positions // tpb
        valid = (col >= 0) & (col < bt.shape[1]) & ((positions + 1) % ratio == 0)
        block = bt[req_ids, col.clamp(0, bt.shape[1] - 1)].long()
        return torch.where(
            valid & (block > 0), block * eb + positions.remainder(tpb) // ratio, -1
        )

    def _gather_shards(self, value):
        if value.numel() == 0:
            return value
        cp = self._cp_ctx
        if cp is not None and cp.cp_size > 1 and cp.kv_cache_sharded:
            from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce

            all_reduce(value, Group.TP, inplace=True)
        return value

    def _read_state(self, positions, req_ids, *, slots=None):
        if slots is None:
            slots = self._slots(CSA_STATE, positions, req_ids)
        if slots is None:
            return torch.zeros(
                len(positions), 2 * self.head_dim, device=positions.device
            )
        pool = self._source_pool(CSA_STATE)
        state = pool[slots.clamp_min(0)]
        state.masked_fill_((slots < 0).unsqueeze(-1), 0)
        return self._gather_shards(state)

    def _write_states(
        self, values, scores, positions, req_ids, seq_ends, *, slots=None
    ):
        if slots is None:
            slots = self._slots(CSA_STATE, positions, req_ids, state_end=seq_ends)
        if slots is not None:
            pool = self._source_pool(CSA_STATE)
            if prefill_global.store_states(values, scores, slots, pool):
                return
            data = torch.cat((values, scores), -1).float()
            # Scatter without a boolean-mask compact (``pool[slots[valid]]``
            # forces a device->host ``nonzero`` sync to size the gather).
            # Invalid slots (-1) clamp to the sentinel slot 0 and are re-written
            # with their existing value, i.e. a no-op.
            idx = slots.clamp_min(0)
            pool[idx] = torch.where((slots >= 0)[:, None], data, pool[idx])

    def _produce_global(
        self,
        x_full,
        positions,
        req_ids,
        starts,
        lengths,
        *,
        prefill,
        projected_tiles=None,
        source_cohorts=None,
        swa=None,
        previous_state=None,
    ):
        """Publish global pools in sequence order, carrying pairs across tiles."""
        owner = self._owner()
        ratio = self.compress_ratio
        from rtp_llm.models_py.modules.dsv41.fp8.compressor import (
            _linear_bf16_bf16_fp32,
        )

        main_pool = self._source_pool(self._global_region())
        index_pool = self._source_pool(INDEXER_KV)
        cp = getattr(self, "_cp_ctx", None)
        rows = cp.seq_len_full if positions is None else int(positions.shape[0])
        if cp is not None and cp.input_lengths_global_host is not None:
            lengths_host = cp.input_lengths_global_host
            prefixes_host = cp.prefix_lengths_host or (0,) * len(lengths_host)
        else:
            prefixes_host, lengths_host = torch.stack((starts, lengths)).tolist()
        tile_rows = _PRODUCE_GLOBAL_TILE_ROWS
        ends = [s + l for s, l in zip(prefixes_host, lengths_host)]
        pair_ranges = None
        producer_meta = None
        tile_metadata = positions is None
        tile_plan = None
        tile_scratch = None
        if tile_metadata:
            from . import _v41_producer_metadata

            assert (
                prefill
                and projected_tiles is not None
                and cp is not None
                and cp.kv_cache_sharded
                and main_pool is not None
                and index_pool is not None
            )
            regions = (self._global_region(), INDEXER_KV)
            if ratio == 2:
                regions += (CSA_STATE,)
            layouts = []
            for region in regions:
                pool = self._source_pool(region)
                assert pool is not None and self._block_tables_by_type is not None
                tpb = require_pool_tokens_per_block(
                    self._kv_cache,
                    region=(
                        indexer_region_for_ratio(self._kv_cache, self.compress_ratio)
                        if region == INDEXER_KV
                        else region
                    ),
                )
                layouts.append(
                    _v41_producer_metadata.SlotLayout(
                        self._block_tables_by_type[region],
                        self._source_entries(region, pool),
                        tpb,
                        self._kv_cache.get_seq_size_per_block(self._global_region()),
                        cp.cp_size,
                        cp.cp_rank,
                    )
                )
            layouts = tuple(layouts)
            assert _v41_producer_metadata._slot_layouts_supported(
                layouts, ratio, len(lengths_host), x_full.device
            )
            tile_plan = iter(
                _v41_producer_metadata.raw_tile_plan(
                    lengths_host,
                    prefixes_host,
                    ratio,
                    cp.cp_size,
                    cp.cp_rank,
                    layouts[0].owner_tokens_per_block,
                    ranges=(
                        _prefill_source_tile_ranges(source_cohorts)
                        if source_cohorts is not None
                        else None
                    ),
                )
            )
            tile_scratch = torch.empty(
                (8, _PRODUCE_GLOBAL_TILE_ROWS),
                device=x_full.device,
                dtype=torch.int64,
            )
        if producer_meta is None and not tile_metadata:
            # Unsupported descriptors preserve the old dtype and callback path.
            starts, lengths = starts.long(), lengths.long()
        if (
            producer_meta is None
            and not tile_metadata
            and prefill
            and main_pool is not None
            and index_pool is not None
            and (
                projected_tiles is not None
                or (ratio == 2 and cp is not None and cp.cp_size > 1)
            )
        ):
            from rtp_llm.models_py.modules.dsv41.fp8 import _v41_producer_metadata

            state_pool = self._source_pool(CSA_STATE) if ratio == 2 else None
            if ratio == 1 or state_pool is not None:
                regions = (self._global_region(), INDEXER_KV, CSA_STATE)
                producer_meta = _v41_producer_metadata.prepare_raw(
                    cp,
                    positions,
                    req_ids,
                    starts,
                    lengths,
                    ratio,
                    self._slots,
                    regions,
                    tile_rows=tile_rows,
                    ranges=(
                        _prefill_source_tile_ranges(source_cohorts)
                        if source_cohorts is not None
                        else None
                    ),
                )
        previous = None
        producer_seq_ends = (
            starts + lengths
            if tile_metadata
            else producer_meta.seq_ends if producer_meta is not None else None
        )
        if ratio == 2:
            # Read the previous token before tail writes can reuse its ring slot.
            if previous_state is not None:
                with record_function_range("dsv41.prefill.state.wait"):
                    previous = previous_state.wait()
                self._shared_attention.pop("prefill_state_ready", None)
            elif producer_meta is not None and producer_meta.previous_slots is not None:
                previous = self._read_state(
                    None, None, slots=producer_meta.previous_slots
                )
            else:
                previous = self._read_state(
                    (starts - 1).clamp_min(0),
                    torch.arange(len(starts), device=x_full.device),
                )
        # Warmup (pool unbound) still needs the full keys for the shared
        # materialization, so it keeps every tile's keys; the pool path drops
        # them right after quantization.
        warm_keys = [] if main_pool is None else None
        carry = None
        carry_storage = None
        carry_generation = 0
        tiles = projected_tiles
        if tiles is None:
            tiles = (
                (t0, x_full[t0 : t0 + tile_rows], min(tile_rows, rows - t0), None)
                for t0 in range(0, max(rows, 1), tile_rows)
            )
        for t0, x_tile, tile_length, source_map in tiles:
            t1 = t0 + tile_length
            if tile_metadata:
                tile = next(tile_plan)
                assert tile[:2] == (t0, t1)
                (
                    pos_tile,
                    req_tile,
                    boundary_idx,
                    boundary_pos,
                    boundary_req,
                    main_slots,
                    index_slots,
                    state_slots,
                ) = _v41_producer_metadata.prepare_fused_tile(
                    starts, lengths, ratio, layouts, tile, tile_scratch
                )
            else:
                pos_tile = positions[t0:t1]
                req_tile = req_ids[t0:t1]
            values = (
                x_tile[:, : self.head_dim]
                if projected_tiles is not None
                else _linear_bf16_bf16_fp32(x_tile, owner.global_wkv)
            )
            scores = None
            if ratio == 2:
                scores = (
                    x_tile[:, self.head_dim :]
                    if projected_tiles is not None
                    else _linear_bf16_bf16_fp32(x_tile, owner.global_wgate)
                )
            if producer_meta is not None:
                (
                    boundary_idx,
                    boundary_pos,
                    boundary_req,
                    main_slots,
                    index_slots,
                    state_slots,
                ) = producer_meta.tile(t0, t1)
            elif not tile_metadata and ratio == 2:
                # Host lengths retain compact completed-pair rows without
                # nonzero or doubling the index projection's GEMM row count.
                if pair_ranges is None:
                    pair_ranges = []
                    base = 0
                    for start, length in zip(prefixes_host, lengths_host):
                        pair_ranges.append((base + (1 - start % 2), base + length))
                        base += length
                pair_cache = self._shared_attention.setdefault(
                    "prefill_meta_common", {}
                ).setdefault("global_pairs", {})
                pair_key = (tuple(pair_ranges), t0, t1, x_full.device)
                boundary_idx = pair_cache.get(pair_key)
                if boundary_idx is None:
                    pair_indices = []
                    for first, end in pair_ranges:
                        begin = max(first, t0 + (first - t0) % 2)
                        if begin < min(end, t1):
                            pair_indices.append(
                                torch.arange(
                                    begin - t0,
                                    min(end, t1) - t0,
                                    2,
                                    device=x_full.device,
                                )
                            )
                    boundary_idx = (
                        torch.cat(pair_indices)
                        if pair_indices
                        else torch.empty(0, dtype=torch.long, device=x_full.device)
                    )
                    pair_cache[pair_key] = boundary_idx
                boundary_pos, boundary_req = (
                    pos_tile[boundary_idx],
                    req_tile[boundary_idx],
                )
            elif not tile_metadata:
                boundary_idx = torch.arange(t1 - t0, device=x_full.device)
                boundary_pos, boundary_req = pos_tile, req_tile
            if producer_meta is None and not tile_metadata:
                main_slots = (
                    self._slots(self._global_region(), boundary_pos, boundary_req)
                    if main_pool is not None
                    else None
                )
                index_slots = (
                    self._slots(INDEXER_KV, boundary_pos, boundary_req)
                    if index_pool is not None
                    else None
                )
            next_carry = None
            if ratio == 2 and (tile_metadata or source_map is not None):
                if carry_storage is None:
                    # Compression reads the preceding tile while state CTAs
                    # publish the next carry in the same launch.
                    carry_storage = torch.empty(
                        (2, 2, self.head_dim),
                        device=values.device,
                        dtype=torch.float32,
                    )
                next_carry = carry_storage[carry_generation % carry_storage.shape[0]]
            if tile_metadata and ratio == 2:
                latent = prefill_global.compress_main_and_store_states(
                    values,
                    scores,
                    owner.global_norm,
                    self.eps,
                    pos_tile,
                    req_tile,
                    starts,
                    previous,
                    boundary_idx,
                    self.freqs_cis,
                    main_pool,
                    main_slots,
                    carry,
                    state_slots,
                    self._source_pool(CSA_STATE),
                    next_carry,
                    source_map,
                )
            else:
                latent = (
                    prefill_global.compress_main(
                        values,
                        scores,
                        owner.global_norm,
                        self.eps,
                        pos_tile,
                        req_tile,
                        starts,
                        previous,
                        boundary_idx,
                        self.freqs_cis,
                        main_pool,
                        main_slots,
                        ratio,
                        carry,
                        source_map=source_map,
                    )
                    if prefill and main_pool is not None
                    else None
                )
            if source_map is not None and latent is None:
                raise RuntimeError("mapped CP compressor rejected its validated layout")
            main_stored = latent is not None
            if latent is None:
                if ratio == 2:
                    head_values, head_scores = (
                        carry if carry is not None else (values[:1], scores[:1])
                    )
                    value_prev = torch.cat((head_values, values[:-1]), 0)
                    score_prev = torch.cat((head_scores, scores[:-1]), 0)
                    first = pos_tile == starts[req_tile]
                    value_prev = torch.where(
                        first[:, None],
                        previous[req_tile, : self.head_dim].to(values.dtype),
                        value_prev,
                    )
                    score_prev = torch.where(
                        first[:, None],
                        previous[req_tile, self.head_dim :].to(scores.dtype),
                        score_prev,
                    )
                    latent = compress_pairs(
                        torch.stack(
                            (value_prev[boundary_idx], values[boundary_idx]), 1
                        ),
                        torch.stack(
                            (score_prev[boundary_idx], scores[boundary_idx]), 1
                        ),
                        owner.global_norm,
                        self.eps,
                    )
                else:
                    latent = rms_norm(values, owner.global_norm, self.eps).to(
                        torch.bfloat16
                    )
            if ratio == 2:
                # The state kernel may write concurrently with compression.
                # Predecessor state is snapshotted and tile carry is double-buffered.
                if not tile_metadata and producer_meta is None:
                    self._write_states(
                        values,
                        scores,
                        pos_tile,
                        req_tile,
                        starts + lengths,
                    )
                elif not tile_metadata:
                    self._write_states(
                        values,
                        scores,
                        pos_tile,
                        req_tile,
                        producer_seq_ends,
                        slots=state_slots,
                    )
                carry = (
                    (next_carry[:1], next_carry[1:])
                    if next_carry is not None
                    else (values[-1:].clone(), scores[-1:].clone())
                )
                carry_generation += 1
            projected_index = F.linear(latent, owner.index_wk)
            index_target = index_pool
            if self._indexer_mode == "fp8_dg" and index_pool is not None:
                from ._v41_sm90_fp8_indexer_cache import dg_pages

                index_target = dg_pages(index_pool)
            index_stored = (
                prefill
                and main_pool is not None
                and index_target is not None
                and prefill_global.store_index(
                    projected_index,
                    owner.index_k_norm,
                    self.eps,
                    boundary_pos,
                    self.freqs_cis,
                    index_target,
                    index_slots,
                    ratio,
                )
            )
            if not main_stored or not index_stored:
                freqs = self.freqs_cis[(boundary_pos // ratio) * ratio]
            if not main_stored:
                global_keys = rope_only(latent.clone(), freqs, self.rope_head_dim)
            if not index_stored:
                index_keys = rope_only(
                    rms_norm(projected_index, owner.index_k_norm, self.eps),
                    freqs,
                    self.rope_head_dim,
                )
            if main_pool is not None:
                from rtp_llm.models_py.modules.dsv41.fp8._v41_fp4_triton import (
                    quantize_and_insert_k_cache_fp4,
                    quantize_indexer_k_fp4,
                )

                if not main_stored:
                    writer = (
                        self._swa_codec.quantize_and_insert_k_cache
                        if getattr(self, "_use_v4_kv_cache", False)
                        else quantize_and_insert_k_cache_fp4
                    )
                    writer(global_keys.contiguous(), main_pool, main_slots)
                if not index_stored:
                    if self._indexer_mode == "fp8_dg":
                        from ._indexer_quant_triton import quantize_indexer_k
                        from ._v41_sm90_fp8_indexer_cache import dg_pages

                        quantize_indexer_k(
                            index_keys.contiguous(), index_slots, dg_pages(index_pool)
                        )
                    else:
                        quantize_indexer_k_fp4(
                            index_keys.contiguous(), index_slots, index_pool
                        )
            else:
                warm_keys.append((boundary_pos, boundary_req, global_keys, index_keys))
            # Release all consumer views before the next group is allocated.
            # The independent carry clones survive this storage's lifetime.
            if projected_tiles is not None:
                del x_tile, values, scores
        if tile_metadata:
            assert next(tile_plan, None) is None
        if producer_meta is not None and producer_meta.key_counts is not None:
            # Row views must not keep the fused slab alive through full-pool readback.
            producer_meta = None
            main_slots = index_slots = state_slots = None
            boundary_idx = boundary_pos = boundary_req = None
        if warm_keys:
            boundary_pos = torch.cat([tile[0] for tile in warm_keys])
            boundary_req = torch.cat([tile[1] for tile in warm_keys])
            global_keys = torch.cat([tile[2] for tile in warm_keys])
            index_keys = torch.cat([tile[3] for tile in warm_keys])
        result = []
        fused_indexer = self._indexer_mode != "fp8_dg" and prefill and prefill_indexer.is_supported(
            x_full.device, getattr(self, "index_n_heads", 0), owner.index_wk.shape[0]
        )
        sm90_fp8_prefill = (
            self._indexer_mode == "fp8_dg"
            and prefill
            and getattr(self, "_use_v4_kv_cache", False)
        )
        if (
            (fused_indexer or sm90_fp8_prefill)
            and main_pool is not None
            and index_pool is not None
        ):
            from rtp_llm.models_py.modules.dsv41.fp8._v41_prefill_pools import (
                try_gather_prefill_pools,
            )

            seq_ends = (
                producer_seq_ends if producer_seq_ends is not None else starts + lengths
            )
            pending = None
            if (
                main_pool.is_cuda
                and cp is not None
                and cp.cp_size > 1
                and cp.kv_cache_sharded
                and not prefill_stream_is_capturing()
            ):
                from ._v41_cp_async import launch

                output_stream = torch.cuda.current_stream(main_pool.device)

                # Pool writes precede the communication stream. Its result is
                # consumed only after independent indexer Q/weight projection.
                with record_function_range("dsv41.prefill.pool.async_start"):
                    pending = launch(
                        main_pool.device,
                        lambda: try_gather_prefill_pools(
                            self,
                            main_pool,
                            index_pool,
                            ends,
                            seq_ends,
                            swa=swa,
                            output_stream=output_stream,
                        ),
                        inputs=(
                            main_pool,
                            index_pool,
                            seq_ends,
                            self._block_tables_by_type[self._global_region()],
                            self._block_tables_by_type[INDEXER_KV],
                            swa,
                        ),
                    )
                batched = pending.value
            else:
                batched = try_gather_prefill_pools(
                    self, main_pool, index_pool, ends, seq_ends, swa=swa
                )
            if batched is not None:
                if pending is not None:
                    self._shared_attention["prefill_pool_ready"] = pending
                self._shared_attention["global"] = {self.layer_id: batched}
                self._shared_attention.pop("prefill_chunk_meta", None)
                self._shared_attention.pop("prefill_kv_workspace", None)
                return
            if pending is not None:
                # Unsupported common layouts retain the original path. Join
                # any preliminary stream work before its storage can be reused.
                pending.wait()
        for b, end in enumerate(ends):
            count = int(end) // ratio
            idx = torch.arange(count, device=x_full.device, dtype=torch.long)
            pos = (idx + 1) * ratio - 1
            req = torch.full_like(pos, b)
            if main_pool is None:
                mask = boundary_req == b
                g = global_keys[mask]
                if self._indexer_mode == "fp8_dg":
                    from ._v41_sm90_fp8_prefill import quantize_contiguous_fp8_indexer

                    k = quantize_contiguous_fp8_indexer(index_keys[mask])
                elif fused_indexer:
                    k = prefill_indexer.PrefillIndexerKeys(
                        *prefill_indexer.quantize_indexer_k_reference(index_keys[mask])
                    )
                else:
                    k = fp8_roundtrip(index_keys[mask])
            else:
                if self._indexer_mode == "fp8_dg":
                    from ._v41_sm90_fp8_indexer_cache import dg_pages
                    from ._v41_sm90_fp8_prefill import (
                        gather_fp8_indexer, gather_raw_fp8_indexer,
                        unpack_raw_fp8_indexer,
                    )

                    pages = dg_pages(index_pool)
                    index_slots = self._slots(INDEXER_KV, pos, req)
                    if cp is not None and cp.cp_size > 1 and cp.kv_cache_sharded:
                        raw_index = gather_raw_fp8_indexer(pages, index_slots)
                        self._gather_shards(raw_index)
                        k = unpack_raw_fp8_indexer(raw_index)
                    else:
                        k = gather_fp8_indexer(pages, index_slots)
                elif fused_indexer:
                    k = prefill_indexer.gather_indexer_keys(
                        index_pool,
                        lambda p, r: self._slots(INDEXER_KV, p, r),
                        count,
                        b,
                        ratio,
                        self._cp_ctx,
                        self._kv_cache.get_seq_size_per_block(self._global_region()),
                    )
                else:
                    from rtp_llm.models_py.modules.dsv41.fp8._v41_fp4_triton import (
                        dequantize_indexer_k_fp4,
                    )

                    k = dequantize_indexer_k_fp4(
                        index_pool, self._slots(INDEXER_KV, pos, req)
                    )
                    self._gather_shards(k)
                if prefill:
                    from rtp_llm.models_py.modules.dsv41.fp8._v41_fp4_triton import (
                        dequantize_k_cache_bytes_fp4,
                        gather_k_cache_bytes_fp4,
                    )

                    if getattr(self, "_use_v4_kv_cache", False):
                        gather_k_cache_bytes_fp4 = self._swa_codec.gather_k_cache_bytes
                        dequantize_k_cache_bytes_fp4 = (
                            self._swa_codec.dequantize_k_cache_bytes
                        )

                    # Byte-first transport: all-reduce the selected packed pool
                    # bytes (each byte has exactly one owner, so the SUM
                    # reassembles them bit-exactly) and dequantize on the
                    # receiving side: 288B (V41) / 584B (Hopper V4) per entry
                    # on the wire instead of the 1024B dequantized rows.
                    raw_global = gather_k_cache_bytes_fp4(
                        main_pool, self._slots(self._global_region(), pos, req)
                    )
                    self._gather_shards(raw_global)
                    g = dequantize_k_cache_bytes_fp4(raw_global)
                else:
                    g = None
            result.append((g, k))
        self._shared_attention["global"] = {self.layer_id: result}
        # ``_prefill_chunk_meta`` caches per-request chunk offsets derived from
        # these globals; republishing them invalidates that cache.
        self._shared_attention.pop("prefill_chunk_meta", None)

    def _select_indices(
        self,
        x,
        qr,
        positions,
        req_ids,
        *,
        request_row_slices=None,
        indexer_weights=None,
        qr_quantized=None,
    ):
        shared = self._shared_attention
        if not self.is_index_source:
            return shared["topk"][self.index_source_layer_id]
        rows_input = x if indexer_weights is None else indexer_weights
        globals_by_req = shared["global"][self.kv_source_layer_id]
        config = getattr(self, "v41_config", {})
        candidate_source = int(config.get("candidate_source_layer_id", -1))
        candidate_blocks = int(config.get("candidate_topk_blocks", 0))
        candidate_size = int(config.get("candidate_block_size", 0))
        publish_candidates = (
            self.layer_id == candidate_source
            and candidate_blocks > 0
            and candidate_size > 0
        )
        if publish_candidates:
            shared.pop("prefill_candidate_mask", None)
            shared.pop("prefill_sparse_plans", None)
            shared["prefill_sparse_candidates"] = (
                self.index_topk == 512
                and self.index_n_heads == 32
                and candidate_size == 8
                and prefill_deepselect.is_available(rows_input.device)
            )
            max_blocks = max(
                (
                    (len(k) + candidate_size - 1) // candidate_size
                    for _, k in globals_by_req
                ),
                default=0,
            )
            shared["candidates"] = (
                torch.empty(
                    (rows_input.shape[0], candidate_blocks),
                    dtype=torch.int32,
                    device=rows_input.device,
                )
                if max_blocks > candidate_blocks
                else None
            )
            if (
                shared["candidates"] is not None
                and not shared["prefill_sparse_candidates"]
                and rows_input.is_cuda
                and prefill_candidates.bitmap_is_bounded(
                    rows_input.shape[0], max_blocks * candidate_size, candidate_size
                )
            ):
                shared["prefill_candidate_mask"] = (
                    shared["candidates"],
                    torch.empty(
                        (
                            rows_input.shape[0],
                            prefill_candidates.bitmap_words(
                                max_blocks * candidate_size, candidate_size
                            ),
                        ),
                        dtype=torch.int32,
                        device=rows_input.device,
                    ),
                    candidate_size,
                )
        candidates_out = shared.get("candidates") if publish_candidates else None
        # Short prompts select all causal candidates, as in the vLLM backend.
        if max((len(k) for _, k in globals_by_req), default=0) <= self.index_topk:
            if candidates_out is not None:
                candidates_out.fill_(-1)
            ids = torch.arange(
                self.index_topk, device=rows_input.device, dtype=torch.int32
            )
            out = torch.where(
                ids[None] < ((positions + 1) // self.compress_ratio)[:, None],
                ids[None],
                -1,
            )
        else:
            out = torch.empty(
                (rows_input.shape[0], self.index_topk),
                dtype=torch.int32,
                device=rows_input.device,
            )
            use_quant_idx = False
            if qr_quantized is not None:
                from rtp_llm.models_py.modules.dsv41.utils import V41MXFP8Linear

                use_quant_idx = isinstance(self.index_wq, V41MXFP8Linear)
            if use_quant_idx:
                q = self.index_wq.forward_quantized(*qr_quantized).view(
                    -1, self.index_n_heads, self.index_head_dim
                )
            else:
                q = self._lin(self.index_wq, qr).view(
                    -1, self.index_n_heads, self.index_head_dim
                )
            raw_weights = indexer_weights
            if raw_weights is None:
                ced_projection = shared.get("ced_indexer_projection")
                project = F.linear if ced_projection is None else ced_projection
                raw_weights = project(x, self.index_weights)
            fused_indexer = isinstance(
                globals_by_req[0][1], prefill_indexer.PrefillIndexerKeys
            )
            fp8_indexer = False
            if getattr(self, "_indexer_mode", "fp4") == "fp8_dg":
                from ._v41_sm90_fp8_prefill import (
                    PrefillFP8IndexerKeys, score_fp8_prefill_chunk,
                )

                fp8_indexer = isinstance(globals_by_req[0][1], PrefillFP8IndexerKeys)
            # Both dense and sparse DeepGEMM FP4 scorers consume BF16 weights.
            # Round once after the same FP32 scale inside fused Q preparation.
            prepared = (
                indexer_q_fusion.try_fused_indexer_q(
                    q.unsqueeze(1),
                    raw_weights.unsqueeze(1),
                    self.freqs_cis,
                    positions,
                    self.rope_head_dim,
                    weights_out_dtype=torch.bfloat16,
                    selection_out=out,
                    candidates_out=candidates_out,
                )
                if fused_indexer
                else None
            )
            if fp8_indexer:
                from ._indexer_q_quant_triton import (
                    indexer_q_rope_fp8_quant_fold_indexed,
                )

                out.fill_(-1)
                if candidates_out is not None:
                    candidates_out.fill_(-1)
                q_fp8, weights = indexer_q_rope_fp8_quant_fold_indexed(
                    q.unsqueeze(1), raw_weights.unsqueeze(1), self.freqs_cis,
                    positions, self.rope_head_dim,
                )
                q_fp8 = q_fp8.squeeze(1)
                weights = weights.squeeze(1)
            elif prepared is not None:
                q_fp4, q_sf, weights = (value.squeeze(1) for value in prepared)
            else:
                out.fill_(-1)
                if candidates_out is not None:
                    candidates_out.fill_(-1)
                q = rope_only(q, self.freqs_cis[positions], self.rope_head_dim)
                weights = (
                    raw_weights.float()
                    * (self.index_head_dim * self.index_n_heads) ** -0.5
                )
                if fused_indexer:
                    q_fp4, q_sf = prefill_indexer.quantize_indexer_q(q)
                    weights = weights.to(torch.bfloat16)
                else:
                    q = fp8_roundtrip(q)
            if getattr(self, "_use_v4_kv_cache", False):
                if fused_indexer or fp8_indexer:
                    # SM90 scorers consume their independent quantized Q storage.
                    del q
                del raw_weights
            dense_weights = weights
            pending = shared.pop("prefill_pool_ready", None)
            if pending is not None:
                with record_function_range("dsv41.prefill.pool.wait"):
                    pending.wait()
            if fused_indexer or fp8_indexer:
                from ._v41_batched_prefill_select import try_select_batched

                if try_select_batched(
                    self,
                    q_fp8 if fp8_indexer else q_fp4,
                    None if fp8_indexer else q_sf,
                    dense_weights if fp8_indexer else weights,
                    globals_by_req,
                    request_row_slices,
                    positions,
                    out,
                    candidate_source=candidate_source,
                    publish_candidates=publish_candidates,
                    candidate_size=candidate_size,
                    candidate_blocks=candidate_blocks,
                    req_ids=req_ids,
                ):
                    shared["topk"] = {self.layer_id: out}
                    return out
            single_request = len(globals_by_req) == 1
            for b, (_, keys) in enumerate(globals_by_req):
                # Production queries are packed in request order. Host slices
                # avoid nonzero's D2H sizing sync and all row gather/scatter.
                # Keep indexed selection for callers without that contract.
                contiguous = request_row_slices is not None or single_request
                if request_row_slices is not None:
                    rows = request_row_slices[b]
                elif single_request:
                    rows = slice(0, rows_input.shape[0])
                else:
                    rows = torch.where(req_ids == b)[0]
                row_count = rows.stop - rows.start if contiguous else rows.numel()
                if row_count == 0:
                    continue
                key_count = len(keys)
                if key_count == 0:
                    continue
                candidates = shared.get("candidates")
                probe = slice(rows.start, rows.start + 1) if contiguous else rows[:1]
                sparse_request = (
                    fused_indexer
                    and candidates is not None
                    and candidate_source >= 0
                    and self.layer_id > candidate_source
                    and self.index_topk == 512
                    and prefill_deepselect.is_available(rows_input.device)
                    and sparse_prefill_indexer.is_supported(
                        q_fp4[probe],
                        q_sf[probe],
                        keys,
                        weights[probe],
                        candidates[probe],
                        positions[probe],
                        candidate_size,
                        self.index_topk,
                    )
                )
                logical_candidates = (
                    fused_indexer
                    and candidates is not None
                    and candidate_source >= 0
                    and self.layer_id > candidate_source
                    and self.index_topk == 512
                    # Keep short contexts on the existing dense scorer.
                    and candidates.shape[1] * candidate_size < key_count
                    and sparse_prefill_indexer.is_supported(
                        q_fp4[probe],
                        q_sf[probe],
                        keys,
                        weights[probe],
                        candidates[probe],
                        positions[probe],
                        candidate_size,
                        self.index_topk,
                        logical_output=True,
                    )
                )
                chunk_rows = (
                    sparse_prefill_indexer.MAX_CHUNK_ROWS
                    if sparse_request
                    else (
                        prefill_indexer.logits_chunk_rows(key_count)
                        if fused_indexer or fp8_indexer
                        else 64
                    )
                )
                return_bf16 = fused_indexer and prefill_topk.supports_bf16()
                request_bounds = None
                if contiguous and fused_indexer:
                    cache = shared.setdefault("prefill_score_bounds", {})
                    bounds_key = (
                        b,
                        rows.start,
                        rows.stop,
                        key_count,
                        self.compress_ratio,
                    )
                    request_bounds = cache.get(bounds_key)
                    if request_bounds is None:
                        request_bounds = prefill_metadata.try_score_bounds(
                            positions[rows], key_count, self.compress_ratio
                        )
                        if request_bounds is not None:
                            cache[bounds_key] = request_bounds
                for chunk_index, start in enumerate(range(0, row_count, chunk_rows)):
                    stop = min(start + chunk_rows, row_count)
                    output_rows = (
                        slice(rows.start + start, rows.start + stop)
                        if contiguous
                        else rows[start:stop]
                    )
                    chunk = output_rows
                    bounds = (
                        tuple(t[start:stop] for t in request_bounds)
                        if request_bounds is not None
                        else None
                    )
                    visible = (
                        bounds[1]
                        if bounds is not None
                        else (positions[chunk] + 1) // self.compress_ratio
                    )
                    if sparse_request:
                        with record_function_range(
                            "dsv41.prefill.indexer.sparse_logits"
                        ):
                            plan = _prefill_sparse_plan(
                                shared,
                                (
                                    b,
                                    chunk_index,
                                    stop - start,
                                    key_count,
                                    self.compress_ratio,
                                    candidate_size,
                                ),
                                candidates[output_rows],
                                visible,
                                key_count,
                                candidate_size,
                            )
                            logits = sparse_prefill_indexer.score(
                                q_fp4[output_rows],
                                q_sf[output_rows],
                                keys,
                                weights[output_rows],
                                plan,
                            )
                        with record_function_range("dsv41.prefill.indexer.deepselect"):
                            selected = prefill_deepselect.try_select_sparse_tokens(
                                logits, plan.end
                            )
                            mapped = sparse_prefill_indexer.remap(
                                selected,
                                plan,
                                logits=logits,
                                out=out[output_rows] if contiguous else None,
                            )
                            if not contiguous:
                                out[output_rows] = mapped
                        continue
                    if logical_candidates:
                        with record_function_range(
                            "dsv41.prefill.indexer.candidate_logits"
                        ):
                            plan = _prefill_sparse_plan(
                                shared,
                                (
                                    "logical",
                                    b,
                                    chunk_index,
                                    stop - start,
                                    key_count,
                                    self.compress_ratio,
                                    candidate_size,
                                ),
                                candidates[output_rows],
                                visible,
                                key_count,
                                candidate_size,
                            )
                            logits = sparse_prefill_indexer.score_logical(
                                q_fp4[output_rows],
                                q_sf[output_rows],
                                keys,
                                weights[output_rows],
                                plan,
                            )
                    elif fp8_indexer:
                        fp8_sparse = (
                            contiguous
                            and candidates is not None
                            and not publish_candidates
                            and candidate_source >= 0
                            and self.layer_id > candidate_source
                            and candidate_size == 8
                            and candidates.shape[1] * candidate_size < key_count
                            and candidates.shape[1] * candidate_size >= min(self.index_topk, key_count)
                            and (stop - start) <= sparse_prefill_indexer.MAX_CHUNK_ROWS
                            and sparse_prefill_indexer._plan_supported(
                                candidates[output_rows], visible, key_count, candidate_size, sm90=True
                            )
                        )
                        plan = (
                            _prefill_sparse_plan(
                                shared,
                                (
                                    "sm90_fp8",
                                    b,
                                    chunk_index,
                                    stop - start,
                                    key_count,
                                    self.compress_ratio,
                                    candidate_size,
                                ),
                                candidates[output_rows],
                                visible,
                                key_count,
                                candidate_size,
                            )
                            if fp8_sparse
                            else None
                        )
                        if plan is not None:
                            from ._v41_sm90_fp8_prefill import score_fp8_prefill_sparse

                            with record_function_range("dsv41.prefill.indexer.fp8_sparse_logits"):
                                logits = score_fp8_prefill_sparse(
                                    q_fp8[chunk], dense_weights[chunk], keys.quant, keys.scale, plan
                                )
                            k = min(self.index_topk, key_count)
                            sel_buf = torch.empty((logits.shape[0], k), dtype=torch.int32, device=logits.device)
                            sel = prefill_topk.try_select_tokens(
                                logits, plan.end, k, bounds=(plan.row_ks, plan.end), out=sel_buf, filter_finite=False
                            )
                            if sel is None:
                                from ._v41_grouped_prefill_score import _mask_tail_kernel

                                _mask_tail_kernel[(logits.shape[0],)](
                                    logits, plan.end, logits.shape[1], logits.stride(0), 256
                                )
                                scores, sel = logits.topk(k, dim=-1)
                                sel = torch.where(scores.isfinite(), sel, -1).int()
                                del scores
                            sparse_prefill_indexer.remap(
                                sel, plan, logits=logits, out=out[output_rows, :k]
                            )
                            del logits, sel
                            continue
                        with record_function_range("dsv41.prefill.indexer.fp8_dg_logits"):
                            logits = score_fp8_prefill_chunk(
                                q_fp8[chunk], dense_weights[chunk], keys, visible
                            )
                    elif fused_indexer:
                        with record_function_range(
                            "dsv41.prefill.indexer.fused_logits"
                        ):
                            logits = prefill_indexer.score_indexer_chunk(
                                q_fp4[chunk],
                                q_sf[chunk],
                                keys.quant,
                                keys.scale,
                                dense_weights[chunk],
                                visible,
                                return_bf16=return_bf16,
                                **({"bounds": bounds} if bounds is not None else {}),
                            )
                    else:
                        logits = torch.einsum(
                            "thd,kd->thk", q[chunk], keys.float()
                        ).relu_()
                        logits = (logits * weights[chunk, :, None]).sum(1)
                        ids = torch.arange(key_count, device=rows_input.device)
                        logits.masked_fill_(ids[None] >= visible[:, None], -torch.inf)
                    candidates = shared.get("candidates")
                    if candidates is not None and not logical_candidates:
                        if publish_candidates or (
                            candidate_source >= 0 and self.layer_id > candidate_source
                        ):
                            _apply_prefill_candidates(
                                shared,
                                logits,
                                visible,
                                output_rows,
                                candidate_size,
                                candidate_blocks,
                                publish_candidates,
                                mask_tail=logits.dtype == torch.bfloat16 or fp8_indexer,
                            )
                    k = min(self.index_topk, key_count)
                    target = out[output_rows, :k] if contiguous else None
                    selected = prefill_topk.try_select_tokens(
                        logits,
                        visible,
                        k,
                        bounds=bounds,
                        out=target,
                    )
                    if selected is None:
                        if logits.dtype == torch.bfloat16 or fp8_indexer:
                            from ._v41_grouped_prefill_score import _mask_tail_kernel

                            _mask_tail_kernel[(logits.shape[0],)](
                                logits, visible, logits.shape[1], logits.stride(0), 256
                            )
                        scores, selected = logits.topk(k, dim=-1)
                        selected = torch.where(scores.isfinite(), selected, -1).int()
                        del scores
                    if selected is not target:
                        out[output_rows, :k] = selected
                    # Same-stream consumers have been enqueued; release the
                    # score before allocating the next bounded chunk.
                    del logits, selected, target
        shared["topk"] = {self.layer_id: out}
        return out

    def _host_prefill_lengths(self, common) -> list | tuple:
        """Per-request new-token counts as host ints, without a GPU->CPU sync.

        Under CP the authoritative host copy already lives on
        ``CPContext.input_lengths_global_host`` (derived from the framework's
        CPU ``prefill_actual_input_lengths_cpu``); reading it avoids the
        stream-synchronizing ``.tolist()`` on the GPU tensor. Fall back to
        ``.tolist()`` only when that host copy is unavailable (non-CP warmup).
        """
        cp = common.cp_ctx
        if cp is not None and cp.input_lengths_global_host is not None:
            return cp.input_lengths_global_host
        t = common.cp_ctx.input_lengths_global if common.cp_on else common.input_lengths
        return t.detach().tolist()

    def _host_prefill_prefixes(self, common) -> list | tuple:
        """Per-request KV prefix lengths as host ints (no GPU->CPU sync)."""
        cp = common.cp_ctx
        if cp is not None and cp.prefix_lengths_host is not None:
            return cp.prefix_lengths_host
        return common.prefix_lengths.detach().tolist()

    def _prepare_swa_fresh_store(self, qkv, common):
        meta = common.swa_meta
        if (
            self.compress_ratio not in (1, 2)
            or self.swa_bounded_replay
            or not common.any_cont
            or not common.cp_on
            or getattr(common.cp_ctx, "swa_replay_start", None) is not None
            or getattr(common.cp_ctx, "swa_replay_starts_host", None) is not None
            or meta is None
            or meta.slot_mapping is None
            or meta.cache_slot_mapping is None
            or meta.cache_gather_lens is None
            or not self._swa_cp_byte_sliced()
        ):
            return None
        return getattr(self, "_swa_codec", swa_codec).prepare_fresh_store(
            qkv.kv_full,
            self._pool_raw_u8(SWA_KV),
            meta.slot_mapping,
            self._swa_entries_per_block(),
            common.cp_ctx.cp_rank,
            common.cp_ctx.cp_size,
            meta.slot_compaction,
            meta.slot_in_flat,
        )

    def _swa_prefill_workspace(self, qkv, common, *, fresh_store=None):
        """Return BF16 [request, prefix tail + new tokens] for sparse prefill."""
        from rtp_llm.models_py.modules.dsv41.cp import cp_swa_replay_starts

        lengths_host = self._host_prefill_lengths(common)
        if self.swa_bounded_replay:
            prefixes = self._host_prefill_prefixes(common)
            replay_starts = cp_swa_replay_starts(common.cp_ctx)
            if replay_starts is not None:
                sizes = [n - start for n, start in zip(lengths_host, replay_starts)]
                return prefill_kv_workspace.split_swa_rows(qkv.kv_full, sizes), [
                    p + s for p, s in zip(prefixes, replay_starts)
                ]
            # Non-compacted paths recompute the fresh suffix. They must never
            # consume decoder state from a previous request's approximate cache.
            # Native prefix matching leaves at least one complete SWA window.
            return (
                prefill_kv_workspace.split_swa_rows(qkv.kv_full, lengths_host),
                prefixes,
            )
        if not common.any_cont:
            return prefill_kv_workspace.split_swa_rows(qkv.kv_full, lengths_host), [
                0
            ] * len(lengths_host)
        buf = self._swa_prefill_concat(qkv, common, fresh_store=fresh_store)
        prefixes_host = self._host_prefill_prefixes(common)
        tails = [min(int(p), self.window_size - 1) for p in prefixes_host]
        packed_lengths = getattr(
            getattr(common, "swa_meta", None), "packed_row_lengths", None
        )
        if packed_lengths is not None:
            return prefill_kv_workspace.split_swa_rows(buf, packed_lengths), [
                int(p) - t for p, t in zip(prefixes_host, tails)
            ]
        row_stride, width_stride = buf.stride()[1:]
        base_offset, batch_stride = buf.storage_offset(), buf.stride(0)
        if buf.is_contiguous():
            return prefill_kv_workspace.split_swa_rows(
                buf.view(-1, buf.shape[2]),
                [tails[b] + int(lengths_host[b]) for b in range(common.batch_size)],
                row_starts=[b * buf.shape[1] for b in range(common.batch_size)],
            ), [int(p) - t for p, t in zip(prefixes_host, tails)]
        return [
            buf.as_strided(
                (tails[b] + int(lengths_host[b]), buf.shape[2]),
                (row_stride, width_stride),
                base_offset + b * batch_stride,
            )
            for b in range(common.batch_size)
        ], [int(p) - t for p, t in zip(prefixes_host, tails)]

    def _swa_prefill_concat(self, qkv, common, *, fresh_store=None):
        """Pack prefix tails and fresh BF16 rows before overwriting the SWA ring."""
        meta = common.swa_meta
        B, D = common.batch_size, self.head_dim
        row_offsets = getattr(meta, "packed_row_offsets", None)
        row_lengths = getattr(meta, "packed_row_lengths", None)
        shape = (sum(row_lengths), D) if row_lengths is not None else (B, meta.M, D)
        allocate = torch.empty if fresh_store is not None else torch.zeros
        buf = allocate(shape, dtype=torch.bfloat16, device=qkv.kv_full.device)
        if meta.prefix_len_max > 0:
            if self._swa_cp_byte_sliced():
                getattr(
                    self, "_swa_codec", swa_codec
                ).dequantize_and_gather_k_cache_slots_cp_byte_sliced(
                    out=buf,
                    k_cache_raw=self._pool_raw_u8(SWA_KV),
                    slot_mapping=meta.cache_slot_mapping,
                    gather_lens=meta.cache_gather_lens,
                    offset=0,
                    full_entries_per_block=self._swa_entries_per_block(),
                    cp_size=common.cp_ctx.cp_size,
                    cp_rank=common.cp_ctx.cp_rank,
                    compaction=meta.cache_compaction,
                    out_row_offsets=row_offsets,
                )
            else:
                getattr(
                    self, "_swa_codec", swa_codec
                ).dequantize_and_gather_k_cache_slots(
                    out=buf,
                    k_cache=self._pool_view_3d_fp8(SWA_KV),
                    slot_mapping=meta.cache_slot_mapping,
                    gather_lens=meta.cache_gather_lens,
                    offset=0,
                    out_row_offsets=row_offsets,
                )
        if fresh_store is not None:
            # Prefix reads finish first; all visible fresh rows are then stored
            # even when the SWA ring masks their cache slots. Padding is unused.
            fresh_store(buf)
        else:
            buf.view(-1, D).index_copy_(0, meta.slot_in_flat, qkv.kv_full)
        return buf

    def _prefill_chunk_meta(
        self, globals_by_req, swa, swa_starts, req_ids, device, *, common
    ):
        """Per-request chunk offsets for the sparse-prefill index build.

        ``offsets``/``ns``/``swstart`` are pure functions of the KV-source
        globals' shapes and of the SWA window shape, and both are fixed for a
        whole ``kv_source_layer_id`` group. Build batched metadata from the
        existing device lengths/prefixes, avoiding pageable host uploads even
        on the first layer of a group. ``_produce_global`` invalidates this
        cache whenever it republishes ``shared["global"]``.
        """
        shared = self._shared_attention
        cached = shared.get("prefill_chunk_meta")
        if cached is not None:
            return cached
        physical_offsets = None
        if isinstance(globals_by_req, prefill_kv_workspace.PreparedGlobalRows):
            workspace = globals_by_req.workspace
            # The consumer makes this same capacity/layout decision. CED can
            # shorten SWA without moving global KV or changing its aliases.
            if workspace.try_layout(swa) is not None:
                physical_offsets = workspace.device_offsets
        pool_bound = (
            min(len(globals_by_req), len(swa)) != 1
            and self._source_pool(self._global_region()) is not None
        )
        if pool_bound:
            from rtp_llm.models_py.modules.dsv41.cp import cp_swa_replay_starts

            from ._v41_prefill_metadata import try_chunk_metadata

            replay_starts = cp_swa_replay_starts(common.cp_ctx)
            replay_tokens = max(swa.sizes) if replay_starts is not None else 0
            meta = try_chunk_metadata(
                common.prefix_lengths,
                (
                    common.cp_ctx.input_lengths_global
                    if common.cp_on
                    else common.input_lengths
                ),
                req_ids,
                self.compress_ratio,
                self.window_size,
                self.swa_bounded_replay,
                replay_tokens=replay_tokens,
                physical_offsets=physical_offsets,
            )
            if meta is not None:
                shared["prefill_chunk_meta"] = meta
                return meta
        offsets, global_sizes = [], []
        offset = 0
        swa_sizes = (
            swa.sizes
            if isinstance(swa, prefill_kv_workspace.SwaRows)
            else tuple(sw.shape[0] for sw in swa)
        )
        for (g, _), swa_rows in zip(globals_by_req, swa_sizes):
            offsets.append(offset)
            global_sizes.append(g.shape[0])
            offset += g.shape[0] + swa_rows
        if physical_offsets is not None:
            offsets = workspace.global_starts
        if len(offsets) == 1:
            # Single-request prefill: ``req_ids`` is all zeros, so indexing a
            # one-element tensor by it is a pure broadcast. Use the host scalars
            # directly and skip the device tensors (and their H2D copy) entirely.
            meta = (offsets[0], global_sizes[0], swa_starts[0])
        else:
            if not pool_bound:
                # Pool-free warmup materializes only this chunk's closed
                # groups, so its shapes need not include prefix history.
                def device_values(values):
                    return torch.cat(
                        [
                            torch.full((1,), v, dtype=torch.long, device=device)
                            for v in values
                        ]
                    )

                offsets_d = device_values(offsets)
                sizes = device_values(global_sizes)
                starts_d = device_values(swa_starts)
            else:
                lengths = (
                    common.cp_ctx.input_lengths_global
                    if common.cp_on
                    else common.input_lengths
                ).long()
                prefixes = common.prefix_lengths.long()
                tails = (
                    torch.zeros_like(prefixes)
                    if self.swa_bounded_replay
                    else prefixes.clamp(max=self.window_size - 1)
                )
                sizes = (prefixes + lengths) // self.compress_ratio
                swa_lengths = (
                    lengths.clamp(max=replay_tokens) if replay_tokens else lengths
                )
                chunk_sizes = sizes + swa_lengths + tails
                offsets_d = (
                    chunk_sizes.cumsum(0) - chunk_sizes
                    if physical_offsets is None
                    else physical_offsets
                )
                starts_d = (
                    prefixes + lengths - swa_lengths
                    if replay_tokens
                    else prefixes - tails
                )
            meta = (
                offsets_d[req_ids, None],
                sizes[req_ids, None],
                starts_d[req_ids, None],
            )
        shared["prefill_chunk_meta"] = meta
        return meta

    def _forward_prefill(self, x, positions, shared_input_quant=None):
        prepared = self._prefill_produce(x, positions, shared_input_quant)
        return self._prefill_query(x, *prepared)

    def _prefill_produce(
        self, x, positions, shared_input_quant=None, *, l20_plan=None, l20_query_x=None
    ):
        """Finish all source writes and prefix snapshots in the original CP domain."""
        self._begin_forward()
        if self.swa_bounded_replay and self.layer_id == 21:
            # Drop L20 source-query metadata before the decoder consumers.
            self._shared_attention.pop("prefill_chunk_meta", None)
            self._shared_attention.pop("prefill_index_plan", None)
        common = self._prefill_common_setup(x, positions)
        if self.compress_ratio == 0:
            qkv = self._prefill_compute_qkv(
                x, common, shared_input_quant=shared_input_quant
            )
            # Read old SWA tails before the new rows wrap over their pool slots.
            swa_only_workspace = (
                self._swa_prefill_concat(qkv, common)
                if common.any_cont and self._kv_cache is not None
                else None
            )
            self._prefill_write_swa_fp8_paged(common, qkv.kv_full)
            return common, qkv, None, None, swa_only_workspace
        if not self.is_kv_source:
            qkv = self._prefill_compute_qkv(
                x, common, shared_input_quant=shared_input_quant
            )
            fresh_store = self._prepare_swa_fresh_store(qkv, common)
            swa, swa_starts = self._swa_prefill_workspace(
                qkv, common, fresh_store=fresh_store
            )
            if fresh_store is None:
                self._prefill_write_swa_fp8_paged(common, qkv.kv_full)
            return common, qkv, swa, swa_starts, None
        from contextlib import ExitStack

        with ExitStack() as resources:
            return self._prefill_produce_source(
                x,
                common,
                shared_input_quant,
                resources,
                l20_plan=l20_plan,
                l20_query_x=l20_query_x,
            )

    def _prefill_produce_source(
        self,
        x,
        common,
        shared_input_quant,
        resources,
        *,
        l20_plan=None,
        l20_query_x=None,
    ):
        previous_state = None
        projected_tiles = None
        source_cohorts = None
        stream_metadata = (
            common.cp_on
            and common.cp_ctx.kv_cache_sharded
            and prefill_global._enabled(x)
            and self._source_pool(self._global_region()) is not None
            and self._source_pool(INDEXER_KV) is not None
            and (self.compress_ratio == 1 or self._source_pool(CSA_STATE) is not None)
        )
        if common.cp_on:
            owner = self._owner()
            weights = (
                (owner.global_wkv, owner.global_wgate)
                if self.compress_ratio == 2
                else (owner.global_wkv,)
            )
            projected_row_bytes = (
                weights[0].shape[0] * len(weights) * (2 if len(weights) == 1 else 4)
            )
            source_cohorts = _prefill_x_cohort_plan(
                common.cp_ctx, projected_row_bytes=projected_row_bytes
            )
            projected_tiles = _prefill_projected_x_cohorts(
                x,
                common.cp_ctx,
                source_cohorts,
                weights,
                direct_map=stream_metadata,
                resources=resources,
            )
            resources.callback(projected_tiles.close)
        if (
            x.is_cuda
            and self.compress_ratio == 2
            and common.cp_on
            and common.cp_ctx.cp_size > 1
            and common.cp_ctx.kv_cache_sharded
            and self._source_pool(CSA_STATE) is not None
            and not prefill_stream_is_capturing()
        ):
            from rtp_llm.models_py.distributed import collective_torch
            from rtp_llm.models_py.distributed.collective_torch import Group
            from rtp_llm.models_py.modules.dsv41 import _cp_collectives

            from ._v41_cp_async import launch

            state_pool = self._source_pool(CSA_STATE)
            state_table = self._block_tables_by_type[CSA_STATE]

            def read_previous_state():
                previous = prefill_metadata.read_predecessor_states(
                    common.prefix_lengths,
                    state_table,
                    state_pool,
                    self._source_entries(CSA_STATE, state_pool),
                    require_pool_tokens_per_block(self._kv_cache, region=CSA_STATE),
                    common.cp_ctx.cp_size,
                    common.cp_ctx.cp_rank,
                )
                group = collective_torch._get_group(Group.TP)
                if _cp_collectives.try_all_reduce_sum_(previous, group):
                    return previous
                return self._gather_shards(previous)

            # Snapshot the old ring state before this layer can write it, while
            # QKV projection and SWA preparation proceed on the compute stream.
            with record_function_range("dsv41.prefill.state.async_start"):
                previous_state = launch(
                    x.device,
                    read_previous_state,
                    inputs=(
                        common.prefix_lengths,
                        state_pool,
                        state_table,
                    ),
                )
            # Forward's finally block joins this even if QKV preparation raises
            # before the compressor consumes the snapshot.
            self._shared_attention["prefill_state_ready"] = previous_state
        if l20_plan is None:
            query_common = common
            qkv = self._prefill_compute_qkv(
                x, query_common, shared_input_quant=shared_input_quant
            )
            # Read old SWA tails before writes can wrap over their pool slots.
            fresh_store = self._prepare_swa_fresh_store(qkv, query_common)
            swa, swa_starts = self._swa_prefill_workspace(
                qkv, query_common, fresh_store=fresh_store
            )
            if fresh_store is None:
                self._prefill_write_swa_fp8_paged(query_common, qkv.kv_full)
        else:
            # Full metadata still owns Main/Indexer writes and SWA slot IDs.
            # Project Q-A/SWA from the compact rows, just like later consumers.
            query_common = l20_plan.l20_query_metadata(common, self.freqs_cis)
            qkv = self._prefill_compute_qkv(l20_query_x, query_common)
            swa, swa_starts = self._swa_prefill_workspace(qkv, query_common)
            self._prefill_write_swa_fp8_paged(
                query_common._replace(swa_meta=common.swa_meta), qkv.kv_full
            )
        starts = common.prefix_lengths
        lengths = (
            common.cp_ctx.input_lengths_global if common.cp_on else common.input_lengths
        )
        starts = starts.long()
        rows = common.cp_ctx.seq_len_full if common.cp_on else x.shape[0]
        x_full = x
        if stream_metadata:
            pos_full = ids_full = None
        else:
            row_metadata = None
            if (
                common.cp_on
                and common.batch_size > 1
                and x.is_cuda
                and starts.is_contiguous()
                and lengths.is_contiguous()
            ):
                row_metadata = build_cp_full_prefill_positions(common.cp_ctx, x.device)[
                    :2
                ]
            if row_metadata is not None:
                pos_full, ids_full = row_metadata
                del row_metadata
            else:
                ids_full = torch.repeat_interleave(
                    torch.arange(common.batch_size, device=x.device),
                    lengths,
                    output_size=rows,
                )
                cu = torch.cat(
                    (
                        torch.zeros(1, device=x.device, dtype=torch.long),
                        lengths.cumsum(0),
                    )
                )
                pos_full = (
                    torch.arange(rows, device=x.device)
                    - cu[ids_full]
                    + starts[ids_full]
                )
        self._produce_global(
            x_full,
            pos_full,
            ids_full,
            starts,
            lengths,
            prefill=True,
            projected_tiles=projected_tiles,
            source_cohorts=source_cohorts,
            swa=swa,
            previous_state=previous_state,
        )
        del x_full
        return query_common, qkv, swa, swa_starts, None

    def _prefill_query(
        self,
        x,
        common,
        qkv,
        swa,
        swa_starts,
        swa_only_workspace=None,
        *,
        indexer_weights=None,
    ):
        """Consume query rows without regenerating or writing source KV."""
        qkv_qr_q = getattr(qkv, "qr_quantized", None)
        qkv_rows = qkv.qr.shape[0] if qkv.qr is not None else qkv_qr_q[0].shape[0]
        if not self.compress_ratio:
            if swa_only_workspace is not None:
                dispose_tensor(qkv.kv_full)
                meta = common.swa_meta
                return self._prefill_sparse_attention(
                    qkv,
                    common,
                    kv=swa_only_workspace.view(-1, 1, self.head_dim),
                    indices=meta.combined_indices,
                    topk_length=meta.combined_lens,
                    profile_name="dsv41.prefill.swa_concat.flash_mla",
                    out=self._prefill_output_buffer(x, qkv_rows),
                )
            out = self._prefill_sparse_attention(
                qkv,
                common,
                kv=qkv.kv_full.unsqueeze(1),
                indices=common.topk_idxs,
                topk_length=common.swa_meta.topk_length_kv_full,
                profile_name="dsv41.prefill.swa.flash_mla_kv_full",
                out=self._prefill_output_buffer(x, qkv_rows),
            )
            dispose_tensor(qkv.kv_full)
            return out
        positions = (
            common.cp_ctx.global_positions if common.cp_on else common.position_ids
        )
        req_ids = common.req_id_per_token
        cache = self._shared_attention.setdefault("prefill_meta_common", {})
        vectors = cache.get("query_vectors")
        if vectors is None or vectors[0] is not positions or vectors[1] is not req_ids:
            vectors = (positions, req_ids, positions.long(), req_ids.long())
            cache["query_vectors"] = vectors
        positions, req_ids = vectors[2:]
        select_kwargs = {}
        if indexer_weights is not None:
            select_kwargs["indexer_weights"] = indexer_weights
        if qkv_qr_q is not None:
            select_kwargs["qr_quantized"] = qkv_qr_q
        selected = self._select_indices(
            x,
            qkv.qr,
            positions,
            req_ids,
            request_row_slices=getattr(common, "request_row_slices", None),
            **select_kwargs,
        )
        pending = self._shared_attention.pop("prefill_pool_ready", None)
        if pending is not None:
            # Short prompts and shared selections skip scoring, but attention
            # still consumes global KV. Keep their dependency at that boundary.
            with record_function_range("dsv41.prefill.pool.wait"):
                pending.wait()
        globals_by_req = self._shared_attention["global"][self.kv_source_layer_id]
        device = indexer_weights.device if x is None else x.device
        offsets, ns, swstart = self._prefill_chunk_meta(
            globals_by_req, swa, swa_starts, req_ids, device, common=common
        )
        # Cross-layer index plan cache: within one index-source group every
        # layer consumes the same ``selected`` tensor against the same
        # per-forward positions / chunk offsets / SWA starts, so the sparse
        # gather indices and row lengths are bit-identical across the group.
        # Build once per group (keyed by the selected tensor's identity) and
        # reuse — the argsort/cat/pad chain drops from once per layer to once
        # per group. Dropped with the rest of the per-forward shared state in
        # ``_begin_forward``.
        plan = self._shared_attention.get("prefill_index_plan")
        if plan is not None and plan[0] is selected:
            indices, lens = plan[1], plan[2]
        else:
            replay = None
            replay_starts = self._shared_attention.get("ced_l20_swa_replay_starts")
            if replay_starts is not None:
                # Keep the full workspace's physical origin. The fused plan
                # derives each logical boundary from device-resident lengths.
                if len(replay_starts) == 1:
                    replay = swa_starts[0] + replay_starts[0]
                else:
                    lengths = (
                        common.cp_ctx.input_lengths_global
                        if common.cp_on
                        else common.input_lengths
                    )
                    retained = max(
                        n - start
                        for n, start in zip(
                            self._host_prefill_lengths(common), replay_starts
                        )
                    )
                    replay = (req_ids, lengths, retained)
            fused_plan = prefill_index_plan.try_build_index_plan(
                selected,
                positions,
                offsets,
                ns,
                swstart,
                self.window_size,
                swa_replay=replay,
            )
            if fused_plan is not None:
                indices, lens = fused_plan
            elif getattr(self, "_use_v4_kv_cache", False):
                indices, lens = prefill_index_plan.build_index_plan_eager(
                    selected, positions, offsets, ns, swstart, self.window_size
                )
            else:
                swpos = (
                    positions[:, None]
                    - self.window_size
                    + 1
                    + torch.arange(self.window_size, device=device)[None]
                )
                visible = swpos >= swstart
                if replay is not None:
                    replay_start = replay
                    if isinstance(replay, tuple):
                        requests, lengths, retained = replay
                        replay_start = swstart + (
                            lengths[requests, None] - retained
                        ).clamp_min_(0)
                    visible &= (positions[:, None] < replay_start) | (
                        swpos >= replay_start
                    )
                swidx = torch.where(visible, offsets + ns + swpos - swstart, -1)
                ordered = selected.sort(dim=-1).values
                global_idx = torch.where(ordered >= 0, offsets + ordered, -1)
                indices = torch.cat((global_idx, swidx), -1).int()
                # FlashMLA's length bounds count a compact valid prefix.
                indices = indices.gather(
                    1, torch.argsort(indices < 0, dim=-1, stable=True)
                )
                lens = (indices >= 0).sum(-1).int()
                if indices.shape[1] % 64:
                    indices = F.pad(indices, (0, 64 - indices.shape[1] % 64), value=-1)
            self._shared_attention["prefill_index_plan"] = (selected, indices, lens)
        return self._prefill_sparse_attention(
            qkv,
            common,
            kv=prefill_kv_workspace.combine_kv(
                self._shared_attention, globals_by_req, swa
            ).unsqueeze(1),
            indices=indices,
            topk_length=lens,
            profile_name="dsv41.prefill.shared_global",
            out=self._prefill_output_buffer(x, qkv_rows),
        )

    def _produce_global_decode(self, x, positions, req_ids, starts, *, projected=None):
        """Fixed-shape global writes and index reads, safe for CUDA graphs."""
        from rtp_llm.models_py.modules.dsv41.fp8._v41_fp4_triton import (
            dequantize_indexer_k_fp4,
            quantize_and_insert_k_cache_fp4,
            quantize_indexer_k_fp4,
        )
        from rtp_llm.models_py.modules.dsv41.fp8.compressor import (
            _linear_bf16_bf16_fp32,
        )

        B, S, _ = x.shape
        from rtp_llm.models_py.modules.dsv41.fp8._v41_decode_global import (
            try_produce_global,
        )

        input_lengths = self._shared_attention.get("decode_input_lengths")
        ends = None
        if not try_produce_global(
            self,
            x,
            positions,
            req_ids,
            starts,
            projected=projected,
            input_lengths=input_lengths,
        ):
            flat = x.reshape(B * S, -1)
            values = _linear_bf16_bf16_fp32(flat, self.global_wkv)
            if self.compress_ratio == 2:
                scores = _linear_bf16_bf16_fp32(flat, self.global_wgate)
                previous = self._read_state(
                    (starts - 1).clamp_min(0), torch.arange(B, device=x.device)
                )
                first = (
                    torch.arange(B * S, device=x.device) % S == 0
                    if input_lengths is None
                    else positions == starts[req_ids]
                )[:, None]
                value_prev = torch.where(
                    first, previous[req_ids, : self.head_dim], values.roll(1, 0)
                )
                score_prev = torch.where(
                    first, previous[req_ids, self.head_dim :], scores.roll(1, 0)
                )
                latent = compress_pairs(
                    torch.stack((value_prev, values), 1),
                    torch.stack((score_prev, scores), 1),
                    self.global_norm,
                    self.eps,
                )
                ends = starts + (S if input_lengths is None else input_lengths)
                slots = self._slots(CSA_STATE, positions, req_ids, state_end=ends)
                state_rows = torch.cat((values, scores), -1)
                # Slot zero is the allocator's unallocated sentinel; invalid rows
                # may overwrite it, but no live request ever reads that slot.
                self._source_pool(CSA_STATE).index_copy_(
                    0,
                    slots.clamp_min(0),
                    torch.where((slots >= 0)[:, None], state_rows, 0.0),
                )
            else:
                latent = rms_norm(values, self.global_norm, self.eps).to(torch.bfloat16)
            freqs = self.freqs_cis[
                (positions // self.compress_ratio) * self.compress_ratio
            ]
            global_keys = rope_only(latent.clone(), freqs, self.rope_head_dim)
            index_keys = rope_only(
                rms_norm(F.linear(latent, self.index_wk), self.index_k_norm, self.eps),
                freqs,
                self.rope_head_dim,
            )
            writer = (
                self._swa_codec.quantize_and_insert_k_cache
                if getattr(self, "_use_v4_kv_cache", False)
                else quantize_and_insert_k_cache_fp4
            )
            writer(
                global_keys.contiguous(),
                self._source_pool(self._global_region()),
                self._slots(self._global_region(), positions, req_ids),
            )
            index_pool = self._source_pool(INDEXER_KV)
            if self._indexer_mode == "fp8_dg":
                from ._indexer_quant_triton import quantize_indexer_k
                from ._v41_sm90_fp8_indexer_cache import dg_pages

                quantize_indexer_k(
                    index_keys.contiguous(),
                    self._slots(INDEXER_KV, positions, req_ids),
                    dg_pages(index_pool),
                )
            else:
                quantize_indexer_k_fp4(
                    index_keys.contiguous(),
                    self._slots(INDEXER_KV, positions, req_ids),
                    index_pool,
                )
        index_pool = self._source_pool(INDEXER_KV)
        capacity = self._rope_max_seq_len // self.compress_ratio
        from rtp_llm.models_py.modules.dsv41.fp8 import (
            _v41_decode_indexer as decode_indexer,
        )

        cp = self._cp_ctx
        sharded = cp is not None and cp.cp_size > 1 and cp.kv_cache_sharded
        table = self._block_tables_by_type[INDEXER_KV][:B]
        raw_tpb = require_pool_tokens_per_block(
            self._kv_cache,
            region=indexer_region_for_ratio(self._kv_cache, self.compress_ratio),
        )
        logical_entries = raw_tpb // self.compress_ratio
        if (
            self._indexer_mode == "fp8_dg"
            and not sharded
            and index_pool.is_contiguous()
            and logical_entries == index_pool.shape[1]
            and torch.cuda.get_device_capability(x.device) == (9, 0)
        ):
            from ._indexer_score import has_fp8_fp4_paged_mqa_logits
            from ._v41_sm90_fp8_indexer_cache import (
                dg_block_table, dg_pages, initialize_zero_page,
            )

            if not has_fp8_fp4_paged_mqa_logits():
                raise RuntimeError("FP8 primary indexer requires DeepGEMM paged MQA logits")

            pages = dg_pages(index_pool)
            zero_page_marker = (
                id(self._kv_cache), pages.untyped_storage()._cdata,
            )
            if getattr(self, "_fp8_zero_page_marker", None) != zero_page_marker:
                initialize_zero_page(pages)
                self._fp8_zero_page_marker = zero_page_marker
            dg_table = dg_block_table(table, index_pool)
            table_capacity = dg_table.shape[1] * pages.shape[1]
            if table_capacity == 0:
                raise ValueError("FP8 indexer requires a nonempty DeepGEMM page table")
            # Eager batches carry only their allocated pages. Graph buckets
            # generally provide a table padded to the configured model limit.
            if table_capacity < capacity:
                torch._assert_async(
                    torch.all((positions + 1) // self.compress_ratio <= table_capacity),
                    "FP8 indexer visible context exceeds DeepGEMM page table",
                )
                capacity = table_capacity
            self._shared_attention["global"] = {
                self.layer_id: decode_indexer.DecodeIndexerKeys(
                    pages, dg_table, capacity, pages.shape[1]
                )
            }
            return
        if (
            not sharded
            and raw_tpb % self.compress_ratio == 0
            and index_pool.is_contiguous()
            and logical_entries in (index_pool.shape[1], index_pool.shape[1] // 2)
            and capacity <= table.shape[1] * logical_entries
            and decode_indexer.is_supported(
                x.device, index_pool.shape[1], self.index_n_heads, self.index_head_dim
            )
        ):
            # Read the owning pool directly. Compact pages have one physical
            # row per logical entry; the legacy half-page layout stays valid.
            self._shared_attention["global"] = {
                self.layer_id: decode_indexer.DecodeIndexerKeys(
                    index_pool, table, capacity, logical_entries
                )
            }
            return
        # The fused producer and paged indexer need no end-position tensor.
        # Materialize it only for the dense-key fallback below.
        if ends is None:
            ends = starts + (S if input_lengths is None else input_lengths)
        ids = torch.arange(capacity, device=x.device, dtype=torch.long).expand(B, -1)
        read_positions = (ids + 1) * self.compress_ratio - 1
        read_req = torch.arange(B, device=x.device)[:, None].expand_as(ids)
        slots = self._slots(
            INDEXER_KV, read_positions.reshape(-1), read_req.reshape(-1)
        ).view(B, capacity)
        slots = torch.where(ids < (ends // self.compress_ratio)[:, None], slots, -1)
        if self._indexer_mode == "fp8_dg":
            from ._indexer_quant_triton import dequantize_indexer_k
            from ._v41_sm90_fp8_indexer_cache import dg_pages

            decoded = dequantize_indexer_k(
                dg_pages(index_pool), slots.reshape(-1), out_dtype=torch.bfloat16
            )
        else:
            decoded = dequantize_indexer_k_fp4(index_pool, slots.reshape(-1))
        keys = decoded.view(
            B, capacity, self.index_head_dim
        )
        self._shared_attention["global"] = {self.layer_id: keys}

    def _prepare_indexer_query_decode(
        self,
        x,
        qr,
        positions,
        qr_quantized=None,
        index_q=None,
        head_weights=None,
        index_prepared=None,
        *,
        overlap=None,
    ):
        """Prepare query-only work before waiting for the current layer's keys."""
        if not self.is_index_source:
            return None
        from rtp_llm.models_py.modules.dsv41.fp8 import (
            _v41_decode_indexer as decode_indexer,
        )
        from rtp_llm.models_py.modules.dsv41.utils import V41MXFP8Linear

        B, S, _ = x.shape
        T = B * S
        keys = self._shared_attention["global"][self.kv_source_layer_id]
        paged = getattr(self, "_indexer_mode", "fp4") != "fp8_dg" and isinstance(
            keys, decode_indexer.DecodeIndexerKeys
        ) and (
            decode_indexer.is_supported(
                x.device, keys.pool.shape[1], self.index_n_heads, self.index_head_dim
            )
        )
        if index_prepared is not None and paged:
            # Our QB epilogue already produced RoPE/FP4 and scaled weights.
            # Keep the upstream query contract without repeating those kernels.
            if overlap is not None:
                weights = overlap.weights
            else:
                weights = (
                    F.linear(x.reshape(T, -1), self.index_weights)
                    if head_weights is None
                    else head_weights
                )
            return None, weights, index_prepared
        if index_q is None and paged and self.rope_head_dim == 64 and overlap is None:
            from rtp_llm.models_py.modules.dsv41._v41_query_quant import (
                try_project_indexer_q,
            )

            pair = try_project_indexer_q(
                self.index_wq, qr, self.freqs_cis, positions, qr_quantized
            )
            if pair is not None:
                weights = (
                    F.linear(x.reshape(T, -1), self.index_weights)
                    if head_weights is None
                    else head_weights
                )
                scaled = torch.empty_like(weights, dtype=torch.bfloat16)
                torch.mul(
                    weights,
                    (self.index_head_dim * self.index_n_heads) ** -0.5,
                    out=scaled,
                )
                payload, scales = pair
                return (
                    None,
                    weights,
                    (
                        payload.view(
                            B, S, self.index_n_heads, self.index_head_dim // 2
                        ),
                        scales.view(B, S, self.index_n_heads),
                        scaled.view(B, S, self.index_n_heads),
                    ),
                )
        if index_q is None:
            index_q = (
                self.index_wq.forward_quantized(*qr_quantized)
                if qr_quantized is not None
                and isinstance(self.index_wq, V41MXFP8Linear)
                else self._lin(self.index_wq, qr.reshape(T, -1))
            )
        q = index_q.view(T, self.index_n_heads, self.index_head_dim)
        if overlap is not None:
            weights = overlap.weights
        else:
            weights = (
                F.linear(x.reshape(T, -1), self.index_weights)
                if head_weights is None
                else head_weights
            )
        prepared = None
        if paged:
            prepared = decode_indexer.prepare_indexer_q_and_weights(
                q.view(B, S, self.index_n_heads, self.index_head_dim),
                weights.view(B, S, self.index_n_heads),
                self.freqs_cis,
                positions.reshape(T),
                self.rope_head_dim,
                weights_out_dtype=torch.bfloat16,
            )
        return q, weights, prepared

    def _select_indices_decode(
        self,
        x,
        qr,
        positions,
        qr_quantized=None,
        index_q=None,
        head_weights=None,
        index_prepared=None,
        *,
        prepared_query=None,
        overlap=None,
        slot_plan=None,
    ):
        """Capture-static index scoring with device-side causal/candidate masks."""
        shared = self._shared_attention
        if not self.is_index_source:
            return shared["topk"][self.index_source_layer_id]
        B, S, _ = x.shape
        T = B * S
        keys = shared["global"][self.kv_source_layer_id]
        from rtp_llm.models_py.modules.dsv41.fp8 import (
            _v41_decode_indexer as decode_indexer,
        )
        from rtp_llm.models_py.modules.dsv41.fp8.indexer import _run_topk_v3

        paged = isinstance(keys, decode_indexer.DecodeIndexerKeys)
        fp8_score_bundle = None
        capacity = keys.capacity if paged else keys.shape[1]
        if paged and self._indexer_mode == "fp8_dg" and capacity < self.index_topk:
            # The batched scorer requires at least K columns. The existing
            # short-row contract publishes every visible logical index in
            # order, even when some pages are not allocated.
            visible = ((positions.reshape(T) + 1) // self.compress_ratio).clamp(
                0, capacity
            )
            columns = torch.arange(self.index_topk, dtype=torch.int32, device=x.device)
            output = torch.where(columns < visible[:, None], columns, -1)
            if self.layer_id == int(
                self.v41_config.get("candidate_source_layer_id", -1)
            ):
                shared["candidates"] = None
                shared.pop("candidate_mask", None)
            shared["topk"] = {self.layer_id: output}
            return output
        if prepared_query is None:
            prepared_query = AttentionV41FP8._prepare_indexer_query_decode(
                self,
                x,
                qr,
                positions,
                qr_quantized,
                index_q,
                head_weights,
                index_prepared,
                overlap=overlap,
            )
        q, weights, prepared = prepared_query
        if q is not None:
            q = q.view(B, S, self.index_n_heads, self.index_head_dim)
        indexer_metadata = None if overlap is None else overlap.metadata
        if (
            overlap is None
            and paged
            and self._indexer_mode != "fp8_dg"
            and self.layer_id == self.kv_source_layer_id
            and (self.index_n_heads, self.index_head_dim) == (32, 128)
        ):
            indexer_metadata = decode_indexer.get_decode_metadata(
                shared,
                keys,
                positions,
                batch_size=B,
                query_len=S,
                compress_ratio=self.compress_ratio,
                request_ids=shared.get("decode_packed_request_ids"),
            )
        config = self.v41_config
        candidate_source = int(config.get("candidate_source_layer_id", -1))
        candidate_blocks = int(config.get("candidate_topk_blocks", 0))
        candidate_size = int(config.get("candidate_block_size", 0))
        candidates = shared.get("candidates")
        if self.layer_id > candidate_source and "decode_sparse_plan_ready" in shared:
            # The planner owns the candidate writes until the next indexer.
            # Dense fallback consumers also need the producer to have joined.
            from .decode.sparse_plan_overlap import wait_plan

            wait_plan(shared)
        if (
            getattr(self, "decode_sparse_mqa", False)
            and paged
            and self._indexer_mode != "fp8_dg"
            and candidates is not None
            and self.layer_id > candidate_source
            and self.kv_source_layer_id == candidate_source
        ):
            from . import _v41_sparse_decode as sparse_decode

            if (
                self.compress_ratio == 1
                and candidate_size == 8
                and self.index_topk == 512
                and self.index_n_heads == 32
                and self.index_head_dim == 128
                and keys.pool.shape[1] == 128
                and keys.logical_entries_per_block == 128
                and sparse_decode.is_supported(candidates)
            ):
                plan = shared.get("decode_sparse_plan")
                if plan is None:
                    with record_function_range("dsv41.decode.sparse_mqa_plan"):
                        plan = sparse_decode.make_plan(
                            candidates,
                            # This branch requires ratio=1. Reused plans already
                            # own the lengths; do not launch per-layer add/div.
                            positions + 1,
                            keys.block_table,
                            query_len=S,
                            candidate_mask=shared.get("candidate_mask"),
                            valid_requests=shared.get("decode_valid_requests"),
                            request_ids=shared.get("decode_packed_request_ids"),
                        )
                    shared["decode_sparse_plan"] = plan
                with record_function_range("dsv41.decode.sparse_mqa_select"):
                    output = sparse_decode.select_decode(
                        q,
                        weights.view(B, S, self.index_n_heads),
                        self.freqs_cis,
                        positions.reshape(T),
                        keys.pool,
                        plan,
                        rope_head_dim=self.rope_head_dim,
                        prepared_query=prepared,
                        **({"slot_plan": slot_plan} if slot_plan is not None else {}),
                    )
                shared["topk"] = {self.layer_id: output}
                return output
        # The general scorer still needs causal lengths in compressed units.
        visible_per_token = (
            indexer_metadata.lengths
            if indexer_metadata is not None
            else (positions + 1) // self.compress_ratio
        )
        if paged:
            # FullDecodeWork joins its producer before entering selection.
            # Candidate consumers may avoid noncandidate dot products while
            # retaining logical-width logits and the original exact TopK.
            score_candidate_source = int(
                self.v41_config.get("candidate_source_layer_id", -1)
            )
            score_candidates = (
                shared.get("candidates")
                if score_candidate_source >= 0
                and self.layer_id > score_candidate_source
                and int(self.v41_config.get("candidate_block_size", 0)) == 8
                else None
            )
            all_logits = decode_indexer.score_decode_indexer(
                q,
                weights.view(B, S, self.index_n_heads),
                self.freqs_cis,
                keys.pool,
                keys.block_table,
                visible_per_token.view(B, S),
                max_ctx_len=capacity,
                rope_head_dim=self.rope_head_dim,
                logical_entries_per_block=keys.logical_entries_per_block,
                positions=positions.reshape(T),
                preserve_score_dtype=True,
                pad_invisible=False,
                metadata=indexer_metadata,
                prepared_query=prepared,
                request_ids=shared.get("decode_packed_request_ids"),
                candidate_blocks=score_candidates,
                min_compact_ctx=self.index_topk,
            )
            if self._indexer_mode == "fp8_dg":
                from ._v41_sm90_fp8_indexer_score import PagedFP8Scores

                if not isinstance(all_logits, PagedFP8Scores):
                    raise RuntimeError("FP8 DeepGEMM indexer did not return score metadata")
                fp8_score_bundle = all_logits
                all_logits = fp8_score_bundle.logits
        else:
            weights = (
                weights.float() * (self.index_head_dim * self.index_n_heads) ** -0.5
            )
            freqs = self.freqs_cis[positions]
            q = fp4_roundtrip(
                rope_only(
                    q.view(T, self.index_n_heads, self.index_head_dim),
                    freqs,
                    self.rope_head_dim,
                )
            )
        publish = (
            self.layer_id == candidate_source
            and candidate_blocks > 0
            and candidate_size > 0
        )
        use_candidates = (
            candidate_size > 0
            and (capacity + candidate_size - 1) // candidate_size > candidate_blocks
        )
        if publish:
            shared.pop("candidate_mask", None)
            candidate_rows = (
                all_logits.shape[0] if fp8_score_bundle is not None else T
            )
            shared["candidates"] = (
                torch.empty(candidate_rows, candidate_blocks, dtype=torch.int32, device=x.device)
                if use_candidates
                else None
            )
        visible_i32 = visible_per_token.to(torch.int32)
        topk_visible = (
            fp8_score_bundle.lengths if fp8_score_bundle is not None
            else visible_i32.reshape(-1)
        )
        if paged:
            from rtp_llm.models_py.modules.dsv41.fp8 import (
                _v41_decode_topk as decode_topk,
            )

            candidates = shared.get("candidates")
            cached_mask = shared.get("candidate_mask")
            compatible_mask = (
                candidate_size > 0
                and cached_mask is not None
                and cached_mask[0] is candidates
                and cached_mask[2] == candidate_size
                and (
                    (
                        cached_mask[1] is None
                        and len(cached_mask) == 4
                        and cached_mask[3] == "sorted_prefix"
                        and candidates.shape[0] == T
                    )
                    or (
                        cached_mask[1] is not None
                        and cached_mask[1].shape
                        == (
                            all_logits.shape[0] if fp8_score_bundle is not None else T,
                            (capacity + candidate_size - 1) // candidate_size,
                        )
                    )
                )
                and (fp8_score_bundle is None or (len(cached_mask) == 4 and cached_mask[1] is not None))
            )
            if decode_topk.is_supported(all_logits, topk_visible, self.index_topk) and (
                candidates is None or publish or compatible_mask
            ):
                # DeepGEMM already returned rows for all B*S tokens. Keep the
                # selection batched instead of launching once per request.
                output = None
                token_options = (
                    {"slot_plan": slot_plan}
                    if slot_plan is not None and fp8_score_bundle is None
                    else {}
                )
                if candidates is not None:
                    if publish:
                        if fp8_score_bundle is not None:
                            candidates, flags = decode_topk.select_candidates(
                                all_logits, topk_visible, candidate_size, candidate_blocks,
                                bounded_flags=True,
                            )
                            shared["candidates"] = candidates
                            shared["candidate_mask"] = (candidates, flags, candidate_size, topk_visible)
                        else:
                            if overlap is not None:
                                # Token top-k stays on the main replay path;
                                # candidate selection and planning share the aux stream.
                                overlap.fork()
                                output = decode_topk.select_tokens(
                                    all_logits,
                                    visible_i32,
                                    self.index_topk,
                                    **token_options,
                                )
                            select_candidates = (
                                decode_topk.select_candidates
                                if overlap is None
                                else overlap.select_candidates
                            )
                            complete_prefix = candidate_size == 8 and candidate_blocks in (
                                512,
                                1024,
                                2048,
                            )
                            candidates, flags = select_candidates(
                                all_logits,
                                visible_i32,
                                candidate_size,
                                candidate_blocks,
                                **(
                                    {"complete": True, "build_flags": False}
                                    if complete_prefix
                                    else {}
                                ),
                            )
                            shared["candidates"] = candidates
                            shared["candidate_mask"] = (
                                (candidates, flags, candidate_size, "sorted_prefix")
                                if complete_prefix
                                else (candidates, flags, candidate_size)
                            )
                            from .decode.sparse_plan_overlap import start_plan

                            # Reuse the source's int32 lengths; plan/metadata need
                            # no data produced by the later reindex layer.
                            plan_work = start_plan(
                                self,
                                keys,
                                visible_i32,
                                query_len=S,
                                producer_stream=(
                                    None if overlap is None else overlap.auxiliary
                                ),
                                stream=None if overlap is None else overlap.auxiliary,
                            )
                            if plan_work is not None and overlap is not None:
                                overlap.handoff_candidates(plan_work)
                    elif candidate_source >= 0 and self.layer_id > candidate_source:
                        if fp8_score_bundle is not None and fp8_score_bundle.compact_pages is not None:
                            pass
                        else:
                            if cached_mask[1] is None:
                                # Sparse consumers never need a bitmap. A dense
                                # fallback builds it once per forward, after the
                                # FULL producer's stream join; replay reruns writes.
                                flags = decode_topk.build_candidate_flags(
                                    candidates, capacity, candidate_size
                                )
                                cached_mask = (
                                    candidates,
                                    flags,
                                    candidate_size,
                                    "sorted_prefix",
                                )
                                shared["candidate_mask"] = cached_mask
                            decode_topk.mask_candidates(
                                all_logits, cached_mask[1], candidate_size,
                                lengths=topk_visible if fp8_score_bundle is not None else None,
                                flag_lengths=cached_mask[3] if fp8_score_bundle is not None else None,
                            )
                if output is None:
                    output = decode_topk.select_tokens(
                        all_logits, topk_visible, self.index_topk, **token_options
                    )
                if fp8_score_bundle is not None:
                    output = fp8_score_bundle.compact_selected(output)
                shared["topk"] = {self.layer_id: output}
                return output
            if fp8_score_bundle is not None:
                raise RuntimeError("FP8 DeepGEMM indexer requires bounded batched TopK")
            # The batched chain above reads only length-bounded columns, so
            # scoring elided the -inf padding. The per-request fallback below
            # can run torch.topk over full rows; restore the padding before
            # falling into it. Aten-only, so this stays CUDA-graph-capture
            # safe without JIT-compiling a new kernel in the fallback.
            if all_logits is not None:
                all_logits.masked_fill_(
                    torch.arange(all_logits.shape[1], device=x.device)[None]
                    >= visible_i32.reshape(T, 1),
                    -torch.inf,
                )
        output = torch.full(
            (T, self.index_topk), -1, dtype=torch.int32, device=x.device
        )
        columns = None if paged else torch.arange(capacity, device=x.device)
        for b in range(B):
            for start in range(b * S, (b + 1) * S, 16):
                end = min(start + 16, (b + 1) * S)
                if paged:
                    logits = all_logits[start:end]
                else:
                    request_ids = shared.get("decode_packed_request_ids")
                    if request_ids is None:
                        logits = torch.einsum(
                            "thd,kd->thk", q[start:end], keys[b]
                        ).relu_()
                    else:
                        query_keys = keys.index_select(0, request_ids[start:end].long())
                        logits = torch.einsum(
                            "thd,tkd->thk", q[start:end], query_keys
                        ).relu_()
                    logits = (logits * weights[start:end, :, None]).sum(1)
                visible = visible_per_token[start:end]
                if not paged:
                    logits.masked_fill_(columns[None] >= visible[:, None], -torch.inf)
                candidates = shared.get("candidates")
                if candidates is not None:
                    if publish:
                        candidates[start:end] = select_candidate_blocks(
                            logits, visible, candidate_size, candidate_blocks
                        )
                    elif candidate_source >= 0 and self.layer_id > candidate_source:
                        mask_candidate_logits(
                            logits, candidates[start:end], candidate_size
                        )
                count = min(self.index_topk, capacity)
                # Radix-select TopK (the shared V4 indexer kernel) serves the
                # production paged decode shape; the per-row lengths subsume
                # the -inf/isfinite masking. Output order is unspecified (the
                # op contract); the branch below pins short rows ascending.
                if not (
                    paged
                    and logits.is_cuda
                    and count == self.index_topk
                    and _run_topk_v3(
                        logits,
                        visible_i32[start:end],
                        output[start:end],
                        count,
                        capacity,
                    )
                ):
                    scores, selected = logits.topk(count, dim=-1)
                    selected = torch.where(scores.isfinite(), selected, -1)
                    output[start:end, :count] = selected.int()
                # Preserve the short-context ascending-order shortcut without
                # a CPU branch; it also avoids unstable ties between zero keys.
                dense = torch.arange(count, device=x.device)[None].expand(
                    end - start, -1
                )
                dense = torch.where(dense < visible[:, None], dense, -1)
                output[start:end, :count] = torch.where(
                    (visible <= self.index_topk)[:, None],
                    dense,
                    output[start:end, :count],
                )
        if paged and publish:
            from .decode.sparse_plan_overlap import start_plan

            start_plan(self, keys, visible_i32, query_len=S)
        shared["topk"] = {self.layer_id: output}
        return output

    def _decode_slot_plan(self, req):
        from . import _v41_decode_topk

        if not self.is_index_source:
            return None
        cp = self._cp_ctx
        if cp is not None and cp.cp_size > 1 and cp.kv_cache_sharded:
            return None
        region = self._global_region()
        raw_tpb = require_pool_tokens_per_block(self._kv_cache, region=region)
        if raw_tpb % self.compress_ratio:
            return None
        return _v41_decode_topk.make_slot_plan(
            req,
            self._block_tables_by_type[region],
            entries=self._source_pool(region).shape[1],
            logical_entries=raw_tpb // self.compress_ratio,
        )

    def _decode_global_slots(self, selected, req, *, slots=None):
        """Translate compressed indices without materializing token positions."""
        region = self._global_region()
        pool = self._source_pool(region)
        table = self._block_tables_by_type[region]
        raw_tpb = require_pool_tokens_per_block(self._kv_cache, region=region)
        logical_entries = raw_tpb // self.compress_ratio
        cp = self._cp_ctx
        sharded = cp is not None and cp.cp_size > 1 and cp.kv_cache_sharded
        if (
            selected.is_cuda
            and selected.dtype == torch.int32
            and req.dtype == torch.int32
            and table.dtype == torch.int32
            and selected.shape[1] > 0
            and not sharded
            and raw_tpb % self.compress_ratio == 0
            and pool.shape[1] == logical_entries
        ):
            from rtp_llm.models_py.modules.dsv4.fp8.decode.paged_topk_translator import (
                translate_local_to_global_slots,
            )

            shared = getattr(self, "_shared_attention", None)
            reuse = (
                shared is not None
                and shared.get("topk", {}).get(
                    getattr(self, "index_source_layer_id", None)
                )
                is selected
            )
            if reuse:
                layout = (
                    self.index_source_layer_id,
                    self.kv_source_layer_id,
                    region,
                    self.compress_ratio,
                    logical_entries,
                    pool.data_ptr(),
                    pool.shape,
                    pool.stride(),
                    table.data_ptr(),
                    table.shape,
                    table.stride(),
                    req.data_ptr(),
                    req.shape,
                    req.stride(),
                    selected.shape,
                    selected.stride(),
                    torch.cuda.current_stream(selected.device).cuda_stream,
                )
                cached = shared.get("decode_global_slots")
                if (
                    slots is None
                    and cached is not None
                    and cached[0] is selected
                    and cached[1] == layout
                ):
                    return cached[2]
            if slots is None:
                slots = translate_local_to_global_slots(
                    req,
                    table,
                    selected,
                    entries_per_block=pool.shape[1],
                    tokens_per_block_for_block_table=logical_entries,
                )
            if reuse:
                # Capture records one producer per mapping; every replay still
                # refreshes its output. Retain inputs until the forward ends.
                shared["decode_global_slots"] = (
                    selected,
                    layout,
                    slots,
                    (pool, table, req),
                )
            return slots
        slots = self._slots(
            region,
            (selected.long().clamp_min(0) + 1).reshape(-1) * self.compress_ratio - 1,
            req[:, None].expand_as(selected).reshape(-1),
        ).reshape_as(selected)
        slots.masked_fill_(selected < 0, -1)
        return slots.int()

    _supports_engram_lookup_schedule = True

    def forward_decode(
        self, x, attn_metadata, kv_cache=None, *, shared_input_quant=None
    ):
        hook = getattr(self, "_engram_lookup_schedule", None)
        if hook is None:
            return super().forward_decode(
                x, attn_metadata, kv_cache, shared_input_quant=shared_input_quant
            )
        try:
            hook.before_attention()
            result = super().forward_decode(
                x, attn_metadata, kv_cache, shared_input_quant=shared_input_quant
            )
            hook.after_attention()
            return result
        except BaseException:
            hook.abort()
            raise

    def _forward_decode_body(self, x, metadata, shared_input_quant=None):
        from rtp_llm.models_py.modules.dsv41.fp8.decode.compute_qkv import (
            decode_compute_qkv,
        )
        from rtp_llm.models_py.modules.dsv41.fp8.decode.rope_metadata import (
            decode_rope_metadata,
        )

        self._begin_forward()
        B, S, _ = x.shape
        if getattr(metadata, "is_packed", False):
            self._shared_attention["decode_packed_request_ids"] = (
                metadata.req_id_per_token[: B * S]
            )
            self._shared_attention["decode_input_lengths"] = metadata.input_lengths[:B]
        else:
            self._shared_attention.pop("decode_packed_request_ids", None)
            self._shared_attention.pop("decode_input_lengths", None)
        # Stable GPU contents are refreshed by prepare_cuda_graph each replay.
        # The mask affects selection only, not query/KV-write geometry.
        valid_requests = getattr(metadata, "valid_requests", None)
        if valid_requests is None:
            self._shared_attention.pop("decode_valid_requests", None)
        else:
            self._shared_attention["decode_valid_requests"] = valid_requests[:B]
        T = B * S
        positions, freqs = decode_rope_metadata(
            self._shared_attention, self.freqs_cis, metadata.position_ids[:T]
        )
        swa_pool = self._pool_view_3d_fp8(SWA_KV)
        mega = getattr(self, "_mega_attention", None)
        mega_swa = metadata.swa_global_slots[:T] if mega is not None else None
        mega_global = (
            self._source_pool(self._global_region())
            if mega is not None and self.compress_ratio
            else None
        )
        if mega is not None and not (
            mega.supports_input(x)
            and mega.supports_decode(swa_pool, mega_swa)
            and (
                not self.compress_ratio
                or (
                    self.index_topk > 0
                    and self.index_topk % 128 == 0
                    and mega.supports_pool(mega_global, FP4_GLOBAL_ENTRY_BYTES)
                )
            )
        ):
            mega = None
        hook = getattr(self, "_engram_lookup_schedule", None)
        if hook is not None:
            hook.before_projection(mega is not None)
        if mega is not None:
            from rtp_llm.models_py.modules.dsv41.fp8.decode.full_overlap import (
                try_full_decode,
            )

            output = try_full_decode(
                self,
                x,
                metadata,
                positions,
                freqs,
                mega,
                swa_pool,
                shared_input_quant=shared_input_quant,
            )
            if output is not None:
                return output
        # REUSE has no current-layer index scoring. Its local TopK is already
        # published on this stream by the source layer; preserve that tensor.
        from .decode.ready_qkv import make_ready_plan

        ready_plan = make_ready_plan(self, mega, metadata, T, swa_pool, mega_swa)
        swa_slots = metadata.pool_write_slot_mappings.get(SWA_KV)
        global_work = None
        prepared_query = None
        if self.compress_ratio and self.is_kv_source:
            from rtp_llm.models_py.modules.dsv41.fp8.decode.global_overlap import (
                start_global_decode,
            )

            req, starts = _decode_global_metadata_views(
                metadata, T, B, sm90=bool(getattr(self, "_use_v4_kv_cache", False))
            )
            global_work = start_global_decode(self, x, positions, req, starts)
        try:
            qkv = decode_compute_qkv(
                self,
                x,
                positions,
                freqs_cis=freqs,
                shared_input_quant=shared_input_quant,
                swa_pool=swa_pool,
                swa_slots=None if swa_slots is None else swa_slots[:T],
                **({"mega_attention": mega} if mega is not None else {}),
                **({"ready_plan": ready_plan} if ready_plan is not None else {}),
            )
            if not qkv.swa_written:
                self._decode_write_swa_fp8(qkv.kv, B, S, metadata)
            if global_work is not None:
                prepared_query = self._prepare_indexer_query_decode(
                    x,
                    qkv.qr,
                    positions,
                    qkv.qr_quantized,
                    qkv.index_q,
                    getattr(qkv, "head_weights", None),
                    getattr(qkv, "index_prepared", None),
                )
        finally:
            if global_work is not None:
                global_work.finish()
        slot_plan = (
            self._decode_slot_plan(metadata.req_id_per_token[:T])
            if self.compress_ratio and self.is_index_source
            else None
        )
        if mega is not None:
            slots = getattr(qkv, "global_slots", None)
            if self.compress_ratio and slots is None:
                if self.is_kv_source and global_work is None:
                    self._produce_global_decode(x, positions, req, starts)
                selected = self._select_indices_decode(
                    x,
                    qkv.qr,
                    positions,
                    qkv.qr_quantized,
                    qkv.index_q,
                    head_weights=qkv.head_weights,
                    index_prepared=qkv.index_prepared,
                    prepared_query=prepared_query,
                    **({"slot_plan": slot_plan} if slot_plan is not None else {}),
                )
                slots = (
                    self._decode_global_slots(
                        selected,
                        metadata.req_id_per_token[:T],
                        slots=None if slot_plan is None else slot_plan.slots,
                    )
                    .to(dtype=torch.int32)
                    .contiguous()
                )
            mega_positions = self._mega_position_chunks(metadata.position_ids, T, T)[0]
            with record_function_range("dsv41.decode.mega_attention"):
                pair = mega.decode(
                    qkv.q,
                    swa_pool,
                    mega_swa,
                    mega_positions,
                    extra_pool=mega_global,
                    extra_indices=slots,
                )
            out = mega.project_output(pair, self.wo_b)
            self._prefill_output_all_reduce(out)
            return out.view(B, S, self.dim)
        if not self.compress_ratio:
            o = self._forward_decode_swa_only(qkv.q, B, S, metadata)
        else:
            if self.is_kv_source and global_work is None:
                self._produce_global_decode(x, positions, req, starts)
            selected = self._select_indices_decode(
                x,
                qkv.qr,
                positions,
                qkv.qr_quantized,
                head_weights=qkv.head_weights,
                prepared_query=prepared_query,
                **({"slot_plan": slot_plan} if slot_plan is not None else {}),
            )
            from rtp_llm.models_py.modules.dsv41.fp8._v41_fp4_decode_attn import (
                fp4_dual_decode_attention,
            )
            from rtp_llm.models_py.modules.dsv41.fp8.decode.decode_attn_metadata import (
                get_or_build_sched_meta,
            )

            slots = self._decode_global_slots(
                selected,
                metadata.req_id_per_token[:T],
                slots=None if slot_plan is None else slot_plan.slots,
            )
            o = fp4_dual_decode_attention(
                q=qkv.q,
                swa_pool_3d=self._pool_view_3d_fp8(SWA_KV),
                global_pool_3d=self._source_pool(self._global_region()),
                attn_sink=self.attn_sink,
                swa_topk_3d=metadata.swa_global_slots[:T]
                .view(B, S, self.window_size)
                .contiguous(),
                global_topk_3d=slots.int().view(B, S, self.index_topk).contiguous(),
                swa_block_table=metadata.pool_block_tables[SWA_KV][:B],
                sched_meta=get_or_build_sched_meta(
                    metadata,
                    batch_size=B,
                    q_len=S,
                    num_heads=self.n_heads,
                    topk=self.window_size,
                    extra_attn_type=self._global_region(),
                ),
                fp8_op=self._get_fp8_decode_op(),
            )
        out = self._project_output(o, qkv.freqs_cis)
        self._prefill_output_all_reduce(out)
        return out.view(B, S, self.dim)
