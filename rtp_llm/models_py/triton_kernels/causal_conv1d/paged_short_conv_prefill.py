"""Paged BF16 short convolution with three output planes and optional auxiliary packing.

The operator is independent of model, attention backend, and transport.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl

_PREFILL_BLOCK_T = 64

try:
    from rtp_llm.ops.compute_ops import rtp_llm_ops as _RTP_LLM_OPS

    _CUDA_COLD_W4_OP = getattr(_RTP_LLM_OPS, "paged_short_conv_cold_w4", None)
except ImportError:
    _CUDA_COLD_W4_OP = None


@dataclass(frozen=True)
class PagedShortConvMetadata:
    """Sequence-to-program mapping reusable across convolution layers."""

    batch_ptr: torch.Tensor
    token_chunk_offset_ptr: torch.Tensor
    total_chunks: int
    # Keep the pinned sources alive until the queued H2D copies complete.
    batch_ptr_host: torch.Tensor
    token_chunk_offset_ptr_host: torch.Tensor


def prepare_paged_short_conv_metadata(
    cu_seqlens_host: torch.Tensor,
    device: torch.device,
) -> PagedShortConvMetadata:
    if (
        cu_seqlens_host.ndim != 1
        or cu_seqlens_host.numel() < 2
        or cu_seqlens_host.device.type != "cpu"
    ):
        raise ValueError("paged short conv metadata requires CPU cu_seqlens=[N+1]")
    values = cu_seqlens_host.to(dtype=torch.int64).numpy()
    lengths = np.diff(values)
    if values[0] != 0 or np.any(lengths < 0):
        raise ValueError(
            f"paged short conv cu_seqlens must start at zero and be nondecreasing: {values.tolist()}"
        )
    chunk_counts = (lengths + _PREFILL_BLOCK_T - 1) // _PREFILL_BLOCK_T
    batch = np.repeat(np.arange(len(lengths), dtype=np.int32), chunk_counts)
    offsets = np.concatenate(
        [np.arange(count, dtype=np.int32) for count in chunk_counts]
    )
    batch_host = torch.from_numpy(batch).pin_memory()
    offsets_host = torch.from_numpy(offsets).pin_memory()
    return PagedShortConvMetadata(
        batch_ptr=batch_host.to(device=device, non_blocking=True),
        token_chunk_offset_ptr=offsets_host.to(device=device, non_blocking=True),
        total_chunks=int(batch.size),
        batch_ptr_host=batch_host,
        token_chunk_offset_ptr_host=offsets_host,
    )


@triton.jit
def _short_conv_checkpoint(
    x,
    conv_state,
    current_conv_state,
    sequence_start,
    sequence_length,
    local_end,
    i_b,
    i_d,
    initial_block,
    has_initial,
    use_current_state,
    stride_x_t,
    stride_x_d,
    stride_s_block,
    stride_s_w,
    stride_s_d,
    stride_cs_b,
    stride_cs_w,
    stride_cs_d,
    D: tl.constexpr,
    W: tl.constexpr,
    BW: tl.constexpr,
    BD: tl.constexpr,
    HAS_CURRENT_STATE: tl.constexpr,
):
    """Gather the last W-1 raw inputs at a request-local checkpoint."""
    o_d = (i_d * BD + tl.arange(0, BD)).to(tl.int64)
    state_w = tl.arange(0, BW)
    source_t = local_end - (W - 1) + state_w
    history_idx = source_t + W - 1
    mask = (o_d[:, None] < D) & (state_w[None, :] < W - 1)
    from_x = tl.load(
        x
        + (sequence_start + source_t.to(tl.int64))[None, :] * stride_x_t
        + o_d[:, None] * stride_x_d,
        mask=mask & (source_t[None, :] >= 0) & (source_t[None, :] < sequence_length),
        other=0,
    )
    from_history = tl.load(
        conv_state
        + initial_block * stride_s_block
        + history_idx[None, :] * stride_s_w
        + o_d[:, None] * stride_s_d,
        mask=has_initial & ~use_current_state & mask & (source_t[None, :] < 0),
        other=0,
    )
    if HAS_CURRENT_STATE:
        from_current = tl.load(
            current_conv_state
            + i_b * stride_cs_b
            + history_idx[None, :] * stride_cs_w
            + o_d[:, None] * stride_cs_d,
            mask=use_current_state & mask & (source_t[None, :] < 0),
            other=0,
        )
        from_history = tl.where(use_current_state, from_current, from_history)
    return tl.where(source_t[None, :] >= 0, from_x, from_history)


@triton.jit(do_not_specialize=["max_block_count", "physical_block_count"])
def _paged_short_conv_prefill_kernel(
    x,
    weight,
    conv_state,
    block_map,
    prefix_lengths,
    query_start_loc,
    batch_ptr,
    token_chunk_offset_ptr,
    output,
    aux,
    packed_aux,
    current_conv_state,
    continuation_mask,
    stride_x_t,
    stride_x_d,
    stride_w_d,
    stride_w_w,
    stride_s_block,
    stride_s_w,
    stride_s_d,
    stride_bm_b,
    stride_bm_page,
    stride_o_p,
    stride_o_t,
    stride_o_d,
    stride_aux_t,
    stride_aux_h,
    stride_packed_aux_t,
    stride_packed_aux_h,
    stride_cs_b,
    stride_cs_w,
    stride_cs_d,
    max_block_count,
    physical_block_count,
    PROJECTION_SIZE: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    BW: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    HAS_CURRENT_STATE: tl.constexpr,
    HAS_RAW_AUX: tl.constexpr,
    AUX_HEADS: tl.constexpr,
    AUX_BLOCK: tl.constexpr,
):
    """FLA-compatible fused Q/K/V Prefill with direct paged state writes."""

    program = tl.program_id(0)
    i_d = tl.program_id(1)
    i_b = tl.load(batch_ptr + program).to(tl.int32)
    i_t = tl.load(token_chunk_offset_ptr + program).to(tl.int32)

    sequence_start = tl.load(query_start_loc + i_b).to(tl.int64)
    sequence_end = tl.load(query_start_loc + i_b + 1).to(tl.int64)
    sequence_length = (sequence_end - sequence_start).to(tl.int32)
    prefix = tl.load(prefix_lengths + i_b).to(tl.int64)
    token_offset = i_t * BT

    o_d = i_d * BD + tl.arange(0, BD)
    o_d_i64 = o_d.to(tl.int64)
    o_w = tl.arange(0, BW) + W - BW
    m_d = o_d < D
    m_w = o_w >= 0

    initial_page = (prefix - 1) // PAGE_SIZE
    initial_page_valid = (
        HAS_CACHE
        & (prefix > 0)
        & (initial_page >= 0)
        & (initial_page < max_block_count)
    )
    initial_page_address = tl.where(initial_page_valid, initial_page, 0)
    initial_block = tl.load(
        block_map + i_b * stride_bm_b + initial_page_address * stride_bm_page,
        mask=initial_page_valid,
        other=0,
    ).to(tl.int64)
    has_initial = (
        initial_page_valid
        & (initial_block > 0)
        & (initial_block < physical_block_count)
    )
    if HAS_CURRENT_STATE:
        use_current_state = tl.load(continuation_mask + i_b) != 0
    else:
        use_current_state = False

    b_w = tl.load(
        weight + o_d[:, None] * stride_w_d + o_w * stride_w_w,
        mask=m_d[:, None] & m_w,
        other=0,
    ).to(tl.float32)
    b_y = tl.zeros((BT, BD), dtype=tl.float32)

    if i_t > 0:
        for i_w in tl.static_range(-W + 1, 1):
            p_x = tl.make_block_ptr(
                x + sequence_start * stride_x_t,
                (sequence_length, D),
                (stride_x_t, stride_x_d),
                (token_offset + i_w, i_d * BD),
                (BT, BD),
                (1, 0),
            )
            b_yi = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
            b_yi *= tl.sum(b_w * (o_w == (i_w + W - 1)), 1)
            b_y += b_yi
    else:
        o_t = tl.arange(0, BT)
        for i_w in tl.static_range(-W + 1, 1):
            source_t = o_t + i_w
            source_t_i64 = source_t.to(tl.int64)
            m_x = ((source_t >= 0) & (source_t < sequence_length))[:, None] & m_d[
                None, :
            ]
            history_idx = source_t + W - 1
            # Substitution with tl.where alone still issues the aliased load.
            # A separate CTA may already be overwriting that address.
            m_h = (
                has_initial & ~use_current_state & (source_t >= -W + 1) & (source_t < 0)
            )[:, None] & m_d[None, :]
            b_yi = tl.load(
                x
                + (sequence_start + source_t_i64)[:, None] * stride_x_t
                + o_d_i64[None, :] * stride_x_d,
                mask=m_x,
                other=0,
            ).to(tl.float32)
            b_yi += tl.load(
                conv_state
                + initial_block * stride_s_block
                + history_idx[:, None] * stride_s_w
                + o_d_i64[None, :] * stride_s_d,
                mask=m_h,
                other=0,
            ).to(tl.float32)
            if HAS_CURRENT_STATE:
                b_yi = tl.where(
                    (use_current_state & (source_t < 0))[:, None],
                    tl.load(
                        current_conv_state
                        + i_b * stride_cs_b
                        + history_idx[:, None] * stride_cs_w
                        + o_d_i64[None, :] * stride_cs_d,
                        mask=(source_t >= -W + 1)[:, None]
                        & (source_t < 0)[:, None]
                        & m_d[None, :],
                        other=0,
                    ).to(tl.float32),
                    b_yi,
                )
            b_yi *= tl.sum(b_w * (o_w == (i_w + W - 1)), 1)
            b_y += b_yi

    b_y = b_y * tl.sigmoid(b_y)
    output_t = token_offset + tl.arange(0, BT)
    output_plane = (o_d // PROJECTION_SIZE).to(tl.int64)
    output_d = (o_d % PROJECTION_SIZE).to(tl.int64)
    tl.store(
        output
        + output_plane[None, :] * stride_o_p
        + (sequence_start + output_t.to(tl.int64))[:, None] * stride_o_t
        + output_d[None, :] * stride_o_d,
        tl.cast(b_y, dtype=output.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=(output_t[:, None] < sequence_length) & m_d[None, :],
    )

    if HAS_RAW_AUX and i_d == 0:
        o_h = tl.arange(0, AUX_BLOCK)
        o_h_i64 = o_h.to(tl.int64)
        aux_t = (sequence_start + output_t).to(tl.int64)
        aux_mask = (output_t[:, None] < sequence_length) & (o_h[None, :] < AUX_HEADS)
        aux_values = tl.load(
            aux + aux_t[:, None] * stride_aux_t + o_h_i64[None, :] * stride_aux_h,
            mask=aux_mask,
            other=0,
        )
        tl.store(
            packed_aux
            + aux_t[:, None] * stride_packed_aux_t
            + o_h_i64[None, :] * stride_packed_aux_h,
            tl.cast(
                aux_values,
                dtype=packed_aux.dtype.element_ty,
                fp_downcast_rounding="rtne",
            ),
            mask=aux_mask,
        )

    local_end = tl.minimum(token_offset + BT, sequence_length)
    absolute_end = prefix + local_end
    full_end = prefix + sequence_length
    state_w = tl.arange(0, BW)
    state_mask = m_d[:, None] & (state_w[None, :] < W - 1)

    if HAS_CACHE:
        if PAGE_SIZE % BT == 0 and prefix % PAGE_SIZE == 0:
            # Preserve the aligned fast path used by long cold Prefill.
            should_write = (absolute_end % PAGE_SIZE == 0) | (
                local_end == sequence_length
            )
            write_page = (absolute_end - 1) // PAGE_SIZE
            write_page_valid = (write_page >= 0) & (write_page < max_block_count)
            write_block = tl.load(
                block_map
                + i_b * stride_bm_b
                + tl.where(write_page_valid, write_page, 0) * stride_bm_page,
                mask=should_write & write_page_valid,
                other=0,
            ).to(tl.int64)
            if should_write & (write_block > 0) & (write_block < physical_block_count):
                state_value = _short_conv_checkpoint(
                    x,
                    conv_state,
                    current_conv_state,
                    sequence_start,
                    sequence_length,
                    local_end,
                    i_b,
                    i_d,
                    initial_block,
                    has_initial,
                    use_current_state,
                    stride_x_t,
                    stride_x_d,
                    stride_s_block,
                    stride_s_w,
                    stride_s_d,
                    stride_cs_b,
                    stride_cs_w,
                    stride_cs_d,
                    D,
                    W,
                    BW,
                    BD,
                    HAS_CURRENT_STATE,
                )
                tl.store(
                    conv_state
                    + write_block * stride_s_block
                    + state_w[None, :] * stride_s_w
                    + o_d_i64[:, None] * stride_s_d,
                    state_value,
                    mask=state_mask,
                )
        else:
            # A page boundary can lie inside a tile. Publish every boundary
            # and the request tail, even for pages smaller than BT.
            first_boundary = ((prefix + token_offset) // PAGE_SIZE + 1) * PAGE_SIZE
            boundary_slots: tl.constexpr = (BT + PAGE_SIZE - 1) // PAGE_SIZE
            for slot in tl.static_range(boundary_slots + 2):
                if slot < boundary_slots:
                    finish = first_boundary + slot * PAGE_SIZE
                    owns = (finish <= absolute_end) & (finish < full_end)
                elif slot == boundary_slots:
                    finish = full_end
                    owns = local_end == sequence_length
                else:
                    # Only the first CTA reads the cached history. Let it
                    # also publish that page, after all its history reads,
                    # even when the page extends beyond this CTA's tile.
                    finish = tl.minimum((initial_page + 1) * PAGE_SIZE, full_end)
                    owns = (i_t == 0) & (prefix > 0) & (finish > prefix)
                write_page = (finish - 1) // PAGE_SIZE
                if slot < boundary_slots + 1:
                    owns = owns & ((prefix == 0) | (write_page != initial_page))
                if owns & (write_page >= 0) & (write_page < max_block_count):
                    write_block = tl.load(
                        block_map + i_b * stride_bm_b + write_page * stride_bm_page
                    ).to(tl.int64)
                    if (write_block > 0) & (write_block < physical_block_count):
                        state_value = _short_conv_checkpoint(
                            x,
                            conv_state,
                            current_conv_state,
                            sequence_start,
                            sequence_length,
                            finish - prefix,
                            i_b,
                            i_d,
                            initial_block,
                            has_initial,
                            use_current_state,
                            stride_x_t,
                            stride_x_d,
                            stride_s_block,
                            stride_s_w,
                            stride_s_d,
                            stride_cs_b,
                            stride_cs_w,
                            stride_cs_d,
                            D,
                            W,
                            BW,
                            BD,
                            HAS_CURRENT_STATE,
                        )
                        tl.store(
                            conv_state
                            + write_block * stride_s_block
                            + state_w[None, :] * stride_s_w
                            + o_d_i64[:, None] * stride_s_d,
                            state_value,
                            mask=state_mask,
                        )


@triton.jit(do_not_specialize=["max_block_count", "physical_block_count"])
def _paged_short_conv_cold_w4_kernel(
    x,
    weight,
    conv_state,
    block_map,
    query_start_loc,
    batch_ptr,
    token_chunk_offset_ptr,
    output,
    aux,
    packed_aux,
    stride_x_t,
    stride_x_d,
    stride_w_d,
    stride_w_w,
    stride_s_block,
    stride_s_w,
    stride_s_d,
    stride_bm_b,
    stride_bm_page,
    stride_o_p,
    stride_o_t,
    stride_o_d,
    stride_aux_t,
    stride_aux_h,
    stride_packed_aux_t,
    stride_packed_aux_h,
    max_block_count,
    physical_block_count,
    PROJECTION_SIZE: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    HAS_RAW_AUX: tl.constexpr,
    AUX_HEADS: tl.constexpr,
    AUX_BLOCK: tl.constexpr,
    NORM_QK: tl.constexpr,
):
    """Single-pass cold-prefill (prefix == 0) W=4 short conv with optional fused Q/K L2Norm."""
    program = tl.program_id(0)
    i_d = tl.program_id(1)
    i_b = tl.load(batch_ptr + program).to(tl.int32)
    i_t = tl.load(token_chunk_offset_ptr + program).to(tl.int32)
    i_b_i64 = i_b.to(tl.int64)

    sequence_start = tl.load(query_start_loc + i_b).to(tl.int64)
    sequence_end = tl.load(query_start_loc + i_b + 1).to(tl.int64)
    sequence_length = (sequence_end - sequence_start).to(tl.int32)
    token_offset = i_t * BT

    o_d = i_d * BD + tl.arange(0, BD)
    o_d_i64 = o_d.to(tl.int64)

    w_base = weight + o_d_i64 * stride_w_d
    w0 = tl.load(w_base + 0 * stride_w_w).to(tl.float32)
    w1 = tl.load(w_base + 1 * stride_w_w).to(tl.float32)
    w2 = tl.load(w_base + 2 * stride_w_w).to(tl.float32)
    w3 = tl.load(w_base + 3 * stride_w_w).to(tl.float32)

    x_base = x + sequence_start * stride_x_t + o_d_i64 * stride_x_d
    if i_t > 0:
        t_m3 = token_offset - 3
        t_m2 = token_offset - 2
        t_m1 = token_offset - 1
        x_m3 = tl.load(
            x_base + t_m3.to(tl.int64) * stride_x_t,
            mask=(t_m3 >= 0) & (t_m3 < sequence_length),
            other=0.0,
        ).to(tl.float32)
        x_m2 = tl.load(
            x_base + t_m2.to(tl.int64) * stride_x_t,
            mask=(t_m2 >= 0) & (t_m2 < sequence_length),
            other=0.0,
        ).to(tl.float32)
        x_m1 = tl.load(
            x_base + t_m1.to(tl.int64) * stride_x_t,
            mask=(t_m1 >= 0) & (t_m1 < sequence_length),
            other=0.0,
        ).to(tl.float32)
    else:
        x_m3 = tl.zeros((BD,), dtype=tl.float32)
        x_m2 = tl.zeros((BD,), dtype=tl.float32)
        x_m1 = tl.zeros((BD,), dtype=tl.float32)

    heads_per_plane: tl.constexpr = PROJECTION_SIZE // BD
    plane = (i_d // heads_per_plane).to(tl.int64)
    head_d = ((i_d % heads_per_plane) * BD + tl.arange(0, BD)).to(tl.int64)
    out_base = (
        output
        + plane * stride_o_p
        + sequence_start * stride_o_t
        + head_d * stride_o_d
    )
    do_norm = NORM_QK and (plane < 2)

    for step in range(0, BT, 4):
        t0 = token_offset + step
        t1 = t0 + 1
        t2 = t0 + 2
        t3 = t0 + 3
        m0 = t0 < sequence_length
        m1 = t1 < sequence_length
        m2 = t2 < sequence_length
        m3 = t3 < sequence_length
        x0 = tl.load(
            x_base + t0.to(tl.int64) * stride_x_t, mask=m0, other=0.0
        ).to(tl.float32)
        x1 = tl.load(
            x_base + t1.to(tl.int64) * stride_x_t, mask=m1, other=0.0
        ).to(tl.float32)
        x2 = tl.load(
            x_base + t2.to(tl.int64) * stride_x_t, mask=m2, other=0.0
        ).to(tl.float32)
        x3 = tl.load(
            x_base + t3.to(tl.int64) * stride_x_t, mask=m3, other=0.0
        ).to(tl.float32)

        y0 = x_m3 * w0 + x_m2 * w1 + x_m1 * w2 + x0 * w3
        y1 = x_m2 * w0 + x_m1 * w1 + x0 * w2 + x1 * w3
        y2 = x_m1 * w0 + x0 * w1 + x1 * w2 + x2 * w3
        y3 = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3

        y0 = y0 * tl.sigmoid(y0)
        y1 = y1 * tl.sigmoid(y1)
        y2 = y2 * tl.sigmoid(y2)
        y3 = y3 * tl.sigmoid(y3)

        b0 = tl.cast(y0, dtype=output.dtype.element_ty, fp_downcast_rounding="rtne")
        b1 = tl.cast(y1, dtype=output.dtype.element_ty, fp_downcast_rounding="rtne")
        b2 = tl.cast(y2, dtype=output.dtype.element_ty, fp_downcast_rounding="rtne")
        b3 = tl.cast(y3, dtype=output.dtype.element_ty, fp_downcast_rounding="rtne")

        if do_norm:
            q0 = b0.to(tl.float32)
            b0 = (q0 * tl.rsqrt(tl.sum(q0 * q0, axis=0) + 1e-6)).to(
                output.dtype.element_ty
            )
            q1 = b1.to(tl.float32)
            b1 = (q1 * tl.rsqrt(tl.sum(q1 * q1, axis=0) + 1e-6)).to(
                output.dtype.element_ty
            )
            q2 = b2.to(tl.float32)
            b2 = (q2 * tl.rsqrt(tl.sum(q2 * q2, axis=0) + 1e-6)).to(
                output.dtype.element_ty
            )
            q3 = b3.to(tl.float32)
            b3 = (q3 * tl.rsqrt(tl.sum(q3 * q3, axis=0) + 1e-6)).to(
                output.dtype.element_ty
            )

        tl.store(out_base + t0.to(tl.int64) * stride_o_t, b0, mask=m0)
        tl.store(out_base + t1.to(tl.int64) * stride_o_t, b1, mask=m1)
        tl.store(out_base + t2.to(tl.int64) * stride_o_t, b2, mask=m2)
        tl.store(out_base + t3.to(tl.int64) * stride_o_t, b3, mask=m3)

        x_m3 = x1
        x_m2 = x2
        x_m1 = x3

    if HAS_RAW_AUX and i_d == 0:
        o_h = tl.arange(0, AUX_BLOCK)
        o_h_i64 = o_h.to(tl.int64)
        m_h = o_h < AUX_HEADS
        for step in range(BT):
            t = token_offset + step
            if t < sequence_length:
                aux_t = sequence_start + t
                aux_values = tl.load(
                    aux + aux_t * stride_aux_t + o_h_i64 * stride_aux_h,
                    mask=m_h,
                    other=0,
                )
                tl.store(
                    packed_aux
                    + aux_t * stride_packed_aux_t
                    + o_h_i64 * stride_packed_aux_h,
                    tl.cast(
                        aux_values,
                        dtype=packed_aux.dtype.element_ty,
                        fp_downcast_rounding="rtne",
                    ),
                    mask=m_h,
                )

    if HAS_CACHE:
        local_end = tl.minimum(token_offset + BT, sequence_length)
        should_write = (local_end > 0) & (
            (local_end % PAGE_SIZE == 0) | (local_end == sequence_length)
        )
        write_page = (local_end - 1) // PAGE_SIZE
        write_page_valid = (write_page >= 0) & (write_page < max_block_count)
        write_block = tl.load(
            block_map
            + i_b_i64 * stride_bm_b
            + tl.where(write_page_valid, write_page, 0).to(tl.int64) * stride_bm_page,
            mask=should_write & write_page_valid,
            other=0,
        ).to(tl.int64)
        if should_write & (write_block > 0) & (write_block < physical_block_count):
            s_base = conv_state + write_block * stride_s_block + o_d_i64 * stride_s_d
            if local_end == token_offset + BT:
                tl.store(
                    s_base + 0 * stride_s_w,
                    tl.cast(
                        x_m3,
                        dtype=conv_state.dtype.element_ty,
                        fp_downcast_rounding="rtne",
                    ),
                )
                tl.store(
                    s_base + 1 * stride_s_w,
                    tl.cast(
                        x_m2,
                        dtype=conv_state.dtype.element_ty,
                        fp_downcast_rounding="rtne",
                    ),
                )
                tl.store(
                    s_base + 2 * stride_s_w,
                    tl.cast(
                        x_m1,
                        dtype=conv_state.dtype.element_ty,
                        fp_downcast_rounding="rtne",
                    ),
                )
            else:
                for k in tl.static_range(3):
                    src_t = local_end - 3 + k
                    v = tl.load(
                        x_base + src_t.to(tl.int64) * stride_x_t,
                        mask=(src_t >= 0) & (src_t < sequence_length),
                        other=0,
                    )
                    tl.store(
                        s_base + k * stride_s_w,
                        tl.cast(
                            v,
                            dtype=conv_state.dtype.element_ty,
                            fp_downcast_rounding="rtne",
                        ),
                    )


def paged_short_conv_prefill(
    mixed_qkv: torch.Tensor,
    fused_weight: torch.Tensor,
    conv_state: torch.Tensor | None,
    linear_block_map: torch.Tensor | None,
    prefix_lengths: torch.Tensor,
    cu_seqlens: torch.Tensor,
    page_size: int,
    metadata: PagedShortConvMetadata,
    *,
    aux: torch.Tensor | None = None,
    current_conv_state: torch.Tensor | None = None,
    continuation_mask: torch.Tensor | None = None,
    normalize_qk: bool = False,
    has_prefix: bool = True,
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Run Prefill convolution with optional paged cache and auxiliary packing.

    Without cache storage, prefixes must be zero (or use current_conv_state).
    """

    if mixed_qkv.ndim != 2 or fused_weight.ndim != 2:
        raise ValueError("paged short conv expects input=[T,3D], weight=[3D,W]")
    tokens, channels = mixed_qkv.shape
    if channels % 3:
        raise ValueError(
            f"paged short conv channels must be divisible by 3, got {channels}"
        )
    projection_size = channels // 3
    if normalize_qk and projection_size % 128:
        raise ValueError("combined KDA Q/K L2Norm requires planar 128-channel heads")
    if fused_weight.shape[0] != channels or fused_weight.shape[1] < 2:
        raise ValueError(
            "paged short conv weight shape does not match input: "
            f"input={tuple(mixed_qkv.shape)} weight={tuple(fused_weight.shape)}"
        )
    history_size = int(fused_weight.shape[1]) - 1
    if history_size > _PREFILL_BLOCK_T:
        raise ValueError("paged short conv history must fit within one token tile")
    has_cache = conv_state is not None
    if has_cache != (linear_block_map is not None):
        raise ValueError(
            "paged short conv cache and block map must be provided together"
        )
    if has_cache and (
        conv_state.ndim != 3 or tuple(conv_state.shape[1:]) != (history_size, channels)
    ):
        raise ValueError(
            "paged short conv cache must be [physical_blocks,history,3D], got "
            f"{tuple(conv_state.shape)}"
        )
    sequence_count = int(cu_seqlens.numel()) - 1
    if (
        (
            has_cache
            and (
                linear_block_map.ndim != 2
                or linear_block_map.shape[0] != sequence_count
                or linear_block_map.shape[1] == 0
            )
        )
        or prefix_lengths.ndim != 1
        or prefix_lengths.numel() != sequence_count
    ):
        raise ValueError(
            "paged short conv sequence metadata disagree: "
            f"sequences={sequence_count} "
            f"prefixes={tuple(prefix_lengths.shape)}"
        )
    if page_size <= 0 or (has_cache and page_size % 8):
        raise ValueError(
            "paged short conv cache pages must be positive multiples of eight"
        )
    tensors = (
        mixed_qkv,
        fused_weight,
        conv_state,
        linear_block_map,
        prefix_lengths,
        cu_seqlens,
        metadata.batch_ptr,
        metadata.token_chunk_offset_ptr,
    )
    if any(not tensor.is_cuda for tensor in tensors if tensor is not None):
        raise ValueError("paged short conv requires CUDA tensors")
    if mixed_qkv.stride(1) != 1 or fused_weight.stride(1) != 1:
        raise ValueError("paged short conv requires channel-last input and weights")
    if has_cache and linear_block_map.dtype not in (torch.int32, torch.int64):
        raise ValueError("paged short conv block map must be int32/int64")
    if prefix_lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("paged short conv prefix lengths must be int32/int64")
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError("paged short conv cu_seqlens must be int32/int64")
    if metadata.total_chunks <= 0 and tokens > 0:
        raise ValueError("paged short conv metadata contains no token chunks")
    has_aux = aux is not None
    if has_aux:
        assert aux is not None
        if aux.ndim != 2 or aux.shape[0] != tokens:
            raise ValueError(
                "paged short conv auxiliary input must be [tokens,features], got "
                f"{tuple(aux.shape)}"
            )
        if aux.device != mixed_qkv.device:
            raise ValueError(
                "paged short conv auxiliary device must match input: "
                f"aux={aux.device} input={mixed_qkv.device}"
            )
        if aux.shape[1] <= 0:
            raise ValueError("paged short conv auxiliary input must have features")
    has_current_state = current_conv_state is not None
    if has_current_state != (continuation_mask is not None):
        raise ValueError(
            "current paged short conv state and continuation mask must be provided together"
        )
    if has_current_state:
        assert current_conv_state is not None and continuation_mask is not None
        if tuple(current_conv_state.shape) != (
            sequence_count,
            history_size,
            channels,
        ):
            raise ValueError(
                "current paged short conv state must be [N,history,3D], got "
                f"{tuple(current_conv_state.shape)}"
            )
        if continuation_mask.ndim != 1 or continuation_mask.numel() != sequence_count:
            raise ValueError("paged short conv continuation mask must be [N]")
        if not current_conv_state.is_cuda or not continuation_mask.is_cuda:
            raise ValueError("current paged short conv state requires CUDA tensors")
        if current_conv_state.dtype != mixed_qkv.dtype:
            raise ValueError(
                "current paged short conv state dtype must match projected QKV"
            )

    output = torch.empty(
        (3, tokens, projection_size),
        dtype=mixed_qkv.dtype,
        device=mixed_qkv.device,
    )
    pack_aux = aux is not None and (
        aux.dtype != mixed_qkv.dtype or not aux.is_contiguous()
    )
    packed_aux = (
        torch.empty(
            (tokens, aux.shape[1]),
            dtype=mixed_qkv.dtype,
            device=mixed_qkv.device,
        )
        if pack_aux
        else None
    )
    # Unused pointer arguments still need a valid pointer type in Triton.
    cache_arg = conv_state if has_cache else mixed_qkv
    block_arg = linear_block_map if has_cache else cu_seqlens
    current_arg = current_conv_state if has_current_state else cache_arg
    mask_arg = continuation_mask if has_current_state else prefix_lengths
    aux_arg = aux if pack_aux else mixed_qkv
    packed_aux_arg = packed_aux if packed_aux is not None else output
    use_cold_w4_fast_path = (
        not has_prefix
        and not has_current_state
        and fused_weight.shape[1] == 4
        and projection_size % 128 == 0
        and (not has_cache or page_size % _PREFILL_BLOCK_T == 0)
        and (not pack_aux or aux.shape[1] <= 256)
    )
    if use_cold_w4_fast_path:
        use_cuda_cold_w4 = False
        if (
            tokens > 0
            and metadata.total_chunks > 0
            and mixed_qkv.dtype == torch.bfloat16
            and fused_weight.dtype in (torch.float32, torch.bfloat16)
            and mixed_qkv.stride(1) == 1
            and (mixed_qkv.stride(0) % 4 == 0)
            and (mixed_qkv.data_ptr() % 8 == 0)
            and cu_seqlens.dtype == torch.int32
            and cu_seqlens.is_contiguous()
            and metadata.batch_ptr.dtype == torch.int32
            and metadata.batch_ptr.is_contiguous()
            and metadata.token_chunk_offset_ptr.dtype == torch.int32
            and metadata.token_chunk_offset_ptr.is_contiguous()
            and (
                not has_cache
                or (
                    conv_state.dtype == torch.bfloat16
                    and conv_state.stride(2) == 1
                    and (conv_state.stride(1) % 4 == 0)
                    and (conv_state.stride(0) % 4 == 0)
                    and (conv_state.data_ptr() % 8 == 0)
                    and linear_block_map.dtype == torch.int32
                )
            )
            and (
                not pack_aux
                or (aux.dtype == torch.bfloat16 and aux.stride(1) == 1)
            )
        ):
            cuda_cold_w4_fn = _CUDA_COLD_W4_OP
            if cuda_cold_w4_fn is not None:
                cuda_cold_w4_fn(
                    mixed_qkv,
                    fused_weight,
                    conv_state if has_cache else None,
                    linear_block_map if has_cache else None,
                    cu_seqlens,
                    metadata.batch_ptr,
                    metadata.token_chunk_offset_ptr,
                    output,
                    aux if pack_aux else None,
                    packed_aux if pack_aux else None,
                    projection_size,
                    page_size,
                    normalize_qk,
                )
                use_cuda_cold_w4 = True
        if not use_cuda_cold_w4 and tokens > 0 and metadata.total_chunks > 0:
            block_d = 128
            grid = (metadata.total_chunks, channels // block_d)
            _paged_short_conv_cold_w4_kernel[grid](
                mixed_qkv,
                fused_weight,
                cache_arg,
                block_arg,
                cu_seqlens,
                metadata.batch_ptr,
                metadata.token_chunk_offset_ptr,
                output,
                aux_arg,
                packed_aux_arg,
                mixed_qkv.stride(0),
                mixed_qkv.stride(1),
                fused_weight.stride(0),
                fused_weight.stride(1),
                *(conv_state.stride() if has_cache else (0, 0, 0)),
                *(linear_block_map.stride() if has_cache else (0, 0)),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                aux_arg.stride(0),
                aux_arg.stride(1),
                packed_aux_arg.stride(0),
                packed_aux_arg.stride(1),
                linear_block_map.shape[1] if has_cache else 0,
                conv_state.shape[0] if has_cache else 0,
                PROJECTION_SIZE=projection_size,
                BT=_PREFILL_BLOCK_T,
                BD=block_d,
                PAGE_SIZE=page_size,
                HAS_CACHE=has_cache,
                HAS_RAW_AUX=pack_aux,
                AUX_HEADS=(aux.shape[1] if pack_aux else 1),
                AUX_BLOCK=(triton.next_power_of_2(aux.shape[1]) if pack_aux else 1),
                NORM_QK=normalize_qk,
                num_warps=1,
                num_stages=2,
            )
        q, k = output[0], output[1]
    else:
        block_d = 64
        grid = (metadata.total_chunks, triton.cdiv(channels, block_d))
        _paged_short_conv_prefill_kernel[grid](
            mixed_qkv,
            fused_weight,
            cache_arg,
            block_arg,
            prefix_lengths,
            cu_seqlens,
            metadata.batch_ptr,
            metadata.token_chunk_offset_ptr,
            output,
            aux_arg,
            packed_aux_arg,
            current_arg,
            mask_arg,
            mixed_qkv.stride(0),
            mixed_qkv.stride(1),
            fused_weight.stride(0),
            fused_weight.stride(1),
            *(conv_state.stride() if has_cache else (0, 0, 0)),
            *(linear_block_map.stride() if has_cache else (0, 0)),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            aux_arg.stride(0),
            aux_arg.stride(1),
            packed_aux_arg.stride(0),
            packed_aux_arg.stride(1),
            *(current_conv_state.stride() if has_current_state else (0, 0, 0)),
            linear_block_map.shape[1] if has_cache else 0,
            conv_state.shape[0] if has_cache else 0,
            PROJECTION_SIZE=projection_size,
            D=channels,
            W=fused_weight.shape[1],
            BW=triton.next_power_of_2(fused_weight.shape[1]),
            BT=_PREFILL_BLOCK_T,
            BD=block_d,
            PAGE_SIZE=page_size,
            HAS_CACHE=has_cache,
            HAS_CURRENT_STATE=has_current_state,
            HAS_RAW_AUX=pack_aux,
            AUX_HEADS=(aux.shape[1] if pack_aux else 1),
            AUX_BLOCK=(triton.next_power_of_2(aux.shape[1]) if pack_aux else 1),
            num_warps=4,
        )
        q, k = output[0], output[1]
        if normalize_qk and tokens:
            from fla.modules.l2norm import l2norm_fwd

            # Q and K are adjacent planar outputs. Flatten head vectors as a view
            # and normalize them in one launch with cuLA's existing L2Norm.
            qk, _ = l2norm_fwd(output[:2].view(-1, 128))
            q, k = qk.view(2, tokens, projection_size).unbind(0)
    result = (q, k, output[2])
    if aux is None:
        return result
    return (*result, packed_aux if packed_aux is not None else aux)
