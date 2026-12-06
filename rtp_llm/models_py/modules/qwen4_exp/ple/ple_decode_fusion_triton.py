# SPDX-License-Identifier: Apache-2.0
"""SM90/SM120 BF16 PLE gate, dilated convolution, and 16-slot ring kernels."""

import math

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.kernels.cuda.qwen4_ple.gate import _gate_branch, try_ple_gate
from rtp_llm.models_py.utils.device_capability import (
    cached_device_capability,
    sm90_pdl_enabled,
)

PLE_CONV_RING_SIZE = 16


def _sm_supported(device: torch.device) -> bool:
    """SM90 (compute capability major 9) or the original SM120 (12, 0)."""
    cap = cached_device_capability(device)
    return cap is not None and (cap[0] == 9 or cap == (12, 0))


@triton.jit
def _decode_output(
    gated, acc, residual_ptr, valid, ADD_RESIDUAL: tl.constexpr, live=True
):
    conv = acc.to(tl.bfloat16).to(tl.float32)
    activated = (conv * tl.sigmoid(conv)).to(tl.bfloat16)
    # Materialize the rounded PLE result before adding the outer residual.
    # This also prevents contracting either producer multiply into the add.
    out = tl.inline_asm_elementwise(
        "add.rn.bf16 $0, $1, $2;",
        constraints="=h,h,h",
        args=[gated, activated],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=1,
    )
    if ADD_RESIDUAL:
        residual_bf16 = tl.load(residual_ptr, valid, other=0)
        added = (out.to(tl.float32) + residual_bf16.to(tl.float32)).to(tl.bfloat16)
        out = tl.where(live, added, residual_bf16)
    else:
        out = tl.where(live, out, tl.zeros_like(out))
    return out


@triton.jit
def _ple_decode_gate_ring_conv(
    Key,
    Value,
    Hidden,
    GK,
    GQ,
    GC,
    StatePool,
    BlockTable,
    SeqLens,
    Weight,
    Output,
    TABLE_STRIDE,
    TABLE_WIDTH,
    POOL_ROWS,
    PAGE_SIZE: tl.constexpr,
    POS_OFFSET: tl.constexpr,
    H: tl.constexpr,
    WIDTH: tl.constexpr,
    DILATION: tl.constexpr,
    EPS: tl.constexpr,
    KEY_STRIDE: tl.constexpr,
    VALUE_STRIDE: tl.constexpr,
    HIDDEN_STRIDE: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr = False,
):
    batch = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    valid = col < H
    hc_col = tl.program_id(1).to(tl.int64) * H + col

    gated, normed = _gate_branch(
        Key,
        Value,
        Hidden,
        GK,
        GQ,
        GC,
        None,
        None,
        batch,
        col,
        hc_col,
        valid,
        H,
        EPS,
        KEY_STRIDE,
        VALUE_STRIDE,
        HIDDEN_STRIDE,
        False,
        128,
        PDL,
    )

    pos = tl.load(SeqLens + batch).to(tl.int64) + POS_OFFSET
    req_live = pos > 0
    table_row = BlockTable + batch * TABLE_STRIDE
    weight = Weight + hc_col * 4
    acc = tl.full((BLOCK,), 0, tl.float32)

    for k in tl.static_range(3):
        t_tap = pos - (3 - k) * DILATION
        p_tap = t_tap // PAGE_SIZE
        tap_in_bounds = req_live & (t_tap >= 0) & (p_tap < TABLE_WIDTH)
        safe_p = tl.where(tap_in_bounds, p_tap, 0)
        b_tap = tl.load(table_row + safe_p, mask=tap_in_bounds, other=0).to(tl.int64)
        tap_valid = tap_in_bounds & (b_tap > 0) & (b_tap < POOL_ROWS)
        safe_b = tl.where(tap_valid, b_tap, 0)
        safe_s = tl.where(tap_valid, t_tap & 15, 0)
        v_tap = tl.load(
            StatePool + (safe_b * 16 + safe_s) * WIDTH + hc_col,
            mask=valid & tap_valid,
            other=0,
        ).to(tl.float32)
        w_tap = tl.load(weight + k, mask=valid, other=0).to(tl.float32)
        acc = tl.fma(v_tap, w_tap, acc)

    w3 = tl.load(weight + 3, mask=valid, other=0).to(tl.float32)
    acc = tl.fma(normed.to(tl.float32), w3, acc)
    out = _decode_output(
        gated,
        acc,
        Hidden + batch * HIDDEN_STRIDE + hc_col,
        valid,
        ADD_RESIDUAL,
        req_live,
    )
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(Output + batch * WIDTH + hc_col, out, mask=valid)

    w_page = pos // PAGE_SIZE
    w_in_bounds = req_live & (w_page < TABLE_WIDTH)
    safe_wp = tl.where(w_in_bounds, w_page, 0)
    w_block = tl.load(table_row + safe_wp, mask=w_in_bounds, other=0).to(tl.int64)
    w_valid = valid & w_in_bounds & (w_block > 0) & (w_block < POOL_ROWS)
    safe_wb = tl.where(w_valid, w_block, 0)
    safe_ws = tl.where(w_valid, pos & 15, 0)
    tl.store(
        StatePool + (safe_wb * 16 + safe_ws) * WIDTH + hc_col,
        normed,
        mask=w_valid,
    )


@triton.jit
def _ple_target_verify_ring_conv(
    Gated,
    Normed,
    Hidden,
    StatePool,
    BlockTable,
    Prefixes,
    Weight,
    Output,
    TABLE_STRIDE,
    TABLE_WIDTH,
    POOL_ROWS,
    QUERY_LEN: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    DILATION: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    batch = row // QUERY_LEN
    j = row % QUERY_LEN
    col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = col < WIDTH

    prefix = tl.load(Prefixes + batch).to(tl.int64)
    req_live = prefix > 0
    table_row = BlockTable + batch * TABLE_STRIDE
    weight = Weight + col * 4
    acc = tl.full((BLOCK,), 0, tl.float32)

    if PDL:
        tl.extra.cuda.gdc_wait()

    for k in tl.static_range(3):
        local_j = j - (3 - k) * DILATION
        if local_j >= 0:
            v_tap = tl.load(
                Normed + (batch * QUERY_LEN + local_j) * WIDTH + col,
                mask=valid & req_live,
                other=0,
            ).to(tl.float32)
        else:
            t_tap = prefix + local_j
            p_tap = t_tap // PAGE_SIZE
            tap_in_bounds = req_live & (t_tap >= 0) & (p_tap < TABLE_WIDTH)
            safe_p = tl.where(tap_in_bounds, p_tap, 0)
            b_tap = tl.load(table_row + safe_p, mask=tap_in_bounds, other=0).to(
                tl.int64
            )
            tap_valid = tap_in_bounds & (b_tap > 0) & (b_tap < POOL_ROWS)
            safe_b = tl.where(tap_valid, b_tap, 0)
            safe_s = tl.where(tap_valid, t_tap & 15, 0)
            v_tap = tl.load(
                StatePool + (safe_b * 16 + safe_s) * WIDTH + col,
                mask=valid & tap_valid,
                other=0,
            ).to(tl.float32)
        w_tap = tl.load(weight + k, mask=valid, other=0).to(tl.float32)
        acc = tl.fma(v_tap, w_tap, acc)

    offset = row * WIDTH + col
    normed_cur = tl.load(Normed + offset, mask=valid, other=0)
    gated_cur = tl.load(Gated + offset, mask=valid, other=0)
    w3 = tl.load(weight + 3, mask=valid, other=0).to(tl.float32)
    acc = tl.fma(normed_cur.to(tl.float32), w3, acc)
    out = _decode_output(gated_cur, acc, Hidden + offset, valid, ADD_RESIDUAL, req_live)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(Output + offset, out, mask=valid)

    pos = prefix + j
    w_page = pos // PAGE_SIZE
    w_in_bounds = req_live & (w_page < TABLE_WIDTH)
    safe_wp = tl.where(w_in_bounds, w_page, 0)
    w_block = tl.load(table_row + safe_wp, mask=w_in_bounds, other=0).to(tl.int64)
    w_valid = valid & w_in_bounds & (w_block > 0) & (w_block < POOL_ROWS)
    safe_wb = tl.where(w_valid, w_block, 0)
    safe_ws = tl.where(w_valid, pos & 15, 0)
    tl.store(
        StatePool + (safe_wb * 16 + safe_ws) * WIDTH + col,
        normed_cur,
        mask=w_valid,
    )


def try_ple_decode_ring_fusion(
    key,
    value,
    hidden,
    norm_key,
    norm_query,
    norm_conv,
    state_pool,
    block_table,
    seq_lengths,
    weight,
    eps,
    dilation,
    page_size,
    *,
    pos_offset=0,
    add_residual=False,
):
    """Single-kernel Decode PLE gate + 3-tap ring conv + 1-slot ring write."""
    width, hidden_size = 10240, 2560
    if not (
        hidden.is_cuda
        and torch.version.hip is None
        and _sm_supported(hidden.device)
        and hidden.ndim == 3
        and hidden.shape[0] > 0
        and hidden.shape[1:] == (1, width)
        and dilation == 3
        and type(page_size) is int
        and page_size > 0
        and pos_offset in (0, -1)
        and math.isfinite(eps)
        and eps >= 0
    ):
        return None
    batch = int(hidden.shape[0])
    if batch > 1 and not hidden.is_contiguous():
        return None
    if not (
        state_pool.is_cuda
        and state_pool.device == hidden.device
        and state_pool.dtype == torch.bfloat16
        and state_pool.ndim == 3
        and state_pool.shape[0] > 0
        and state_pool.shape[1:] == (PLE_CONV_RING_SIZE, width)
        and state_pool.is_contiguous()
        and block_table.is_cuda
        and block_table.device == hidden.device
        and block_table.dtype == torch.int32
        and block_table.ndim == 2
        and block_table.shape[0] == batch
        and block_table.shape[1] > 0
        and block_table.stride(1) == 1
        and seq_lengths.is_cuda
        and seq_lengths.device == hidden.device
        and seq_lengths.dtype in (torch.int32, torch.int64)
        and seq_lengths.ndim == 1
        and seq_lengths.shape[0] == batch
        and seq_lengths.is_contiguous()
    ):
        return None
    tensors = (
        (hidden, (batch, 1, width)),
        (key, (batch, 1, width)),
        (value, (batch, 1, hidden_size)),
        (norm_key, (width,)),
        (norm_query, (width,)),
        (norm_conv, (width,)),
        (weight, (width, 1, 4)),
    )
    if not weight.is_contiguous() or not all(
        x.shape == shape
        and x.device == hidden.device
        and x.dtype == torch.bfloat16
        and x.stride(-1) == 1
        and not x.requires_grad
        for x, shape in tensors
    ):
        return None

    output = torch.empty_like(hidden, memory_format=torch.contiguous_format)
    pdl = sm90_pdl_enabled(hidden.device)
    _ple_decode_gate_ring_conv[(batch, width // hidden_size)](
        key,
        value,
        hidden,
        norm_key,
        norm_query,
        norm_conv,
        state_pool,
        block_table,
        seq_lengths,
        weight,
        output,
        TABLE_STRIDE=block_table.stride(0),
        TABLE_WIDTH=block_table.shape[1],
        POOL_ROWS=state_pool.shape[0],
        PAGE_SIZE=page_size,
        POS_OFFSET=pos_offset,
        H=hidden_size,
        WIDTH=width,
        DILATION=dilation,
        EPS=eps,
        KEY_STRIDE=key.stride(0),
        VALUE_STRIDE=value.stride(0),
        HIDDEN_STRIDE=hidden.stride(0),
        ADD_RESIDUAL=add_residual,
        BLOCK=triton.next_power_of_2(hidden_size),
        PDL=pdl,
        num_warps=4,
        launch_pdl=pdl,
    )
    return output


def try_ple_target_verify_ring_fusion(
    key,
    value,
    hidden,
    norm_key,
    norm_query,
    norm_conv,
    state_pool,
    block_table,
    prefixes,
    weight,
    eps,
    dilation,
    page_size,
    *,
    add_residual=False,
):
    """Parallel [B, G] Target Verify PLE gate + ring conv + ring write."""
    width, hidden_size = 10240, 2560
    if not (
        hidden.is_cuda
        and torch.version.hip is None
        and _sm_supported(hidden.device)
        and hidden.ndim == 3
        and hidden.shape[0] > 0
        and hidden.shape[1] > 0
        and hidden.shape[2] == width
        and dilation == 3
        and (3 * dilation) + hidden.shape[1] <= PLE_CONV_RING_SIZE
        and type(page_size) is int
        and page_size > 0
        and math.isfinite(eps)
        and eps >= 0
    ):
        return None
    batch, query_len, _ = hidden.shape
    if not (
        state_pool.is_cuda
        and state_pool.device == hidden.device
        and state_pool.dtype == torch.bfloat16
        and state_pool.ndim == 3
        and state_pool.shape[0] > 0
        and state_pool.shape[1:] == (PLE_CONV_RING_SIZE, width)
        and state_pool.is_contiguous()
        and block_table.is_cuda
        and block_table.device == hidden.device
        and block_table.dtype == torch.int32
        and block_table.ndim == 2
        and block_table.shape[0] == batch
        and block_table.shape[1] > 0
        and block_table.stride(1) == 1
        and prefixes.is_cuda
        and prefixes.device == hidden.device
        and prefixes.dtype in (torch.int32, torch.int64)
        and prefixes.ndim == 1
        and prefixes.shape[0] == batch
        and prefixes.is_contiguous()
        and weight.shape == (width, 1, 4)
        and weight.device == hidden.device
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and not weight.requires_grad
    ):
        return None
    gates = try_ple_gate(
        key,
        value,
        hidden,
        norm_key,
        norm_query,
        norm_conv,
        eps,
    )
    if gates is None:
        return None
    gated, normed = gates
    output = torch.empty_like(hidden, memory_format=torch.contiguous_format)
    pdl = sm90_pdl_enabled(hidden.device)
    block = 512
    _ple_target_verify_ring_conv[(batch * query_len, triton.cdiv(width, block))](
        gated,
        normed,
        hidden,
        state_pool,
        block_table,
        prefixes,
        weight,
        output,
        TABLE_STRIDE=block_table.stride(0),
        TABLE_WIDTH=block_table.shape[1],
        POOL_ROWS=state_pool.shape[0],
        QUERY_LEN=query_len,
        PAGE_SIZE=page_size,
        WIDTH=width,
        DILATION=dilation,
        ADD_RESIDUAL=add_residual,
        BLOCK=block,
        PDL=pdl,
        num_warps=4,
        launch_pdl=pdl,
    )
    return output


@triton.jit
def _ple_decode_gate_conv(
    Key,
    Value,
    Hidden,
    GK,
    GQ,
    GC,
    History,
    Weight,
    Output,
    NextHistory,
    H: tl.constexpr,
    WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    KEY_STRIDE: tl.constexpr,
    VALUE_STRIDE: tl.constexpr,
    HIDDEN_STRIDE: tl.constexpr,
    HISTORY_BATCH_STRIDE: tl.constexpr,
    HISTORY_ROW_STRIDE: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr = False,
):
    batch = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    valid = col < H
    hc_col = tl.program_id(1) * H + col
    gated, normed = _gate_branch(
        Key,
        Value,
        Hidden,
        GK,
        GQ,
        GC,
        None,
        None,
        batch,
        col,
        hc_col,
        valid,
        H,
        EPS,
        KEY_STRIDE,
        VALUE_STRIDE,
        HIDDEN_STRIDE,
        False,
        128,
        PDL,
    )

    # Kernel size 4 and dilation 3 select history rows 0, 3 and 6.
    previous = History + batch * HISTORY_BATCH_STRIDE + hc_col
    next_row = NextHistory + batch * 9 * WIDTH + hc_col
    weight = Weight + hc_col * 4
    acc = tl.full((BLOCK,), 0, tl.float32)
    for position in tl.static_range(9):
        history = tl.load(previous + position * HISTORY_ROW_STRIDE, valid, other=0)
        if position % 3 == 0:
            tap = tl.load(weight + position // 3, valid, other=0).to(tl.float32)
            acc = tl.fma(history.to(tl.float32), tap, acc)
        if position > 0:
            tl.store(next_row + (position - 1) * WIDTH, history, valid)
    tap = tl.load(weight + 3, valid, other=0).to(tl.float32)
    acc = tl.fma(normed.to(tl.float32), tap, acc)
    out = _decode_output(
        gated, acc, Hidden + batch * HIDDEN_STRIDE + hc_col, valid, ADD_RESIDUAL
    )
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(Output + batch * WIDTH + hc_col, out, valid)
    tl.store(next_row + 8 * WIDTH, normed, valid)


def try_ple_decode_fusion(
    key,
    value,
    hidden,
    norm_key,
    norm_query,
    norm_conv,
    history,
    weight,
    eps,
    dilation,
    *,
    add_residual=False,
    reuse_history=False,
):
    """Standalone non-paged decode step returning (output, rolled_history)."""
    del reuse_history
    width, hidden_size, state_len = 10240, 2560, 9
    if not (
        hidden.is_cuda
        and torch.version.hip is None
        and hidden.ndim == 3
        and hidden.shape[0] > 0
        and hidden.shape[1:] == (1, width)
        and torch.cuda.get_device_capability(hidden.device) == (9, 0)
        and dilation == 3
        and math.isfinite(eps)
        and eps >= 0
    ):
        return None
    batch = hidden.shape[0]
    if batch > 1 and not hidden.is_contiguous():
        return None
    tensors = (
        (hidden, (batch, 1, width)),
        (key, (batch, 1, width)),
        (value, (batch, 1, hidden_size)),
        (norm_key, (width,)),
        (norm_query, (width,)),
        (norm_conv, (width,)),
        (history, (batch, state_len, width)),
        (weight, (width, 1, 4)),
    )
    if not weight.is_contiguous() or not all(
        x.shape == shape
        and x.device == hidden.device
        and x.dtype == torch.bfloat16
        and x.stride(-1) == 1
        and not x.requires_grad
        for x, shape in tensors
    ):
        return None

    output = torch.empty_like(hidden, memory_format=torch.contiguous_format)
    next_history = history.new_empty((batch, state_len, width))
    pdl = sm90_pdl_enabled(hidden.device)
    _ple_decode_gate_conv[(batch, width // hidden_size)](
        key,
        value,
        hidden,
        norm_key,
        norm_query,
        norm_conv,
        history,
        weight,
        output,
        next_history,
        H=hidden_size,
        WIDTH=width,
        EPS=eps,
        KEY_STRIDE=key.stride(0),
        VALUE_STRIDE=value.stride(0),
        HIDDEN_STRIDE=hidden.stride(0),
        HISTORY_BATCH_STRIDE=history.stride(0),
        HISTORY_ROW_STRIDE=history.stride(1),
        ADD_RESIDUAL=add_residual,
        BLOCK=triton.next_power_of_2(hidden_size),
        PDL=pdl,
        num_warps=4,
        launch_pdl=pdl,
    )
    return output, next_history
