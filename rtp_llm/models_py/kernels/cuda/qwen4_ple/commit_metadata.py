"""Device kernels; model state and execution policy belong to the caller."""

import triton
import triton.language as tl

from rtp_llm.models_py.kernels.cuda.qwen4_ple.commit import _write_pair_verdict


@triton.jit
def _park_boundary_block(
    TABLE,
    row,
    page,
    crossed,
    final,
    COLUMNS: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    POOL: tl.constexpr,
):
    valid = crossed & (page >= 0) & (page < COLUMNS)
    block = tl.load(
        TABLE + row * ROW_STRIDE + tl.where(valid, page, 0) * COL_STRIDE, valid, other=0
    ).to(tl.int64)
    return tl.where((block > 0) & (block < POOL), block, final)


@triton.jit(do_not_specialize=["B"])
def _resolve_accepted_pair(
    ACCEPT,
    PREFIX,
    STATE_TABLE,
    CTX_TABLE,
    OUT,
    B,
    Q: tl.constexpr,
    PAGE: tl.constexpr,
    SC: tl.constexpr,
    SR: tl.constexpr,
    SS: tl.constexpr,
    CC: tl.constexpr,
    CR: tl.constexpr,
    CS: tl.constexpr,
    SP: tl.constexpr,
    CP: tl.constexpr,
    BLOCK: tl.constexpr,
    BOUNDARY: tl.constexpr = False,
):
    row = tl.arange(0, BLOCK)
    live = row < B
    accepted = tl.load(ACCEPT + row, live, other=1).to(tl.int64)
    invalid = tl.sum((live & ((accepted < 1) | (accepted > Q))).to(tl.int32), 0) > 0
    # Clamped storage keeps speculative gathers in bounds; every clamped value
    # trips a verdict flag and aborts the commit before any pool write.
    safe_accepted = tl.minimum(tl.maximum(accepted, 1), Q)
    tl.store(OUT + 10 + 2 * B + row, safe_accepted, live)
    prefix = tl.load(PREFIX + row, live, other=0).to(tl.int64)
    position = prefix + accepted - 1
    page = tl.maximum(position, 0) // PAGE
    state_block, state_invalid = _write_pair_verdict(
        STATE_TABLE, OUT, row, live, position, page, SC, SR, SS, SP, 2, 10
    )
    ctx_block, ctx_invalid = _write_pair_verdict(
        CTX_TABLE, OUT, row, live, position, page, CC, CR, CS, CP, 6, 10 + B
    )
    if BOUNDARY:
        # PyTorch floors signed division, including prefix zero and negative inputs.
        previous = prefix - 1
        page_before = previous // PAGE - ((previous % PAGE) < 0).to(tl.int64)
        boundary = (page_before + 1) * PAGE
        crossed = live & (boundary < prefix + safe_accepted)
        count = tl.where(crossed, boundary - prefix, safe_accepted)
        # Even an invalid proposal must keep speculative gathers in bounds
        # while the host has yet to observe its verdict.
        tl.store(OUT + 10 + 3 * B + row, tl.minimum(tl.maximum(count, 0), Q), live)
        sr = _park_boundary_block(
            STATE_TABLE,
            row.to(tl.int64),
            page_before,
            crossed,
            state_block,
            SC,
            SR,
            SS,
            SP,
        )
        cr = _park_boundary_block(
            CTX_TABLE, row.to(tl.int64), page_before, crossed, ctx_block, CC, CR, CS, CP
        )
        tl.store(OUT + 10 + 4 * B + row, sr, live)
        tl.store(OUT + 10 + 5 * B + row, cr, live)
    # Duplicate destinations inside one pool would double-write a physical
    # row. The two pools are distinct tensors, so cross-pool rows never
    # collide; compare within each list only.
    pair = (row[:, None] < row[None, :]) & live[:, None] & live[None, :]
    state_dup_mask = pair & (state_block[:, None] == state_block[None, :])
    state_dup = tl.sum(tl.sum(state_dup_mask.to(tl.int32), 1), 0) > 0
    ctx_dup_mask = pair & (ctx_block[:, None] == ctx_block[None, :])
    ctx_dup = tl.sum(tl.sum(ctx_dup_mask.to(tl.int32), 1), 0) > 0
    verdict = (invalid | state_invalid | ctx_invalid | state_dup | ctx_dup).to(tl.int32)
    if SINGLE_BOUNDARY:
        # Q <= PAGE. A completed interior page immediately precedes the final
        # page. Starting on a boundary uses the initial state (offset zero).
        until_boundary = (PAGE - prefix % PAGE) % PAGE
        crossed = live & (until_boundary < safe_accepted)
        boundary_page = page - 1
        sb = _boundary_block(
            STATE_TABLE, row, boundary_page, crossed, state_block, SC, SR, SS, SP
        )
        cb = _boundary_block(
            CTX_TABLE, row, boundary_page, crossed, ctx_block, CC, CR, CS, CP
        )
        tl.store(
            OUT + 10 + 3 * B + row,
            tl.where(crossed, until_boundary, safe_accepted),
            live,
        )
        tl.store(OUT + 10 + 4 * B + row, sb, live)
        tl.store(OUT + 10 + 5 * B + row, cb, live)
        distinct = (
            tl.sum((live & ((sb != state_block) | (cb != ctx_block))).to(tl.int32), 0)
            > 0
        )
        verdict |= distinct.to(tl.int32) << 1
    tl.store(OUT, verdict)
    tl.store(OUT + 1, invalid)
