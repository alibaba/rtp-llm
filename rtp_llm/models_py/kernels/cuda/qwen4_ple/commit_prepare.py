"""Select accepted PLE state and immutable undo directly from their owners.

Like vLLM's accepted-offset Mamba state copies, index the accepted window in
the kernel instead of materializing a concatenated history. RTP's prepare,
cross-rank consensus, tentative commit and rollback boundaries stay separate.
The caller must validate accept lengths and physical destinations first.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_values_kernel(
    ACCEPT,
    INITIAL,
    CANDIDATE,
    CONTEXT,
    IDS,
    STATE_POOL,
    CTX_POOL,
    STATE_BLOCKS,
    CTX_BLOCKS,
    VALUES,
    CTX_VALUES,
    UNDO,
    CTX_UNDO,
    LENGTH: tl.constexpr,
    WIDTH: tl.constexpr,
    CTX: tl.constexpr,
    I0: tl.constexpr,
    I1: tl.constexpr,
    I2: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    H0: tl.constexpr,
    H1: tl.constexpr,
    T0: tl.constexpr,
    T1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    accepted = tl.load(ACCEPT + row).to(tl.int64)
    index = tile * BLOCK + tl.arange(0, BLOCK)
    live = index < LENGTH * WIDTH
    position = accepted + index // WIDTH
    column = index % WIDTH
    previous = tl.load(
        INITIAL + row * I0 + position * I1 + column * I2,
        live & (position < LENGTH),
        other=0,
    )
    candidate = tl.load(
        CANDIDATE + row * C0 + (position - LENGTH) * C1 + column * C2,
        live & (position >= LENGTH),
        other=0,
    )
    tl.store(
        VALUES + row * LENGTH * WIDTH + index,
        tl.where(position < LENGTH, previous, candidate),
        live,
    )
    state_block = tl.load(STATE_BLOCKS + row).to(tl.int64)
    original = tl.load(STATE_POOL + state_block * LENGTH * WIDTH + index, live, other=0)
    tl.store(UNDO + row * LENGTH * WIDTH + index, original, live)
    if tile == 0:
        offset = tl.arange(0, BLOCK)
        context_position = accepted + offset
        previous_context = tl.load(
            CONTEXT + row * H0 + context_position * H1,
            (offset < CTX) & (context_position < CTX),
            other=0,
        )
        candidate_context = tl.load(
            IDS + row * T0 + (context_position - CTX) * T1,
            (offset < CTX) & (context_position >= CTX),
            other=0,
        )
        tl.store(
            CTX_VALUES + row * CTX + offset,
            tl.where(context_position < CTX, previous_context, candidate_context),
            offset < CTX,
        )
        ctx_block = tl.load(CTX_BLOCKS + row).to(tl.int64)
        original_context = tl.load(
            CTX_POOL + ctx_block * CTX + offset, offset < CTX, other=0
        )
        tl.store(CTX_UNDO + row * CTX + offset, original_context, offset < CTX)


def prepare_commit_values(
    initial,
    candidate,
    context,
    ids,
    state_pool,
    ctx_pool,
    accepted,
    state_blocks,
    ctx_blocks,
):
    """Return (state, context, undo state, undo context), or None for fallback.

    No persistent writes or host synchronization occur here. All four outputs
    own their storage; undo never aliases either pool or selected values.
    The transaction owner checks all destinations (including duplicates) before
    calling this function and synchronizes before publishing its prepare plan.
    """
    tensors = (
        initial,
        candidate,
        context,
        ids,
        state_pool,
        ctx_pool,
        accepted,
        state_blocks,
        ctx_blocks,
    )
    if not (
        torch.version.hip is None
        and all(t.is_cuda and t.device == accepted.device for t in tensors)
        and initial.dtype == candidate.dtype == state_pool.dtype == torch.bfloat16
        and context.dtype == ids.dtype == ctx_pool.dtype == torch.int64
        and accepted.dtype == state_blocks.dtype == ctx_blocks.dtype == torch.int64
        and accepted.ndim == state_blocks.ndim == ctx_blocks.ndim == 1
        and accepted.is_contiguous()
        and state_blocks.is_contiguous()
        and ctx_blocks.is_contiguous()
        and initial.ndim == candidate.ndim == state_pool.ndim == 3
        and context.ndim == ids.ndim == ctx_pool.ndim == 2
        and 0 < accepted.numel() <= 32
        and state_blocks.numel() == ctx_blocks.numel() == accepted.numel()
        and initial.shape[0]
        == candidate.shape[0]
        == context.shape[0]
        == ids.shape[0]
        == accepted.numel()
        and initial.shape[2] == candidate.shape[2] == state_pool.shape[2]
        and initial.shape[1:] == state_pool.shape[1:]
        and context.shape[1] == ctx_pool.shape[1]
        and candidate.shape[1] == ids.shape[1]
        and 0 < candidate.shape[1] <= 32
        and min(initial.shape[1:]) > 0
        and 0 < context.shape[1] <= 32
        and state_pool.is_contiguous()
        and ctx_pool.is_contiguous()
    ):
        return None
    batch, length, width = initial.shape
    values = torch.empty(initial.shape, dtype=initial.dtype, device=initial.device)
    ctx_values = torch.empty(context.shape, dtype=context.dtype, device=context.device)
    undo, ctx_undo = torch.empty_like(values), torch.empty_like(ctx_values)
    _prepare_values_kernel[(batch, triton.cdiv(length * width, 512))](
        accepted,
        initial,
        candidate,
        context,
        ids,
        state_pool,
        ctx_pool,
        state_blocks,
        ctx_blocks,
        values,
        ctx_values,
        undo,
        ctx_undo,
        length,
        width,
        context.shape[1],
        *initial.stride(),
        *candidate.stride(),
        *context.stride(),
        *ids.stride(),
        512,
        num_warps=4,
    )
    return values, ctx_values, undo, ctx_undo


@triton.jit
def _prepare_boundary_metadata_kernel(
    PREFIXES,
    ACCEPTED,
    STATE_TABLE,
    CTX_TABLE,
    FINAL_STATE_BLOCKS,
    FINAL_CTX_BLOCKS,
    OUT_BASE,
    OUT_STATE_BLOCKS,
    OUT_CTX_BLOCKS,
    BATCH: tl.constexpr,
    STATE_COLS: tl.constexpr,
    CTX_COLS: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    CTX_STRIDE: tl.constexpr,
    STATE_POOL_SIZE: tl.constexpr,
    CTX_POOL_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.arange(0, BLOCK)
    mask = row < BATCH
    prefix = tl.load(PREFIXES + row, mask, other=0).to(tl.int64)
    acc = tl.load(ACCEPTED + row, mask, other=0).to(tl.int64)
    start_page = (prefix - 1) // PAGE_SIZE
    final_page = (prefix + acc - 1) // PAGE_SIZE
    boundary = (start_page + OFFSET + 1) * PAGE_SIZE
    crossed = boundary < (prefix + acc)
    base = tl.where(crossed, boundary - prefix, acc)
    page = tl.where(crossed, start_page + OFFSET, final_page)
    s_col = tl.minimum(tl.maximum(page, 0), STATE_COLS - 1)
    c_col = tl.minimum(tl.maximum(page, 0), CTX_COLS - 1)
    s_blk = tl.load(STATE_TABLE + row * STATE_STRIDE + s_col, mask, other=0).to(
        tl.int64
    )
    c_blk = tl.load(CTX_TABLE + row * CTX_STRIDE + c_col, mask, other=0).to(tl.int64)
    in_s = (page >= 0) & (page < STATE_COLS) & (s_blk > 0) & (s_blk < STATE_POOL_SIZE)
    in_c = (page >= 0) & (page < CTX_COLS) & (c_blk > 0) & (c_blk < CTX_POOL_SIZE)
    fin_s = tl.load(FINAL_STATE_BLOCKS + row, mask, other=0).to(tl.int64)
    fin_c = tl.load(FINAL_CTX_BLOCKS + row, mask, other=0).to(tl.int64)
    tl.store(OUT_BASE + row, base, mask)
    tl.store(OUT_STATE_BLOCKS + row, tl.where(in_s, s_blk, fin_s), mask)
    tl.store(OUT_CTX_BLOCKS + row, tl.where(in_c, c_blk, fin_c), mask)


def prepare_boundary_metadata(
    prefixes: torch.Tensor,
    accepted: torch.Tensor,
    state_table: torch.Tensor,
    ctx_table: torch.Tensor,
    final_state_blocks: torch.Tensor,
    final_ctx_blocks: torch.Tensor,
    state_pool_size: int,
    ctx_pool_size: int,
    page_size: int,
    offset: int,
):
    batch = prefixes.numel()
    if not (
        torch.version.hip is None
        and not torch.are_deterministic_algorithms_enabled()
        and all(
            t is not None and t.is_cuda and t.device == prefixes.device
            for t in (
                prefixes,
                accepted,
                state_table,
                ctx_table,
                final_state_blocks,
                final_ctx_blocks,
            )
        )
        and 0 < batch <= 32
        and page_size > 0
        and prefixes.dtype
        == accepted.dtype
        == final_state_blocks.dtype
        == final_ctx_blocks.dtype
        == torch.int64
        and prefixes.is_contiguous()
        and accepted.is_contiguous()
        and final_state_blocks.is_contiguous()
        and final_ctx_blocks.is_contiguous()
        and state_table.ndim == 2
        and ctx_table.ndim == 2
        and state_table.shape[0] >= batch
        and ctx_table.shape[0] >= batch
        and state_table.stride(1) == 1
        and ctx_table.stride(1) == 1
        and state_table.shape[1] > 0
        and ctx_table.shape[1] > 0
    ):
        return None
    out_base = torch.empty(batch, dtype=torch.int64, device=prefixes.device)
    out_state = torch.empty(batch, dtype=torch.int64, device=prefixes.device)
    out_ctx = torch.empty(batch, dtype=torch.int64, device=prefixes.device)
    _prepare_boundary_metadata_kernel[(1,)](
        prefixes,
        accepted,
        state_table,
        ctx_table,
        final_state_blocks,
        final_ctx_blocks,
        out_base,
        out_state,
        out_ctx,
        batch,
        state_table.shape[1],
        ctx_table.shape[1],
        state_table.stride(0),
        ctx_table.stride(0),
        state_pool_size,
        ctx_pool_size,
        page_size,
        offset,
        triton.next_power_of_2(batch),
        num_warps=1,
    )
    return out_base, out_state, out_ctx


@triton.jit
def _commit_pair_kernel(
    STATE_POOL,
    CTX_POOL,
    STATE_BLOCKS,
    CTX_BLOCKS,
    STATE_VALUES,
    CTX_VALUES,
    LENGTH_WIDTH: tl.constexpr,
    CTX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    idx = tile * BLOCK + tl.arange(0, BLOCK)
    live = idx < LENGTH_WIDTH
    sb = tl.load(STATE_BLOCKS + row).to(tl.int64)
    val = tl.load(STATE_VALUES + row * LENGTH_WIDTH + idx, live, other=0)
    tl.store(STATE_POOL + sb * LENGTH_WIDTH + idx, val, live)
    if tile == 0:
        off = tl.arange(0, BLOCK)
        cm = off < CTX
        cb = tl.load(CTX_BLOCKS + row).to(tl.int64)
        cval = tl.load(CTX_VALUES + row * CTX + off, cm, other=0)
        tl.store(CTX_POOL + cb * CTX + off, cval, cm)


def commit_pair_values(
    state_pool: torch.Tensor,
    ctx_pool: torch.Tensor,
    state_blocks: torch.Tensor,
    ctx_blocks: torch.Tensor,
    state_values: torch.Tensor,
    ctx_values: torch.Tensor,
) -> bool:
    if not (
        torch.version.hip is None
        and not torch.are_deterministic_algorithms_enabled()
        and all(
            t.is_cuda and t.device == state_pool.device and t.is_contiguous()
            for t in (
                state_pool,
                ctx_pool,
                state_blocks,
                ctx_blocks,
                state_values,
                ctx_values,
            )
        )
        and state_pool.ndim == state_values.ndim == 3
        and ctx_pool.ndim == ctx_values.ndim == 2
        and state_blocks.ndim == ctx_blocks.ndim == 1
        and state_blocks.dtype == ctx_blocks.dtype == torch.int64
        and state_values.shape[0]
        == ctx_values.shape[0]
        == state_blocks.numel()
        == ctx_blocks.numel()
        and 0 < state_blocks.numel() <= 32
        and state_pool.shape[1:] == state_values.shape[1:]
        and ctx_pool.shape[1] == ctx_values.shape[1]
        and ctx_pool.shape[1] <= 512
    ):
        return False
    batch = state_blocks.numel()
    lw = state_values.shape[1] * state_values.shape[2]
    _commit_pair_kernel[(batch, triton.cdiv(lw, 512))](
        state_pool,
        ctx_pool,
        state_blocks,
        ctx_blocks,
        state_values,
        ctx_values,
        lw,
        ctx_values.shape[1],
        512,
        num_warps=4,
    )
    return True
