"""Optional one-launch validation of QSA indexer cache block tables."""

import torch
import triton
import triton.language as tl

_MAX_ELEMENTS = 4096


@triton.jit
def _validate_required_blocks_kernel(
    table_ptr,
    required_ptr,
    result_ptr,
    TABLE_ROW_STRIDE: tl.constexpr,
    TABLE_COL_STRIDE: tl.constexpr,
    REQUIRED_STRIDE: tl.constexpr,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    POOL_BLOCKS: tl.constexpr,
    N: tl.constexpr,
):
    offset = tl.arange(0, N)
    row = offset // WIDTH
    column = offset % WIDTH
    active = offset < BATCH * WIDTH
    required = tl.load(required_ptr + row * REQUIRED_STRIDE, mask=active, other=0)
    block = tl.load(
        table_ptr + row * TABLE_ROW_STRIDE + column * TABLE_COL_STRIDE,
        mask=active,
        other=0,
    )
    flags = (
        (tl.max((active & (required < 0)).to(tl.int32), 0))
        | (tl.max((active & (required > WIDTH)).to(tl.int32), 0) << 1)
        | (
            tl.max(
                (
                    active
                    & (column < required)
                    & ((block <= 0) | (block >= POOL_BLOCKS))
                ).to(tl.int32),
                0,
            )
            << 2
        )
    )
    tl.store(result_ptr, flags)


def is_supported(table: torch.Tensor, required_columns: torch.Tensor) -> bool:
    """Keep the one-program reduction bounded; other shapes use the Torch path."""
    return (
        table.is_cuda
        and torch.version.hip is None
        and required_columns.is_cuda
        and table.device == required_columns.device
        and table.dtype == torch.int32
        and required_columns.dtype == torch.int32
        and table.dim() == 2
        and required_columns.dim() == 1
        and table.shape[0] == required_columns.numel()
        and 0 < table.shape[0] * table.shape[1] <= _MAX_ELEMENTS
    )


def required_block_flags(
    table: torch.Tensor, required_columns: torch.Tensor, pool_blocks: int
) -> torch.Tensor:
    """Return device error bits for combination with other write preflights."""
    batch, width = table.shape
    result = torch.empty((), dtype=torch.int32, device=table.device)
    _validate_required_blocks_kernel[(1,)](
        table,
        required_columns,
        result,
        TABLE_ROW_STRIDE=table.stride(0),
        TABLE_COL_STRIDE=table.stride(1),
        REQUIRED_STRIDE=required_columns.stride(0),
        BATCH=batch,
        WIDTH=width,
        POOL_BLOCKS=pool_blocks,
        N=triton.next_power_of_2(batch * width),
    )
    return result


@triton.jit
def _prefix_rows(
    Cu,
    Prefix,
    Logical,
    Visible,
    Compressed,
    WIDTH: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    request = tl.program_id(1)
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    begin = tl.load(Cu + request).to(tl.int64)
    length = tl.load(Cu + request + 1).to(tl.int64) - begin
    pos = tl.load(Prefix + request) + offset
    valid = offset < length
    slot = request.to(tl.int64) * WIDTH + offset
    visible = tl.where(valid, pos + 1, 0)
    tl.store(Logical + begin + offset, pos, valid)
    tl.store(Visible + slot, visible, offset < WIDTH)
    tl.store(Compressed + slot, visible // RATIO, offset < WIDTH)


def prefix_rows(cu, prefixes, tokens, width, ratio):
    batch = prefixes.numel()
    logical = torch.empty(tokens, dtype=torch.int64, device=cu.device)
    visible = torch.empty((batch, width), dtype=torch.int64, device=cu.device)
    compressed = torch.empty((batch, width), dtype=torch.int32, device=cu.device)
    _prefix_rows[(triton.cdiv(width, 128), batch)](
        cu, prefixes, logical, visible, compressed, width, ratio, 128
    )
    return logical, visible, compressed


@triton.jit
def _incremental_page_flags(
    Cu,
    KvCu,
    Expected,
    ExpectedKv,
    Prefix,
    Kv,
    State,
    Flags,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    STATE_WIDTH: tl.constexpr,
    KV_ROW,
    KV_COL,
    STATE_ROW,
    STATE_COL,
    CU_STRIDE,
    KVCU_STRIDE,
    KV_BLOCKS,
    STATE_BLOCKS,
    KV_PAGE: tl.constexpr,
    STATE_PAGE: tl.constexpr,
    RATIO: tl.constexpr,
    LOCAL_KV: tl.constexpr,
    N: tl.constexpr,
    NB: tl.constexpr,
):
    i = tl.arange(0, NB)
    cu = tl.load(Cu + i * CU_STRIDE, i <= BATCH, other=0)
    expected = tl.load(Expected + i, i <= BATCH, other=0)
    bad_cu = tl.max((cu != expected).to(tl.int32), 0)
    kv_cu = tl.load(KvCu + i * KVCU_STRIDE, i <= BATCH, other=0)
    if LOCAL_KV:
        # A draft prefix build can use local cumulative KV coordinates.
        end = tl.load(KvCu + (i + 1) * KVCU_STRIDE, i < BATCH, other=0)
        bad_kv_cu = tl.max(((i < BATCH) & (end < kv_cu)).to(tl.int32), 0)
    else:
        expected_kv = tl.load(ExpectedKv + i, i <= BATCH, other=0)
        bad_kv_cu = tl.max((kv_cu != expected_kv).to(tl.int32), 0)

    entry = tl.arange(0, N)
    row, col = entry // WIDTH, entry % WIDTH
    live = row < BATCH
    start = tl.load(Prefix + row, live, other=0).to(tl.int64)
    begin = tl.load(Expected + row, live, other=0)
    finish = tl.load(Expected + row + 1, live, other=0)
    end = start + (finish - begin)
    kv_end = tl.cdiv(end // RATIO, KV_PAGE // RATIO)
    state_begin = (start // RATIO * RATIO) // STATE_PAGE
    state_end = tl.cdiv(end, STATE_PAGE)
    use_kv = live & (col < kv_end) & (col < KV_WIDTH)
    use_state = live & (col >= state_begin) & (col < state_end) & (col < STATE_WIDTH)
    k = tl.load(Kv + row.to(tl.int64) * KV_ROW + col * KV_COL, use_kv, other=0)
    s = tl.load(
        State + row.to(tl.int64) * STATE_ROW + col * STATE_COL, use_state, other=0
    )
    flags = (
        bad_cu
        | (bad_kv_cu << 1)
        | (tl.max((live & (kv_end > KV_WIDTH)).to(tl.int32), 0) << 2)
        | (tl.max((use_kv & ((k <= 0) | (k >= KV_BLOCKS))).to(tl.int32), 0) << 3)
        | (tl.max((live & (state_end > STATE_WIDTH)).to(tl.int32), 0) << 4)
        | (tl.max((use_state & ((s <= 0) | (s >= STATE_BLOCKS))).to(tl.int32), 0) << 5)
    )
    tl.store(Flags, flags)


def incremental_page_flags(
    cu,
    kv_cu,
    expected,
    expected_kv,
    prefixes,
    kv,
    state,
    kv_blocks,
    state_blocks,
    kv_page,
    state_page,
    ratio,
    local_kv,
):
    batch = prefixes.numel()
    width = max(kv.shape[1], state.shape[1])
    if batch * width > _MAX_ELEMENTS:
        return None
    flags = torch.empty((), device=cu.device, dtype=torch.int32)
    _incremental_page_flags[(1,)](
        cu,
        kv_cu,
        expected,
        expected_kv,
        prefixes,
        kv,
        state,
        flags,
        batch,
        width,
        kv.shape[1],
        state.shape[1],
        *kv.stride(),
        *state.stride(),
        cu.stride(0),
        kv_cu.stride(0),
        kv_blocks,
        state_blocks,
        kv_page,
        state_page,
        ratio,
        local_kv,
        triton.next_power_of_2(batch * width),
        triton.next_power_of_2(batch + 1),
        num_warps=4,
    )
    return flags
