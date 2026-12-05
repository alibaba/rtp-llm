"""CP indexed cache IO. Callers own valid indices and unique destination slots.

The write kernels preserve the existing byte layouts and quantization steps;
collectives and stream/event ordering remain at the call site.
"""

import torch
import triton as tr
import triton.language as tl

from rtp_llm.models_py.triton_kernels.sparse_mla.fused_qk_rope_cat_cache_mla import (
    _ceil_positive_normal_to_pow2,
    _round_glm54_unit_fp8,
)


@tr.jit
def _div(x, y):
    return tl.inline_asm_elementwise(
        "div.rn.ftz.f32 $0, $1, $2;",
        "=f,f,f",
        [x, y],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@tr.jit
def _write(
    K,
    P,
    IDS,
    SLOTS,
    CACHE,
    ROWS,
    KS: tl.constexpr,
    PS: tl.constexpr,
    BS: tl.constexpr,
    CS: tl.constexpr,
    ES: tl.constexpr,
    POWER_OF_TWO_SCALES: tl.constexpr,
    UNIT_FP8_SCALES: tl.constexpr,
    HAS_RESTORE_IDS: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(SLOTS + row).to(tl.int64)
    if slot >= 0:
        if HAS_RESTORE_IDS:
            src = tl.load(IDS + row).to(tl.int64)
            src = tl.where(src < 0, src + ROWS, src)
        else:
            src = row.to(tl.int64)
        c = tl.arange(0, 512).reshape(4, 128)
        x = tl.load(K + src * KS + c).to(tl.float32)
        if UNIT_FP8_SCALES:
            scale = tl.full((4,), 1.0, tl.float32)
            quant = x.to(tl.float8e4nv)
        else:
            amax = tl.max(tl.where(x == x, tl.abs(x), 0.0), 1)
            scale = tl.maximum(amax * (1.0 / 448.0), 1.1754943508222875e-38)
            if POWER_OF_TWO_SCALES:
                scale = _ceil_positive_normal_to_pow2(scale)
            scaled = _div(x, scale[:, None])
            quant = tl.where(
                scaled == scaled, tl.minimum(tl.maximum(scaled, -448.0), 448.0), scaled
            ).to(tl.float8e4nv)
        base = (slot // BS) * CS + (slot % BS) * ES
        tl.store(CACHE + base + c, quant.to(tl.uint8, bitcast=True))
        tl.store(
            (CACHE + base + 512).to(tl.pointer_type(tl.float32)) + tl.arange(0, 4),
            scale,
        )
        r = tl.arange(0, 64)
        rope = tl.load(P + src * PS + r)
        if UNIT_FP8_SCALES:
            rope = _round_glm54_unit_fp8(rope)
        tl.store((CACHE + base + 528).to(tl.pointer_type(tl.bfloat16)) + r, rope)


def _ids(x, device):
    return (
        x is not None
        and x.device == device
        and x.dtype in (torch.int32, torch.int64)
        and x.is_contiguous()
    )


def try_indexed_cache_write(
    k, rope, ids, slots, cache, *, power_of_two_scales=False, unit_fp8_scales=False
):
    """Return False without writing if dtype/layout unsupported.

    Negative restore indices follow advanced indexing. Negative slots skip
    writes. All other indices must be in bounds, as in the CUDA caller.
    With power-of-two scales, quantize against the rounded scale stored in the row.
    Unit FP8 can omit restore indices when its inputs are in write order.
    """
    if power_of_two_scales and unit_fp8_scales:
        raise ValueError("Unit FP8 and power-of-two scaling are mutually exclusive")
    if ids is None:
        if not unit_fp8_scales or k.ndim != 2:
            return False
        rows = k.size(0)
    elif _ids(ids, k.device) and ids.ndim == 1:
        rows = ids.numel()
    else:
        return False
    if not (
        k.is_cuda
        and k.dtype == torch.bfloat16
        and k.ndim == 2
        and k.shape[1] == 512
        and k.stride(1) == 1
        and not k.requires_grad
        and _ids(slots, k.device)
        and slots.numel() == rows
        and cache.device == k.device
        and cache.dtype == torch.uint8
        and (unit_fp8_scales or cache.is_contiguous())
    ):
        return False
    if not (
        cache.ndim == 3
        and cache.shape[2] == 656
        and cache.stride(2) == 1
        and cache.stride(1) % 4 == 0
        and cache.stride(0) % 4 == 0
        and cache.data_ptr() % 4 == 0
        and rope.dtype == k.dtype
        and rope.device == k.device
        and rope.shape == (k.shape[0], 64)
        and rope.stride(1) == 1
        and not rope.requires_grad
    ):
        return False
    ps = rope.stride(0)
    if rows:
        _write[(rows,)](
            k,
            rope,
            ids,
            slots,
            cache,
            k.shape[0],
            k.stride(0),
            ps,
            cache.shape[1],
            cache.stride(0),
            cache.stride(1),
            power_of_two_scales,
            unit_fp8_scales,
            ids is not None,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return True


@tr.jit
def _gather_owned_rows(
    PAGES,
    TABLE,
    STARTS,
    IDS,
    LENS,
    OUT,
    N_ROWS,
    N_PAGES,
    PAGE_STRIDE,
    ROW_STRIDE,
    TABLE_STRIDE,
    PAGE_SIZE: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    REQUESTS: tl.constexpr,
    SEARCH_BITS: tl.constexpr,
    DENSE: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    if DENSE:
        owner = rows
    else:
        owner = tl.load(IDS + rows, rows < N_ROWS, other=0).to(tl.int64)
    # Upper bound chooses the last equal start, skipping empty requests.
    req = tl.full((ROWS,), -1, tl.int32)
    for i in tl.static_range(SEARCH_BITS):
        candidate = req + (1 << (SEARCH_BITS - 1 - i))
        start = tl.load(STARTS + candidate, candidate < REQUESTS, other=0)
        req = tl.where((candidate < REQUESTS) & (start <= owner), candidate, req)
    valid = rows < N_ROWS
    start = tl.load(STARTS + req, valid, other=0)
    offset = owner - start
    read = valid
    if DENSE:
        read = valid & (offset < tl.load(LENS + req, valid, other=0))
    page = tl.load(
        TABLE + req.to(tl.int64) * TABLE_STRIDE + offset // PAGE_SIZE, read, other=0
    ).to(tl.int64)
    page = tl.where(page < 0, page + N_PAGES, page)
    source = page * PAGE_STRIDE + (offset % PAGE_SIZE) * ROW_STRIDE
    cols = tl.arange(0, COLS)
    mask = valid[:, None] & (cols[None, :] < ROW_WIDTH)
    packed = tl.load(
        PAGES + source[:, None] + cols[None, :], mask & read[:, None], other=0
    )
    tl.store(OUT + rows[:, None] * ROW_WIDTH + cols[None, :], packed, mask)


def try_gather_owned_packed_rows(pages, table, starts, owner):
    """Gather CP's valid owner IDs directly to the outgoing packed NCCL buffer."""
    if not (
        pages.is_cuda
        and pages.dtype == torch.uint8
        and pages.ndim == 3
        and pages.size(2) == 656
        and pages.stride(2) == 1
        and pages.size(1) > 0
        and table.device == pages.device
        and table.dtype in (torch.int32, torch.int64)
        and table.ndim == 2
        and table.stride(1) == 1
        and 0 < table.size(0) <= 128
        and _ids(starts, pages.device)
        and starts.shape == (table.size(0),)
        and _ids(owner, pages.device)
        and owner.ndim == 1
    ):
        return None
    rows = owner.numel()
    result = pages.new_empty((rows, pages.size(2)))
    if rows:
        _gather_owned_rows[(tr.cdiv(rows, 8),)](
            pages,
            table,
            starts,
            owner,
            None,
            result,
            rows,
            pages.size(0),
            pages.stride(0),
            pages.stride(1),
            table.stride(0),
            pages.size(1),
            pages.size(2),
            table.size(0),
            table.size(0).bit_length(),
            False,
            8,
            1024,
            num_warps=4,
        )
    return result


def pack_padded_history(pages, table, starts, lengths, rows):
    """Copy actual rows in rank-major order and zero every padded output row."""
    pages = pages.view(torch.int32)
    payload = pages.new_empty((rows, pages.size(-1)))
    if rows:
        _gather_owned_rows[(tr.cdiv(rows, 8),)](
            pages,
            table,
            starts,
            None,
            lengths,
            payload,
            rows,
            pages.size(0),
            pages.stride(0),
            pages.stride(1),
            table.stride(0),
            pages.size(1),
            pages.size(2),
            table.size(0),
            table.size(0).bit_length(),
            True,
            8,
            tr.next_power_of_2(pages.size(2)),
            num_warps=4,
        )
    return payload.view(torch.uint8)


@tr.jit
def _join_loop_indices(
    G,
    S,
    OUT,
    ELEMENTS,
    OFFSET,
    G_STRIDE,
    S_STRIDE,
    K: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row = i // (K + W)
    col = i % (K + W)
    g = tl.load(
        G + row * G_STRIDE + col, (i < ELEMENTS) & (col < K), other=-1
    )
    s = tl.load(
        S + row * S_STRIDE + col - K, (i < ELEMENTS) & (col >= K), other=-1
    )
    joined = tl.where(col < K, g, tl.where(s >= 0, s + OFFSET, -1))
    tl.store(OUT + i, joined, i < ELEMENTS)


def try_join_loop_indices(global_indices, swa_indices, offset):
    if not (
        global_indices.is_cuda
        and global_indices.dtype == torch.int32
        and swa_indices.dtype == torch.int32
        and global_indices.device == swa_indices.device
        and global_indices.ndim == 2
        and swa_indices.ndim == 2
        and global_indices.size(0) == swa_indices.size(0)
        and global_indices.stride(1) == 1
        and swa_indices.stride(1) == 1
        and 0 <= offset < 2**31
    ):
        return None
    rows, k = global_indices.shape
    w = swa_indices.size(1)
    result = global_indices.new_empty((rows, 1, k + w))
    if result.numel():
        _join_loop_indices[(tr.cdiv(result.numel(), 256),)](
            global_indices,
            swa_indices,
            result,
            result.numel(),
            offset,
            global_indices.stride(0),
            swa_indices.stride(0),
            k,
            w,
            256,
        )
    return result
