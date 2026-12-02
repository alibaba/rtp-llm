"""Produce the target's per-query position geometry from live device prefixes."""

import torch
import triton
import triton.language as tl


@triton.jit
def _target_metadata(
    PREFIX,
    VISIBLE,
    COMPRESSED,
    QUERY,
    START,
    N: tl.constexpr,
    Q: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    prefix = tl.load(PREFIX + row // Q, row < N, other=0)
    visible = (prefix + row % Q + 1).to(tl.int32)
    query = (visible - 1).to(tl.int32).to(tl.int64)
    tl.store(VISIBLE + row, visible, row < N)
    tl.store(COMPRESSED + row, visible >> 2, row < N)
    tl.store(QUERY + row, query, row < N)
    tl.store(START + row, query - (query & 3), row < N)


def try_target_metadata(prefixes, query_len, ratio):
    if not (
        prefixes.is_cuda
        and torch.version.hip is None
        and torch.cuda.get_device_capability(prefixes.device) == (12, 0)
        and prefixes.dtype == torch.int32
        and prefixes.ndim == 1
        and prefixes.is_contiguous()
        and prefixes.numel() > 0
        and 1 <= query_len <= 4
        and ratio == 4
        and prefixes.numel() * query_len <= 128
    ):
        return None
    shape = (prefixes.numel(), query_len)
    visible = torch.empty(shape, device=prefixes.device, dtype=torch.int32)
    compressed = torch.empty_like(visible)
    query = torch.empty(shape, device=prefixes.device, dtype=torch.int64)
    starts = torch.empty_like(query)
    _target_metadata[(triton.cdiv(visible.numel(), 128),)](
        prefixes,
        visible,
        compressed,
        query,
        starts,
        N=visible.numel(),
        Q=query_len,
        BLOCK=128,
        num_warps=4,
    )
    return visible, compressed, query.reshape(-1), starts.reshape(-1)


@triton.jit
def _target_metadata_masked(
    PREFIX,
    KV_TABLE,
    STATE_TABLE,
    VISIBLE,
    COMPRESSED,
    QUERY,
    START,
    KV_STRIDE: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    STATE_WIDTH: tl.constexpr,
    Q: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    req = tl.program_id(0)
    active = tl.zeros((), dtype=tl.int32)
    for off in range(0, KV_WIDTH, BLOCK_C):
        col = off + tl.arange(0, BLOCK_C)
        val = tl.load(KV_TABLE + req * KV_STRIDE + col, mask=col < KV_WIDTH, other=0)
        active = active | tl.max((val != 0).to(tl.int32), axis=0)
    for off in range(0, STATE_WIDTH, BLOCK_C):
        col = off + tl.arange(0, BLOCK_C)
        val = tl.load(
            STATE_TABLE + req * STATE_STRIDE + col, mask=col < STATE_WIDTH, other=0
        )
        active = active | tl.max((val != 0).to(tl.int32), axis=0)
    prefix = tl.load(PREFIX + req)
    q_idx = tl.arange(0, 4)
    in_q = q_idx < Q
    visible = (prefix + q_idx + 1).to(tl.int32)
    query = (visible - 1).to(tl.int64)
    start = query - (query & 3)
    vis_masked = tl.where(active != 0, visible, 0)
    comp_masked = tl.where(active != 0, visible >> 2, 0)
    out_off = req * Q + q_idx
    tl.store(VISIBLE + out_off, vis_masked, mask=in_q)
    tl.store(COMPRESSED + out_off, comp_masked, mask=in_q)
    tl.store(QUERY + out_off, query, mask=in_q)
    tl.store(START + out_off, start, mask=in_q)


def try_target_metadata_masked(prefixes, kv_table, state_table, query_len, ratio):
    """Fused target metadata + padded-row active masking in one launch."""
    if not (
        prefixes.is_cuda
        and torch.version.hip is None
        and torch.cuda.get_device_capability(prefixes.device) == (12, 0)
        and prefixes.dtype == torch.int32
        and prefixes.ndim == 1
        and prefixes.is_contiguous()
        and prefixes.numel() > 0
        and 1 <= query_len <= 4
        and ratio == 4
        and prefixes.numel() * query_len <= 128
        and kv_table.is_cuda
        and state_table.is_cuda
        and kv_table.device == state_table.device == prefixes.device
        and kv_table.dtype == state_table.dtype == torch.int32
        and kv_table.ndim == state_table.ndim == 2
        and kv_table.shape[0] == state_table.shape[0] == prefixes.numel()
        and kv_table.stride(1) == state_table.stride(1) == 1
        and kv_table.shape[1] > 0
        and state_table.shape[1] > 0
    ):
        return None
    batch = int(prefixes.numel())
    shape = (batch, query_len)
    visible = torch.empty(shape, device=prefixes.device, dtype=torch.int32)
    compressed = torch.empty_like(visible)
    query = torch.empty(shape, device=prefixes.device, dtype=torch.int64)
    starts = torch.empty_like(query)
    _target_metadata_masked[(batch,)](
        prefixes,
        kv_table,
        state_table,
        visible,
        compressed,
        query,
        starts,
        KV_STRIDE=kv_table.stride(0),
        KV_WIDTH=kv_table.shape[1],
        STATE_STRIDE=state_table.stride(0),
        STATE_WIDTH=state_table.shape[1],
        Q=query_len,
        BLOCK_C=128,
        num_warps=4,
    )
    return visible, compressed, query.reshape(-1), starts.reshape(-1)


@triton.jit
def _mask_target_kv_lens(
    VISIBLE,
    TABLE,
    OUT,
    TABLE_STRIDE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    Q: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    req = tl.program_id(0)
    active = tl.zeros((), dtype=tl.int32)
    for off in range(0, TABLE_WIDTH, BLOCK_C):
        col = off + tl.arange(0, BLOCK_C)
        val = tl.load(TABLE + req * TABLE_STRIDE + col, mask=col < TABLE_WIDTH, other=0)
        active = active | tl.max((val != 0).to(tl.int32), axis=0)
    q_idx = tl.arange(0, 4)
    in_q = q_idx < Q
    off = req * Q + q_idx
    vis = tl.load(VISIBLE + off, mask=in_q, other=0)
    tl.store(OUT + off, tl.where(active != 0, vis, 0), mask=in_q)


def try_mask_target_kv_lens(visible, block_table):
    """Mask [B, Q] int32 visible lengths by active rows in block_table in one launch."""
    if not (
        visible.is_cuda
        and block_table.is_cuda
        and visible.device == block_table.device
        and torch.version.hip is None
        and torch.cuda.get_device_capability(visible.device) == (12, 0)
        and visible.dtype == block_table.dtype == torch.int32
        and visible.ndim == block_table.ndim == 2
        and visible.is_contiguous()
        and block_table.stride(1) == 1
        and visible.shape[0] == block_table.shape[0]
        and visible.shape[0] > 0
        and 1 <= visible.shape[1] <= 4
        and block_table.shape[1] > 0
    ):
        return None
    out = torch.empty_like(visible)
    _mask_target_kv_lens[(visible.shape[0],)](
        visible,
        block_table,
        out,
        TABLE_STRIDE=block_table.stride(0),
        TABLE_WIDTH=block_table.shape[1],
        Q=visible.shape[1],
        BLOCK_C=128,
        num_warps=4,
    )
    return out
