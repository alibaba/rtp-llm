"""Blackwell (SM103) Triton kernels for Inkling-2 DFlash / RNN-Markov MTP."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.triton_kernels.common.dflash_attention import (
    DFlashCacheLayout,
    dflash_write_paged_kv,
)

_LOG2_E = 1.4426950408889634
_DFLASH_NUM_SPLITS = 8


@triton.jit
def _bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _mix_rmsnorm_kernel(
    X, ALPHA, WEIGHT, OUT, ROW_STRIDE, TAP_STRIDE, HIDDEN_STRIDE, OUT_ROW_STRIDE,
    TAPS: tl.constexpr, HIDDEN: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, BLOCK)
    mask = h < HIDDEN
    mixed = tl.zeros((BLOCK,), dtype=tl.float32)
    for tap in tl.static_range(TAPS):
        x = tl.load(X + row * ROW_STRIDE + tap * TAP_STRIDE + h * HIDDEN_STRIDE, mask=mask, other=0.0).to(tl.float32)
        mixed += x * tl.load(ALPHA + tap).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(mixed * mixed, 0) / HIDDEN + EPS)
    weight = tl.load(WEIGHT + h, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT + row * OUT_ROW_STRIDE + h, mixed * inv_rms * weight, mask=mask)


def mix_rmsnorm(targets: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rows, taps, hidden = targets.shape
    if rows == 0:
        return targets.new_empty((0, hidden))
    if alpha.shape != (taps,) or not alpha.is_contiguous():
        raise ValueError(f"alpha shape {tuple(alpha.shape)} != ({taps},) or non-contiguous")
    if weight.shape != (hidden,) or not weight.is_contiguous():
        raise ValueError(f"weight shape {tuple(weight.shape)} != ({hidden},) or non-contiguous")
    out = targets.new_empty((rows, hidden))
    block = triton.next_power_of_2(hidden)
    _mix_rmsnorm_kernel[(rows,)](
        targets, alpha, weight, out, targets.stride(0), targets.stride(1), targets.stride(2), out.stride(0),
        TAPS=taps, HIDDEN=hidden, EPS=eps, BLOCK=block, num_warps=8 if block >= 2048 else 4,
    )
    return out


@triton.jit
def _rmsnorm_neox_rope_kernel(
    X, WEIGHT, INV_FREQ, POS, OUT, X_T_STRIDE, X_H_STRIDE, OUT_T_STRIDE, OUT_H_STRIDE, POS_STRIDE,
    HEAD_DIM: tl.constexpr, HALF_DIM: tl.constexpr, EPS: tl.constexpr,
):
    tok, head = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    d = tl.arange(0, HALF_DIM)
    x_ptr = X + tok * X_T_STRIDE + head * X_H_STRIDE
    x0, x1 = tl.load(x_ptr + d).to(tl.float32), tl.load(x_ptr + HALF_DIM + d).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x0 * x0 + x1 * x1, 0) / HEAD_DIM + EPS)
    n0 = _bf16(x0 * inv_rms * tl.load(WEIGHT + d).to(tl.float32))
    n1 = _bf16(x1 * inv_rms * tl.load(WEIGHT + HALF_DIM + d).to(tl.float32))
    angle = tl.load(POS + tok * POS_STRIDE).to(tl.float32) * tl.load(INV_FREQ + d).to(tl.float32)
    cos_v, sin_v = tl.cos(angle), tl.sin(angle)
    out_ptr = OUT + tok * OUT_T_STRIDE + head * OUT_H_STRIDE
    tl.store(out_ptr + d, n0 * cos_v - n1 * sin_v)
    tl.store(out_ptr + HALF_DIM + d, n1 * cos_v + n0 * sin_v)


def rmsnorm_neox_rope(
    x: torch.Tensor, weight: torch.Tensor, inv_freq: torch.Tensor, positions: torch.Tensor,
    eps: float = 1e-6, inplace: bool = False,
) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError(f"Expected 3D [T, H, D] tensor, got {tuple(x.shape)}")
    num_tokens, num_heads, head_dim = x.shape
    if num_tokens == 0 or num_heads == 0:
        return x if inplace else x.clone()
    if head_dim & (head_dim - 1) != 0 or head_dim < 2:
        raise ValueError(f"head_dim must be a power of 2 >= 2, got {head_dim}")
    half_dim = head_dim // 2
    if weight.shape != (head_dim,) or not weight.is_contiguous():
        raise ValueError(f"Invalid RMSNorm weight shape {tuple(weight.shape)}")
    if inv_freq.shape != (half_dim,) or not inv_freq.is_contiguous():
        raise ValueError(f"Invalid inv_freq shape {tuple(inv_freq.shape)}")
    if int(positions.numel()) < num_tokens:
        raise ValueError(f"positions numel={positions.numel()} < num_tokens={num_tokens}")
    out = x if inplace else torch.empty_like(x)
    pos_flat = positions.reshape(-1)
    _rmsnorm_neox_rope_kernel[(num_tokens, num_heads)](
        x, weight, inv_freq, pos_flat, out, x.stride(0), x.stride(1), out.stride(0), out.stride(1),
        pos_flat.stride(0), HEAD_DIM=head_dim, HALF_DIM=half_dim, EPS=eps, num_warps=1,
    )
    return out


def scatter_draft_kv(
    k: torch.Tensor, v: torch.Tensor, kv_cache_base: torch.Tensor,
    block_table: torch.Tensor, req_ids: torch.Tensor, positions: torch.Tensor,
) -> None:
    if k.shape[0] == 0 or k.shape[1] == 0 or int(kv_cache_base.shape[0]) == 0:
        return
    dflash_write_paged_kv(
        k, v, kv_cache_base, block_table,
        req_ids.reshape(-1).contiguous(), positions.reshape(-1).contiguous(),
        cache_layout=DFlashCacheLayout.CUDA,
    )


@triton.jit
def _scatter_f_rnn_kernel(
    SRC, CACHE_BASE, BT, REQ_IDS, POS, SRC_ROW_STRIDE, CACHE_BLK_STRIDE, BT_B_STRIDE,
    HIDDEN_SIZE: tl.constexpr, MAX_BLOCKS: tl.constexpr, TOKENS_PER_BLOCK: tl.constexpr, BLOCK_H: tl.constexpr,
):
    tok, tile = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    req_id, pos = tl.load(REQ_IDS + tok).to(tl.int64), tl.load(POS + tok).to(tl.int64)
    if req_id < 0 or pos < 0:
        return
    blk_idx = pos // TOKENS_PER_BLOCK
    if blk_idx >= MAX_BLOCKS:
        return
    phys_blk = tl.load(BT + req_id * BT_B_STRIDE + blk_idx).to(tl.int64)
    if phys_blk < 0:
        return
    blk_off = pos - blk_idx * TOKENS_PER_BLOCK
    h = tile * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h < HIDDEN_SIZE
    val = tl.load(SRC + tok * SRC_ROW_STRIDE + h, mask=mask, other=0.0)
    tl.store(CACHE_BASE + phys_blk * CACHE_BLK_STRIDE + blk_off * HIDDEN_SIZE + h, val, mask=mask)


def scatter_f_rnn(
    f_rnn: torch.Tensor, f_rnn_cache_base: torch.Tensor, block_table: torch.Tensor,
    req_ids: torch.Tensor, positions: torch.Tensor, tokens_per_block: int,
) -> None:
    num_tokens, hidden_size = f_rnn.shape
    if num_tokens == 0 or int(f_rnn_cache_base.shape[0]) == 0:
        return
    block_h = 1024
    _scatter_f_rnn_kernel[(num_tokens, triton.cdiv(hidden_size, block_h))](
        f_rnn, f_rnn_cache_base, block_table, req_ids.reshape(-1).contiguous(), positions.reshape(-1).contiguous(),
        f_rnn.stride(0), f_rnn_cache_base.stride(0), block_table.stride(0),
        HIDDEN_SIZE=hidden_size, MAX_BLOCKS=int(block_table.shape[1]),
        TOKENS_PER_BLOCK=tokens_per_block, BLOCK_H=block_h, num_warps=4,
    )


@triton.jit
def _gather_f_rnn_kernel(
    CACHE_BASE, BT, PREFIX_LENS, OUT, CACHE_BLK_STRIDE, BT_B_STRIDE, OUT_ROW_STRIDE,
    HIDDEN_SIZE: tl.constexpr, MAX_BLOCKS: tl.constexpr, TOKENS_PER_BLOCK: tl.constexpr, BLOCK_H: tl.constexpr,
):
    b, tile = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    pos = tl.load(PREFIX_LENS + b).to(tl.int64) - 1
    h = tile * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h < HIDDEN_SIZE
    out_ptr = OUT + b * OUT_ROW_STRIDE + h
    if pos < 0:
        tl.store(out_ptr, tl.zeros((BLOCK_H,), dtype=OUT.dtype.element_ty), mask=mask)
        return
    blk_idx = pos // TOKENS_PER_BLOCK
    if blk_idx >= MAX_BLOCKS:
        tl.store(out_ptr, tl.zeros((BLOCK_H,), dtype=OUT.dtype.element_ty), mask=mask)
        return
    phys_blk = tl.load(BT + b * BT_B_STRIDE + blk_idx).to(tl.int64)
    if phys_blk < 0:
        tl.store(out_ptr, tl.zeros((BLOCK_H,), dtype=OUT.dtype.element_ty), mask=mask)
        return
    blk_off = pos - blk_idx * TOKENS_PER_BLOCK
    val = tl.load(CACHE_BASE + phys_blk * CACHE_BLK_STRIDE + blk_off * HIDDEN_SIZE + h, mask=mask, other=0.0)
    tl.store(out_ptr, val, mask=mask)


def gather_f_rnn(
    f_rnn_cache_base: torch.Tensor, block_table: torch.Tensor, prefix_lengths: torch.Tensor,
    hidden_size: int, tokens_per_block: int,
) -> torch.Tensor:
    batch_size = int(prefix_lengths.numel())
    out = torch.zeros((batch_size, hidden_size), dtype=f_rnn_cache_base.dtype, device=f_rnn_cache_base.device)
    if batch_size == 0 or int(f_rnn_cache_base.shape[0]) == 0:
        return out
    block_h = 1024
    _gather_f_rnn_kernel[(batch_size, triton.cdiv(hidden_size, block_h))](
        f_rnn_cache_base, block_table, prefix_lengths.reshape(-1).contiguous(), out,
        f_rnn_cache_base.stride(0), block_table.stride(0), out.stride(0),
        HIDDEN_SIZE=hidden_size, MAX_BLOCKS=int(block_table.shape[1]),
        TOKENS_PER_BLOCK=tokens_per_block, BLOCK_H=block_h, num_warps=4,
    )
    return out


@triton.jit
def _dflash_block_attn_stage1_kernel(
    Q, KQ, VQ, KV_BASE, BT, PREFIX_LENS, PART_ACC, PART_LSE,
    Q_B_STRIDE, Q_W_STRIDE, Q_H_STRIDE, KQ_B_STRIDE, KQ_W_STRIDE, KQ_H_STRIDE,
    VQ_B_STRIDE, VQ_W_STRIDE, VQ_H_STRIDE, CACHE_BLK_STRIDE, CACHE_KV_STRIDE,
    CACHE_H_STRIDE, CACHE_T_STRIDE, BT_B_STRIDE, PACC_B_STRIDE, PACC_H_STRIDE,
    PACC_S_STRIDE, PACC_M_STRIDE, PLSE_B_STRIDE, PLSE_H_STRIDE, PLSE_S_STRIDE, QK_SCALE,
    WIDTH: tl.constexpr, GQA: tl.constexpr, M_REAL: tl.constexpr, M_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr, TOKENS_PER_BLOCK: tl.constexpr, MAX_BLOCKS: tl.constexpr,
    BLOCK_N: tl.constexpr, NUM_SPLITS: tl.constexpr, IS_LOCAL: tl.constexpr, WINDOW_PLUS_ONE: tl.constexpr,
):
    b, h_kv, split_id = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    m = tl.arange(0, M_PAD)
    m_valid = m < M_REAL
    w_idx = m // GQA
    q_head = h_kv * GQA + (m - w_idx * GQA)
    d = tl.arange(0, HEAD_DIM)
    q_tile = tl.load(Q + b * Q_B_STRIDE + w_idx[:, None] * Q_W_STRIDE + q_head[:, None] * Q_H_STRIDE + d[None, :], mask=m_valid[:, None], other=0.0)

    raw_prefix = tl.load(PREFIX_LENS + b).to(tl.int64)
    zero64 = raw_prefix * 0
    prefix = tl.maximum(raw_prefix, zero64)
    start_pos = tl.maximum(prefix - WINDOW_PLUS_ONE, zero64) if IS_LOCAL else zero64
    tile_begin = start_pos // BLOCK_N
    tile_end = (prefix + BLOCK_N - 1) // BLOCK_N
    tiles_per_split = (tl.maximum(zero64, tile_end - tile_begin) + NUM_SPLITS - 1) // NUM_SPLITS
    t_lo = tile_begin + split_id * tiles_per_split
    t_hi = tl.minimum(tile_end, t_lo + tiles_per_split)

    m_i = tl.full((M_PAD,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((M_PAD,), dtype=tl.float32)
    acc = tl.zeros((M_PAD, HEAD_DIM), dtype=tl.float32)
    n = tl.arange(0, BLOCK_N)
    bt_row, kv_head_offset = BT + b * BT_B_STRIDE, h_kv * CACHE_H_STRIDE

    for tile_idx in range(t_lo, t_hi):
        tok0 = tile_idx * BLOCK_N
        blk_idx = tok0 // TOKENS_PER_BLOCK
        off_in_blk = tok0 - blk_idx * TOKENS_PER_BLOCK
        phys_blk = tl.load(bt_row + tl.minimum(blk_idx, MAX_BLOCKS - 1)).to(tl.int64)
        mask_k = (blk_idx < MAX_BLOCKS) & (phys_blk >= 0) & ((tok0 + n) >= start_pos) & ((tok0 + n) < prefix)
        k_tile = tl.load(KV_BASE + phys_blk * CACHE_BLK_STRIDE + kv_head_offset + (off_in_blk + n[None, :]) * CACHE_T_STRIDE + d[:, None], mask=mask_k[None, :], other=0.0)
        v_tile = tl.load(KV_BASE + phys_blk * CACHE_BLK_STRIDE + CACHE_KV_STRIDE + kv_head_offset + (off_in_blk + n[:, None]) * CACHE_T_STRIDE + d[None, :], mask=mask_k[:, None], other=0.0)
        qk = tl.where(mask_k[None, :] & m_valid[:, None], tl.dot(q_tile, k_tile) * QK_SCALE, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        has_valid = m_new > -1.0e30
        alpha = tl.where(has_valid, tl.math.exp2(m_i - m_new), 0.0)
        p = tl.where((qk > -1.0e30) & has_valid[:, None], tl.math.exp2(qk - m_new[:, None]), 0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        l_i, m_i = l_i * alpha + tl.sum(p, 1), m_new

    if split_id == 0:
        mask_self = n < WIDTH
        k_self = tl.load(KQ + b * KQ_B_STRIDE + n[None, :] * KQ_W_STRIDE + h_kv * KQ_H_STRIDE + d[:, None], mask=mask_self[None, :], other=0.0)
        v_self = tl.load(VQ + b * VQ_B_STRIDE + n[:, None] * VQ_W_STRIDE + h_kv * VQ_H_STRIDE + d[None, :], mask=mask_self[:, None], other=0.0)
        qk = tl.where(mask_self[None, :] & m_valid[:, None], tl.dot(q_tile, k_self) * QK_SCALE, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        has_valid = m_new > -1.0e30
        alpha = tl.where(has_valid, tl.math.exp2(m_i - m_new), 0.0)
        p = tl.where((qk > -1.0e30) & has_valid[:, None], tl.math.exp2(qk - m_new[:, None]), 0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_self.dtype), v_self)
        l_i, m_i = l_i * alpha + tl.sum(p, 1), m_new

    has_l = l_i > 0.0
    norm_acc = acc * tl.where(has_l, 1.0 / l_i, 0.0)[:, None]
    lse = tl.where(has_l, m_i + tl.math.log2(tl.maximum(l_i, 1.0e-30)), -float("inf"))
    tl.store(PART_ACC + b * PACC_B_STRIDE + h_kv * PACC_H_STRIDE + split_id * PACC_S_STRIDE + m[:, None] * PACC_M_STRIDE + d[None, :], norm_acc, mask=m_valid[:, None])
    tl.store(PART_LSE + b * PLSE_B_STRIDE + h_kv * PLSE_H_STRIDE + split_id * PLSE_S_STRIDE + m, lse, mask=m_valid)


@triton.jit
def _dflash_block_attn_combine_kernel(
    PART_ACC, PART_LSE, OUT, PACC_B_STRIDE, PACC_H_STRIDE, PACC_S_STRIDE, PACC_M_STRIDE,
    PLSE_B_STRIDE, PLSE_H_STRIDE, PLSE_S_STRIDE, OUT_B_STRIDE, OUT_W_STRIDE, OUT_H_STRIDE,
    GQA: tl.constexpr, M_REAL: tl.constexpr, HEAD_DIM: tl.constexpr, NUM_SPLITS: tl.constexpr,
):
    b, h_kv, m = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    if m >= M_REAL:
        return
    d = tl.arange(0, HEAD_DIM)
    pacc_base = PART_ACC + b * PACC_B_STRIDE + h_kv * PACC_H_STRIDE + m * PACC_M_STRIDE + d
    plse_base = PART_LSE + b * PLSE_B_STRIDE + h_kv * PLSE_H_STRIDE + m
    lse_max = tl.full((), -float("inf"), dtype=tl.float32)
    for s in tl.static_range(NUM_SPLITS):
        lse_max = tl.maximum(lse_max, tl.load(plse_base + s * PLSE_S_STRIDE))
    acc, denom, has_any = tl.zeros((HEAD_DIM,), dtype=tl.float32), tl.zeros((), dtype=tl.float32), lse_max > -1.0e30
    for s in tl.static_range(NUM_SPLITS):
        ls = tl.load(plse_base + s * PLSE_S_STRIDE)
        w = tl.where((ls > -1.0e30) & has_any, tl.math.exp2(ls - lse_max), 0.0)
        acc += w * tl.load(pacc_base + s * PACC_S_STRIDE)
        denom += w
    out = tl.where(denom > 0.0, acc / tl.maximum(denom, 1.0e-30), 0.0)
    w_idx = m // GQA
    q_head = h_kv * GQA + (m - w_idx * GQA)
    tl.store(OUT + b * OUT_B_STRIDE + w_idx * OUT_W_STRIDE + q_head * OUT_H_STRIDE + d, out)


def dflash_block_paged_attn(
    q: torch.Tensor, k_q: torch.Tensor, v_q: torch.Tensor, kv_cache_base: torch.Tensor,
    block_table: torch.Tensor, prefix_lengths: torch.Tensor, *,
    sliding_window_size: int = 1024, is_local: bool = False, scale: Optional[float] = None,
) -> torch.Tensor:
    batch_size, width, num_heads, head_dim = q.shape
    num_kv_heads = int(k_q.shape[2])
    out = torch.empty_like(q)
    if batch_size == 0 or width == 0 or num_heads == 0:
        return out
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads={num_heads} not divisible by num_kv_heads={num_kv_heads}")
    gqa = num_heads // num_kv_heads
    if scale is None:
        scale = head_dim ** -0.5
    tokens_per_block, max_blocks = int(kv_cache_base.shape[3]), int(block_table.shape[1])
    block_n = 32 if tokens_per_block >= 32 and tokens_per_block % 32 == 0 else 16
    if width > block_n:
        raise ValueError(f"Query block width {width} > BLOCK_N {block_n}")
    if tokens_per_block % block_n != 0:
        raise ValueError(f"tokens_per_block={tokens_per_block} must be divisible by BLOCK_N={block_n}")
    m_real = width * gqa
    m_pad = max(16, triton.next_power_of_2(m_real))
    num_splits = _DFLASH_NUM_SPLITS
    part_acc = torch.empty((batch_size, num_kv_heads, num_splits, m_pad, head_dim), dtype=torch.float32, device=q.device)
    part_lse = torch.empty((batch_size, num_kv_heads, num_splits, m_pad), dtype=torch.float32, device=q.device)
    pref_flat = prefix_lengths.reshape(-1).contiguous()
    bt_mat = block_table if block_table.ndim == 2 else block_table.unsqueeze(0)
    _dflash_block_attn_stage1_kernel[(batch_size, num_kv_heads, num_splits)](
        q, k_q, v_q, kv_cache_base, bt_mat, pref_flat, part_acc, part_lse,
        q.stride(0), q.stride(1), q.stride(2), k_q.stride(0), k_q.stride(1), k_q.stride(2),
        v_q.stride(0), v_q.stride(1), v_q.stride(2), kv_cache_base.stride(0), kv_cache_base.stride(1),
        kv_cache_base.stride(2), kv_cache_base.stride(3), bt_mat.stride(0),
        part_acc.stride(0), part_acc.stride(1), part_acc.stride(2), part_acc.stride(3),
        part_lse.stride(0), part_lse.stride(1), part_lse.stride(2), float(scale) * _LOG2_E,
        WIDTH=width, GQA=gqa, M_REAL=m_real, M_PAD=m_pad, HEAD_DIM=head_dim,
        TOKENS_PER_BLOCK=tokens_per_block, MAX_BLOCKS=max(1, max_blocks), BLOCK_N=block_n,
        NUM_SPLITS=num_splits, IS_LOCAL=bool(is_local), WINDOW_PLUS_ONE=int(sliding_window_size) + 1, num_warps=4,
    )
    _dflash_block_attn_combine_kernel[(batch_size, num_kv_heads, m_real)](
        part_acc, part_lse, out, part_acc.stride(0), part_acc.stride(1), part_acc.stride(2), part_acc.stride(3),
        part_lse.stride(0), part_lse.stride(1), part_lse.stride(2), out.stride(0), out.stride(1), out.stride(2),
        GQA=gqa, M_REAL=m_real, HEAD_DIM=head_dim, NUM_SPLITS=num_splits, num_warps=2,
    )
    return out
