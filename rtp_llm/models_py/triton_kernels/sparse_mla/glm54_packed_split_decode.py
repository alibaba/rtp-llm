# SPDX-License-Identifier: Apache-2.0
# Adapted from SGLang's sglang.kernels.ops.attention.glm_loop_sparse_decode.
# The split kernels and their tuning tables retain the supplier implementation.

"""Split-K sparse MLA decode over one or two KV banks, with fp32 partials.

A GLM LoopLM later-cycle slot attends two banks in one softmax: the paired cycle-0
slot's KV at its Top-K and the slot's own KV over a causal window. This kernel runs the
splits of both banks in one launch and one reduce combines all of them, so the two
banks merge in fp32 inside the reduce instead of as two rounded outputs. A slot with a
single bank passes ``topk_b == 0``.

Shapes (last dim contiguous):
  q:      [rows, >= H, 576] contiguous bf16, the first H heads are read
  kv_*:   [slots, 576] or [slots, 1, 576] bf16, V is the first 512 dims of a row
  idx_*:  [rows, topk_*] int32 physical slots, -1 masked
  out:    [rows, H, 512] bf16

Small row counts only: the split count shrinks with the rows, and past a few dozen
rows FlashMLA's sparse prefill kernel is as fast.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
_G = tl.constexpr(128)
_NEG_LARGE = tl.constexpr(-3.4028234663852886e38)
_BLOCK_H = 16
_BLOCK_K = 64
# Programs per launch the split heuristic aims at; measured on B300 (148 SMs).
_TARGET_PROGRAMS = 296
_DECODE_CONFIGS = {
    (3, 32): (32, 8, 148),
    (4, 32): (32, 8, 148),
    (8, 32): (32, 4, 296),
    (12, 32): (32, 8, 148),
    (16, 32): (32, 8, 148),
    (2, 64): (32, 8, 148),
    (3, 64): (32, 8, 148),
    (4, 64): (32, 4, 296),
    (8, 64): (32, 8, 148),
    (12, 64): (32, 4, 296),
    (16, 64): (32, 4, 296),
}


def _sm107_decode_config(rows: int, num_heads: int):
    """Vera Rubin (212 SMs), measured at 8 / 16 / 32 / 64 local heads and 2..64 rows.

    Four warps win at every shape. The head block follows the local head count, except
    that 32 heads below 4 rows fill too few programs with a 32-head block; 8-head blocks
    are light enough for 512 programs to stay inside one wave.
    """
    if num_heads <= 8:
        return 8, 4, 512
    if num_heads <= 16 or (num_heads <= 32 and rows < 4):
        return 16, 4, _TARGET_PROGRAMS
    return 32, 4, _TARGET_PROGRAMS


def _decode_config(rows: int, num_heads: int, device=None):
    """``(block_h, num_warps, target_programs)`` of a ``rows`` x ``num_heads`` call."""
    capability = torch.cuda.get_device_capability(device)
    if capability == (10, 7):
        return _sm107_decode_config(rows, num_heads)
    if capability[0] == 10 and (rows, num_heads) in _DECODE_CONFIGS:
        return _DECODE_CONFIGS[rows, num_heads]
    return _BLOCK_H, 4, _TARGET_PROGRAMS


@triton.jit
def _split_kernel(
    q_ptr,
    stride_qt,
    stride_qh,
    q_rope_ptr,
    stride_rt,
    stride_rh,
    kv_a_ptr,
    stride_ka,
    idx_a_ptr,
    stride_ia,
    kv_b_ptr,
    stride_kb,
    idx_b_ptr,
    stride_ib,
    lse_ws_ptr,
    acc_ws_ptr,
    qk_scale,
    H: tl.constexpr,
    D_V: tl.constexpr,
    D_TAIL: tl.constexpr,
    SPLITS_A: tl.constexpr,
    SPLITS_B: tl.constexpr,
    TILES_A: tl.constexpr,
    TILES_B: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COMPACT_KV: tl.constexpr,
):
    """grid = (rows, head_blocks, SPLITS_A + SPLITS_B); one (row, head block, split),
    each split ``TILES_*`` tiles of ``BLOCK_K`` keys of its bank."""
    t = tl.program_id(0)
    pid_h = tl.program_id(1)
    s = tl.program_id(2)
    SPLITS: tl.constexpr = SPLITS_A + SPLITS_B

    if s < SPLITS_A:
        kv_ptr = kv_a_ptr
        stride_k = stride_ka
        idx_row = idx_a_ptr + t * stride_ia
        tiles = TILES_A
        tile_start = s * TILES_A
        keys_per_query = SPLITS_A * TILES_A * BLOCK_K
    else:
        kv_ptr = kv_b_ptr
        stride_k = stride_kb
        idx_row = idx_b_ptr + t * stride_ib
        tiles = TILES_B
        tile_start = (s - SPLITS_A) * TILES_B
        keys_per_query = SPLITS_B * TILES_B * BLOCK_K

    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    g = tl.arange(0, _G)
    dt = tl.arange(0, D_TAIL)
    q_row = q_ptr + t * stride_qt + h_offs[:, None] * stride_qh
    q0 = tl.load(q_row + g[None, :], mask=h_mask[:, None], other=0.0)
    q1 = tl.load(q_row + (_G + g)[None, :], mask=h_mask[:, None], other=0.0)
    q2 = tl.load(q_row + (2 * _G + g)[None, :], mask=h_mask[:, None], other=0.0)
    q3 = tl.load(q_row + (3 * _G + g)[None, :], mask=h_mask[:, None], other=0.0)
    q_rope_row = q_rope_ptr + t * stride_rt + h_offs[:, None] * stride_rh
    q_tail = tl.load(q_rope_row + dt[None, :], mask=h_mask[:, None], other=0.0)

    m_i = tl.full((BLOCK_H,), _NEG_LARGE, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)

    k_offs = tl.arange(0, BLOCK_K)
    for j in tl.range(tile_start, tile_start + tiles, num_stages=3):
        key = j * BLOCK_K + k_offs
        slot = tl.load(idx_row + key)
        valid = slot >= 0
        if COMPACT_KV:
            # The index supplies the mask. Dequantized rows follow query/key order.
            slot = t * keys_per_query + key
        kv_base = kv_ptr + tl.where(valid, slot, 0).to(tl.int64)[:, None] * stride_k
        kv0 = tl.load(kv_base + g[None, :], mask=valid[:, None], other=0.0)
        kv1 = tl.load(kv_base + (_G + g)[None, :], mask=valid[:, None], other=0.0)
        kv2 = tl.load(kv_base + (2 * _G + g)[None, :], mask=valid[:, None], other=0.0)
        kv3 = tl.load(kv_base + (3 * _G + g)[None, :], mask=valid[:, None], other=0.0)
        kv_tail = tl.load(kv_base + (D_V + dt)[None, :], mask=valid[:, None], other=0.0)
        kv0 = kv0.to(tl.bfloat16)
        kv1 = kv1.to(tl.bfloat16)
        kv2 = kv2.to(tl.bfloat16)
        kv3 = kv3.to(tl.bfloat16)
        kv_tail = kv_tail.to(tl.bfloat16)

        scores = tl.dot(q0, tl.trans(kv0))
        scores += tl.dot(q1, tl.trans(kv1))
        scores += tl.dot(q2, tl.trans(kv2))
        scores += tl.dot(q3, tl.trans(kv3))
        scores += tl.dot(q_tail, tl.trans(kv_tail))
        scores = tl.where(valid[None, :], scores * qk_scale, _NEG_LARGE)

        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_dot = p.to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_dot, kv0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_dot, kv1)
        acc2 = acc2 * alpha[:, None] + tl.dot(p_dot, kv2)
        acc3 = acc3 * alpha[:, None] + tl.dot(p_dot, kv3)
        m_i = m_new

    has_data = l_i > 0.0
    inv = 1.0 / tl.where(has_data, l_i, 1.0)
    lse = tl.where(has_data, tl.log2(tl.where(has_data, l_i, 1.0)) + m_i, _NEG_LARGE)
    row = (t * SPLITS + s) * (tl.num_programs(1) * BLOCK_H) + h_offs
    tl.store(lse_ws_ptr + row, lse)
    acc_row = acc_ws_ptr + row[:, None] * D_V
    tl.store(acc_row + g[None, :], acc0 * inv[:, None])
    tl.store(acc_row + (_G + g)[None, :], acc1 * inv[:, None])
    tl.store(acc_row + (2 * _G + g)[None, :], acc2 * inv[:, None])
    tl.store(acc_row + (3 * _G + g)[None, :], acc3 * inv[:, None])


@triton.jit
def _reduce_kernel(
    lse_ws_ptr,
    acc_ws_ptr,
    out_ptr,
    stride_ot,
    stride_oh,
    valid_ptr,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    D_V: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    D_CHUNK: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    """grid = (rows, H, D_V // D_CHUNK): one softmax over every split of both banks."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    dc = tl.program_id(2)
    s_offs = tl.arange(0, SPLITS_POW2)
    s_mask = s_offs < SPLITS
    d_offs = dc * D_CHUNK + tl.arange(0, D_CHUNK)
    row = (t * SPLITS + s_offs) * H_PAD + h
    lse = tl.load(lse_ws_ptr + row, mask=s_mask, other=_NEG_LARGE)
    acc = tl.load(
        acc_ws_ptr + row[:, None] * D_V + d_offs[None, :],
        mask=s_mask[:, None],
        other=0.0,
    )
    lse_max = tl.max(lse, axis=0)
    w = tl.exp2(lse - lse_max)
    out = tl.sum(acc * w[:, None], axis=0) / tl.sum(w, axis=0)
    if HAS_VALID:
        out = tl.where(tl.load(valid_ptr + t) != 0, out, 0.0)
    tl.store(out_ptr + t * stride_ot + h * stride_oh + d_offs, out.to(tl.bfloat16))


def _splits(
    rows: int, head_blocks: int, topk: int, target_programs: int = _TARGET_PROGRAMS
) -> int:
    """Splits of a ``topk``-key bank: about _TARGET_PROGRAMS programs in all."""
    per_row = max(1, target_programs // max(1, rows * head_blocks))
    splits = 1 << (per_row.bit_length() - 1)
    return max(1, min(splits, topk // _BLOCK_K))


class SparseDecodeWorkspace:
    """Grow-only fp32 split partials shared by the calls of one stream.

    Calls run one after another on one stream, so each reuses the same buffers; a
    CUDA graph records the addresses, so the buffers must never shrink or move once
    a graph has captured them (``reserve`` before capture).
    """

    __slots__ = ("lse", "acc")

    def __init__(self):
        self.lse = None
        self.acc = None

    def reserve(self, *, entries: int, d_v: int, device: torch.device) -> None:
        if self.lse is None or self.lse.numel() < entries:
            self.lse = torch.empty(entries, dtype=torch.float32, device=device)
            self.acc = torch.empty(entries * d_v, dtype=torch.float32, device=device)

    def take(self, *, entries: int, d_v: int, device: torch.device):
        self.reserve(entries=entries, d_v=d_v, device=device)
        return self.lse[:entries], self.acc[: entries * d_v]


def max_workspace_entries(*, rows: int, num_heads: int) -> int:
    block_h, _, target = _decode_config(rows, num_heads)
    head_blocks = triton.cdiv(num_heads, block_h)
    splits = 2 * _splits(rows, head_blocks, 2048, target)
    return rows * splits * head_blocks * block_h


def _slot_stride(kv: torch.Tensor) -> int:
    """Elements from one KV slot to the next: the row width on a static pool,
    the whole entry on a unified pool's per-layer view of its arena."""
    assert kv.dim() in (2, 3) and kv.stride(-1) == 1, (
        f"GLM LoopLM sparse decode reads [slots, (1,) {kv.shape[-1]}] rows of "
        f"contiguous values; got shape {tuple(kv.shape)}, stride {kv.stride()}"
    )
    return kv.stride(0)


def sparse_mla_decode(
    *,
    q: torch.Tensor,
    num_heads: int,
    kv_a: torch.Tensor,
    idx_a: torch.Tensor,
    kv_b: Optional[torch.Tensor],
    idx_b: Optional[torch.Tensor],
    sm_scale: float,
    d_v: int,
    workspace: SparseDecodeWorkspace,
    valid_rows: Optional[torch.Tensor] = None,
    compact_kv: bool = False,
    schedule_rows: Optional[int] = None,
) -> torch.Tensor:
    """``[rows, num_heads, d_v]`` bf16: one softmax over bank a (and bank b).

    With ``compact_kv``, the BF16 KV banks contain one row per index in query/key
    order; the original indices still mark masked keys.

    For tiled selected-KV dequantization, ``schedule_rows`` is the original
    query count. Only the split schedule depends on it, so each tile uses
    the same partition and reduction order as the untiled batch.
    """
    if not (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and q.ndim == 3
        and q.shape[-1] == 576
        and 0 < num_heads <= q.shape[1]
        and q.is_contiguous()
        and d_v == 512
    ):
        raise ValueError("GLM5.4 split decode requires contiguous BF16 MLA queries")
    rows = q.shape[0]
    if schedule_rows is None:
        schedule_rows = rows
    elif type(schedule_rows) is not int or schedule_rows < rows:
        raise ValueError("The split schedule must cover every query row")
    if (kv_b is None) != (idx_b is None):
        raise ValueError("The second KV bank and its indices must appear together")
    if valid_rows is not None and (
        valid_rows.device != q.device
        or valid_rows.shape != (rows,)
        or valid_rows.dtype not in (torch.bool, torch.uint8)
        or not valid_rows.is_contiguous()
    ):
        raise ValueError("The valid-row mask must have one contiguous byte per query")
    for cache, indices in ((kv_a, idx_a), (kv_b, idx_b)):
        if cache is None:
            continue
        if not (
            cache.device == indices.device == q.device
            and cache.dtype == torch.bfloat16
            and cache.ndim in (2, 3)
            and (cache.ndim == 2 or cache.size(1) == 1)
            and cache.size(-1) == 576
            and cache.stride(-1) == 1
            and indices.dtype == torch.int32
            and indices.ndim == 2
            and indices.size(0) == rows
            and indices.size(1) > 0
            and indices.stride(-1) == 1
            and (not compact_kv or cache.size(0) == indices.numel())
        ):
            raise ValueError("GLM5.4 split decode requires BF16 banks and int32 indices")
    out = torch.empty((rows, num_heads, d_v), dtype=torch.bfloat16, device=q.device)
    if rows == 0:
        return out
    q_rope = q[..., d_v:]
    d_tail = q_rope.shape[-1]
    topk_a = idx_a.shape[1]
    topk_b = 0 if idx_b is None else idx_b.shape[1]
    assert topk_a % _BLOCK_K == 0 and topk_b % _BLOCK_K == 0, (topk_a, topk_b)
    block_h, num_warps, target = _decode_config(schedule_rows, num_heads, q.device)
    head_blocks = triton.cdiv(num_heads, block_h)
    splits_a = _splits(schedule_rows, head_blocks, topk_a, target)
    splits_b = 0
    if topk_b:
        # The same keys per split in both banks, so every split costs alike.
        splits_b = max(1, min(splits_a * topk_b // topk_a, topk_b // _BLOCK_K))
        assert (topk_b // _BLOCK_K) % splits_b == 0
    assert (topk_a // _BLOCK_K) % splits_a == 0
    splits = splits_a + splits_b
    h_pad = head_blocks * block_h
    entries = rows * splits * h_pad
    lse_ws, acc_ws = workspace.take(entries=entries, d_v=d_v, device=q.device)
    kv_b_arg = kv_a if kv_b is None else kv_b
    idx_b_arg = idx_a if idx_b is None else idx_b
    _split_kernel[(rows, head_blocks, splits)](
        q,
        q.stride(0),
        q.stride(1),
        q_rope,
        q_rope.stride(0),
        q_rope.stride(1),
        kv_a,
        _slot_stride(kv_a),
        idx_a,
        idx_a.stride(0),
        kv_b_arg,
        _slot_stride(kv_b_arg),
        idx_b_arg,
        idx_b_arg.stride(0),
        lse_ws,
        acc_ws,
        float(sm_scale) * _LOG2E,
        H=num_heads,
        D_V=d_v,
        D_TAIL=d_tail,
        SPLITS_A=splits_a,
        SPLITS_B=splits_b,
        TILES_A=topk_a // _BLOCK_K // splits_a,
        TILES_B=topk_b // _BLOCK_K // splits_b if splits_b else 0,
        BLOCK_H=block_h,
        BLOCK_K=_BLOCK_K,
        COMPACT_KV=compact_kv,
        num_warps=num_warps,
        num_stages=2,
    )
    d_chunk = 128
    _reduce_kernel[(rows, num_heads, d_v // d_chunk)](
        lse_ws,
        acc_ws,
        out,
        out.stride(0),
        out.stride(1),
        valid_rows if valid_rows is not None else out,
        H=num_heads,
        H_PAD=h_pad,
        D_V=d_v,
        SPLITS=splits,
        SPLITS_POW2=triton.next_power_of_2(splits),
        D_CHUNK=d_chunk,
        HAS_VALID=valid_rows is not None,
        num_warps=4,
    )
    return out
