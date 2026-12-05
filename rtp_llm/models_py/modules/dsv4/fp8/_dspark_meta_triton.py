"""Fused Triton kernel for DSpARK draft decode attention metadata."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = tl = None
    _TRITON_AVAILABLE = False

_TOPK_ALIGNMENT, _BLOCK_K = 128, 128


if _TRITON_AVAILABLE:

    @triton.jit
    def _resolve_pool_slots(
        bt, req, pos, pvalid, mb, TPB: tl.constexpr, EB: tl.constexpr, W: tl.constexpr
    ):
        spos = tl.maximum(pos, 0)
        bis = spos // TPB
        icap = pvalid & (bis < mb)
        p = bt + req * mb + tl.where(icap, bis, 0)
        bid = tl.load(p, mask=icap, other=-1).to(tl.int64)
        ok = icap & (pos >= 0) & (bid > 0)
        return tl.where(ok, bid * EB + (spos % EB), tl.full((W,), -1, dtype=tl.int64))

    @triton.jit(do_not_specialize=["num_reqs", "max_blocks_per_seq"])
    def _dspark_decode_meta_kernel(
        qs_p,
        gi_p,
        tl_p,
        bt_p,
        pos_p,
        pfx_p,
        act_p,
        num_reqs,
        max_blocks_per_seq,
        GAMMA: tl.constexpr,
        WINDOW: tl.constexpr,
        EB: tl.constexpr,
        TPB: tl.constexpr,
        TOPK: tl.constexpr,
        GB: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        req, chunk = tl.program_id(0).to(tl.int64), tl.program_id(1)
        if req >= num_reqs:
            return
        pfx = tl.load(pfx_p + req).to(tl.int64)
        act = (tl.load(act_p + req).to(tl.int64) != 0).to(tl.int64)
        cmt, rows = tl.minimum(pfx, WINDOW), tl.arange(0, GB)
        rm = rows < GAMMA
        mb = max_blocks_per_seq
        if chunk == 0:
            n = req * GAMMA + rows
            qp = tl.load(pos_p + n, mask=rm, other=-1).to(tl.int64)
            tl.store(
                qs_p + n,
                _resolve_pool_slots(bt_p, req, qp, rm, mb, TPB, EB, GB),
                mask=rm,
            )
            tl.store(tl_p + req, ((cmt + GAMMA) * act).to(tl.int32))
        cols = (chunk * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
        cm = cols < TOPK
        oob = tl.full((BLOCK_K,), -1, dtype=tl.int64)
        loc = tl.where(
            cols < cmt,
            (pfx - cmt) + cols,
            tl.where(cols < (cmt + GAMMA), pfx + cols - cmt, oob),
        )
        slot = _resolve_pool_slots(
            bt_p, req, loc * act - (1 - act), cm, mb, TPB, EB, BLOCK_K
        )
        off = (req * GAMMA + rows)[:, None] * TOPK + cols[None, :]
        tl.store(
            gi_p + off,
            slot.to(tl.int32)[None, :] + tl.zeros((GB, 1), tl.int32),
            mask=rm[:, None] & cm[None, :],
        )


def try_compute_dspark_decode_meta(
    block_table: torch.Tensor,
    positions: torch.Tensor,
    prefix_lengths: torch.Tensor,
    active_requests: torch.Tensor,
    *,
    gamma: int,
    window: int,
    entries_per_block: int,
    tokens_per_block: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused DSpARK decode metadata builder (single Triton launch)."""
    if not _TRITON_AVAILABLE:
        return None
    gamma, window, eb, tpb, B = (
        int(gamma),
        int(window),
        int(entries_per_block),
        int(tokens_per_block),
        int(prefix_lengths.numel()),
    )
    if (
        min(gamma, window, eb, tpb, B) <= 0
        or prefix_lengths.dim() != 1
        or active_requests.dim() != 1
        or int(active_requests.numel()) != B
    ):
        return None
    if block_table.dim() != 2 or int(block_table.shape[0]) < B:
        return None
    if (
        positions.dim() == 2
        and tuple(positions.shape) == (B, gamma)
        and positions.is_contiguous()
    ):
        fp = positions.view(-1)
    elif positions.dim() == 1 and int(positions.numel()) == B * gamma:
        fp = positions
    else:
        return None
    dev, idt = block_table.device, (torch.int32, torch.int64)
    if not all(
        t.is_cuda and t.device == dev and t.is_contiguous()
        for t in (block_table, fp, prefix_lengths, active_requests)
    ):
        return None
    if (
        block_table.dtype != torch.int32
        or fp.dtype not in idt
        or prefix_lengths.dtype not in idt
        or active_requests.dtype not in (torch.bool, torch.uint8, *idt)
    ):
        return None
    topk = ((window + gamma + _TOPK_ALIGNMENT - 1) // _TOPK_ALIGNMENT) * _TOPK_ALIGNMENT
    qs = torch.empty(B * gamma, dtype=torch.int64, device=dev)
    gi = torch.empty((B * gamma, topk), dtype=torch.int32, device=dev)
    tlen = torch.empty(B, dtype=torch.int32, device=dev)
    gb = max(1, triton.next_power_of_2(gamma))
    _dspark_decode_meta_kernel[(B, triton.cdiv(topk, _BLOCK_K))](
        qs,
        gi,
        tlen,
        block_table,
        fp,
        prefix_lengths,
        active_requests,
        B,
        int(block_table.shape[1]),
        GAMMA=gamma,
        WINDOW=window,
        EB=eb,
        TPB=tpb,
        TOPK=topk,
        GB=gb,
        BLOCK_K=_BLOCK_K,
        num_warps=4,
    )
    return qs, gi, tlen
