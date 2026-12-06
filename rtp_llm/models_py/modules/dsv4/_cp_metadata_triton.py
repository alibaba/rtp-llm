"""Fused CUDA builders for DSV4 context-parallel metadata."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch

try:
    from rtp_llm.models_py.triton_kernels.fast_launch import fast_launch
except ImportError:

    def fast_launch(jit_fn, grid, *args, **kwargs):
        return jit_fn[grid](*args, **kwargs)


try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        logging.getLogger(__name__).warning(
            "DSV4 CP metadata fusion unavailable: %s", exc
        )
    triton = tl = None
    _TRITON_AVAILABLE = False
except Exception as exc:
    logging.getLogger(__name__).warning("DSV4 CP metadata fusion unavailable: %s", exc)
    triton = tl = None
    _TRITON_AVAILABLE = False

_MAX_BATCH, _BLOCK_SIZE, _FORWARD_B64_LOOP_UNROLL = 64, 256, 2


if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["tt", "tlk", "cs", "obs", "bs"])
    def _cp_restore_varlen_kernel(
        lp, op, tt, tlk, cs, obs, bs, BB: tl.constexpr, B: tl.constexpr
    ):
        off = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B).to(tl.int64)
        m, vbox = off < tt, cs * obs
        gs = tl.zeros((B,), dtype=tl.int64)
        ls = tl.zeros((B,), dtype=tl.int64)
        pos = tl.zeros((B,), dtype=tl.int64)
        rls = tl.zeros((B,), dtype=tl.int64)
        for rid in tl.static_range(0, BB):
            v = rid < bs
            rl = tl.load(lp + rid, mask=v, other=0).to(tl.int64)
            ir = m & v & (off >= gs) & (off < gs + rl)
            pos, rls = tl.where(ir, off - gs, pos), tl.where(ir, ls, rls)
            gs += rl
            ls += ((rl + vbox - 1) // vbox) * obs
        blk = pos // obs
        tl.store(
            op + off, (blk % cs) * tlk + rls + (blk // cs) * obs + pos % obs, mask=m
        )

    @triton.jit(do_not_specialize=["tt", "bs"])
    def _cp_positions_varlen_kernel(
        lp, pp, pos_p, rid_p, tt, bs, BB: tl.constexpr, B: tl.constexpr
    ):
        off = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B).to(tl.int64)
        m = off < tt
        gs = tl.zeros((B,), dtype=tl.int64)
        pos = tl.zeros((B,), dtype=tl.int64)
        rid = tl.zeros((B,), dtype=tl.int64)
        for rx in tl.static_range(0, BB):
            v = rx < bs
            rl = tl.load(lp + rx, mask=v, other=0).to(tl.int64)
            pf = tl.load(pp + rx, mask=v, other=0).to(tl.int64)
            ir = m & v & (off >= gs) & (off < gs + rl)
            pos, rid = tl.where(ir, pf + off - gs, pos), tl.where(ir, rx, rid)
            gs += rl
        tl.store(pos_p + off, pos, mask=m)
        tl.store(rid_p + off, rid, mask=m)

    @triton.jit(do_not_specialize=["cl", "sf", "cs", "bs"])
    def _cp_forward_metadata_kernel(
        lp,
        cp,
        pp,
        pmp,
        rip,
        sip,
        rp,
        gp,
        ridp,
        lrp,
        urp,
        cup,
        pop,
        cl,
        sf,
        cs,
        bs,
        BB: tl.constexpr,
        UNR: tl.constexpr,
        B: tl.constexpr,
    ):
        off = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B).to(tl.int64)
        lm, um = off < cl, off < sf
        ls = tl.zeros((B,), dtype=tl.int64)
        ps = tl.zeros((B,), dtype=tl.int64)
        rs = tl.zeros((B,), dtype=tl.int64)
        ppos = tl.zeros((B,), dtype=tl.int64)
        lpos = tl.zeros((B,), dtype=tl.int64)
        gpos = tl.zeros((B,), dtype=tl.int64)
        rpos = tl.zeros((B,), dtype=tl.int64)
        cu = tl.zeros((B,), dtype=tl.int64)
        rid = tl.zeros((B,), dtype=tl.int32)
        rel = tl.load(sip + off, mask=lm, other=0).to(tl.int64)
        if BB == 64:
            for r in tl.range(0, bs, loop_unroll_factor=UNR):
                rv = r < bs
                rl = tl.load(lp + r, mask=rv, other=0).to(tl.int64)
                rc = tl.load(cp + r, mask=rv, other=0).to(tl.int64)
                pf = tl.load(pp + r, mask=rv, other=0).to(tl.int64)
                isl = lm & rv & (off >= ls) & (off < ls + rc)
                cr = tl.minimum(rel, tl.maximum(rl - 1, 0))
                isu = um & rv & (off >= rs) & (off < rs + rl)
                ls, ps, rs = ls + rc, ps + rc * cs, rs + rl
                ppos, lpos, gpos = (
                    tl.where(isl, ps - rc * cs + rel, ppos),
                    tl.where(isl, cr, lpos),
                    tl.where(isl, pf + cr, gpos),
                )
                rid, rpos = tl.where(isl, r, rid), tl.where(
                    isu, ps - rc * cs + off - (rs - rl), rpos
                )
                cu += tl.where(rv & (r < off), rl, 0)
        else:
            for r in tl.static_range(0, BB):
                rv = r < bs
                rl = tl.load(lp + r, mask=rv, other=0).to(tl.int64)
                rc = tl.load(cp + r, mask=rv, other=0).to(tl.int64)
                pf = tl.load(pp + r, mask=rv, other=0).to(tl.int64)
                isl = lm & rv & (off >= ls) & (off < ls + rc)
                cr = tl.minimum(rel, tl.maximum(rl - 1, 0))
                isu = um & rv & (off >= rs) & (off < rs + rl)
                ppos, lpos, gpos = (
                    tl.where(isl, ps + rel, ppos),
                    tl.where(isl, cr, lpos),
                    tl.where(isl, pf + cr, gpos),
                )
                rid, rpos = tl.where(isl, r, rid), tl.where(isu, ps + off - rs, rpos)
                ls, ps, rs = ls + rc, ps + rc * cs, rs + rl
                cu += tl.where(rv & (r < off), rl, 0)
        tl.store(rp + off, ppos, mask=lm)
        tl.store(gp + off, gpos, mask=lm)
        tl.store(ridp + off, rid, mask=lm)
        tl.store(lrp + off, tl.load(pmp + ppos, mask=lm, other=0) != 0, mask=lm)
        tl.store(urp + off, tl.load(rip + rpos, mask=um, other=0).to(tl.int64), mask=um)
        tl.store(cup + off, cu.to(tl.int32), mask=off < bs + 1)
        pm = off < bs
        tl.store(pop + off, tl.load(pp + off, mask=pm, other=0).to(tl.int64), mask=pm)


def cp_metadata_fusion_supported() -> bool:
    return _TRITON_AVAILABLE


def _batch_block(bs: int) -> int:
    return int(triton.next_power_of_2(int(bs)))


def _ok_1d(
    t: torch.Tensor, dev: torch.device, dtypes: tuple = (torch.int32, torch.int64)
) -> bool:
    return (
        t.is_cuda
        and t.dim() == 1
        and t.is_contiguous()
        and t.device == dev
        and t.dtype in dtypes
    )


def _supported(lengths: torch.Tensor) -> bool:
    return (
        _TRITON_AVAILABLE
        and _ok_1d(lengths, lengths.device)
        and 0 < int(lengths.numel()) <= _MAX_BATCH
    )


def try_build_cp_restore_indices(
    lengths: torch.Tensor,
    *,
    cp_size: int,
    owner_block_size: int,
    total_tokens: int,
    total_local_kv: int,
) -> Optional[torch.Tensor]:
    if (
        not _supported(lengths)
        or cp_size <= 0
        or owner_block_size <= 0
        or total_tokens < 0
        or total_local_kv < 0
    ):
        return None
    tt, bs = int(total_tokens), int(lengths.numel())
    out = torch.empty(tt, dtype=torch.int64, device=lengths.device)
    if tt > 0:
        g = (triton.cdiv(tt, _BLOCK_SIZE),)
        fast_launch(
            _cp_restore_varlen_kernel,
            g,
            lengths,
            out,
            tt,
            int(total_local_kv),
            int(cp_size),
            int(owner_block_size),
            bs,
            BB=_batch_block(bs),
            B=_BLOCK_SIZE,
            num_warps=4,
        )
    return out


def try_build_cp_full_prefill_positions(
    lengths: torch.Tensor, prefixes: torch.Tensor, *, total_tokens: int
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if (
        not _supported(lengths)
        or not _ok_1d(prefixes, lengths.device)
        or prefixes.numel() != lengths.numel()
        or int(total_tokens) < 0
    ):
        return None
    tt, bs = int(total_tokens), int(lengths.numel())
    pos = torch.empty(tt, dtype=torch.int64, device=lengths.device)
    rids = torch.empty_like(pos)
    if tt > 0:
        g = (triton.cdiv(tt, _BLOCK_SIZE),)
        fast_launch(
            _cp_positions_varlen_kernel,
            g,
            lengths,
            prefixes,
            pos,
            rids,
            tt,
            bs,
            BB=_batch_block(bs),
            B=_BLOCK_SIZE,
            num_warps=4,
        )
    return pos, rids


def try_build_cp_forward_metadata(
    lengths: torch.Tensor,
    chunk_lengths: torch.Tensor,
    prefixes: torch.Tensor,
    padding_mask: torch.Tensor,
    restore_indices: torch.Tensor,
    shuffle_indices: torch.Tensor,
    *,
    cp_size: int,
    cp_rank: int,
    chunk_length: int,
    seq_len_full: int,
) -> Optional[Tuple[torch.Tensor, ...]]:
    l, cl_, pf, pm, ri, si = (
        lengths,
        chunk_lengths,
        prefixes,
        padding_mask,
        restore_indices,
        shuffle_indices,
    )
    bs, cs, cl, sf, dev = (
        int(l.numel()),
        int(cp_size),
        int(chunk_length),
        int(seq_len_full),
        l.device,
    )
    idt = (torch.int32, torch.int64)
    if (
        not _TRITON_AVAILABLE
        or not (0 < bs <= _MAX_BATCH)
        or any(not _ok_1d(t, dev, idt) for t in (l, cl_, pf, ri, si))
        or not _ok_1d(pm, dev, (torch.bool, *idt))
    ):
        return None
    if (
        int(cl_.numel()) != bs
        or int(pf.numel()) < bs
        or int(si.numel()) != cl
        or int(pm.numel()) != cs * cl
        or int(ri.numel()) != cs * cl
        or sf > cs * cl
        or cs <= 1
        or not (0 <= int(cp_rank) < cs)
        or cl < 0
        or sf < 0
    ):
        return None
    i64, i32 = torch.int64, torch.int32
    rel, gpos = torch.empty(cl, dtype=i64, device=dev), torch.empty(
        cl, dtype=i64, device=dev
    )
    rids, real = torch.empty(cl, dtype=i32, device=dev), torch.empty(
        cl, dtype=torch.bool, device=dev
    )
    unpad, cu, p_out = (
        torch.empty(sf, dtype=i64, device=dev),
        torch.empty(bs + 1, dtype=i32, device=dev),
        torch.empty(bs, dtype=i64, device=dev),
    )
    tot = max(cl, sf, bs + 1)
    if tot > 0:
        ins, outs = (l, cl_, pf, pm, ri, si), (rel, gpos, rids, real, unpad, cu, p_out)
        kw = dict(
            BB=_batch_block(bs),
            UNR=_FORWARD_B64_LOOP_UNROLL,
            B=_BLOCK_SIZE,
            num_warps=4,
        )
        fast_launch(
            _cp_forward_metadata_kernel,
            (triton.cdiv(tot, _BLOCK_SIZE),),
            *ins,
            *outs,
            cl,
            sf,
            cs,
            bs,
            **kw,
        )
    return rel, gpos, rids, real, unpad, cu, p_out
