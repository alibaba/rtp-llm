"""DSV4 SWA FP8 KV insert — vLLM-aligned Triton kernel."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.dsv4.fp8._kv_cache_utils import fast_launch
from rtp_llm.models_py.modules.dsv4.fp8._swa_cp_byte_sliced import (
    CPByteSlicedSlotCompaction,
)

_FP8_D, _BF16_D, _SC_D, _QBS = 448, 64, 8, 64
_FMAX, _TDATA, _IDIM, _NQB = 448.0, 576, 512, 8
_K_FP8, _K_BF16, _K_SC, _K_QBS = (tl.constexpr(v) for v in (448, 64, 8, 64))
_K_FMAX, _K_TD, _K_ID, _K_NQB = (tl.constexpr(v) for v in (448.0, 576, 512, 8))


@triton.jit
def _trap_invalid_kv_access(TRAP_INVALID_KV_ACCESS: tl.constexpr) -> None:
    if TRAP_INVALID_KV_ACCESS:
        tl.inline_asm_elementwise(
            "trap; // dummy $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )


@triton.jit
def _qrow(rp):
    xg = tl.reshape(tl.load(rp + tl.arange(0, _K_ID)), (_K_NQB, _K_QBS))
    mx = tl.maximum(tl.max(tl.abs(xg), axis=1), 1e-4) / _K_FMAX
    rnd = (mx.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0xFF800000
    sc = tl.maximum(rnd.to(tl.float32, bitcast=True), 1e-30)
    fp = (xg.to(tl.float32) / sc[:, None]).to(tl.float8e4nv)
    u8 = tl.reshape(fp.to(tl.uint8, bitcast=True), (_K_ID,))
    rope = tl.load(rp + _K_FP8 + tl.arange(0, _K_BF16))
    return u8, ((rnd >> 23) & 0xFF).to(tl.uint8), rope


@triton.jit(do_not_specialize=["num_tokens", "block_stride", "num_cache_blocks"])
def _quantize_and_insert_k_kernel(
    k_ptr,
    slot_mapping_ptr,
    k_cache_ptr,
    num_tokens,
    cache_block_size: tl.constexpr,
    block_stride,
    num_cache_blocks,
    TRAP: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= num_tokens:
        return
    slot_idx = tl.load(slot_mapping_ptr + pid)
    if slot_idx == -1:
        return
    blk, pos = slot_idx // cache_block_size, slot_idx % cache_block_size
    if blk < 0 or blk >= num_cache_blocks:
        _trap_invalid_kv_access(TRAP)
    u8, sc_b, rope = _qrow(k_ptr + pid * _K_ID)
    cb = k_cache_ptr + blk.to(tl.int64) * block_stride.to(tl.int64)
    td, ro, so = cb + pos * _K_TD, tl.arange(0, _K_ID), tl.arange(0, _K_SC)
    tl.store(td + ro, u8, mask=ro < _K_FP8)
    sb_off = cache_block_size * _K_TD + pos * _K_SC + so
    tl.store(cb + sb_off, tl.where(so < 7, sc_b, 0).to(tl.uint8))
    rp = (td + _K_FP8).to(tl.pointer_type(tl.bfloat16))
    tl.store(rp + tl.arange(0, _K_BF16), rope)


def quantize_and_insert_k_cache(
    k: torch.Tensor, k_cache: torch.Tensor, slot_mapping: torch.Tensor
) -> None:
    """One-launch quantize-and-write into the FP8 SWA pool."""
    assert k.dim() == 2 and k.shape[1] == _IDIM and k.dtype == torch.bfloat16
    assert (
        k_cache.dim() == 3 and k_cache.shape[-1] == 584 and k_cache.dtype == torch.uint8
    )
    k = k if k.is_contiguous() else k.contiguous()
    s = (
        slot_mapping
        if slot_mapping.dtype == torch.long
        else slot_mapping.to(torch.long)
    )
    s = s if s.is_contiguous() else s.contiguous()
    if (n := int(s.shape[0])) > 0:
        bs, b0, nb = (
            int(k_cache.shape[1]),
            int(k_cache.stride(0)),
            int(k_cache.shape[0]),
        )
        fast_launch(
            _quantize_and_insert_k_kernel, (n,), k, s, k_cache, n, bs, b0, nb, TRAP=True
        )


@triton.jit(do_not_specialize=["N", "D", "Md", "sr0", "sc", "dr0", "dc"])
def _row_scatter_kernel(
    dp,
    slp,
    sp,
    N,
    D,
    Md,
    sr0,
    sc,
    dr0,
    dc,
    BN: tl.constexpr,
    BD: tl.constexpr,
    MN: tl.constexpr,
    SU: tl.constexpr,
    TR: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * BN + tl.arange(0, BN)
    c0, rm = tl.program_id(1).to(tl.int64) * BD, r < N
    sl = tl.load(slp + r, mask=rm, other=0).to(tl.int64)
    act = (rm & (sl >= 0)) if MN else rm
    oob = (sl >= Md) if MN else ((sl < 0) | (sl >= Md))
    if tl.max((act & oob).to(tl.int32), axis=0) != 0:
        _trap_invalid_kv_access(TR)
        act = act & (sl < Md) & (sl >= 0)
    if tl.max(act.to(tl.int32), axis=0) == 0:
        return
    rb = r[:, None] * sr0.to(tl.int64)
    sb = tl.where(act, sl, 0)[:, None] * dr0.to(tl.int64)
    if SU > 1:
        co = tl.max_contiguous(tl.multiple_of(c0 + tl.arange(0, BD), [2]), [BD])
        cm = (co // 2) < (D // 2)
        sf = tl.max_contiguous(tl.multiple_of(rb * 2 + co[None, :], [1, 2]), [1, BD])
        df = tl.max_contiguous(tl.multiple_of(sb * 2 + co[None, :], [1, 2]), [1, BD])
    else:
        co = c0 + tl.arange(0, BD)
        cm = co < D
        sf = rb + co[None, :].to(tl.int64) * sc
        df = sb + co[None, :].to(tl.int64) * dc
    m = act[:, None] & cm[None, :]
    tl.store(dp + df, tl.load(sp + sf, mask=m, other=0), mask=m)


def _al(t: torch.Tensor, nb: int) -> bool:
    eb = t.element_size()
    if eb >= nb or nb % eb != 0:
        return False
    vs = (t.shape[1] * eb, t.stride(0) * eb, t.storage_offset() * eb, t.data_ptr())
    return not any(v % nb for v in vs)


def _reinterpret_for_scatter(dst: torch.Tensor, src: torch.Tensor):
    if dst.stride(1) == 1 and src.stride(1) == 1:
        specs = (
            (torch.int64, 16, 2),
            (torch.int64, 8, 1),
            (torch.int32, 4, 1),
            (torch.int16, 2, 1),
        )
        for dt, nb, su in specs:
            if _al(dst, nb) and _al(src, nb):
                d2 = dst if dst.dtype == dt else dst.view(dt)
                s2 = src if src.dtype == dt else src.view(dt)
                return d2, s2, su
    if dst.element_size() == 1 and dst.dtype != torch.uint8:
        return dst.view(torch.uint8), src.view(torch.uint8), 1
    return dst, src, 1


def row_scatter(
    dst: torch.Tensor,
    slots: torch.Tensor,
    src: torch.Tensor,
    *,
    mask_negative: bool = False,
    trap_invalid_kv_access: bool = True,
) -> None:
    """In-place 2D row scatter ``dst[slots[r]] = src[r]``."""
    assert dst.dim() == src.dim() == 2
    assert dst.shape[1] == src.shape[1] and dst.dtype == src.dtype
    sl, nr, dc = slots.reshape(-1), int(src.shape[0]), int(src.shape[1])
    assert int(sl.numel()) == nr
    if nr == 0 or dc == 0:
        return
    if not (dst.is_cuda and src.is_cuda and sl.is_cuda):
        s64 = sl if sl.dtype == torch.long else sl.to(torch.long)
        if not mask_negative:
            dst.index_copy_(0, s64, src)
        elif (idx := (s64 >= 0).nonzero(as_tuple=False).flatten()).numel() > 0:
            dst.index_copy_(0, s64.index_select(0, idx), src.index_select(0, idx))
        return
    sl = sl if sl.is_contiguous() else sl.contiguous()
    dw, sw, su = _reinterpret_for_scatter(dst, src)
    de, md = int(sw.shape[1]), int(dw.shape[0])
    bd = 64 if de <= 64 else (128 if de <= 128 else 256)
    sr0, sc = int(sw.stride(0)) // su, int(sw.stride(1))
    dr0, d_c = int(dw.stride(0)) // su, int(dw.stride(1))
    a = (dw, sl, sw, nr, de, md, sr0, sc, dr0, d_c)
    g = (triton.cdiv(nr, 8), triton.cdiv(de, bd))
    kw = {
        "BN": 8,
        "BD": bd,
        "MN": mask_negative,
        "SU": su,
        "TR": trap_invalid_kv_access,
    }
    fast_launch(_row_scatter_kernel, g, *a, **kw, num_warps=4)


@triton.jit(do_not_specialize=["nt", "k0", "c0", "np", "nu", "bs", "s0", "s1"])
def _quantize_and_insert_k_cp_byte_sliced_kernel(
    kp, k0, csp, ubp, kcp, c0, nt, np, nu, bs, s0, s1, TR: tl.constexpr
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= nt:
        return
    slot = tl.load(csp + pid).to(tl.int64)
    if slot == -1:
        return
    blk, pos = slot // bs, slot % bs
    if blk < 0 or blk >= nu:
        _trap_invalid_kv_access(TR)
        return
    pblk = tl.load(ubp + blk).to(tl.int64)
    if pblk < 0 or pblk >= np:
        _trap_invalid_kv_access(TR)
        return
    db, sb = pos * _K_TD, bs * _K_TD + pos * _K_SC
    dh, sh = (db + _K_TD > s0) & (db < s1), (sb + _K_SC > s0) & (sb < s1)
    if not (dh or sh):
        return
    u8, sc_b, rope = _qrow(kp + pid * k0.to(tl.int64))
    dst = kcp + pblk * c0.to(tl.int64)
    if dh:
        ro, bp = tl.arange(0, _K_ID), db + tl.arange(0, _K_ID)
        tl.store(dst + (bp - s0), u8, mask=(ro < _K_FP8) & (bp >= s0) & (bp < s1))
        u16, lp = (
            rope.to(tl.uint16, bitcast=True),
            db + _K_FP8 + tl.arange(0, _K_BF16) * 2,
        )
        lm, hm = (lp >= s0) & (lp < s1), (lp + 1 >= s0) & (lp + 1 < s1)
        tl.store(dst + tl.where(lm, lp - s0, 0), (u16 & 0xFF).to(tl.uint8), mask=lm)
        hi = ((u16 >> 8) & 0xFF).to(tl.uint8)
        tl.store(dst + tl.where(hm, lp + 1 - s0, 0), hi, mask=hm)
    if sh:
        qi, sp = tl.arange(0, _K_NQB), sb + tl.arange(0, _K_NQB)
        sm, v = (sp >= s0) & (sp < s1), tl.where(qi < 7, sc_b, 0).to(tl.uint8)
        tl.store(dst + tl.where(sm, sp - s0, 0), v, mask=sm)


def quantize_and_insert_k_cache_cp_byte_sliced(
    k: torch.Tensor,
    k_cache_raw: torch.Tensor,
    slot_mapping: torch.Tensor,
    full_entries_per_block: int,
    cp_rank: int,
    cp_size: int,
    compaction: CPByteSlicedSlotCompaction,
) -> None:
    kc = k_cache_raw
    assert k.dim() == 2 and k.shape[1] == _IDIM and k.dtype == torch.bfloat16
    assert kc.dim() == 2 and kc.dtype == torch.uint8 and kc.stride(1) == 1
    feb, cpr, cps = int(full_entries_per_block), int(cp_rank), int(cp_size)
    assert feb > 0 and cps > 1 and 0 <= cpr < cps
    assert (
        compaction is not None
    ), "CP byte-sliced SWA insert requires metadata-precomputed compaction"
    ub, cs = compaction.unique_blocks, compaction.compact_slots
    nt, lb = int(slot_mapping.shape[0]), int(kc.shape[1])
    if nt == 0 or (nu := int(ub.numel())) == 0:
        return
    if k.stride(1) != 1:
        k = k.contiguous()
    ub = ub if ub.is_contiguous() else ub.contiguous()
    cs = cs if cs.is_contiguous() else cs.contiguous()
    s0 = cpr * lb
    if kc.is_cuda:
        ks0, c0 = int(k.stride(0)), int(kc.stride(0))
        np_, s1 = int(kc.shape[0]), s0 + lb
        a = (k, ks0, cs, ub, kc, c0, nt, np_, nu, feb, s0, s1)
        fast_launch(
            _quantize_and_insert_k_cp_byte_sliced_kernel,
            (nt,),
            *a,
            TR=True,
            num_warps=4,
        )
        return
    full = torch.zeros((nu, lb * cps), dtype=torch.uint8, device=kc.device)
    full[:, s0 : s0 + lb].copy_(kc.index_select(0, ub.long()))
    quantize_and_insert_k_cache(
        k, full.as_strided((nu, feb, 584), (lb * cps, 584, 1)), cs
    )
    row_scatter(kc, ub, full[:, s0 : s0 + lb])
