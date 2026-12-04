"""DSV4 SWA FP8 KV cache -> BF16 dequant + gather (prefill side)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.dsv4.fp8._swa_cp_prefetch import (  # noqa: F401
    CPByteSlicedSwaPrefixPending,
    _acquire_cp_buffer,
    _cp_tp_all_gather,
    _fill_out_slices,
    _prep_extract,
    _scatter_cp_swa,
    _sync_p,
    _validate_runtime_gather_lens,
    build_pre_gathered_swa_pending,
    dequantize_and_gather_k_cache_slots_cp_byte_sliced,
    extract_swa_local_slices,
    prepare_dequantize_and_gather_k_cache_slots_cp_byte_sliced,
    start_dequantize_and_gather_k_cache_slots_cp_byte_sliced,
    wait_dequantize_and_gather_k_cache_slots_cp_byte_sliced,
)

NOPE_DIM, ROPE_DIM, HEAD_DIM, TILE_SIZE, NOPE_TILES = 448, 64, 512, 64, 7
TOKEN_DATA_SIZE, SCALE_BYTES_PER_TOKEN, ENTRY_BYTES = 576, 8, 584
TILE_T, TILE_T_RESTORE, FP8_DIM_POW2, N_SCALE_GROUPS, _MIN_CARRY = 4, 2, 512, 8, 512
_K_ND, _K_RD, _K_HD, _K_TS, _K_NT, _K_TDS = (
    tl.constexpr(v) for v in (448, 64, 512, 64, 7, 576)
)
_K_SBT, _K_EB, _K_TT, _K_TTR, _K_FDP, _K_NSG = (
    tl.constexpr(v) for v in (8, 584, 4, 2, 512, 8)
)


@lru_cache(maxsize=32)
def _cc_ok(dt: str, idx: int | None) -> bool:
    try:
        return dt == "cuda" and int(torch.cuda.get_device_capability(idx)[0]) in (9, 10)
    except Exception:
        return False


def direct_triton_fast_path_supported(device: torch.device) -> bool:
    d = torch.device(device)
    return _cc_ok(d.type, d.index)


def cp_swa_direct_dequant_scatter_enabled() -> bool:
    return True


def cp_direct_flat_pack_enabled() -> bool:
    return True


@triton.jit
def _trap_invalid_kv_access(TRAP: tl.constexpr) -> None:
    if TRAP:
        tl.inline_asm_elementwise(
            "trap; // dummy $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )


def build_dequant_cu_tiles_from_host(
    lens_host: Any, device: torch.device, tile_t: int = TILE_T
):
    cu, acc = [0], 0
    for v in lens_host:
        acc += (int(v) + tile_t - 1) // tile_t if int(v) > 0 else 0
        cu.append(acc)
    return torch.tensor(cu, dtype=torch.int32, device=device), acc


def build_dequant_cu_tiles_device(lens, tile_t: int = TILE_T) -> torch.Tensor:
    cu = torch.zeros(int(lens.numel()) + 1, dtype=torch.int32, device=lens.device)
    if lens.numel() > 0:
        t = (lens.to(torch.int32).clamp_min(0) + tile_t - 1) // tile_t
        torch.cumsum(t, dim=0, dtype=torch.int32, out=cu[1:])
    return cu


@triton.jit
def _sp2d(kc, phys, roff, cols, bs, nblk, RM: tl.constexpr, GC: tl.constexpr):
    if RM:
        br = roff // bs
        rel = (roff - br * bs)[:, None] + cols.to(tl.int64)[None, :]
        c = (rel >= bs).to(tl.int64) if GC else rel // bs
        b0 = (br[:, None] + c) * nblk * bs + phys[:, None] * bs
        return kc + b0 + (rel - c * bs)
    return kc + (phys * bs + roff)[:, None] + cols[None, :]


@triton.jit
def _dq_tile_2d(
    out, oroff, kc, phys, td, ts, lm, sm, bs, nblk, RM: tl.constexpr, GC: tl.constexpr
):
    fc, sc = tl.arange(0, _K_FDP), tl.arange(0, _K_NSG)
    rc, fm = tl.arange(0, _K_RD), lm[:, None] & (fc < _K_ND)[None, :]
    xf = tl.load(_sp2d(kc, phys, td, fc, bs, nblk, RM, GC), mask=fm, other=0)
    xf = xf.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    m_sc = lm[:, None] & (sc < _K_NT)[None, :]
    es = tl.load(_sp2d(kc, phys, ts, sc, bs, nblk, RM, GC), mask=m_sc, other=0)
    sc_f = tl.exp2(es.to(tl.float32) - 127.0)[:, :, None]
    x3 = tl.reshape(xf, (_K_TT, _K_NSG, _K_TS)) * sc_f
    xo = tl.reshape(x3, (_K_TT, _K_FDP)).to(tl.bfloat16)
    m_st = sm[:, None] & (fc < _K_ND)[None, :]
    tl.store(out + oroff[:, None] + fc[None, :], xo, mask=m_st)
    rp = _sp2d(kc, phys, td + _K_ND, rc * 2, bs, nblk, RM, GC)
    rb = tl.load(rp.to(tl.pointer_type(tl.bfloat16)), mask=lm[:, None], other=0)
    tl.store(out + oroff[:, None] + _K_ND + rc[None, :], rb, mask=sm[:, None])


@triton.jit
def _dq_row_1d(or_, fp, sp, bp, ok):
    fc, sc = tl.arange(0, _K_FDP), tl.arange(0, _K_NSG)
    rc, fm = tl.arange(0, _K_RD), ok & (fc < _K_ND)
    xf = tl.load(fp + fc, mask=fm, other=0).to(tl.float8e4nv, bitcast=True)
    es = tl.load(sp + sc, mask=ok & (sc < _K_NT), other=0)
    x2 = tl.reshape(xf.to(tl.float32), (_K_NSG, _K_TS))
    xo = tl.reshape(x2 * tl.exp2(es.to(tl.float32) - 127.0)[:, None], (_K_FDP,))
    tl.store(or_ + fc, xo.to(tl.bfloat16), mask=fm)
    rb = tl.load(bp.to(tl.pointer_type(tl.bfloat16)) + rc, mask=ok, other=0)
    tl.store(or_ + _K_ND + rc, rb, mask=ok)


@triton.jit
def _copy_entry(or_, td, ts, m):
    do, so = tl.arange(0, 1024), tl.arange(0, 8)
    dm, sm = do < _K_TDS, so < _K_SBT
    tl.store(or_ + do, tl.load(td + do, mask=m & dm, other=0), mask=dm)
    v = tl.load(ts + so, mask=m & sm, other=0)
    tl.store(or_ + _K_TDS + so, v, mask=sm)


@triton.jit(do_not_specialize=["os0", "os1", "off", "mb", "s0", "bs_s", "nb", "nr"])
def _dequantize_and_gather_k_kernel(
    out,
    os0,
    os1,
    kc,
    a1,
    a2,
    off,
    glp,
    mb,
    s0,
    cut,
    cud,
    nr,
    bs: tl.constexpr,
    bs_s,
    nb,
    TRAP: tl.constexpr,
    SLOTS: tl.constexpr,
    RM: tl.constexpr,
    GC: tl.constexpr,
    FL: tl.constexpr,
    CD: tl.constexpr,
):
    if FL:
        tid = tl.program_id(0)
        lo, hi = tid * 0, tid * 0 + nr
        while hi - lo > 1:
            mid = (lo + hi) >> 1
            lt = tid < tl.load(cut + mid)
            hi, lo = tl.where(lt, mid, hi), tl.where(lt, lo, mid)
        b, wid, nw = lo, tid - tl.load(cut + lo), 1
    else:
        b, wid, nw = tl.program_id(0), tl.program_id(1), tl.num_programs(1)
    if SLOTS:
        gl = tl.load(glp + b) if glp is not None else mb
        srp = a1 + b.to(tl.int64) * s0
    else:
        sl = tl.load(a1 + b)
        gl = tl.load(glp + b) if glp is not None else sl
        sp = sl - gl
    nt_raw = (gl + _K_TT - 1) // _K_TT
    nt = tl.minimum(nt_raw, wid + 1) if FL else nt_raw
    o64, st0, st1 = off.to(tl.int64), os0.to(tl.int64), os1.to(tl.int64)
    for tile in range(wid, nt, nw):
        iv = tile * _K_TT + tl.arange(0, _K_TT)
        rv = iv < gl
        if SLOTS:
            slts = tl.load(srp + iv, mask=rv, other=-1).to(tl.int64)
            sv, px = slts >= 0, slts // bs
            if tl.max((sv & (px >= nb.to(tl.int64))).to(tl.int32), axis=0) > 0:
                _trap_invalid_kv_access(TRAP)
            phys, pos, lm = tl.where(sv, px, 0), tl.where(sv, slts % bs, 0), rv & sv
        else:
            pv = sp + iv
            pr = tl.where(rv, pv, 0)
            bis = pr // bs
            if tl.max((rv & ((pv < 0) | (bis >= mb))).to(tl.int32), axis=0) > 0:
                _trap_invalid_kv_access(TRAP)
            px = tl.load(a2 + b * mb + bis, mask=rv, other=0)
            if tl.max((rv & ((px < 0) | (px >= nb))).to(tl.int32), axis=0) > 0:
                _trap_invalid_kv_access(TRAP)
            phys, pos, lm = px.to(tl.int64), (pr % bs).to(tl.int64), rv
        orow = o64 + iv.to(tl.int64)
        if CD:
            oro = (tl.load(cud + b).to(tl.int64) + orow) * st0
        else:
            oro = b.to(tl.int64) * st0 + orow * st1
        td, ts = pos * _K_TDS, bs * _K_TDS + pos * _K_SBT
        _dq_tile_2d(out, oro, kc, phys, td, ts, lm, rv, bs_s, nb, RM, GC)


_dequantize_and_gather_k_slots_kernel = _dequantize_and_gather_k_kernel


@triton.jit(
    do_not_specialize=[
        "out_stride0",
        "out_stride1",
        "offset",
        "max_blocks_per_seq",
        "block_stride",
    ]
)
def _gather_k_cache_packed_kernel(
    out_ptr,
    out_stride0,
    out_stride1,
    k_cache_ptr,
    seq_lens_ptr,
    block_table_ptr,
    offset,
    gather_lens_ptr,
    max_blocks_per_seq,
    cache_block_size: tl.constexpr,
    block_stride,
):
    b, wid, nw = tl.program_id(0), tl.program_id(1), tl.num_programs(1)
    sl = tl.load(seq_lens_ptr + b)
    gl = tl.load(gather_lens_ptr + b) if gather_lens_ptr is not None else sl
    sp, bt_row = sl - gl, block_table_ptr + b.to(tl.int64) * max_blocks_per_seq.to(
        tl.int64
    )
    s0, s1 = out_stride0.to(tl.int64), out_stride1.to(tl.int64)
    o64, bsz, bs_s = offset.to(tl.int64), cache_block_size, block_stride.to(tl.int64)
    for i in range(wid, gl, nw):
        pos = sp + i
        px = tl.load(bt_row + pos // bsz)
        tl.device_assert(px >= 0, "block_table contains -1")
        pib, cb = pos % bsz, k_cache_ptr + px.to(tl.int64) * bs_s
        orow = out_ptr + b.to(tl.int64) * s0 + (o64 + i.to(tl.int64)) * s1
        td = cb + pib * _K_TDS
        ts = cb + bsz * _K_TDS + pib * _K_SBT
        _copy_entry(orow, td, ts, True)


@triton.jit(do_not_specialize=["bsz", "t_loc", "bt_sb", "mb", "cbs", "csb", "nblk"])
def _gather_k_cache_packed_to_flat_kernel(
    out,
    kc,
    bt,
    pad_l,
    act_l,
    bsz,
    t_loc,
    bt_sb,
    mb,
    cbs,
    csb,
    nblk,
    BB: tl.constexpr,
    TRAP: tl.constexpr,
):
    tid = tl.program_id(0).to(tl.int64)
    if tid >= t_loc:
        return
    bo = tl.arange(0, BB)
    bm = bo < bsz
    pl = tl.load(pad_l + bo, mask=bm, other=0).to(tl.int64)
    pe = tl.cumsum(pl, axis=0)
    b = tl.sum((tid >= pe).to(tl.int32), axis=0)
    mb_m = bo == b
    tr = tid - tl.sum(tl.where(mb_m, pe - pl, 0), axis=0)
    av = tl.load(act_l + bo, mask=bm, other=0).to(tl.int64)
    al = tl.sum(tl.where(mb_m, av, 0), axis=0)
    lb, vl = tr // cbs, (tr < al) & ((tr // cbs) < mb)
    cx = tl.load(bt + b.to(tl.int64) * bt_sb + lb, mask=vl, other=-1).to(tl.int64)
    vb = vl & (cx >= 0) & (cx < nblk)
    if vl & ~vb:
        _trap_invalid_kv_access(TRAP)
    tib, cb = tr % cbs, kc + tl.where(vb, cx, 0) * csb
    td, ts = cb + tib * _K_TDS, cb + cbs * _K_TDS + tib * _K_SBT
    _copy_entry(out + tid * _K_EB, td, ts, vb)


@triton.jit(do_not_specialize=["os0", "n_tok"])
def _dequantize_packed_k_cache_flat_kernel(out, os0, packed, n_tok):
    toffs = tl.program_id(0).to(tl.int64) * _K_TT + tl.arange(0, _K_TT)
    rv, toff = toffs < n_tok, toffs * _K_EB
    zp = tl.zeros((_K_TT,), dtype=tl.int64)
    orow, ts = toffs * os0.to(tl.int64), toff + _K_TDS
    _dq_tile_2d(out, orow, packed, zp, toff, ts, rv, rv, 0, 1, False, False)


@triton.jit(do_not_specialize=["os0", "os1", "obs", "orb", "gr", "bsz", "nt", "off"])
def _restore_dequantize_scatter_packed_k_cache_flat_kernel(
    out,
    os0,
    os1,
    obs,
    orb,
    gat,
    gr,
    ridx,
    slp,
    cud,
    bsz,
    nt,
    off,
    BB: tl.constexpr,
    CD: tl.constexpr,
):
    tb, bo = tl.program_id(0).to(tl.int64) * _K_TTR, tl.arange(0, BB)
    sl = tl.load(slp + bo, mask=bo < bsz, other=0).to(tl.int64)
    se = tl.cumsum(sl, axis=0)
    ss, o64, s0, s1 = se - sl, off.to(tl.int64), os0.to(tl.int64), os1.to(tl.int64)
    for lt in tl.static_range(_K_TTR):
        t = tb + lt
        tv, b = t < nt, tl.sum((t >= se).to(tl.int32), axis=0)
        vb, mb = tv & (b >= 0) & (b < bsz), bo == b
        ssl, tr = tl.sum(tl.where(mb, sl, 0), axis=0), t - tl.sum(
            tl.where(mb, ss, 0), axis=0
        )
        sb = tl.where(vb, b, 0).to(tl.int64)
        dr = (tl.load(cud + sb, mask=vb, other=0).to(tl.int64) if CD else 0) + o64 + tr
        vd = vb & (ssl >= 0) & (tr >= 0) & (tr < ssl) & (dr >= 0) & (dr < orb)
        vd = vd if CD else (vd & (b < obs))
        dc = tl.where(vd, dr, 0)
        op = out + (dc * s0 if CD else sb * s0 + dc * s1)
        ri = tl.load(ridx + t, mask=tv, other=-1).to(tl.int64)
        vr = tv & (ri >= 0) & (ri < gr)
        tp = gat + tl.where(vr, ri, 0) * _K_EB
        _dq_row_1d(op, tp, tp + _K_TDS, tp + _K_ND, vd & vr)


@triton.jit(do_not_specialize=["out_stride0", "pool_block_stride", "num_cache_blocks"])
def _dequantize_slots_kernel(
    out_ptr,
    out_stride0,
    pool_ptr,
    pool_block_stride,
    slot_indices_ptr,
    block_size: tl.constexpr,
    num_cache_blocks,
    TRAP: tl.constexpr,
):
    pid = tl.program_id(0)
    slot, orow = tl.load(slot_indices_ptr + pid), out_ptr + pid.to(
        tl.int64
    ) * out_stride0.to(tl.int64)
    if slot < 0:
        tl.store(orow + tl.arange(0, _K_HD), tl.zeros((_K_HD,), dtype=tl.bfloat16))
        return
    blk, off = (slot // block_size).to(tl.int64), slot % block_size
    if blk < 0 or blk >= num_cache_blocks:
        _trap_invalid_kv_access(TRAP)
    cb = pool_ptr + blk * pool_block_stride.to(tl.int64)
    td, ts = cb + off * _K_TDS, cb + block_size * _K_TDS + off * _K_SBT
    _dq_row_1d(orow, td, ts, td + _K_ND, True)


def _ok_cuda(t, dev, dt, d=None, cg=True) -> bool:
    if not (t.is_cuda and t.device == dev and t.dtype == dt):
        return False
    return (d is None or t.dim() == d) and (not cg or t.is_contiguous())


def _ok_kc(kc, dev=None) -> bool:
    ok = kc.dim() == 3 and kc.shape[-1] == ENTRY_BYTES and kc.dtype == torch.uint8
    ok = ok and kc.stride(2) == 1 and kc.stride(1) == ENTRY_BYTES
    return ok and (dev is None or (kc.is_cuda and kc.device == dev))


def _ok_direct_bf16(out, offset: int) -> bool:
    dev = out.device
    return (
        direct_triton_fast_path_supported(dev)
        and int(offset) >= 0
        and _ok_cuda(out, dev, torch.bfloat16, cg=False)
        and int(out.shape[-1]) == HEAD_DIM
    )


def _ok_out(out, B, cud, req=0, total=False, strict=False) -> bool:
    assert not strict or (out.shape[-1] == HEAD_DIM and out.dtype == torch.bfloat16)
    if cud is not None:
        ok = out.dim() == 2 and int(out.stride(1)) == 1
        ok = ok and _ok_cuda(cud, out.device, torch.int32, 1) and int(cud.numel()) >= B
        assert not strict or ok
        return strict or (ok and (not total or req <= int(out.shape[0])))
    ok = out.dim() == 3
    if strict:
        assert ok
        return True
    ok = ok and int(out.stride(2)) == 1 and req <= int(out.shape[1])
    return ok and (int(out.shape[0]) >= B if total else B == int(out.shape[0]))


def _launch_dq(out, kc, a1, a2, cfg, raw, tiles):
    off, gl, mb, hint = cfg
    nr, (cu_t, tt, cu_d) = int(a1.shape[0]), tiles
    if nr == 0 or (cu_t is not None and tt is not None and int(tt) <= 0):
        return
    slots = a2 is None
    if cu_t is not None and tt is not None:
        assert (
            _ok_cuda(cu_t, out.device, torch.int32, 1) and int(cu_t.numel()) == nr + 1
        )
        grid, fl, cua = (int(tt),), True, cu_t
    else:
        tgt = max(128, (2048 + nr - 1) // nr)
        cap = min(tgt, max(1, (int(hint) + TILE_T - 1) // TILE_T)) if hint > 0 else tgt
        grid, fl, cua = (nr, min(1024, cap)), False, None
    k3 = (int(kc.shape[1]), int(kc.stride(0)), int(kc.shape[0]))
    bs, bs_s, nb = k3 if raw is None else raw
    a2e, me, s0 = (a1, hint, int(a1.stride(0))) if slots else (a2, mb, 0)
    p1 = (out, out.stride(0), out.stride(1), kc, a1, a2e, int(off))
    p2 = (gl, me, s0, cua, cu_d, nr)
    kw = {"bs": int(bs), "bs_s": int(bs_s), "nb": int(nb), "TRAP": True, "SLOTS": slots}
    kw.update(
        RM=raw is not None, GC=int(bs_s) >= _MIN_CARRY, FL=fl, CD=cu_d is not None
    )
    _dequantize_and_gather_k_kernel[grid](*p1, *p2, **kw, num_warps=4)


def dequantize_and_gather_k_cache(
    out: torch.Tensor,
    k_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor | None,
    block_table: torch.Tensor,
    block_size: int,
    offset: int,
    *,
    cu_tiles=None,
    total_tiles=None,
    cu_dst_offsets=None,
    max_tokens_hint: int = 0,
) -> None:
    del block_size
    kc, sl, bt, cu_d = k_cache, seq_lens, block_table, cu_dst_offsets
    _ok_out(out, int(sl.shape[0]), cu_d, strict=True)
    assert _ok_kc(kc) and bt.dtype == torch.int32 and bt.is_contiguous()
    h = int(max_tokens_hint) or int(out.shape[0] if cu_d is not None else out.shape[1])
    cfg = (offset, gather_lens, int(bt.shape[-1]), h)
    _launch_dq(out, kc, sl, bt, cfg, None, (cu_tiles, total_tiles, cu_d))


def _launch_dequantize_and_gather_k_slots_cp_rank_major_unchecked(
    out,
    gathered,
    compact_slots,
    gather_lens,
    offset,
    *,
    full_entries_per_block,
    num_unique_blocks,
    cu_tiles=None,
    total_tiles=None,
    cu_dst_offsets=None,
):
    cs, g, feb, ub = compact_slots, gathered, full_entries_per_block, num_unique_blocks
    if int(cs.shape[0]) > 0 and (W := int(cs.shape[1])) > 0:
        cfg, raw = (offset, gather_lens, 0, W), (feb, int(g.shape[1]), ub)
        _launch_dq(out, g, cs, None, cfg, raw, (cu_tiles, total_tiles, cu_dst_offsets))


def dequantize_and_gather_k_cache_slots(
    out: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    gather_lens: torch.Tensor | None,
    offset: int,
    *,
    cu_tiles=None,
    total_tiles=None,
    cu_dst_offsets=None,
) -> None:
    sm, kc, cu_d = slot_mapping, k_cache, cu_dst_offsets
    assert sm.dim() == 2 and _ok_kc(kc)
    B, W = int(sm.shape[0]), int(sm.shape[1])
    _ok_out(out, B, cu_d, strict=True)
    assert (cu_d is not None or B == int(out.shape[0])) and (
        gather_lens is None or int(gather_lens.shape[0]) == B
    )
    if B > 0 and W > 0:
        sm_c = sm.to(device=out.device, dtype=torch.int64).contiguous()
        gl = (
            None
            if gather_lens is None
            else gather_lens.to(device=out.device, dtype=torch.int32).contiguous()
        )
        _launch_dq(
            out, kc, sm_c, None, (offset, gl, 0, W), None, (cu_tiles, total_tiles, cu_d)
        )


def try_dequantize_and_gather_k_cache_slots_to_workspace(
    out: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    gather_lens: torch.Tensor,
    offset: int,
    *,
    cu_tiles=None,
    total_tiles=None,
    cu_dst_offsets=None,
) -> bool:
    dev, kc, sm, gl = out.device, k_cache, slot_mapping, gather_lens
    B, W = int(sm.shape[0]), int(sm.shape[1])
    ok = _ok_direct_bf16(out, offset) and _ok_kc(kc, dev) and kc.shape[0] > 0
    ok = ok and kc.shape[1] > 0 and _ok_cuda(sm, dev, torch.int64, 2)
    ok = ok and _ok_cuda(gl, dev, torch.int32, 1) and int(gl.numel()) == B
    if not (ok and _ok_out(out, B, cu_dst_offsets, int(offset) + W)):
        return False
    if B > 0 and W > 0:
        tl = (cu_tiles, total_tiles, cu_dst_offsets)
        _launch_dq(out, kc, sm, None, (offset, gl, 0, W), None, tl)
    return True


def gather_k_cache_packed(
    out, k_cache, seq_lens, gather_lens, block_table, block_size, offset
) -> None:
    kc, sl, bt, gl, bs = k_cache, seq_lens, block_table, gather_lens, block_size
    o_ok = out.dim() == 3 and out.shape[-1] == ENTRY_BYTES and out.dtype == torch.uint8
    assert o_ok and out.stride(2) == 1 and _ok_kc(kc)
    assert bt.dtype == torch.int32 and bt.is_contiguous() and bt.device == kc.device
    if (nr := int(sl.shape[0])) > 0:
        a1 = (out, out.stride(0), out.stride(1), kc, sl, bt)
        _gather_k_cache_packed_kernel[(nr, 128)](
            *a1, offset, gl, bt.shape[-1], bs, kc.stride(0)
        )


def try_gather_k_cache_packed_to_flat(
    out: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    per_req_padded_lens: torch.Tensor,
    per_req_actual_lens: torch.Tensor,
    *,
    block_size: int,
    has_actual_tokens: bool,
) -> bool:
    dev, B, bs = out.device, int(per_req_padded_lens.numel()), int(block_size)
    tl_ = int(out.shape[0]) if out.dim() == 2 else -1
    kc, bt, pl, al = k_cache, block_table, per_req_padded_lens, per_req_actual_lens
    ok = cp_direct_flat_pack_enabled() and direct_triton_fast_path_supported(dev)
    ok = ok and 0 < B <= 64 and tl_ >= 0 and _ok_cuda(out, dev, torch.uint8, 2)
    ok = ok and tuple(out.shape) == (tl_, ENTRY_BYTES) and _ok_kc(kc, dev)
    ok = ok and int(kc.shape[1]) == bs and _ok_cuda(bt, dev, torch.int32, 2, False)
    ok = (
        ok and int(bt.shape[0]) >= B and int(bt.stride(1)) == 1 and int(al.numel()) == B
    )
    if not (
        ok and _ok_cuda(pl, dev, torch.int32, 1) and _ok_cuda(al, dev, torch.int32, 1)
    ):
        return False
    if tl_ == 0:
        return True
    if (
        int(kc.shape[0]) <= 0
        or bs <= 0
        or (has_actual_tokens and int(bt.shape[1]) <= 0)
    ):
        return False
    a1 = (out, kc, bt, pl, al, B, tl_, int(bt.stride(0)))
    a2 = (int(bt.shape[1]), bs, int(kc.stride(0)), int(kc.shape[0]))
    _gather_k_cache_packed_to_flat_kernel[(tl_,)](
        *a1, *a2, BB=triton.next_power_of_2(B), TRAP=True, num_warps=4
    )
    return True


def dequantize_packed_k_cache_flat(out: torch.Tensor, packed: torch.Tensor) -> None:
    o_ok = out.dim() == 2 and out.shape[-1] == HEAD_DIM and out.dtype == torch.bfloat16
    assert o_ok and out.stride(1) == 1 and packed.dim() == 2
    p_ok = packed.shape == (out.shape[0], ENTRY_BYTES) and packed.dtype == torch.uint8
    assert p_ok and packed.stride() == (ENTRY_BYTES, 1)
    if (nt := int(out.shape[0])) > 0:
        _dequantize_packed_k_cache_flat_kernel[(triton.cdiv(nt, TILE_T),)](
            out, out.stride(0), packed, nt, num_warps=4
        )


def try_restore_dequantize_scatter_packed_k_cache_flat(
    out: torch.Tensor,
    gathered: torch.Tensor,
    restore_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    offset: int,
    *,
    seq_lens_total: int,
    cu_dst_offsets: torch.Tensor | None = None,
) -> bool:
    g, ri, sl, cud = gathered, restore_indices, seq_lens, cu_dst_offsets
    B, nt, slt = int(sl.numel()), int(ri.numel()), int(seq_lens_total)
    if slt < 0 or nt != slt:
        raise ValueError(
            f"restore row count ({nt}) does not match host seq_lens total ({slt})"
        )
    if B == 0:
        return nt == 0
    dev, hcd = out.device, cud is not None
    ok = _ok_direct_bf16(out, offset) and B <= 64 and _ok_cuda(g, dev, torch.uint8, 2)
    ok = ok and g.shape[-1] == ENTRY_BYTES and _ok_cuda(ri, dev, torch.int64, 1)
    ok = ok and _ok_cuda(sl, dev, torch.int32, 1)
    if not (ok and _ok_out(out, B, cud, nt if hcd else int(offset) + 1, total=hcd)):
        return False
    if not hcd and nt > B * (int(out.shape[1]) - int(offset)):
        return False
    if nt > 0:
        obs, orb = (
            (1, int(out.shape[0])) if hcd else (int(out.shape[0]), int(out.shape[1]))
        )
        a1 = (out, out.stride(0), out.stride(1), obs, orb, g, int(g.shape[0]))
        a2 = (ri, sl, cud, B, nt, int(offset))
        grid = (triton.cdiv(nt, TILE_T_RESTORE),)
        _restore_dequantize_scatter_packed_k_cache_flat_kernel[grid](
            *a1, *a2, BB=triton.next_power_of_2(B), CD=hcd, num_warps=1
        )
    return True


def dequantize_slots_to_bf16(
    pool_3d: torch.Tensor, slot_indices: torch.Tensor
) -> torch.Tensor:
    assert _ok_kc(pool_3d)
    N = int(slot_indices.numel())
    out = torch.empty((N, HEAD_DIM), dtype=torch.bfloat16, device=pool_3d.device)
    if N > 0:
        si = slot_indices.reshape(-1).to(torch.int64).contiguous()
        a1 = (out, out.stride(0), pool_3d, int(pool_3d.stride(0)), si)
        _dequantize_slots_kernel[(N,)](
            *a1, int(pool_3d.shape[1]), int(pool_3d.shape[0]), TRAP=True
        )
    return out
