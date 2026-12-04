"""DSV4 CompressorFP8 Triton kernels (ported from vLLM, RTP-LLM-adapted)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

_HCA_NUM_T_SPLITS, _HCA_SPLIT_GRID = 4, 32
_HCA_SPLIT_WS_CACHE: dict[tuple[int, int], torch.Tensor] = {}
_DNS_BASE = ["nw", "kvs", "scs", "bts", "sp", "nr", "kbs", "cs_s"]
_FUSED_CONSTEXPR_BY_HEAD_DIM = {
    512: dict(quant_block=64, token_stride=576, scale_dim=8, num_warps=8),
    128: dict(quant_block=128, token_stride=128, scale_dim=4, num_warps=4),
}


@triton.jit
def _trap_invalid_kv_access(TRAP_INVALID_KV_ACCESS: tl.constexpr) -> None:
    if TRAP_INVALID_KV_ACCESS:
        tl.inline_asm_elementwise(
            "trap; // dummy $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1
        )


@triton.jit
def _m4(v, ALIGN4: tl.constexpr):
    return tl.multiple_of(v, 4) if ALIGN4 else v


@triton.jit
def _ld(p, m, EV: tl.constexpr):
    if EV:
        x = tl.load(p, mask=m, other=0.0, eviction_policy="evict_first")
        return x.to(tl.float32)
    return tl.load(p, mask=m, other=0.0).to(tl.float32)


@triton.jit
def _resolve_win(req, sp, nr, ss_p, cu_p, rm, BAT: tl.constexpr, BM: tl.constexpr):
    if not BAT:
        z = tl.zeros((BM,), dtype=tl.int64) if BM > 0 else tl.zeros((), dtype=tl.int64)
        return z + sp, z, z + nr
    m = rm if BM > 0 else None
    if BM > 0:
        rs = tl.load(ss_p + req, mask=m, other=0).to(tl.int64)
        lo = tl.load(cu_p + req, mask=m, other=0).to(tl.int64)
        return rs, lo, tl.load(cu_p + req + 1, mask=m, other=0).to(tl.int64) - lo
    rs, lo = tl.load(ss_p + req).to(tl.int64), tl.load(cu_p + req).to(tl.int64)
    return rs, lo, tl.load(cu_p + req + 1).to(tl.int64) - lo


@triton.jit
def _raw_src_idx(cpos, mp, rs, lo, rn, up_ptr, UNPAD: tl.constexpr):
    ur = mp & (cpos - rs >= 0) & (cpos - rs < rn)
    fs = tl.where(ur, lo + (cpos - rs), 0)
    return ur, tl.load(up_ptr + fs, mask=ur, other=0).to(tl.int64) if UNPAD else fs


@triton.jit
def _cache_slot_off(bt_p, bts, blk_sz, req, cpos, uc, NSB, RING: tl.constexpr):
    bi = (cpos // blk_sz) % tl.maximum(bts, 1)
    bn = tl.load(bt_p + req * bts + tl.where(uc, bi, 0), mask=uc, other=0)
    if tl.max((uc & (bn >= NSB)).to(tl.int32), axis=0) != 0:
        _trap_invalid_kv_access(True)
    vb, off = uc & (bn > 0), tl.where(uc, cpos % RING, 0).to(tl.int64)
    return vb, tl.where(vb, bn, 0).to(tl.int64) * RING + off


@triton.jit
def _softmax_acc(mi, di, acc, st, lm, kv, REDUCE: tl.constexpr):
    mn = tl.maximum(mi, tl.max(st, axis=0) if REDUCE else st)
    mns = tl.where(mn > float("-inf"), mn, 0.0)
    al = tl.where(mi > float("-inf"), tl.exp(mi - mns), 0.0)
    pt = tl.where(lm, tl.exp(st - (mns[None, :] if REDUCE else mns)), 0.0)
    ds = tl.sum(pt, axis=0) if REDUCE else pt
    ks = tl.sum(kv * pt, axis=0) if REDUCE else kv * pt
    return mn, di * al + ds, acc * al + ks


@triton.jit
def _rmsnorm_ckv(di, acc, w_ptr, eps, col, cm, HS: tl.constexpr, IS_2D: tl.constexpr):
    ckv = tl.where(di > 0.0, acc / tl.where(di > 0.0, di, 1.0), 0.0)
    w = tl.load(w_ptr + col, mask=cm, other=0.0)
    r = tl.rsqrt(tl.sum(ckv * ckv, axis=1 if IS_2D else 0) / HS + eps)
    return ckv * (r[:, None] * w[None, :] if IS_2D else r * w)


@triton.jit
def _quant_e4m3_ue8m0(x_2d):
    xf = x_2d.to(tl.bfloat16).to(tl.float32)
    exp = tl.ceil(tl.log2(tl.maximum(tl.max(tl.abs(xf), axis=1), 1e-4) / 448.0))
    u8 = tl.clamp(xf * tl.exp2(-exp)[:, None], -448.0, 448.0).to(tl.float8e4nv)
    return u8.to(tl.uint8, bitcast=True), exp


@triton.jit
def _rope(x, cp, csp, css, act, RP: tl.constexpr, BM: tl.constexpr):
    HS: tl.constexpr = 128 if BM > 1 else 512
    H2: tl.constexpr = RP // 2
    NP: tl.constexpr = HS // 2
    rp = tl.arange(0, NP) - ((HS - RP) // 2)
    ir, idx = rp >= 0, tl.maximum(rp, 0)
    ev, od = tl.split(tl.reshape(x, (BM, NP, 2) if BM > 1 else (NP, 2)))
    if BM > 1:
        cb, rm, iv = csp + cp[:, None] * css, act[:, None] & ir[None, :], idx[None, :]
    else:
        cb, rm, iv = csp + cp * css, ir, idx
    cv, sv = tl.load(cb + iv, mask=rm, other=1.0), tl.load(
        cb + H2 + iv, mask=rm, other=0.0
    )
    return tl.interleave(ev * cv - od * sv, od * cv + ev * sv)


@triton.jit
def _store584(x, cp, fp, sp, csp, css, RP: tl.constexpr):
    col, NOPE, nnb, si = tl.arange(0, 512), 512 - RP, (512 - RP) // 64, tl.arange(0, 8)
    xu8, exp = _quant_e4m3_ue8m0(tl.reshape(x, (8, 64)))
    tl.store(fp + col, tl.reshape(xu8, (512,)), mask=col < NOPE)
    tl.store(sp + si, tl.clamp(exp + 127.0, 0.0, 255.0).to(tl.uint8), mask=si < nnb)
    tl.store(sp + nnb, tl.zeros((), dtype=tl.uint8))
    rope = _rope(x, cp, csp, css, True, RP, 1)
    dst = (fp + NOPE).to(tl.pointer_type(tl.bfloat16)) + (col - NOPE)
    tl.store(dst, rope.to(tl.bfloat16), mask=col >= NOPE)


# fmt: off
@triton.jit(do_not_specialize=["N", "kv_s", "sc_s", "blk_sz", "num_st"])
def _save_partial_states_kernel(
    kv_ptr, kv_s, sc_ptr, sc_s, ap_ptr, pos_ptr, st_ptr, slot_ptr, up_ptr, act_ptr,
    N, blk_sz, num_st, HS: tl.constexpr, TB: tl.constexpr, SW: tl.constexpr,
    CR: tl.constexpr, USE_UP: tl.constexpr, USE_ACT: tl.constexpr, ALIGN4: tl.constexpr,
):
    # fmt: on
    idx = tl.program_id(0).to(tl.int64)
    if idx >= N:
        return
    tid = tl.load(act_ptr + idx).to(tl.int64) if USE_ACT else idx
    slot = tl.load(slot_ptr + tid)
    if slot < 0:
        return
    bidx, boff = (slot // blk_sz).to(tl.int64), slot % blk_sz
    if bidx < 0 or bidx >= num_st:
        _trap_invalid_kv_access(True)
    pos = tl.load(pos_ptr + tid)
    rid = tl.load(up_ptr + tid).to(tl.int64) if USE_UP else tid
    col, m = _m4(tl.arange(0, TB), ALIGN4), tl.arange(0, TB) < HS
    base = st_ptr + (bidx * blk_sz + boff).to(tl.int64) * (2 * SW)
    kvs, scs = _m4(kv_s.to(tl.int64), ALIGN4), _m4(sc_s.to(tl.int64), ALIGN4)
    tl.store(base + col, tl.load(kv_ptr + rid * kvs + col, mask=m), mask=m)
    ap = tl.load(ap_ptr + (pos % CR) * HS + col, mask=m)
    tl.store(base + SW + col, tl.load(sc_ptr + rid * scs + col, mask=m) + ap, mask=m)


def _get_hca_split_ws(nw: int, hd: int, dev: torch.device) -> torch.Tensor:
    n, sh = 3 * nw * _HCA_NUM_T_SPLITS * hd, (3, nw, _HCA_NUM_T_SPLITS, hd)
    if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return torch.empty(sh, dtype=torch.float32, device=dev)
    sid = int(torch.cuda.current_stream(dev).cuda_stream) if dev.type == "cuda" else 0
    did = (
        (0 if dev.type != "cuda" else torch.cuda.current_device())
        if dev.index is None
        else dev.index
    )
    cache_key = (did, sid)
    b = _HCA_SPLIT_WS_CACHE[cache_key] if cache_key in _HCA_SPLIT_WS_CACHE else None
    if b is None or int(b.numel()) < n:
        _HCA_SPLIT_WS_CACHE[cache_key] = b = torch.empty(
            (n,), dtype=torch.float32, device=dev
        )
    return b[:n].view(*sh)


def clear_hca_split_ws_cache() -> None:
    _HCA_SPLIT_WS_CACHE.clear()


# fmt: off
@triton.jit(do_not_specialize=["nw", "kvs", "scs", "bts", "sp", "nr", "NSB"])
def _hca_compress_split_stage1_kernel(
    sc_ptr, reqs, pos_p, bt_ptr, bts, blk_sz, kvr, kvs, scr, scs, ap_ptr, sp, nr, ssp,
    cup, kslot, up_ptr, act_ptr, ws_ptr, nw, NSB, BATCHED: tl.constexpr,
    RING: tl.constexpr, CACHE: tl.constexpr, UNPAD: tl.constexpr, ALIGN4: tl.constexpr,
):
    # fmt: on
    rid = tl.program_id(0).to(tl.int64)
    if rid >= nw:
        return
    tid = tl.load(act_ptr + rid).to(tl.int64)
    pos = tl.load(pos_p + tid).to(tl.int64)
    if tl.load(kslot + tid) < 0 or (pos + 1) % 128 != 0:
        return
    sp_t, dc, req = (
        tl.program_id(1) // 8,
        tl.program_id(1) % 8,
        tl.load(reqs + tid).to(tl.int64),
    )
    rs, lo, rn = _resolve_win(req, sp, nr, ssp, cup, True, BATCHED, 0)
    cpos = pos - 127 + (sp_t * 32 + tl.arange(0, 32)).to(tl.int64)
    kva, sca = _m4(kvs.to(tl.int64), ALIGN4), _m4(scs.to(tl.int64), ALIGN4)
    ur, rw_id = _raw_src_idx(cpos, cpos >= 0, rs, lo, rn, up_ptr, UNPAD)
    scb, kvb, fv = scr + rw_id * sca, kvr + rw_id * kva, ur
    if CACHE:
        vb, coff = _cache_slot_off(
            bt_ptr, bts, blk_sz, req, cpos, (cpos >= 0) & ~ur, NSB, RING
        )
        cb = sc_ptr + coff * 1024
        fv, scb, kvb = ur | vb, tl.where(ur, scb, cb + 512), tl.where(ur, kvb, cb)
    doff = _m4(dc * 64 + tl.arange(0, 64), ALIGN4)
    sr = _ld(scb[:, None] + doff[None, :], fv[:, None], True)
    ap_i = tl.where(ur, cpos % 128, 0)[:, None] * 512 + doff[None, :]
    ap, kv = _ld(ap_ptr + ap_i, ur[:, None], False), _ld(
        kvb[:, None] + doff[None, :], fv[:, None], True
    )
    m0, z = tl.full((64,), float("-inf"), dtype=tl.float32), tl.zeros(
        (64,), dtype=tl.float32
    )
    ms, ls, acs = _softmax_acc(
        m0, z, z, tl.where(fv[:, None], sr + ap, float("-inf")), fv[:, None], kv, True
    )
    off, pl = _m4((rid * 4 + sp_t) * 512 + doff, ALIGN4), nw.to(tl.int64) * 2048
    tl.store(ws_ptr + off, ms)
    tl.store(ws_ptr + pl + off, ls)
    tl.store(ws_ptr + 2 * pl + off, acs)


# fmt: off
@triton.jit(do_not_specialize=["nw", "kbs", "KV_BLOCK_STRIDE", "NUM_KV_BLOCKS", "cs_s"])
def _hca_compress_split_finalize_kernel(
    pos_p, nw_ptr, neps, cs_ptr, cs_s, kc_ptr, kslot, kbs, act_ptr, ws_ptr, nw,
    ROPE: tl.constexpr, KV_BLOCK_STRIDE, NUM_KV_BLOCKS, ALIGN4: tl.constexpr,
):
    # fmt: on
    rid = tl.program_id(0).to(tl.int64)
    if rid >= nw:
        return
    tid = tl.load(act_ptr + rid).to(tl.int64)
    ks, pos = tl.load(kslot + tid), tl.load(pos_p + tid).to(tl.int64)
    if ks < 0 or (pos + 1) % 128 != 0:
        return
    kb, kpos = ks // kbs, ks % kbs
    if kb < 0 or kb >= NUM_KV_BLOCKS:
        _trap_invalid_kv_access(True)
    col, pl, base = _m4(tl.arange(0, 512), ALIGN4), nw.to(tl.int64) * 2048, rid * 2048
    mg = tl.full((512,), float("-inf"), dtype=tl.float32)
    lg = tl.zeros((512,), dtype=tl.float32)
    ag = tl.zeros((512,), dtype=tl.float32)
    for s in tl.static_range(4):
        w = ws_ptr + base + s * 512 + col
        ms = tl.load(w, eviction_policy="evict_first")
        ls = tl.load(w + pl, eviction_policy="evict_first")
        acs = tl.load(w + 2 * pl, eviction_policy="evict_first")
        mn = tl.maximum(mg, ms)
        mns = tl.where(mn > float("-inf"), mn, 0.0)
        al = tl.where(mg > float("-inf"), tl.exp(mg - mns), 0.0)
        be = tl.where(ms > float("-inf"), tl.exp(ms - mns), 0.0)
        lg, ag, mg = lg * al + ls * be, ag * al + acs * be, mn
    nrm = _rmsnorm_ckv(lg, ag, nw_ptr, neps, col, col < 512, 512, False)
    blk = kc_ptr + kb.to(tl.int64) * KV_BLOCK_STRIDE.to(tl.int64)
    fp, sp_ = blk + kpos * 576, blk + kbs * 576 + kpos * 8
    _store584(nrm, (pos // 128) * 128, fp, sp_, cs_ptr, cs_s, ROPE)


# fmt: off
@triton.jit(
    do_not_specialize=_DNS_BASE
    + ["KV_BLOCK_STRIDE", "NUM_STATE_BLOCKS", "NUM_KV_BLOCKS"]
)
def _fused_kv_compress_norm_rope_insert_sparse_attn(
    sc_ptr, reqs, pos_p, bt_ptr, bts, blk_sz, kvr, kvs, scr, scs, ap_ptr, sp, nr, ssp,
    cup, nw_ptr, neps, cs_ptr, cs_s, kc_ptr, kslot, kbs, up_ptr, act_ptr, nw,
    CR: tl.constexpr, OVERLAP: tl.constexpr, ROPE: tl.constexpr, KV_BLOCK_STRIDE,
    NUM_STATE_BLOCKS, NUM_KV_BLOCKS, BATCHED: tl.constexpr, RING: tl.constexpr,
    CACHE: tl.constexpr, UNPAD: tl.constexpr, USE_ACT: tl.constexpr,
    ALIGN4: tl.constexpr,
):
    # fmt: on
    idx = tl.program_id(0).to(tl.int64)
    if idx >= nw:
        return
    tid = tl.load(act_ptr + idx).to(tl.int64) if USE_ACT else idx
    ks, pos = tl.load(kslot + tid).to(tl.int64), tl.load(pos_p + tid).to(tl.int64)
    if ks < 0 or (pos + 1) % CR != 0:
        return
    kb, kpos = ks // kbs, ks % kbs
    if kb < 0 or kb >= NUM_KV_BLOCKS:
        _trap_invalid_kv_access(True)
    req, col = tl.load(reqs + tid).to(tl.int64), _m4(tl.arange(0, 512), ALIGN4)
    cmask, WIN, SW = col < 512, (1 + OVERLAP) * CR, (1 + OVERLAP) * 512
    rs, lo, rn = _resolve_win(req, sp, nr, ssp, cup, True, BATCHED, 0)
    kva, sca = _m4(kvs.to(tl.int64), ALIGN4), _m4(scs.to(tl.int64), ALIGN4)
    start, mi = pos - WIN + 1, tl.full((512,), float("-inf"), dtype=tl.float32)
    di = tl.zeros((512,), dtype=tl.float32)
    acc = tl.zeros((512,), dtype=tl.float32)
    for ts in tl.range(0, WIN, 4, num_stages=1):
        tok = ts + tl.arange(0, 4)
        cpos, ho = start + tok.to(tl.int64), (tok >= CR).to(tl.int32) * 512
        mp = (cpos >= 0) & (tok < WIN)
        ur, rw_id = _raw_src_idx(cpos, mp, rs, lo, rn, up_ptr, UNPAD)
        scb, kvb, fv = scr + rw_id * sca + ho, kvr + rw_id * kva + ho, ur
        if CACHE:
            uc, NSB = mp & ~ur, NUM_STATE_BLOCKS
            vb, coff = _cache_slot_off(bt_ptr, bts, blk_sz, req, cpos, uc, NSB, RING)
            cb = sc_ptr + coff * (2 * SW) + ho
            fv, scb, kvb = ur | vb, tl.where(ur, scb, cb + SW), tl.where(ur, kvb, cb)
        lm, am = fv[:, None] & cmask[None, :], ur[:, None] & cmask[None, :]
        sr = _ld(scb[:, None] + col[None, :], lm, True)
        ap_i = tl.where(ur, cpos % CR, 0)[:, None] * SW + ho[:, None] + col[None, :]
        ap_v = _ld(ap_ptr + ap_i, am, False)
        kv = _ld(kvb[:, None] + col[None, :], lm, True)
        st = tl.where(lm, sr + ap_v, float("-inf"))
        mi, di, acc = _softmax_acc(mi, di, acc, st, lm, kv, True)
    nrm = _rmsnorm_ckv(di, acc, nw_ptr, neps, col, cmask, 512, False)
    blk = kc_ptr + kb.to(tl.int64) * KV_BLOCK_STRIDE.to(tl.int64)
    fp, sp_ = blk + kpos * 576, blk + kbs * 576 + kpos * 8
    _store584(nrm, (pos // CR) * CR, fp, sp_, cs_ptr, cs_s, ROPE)


# fmt: off
@triton.jit(
    do_not_specialize=_DNS_BASE
    + ["KV_BLOCK_STRIDE", "NUM_STATE_BLOCKS", "NUM_KV_BLOCKS"]
)
def _fused_kv_compress_norm_rope_insert_indexer_attn(
    sc_ptr, reqs, pos_p, bt_ptr, bts, blk_sz, kvr, kvs, scr, scs, ap_ptr, sp, nr, ssp,
    cup, nw_ptr, neps, cs_ptr, cs_s, kc_ptr, kslot, kbs, up_ptr, act_ptr, nw,
    CR: tl.constexpr, OVERLAP: tl.constexpr, ROPE: tl.constexpr, KV_BLOCK_STRIDE,
    NUM_STATE_BLOCKS, NUM_KV_BLOCKS, BATCHED: tl.constexpr, RING: tl.constexpr,
    CACHE: tl.constexpr, UNPAD: tl.constexpr, USE_ACT: tl.constexpr,
    ALIGN4: tl.constexpr,
):
    # fmt: on
    ro = tl.program_id(0).to(tl.int64) * 4 + tl.arange(0, 4)
    tv = ro < nw
    tid = tl.load(act_ptr + ro, mask=tv, other=0).to(tl.int64) if USE_ACT else ro
    ks = tl.load(kslot + tid, mask=tv, other=-1).to(tl.int64)
    pos = tl.load(pos_p + tid, mask=tv, other=0).to(tl.int64)
    ra = tv & (ks >= 0) & (((pos + 1) % CR) == 0)
    if tl.max(ra.to(tl.int32), axis=0) == 0:
        return
    kb, kpos = tl.where(ra, ks // kbs, 0), tl.where(ra, ks % kbs, 0)
    if tl.max((ra & ((kb < 0) | (kb >= NUM_KV_BLOCKS))).to(tl.int32), axis=0) != 0:
        _trap_invalid_kv_access(True)
    req = tl.load(reqs + tid, mask=ra, other=0).to(tl.int64)
    rs, lo, rn = _resolve_win(req, sp, nr, ssp, cup, ra, BATCHED, 4)
    col = _m4(tl.arange(0, 128), ALIGN4)
    cmask, WIN, SW = col < 128, (1 + OVERLAP) * CR, (1 + OVERLAP) * 128
    kva, sca = _m4(kvs.to(tl.int64), ALIGN4), _m4(scs.to(tl.int64), ALIGN4)
    start, mi = pos - WIN + 1, tl.full((4, 128), float("-inf"), dtype=tl.float32)
    di = tl.zeros((4, 128), dtype=tl.float32)
    acc = tl.zeros((4, 128), dtype=tl.float32)
    for step in tl.range(0, WIN, num_stages=1):
        cpos, ho = start + step, tl.where(step >= CR, 128, 0)
        mp = ra & (cpos >= 0)
        ur, rw_id = _raw_src_idx(cpos, mp, rs, lo, rn, up_ptr, UNPAD)
        scb, kvb, fv = scr + rw_id * sca + ho, kvr + rw_id * kva + ho, ur
        if CACHE:
            uc, NSB = mp & ~ur, NUM_STATE_BLOCKS
            vb, coff = _cache_slot_off(bt_ptr, bts, blk_sz, req, cpos, uc, NSB, RING)
            cb = sc_ptr + coff * (2 * SW) + ho
            fv, scb, kvb = ur | vb, tl.where(ur, scb, cb + SW), tl.where(ur, kvb, cb)
        tm, am = fv[:, None] & cmask[None, :], ur[:, None] & cmask[None, :]
        sr = _ld(scb[:, None] + col[None, :], tm, False)
        ap_i = tl.where(ur, cpos % CR, 0)[:, None] * SW + ho + col[None, :]
        ap_v = _ld(ap_ptr + ap_i, am, False)
        kv = _ld(kvb[:, None] + col[None, :], tm, False)
        st = tl.where(tm, sr + ap_v, float("-inf"))
        mi, di, acc = _softmax_acc(mi, di, acc, st, tm, kv, False)
    nrm = _rmsnorm_ckv(di, acc, nw_ptr, neps, col, cmask, 128, True)
    res = _rope(nrm, (pos // CR) * CR, cs_ptr, cs_s, ra, ROPE, 4) if ROPE > 0 else nrm
    xu8, exp = _quant_e4m3_ue8m0(res)
    bp, mo = kc_ptr + kb * KV_BLOCK_STRIDE.to(tl.int64), ra[:, None] & cmask[None, :]
    tl.store((bp + kpos * 128)[:, None] + col[None, :], xu8, mask=mo)
    sp_p = (bp + kbs * 128 + kpos * 4).to(tl.pointer_type(tl.float32))
    tl.store(sp_p, tl.exp2(exp), mask=ra)


def _fused_num_warps(head_dim: int, compress_ratio: int, cfg: dict) -> int:
    return 4 if head_dim == 512 and int(compress_ratio) >= 64 else int(cfg["num_warps"])


def _is_16b_aligned(kv, sc, ape, st, hd: int) -> bool:
    if (hd % 4) or any((t.data_ptr() % 16) or (t.stride(0) % 4) for t in (kv, sc, ape)):
        return False
    return st is None or (
        st.data_ptr() % 16 == 0 and st.stride(0) % 4 == 0 and st.stride(1) % 4 == 0
    )


def _resolve_active_and_unpad(n: int, pos, act, up):
    if n == 0 or (act is not None and int(act.shape[0]) == 0):
        return 0, False, pos, False, pos
    ua, aa = (True, act.contiguous()) if act is not None else (False, pos)
    nw = int(aa.shape[0]) if ua else n
    if up is None:
        return nw, ua, aa, False, pos
    assert int(up.shape[0]) == n
    return nw, ua, aa, True, up.contiguous()


def run_save_partial_states(
    kv: torch.Tensor,
    score: torch.Tensor,
    ape: torch.Tensor,
    positions: torch.Tensor,
    state_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    compress_ratio: int,
    unpad_restore: Optional[torch.Tensor] = None,
    active_indices: Optional[torch.Tensor] = None,
) -> None:
    """Per-token write of (kv | score+ape) into the fp32 state cache."""
    nw, ua, aa, uu, up_arg = _resolve_active_and_unpad(
        int(slot_mapping.shape[0]), positions, active_indices, unpad_restore
    )
    if nw == 0:
        return
    hs, sc, ap = int(kv.shape[-1]), state_cache.contiguous(), ape.contiguous()
    tb, sw = triton.next_power_of_2(hs), int(sc.shape[-1] // 2)
    p1 = (kv, kv.stride(0), score, score.stride(0), ap, positions)
    p2 = (sc, slot_mapping, up_arg, aa, nw, int(sc.shape[1]), int(sc.shape[0]))
    p3 = (hs, tb, sw, compress_ratio, uu, ua, _is_16b_aligned(kv, score, ap, sc, hs))
    nwps = 1 if hs <= 256 else (2 if hs <= 512 else 4)
    _save_partial_states_kernel[(nw,)](*p1, *p2, *p3, num_warps=nwps)


def run_fused_compress_kv_write(
    state_cache: Optional[torch.Tensor],
    token_to_req_indices: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: Optional[torch.Tensor],
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    cos_sin_cache: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    kv_raw: torch.Tensor,
    score_raw: torch.Tensor,
    ape: torch.Tensor,
    seq_start: int,
    disable_raw_path: bool = False,
    *,
    head_dim: int,
    rope_head_dim: int,
    compress_ratio: int,
    overlap: bool,
    seq_start_per_req: Optional[torch.Tensor] = None,
    cu_seq_per_req: Optional[torch.Tensor] = None,
    state_tokens_per_block: int,
    may_use_cache: bool = True,
    unpad_restore: Optional[torch.Tensor] = None,
    active_token_indices: Optional[torch.Tensor] = None,
) -> None:
    """Boundary-token compress->norm->rope->fp8 quant->KV-pool store."""
    raw_up = None if disable_raw_path else unpad_restore
    nw, ua, aa, uu, up_arg = _resolve_active_and_unpad(
        int(slot_mapping.shape[0]), positions, active_token_indices, raw_up
    )
    if nw == 0:
        return
    if head_dim not in _FUSED_CONSTEXPR_BY_HEAD_DIM:
        raise ValueError(f"Unsupported head_dim {head_dim}")
    cfg = _FUSED_CONSTEXPR_BY_HEAD_DIM[head_dim]
    if kv_raw.dtype != torch.float32 or score_raw.dtype != torch.float32:
        raise TypeError("run_fused_compress_kv_write requires float32 kv_raw/score_raw")
    bt = block_table
    bt_ok = bt is None or (bt.dim() == 2 and bt.shape[1] > 0 and bt.stride(0) > 0)
    eff_c = bool(may_use_cache) and bt_ok
    if eff_c:
        if state_cache is None or bt is None:
            raise ValueError(
                "state_cache and block_table are required when may_use_cache=True"
            )
        sc_al = sc_arg = state_cache.contiguous()
        assert sc_arg.dtype == kv_raw.dtype == score_raw.dtype
        assert int(sc_arg.shape[-1]) == 2 * (1 + int(overlap)) * head_dim
        ring, nsb = int(sc_arg.shape[1]), int(sc_arg.shape[0])
        bt_arg, bts = bt, int(bt.stride(0))
    else:
        sc_al, nsb, bt_arg, bts = None, 0, positions, 1
        sc_arg, ring = kv_raw, state_tokens_per_block
    ap, kvc, ks_m, cs = ape.contiguous(), kv_cache, kv_slot_mapping, cos_sin_cache
    cr, rhd, kbs = compress_ratio, rope_head_dim, int(kvc.shape[1])
    k_stride, nkb = int(kvc.stride(0)), int(kvc.shape[0])
    n_raw = 0 if disable_raw_path else int((raw_up if uu else kv_raw).shape[0])
    ss_raw, cu_raw = seq_start_per_req, cu_seq_per_req
    bat = not disable_raw_path and ss_raw is not None and cu_raw is not None
    ss_arg = ss_raw.contiguous() if bat else positions
    cu_arg = cu_raw.contiguous() if bat else positions
    al4 = _is_16b_aligned(kv_raw, score_raw, ap, sc_al, head_dim)
    a = (sc_arg, token_to_req_indices, positions, bt_arg, bts, state_tokens_per_block)
    b = (kv_raw, kv_raw.stride(0), score_raw, score_raw.stride(0), ap, seq_start)
    c = (n_raw, ss_arg, cu_arg)
    if head_dim == 512 and cr == 128 and not overlap and ua:
        ws = _get_hca_split_ws(nw, head_dim, kvc.device)
        d = (ks_m, up_arg, aa, ws, nw, nsb, bat, ring, eff_c, uu, al4)
        f1 = (positions, rms_norm_weight, rms_norm_eps, cs, cs.stride(0), kvc)
        f2 = (ks_m, kbs, aa, ws, nw, rhd, k_stride, nkb, al4)
        g1 = (nw, _HCA_SPLIT_GRID)
        _hca_compress_split_stage1_kernel[g1](*a, *b, *c, *d, num_warps=4, num_stages=1)
        _hca_compress_split_finalize_kernel[(nw,)](*f1, *f2, num_warps=4)
        return
    d1 = (rms_norm_weight, rms_norm_eps, cs, cs.stride(0), kvc, ks_m, kbs)
    d2 = (up_arg, aa, nw, cr, overlap, rhd, k_stride, nsb, nkb)
    d3 = (bat, ring, eff_c, uu, ua, al4)
    is_sp = head_dim == 512
    k = (
        _fused_kv_compress_norm_rope_insert_sparse_attn
        if is_sp
        else _fused_kv_compress_norm_rope_insert_indexer_attn
    )
    kw = {"num_warps": _fused_num_warps(head_dim, cr, cfg)}
    if is_sp and cr >= 64:
        kw["num_stages"] = 1
    k[(nw,) if is_sp else (triton.cdiv(nw, 4),)](*a, *b, *c, *d1, *d2, *d3, **kw)


def build_cos_sin_cache(freqs_cis: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Pack ``freqs_cis [max_pos, rope_head_dim/2] complex64`` to ``[max_pos, rope_head_dim]`` fp32."""
    dt = freqs_cis.dtype
    assert dt == torch.complex64, f"freqs_cis must be complex64, got {dt}"
    c = torch.cat((freqs_cis.real, freqs_cis.imag), dim=-1).float().contiguous()
    return c, int(c.shape[-1])
