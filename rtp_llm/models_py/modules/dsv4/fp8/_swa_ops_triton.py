"""DSV4 prefill SWA Triton helpers: gather lens, slot mappings, combine top-k + SWA."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.dsv4.fp8._kv_cache_utils import fast_launch

_SPARSE_PREFILL_TOPK_ALIGNMENT, _CB_T, _CB_C = 128, 16, 64
_K_CBT, _K_CBC = tl.constexpr(16), tl.constexpr(64)


@triton.jit(do_not_specialize=["nr"])
def _compute_prefill_gather_lens_kernel(
    slp, qsp, glp, nr, W: tl.constexpr, BM: tl.constexpr
):
    o = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    m = o < nr
    sl = tl.load(slp + o, mask=m, other=0)
    ql = tl.load(qsp + o + 1, mask=m, other=0) - tl.load(qsp + o, mask=m, other=0)
    v = (ql + tl.minimum(tl.maximum(sl - ql, 0), tl.maximum(W - 1, 0))).to(tl.int32)
    tl.store(glp + o, v, mask=m)


def compute_prefill_gather_lens(
    seq_lens: torch.Tensor, query_start_loc: torch.Tensor, window_size: int
) -> torch.Tensor:
    assert seq_lens.dtype == query_start_loc.dtype == torch.int32 and window_size >= 1
    assert seq_lens.dim() == query_start_loc.dim() == 1
    nr = int(seq_lens.numel())
    assert int(query_start_loc.numel()) == nr + 1
    out = torch.empty(nr, dtype=torch.int32, device=seq_lens.device)
    if nr == 0:
        return out
    if not seq_lens.is_cuda:
        ql = query_start_loc[1:] - query_start_loc[:-1]
        px = (seq_lens - ql).clamp(min=0, max=max(window_size - 1, 0))
        return out.copy_((ql + px).to(torch.int32))
    sl, qs = seq_lens.contiguous(), query_start_loc.contiguous()
    g, w_ = (triton.cdiv(nr, 128),), int(window_size)
    fast_launch(_compute_prefill_gather_lens_kernel, g, sl, qs, out, nr, W=w_, BM=128)
    return out


@triton.jit(do_not_specialize=["nt"])
def _compute_window_topk_and_length_varlen_kernel(
    tk_p,
    tl_p,
    cu_p,
    pos_p,
    pfx_p,
    req_p,
    nt,
    W: tl.constexpr,
    BT: tl.constexpr,
    BW: tl.constexpr,
):
    rows, cols = tl.program_id(0) * BT + tl.arange(0, BT), tl.arange(0, BW)
    rm, cm = rows < nt, cols < W
    req = tl.load(req_p + rows, mask=rm, other=0).to(tl.int64)
    pos = tl.load(pos_p + rows, mask=rm, other=0).to(tl.int32)
    pfx = tl.load(pfx_p + req, mask=rm, other=0).to(tl.int32)
    rs = tl.load(cu_p + req, mask=rm, other=0).to(tl.int32)
    lp = pos - pfx
    ws = tl.maximum(lp - W + 1, 0)
    tl.store(tl_p + rows, tl.minimum(lp + 1, W), mask=rm)
    idx = rs[:, None] + ws[:, None] + cols[None, :]
    out = tl.where((ws[:, None] + cols[None, :]) <= lp[:, None], idx, -1)
    tl.store(
        tk_p + rows[:, None] * W + cols[None, :], out, mask=rm[:, None] & cm[None, :]
    )


def compute_window_topk_and_length_varlen(
    window_size: int,
    cu_seqlens: torch.Tensor,
    position_ids: torch.Tensor,
    prefix_lengths: torch.Tensor,
    req_id_per_token: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    w, cu = int(window_size), cu_seqlens.reshape(-1)
    pos, pf = position_ids.reshape(-1), prefix_lengths.reshape(-1)
    rq = req_id_per_token.reshape(-1)
    assert w >= 1 and pos.numel() == rq.numel()
    dev, nt = pos.device, int(pos.numel())
    ti = torch.empty((nt, w), dtype=torch.int32, device=dev)
    tl_ = torch.empty(nt, dtype=torch.int32, device=dev)
    if nt == 0:
        return ti, tl_
    if not pos.is_cuda:
        ri = rq.to(device=dev, dtype=torch.long)
        cu_i, pf_i, ps_i = (t.to(device=dev, dtype=torch.int32) for t in (cu, pf, pos))
        lp = ps_i - pf_i.gather(0, ri)
        ws = (lp.unsqueeze(1) - w + 1).clamp_min(0)
        li = ws + torch.arange(w, device=dev, dtype=torch.int32)
        base = cu_i.gather(0, ri).unsqueeze(1) + li
        ti.copy_(torch.where(li > lp.unsqueeze(1), -1, base))
        tl_.copy_(torch.clamp(lp + 1, max=w))
        return ti, tl_
    cu, pf, rq = [
        t.to(device=dev, dtype=torch.int32).contiguous() for t in (cu, pf, rq)
    ]
    bt, bw = 16, max(1, triton.next_power_of_2(w))
    a, g = (ti, tl_, cu, pos.contiguous(), pf, rq, nt), (triton.cdiv(nt, bt),)
    kw = {"W": w, "BT": bt, "BW": bw}
    fast_launch(_compute_window_topk_and_length_varlen_kernel, g, *a, **kw)
    return ti, tl_


@triton.jit(do_not_specialize=["nr", "w", "btr", "btc", "mb", "eb", "tpb", "rg"])
def _compute_swa_slot_mapping_kernel(
    out,
    bt,
    a1,
    a2,
    sq,
    nr,
    w,
    btr,
    btc,
    mb,
    eb,
    tpb,
    rg,
    MD: tl.constexpr,
    BM: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    if MD == 2:
        inr = i < w
        rq = tl.load(a1 + i, mask=inr, other=-1).to(tl.int64)
        rp = tl.load(a2 + i, mask=inr, other=-1).to(tl.int64)
        vr = inr & (rq >= 0) & (rq < nr)
        b = tl.where(vr, rq, 0)
        sl = tl.load(sq + b, mask=vr, other=0).to(tl.int64)
        pos, pv, oo, om = tl.maximum(rp, 0), vr & (rp >= 0) & (rp < sl), i, inr
    else:
        b = tl.program_id(1).to(tl.int64)
        if b >= nr:
            return
        sl = tl.load(sq + b).to(tl.int64)
        if MD == 1:
            g = tl.load(a1 + b).to(tl.int64)
            ap = (sl - g) + i
            pv = (i < g) & (ap >= 0)
            pos, oo, om = tl.where(pv, ap, 0), b * w + i, i < w
        else:
            qs = tl.load(a1 + b).to(tl.int64)
            ql = tl.load(a1 + b + 1).to(tl.int64) - qs
            pos, pv, oo, om = (sl - ql) + i, i < ql, qs + i, i < ql
    bs = pos // tpb
    ic = pv & (bs < mb)
    off_b = b * btr + tl.where(ic, bs, 0) * btc
    bid = tl.load(bt + off_b, mask=ic, other=-1).to(tl.int64)
    ro, ok = pos % rg, ic & (bid > 0)
    if MD != 1:
        ok = ok & ((pos + rg) >= tl.minimum((bs + 1) * tpb, sl))
    tl.store(out + oo, tl.where(ok, bid * eb + ro.to(tl.int64), -1), mask=om)


def _sm(shape, bt, a1, seq, w, eb, tpb, rg, a2=None, md=0):
    eb, tpb, rg = int(eb), int(tpb), int(rg)
    assert bt.dtype == seq.dtype == torch.int32 and eb >= 1 and tpb >= 1 and rg >= 1
    out, nr = torch.empty(shape, dtype=torch.long, device=bt.device), int(seq.shape[0])
    if nr > 0 and w > 0:
        g = (triton.cdiv(w, 256), 1) if md == 2 else (max(1, triton.cdiv(w, 256)), nr)
        b0, b1 = int(bt.stride(0)), int(bt.stride(1))
        mb, a2p = int(bt.shape[1]), (a1 if a2 is None else a2)
        a = (out, bt, a1, a2p, seq, nr, w, b0, b1, mb, eb, tpb, rg)
        fast_launch(_compute_swa_slot_mapping_kernel, g, *a, MD=md, BM=256)
    return out


def compute_swa_slot_mapping(
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    num_tokens: int,
    *,
    pool_entries_per_block: int,
    tokens_per_block_for_block_table: int,
    ring_entries: int,
) -> torch.Tensor:
    assert query_start_loc.dtype == torch.int32
    a = (block_table, query_start_loc, seq_lens, num_tokens)
    eb, tpb = pool_entries_per_block, tokens_per_block_for_block_table
    return _sm((num_tokens,), *a, eb, tpb, ring_entries)


def compute_swa_slot_mapping_from_positions(
    block_table: torch.Tensor,
    req_id_per_token: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    num_tokens: int,
    pool_entries_per_block: int,
    tokens_per_block_for_block_table: int,
    ring_entries: int,
) -> torch.Tensor:
    rq, ps, bt, sq = req_id_per_token, positions, block_table, seq_lens
    assert bt.ndim == 2 and sq.ndim == 1 and rq.dtype == ps.dtype == torch.int32
    assert bt.shape[0] == sq.numel() and 0 <= num_tokens <= min(rq.numel(), ps.numel())
    assert bt.device == rq.device == ps.device == sq.device
    assert 1 <= int(ring_entries) <= int(pool_entries_per_block)
    eb, tpb, rg = pool_entries_per_block, tokens_per_block_for_block_table, ring_entries
    bt_c, rq_c = bt.contiguous(), rq.reshape(-1).contiguous()
    sq_c, ps_c = sq.contiguous(), ps.reshape(-1).contiguous()
    return _sm((num_tokens,), bt_c, rq_c, sq_c, num_tokens, eb, tpb, rg, ps_c, md=2)


def compute_suffix_pool_slot_mapping(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor,
    *,
    entries_per_block: int,
    tokens_per_block_for_block_table: int,
    ring_entries: int,
    max_gather: int,
) -> torch.Tensor:
    dev = block_table.device
    sl, gl = seq_lens.reshape(-1).contiguous(), gather_lens.reshape(-1).contiguous()
    B = int(sl.numel())
    assert int(gl.numel()) == B
    if B == 0 or max_gather <= 0:
        return torch.empty((B, 0), dtype=torch.long, device=dev)
    if int(block_table.shape[1]) <= 0:
        return torch.full((B, max_gather), -1, dtype=torch.long, device=dev)
    assert int(block_table.shape[0]) >= B
    eb, tpb, rg = entries_per_block, tokens_per_block_for_block_table, ring_entries
    return _sm((B, max_gather), block_table, gl, sl, max_gather, eb, tpb, rg, md=1)


@triton.jit(do_not_specialize=["nt", "M", "bo"])
def _compute_swa_slot_in_flat_kernel(
    out,
    pos,
    req,
    pfx,
    cu,
    nt,
    M,
    bo,
    W: tl.constexpr,
    BM: tl.constexpr,
    HC: tl.constexpr,
):
    o = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    m = o < nt
    rq = tl.load(req + o, mask=m, other=0).to(tl.int64)
    p = tl.load(pos + o, mask=m, other=0).to(tl.int64)
    px = tl.load(pfx + rq, mask=m, other=0).to(tl.int64)
    b0 = rq * M.to(tl.int64) + bo.to(tl.int64)
    b = tl.load(cu + rq, mask=m, other=0).to(tl.int64) if HC else b0
    tl.store(out + o, b + tl.minimum(px, W - 1) + (p - px), mask=m)


@triton.jit(do_not_specialize=["nt", "M", "window_size", "bo", "num_reqs"])
def _compute_swa_slot_in_flat_from_cu_kernel(
    out,
    cu,
    pfx,
    csw,
    nt,
    M,
    window_size,
    bo,
    num_reqs,
    BB: tl.constexpr,
    BM: tl.constexpr,
    HC: tl.constexpr,
):
    o, bq = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM), tl.arange(0, BB)
    m, bm = o < nt, bq < num_reqs
    st = tl.load(cu + bq, mask=bm, other=0).to(tl.int64)
    en = tl.load(cu + bq + 1, mask=bm, other=0).to(tl.int64)
    gp = o + tl.load(cu).to(tl.int64)
    rq = tl.sum(((gp[:, None] >= en[None, :]) & bm[None, :]).to(tl.int64), axis=1)
    rs = tl.sum(tl.where(rq[:, None] == bq[None, :], st[None, :], 0), axis=1)
    px = tl.load(pfx + rq, mask=m, other=0).to(tl.int64)
    b0 = rq * M.to(tl.int64) + bo.to(tl.int64)
    b = tl.load(csw + rq, mask=m, other=0).to(tl.int64) if HC else b0
    tl.store(out + o, b + tl.minimum(px, window_size - 1) + (gp - rs), mask=m)


def _norm_1d(t, dev, ml, i32=False):
    if t is None:
        return None
    r = t.reshape(-1)
    assert r.device == dev and int(r.numel()) >= ml
    assert not i32 or r.dtype == torch.int32
    return r if r.is_contiguous() else r.contiguous()


def _flat_cpu(out, rq, loff, pfx, cu_s, M, W, b0):
    d = out.device
    s_l = cu_s.to(device=d, dtype=torch.long) if cu_s is not None else None
    sb = s_l.gather(0, rq) if s_l is not None else rq * int(M) + int(b0)
    cl = torch.clamp_max(pfx.to(device=d, dtype=torch.long), int(W) - 1).gather(0, rq)
    return out.copy_(sb + cl + loff)


def compute_swa_slot_in_flat(
    position_ids: torch.Tensor,
    req_id_per_token: torch.Tensor,
    prefix_lengths: torch.Tensor,
    *,
    M: int = 0,
    window_size: int,
    base_offset: int = 0,
    cu_swa_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    pos = position_ids.reshape(-1)
    req, pfx = req_id_per_token.reshape(-1), prefix_lengths.reshape(-1)
    assert pos.numel() == req.numel()
    nt, dev = int(pos.numel()), pos.device
    cu_s = _norm_1d(cu_swa_offsets, dev, int(pfx.numel()))
    out = torch.empty(nt, dtype=torch.long, device=dev)
    if nt == 0:
        return out
    if not pfx.is_cuda:
        rl = req.to(device=dev, dtype=torch.long)
        px_l = pfx.to(device=dev, dtype=torch.long).gather(0, rl)
        lo = pos.to(device=dev, dtype=torch.long) - px_l
        return _flat_cpu(out, rl, lo, pfx, cu_s, M, window_size, base_offset)
    pc, rc, xc = pos.contiguous(), req.contiguous(), pfx.contiguous()
    a = (out, pc, rc, xc, cu_s, nt, int(M), int(base_offset))
    g, kw = (triton.cdiv(nt, 256),), {"W": int(window_size), "BM": 256}
    fast_launch(_compute_swa_slot_in_flat_kernel, g, *a, **kw, HC=cu_s is not None)
    return out


def compute_swa_slot_in_flat_from_cu(
    cu_seqlens: torch.Tensor,
    prefix_lengths: torch.Tensor,
    *,
    num_tokens: int,
    M: int = 0,
    window_size: int,
    base_offset: int = 0,
    cu_swa_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    cu, pfx = cu_seqlens.reshape(-1), prefix_lengths.reshape(-1)
    assert cu.numel() == pfx.numel() + 1
    nt, dev, nr = int(num_tokens), cu.device, int(pfx.numel())
    if cu.is_cuda and nt > 0 and nr > 1024:
        m = f"num_reqs={nr} exceeds compute_swa_slot_in_flat_from_cu limit"
        raise ValueError(m)
    cu_s = _norm_1d(cu_swa_offsets, dev, nr)
    out = torch.empty(nt, dtype=torch.long, device=dev)
    if nt == 0:
        return out
    if not pfx.is_cuda:
        g = torch.arange(nt, device=dev, dtype=torch.long)
        cu_l = cu.to(device=dev, dtype=torch.long)
        rl = torch.bucketize(g, cu_l[1:], right=True).clamp(max=nr - 1)
        lo = g - cu_l.gather(0, rl)
        return _flat_cpu(out, rl, lo, pfx, cu_s, M, window_size, base_offset)
    cc, xc, g = cu.contiguous(), pfx.contiguous(), (triton.cdiv(nt, 256),)
    a = (out, cc, xc, cu_s, nt, int(M), int(window_size), int(base_offset), nr)
    kw = {"BB": max(1, triton.next_power_of_2(nr)), "BM": 256, "HC": cu_s is not None}
    fast_launch(_compute_swa_slot_in_flat_from_cu_kernel, g, *a, **kw)
    return out


@triton.jit
def _v4_tile(r64, s, c0, lim, AL: tl.constexpr):
    if AL:
        c = tl.max_contiguous(tl.multiple_of(c0 + tl.arange(0, _K_CBC), [4]), [_K_CBC])
        oo = tl.max_contiguous(
            tl.multiple_of(r64 * s + c[None, :], [1, 4]), [1, _K_CBC]
        )
        return c, (c // 4) < (lim // 4), oo
    c = c0 + tl.arange(0, _K_CBC)
    return c, c < lim, r64 * s + c[None, :]


@triton.jit(do_not_specialize=["ci_s", "tk_s", "nt", "nrs", "M", "N", "TK", "CTK"])
def _combine_topk_swa_indices_kernel(
    ci,
    ci_s,
    cl,
    tk,
    tk_s,
    a1,
    a2,
    a3,
    cc,
    cs,
    nt,
    nrs,
    M,
    N,
    TK,
    CR: tl.constexpr,
    W: tl.constexpr,
    CTK,
    CP: tl.constexpr,
    SR: tl.constexpr,
    DN: tl.constexpr,
    HT: tl.constexpr,
    AI: tl.constexpr,
    AO: tl.constexpr,
    HCC: tl.constexpr,
    HCS: tl.constexpr,
):
    rows = tl.program_id(0) * _K_CBT + tl.arange(0, _K_CBT)
    rm = rows < nt
    if CP:
        pos, in_r = tl.load(a1 + rows, mask=rm, other=0).to(tl.int32), rm
        sr_l = tl.load(a2 + rows, mask=rm, other=0).to(tl.int32)
        sr = tl.zeros((_K_CBT,), tl.int32) if SR else sr_l
        px_l = tl.load(a3 + sr, mask=rm, other=0).to(tl.int32)
        pfx = tl.full((_K_CBT,), nrs, tl.int32) if SR else px_l
        gap = pfx - tl.minimum(pfx, W - 1)
    else:
        base = tl.load(a1).to(tl.int32)
        lo, hi = tl.zeros((_K_CBT,), tl.int32), tl.full((_K_CBT,), nrs, tl.int32)
        while tl.max((lo < hi).to(tl.int32), axis=0) != 0:
            act, mid = lo < hi, (lo + hi) >> 1
            left = (tl.load(a1 + tl.minimum(mid + 1, nrs)).to(tl.int32) - base) > rows
            hi, lo = tl.where(act & left, mid, hi), tl.where(act & ~left, mid + 1, lo)
        in_r, sr = rm & (lo < nrs), tl.where(rm & (lo < nrs), lo, 0)
        qs = tl.load(a1 + sr).to(tl.int32) - base
        qe = tl.load(a1 + sr + 1).to(tl.int32) - base
        sl, gl = tl.load(a2 + sr).to(tl.int32), tl.load(a3 + sr).to(tl.int32)
        pos, gap = (sl - (qe - qs)) + (rows - qs), sl - gl
    if SR:
        cb = tl.full((_K_CBT,), tl.load(cc).to(tl.int32) if HCC else 0, tl.int32)
        sb = tl.full((_K_CBT,), tl.load(cs).to(tl.int32) if HCS else N, tl.int32)
    else:
        cb = tl.load(cc + sr).to(tl.int32) if HCC else sr * M
        sb = tl.load(cs + sr).to(tl.int32) if HCS else sr * M + N
    tlen = tl.where(in_r, tl.minimum((pos + 1) // CR, TK), 0)
    slen = tl.where(in_r, tl.minimum(pos + 1, W), 0)
    swb, clen = sb + pos - gap - slen + 1 - tlen, tlen + slen
    tl.store(cl + rows, clen.to(tl.int32), mask=in_r)
    mtk, mc = tl.max(tlen, axis=0), tl.max(clen, axis=0)
    r64 = rows[:, None].to(tl.int64)
    c_s = ci_s.to(tl.int64) * (4 if AO else 1)
    i_s = tk_s.to(tl.int64) * (4 if AI else 1)
    neg1 = tl.full((_K_CBT, _K_CBC), -1, dtype=tl.int32)
    for c0 in range(0, CTK, _K_CBC):
        cols, cm, oo = _v4_tile(r64, c_s, c0, CTK, AO)
        sm = rm[:, None] & cm[None, :]
        if c0 >= mc:
            tl.store(ci + oo, neg1, mask=sm)
        else:
            col = cols[None, :]
            it, sw = col < tlen[:, None], (col >= tlen[:, None]) & (col < clen[:, None])
            val = tl.where(sw, swb[:, None] + col, -1).to(tl.int32)
            if DN:
                val = tl.where(it, cb[:, None] + col.to(tl.int32), val).to(tl.int32)
            elif HT and c0 < mtk:
                _, icm, io = _v4_tile(r64, i_s, c0, TK, AI)
                kv = tl.load(tk + io, mask=in_r[:, None] & icm[None, :], other=0)
                val = tl.where(it, cb[:, None] + kv.to(tl.int32), val).to(tl.int32)
            tl.store(ci + oo, val, mask=sm)


_combine_topk_swa_indices_cp_kernel = _combine_topk_swa_indices_kernel


def _cmb(tk, aux, dims, flags, cu, outs):
    a1, a2, a3 = aux
    nt, nrs, w, cr, topk, M, N = dims
    cp, sr, dn, fml, ef = flags
    cu_c, cu_s = cu
    oi, ol = outs
    al = _SPARSE_PREFILL_TOPK_ALIGNMENT
    ctk = triton.cdiv(topk + w, al) * al
    sh, dev = (nt, 1, ctk) if fml else (nt, ctk), tk.device
    mk = lambda s: torch.empty(s, dtype=torch.int32, device=dev)
    ci = oi.view(sh) if oi is not None else mk(sh)
    cl = ol.view(nt) if ol is not None else mk(nt)
    if nt == 0 or (not cp and nrs == 0):
        if ef and nt > 0:
            ci.fill_(-1)
        return ci, cl
    mo = int(a3.numel()) if (cp and not sr) else (1 if cp else nrs)
    cu_c, cu_s = _norm_1d(cu_c, dev, mo, True), _norm_1d(cu_s, dev, mo, True)
    os0, is0 = int(ci.stride(0)), int(tk.stride(0))
    ao = ctk % 4 == 0 and os0 % 4 == 0 and (ci.data_ptr() % 16) == 0
    ai = not dn and topk > 0 and topk % 4 == 0
    ai = ai and is0 % 4 == 0 and (tk.data_ptr() % 16) == 0
    cs0, ks0 = (os0 // 4 if ao else os0), (is0 // 4 if ai else is0)
    cc, cs = (a1 if cu_c is None else cu_c), (a1 if cu_s is None else cu_s)
    m_, n_, tk_, cr_ = int(M), int(N), int(topk), int(cr)
    w_, ct_, dn_, ht_ = int(w), int(ctk), bool(dn), int(topk) > 0
    hcc, hcs, g = cu_c is not None, cu_s is not None, (triton.cdiv(nt, _CB_T),)
    a = (ci, cs0, cl, tk, ks0, a1, a2, a3, cc, cs, nt, nrs, m_, n_)
    k1 = {"TK": tk_, "CR": cr_, "W": w_, "CTK": ct_, "CP": cp, "SR": sr}
    k2 = {"DN": dn_, "HT": ht_, "AI": ai, "AO": ao, "HCC": hcc, "HCS": hcs}
    fast_launch(_combine_topk_swa_indices_kernel, g, *a, **k1, **k2, num_warps=4)
    return ci, cl


def combine_topk_swa_indices(
    topk_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor,
    window_size: int,
    compress_ratio: int,
    topk: int,
    M: int = 0,
    N: int = 0,
    *,
    flash_mla_indices: bool = False,
    cu_cmp_offsets: torch.Tensor | None = None,
    cu_swa_offsets: torch.Tensor | None = None,
    dense_arange_topk: bool = False,
    out_indices: torch.Tensor | None = None,
    out_lens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    tk, qs, sl, gl = topk_indices, query_start_loc, seq_lens, gather_lens
    assert tk.dtype == qs.dtype == sl.dtype == gl.dtype == torch.int32 and tk.dim() == 2
    nt, nr = int(tk.shape[0]), int(sl.shape[0])
    assert nt == 0 or dense_arange_topk or int(tk.shape[1]) >= int(topk)
    assert int(qs.shape[0]) == nr + 1 and int(gl.shape[0]) == nr
    assert window_size >= 1 and compress_ratio >= 1
    dims = (nt, nr, window_size, compress_ratio, topk, M, N)
    fl = (False, False, dense_arange_topk, flash_mla_indices, True)
    cu = (cu_cmp_offsets, cu_swa_offsets)
    outs = (out_indices, out_lens)
    return _cmb(tk, (qs, sl, gl), dims, fl, cu, outs)


def combine_topk_swa_indices_cp(
    topk_indices: torch.Tensor,
    global_positions: torch.Tensor,
    sp_int: int,
    window_size: int,
    compress_ratio: int,
    topk: int,
    M: int = 0,
    N: int = 0,
    req_id_per_token: torch.Tensor | None = None,
    prefix_lengths: torch.Tensor | None = None,
    *,
    flash_mla_indices: bool = False,
    dense_arange_topk: bool = False,
    cu_cmp_offsets: torch.Tensor | None = None,
    cu_swa_offsets: torch.Tensor | None = None,
    out_indices: torch.Tensor | None = None,
    out_lens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    tk, gp_in = topk_indices, global_positions
    assert tk.dtype == torch.int32 and tk.dim() == 2
    assert window_size >= 1 and compress_ratio >= 1
    nt, is_v = int(gp_in.numel()), req_id_per_token is not None
    if nt > 0:
        assert tk.shape[0] == nt and int(tk.shape[1]) >= int(topk)
        assert is_v == (prefix_lengths is not None)
    gp = gp_in.reshape(-1).contiguous() if nt > 0 else gp_in
    rp = gp if not (nt > 0 and is_v) else req_id_per_token.reshape(-1).contiguous()
    px = gp if not (nt > 0 and is_v) else prefix_lengths.reshape(-1).contiguous()
    assert nt == 0 or not is_v or rp.numel() == nt
    dims = (nt, int(sp_int), window_size, compress_ratio, topk, M, N)
    fl = (True, (nt > 0 and not is_v), dense_arange_topk, flash_mla_indices, False)
    cu, outs = (cu_cmp_offsets, cu_swa_offsets), (out_indices, out_lens)
    return _cmb(tk, (gp, rp, px), dims, fl, cu, outs)
