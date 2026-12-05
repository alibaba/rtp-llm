"""CP-sharded compressed-attention planning and index-remapping helpers."""

from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    _TRITON = True
except Exception:  # pragma: no cover
    triton = tl = None
    _TRITON = False

from rtp_llm.models_py.modules.dsv4.cp import cp_padded_local_kv_lens

if _TRITON:

    @triton.jit(do_not_specialize=("T", "K", "s0", "s1", "cp", "rk", "b"))
    def _remap_topk_to_cp_local_kernel(
        tk_p,
        pr_p,
        rq_p,
        cu_p,
        out_p,
        T,
        K,
        s0,
        s1,
        cp,
        rk,
        b,
        HR: tl.constexpr,
        HC: tl.constexpr,
    ):
        """Fused CP top-k ownership filtering and local workspace index remap."""
        rm = tl.program_id(0).to(tl.int64) * 4 + tl.arange(0, 4)
        mm, z = rm < T, tl.zeros((4,), dtype=tl.int64)
        rq = tl.load(rq_p + rm, mask=mm, other=0).to(tl.int64) if HR else z
        rl = tl.load(pr_p + rq, mask=mm, other=0).to(tl.int64)
        rb = tl.load(cu_p + rq, mask=mm, other=0).to(tl.int64) if HC else z
        ck = tl.program_id(1).to(tl.int64) * 256 + tl.arange(0, 256)
        tm = mm[:, None] & (ck < K)[None, :]
        kp = tk_p + rm[:, None] * s0.to(tl.int64) + ck[None, :] * s1.to(tl.int64)
        ix = tl.load(kp, mask=tm, other=-1).to(tl.int64)
        sx = tl.where(ix >= 0, ix, 0)
        bk = sx // b
        lp = (bk // cp) * b + (sx % b)
        ok = (ix >= 0) & ((bk % cp) == rk) & (sx < rl[:, None])
        op = out_p + rm[:, None] * K.to(tl.int64) + ck[None, :]
        tl.store(op, tl.where(ok, rb[:, None] + lp, -1).to(tl.int32), mask=tm)

    @triton.jit(do_not_specialize=("T", "win", "M", "N", "cp", "rk", "oc"))
    def _build_swa_cp_local_indices_kernel(
        gp_p,
        rq_p,
        pf_p,
        cu_p,
        ix_p,
        ln_p,
        T,
        win,
        M,
        N,
        cp,
        rk,
        oc,
        BW: tl.constexpr,
        HR: tl.constexpr,
        HC: tl.constexpr,
    ):
        """Single-pass compact CP-owned SWA workspace indices without D2H sync."""
        t = tl.program_id(0).to(tl.int64)
        if t >= T:
            return
        rq = tl.load(rq_p + t).to(tl.int64) if HR else tl.zeros((), dtype=tl.int64)
        gp, pf = tl.load(gp_p + t).to(tl.int64), tl.load(pf_p + rq).to(tl.int64)
        gst, swl = pf - tl.minimum(pf, win - 1), tl.minimum(gp + 1, win)
        kst = gp - swl + 1
        d = tl.load(cu_p + rq).to(tl.int64) if HC else rq * M.to(tl.int64)
        wb = d + (tl.zeros((), dtype=tl.int64) if HC else N.to(tl.int64))
        orow, wc = ix_p + t * win.to(tl.int64), tl.zeros((), dtype=tl.int32)
        for w0 in range(0, win, BW):
            co = w0 + tl.arange(0, BW)
            kp = kst + co
            ok = (co < swl) & (kp >= 0) & (((kp // oc) % cp) == rk)
            oi = ok.to(tl.int32)
            v = (wb + (kp - gst)).to(tl.int32)
            tl.store(orow + wc + tl.cumsum(oi, axis=0) - 1, v, mask=ok)
            wc += tl.sum(oi, axis=0)
        for w0 in range(0, win, BW):
            co = w0 + tl.arange(0, BW)
            tl.store(orow + co, -1, mask=(co >= wc) & (co < win))
        tl.store(ln_p + t, wc)


def _to_i(t: torch.Tensor, dev: torch.device, i32: bool) -> torch.Tensor:
    ok = (torch.int32, torch.int64) if i32 else (torch.int64,)
    dt = t.dtype if t.dtype in ok else torch.int64
    if t.device == dev and t.dtype == dt and t.is_contiguous():
        return t
    return t.to(device=dev, dtype=dt).contiguous()


def _prep_cp(ref, req_ids, offsets, B, T, cp_size, cp_rank, *extra):
    if cp_size <= 0 or not (0 <= cp_rank < cp_size):
        raise ValueError(f"invalid cp_rank={cp_rank} for cp_size={cp_size}")
    dev, ut = ref.device, ref.is_cuda and _TRITON
    if req_ids is None:
        if B != 1:
            raise ValueError("req_id_per_token is required when B > 1")
        hr, rq = False, (
            ref if ut else torch.zeros((T,), dtype=torch.int64, device=dev)
        )
    else:
        rt = req_ids.reshape(-1)
        if rt.numel() != T:
            raise ValueError(f"req_id_per_token length {rt.numel()} != {T}")
        hr, rq = True, _to_i(rt, dev, ut)
    cu = None
    if offsets is not None:
        fl = offsets.reshape(-1)
        if fl.numel() < B:
            raise ValueError(f"offsets length {fl.numel()} < batch size {B}")
        cu = _to_i(fl, dev, ut)
    return (dev, ut, hr, rq, cu, *(_to_i(t, dev, ut) for t in extra))


def remap_topk_to_cp_local(
    topk_indices: torch.Tensor,
    *,
    per_req_total_kv_lens: torch.Tensor,
    cp_size: int,
    cp_rank: int,
    block_size: int,
    req_id_per_token: Optional[torch.Tensor] = None,
    cu_cmp_offsets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    tk, pv = topk_indices, per_req_total_kv_lens
    if tk.dim() != 2 or pv.dim() != 1 or block_size <= 0:
        raise ValueError(f"invalid remap args: topk={tuple(tk.shape)} blk={block_size}")
    B, (T, K) = pv.numel(), tk.shape
    args = (tk, req_id_per_token, cu_cmp_offsets, B, T, cp_size, cp_rank, pv)
    dev, ut, hr, rq, cu, pr = _prep_cp(*args)
    if cu is None and (B > 1 or not ut):
        cu = torch.zeros(B + 1, dtype=torch.int64, device=dev)
        ll = cp_padded_local_kv_lens(pr, cp_size, block_size)
        cu[1:] = torch.cumsum(ll, dim=0)
    if ut:
        if T == 0 or K == 0:
            return torch.empty((T, K), dtype=torch.int32, device=dev)
        out, hc = torch.empty((T, K), dtype=torch.int32, device=dev), cu is not None
        g = (triton.cdiv(T, 4), triton.cdiv(K, 256))
        ka = (tk, pr, rq if hr else pr, cu if hc else pr, out, T, K)
        kb = (tk.stride(0), tk.stride(1), cp_size, cp_rank, block_size, hr, hc)
        _remap_topk_to_cp_local_kernel[g](*ka, *kb, num_warps=4)
        return out
    idx = tk.to(torch.int64)
    sx = torch.where(idx >= 0, idx, 0)
    bk, rl = sx // block_size, pr.index_select(0, rq).unsqueeze(1)
    ok = (idx >= 0) & ((bk % cp_size) == cp_rank) & (sx < rl)
    lp = (bk // cp_size) * block_size + (sx % block_size)
    return torch.where(ok, cu.index_select(0, rq).unsqueeze(1) + lp, -1).to(torch.int32)


def build_swa_cp_local_indices(
    global_positions: torch.Tensor,
    *,
    prefix_lengths: torch.Tensor,
    cp_size: int,
    cp_rank: int,
    window_size: int,
    M: int = 0,
    N: int = 0,
    req_id_per_token: Optional[torch.Tensor] = None,
    owner_chunk_size: int = 1,
    cu_swa_offsets: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    gpos, pfin, win = global_positions, prefix_lengths, int(window_size)
    bad = gpos.dim() != 1 or pfin.dim() != 1 or win <= 0 or owner_chunk_size <= 0
    if bad or (cu_swa_offsets is None and (M <= 0 or N < 0)):
        raise ValueError(f"invalid build_swa_cp_local_indices args: win={win}")
    T, B = gpos.numel(), pfin.numel()
    args = (gpos, req_id_per_token, cu_swa_offsets, B, T, cp_size, cp_rank, gpos, pfin)
    dev, ut, hr, rq, cu, gp, pf = _prep_cp(*args)
    if ut:
        if T == 0:
            z = torch.empty((0, win), dtype=torch.int32, device=dev)
            return z, z[:, 0]
        hc = cu is not None
        ix = torch.empty((T, win), dtype=torch.int32, device=dev)
        ln = torch.empty((T,), dtype=torch.int32, device=dev)
        bw = 512 if win > 256 else 256
        ka = (gp, rq if hr else gp, pf, cu if hc else gp, ix, ln, T, win)
        tail = (int(M), int(N), int(cp_size), int(cp_rank), int(owner_chunk_size))
        _build_swa_cp_local_indices_kernel[(T,)](*ka, *tail, bw, hr, hc, num_warps=4)
        return ix, ln
    pfr = pf.index_select(0, rq)
    gst, swl = pfr - pfr.clamp(max=win - 1), (gp + 1).clamp(max=win)
    co = torch.arange(win, device=dev, dtype=torch.int64).unsqueeze(0)
    kp = (gp - swl + 1).unsqueeze(1) + co
    ok = (((kp // owner_chunk_size) % cp_size) == cp_rank) & (co < swl.unsqueeze(1))
    rq1 = rq.unsqueeze(1)
    wb = cu.index_select(0, rq).unsqueeze(1) if cu is not None else rq1 * M + N
    val = wb + (kp - gst.unsqueeze(1))
    ix = torch.full((T, win), -1, dtype=torch.int32, device=dev)
    ri, _ = ok.nonzero(as_tuple=True)
    if ri.numel() > 0:
        ix[ri, ok.cumsum(dim=1)[ok] - 1] = val[ok].to(torch.int32)
    return ix, ok.sum(dim=1).to(torch.int32)
