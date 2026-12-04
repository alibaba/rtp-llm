"""Prefill metadata, score-chunk planner, and TopK helpers for IndexerFP8."""

from __future__ import annotations

import functools
import inspect
import itertools
from typing import Any, NamedTuple, Optional

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.dsv4 import cp as _cp
from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.chunk_env import dsv4_chunk_tokens_from_env
from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_cp_assembler as _asm
from rtp_llm.models_py.modules.dsv4.fp8 import compressor as _comp
from rtp_llm.models_py.modules.dsv4.fp8._kv_cache_utils import (  # noqa: F401
    is_cuda_stream_capturing,
)
from rtp_llm.ops.compute_ops import rtp_llm_ops

_TOPK_V3_WORKSPACE_SIZE = 1024 * 1024
_FAST_PREFILL_TOPK_MAX_INPUT_TOKENS = 12 * 1024
_MAX_SCORE_LOGITS_ELEMS = 384 * 1024 * 1024
_SMALL_MERGED_SCORE_ELEMS = 4 * 1024 * 1024
_TOPK_SKEW_MIN_ROWS = 256
_T = torch.Tensor
_OptT = Optional[_T]


try:
    _ = rtp_llm_ops.topk_v3
    _TOPK_V3_OK = True
except AttributeError:
    _TOPK_V3_OK = False

try:
    _ = rtp_llm_ops.fast_topk_v2_variable
    _FAST_PREFILL_TOPK_OK = True
except AttributeError:
    _FAST_PREFILL_TOPK_OK = False

_TOPK_HAS_ROW_INDICES = False
try:
    _rfn = rtp_llm_ops.dsv4_top_k_per_row_prefill
except AttributeError:
    _rfn = None
if _rfn is not None:
    try:
        _p_ok = "row_indices" in inspect.signature(_rfn).parameters
        _TOPK_HAS_ROW_INDICES = "row_indices" in (_rfn.__doc__ or "") or _p_ok
    except (TypeError, ValueError):
        _TOPK_HAS_ROW_INDICES = False


def _fp8_prefill_score_chunk_rows() -> int:
    return dsv4_chunk_tokens_from_env("DSV4_FP8_INDEXER_SCORE_CHUNK_ROWS", min_value=0)


@functools.lru_cache(maxsize=None)
def _get_topk_workspace(device: torch.device) -> _T:
    return torch.empty(_TOPK_V3_WORKSPACE_SIZE, dtype=torch.uint8, device=device)


def _as_bf16_contig(t: _T) -> _T:
    t = t if t.dtype == torch.bfloat16 else t.to(torch.bfloat16)
    return t if t.is_contiguous() else t.contiguous()


def _flat_1d(t: _T) -> _T:
    return t if (t.dim() == 1 and t.is_contiguous()) else t.reshape(-1).contiguous()


def _alloc(ws, nm: str, sh, dt, dev):
    if ws is not None:
        return ws.scratch(nm, sh, dt)
    return torch.empty(sh, dtype=dt, device=dev)


def _ws_buf(ws, nm: str, t: _T, dt):
    if ws is not None and t.numel() > 0:
        return ws.scratch(nm, tuple(t.shape), dt)
    return None


def _cpu_vals(t: _T):
    if t.device.type == "cpu" and t.numel() > 0:
        return tuple(map(int, t.tolist()))
    return None


def _acc(xs) -> list[int]:
    return [0, *itertools.accumulate(int(v) for v in xs)]


def _run_prefill_topk(
    logits, ks, ke, out, topk, ratio, max_row_len=None, row_indices=None, lengths=None
):
    eff = int(max_row_len) if max_row_len is not None else int(logits.size(1))
    k, cap = int(topk), _FAST_PREFILL_TOPK_MAX_INPUT_TOKENS
    if _FAST_PREFILL_TOPK_OK and k in (512, 1024, 2048) and eff * int(ratio) <= cap:
        tl = lengths.contiguous() if lengths is not None else (ke - ks).contiguous()
        rtp_llm_ops.fast_topk_v2_variable(logits, out, tl, ks.contiguous(), k)
        return
    kw = (
        {"row_indices": row_indices}
        if (_TOPK_HAS_ROW_INDICES and row_indices is not None)
        else {}
    )
    fn, m = rtp_llm_ops.dsv4_top_k_per_row_prefill, logits.size(0)
    fn(logits, ks, ke, out, m, logits.stride(0), logits.stride(1), k, True, **kw)


def _run_topk_v3(logits: _T, lengths: _T, out: _T, k: int, max_seq: int) -> bool:
    if k not in (512, 1024, 2048) or not _TOPK_V3_OK:
        return False
    ws = _get_topk_workspace(logits.device)
    rtp_llm_ops.topk_v3(logits, lengths, out, ws, k, max_seq)
    return True


def _fallback_topk_dense(
    sc_2d: _T, lens_i32: _T, out_2d: _T, K: int, k_eff: int, t_max: int
) -> None:
    dev, li = sc_2d.device, lens_i32.view(-1, 1)
    rg_t = torch.arange(t_max, device=dev).view(1, t_max)
    m_sc = torch.where(rg_t < li, sc_2d, float("-inf"))
    out_2d[:, :k_eff].copy_(m_sc.topk(k_eff, dim=-1)[1].to(torch.int32))
    out_2d.masked_fill_(torch.arange(K, device=dev).view(1, K) >= li, -1)


class _IndexerFP8ScoreChunk(NamedTuple):
    """Row/KV window and aligned local TopK bounds for one prefill score chunk."""

    row_start: int
    row_end: int
    k_lo: int
    k_hi: int
    max_row_len: int
    min_row_len: int
    ks_chunk: _T
    ke_chunk: _T
    row_indices: _OptT = None
    topk_lengths: _OptT = None


def _build_score_chunks(
    ks,
    ke,
    *,
    M,
    T,
    ratio,
    topk,
    use_varlen,
    sp_int,
    cu_q_host,
    cu_k_host,
    T_per_req_host,
    host_input_lengths=None,
    host_prefix_lengths=None,
    cp_ctx=None,
    topk_lengths=None,
    chunk_rows: Optional[int] = None,
):
    del use_varlen, sp_int
    if M <= 0 or T <= 0:
        return ()
    c_rows = _fp8_prefill_score_chunk_rows() if chunk_rows is None else int(chunk_rows)
    cq, ck, tr = cu_q_host, cu_k_host, T_per_req_host
    m_e, sm_e = _MAX_SCORE_LOGITS_ELEMS, _SMALL_MERGED_SCORE_ELEMS
    fk_on = _FAST_PREFILL_TOPK_OK and topk in (512, 1024, 2048)
    fast_k = (_FAST_PREFILL_TOPK_MAX_INPUT_TOKENS // max(ratio, 1)) if fk_on else 0
    ranges: list[tuple[int, int]] = []

    def _emit(rs: int, re: int, span: int) -> None:
        bgt = max(1, m_e // max(span, 1))
        cap = min(c_rows, bgt) if c_rows > 0 else bgt
        ranges.extend((p, min(re, p + cap)) for p in range(rs, re, cap))

    if not (cq and ck and tr):
        _emit(0, M, T)
    else:
        gq0, gq1, gk0, gk1, graw, gfast = -1, -1, 0, 0, 0, False
        for b, tb in enumerate(tr):
            q0, q1 = cq[b], cq[b + 1]
            rb = q1 - q0
            if rb <= 0:
                continue
            k0, k1, fb = ck[b], ck[b + 1], (fast_k > 0 and tb <= fast_k)
            if gq0 >= 0:
                nr, nk0, nk1 = (gq1 - gq0) + rb, min(gk0, k0), max(gk1, k1)
                nm, nraw = nr * (nk1 - nk0), graw + rb * tb
                over = (c_rows > 0 and nr > c_rows) or nm > m_e
                waste = nm > sm_e and nm > 2 * max(nraw, 1)
                if not (over or waste or (fast_k > 0 and gfast != fb)):
                    gq1, gk0, gk1, graw = q1, nk0, nk1, nraw
                    continue
                _emit(gq0, gq1, gk1 - gk0)
            gq0, gq1, gk0, gk1, graw, gfast = q0, q1, k0, k1, rb * tb, fb
        if gq0 >= 0:
            _emit(gq0, gq1, gk1 - gk0)
    if not ranges:
        return ()

    stats: Optional[list[int]] = None
    cp_on = cp_ctx is not None and cp_ctx.cp_size > 1
    clens = cp_ctx.chunk_lengths_per_req if cp_on else None
    B, hi, hp = len(tr) if tr else 0, host_input_lengths, host_prefix_lengths
    if cq and ck and tr and hi and hp and len(hi) == B == len(hp) and len(cq) == B + 1:
        if not cp_on or (clens is not None and len(clens) == B and _acc(clens) == cq):
            csz = int(cp_ctx.cp_size) if cp_on else 1
            crk = int(cp_ctx.cp_rank) if cp_on else 0
            stats, inf = [], 1 << 60
            for rs, re in ranges:
                k0, mn, k1, mx = inf, inf, -1, -1
                for b in range(B):
                    lo, hi_r = max(rs, cq[b]), min(re, cq[b + 1])
                    if lo >= hi_r:
                        continue
                    ks_b, pb, tb = ck[b], int(hp[b]), tr[b]
                    l0, l1, k0 = lo - cq[b], hi_r - cq[b], min(k0, ks_b)
                    segs = ((l0, l1 - 1),)
                    if cp_on:
                        cb = int(clens[b])
                        pr, mr = cb // 2, max(int(hi[b]) - 1, 0)
                        bo = cb * csz - (crk + 2) * pr
                        segs = [
                            (min(bs + x0, mr), min(bs + x1 - 1, mr))
                            for s0, s1, bs in ((0, pr, crk * pr), (pr, cb, bo))
                            if (x0 := max(l0, s0)) < (x1 := min(l1, s1))
                        ]
                    for rf, rl in segs:
                        a = min((pb + rf + 1) // ratio, tb)
                        z = min((pb + rl + 1) // ratio, tb)
                        k1, mn, mx = max(k1, ks_b + z), min(mn, a), max(mx, z)
                if k1 < 0:
                    stats = None
                    break
                stats.extend((k0, k1, mx, mn))
    if stats is None:
        rows = []
        for rs, re in ranges:
            kss, kes = ks[rs:re], ke[rs:re]
            lc = (kes - kss) if topk_lengths is None else topk_lengths[rs:re]
            rows.append(torch.stack([kss.min(), kes.max(), lc.max(), lc.min()]))
        stats = torch.cat(rows).tolist()

    out, C = [], _IndexerFP8ScoreChunk
    for i, (rs, re) in enumerate(ranges):
        k0, k1, mx, mn = map(int, stats[i * 4 : i * 4 + 4])
        cl = topk_lengths[rs:re].contiguous() if topk_lengths is not None else None
        kss, kes = ks[rs:re], ke[rs:re]
        if k1 <= k0 or mx <= 0:
            out.append(C(rs, re, 0, 0, 0, 0, kss, kes, None, cl))
            continue
        k0 = (k0 // 4) * 4  # 16B scale alignment
        if k0:
            ks_r, ke_r = (kss - k0).contiguous(), (kes - k0).contiguous()
        else:
            ks_r = kss.clone() if kss.numel() > 0 and kss.data_ptr() % 16 else kss
            ke_r = kes.clone() if kes.numel() > 0 and kes.data_ptr() % 16 else kes
        ridx = None
        if mx > 2 * mn and (re - rs) >= _TOPK_SKEW_MIN_ROWS and ks.is_cuda:
            lens = cl if cl is not None else (ke_r - ks_r)
            ridx = lens.argsort(descending=True).to(torch.int32).contiguous()
        out.append(C(rs, re, k0, k1, mx, mn, ks_r, ke_r, ridx, cl))
    return tuple(out)


def _score_and_topk_chunks(
    q_fp8,
    w_fold,
    k_quant_flat,
    k_scale_flat,
    meta,
    out_shape,
    workspace,
    n_heads,
    index_topk,
    compress_ratio,
    chunk_rows,
    score_fn,
):
    M, K = meta.M, index_topk
    qs, ws_ = q_fp8.view(M, n_heads, 128), w_fold.view(M, n_heads)
    reuse = (
        workspace is not None and workspace.reuse_layer_out_scratch and M > 0 and K > 0
    )
    out_buf = _alloc(
        workspace if reuse else None, "idx_topk_out", (M, K), torch.int32, q_fp8.device
    )
    chunks = meta.score_chunks
    if chunks is None:
        st = M if (chunk_rows <= 0 or M <= chunk_rows) else chunk_rows
        t0, tl_m, clist = k_quant_flat.size(0), meta.topk_lengths, []
        for rs in range(0, M, st):
            re = min(M, rs + st)
            tl_s = None if tl_m is None else tl_m[rs:re]
            clist.append(
                _IndexerFP8ScoreChunk(
                    rs, re, 0, t0, -1, 0, meta.ks[rs:re], meta.ke[rs:re], None, tl_s
                )
            )
        chunks = tuple(clist)
    for c in chunks:
        rs, re = c.row_start, c.row_end
        if c.k_hi <= c.k_lo or c.max_row_len == 0:
            out_buf[rs:re].fill_(-1)
            continue
        kq, k_s = k_quant_flat[c.k_lo : c.k_hi], k_scale_flat[c.k_lo : c.k_hi]
        with record_function_range("dsv4.fp8.indexer.prefill.score"):
            lg = score_fn(qs[rs:re], ws_[rs:re], kq, k_s, c.ks_chunk, c.ke_chunk)
        with record_function_range("dsv4.fp8.indexer.prefill.topk"):
            ml = None if c.max_row_len < 0 else c.max_row_len
            r_args = (lg, c.ks_chunk, c.ke_chunk, out_buf[rs:re], K, compress_ratio, ml)
            _run_prefill_topk(*r_args, c.row_indices, c.topk_lengths)
    return out_buf.view(out_shape)


def _project_weights_prefill(x: _T, wp: _T, ws, ok_w: bool) -> _T:
    fw = ok_w and int(x.numel()) > 0 and wp.dim() == 2 and x.dim() >= 2
    if fw and x.dtype == wp.dtype and x.device == wp.device:
        x2 = x if x.dim() == 2 else x.view(-1, int(x.shape[-1]))
        n_w, m_x = int(wp.shape[0]), int(x2.shape[0])
        weights = ws.scratch("idx_weights", (*x.shape[:-1], n_w), wp.dtype)
        torch.mm(x2, wp.t(), out=weights.view(m_x, n_w))
        return weights
    return F.linear(x, wp)


def _gather_cp_prefill_k(
    pv, bt, meta, kq_out, ks_out, cpg, pg, ops, try_padded_fn, discard_fn
):
    plan, actual_cu = meta.indexer_cp_plan, meta.indexer_cp_local_cu
    assert (
        plan is not None and actual_cu is not None
    ), "Sharded CP indexer K gather requires prebuilt plan"
    dev, n_loc, qd, sd = (
        kq_out.device,
        plan.total_local_T,
        kq_out.shape[-1],
        ks_out.shape[-1],
    )
    lq = torch.empty((n_loc, qd), dtype=kq_out.dtype, device=dev)
    ls = torch.empty((n_loc, sd), dtype=ks_out.dtype, device=dev)
    n_act, ll, al = (
        plan.total_actual_local_T,
        plan.per_req_local_kv_lens,
        plan.per_req_actual_local_kv_lens,
    )
    if not try_padded_fn(pv, bt, ll, al, lq, ls, total_actual_tokens=n_act):
        lq.zero_()
        ls.zero_()
        if n_act > 0:
            aq = torch.empty((n_act, qd), dtype=kq_out.dtype, device=dev)
            a_s = torch.empty((n_act, sd), dtype=ks_out.dtype, device=dev)
            ops.cp_gather_indexer_k_quant_cache(pv, aq, a_s, bt, actual_cu)
            ck = {
                "plan": plan,
                "actual_k_quant": aq,
                "actual_k_scale": a_s,
                "padded_k_quant": lq,
                "padded_k_scale": ls,
            }
            _asm.copy_actual_indexer_k_to_padded(**ck)
    ak = {
        "plan": plan,
        "local_k_quant": lq,
        "local_k_scale": ls,
        "out_k_quant": kq_out,
        "out_k_scale": ks_out,
    }
    if cpg is not None and pg is not None:
        pend = _asm.start_assemble_indexer_k_async(**ak, stream=cpg)
        if pend is not None:
            try:
                _asm.prepare_assemble_indexer_k_async(pend, stream=pg)
            except Exception:
                discard_fn(pend)
                raise
            return pend
    _asm.assemble_indexer_k(**ak)
    return None


class _IndexerFP8PrefillMeta(NamedTuple):
    """Per-step prefill metadata produced by ``IndexerFP8.prepare``."""

    bsz: int
    seqlen: int
    M: int
    sp_int: int
    end_pos: int
    is_fresh_prefill: bool
    T: int
    freqs_cis_slice: _T
    positions_d: _T
    ks: _T
    ke: _T
    block_table_i32: _T
    cu_kv_seqlens: _T
    cu_kv_per_token: _OptT = None
    compressor_meta: Optional[_comp.CompressorMeta] = None
    indexer_cp_plan: Optional[Any] = None
    indexer_cp_local_cu: _OptT = None
    score_chunks: Optional[tuple[_IndexerFP8ScoreChunk, ...]] = None
    topk_lengths: _OptT = None


def prepare_indexer_prefill_meta(
    idx: Any,
    bsz: int,
    seqlen: int,
    sp_int: int,
    device: torch.device,
    kv_block_table: Optional[_T],
    kv_eb: int,
    kw: dict[str, Any],
) -> _IndexerFP8PrefillMeta:
    """Build per-step prefill metadata, score chunks, and nested compressor metadata."""
    assert idx.freqs_cis is not None, "IndexerFP8.prepare needs freqs_cis bound"
    uv, batch_size = kw["use_varlen"], kw["batch_size"]
    cu_seqlens, input_lengths, prefix_lengths = (
        kw["cu_seqlens"],
        kw["input_lengths"],
        kw["prefix_lengths"],
    )
    position_ids, req_id_per_token = kw["position_ids"], kw["req_id_per_token"]
    ratio, cp_ctx, i32, i64 = idx.compress_ratio, idx._cp_ctx, torch.int32, torch.int64
    cp_on = cp_ctx is not None and cp_ctx.cp_size > 1
    capt = device.type == "cuda" and is_cuda_stream_capturing()
    if capt and cp_on and bool(cp_ctx.kv_cache_sharded):
        raise RuntimeError("CUDA Graph unsupported for CP-sharded indexer")

    cu_q_h = cu_k_h = T_req_h = None
    if uv:
        in_g = cp_ctx.input_lengths_global if cp_on else None
        eff_in = in_g if in_g is not None else input_lengths
        req_t = (cu_seqlens, eff_in, prefix_lengths, position_ids, req_id_per_token)
        assert None not in req_t
        cq, ei, pf = map(_flat_1d, (cu_seqlens, eff_in, prefix_lengths))
        pos_1d, req_1d = _flat_1d(position_ids), _flat_1d(req_id_per_token)
        assert (
            pos_1d.numel() == req_1d.numel()
            and cq.numel() == batch_size + 1
            and ei.numel() == batch_size == pf.numel()
        )
        h_in = cp_ctx.input_lengths_global_host if cp_on else kw["host_input_lengths"]
        if not cp_on and h_in is None:
            h_in = _cpu_vals(ei)
            if h_in is None and cq.device.type == "cpu" and cq.numel() >= 2:
                c = cq.tolist()
                h_in = tuple(int(c[i + 1]) - int(c[i]) for i in range(len(c) - 1))
        h_pf = cp_ctx.prefix_lengths_host if cp_on else kw["host_prefix_lengths"]
        h_pf = _cpu_vals(pf) if h_pf is None else h_pf
        seq_tot = pf.to(device, i64) + ei.to(device, i64)
        T_req = (seq_tot // ratio).to(i32)
        cu_kv = torch.zeros(batch_size + 1, dtype=i32, device=device)
        cu_kv[1:] = torch.cumsum(T_req.to(i64), 0).to(i32)
        M = int(pos_1d.numel())
        if capt:
            T, end_pos = idx._kv_cache_t * batch_size, 0
        else:
            if (
                h_in is not None
                and h_pf is not None
                and len(h_in) == batch_size == len(h_pf)
            ):
                htot = [int(p) + int(ln) for p, ln in zip(h_pf, h_in)]
                T_req_h, end_pos, cq_src = [t // ratio for t in htot], htot[0], None
            else:
                pk = torch.cat(
                    [seq_tot[:1], T_req.to(i64), cq.to(device, i64)]
                ).tolist()
                end_pos, T_req_h, cq_src = (
                    int(pk[0]),
                    pk[1 : 1 + batch_size],
                    pk[1 + batch_size :],
                )
            T, cu_k_h = sum(T_req_h), _acc(T_req_h)
            ch = cp_ctx.chunk_lengths_per_req if cp_on else None
            if batch_size == 1:
                cu_q_h = [0, M]
            elif (
                cp_on
                and ch is not None
                and len(ch) == batch_size
                and sum(map(int, ch)) == M
            ):
                cu_q_h = _acc(ch)
            else:
                cu_q_h = (
                    cq_src
                    if cq_src is not None
                    else (cq.tolist() if cp_on else _acc(h_in))
                )
        pos_d, rl = pos_1d.to(device, i32).contiguous(), req_1d.to(i64)
        cu_tok = cu_kv.to(i64).index_select(0, rl)
        ks, cap_t = cu_tok.to(i32).contiguous(), T_req.to(i64).index_select(0, rl)
        ke = (
            (cu_tok + ((pos_d.to(i64) + 1) // ratio).clamp_max(cap_t))
            .to(i32)
            .contiguous()
        )
        cu_kv_tok, freqs_slice, bt_rows = (
            ks,
            idx.freqs_cis.index_select(0, pos_d.long()),
            batch_size,
        )
    else:
        h_in, h_pf, bt_rows, cu_kv_tok = (int(seqlen),), (int(sp_int),), bsz, None
        end_pos, M = sp_int + seqlen, bsz * seqlen
        T, freqs_slice = end_pos // ratio, idx.freqs_cis[sp_int:end_pos]
        pos_d = torch.arange(sp_int, end_pos, device=device, dtype=i32)
        ke = ((pos_d + 1) // ratio).clamp_max(T).to(i32)
        ks = torch.zeros(M, dtype=i32, device=device)
        cu_kv = torch.tensor([0, T], dtype=i32, device=device)

    tlens, kv_ok = (ke - ks).contiguous(), kv_block_table is not None and kv_eb > 0
    bt_i32 = (
        kv_block_table[:bt_rows].to(device, i32).contiguous()
        if kv_ok
        else torch.empty((bt_rows, 0), dtype=i32, device=device)
    )
    cp_arg, cp_plan, cp_lcu = (cp_ctx if cp_on else None), None, None
    if cp_arg is not None and cp_arg.kv_cache_sharded and kv_ok and T > 0:
        cu64, ob = cu_kv.to(i64), idx._kv_owner_tokens_per_block
        obs = (ob // ratio) if (ratio > 0 and ob > 0 and ob % ratio == 0) else kv_eb
        pk = {
            "cp_ctx": cp_arg,
            "per_req_total_kv_lens": (cu64[1:] - cu64[:-1]).contiguous(),
            "block_size": kv_eb,
        }
        pk["device"], pk["owner_block_size"], pk["total_kv_len"] = device, obs, T
        cp_plan = _asm.build_indexer_cp_chunk_plan(**pk)
        cp_lcu = _asm.build_actual_local_cu_kv_seqlens(cp_plan)

    cmp_meta, comp = None, idx._get_compressor()
    kv_s, st_s = (
        idx._kv_block_table is not None and idx._kv_eb > 0,
        idx._state_block_table is not None and idx._state_eb > 0,
    )
    if kv_s and st_s and comp is not None:
        idx._propagate_pool_to_nested()
        try:
            hkw, hp = {"prefix_lengths_host": h_pf, "host_input_lengths": h_in}, kw[
                "has_prefix"
            ]
            if cp_arg is None:
                ak = {
                    "use_varlen": uv,
                    "has_prefix": hp,
                    "device": device,
                    "sp_int": sp_int,
                    "seqlen": seqlen,
                }
                (
                    ak["position_ids"],
                    ak["cu_seqlens"],
                    ak["req_id_per_token"],
                    ak["seq_start_per_req"],
                ) = (position_ids, cu_seqlens, req_id_per_token, prefix_lengths)
                cmp_meta = comp.prepare_metadata(
                    **_comp.build_prepare_metadata_args(**ak), **hkw
                )
            elif cp_arg.input_lengths_global is not None:
                cp_d = _cp.build_cp_full_prefill_positions(cp_arg, device)
                ck = {
                    "has_prefix": hp,
                    "is_batched": True,
                    "seq_start_per_req": cp_d[2],
                    "cu_seq_per_req": cp_d[3],
                    **hkw,
                }
                cmp_meta = comp.prepare_metadata(cp_d[0], cp_d[1], **ck)
        finally:
            idx._clear_nested_pool()

    chunks = None
    if not capt and M > 0 and T > 0:
        bk = {
            "M": M,
            "T": T,
            "ratio": ratio,
            "topk": int(idx.index_topk),
            "use_varlen": uv,
            "sp_int": sp_int,
        }
        bk["cu_q_host"], bk["cu_k_host"], bk["T_per_req_host"] = cu_q_h, cu_k_h, T_req_h
        bk["host_input_lengths"], bk["host_prefix_lengths"] = h_in, h_pf
        bk["cp_ctx"], bk["topk_lengths"], bk["chunk_rows"] = (
            cp_arg,
            tlens,
            kw["chunk_rows"],
        )
        chunks = _build_score_chunks(ks, ke, **bk)
    return _IndexerFP8PrefillMeta(
        bsz,
        seqlen,
        M,
        sp_int,
        end_pos,
        sp_int == 0,
        T,
        freqs_slice,
        pos_d,
        ks,
        ke,
        bt_i32,
        cu_kv,
        cu_kv_tok,
        cmp_meta,
        cp_plan,
        cp_lcu,
        chunks,
        tlens,
    )
