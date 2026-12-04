"""Prefill workspace sparse attention, CP overlap, and raw-Q-merge pipelines."""

from __future__ import annotations

from contextlib import nullcontext, suppress
from typing import Any, Optional, Tuple

import torch

from rtp_llm.models_py.distributed.collective_torch import Group
from rtp_llm.models_py.modules.dsv4 import cp as _cp_mod
from rtp_llm.models_py.modules.dsv4 import kv_cache_utils as _kv
from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_cp_assembler as _idx_asm
from rtp_llm.models_py.modules.dsv4.fp8._pool_reader import (
    CPShardedPoolReader,
    CPShardedPoolReadHandle,
)
from rtp_llm.models_py.modules.dsv4.fp8._prefill_raw_q_merge import (  # noqa: F401
    _cleanup_ws_prefetch,
    _run_raw_q_merge,
    _swa_dq,
    _try_start_hca_g2,
    _WsPrefetch,
    cp_full_req_ids_and_positions,
    cp_local_full_row_indices,
    finish_ws_prefetches,
    gather_swa_prefix_sync,
    is_coalesced_nccl_ready,
    overlay_new_k_and_dispose,
    start_ws_cmp_and_swa,
    swa_gather_cfg,
)
from rtp_llm.models_py.modules.dsv4.fp8.prefill_meta import (
    PrefillMeta,
    PrefillQKV,
    _run_combine_swa_indices,
)


def _attn_mod():
    from rtp_llm.models_py.modules.dsv4.fp8 import attention

    return attention


def alloc_scratch(ws, key, shape, dtype, dev, cond: bool = True) -> torch.Tensor:
    return (
        ws.scratch(key, shape, dtype)
        if (ws is not None and cond)
        else torch.empty(shape, dtype=dtype, device=dev)
    )


def _cleanup_pending_prefill_gather(comp: Any, pending: Optional[Any]) -> None:
    if pending is not None and comp is not None:
        with suppress(Exception):
            comp.wait_prefill_gather(pending)


def _cleanup_overlap(attn, mp, np=None, ic=None) -> None:
    _cleanup_pending_prefill_gather(attn.compressor, mp)
    if np is not None or ic is not None:
        idx_comp = (
            attn.indexer.compressor if (ic is None and attn.indexer is not None) else ic
        )
        _cleanup_pending_prefill_gather(idx_comp, np)
    if attn.indexer is not None:
        with suppress(Exception):
            attn.indexer._clear_nested_pool()


def _run_indexer_with_pending_nested(attn, x, qkv, idx_meta, np, cp_s, ipost):
    kw: dict[str, Any] = {"cp_gather_stream": cp_s, "post_gather_stream": ipost}
    if qkv.qr_quant is not None and attn._indexer_can_consume_qr_quant():
        kw["qr_quant"] = qkv.qr_quant
    return attn.indexer.forward_with_pending_nested(x, qkv.qr, idx_meta, np, **kw)


def run_cp_coalesced_g1_overlap(
    attn, qkv, c, cp_s, lbl, *, mode_tag: str, comp_entries: list
):
    """Run coalesced G1 all-gather for QKV and compressor states overlapped with Q."""
    ctx, t_g1, kv_i = c.cp_ctx, [e[2][0] for e in comp_entries], -1
    if qkv.kv_full is None:
        kv_i = len(t_g1)
        t_g1.append(qkv.kv_local)
    sp_p, sp_i = [], []
    for comp, m, _i, ps, _cs, _l in comp_entries:
        pr = comp.prepare_cp_state_read_payload(m, ctx, slot_key=ps)
        sp_p.append(pr)
        si = len(t_g1) if (pr is not None and pr[0] is not None) else -1
        sp_i.append(si)
        if si >= 0:
            t_g1.append(pr[0])
    g1 = None
    try:
        ac = not any(i >= 0 for i in sp_i)
        gkw = {"group": Group.TP, "async_op": True, "stream": cp_s, "allow_col2d": ac}
        pn, sk = f"dsv4.cp.all_gather.{lbl}.{mode_tag}_g1", "cp.coalesced.g1"
        g1 = _cp_mod.start_cp_all_gather_coalesced(
            t_g1, slot_key=sk, profile_name=pn, **gkw
        )
        if c.workspace is not None:
            qkv = attn._materialize_prefill_q(qkv, c)
        outs = _cp_mod.wait_cp_all_gather_coalesced(g1)
        g1 = None
    except Exception:
        _cp_mod.discard_cp_all_gather_coalesced(g1)
        raise
    if kv_i >= 0:
        dims = (attn.head_dim,)
        kf = _cp_mod.cp_restore_from_coalesced(
            outs[kv_i], ctx, dims, own_prefix_view=True
        )
        qkv = qkv._replace(kv_full=kf, kv_local=None)
    attn._prefill_write_swa_fp8_paged(c, qkv.kv_full)
    unpad = None if ctx.unpad_restore_is_prefix else ctx.unpad_restore
    pends = []
    for i, (comp, m, info, _ps, cs, lbl_i) in enumerate(comp_entries):
        _f, sp, bsz, seq, od = info
        si = sp_i[i]
        sv = outs[si] if si >= 0 else None
        fin = comp.finalize_cp_state_read_cache
        sov = fin(m, ctx, sp_p[i], sv, read_cache_slot_key=cs)
        ff = outs[i][: ctx.seq_len_full] if ctx.unpad_restore_is_prefix else outs[i]
        mk1 = {"fused_flat": ff, "sp": sp, "bsz": bsz, "seqlen": seq, "out_dim": od}
        mk2 = {"meta": m, "unpad_restore": unpad, "profile_label": lbl_i}
        mk2["state_read_cache_override"] = sov
        pends.append(comp.make_prefill_pending_from_gathered(**mk1, **mk2))
    return qkv, pends


def build_local_kv_swa_slices(attn, c, wm, cpool, off, dev):
    """Build local compressed KV and byte-sliced SWA slices for CP G2 gather."""
    cf = se = None
    if wm.N > 0 and cpool is not None and type(wm.cmp_reader) is CPShardedPoolReader:
        kw = {"block_table": wm.cmp_bt_int32, "block_size": wm.cmp_eb}
        cf = wm.cmp_reader.build_local_flat(
            k_cache=cpool, gather_lens=None, device=dev, **kw
        )
    can_swa = (
        c.any_cont
        and attn._swa_cp_byte_sliced()
        and wm.swa_cache_slot_mapping is not None
        and wm.swa_cache_compaction is not None
    )
    raw = attn._pool_raw_u8(_kv.SWA_KV) if can_swa else None
    if raw is not None:
        kw, bs_kw = swa_gather_cfg(attn, wm, off, c.cp_ctx)
        se = _swa_dq().extract_swa_local_slices(
            k_cache_raw=raw, **kw, **bs_kw, slot_key="swa_cp.coalesced.local_slices"
        )
    return cf, se


def prepare_csa_kv_coalesce_job(attn, x, c, wm):
    async_w = attn._should_async_workspace_reads_for_prefill(c)
    if wm is None or wm.use_cp_raw_q_merge or not async_w:
        return None, None
    cp = attn._pool_view_3d_fp8(_kv.CSA_KV)
    if cp is None and wm.N > 0:
        return None, None
    off = 0 if wm.cu_swa_offsets is not None else wm.N
    cf, se = build_local_kv_swa_slices(attn, c, wm, cp, off, x.device)
    ss = se[0] if se is not None else None
    job_cls = _idx_asm.CSAKVCoalesceJob
    job = (
        None
        if (cf is None and ss is None)
        else job_cls(cmp_local_flat=cf, swa_local_slices=ss)
    )
    return job, se


def _finish_overlapped_and_attend(
    attn, x, qkv, c, lm, is_csa, mm, cps, ipost, np, mp, cjob=None, cext=None
):
    rng = "dsv4.fp8.attn.csa_overlap.indexer"
    rc_ctx = record_function_range(rng) if is_csa else nullcontext()
    sc = (
        _idx_asm.csa_kv_coalesce_scope(cjob)
        if (is_csa and cjob is not None)
        else nullcontext()
    )
    with rc_ctx, sc:
        raw = (
            _run_indexer_with_pending_nested(
                attn, x, qkv, lm.indexer_meta, np, cps, ipost
            )
            if is_csa
            else None
        )
        if mp is not None or not is_csa:
            attn.compressor.finish_prefill(mp)
        okw = {"_skip_compressor_write": True, "_pre_gathered_kv_job": cjob}
        okw["_pre_gathered_swa_extracted"] = cext
        return attn._forward_prefill_compressed(
            x, qkv, c, raw, mm, lm.workspace_meta, **okw
        )


def _try_coalesced_overlapped(attn, x, qkv, c, is_csa, lm, mm, cps, ipost, lbl, mode):
    if not attn._cp_can_coalesce_qkv_compressor(x, c):
        return None
    ic, ix, ni = attn.indexer.compressor if is_csa else None, attn.indexer, None
    has_kv = (
        is_csa
        and ix is not None
        and ix._kv_block_table is not None
        and ix._kv_pool_view is not None
    )
    if is_csa and has_kv and ix._kv_eb > 0:
        if ic.freqs_cis is None:
            ic.freqs_cis = ix.freqs_cis
        ix._propagate_pool_to_nested()
        ni = ic.compute_prefill_fused(x, lm.indexer_meta.sp_int)
    mi = attn.compressor.compute_prefill_fused(x, c.sp_int)
    if mi is None or (is_csa and ni is None):
        return None
    rp, rc = "compressor.state_read.payload", "compressor.state_read_cache"
    tag_m = f"{lbl}.{mode}_main"
    entries = [(attn.compressor, mm, mi, f"{rp}.main", f"{rc}.main", tag_m)]
    if is_csa:
        tag_i = f"{lbl}.csa_nested_indexer"
        im_c = lm.indexer_meta.compressor_meta
        entries = [(ic, im_c, ni, f"{rp}.idx", f"{rc}.idx", tag_i), entries[0]]
    np = mp = None
    try:
        qkv, pends = run_cp_coalesced_g1_overlap(
            attn, qkv, c, cps, lbl, mode_tag=mode, comp_entries=entries
        )
        np, mp = pends if is_csa else (None, pends[0])
        attn.compressor.finish_prefill(mp)
        mp = None
        cjob, cext = (
            prepare_csa_kv_coalesce_job(attn, x, c, lm.workspace_meta)
            if is_csa
            else (None, None)
        )
        args = (attn, x, qkv, c, lm, is_csa, mm, cps, ipost, np, None, cjob, cext)
        out = _finish_overlapped_and_attend(*args)
        np = None
        return out
    except Exception:
        _cleanup_overlap(attn, mp, np, ic)
        raise


def forward_prefill_overlapped(attn, x, qkv, c, is_csa: bool) -> torch.Tensor:
    """Execute CSA/HCA prefill overlapping compressor CP gathers with SWA/Q work."""
    cps, lbl = attn._get_cp_gather_stream(x.device), f"L{int(attn.layer_id):02d}"
    mode = "csa" if is_csa else "hca"
    ip_fn = _attn_mod()._get_cp_post_gather_stream
    ipost = ip_fn(x.device) if (is_csa and x.is_cuda) else None
    lm = c.csa_meta if is_csa else c.hca_meta
    assert lm is not None
    mm = lm.compressor_meta
    args = (attn, x, qkv, c, is_csa, lm, mm, cps, ipost, lbl, mode)
    coalesced = _try_coalesced_overlapped(*args)
    if coalesced is not None:
        return coalesced

    disj = None
    if not is_csa and c.workspace is not None and c.cp_ctx is not None:
        psl, qt = c.cp_ctx.padded_seq_len, int(x.shape[0])
        cpr = int(psl) if psl is not None else int(c.cp_ctx.cp_size) * qt
        comp = attn.compressor
        ov = 1 + int(bool(comp.overlap)) if comp is not None else 1
        cw = 2 * ov * int(comp.head_dim if comp is not None else attn.head_dim)
        disj = c.workspace.try_disjoint_hca_gather(qt, cpr, cw, torch.float32)

    np = mp = None
    try:
        qt = int(x.shape[0])
        udmg = c.workspace.use_disjoint_main_gather if c.workspace is not None else None
        ctx = (
            udmg(disj, live_q_tokens=qt)
            if (udmg is not None and disj is not None)
            else nullcontext()
        )
        with ctx:
            cmn = {"cp_gather_stream": cps, "workspace": c.workspace}
            if is_csa:
                im = lm.indexer_meta
                start_nest = attn.indexer.start_prefill_nested_compressor
                np = start_nest(
                    x,
                    im.sp_int,
                    meta=im.compressor_meta,
                    profile_label=f"{lbl}.csa_nested_indexer",
                    **cmn,
                )
            start_main = attn.compressor.start_prefill
            mp = start_main(
                x, c.sp_int, meta=mm, profile_label=f"{lbl}.{mode}_main", **cmn
            )
            qkv = attn._ensure_prefill_kv_full(qkv, c)
            attn._prefill_write_swa_fp8_paged(c, qkv.kv_full)
            if not is_csa and disj is not None:
                qkv = attn._materialize_prefill_q(qkv, c)
            f_args = (attn, x, qkv, c, lm, is_csa, mm, cps, ipost, np, mp)
            out = _finish_overlapped_and_attend(*f_args)
            np = mp = None
            return out
    except Exception:
        _cleanup_overlap(attn, mp, np)
        raise


def forward_prefill_swa_only(
    attn, qkv: PrefillQKV, common: PrefillMeta
) -> torch.Tensor:
    qkv = attn._materialize_prefill_q(qkv, common)
    if not common.any_cont or attn._kv_cache is None:
        return attn._attn_fp8_swa_via_kv_full(qkv, common)
    return attn._attn_fp8_swa_via_concat(qkv, common)


def forward_prefill_csa(
    attn, x: torch.Tensor, qkv: PrefillQKV, c: PrefillMeta
) -> torch.Tensor:
    assert c.csa_meta is not None
    use_q = qkv.qr_quant is not None and attn._indexer_can_consume_qr_quant()
    kw = {"qr_quant": qkv.qr_quant} if use_q else {}
    im, cm, wm = (
        c.csa_meta.indexer_meta,
        c.csa_meta.compressor_meta,
        c.csa_meta.workspace_meta,
    )
    with record_function_range("dsv4.fp8.attn.csa.indexer"):
        raw = attn.indexer(x, qkv.qr, im, workspace=c.workspace, **kw)
    return attn._forward_prefill_compressed(x, qkv, c, raw, cm, wm)


def forward_prefill_hca(
    attn, x: torch.Tensor, qkv: PrefillQKV, common: PrefillMeta
) -> torch.Tensor:
    assert common.hca_meta is not None
    cm, wm = common.hca_meta.compressor_meta, common.hca_meta.workspace_meta
    return attn._forward_prefill_compressed(x, qkv, common, None, cm, wm)


def forward_prefill_compressed(
    attn,
    x,
    qkv,
    c,
    raw,
    cm,
    wm,
    *,
    _skip_compressor_write=False,
    _pre_gathered_kv_job=None,
    _pre_gathered_swa_extracted=None,
) -> torch.Tensor:
    if not _skip_compressor_write:
        with record_function_range("dsv4.fp8.attn.compressed.compressor"):
            attn.compressor(x, c.sp_int, meta=cm, workspace=c.workspace)
    qkv = attn._materialize_prefill_q(qkv, c)
    if wm is None:
        return attn._attn_fp8_swa_via_kv_full(qkv, c)
    kw = {}
    if _pre_gathered_kv_job is not None or _pre_gathered_swa_extracted is not None:
        kw["_pre_gathered_kv_job"] = _pre_gathered_kv_job
        kw["_pre_gathered_swa_extracted"] = _pre_gathered_swa_extracted
    return attn._attn_via_workspace(qkv, c, wm, raw, **kw)


def build_pre_gathered_workspace_pendings(
    ws, wm, c, use_rag, swa_off, job, swa_ext
) -> _WsPrefetch:
    pf = _WsPrefetch()
    has_c = (
        wm.N > 0
        and type(wm.cmp_reader) is CPShardedPoolReader
        and job.gathered_cmp is not None
        and job.cmp_local_flat is not None
    )
    if has_c:
        cu_c = wm.cu_cmp_offsets if use_rag else None
        a1 = (job.cmp_local_flat, job.gathered_cmp, None, job.ready_event)
        a2 = (job.ready_stream, job.producer_stream, ws, wm.cmp_seq_lens, 0, cu_c)
        pf.cmp_pending = CPShardedPoolReadHandle(*a1, *a2, work_waited=True)
        pf.cmp_reader = wm.cmp_reader
        pf.cmp_prepare = wm.cmp_reader.prepare_fill_async
    if job.gathered_swa is not None and swa_ext is not None:
        ls, gl, ct, tt, Bs, Ws, comp = swa_ext
        cu_o, cu_c = wm.cu_swa_offsets, wm.cu_swa_offsets_cpu
        k1 = {"gathered": job.gathered_swa, "local_slices": ls, "compaction": comp}
        k2 = {"gather_lens_i32": gl, "B": Bs, "W": Ws, "offset": swa_off}
        k3 = {"full_entries_per_block": wm.swa_eb, "cp_size": int(c.cp_ctx.cp_size)}
        k4 = {
            "producer_stream": job.producer_stream,
            "completion_event": job.ready_event,
        }
        k5 = {"cu_tiles": ct, "total_tiles": tt, "cu_dst_offsets": cu_o}
        pf.swa_pending = _swa_dq().build_pre_gathered_swa_pending(
            **k1, **k2, **k3, **k4, **k5, cu_dst_offsets_cpu=cu_c
        )
    return pf


def combine_workspace_topk(
    attn, wm, c, cmp_tk, ratio, use_rag, ws
) -> Tuple[torch.Tensor, torch.Tensor]:
    is_d = wm.dense_cmp_topk is not None and cmp_tk is wm.dense_cmp_topk
    lpf = int(c.cp_ctx.prefix_length) if c.cp_on else 0
    cache, tk_k = (wm.hca_combine_cache if is_d else None), int(cmp_tk.shape[-1])
    tag = attn.window_size if c.cp_on else ("noncp", attn.window_size)
    key = None
    if cache is not None:
        tail = (lpf,) if c.cp_on else ()
        key = (tag, ratio, tk_k, wm.M, wm.N, wm.total_ws_rows) + tail
        if key in cache:
            return cache[key]
    okw: dict[str, Any] = {}
    if cache is None and ws is not None and cmp_tk.shape[0] > 0:
        ct, T0 = ((tk_k + attn.window_size + 127) // 128) * 128, int(cmp_tk.shape[0])
        okw = {"out_indices": ws.scratch("attn_comb_idx", (T0, 1, ct), torch.int32)}
        okw["out_lens"] = ws.scratch("attn_comb_len", (T0,), torch.int32)
    a1 = (c.cp_on, c.cp_ctx, wm.qsl, wm.swa_seq_lens, wm.swa_gather_lens)
    req_id, pfx = (c.req_id_per_token, c.prefix_lengths) if c.cp_on else (None, None)
    m_arg, n_arg = (0, 0) if use_rag else (wm.M, wm.N)
    k1 = {"sp_int": lpf, "topk_indices": cmp_tk, "window_size": attn.window_size}
    k2 = {"compress_ratio": ratio, "topk": tk_k, "M": m_arg, "N": n_arg}
    k3 = {"flash_mla_indices": True, "cu_cmp_offsets": wm.cu_cmp_offsets}
    k4 = {"cu_swa_offsets": wm.cu_swa_offsets, "dense_arange_topk": is_d}
    res = _run_combine_swa_indices(*a1, req_id, pfx, **k1, **k2, **k3, **k4, **okw)
    if cache is not None:
        cache[key] = res
    return res


def _resolve_cmp_topk(wm, cmp_topk_runtime):
    if wm.dense_cmp_topk is not None:
        return wm.dense_cmp_topk
    ok = (
        cmp_topk_runtime is not None
        and cmp_topk_runtime.dim() == 2
        and cmp_topk_runtime.dtype == torch.int32
        and cmp_topk_runtime.is_contiguous()
    )
    assert ok, "cmp_topk_runtime must be 2D int32 contiguous"
    return cmp_topk_runtime


def _can_start_hca_g2(async_r, wm, c, swa_bs, swa_raw, q) -> bool:
    return (
        async_r
        and wm.N > 0
        and c.any_cont
        and swa_bs
        and swa_raw is not None
        and type(wm.cmp_reader) is CPShardedPoolReader
        and wm.swa_cache_slot_mapping is not None
        and wm.swa_cache_compaction is not None
        and is_coalesced_nccl_ready(q)
    )


def _start_ws_prefetch(
    attn, ws_buf, wm, c, cmp_3d, swa_off, use_rag, async_r, swa_bs, swa_raw, q, pj, pext
) -> _WsPrefetch:
    if pj is not None and pj.ready_event is not None:
        se_in = pext if (c.any_cont and swa_bs) else None
        return build_pre_gathered_workspace_pendings(
            ws_buf, wm, c, use_rag, swa_off, pj, se_in
        )
    if _can_start_hca_g2(async_r, wm, c, swa_bs, swa_raw, q):
        return _try_start_hca_g2(
            attn,
            ws_buf,
            wm,
            c,
            cmp_3d,
            swa_off,
            use_rag,
            q.device,
            build_local_kv_swa_slices,
            build_pre_gathered_workspace_pendings,
        )
    return _WsPrefetch()


def run_workspace_sparse_attn(
    attn,
    qkv,
    c,
    wm,
    cmp_topk_runtime,
    *,
    raw_q_merge: bool = False,
    cmp_pool_3d=None,
    swa_pool_3d=None,
    _pre_gathered_kv_job=None,
    _pre_gathered_swa_extracted=None,
) -> torch.Tensor:
    """Shared driver for workspace sparse attention and CP raw-Q-merge."""
    if raw_q_merge:
        rkw = {"qkv": qkv, "common": c, "wm": wm, "cmp_topk_runtime": cmp_topk_runtime}
        rkw.update({"cmp_pool_3d": cmp_pool_3d, "swa_pool_3d": swa_pool_3d})
        return _run_raw_q_merge(attn, **rkw)
    ratio, D, swa_bs = attn.compress_ratio, attn.head_dim, attn._swa_cp_byte_sliced()
    ws, dev = c.workspace, qkv.q.device
    swa_raw, swa_3d = (
        (attn._pool_raw_u8(_kv.SWA_KV), None)
        if swa_bs
        else (None, attn._pool_view_3d_fp8(_kv.SWA_KV))
    )
    cmp_3d = attn._pool_view_3d_fp8(_kv.CSA_KV if ratio == 4 else _kv.HCA_KV)
    assert cmp_3d is not None and (swa_raw if swa_bs else swa_3d) is not None
    B = int(wm.swa_seq_lens.shape[0])
    assert (
        B == c.batch_size
    ), f"workspace meta B ({B}) != common.batch_size ({c.batch_size})"
    if wm.use_cp_raw_q_merge:
        mkw = {"qkv": qkv, "common": c, "workspace_meta": wm}
        mkw.update({"cmp_topk_runtime": cmp_topk_runtime, "cmp_pool_3d": cmp_3d})
        o = attn._attn_via_workspace_cp_raw_q_merge(**mkw, swa_pool_3d=swa_3d)
        out = attn._prefill_output_proj(o, c.freqs_cis, **attn._opt_ws(ws))
        attn._prefill_output_all_reduce(out)
        return out

    use_rag = wm.cu_swa_offsets is not None
    async_r = attn._should_async_workspace_reads_for_prefill(c)
    wshape = (max(wm.total_ws_rows, 1), D) if use_rag else (B, wm.M, D)
    ws_buf = alloc_scratch(ws, "attn_ws", wshape, torch.bfloat16, dev, not async_r)
    pf, swa_off = _WsPrefetch(), 0 if use_rag else wm.N
    try:
        pfa1 = (attn, ws_buf, wm, c, cmp_3d, swa_off, use_rag, async_r)
        pfa2 = (swa_bs, swa_raw, qkv.q, _pre_gathered_kv_job)
        pf = _start_ws_prefetch(*pfa1, *pfa2, _pre_gathered_swa_extracted)
        scfg = (swa_bs, swa_raw, swa_3d, swa_off, use_rag, async_r)
        start_ws_cmp_and_swa(attn, pf, ws_buf, wm, c, cmp_3d, scfg, dev)
        ws_flat = ws_buf if use_rag else ws_buf.view(B * wm.M, D)
        span = "dsv4.fp8.attn.workspace.overlay_new_k"
        overlay_new_k_and_dispose(
            ws, ws_flat, wm.new_k_slot_in_flat, qkv.kv_full, D, span
        )
        cmp_tk = _resolve_cmp_topk(wm, cmp_topk_runtime)
        qr = int(qkv.q.shape[0])
        ro = ws is not None and ws.reuse_layer_out_scratch and qr > 0
        proj_out = alloc_scratch(
            ws, "attn_out", (qr, attn.dim), torch.bfloat16, dev, ro
        )
        comb_idx, comb_lens = combine_workspace_topk(
            attn, wm, c, cmp_tk, ratio, use_rag, ws
        )
        finish_ws_prefetches(pf, ws_buf, wm, dev)
    finally:
        _cleanup_ws_prefetch(pf)

    if qr == 0:
        attn._prefill_output_all_reduce(proj_out)
        return proj_out
    f1 = {"q": qkv.q, "kv": ws_flat.unsqueeze(1), "indices": comb_idx}
    f2 = {"topk_length": comb_lens, "freqs_cis": c.freqs_cis, "prefill_workspace": ws}
    pn = "dsv4.fp8.attn.workspace.flash_mla"
    return attn._flash_mla_sparse_fwd_chunked_projected(
        **f1, **f2, out=proj_out, profile_name=pn
    )
