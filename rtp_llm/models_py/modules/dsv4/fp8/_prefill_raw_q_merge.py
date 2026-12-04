"""CP raw-Q-merge prefill pipeline and workspace prefetch helpers."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch

from rtp_llm.models_py.distributed import collective_torch as _collective_torch_mod
from rtp_llm.models_py.distributed.collective_torch import Group
from rtp_llm.models_py.modules.dsv4 import cp as _cp_mod
from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.cp import CPContext
from rtp_llm.models_py.modules.dsv4.fp8 import _cp_attention_shard as _cp_shard
from rtp_llm.models_py.modules.dsv4.fp8 import _pool_reader as _pr
from rtp_llm.models_py.modules.dsv4.fp8 import prefill_meta as _pm
from rtp_llm.models_py.modules.dsv4.fp8._cp_attention_merge import merge_lse_output

_SWA_BASE_K = (
    "slot_mapping gather_lens offset cu_tiles total_tiles cu_dst_offsets".split()
)
_SWA_BS_K = (
    "full_entries_per_block cp_rank cp_size compaction cu_dst_offsets_cpu".split()
)


def _attn_mod():
    from rtp_llm.models_py.modules.dsv4.fp8 import attention

    return attention


def _swa_dq():
    from rtp_llm.models_py.modules.dsv4.fp8 import _swa_dequant_triton

    return _swa_dequant_triton


def _cp_pfx(ctx: Any, dev: torch.device) -> torch.Tensor:
    if ctx.prefix_lengths is not None:
        return _pm._to_dt(ctx.prefix_lengths, dev, torch.long).reshape(-1)
    return _pm._cp_vec(None, ctx.prefix_length, dev)


def _tdt(t: Any, dev: torch.device, dt: torch.dtype = torch.long) -> torch.Tensor:
    return _pm._to_dt(t, dev, dt)


def is_coalesced_nccl_ready(t: torch.Tensor) -> bool:
    return (
        _cp_mod.direct_collective_enabled()
        and _collective_torch_mod._initialized
        and torch.distributed.is_initialized()
        and t.is_cuda
        and not _pm.is_cuda_stream_capturing()
    )


@dataclass
class _WsPrefetch:
    cmp_pending: Any = None
    cmp_reader: Any = None
    cmp_prepare: Any = None
    swa_pending: Any = None
    hca_g2: Any = None


def swa_gather_cfg(attn, meta, off: int, cp_ctx):
    m = meta
    if type(m) is _pm.WorkspaceMeta:
        eb, comp = m.swa_eb, m.swa_cache_compaction
        v1 = (m.swa_cache_slot_mapping, m.swa_cache_gather_lens, off)
        v2 = (m.swa_cache_cu_tiles, m.swa_cache_total_tiles, m.cu_swa_offsets)
    else:
        eb, comp = attn._swa_entries_per_block(), m.cache_compaction
        v1 = (m.cache_slot_mapping, m.cache_gather_lens, off)
        v2 = (m.cache_cu_tiles, m.cache_total_tiles, m.cu_swa_offsets)
    base = dict(zip(_SWA_BASE_K, v1 + v2))
    if cp_ctx is None:
        return base, {}
    rk, sz = int(cp_ctx.cp_rank), int(cp_ctx.cp_size)
    return base, dict(zip(_SWA_BS_K, (eb, rk, sz, comp, m.cu_swa_offsets_cpu)))


def overlay_new_k_and_dispose(ws, ws_flat, slot, kv_full, D: int, span: str) -> None:
    from rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton import row_scatter

    disp, is_bf = _attn_mod().dispose_tensor, kv_full.dtype == torch.bfloat16
    with record_function_range(span):
        kb = (kv_full if is_bf else kv_full.to(torch.bfloat16)).reshape(-1, D)
        row_scatter(ws_flat, slot, kb)
        ts = (kb, kv_full) if kb.data_ptr() != kv_full.data_ptr() else (kv_full,)
        for t in ts:
            if ws is None or not ws.owns_tensor(t):
                disp(t)


def gather_swa_prefix_sync(attn, ws_out, bs, raw, k3d, cp_ctx, off: int, meta) -> None:
    dq, (kw, bs_kw) = _swa_dq(), swa_gather_cfg(attn, meta, off, cp_ctx)
    if bs:
        dq.dequantize_and_gather_k_cache_slots_cp_byte_sliced(
            k_cache_raw=raw, out=ws_out, **kw, **bs_kw
        )
    else:
        dq.dequantize_and_gather_k_cache_slots(k_cache=k3d, out=ws_out, **kw)


def start_ws_cmp_and_swa(
    attn, pf: _WsPrefetch, ws_buf, wm, c, cmp_3d, scfg, dev
) -> None:
    dq, (swa_bs, swa_raw, swa_3d, swa_off, use_rag, async_r) = _swa_dq(), scfg
    st = attn._get_cp_gather_stream(dev) if async_r else None
    if wm.N > 0 and pf.cmp_pending is None:
        rd = wm.cmp_reader if wm.cmp_reader is not None else _pr.LocalPoolReader()
        a1 = (ws_buf, cmp_3d, wm.cmp_seq_lens, None, wm.cmp_bt_int32)
        cuc, nc = (wm.cu_cmp_offsets if use_rag else None), (wm.N if use_rag else 0)
        fkw = _pm._pool_fill_args(*a1, wm.cmp_eb, 0, cuc, nc)
        if async_r and type(rd) is _pr.CPShardedPoolReader:
            pf.cmp_pending = rd.start_fill_async(stream=st, **fkw)
            if pf.cmp_pending is not None:
                pf.cmp_reader, pf.cmp_prepare = rd, rd.prepare_fill_async
        if pf.cmp_pending is None:
            ct, tt = wm.cmp_cu_tiles, wm.cmp_total_tiles
            if type(rd) is _pr.LocalPoolReader and ct is not None and tt is not None:
                dq.dequantize_and_gather_k_cache(cu_tiles=ct, total_tiles=tt, **fkw)
            else:
                rd.fill(**fkw)
    if c.any_cont and swa_bs and async_r and pf.swa_pending is None:
        kw, bs_kw = swa_gather_cfg(attn, wm, swa_off, c.cp_ctx)
        pn = f"dsv4.cp.all_gather.L{attn.layer_id:02d}.swa_prefix"
        fn = dq.start_dequantize_and_gather_k_cache_slots_cp_byte_sliced
        pf.swa_pending = fn(
            stream=st, profile_name=pn, k_cache_raw=swa_raw, **kw, **bs_kw
        )
    if c.any_cont and pf.swa_pending is None:
        a = (attn, ws_buf, swa_bs, swa_raw, swa_3d)
        gather_swa_prefix_sync(*a, c.cp_ctx, swa_off, wm)


def finish_ws_prefetches(
    pf: _WsPrefetch, ws_buf: torch.Tensor, wm: _pm.WorkspaceMeta, dev: torch.device
) -> None:
    dq, has_p = _swa_dq(), pf.cmp_pending is not None or pf.swa_pending is not None
    ps = _attn_mod()._get_cp_post_gather_stream(dev) if has_p else None
    if pf.hca_g2 is not None:
        _cp_mod.prepare_cp_all_gather_coalesced(pf.hca_g2, stream=ps)
        if (ev := pf.hca_g2.done_event) is not None:
            for it in (pf.cmp_pending, pf.swa_pending):
                if it is not None:
                    it.completion_event = ev
        pf.hca_g2 = None
    if pf.cmp_pending is not None:
        pf.cmp_prepare(pf.cmp_pending, stream=ps)
    if pf.swa_pending is not None:
        fn = dq.prepare_dequantize_and_gather_k_cache_slots_cp_byte_sliced
        kw = {"out": ws_buf, "stream": ps, "cu_dst_offsets": wm.cu_swa_offsets}
        fn(pf.swa_pending, cu_dst_offsets_cpu=wm.cu_swa_offsets_cpu, **kw)
    if pf.cmp_pending is not None:
        pf.cmp_reader.wait_fill_async(pf.cmp_pending)
        pf.cmp_pending = None
    if pf.swa_pending is not None:
        dq.wait_dequantize_and_gather_k_cache_slots_cp_byte_sliced(pf.swa_pending)
        pf.swa_pending = None


def _try_start_hca_g2(
    attn, ws_buf, wm, c, cmp_3d, swa_off, use_rag, dev, slice_fn, pend_fn
):
    cf, se = slice_fn(attn, c, wm, cmp_3d, swa_off, dev)
    if se is None:
        return _WsPrefetch()
    st = attn._get_cp_gather_stream(dev)
    pn = f"dsv4.cp.all_gather.L{attn.layer_id:02d}.hca_g2"
    ag = _cp_mod.start_cp_all_gather_coalesced
    gkw = {"group": Group.TP, "async_op": True, "stream": st, "allow_col2d": False}
    hg2 = ag([cf, se[0]], slot_key="cp.coalesced.hca_g2", profile_name=pn, **gkw)
    oh = _cp_mod.allocate_coalesced_unpack_buffers(hg2)
    j1 = {"cmp_local_flat": cf, "gathered_cmp": oh[0], "gathered_swa": oh[1]}
    ev, rs, pst = hg2.completion_event, hg2.stream, hg2.producer_stream
    j2 = SimpleNamespace(**j1, ready_event=ev, ready_stream=rs, producer_stream=pst)
    pf = pend_fn(ws_buf, wm, c, use_rag, swa_off, j2, se)
    pf.hca_g2 = hg2
    return pf


def _cleanup_ws_prefetch(pf: _WsPrefetch) -> None:
    if pf.hca_g2 is not None:
        _cp_mod.discard_cp_all_gather_coalesced(pf.hca_g2)
    if pf.cmp_pending is not None:
        with suppress(Exception):
            pf.cmp_reader.wait_fill_async(pf.cmp_pending)
    if pf.swa_pending is not None:
        with suppress(Exception):
            _swa_dq().wait_dequantize_and_gather_k_cache_slots_cp_byte_sliced(
                pf.swa_pending
            )


def cp_full_req_ids_and_positions(
    common: _pm.PrefillMeta,
) -> tuple[torch.Tensor, torch.Tensor]:
    ctx, dev = common.cp_ctx, common.device
    if type(ctx) is CPContext and None not in (
        ctx.global_req_ids,
        ctx.global_positions,
    ):
        return _tdt(ctx.global_req_ids, dev), _tdt(ctx.global_positions, dev)
    lens = _pm._cp_vec(ctx.input_lengths_global, ctx.seq_len_full, dev)
    pf, tot = _cp_pfx(ctx, dev), int(lens.sum().item())
    if tot == 0:
        z = torch.empty((0,), device=dev, dtype=torch.long)
        return z, z
    ar, nl = torch.arange, int(lens.numel())
    rf = torch.repeat_interleave(ar(nl, device=dev, dtype=torch.long), lens)
    cu = torch.zeros_like(lens)
    cu[1:] = torch.cumsum(lens[:-1], dim=0)
    ix = ar(tot, device=dev, dtype=torch.long)
    gpos = ix - cu.index_select(0, rf) + pf.index_select(0, rf)
    return rf.contiguous(), gpos.contiguous()


def cp_local_full_row_indices(common: _pm.PrefillMeta) -> torch.Tensor:
    ctx, dev = common.cp_ctx, common.device
    req, pf = _tdt(ctx.req_id_per_token, dev).reshape(-1), _cp_pfx(ctx, dev)
    cug = ctx.cu_seqlens_global
    cu = (
        _tdt(cug, dev).reshape(-1)
        if cug is not None
        else torch.tensor([0, int(ctx.seq_len_full)], device=dev, dtype=torch.long)
    )
    gp = _tdt(ctx.global_positions, dev).reshape(-1)
    idx = cu.index_select(0, req) + (gp - pf.index_select(0, req))
    return idx.clamp_(min=0, max=max(int(ctx.seq_len_full) - 1, 0)).contiguous()


def compact_indices(parts: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    if not parts:
        raise ValueError("_compact_indices requires at least one tensor")
    T, dev = int(parts[0].shape[0]), parts[0].device
    cols = ((sum(int(p.shape[1]) for p in parts) + 127) // 128) * 128
    out = torch.full((T, cols), -1, dtype=torch.int32, device=dev)
    cur = torch.zeros((T,), dtype=torch.int64, device=dev)
    for p in parts:
        mask = p >= 0
        cnt = mask.sum(dim=1).to(torch.int64)
        ri, ci = mask.nonzero(as_tuple=True)
        if (nr := int(ri.numel())) > 0:
            cs = torch.zeros_like(cnt)
            if T > 1:
                cs[1:] = cnt.cumsum(0)[:-1]
            c_idx = cur.index_select(0, ri)
            rk = torch.arange(nr, device=dev, dtype=torch.int64) - cs.index_select(
                0, ri
            )
            out.index_put_((ri, c_idx + rk), p[ri, ci].to(torch.int32))
        cur = cur + cnt
    return out, cur.to(torch.int32)


def raw_q_merge_apply_sink(attn, out: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
    if attn.attn_sink is None:
        return out
    sink = attn.attn_sink.to(device=out.device, dtype=torch.float32).view(1, -1)
    scale = torch.where(torch.isfinite(lse), torch.sigmoid(lse.float() - sink), 0.0)
    return (out.float() * scale.unsqueeze(-1)).to(out.dtype)


def _ag_coal(tensors, lid: int, slot: str, prof: str, col2d: bool):
    pn = f"dsv4.cp.all_gather.L{lid:02d}.{prof}"
    return _cp_mod.cp_all_gather_coalesced(
        tensors, group=Group.TP, allow_col2d=col2d, slot_key=slot, profile_name=pn
    )


def _raw_q_gather_q_and_topk(
    attn, attn_mod, ctx, qkv, wm, cmp_topk_runtime, posf, canc, dev
):
    if wm.dense_cmp_topk is None and canc:
        a = (attn.layer_id, "cp.coalesced.raw_q", "raw_q_topk", False)
        qg, tkg = _ag_coal((qkv.q, cmp_topk_runtime), *a)
        rest = _cp_mod.cp_restore_from_coalesced
        q_full = rest(qg, ctx, qkv.q.shape[1:])
        return q_full, rest(tkg, ctx, cmp_topk_runtime.shape[1:])
    ag_f = attn_mod.cp_all_gather_full_varlen
    qf = ag_f(qkv.q, ctx)
    if wm.dense_cmp_topk is None:
        return qf, ag_f(cmp_topk_runtime, ctx)
    nq = int(qf.shape[0])
    if wm.N > 0:
        dr = torch.arange(wm.N, device=dev, dtype=torch.int64).view(1, wm.N)
        lim = torch.clamp((posf + 1) // int(attn.compress_ratio), max=wm.N).unsqueeze(1)
        return (
            qf,
            torch.where(dr.expand(nq, wm.N) < lim, dr, -1).to(torch.int32).contiguous(),
        )
    return qf, torch.empty((nq, 0), device=dev, dtype=torch.int32)


def _run_raw_q_merge(
    attn, *, qkv, common, wm, cmp_topk_runtime, cmp_pool_3d, swa_pool_3d
) -> torch.Tensor:
    from rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton import row_scatter

    attn_mod, (ctx, D, dev) = _attn_mod(), (common.cp_ctx, attn.head_dim, qkv.q.device)
    flash_mla = attn_mod._resolve_flash_mla_sparse_fwd()
    B, cs64 = int(wm.swa_seq_lens.shape[0]), wm.cmp_seq_lens.to(torch.int64)
    csz, crk, wsz = ctx.cp_size, ctx.cp_rank, attn.window_size
    lcmp = _tdt(
        _cp_mod.cp_actual_owned_kv_lens(cs64, csz, wm.cmp_eb, crk), dev, torch.int32
    )
    lws = _tdt(lcmp + wm.swa_gather_lens, dev, torch.int32)
    hi = ctx.input_lengths_global_host
    hp = ctx.prefix_lengths_host
    lN = gmax = lrows = 0
    if B > 0 and hi is not None and hp is not None and len(hi) == B == len(hp):
        cr, fn = max(int(attn.compress_ratio), 1), _cp_mod.cp_actual_owned_kv_len
        oh = [fn((int(p) + int(l)) // cr, csz, wm.cmp_eb, crk) for p, l in zip(hp, hi)]
        gh = [int(l) + min(int(p), wsz - 1) for p, l in zip(hp, hi)]
        lN, gmax, lrows = max(oh), max(gh), sum(oh) + sum(gh)
    elif B > 0:
        st_v = torch.stack([lcmp.max(), wm.swa_gather_lens.max(), lws.sum()])
        lN, gmax, lrows = (int(v) for v in st_v.tolist())

    lc_cmp = _pm._excl_cumsum_i32(lws, dev)
    ws = torch.empty((max(lrows, 1), D), dtype=torch.bfloat16, device=dev)
    lc_swa, pfa = (lc_cmp + lcmp).contiguous(), _pm._pool_fill_args
    if lN > 0:
        ca = (ws, cmp_pool_3d, lcmp, None, wm.cmp_bt_int32)
        _pr.LocalPoolReader().fill(**pfa(*ca, wm.cmp_eb, 0, lc_cmp, lN))
    if common.any_cont:
        sa1 = (ws, swa_pool_3d, wm.swa_cache_seq_lens, wm.swa_cache_gather_lens)
        sa2 = (wm.swa_bt_int32, wm.swa_eb, 0, lc_swa, gmax)
        _swa_dq().dequantize_and_gather_k_cache(**pfa(*sa1, *sa2))
    reqf, posf = attn._cp_full_req_ids_and_positions(common)
    pfl = _cp_pfx(ctx, dev)
    pf = torch.clamp_max(pfl, wsz - 1).index_select(0, reqf)
    nks = lc_swa.to(torch.long).index_select(0, reqf) + pf
    rs = (nks + (posf - pfl.index_select(0, reqf))).contiguous()
    row_scatter(ws, rs, qkv.kv_full.to(torch.bfloat16).reshape(-1, D))

    canc = is_coalesced_nccl_ready(qkv.q) and type(ctx) is CPContext
    qf, tkf = _raw_q_gather_q_and_topk(
        attn, attn_mod, ctx, qkv, wm, cmp_topk_runtime, posf, canc, dev
    )
    cp_kw = {"cp_size": csz, "cp_rank": crk, "req_id_per_token": reqf}
    rkw = {"per_req_total_kv_lens": cs64, "block_size": wm.cmp_eb}
    rkw["cu_cmp_offsets"] = lc_cmp
    skw = {"prefix_lengths": pfl, "window_size": wsz, "cu_swa_offsets": lc_swa}
    ltk = _cp_shard.remap_topk_to_cp_local(tkf, **rkw, **cp_kw)
    lsw, _ = _cp_shard.build_swa_cp_local_indices(posf, **skw, **cp_kw)
    cix, cln = compact_indices([ltk, lsw])
    f1 = {"q": qf, "kv": ws.unsqueeze(1), "indices": cix.unsqueeze(1)}
    f2 = {"sm_scale": attn.softmax_scale, "attn_sink": None, "topk_length": cln}
    lo, _, ll = flash_mla(**f1, **f2)
    qfl, lc, llc = int(qf.shape[0]), lo.contiguous(), ll.contiguous()
    if canc:
        a = (attn.layer_id, "cp.coalesced.raw_o_lse", "raw_o_lse", True)
        gof, glf = _ag_coal((lc, llc), *a)
    else:
        gof = _collective_torch_mod.all_gather(lc, group=Group.TP)
        glf = _collective_torch_mod.all_gather(llc, group=Group.TP)
    nh = attn.n_heads
    mo, ml = merge_lse_output(gof.view(csz, qfl, nh, D), glf.view(csz, qfl, nh))
    ridx = attn._cp_local_full_row_indices(common)
    mo_r, ml_r = mo.index_select(0, ridx), ml.index_select(0, ridx)
    return raw_q_merge_apply_sink(attn, mo_r, ml_r).unsqueeze(0)
