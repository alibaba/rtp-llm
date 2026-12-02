# -*- coding: utf-8 -*-
"""Kimi-Linear per-group compiled SPMD executor, weight fusion, warmup, and KimiSpmdEngine."""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.attention import gdn_kda
from rtp_llm.tpu.worker.modules.base import linear as base_linear, norms as base_norms
from rtp_llm.tpu.worker.runtime import layer_compile, spmd_mesh
from rtp_llm.tpu.worker.runtime.spmd_runner import SpmdPlanSpec, SpmdStepExecutor
from rtp_llm.tpu.worker.weights import safetensors_io
from rtp_llm.tpu.worker.models.kimi.config import (
    SPMD_AXIS_NAME,
    KimiCudaGraphConfig,
    KimiParallelPlan,
    _DENSE_KEYS,
    _KDA_KEYS,
    _MLA_KEYS,
    _MOE_KEYS,
    _TPU_XLA_OPTS,
    _jax_triad,
    build_spmd_plan,
    choose_bucket,
    mesh_cache_key,
    mla_attention_scale,
    pack_conv_pool_tp_order,
    phase_pool_specs,
    phase_weight_spec,
    require_worker_jax,
    resolve_cuda_graph_config,
    resolve_kimi_parallel_plan,
    unpack_conv_pool_tp_order,
    weight_partition_spec,
)
from rtp_llm.tpu.worker.models.kimi.ops import (
    _retag_or_put,
    ep_moe_or_dense_op,
    kda_cp_ulysses_op,
    kda_dp_decode_op,
    mla_cp_op,
    mla_dp_decode_op,
    stage_cp_prefill_host,
    stage_dp_decode_host,
)
from rtp_llm.tpu.worker.models.kimi.weights import KimiDevicePools, KimiDeviceWeights

_WHOLE_CACHE_MAX = 64
_WHOLE_CACHE: Dict[Any, Any] = {}
_WHOLE_STATS: Dict[str, int] = {"compiles": 0, "hits": 0, "evictions": 0}


def whole_step_cache_stats() -> Dict[str, int]:
    return dict(_WHOLE_STATS, entries=len(_WHOLE_CACHE))


def reset_whole_step_caches() -> None:
    _WHOLE_CACHE.clear()
    _WHOLE_STATS.update({"compiles": 0, "hits": 0, "evictions": 0})


compile_cache_stats = whole_step_cache_stats
reset_compile_caches = reset_whole_step_caches


def _cached_jit(cache: Dict[Any, Any], key: Any, body: Callable[..., Any], out_sh: Any) -> Callable[..., Any]:
    if key in cache:
        return cache[key]
    fn = require_worker_jax().jit(body, out_shardings=out_sh)
    cache[key] = fn
    return fn


def route_weight_keys(r: Any) -> Tuple[Tuple[str, str], Tuple[str, ...], Tuple[str, ...]]:
    p = f"layers.{int(r.layer)}."
    ln_k = (p + "ln_input", p + "ln_post")
    attn_k = tuple(p + ("kda." if r.is_kda else "mla.") + s for s in (_KDA_KEYS if r.is_kda else _MLA_KEYS))
    ffn_k = tuple(p + ("moe." if r.is_moe else "dense.") + s for s in (_MOE_KEYS if r.is_moe else _DENSE_KEYS))
    return ln_k, attn_k, ffn_k


def _fuse_layer_group(
    sw: Mapping[str, Any],
    route: Any,
    mc: Any,
    phase: str,
    tp_sz: int,
    P: Any,
    cat_fn: Any,
    *,
    use_fp8: bool = False,
    qm_fn: Any = None,
    ql_fn: Any = None,
) -> Tuple[Any, Any]:
    nk, ak, fk = route_weight_keys(route)
    sp_t = lambda k: phase_weight_spec(k, mc, phase)
    sp = lambda k: P(*sp_t(k))
    cat = lambda ks, osp, r2d=False, tps=1: None if cat_fn is None else cat_fn([sw[k] for k in ks], osp, r2d, tps)

    def _ql(a: Any, osp: Tuple[Any, ...]) -> Tuple[Any, Any, Any, Any]:
        if ql_fn is None or a is None:
            return None, None, P(*osp), P(osp[0])
        q, s = ql_fn(a, osp)
        return q, s, P(*osp), P(osp[0])

    def _pair(aw: Any, asp: Tuple[Any, ...], bw: Any, bsp: Tuple[Any, ...], mw: Tuple[Any, ...] = (), ms: Tuple[Any, ...] = ()) -> Tuple[Any, Any]:
        if not use_fp8:
            return (aw, *mw, bw), (P(*asp), *ms, P(*bsp))
        aq, as_, a_s, ass = _ql(aw, asp)
        bq, bs_, b_s, bss = _ql(bw, bsp)
        return (aq, *mw, bq, as_, bs_), (a_s, *ms, b_s, ass, bss)

    wn, sn = tuple(sw[k] for k in nk), tuple(sp(k) for k in nk)
    if route.is_kda:
        if tp_sz == 1:
            wi = cat((ak[0], ak[1], ak[2], ak[6], ak[8], ak[10]), ())
            wc3 = cat((ak[3], ak[4], ak[5]), (), True)
            rk = (ak[7], ak[9], ak[11], ak[12], ak[13], ak[14])
            wa, sa = _pair(wi, (None, None), sw[rk[-1]], sp_t(rk[-1]), (wc3, *(sw[k] for k in rk[:-1])), (P(), *(sp(k) for k in rk[:-1])))
        else:
            tp_ax = sp_t(ak[0])[0]
            wqb = cat((ak[0], ak[1], ak[2], ak[10]), (tp_ax, None), False, tp_sz if tp_ax else 1)
            wfg = cat((ak[6], ak[8]), ())
            rk = (ak[3], ak[4], ak[5], ak[7], ak[9], ak[11], ak[12], ak[13], ak[14])
            if use_fp8:
                qbq, qbs, qbsp, qbssp = _ql(wqb, (tp_ax, None))
                fgq, fgs, _, _ = _ql(wfg, (None, None))
                opq, ops, opsp, opssp = _ql(sw[ak[14]], sp_t(ak[14]))
                wa = (qbq, fgq, *(sw[k] for k in rk[:-1]), opq, qbs, fgs, ops)
                sa = (qbsp, P(), *(sp(k) for k in rk[:-1]), opsp, qbssp, P(None), opssp)
            else:
                wa = (wqb, wfg, *(sw[k] for k in rk))
                sa = (P(tp_ax, None), P(), *(sp(k) for k in rk))
    else:
        if tp_sz == 1:
            wa, sa = _pair(cat((ak[0], ak[1]), ()), (None, None), sw[ak[4]], sp_t(ak[4]), (sw[ak[2]], sw[ak[3]]), (sp(ak[2]), sp(ak[3])))
        else:
            wa, sa = _pair(sw[ak[0]], sp_t(ak[0]), sw[ak[4]], sp_t(ak[4]), (sw[ak[1]], sw[ak[2]], sw[ak[3]]), (sp(ak[1]), sp(ak[2]), sp(ak[3])))
    if route.is_moe:
        tpsgu = sp_t(fk[4])
        sh_w, sh_s = _pair(cat((fk[4], fk[5]), tpsgu, False, tp_sz if tpsgu[0] is not None else 1), tpsgu, sw[fk[6]], sp_t(fk[6]))
        if use_fp8:
            e13, e2 = sp_t(fk[2]), sp_t(fk[3])
            if (fk[2] + "_scale") in sw and (fk[3] + "_scale") in sw:
                w13q, s13q, w2q, s2q = sw[fk[2]], sw[fk[2] + "_scale"], sw[fk[3]], sw[fk[3] + "_scale"]
            elif qm_fn is not None:
                w13q, s13q = qm_fn(sw[fk[2]], e13)
                w2q, s2q = qm_fn(sw[fk[3]], e2)
            else:
                w13q = s13q = w2q = s2q = None
            wf = (sw[fk[0]], sw[fk[1]], w13q, w2q, s13q, s2q, *sh_w)
            sf = (sp(fk[0]), sp(fk[1]), P(*e13), P(*e2), P(e13[0], None, None, None), P(e2[0], None, None, None), *sh_s)
        else:
            wf = (sw[fk[0]], sw[fk[1]], sw[fk[2]], sw[fk[3]], *sh_w)
            sf = (sp(fk[0]), sp(fk[1]), sp(fk[2]), sp(fk[3]), *sh_s)
    else:
        tpdgu = sp_t(fk[0])
        wf, sf = _pair(cat((fk[0], fk[1]), tpdgu, False, tp_sz if tpdgu[0] is not None else 1), tpdgu, sw[fk[2]], sp_t(fk[2]))
    return (wn, wa, wf), (sn, sa, sf)


def _get_layer_weights(
    eng: "KimiSpmdEngine", weights: Any, sw: Any, routes: Sequence[Any], mc: Any, phase: str, P: Any, *, use_fp8: bool
) -> Tuple[Any, Any, Tuple[Any, ...], Tuple[Any, ...]]:
    pc = eng._layer_weight_cache
    rk = (tuple((int(r.layer), bool(r.is_kda), bool(r.is_moe)) for r in routes), bool(use_fp8))
    pk = (id(weights), phase, rk)
    hit = pc.get(pk)
    if hit is not None and hit[0] is weights:
        return hit[1]
    tp_sz = int(mc.prefill_tp_size if phase == "prefill" else mc.decode_tp_size)
    mesh = eng.mesh_for_phase(phase)
    specs = tuple(_fuse_layer_group({k: None for g in route_weight_keys(r) for k in g}, r, mc, phase, tp_sz, P, None, use_fp8=use_fp8)[1] for r in routes)
    oh = pc.get((id(weights), "decode" if phase == "prefill" else "prefill", rk))
    if oh is not None and oh[0] is weights and int(mc.prefill_tp_size) == int(mc.decode_tp_size):
        jax = require_worker_jax()
        ol, td = jax.tree_util.tree_flatten(oh[1][:3])
        sl, _ = jax.tree_util.tree_flatten((P(), P(), specs))
        if len(ol) == len(sl):
            val = (*jax.tree_util.tree_unflatten(td, [_retag_or_put(o, spmd_mesh.make_sharding(mesh, tuple(s)), jax) for o, s in zip(ol, sl)]), specs)
            pc[pk] = (weights, val)
            return val

    def _cat(arrs: Sequence[Any], osp: Tuple[Any, ...], r2d: bool = False, tps: int = 1) -> Any:
        _, jnp, _ = _jax_triad()
        t = max(1, int(tps))
        if r2d:
            body: Callable[..., Any] = lambda *xs: jnp.concatenate([a.reshape(-1, a.shape[-1]) for a in xs], axis=0)
        elif t > 1:
            body = lambda *xs: jnp.concatenate([a.reshape(t, -1, *a.shape[1:]) for a in xs], axis=1).reshape(-1, *xs[0].shape[1:])
        else:
            body = lambda *xs: jnp.concatenate(xs, axis=0)
        ck = (len(arrs), *mesh_cache_key(mesh), osp, bool(r2d), t)
        return _cached_jit(eng._concat_jit_cache, ck, body, spmd_mesh.make_sharding(mesh, osp))(*arrs)

    def _qm(w: Any, osp: Tuple[Any, ...]) -> Tuple[Any, Any]:
        jax, jnp, _ = _jax_triad()
        from rtp_llm.tpu.worker.quant import mxfp

        if mxfp.w4a8_moe_supported(int(eng.cfg.hidden_size), int(eng.parallel_plan.moe_inter), use_pallas=bool(eng.use_pallas), jax_mod=jax):
            return mxfp.quantize_moe_blk_sharded(eng, mesh, P, w, osp)
        bs = int(w.shape[1])

        def _qbody(a: Any) -> Tuple[Any, Any]:
            b = a.astype(jnp.float32).reshape(a.shape[0], a.shape[1] // bs, bs, a.shape[2])
            sc = (jnp.maximum(jnp.max(jnp.abs(b), axis=2, keepdims=True), jnp.float32(1e-12)) / jnp.float32(448.0)).astype(jnp.float32)
            return (b / sc).astype(jnp.float8_e4m3fn).reshape(a.shape), sc

        qk = (*mesh_cache_key(mesh), tuple(osp), tuple(w.shape), str(w.dtype), bs)
        out_sh = (spmd_mesh.make_sharding(mesh, osp), spmd_mesh.make_sharding(mesh, (osp[0], None, None, None)))
        return _cached_jit(eng._quant_moe_cache, qk, _qbody, out_sh)(w)

    def _ql(a: Any, osp: Tuple[Any, ...]) -> Tuple[Any, Any]:
        _, jnp, _ = _jax_triad()
        lk = (*mesh_cache_key(mesh), tuple(osp), tuple(a.shape), str(a.dtype))
        out_sh = (spmd_mesh.make_sharding(mesh, osp), spmd_mesh.make_sharding(mesh, (osp[0],)))
        return _cached_jit(eng._quant_lin_cache, lk, lambda w: base_linear.requant_2d_fp8(w, jnp=jnp), out_sh)(a)

    lw = tuple(
        _fuse_layer_group(sw, r, mc, phase, tp_sz, P, _cat, use_fp8=use_fp8, qm_fn=_qm if use_fp8 else None, ql_fn=_ql if use_fp8 else None)[0]
        for r in routes
    )
    val = (sw["model.embed_tokens"], sw["model.norm"], lw, specs)
    pc[pk] = (weights, val)
    return val


def _resolve_gmm(eng: "KimiSpmdEngine", gmm_entry: Optional[Callable[..., Any]]) -> Optional[Callable[..., Any]]:
    if not eng.use_pallas:
        return None
    from rtp_llm.tpu.worker.kernels.gmm import combine_dispatch

    combine_dispatch.configure(counting_sort="1")
    if gmm_entry is not None:
        return gmm_entry
    from rtp_llm.tpu.worker.kernels.gmm.gmm_moe_adapter import fused_moe_gmm_local

    return fused_moe_gmm_local


def _prepare_step_inputs(
    *,
    engine: "KimiSpmdEngine",
    phase: str,
    token_ids: Sequence[int],
    seq_lens: Sequence[int],
    cu_q: Sequence[int],
    block_tables: Sequence[Sequence[int]],
    kda_slots: Sequence[Optional[int]],
    pools: Any,
    token_resolver: Any,
) -> Tuple[Any, ...]:
    import numpy as np

    jax = require_worker_jax()
    pplan, cg = engine.parallel_plan, engine.cuda_graph_config
    mesh = engine.mesh_for_phase(phase)
    par_sz = pplan.phase_dims(phase)[0]
    ns = int(pools.binding.kda_state.num_slots)
    nb = int(pools.binding.mla_latent.num_blocks)
    pt = int(pools.binding.mla_latent.page_tokens)

    def _pp_b(rm: int) -> int:
        b = choose_bucket(rm, (1, 4, 8, 16, 32, 64))
        return min(b, max(int(rm), nb)) if nb > 0 else b

    def _pad(a: Any, sh: Tuple[int, ...]) -> Any:
        if tuple(int(d) for d in a.shape) == sh:
            return a
        o = np.zeros(sh, dtype=a.dtype)
        o[tuple(slice(0, int(d)) for d in a.shape)] = a
        return o

    def _tok(arr: Any, sp: Any) -> Any:
        td = jax.device_put(arr, sp)
        if token_resolver is not None and any(int(t) < 0 for t in token_ids):
            return token_resolver(td)
        return td

    if phase == "decode":
        b_b = choose_bucket(max(len(seq_lens), par_sz), cg.decode_buckets, align=par_sz)
        psh = (pplan.kv_layout == "page_sharded") and pplan.mode_cfg.uses_dp
        st = stage_dp_decode_host(
            token_ids, seq_lens, block_tables, kda_slots, dp_size=par_sz, b_bucket=b_b, num_slots=ns, num_blocks=nb, page_tokens=pt, pool_sharded=psh
        )
        pp_b = _pp_b(st["max_pages"])
        ug = bool(psh and par_sz > 1)
        pg_pad = _pad(st["pages_global"] if ug else st["pages_local"], (int(st["pages_local"].shape[0]), pp_b))
        dec_m = np.column_stack([st["slot_local"], st["slot_global"], st["valid"], st["kv_ends"], st["w_row_global"] if ug else st["w_row_local"], pg_pad]).astype(np.int32, copy=False)
        return (
            phase,
            int(st["b_bucket"]),
            1,
            pp_b,
            st["seq_gather_idx"],
            _tok(st["tok_ids"], spmd_mesh.make_sharding(mesh, ("dp",) if par_sz > 1 else ())),
            (),
            jax.device_put(dec_m, spmd_mesh.make_sharding(mesh, ("dp", None) if par_sz > 1 else ())),
            b_b,
            False,
        )
    t_b = choose_bucket(len(token_ids), cg.prefill_token_buckets, align=max(1, par_sz))
    bsz_b = choose_bucket(max(1, len(cu_q) - 1), (1, 4, 8, 16))
    st = stage_cp_prefill_host(
        token_ids, seq_lens, cu_q, block_tables, kda_slots, num_slots=ns, t_bucket=t_b, page_tokens=pt, num_blocks=nb, conv_kernel=pplan.conv_kernel, bsz_bucket=bsz_b
    )
    pp_b = _pp_b(int(st["pref_pages"].shape[1]))
    rep_sp = spmd_mesh.make_sharding(mesh, ())
    rt = np.column_stack([st[k] for k in ("tok_seq_idx", "tok_first", "tok_last", "valid", "w_rows", "w_valid", "win_idx")]).astype(np.int32, copy=False)
    rb = np.column_stack(
        [_pad(st[k], (bsz_b,)) for k in ("seq_slots", "write_mask", "pref_lens")]
        + [_pad(st["final_idx"], (bsz_b, int(st["final_idx"].shape[1]))), _pad(st["pref_pages"], (bsz_b, pp_b))]
    ).astype(np.int32, copy=False)
    q_m = np.column_stack([st["q_pos"], st["q_seq_id"], st["valid"]]).astype(np.int32, copy=False)
    return (
        phase,
        t_b,
        bsz_b,
        pp_b,
        np.arange(st["total_actual"], dtype=np.int32),
        _tok(st["tok_ids"], spmd_mesh.make_sharding(mesh, ("cp",) if par_sz > 1 else ())),
        (jax.device_put(rt, rep_sp), jax.device_put(rb, rep_sp)),
        jax.device_put(q_m, spmd_mesh.make_sharding(mesh, ("cp", None) if par_sz > 1 else ())),
        int(st["total_actual"]),
        bool(engine.use_pallas and gdn_kda.segments_fit_mega_tile(cu_q, t_b, 64)),
    )


def _use_fp8_moe(eng: "KimiSpmdEngine") -> bool:
    return (
        bool(eng.use_pallas)
        and int(eng.cfg.hidden_size) >= 128
        and int(eng.cfg.hidden_size) % 128 == 0
        and int(eng.parallel_plan.moe_inter) >= 128
        and int(eng.parallel_plan.moe_inter) % 128 == 0
    )


def _phase_tok_ax(phase: str, par_sz: int) -> Optional[str]:
    return ("dp" if phase == "decode" else "cp") if par_sz > 1 else None


def _build_kimi_embed_fn(mesh: Any, par_sz: int, phase: str) -> Callable[..., Any]:
    jax, _, _ = _jax_triad()
    from jax.sharding import PartitionSpec as P

    ax_s = _phase_tok_ax(phase, par_sz)
    return spmd_mesh.shard_map_compat(
        jax, lambda tok_l, emb: emb[tok_l], mesh=mesh, in_specs=(P(ax_s) if ax_s else P(), P()), out_specs=P(ax_s, None) if ax_s else P()
    )


def _build_kimi_final_fn(mesh: Any, par_sz: int, phase: str, eps: float) -> Callable[..., Any]:
    jax, jnp, lax = _jax_triad()
    from jax.sharding import PartitionSpec as P

    ax_s = _phase_tok_ax(phase, par_sz)
    out_sp = P(ax_s, None) if ax_s else P()
    return spmd_mesh.shard_map_compat(
        jax, lambda h, nw: base_norms.rms_norm(h, nw, eps, jnp=jnp, lax=lax), mesh=mesh, in_specs=(out_sp, P()), out_specs=out_sp
    )


def _build_kimi_group_fn(
    *,
    phase: str,
    sig: Tuple[Tuple[bool, bool], ...],
    grp_w_specs: Tuple[Any, ...],
    cfg: Any,
    pplan: Any,
    cg_cfg: KimiCudaGraphConfig,
    mesh: Any,
    gdn_layout: bool,
    gmm_entry: Optional[Callable[..., Any]],
    use_pallas: bool,
    mega_kda_ok: bool,
    aux_rel: int,
) -> Callable[..., Any]:
    jax, jnp, lax = _jax_triad()
    from jax.sharding import PartitionSpec as P

    mc = pplan.mode_cfg
    par_sz, tp_sz, ep_sz, _ = pplan.phase_dims(phase)
    pool_sh = (mc.kv_layout == "page_sharded") and mc.uses_dp
    eps = float(cfg.rms_norm_eps)
    mla_sc = mla_attention_scale(cfg)
    renorm = bool(cfg.moe_renormalize)
    r_scale = float(cfg.routed_scaling_factor)
    psd = phase_pool_specs(mc, phase, gdn_layout)
    st_sp = tuple(((P(*psd["rec"]), P(*psd["conv"])) if is_kda else P(*psd["lat"])) for is_kda, _ in sig)
    ax_s = _phase_tok_ax(phase, par_sz)
    out_sp = P(ax_s, None) if ax_s else P()
    kda_m_sp: Any = () if phase == "decode" else (P(), P())
    km1 = max(1, int(pplan.conv_kernel) - 1)

    def _body(h: Any, grp_st: Any, grp_w: Any, kda_m_in: Any, mla_m_in: Any) -> Any:
        if phase == "decode":
            k_meta = (mla_m_in[:, 0], mla_m_in[:, 1], mla_m_in[:, 2] != 0)
            m_meta = (mla_m_in[:, 5:], mla_m_in[:, 3], mla_m_in[:, 4], mla_m_in[:, 2] != 0)
            v_tok = mla_m_in[:, 2] != 0
        else:
            rt, rb = kda_m_in
            k_meta = (rb[:, 0], rt[:, 6:], rt[:, 0], rt[:, 1] != 0, rt[:, 2] != 0, rt[:, 3] != 0, rb[:, 1] != 0, rb[:, 3 : 3 + km1], jnp.any(rb[:, 2] > 0))
            m_meta = (mla_m_in[:, 0], mla_m_in[:, 1], mla_m_in[:, 2] != 0, rb[:, 3 + km1 :], rb[:, 2], rt[:, 4], rt[:, 5] != 0)
            v_tok = m_meta[2]
        out_st = []
        aux_h = h
        for j, (is_kda, is_moe) in enumerate(sig):
            ns, aw, fw = grp_w[j]
            x = base_norms.rms_norm(h, ns[0], eps, jnp=jnp, lax=lax)
            if is_kda:
                rc, cc = grp_st[j]
                if phase == "decode":
                    ao, rn, cn = kda_dp_decode_op(
                        x, aw, rc, cc, k_meta, tp_size=tp_sz, heads_tp=pplan.kda_heads // tp_sz, head_dim=pplan.kda_head_dim, conv_k=pplan.conv_kernel, eps=eps, gdn_layout=gdn_layout, jnp=jnp, lax=lax
                    )
                else:
                    ao, rn, cn = kda_cp_ulysses_op(
                        x, aw, rc, cc, k_meta, cp_axis="cp", cp_size=par_sz, tp_size=tp_sz, heads_tp=pplan.kda_heads // tp_sz, head_dim=pplan.kda_head_dim, conv_k=pplan.conv_kernel, eps=eps, gdn_layout=gdn_layout, pool_sharded=pool_sh, jnp=jnp, lax=lax, use_pallas=use_pallas, mega_kda_ok=mega_kda_ok
                    )
                out_st.append((rn.astype(rc.dtype), cn.astype(cc.dtype)))
            else:
                lc = grp_st[j]
                if phase == "decode":
                    ao, ln = mla_dp_decode_op(
                        x, aw, lc, m_meta, tp_size=tp_sz, heads_tp=pplan.mla_heads // tp_sz, nope=pplan.qk_nope_dim, rope=pplan.qk_rope_dim, v_head=pplan.v_head_dim, lora=pplan.kv_lora_rank, scale=mla_sc, eps=eps, dp_size=par_sz, pool_sharded=pool_sh, jnp=jnp, lax=lax
                    )
                else:
                    ao, ln = mla_cp_op(
                        x, aw, lc, m_meta, cp_axis="cp", cp_size=par_sz, tp_size=tp_sz, cp_method=cg_cfg.cp_method, heads_tp=pplan.mla_heads // tp_sz, nope=pplan.qk_nope_dim, rope=pplan.qk_rope_dim, v_head=pplan.v_head_dim, lora=pplan.kv_lora_rank, scale=mla_sc, eps=eps, pool_sharded=pool_sh, jnp=jnp, lax=lax
                    )
                out_st.append(ln.astype(lc.dtype))
            h = h + ao
            h = h + ep_moe_or_dense_op(
                base_norms.rms_norm(h, ns[1], eps, jnp=jnp, lax=lax),
                fw,
                v_tok,
                is_moe=bool(is_moe),
                tok_axis=ax_s,
                tp_size=tp_sz,
                ep_size=ep_sz,
                experts_local=pplan.num_experts // max(1, ep_sz),
                moe_inter=pplan.moe_inter,
                topk=int(cfg.num_experts_per_token),
                renorm=renorm,
                routed_scale=r_scale,
                gmm_entry=gmm_entry,
                jnp=jnp,
                lax=lax,
            )
            if aux_rel == j:
                aux_h = h
        return (h, tuple(out_st), aux_h) if aux_rel >= 0 else (h, tuple(out_st))

    return spmd_mesh.shard_map_compat(
        jax, _body, mesh=mesh, in_specs=(out_sp, st_sp, grp_w_specs, kda_m_sp, out_sp), out_specs=(out_sp, st_sp, out_sp) if aux_rel >= 0 else (out_sp, st_sp)
    )


def _get_pool_layer_state(pools: Any, r: Any) -> Any:
    lyr = int(r.layer)
    if type(pools) is KimiDevicePools:
        return (pools._recurrent[lyr], pools._conv[lyr]) if r.is_kda else pools._latent[lyr]
    return (pools.recurrent(lyr), pools.conv(lyr)) if r.is_kda else pools.latent(lyr)


def _set_pool_layer_state(pools: Any, r: Any, st: Any) -> None:
    lyr = int(r.layer)
    if type(pools) is KimiDevicePools:
        if r.is_kda:
            pools._recurrent[lyr], pools._conv[lyr] = st
        else:
            pools._latent[lyr] = st
        return
    if r.is_kda:
        pools.replace_recurrent(lyr, st[0])
        pools.replace_conv(lyr, st[1])
    else:
        pools.replace_latent(lyr, st)


def _kimi_step_keys(
    engine: "KimiSpmdEngine",
    phase: str,
    pmode: str,
    mkey: Any,
    main_b: int,
    bsz_b: int,
    pp_b: int,
    pool_sh: bool,
    eff_gmm: Any,
    up: bool,
    mega_ok: bool,
    ufp8: bool,
) -> Tuple[Any, Any, Any]:
    eps = float(engine.cfg.rms_norm_eps)
    bkt = (
        pmode,
        mkey,
        int(main_b),
        int(bsz_b),
        int(pp_b),
        bool(engine.gdn_layout),
        bool(pool_sh),
        str(engine.cuda_graph_config.cp_method),
        0 if eff_gmm is None else eff_gmm,
        eps,
        bool(engine.cfg.moe_renormalize),
        float(engine.cfg.routed_scaling_factor),
        bool(up),
        bool(mega_ok),
        bool(ufp8),
    )
    return (phase, "embed", pmode, mkey, int(main_b)), bkt, (phase, "final_norm", pmode, mkey, int(main_b), eps)


def _record_pipe_stats(phase: str, capture_aux: bool, routes: Sequence[Any], bkt: Any) -> None:
    pkey = ("lc_pipe", str(phase), bool(capture_aux), tuple((int(r.layer), bool(r.is_kda), bool(r.is_moe)) for r in routes), bkt)
    if pkey in _WHOLE_CACHE:
        _WHOLE_STATS["hits"] += 1
        return
    _WHOLE_STATS["compiles"] += 1
    while len(_WHOLE_CACHE) >= _WHOLE_CACHE_MAX:
        _WHOLE_CACHE.pop(next(iter(_WHOLE_CACHE)))
        _WHOLE_STATS["evictions"] += 1
    _WHOLE_CACHE[pkey] = True


def run_whole_step_forward(
    *,
    engine: "KimiSpmdEngine",
    weights: Any,
    pools: Any,
    token_ids: Sequence[int],
    routes: Sequence[Any],
    seq_lens: Sequence[int],
    cu_q: Sequence[int],
    block_tables: Sequence[Sequence[int]],
    kda_slots: Sequence[Optional[int]],
    gmm_entry: Optional[Callable[..., Any]] = None,
    mode: str = "prefill",
    capture_aux: bool = False,
    token_resolver: Optional[Callable[[Any], Any]] = None,
) -> Tuple[Any, Optional[Any], Dict[str, Any]]:
    from jax.sharding import PartitionSpec as P

    require_worker_jax()
    phase = "decode" if (mode == "decode" and len(token_ids) == len(seq_lens)) else "prefill"
    pplan, cg = engine.parallel_plan, engine.cuda_graph_config
    mesh = engine.mesh_for_phase(phase)
    sw = engine.shard_weights(weights, phase=phase)
    engine.ensure_pools_sharded(pools, phase=phase)
    phase, main_b, bsz_b, pp_b, g_ix, tok_d, km, mm, act_n, mega_ok = _prepare_step_inputs(
        engine=engine, phase=phase, token_ids=token_ids, seq_lens=seq_lens, cu_q=cu_q, block_tables=block_tables, kda_slots=kda_slots, pools=pools, token_resolver=token_resolver
    )
    up, ufp8, eff_gmm = bool(engine.use_pallas), _use_fp8_moe(engine), _resolve_gmm(engine, gmm_entry)
    emb_w, norm_w, layer_w, layer_sp = _get_layer_weights(engine, weights, sw, routes, pplan.mode_cfg, phase, P, use_fp8=ufp8)
    par_sz, _, _, pmode = pplan.phase_dims(phase)
    pool_sh = (pplan.mode_cfg.kv_layout == "page_sharded") and pplan.mode_cfg.uses_dp
    ek, bkt, fk = _kimi_step_keys(engine, phase, pmode, mesh_cache_key(mesh), main_b, bsz_b, pp_b, pool_sh, eff_gmm, up, mega_ok, ufp8)
    _record_pipe_stats(phase, capture_aux, routes, bkt)
    groups = layer_compile.plan_layer_groups(tuple((bool(r.is_kda), bool(r.is_moe)) for r in routes))
    le = engine._layer_exec
    aux_tap = max(0, len(routes) - 1) if len(routes) <= 2 else (len(routes) // 2)
    aux_c: Any = None
    le.get_or_build(ek, lambda: _build_kimi_embed_fn(mesh, par_sz, phase))
    h = le.call_executable(ek, (tok_d, emb_w), aot_head=(tok_d,), aot_stable=emb_w, aot_tail=())
    if capture_aux:
        aux_c = h
    for grp in groups:
        aux_rel = grp.layer_indices.index(aux_tap) if (capture_aux and aux_tap in grp.layer_indices) else -1
        gk = (phase, grp.sig, (bkt, aux_rel))
        grp_w = tuple(layer_w[idx] for idx in grp.layer_indices)
        grp_sp = tuple(layer_sp[idx] for idx in grp.layer_indices)
        grp_st = tuple(_get_pool_layer_state(pools, routes[idx]) for idx in grp.layer_indices)
        le.get_or_build(
            gk,
            lambda _s=grp.sig, _ws=grp_sp, _ar=aux_rel: _build_kimi_group_fn(
                phase=phase, sig=_s, grp_w_specs=_ws, cfg=engine.cfg, pplan=pplan, cg_cfg=cg, mesh=mesh, gdn_layout=engine.gdn_layout, gmm_entry=eff_gmm, use_pallas=up, mega_kda_ok=mega_ok, aux_rel=_ar
            ),
            donate_argnums=(1,),
        )
        res = le.call_executable(gk, (h, grp_st, grp_w, km, mm))
        if aux_rel >= 0:
            h, new_st, aux_c = res
        else:
            h, new_st = res
        for j, idx in enumerate(grp.layer_indices):
            _set_pool_layer_state(pools, routes[idx], new_st[j])
    le.get_or_build(fk, lambda: _build_kimi_final_fn(mesh, par_sz, phase, float(engine.cfg.rms_norm_eps)))
    h_out = le.call_executable(fk, (h, norm_w))
    if phase == "decode" and g_ix.tolist() != list(range(main_b)):
        h_out = h_out[g_ix]
        aux_c = aux_c[g_ix] if aux_c is not None else None
    elif phase != "decode" and main_b > act_n:
        h_out = h_out[:act_n]
        aux_c = aux_c[:act_n] if aux_c is not None else None
    return h_out, aux_c, {"total_tokens": len(token_ids), "bucket_rows": int(main_b), "hidden_size": int(engine.cfg.hidden_size), "phase": phase}


def warmup_whole_step(
    engine: "KimiSpmdEngine",
    weights: Any,
    pools: Any,
    routes: Sequence[Any],
    *,
    compile_cache: Any = None,
    decode_buckets: Sequence[int] = (),
    prefill_buckets: Sequence[int] = (),
    gmm_entry: Any = None,
) -> Dict[str, Any]:
    from jax.sharding import PartitionSpec as P

    eff_gmm = _resolve_gmm(engine, gmm_entry)
    pplan, cg = engine.parallel_plan, engine.cuda_graph_config
    up, ufp8 = bool(engine.use_pallas), _use_fp8_moe(engine)
    is_tpu = any(d.platform == "tpu" for d in engine.devices)
    warmed = []
    precompiled_buckets = 0
    groups = layer_compile.plan_layer_groups(tuple((bool(r.is_kda), bool(r.is_moe)) for r in routes))
    le = engine._layer_exec
    le.compile_cache = compile_cache if compile_cache is not None else le.compile_cache
    for ph, bs in (("decode", list(decode_buckets or cg.decode_buckets[:2])), ("prefill", list(prefill_buckets or cg.prefill_token_buckets[:1]))):
        par_sz, _, _, pmode = pplan.phase_dims(ph)
        pool_sh = (pplan.mode_cfg.kv_layout == "page_sharded") and pplan.mode_cfg.uses_dp
        mesh, sw = engine.mesh_for_phase(ph), engine.shard_weights(weights, phase=ph)
        engine.ensure_pools_sharded(pools, phase=ph)
        emb_w, norm_w, layer_w, layer_sp = _get_layer_weights(engine, weights, sw, routes, pplan.mode_cfg, ph, P, use_fp8=ufp8)
        nb = max(1, int(pools.binding.mla_latent.num_blocks))
        pt = max(1, int(pools.binding.mla_latent.page_tokens))
        ax_s = _phase_tok_ax(ph, par_sz)
        for b in bs:
            t0 = time.perf_counter()
            bc = min(max(1, int(b)), par_sz)
            ppr = max(1, nb // max(1, par_sz))
            wp = min(ppr, max(1, (128 + pt - 1) // pt)) if (is_tpu and nb >= 128) else 1
            if ph == "decode":
                _, mb, bszb, ppb, _, _td, km, mm, _, mok = _prepare_step_inputs(
                    engine=engine,
                    phase="decode",
                    token_ids=[0] * bc,
                    seq_lens=[0] * bc,
                    cu_q=list(range(bc + 1)),
                    block_tables=[[((i % max(1, par_sz)) * ppr + j) % nb for j in range(wp)] for i in range(bc)],
                    kda_slots=[None] * bc,
                    pools=pools,
                    token_resolver=None,
                )
            else:
                _, mb, bszb, ppb, _, _td, km, mm, _, mok = _prepare_step_inputs(
                    engine=engine,
                    phase="prefill",
                    token_ids=[0] * max(1, int(b)),
                    seq_lens=[0],
                    cu_q=[0, max(1, int(b))],
                    block_tables=[[0]],
                    kda_slots=[None],
                    pools=pools,
                    token_resolver=None,
                )
            lbl = f"{ph}:{mb}"
            ek, bkt, fk = _kimi_step_keys(engine, ph, pmode, mesh_cache_key(mesh), mb, bszb, ppb, pool_sh, eff_gmm, up, mok, ufp8)
            _record_pipe_stats(ph, False, routes, bkt)
            le.get_or_build(ek, lambda _m=mesh, _ps=par_sz, _ph=ph: _build_kimi_embed_fn(_m, _ps, _ph))
            h_sample = spmd_mesh.shard_array(engine._jnp.zeros((int(mb), int(engine.cfg.hidden_size)), emb_w.dtype), mesh, (ax_s, None) if ax_s else ())
            le.precompile_unique_groups(
                ph,
                groups,
                (bkt, -1),
                build_group_fn=lambda g, _ph=ph, _m=mesh, _mk=mok, _ls=layer_sp: _build_kimi_group_fn(
                    phase=_ph, sig=g.sig, grp_w_specs=tuple(_ls[idx] for idx in g.layer_indices), cfg=engine.cfg, pplan=pplan, cg_cfg=cg, mesh=_m, gdn_layout=engine.gdn_layout, gmm_entry=eff_gmm, use_pallas=up, mega_kda_ok=_mk, aux_rel=-1
                ),
                sample_args_fn=lambda g, _hs=h_sample, _lw=layer_w, _km=km, _mm=mm: (
                    _hs, tuple(_get_pool_layer_state(pools, routes[idx]) for idx in g.layer_indices), tuple(_lw[idx] for idx in g.layer_indices), _km, _mm
                ),
                donate_argnums=(1,),
                workers=int(cg.precompile_workers),
            )
            le.compile_key(fk, le.get_or_build(fk, lambda _m=mesh, _ps=par_sz, _ph=ph: _build_kimi_final_fn(_m, _ps, _ph, float(engine.cfg.rms_norm_eps))), (h_sample, norm_w))
            precompiled_buckets += 1
            warmed.append(lbl)
            if compile_cache is not None:
                compile_cache.observe_warmup(lbl, time.perf_counter() - t0)
    return {"warmed_buckets": warmed, "precompiled": precompiled_buckets, "unique_executables": le.executable_count()}


class KimiSpmdEngine:
    def __init__(
        self,
        cfg: Any,
        tp_size: int = 1,
        devices: Optional[Sequence[Any]] = None,
        *,
        gdn_layout: bool = True,
        use_pallas: Optional[bool] = None,
        q_tile: int = 128,
        kv_tile_target: int = 512,
        cfg_map: Optional[Mapping[str, Any]] = None,
        parallel_plan: Optional[KimiParallelPlan] = None,
        cuda_graph_config: Optional[KimiCudaGraphConfig] = None,
        per_layer: Optional[bool] = None,
    ) -> None:
        from jax.sharding import NamedSharding, PartitionSpec as P

        del per_layer
        jax, jnp, _ = _jax_triad()
        self.cfg = cfg
        devs = list(devices) if devices is not None else spmd_mesh.select_worker_devices(jax.devices(), cfg_map)
        eff_cfg = dict(cfg_map) if cfg_map is not None else {"spmd_tp": int(tp_size)}
        self.parallel_plan = parallel_plan or resolve_kimi_parallel_plan(cfg, eff_cfg, visible_devices=len(devs))
        self.cuda_graph_config = cuda_graph_config or resolve_cuda_graph_config(eff_cfg)
        self.per_layer = False
        mc = self.parallel_plan.mode_cfg
        need = max(1, int(mc.prefill_cp_size) * int(mc.prefill_tp_size), int(mc.decode_dp_size) * int(mc.decode_tp_size))
        if len(devs) < need:
            raise RuntimeError(f"SPMD requires >= {need} devices, got {len(devs)}")
        self.devices = devs[:need]
        self.plan = build_spmd_plan(cfg, max(1, int(tp_size), int(mc.prefill_tp_size), int(mc.decode_tp_size)))
        self.gdn_layout = bool(gdn_layout)
        self.q_tile = int(q_tile)
        self.kv_tile_target = int(kv_tile_target)
        self.use_pallas = any(d.platform == "tpu" for d in self.devices) if use_pallas is None else bool(use_pallas)
        self._P = P
        self._NamedSharding = NamedSharding
        self._jnp = jnp
        self._jax = jax
        self._use_1d_mesh = mc.prefill_cp_size == 1 and mc.decode_dp_size == 1 and int(mc.prefill_tp_size) == int(mc.decode_tp_size)
        self.spmd_plan = SpmdPlanSpec(
            mc, None, True, True, self.cuda_graph_config.prefill_token_buckets, self.cuda_graph_config.decode_buckets, self.cuda_graph_config.cp_method, self.cuda_graph_config.enable_cuda_graph
        )
        self._step_exec = SpmdStepExecutor(self.spmd_plan, eff_cfg, devices=self.devices)
        m1 = spmd_mesh.build_stage_mesh(self.devices, (len(self.devices),), (SPMD_AXIS_NAME,), ring_order=False) if self._use_1d_mesh else None
        if self._use_1d_mesh:
            self._meshes = {"prefill": m1, "decode": m1}
            self.mesh = m1
        else:
            self._meshes = {"prefill": self._step_exec.prefill_mesh, "decode": self._step_exec.decode_mesh}
            self.mesh = self._step_exec.decode_mesh
        tp_ax = SPMD_AXIS_NAME if self.plan.tp_size > 1 else None
        self.replicated = spmd_mesh.make_sharding(self.mesh, ())
        self.rec_sharding = spmd_mesh.make_sharding(self.mesh, (None, tp_ax, None, None))
        self.conv_sharding = spmd_mesh.make_sharding(self.mesh, (None, None, tp_ax) if self.gdn_layout else (None, tp_ax, None))
        self._aot_dispatcher = self._step_exec.aot
        self._weight_cache: Dict[Any, Any] = {}
        self._layer_weight_cache: Dict[Any, Any] = {}
        self._concat_jit_cache: Dict[Any, Any] = {}
        self._quant_moe_cache: Dict[Any, Any] = {}
        self._quant_lin_cache: Dict[Any, Any] = {}
        self._moe_w4a8_jit_cache: Dict[Any, Any] = {}
        self._ext_pool_conv_tp: Dict[int, int] = {}
        extra_opts = safetensors_io.probe_tpu_compiler_options(jax, jnp, _TPU_XLA_OPTS, cache_key="kimi_spmd_step") if jax.default_backend() == "tpu" else None
        self._layer_exec = self.layer_exec = layer_compile.CompiledLayerExecutor(
            jax=jax, aot_dispatcher=self._aot_dispatcher, extra_compiler_options=extra_opts, label="kimi"
        )

    def mesh_for_phase(self, ph: str) -> Any:
        return self._meshes.get(ph, self.mesh)

    def sharding_for_key(self, rk: str, phase: str = "prefill") -> Any:
        if self._use_1d_mesh and self.plan.tp_size > 1:
            return spmd_mesh.make_sharding(self.mesh, weight_partition_spec(rk))
        return spmd_mesh.make_sharding(self.mesh_for_phase(phase), phase_weight_spec(rk, self.parallel_plan.mode_cfg, phase))

    def shard_weights(self, weights: Any, phase: str = "prefill") -> Dict[str, Any]:
        hit = self._weight_cache.get((id(weights), phase))
        if hit is not None and hit[0] is weights:
            return hit[1]
        oh = self._weight_cache.get((id(weights), "decode" if phase == "prefill" else "prefill"))
        osw = oh[1] if (oh is not None and oh[0] is weights) else None
        keys = weights.weight_keys() if type(weights) is KimiDeviceWeights else list(weights.keys())
        sh = {k: _retag_or_put(osw[k] if (osw is not None and k in osw) else weights[k], self.sharding_for_key(k, phase=phase), self._jax) for k in keys}
        self._weight_cache[(id(weights), phase)] = (weights, sh)
        return sh

    def ensure_pools_sharded(self, pools: Any, phase: str = "prefill") -> None:
        is_dev = type(pools) is KimiDevicePools
        if is_dev and pools._spmd_per_layer_state == (id(self), str(phase), int(pools._spmd_epoch)):
            return
        jax, jnp, mc = self._jax, self._jnp, self.parallel_plan.mode_cfg
        tp = int(mc.prefill_tp_size if phase == "prefill" else mc.decode_tp_size)
        prev_tp = int(pools._spmd_conv_packed_tp) if is_dev else int(self._ext_pool_conv_tp.get(id(pools), 1))
        if self._use_1d_mesh:
            rsh, csh, lsh = self.rec_sharding, self.conv_sharding, self.replicated
        else:
            p_specs = phase_pool_specs(mc, phase, self.gdn_layout)
            pm = self.mesh_for_phase(phase)
            rsh = spmd_mesh.make_sharding(pm, p_specs["rec"])
            csh = spmd_mesh.make_sharding(pm, p_specs["conv"])
            lsh = spmd_mesh.make_sharding(pm, p_specs["lat"])
        kda_avail = set(pools._recurrent) if is_dev else set(pools.binding.kda_state.layers)
        mla_avail = set(pools._latent) if is_dev else set(pools.binding.mla_latent.layers)
        for lyr in self.cfg.kda_layers:
            if lyr not in kda_avail:
                continue
            r, c = pools.recurrent(lyr), pools.conv(lyr)
            rr = _retag_or_put(r, rsh, jax)
            if rr is not r:
                pools.replace_recurrent(lyr, rr)
            if prev_tp != tp:
                c = unpack_conv_pool_tp_order(c, prev_tp, self.gdn_layout, xp=jnp) if prev_tp > 1 else c
                c = pack_conv_pool_tp_order(c, tp, self.gdn_layout, xp=jnp) if tp > 1 else c
                pools.replace_conv(lyr, jax.device_put(c, csh))
            else:
                rc = _retag_or_put(c, csh, jax)
                if rc is not c:
                    pools.replace_conv(lyr, rc)
        for lyr in self.cfg.full_attn_layers:
            if lyr in mla_avail:
                la = pools.latent(lyr)
                rl = _retag_or_put(la, lsh, jax)
                if rl is not la:
                    pools.replace_latent(lyr, rl)
        if is_dev:
            pools._spmd_conv_packed_tp = tp
            pools._spmd_per_layer_state = (id(self), str(phase), int(pools._spmd_epoch))
        else:
            self._ext_pool_conv_tp[id(pools)] = tp

    def warmup_whole_step(self, *, weights: Any, pools: Any, routes: Sequence[Any], **kw: Any) -> Dict[str, Any]:
        return warmup_whole_step(self, weights, pools, routes, **kw)

    def forward_trunk_device(self, **kw: Any) -> Tuple[Any, Optional[Any], Dict[str, Any]]:
        return run_whole_step_forward(engine=self, **kw)

    def forward_trunk(self, **kw: Any) -> Any:
        return self.forward_trunk_device(**kw)[0]
