# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next FP8 dense/MoE quantization, SPMD placement, and TP dense stack builders."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.runtime import pd_wire, spmd_mesh
from rtp_llm.tpu.worker.weights import peer_clone, spec_bind as sbind
from rtp_llm.tpu.worker.weights.peer_clone import SpmdScanWeightsPack

from . import tp_dense_sharding
from .batch_types import GdnLayerWeights, QsaIndexerWeights, QsaLayerWeights, _np

_REQUANT_CACHE: Dict[Any, Any] = {}


def reblock_moe_shard_to_per_channel(
    w_q: Any, w_scale: Optional[Any], *, jax: Any, lax: Any, jnp: Any, device: Any = None,
) -> Tuple[Any, Optional[Any]]:
    qa = jnp.asarray(w_q)
    if w_scale is None:
        return qa, None
    sa = jnp.asarray(w_scale)
    el, k, n = int(qa.shape[0]), int(qa.shape[1]), int(qa.shape[2])
    nb = int(sa.shape[1]) if sa.ndim == 4 else 1
    blk, raw_dev = k // max(1, nb), (device if device is not None else sbind.arr_single_device(qa))
    dev = spmd_mesh.ensure_local_device(jax, raw_dev) if raw_dev is not None else None
    if not (qa.dtype.kind in ("u", "i") or (nb > 1 and blk < 256 and k >= 256)):
        return qa, sa.astype(jnp.float32)

    def _run(wq: Any, ws: Any) -> Tuple[Any, Any]:
        qe = lax.bitcast_convert_type(wq, jnp.float8_e4m3fn) if wq.dtype.kind in ("u", "i") else wq
        if nb == 1 or blk >= 256 or k < 256:
            return qe, ws.astype(jnp.float32)
        wf = (qe.reshape(el, nb, blk, n).astype(jnp.float32) * ws.astype(jnp.float32)).reshape(el, k, n)
        sn = (jnp.maximum(jnp.max(jnp.abs(wf), axis=1, keepdims=True), jnp.float32(1e-12)) / jnp.float32(448.0)).astype(jnp.float32)
        return (wf / sn).astype(jnp.float8_e4m3fn), sn[:, None, :, :]

    fn = _REQUANT_CACHE.setdefault(("reblk", el, k, n, nb, str(qa.dtype), id(dev)), jax.jit(_run, device=dev) if dev is not None else jax.jit(_run))
    if dev is not None:
        qa_in = qa if sbind.arr_single_device(qa) == dev else jax.device_put(qa, dev)
        sa_in = sa if sbind.arr_single_device(sa) == dev else jax.device_put(sa, dev)
        return fn(qa_in, sa_in)
    return fn(qa, sa)


def quantize_2d_fp8(w_2d: Any, *, jax: Any, jnp: Any, device: Any = None) -> Optional[Tuple[Any, Any]]:
    a = jnp.asarray(w_2d)
    if a.ndim != 2:
        return None
    no, ni = int(a.shape[0]), int(a.shape[1])
    if min(no, ni) < 256 or no % 128 or ni % 128:
        return None
    dev = spmd_mesh.ensure_local_device(jax, device) if device is not None else None

    def _q(w: Any) -> Tuple[Any, Any]:
        wf = jnp.asarray(w, jnp.float32)
        sc = (jnp.maximum(jnp.max(jnp.abs(wf), axis=1, keepdims=True), jnp.float32(1e-12)) / jnp.float32(448.0)).astype(jnp.float32)
        return (wf / sc).astype(jnp.float8_e4m3fn), sc.reshape(no)

    fn = _REQUANT_CACHE.setdefault(("q2d", no, ni, str(a.dtype), id(dev)), jax.jit(_q, device=dev) if dev is not None else jax.jit(_q))
    if dev is not None and spmd_mesh.is_fully_addressable(a):
        a = jax.device_put(a, dev)
    return fn(a)


def _quant_pair_2d_fp8(
    wa: Any, wb: Any, *, jax: Any, jnp: Any, device: Any = None,
) -> Optional[Tuple[Any, ...]]:
    aa, ab = jnp.asarray(wa), jnp.asarray(wb)
    if aa.ndim != 2 or ab.ndim != 2:
        return None
    no_a, ni_a, no_b, ni_b = int(aa.shape[0]), int(aa.shape[1]), int(ab.shape[0]), int(ab.shape[1])
    if min(no_a, ni_a, no_b, ni_b) < 256 or no_a % 128 or ni_a % 128 or no_b % 128 or ni_b % 128:
        return None
    dev = spmd_mesh.ensure_local_device(jax, device) if device is not None else None

    def _qpair(a_in: Any, b_in: Any) -> Tuple[Any, ...]:
        wfa = jnp.asarray(a_in, jnp.float32)
        sca = (jnp.maximum(jnp.max(jnp.abs(wfa), axis=1, keepdims=True), jnp.float32(1e-12)) / jnp.float32(448.0)).astype(jnp.float32)
        qa = (wfa / sca).astype(jnp.float8_e4m3fn)
        wfb = jnp.asarray(b_in, jnp.float32)
        scb = (jnp.maximum(jnp.max(jnp.abs(wfb), axis=1, keepdims=True), jnp.float32(1e-12)) / jnp.float32(448.0)).astype(jnp.float32)
        qb = (wfb / scb).astype(jnp.float8_e4m3fn)
        return qa, sca.reshape(no_a), qb, scb.reshape(no_b), qa.T, qb.T

    fn = _REQUANT_CACHE.setdefault(
        ("q2dp", no_a, ni_a, str(aa.dtype), no_b, ni_b, str(ab.dtype), id(dev)),
        jax.jit(_qpair, device=dev) if dev is not None else jax.jit(_qpair),
    )
    if dev is not None:
        if spmd_mesh.is_fully_addressable(aa) and sbind.arr_single_device(aa) != dev:
            aa = jax.device_put(aa, dev)
        if spmd_mesh.is_fully_addressable(ab) and sbind.arr_single_device(ab) != dev:
            ab = jax.device_put(ab, dev)
    return fn(aa, ab)


def place_repl(leaf: Any, devs: Sequence[Any], sh: Any, jax: Any, jnp: Any) -> Any:
    del devs, jnp
    if type(leaf) is _np().ndarray:
        return spmd_mesh.put_host_array_to_global_sharding(jax, leaf, tuple(leaf.shape), sh)
    if not spmd_mesh.is_fully_addressable(leaf):
        if pd_wire.arr_sharding(leaf) == sh:
            return leaf
        return spmd_mesh.put_host_array_to_global_sharding(jax, spmd_mesh.to_host_np(jax, leaf), tuple(leaf.shape), sh)
    src_d = sbind.arr_single_device(leaf)
    return jax.make_array_from_single_device_arrays(
        tuple(leaf.shape), sh, [leaf if d == src_d else jax.device_put(leaf, d) for d in sh.addressable_devices]
    )


def stack_mesh(arrs: Sequence[Any], sh: Any, jax: Any, jnp: Any, cache: Dict[Any, Any]) -> Any:
    key = (len(arrs), tuple(arrs[0].shape), arrs[0].dtype, repr(sh.spec), id(sh.mesh))
    return cache.setdefault(key, jax.jit(lambda *xs: jnp.stack(xs, axis=0), out_shardings=sh))(*arrs)


def place_group(
    gflats: Sequence[Sequence[Any]], ep_set: set, ep_pairs: Tuple[Tuple[int, int], ...], *,
    cp_sz: int, tp_sz: int, ep_sz: int, e_l: int, devs: Sequence[Any], ep_sh: Any, repl_sh: Any,
    stk_ep: Any, jax: Any, lax: Any, jnp: Any, scache: Dict[Any, Any], reblock: bool,
    nvfp4_tpu: bool = False, preset: Optional[Mapping[int, Any]] = None,
) -> Tuple[Any, ...]:
    np = _np()
    if not gflats:
        return ()
    ep_on = ep_sz > 1
    pmap = dict(ep_pairs) if ep_on else {}
    s2q = {s: q for q, s in ep_pairs} if ep_on else {}
    nv4_qset = {q for q, _ in ep_pairs} if (nvfp4_tpu and not ep_on) else set()
    pmap_pre = dict(preset) if preset else {}
    out: list[Any] = [None] * len(gflats[0])
    mk_d = lambda sh, tz: jax.jit(lambda dst, sl, ix: lax.dynamic_update_slice(dst, sl[None, None, None, ...], (ix, 0, 0) + tz), donate_argnums=(0,), out_shardings=sh)
    rank_by_id = {spmd_mesh.device_id(d, i): i for i, d in enumerate(devs)}

    def _pack_nv4_dev(x: Any, dev: Any = None) -> Any:
        from rtp_llm.tpu.worker.kernels.nvfp4_moe.quantize import pack_nvfp4_to_tpu_rhs

        key = ("nv4_rhs", tuple(x.shape), str(x.dtype), id(dev) if dev is not None else -1)
        fn = _REQUANT_CACHE[key] if key in _REQUANT_CACHE else None
        if fn is None:
            _run = lambda arr: pack_nvfp4_to_tpu_rhs(arr, allow_native_fp4=True)
            fn = jax.jit(_run, device=dev) if dev is not None else jax.jit(_run)
            _REQUANT_CACHE[key] = fn
        return fn(x)

    for k in range(len(out)):
        if k in pmap_pre:
            out[k] = pmap_pre[k]
            continue
        if k in s2q:
            continue
        if ep_on and k in pmap:
            si, qls, sls = pmap[k], [f[k] for f in gflats], [f[pmap[k]] for f in gflats]
            if len(devs) == ep_sz:
                addr = list(stk_ep.addressable_devices)
                loc_pairs = [(d, rank_by_id[did] if (did := spmd_mesh.device_id(d, idx)) in rank_by_id else idx) for idx, d in enumerate(addr)]
                rsh = [jax.sharding.SingleDeviceSharding(d) for d, _ in loc_pairs]
                n_loc, qbs, sbs = len(loc_pairs), None, None
                qd, sd = [], []
                ix_devs = [[jax.device_put(np.int32(li), dev) for dev, _ in loc_pairs] for li in range(len(qls))]
                for li, (lq, ls) in enumerate(zip(qls, sls)):
                    for loc_i, (dev, r) in enumerate(loc_pairs):
                        sq = jax.device_put(lq[r * e_l : (r + 1) * e_l], dev)
                        ss = jax.device_put(ls[r * e_l : (r + 1) * e_l], dev)
                        if nvfp4_tpu:
                            sq = _pack_nv4_dev(sq, dev)
                        elif reblock:
                            sq, ss = reblock_moe_shard_to_per_channel(sq, ss, jax=jax, lax=lax, jnp=jnp, device=dev)
                        if qbs is None:
                            qbs = [jax.jit(lambda sh=(len(qls), 1, 1) + tuple(sq.shape), dt=sq.dtype: jnp.zeros(sh, dt), out_shardings=rsh[rr])() for rr in range(n_loc)]
                            sbs = [jax.jit(lambda sh=(len(sls), 1, 1) + tuple(ss.shape), dt=ss.dtype: jnp.zeros(sh, dt), out_shardings=rsh[rr])() for rr in range(n_loc)]
                            qd = [mk_d(rsh[rr], (0,) * sq.ndim) for rr in range(n_loc)]
                            sd = [mk_d(rsh[rr], (0,) * ss.ndim) for rr in range(n_loc)]
                        ixd = ix_devs[li][loc_i]
                        qbs[loc_i], sbs[loc_i] = qd[loc_i](qbs[loc_i], sq, ixd), sd[loc_i](sbs[loc_i], ss, ixd)
                assert qbs is not None and sbs is not None
                sbind.block_ready_tree((qbs, sbs))
                out[k] = jax.make_array_from_single_device_arrays((len(qls), cp_sz, tp_sz) + tuple(qbs[0].shape[3:]), stk_ep, qbs)
                out[si] = jax.make_array_from_single_device_arrays((len(sls), cp_sz, tp_sz) + tuple(sbs[0].shape[3:]), stk_ep, sbs)
            else:
                pairs = []
                for lq, ls in zip(qls, sls):
                    aq, as_ = jnp.asarray(lq), jnp.asarray(ls)
                    if nvfp4_tpu:
                        aq = _pack_nv4_dev(aq)
                    elif reblock:
                        aq, as_ = reblock_moe_shard_to_per_channel(aq, as_, jax=jax, lax=lax, jnp=jnp)
                    pairs.append((aq, as_))
                out[k] = stack_mesh([spmd_mesh.put_host_array_to_global_sharding(jax, a.reshape((cp_sz, tp_sz, e_l) + tuple(a.shape[1:])), (cp_sz, tp_sz, e_l) + tuple(a.shape[1:]), ep_sh) for a, _ in pairs], stk_ep, jax, jnp, scache)
                out[si] = stack_mesh([spmd_mesh.put_host_array_to_global_sharding(jax, b.reshape((cp_sz, tp_sz, e_l) + tuple(b.shape[1:])), (cp_sz, tp_sz, e_l) + tuple(b.shape[1:]), ep_sh) for _, b in pairs], stk_ep, jax, jnp, scache)
        elif ep_on and k in ep_set:
            out[k] = stack_mesh([spmd_mesh.put_host_array_to_global_sharding(jax, jnp.asarray(f[k]).reshape((cp_sz, tp_sz, e_l) + tuple(f[k].shape[1:])), (cp_sz, tp_sz, e_l) + tuple(f[k].shape[1:]), ep_sh) for f in gflats], stk_ep, jax, jnp, scache)
        elif k in nv4_qset:
            out[k] = stack_mesh([place_repl(_pack_nv4_dev(jnp.asarray(f[k])), devs, repl_sh, jax, jnp) for f in gflats], repl_sh, jax, jnp, scache)
        else:
            out[k] = stack_mesh([place_repl(f[k], devs, repl_sh, jax, jnp) for f in gflats], repl_sh, jax, jnp, scache)
    return tuple(out)


def build_fp8_dense(
    layers: Sequence[Any], devs: Sequence[Any], repl_sh: Any, scache: Dict[Any, Any], jax: Any, jnp: Any,
) -> Tuple[Tuple[Any, ...], Tuple[Any, ...], Tuple[Any, ...]]:
    cl, gl, ql = ([[] for _ in range(6)] for _ in range(3))

    def _add(dst: list[list[Any]], wa: Any, wb: Any, dev: Any) -> bool:
        ldev = spmd_mesh.ensure_local_device(jax, dev) if dev is not None else None
        pair = _quant_pair_2d_fp8(wa, wb, jax=jax, jnp=jnp, device=ldev)
        if pair is None:
            return False
        for i, arr in enumerate(pair):
            dst[i].append(place_repl(arr, devs, repl_sh, jax, jnp))
        return True

    for lw in layers:
        if not _add(cl, jnp.concatenate([jnp.asarray(lw.moe_w.shared[0]), jnp.asarray(lw.moe_w.shared[1])], 0), lw.moe_w.shared[2], lw.device):
            return (), (), ()
        if lw.gdn is not None:
            w_qz = lw.gdn.in_proj_qkvz if lw.gdn.in_proj_qkvz is not None else jnp.concatenate([jnp.asarray(lw.gdn.in_proj_qkv), jnp.asarray(lw.gdn.in_proj_z)], 0)
            if not _add(gl, w_qz, lw.gdn.out_proj, lw.device):
                return (), (), ()
        if lw.qsa is not None:
            w_qi = lw.qsa.qkv_idx_proj if lw.qsa.qkv_idx_proj is not None else jnp.concatenate([jnp.asarray(lw.qsa.q_proj), jnp.asarray(lw.qsa.k_proj), jnp.asarray(lw.qsa.v_proj), jnp.asarray(lw.qsa.indexer.index_qk_proj)], 0)
            if not _add(ql, w_qi, lw.qsa.o_proj, lw.device):
                return (), (), ()
    stk = lambda ls: tuple(stack_mesh(x, repl_sh, jax, jnp, scache) for x in ls) if ls[0] else ()
    return stk(cl), stk(gl), stk(ql)


def build_tp_dense_scan_pack(
    cfg: Any, layers: Sequence[Any], mixer: Any, *,
    flatten_fn: Callable[[Any], Tuple[Tuple[Any, ...], Callable[[Sequence[Any]], Any]]],
    make_bound_fn: Callable[..., Any],
    jax: Any, lax: Any, jnp: Any, mesh: Any, cp_sz: int, tp_sz: int, ep_sz: int,
    P: Any, ep_axes: Tuple[Any, ...], dense_fp8: bool, devs: Sequence[Any], dev_key: Tuple[Any, ...],
    is_tpu: bool, is_nvfp4: bool,
) -> SpmdScanWeightsPack:
    scache: Dict[Any, Any] = {}
    tp_pack = tp_dense_sharding.build_tp_fp8_dense_stacks(
        layers, mesh, P, tp_sz, jax, jnp, scache, cfg=cfg, dense_fp8=(is_tpu and dense_fp8),
    )
    e_l = int(cfg.num_experts) // max(1, int(ep_sz))
    repl_sh = jax.sharding.NamedSharding(mesh, P())
    ep_sh = jax.sharding.NamedSharding(mesh, P(*ep_axes))
    stk_ep = jax.sharding.NamedSharding(mesh, P(None, *ep_axes))
    cf_l, gf_l, qf_l, pf_l = [], [], [], []
    c_rb = g_rb = q_rb = p_rb = None
    c_ep: Tuple[int, ...] = ()
    c_pairs: Tuple[Tuple[int, int], ...] = ()
    c_pre: Dict[int, Any] = {}
    g_pre: Dict[int, Any] = {}
    q_pre: Dict[int, Any] = {}
    c_sp_ov: Dict[int, Any] = {}
    g_sp_ov: Dict[int, Any] = {}
    q_sp_ov: Dict[int, Any] = {}
    is_gdn, has_ple, g_sl, q_sl, p_sl = [], [], [], [], []
    for li, lw in enumerate(layers):
        tl = tp_pack.tp_layers[li]
        db = make_bound_fn(lw, lax=lax, jnp=jnp)
        moe_tp = replace(lw.moe_w, shared=(tl.shared_gu_w, tl.shared_dn_w))
        cf, crb = flatten_fn((lw.attn_hc, lw.mlp_hc, moe_tp, db))
        cf_l.append(cf)
        if c_rb is None:
            c_rb = crb
            pr = [
                (next((j for j, x in enumerate(cf) if x is qc), -1) if qc is not None else -1,
                 next((j for j, x in enumerate(cf) if x is sc), -1) if sc is not None else -1)
                for qc, sc in ((db.w13_q, db.w13_scale), (db.w2_q, db.w2_scale))
            ]
            c_ep = tuple(i for ab in pr for i in ab if i >= 0)
            c_pairs = tuple((q, s) for q, s in pr if q >= 0 and s >= 0)
            gu_i = next(j for j, x in enumerate(cf) if x is tl.shared_gu_w)
            dn_i = next(j for j, x in enumerate(cf) if x is tl.shared_dn_w)
            c_pre = {gu_i: tp_pack.shared_gu_stack, dn_i: tp_pack.shared_dn_stack}
            c_sp_ov = {gu_i: tp_pack.shared_specs[0], dn_i: tp_pack.shared_specs[1]}
        if lw.gdn is not None:
            g = lw.gdn
            g_tp = GdnLayerWeights(
                in_proj_qkv=None, in_proj_z=None, in_proj_a=None, in_proj_b=None,
                out_proj=tl.gdn_o_w, conv1d=g.conv1d, A_log=g.A_log, dt_bias=g.dt_bias, norm=g.norm,
                in_proj_qkvz=tl.gdn_qkvz_w, in_proj_ba=tl.gdn_ba_w,
            )
            gf, grb = flatten_fn(g_tp)
            if g_rb is None:
                g_rb = grb
                qz_i = next(j for j, x in enumerate(gf) if x is tl.gdn_qkvz_w)
                ba_i = next(j for j, x in enumerate(gf) if x is tl.gdn_ba_w)
                go_i = next(j for j, x in enumerate(gf) if x is tl.gdn_o_w)
                g_pre = {qz_i: tp_pack.gdn_qkvz_stack, ba_i: tp_pack.gdn_ba_stack, go_i: tp_pack.gdn_o_stack}
                g_sp_ov = {qz_i: tp_pack.gdn_specs[0], ba_i: tp_pack.gdn_specs[1], go_i: tp_pack.gdn_specs[2]}
            g_sl.append(len(gf_l))
            q_sl.append(0)
            gf_l.append(gf)
            is_gdn.append(True)
        else:
            q = lw.qsa
            idx_tp = QsaIndexerWeights(index_qk_proj=None, q_layernorm=q.indexer.q_layernorm, k_layernorm=q.indexer.k_layernorm)
            q_tp = QsaLayerWeights(
                q_proj=tl.qsa_q_w, k_proj=None, v_proj=None, o_proj=tl.qsa_o_w,
                q_norm=q.q_norm, k_norm=q.k_norm, indexer=idx_tp, qkv_idx_proj=tl.qsa_kvi_w,
            )
            qf, qrb = flatten_fn(q_tp)
            if q_rb is None:
                q_rb = qrb
                qq_i = next(j for j, x in enumerate(qf) if x is tl.qsa_q_w)
                qk_i = next(j for j, x in enumerate(qf) if x is tl.qsa_kvi_w)
                qo_i = next(j for j, x in enumerate(qf) if x is tl.qsa_o_w)
                q_pre = {qq_i: tp_pack.qsa_q_stack, qk_i: tp_pack.qsa_kvi_stack, qo_i: tp_pack.qsa_o_stack}
                q_sp_ov = {qq_i: tp_pack.qsa_specs[0], qk_i: tp_pack.qsa_specs[1], qo_i: tp_pack.qsa_specs[2]}
            g_sl.append(0)
            q_sl.append(len(qf_l))
            qf_l.append(qf)
            is_gdn.append(False)
        if lw.ple is not None:
            pf, prb = flatten_fn(lw.ple)
            p_rb = p_rb or prb
            p_sl.append(len(pf_l))
            pf_l.append(pf)
            has_ple.append(True)
        else:
            p_sl.append(0)
            has_ple.append(False)
    c_ep_set = set(c_ep) if ep_sz > 1 else set()
    kw = dict(cp_sz=cp_sz, tp_sz=tp_sz, ep_sz=ep_sz, e_l=e_l, devs=devs, ep_sh=ep_sh, repl_sh=repl_sh, stk_ep=stk_ep, jax=jax, lax=lax, jnp=jnp, scache=scache)
    c_st = place_group(cf_l, c_ep_set, c_pairs, reblock=(is_tpu and not is_nvfp4), nvfp4_tpu=(is_tpu and is_nvfp4), preset=c_pre, **kw)
    g_st = place_group(gf_l, set(), (), reblock=False, preset=g_pre, **kw)
    q_st = place_group(qf_l, set(), (), reblock=False, preset=q_pre, **kw)
    p_st = place_group(pf_l, set(), (), reblock=False, **kw)
    m_raw, m_rb = flatten_fn(mixer)
    m_fl = tuple(place_repl(x, devs, repl_sh, jax, jnp) for x in m_raw)
    c_specs = tuple(c_sp_ov[k] if k in c_sp_ov else (P(None, *ep_axes) if (ep_sz > 1 and k in c_ep_set) else P()) for k in range(len(c_st)))
    g_specs = tuple(g_sp_ov[k] if k in g_sp_ov else P() for k in range(len(g_st)))
    q_specs = tuple(q_sp_ov[k] if k in q_sp_ov else P() for k in range(len(q_st)))
    fp8_c, fp8_g, fp8_q = tp_pack.fp8_c_stack, tp_pack.fp8_g_stack, tp_pack.fp8_q_stack
    return SpmdScanWeightsPack(
        dev_key=dev_key, ep_sz=int(ep_sz), tp_sz=int(tp_sz), pre_stacked=True,
        c_stack=c_st, c_ep_set=tuple(sorted(c_ep_set)), c_rb=c_rb, c_specs=c_specs,
        g_stack=g_st, g_rb=g_rb, g_specs=g_specs,
        q_stack=q_st, q_rb=q_rb, q_specs=q_specs,
        p_stack=p_st, p_rb=p_rb, p_specs=(P(),) * len(p_st),
        fp8_active=bool(fp8_c or fp8_g or fp8_q),
        fp8_c_stack=fp8_c, fp8_c_specs=tp_pack.fp8_c_specs,
        fp8_g_stack=fp8_g, fp8_g_specs=tp_pack.fp8_g_specs,
        fp8_q_stack=fp8_q, fp8_q_specs=tp_pack.fp8_q_specs,
        m_flat=m_fl, m_rb=m_rb, m_specs=(P(),) * len(m_fl),
        is_gdn=tuple(is_gdn), has_ple=tuple(has_ple),
        g_slots=tuple(g_sl), q_slots=tuple(q_sl), p_slots=tuple(p_sl),
        n_gdn=len(gf_l), n_qsa=len(qf_l), n_ple=len(pf_l),
    )


def rewrap_scan_pack(
    cache: SpmdScanWeightsPack, mesh: Any, P: Any, ep_spec: Any, jax: Any, expected_ep: int, expected_tp: int,
) -> Optional[SpmdScanWeightsPack]:
    devs = tuple(spmd_mesh.device_id(d, i) for i, d in enumerate(mesh.devices.flat))
    if (
        type(cache) is not SpmdScanWeightsPack or not cache.pre_stacked or not cache.c_stack
        or cache.dev_key != devs or int(cache.ep_sz) != int(expected_ep) or int(cache.tp_sz) != int(expected_tp)
    ):
        return None
    sh_rep = jax.sharding.NamedSharding(mesh, P())
    ep_set = set(cache.c_ep_set)

    def _rw_spec(a: Any, sp: Any) -> Any:
        tsh = jax.sharding.NamedSharding(mesh, sp) if (sp is not None and tuple(sp) != ()) else sh_rep
        addr = list(tsh.addressable_devices)
        aids = [spmd_mesh.device_id(d, i) for i, d in enumerate(addr)]
        by_id = {spmd_mesh.device_id(s.device, k): s.data for k, s in enumerate(a.addressable_shards)}
        return jax.make_array_from_single_device_arrays(tuple(a.shape), tsh, [by_id[did] for did in aids])

    c_specs = tuple(ep_spec if (expected_ep > 1 and k in ep_set) else cache.c_specs[k] for k in range(len(cache.c_stack)))
    c_st = tuple(_rw_spec(a, sp) for a, sp in zip(cache.c_stack, c_specs))
    return replace(
        cache,
        c_stack=c_st,
        c_specs=c_specs,
        g_stack=tuple(_rw_spec(a, sp) for a, sp in zip(cache.g_stack, cache.g_specs)),
        q_stack=tuple(_rw_spec(a, sp) for a, sp in zip(cache.q_stack, cache.q_specs)),
        p_stack=tuple(_rw_spec(a, sp) for a, sp in zip(cache.p_stack, cache.p_specs)),
        fp8_c_stack=tuple(_rw_spec(a, sp) for a, sp in zip(cache.fp8_c_stack, cache.fp8_c_specs)),
        fp8_g_stack=tuple(_rw_spec(a, sp) for a, sp in zip(cache.fp8_g_stack, cache.fp8_g_specs)),
        fp8_q_stack=tuple(_rw_spec(a, sp) for a, sp in zip(cache.fp8_q_stack, cache.fp8_q_specs)),
        m_flat=tuple(_rw_spec(a, sp) for a, sp in zip(cache.m_flat, cache.m_specs)),
        embed_bf16=(_rw_spec(cache.embed_bf16, P()) if cache.embed_bf16 is not None else None),
    )


__all__ = [
    "build_fp8_dense",
    "build_tp_dense_scan_pack",
    "place_group",
    "place_repl",
    "quantize_2d_fp8",
    "reblock_moe_shard_to_per_channel",
    "rewrap_scan_pack",
    "stack_mesh",
]
