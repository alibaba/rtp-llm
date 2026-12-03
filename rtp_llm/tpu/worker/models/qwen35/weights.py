# -*- coding: utf-8 -*-
"""Qwen3.5 SPMD stage weight loading, FP8/block512 requantization, and MTP weight helpers."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.base import linear as mod_linear
from rtp_llm.tpu.worker.runtime import pd_wire as rt_pd, spmd_mesh as rt_mesh
from rtp_llm.tpu.worker.weights import (
    pp_stage_slice as w_pp,
    quant_bind as w_qb,
    remote_cache as w_rc,
    safetensors_io as w_stio,
    spec_bind as w_sb,
)
from rtp_llm.tpu.worker.models.qwen35.config import (
    LAYER_LINEAR,
    Qwen35Config,
    build_qwen35_shard_plan,
    is_fp8_checkpoint,
    rpa_kv_cache_shape,
    slice_tensor_for_rank,
)

_WEIGHTS_JIT_CACHE_MAX = 128
_DENSE_REQ_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_BF16_DEQ_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_TP_MAT_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}
_EXP_REQ_JIT_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _cache_jit(cache: Dict[Tuple[Any, ...], Any], key: Tuple[Any, ...], fn: Any) -> Any:
    if len(cache) >= _WEIGHTS_JIT_CACHE_MAX:
        cache.pop(next(iter(cache)))
    cache[key] = fn
    return fn


def _jax_blockwise_dequant_bf16(w_arr: Any, s_arr: Any, lax: Any, jnp: Any, *, br: int = 128, bc: int = 128) -> Any:
    wf = lax.bitcast_convert_type(w_arr, jnp.float8_e4m3fn) if w_arr.dtype == jnp.uint8 else w_arr
    sf = lax.bitcast_convert_type(s_arr, jnp.bfloat16).astype(jnp.float32) if s_arr.dtype == jnp.uint16 else s_arr.astype(jnp.float32)
    rows, cols = int(wf.shape[-2]), int(wf.shape[-1])
    sr, sc = (rows + br - 1) // br, (cols + bc - 1) // bc
    pr, pc = sr * br - rows, sc * bc - cols
    wf32 = wf.astype(jnp.float32)
    if pr or pc:
        wf32 = jnp.pad(wf32, (*[(0, 0)] * (wf32.ndim - 2), (0, pr), (0, pc)))
    lead = wf32.shape[:-2]
    out = (wf32.reshape(*lead, sr, br, sc, bc) * sf.reshape(*lead, sr, 1, sc, 1)).reshape(*lead, sr * br, sc * bc)
    return out[..., :rows, :cols].astype(jnp.bfloat16)


def requant_experts_block512_device(
    w_q: Any,
    s_f32: Any,
    jnp: Any,
    *,
    block_size: Optional[int] = None,
) -> Tuple[Any, Any]:
    import jax.lax as lax
    from rtp_llm.tpu.worker.quant import fp8 as qfp8

    e, k, n = int(w_q.shape[0]), int(w_q.shape[1]), int(w_q.shape[2])
    wf = lax.bitcast_convert_type(w_q, jnp.float8_e4m3fn).astype(jnp.float32) if w_q.dtype.kind in ("u", "i") else w_q.astype(jnp.float32)
    sf = jnp.asarray(s_f32, jnp.float32)
    if sf.ndim == 3:
        sk, sn = int(sf.shape[1]), int(sf.shape[2])
        wf = wf * jnp.repeat(jnp.repeat(sf, (k + sk - 1) // sk, axis=1)[:, :k, :], (n + sn - 1) // sn, axis=2)[:, :, :n]
    blk = int(block_size) if block_size is not None else k
    g = max(1, k // blk) if (k % max(1, k // blk) == 0) else 1
    wb = wf.reshape(e, g, k // g, n)
    am = jnp.max(jnp.abs(wb), axis=2, keepdims=True)
    sc = jnp.where(am == 0.0, jnp.float32(1.0), am / jnp.float32(qfp8.E4M3_MAX))
    wq = jnp.clip(wb / sc, -float(qfp8.E4M3_MAX), float(qfp8.E4M3_MAX)).astype(jnp.float8_e4m3fn).reshape(e, k, n)
    return wq, sc.reshape(e, g, 1, n).astype(jnp.float32)


def requant_dense_to_fp8_pc(w_np: Any, sc_np: Optional[Any], jax: Any, jnp: Any, lax: Any, dev: Any) -> Tuple[Any, Any]:
    w_arr = jax.device_put(w_np, dev)
    if sc_np is not None:
        s_in = sc_np if rt_pd.is_jax_array(sc_np) else jnp.asarray(sc_np, jnp.float32)
        s_arr = jax.device_put(s_in, dev)
        ck = ("dense_sc", id(jax), id(dev), tuple(int(d) for d in w_arr.shape), str(w_arr.dtype), tuple(int(d) for d in s_arr.shape), str(s_arr.dtype))
        fn = _DENSE_REQ_JIT_CACHE[ck] if ck in _DENSE_REQ_JIT_CACHE else None
        if fn is None:
            def _body_sc(w: Any, s: Any) -> Tuple[Any, Any]:
                w_bf = _jax_blockwise_dequant_bf16(w, s, lax, jnp)
                wq, ws = mod_linear.requant_2d_fp8(w_bf, jnp=jnp)
                return wq.T, ws

            fn = _cache_jit(_DENSE_REQ_JIT_CACHE, ck, jax.jit(_body_sc))
        return fn(w_arr, s_arr)
    ck = ("dense_bf", id(jax), id(dev), tuple(int(d) for d in w_arr.shape), str(w_arr.dtype))
    fn = _DENSE_REQ_JIT_CACHE[ck] if ck in _DENSE_REQ_JIT_CACHE else None
    if fn is None:
        def _body_bf(w: Any) -> Tuple[Any, Any]:
            wq, ws = mod_linear.requant_2d_fp8(w.astype(jnp.bfloat16), jnp=jnp)
            return wq.T, ws

        fn = _cache_jit(_DENSE_REQ_JIT_CACHE, ck, jax.jit(_body_bf))
    return fn(w_arr)


class Qwen35LayerWeights(NamedTuple):
    ln1: Any = None
    ln2: Any = None
    qkv_w: Any = None
    qkv_s: Any = None
    z_w: Any = None
    z_s: Any = None
    a_w: Any = None
    a_s: Any = None
    b_w: Any = None
    b_s: Any = None
    out_w: Any = None
    out_s: Any = None
    conv1d: Any = None
    A_log: Any = None
    dt_bias: Any = None
    gdn_norm: Any = None
    q_w: Any = None
    q_s: Any = None
    k_w: Any = None
    k_s: Any = None
    v_w: Any = None
    v_s: Any = None
    o_w: Any = None
    o_s: Any = None
    q_norm: Any = None
    k_norm: Any = None
    gate_t: Any = None
    w13: Any = None
    s13: Any = None
    w2: Any = None
    s2: Any = None
    shared_gate_raw_t: Any = None
    w_sgu: Any = None
    s_sgu: Any = None
    w_sd: Any = None
    s_sd: Any = None
    w_dgu: Any = None
    s_dgu: Any = None
    w_dd: Any = None
    s_dd: Any = None


@dataclass
class SpmdStageWeights:
    cfg: Qwen35Config
    stage: w_pp.StageSelection
    mode_cfg: Any
    stage_devices: List[Any]
    prefill_mesh: Any
    decode_mesh: Any
    is_fp8: bool
    gmm_rhs_pre: bool
    embed: Any
    final_norm: Any
    lm_head: Any
    layers: List[Qwen35LayerWeights]
    layer_kinds: Tuple[str, ...]
    sb_weights_tree: Any = None
    _views: Optional[Dict[Any, Any]] = None

    def _alias_for(self, mesh: Any, obj: Any) -> Any:
        if mesh is self.prefill_mesh or str(mesh.axis_names) == str(self.prefill_mesh.axis_names):
            return obj
        jax, _, _ = w_sb.require_worker_jax()
        from jax.sharding import NamedSharding, PartitionSpec as P

        def _remap(x: Any) -> Any:
            if rt_pd.is_jax_array(x) and x.ndim > 0:
                sp = x.sharding.spec if type(x.sharding) is NamedSharding else P()
                return rt_mesh.zero_copy_mesh_alias(x, mesh, tuple(w_qb.swap_cp_to_dp_spec(sp, P)))
            return x

        return jax.tree_util.tree_map(_remap, obj)

    def stable_view(self, *, is_prefill: bool, stage_entry: bool, compute_logits: bool) -> Tuple[Tuple[Any, Any, Any, Any, Any], Any]:
        if self._views is None:
            self._views = {}
        vk = (bool(is_prefill), bool(stage_entry), bool(compute_logits))
        if vk in self._views:
            return self._views[vk]
        mesh = self.prefill_mesh if is_prefill else self.decode_mesh
        emb = None if stage_entry or not self.stage.is_first_stage else self._alias_for(mesh, self.embed)
        fn = None if not self.stage.is_last_stage else self._alias_for(mesh, self.final_norm)
        lm = None if (not compute_logits or not self.stage.is_last_stage) else self._alias_for(mesh, self.lm_head)
        layers_v = tuple(self._alias_for(mesh, l) for l in self.layers)
        self._views[vk] = ((emb, layers_v, (fn, lm), fn, lm), mesh)
        return self._views[vk]


def _put(arr: Any, mesh: Any, spec: Any, jax: Any) -> Any:
    from jax.sharding import NamedSharding

    sh = NamedSharding(mesh, spec)
    if rt_mesh._is_host_array(arr):
        return rt_mesh.put_host_array_to_global_sharding(jax, arr, arr.shape, sh)
    return jax.device_put(arr, sh)


def _deq_np(src: Any, key: str, buf: Mapping[str, Any]) -> Any:
    import numpy as np

    w, sc = w_qb.load_raw_linear(src, key, buf)
    return w_qb.dequant_fp8_blockwise_np(w, sc) if sc is not None else np.asarray(w, np.float32)


def _load_bf16_mat(
    src: Any, key: str, buf: Mapping[str, Any], dev0: Any, mesh: Any, jax: Any, jnp: Any, tr: bool = False
) -> Any:
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P

    r, s = w_qb.load_raw_linear(src, key, buf)
    sh = NamedSharding(mesh, P())
    if s is not None:
        import jax.lax as lax

        del dev0
        r_d = _put(r, mesh, P(), jax)
        s_d = _put(np.asarray(s, np.float32), mesh, P(), jax)
        ck = ("bf16_deq", id(jax), id(mesh), tuple(int(d) for d in r_d.shape), str(r_d.dtype), tuple(int(d) for d in s_d.shape), bool(tr))
        fn = _BF16_DEQ_JIT_CACHE[ck] if ck in _BF16_DEQ_JIT_CACHE else None
        if fn is None:
            def _deq_body(w: Any, sc: Any) -> Any:
                out = _jax_blockwise_dequant_bf16(w, sc, lax, jnp)
                return out.T if tr else out

            fn = _cache_jit(_BF16_DEQ_JIT_CACHE, ck, jax.jit(_deq_body, in_shardings=(sh, sh), out_shardings=sh))
        return fn(r_d, s_d)
    r_np = np.ascontiguousarray(r.T) if tr else r
    return rt_mesh.put_host_array_to_global_sharding(jax, r_np, r_np.shape, sh, dtype=jnp.bfloat16)


def _load_f32(
    src: Any, key: str, buf: Mapping[str, Any], mesh: Any, jax: Any, jnp: Any, spec: Any = None, tr: bool = False
) -> Any:
    del jnp
    import numpy as np
    from jax.sharding import PartitionSpec as P

    a = np.asarray(w_qb.load_raw_linear(src, key, buf)[0], np.float32)
    return _put(np.ascontiguousarray(a.T) if tr else a, mesh, P() if spec is None else spec, jax)


def _tp_reorder_spec(key: str, cfg: Qwen35Config, tp: int) -> Tuple[str, Any]:
    if "in_proj_qkv.weight" in key:
        return "qkv", (int(cfg.gdn_k_dim), int(cfg.gdn_value_dim))
    if "k_proj.weight" in key or "v_proj.weight" in key:
        plan = build_qwen35_shard_plan(cfg, tp)
        return "kv", (int(cfg.head_dim), tuple(plan[r].full_kv.local_head_range(r) for r in range(tp)))
    return "id", None


def _apply_tp_reorder_jax(w_nk: Any, mode: str, extra: Any, tp: int, jnp: Any) -> Any:
    if mode == "qkv":
        kd, vd = extra
        k0, k1 = kd // tp, vd // tp
        q_p = w_nk[:kd].reshape(tp, k0, int(w_nk.shape[1]))
        k_p = w_nk[kd : 2 * kd].reshape(tp, k0, int(w_nk.shape[1]))
        v_p = w_nk[2 * kd : 2 * kd + vd].reshape(tp, k1, int(w_nk.shape[1]))
        return jnp.concatenate([jnp.concatenate([q_p[r], k_p[r], v_p[r]], axis=0).T for r in range(tp)], axis=1)
    if mode == "kv":
        hd, ranges = extra
        return jnp.concatenate([w_nk[h0 * hd : h1 * hd].T for h0, h1 in ranges], axis=1)
    return w_nk.T


def _load_linear_mat(
    src: Any,
    key: str,
    buf: Mapping[str, Any],
    cfg: Qwen35Config,
    tp: int,
    is_fp8: bool,
    jax: Any,
    jnp: Any,
    lax: Any,
    mesh: Any,
    slice_dim: int = 0,
) -> Tuple[Any, Optional[Any]]:
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P

    raw_w, sc = w_qb.load_raw_linear(src, key, buf)
    dev0 = mesh.devices.flat[0]
    tp_ax = "tp" if tp > 1 and "tp" in mesh.axis_names else None
    if tp <= 1:
        if is_fp8:
            wq, ws = requant_dense_to_fp8_pc(raw_w, sc, jax, jnp, lax, dev0)
            return _put(wq, mesh, P(), jax), _put(ws, mesh, P(), jax)
        return _load_bf16_mat(src, key, buf, dev0, mesh, jax, jnp, tr=True), None

    sp_w = P(tp_ax, None) if slice_dim == 1 else P(None, tp_ax)
    sp_s = P() if slice_dim == 1 else P(tp_ax)
    sh_w, sh_s = NamedSharding(mesh, sp_w), NamedSharding(mesh, sp_s)
    if sc is None and not is_fp8:
        cat = np.concatenate([slice_tensor_for_rank(key, raw_w, cfg, tp, r).T for r in range(tp)], axis=(0 if slice_dim == 1 else 1))
        return rt_mesh.put_host_array_to_global_sharding(jax, np.ascontiguousarray(cat), cat.shape, sh_w, dtype=jnp.bfloat16), None

    mode, extra = _tp_reorder_spec(key, cfg, tp)
    sh_rep = NamedSharding(mesh, P())
    w_d = _put(raw_w, mesh, P(), jax)
    if sc is not None:
        s_d = _put(np.asarray(sc, np.float32), mesh, P(), jax)
        ck = (
            "tp_sc", id(jax), id(mesh), str(sp_w), str(sp_s),
            tuple(int(d) for d in w_d.shape), str(w_d.dtype), tuple(int(d) for d in s_d.shape),
            bool(is_fp8), mode, extra, tp,
        )
        fn = _TP_MAT_JIT_CACHE[ck] if ck in _TP_MAT_JIT_CACHE else None
        if fn is None:
            def _body_sc(w: Any, s: Any) -> Any:
                cat = _apply_tp_reorder_jax(_jax_blockwise_dequant_bf16(w, s, lax, jnp), mode, extra, tp, jnp)
                if is_fp8:
                    wq, ws = mod_linear.requant_2d_fp8(cat.T, jnp=jnp)
                    return wq.T, ws
                return cat

            fn = _cache_jit(_TP_MAT_JIT_CACHE, ck, jax.jit(_body_sc, in_shardings=(sh_rep, sh_rep), out_shardings=(sh_w, sh_s) if is_fp8 else sh_w))
        return fn(w_d, s_d) if is_fp8 else (fn(w_d, s_d), None)

    ck = ("tp_bf", id(jax), id(mesh), str(sp_w), str(sp_s), tuple(int(d) for d in w_d.shape), str(w_d.dtype), mode, extra, tp)
    fn = _TP_MAT_JIT_CACHE[ck] if ck in _TP_MAT_JIT_CACHE else None
    if fn is None:
        def _body_bf(w: Any) -> Tuple[Any, Any]:
            cat = _apply_tp_reorder_jax(w.astype(jnp.bfloat16), mode, extra, tp, jnp)
            wq, ws = mod_linear.requant_2d_fp8(cat.T, jnp=jnp)
            return wq.T, ws

        fn = _cache_jit(_TP_MAT_JIT_CACHE, ck, jax.jit(_body_bf, in_shardings=sh_rep, out_shardings=(sh_w, sh_s)))
    return fn(w_d)


def _load_swiglu_pair(
    src: Any,
    prefix: str,
    buf: Mapping[str, Any],
    cfg: Qwen35Config,
    tp: int,
    is_fp8: bool,
    jax: Any,
    jnp: Any,
    mesh: Any,
) -> Tuple[Any, Optional[Any], Any, Optional[Any]]:
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P

    tp_ax = "tp" if tp > 1 and "tp" in mesh.axis_names else None
    wg, wu, wd = (_deq_np(src, f"{prefix}.{k}_proj.weight", buf) for k in ("gate", "up", "down"))
    wgu = np.concatenate(
        [
            np.concatenate(
                [slice_tensor_for_rank("gate_proj.weight", wg, cfg, tp, r), slice_tensor_for_rank("up_proj.weight", wu, cfg, tp, r)],
                axis=0,
            ).T
            for r in range(tp)
        ],
        axis=1,
    )
    wdd = np.concatenate([slice_tensor_for_rank("down_proj.weight", wd, cfg, tp, r).T for r in range(tp)], axis=0)
    sp_gu, sp_sgu, sp_dd, sp_sdd = P(None, tp_ax), P(tp_ax), P(tp_ax, None), P()
    if is_fp8:
        sh_gu, sh_sgu = NamedSharding(mesh, sp_gu), NamedSharding(mesh, sp_sgu)
        sh_dd, sh_sdd = NamedSharding(mesh, sp_dd), NamedSharding(mesh, sp_sdd)
        sh_rep = NamedSharding(mesh, P())
        wgu_d = _put(np.asarray(wgu, np.float32), mesh, P(), jax)
        wdd_d = _put(np.asarray(wdd, np.float32), mesh, P(), jax)
        ck = ("swiglu_fp8", id(jax), id(mesh), tp_ax, tuple(int(d) for d in wgu.shape), tuple(int(d) for d in wdd.shape))
        fn = _TP_MAT_JIT_CACHE[ck] if ck in _TP_MAT_JIT_CACHE else None
        if fn is None:
            def _sw_body(gu: Any, dd: Any) -> Tuple[Any, Any, Any, Any]:
                qg, sg = mod_linear.requant_2d_fp8(gu.astype(jnp.bfloat16).T, jnp=jnp)
                qd, sd = mod_linear.requant_2d_fp8(dd.astype(jnp.bfloat16).T, jnp=jnp)
                return qg.T, sg, qd.T, sd

            fn = _cache_jit(_TP_MAT_JIT_CACHE, ck, jax.jit(_sw_body, in_shardings=(sh_rep, sh_rep), out_shardings=(sh_gu, sh_sgu, sh_dd, sh_sdd)))
        return fn(wgu_d, wdd_d)
    return (
        rt_mesh.put_host_array_to_global_sharding(jax, np.ascontiguousarray(wgu), wgu.shape, NamedSharding(mesh, sp_gu), dtype=jnp.bfloat16),
        None,
        rt_mesh.put_host_array_to_global_sharding(jax, np.ascontiguousarray(wdd), wdd.shape, NamedSharding(mesh, sp_dd), dtype=jnp.bfloat16),
        None,
    )


def _pack_experts_layer(
    src: Any,
    prefix: str,
    buf: Mapping[str, Any],
    cfg: Qwen35Config,
    is_fp8: bool,
    ep: int,
    tp: int,
    jax: Any,
    jnp: Any,
    dev: Any,
    mesh: Any,
    ep_ax: Any,
) -> Tuple[Any, Optional[Any], Any, Optional[Any]]:
    del dev
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P

    gu_k, d_k = f"{prefix}.mlp.experts.gate_up_proj", f"{prefix}.mlp.experts.down_proj"
    if gu_k in src and d_k in src and not is_fp8:
        gu = w_qb.load_raw_linear(src, gu_k, buf)[0]
        dn = w_qb.load_raw_linear(src, d_k, buf)[0]
        if tp > 1 and ep == 1:
            w13 = np.concatenate([np.transpose(slice_tensor_for_rank(gu_k, gu, cfg, tp, r), (0, 2, 1)) for r in range(tp)], axis=2)
            w2 = np.concatenate([np.transpose(slice_tensor_for_rank(d_k, dn, cfg, tp, r), (0, 2, 1)) for r in range(tp)], axis=1)
        else:
            w13 = np.transpose(gu, (0, 2, 1))
            w2 = np.transpose(dn, (0, 2, 1))
        if ep > 1:
            sp_e, sp_d = P(ep_ax), P(ep_ax)
        elif tp > 1:
            sp_e, sp_d = P(None, None, "tp"), P(None, "tp", None)
        else:
            sp_e, sp_d = P(), P()
        return (
            rt_mesh.put_host_array_to_global_sharding(jax, np.ascontiguousarray(w13), w13.shape, NamedSharding(mesh, sp_e), dtype=jnp.bfloat16),
            None,
            rt_mesh.put_host_array_to_global_sharding(jax, np.ascontiguousarray(w2), w2.shape, NamedSharding(mesh, sp_d), dtype=jnp.bfloat16),
            None,
        )
    tp_ax = "tp" if tp > 1 and "tp" in mesh.axis_names else None
    sp_e, sp_d = (P(ep_ax), P(ep_ax)) if ep > 1 else ((P(None, None, tp_ax), P(None, tp_ax, None)) if tp > 1 else (P(), P()))
    if not is_fp8:
        b13_l, b2_l = [], []
        for e in range(cfg.num_experts):
            epfx = f"{prefix}.mlp.experts.{e}"
            bg, bu, bd = (_deq_np(src, f"{epfx}.{k}_proj.weight", buf) for k in ("gate", "up", "down"))
            if ep == 1 and tp > 1:
                w13_e = np.concatenate(
                    [
                        np.concatenate(
                            [
                                slice_tensor_for_rank(f"{epfx}.gate_proj.weight", bg, cfg, tp, r).T,
                                slice_tensor_for_rank(f"{epfx}.up_proj.weight", bu, cfg, tp, r).T,
                            ],
                            axis=1,
                        )
                        for r in range(tp)
                    ],
                    axis=1,
                )
                w2_e = np.concatenate(
                    [slice_tensor_for_rank(f"{epfx}.down_proj.weight", bd, cfg, tp, r).T for r in range(tp)], axis=0
                )
            else:
                w13_e, w2_e = np.concatenate([bg.T, bu.T], axis=1), bd.T
            b13_l.append(w13_e)
            b2_l.append(w2_e)
        w13_h, w2_h = np.ascontiguousarray(np.stack(b13_l, 0)), np.ascontiguousarray(np.stack(b2_l, 0))
        return (
            rt_mesh.put_host_array_to_global_sharding(jax, w13_h, w13_h.shape, NamedSharding(mesh, sp_e), dtype=jnp.bfloat16),
            None,
            rt_mesh.put_host_array_to_global_sharding(jax, w2_h, w2_h.shape, NamedSharding(mesh, sp_d), dtype=jnp.bfloat16),
            None,
        )

    def _requant_spmd(w_in: Any, s_in: Any, sp_wi: Any, sp_si: Any, sp_wo: Any, sp_so: Any) -> Tuple[Any, Any]:
        sh_wi, sh_si = NamedSharding(mesh, sp_wi), NamedSharding(mesh, sp_si)
        sh_wo, sh_so = NamedSharding(mesh, sp_wo), NamedSharding(mesh, sp_so)
        ck = (
            "exp_req",
            id(jax),
            id(mesh),
            str(sp_wi),
            str(sp_si),
            str(sp_wo),
            str(sp_so),
            tuple(int(d) for d in w_in.shape),
            str(w_in.dtype),
            tuple(int(d) for d in s_in.shape),
        )
        fn = _EXP_REQ_JIT_CACHE[ck] if ck in _EXP_REQ_JIT_CACHE else None
        if fn is None:
            mapped = rt_mesh.shard_map_compat(
                jax,
                lambda w, s: requant_experts_block512_device(w, s, jnp),
                mesh=mesh,
                in_specs=(sp_wi, sp_si),
                out_specs=(sp_wo, sp_so),
            )
            fn = _cache_jit(
                _EXP_REQ_JIT_CACHE, ck, jax.jit(mapped, in_shardings=(sh_wi, sh_si), out_shardings=(sh_wo, sh_so))
            )
        return fn(w_in, s_in)

    if ep == 1 and tp > 1:
        b13_tp, b2_tp = [], []
        for e in range(cfg.num_experts):
            epfx = f"{prefix}.mlp.experts.{e}"
            bg, bu, bd = (_deq_np(src, f"{epfx}.{k}_proj.weight", buf) for k in ("gate", "up", "down"))
            b13_tp.append(
                np.concatenate(
                    [
                        np.concatenate(
                            [
                                slice_tensor_for_rank(f"{epfx}.gate_proj.weight", bg, cfg, tp, r).T,
                                slice_tensor_for_rank(f"{epfx}.up_proj.weight", bu, cfg, tp, r).T,
                            ],
                            axis=1,
                        )
                        for r in range(tp)
                    ],
                    axis=1,
                )
            )
            b2_tp.append(
                np.concatenate([slice_tensor_for_rank(f"{epfx}.down_proj.weight", bd, cfg, tp, r).T for r in range(tp)], axis=0)
            )
        w13_h, w2_h = np.ascontiguousarray(np.stack(b13_tp, 0)), np.ascontiguousarray(np.stack(b2_tp, 0))
        w13_sh = rt_mesh.put_host_array_to_global_sharding(jax, w13_h, w13_h.shape, NamedSharding(mesh, sp_e), dtype=jnp.bfloat16)
        w2_sh = rt_mesh.put_host_array_to_global_sharding(jax, w2_h, w2_h.shape, NamedSharding(mesh, sp_d), dtype=jnp.bfloat16)
        dummy_s = _put(np.ones((1,), np.float32), mesh, P(), jax)
        q13, sc13 = _requant_spmd(w13_sh, dummy_s, sp_e, P(), sp_e, P(None, None, None, tp_ax))
        q2, sc2 = _requant_spmd(w2_sh, dummy_s, sp_d, P(), sp_d, P(None, tp_ax, None, None))
        return q13, sc13, q2, sc2

    sp = P(ep_ax) if ep > 1 else P()
    sh_sp = NamedSharding(mesh, sp)
    b13_all: List[Any] = []
    bs13_all: List[Any] = []
    b2_all: List[Any] = []
    bs2_all: List[Any] = []
    for e in range(cfg.num_experts):
        (wg, sg), (wu, su), (wd, sd) = (
            w_qb.load_raw_linear(src, f"{prefix}.mlp.experts.{e}.{k}_proj.weight", buf) for k in ("gate", "up", "down")
        )
        b13_all.append(np.concatenate([wg.T, wu.T], axis=1))
        b2_all.append(wd.T)
        bs13_all.append(np.concatenate([sg.T, su.T], axis=1) if sg is not None else np.ones((1, 1), np.float32))
        bs2_all.append(sd.T if sd is not None else np.ones((1, 1), np.float32))

    g13_shp = (cfg.num_experts,) + tuple(int(d) for d in b13_all[0].shape)
    gs13_shp = (cfg.num_experts,) + tuple(int(d) for d in bs13_all[0].shape)
    g2_shp = (cfg.num_experts,) + tuple(int(d) for d in b2_all[0].shape)
    gs2_shp = (cfg.num_experts,) + tuple(int(d) for d in bs2_all[0].shape)

    def _put_expert_sharded(items: List[Any], g_shp: Tuple[int, ...], dt: Any = None) -> Any:
        idx_map = sh_sp.addressable_devices_indices_map(g_shp)
        chunk_by_range: Dict[Tuple[int, int], Any] = {}
        per_dev: List[Any] = []
        for dev_i in sh_sp.addressable_devices:
            sl = idx_map[dev_i][0]
            rng = (0, cfg.num_experts) if sl == slice(None) else (int(sl.start), int(sl.stop))
            host_sl = chunk_by_range[rng] if rng in chunk_by_range else None
            if host_sl is None:
                host_sl = np.stack(items[rng[0] : rng[1]], 0)
                if dt is not None and host_sl.dtype != dt:
                    host_sl = host_sl.astype(dt)
                chunk_by_range[rng] = host_sl
            per_dev.append(jax.device_put(host_sl, dev_i))
        return jax.make_array_from_single_device_arrays(g_shp, sh_sp, per_dev)

    w13_sh = _put_expert_sharded(b13_all, g13_shp)
    s13_sh = _put_expert_sharded(bs13_all, gs13_shp, np.float32)
    w2_sh = _put_expert_sharded(b2_all, g2_shp)
    s2_sh = _put_expert_sharded(bs2_all, gs2_shp, np.float32)

    q13, sc13 = _requant_spmd(w13_sh, s13_sh, sp, sp, sp, sp)
    q2, sc2 = _requant_spmd(w2_sh, s2_sh, sp, sp, sp, sp)
    return q13, sc13, q2, sc2


def _load_ffn_weights(
    lw: Qwen35LayerWeights,
    src: Any,
    prefix: str,
    buf: Mapping[str, Any],
    cfg: Qwen35Config,
    is_moe: bool,
    is_fp8: bool,
    ep: int,
    tp: int,
    jax: Any,
    jnp: Any,
    dev0: Any,
    mesh: Any,
    ep_ax: Any,
) -> Qwen35LayerWeights:
    if is_moe:
        gate_t = _load_f32(src, f"{prefix}.mlp.gate.weight", buf, mesh, jax, jnp, tr=True)
        w13, s13, w2, s2 = _pack_experts_layer(src, prefix, buf, cfg, is_fp8, ep, tp, jax, jnp, dev0, mesh, ep_ax)
        if cfg.shared_expert_intermediate_size > 0:
            sg_t = _load_f32(src, f"{prefix}.mlp.shared_expert_gate.weight", buf, mesh, jax, jnp, tr=True)
            w_sgu, s_sgu, w_sd, s_sd = _load_swiglu_pair(
                src, f"{prefix}.mlp.shared_expert", buf, cfg, tp, is_fp8, jax, jnp, mesh
            )
            return lw._replace(
                gate_t=gate_t, w13=w13, s13=s13, w2=w2, s2=s2,
                shared_gate_raw_t=sg_t, w_sgu=w_sgu, s_sgu=s_sgu, w_sd=w_sd, s_sd=s_sd,
            )
        return lw._replace(gate_t=gate_t, w13=w13, s13=s13, w2=w2, s2=s2)
    w_dgu, s_dgu, w_dd, s_dd = _load_swiglu_pair(
        src, f"{prefix}.mlp", buf, cfg, tp, is_fp8, jax, jnp, mesh
    )
    return lw._replace(w_dgu=w_dgu, s_dgu=s_dgu, w_dd=w_dd, s_dd=s_dd)


def _ep_axis_for(mesh: Any, ep: int) -> Any:
    sh, ax = mesh.shape, mesh.axis_names
    for cand in (("cp", "tp"), ("cp",), ("dp", "tp"), ("dp",), ("tp",), ("ep",)):
        if all(c in ax for c in cand) and math.prod(int(sh[c]) for c in cand) == ep:
            return cand[0] if len(cand) == 1 else cand
    return ax if ep > 1 else None


def load_spmd_stage_weights(
    cfg: Qwen35Config,
    cfg_map: Mapping[str, Any],
    mode_cfg: Any,
    stage: w_pp.StageSelection,
    *,
    gmm_rhs_pre: bool = False,
    stage_devices: Optional[Sequence[Any]] = None,
) -> SpmdStageWeights:
    import numpy as np
    from jax.sharding import PartitionSpec as P

    jax, lax, jnp = w_sb.require_worker_jax()
    devs = list(stage_devices) if stage_devices is not None else w_pp.select_stage_devices(mode_cfg, cfg_map=cfg_map)
    src = w_rc.TensorSource.from_config(cfg_map)
    lpfx, epfx, npfx = w_qb.detect_checkpoint_prefixes(src)
    is_fp8 = is_fp8_checkpoint(str(cfg_map["model_path"] if "model_path" in cfg_map else ""), source=src, raw_cfg=cfg.quantization_config)
    tp = max(1, int(mode_cfg.prefill_tp_size), int(mode_cfg.decode_tp_size))
    ep = max(1, int(mode_cfg.prefill_ep_size), int(mode_cfg.decode_ep_size))
    pre_m = rt_mesh.build_stage_mesh(
        devs, mode_cfg.prefill_mesh_shape, mode_cfg.prefill_mesh_axes, pp_size=1, pp_rank=0, ring_order=False
    )
    if mode_cfg.prefill_mode != mode_cfg.decode_mode:
        dec_m = rt_mesh.build_stage_mesh(
            devs, mode_cfg.decode_mesh_shape, mode_cfg.decode_mesh_axes, pp_size=1, pp_rank=0, ring_order=False
        )
    else:
        dec_m = pre_m
    ep_ax = _ep_axis_for(pre_m, ep)
    tp_ax = "tp" if tp > 1 and "tp" in pre_m.axis_names else None
    dev0 = devs[0]
    emb_w = _load_bf16_mat(src, epfx, {}, dev0, pre_m, jax, jnp) if (stage.is_first_stage or cfg.tie_word_embeddings) else None
    fn_w = _load_f32(src, npfx, {}, pre_m, jax, jnp) if stage.is_last_stage else None
    if stage.is_last_stage:
        if cfg.tie_word_embeddings and emb_w is not None and "lm_head.weight" not in src:
            lm_w: Optional[Tuple[Any, Any]] = (emb_w.T, None)
        else:
            lm_k = "lm_head.weight" if "lm_head.weight" in src else epfx
            lm_w = (_load_bf16_mat(src, lm_k, {}, dev0, pre_m, jax, jnp, True), None)
    else:
        lm_w = None
    by_l = w_qb.group_layer_keys(src, lpfx)
    layers_out: List[Qwen35LayerWeights] = []
    for li, buf in w_rc.iter_layer_buffers(src, [(i, by_l[i] if i in by_l else []) for i in stage.loaded_layers()], lookahead=3):
        p, kind = f"{lpfx}{li}", cfg.layer_kind(li)
        ln1 = _load_f32(src, f"{p}.input_layernorm.weight", buf, pre_m, jax, jnp)
        ln2 = _load_f32(src, f"{p}.post_attention_layernorm.weight", buf, pre_m, jax, jnp)
        if kind == LAYER_LINEAR:
            g = f"{p}.linear_attn"
            qkv_w, qkv_s = _load_linear_mat(src, f"{g}.in_proj_qkv.weight", buf, cfg, tp, is_fp8, jax, jnp, lax, pre_m, 0)
            z_w, z_s = _load_linear_mat(src, f"{g}.in_proj_z.weight", buf, cfg, tp, is_fp8, jax, jnp, lax, pre_m, 0)
            a_w, a_s = _load_linear_mat(src, f"{g}.in_proj_a.weight", buf, cfg, tp, is_fp8, jax, jnp, lax, pre_m, 0)
            b_w, b_s = _load_linear_mat(src, f"{g}.in_proj_b.weight", buf, cfg, tp, is_fp8, jax, jnp, lax, pre_m, 0)
            out_w, out_s = _load_linear_mat(src, f"{g}.out_proj.weight", buf, cfg, tp, is_fp8, jax, jnp, lax, pre_m, 1)
            cw = np.asarray(w_qb.load_raw_linear(src, f"{g}.conv1d.weight", buf)[0], np.float32)
            cw_sh = np.concatenate([slice_tensor_for_rank(f"{g}.conv1d.weight", cw, cfg, tp, r) for r in range(tp)], axis=0)
            lw = Qwen35LayerWeights(
                ln1=ln1,
                ln2=ln2,
                qkv_w=qkv_w,
                qkv_s=qkv_s,
                z_w=z_w,
                z_s=z_s,
                a_w=a_w,
                a_s=a_s,
                b_w=b_w,
                b_s=b_s,
                out_w=out_w,
                out_s=out_s,
                conv1d=_put(jnp.asarray(cw_sh, jnp.float32), pre_m, P(tp_ax, None, None) if tp_ax else P(), jax),
                A_log=_load_f32(src, f"{g}.A_log", buf, pre_m, jax, jnp, P(tp_ax) if tp_ax else P()),
                dt_bias=_load_f32(src, f"{g}.dt_bias", buf, pre_m, jax, jnp, P(tp_ax) if tp_ax else P()),
                gdn_norm=_load_f32(src, f"{g}.norm.weight", buf, pre_m, jax, jnp),
            )
        else:
            a = f"{p}.self_attn"
            q_w, q_s = _load_linear_mat(src, f"{a}.q_proj.weight", buf, cfg, tp, is_fp8, jax, jnp, lax, pre_m, 0)
            k_w, k_s = _load_linear_mat(src, f"{a}.k_proj.weight", buf, cfg, tp, is_fp8, jax, jnp, lax, pre_m, 0)
            v_w, v_s = _load_linear_mat(src, f"{a}.v_proj.weight", buf, cfg, tp, is_fp8, jax, jnp, lax, pre_m, 0)
            o_w, o_s = _load_linear_mat(src, f"{a}.o_proj.weight", buf, cfg, tp, is_fp8, jax, jnp, lax, pre_m, 1)
            lw = Qwen35LayerWeights(
                ln1=ln1,
                ln2=ln2,
                q_w=q_w,
                q_s=q_s,
                k_w=k_w,
                k_s=k_s,
                v_w=v_w,
                v_s=v_s,
                o_w=o_w,
                o_s=o_s,
                q_norm=_load_f32(src, f"{a}.q_norm.weight", buf, pre_m, jax, jnp),
                k_norm=_load_f32(src, f"{a}.k_norm.weight", buf, pre_m, jax, jnp),
            )
        lw = _load_ffn_weights(lw, src, p, buf, cfg, cfg.is_moe_layer(li), is_fp8, ep, tp, jax, jnp, dev0, pre_m, ep_ax)
        layers_out.append(lw)
        buf.clear()
    jax.block_until_ready([x for lw in layers_out for x in lw if rt_pd.is_jax_array(x)])
    kinds = tuple(f"{cfg.layer_kind(i)}:{'moe' if cfg.is_moe_layer(i) else 'dense'}" for i in stage.loaded_layers())
    w_stio.trim_host_memory("qwen35_weights")
    return SpmdStageWeights(
        cfg,
        stage,
        mode_cfg,
        devs,
        pre_m,
        dec_m,
        is_fp8,
        bool(gmm_rhs_pre),
        emb_w,
        fn_w,
        lm_w,
        layers_out,
        kinds,
        sb_weights_tree=(None if emb_w is None else {"embed": emb_w}),
    )


@dataclass
class MtpFaceWeights:
    cfg: Qwen35Config
    embed: Any
    enorm: Any
    hnorm: Any
    fc_t: Any
    layer: Qwen35LayerWeights
    final_norm: Any
    lm_head: Any
    is_fp8: bool = False


@dataclass
class SpmdDraftKvPool:
    kv_pages: Any
    num_pages: int
    page_tokens: int


def build_draft_kv_pool(
    cfg: Qwen35Config, num_pages: int, page_tokens: int, mesh: Any, jax: Any, jnp: Any, kv_heads: int
) -> SpmdDraftKvPool:
    from jax.sharding import PartitionSpec as P

    arr = _put(jnp.zeros(rpa_kv_cache_shape(num_pages, page_tokens, kv_heads, cfg.head_dim), jnp.bfloat16), mesh, P(), jax)
    return SpmdDraftKvPool(arr, int(num_pages), int(page_tokens))


def load_mtp_face_weights(
    cfg: Qwen35Config,
    model_path: str,
    mesh: Any,
    main_w: Optional[SpmdStageWeights] = None,
    *,
    tp_size: int = 1,
    ep_size: int = 1,
) -> MtpFaceWeights:
    del tp_size, ep_size
    from jax.sharding import PartitionSpec as P

    jax, lax, jnp = w_sb.require_worker_jax()
    src, dev0 = w_rc.TensorSource.from_local_dir(model_path), mesh.devices.flat[0]
    want = [k for k in src.keys() if k.startswith("mtp.") or k == "lm_head.weight" or "embed_tokens" in k or k.endswith(".norm.weight")]
    buf = dict(src.iter_tensors(want))
    if main_w and main_w.embed is not None and not cfg.mtp_use_dedicated_embeddings:
        emb = _put(main_w.embed.addressable_shards[0].data, mesh, P(), jax)
    else:
        ek = "mtp.embed_tokens.weight" if "mtp.embed_tokens.weight" in src else w_qb.detect_checkpoint_prefixes(src)[1]
        emb = _load_bf16_mat(src, ek, buf, dev0, mesh, jax, jnp)
    if main_w and main_w.lm_head is not None:
        lm = _put(main_w.lm_head[0].addressable_shards[0].data.T, mesh, P(), jax)
    elif "lm_head.weight" in src:
        lm = _load_bf16_mat(src, "lm_head.weight", buf, dev0, mesh, jax, jnp)
    else:
        lm = emb
    p0, a0 = "mtp.layers.0", "mtp.layers.0.self_attn"
    q_w, _ = _load_linear_mat(src, f"{a0}.q_proj.weight", buf, cfg, 1, False, jax, jnp, lax, mesh)
    k_w, _ = _load_linear_mat(src, f"{a0}.k_proj.weight", buf, cfg, 1, False, jax, jnp, lax, mesh)
    v_w, _ = _load_linear_mat(src, f"{a0}.v_proj.weight", buf, cfg, 1, False, jax, jnp, lax, mesh)
    o_w, _ = _load_linear_mat(src, f"{a0}.o_proj.weight", buf, cfg, 1, False, jax, jnp, lax, mesh)
    lw = Qwen35LayerWeights(
        ln1=_load_f32(src, f"{p0}.input_layernorm.weight", buf, mesh, jax, jnp),
        ln2=_load_f32(src, f"{p0}.post_attention_layernorm.weight", buf, mesh, jax, jnp),
        q_norm=_load_f32(src, f"{a0}.q_norm.weight", buf, mesh, jax, jnp),
        k_norm=_load_f32(src, f"{a0}.k_norm.weight", buf, mesh, jax, jnp),
        q_w=q_w,
        k_w=k_w,
        v_w=v_w,
        o_w=o_w,
    )
    lw = _load_ffn_weights(lw, src, p0, buf, cfg, cfg.is_moe, False, 1, 1, jax, jnp, dev0, mesh, None)
    return MtpFaceWeights(
        cfg,
        emb,
        _load_f32(src, "mtp.pre_fc_norm_embedding.weight", buf, mesh, jax, jnp),
        _load_f32(src, "mtp.pre_fc_norm_hidden.weight", buf, mesh, jax, jnp),
        _load_bf16_mat(src, "mtp.fc.weight", buf, dev0, mesh, jax, jnp),
        lw,
        _load_f32(src, "mtp.norm.weight", buf, mesh, jax, jnp),
        lm,
        is_fp8_checkpoint(model_path, source=src, raw_cfg=cfg.quantization_config),
    )


def shard_mtp_weights(weights: MtpFaceWeights, mesh: Any) -> MtpFaceWeights:
    jax, _, _ = w_sb.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    return jax.tree_util.tree_map(lambda x: _put(x, mesh, P(), jax) if rt_pd.is_jax_array(x) else x, weights)


