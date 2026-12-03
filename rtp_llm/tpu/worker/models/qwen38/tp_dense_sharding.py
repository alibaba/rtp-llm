# -*- coding: utf-8 -*-
"""TP-sharded dense weights, FP8 per-shard quantization, vocab sharding, and Megatron-SP helpers for Qwen3.8."""
from __future__ import annotations

from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.base import linear as lin_mod, norms
from rtp_llm.tpu.worker.runtime import pd_wire, spmd_mesh

__all__ = [
    "TpDenseShardedLayer",
    "TpDenseStackPack",
    "build_tp_fp8_dense_stacks",
    "infer_gdn_dims",
    "infer_qsa_dims",
    "pack_gdn_ba_for_tp",
    "pack_gdn_qkvz_for_tp",
    "pack_qsa_kvi_for_tp",
    "pack_shared_gu_for_tp",
    "quantize_2d_fp8_sharded",
    "shard_embed_vocab_tp",
    "shard_layer_dense_tp",
    "tp_row_reduce_scatter",
    "tp_sp_allgather",
    "tp_sp_embed_lookup",
    "tp_sp_shared_mlp_forward",
]


class TpDenseShardedLayer(NamedTuple):
    """Per-layer TP-sharded dense weights + FP8 pairs for tp_ep prefill."""

    gdn_qkvz_w: Any
    gdn_qkvz_f8: Any
    gdn_ba_w: Any
    gdn_o_w: Any
    gdn_o_f8: Any
    qsa_q_w: Any
    qsa_q_f8: Any
    qsa_kvi_w: Any
    qsa_kvi_f8: Any
    qsa_o_w: Any
    qsa_o_f8: Any
    shared_gu_w: Any
    shared_gu_f8: Any
    shared_dn_w: Any
    shared_dn_f8: Any


class TpDenseStackPack(NamedTuple):
    """Stacked TP-sharded dense BF16 & FP8 weights with matching Mesh PartitionSpecs."""

    fp8_c_stack: Tuple[Any, ...]
    fp8_c_specs: Tuple[Any, ...]
    fp8_g_stack: Tuple[Any, ...]
    fp8_g_specs: Tuple[Any, ...]
    fp8_q_stack: Tuple[Any, ...]
    fp8_q_specs: Tuple[Any, ...]
    shared_gu_stack: Any
    shared_dn_stack: Any
    shared_specs: Tuple[Any, ...]
    gdn_qkvz_stack: Any
    gdn_ba_stack: Any
    gdn_o_stack: Any
    gdn_specs: Tuple[Any, ...]
    qsa_q_stack: Any
    qsa_kvi_stack: Any
    qsa_o_stack: Any
    qsa_specs: Tuple[Any, ...]
    qsa_kvi_sharded: bool
    tp_layers: Tuple[TpDenseShardedLayer, ...]


def _array_ops(arr: Any) -> Tuple[Any, bool]:
    import numpy as np
    if type(arr) is np.ndarray:
        return np, True
    import jax.numpy as jnp
    return jnp, False


def _cat(arrs: Sequence[Any], axis: int = 0) -> Any:
    xp, _ = _array_ops(arrs[0])
    return xp.concatenate(arrs, axis=axis)


def _bcast(arr: Any, shape: Tuple[int, ...]) -> Any:
    xp, _ = _array_ops(arr)
    return xp.broadcast_to(arr, shape)


def infer_gdn_dims(gdn_w: Any, cfg: Any = None) -> Tuple[int, int, int, int]:
    """Return ``(nk, nv, dk, dv)`` from ``cfg`` or ``GdnLayerWeights`` shapes."""
    if cfg is not None:
        return (
            int(cfg.linear_num_key_heads),
            int(cfg.linear_num_value_heads),
            int(cfg.linear_key_head_dim),
            int(cfg.linear_value_head_dim),
        )
    nv = int(gdn_w.A_log.shape[0])
    dv = int(gdn_w.norm.shape[0])
    vd = nv * dv
    if gdn_w.in_proj_qkvz is not None:
        qkv_dim = int(gdn_w.in_proj_qkvz.shape[0]) - vd
    else:
        qkv_dim = int(gdn_w.in_proj_qkv.shape[0])
    dk = dv
    kd = (qkv_dim - vd) // 2
    if kd <= 0 or kd % dk != 0:
        raise ValueError(f"cannot infer GDN dims from qkv_dim={qkv_dim}, nv={nv}, dv={dv}")
    return kd // dk, nv, dk, dv


def infer_qsa_dims(qsa_w: Any, cfg: Any = None) -> Tuple[int, int, int, int, int]:
    """Return ``(ht, kvh, d, ni, di)`` from ``cfg`` or ``QsaLayerWeights`` shapes."""
    if cfg is not None:
        return (
            int(cfg.num_attention_heads),
            int(cfg.num_key_value_heads),
            int(cfg.head_dim),
            int(cfg.indexer_n_heads),
            int(cfg.indexer_head_dim),
        )
    d = int(qsa_w.q_norm.shape[0])
    ht = int(qsa_w.q_proj.shape[0]) // (2 * d)
    kvh = int(qsa_w.k_proj.shape[0]) // d
    di = int(qsa_w.indexer.q_layernorm.shape[0])
    ni = int(qsa_w.indexer.index_qk_proj.shape[0]) // di - 1
    return ht, kvh, d, ni, di


def pack_gdn_qkvz_for_tp(w_qkvz: Any, *, nk: int, nv: int, dk: int, dv: int, tp_sz: int) -> Any:
    """Repack ``[Q, K, V, Z]`` rows into contiguous per-rank ``[Q_r, K_r, V_r, Z_r]`` slices for ``P('tp', None)``."""
    tp = max(1, int(tp_sz))
    if tp <= 1:
        return w_qkvz
    if nv % tp != 0:
        raise ValueError(f"GDN nv={nv} must be divisible by tp_sz={tp}")
    kd, vd, h = int(nk) * int(dk), int(nv) * int(dv), int(w_qkvz.shape[1])
    if int(w_qkvz.shape[0]) != 2 * kd + 2 * vd:
        raise ValueError(f"w_qkvz rows {int(w_qkvz.shape[0])} != 2*nk*dk + 2*nv*dv = {2 * kd + 2 * vd}")
    q_w, k_w = w_qkvz[:kd], w_qkvz[kd : 2 * kd]
    v_w, z_w = w_qkvz[2 * kd : 2 * kd + vd], w_qkvz[2 * kd + vd :]
    nvl = nv // tp
    if nk >= tp and nk % tp == 0:
        nkl = nk // tp
        qr, kr = q_w.reshape(tp, nkl * dk, h), k_w.reshape(tp, nkl * dk, h)
    else:
        rep = nv // nk
        xp, _ = _array_ops(w_qkvz)
        qr = xp.repeat(q_w.reshape(nk, dk, h), rep, axis=0).reshape(tp, nvl * dk, h)
        kr = xp.repeat(k_w.reshape(nk, dk, h), rep, axis=0).reshape(tp, nvl * dk, h)
    vr, zr = v_w.reshape(tp, nvl * dv, h), z_w.reshape(tp, nvl * dv, h)
    packed = _cat((qr, kr, vr, zr), axis=1)
    return packed.reshape(tp * int(packed.shape[1]), h)


def pack_gdn_ba_for_tp(w_ba: Any, *, nv: int, tp_sz: int) -> Any:
    """Repack ``[B, A]`` rows into contiguous per-rank ``[B_r, A_r]`` slices for ``P('tp', None)``."""
    tp = max(1, int(tp_sz))
    if tp <= 1:
        return w_ba
    if nv % tp != 0:
        raise ValueError(f"GDN nv={nv} must be divisible by tp_sz={tp}")
    if int(w_ba.shape[0]) != 2 * nv:
        raise ValueError(f"w_ba rows {int(w_ba.shape[0])} != 2*nv={2 * nv}")
    nvl, h = nv // tp, int(w_ba.shape[1])
    packed = _cat((w_ba[:nv].reshape(tp, nvl, h), w_ba[nv:].reshape(tp, nvl, h)), axis=1)
    return packed.reshape(2 * nv, h)


def pack_shared_gu_for_tp(w_gate: Any, w_up: Any, *, tp_sz: int) -> Any:
    """Repack ``(gate_proj, up_proj)`` into per-rank ``[gate_r, up_r]`` slices for ``P('tp', None)``."""
    tp = max(1, int(tp_sz))
    if tp <= 1:
        return _cat((w_gate, w_up), axis=0)
    inter, h = int(w_gate.shape[0]), int(w_gate.shape[1])
    if inter % tp != 0 or tuple(w_up.shape) != (inter, h):
        raise ValueError(f"shared gate/up shapes {tuple(w_gate.shape)}/{tuple(w_up.shape)} incompatible with tp_sz={tp}")
    iloc = inter // tp
    packed = _cat((w_gate.reshape(tp, iloc, h), w_up.reshape(tp, iloc, h)), axis=1)
    return packed.reshape(2 * inter, h)


def pack_qsa_kvi_for_tp(w_k: Any, w_v: Any, w_idx: Any, *, kvh: int, d: int, tp_sz: int) -> Tuple[Any, bool]:
    """Pack ``[k_proj, v_proj, index_qk_proj]`` for TP, handling ``kvh < tp_sz`` via replication."""
    tp = max(1, int(tp_sz))
    if tp > 1 and kvh >= tp and (kvh % tp) == 0:
        kloc, h, ir = kvh // tp, int(w_k.shape[1]), int(w_idx.shape[0])
        ks, vs = w_k.reshape(tp, kloc * d, h), w_v.reshape(tp, kloc * d, h)
        ib = _bcast(w_idx[None, ...], (tp, ir, h))
        packed = _cat((ks, vs, ib), axis=1)
        return packed.reshape(tp * (2 * kloc * d + ir), h), True
    return _cat((w_k, w_v, w_idx), axis=0), False


def _place_sharded_2d(arr: Any, mesh: Any, sh: Any, jax: Any) -> Any:
    import numpy as np
    if type(arr) is np.ndarray:
        return spmd_mesh.put_host_array_to_global_sharding(jax, arr, tuple(arr.shape), sh)
    cur = pd_wire.arr_sharding(arr)
    if cur is not None and pd_wire.sharding_mesh(cur) == mesh and tuple(cur.spec) == tuple(sh.spec):
        return arr
    if not spmd_mesh.is_fully_addressable(arr):
        return jax.device_put(arr, sh)
    addr = list(sh.addressable_devices)
    idx_map = sh.addressable_devices_indices_map(tuple(arr.shape))
    per_dev = [jax.device_put(arr[idx_map[d]], d) for d in addr]
    return jax.make_array_from_single_device_arrays(tuple(arr.shape), sh, per_dev)


def shard_embed_vocab_tp(embed_bf16: Any, mesh: Any, P: Any, tp_sz: int, jax_mod: Any) -> Tuple[Any, int]:
    """Shard ``embed_bf16 [vocab, hidden]`` along vocab axis with ``P('tp', None)``, padding if needed."""
    tp = max(1, int(tp_sz))
    vocab, hidden = int(embed_bf16.shape[0]), int(embed_bf16.shape[1])
    if tp <= 1:
        sh = jax_mod.sharding.NamedSharding(mesh, P())
        return _place_sharded_2d(embed_bf16, mesh, sh, jax_mod), vocab
    vocab_loc = (vocab + tp - 1) // tp
    vocab_pad = vocab_loc * tp
    if vocab_pad != vocab:
        xp, _ = _array_ops(embed_bf16)
        embed_bf16 = xp.pad(embed_bf16, ((0, vocab_pad - vocab), (0, 0)))
    sh = jax_mod.sharding.NamedSharding(mesh, P("tp", None))
    return _place_sharded_2d(embed_bf16, mesh, sh, jax_mod), vocab_loc


def tp_sp_embed_lookup(
    jnp: Any, lax: Any, embed_shard: Any, ids_full: Any, rank_i32: Any, vocab_loc: int, tp_axis: Optional[str],
) -> Any:
    """Vocab-sharded embedding lookup emitting Megatron-SP tokens ``P('tp', None)``."""
    ids_i32 = ids_full.reshape(-1).astype(jnp.int32)
    if not tp_axis:
        return embed_shard[jnp.clip(ids_i32, 0, max(1, int(embed_shard.shape[0])) - 1)]
    lo = rank_i32 * jnp.int32(vocab_loc)
    hi = lo + jnp.int32(vocab_loc)
    in_range = (ids_i32 >= lo) & (ids_i32 < hi)
    loc_idx = jnp.where(in_range, ids_i32 - lo, jnp.int32(0))
    gathered = jnp.where(in_range[:, None], embed_shard[loc_idx], jnp.zeros((), dtype=embed_shard.dtype))
    return lax.psum_scatter(gathered, tp_axis, scatter_dimension=0, tiled=True)


def tp_sp_allgather(lax: Any, x_local: Any, tp_axis: Optional[str], tp_size: int) -> Any:
    """Gather Megatron-SP ``P('tp', None)`` activations across ``tp_axis`` along token axis 0."""
    if int(tp_size) <= 1 or not tp_axis:
        return x_local
    return lax.all_gather(x_local, tp_axis, axis=0, tiled=True)


def tp_row_reduce_scatter(
    lax: Any, x_local: Any, tp_axis: Optional[str], tp_size: int, *, scatter_dimension: int = 0,
) -> Any:
    """Reduce-scatter row-parallel projection outputs back to Megatron-SP ``P('tp', None)``."""
    if int(tp_size) <= 1 or not tp_axis:
        return x_local
    return lax.psum_scatter(x_local, tp_axis, scatter_dimension=scatter_dimension, tiled=True)


def _fp8_shard_dims(shape: Tuple[int, int], spec_t: Tuple[Optional[str], ...], tp_sz: int) -> Tuple[int, int]:
    n_out, n_in = int(shape[0]), int(shape[1])
    if tp_sz <= 1:
        return n_out, n_in
    if spec_t == ("tp", None):
        return n_out // tp_sz, n_in
    if spec_t == (None, "tp"):
        return n_out, n_in // tp_sz
    return n_out, n_in


def quantize_2d_fp8_sharded(
    w_sharded: Any,
    spec_t: Tuple[Optional[str], ...],
    mesh: Any,
    P: Any,
    tp_sz: int,
    jax: Any,
    jnp: Any,
    *,
    scache: Optional[Dict[Any, Any]] = None,
) -> Optional[Tuple[Tuple[Any, Any, Any], Tuple[Any, Any, Any]]]:
    """Quantize a sharded 2D weight into ``((w_q, w_s, w_q_T), (sp_q, sp_s, sp_qt))`` if shard dims % 128 == 0."""
    if int(w_sharded.ndim) != 2:
        return None
    n_out, n_in = int(w_sharded.shape[0]), int(w_sharded.shape[1])
    s_out, s_in = _fp8_shard_dims((n_out, n_in), spec_t, max(1, int(tp_sz)))
    if s_out < 128 or s_in < 128 or (s_out % 128) != 0 or (s_in % 128) != 0:
        return None
    tp = max(1, int(tp_sz))
    if spec_t == ("tp", None) and tp > 1:
        out_sp = (P("tp", None), P("tp"), P(None, "tp"))
    elif spec_t == (None, "tp") and tp > 1:
        out_sp = (P(None, "tp"), P(), P("tp", None))
    else:
        out_sp = (P(), P(), P())
    in_sp = P(*spec_t)
    key = ("tp_q2d", n_out, n_in, spec_t, tp, str(w_sharded.dtype), id(mesh))
    fn = scache[key] if (scache is not None and key in scache) else None
    if fn is None:
        lax = jax.lax
        reduce_tp = (spec_t == (None, "tp")) and tp > 1

        def _q(w_loc: Any) -> Tuple[Any, Any, Any]:
            wf = w_loc.astype(jnp.float32)
            row_max = jnp.max(jnp.abs(wf), axis=1, keepdims=True)
            if reduce_tp:
                row_max = lax.pmax(row_max, "tp")
            sc = (jnp.maximum(row_max, jnp.float32(1e-12)) / jnp.float32(448.0)).astype(jnp.float32)
            wq = jnp.clip(wf / sc, -448.0, 448.0).astype(jnp.float8_e4m3fn)
            return wq, sc.reshape((int(w_loc.shape[0]),)), wq.T

        smap = spmd_mesh.shard_map_compat(jax, _q, mesh=mesh, in_specs=in_sp, out_specs=out_sp)
        out_sh = tuple(jax.sharding.NamedSharding(mesh, sp) for sp in out_sp)
        fn = jax.jit(smap, out_shardings=out_sh)
        if scache is not None:
            scache[key] = fn
    return fn(w_sharded), out_sp


def _place_and_opt_fp8(
    w_arr: Any, spec_t: Tuple[Optional[str], ...], mesh: Any, P: Any, tp_sz: int,
    jax: Any, jnp: Any, scache: Optional[Dict[Any, Any]], *, dense_fp8: bool,
) -> Tuple[Any, Any, Any]:
    sh = jax.sharding.NamedSharding(mesh, P(*spec_t))
    w_placed = _place_sharded_2d(w_arr, mesh, sh, jax)
    if not dense_fp8:
        return w_placed, None, None
    qres = quantize_2d_fp8_sharded(w_placed, spec_t, mesh, P, tp_sz, jax, jnp, scache=scache)
    if qres is None:
        return w_placed, None, None
    return w_placed, qres[0], qres[1]


def shard_layer_dense_tp(
    lw: Any,
    mesh: Any,
    P: Any,
    tp_sz: int,
    jax: Any,
    jnp: Any,
    *,
    cfg: Any = None,
    scache: Optional[Dict[Any, Any]] = None,
    dense_fp8: bool = True,
) -> Tuple[TpDenseShardedLayer, Dict[str, Any]]:
    """Pack, shard, and per-shard FP8-quantize all dense projections of one ``SegmentLayer``."""
    tp = max(1, int(tp_sz))
    col_t: Tuple[Optional[str], ...] = ("tp", None) if tp > 1 else ()
    row_t: Tuple[Optional[str], ...] = (None, "tp") if tp > 1 else ()

    s_gu = pack_shared_gu_for_tp(lw.moe_w.shared[0], lw.moe_w.shared[1], tp_sz=tp)
    shared_gu_w, shared_gu_f8, shared_gu_f8_sp = _place_and_opt_fp8(s_gu, col_t, mesh, P, tp, jax, jnp, scache, dense_fp8=dense_fp8)
    shared_dn_w, shared_dn_f8, shared_dn_f8_sp = _place_and_opt_fp8(lw.moe_w.shared[2], row_t, mesh, P, tp, jax, jnp, scache, dense_fp8=dense_fp8)

    gdn_qkvz_w = gdn_qkvz_f8 = gdn_ba_w = gdn_o_w = gdn_o_f8 = None
    gdn_qkvz_f8_sp = gdn_o_f8_sp = None
    if lw.gdn is not None:
        nk, nv, dk, dv = infer_gdn_dims(lw.gdn, cfg)
        w_qz = lw.gdn.in_proj_qkvz if lw.gdn.in_proj_qkvz is not None else _cat((lw.gdn.in_proj_qkv, lw.gdn.in_proj_z), axis=0)
        w_ba = lw.gdn.in_proj_ba if lw.gdn.in_proj_ba is not None else _cat((lw.gdn.in_proj_b, lw.gdn.in_proj_a), axis=0)
        p_qz = pack_gdn_qkvz_for_tp(w_qz, nk=nk, nv=nv, dk=dk, dv=dv, tp_sz=tp)
        p_ba = pack_gdn_ba_for_tp(w_ba, nv=nv, tp_sz=tp)
        gdn_qkvz_w, gdn_qkvz_f8, gdn_qkvz_f8_sp = _place_and_opt_fp8(p_qz, col_t, mesh, P, tp, jax, jnp, scache, dense_fp8=dense_fp8)
        gdn_ba_w = _place_sharded_2d(p_ba, mesh, jax.sharding.NamedSharding(mesh, P(*col_t)), jax)
        gdn_o_w, gdn_o_f8, gdn_o_f8_sp = _place_and_opt_fp8(lw.gdn.out_proj, row_t, mesh, P, tp, jax, jnp, scache, dense_fp8=dense_fp8)

    qsa_q_w = qsa_q_f8 = qsa_kvi_w = qsa_kvi_f8 = qsa_o_w = qsa_o_f8 = None
    qsa_q_f8_sp = qsa_kvi_f8_sp = qsa_o_f8_sp = None
    qsa_kvi_sharded = False
    if lw.qsa is not None:
        _ht, kvh, d, _ni, _di = infer_qsa_dims(lw.qsa, cfg)
        qsa_q_w, qsa_q_f8, qsa_q_f8_sp = _place_and_opt_fp8(lw.qsa.q_proj, col_t, mesh, P, tp, jax, jnp, scache, dense_fp8=dense_fp8)
        p_kvi, qsa_kvi_sharded = pack_qsa_kvi_for_tp(
            lw.qsa.k_proj, lw.qsa.v_proj, lw.qsa.indexer.index_qk_proj, kvh=kvh, d=d, tp_sz=tp,
        )
        kvi_t = col_t if qsa_kvi_sharded else ()
        qsa_kvi_w, qsa_kvi_f8, qsa_kvi_f8_sp = _place_and_opt_fp8(p_kvi, kvi_t, mesh, P, tp, jax, jnp, scache, dense_fp8=dense_fp8)
        qsa_o_w, qsa_o_f8, qsa_o_f8_sp = _place_and_opt_fp8(lw.qsa.o_proj, row_t, mesh, P, tp, jax, jnp, scache, dense_fp8=dense_fp8)

    layer = TpDenseShardedLayer(
        gdn_qkvz_w=gdn_qkvz_w, gdn_qkvz_f8=gdn_qkvz_f8, gdn_ba_w=gdn_ba_w, gdn_o_w=gdn_o_w, gdn_o_f8=gdn_o_f8,
        qsa_q_w=qsa_q_w, qsa_q_f8=qsa_q_f8, qsa_kvi_w=qsa_kvi_w, qsa_kvi_f8=qsa_kvi_f8, qsa_o_w=qsa_o_w, qsa_o_f8=qsa_o_f8,
        shared_gu_w=shared_gu_w, shared_gu_f8=shared_gu_f8, shared_dn_w=shared_dn_w, shared_dn_f8=shared_dn_f8,
    )
    meta = {
        "col_t": col_t, "row_t": row_t, "kvi_t": col_t if qsa_kvi_sharded else (),
        "qsa_kvi_sharded": qsa_kvi_sharded,
        "shared_gu_f8_sp": shared_gu_f8_sp, "shared_dn_f8_sp": shared_dn_f8_sp,
        "gdn_qkvz_f8_sp": gdn_qkvz_f8_sp, "gdn_o_f8_sp": gdn_o_f8_sp,
        "qsa_q_f8_sp": qsa_q_f8_sp, "qsa_kvi_f8_sp": qsa_kvi_f8_sp, "qsa_o_f8_sp": qsa_o_f8_sp,
    }
    return layer, meta


def _stack_on_mesh(arrs: Sequence[Any], spec: Any, mesh: Any, jax: Any, jnp: Any, scache: Dict[Any, Any]) -> Any:
    sh = jax.sharding.NamedSharding(mesh, spec)
    key = ("tp_stk", len(arrs), tuple(arrs[0].shape), str(arrs[0].dtype), repr(spec), id(mesh))
    fn = scache[key] if key in scache else None
    if fn is None:
        fn = scache[key] = jax.jit(lambda *xs: jnp.stack(xs, axis=0), out_shardings=sh)
    return fn(*arrs)


def _stack_fp8_pair(
    pairs: Sequence[Any], sp_a: Any, sp_b: Any, P: Any, mesh: Any, jax: Any, jnp: Any, scache: Dict[Any, Any],
) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
    if not pairs or any(p[0] is None or p[1] is None for p in pairs):
        return (), ()
    stk_sp = (
        P(None, *tuple(sp_a[0])), P(None, *tuple(sp_a[1])),
        P(None, *tuple(sp_b[0])), P(None, *tuple(sp_b[1])),
        P(None, *tuple(sp_a[2])), P(None, *tuple(sp_b[2])),
    )
    cols = (
        [p[0][0] for p in pairs], [p[0][1] for p in pairs],
        [p[1][0] for p in pairs], [p[1][1] for p in pairs],
        [p[0][2] for p in pairs], [p[1][2] for p in pairs],
    )
    return tuple(_stack_on_mesh(c, s, mesh, jax, jnp, scache) for c, s in zip(cols, stk_sp)), stk_sp


def build_tp_fp8_dense_stacks(
    layers: Sequence[Any],
    mesh: Any,
    P: Any,
    tp_sz: int,
    jax: Any,
    jnp: Any,
    scache: Dict[Any, Any],
    *,
    cfg: Any = None,
    dense_fp8: bool = True,
) -> TpDenseStackPack:
    """Build per-layer and stacked TP-sharded BF16 + FP8 dense weights across ``layers``."""
    tp = max(1, int(tp_sz))
    tp_layers: list[TpDenseShardedLayer] = []
    metas: list[Dict[str, Any]] = []
    for lw in layers:
        tl, mt = shard_layer_dense_tp(lw, mesh, P, tp, jax, jnp, cfg=cfg, scache=scache, dense_fp8=dense_fp8)
        tp_layers.append(tl)
        metas.append(mt)

    col_sp = P(None, "tp", None) if tp > 1 else P()
    row_sp = P(None, None, "tp") if tp > 1 else P()
    s_gu_st = _stack_on_mesh([l.shared_gu_w for l in tp_layers], col_sp, mesh, jax, jnp, scache) if tp_layers else ()
    s_dn_st = _stack_on_mesh([l.shared_dn_w for l in tp_layers], row_sp, mesh, jax, jnp, scache) if tp_layers else ()
    s_specs = (col_sp, row_sp) if tp_layers else ()
    fp8_c, fp8_c_sp = (
        _stack_fp8_pair(
            [(l.shared_gu_f8, l.shared_dn_f8) for l in tp_layers],
            metas[0]["shared_gu_f8_sp"], metas[0]["shared_dn_f8_sp"], P, mesh, jax, jnp, scache,
        )
        if tp_layers and metas[0]["shared_gu_f8_sp"] is not None and metas[0]["shared_dn_f8_sp"] is not None
        else ((), ())
    )

    g_idx = [i for i, l in enumerate(tp_layers) if l.gdn_qkvz_w is not None]
    if g_idx:
        g_qz_st = _stack_on_mesh([tp_layers[i].gdn_qkvz_w for i in g_idx], col_sp, mesh, jax, jnp, scache)
        g_ba_st = _stack_on_mesh([tp_layers[i].gdn_ba_w for i in g_idx], col_sp, mesh, jax, jnp, scache)
        g_o_st = _stack_on_mesh([tp_layers[i].gdn_o_w for i in g_idx], row_sp, mesh, jax, jnp, scache)
        g_specs: Tuple[Any, ...] = (col_sp, col_sp, row_sp)
        m0 = metas[g_idx[0]]
        fp8_g, fp8_g_sp = (
            _stack_fp8_pair(
                [(tp_layers[i].gdn_qkvz_f8, tp_layers[i].gdn_o_f8) for i in g_idx],
                m0["gdn_qkvz_f8_sp"], m0["gdn_o_f8_sp"], P, mesh, jax, jnp, scache,
            )
            if m0["gdn_qkvz_f8_sp"] is not None and m0["gdn_o_f8_sp"] is not None
            else ((), ())
        )
    else:
        g_qz_st = g_ba_st = g_o_st = ()
        g_specs, fp8_g, fp8_g_sp = (), (), ()

    q_idx = [i for i, l in enumerate(tp_layers) if l.qsa_q_w is not None]
    if q_idx:
        m0 = metas[q_idx[0]]
        kvi_sharded = bool(m0["qsa_kvi_sharded"])
        kvi_sp = col_sp if kvi_sharded else P()
        q_q_st = _stack_on_mesh([tp_layers[i].qsa_q_w for i in q_idx], col_sp, mesh, jax, jnp, scache)
        q_kvi_st = _stack_on_mesh([tp_layers[i].qsa_kvi_w for i in q_idx], kvi_sp, mesh, jax, jnp, scache)
        q_o_st = _stack_on_mesh([tp_layers[i].qsa_o_w for i in q_idx], row_sp, mesh, jax, jnp, scache)
        q_specs: Tuple[Any, ...] = (col_sp, kvi_sp, row_sp)
        fp8_q, fp8_q_sp = (
            _stack_fp8_pair(
                [(tp_layers[i].qsa_q_f8, tp_layers[i].qsa_o_f8) for i in q_idx],
                m0["qsa_q_f8_sp"], m0["qsa_o_f8_sp"], P, mesh, jax, jnp, scache,
            )
            if m0["qsa_q_f8_sp"] is not None and m0["qsa_o_f8_sp"] is not None
            else ((), ())
        )
        if fp8_q and m0["qsa_kvi_f8_sp"] is not None and all(tp_layers[i].qsa_kvi_f8 is not None for i in q_idx):
            kvi_f8_sp = tuple(P(None, *tuple(s)) for s in m0["qsa_kvi_f8_sp"])
            kvi_f8_st = tuple(
                _stack_on_mesh([tp_layers[i].qsa_kvi_f8[k] for i in q_idx], kvi_f8_sp[k], mesh, jax, jnp, scache)
                for k in range(3)
            )
            fp8_q, fp8_q_sp = fp8_q + kvi_f8_st, fp8_q_sp + kvi_f8_sp
    else:
        q_q_st = q_kvi_st = q_o_st = ()
        q_specs, fp8_q, fp8_q_sp, kvi_sharded = (), (), (), False

    return TpDenseStackPack(
        fp8_c_stack=fp8_c, fp8_c_specs=fp8_c_sp,
        fp8_g_stack=fp8_g, fp8_g_specs=fp8_g_sp,
        fp8_q_stack=fp8_q, fp8_q_specs=fp8_q_sp,
        shared_gu_stack=s_gu_st, shared_dn_stack=s_dn_st, shared_specs=s_specs,
        gdn_qkvz_stack=g_qz_st, gdn_ba_stack=g_ba_st, gdn_o_stack=g_o_st, gdn_specs=g_specs,
        qsa_q_stack=q_q_st, qsa_kvi_stack=q_kvi_st, qsa_o_stack=q_o_st, qsa_specs=q_specs,
        qsa_kvi_sharded=kvi_sharded, tp_layers=tuple(tp_layers),
    )


def tp_sp_shared_mlp_forward(
    jnp: Any, lax: Any, m_local: Any, tp_layer: TpDenseShardedLayer, shared_gate_w: Any,
    *, inter_loc: int, tp_axis: Optional[str], tp_size: int, use_fp8: bool = True,
) -> Any:
    """Megatron-SP shared expert MLP forward with ``P('tp', None)`` input/output."""
    m_all = tp_sp_allgather(lax, m_local, tp_axis, tp_size)
    dt = jnp.bfloat16 if tp_layer.shared_dn_w.dtype != jnp.float32 else jnp.float32
    m_in = jnp.asarray(m_all, dt)
    gu_f8 = tp_layer.shared_gu_f8 if use_fp8 else None
    dn_f8 = tp_layer.shared_dn_f8 if use_fp8 else None
    gu = lin_mod.fp8_dense_dot(m_in, tp_layer.shared_gu_w, gu_f8, lax=lax, jnp=jnp)
    sg, su = gu[:, :inter_loc], gu[:, inter_loc:]
    act = (sg * norms.sigmoid(sg, jnp=jnp)).astype(dt) * su.astype(dt)
    dn_part = lin_mod.fp8_dense_dot(act, tp_layer.shared_dn_w, dn_f8, lax=lax, jnp=jnp)
    dn_sp = tp_row_reduce_scatter(lax, dn_part, tp_axis, tp_size, scatter_dimension=0)
    gate_sp = norms.sigmoid(lin_mod.bf16_dot(jnp.asarray(m_local, dt), shared_gate_w, lax=lax, jnp=jnp), jnp=jnp)
    return (dn_sp.astype(jnp.float32) * gate_sp.astype(jnp.float32)).astype(jnp.float32)
