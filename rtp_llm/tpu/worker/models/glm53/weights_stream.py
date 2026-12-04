# -*- coding: utf-8 -*-
"""Streaming per-layer direct-to-sharded-HBM weight loader for GLM-5.3 trunk and MTP draft."""
from __future__ import annotations

import gc
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.base import linear
from rtp_llm.tpu.worker.quant import fp8
from rtp_llm.tpu.worker.runtime import spmd_mesh
from rtp_llm.tpu.worker.weights import remote_cache, safetensors_io as stio, spec_bind as sbind

from .config import (
    Glm53Geometry,
    Glm53LayerPlan,
    Glm53SpmdPlan,
    MtpDraftJitError,
    _DEFAULT_BLOCK_SHAPE,
    _phase_axes,
    build_jw_pspecs,
    pspec_for_leaf,
)
from .types import (
    Glm53DraftJaxWeights,
    Glm53IndexerJaxWeights,
    Glm53LayerJaxWeights,
    Glm53PhaseMeshes,
    Glm53StageJaxWeights,
    Glm53StageTopWeights,
)
from .weights import (
    _BufSource,
    _decode_bf16,
    _read_raw_scale,
    _read_scale_f32,
    _read_u8,
    bridge_expert_mxfp4_g32,
    gather_experts_nk_batches,
    open_glm53_source,
    pack_shared_dec_weights,
    requant_experts_nk_to_kn_block512_device,
)


def _dequant_fp8_dev(jax: Any, lax: Any, jnp: Any, w_u8: Any, sc: Any) -> Any:
    w_fp8 = lax.bitcast_convert_type(w_u8, jnp.float8_e4m3fn) if w_u8.dtype == jnp.uint8 else w_u8
    s_f32 = (lax.bitcast_convert_type(sc, jnp.bfloat16) if sc.dtype == jnp.uint16 else sc).astype(jnp.float32)
    br, bc = _DEFAULT_BLOCK_SHAPE
    rows, cols = int(w_fp8.shape[-2]), int(w_fp8.shape[-1])
    sr, sc_n = (rows + br - 1) // br, (cols + bc - 1) // bc
    pr, pc = sr * br - rows, sc_n * bc - cols
    wf = w_fp8.astype(jnp.float32)
    if pr or pc:
        wf = jnp.pad(wf, ((0, pr), (0, pc)))
    return (wf.reshape(sr, br, sc_n, bc) * s_f32.reshape(sr, 1, sc_n, 1)).reshape(sr * br, sc_n * bc)[:rows, :cols].astype(jnp.bfloat16)


def _load_raw_pair_on_dev(src: Any, prefix: str, ckpt_form: str, *, dev0: Any, jax: Any) -> Tuple[str, Any, Any]:
    import numpy as np

    w_name = f"{prefix}.weight"
    w_raw, dt = src.read_tensor(w_name), src.tensor_spec(w_name).dtype
    local_dev = spmd_mesh.ensure_local_device(jax, dev0)
    if dt == "BF16":
        u16 = np.asarray(w_raw, np.uint16) if np.asarray(w_raw).dtype == np.uint16 else np.asarray(w_raw).view(np.uint16)
        return dt, jax.device_put(u16, local_dev), None
    if dt == "F32":
        return dt, jax.device_put(np.asarray(w_raw, np.float32), local_dev), None
    if dt == "F8_E4M3":
        w_d = jax.device_put(np.asarray(w_raw, np.uint8), local_dev)
        s_d = jax.device_put(_read_raw_scale(src, prefix), local_dev)
        return dt, w_d, s_d
    raise ValueError(f"{w_name}: unsupported linear dtype {dt!r} (ckpt_form={ckpt_form!r})")


def _jit_cached(jit_cache: Optional[Dict[Any, Any]], ckey: Any, jax: Any, fn: Callable[..., Any], **jit_kw: Any) -> Any:
    if jit_cache is not None and ckey in jit_cache:
        return jit_cache[ckey]
    compiled = jax.jit(fn, **jit_kw)
    if jit_cache is not None:
        jit_cache[ckey] = compiled
    return compiled


def _dequant_run_dev(src: Any, prefix: str, ckpt_form: str, *, dev0: Any, jit_cache: Optional[Dict[Any, Any]], post_fn: Callable[[Any], Any], tag: Tuple[Any, ...], n_out: int) -> Any:
    jax, lax, jnp = sbind.require_worker_jax()
    dt, w_d, s_d = _load_raw_pair_on_dev(src, prefix, ckpt_form, dev0=dev0, jax=jax)
    sh = jax.sharding.SingleDeviceSharding(spmd_mesh.ensure_local_device(jax, dev0))
    out_sh = sh if n_out == 1 else (sh,) * n_out
    if dt == "F8_E4M3":
        ckey = (tag, dt, tuple(int(d) for d in w_d.shape), tuple(int(d) for d in s_d.shape), str(s_d.dtype), dev0)
        return _jit_cached(jit_cache, ckey, jax, lambda w, s: post_fn(_dequant_fp8_dev(jax, lax, jnp, w, s)), out_shardings=out_sh)(w_d, s_d)
    fn = (lambda a: post_fn(lax.bitcast_convert_type(a, jnp.bfloat16))) if dt == "BF16" else (lambda a: post_fn(a.astype(jnp.bfloat16)))
    return _jit_cached(jit_cache, (tag, dt, tuple(int(d) for d in w_d.shape), dev0), jax, fn, out_shardings=out_sh)(w_d)


def _load_linear_dequant(src: Any, prefix: str, ckpt_form: str, *, dev0: Any, use_tpu: bool, jit_cache: Optional[Dict[Any, Any]] = None) -> Any:
    _, _, jnp = sbind.require_worker_jax()
    if use_tpu:
        return _dequant_run_dev(src, prefix, ckpt_form, dev0=dev0, jit_cache=jit_cache, post_fn=lambda w: w, tag=("deq",), n_out=1)
    w_name = f"{prefix}.weight"
    w_raw, dt = src.read_tensor(w_name), src.tensor_spec(w_name).dtype
    if dt == "BF16":
        return jnp.asarray(_decode_bf16(w_raw), jnp.float32)
    if dt == "F32":
        return jnp.asarray(w_raw, jnp.float32)
    if dt == "F8_E4M3":
        return jnp.asarray(fp8.dequant_blockwise_fp8(w_raw, _read_scale_f32(src, prefix), block=128), jnp.float32)
    raise ValueError(f"{w_name}: unsupported linear dtype {dt!r} (ckpt_form={ckpt_form!r})")


def _load_bf16_or_f32(src: Any, name: str, *, dev0: Any, use_tpu: bool, target_dt: Any) -> Any:
    import numpy as np

    jax, _, jnp = sbind.require_worker_jax()
    dt, raw = src.tensor_spec(name).dtype, src.read_tensor(name)
    if dt == "BF16":
        if use_tpu:
            arr = sbind.bf16_u16_to_jax(raw, dev0)
            return arr if target_dt == jnp.bfloat16 else arr.astype(target_dt)
        return jnp.asarray(_decode_bf16(raw), target_dt)
    arr_np = np.asarray(raw, np.float32)
    return jax.device_put(arr_np, dev0).astype(target_dt) if (use_tpu and dev0 is not None) else jnp.asarray(arr_np, target_dt)


def _scatter_arr(arr: Any, leaf_name: str, *, mesh: Any, tp_ax: Optional[str], ep_ax: Any, dev0: Any) -> Any:
    import numpy as np

    jax, _, jnp = sbind.require_worker_jax()
    from jax.sharding import NamedSharding

    if mesh is None:
        if sbind._is_jax_array(arr):
            return arr if (dev0 is None or sbind.arr_single_device(arr) == dev0) else jax.device_put(arr, dev0)
        return jax.device_put(jnp.asarray(arr), dev0) if dev0 is not None else jnp.asarray(arr)
    ps = pspec_for_leaf(leaf_name, len(arr.shape), tp_axis=tp_ax, ep_axis=ep_ax)
    sh = NamedSharding(mesh, ps)
    if sbind._is_jax_array(arr) and spmd_mesh.is_sharding_fully_addressable(sh):
        return jax.device_put(arr, sh)
    if sbind._is_jax_array(arr) and all(p is None for p in ps) and len(arr.devices()) == 1:
        src_dev = sbind.arr_single_device(arr)
        return jax.make_array_from_single_device_arrays(
            arr.shape, sh, [arr if d == src_dev else jax.device_put(arr, d) for d in sh.addressable_devices]
        )
    arr_or_np = arr if sbind._is_jax_array(arr) else np.asarray(arr)
    return spmd_mesh.put_host_array_to_global_sharding(jax, arr_or_np, arr_or_np.shape, sh)


def _place_linear_2d(src: Any, prefix: str, leaf_name: str, ckpt_form: str, *, dev0: Any, mesh: Any, tp_ax: Optional[str], ep_ax: Any, use_tpu: bool, quantize: bool = True, jit_cache: Optional[Dict[Any, Any]] = None) -> Tuple[Any, Optional[Any]]:
    if use_tpu and quantize:
        wq, ws = _dequant_run_dev(src, prefix, ckpt_form, dev0=dev0, jit_cache=jit_cache, post_fn=linear.requant_2d_fp8, tag=("lin2d",), n_out=2)
        return _scatter_arr(wq, leaf_name, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0), _scatter_arr(ws, f"{leaf_name}_s", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
    w = _load_linear_dequant(src, prefix, ckpt_form, dev0=dev0, use_tpu=use_tpu, jit_cache=jit_cache)
    out = _scatter_arr(w, leaf_name, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
    del w
    return out, None


def _place_kv_b(src: Any, pre: str, geom: Glm53Geometry, ckpt_form: str, *, dev0: Any, mesh: Any, tp_ax: Optional[str], ep_ax: Any, use_tpu: bool, jit_cache: Optional[Dict[Any, Any]] = None) -> Tuple[Any, Optional[Any], Any, Optional[Any]]:
    _, _, jnp = sbind.require_worker_jax()
    nh, np_d, vh, kl = geom.n_heads, geom.nope, geom.v_head, geom.kv_lora
    if use_tpu:
        def _kvb_req(mat: Any) -> Tuple[Any, Any, Any, Any]:
            kvb = mat.reshape(nh, np_d + vh, kl)
            return (*linear.requant_3d_fp8(kvb[:, :np_d, :]), *linear.requant_3d_fp8(jnp.swapaxes(kvb[:, np_d:, :], -1, -2)))

        uk_q, uk_s, uv_q, uv_s = _dequant_run_dev(src, f"{pre}self_attn.kv_b_proj", ckpt_form, dev0=dev0, jit_cache=jit_cache, post_fn=_kvb_req, tag=("kvb", nh, np_d, vh, kl), n_out=4)
        return tuple(_scatter_arr(a, k, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0) for a, k in ((uk_q, "w_uk"), (uk_s, "w_uk_s"), (uv_q, "w_uv"), (uv_s, "w_uv_s")))
    kvb = _load_linear_dequant(src, f"{pre}self_attn.kv_b_proj", ckpt_form, dev0=dev0, use_tpu=use_tpu, jit_cache=jit_cache).reshape(nh, np_d + vh, kl)
    uk_raw, uv_raw = kvb[:, :np_d, :], jnp.swapaxes(kvb[:, np_d:, :], -1, -2)
    del kvb
    uk_out, uv_out = _scatter_arr(uk_raw, "w_uk", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0), _scatter_arr(uv_raw, "w_uv", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
    del uk_raw, uv_raw
    return uk_out, None, uv_out, None


def _stream_routed_experts(src: Any, pre: str, geom: Glm53Geometry, ckpt_form: str, *, mesh: Any, tp_ax: Optional[str], ep_ax: Any, dev0: Any, use_tpu: bool, jit_cache: Dict[Any, Any]) -> Tuple[Any, Optional[Any], Any, Optional[Any]]:
    jax, _, jnp = sbind.require_worker_jax()
    from jax.sharding import NamedSharding

    if mesh is None:
        addr_devs, idx_map, sh_w3, sh_s4, sh_s3 = [spmd_mesh.ensure_local_device(jax, dev0)], None, None, None, None
    else:
        sh_w3 = NamedSharding(mesh, pspec_for_leaf("w13", 3, tp_axis=tp_ax, ep_axis=ep_ax))
        sh_s4 = NamedSharding(mesh, pspec_for_leaf("w13_s", 4, tp_axis=tp_ax, ep_axis=ep_ax))
        sh_s3 = NamedSharding(mesh, pspec_for_leaf("w13_s", 3, tp_axis=tp_ax, ep_axis=ep_ax))
        addr_devs = list(sh_w3.addressable_devices)
        idx_map = sh_w3.addressable_devices_indices_map((geom.n_experts, 1, 1))
    if ckpt_form == "standard_fp8" and (geom.moe_inter % 128 != 0 or geom.hidden % 128 != 0):
        raise ValueError(f"standard_fp8 expert requant requires H={geom.hidden}, I={geom.moe_inter} divisible by 128")

    e_ranges = [range(0, geom.n_experts) if idx_map is None else range(*idx_map[d][0].indices(geom.n_experts)[:2]) for d in addr_devs]
    batches = gather_experts_nk_batches(src, pre, e_ranges, mixed=(ckpt_form != "standard_fp8"), spool=16)

    if ckpt_form == "standard_fp8":
        def _pair_req(w13: Any, s13: Any, w2: Any, s2: Any) -> Tuple[Any, Any, Any, Any]:
            return (*requant_experts_nk_to_kn_block512_device(w13, s13, jnp, block_size=512), *requant_experts_nk_to_kn_block512_device(w2, s2, jnp, block_size=512))

        if mesh is None:
            local_dev = spmd_mesh.ensure_local_device(jax, addr_devs[0])
            sh_1 = jax.sharding.SingleDeviceSharding(local_dev)
            w13_nk, s13_nk, w2_nk, s2_nk = (jax.device_put(x, local_dev) for x in batches[0])
            ckey = ("exp_pair_1dev", w13_nk.shape, s13_nk.shape, str(s13_nk.dtype), w2_nk.shape, s2_nk.shape, str(s2_nk.dtype), local_dev)
            return _jit_cached(jit_cache, ckey, jax, _pair_req, out_shardings=(sh_1, sh_1, sh_1, sh_1))(w13_nk, s13_nk, w2_nk, s2_nk)
        ldevs = [spmd_mesh.ensure_local_device(jax, d) for d in addr_devs]
        b0 = batches[0]
        g_nk = lambda arr: (geom.n_experts,) + tuple(int(d) for d in arr.shape[1:])
        w13_g = jax.make_array_from_single_device_arrays(g_nk(b0[0]), sh_w3, [jax.device_put(b[0], d) for b, d in zip(batches, ldevs)])
        s13_g = jax.make_array_from_single_device_arrays(g_nk(b0[1]), sh_s3, [jax.device_put(b[1], d) for b, d in zip(batches, ldevs)])
        w2_g = jax.make_array_from_single_device_arrays(g_nk(b0[2]), sh_w3, [jax.device_put(b[2], d) for b, d in zip(batches, ldevs)])
        s2_g = jax.make_array_from_single_device_arrays(g_nk(b0[3]), sh_s3, [jax.device_put(b[3], d) for b, d in zip(batches, ldevs)])
        ckey = ("exp_pair_mesh", w13_g.shape, s13_g.shape, str(s13_g.dtype), w2_g.shape, s2_g.shape, str(s2_g.dtype), tuple(sh_w3.spec), tuple(sh_s3.spec), tuple(sh_s4.spec), tuple(mesh.axis_names), tuple(mesh.devices.shape))
        return _jit_cached(jit_cache, ckey, jax, _pair_req, in_shardings=(sh_w3, sh_s3, sh_w3, sh_s3), out_shardings=(sh_w3, sh_s4, sh_w3, sh_s4))(w13_g, s13_g, w2_g, s2_g)

    w13_shards, s13_shards, w2_shards, s2_shards = [], [], [], []
    for dev, (w13_u8, s13_u8, w2_u8, s2_u8) in zip(addr_devs, batches):
        local_dev = spmd_mesh.ensure_local_device(jax, dev)
        with jax.default_device(local_dev):
            w13_d, s13_d = bridge_expert_mxfp4_g32(w13_u8, s13_u8, target_tpu=use_tpu)
            w2_d, s2_d = bridge_expert_mxfp4_g32(w2_u8, s2_u8, target_tpu=use_tpu)
        w13_shards.append(jax.device_put(w13_d, local_dev))
        s13_shards.append(jax.device_put(s13_d, local_dev))
        w2_shards.append(jax.device_put(w2_d, local_dev))
        s2_shards.append(jax.device_put(s2_d, local_dev))
    if mesh is None:
        return w13_shards[0], s13_shards[0], w2_shards[0], s2_shards[0]
    g_s = lambda s: (geom.n_experts,) + tuple(int(d) for d in s.shape[1:])
    return (
        jax.make_array_from_single_device_arrays(g_s(w13_shards[0]), sh_w3, w13_shards),
        jax.make_array_from_single_device_arrays(g_s(s13_shards[0]), sh_s3, s13_shards),
        jax.make_array_from_single_device_arrays(g_s(w2_shards[0]), sh_w3, w2_shards),
        jax.make_array_from_single_device_arrays(g_s(s2_shards[0]), sh_s3, s2_shards),
    )


def _stream_one_layer(src: Any, lid: int, geom: Glm53Geometry, lp: Glm53LayerPlan, ckpt_form: str, *, mesh: Any, tp_ax: Optional[str], ep_ax: Any, dev0: Any, use_tpu: bool, jit_cache: Dict[Any, Any], is_mtp: bool = False) -> Glm53LayerJaxWeights:
    import numpy as np

    _, _, jnp = sbind.require_worker_jax()
    pre, is_moe, is_full = f"model.layers.{lid}.", (is_mtp or lp.is_moe(lid)), (is_mtp or lp.is_full_indexer(lid))
    _norm = lambda sub: _scatter_arr(_load_bf16_or_f32(src, pre + sub, dev0=dev0, use_tpu=use_tpu, target_dt=jnp.float32), sub, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
    _lin = lambda sub, leaf, quantize=True: _place_linear_2d(src, pre + sub, leaf, ckpt_form, dev0=dev0, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, use_tpu=use_tpu, quantize=quantize, jit_cache=jit_cache)

    qa, qas = _lin("self_attn.q_a_proj", "q_a")
    qb, qbs = _lin("self_attn.q_b_proj", "q_b")
    kva, kvas = _lin("self_attn.kv_a_proj_with_mqa", "kv_a")
    wuk, wuks, wuv, wuvs = _place_kv_b(src, pre, geom, ckpt_form, dev0=dev0, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, use_tpu=use_tpu, jit_cache=jit_cache)
    op, ops = _lin("self_attn.o_proj", "o_proj")
    idx_w: Optional[Glm53IndexerJaxWeights] = None
    if is_full:
        iqb, iqbs = _lin("self_attn.indexer.wq_b", "idx_wq_b")
        iwk, iwks = _lin("self_attn.indexer.wk", "idx_wk")
        idx_w = Glm53IndexerJaxWeights(
            idx_wq_b=iqb, idx_wk=iwk,
            idx_kn_w=_norm("self_attn.indexer.k_norm.weight"),
            idx_kn_b=_norm("self_attn.indexer.k_norm.bias"),
            idx_wp=_norm("self_attn.indexer.weights_proj.weight"),
            idx_wq_b_s=iqbs, idx_wk_s=iwks,
        )

    common = dict(
        in_norm=_norm("input_layernorm.weight"), post_norm=_norm("post_attention_layernorm.weight"),
        q_a=qa, q_a_s=qas, q_a_norm=_norm("self_attn.q_a_layernorm.weight"), q_b=qb, q_b_s=qbs,
        kv_a=kva, kv_a_s=kvas, kv_a_norm=_norm("self_attn.kv_a_layernorm.weight"),
        w_uk=wuk, w_uk_s=wuks, w_uv=wuv, w_uv_s=wuvs, o_proj=op, o_proj_s=ops, indexer=idx_w,
    )
    if not is_moe:
        gt, gts = _lin("mlp.gate_proj", "gate")
        up, ups = _lin("mlp.up_proj", "up")
        dn, dns = _lin("mlp.down_proj", "down")
        return Glm53LayerJaxWeights(**common, gate=gt, gate_s=gts, up=up, up_s=ups, down=dn, down_s=dns)

    rw = _norm("mlp.gate.weight")
    rb = _norm("mlp.gate.e_score_correction_bias") if (pre + "mlp.gate.e_score_correction_bias") in src else _scatter_arr(np.zeros((geom.n_experts,), np.float32), "router_b", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
    sg, sgs = _lin("mlp.shared_experts.gate_proj", "sh_gate")
    su, sus = _lin("mlp.shared_experts.up_proj", "sh_up")
    sd, sds = _lin("mlp.shared_experts.down_proj", "sh_down")
    sgu = sgus = sdn = sdns = None
    if use_tpu and sgs is not None and sgs.ndim == 1 and sus is not None and sus.ndim == 1 and sds is not None and sds.ndim == 1:
        sgu, sgus, sdn, sdns = pack_shared_dec_weights(sg, sgs, su, sus, sd, sds)
        if mesh is not None:
            sgu, sgus, sdn, sdns = (_scatter_arr(v, k, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0) for v, k in ((sgu, "sh_gu_dec"), (sgus, "sh_gu_dec_s"), (sdn, "sh_down_dec"), (sdns, "sh_down_dec_s")))
    w13, w13_s, w2, w2_s = _stream_routed_experts(src, pre, geom, ckpt_form, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0, use_tpu=use_tpu, jit_cache=jit_cache)
    return Glm53LayerJaxWeights(**common, router_w=rw, router_b=rb, w13=w13, w13_s=w13_s, w2=w2, w2_s=w2_s, sh_gate=sg, sh_gate_s=sgs, sh_up=su, sh_up_s=sus, sh_down=sd, sh_down_s=sds, sh_gu_dec=sgu, sh_gu_dec_s=sgus, sh_down_dec=sdn, sh_down_dec_s=sdns)


def _load_top_tensor(src: remote_cache.TensorSource, name: str, *, mesh: Any, dev0: Any, use_tpu: bool, target_dt: Any) -> Any:
    if name not in src:
        return None
    return _scatter_arr(_load_bf16_or_f32(src, name, dev0=dev0, use_tpu=use_tpu, target_dt=target_dt), name, mesh=mesh, tp_ax=None, ep_ax=None, dev0=dev0)


def _local_expert_filter(geom: Glm53Geometry, *, mesh: Any, tp_ax: Optional[str], ep_ax: Any) -> Optional[FrozenSet[int]]:
    if mesh is None or ep_ax is None:
        return None
    from jax.sharding import NamedSharding

    sh_w3 = NamedSharding(mesh, pspec_for_leaf("w13", 3, tp_axis=tp_ax, ep_axis=ep_ax))
    idx_map = sh_w3.addressable_devices_indices_map((geom.n_experts, 1, 1))
    if not idx_map:
        return None
    return frozenset(
        int(e)
        for dev in sh_w3.addressable_devices
        if dev in idx_map
        for e in range(*idx_map[dev][0].indices(geom.n_experts)[:2])
    )


def _filter_layer_keys(keys: Iterable[str], lid: int, local_exps: Optional[FrozenSet[int]]) -> List[str]:
    pre = f"model.layers.{lid}."
    ex_pre = f"{pre}mlp.experts."
    out: List[str] = []
    for k in keys:
        if not k.startswith(pre):
            continue
        if local_exps is not None and k.startswith(ex_pre):
            rest = k[len(ex_pre) :]
            dot = rest.find(".")
            if dot > 0 and rest[:dot].isdigit() and int(rest[:dot]) not in local_exps:
                continue
        out.append(k)
    return out


def _stream_backbone_layers(src: remote_cache.TensorSource, geom: Glm53Geometry, lp: Glm53LayerPlan, ckpt_form: str, *, mesh: Any, tp_ax: Optional[str], ep_ax: Any, dev_of: Callable[[int], Any], use_tpu: bool, tag: str) -> Dict[int, Glm53LayerJaxWeights]:
    all_k = src.keys()
    local_exps = _local_expert_filter(geom, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax)
    layer_req = [(lid, _filter_layer_keys(all_k, int(lid), local_exps)) for lid in lp.backbone_layers()]
    layers: Dict[int, Glm53LayerJaxWeights] = {}
    jit_cache: Dict[Any, Any] = {}
    for idx, (lid, buf) in enumerate(remote_cache.iter_layer_buffers(src, layer_req, lookahead=4, allow_lru=False)):
        layers[int(lid)] = _stream_one_layer(_BufSource(src, buf), int(lid), geom, lp, ckpt_form, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev_of(int(lid)), use_tpu=use_tpu, jit_cache=jit_cache)
        buf.clear()
        if (idx & 7) == 7:
            stio.trim_host_memory(f"{tag}-l{lid}")
    stio.trim_host_memory(f"{tag}-done")
    return layers


def stream_spmd_weights(model_dir: str, geom: Glm53Geometry, lp: Glm53LayerPlan, plan: Glm53SpmdPlan, meshes: Glm53PhaseMeshes, *, cfg_map: Optional[Mapping[str, Any]] = None, use_tpu: bool = False, include_mtp: bool = False, primary_dev: Any = None) -> Tuple[str, Glm53StageJaxWeights, Glm53StageJaxWeights, str]:
    jax, _, jnp = sbind.require_worker_jax()
    src, _, ckpt_form = open_glm53_source(model_dir, cfg_map)
    phase = plan.primary_phase
    mesh = meshes.for_phase(phase)
    _, _, _, tp_ax, _, ep_ax, _, _ = _phase_axes(plan, mesh, phase)
    dev0 = spmd_mesh.ensure_local_device(jax, primary_dev if primary_dev is not None else list(mesh.devices.flat)[0])
    w_dt = jnp.bfloat16 if use_tpu else jnp.float32
    layers = _stream_backbone_layers(src, geom, lp, ckpt_form, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev_of=lambda _lid: dev0, use_tpu=use_tpu, tag="glm53-stream")
    ld_e, ld_h = lp.stage_first or (include_mtp and lp.stage_last), lp.stage_last
    stage_jw = Glm53StageJaxWeights(
        layers=layers,
        embed=_load_top_tensor(src, "model.embed_tokens.weight", mesh=mesh, dev0=dev0, use_tpu=use_tpu, target_dt=w_dt) if ld_e else None,
        final_norm=_load_top_tensor(src, "model.norm.weight", mesh=mesh, dev0=dev0, use_tpu=use_tpu, target_dt=jnp.float32) if ld_h else None,
        lm_head=_load_top_tensor(src, "lm_head.weight", mesh=mesh, dev0=dev0, use_tpu=use_tpu, target_dt=w_dt) if ld_h else None,
    )
    stage_ps = build_jw_pspecs(stage_jw, tp_axis=tp_ax, ep_axis=ep_ax)
    gc.collect()
    return phase, stage_jw, stage_ps, ckpt_form


def stream_rotate_weights(model_dir: str, geom: Glm53Geometry, lp: Glm53LayerPlan, layer_devices: Mapping[int, Any], *, stage_devs: Sequence[Any], cfg_map: Optional[Mapping[str, Any]] = None, use_tpu: bool = False) -> Tuple[Dict[int, Glm53LayerJaxWeights], Glm53StageTopWeights, str]:
    jax, _, jnp = sbind.require_worker_jax()
    src, _, ckpt_form = open_glm53_source(model_dir, cfg_map)
    w_dt = jnp.bfloat16 if use_tpu else jnp.float32
    layers = _stream_backbone_layers(src, geom, lp, ckpt_form, mesh=None, tp_ax=None, ep_ax=None, dev_of=lambda lid: spmd_mesh.ensure_local_device(jax, layer_devices[lid] if lid in layer_devices else stage_devs[0]), use_tpu=use_tpu, tag="glm53-rot")
    top = Glm53StageTopWeights(
        embed=_load_top_tensor(src, "model.embed_tokens.weight", mesh=None, dev0=stage_devs[0], use_tpu=use_tpu, target_dt=w_dt) if lp.stage_first else None,
        final_norm=_load_top_tensor(src, "model.norm.weight", mesh=None, dev0=stage_devs[-1], use_tpu=use_tpu, target_dt=jnp.float32) if lp.stage_last else None,
    )
    gc.collect()
    return layers, top, ckpt_form


def stream_draft_weights(model_dir: str, geom: Glm53Geometry, lp: Glm53LayerPlan, plan: Glm53SpmdPlan, meshes: Glm53PhaseMeshes, *, cfg_map: Optional[Mapping[str, Any]] = None, use_tpu: bool = False, trunk_embed: Optional[Any] = None, trunk_head: Optional[Any] = None, primary_dev: Any = None) -> Tuple[str, Glm53DraftJaxWeights, Glm53DraftJaxWeights]:
    if lp.mtp_layer is None:
        raise MtpDraftJitError("Glm53LayerPlan has no mtp_layer")
    jax, _, jnp = sbind.require_worker_jax()
    src, _, ckpt_form = open_glm53_source(model_dir, cfg_map)
    phase = plan.primary_phase
    mesh = meshes.for_phase(phase)
    _, _, _, tp_ax, _, ep_ax, _, _ = _phase_axes(plan, mesh, phase)
    dev0 = spmd_mesh.ensure_local_device(jax, primary_dev if primary_dev is not None else list(mesh.devices.flat)[0])
    mid = int(lp.mtp_layer)
    pre = f"model.layers.{mid}."
    mkeys = _filter_layer_keys(src.keys(), mid, _local_expert_filter(geom, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax))
    if not mkeys:
        raise MtpDraftJitError(f"Checkpoint has no MTP layer {mid} weights")
    w_dt = jnp.bfloat16 if use_tpu else jnp.float32
    jit_cache: Dict[Any, Any] = {}
    layer_w: Optional[Glm53LayerJaxWeights] = None
    enorm = hnorm = eh_proj = head_norm = head_w_own = None
    for _, buf in remote_cache.iter_layer_buffers(src, [(mid, mkeys)], lookahead=1, allow_lru=False):
        bsrc = _BufSource(src, buf)
        layer_w = _stream_one_layer(bsrc, mid, geom, lp, ckpt_form, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0, use_tpu=use_tpu, jit_cache=jit_cache, is_mtp=True)
        enorm = _scatter_arr(_load_bf16_or_f32(bsrc, f"{pre}enorm.weight", dev0=dev0, use_tpu=use_tpu, target_dt=jnp.float32), "enorm", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
        hnorm = _scatter_arr(_load_bf16_or_f32(bsrc, f"{pre}hnorm.weight", dev0=dev0, use_tpu=use_tpu, target_dt=jnp.float32), "hnorm", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
        eh_proj = _scatter_arr(_load_linear_dequant(bsrc, f"{pre}eh_proj", ckpt_form, dev0=dev0, use_tpu=use_tpu, jit_cache=jit_cache), "eh_proj", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
        head_norm = _scatter_arr(_load_bf16_or_f32(bsrc, f"{pre}shared_head.norm.weight", dev0=dev0, use_tpu=use_tpu, target_dt=jnp.float32), "head_norm", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
        if f"{pre}shared_head.head.weight" in bsrc:
            head_w_own = _scatter_arr(_load_bf16_or_f32(bsrc, f"{pre}shared_head.head.weight", dev0=dev0, use_tpu=use_tpu, target_dt=w_dt), "head_w", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
        buf.clear()
        stio.trim_host_memory("glm53-stream-mtp")
    assert layer_w is not None
    embed = spmd_mesh.zero_copy_mesh_alias(trunk_embed, mesh, ()) if trunk_embed is not None else _load_top_tensor(src, "model.embed_tokens.weight", mesh=mesh, dev0=dev0, use_tpu=use_tpu, target_dt=w_dt)
    head_w = head_w_own if head_w_own is not None else (spmd_mesh.zero_copy_mesh_alias(trunk_head, mesh, ()) if trunk_head is not None else _load_top_tensor(src, "lm_head.weight", mesh=mesh, dev0=dev0, use_tpu=use_tpu, target_dt=w_dt))
    draft_jw = Glm53DraftJaxWeights(layer=layer_w, enorm=enorm, hnorm=hnorm, eh_proj=eh_proj, head_norm=head_norm, embed=embed, head_w=head_w)
    draft_ps = build_jw_pspecs(draft_jw, tp_axis=tp_ax, ep_axis=ep_ax)
    gc.collect()
    return phase, draft_jw, draft_ps


def alias_pytree_to_phase(primary_jw: Any, plan: Glm53SpmdPlan, dst_mesh: Any, phase: str) -> Tuple[Any, Any]:
    jax, _, _ = sbind.require_worker_jax()
    _, _, _, tp_ax, _, ep_ax, _, _ = _phase_axes(plan, dst_mesh, phase)
    dst_ps = build_jw_pspecs(primary_jw, tp_axis=tp_ax, ep_axis=ep_ax)
    aliased = jax.tree_util.tree_map(lambda a, sp: None if a is None else spmd_mesh.zero_copy_mesh_alias(a, dst_mesh, tuple(sp)), primary_jw, dst_ps, is_leaf=lambda x: x is None)
    return aliased, dst_ps
