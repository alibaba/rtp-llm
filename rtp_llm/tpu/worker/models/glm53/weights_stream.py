# -*- coding: utf-8 -*-
"""Streaming per-layer direct-to-sharded-HBM weight loader for GLM-5.3 trunk and MTP draft."""
from __future__ import annotations

import gc
import json
import os
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.base import linear
from rtp_llm.tpu.worker.quant import fp8, mxfp
from rtp_llm.tpu.worker.runtime import bf16_wire, spmd_mesh
from rtp_llm.tpu.worker.weights import pp_stage_slice, remote_cache, safetensors_io as stio, spec_bind as sbind

from .config import (
    Glm53Geometry,
    Glm53LayerPlan,
    Glm53SpmdPlan,
    MtpDraftJitError,
    _DEFAULT_BLOCK_SHAPE,
    _phase_axes,
    build_jw_pspecs,
    classify_quant_config,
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
    _dequant_linear,
    bridge_expert_mxfp4_g32,
    requant_experts_kn_block512_on_device,
)


def _open_source(model_dir: str, cfg_map: Optional[Mapping[str, Any]]) -> Tuple[remote_cache.TensorSource, str]:
    m_dir = str(model_dir)
    with open(os.path.join(m_dir, "config.json"), "r", encoding="utf-8") as fh:
        raw_cfg: Dict[str, Any] = json.load(fh)
    ckpt_form = classify_quant_config(
        raw_cfg["quantization_config"] if "quantization_config" in raw_cfg else None,
        num_hidden_layers=raw_cfg["num_hidden_layers"] if "num_hidden_layers" in raw_cfg else None,
        num_nextn_predict_layers=int((raw_cfg["num_nextn_predict_layers"] if "num_nextn_predict_layers" in raw_cfg else 0) or 0),
    )
    src = remote_cache.TensorSource.from_config({**dict(cfg_map or {}), "model_path": m_dir})
    return src, ckpt_form


def _read_scale_f32(src: Any, prefix: str) -> Any:
    import numpy as np

    sc_name = f"{prefix}.weight_scale_inv" if f"{prefix}.weight_scale_inv" in src else f"{prefix}.scale"
    sc_raw, sc_dt = src.read_tensor(sc_name), src.tensor_spec(sc_name).dtype
    if sc_dt in ("F8_E8M0", "U8"):
        return mxfp.e8m0_to_fp32_host_bits(sc_raw)
    if sc_dt == "BF16":
        return bf16_wire.bf16_u16_to_f32(sc_raw)
    return np.asarray(sc_raw, np.float32)


def _load_linear_dequant(src: Any, prefix: str, ckpt_form: str, *, dev0: Any, use_tpu: bool) -> Any:
    import numpy as np

    _, _, jnp = sbind.require_worker_jax()
    w_name = f"{prefix}.weight"
    w_raw, dt = src.read_tensor(w_name), src.tensor_spec(w_name).dtype
    if dt == "BF16":
        return sbind.bf16_u16_to_jax(w_raw, dev0) if use_tpu else jnp.asarray(_decode_bf16(w_raw), jnp.float32)
    if dt == "F32":
        if use_tpu:
            return sbind.put_dev(np.asarray(w_raw, np.float32), dev0).astype(jnp.bfloat16)
        return jnp.asarray(w_raw, jnp.float32)
    if dt == "F8_E4M3":
        sc_f32 = _read_scale_f32(src, prefix)
        if use_tpu:
            return sbind.blockwise_dequant_fp8_to_bf16_jax(
                w_raw, sc_f32, block_size=_DEFAULT_BLOCK_SHAPE, device=dev0, out_dtype="bfloat16"
            )
        return jnp.asarray(fp8.dequant_blockwise_fp8(w_raw, sc_f32, block=128), jnp.float32)
    raise ValueError(f"{w_name}: unsupported linear dtype {dt!r} (ckpt_form={ckpt_form!r})")


def _load_bf16_or_f32(src: Any, name: str, *, dev0: Any, use_tpu: bool, target_dt: Any) -> Any:
    import numpy as np

    jax, _, jnp = sbind.require_worker_jax()
    dt = src.tensor_spec(name).dtype
    raw = src.read_tensor(name)
    if dt == "BF16":
        if use_tpu:
            arr = sbind.bf16_u16_to_jax(raw, dev0)
            return arr if target_dt == jnp.bfloat16 else arr.astype(target_dt)
        arr_np = _decode_bf16(raw)
        return jnp.asarray(arr_np, target_dt)
    arr_np = np.asarray(raw, np.float32)
    if use_tpu and dev0 is not None:
        return jax.device_put(arr_np, dev0).astype(target_dt)
    return jnp.asarray(arr_np, target_dt)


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
    if sbind._is_jax_array(arr):
        return jax.device_put(arr, sh)
    arr_np = np.asarray(arr)
    return spmd_mesh.put_host_array_to_global_sharding(jax, arr_np, arr_np.shape, sh)


def _place_linear_2d(
    src: Any,
    prefix: str,
    leaf_name: str,
    ckpt_form: str,
    *,
    dev0: Any,
    mesh: Any,
    tp_ax: Optional[str],
    ep_ax: Any,
    use_tpu: bool,
    quantize: bool = True,
) -> Tuple[Any, Optional[Any]]:
    w = _load_linear_dequant(src, prefix, ckpt_form, dev0=dev0, use_tpu=use_tpu)
    if use_tpu and quantize:
        wq, ws = linear.requant_2d_fp8(w)
        del w
        return (
            _scatter_arr(wq, leaf_name, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0),
            _scatter_arr(ws, f"{leaf_name}_s", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0),
        )
    out = _scatter_arr(w, leaf_name, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
    del w
    return out, None


def _place_kv_b(
    src: Any,
    pre: str,
    geom: Glm53Geometry,
    ckpt_form: str,
    *,
    dev0: Any,
    mesh: Any,
    tp_ax: Optional[str],
    ep_ax: Any,
    use_tpu: bool,
) -> Tuple[Any, Optional[Any], Any, Optional[Any]]:
    _, _, jnp = sbind.require_worker_jax()
    kvb = _load_linear_dequant(src, f"{pre}self_attn.kv_b_proj", ckpt_form, dev0=dev0, use_tpu=use_tpu).reshape(
        geom.n_heads, geom.nope + geom.v_head, geom.kv_lora
    )
    uk_raw = kvb[:, : geom.nope, :]
    uv_raw = jnp.swapaxes(kvb[:, geom.nope :, :], -1, -2)
    del kvb
    if use_tpu:
        uk_q, uk_s = linear.requant_3d_fp8(uk_raw)
        uv_q, uv_s = linear.requant_3d_fp8(uv_raw)
        del uk_raw, uv_raw
        return (
            _scatter_arr(uk_q, "w_uk", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0),
            _scatter_arr(uk_s, "w_uk_s", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0),
            _scatter_arr(uv_q, "w_uv", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0),
            _scatter_arr(uv_s, "w_uv_s", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0),
        )
    uk_out = _scatter_arr(uk_raw, "w_uk", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
    uv_out = _scatter_arr(uv_raw, "w_uv", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
    del uk_raw, uv_raw
    return uk_out, None, uv_out, None


def _read_u8(src: Any, name: str) -> Any:
    import numpy as np

    return np.asarray(src.read_tensor(name)).view(np.uint8)


def _stream_routed_experts(
    src: Any,
    pre: str,
    geom: Glm53Geometry,
    ckpt_form: str,
    *,
    mesh: Any,
    tp_ax: Optional[str],
    ep_ax: Any,
    dev0: Any,
    use_tpu: bool,
    jit_cache: Dict[Any, Any],
) -> Tuple[Any, Optional[Any], Any, Optional[Any]]:
    import numpy as np

    jax, _, jnp = sbind.require_worker_jax()
    from jax.sharding import NamedSharding

    if mesh is None:
        addr_devs = [spmd_mesh.ensure_local_device(jax, dev0)]
        idx_map: Optional[Dict[Any, Tuple[slice, ...]]] = None
        sh_w3 = sh_s4 = sh_s3 = None
    else:
        sh_w3 = NamedSharding(mesh, pspec_for_leaf("w13", 3, tp_axis=tp_ax, ep_axis=ep_ax))
        sh_s4 = NamedSharding(mesh, pspec_for_leaf("w13_s", 4, tp_axis=tp_ax, ep_axis=ep_ax))
        sh_s3 = NamedSharding(mesh, pspec_for_leaf("w13_s", 3, tp_axis=tp_ax, ep_axis=ep_ax))
        addr_devs = list(sh_w3.addressable_devices)
        idx_map = sh_w3.addressable_devices_indices_map((geom.n_experts, 1, 1))

    w13_shards: List[Any] = []
    s13_shards: List[Any] = []
    w2_shards: List[Any] = []
    s2_shards: List[Any] = []

    if ckpt_form == "standard_fp8":
        if geom.moe_inter % 128 != 0 or geom.hidden % 128 != 0:
            raise ValueError(f"standard_fp8 expert requant requires H={geom.hidden}, I={geom.moe_inter} divisible by 128")
        for dev in addr_devs:
            e_lo, e_hi = (0, geom.n_experts) if idx_map is None else idx_map[dev][0].indices(geom.n_experts)[:2]
            e_range = range(e_lo, e_hi)
            w13_nk = np.concatenate(
                [
                    np.stack([_read_u8(src, f"{pre}mlp.experts.{e}.gate_proj.weight") for e in e_range]),
                    np.stack([_read_u8(src, f"{pre}mlp.experts.{e}.up_proj.weight") for e in e_range]),
                ],
                axis=1,
            )
            s13_nk = np.concatenate(
                [
                    np.stack([_read_scale_f32(src, f"{pre}mlp.experts.{e}.gate_proj") for e in e_range]),
                    np.stack([_read_scale_f32(src, f"{pre}mlp.experts.{e}.up_proj") for e in e_range]),
                ],
                axis=1,
            )
            w13_kn = np.ascontiguousarray(np.swapaxes(w13_nk, 1, 2))
            s13_kn = np.ascontiguousarray(np.swapaxes(s13_nk, 1, 2))
            del w13_nk, s13_nk
            w13_q_d, s13_q_d = requant_experts_kn_block512_on_device(
                jax, jnp, w13_kn, s13_kn, dev, jit_cache=jit_cache, block_size=512
            )
            del w13_kn, s13_kn

            w2_nk = np.stack([_read_u8(src, f"{pre}mlp.experts.{e}.down_proj.weight") for e in e_range])
            s2_nk = np.stack([_read_scale_f32(src, f"{pre}mlp.experts.{e}.down_proj") for e in e_range])
            w2_kn = np.ascontiguousarray(np.swapaxes(w2_nk, 1, 2))
            s2_kn = np.ascontiguousarray(np.swapaxes(s2_nk, 1, 2))
            del w2_nk, s2_nk
            w2_q_d, s2_q_d = requant_experts_kn_block512_on_device(
                jax, jnp, w2_kn, s2_kn, dev, jit_cache=jit_cache, block_size=512
            )
            del w2_kn, s2_kn

            w13_shards.append(w13_q_d)
            s13_shards.append(s13_q_d)
            w2_shards.append(w2_q_d)
            s2_shards.append(s2_q_d)

        if mesh is None:
            return w13_shards[0], s13_shards[0], w2_shards[0], s2_shards[0]
        g_w13 = (geom.n_experts, geom.hidden, 2 * geom.moe_inter)
        g_s13 = (geom.n_experts, geom.hidden // 512, 1, 2 * geom.moe_inter)
        g_w2 = (geom.n_experts, geom.moe_inter, geom.hidden)
        g_s2 = (geom.n_experts, geom.moe_inter // 512, 1, geom.hidden)
        return (
            jax.make_array_from_single_device_arrays(g_w13, sh_w3, w13_shards),
            jax.make_array_from_single_device_arrays(g_s13, sh_s4, s13_shards),
            jax.make_array_from_single_device_arrays(g_w2, sh_w3, w2_shards),
            jax.make_array_from_single_device_arrays(g_s2, sh_s4, s2_shards),
        )

    # mixed MXFP4 path
    for dev in addr_devs:
        e_lo, e_hi = (0, geom.n_experts) if idx_map is None else idx_map[dev][0].indices(geom.n_experts)[:2]
        e_range = range(e_lo, e_hi)
        w13_u8 = np.concatenate(
            [
                np.stack([_read_u8(src, f"{pre}mlp.experts.{e}.gate_proj.weight") for e in e_range]),
                np.stack([_read_u8(src, f"{pre}mlp.experts.{e}.up_proj.weight") for e in e_range]),
            ],
            axis=1,
        )
        s13_u8 = np.concatenate(
            [
                np.stack([_read_u8(src, f"{pre}mlp.experts.{e}.gate_proj.scale") for e in e_range]),
                np.stack([_read_u8(src, f"{pre}mlp.experts.{e}.up_proj.scale") for e in e_range]),
            ],
            axis=1,
        )
        w2_u8 = np.stack([_read_u8(src, f"{pre}mlp.experts.{e}.down_proj.weight") for e in e_range])
        s2_u8 = np.stack([_read_u8(src, f"{pre}mlp.experts.{e}.down_proj.scale") for e in e_range])
        local_dev = spmd_mesh.ensure_local_device(jax, dev)
        with jax.default_device(local_dev):
            w13_d, s13_d = bridge_expert_mxfp4_g32(w13_u8, s13_u8, target_tpu=use_tpu)
            w2_d, s2_d = bridge_expert_mxfp4_g32(w2_u8, s2_u8, target_tpu=use_tpu)
        del w13_u8, s13_u8, w2_u8, s2_u8
        w13_shards.append(jax.device_put(w13_d, local_dev))
        s13_shards.append(jax.device_put(s13_d, local_dev))
        w2_shards.append(jax.device_put(w2_d, local_dev))
        s2_shards.append(jax.device_put(s2_d, local_dev))

    if mesh is None:
        return w13_shards[0], s13_shards[0], w2_shards[0], s2_shards[0]
    g_w13 = (geom.n_experts,) + tuple(int(d) for d in w13_shards[0].shape[1:])
    g_s13 = (geom.n_experts,) + tuple(int(d) for d in s13_shards[0].shape[1:])
    g_w2 = (geom.n_experts,) + tuple(int(d) for d in w2_shards[0].shape[1:])
    g_s2 = (geom.n_experts,) + tuple(int(d) for d in s2_shards[0].shape[1:])
    return (
        jax.make_array_from_single_device_arrays(g_w13, sh_w3, w13_shards),
        jax.make_array_from_single_device_arrays(g_s13, sh_s3, s13_shards),
        jax.make_array_from_single_device_arrays(g_w2, sh_w3, w2_shards),
        jax.make_array_from_single_device_arrays(g_s2, sh_s3, s2_shards),
    )


def _stream_one_layer(
    src: Any,
    lid: int,
    geom: Glm53Geometry,
    lp: Glm53LayerPlan,
    ckpt_form: str,
    *,
    mesh: Any,
    tp_ax: Optional[str],
    ep_ax: Any,
    dev0: Any,
    use_tpu: bool,
    jit_cache: Dict[Any, Any],
    is_mtp: bool = False,
) -> Glm53LayerJaxWeights:
    import numpy as np

    _, _, jnp = sbind.require_worker_jax()
    pre = f"model.layers.{lid}."
    is_moe = is_mtp or lp.is_moe(lid)
    is_full = is_mtp or lp.is_full_indexer(lid)

    def _norm(sub: str) -> Any:
        arr = _load_bf16_or_f32(src, pre + sub, dev0=dev0, use_tpu=use_tpu, target_dt=jnp.float32)
        return _scatter_arr(arr, sub, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)

    def _lin(sub: str, leaf: str, *, quantize: bool = True) -> Tuple[Any, Optional[Any]]:
        return _place_linear_2d(
            src, pre + sub, leaf, ckpt_form, dev0=dev0, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, use_tpu=use_tpu, quantize=quantize
        )

    qa, qas = _lin("self_attn.q_a_proj", "q_a")
    qb, qbs = _lin("self_attn.q_b_proj", "q_b")
    kva, kvas = _lin("self_attn.kv_a_proj_with_mqa", "kv_a")
    wuk, wuks, wuv, wuvs = _place_kv_b(src, pre, geom, ckpt_form, dev0=dev0, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, use_tpu=use_tpu)
    op, ops = _lin("self_attn.o_proj", "o_proj")

    idx_w: Optional[Glm53IndexerJaxWeights] = None
    if is_full:
        iqb, iqbs = _lin("self_attn.indexer.wq_b", "idx_wq_b")
        iwk, iwks = _lin("self_attn.indexer.wk", "idx_wk")
        idx_w = Glm53IndexerJaxWeights(
            idx_wq_b=iqb,
            idx_wq_b_s=iqbs,
            idx_wk=iwk,
            idx_wk_s=iwks,
            idx_kn_w=_norm("self_attn.indexer.k_norm.weight"),
            idx_kn_b=_norm("self_attn.indexer.k_norm.bias"),
            idx_wp=_norm("self_attn.indexer.weights_proj.weight"),
        )

    if not is_moe:
        gt, gts = _lin("mlp.gate_proj", "gate")
        up, ups = _lin("mlp.up_proj", "up")
        dn, dns = _lin("mlp.down_proj", "down")
        return Glm53LayerJaxWeights(
            in_norm=_norm("input_layernorm.weight"),
            post_norm=_norm("post_attention_layernorm.weight"),
            q_a=qa, q_a_s=qas, q_a_norm=_norm("self_attn.q_a_layernorm.weight"),
            q_b=qb, q_b_s=qbs,
            kv_a=kva, kv_a_s=kvas, kv_a_norm=_norm("self_attn.kv_a_layernorm.weight"),
            w_uk=wuk, w_uk_s=wuks, w_uv=wuv, w_uv_s=wuvs, o_proj=op, o_proj_s=ops,
            indexer=idx_w,
            gate=gt, gate_s=gts, up=up, up_s=ups, down=dn, down_s=dns,
        )

    rw = _norm("mlp.gate.weight")
    if (pre + "mlp.gate.e_score_correction_bias") in src:
        rb = _norm("mlp.gate.e_score_correction_bias")
    else:
        rb = _scatter_arr(np.zeros((geom.n_experts,), np.float32), "router_b", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
    sg, sgs = _lin("mlp.shared_experts.gate_proj", "sh_gate")
    su, sus = _lin("mlp.shared_experts.up_proj", "sh_up")
    sd, sds = _lin("mlp.shared_experts.down_proj", "sh_down")
    w13, w13_s, w2, w2_s = _stream_routed_experts(
        src, pre, geom, ckpt_form, mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0, use_tpu=use_tpu, jit_cache=jit_cache
    )
    return Glm53LayerJaxWeights(
        in_norm=_norm("input_layernorm.weight"),
        post_norm=_norm("post_attention_layernorm.weight"),
        q_a=qa, q_a_s=qas, q_a_norm=_norm("self_attn.q_a_layernorm.weight"),
        q_b=qb, q_b_s=qbs,
        kv_a=kva, kv_a_s=kvas, kv_a_norm=_norm("self_attn.kv_a_layernorm.weight"),
        w_uk=wuk, w_uk_s=wuks, w_uv=wuv, w_uv_s=wuvs, o_proj=op, o_proj_s=ops,
        indexer=idx_w,
        router_w=rw, router_b=rb,
        w13=w13, w13_s=w13_s, w2=w2, w2_s=w2_s,
        sh_gate=sg, sh_gate_s=sgs, sh_up=su, sh_up_s=sus, sh_down=sd, sh_down_s=sds,
    )


def _load_top_tensor(src: remote_cache.TensorSource, name: str, *, mesh: Any, dev0: Any, use_tpu: bool, target_dt: Any) -> Any:
    if name not in src:
        return None
    arr = _load_bf16_or_f32(src, name, dev0=dev0, use_tpu=use_tpu, target_dt=target_dt)
    return _scatter_arr(arr, name, mesh=mesh, tp_ax=None, ep_ax=None, dev0=dev0)


def stream_spmd_weights(
    model_dir: str,
    geom: Glm53Geometry,
    lp: Glm53LayerPlan,
    plan: Glm53SpmdPlan,
    meshes: Glm53PhaseMeshes,
    *,
    cfg_map: Optional[Mapping[str, Any]] = None,
    use_tpu: bool = False,
    include_mtp: bool = False,
    primary_dev: Any = None,
) -> Tuple[str, Glm53StageJaxWeights, Glm53StageJaxWeights, str]:
    jax, _, jnp = sbind.require_worker_jax()
    src, ckpt_form = _open_source(model_dir, cfg_map)
    phase = plan.primary_phase
    mesh = meshes.for_phase(phase)
    _, _, _, tp_ax, _, ep_ax, _, _ = _phase_axes(plan, mesh, phase)
    dev0 = spmd_mesh.ensure_local_device(jax, primary_dev if primary_dev is not None else list(mesh.devices.flat)[0])
    w_dt = jnp.bfloat16 if use_tpu else jnp.float32
    all_k = src.keys()
    layer_req = [(lid, [k for k in all_k if k.startswith(f"model.layers.{lid}.")]) for lid in lp.backbone_layers()]
    layers: Dict[int, Glm53LayerJaxWeights] = {}
    jit_cache: Dict[Any, Any] = {}
    for lid, buf in remote_cache.iter_layer_buffers(src, layer_req, lookahead=1, allow_lru=False):
        layers[int(lid)] = _stream_one_layer(
            _BufSource(src, buf), int(lid), geom, lp, ckpt_form,
            mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0, use_tpu=use_tpu, jit_cache=jit_cache,
        )
        buf.clear()
        stio.trim_host_memory(f"glm53-stream-l{lid}")

    ld_e = lp.stage_first or (include_mtp and lp.stage_last)
    ld_h = lp.stage_last
    embed = _load_top_tensor(src, "model.embed_tokens.weight", mesh=mesh, dev0=dev0, use_tpu=use_tpu, target_dt=w_dt) if ld_e else None
    final_norm = _load_top_tensor(src, "model.norm.weight", mesh=mesh, dev0=dev0, use_tpu=use_tpu, target_dt=jnp.float32) if ld_h else None
    lm_head = _load_top_tensor(src, "lm_head.weight", mesh=mesh, dev0=dev0, use_tpu=use_tpu, target_dt=w_dt) if ld_h else None
    stage_jw = Glm53StageJaxWeights(layers=layers, embed=embed, final_norm=final_norm, lm_head=lm_head)
    stage_ps = build_jw_pspecs(stage_jw, tp_axis=tp_ax, ep_axis=ep_ax)
    gc.collect()
    return phase, stage_jw, stage_ps, ckpt_form


def stream_rotate_weights(
    model_dir: str,
    geom: Glm53Geometry,
    lp: Glm53LayerPlan,
    layer_devices: Mapping[int, Any],
    *,
    stage_devs: Sequence[Any],
    cfg_map: Optional[Mapping[str, Any]] = None,
    use_tpu: bool = False,
) -> Tuple[Dict[int, Glm53LayerJaxWeights], Glm53StageTopWeights, str]:
    jax, _, jnp = sbind.require_worker_jax()
    src, ckpt_form = _open_source(model_dir, cfg_map)
    w_dt = jnp.bfloat16 if use_tpu else jnp.float32
    all_k = src.keys()
    layer_req = [(lid, [k for k in all_k if k.startswith(f"model.layers.{lid}.")]) for lid in lp.backbone_layers()]
    layers: Dict[int, Glm53LayerJaxWeights] = {}
    jit_cache: Dict[Any, Any] = {}
    for lid, buf in remote_cache.iter_layer_buffers(src, layer_req, lookahead=1, allow_lru=False):
        dev = spmd_mesh.ensure_local_device(jax, layer_devices[int(lid)] if int(lid) in layer_devices else stage_devs[0])
        layers[int(lid)] = _stream_one_layer(
            _BufSource(src, buf), int(lid), geom, lp, ckpt_form,
            mesh=None, tp_ax=None, ep_ax=None, dev0=dev, use_tpu=use_tpu, jit_cache=jit_cache,
        )
        buf.clear()
        stio.trim_host_memory(f"glm53-rot-l{lid}")
    top = Glm53StageTopWeights(
        embed=_load_top_tensor(src, "model.embed_tokens.weight", mesh=None, dev0=stage_devs[0], use_tpu=use_tpu, target_dt=w_dt) if lp.stage_first else None,
        final_norm=_load_top_tensor(src, "model.norm.weight", mesh=None, dev0=stage_devs[-1], use_tpu=use_tpu, target_dt=jnp.float32) if lp.stage_last else None,
    )
    gc.collect()
    return layers, top, ckpt_form


def stream_draft_weights(
    model_dir: str,
    geom: Glm53Geometry,
    lp: Glm53LayerPlan,
    plan: Glm53SpmdPlan,
    meshes: Glm53PhaseMeshes,
    *,
    cfg_map: Optional[Mapping[str, Any]] = None,
    use_tpu: bool = False,
    trunk_embed: Optional[Any] = None,
    trunk_head: Optional[Any] = None,
    primary_dev: Any = None,
) -> Tuple[str, Glm53DraftJaxWeights, Glm53DraftJaxWeights]:
    if lp.mtp_layer is None:
        raise MtpDraftJitError("Glm53LayerPlan has no mtp_layer")
    jax, _, jnp = sbind.require_worker_jax()
    src, ckpt_form = _open_source(model_dir, cfg_map)
    phase = plan.primary_phase
    mesh = meshes.for_phase(phase)
    _, _, _, tp_ax, _, ep_ax, _, _ = _phase_axes(plan, mesh, phase)
    dev0 = spmd_mesh.ensure_local_device(jax, primary_dev if primary_dev is not None else list(mesh.devices.flat)[0])
    mid = int(lp.mtp_layer)
    pre = f"model.layers.{mid}."
    mkeys = [k for k in src.keys() if k.startswith(pre)]
    if not mkeys:
        raise MtpDraftJitError(f"Checkpoint has no MTP layer {mid} weights")
    w_dt = jnp.bfloat16 if use_tpu else jnp.float32
    jit_cache: Dict[Any, Any] = {}
    layer_w: Optional[Glm53LayerJaxWeights] = None
    enorm = hnorm = eh_proj = head_norm = head_w_own = None
    for _, buf in remote_cache.iter_layer_buffers(src, [(mid, mkeys)], lookahead=1, allow_lru=False):
        bsrc = _BufSource(src, buf)
        layer_w = _stream_one_layer(
            bsrc, mid, geom, lp, ckpt_form,
            mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0, use_tpu=use_tpu, jit_cache=jit_cache, is_mtp=True,
        )
        enorm = _scatter_arr(_load_bf16_or_f32(bsrc, f"{pre}enorm.weight", dev0=dev0, use_tpu=use_tpu, target_dt=jnp.float32), "enorm", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
        hnorm = _scatter_arr(_load_bf16_or_f32(bsrc, f"{pre}hnorm.weight", dev0=dev0, use_tpu=use_tpu, target_dt=jnp.float32), "hnorm", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
        eh_proj = _scatter_arr(_load_linear_dequant(bsrc, f"{pre}eh_proj", ckpt_form, dev0=dev0, use_tpu=use_tpu), "eh_proj", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
        head_norm = _scatter_arr(_load_bf16_or_f32(bsrc, f"{pre}shared_head.norm.weight", dev0=dev0, use_tpu=use_tpu, target_dt=jnp.float32), "head_norm", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
        if f"{pre}shared_head.head.weight" in bsrc:
            head_w_own = _scatter_arr(_load_bf16_or_f32(bsrc, f"{pre}shared_head.head.weight", dev0=dev0, use_tpu=use_tpu, target_dt=w_dt), "head_w", mesh=mesh, tp_ax=tp_ax, ep_ax=ep_ax, dev0=dev0)
        buf.clear()
        stio.trim_host_memory("glm53-stream-mtp")
    assert layer_w is not None
    if trunk_embed is not None:
        embed = spmd_mesh.zero_copy_mesh_alias(trunk_embed, mesh, ())
    else:
        embed = _load_top_tensor(src, "model.embed_tokens.weight", mesh=mesh, dev0=dev0, use_tpu=use_tpu, target_dt=w_dt)
    if head_w_own is not None:
        head_w = head_w_own
    elif trunk_head is not None:
        head_w = spmd_mesh.zero_copy_mesh_alias(trunk_head, mesh, ())
    else:
        head_w = _load_top_tensor(src, "lm_head.weight", mesh=mesh, dev0=dev0, use_tpu=use_tpu, target_dt=w_dt)
    draft_jw = Glm53DraftJaxWeights(layer=layer_w, enorm=enorm, hnorm=hnorm, eh_proj=eh_proj, head_norm=head_norm, embed=embed, head_w=head_w)
    draft_ps = build_jw_pspecs(draft_jw, tp_axis=tp_ax, ep_axis=ep_ax)
    gc.collect()
    return phase, draft_jw, draft_ps


def alias_pytree_to_phase(
    primary_jw: Any,
    plan: Glm53SpmdPlan,
    dst_mesh: Any,
    phase: str,
) -> Tuple[Any, Any]:
    jax, _, _ = sbind.require_worker_jax()
    _, _, _, tp_ax, _, ep_ax, _, _ = _phase_axes(plan, dst_mesh, phase)
    dst_ps = build_jw_pspecs(primary_jw, tp_axis=tp_ax, ep_axis=ep_ax)
    aliased = jax.tree_util.tree_map(
        lambda a, sp: None if a is None else spmd_mesh.zero_copy_mesh_alias(a, dst_mesh, tuple(sp)),
        primary_jw,
        dst_ps,
        is_leaf=lambda x: x is None,
    )
    return aliased, dst_ps
