# -*- coding: utf-8 -*-
"""GLM-5.3 mixed MXFP4/FP8 checkpoint loader and per-layer JAX weight placement."""
from __future__ import annotations

from dataclasses import dataclass, replace
import gc
import json
import os
from typing import Any, Dict, List, Mapping, Optional, Tuple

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
)
from .types import (
    Glm53DraftJaxWeights,
    Glm53IndexerJaxWeights,
    Glm53LayerJaxWeights,
    Glm53StageJaxWeights,
)


@dataclass
class ExpertStacks:
    w13: Any
    w13_scale: Optional[Any]
    w2: Any
    w2_scale: Optional[Any]
    form: str = "mxfp4_g32"


@dataclass
class LayerWeights:
    layer_id: int
    is_moe: bool
    is_full_indexer: bool
    input_norm: Any
    post_attn_norm: Any
    q_a_proj: Any
    q_a_norm: Any
    q_b_proj: Any
    kv_a_proj: Any
    kv_a_norm: Any
    w_uk: Any
    w_uv: Any
    o_proj: Any
    idx_wq_b: Optional[Any] = None
    idx_wk: Optional[Any] = None
    idx_k_norm_w: Optional[Any] = None
    idx_k_norm_b: Optional[Any] = None
    idx_w_proj: Optional[Any] = None
    gate_proj: Optional[Any] = None
    up_proj: Optional[Any] = None
    down_proj: Optional[Any] = None
    router_w: Optional[Any] = None
    router_bias: Optional[Any] = None
    sh_gate: Optional[Any] = None
    sh_up: Optional[Any] = None
    sh_down: Optional[Any] = None
    experts: Optional[ExpertStacks] = None
    enorm: Optional[Any] = None
    hnorm: Optional[Any] = None
    eh_proj: Optional[Any] = None
    shared_head_norm: Optional[Any] = None
    shared_head_head: Optional[Any] = None


@dataclass
class RunnerWeights:
    geometry: Glm53Geometry
    ckpt_form: str
    embed_tokens: Optional[Any]
    final_norm: Optional[Any]
    lm_head: Optional[Any]
    layers: Dict[int, LayerWeights]
    mtp_layer: Optional[LayerWeights] = None


def _decode_bf16(arr: Any) -> Any:
    import numpy as np

    a = np.asarray(arr)
    return bf16_wire.bf16_u16_to_f32(a) if a.dtype == np.uint16 else a.astype(np.float32, copy=False)


def _dequant_linear(src: Any, prefix: str, ckpt_form: str) -> Any:
    import numpy as np

    w_name = f"{prefix}.weight"
    w_raw, dt = src.read_tensor(w_name), src.tensor_spec(w_name).dtype
    if dt in ("BF16", "F32"):
        return _decode_bf16(w_raw) if dt == "BF16" else np.asarray(w_raw, np.float32)
    if dt == "F8_E4M3":
        sc_name = f"{prefix}.weight_scale_inv" if f"{prefix}.weight_scale_inv" in src else f"{prefix}.scale"
        sc_raw, sc_dt = src.read_tensor(sc_name), src.tensor_spec(sc_name).dtype
        if sc_dt in ("F8_E8M0", "U8"):
            return mxfp.dequant_fp8_blockwise(w_raw, sc_raw, block_shape=_DEFAULT_BLOCK_SHAPE)
        return fp8.dequant_blockwise_fp8(w_raw, np.asarray(sc_raw, np.float32), block=128)
    raise ValueError(f"{w_name}: unsupported linear dtype {dt!r} (ckpt_form={ckpt_form!r})")


def requant_experts_kn_block512_device(
    w_kn_fp8: Any,
    s_kn_f32: Any,
    jnp: Any,
    *,
    block_size: int = 512,
) -> Tuple[Any, Any]:
    _, lax, _ = sbind.require_worker_jax()
    e_loc, k, n = int(w_kn_fp8.shape[0]), int(w_kn_fp8.shape[1]), int(w_kn_fp8.shape[2])
    sk, sn = int(s_kn_f32.shape[1]), int(s_kn_f32.shape[2])
    if k % sk != 0 or n % sn != 0:
        raise ValueError(f"Incompatible expert scale shape {tuple(s_kn_f32.shape)} for weight {tuple(w_kn_fp8.shape)}")
    if k % int(block_size) != 0:
        raise ValueError(f"K={k} must be divisible by block_size={block_size} for tokamax GMM")
    k_blk, n_blk = k // sk, n // sn
    wf = lax.bitcast_convert_type(w_kn_fp8, jnp.float8_e4m3fn) if w_kn_fp8.dtype == jnp.uint8 else w_kn_fp8
    w_f32 = (wf.astype(jnp.float32).reshape(e_loc, sk, k_blk, sn, n_blk) * s_kn_f32[:, :, None, :, None].astype(jnp.float32)).reshape(e_loc, k, n)
    g = k // int(block_size)
    w_grp = w_f32.reshape(e_loc, g, int(block_size), n)
    amax = jnp.max(jnp.abs(w_grp), axis=2, keepdims=True)
    sc = jnp.maximum(amax / jnp.float32(fp8.E4M3_MAX), jnp.float32(1e-12))
    wq = jnp.clip(w_grp / sc, -float(fp8.E4M3_MAX), float(fp8.E4M3_MAX)).reshape(e_loc, k, n).astype(jnp.float8_e4m3fn)
    return wq, sc.astype(jnp.float32)


def requant_experts_kn_block512_on_device(
    jax_mod: Any,
    jnp: Any,
    w_kn_u8: Any,
    s_kn_f32: Any,
    dev: Any,
    *,
    jit_cache: Optional[Dict[Any, Any]] = None,
    block_size: int = 512,
) -> Tuple[Any, Any]:
    local_dev = spmd_mesh.ensure_local_device(jax_mod, dev)
    sh = jax_mod.sharding.SingleDeviceSharding(local_dev)
    ckey = (local_dev, tuple(int(d) for d in w_kn_u8.shape), tuple(int(d) for d in s_kn_f32.shape), int(block_size))
    fn = None if (jit_cache is None or ckey not in jit_cache) else jit_cache[ckey]
    if fn is None:
        fn = jax_mod.jit(lambda w, s: requant_experts_kn_block512_device(w, s, jnp, block_size=block_size), out_shardings=(sh, sh))
        if jit_cache is not None:
            jit_cache[ckey] = fn
    return fn(jax_mod.device_put(w_kn_u8, local_dev), jax_mod.device_put(s_kn_f32, local_dev))


def _load_experts_layer(src: Any, pre: str, geom: Glm53Geometry, ckpt_form: str) -> ExpertStacks:
    import numpy as np

    e_r = range(geom.n_experts)
    if ckpt_form == "mixed":
        rd = lambda e, p, s: src.read_tensor(f"{pre}mlp.experts.{e}.{p}_proj.{s}").view(np.uint8)
        return ExpertStacks(
            np.concatenate([np.stack([rd(e, "gate", "weight") for e in e_r]), np.stack([rd(e, "up", "weight") for e in e_r])], axis=1),
            np.concatenate([np.stack([rd(e, "gate", "scale") for e in e_r]), np.stack([rd(e, "up", "scale") for e in e_r])], axis=1),
            np.stack([rd(e, "down", "weight") for e in e_r]),
            np.stack([rd(e, "down", "scale") for e in e_r]),
            "mxfp4_g32",
        )
    w13 = np.ascontiguousarray(np.swapaxes(np.stack([np.concatenate([_dequant_linear(src, f"{pre}mlp.experts.{e}.gate_proj", ckpt_form), _dequant_linear(src, f"{pre}mlp.experts.{e}.up_proj", ckpt_form)], axis=0) for e in e_r]).astype(np.float32), 1, 2))
    w2 = np.ascontiguousarray(np.swapaxes(np.stack([_dequant_linear(src, f"{pre}mlp.experts.{e}.down_proj", ckpt_form) for e in e_r]).astype(np.float32), 1, 2))
    return ExpertStacks(w13, None, w2, None, "f32_dequant")


def _load_one_layer(src: Any, lid: int, geom: Glm53Geometry, lp: Glm53LayerPlan, ckpt_form: str, *, is_mtp: bool = False) -> LayerWeights:
    import numpy as np

    pre = f"model.layers.{lid}."
    is_moe, is_full = (is_mtp or lp.is_moe(lid)), (is_mtp or lp.is_full_indexer(lid))
    bf = lambda s: _decode_bf16(src.read_tensor(pre + s))
    dq = lambda s: _dequant_linear(src, pre + s, ckpt_form)
    kvb = dq("self_attn.kv_b_proj").reshape(geom.n_heads, geom.nope + geom.v_head, geom.kv_lora)
    lw = LayerWeights(lid, is_moe, is_full, bf("input_layernorm.weight"), bf("post_attention_layernorm.weight"), dq("self_attn.q_a_proj"), bf("self_attn.q_a_layernorm.weight"), dq("self_attn.q_b_proj"), dq("self_attn.kv_a_proj_with_mqa"), bf("self_attn.kv_a_layernorm.weight"), np.ascontiguousarray(kvb[:, : geom.nope, :]), np.ascontiguousarray(kvb[:, geom.nope :, :].swapaxes(-1, -2)), dq("self_attn.o_proj"))
    if is_full:
        lw.idx_wq_b, lw.idx_wk, lw.idx_k_norm_w, lw.idx_k_norm_b, lw.idx_w_proj = dq("self_attn.indexer.wq_b"), dq("self_attn.indexer.wk"), bf("self_attn.indexer.k_norm.weight"), bf("self_attn.indexer.k_norm.bias"), bf("self_attn.indexer.weights_proj.weight")
    if not is_moe:
        lw.gate_proj, lw.up_proj, lw.down_proj = dq("mlp.gate_proj"), dq("mlp.up_proj"), dq("mlp.down_proj")
    else:
        lw.router_w = bf("mlp.gate.weight")
        lw.router_bias = bf("mlp.gate.e_score_correction_bias") if (pre + "mlp.gate.e_score_correction_bias") in src else np.zeros((geom.n_experts,), np.float32)
        lw.sh_gate, lw.sh_up, lw.sh_down = dq("mlp.shared_experts.gate_proj"), dq("mlp.shared_experts.up_proj"), dq("mlp.shared_experts.down_proj")
        lw.experts = _load_experts_layer(src, pre, geom, ckpt_form)
    if is_mtp:
        lw.enorm, lw.hnorm, lw.eh_proj, lw.shared_head_norm = bf("enorm.weight"), bf("hnorm.weight"), bf("eh_proj.weight"), bf("shared_head.norm.weight")
        if (pre + "shared_head.head.weight") in src:
            lw.shared_head_head = bf("shared_head.head.weight")
    return lw


class _BufSource:
    def __init__(self, base: remote_cache.TensorSource, buf: Dict[str, Any]) -> None:
        self._base, self._buf = base, buf

    def __contains__(self, name: str) -> bool:
        return name in self._buf or name in self._base

    def tensor_spec(self, name: str) -> Any:
        return self._base.tensor_spec(name)

    def read_tensor(self, name: str) -> Any:
        return self._buf[name] if name in self._buf else self._base.read_tensor(name, allow_lru=False)


class Glm53MixedCheckpointLoader:
    def __init__(self, model_dir: str, cfg_map: Optional[Mapping[str, Any]] = None) -> None:
        self.model_dir, self.cfg_map = str(model_dir), dict(cfg_map or {})
        with open(os.path.join(self.model_dir, "config.json"), "r", encoding="utf-8") as fh:
            self.raw_config: Dict[str, Any] = json.load(fh)
        self.ckpt_form = classify_quant_config(
            self.raw_config["quantization_config"] if "quantization_config" in self.raw_config else None,
            num_hidden_layers=self.raw_config["num_hidden_layers"] if "num_hidden_layers" in self.raw_config else None,
            num_nextn_predict_layers=int((self.raw_config["num_nextn_predict_layers"] if "num_nextn_predict_layers" in self.raw_config else 0) or 0),
        )
        self.source = remote_cache.TensorSource.from_config({**self.cfg_map, "model_path": self.model_dir})

    def load(self, geom: Glm53Geometry, lp: Glm53LayerPlan, *, include_mtp: bool = False, stage: Optional[pp_stage_slice.StageSelection] = None) -> RunnerWeights:
        ld_e = True if stage is None else bool(stage.is_first_stage)
        ld_h = True if stage is None else bool(stage.is_last_stage)
        all_k, layers = self.source.keys(), {}
        rd = lambda k, ok: (_decode_bf16(self.source.read_tensor(k, allow_lru=False)) if (ok and k in self.source) else None)
        layer_req = [(lid, [k for k in all_k if k.startswith(f"model.layers.{lid}.")]) for lid in lp.backbone_layers()]
        for lid, buf in remote_cache.iter_layer_buffers(self.source, layer_req, lookahead=1, allow_lru=False):
            layers[int(lid)] = _load_one_layer(_BufSource(self.source, buf), int(lid), geom, lp, self.ckpt_form)
            buf.clear()
            stio.trim_host_memory(f"glm53-load-l{lid}")
        mtp_lw = None
        if include_mtp and lp.mtp_layer is not None and ld_h:
            mid = int(lp.mtp_layer)
            mb = dict(self.source.iter_tensors([k for k in all_k if k.startswith(f"model.layers.{mid}.")], allow_lru=False))
            mtp_lw = _load_one_layer(_BufSource(self.source, mb), mid, geom, lp, self.ckpt_form, is_mtp=True)
            mb.clear()
            stio.trim_host_memory("glm53-load-mtp")
        return RunnerWeights(geom, self.ckpt_form, rd("model.embed_tokens.weight", ld_e or include_mtp), rd("model.norm.weight", ld_h), rd("lm_head.weight", ld_h or include_mtp), layers, mtp_lw)


def build_runner_weights(model_dir: str, geom: Glm53Geometry, lp: Glm53LayerPlan, *, include_mtp: bool = False, stage: Optional[pp_stage_slice.StageSelection] = None, cfg_map: Optional[Mapping[str, Any]] = None) -> RunnerWeights:
    return Glm53MixedCheckpointLoader(model_dir, cfg_map=cfg_map).load(geom, lp, include_mtp=include_mtp, stage=stage)


def is_mxfp4_g32(w: Any, s: Any) -> bool:
    return w is not None and s is not None and w.ndim == 3 and s.ndim == 3 and int(s.shape[-1]) * 16 == int(w.shape[-1])


def bridge_expert_mxfp4_g32(w_u8: Any, s_u8: Any, *, target_tpu: bool = False) -> Tuple[Any, Any]:
    _, _, jnp = sbind.require_worker_jax()
    return mxfp.ingest_ocp_mxfp4_g32(w_u8, s_u8, transpose_kn=True) if target_tpu else (jnp.asarray(w_u8, jnp.uint8), jnp.asarray(s_u8, jnp.uint8))


def load_mxfp4_stage_experts(exp: ExpertStacks, *, use_tpu: bool) -> Tuple[Any, Any, Any, Any]:
    _, _, jnp = sbind.require_worker_jax()
    if exp.form == "mxfp4_g32" and exp.w13_scale is not None and exp.w2_scale is not None:
        return (*bridge_expert_mxfp4_g32(exp.w13, exp.w13_scale, target_tpu=use_tpu), *bridge_expert_mxfp4_g32(exp.w2, exp.w2_scale, target_tpu=use_tpu))
    dt = jnp.bfloat16 if use_tpu else jnp.float32
    return jnp.asarray(exp.w13, dt), None, jnp.asarray(exp.w2, dt), None


def _put(arr: Optional[Any], dt: Any, dev: Any = None) -> Any:
    if arr is None:
        return None
    jax, _, jnp = sbind.require_worker_jax()
    out = jnp.asarray(arr, dtype=dt)
    return jax.device_put(out, dev) if dev is not None else out


def _layer_to_jax_weights(lw: LayerWeights, *, use_tpu: bool, device: Any = None) -> Glm53LayerJaxWeights:
    jax, _, jnp = sbind.require_worker_jax()
    w_dt = jnp.bfloat16 if use_tpu else jnp.float32
    idx_w = (
        Glm53IndexerJaxWeights(
            idx_wq_b=_put(lw.idx_wq_b, w_dt, device),
            idx_wk=_put(lw.idx_wk, w_dt, device),
            idx_kn_w=_put(lw.idx_k_norm_w, jnp.float32, device),
            idx_kn_b=_put(lw.idx_k_norm_b, jnp.float32, device),
            idx_wp=_put(lw.idx_w_proj, jnp.float32, device),
        )
        if lw.is_full_indexer
        else None
    )
    if not lw.is_moe:
        return Glm53LayerJaxWeights(
            in_norm=_put(lw.input_norm, jnp.float32, device),
            post_norm=_put(lw.post_attn_norm, jnp.float32, device),
            q_a=_put(lw.q_a_proj, w_dt, device),
            q_a_norm=_put(lw.q_a_norm, jnp.float32, device),
            q_b=_put(lw.q_b_proj, w_dt, device),
            kv_a=_put(lw.kv_a_proj, w_dt, device),
            kv_a_norm=_put(lw.kv_a_norm, jnp.float32, device),
            w_uk=_put(lw.w_uk, w_dt, device),
            w_uv=_put(lw.w_uv, w_dt, device),
            o_proj=_put(lw.o_proj, w_dt, device),
            indexer=idx_w,
            gate=_put(lw.gate_proj, w_dt, device),
            up=_put(lw.up_proj, w_dt, device),
            down=_put(lw.down_proj, w_dt, device),
        )
    assert lw.experts is not None
    w13, w13_s, w2, w2_s = load_mxfp4_stage_experts(lw.experts, use_tpu=use_tpu)
    if device is not None:
        w13, w2 = jax.device_put(w13, device), jax.device_put(w2, device)
        w13_s = None if w13_s is None else jax.device_put(w13_s, device)
        w2_s = None if w2_s is None else jax.device_put(w2_s, device)
    return Glm53LayerJaxWeights(
        in_norm=_put(lw.input_norm, jnp.float32, device),
        post_norm=_put(lw.post_attn_norm, jnp.float32, device),
        q_a=_put(lw.q_a_proj, w_dt, device),
        q_a_norm=_put(lw.q_a_norm, jnp.float32, device),
        q_b=_put(lw.q_b_proj, w_dt, device),
        kv_a=_put(lw.kv_a_proj, w_dt, device),
        kv_a_norm=_put(lw.kv_a_norm, jnp.float32, device),
        w_uk=_put(lw.w_uk, w_dt, device),
        w_uv=_put(lw.w_uv, w_dt, device),
        o_proj=_put(lw.o_proj, w_dt, device),
        indexer=idx_w,
        router_w=_put(lw.router_w, jnp.float32, device),
        router_b=_put(lw.router_bias, jnp.float32, device),
        w13=w13,
        w13_s=w13_s,
        w2=w2,
        w2_s=w2_s,
        sh_gate=_put(lw.sh_gate, w_dt, device),
        sh_up=_put(lw.sh_up, w_dt, device),
        sh_down=_put(lw.sh_down, w_dt, device),
    )


def build_jax_weights(weights: RunnerWeights, lp: Glm53LayerPlan, *, use_tpu: bool = False) -> Glm53StageJaxWeights:
    _, _, jnp = sbind.require_worker_jax()
    w_dt = jnp.bfloat16 if use_tpu else jnp.float32
    return Glm53StageJaxWeights(
        layers={l: _layer_to_jax_weights(weights.layers[l], use_tpu=use_tpu) for l in lp.backbone_layers()},
        embed=_put(weights.embed_tokens, w_dt),
        final_norm=_put(weights.final_norm, jnp.float32),
        lm_head=_put(weights.lm_head, w_dt),
    )


def build_draft_jax_weights(weights: RunnerWeights, *, use_tpu: bool = False) -> Glm53DraftJaxWeights:
    if weights.mtp_layer is None:
        raise MtpDraftJitError("RunnerWeights has no mtp_layer loaded")
    _, _, jnp = sbind.require_worker_jax()
    ml, w_dt = weights.mtp_layer, (jnp.bfloat16 if use_tpu else jnp.float32)
    return Glm53DraftJaxWeights(
        layer=_layer_to_jax_weights(ml, use_tpu=use_tpu),
        enorm=_put(ml.enorm, jnp.float32),
        hnorm=_put(ml.hnorm, jnp.float32),
        eh_proj=_put(ml.eh_proj, w_dt),
        head_norm=_put(ml.shared_head_norm, jnp.float32),
        embed=_put(weights.embed_tokens, w_dt),
        head_w=_put(ml.shared_head_head if ml.shared_head_head is not None else weights.lm_head, w_dt),
    )


def layer_groups(lp: Glm53LayerPlan) -> Tuple[List[int], List[int]]:
    b = lp.backbone_layers()
    return [i for i in b if lp.is_dense(i)], [i for i in b if lp.is_moe(i)]


def _requant_layer_tpu(lw: Glm53LayerJaxWeights) -> Glm53LayerJaxWeights:
    def _q2(a: Optional[Any], s: Optional[Any]) -> Tuple[Optional[Any], Optional[Any]]:
        return linear.requant_2d_fp8(a) if (a is not None and a.ndim == 2) else (a, s)

    def _q3(a: Optional[Any], s: Optional[Any]) -> Tuple[Optional[Any], Optional[Any]]:
        return linear.requant_3d_fp8(a) if (a is not None and a.ndim == 3) else (a, s)

    qa, qas = _q2(lw.q_a, lw.q_a_s)
    qb, qbs = _q2(lw.q_b, lw.q_b_s)
    kva, kvas = _q2(lw.kv_a, lw.kv_a_s)
    wuk, wuks = _q3(lw.w_uk, lw.w_uk_s)
    wuv, wuvs = _q3(lw.w_uv, lw.w_uv_s)
    op, ops = _q2(lw.o_proj, lw.o_proj_s)
    gt, gts = _q2(lw.gate, lw.gate_s)
    up, ups = _q2(lw.up, lw.up_s)
    dn, dns = _q2(lw.down, lw.down_s)
    sg, sgs = _q2(lw.sh_gate, lw.sh_gate_s)
    su, sus = _q2(lw.sh_up, lw.sh_up_s)
    sd, sds = _q2(lw.sh_down, lw.sh_down_s)
    idx_w = lw.indexer
    if idx_w is not None:
        iqb, iqbs = _q2(idx_w.idx_wq_b, idx_w.idx_wq_b_s)
        iwk, iwks = _q2(idx_w.idx_wk, idx_w.idx_wk_s)
        idx_w = idx_w._replace(idx_wq_b=iqb, idx_wq_b_s=iqbs, idx_wk=iwk, idx_wk_s=iwks)
    return lw._replace(
        q_a=qa, q_a_s=qas, q_b=qb, q_b_s=qbs, kv_a=kva, kv_a_s=kvas,
        w_uk=wuk, w_uk_s=wuks, w_uv=wuv, w_uv_s=wuvs, o_proj=op, o_proj_s=ops,
        indexer=idx_w, gate=gt, gate_s=gts, up=up, up_s=ups, down=dn, down_s=dns,
        sh_gate=sg, sh_gate_s=sgs, sh_up=su, sh_up_s=sus, sh_down=sd, sh_down_s=sds,
    )


def _build_per_layer_jw_phases(raw_jw: Glm53StageJaxWeights, lp: Glm53LayerPlan, plan: Glm53SpmdPlan, meshes: Mapping[str, Any], *, use_tpu: bool = False) -> Tuple[Dict[str, Glm53StageJaxWeights], Dict[str, Glm53StageJaxWeights]]:
    del lp
    jax, _, _ = sbind.require_worker_jax()
    from jax.sharding import NamedSharding

    prepped_layers = {int(lid): (_requant_layer_tpu(lw) if use_tpu else lw) for lid, lw in raw_jw.layers.items()}
    prepped = Glm53StageJaxWeights(layers=prepped_layers, embed=raw_jw.embed, final_norm=raw_jw.final_norm, lm_head=raw_jw.lm_head)
    by_phase: Dict[str, Glm53StageJaxWeights] = {}
    pspecs_by_phase: Dict[str, Glm53StageJaxWeights] = {}
    for phase in ("prefill", "decode"):
        mesh = meshes[phase]
        _, _, _, tp_ax, _, ep_ax, _, _ = _phase_axes(plan, mesh, phase)
        ps = build_jw_pspecs(prepped, tp_axis=tp_ax, ep_axis=ep_ax)
        by_phase[phase] = jax.tree_util.tree_map(lambda a, s: None if a is None else jax.device_put(a, NamedSharding(mesh, s)), prepped, ps, is_leaf=lambda x: x is None)
        pspecs_by_phase[phase] = ps
    gc.collect()
    return by_phase, pspecs_by_phase
