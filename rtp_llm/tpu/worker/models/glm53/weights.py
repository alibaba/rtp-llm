# -*- coding: utf-8 -*-
"""GLM-5.3 mixed MXFP4/FP8 checkpoint loader and per-layer JAX weight placement."""
from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import os
from typing import Any, Dict, List, Mapping, Optional, Tuple

from rtp_llm.tpu.worker.modules.base import linear
from rtp_llm.tpu.worker.quant import fp8, mxfp
from rtp_llm.tpu.worker.runtime import bf16_wire, spmd_mesh
from rtp_llm.tpu.worker.weights import pp_stage_slice, remote_cache, spec_bind as sbind

from .config import (
    Glm53Geometry,
    Glm53LayerPlan,
    Glm53SpmdPlan,
    MtpDraftJitError,
    _DEFAULT_BLOCK_SHAPE,
    _phase_axes,
    classify_quant_config,
    pspec_for_leaf,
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
    w13 = np.stack([np.concatenate([_dequant_linear(src, f"{pre}mlp.experts.{e}.gate_proj", ckpt_form), _dequant_linear(src, f"{pre}mlp.experts.{e}.up_proj", ckpt_form)], axis=0) for e in e_r]).astype(np.float32)
    w2 = np.stack([_dequant_linear(src, f"{pre}mlp.experts.{e}.down_proj", ckpt_form) for e in e_r]).astype(np.float32)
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
        self.ckpt_form = classify_quant_config(self.raw_config.get("quantization_config"))
        self.source = remote_cache.TensorSource.from_config({**self.cfg_map, "model_path": self.model_dir})

    def load(self, geom: Glm53Geometry, lp: Glm53LayerPlan, *, include_mtp: bool = False, stage: Optional[pp_stage_slice.StageSelection] = None) -> RunnerWeights:
        ld_e = True if stage is None else bool(stage.is_first_stage)
        ld_h = True if stage is None else bool(stage.is_last_stage)
        all_k, layers = self.source.keys(), {}
        rd = lambda k, ok: (_decode_bf16(self.source.read_tensor(k, allow_lru=False)) if (ok and k in self.source) else None)
        layer_req = [(lid, [k for k in all_k if k.startswith(f"model.layers.{lid}.")]) for lid in lp.backbone_layers()]
        for lid, buf in remote_cache.iter_layer_buffers(self.source, layer_req, lookahead=2, allow_lru=False):
            layers[int(lid)] = _load_one_layer(_BufSource(self.source, buf), int(lid), geom, lp, self.ckpt_form)
            buf.clear()
        mtp_lw = None
        if include_mtp and lp.mtp_layer is not None and ld_h:
            mid = int(lp.mtp_layer)
            mb = dict(self.source.iter_tensors([k for k in all_k if k.startswith(f"model.layers.{mid}.")], allow_lru=False))
            mtp_lw = _load_one_layer(_BufSource(self.source, mb), mid, geom, lp, self.ckpt_form, is_mtp=True)
            mb.clear()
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


def _layer_to_jax_dict(lw: LayerWeights, *, use_tpu: bool, device: Any = None) -> Dict[str, Any]:
    jax, _, jnp = sbind.require_worker_jax()
    w_dt = jnp.bfloat16 if use_tpu else jnp.float32
    d: Dict[str, Any] = {
        "in_norm": _put(lw.input_norm, jnp.float32, device),
        "post_norm": _put(lw.post_attn_norm, jnp.float32, device),
        "q_a": _put(lw.q_a_proj, w_dt, device),
        "q_a_norm": _put(lw.q_a_norm, jnp.float32, device),
        "q_b": _put(lw.q_b_proj, w_dt, device),
        "kv_a": _put(lw.kv_a_proj, w_dt, device),
        "kv_a_norm": _put(lw.kv_a_norm, jnp.float32, device),
        "w_uk": _put(lw.w_uk, w_dt, device),
        "w_uv": _put(lw.w_uv, w_dt, device),
        "o_proj": _put(lw.o_proj, w_dt, device),
    }
    if lw.is_full_indexer:
        d.update({"idx_wq_b": _put(lw.idx_wq_b, w_dt, device), "idx_wk": _put(lw.idx_wk, w_dt, device), "idx_kn_w": _put(lw.idx_k_norm_w, jnp.float32, device), "idx_kn_b": _put(lw.idx_k_norm_b, jnp.float32, device), "idx_wp": _put(lw.idx_w_proj, jnp.float32, device)})
    if not lw.is_moe:
        d.update({"gate": _put(lw.gate_proj, w_dt, device), "up": _put(lw.up_proj, w_dt, device), "down": _put(lw.down_proj, w_dt, device)})
    else:
        assert lw.experts is not None
        w13, w13_s, w2, w2_s = load_mxfp4_stage_experts(lw.experts, use_tpu=use_tpu)
        if device is not None:
            w13, w2 = jax.device_put(w13, device), jax.device_put(w2, device)
            w13_s = None if w13_s is None else jax.device_put(w13_s, device)
            w2_s = None if w2_s is None else jax.device_put(w2_s, device)
        d.update({"router_w": _put(lw.router_w, jnp.float32, device), "router_b": _put(lw.router_bias, jnp.float32, device), "sh_gate": _put(lw.sh_gate, w_dt, device), "sh_up": _put(lw.sh_up, w_dt, device), "sh_down": _put(lw.sh_down, w_dt, device), "w13": w13, "w13_s": w13_s, "w2": w2, "w2_s": w2_s})
    return d


def build_jax_weights(weights: RunnerWeights, lp: Glm53LayerPlan, *, use_tpu: bool = False) -> Dict[str, Any]:
    _, _, jnp = sbind.require_worker_jax()
    w_dt = jnp.bfloat16 if use_tpu else jnp.float32
    return {"embed": _put(weights.embed_tokens, w_dt), "final_norm": _put(weights.final_norm, jnp.float32), "lm_head": _put(weights.lm_head, w_dt), "layers": {l: _layer_to_jax_dict(weights.layers[l], use_tpu=use_tpu) for l in lp.backbone_layers()}}


def build_draft_jax_weights(weights: RunnerWeights, *, use_tpu: bool = False) -> Dict[str, Any]:
    if weights.mtp_layer is None:
        raise MtpDraftJitError("RunnerWeights has no mtp_layer loaded")
    _, _, jnp = sbind.require_worker_jax()
    ml, w_dt = weights.mtp_layer, (jnp.bfloat16 if use_tpu else jnp.float32)
    return {"embed": _put(weights.embed_tokens, w_dt), "enorm": _put(ml.enorm, jnp.float32), "hnorm": _put(ml.hnorm, jnp.float32), "eh_proj": _put(ml.eh_proj, w_dt), "head_norm": _put(ml.shared_head_norm, jnp.float32), "head_w": _put(ml.shared_head_head if ml.shared_head_head is not None else weights.lm_head, w_dt), "layer": _layer_to_jax_dict(ml, use_tpu=use_tpu)}


def layer_groups(lp: Glm53LayerPlan) -> Tuple[List[int], List[int]]:
    b = lp.backbone_layers()
    return [i for i in b if lp.is_dense(i)], [i for i in b if lp.is_moe(i)]


def _requant_layer_tpu(ld: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(ld)
    for k in ("q_a", "q_b", "kv_a", "o_proj", "gate", "up", "down", "sh_gate", "sh_up", "sh_down", "idx_wq_b", "idx_wk"):
        if out.get(k) is not None and out[k].ndim == 2:
            out[k], out[f"{k}_s"] = linear.requant_2d_fp8(out[k])
    for k in ("w_uk", "w_uv"):
        if out.get(k) is not None and out[k].ndim == 3:
            out[k], out[f"{k}_s"] = linear.requant_3d_fp8(out[k])
    return out


def _build_per_layer_jw_phases(raw_jw: Dict[str, Any], lp: Glm53LayerPlan, plan: Glm53SpmdPlan, meshes: Mapping[str, Any], *, use_tpu: bool = False) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    del lp
    jax, _, _ = sbind.require_worker_jax()
    from jax.sharding import NamedSharding, PartitionSpec as P

    prepped = {int(lid): (_requant_layer_tpu(ld) if use_tpu else dict(ld)) for lid, ld in raw_jw["layers"].items()}
    by_phase, pspecs_by_phase = {}, {}
    for phase in ("prefill", "decode"):
        mesh = meshes[phase]
        _, _, _, tp_ax, _, ep_ax, _, _ = _phase_axes(plan, mesh, phase)
        rep = spmd_mesh.make_sharding(mesh, ())
        layers_d, layers_sp = {}, {}
        for lid, ld in prepped.items():
            l_sp = {k: (P() if (v is None or k.startswith("idx_")) else pspec_for_leaf(k, len(v.shape), tp_axis=tp_ax, ep_axis=ep_ax)) for k, v in ld.items()}
            layers_d[lid] = {k: (None if v is None else jax.device_put(v, NamedSharding(mesh, l_sp[k]))) for k, v in ld.items()}
            layers_sp[lid] = l_sp
        by_phase[phase] = {**{k: (None if raw_jw.get(k) is None else jax.device_put(raw_jw[k], rep)) for k in ("embed", "final_norm", "lm_head")}, "layers": layers_d}
        pspecs_by_phase[phase] = {"embed": P(), "final_norm": P(), "lm_head": P(), "layers": layers_sp}
    gc.collect()
    return by_phase, pspecs_by_phase
