# -*- coding: utf-8 -*-
"""GLM-5.3 mixed MXFP4/FP8 checkpoint loader and per-layer JAX weight placement."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import json
import os
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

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
from .types import Glm53DraftJaxWeights, Glm53IndexerJaxWeights, Glm53LayerJaxWeights, Glm53StageJaxWeights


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


def open_glm53_source(model_dir: str, cfg_map: Optional[Mapping[str, Any]] = None) -> Tuple[remote_cache.TensorSource, Dict[str, Any], str]:
    m_dir = str(model_dir)
    with open(os.path.join(m_dir, "config.json"), "r", encoding="utf-8") as fh:
        raw_cfg: Dict[str, Any] = json.load(fh)
    ckpt_form = classify_quant_config(
        raw_cfg["quantization_config"] if "quantization_config" in raw_cfg else None,
        num_hidden_layers=raw_cfg["num_hidden_layers"] if "num_hidden_layers" in raw_cfg else None,
        num_nextn_predict_layers=int((raw_cfg["num_nextn_predict_layers"] if "num_nextn_predict_layers" in raw_cfg else 0) or 0),
    )
    return remote_cache.TensorSource.from_config({**dict(cfg_map or {}), "model_path": m_dir}), raw_cfg, ckpt_form


def _decode_bf16(arr: Any) -> Any:
    import numpy as np

    a = np.asarray(arr)
    return bf16_wire.bf16_u16_to_f32(a) if a.dtype == np.uint16 else a.astype(np.float32, copy=False)


def _read_u8(src: Any, name: str) -> Any:
    import numpy as np

    return np.asarray(src.read_tensor(name)).view(np.uint8)


def _read_raw_scale(src: Any, prefix: str) -> Any:
    import numpy as np

    sc_name = f"{prefix}.weight_scale_inv" if f"{prefix}.weight_scale_inv" in src else f"{prefix}.scale"
    sc_raw, sc_dt = src.read_tensor(sc_name), src.tensor_spec(sc_name).dtype
    if sc_dt in ("F8_E8M0", "U8"):
        return mxfp.e8m0_to_fp32_host_bits(sc_raw)
    if sc_dt == "BF16":
        arr = np.asarray(sc_raw)
        return arr if arr.dtype == np.uint16 else arr.view(np.uint16)
    return np.asarray(sc_raw, np.float32)


def _read_scale_f32(src: Any, prefix: str) -> Any:
    import numpy as np

    raw = _read_raw_scale(src, prefix)
    return bf16_wire.bf16_u16_to_f32(raw) if raw.dtype == np.uint16 else np.asarray(raw, np.float32)


def _dequant_linear(src: Any, prefix: str, ckpt_form: str) -> Any:
    import numpy as np

    w_name = f"{prefix}.weight"
    w_raw, dt = src.read_tensor(w_name), src.tensor_spec(w_name).dtype
    if dt in ("BF16", "F32"):
        return _decode_bf16(w_raw) if dt == "BF16" else np.asarray(w_raw, np.float32)
    if dt == "F8_E4M3":
        sc_name = f"{prefix}.weight_scale_inv" if f"{prefix}.weight_scale_inv" in src else f"{prefix}.scale"
        if src.tensor_spec(sc_name).dtype in ("F8_E8M0", "U8"):
            return mxfp.dequant_fp8_blockwise(w_raw, src.read_tensor(sc_name), block_shape=_DEFAULT_BLOCK_SHAPE)
        return fp8.dequant_blockwise_fp8(w_raw, _read_scale_f32(src, prefix), block=128)
    raise ValueError(f"{w_name}: unsupported linear dtype {dt!r} (ckpt_form={ckpt_form!r})")


def gather_experts_nk_batches(
    src: Any, pre: str, e_ranges: Sequence[Sequence[int]], *, mixed: bool = False, spool: int = 16,
) -> List[Tuple[Any, Any, Any, Any]]:
    import numpy as np

    batches: List[Tuple[Any, Any, Any, Any]] = []
    tasks: List[Tuple[int, int, int]] = []
    gr = sr = 0
    for b_idx, er in enumerate(e_ranges):
        e_list = [int(e) for e in er]
        e_loc = len(e_list)
        if e_loc == 0:
            raise ValueError("gather_experts_nk_batches requires non-empty expert ranges")
        e0 = e_list[0]
        g0 = _read_u8(src, f"{pre}mlp.experts.{e0}.gate_proj.weight")
        d0 = _read_u8(src, f"{pre}mlp.experts.{e0}.down_proj.weight")
        sg0 = _read_u8(src, f"{pre}mlp.experts.{e0}.gate_proj.scale") if mixed else _read_raw_scale(src, f"{pre}mlp.experts.{e0}.gate_proj")
        sd0 = _read_u8(src, f"{pre}mlp.experts.{e0}.down_proj.scale") if mixed else _read_raw_scale(src, f"{pre}mlp.experts.{e0}.down_proj")
        gr, sr = int(g0.shape[0]), int(sg0.shape[0])
        w13 = np.empty((e_loc, 2 * gr, int(g0.shape[1])), np.uint8)
        w2 = np.empty((e_loc, int(d0.shape[0]), int(d0.shape[1])), np.uint8)
        s13 = np.empty((e_loc, 2 * sr, int(sg0.shape[1])), sg0.dtype)
        s2 = np.empty((e_loc, int(sd0.shape[0]), int(sd0.shape[1])), sd0.dtype)
        w13[0, :gr, :] = g0
        w13[0, gr:, :] = _read_u8(src, f"{pre}mlp.experts.{e0}.up_proj.weight")
        w2[0] = d0
        s13[0, :sr, :] = sg0
        s13[0, sr:, :] = _read_u8(src, f"{pre}mlp.experts.{e0}.up_proj.scale") if mixed else _read_raw_scale(src, f"{pre}mlp.experts.{e0}.up_proj")
        s2[0] = sd0
        batches.append((w13, s13, w2, s2))
        for idx, eid in enumerate(e_list[1:], 1):
            tasks.append((b_idx, idx, eid))

    def _fill(chunk: Sequence[Tuple[int, int, int]]) -> None:
        for b_idx, idx, eid in chunk:
            w13, s13, w2, s2 = batches[b_idx]
            ep = f"{pre}mlp.experts.{eid}."
            w13[idx, :gr, :] = _read_u8(src, f"{ep}gate_proj.weight")
            w13[idx, gr:, :] = _read_u8(src, f"{ep}up_proj.weight")
            w2[idx] = _read_u8(src, f"{ep}down_proj.weight")
            s13[idx, :sr, :] = _read_u8(src, f"{ep}gate_proj.scale") if mixed else _read_raw_scale(src, f"{ep}gate_proj")
            s13[idx, sr:, :] = _read_u8(src, f"{ep}up_proj.scale") if mixed else _read_raw_scale(src, f"{ep}up_proj")
            s2[idx] = _read_u8(src, f"{ep}down_proj.scale") if mixed else _read_raw_scale(src, f"{ep}down_proj")

    if len(tasks) > 1 and int(spool) > 1:
        nw = min(int(spool), len(tasks))
        csz = (len(tasks) + nw - 1) // nw
        with ThreadPoolExecutor(max_workers=nw, thread_name_prefix="glm53-exp-gather") as pool:
            for fut in [pool.submit(_fill, tasks[i : i + csz]) for i in range(0, len(tasks), csz)]:
                fut.result()
    elif tasks:
        _fill(tasks)
    return batches


def pack_shared_dec_weights(sg: Any, sgs: Any, su: Any, sus: Any, sd: Any, sds: Any) -> Tuple[Any, Any, Any, Any]:
    _, _, jnp = sbind.require_worker_jax()
    return jnp.concatenate([sg, su], axis=0).T, jnp.concatenate([sgs, sus], axis=0), sd.T, sds


def requant_experts_kn_block512_device(w_kn_fp8: Any, s_kn_f32: Any, jnp: Any, *, block_size: int = 512) -> Tuple[Any, Any]:
    _, lax, _ = sbind.require_worker_jax()
    e_loc, k, n = int(w_kn_fp8.shape[0]), int(w_kn_fp8.shape[1]), int(w_kn_fp8.shape[2])
    sk, sn = int(s_kn_f32.shape[1]), int(s_kn_f32.shape[2])
    if k % sk != 0 or n % sn != 0:
        raise ValueError(f"Incompatible expert scale shape {tuple(s_kn_f32.shape)} for weight {tuple(w_kn_fp8.shape)}")
    if k % int(block_size) != 0:
        raise ValueError(f"K={k} must be divisible by block_size={block_size} for tokamax GMM")
    wf = lax.bitcast_convert_type(w_kn_fp8, jnp.float8_e4m3fn) if w_kn_fp8.dtype == jnp.uint8 else w_kn_fp8
    w_f32 = (wf.astype(jnp.float32).reshape(e_loc, sk, k // sk, sn, n // sn) * s_kn_f32[:, :, None, :, None].astype(jnp.float32)).reshape(e_loc, k, n)
    w_grp = w_f32.reshape(e_loc, k // int(block_size), int(block_size), n)
    sc = jnp.maximum(jnp.max(jnp.abs(w_grp), axis=2, keepdims=True) / jnp.float32(fp8.E4M3_MAX), jnp.float32(1e-12))
    return jnp.clip(w_grp / sc, -float(fp8.E4M3_MAX), float(fp8.E4M3_MAX)).reshape(e_loc, k, n).astype(jnp.float8_e4m3fn), sc.astype(jnp.float32)


def requant_experts_nk_to_kn_block512_device(
    w_nk_u8: Any, s_nk_raw: Any, jnp: Any, *, block_size: int = 512,
) -> Tuple[Any, Any]:
    _, lax, _ = sbind.require_worker_jax()
    wf = lax.bitcast_convert_type(w_nk_u8, jnp.float8_e4m3fn) if w_nk_u8.dtype == jnp.uint8 else w_nk_u8
    sf = lax.bitcast_convert_type(s_nk_raw, jnp.bfloat16) if s_nk_raw.dtype == jnp.uint16 else s_nk_raw
    return requant_experts_kn_block512_device(jnp.transpose(wf, (0, 2, 1)), jnp.transpose(sf, (0, 2, 1)), jnp, block_size=block_size)


def requant_experts_kn_block512_on_device(
    jax_mod: Any, jnp: Any, w_kn_u8: Any, s_kn_f32: Any, dev: Any, *, jit_cache: Optional[Dict[Any, Any]] = None, block_size: int = 512,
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
    is_mixed = ckpt_form == "mixed"
    w13, s13, w2, s2 = gather_experts_nk_batches(src, pre, [range(geom.n_experts)], mixed=is_mixed, spool=16)[0]
    return ExpertStacks(w13, s13, w2, s2, "mxfp4_g32" if is_mixed else "standard_fp8_nk")


def _load_one_layer(src: Any, lid: int, geom: Glm53Geometry, lp: Glm53LayerPlan, ckpt_form: str, *, is_mtp: bool = False) -> LayerWeights:
    import numpy as np

    pre = f"model.layers.{lid}."
    is_moe, is_full = (is_mtp or lp.is_moe(lid)), (is_mtp or lp.is_full_indexer(lid))
    bf, dq = (lambda s: _decode_bf16(src.read_tensor(pre + s))), (lambda s: _dequant_linear(src, pre + s, ckpt_form))
    kvb = dq("self_attn.kv_b_proj").reshape(geom.n_heads, geom.nope + geom.v_head, geom.kv_lora)
    lw = LayerWeights(
        lid, is_moe, is_full, bf("input_layernorm.weight"), bf("post_attention_layernorm.weight"),
        dq("self_attn.q_a_proj"), bf("self_attn.q_a_layernorm.weight"), dq("self_attn.q_b_proj"),
        dq("self_attn.kv_a_proj_with_mqa"), bf("self_attn.kv_a_layernorm.weight"),
        np.ascontiguousarray(kvb[:, : geom.nope, :]), np.ascontiguousarray(kvb[:, geom.nope :, :].swapaxes(-1, -2)), dq("self_attn.o_proj"),
    )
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
        self.source, self.raw_config, self.ckpt_form = open_glm53_source(self.model_dir, self.cfg_map)

    def load(self, geom: Glm53Geometry, lp: Glm53LayerPlan, *, include_mtp: bool = False, stage: Optional[pp_stage_slice.StageSelection] = None) -> RunnerWeights:
        ld_e, ld_h = (True if stage is None else bool(stage.is_first_stage)), (True if stage is None else bool(stage.is_last_stage))
        all_k, layers = self.source.keys(), {}
        rd = lambda k, ok: (_decode_bf16(self.source.read_tensor(k, allow_lru=False)) if (ok and k in self.source) else None)
        layer_req = [(lid, [k for k in all_k if k.startswith(f"model.layers.{lid}.")]) for lid in lp.backbone_layers()]
        for lid, buf in remote_cache.iter_layer_buffers(self.source, layer_req, lookahead=4, allow_lru=False):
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
    jax, lax, jnp = sbind.require_worker_jax()
    if exp.form == "mxfp4_g32" and exp.w13_scale is not None and exp.w2_scale is not None:
        return (*bridge_expert_mxfp4_g32(exp.w13, exp.w13_scale, target_tpu=use_tpu), *bridge_expert_mxfp4_g32(exp.w2, exp.w2_scale, target_tpu=use_tpu))
    if exp.form == "standard_fp8_nk" and exp.w13_scale is not None and exp.w2_scale is not None:
        if use_tpu:
            return (*requant_experts_nk_to_kn_block512_device(jnp.asarray(exp.w13), jnp.asarray(exp.w13_scale), jnp, block_size=512), *requant_experts_nk_to_kn_block512_device(jnp.asarray(exp.w2), jnp.asarray(exp.w2_scale), jnp, block_size=512))
        def _deq_kn(w_nk: Any, s_nk: Any) -> Any:
            wf = lax.bitcast_convert_type(jnp.asarray(w_nk), jnp.float8_e4m3fn)
            sf = lax.bitcast_convert_type(jnp.asarray(s_nk), jnp.bfloat16) if jnp.asarray(s_nk).dtype == jnp.uint16 else jnp.asarray(s_nk)
            e, n, k = int(wf.shape[0]), int(wf.shape[1]), int(wf.shape[2])
            sn, sk = int(sf.shape[1]), int(sf.shape[2])
            return jnp.transpose((wf.astype(jnp.float32).reshape(e, sn, n // sn, sk, k // sk) * sf[:, :, None, :, None].astype(jnp.float32)).reshape(e, n, k), (0, 2, 1))
        return jax.jit(lambda a, sa, b, sb: (_deq_kn(a, sa), None, _deq_kn(b, sb), None))(exp.w13, exp.w13_scale, exp.w2, exp.w2_scale)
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
    f32, w_dt = jnp.float32, (jnp.bfloat16 if use_tpu else jnp.float32)
    idx_w = Glm53IndexerJaxWeights(_put(lw.idx_wq_b, w_dt, device), _put(lw.idx_wk, w_dt, device), _put(lw.idx_k_norm_w, f32, device), _put(lw.idx_k_norm_b, f32, device), _put(lw.idx_w_proj, f32, device)) if lw.is_full_indexer else None
    common = dict(
        in_norm=_put(lw.input_norm, f32, device), post_norm=_put(lw.post_attn_norm, f32, device),
        q_a=_put(lw.q_a_proj, w_dt, device), q_a_norm=_put(lw.q_a_norm, f32, device), q_b=_put(lw.q_b_proj, w_dt, device),
        kv_a=_put(lw.kv_a_proj, w_dt, device), kv_a_norm=_put(lw.kv_a_norm, f32, device),
        w_uk=_put(lw.w_uk, w_dt, device), w_uv=_put(lw.w_uv, w_dt, device), o_proj=_put(lw.o_proj, w_dt, device), indexer=idx_w,
    )
    if not lw.is_moe:
        return Glm53LayerJaxWeights(**common, gate=_put(lw.gate_proj, w_dt, device), up=_put(lw.up_proj, w_dt, device), down=_put(lw.down_proj, w_dt, device))
    assert lw.experts is not None
    w13, w13_s, w2, w2_s = load_mxfp4_stage_experts(lw.experts, use_tpu=use_tpu)
    if device is not None:
        w13, w2 = jax.device_put(w13, device), jax.device_put(w2, device)
        w13_s, w2_s = (None if w13_s is None else jax.device_put(w13_s, device)), (None if w2_s is None else jax.device_put(w2_s, device))
    return Glm53LayerJaxWeights(**common, router_w=_put(lw.router_w, f32, device), router_b=_put(lw.router_bias, f32, device), w13=w13, w13_s=w13_s, w2=w2, w2_s=w2_s, sh_gate=_put(lw.sh_gate, w_dt, device), sh_up=_put(lw.sh_up, w_dt, device), sh_down=_put(lw.sh_down, w_dt, device))


def build_jax_weights(weights: RunnerWeights, lp: Glm53LayerPlan, *, use_tpu: bool = False) -> Glm53StageJaxWeights:
    _, _, jnp = sbind.require_worker_jax()
    w_dt = jnp.bfloat16 if use_tpu else jnp.float32
    return Glm53StageJaxWeights({l: _layer_to_jax_weights(weights.layers[l], use_tpu=use_tpu) for l in lp.backbone_layers()}, _put(weights.embed_tokens, w_dt), _put(weights.final_norm, jnp.float32), _put(weights.lm_head, w_dt))


def build_draft_jax_weights(weights: RunnerWeights, *, use_tpu: bool = False) -> Glm53DraftJaxWeights:
    if weights.mtp_layer is None:
        raise MtpDraftJitError("RunnerWeights has no mtp_layer loaded")
    _, _, jnp = sbind.require_worker_jax()
    ml, f32, w_dt = weights.mtp_layer, jnp.float32, (jnp.bfloat16 if use_tpu else jnp.float32)
    return Glm53DraftJaxWeights(_layer_to_jax_weights(ml, use_tpu=use_tpu), _put(ml.enorm, f32), _put(ml.hnorm, f32), _put(ml.eh_proj, w_dt), _put(ml.shared_head_norm, f32), _put(weights.embed_tokens, w_dt), _put(ml.shared_head_head if ml.shared_head_head is not None else weights.lm_head, w_dt))


def layer_groups(lp: Glm53LayerPlan) -> Tuple[List[int], List[int]]:
    b = lp.backbone_layers()
    return [i for i in b if lp.is_dense(i)], [i for i in b if lp.is_moe(i)]


def _requant_layer_tpu(lw: Glm53LayerJaxWeights) -> Glm53LayerJaxWeights:
    d, upd = lw._asdict(), {}
    for k in ("q_a", "q_b", "kv_a", "o_proj", "gate", "up", "down", "sh_gate", "sh_up", "sh_down"):
        if (a := d[k]) is not None and a.ndim == 2:
            upd[k], upd[f"{k}_s"] = linear.requant_2d_fp8(a)
    for k in ("w_uk", "w_uv"):
        if (a := d[k]) is not None and a.ndim == 3:
            upd[k], upd[f"{k}_s"] = linear.requant_3d_fp8(a)
    if (iw := lw.indexer) is not None:
        iqb, iqbs = linear.requant_2d_fp8(iw.idx_wq_b) if (iw.idx_wq_b is not None and iw.idx_wq_b.ndim == 2) else (iw.idx_wq_b, iw.idx_wq_b_s)
        iwk, iwks = linear.requant_2d_fp8(iw.idx_wk) if (iw.idx_wk is not None and iw.idx_wk.ndim == 2) else (iw.idx_wk, iw.idx_wk_s)
        upd["indexer"] = iw._replace(idx_wq_b=iqb, idx_wq_b_s=iqbs, idx_wk=iwk, idx_wk_s=iwks)
    res = lw._replace(**upd)
    if res.sh_gate is not None and res.sh_gate_s is not None and res.sh_gate_s.ndim == 1 and res.sh_up_s is not None and res.sh_down_s is not None:
        sgu, sgus, sdn, sdns = pack_shared_dec_weights(res.sh_gate, res.sh_gate_s, res.sh_up, res.sh_up_s, res.sh_down, res.sh_down_s)
        res = res._replace(sh_gu_dec=sgu, sh_gu_dec_s=sgus, sh_down_dec=sdn, sh_down_dec_s=sdns)
    return res


def _build_per_layer_jw_phases(raw_jw: Glm53StageJaxWeights, lp: Glm53LayerPlan, plan: Glm53SpmdPlan, meshes: Mapping[str, Any], *, use_tpu: bool = False) -> Tuple[Dict[str, Glm53StageJaxWeights], Dict[str, Glm53StageJaxWeights]]:
    del lp
    jax, _, _ = sbind.require_worker_jax()
    from jax.sharding import NamedSharding

    prepped = Glm53StageJaxWeights({int(lid): (_requant_layer_tpu(lw) if use_tpu else lw) for lid, lw in raw_jw.layers.items()}, raw_jw.embed, raw_jw.final_norm, raw_jw.lm_head)
    by_phase, pspecs_by_phase = {}, {}
    for phase in ("prefill", "decode"):
        mesh = meshes[phase]
        _, _, _, tp_ax, _, ep_ax, _, _ = _phase_axes(plan, mesh, phase)
        ps = build_jw_pspecs(prepped, tp_axis=tp_ax, ep_axis=ep_ax)
        by_phase[phase] = jax.tree_util.tree_map(lambda a, s: None if a is None else jax.device_put(a, NamedSharding(mesh, s)), prepped, ps, is_leaf=lambda x: x is None)
        pspecs_by_phase[phase] = ps
    gc.collect()
    return by_phase, pspecs_by_phase
