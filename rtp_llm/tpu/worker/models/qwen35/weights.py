# -*- coding: utf-8 -*-
"""Qwen3.5 SPMD stage weight loading, FP8/block512 requantization, and MTP weight helpers."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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
    is_fp8_checkpoint,
    rpa_kv_cache_shape,
    slice_tensor_for_rank,
)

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
    del lax
    if sc_np is not None:
        w_bf = w_sb.blockwise_dequant_fp8_to_bf16_jax(
            jax.device_put(w_np, dev),
            jax.device_put(jnp.asarray(sc_np, jnp.float32), dev),
            device=dev,
        )
    else:
        w_bf = jax.device_put(jnp.asarray(w_np, jnp.bfloat16), dev)
    wq, ws = mod_linear.requant_2d_fp8(w_bf, jnp=jnp)
    return wq.T, ws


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
    layers: List[Dict[str, Any]]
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

    return jax.device_put(arr, NamedSharding(mesh, spec))


def _deq_np(src: Any, key: str, buf: Mapping[str, Any]) -> Any:
    import numpy as np

    w, sc = w_qb.load_raw_linear(src, key, buf)
    return w_qb.dequant_fp8_blockwise_np(w, sc) if sc is not None else np.asarray(w, np.float32)


def _load_bf16_mat(
    src: Any, key: str, buf: Mapping[str, Any], dev0: Any, mesh: Any, jax: Any, jnp: Any, tr: bool = False
) -> Any:
    from jax.sharding import PartitionSpec as P

    r, s = w_qb.load_raw_linear(src, key, buf)
    if s is not None:
        a = w_sb.blockwise_dequant_fp8_to_bf16_jax(
            jax.device_put(r, dev0), jax.device_put(jnp.asarray(s, jnp.float32), dev0), device=dev0
        )
    else:
        a = jax.device_put(jnp.asarray(r, jnp.bfloat16), dev0)
    return _put(a.T if tr else a, mesh, P(), jax)


def _load_f32(
    src: Any, key: str, buf: Mapping[str, Any], mesh: Any, jax: Any, jnp: Any, spec: Any = None, tr: bool = False
) -> Any:
    from jax.sharding import PartitionSpec as P

    a = jnp.asarray(w_qb.load_raw_linear(src, key, buf)[0], jnp.float32)
    return _put(a.T if tr else a, mesh, P() if spec is None else spec, jax)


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
    from jax.sharding import PartitionSpec as P

    raw_w, sc = w_qb.load_raw_linear(src, key, buf)
    dev0 = mesh.devices.flat[0]
    tp_ax = "tp" if tp > 1 and "tp" in mesh.axis_names else None
    if tp <= 1:
        if is_fp8:
            wq, ws = requant_dense_to_fp8_pc(raw_w, sc, jax, jnp, lax, dev0)
            return _put(wq, mesh, P(), jax), _put(ws, mesh, P(), jax)
        return _load_bf16_mat(src, key, buf, dev0, mesh, jax, jnp, tr=True), None
    import numpy as np

    if sc is not None:
        wf = np.asarray(
            w_sb.blockwise_dequant_fp8_to_bf16_jax(
                jax.device_put(raw_w, dev0), jax.device_put(jnp.asarray(sc, jnp.float32), dev0), device=dev0
            ).astype(jnp.float32)
        )
    else:
        wf = raw_w
    cat = np.concatenate([slice_tensor_for_rank(key, wf, cfg, tp, r).T for r in range(tp)], axis=(0 if slice_dim == 1 else 1))
    sp_w = P(tp_ax, None) if slice_dim == 1 else P(None, tp_ax)
    sp_s = P() if slice_dim == 1 else P(tp_ax)
    if is_fp8:
        wq, ws = mod_linear.requant_2d_fp8(jnp.asarray(cat, jnp.bfloat16).T, jnp=jnp)
        return _put(wq.T, mesh, sp_w, jax), _put(ws, mesh, sp_s, jax)
    return _put(jnp.asarray(cat, jnp.bfloat16), mesh, sp_w, jax), None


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
    from jax.sharding import PartitionSpec as P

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
    if is_fp8:
        qg, sg = mod_linear.requant_2d_fp8(jnp.asarray(wgu, jnp.bfloat16).T, jnp=jnp)
        qd, sd = mod_linear.requant_2d_fp8(jnp.asarray(wdd, jnp.bfloat16).T, jnp=jnp)
        return (
            _put(qg.T, mesh, P(None, tp_ax), jax),
            _put(sg, mesh, P(tp_ax), jax),
            _put(qd.T, mesh, P(tp_ax, None), jax),
            _put(sd, mesh, P(), jax),
        )
    return (
        _put(jnp.asarray(wgu, jnp.bfloat16), mesh, P(None, tp_ax), jax),
        None,
        _put(jnp.asarray(wdd, jnp.bfloat16), mesh, P(tp_ax, None), jax),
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
) -> Dict[str, Any]:
    import numpy as np
    from jax.sharding import PartitionSpec as P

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
        return {
            "w13": _put(jnp.asarray(w13, jnp.bfloat16), mesh, sp_e, jax),
            "s13": None,
            "w2": _put(jnp.asarray(w2, jnp.bfloat16), mesh, sp_d, jax),
            "s2": None,
        }
    ep_sz = max(1, int(ep)) if is_fp8 else 1
    per_e = cfg.num_experts // ep_sz
    pw13, ps13, pw2, ps2 = [], [], [], []
    for er in range(ep_sz):
        b13, bs13, b2, bs2 = [], [], [], []
        for e in range(er * per_e, (er + 1) * per_e):
            if is_fp8:
                (wg, sg), (wu, su), (wd, sd) = (
                    w_qb.load_raw_linear(src, f"{prefix}.mlp.experts.{e}.{k}_proj.weight", buf) for k in ("gate", "up", "down")
                )
                b13.append(np.concatenate([wg.T, wu.T], axis=1))
                b2.append(wd.T)
                bs13.append(np.concatenate([sg.T, su.T], axis=1) if sg is not None else np.ones((1, 1), np.float32))
                bs2.append(sd.T if sd is not None else np.ones((1, 1), np.float32))
            else:
                bg, bu, bd = (_deq_np(src, f"{prefix}.mlp.experts.{e}.{k}_proj.weight", buf) for k in ("gate", "up", "down"))
                b13.append(np.concatenate([bg.T, bu.T], axis=1))
                b2.append(bd.T)
        if is_fp8:
            q13, sc13 = requant_experts_block512_device(
                jax.device_put(jnp.asarray(np.stack(b13, 0)), dev),
                jax.device_put(jnp.asarray(np.stack(bs13, 0), jnp.float32), dev),
                jnp,
            )
            q2, sc2 = requant_experts_block512_device(
                jax.device_put(jnp.asarray(np.stack(b2, 0)), dev),
                jax.device_put(jnp.asarray(np.stack(bs2, 0), jnp.float32), dev),
                jnp,
            )
            pw13.append(q13)
            ps13.append(sc13)
            pw2.append(q2)
            ps2.append(sc2)
        else:
            pw13.append(jnp.asarray(np.stack(b13, 0), jnp.bfloat16))
            pw2.append(jnp.asarray(np.stack(b2, 0), jnp.bfloat16))
    sp = P(ep_ax) if ep > 1 else P()
    cat0 = lambda xs: xs[0] if ep_sz == 1 else jnp.concatenate(xs, 0)
    return {
        "w13": _put(cat0(pw13), mesh, sp, jax),
        "w2": _put(cat0(pw2), mesh, sp, jax),
        "s13": None if not is_fp8 else _put(cat0(ps13), mesh, sp, jax),
        "s2": None if not is_fp8 else _put(cat0(ps2), mesh, sp, jax),
    }


def _load_ffn_weights(
    ld: Dict[str, Any],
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
) -> None:
    if is_moe:
        ld["gate_t"] = _load_f32(src, f"{prefix}.mlp.gate.weight", buf, mesh, jax, jnp, tr=True)
        ld.update(_pack_experts_layer(src, prefix, buf, cfg, is_fp8, ep, tp, jax, jnp, dev0, mesh, ep_ax))
        if cfg.shared_expert_intermediate_size > 0:
            ld["shared_gate_raw_t"] = _load_f32(src, f"{prefix}.mlp.shared_expert_gate.weight", buf, mesh, jax, jnp, tr=True)
            ld["w_sgu"], ld["s_sgu"], ld["w_sd"], ld["s_sd"] = _load_swiglu_pair(
                src, f"{prefix}.mlp.shared_expert", buf, cfg, tp, is_fp8, jax, jnp, mesh
            )
    else:
        ld["w_dgu"], ld["s_dgu"], ld["w_dd"], ld["s_dd"] = _load_swiglu_pair(
            src, f"{prefix}.mlp", buf, cfg, tp, is_fp8, jax, jnp, mesh
        )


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
    is_fp8 = is_fp8_checkpoint(str(cfg_map.get("model_path", "")), source=src, raw_cfg=cfg.quantization_config)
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
    layers_out: List[Dict[str, Any]] = []
    for li, buf in w_rc.iter_layer_buffers(src, [(i, by_l.get(i, [])) for i in stage.loaded_layers()]):
        p, kind = f"{lpfx}{li}", cfg.layer_kind(li)
        ld: Dict[str, Any] = {
            "ln1": _load_f32(src, f"{p}.input_layernorm.weight", buf, pre_m, jax, jnp),
            "ln2": _load_f32(src, f"{p}.post_attention_layernorm.weight", buf, pre_m, jax, jnp),
        }
        if kind == LAYER_LINEAR:
            g = f"{p}.linear_attn"
            for wn, sk, sd in (
                ("qkv", "in_proj_qkv.weight", 0),
                ("z", "in_proj_z.weight", 0),
                ("a", "in_proj_a.weight", 0),
                ("b", "in_proj_b.weight", 0),
                ("out", "out_proj.weight", 1),
            ):
                ld[f"{wn}_w"], ld[f"{wn}_s"] = _load_linear_mat(src, f"{g}.{sk}", buf, cfg, tp, is_fp8, jax, jnp, lax, pre_m, sd)
            cw = np.asarray(w_qb.load_raw_linear(src, f"{g}.conv1d.weight", buf)[0], np.float32)
            cw_sh = np.concatenate([slice_tensor_for_rank(f"{g}.conv1d.weight", cw, cfg, tp, r) for r in range(tp)], axis=0)
            ld["conv1d"] = _put(jnp.asarray(cw_sh, jnp.float32), pre_m, P(tp_ax, None, None) if tp_ax else P(), jax)
            ld["A_log"] = _load_f32(src, f"{g}.A_log", buf, pre_m, jax, jnp, P(tp_ax) if tp_ax else P())
            ld["dt_bias"] = _load_f32(src, f"{g}.dt_bias", buf, pre_m, jax, jnp, P(tp_ax) if tp_ax else P())
            ld["gdn_norm"] = _load_f32(src, f"{g}.norm.weight", buf, pre_m, jax, jnp)
        else:
            a = f"{p}.self_attn"
            for wn, sk, sd in (("q", "q_proj.weight", 0), ("k", "k_proj.weight", 0), ("v", "v_proj.weight", 0), ("o", "o_proj.weight", 1)):
                ld[f"{wn}_w"], ld[f"{wn}_s"] = _load_linear_mat(src, f"{a}.{sk}", buf, cfg, tp, is_fp8, jax, jnp, lax, pre_m, sd)
            ld["q_norm"] = _load_f32(src, f"{a}.q_norm.weight", buf, pre_m, jax, jnp)
            ld["k_norm"] = _load_f32(src, f"{a}.k_norm.weight", buf, pre_m, jax, jnp)
        _load_ffn_weights(ld, src, p, buf, cfg, cfg.is_moe_layer(li), is_fp8, ep, tp, jax, jnp, dev0, pre_m, ep_ax)
        layers_out.append(ld)
        buf.clear()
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
    layer: Dict[str, Any]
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
    ld: Dict[str, Any] = {
        k: _load_f32(src, sk, buf, mesh, jax, jnp)
        for k, sk in (
            ("ln1", f"{p0}.input_layernorm.weight"),
            ("ln2", f"{p0}.post_attention_layernorm.weight"),
            ("q_norm", f"{a0}.q_norm.weight"),
            ("k_norm", f"{a0}.k_norm.weight"),
        )
    }
    for wn, sk in (("q", "q_proj.weight"), ("k", "k_proj.weight"), ("v", "v_proj.weight"), ("o", "o_proj.weight")):
        ld[f"{wn}_w"], _ = _load_linear_mat(src, f"{a0}.{sk}", buf, cfg, 1, False, jax, jnp, lax, mesh)
    _load_ffn_weights(ld, src, p0, buf, cfg, cfg.is_moe, False, 1, 1, jax, jnp, dev0, mesh, None)
    return MtpFaceWeights(
        cfg,
        emb,
        _load_f32(src, "mtp.pre_fc_norm_embedding.weight", buf, mesh, jax, jnp),
        _load_f32(src, "mtp.pre_fc_norm_hidden.weight", buf, mesh, jax, jnp),
        _load_bf16_mat(src, "mtp.fc.weight", buf, dev0, mesh, jax, jnp),
        ld,
        _load_f32(src, "mtp.norm.weight", buf, mesh, jax, jnp),
        lm,
        is_fp8_checkpoint(model_path, source=src, raw_cfg=cfg.quantization_config),
    )


def shard_mtp_weights(weights: MtpFaceWeights, mesh: Any) -> MtpFaceWeights:
    jax, _, _ = w_sb.require_worker_jax()
    from jax.sharding import PartitionSpec as P

    return jax.tree_util.tree_map(lambda x: _put(x, mesh, P(), jax) if rt_pd.is_jax_array(x) else x, weights)


