# -*- coding: utf-8 -*-
"""DeepSeek V4.1 SPMD plan, weight sharding/loading, and per-layer attention/MoE step math."""
from __future__ import annotations

from dataclasses import dataclass, field
import functools
import math
import os
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.attention import gqa_rpa, mla_dsa
from rtp_llm.tpu.worker.modules.base import linear, norms as base_norms, rope
from rtp_llm.tpu.worker.modules.hybrid.hyper_conn import mhc_post, mhc_pre
from rtp_llm.tpu.worker.modules.moe import ep_moe, router
from rtp_llm.tpu.worker.quant import mxfp as q_mxfp, tuned_v7
from rtp_llm.tpu.worker.runtime import layer_compile as lcomp, spmd_mesh as sp
from rtp_llm.tpu.worker.runtime.spmd_runner import SpmdStepExecutor, resolve_spmd_plan
from rtp_llm.tpu.worker.weights import (
    pp_stage_slice as pps,
    quant_bind as qbind,
    remote_cache as rcache,
    spec_bind as sbind,
)

from .config import (
    ATTN_BF16_SUFFIXES,
    ATTN_MXFP8_LINEAR_SUFFIXES,
    COMPRESSOR_RATIO1_SUFFIXES,
    COMPRESSOR_RATIO2_SUFFIXES,
    Dsv41ModelParams,
    Dsv41SliceConfig,
    ENGRAM_SUFFIXES,
    EngramEmbedMmap,
    FFN_GATE_WEIGHT_SUFFIX,
    FFN_SHARED_EXPERT_SUFFIXES,
    HC_F32_SUFFIXES,
    INDEXER_K_SUFFIXES,
    INDEXER_Q_SUFFIXES,
    NORM_BF16_SUFFIXES,
    Slice4Weights,
    expected_layer_names,
    is_spmd_active,
    layer_roles,
)

@dataclass
class Dsv41SpmdPlan:
    mode_cfg: Any
    prefill_mesh: Any
    decode_mesh: Any
    ep_mesh: Any
    stage_devices: Tuple[Any, ...]
    layer_ids: Tuple[int, ...] = ()
    prefill_layers: Tuple[Dict[str, Any], ...] = ()
    decode_layers: Tuple[Dict[str, Any], ...] = ()
    embed: Any = None
    final_norm: Any = None
    lm_head: Any = None
    spmd_pools: Optional[Dict[str, Any]] = None
    global_meta: Optional[Dict[str, Any]] = None
    ffn_meta: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    mhc_comb_gated: bool = False
    router_topk: str = "sort"
    dp_block_map: Dict[int, int] = field(default_factory=dict)
    dp_by_rank: Dict[Tuple[int, int], int] = field(default_factory=dict)
    dp_used: Dict[int, Dict[int, int]] = field(default_factory=dict)
    spmd_exec: Optional[SpmdStepExecutor] = None
    layer_exec: Optional[lcomp.CompiledLayerExecutor] = None

    def parallel_summary(self) -> Dict[str, Any]:
        return self.mode_cfg.summary()

    @property
    def sharded_embed_prefill(self) -> Any:
        return self.embed

    @property
    def prefill_stable(self) -> Tuple[Dict[str, Any], ...]:
        return self.prefill_layers

    @property
    def decode_stable(self) -> Tuple[Dict[str, Any], ...]:
        return self.decode_layers

    @property
    def _layer_exec(self) -> Optional[lcomp.CompiledLayerExecutor]:
        return self.layer_exec


def build_dsv41_spmd_plan(cfg_map: Mapping[str, Any], devices: Optional[Sequence[Any]] = None) -> Dsv41SpmdPlan:
    jax, _, _ = sbind.require_worker_jax()
    devs = list(devices) if devices is not None else sp.select_worker_devices(jax.devices(), cfg_map)
    plan_spec = resolve_spmd_plan(cfg_map, is_moe=True, supports_pp=True, visible_devices=(len(devs) if devices is not None or cfg_map.get("device_indices") is not None else None))
    ex = SpmdStepExecutor(plan_spec, cfg_map, devices=devs)
    sdevs = tuple(ex.decode_mesh.devices.flat)
    return Dsv41SpmdPlan(
        plan_spec.mode,
        ex.prefill_mesh,
        ex.decode_mesh,
        sp.build_stage_mesh(sdevs, (len(sdevs),), ("ep",), ring_order=False),
        sdevs,
        mhc_comb_gated=bool(cfg_map.get("mhc_comb_gated", False)),
        router_topk=router.router_topk_impl(cfg_map),
        spmd_exec=ex,
        layer_exec=lcomp.CompiledLayerExecutor(jax=jax, aot_dispatcher=ex.aot, label="dsv41"),
    )


def _norm_layer(lw: Mapping[str, Any]) -> Dict[str, Any]:
    out = {**lw, "attn": dict(lw["attn"]), "norms": dict(lw["norms"]), "hc": dict(lw["hc"]), "ffn": dict(lw["ffn"])}
    if lw.get("sink") is not None and "sink" not in out["attn"]:
        out["attn"]["sink"] = lw["sink"]
    sh = out["ffn"].get("shared_experts") or out["ffn"].get("shared")
    if type(sh) is tuple:
        out["ffn"]["shared_experts"] = {"w1": sh[0], "w3": sh[1], "w2": sh[2]}
    return out


def _layer_spec_tree(lw: Mapping[str, Any], *, tp_ax: Optional[str], ep_ax: Any, tp_sz: int, ep_on: bool, o_groups: int) -> Dict[str, Any]:
    from jax.sharding import PartitionSpec as P

    rep = P()
    tp_c = P(tp_ax, None) if tp_ax else rep
    tp_r = P(None, tp_ax) if tp_ax else rep
    tp_1 = P(tp_ax) if tp_ax else rep
    ep_0 = P(ep_ax) if (ep_on and ep_ax is not None) else rep
    gd = bool(tp_ax and (int(o_groups) % int(tp_sz) == 0))
    am = {"wq_b": tp_c, "wq_b_scale": tp_1, "sink": tp_1, "wo_a": tp_c if gd else rep, "wo_a_scale": tp_1 if gd else rep, "wo_b": tp_r if gd else rep}
    return {
        "attn": {k: am.get(k, rep) for k, v in lw["attn"].items() if v is not None},
        "norms": {k: rep for k in lw["norms"]},
        "hc": {k: rep for k in lw["hc"]},
        "ffn": {
            k: (
                {sk: rep for sk, sv in v.items() if sv is not None}
                if k == "shared_experts"
                else (ep_0 if k in ("w1", "w2", "w3", "w13", "w13_scale", "w2_scale") else rep)
            )
            for k, v in lw["ffn"].items()
            if v is not None and k not in ("topk", "activation", "experts")
        },
    }


def _place_by_spec(lw: Mapping[str, Any], spec: Mapping[str, Any], mesh: Any) -> Dict[str, Any]:
    jax, _, jnp = sbind.require_worker_jax()
    from jax.sharding import NamedSharding

    def _w(s: Any, p: Any) -> Any:
        if type(p) is dict:
            return {k: _w(s[k], v) for k, v in p.items()}
        return jax.device_put(jnp.asarray(s), NamedSharding(mesh, p))

    return _w(lw, spec)


def shard_stage_weights(plan: Dsv41SpmdPlan, layers: Sequence[Mapping[str, Any]], *, embed: Any, final_norm: Any, lm_head: Any = None, params: Dsv41ModelParams, slice_cfg: Optional[Dsv41SliceConfig] = None, moe_bind: Optional[Mapping[int, Mapping[str, Any]]] = None) -> Dsv41SpmdPlan:
    jax, _, jnp = sbind.require_worker_jax()
    mc = plan.mode_cfg
    merged, plan.ffn_meta = qbind.merge_bound_experts_into_layers([_norm_layer(l) for l in layers], moe_bind)
    plan.layer_ids = tuple(int(l["layer_id"]) for l in merged)
    p_tp = "tp" if int(mc.prefill_tp_size) > 1 else None
    d_tp = "tp" if int(mc.decode_tp_size) > 1 else None
    p_ep = mc.ep_axis_for_prefill if mc.uses_ep_prefill else None
    d_ep = mc.ep_axis_for_decode if mc.uses_ep_decode else None
    same = int(mc.prefill_tp_size) == int(mc.decode_tp_size) and bool(mc.uses_ep_prefill) == bool(mc.uses_ep_decode) and p_ep == d_ep
    p_lyrs, d_lyrs = [], []
    for lw in merged:
        ps = _layer_spec_tree(lw, tp_ax=p_tp, ep_ax=p_ep, tp_sz=int(mc.prefill_tp_size), ep_on=mc.uses_ep_prefill, o_groups=int(params.o_groups))
        pl = _place_by_spec(lw, ps, plan.prefill_mesh)
        p_lyrs.append(pl)
        if same:
            d_lyrs.append(jax.tree_util.tree_map(lambda a, s: sp.zero_copy_mesh_alias(a, plan.decode_mesh, tuple(s)), pl, ps))
        else:
            ds = _layer_spec_tree(lw, tp_ax=d_tp, ep_ax=d_ep, tp_sz=int(mc.decode_tp_size), ep_on=mc.uses_ep_decode, o_groups=int(params.o_groups))
            d_lyrs.append(_place_by_spec(lw, ds, plan.decode_mesh))
    plan.prefill_layers, plan.decode_layers = tuple(p_lyrs), tuple(d_lyrs)
    rep_p, rep_d = sp.make_sharding(plan.prefill_mesh, ()), sp.make_sharding(plan.decode_mesh, ())
    if embed is not None:
        plan.embed = jax.device_put(jnp.asarray(embed), rep_p)
    if final_norm is not None:
        plan.final_norm = jax.device_put(jnp.asarray(final_norm), rep_d)
    if lm_head is not None:
        plan.lm_head = jax.device_put(jnp.asarray(lm_head), rep_d)
    if slice_cfg is not None:
        lset = set(plan.layer_ids)
        r2 = tuple(i for i in slice_cfg.kv_source_layer_ids if slice_cfg.ratio_of(i) == 2 and i in lset) or tuple(i for i in slice_cfg.kv_source_layer_ids if slice_cfg.ratio_of(i) == 2)
        r1 = tuple(i for i in slice_cfg.kv_source_layer_ids if slice_cfg.ratio_of(i) == 1 and i in lset) or tuple(i for i in slice_cfg.kv_source_layer_ids if slice_cfg.ratio_of(i) == 1)
        has_comp, g_pre, g_dec = any(lw.get("compressor") is not None or lw.get("indexer") is not None for lw in merged), {}, {}
        for lw in (merged if has_comp else ()):
            if gw := {k: {sk: jax.device_put(jnp.asarray(sv), rep_p) for sk, sv in lw[k].items()} for k in ("compressor", "indexer") if lw.get(k) is not None}:
                g_pre[int(lw["layer_id"])] = gw
                g_dec[int(lw["layer_id"])] = jax.tree_util.tree_map(lambda a: sp.zero_copy_mesh_alias(a, plan.decode_mesh, ()), gw)
        plan.global_meta = {
            "has_comp": has_comp,
            "r2_comp_lids": r2,
            "r1_comp_lids": r1,
            "kv_src_map": {l: layer_roles(l, slice_cfg).kv_source_of for l in plan.layer_ids},
            "idx_src_map": {l: layer_roles(l, slice_cfg).index_source_of for l in plan.layer_ids},
            "ratio_map": {l: slice_cfg.ratio_of(l) for l in plan.layer_ids},
            "cand_src_lid": int(slice_cfg.candidate_source_layer_id),
            "prefill": g_pre,
            "decode": g_dec,
        }
    return plan


def init_spmd_pools(plan: Dsv41SpmdPlan, params: Dsv41ModelParams, *, blocks_per_rank: int, block_size: int, slice_cfg: Optional[Dsv41SliceConfig] = None) -> Dict[str, Any]:
    del slice_cfg
    jax, _, jnp = sbind.require_worker_jax()
    mc, n_lyrs = plan.mode_cfg, max(1, len(plan.layer_ids))
    kv_ranks = max(1, int(mc.decode_dp_size), int(mc.prefill_cp_size), int(mc.prefill_tp_size)) if mc.kv_layout == "page_sharded" else 1
    ppr, bs, hd = int(blocks_per_rank), int(block_size), int(params.head_dim)
    dt = jnp.bfloat16 if str(jax.default_backend()) == "tpu" else jnp.float32
    use_pre = mc.kv_layout == "page_sharded" and int(mc.decode_dp_size) <= 1 and (int(mc.prefill_cp_size) > 1 or int(mc.prefill_tp_size) > 1)
    sh = sp.make_sharding(plan.prefill_mesh, ("cp" if int(mc.prefill_cp_size) > 1 else "tp", None, None, None)) if use_pre else sp.make_sharding(plan.decode_mesh, ("dp", None, None, None) if kv_ranks > 1 else ())
    z = lambda shp, d=dt: jax.device_put(jnp.zeros(shp, dtype=d), sh)
    pools: Dict[str, Any] = {"k": [z((kv_ranks, ppr, bs, hd)) for _ in range(n_lyrs)], "v": [z((kv_ranks, ppr, bs, hd)) for _ in range(n_lyrs)], "blocks_per_rank": ppr, "kv_ranks": kv_ranks, "block_size": bs}
    if (gm := plan.global_meta) is not None:
        nr2, nr1, ihd, bs2 = max(1, len(gm["r2_comp_lids"])), max(1, len(gm["r1_comp_lids"])), int(params.indexer_head_dim), max(1, bs // 2)
        pools["global_pools"] = (
            [z((kv_ranks, ppr, bs2, hd)) for _ in range(nr2)],
            [z((kv_ranks, ppr, bs, hd)) for _ in range(nr1)],
            [z((kv_ranks, ppr, bs2, ihd)) for _ in range(nr2)],
            [z((kv_ranks, ppr, bs, ihd)) for _ in range(nr1)],
            [z((kv_ranks, ppr, bs, hd + 1), jnp.float32) for _ in range(nr2)],
        )
    plan.spmd_pools = pools
    plan.dp_block_map.clear()
    plan.dp_by_rank.clear()
    plan.dp_used.clear()
    return pools


@functools.lru_cache(maxsize=1)
def _mxfp_bind_fns() -> Dict[str, Any]:
    jax, lax, jnp = sbind.require_worker_jax()

    def _deq(wu: Any, su: Any) -> Any:
        wf = lax.bitcast_convert_type(wu, jnp.float8_e4m3fn).astype(jnp.float32)
        sf = q_mxfp.e8m0_to_fp32_bits(su, ff_policy="nan")
        return (wf.reshape(sf.shape[0], 32, sf.shape[1], 32) * sf[:, None, :, None]).reshape(sf.shape[0] * 32, sf.shape[1] * 32)

    return {"deq_f32": jax.jit(_deq), "deq_bf16": jax.jit(lambda w, s: _deq(w, s).astype(jnp.bfloat16))}


def load_and_bind_stage_weights(runner: Any, cfg_map: Mapping[str, Any]) -> None:
    import numpy as np

    jax, _, _ = sbind.require_worker_jax()
    t0, model_dir, lin_dt = time.perf_counter(), str(cfg_map.get("model_path") or ""), str(cfg_map.get("linear_dtype", "bf16"))
    source, devs = rcache.TensorSource.from_config(cfg_map, model_id="dsv41"), sp.select_worker_devices(jax.devices(), cfg_map)
    if is_spmd_active(cfg_map):
        mc_ = sp.resolve_parallel_mode(cfg_map)
        devs = sp.slice_stage_devices(devs, pp_size=mc_.pp_size, pp_rank=mc_.pp_rank)[: mc_.stage_devices_count]
    ldevs = {int(l): pps.stage_layer_device(int(l), runner.stage.layer_start, devs) for l in runner.layers}
    runner._layer_device_map = ldevs
    dev0, dev_l = (ldevs[runner.layers[0]], ldevs[runner.layers[-1]]) if runner.layers else (devs[0], devs[-1])
    p, act, fns = runner.params, q_mxfp.fuse_act_for_swiglu_limit(runner.params.swiglu_limit), _mxfp_bind_fns()
    fp8_d = bool(cfg_map.get("fp8_dense", str(jax.default_backend()) == "tpu" and lin_dt == "bf16"))
    put_f32 = lambda v, dv: jax.device_put(np.asarray(v, np.float32), dv)

    def _grp(buf: Dict[str, Any], pre: str, pairs: Sequence[Tuple[str, str]], dv: Any, idx: int) -> Dict[str, Any]:
        res: Dict[str, Any] = {}
        for ws, ss in pairs:
            nm = ws.split(".")[idx]
            if not ss:
                res[nm] = sbind.bf16_u16_to_jax(buf.pop(pre + ws), dv)
                continue
            wu, su = q_mxfp.as_raw_u8_host(buf.pop(pre + ws), pre + ws), q_mxfp.as_raw_u8_host(buf.pop(pre + ss), pre + ss)
            if fp8_d:
                res[nm], res[f"{nm}_scale"] = qbind.quantize_mxfp8_to_row_fp8_device(wu, su, fns["deq_f32"], device=dv)
            else:
                res[nm] = fns["deq_f32" if lin_dt == "f32" else "deq_bf16"](jax.device_put(wu, dv), jax.device_put(su, dv))
                res[nm].block_until_ready()
        return res

    gkeys = (("embed.weight",) if runner.stage.is_first_stage else ()) + (("norm.weight", "head.weight")[: 2 if (bool(cfg_map.get("include_head", True)) and "head.weight" in source) else 1] if runner.stage.is_last_stage else ())
    gb = dict(source.iter_tensors([k for k in gkeys if k in source], allow_lru=False))
    emb_j = sbind.bf16_u16_to_jax(gb["embed.weight"], dev0) if runner.stage.is_first_stage and "embed.weight" in gb else None
    fn_j = sbind.bf16_u16_to_jax(gb["norm.weight"], dev_l) if runner.stage.is_last_stage and "norm.weight" in gb else None
    hd_j = sbind.bf16_u16_to_jax(gb["head.weight"], dev_l) if runner.stage.is_last_stage and "head.weight" in gb else None
    num_exp = cfg_map.get("num_experts")
    n_exp = int(runner.slice_cfg.num_routed_experts if num_exp is None else num_exp)
    jax_layers, engram_mmaps, runner._moe_gmm_bind = [], {}, {}
    layer_req = [(lid, [k for k in expected_layer_names(lid, runner.slice_cfg, num_exp, False) if k in source]) for lid in runner.layers]
    for lid, buf in rcache.iter_layer_buffers(source, layer_req, allow_lru=False):
        roles, dv, pre = layer_roles(lid, runner.slice_cfg), ldevs[lid], f"layers.{lid}."
        attn = {**_grp(buf, pre, ATTN_MXFP8_LINEAR_SUFFIXES, dv, 1), **{s.split(".")[1]: sbind.bf16_u16_to_jax(buf.pop(pre + s), dv) for s in ATTN_BF16_SUFFIXES}, "sink": put_f32(buf.pop(pre + "attn.attn_sink"), dv)}
        norms = {s.split(".")[0]: sbind.bf16_u16_to_jax(buf.pop(pre + s), dv) for s in NORM_BF16_SUFFIXES}
        hc = {s.replace("hc_", "").replace(".", "_"): put_f32(buf.pop(pre + s), dv) for s in HC_F32_SUFFIXES}
        comp = {s.split("compressor.")[1].split(".")[0]: sbind.bf16_u16_to_jax(buf.pop(pre + s), dv) for s in (COMPRESSOR_RATIO2_SUFFIXES if roles.ratio == 2 else COMPRESSOR_RATIO1_SUFFIXES)} if roles.is_kv_source else None
        isuf = (list(INDEXER_Q_SUFFIXES) if roles.is_index_source else []) + (list(INDEXER_K_SUFFIXES) if roles.is_kv_source else [])
        idx_w = _grp(buf, pre, isuf, dv, 2) if isuf else None
        engram = _grp(buf, pre, ENGRAM_SUFFIXES, dv, 1) if roles.is_engram else None
        if roles.is_engram and bool(cfg_map.get("include_engram_embed", False)) and (pre + "engram.embed.weight") in source:
            engram["embed"] = engram_mmaps[lid] = EngramEmbedMmap(os.path.join(model_dir, source.tensor_spec(pre + "engram.embed.weight").shard), os.path.join(model_dir, source.tensor_spec(pre + "engram.embed.scale").shard), lid)
        bound = q_mxfp.bind_expert_layer({k: np.stack([q_mxfp.as_raw_u8_host(buf.pop(f"{pre}ffn.experts.{e}.{w}.{suf}"), w) for e in range(n_exp)]) for w in ("w1", "w2", "w3") for k, suf in ((w, "weight"), (f"{w}_scale", "scale"))}, inter=p.moe_intermediate_size, hidden=p.hidden_size)
        tuned_v7.validate_expert_weights(bound.w13_packed, bound.w13_scale_f32, bound.w2_packed, bound.w2_scale_f32, n_experts=n_exp, inter=p.moe_intermediate_size, hidden=p.hidden_size, fuse_act=act)
        runner._moe_gmm_bind[lid] = {"w13": jax.device_put(bound.w13_packed, dv), "w13_scale": jax.device_put(bound.w13_scale_f32, dv), "w2": jax.device_put(bound.w2_packed, dv), "w2_scale": jax.device_put(bound.w2_scale_f32, dv), "topk": p.num_experts_per_tok, "activation": act}
        ffn: Dict[str, Any] = {"gate": sbind.bf16_u16_to_jax(buf.pop(pre + FFN_GATE_WEIGHT_SUFFIX), dv), "gate_bias": put_f32(buf.pop(pre + "ffn.gate.bias"), dv), "shared_experts": _grp(buf, pre, FFN_SHARED_EXPERT_SUFFIXES, dv, 2)}
        if (pre + "ffn.gate.bias_vl") in buf:
            ffn["gate_bias_vl"] = put_f32(buf.pop(pre + "ffn.gate.bias_vl"), dv)
        jax_layers.append({"layer_id": lid, "ratio": roles.ratio, "roles": roles.describe(), "attn": attn, "norms": norms, "hc": hc, "compressor": comp, "indexer": idx_w, "engram": engram, "ffn": ffn})
    runner._slice_weights = Slice4Weights({"embed": emb_j, "final_norm": fn_j, "head": hd_j, "layers": jax_layers}, runner.layers, str(cfg_map.get("expert_mode", "raw")), lin_dt, {"elapsed_s": round(time.perf_counter() - t0, 3)}, {"ok": True}, engram_mmaps)
    runner._weights_ready = True


def _yarn_cs(positions: Any, params: Dsv41ModelParams, jnp: Any) -> Tuple[Any, Any]:
    rd, b, orig = int(params.qk_rope_head_dim), float(params.compress_rope_theta or 160000.0), int(params.rope_original_max_pos or 0)
    if orig > 0:
        return rope.yarn_rope_cos_sin(positions, rd, theta=b, factor=float(params.rope_factor or 16.0), original_seq_len=orig, beta_fast=float(params.rope_beta_fast or 32), beta_slow=float(params.rope_beta_slow or 1), jnp=jnp)
    return rope.rope_cos_sin(positions, rd, b, jnp=jnp)


def _prefill_owner(pool_layer: Any, owner_dp: Any, mc: sp.ParallelModeConfig, rank_ax: Optional[str]) -> Tuple[Any, int, bool]:
    _, lax, jnp = sbind.require_worker_jax()
    if mc.kv_layout == "page_sharded" and int(mc.decode_dp_size) > 1 and rank_ax is not None and int(pool_layer.shape[0]) == 1:
        return (lax.axis_index(rank_ax) == owner_dp), 0, True
    return jnp.asarray(True), (owner_dp if int(pool_layer.shape[0]) > 1 else 0), False


def _produce_compressed_kv(h_l: Any, comp_w: Mapping[str, Any], g_pool: Any, idx_pool: Any, csa_pool: Any, pos_l: Any, val_l: Any, pos_f: Any, val_f: Any, bt: Any, owner_dp: Any, *, ratio: int, params: Dsv41ModelParams, mc: sp.ParallelModeConfig, phase: str, cp_ax: Optional[str], tp_ax: Optional[str]) -> Tuple[Any, Any, Any]:
    _, lax, jnp = sbind.require_worker_jax()
    is_pre, hd, eps, rd, bs = (phase == "prefill"), int(comp_w["wkv"].shape[0]), float(params.rms_norm_eps), int(params.qk_rope_head_dim), int(idx_pool.shape[-2]) * int(ratio)
    h_b = h_l.astype(jnp.bfloat16)
    vals_l = lax.dot_general(h_b, comp_w["wkv"].astype(jnp.bfloat16), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
    sc_l = lax.dot_general(h_b, comp_w["wgate"].astype(jnp.bfloat16), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32) if ratio == 2 else None
    use_cp = bool(is_pre and cp_ax is not None and int(mc.prefill_cp_size) > 1)
    rank_ax = cp_ax if use_cp else tp_ax
    is_own, loc_r, sharded = _prefill_owner(g_pool, owner_dp, mc, rank_ax) if is_pre else (True, 0, False)
    vals_a = lax.all_gather(vals_l, cp_ax, axis=0, tiled=True) if use_cp else vals_l
    sc_a = (lax.all_gather(sc_l, cp_ax, axis=0, tiled=True) if use_cp else sc_l) if ratio == 2 else None
    pos_u, val_u = (pos_f, val_f) if is_pre else (pos_l, val_l)
    if ratio == 2:
        if is_pre:
            min_vp = jnp.min(jnp.where(val_u, pos_u, jnp.int32(1 << 30)))
            prev_p = jnp.where(jnp.any(val_u), jnp.maximum(min_vp - 1, 0), jnp.int32(0))
            st_o = csa_pool[loc_r, bt[jnp.clip(prev_p // bs, 0, bt.shape[0] - 1)], prev_p % bs].astype(jnp.float32)
            prev0 = lax.psum(jnp.where(is_own, st_o, 0.0), rank_ax) if sharded else st_o
            pidx, is_f = jnp.maximum(jnp.arange(int(vals_a.shape[0]), dtype=jnp.int32) - 1, 0), val_u & (pos_u == min_vp)
            vp, sp_ = jnp.where(is_f[:, None], prev0[None, :hd], vals_a[pidx]), jnp.where(is_f[:, None], prev0[None, hd:], sc_a[pidx])
        else:
            prev_p = jnp.maximum(pos_u - 1, 0)
            prev0 = csa_pool[0, bt[jnp.arange(int(pos_u.shape[0])), jnp.clip(prev_p // bs, 0, int(bt.shape[1]) - 1)], prev_p % bs].astype(jnp.float32)
            vp, sp_ = prev0[:, :hd], prev0[:, hd:]
        pv, ps = jnp.stack([vp, vals_a], axis=1), jnp.stack([sp_, sc_a], axis=1)
        ew = jnp.exp(ps - jnp.max(ps, axis=1, keepdims=True))
        lat = base_norms.rms_norm(jnp.sum(pv * (ew / jnp.sum(ew, axis=1, keepdims=True)), axis=1), comp_w["norm"], eps=eps, cast_before_scale=True, out_dtype=jnp.bfloat16)
        st_rows = jnp.concatenate([vals_a, sc_a], axis=-1).astype(csa_pool.dtype)
    else:
        lat, st_rows = base_norms.rms_norm(vals_a, comp_w["norm"], eps=eps, cast_before_scale=True, out_dtype=jnp.bfloat16), None
    ca, sa = _yarn_cs((pos_u // ratio) * ratio, params, jnp)
    g_k = rope.apply_tail_rope(lat, ca, sa, rd, inverse=False)
    idx_k = rope.apply_tail_rope(base_norms.rms_norm(lax.dot_general(lat, comp_w["wk"].astype(jnp.bfloat16), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32).astype(jnp.bfloat16), comp_w["k_norm"], eps=eps, cast_before_scale=True, out_dtype=jnp.bfloat16), ca, sa, rd, inverse=False)
    epp, slots, is_bnd = bs // ratio, pos_u // ratio, val_u & (((pos_u + 1) % ratio) == 0)
    page, off = slots // epp, slots % epp

    def _wr(pt: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
        gp, ip, cp_ = pt
        blk = bt[jnp.clip(page, 0, bt.shape[0] - 1)] if is_pre else bt[jnp.arange(pos_u.shape[0]), jnp.clip(page, 0, bt.shape[1] - 1)]
        bg = jnp.where(is_bnd, blk, gp.shape[1])
        return (
            gp.at[loc_r, bg, off].set(g_k.astype(gp.dtype), mode="drop"),
            ip.at[loc_r, bg, off].set(idx_k.astype(ip.dtype), mode="drop"),
            cp_.at[loc_r, jnp.where(val_u, blk, cp_.shape[1]), pos_u % bs].set(st_rows, mode="drop") if (ratio == 2 and st_rows is not None) else cp_,
        )

    return lax.cond(is_own, _wr, lambda s: s, (g_pool, idx_pool, csa_pool)) if (is_pre and sharded) else _wr((g_pool, idx_pool, csa_pool))


def _attn_stats(scores: Any, mask_b: Any, v: Any, *, batched: bool = False) -> Tuple[Any, Any, Any]:
    jax, lax, jnp = sbind.require_worker_jax()
    cdt = jnp.bfloat16 if str(jax.default_backend()) == "tpu" else v.dtype
    sm = jnp.where(mask_b, scores, jnp.float32(-1e9))
    m = jnp.max(sm, axis=-1)
    pw = jnp.where(mask_b, jnp.exp(sm - m[..., None]), jnp.float32(0.0))
    dims = (((2,), (1,)), ((0,), (0,))) if batched else (((2,), (0,)), ((), ()))
    return lax.dot_general(pw.astype(cdt), v.astype(cdt), dims, preferred_element_type=jnp.float32), jnp.sum(pw, axis=-1), m


def _select_two_level_topk(h_l: Any, q_a: Any, idx_w: Optional[Mapping[str, Any]], i_ctx: Optional[Any], cos1: Any, sin1: Any, pos_l: Any, val_l: Any, *, ratio: int, params: Dsv41ModelParams, phase: str, cand_mode: str = "plain", cand_bitmap: Optional[Any] = None, cand_bsz: int = 8, cand_topk_blk: int = 2048) -> Tuple[Optional[Any], Optional[Any], Optional[Any]]:
    jax, lax, jnp = sbind.require_worker_jax()
    if idx_w is None or i_ctx is None or (n_slots := int(i_ctx.shape[0] if phase == "prefill" else i_ctx.shape[1])) <= (topk := int(params.index_topk)):
        return None, None, None
    nh, dh, rd, nr = int(params.indexer_heads), int(params.indexer_head_dim), int(params.qk_rope_head_dim), int(h_l.shape[0])
    qi = rope.apply_tail_rope(linear.fast_linear_tpu(q_a, idx_w["wq_b"], idx_w.get("wq_b_scale"), out_dtype=q_a.dtype).reshape(nr, nh, dh), cos1, sin1, rd)
    wi = linear.fast_linear_tpu(h_l, idx_w["weights_proj"], out_dtype=jnp.float32) * jnp.float32((dh * nh) ** -0.5)
    dims = (((2,), (1,)), ((), ())) if phase == "prefill" else (((2,), (2,)), ((0,), (0,)))
    logits = jnp.sum(jax.nn.relu(lax.dot_general(qi.astype(jnp.bfloat16), i_ctx.astype(jnp.bfloat16), dims, preferred_element_type=jnp.float32)) * wi[:, :, None], axis=1)
    vis, n_blk, pub = (pos_l + 1) // ratio, (n_slots + cand_bsz - 1) // cand_bsz, None
    masked = jnp.where(val_l[:, None] & (jnp.arange(n_slots, dtype=jnp.int32)[None, :] < vis[:, None]), logits, jnp.float32(-jnp.inf))
    if cand_mode == "publish" and n_blk > cand_topk_blk:
        pad = n_blk * cand_bsz - n_slots
        bsc = jnp.max((jnp.pad(masked, ((0, 0), (0, pad)), constant_values=jnp.float32(-jnp.inf)) if pad else masked).reshape(nr, n_blk, cand_bsz), axis=-1)
        bsc = bsc.at[jnp.arange(nr, dtype=jnp.int32), jnp.clip(jnp.maximum(vis - 1, 0) // cand_bsz, 0, n_blk - 1)].set(jnp.where(val_l & (vis > 0), jnp.float32(jnp.inf), jnp.float32(-jnp.inf)))
        _, cids = lax.top_k(jnp.where(jnp.isnan(bsc), jnp.float32(jnp.inf), bsc), min(cand_topk_blk, n_blk))
        pub = jnp.zeros((nr, n_blk), dtype=jnp.bool_).at[jnp.arange(nr, dtype=jnp.int32)[:, None], jnp.where((jnp.take_along_axis(bsc, cids, axis=-1) > jnp.float32(-jnp.inf)) & val_l[:, None], cids, jnp.int32(n_blk))].set(True, mode="drop")
    elif cand_mode == "restricted" and cand_bitmap is not None:
        masked = jnp.where(cand_bitmap[:, jnp.arange(n_slots, dtype=jnp.int32) // cand_bsz], masked, jnp.float32(-jnp.inf))
    _, tidx = lax.top_k(jnp.where(jnp.isnan(masked), jnp.float32(jnp.inf), masked), topk)
    return tidx, jnp.isfinite(jnp.take_along_axis(masked, tidx, axis=-1)) & val_l[:, None] & (tidx < vis[:, None]), pub


def _swa_and_dual_attention(q_rot: Any, k_rot: Any, kp: Any, vp: Any, pos_l: Any, val_l: Any, bt: Any, owner_dp: Any, *, g_ctx: Any, topk_idx: Any, topk_val: Any, ratio: int, hd: int, swa_win: int, sink: Any, mc: sp.ParallelModeConfig, phase: str, cp_ax: Optional[str], tp_ax: Optional[str], has_prefix: bool) -> Tuple[Any, Any, Any]:
    jax, lax, jnp = sbind.require_worker_jax()
    is_pre, bs, scale = (phase == "prefill"), int(kp.shape[-2]), jnp.float32(1.0 / math.sqrt(hd))
    cdt = jnp.bfloat16 if str(jax.default_backend()) == "tpu" else q_rot.dtype
    if is_pre:
        use_cp = bool(cp_ax is not None and int(mc.prefill_cp_size) > 1)
        rank_ax = cp_ax if use_cp else tp_ax
        is_own, loc_r, sharded = _prefill_owner(kp, owner_dp, mc, rank_ax)
        k_full = lax.all_gather(k_rot.astype(kp.dtype), cp_ax, axis=0, tiled=True) if use_cp else k_rot.astype(kp.dtype)
        pos_f, val_f = (lax.all_gather(pos_l, cp_ax, axis=0, tiled=True), lax.all_gather(val_l, cp_ax, axis=0, tiled=True)) if use_cp else (pos_l, val_l)

        def _wk(kv_p: Tuple[Any, Any]) -> Tuple[Any, Any]:
            bw = jnp.where(val_f, bt[jnp.clip(pos_f // bs, 0, bt.shape[0] - 1)], kv_p[0].shape[1])
            return kv_p[0].at[loc_r, bw, pos_f % bs].set(k_full.astype(kv_p[0].dtype), mode="drop"), kv_p[1].at[loc_r, bw, pos_f % bs].set(k_full.astype(kv_p[1].dtype), mode="drop")

        kp, vp = lax.cond(is_own, _wk, lambda s: s, (kp, vp)) if sharded else _wk((kp, vp))
        if has_prefix:
            max_vp = jnp.max(jnp.where(val_f, pos_f, jnp.int32(0)))
            win_p = min(int(bt.shape[0]), (int(pos_f.shape[0]) + swa_win + bs - 1) // bs + 1) if swa_win > 0 else int(bt.shape[0])
            log_p = jnp.clip(max_vp // bs, 0, bt.shape[0] - 1) + jnp.arange(-win_p + 1, 1, dtype=jnp.int32)
            k_own = kp[loc_r, bt[jnp.clip(log_p, 0, bt.shape[0] - 1)]].reshape(win_p * bs, hd)
            k_ctx = lax.psum(jnp.where(is_own, k_own.astype(jnp.float32), 0.0), rank_ax).astype(kp.dtype) if sharded else k_own
            k_pos = (log_p[:, None] * bs + jnp.arange(bs, dtype=jnp.int32)[None, :]).reshape(win_p * bs)
            k_val = jnp.broadcast_to((log_p >= 0)[:, None], (win_p, bs)).reshape(win_p * bs) & (k_pos <= max_vp)
        else:
            k_ctx, k_pos, k_val = k_full, pos_f, val_f
        if ratio == 0 or g_ctx is None:
            return gqa_rpa.causal_window_attention_tiled(q_rot, k_ctx, k_ctx, pos_l, k_pos, val_l, k_val, swa_win, sink=sink), kp, vp
        diff = pos_l[:, None] - k_pos[None, :]
        smask = (diff >= 0) & val_l[:, None] & k_val[None, :] & ((diff < swa_win) if swa_win > 0 else True)
        swa_acc, swa_l, swa_m = _attn_stats(lax.dot_general(q_rot.astype(cdt), k_ctx.astype(cdt), (((2,), (1,)), ((), ())), preferred_element_type=jnp.float32) * scale, smask[:, None, :], k_ctx)
    else:
        b_l, ppr_bt = int(pos_l.shape[0]), int(bt.shape[1])
        bw = jnp.where(val_l, bt[jnp.arange(b_l), jnp.clip(pos_l // bs, 0, ppr_bt - 1)], kp.shape[1])
        kp = kp.at[0, bw, pos_l % bs].set(k_rot.astype(kp.dtype), mode="drop")
        vp = vp.at[0, bw, pos_l % bs].set(k_rot.astype(vp.dtype), mode="drop")
        win_p = min(ppr_bt, (swa_win + bs - 1) // bs + 1) if swa_win > 0 else ppr_bt
        log_p = jnp.clip(pos_l // bs, 0, ppr_bt - 1)[:, None] + jnp.arange(-win_p + 1, 1, dtype=jnp.int32)[None, :]
        k_ctx = kp[0, jnp.take_along_axis(bt, jnp.clip(log_p, 0, ppr_bt - 1), axis=1)].reshape(b_l, win_p * bs, hd).astype(cdt)
        diff = pos_l[:, None] - (log_p[:, :, None] * bs + jnp.arange(bs, dtype=jnp.int32)[None, None, :]).reshape(b_l, win_p * bs)
        smask = (diff >= 0) & jnp.broadcast_to((log_p >= 0)[:, :, None], (b_l, win_p, bs)).reshape(b_l, win_p * bs) & val_l[:, None] & ((diff < swa_win) if swa_win > 0 else True)
        swa_acc, swa_l, swa_m = _attn_stats(lax.dot_general(q_rot.astype(cdt), k_ctx, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32) * scale, smask[:, None, :], k_ctx, batched=True)
    sb = None if sink is None else sink.astype(jnp.float32)[None, :]
    if ratio == 0 or g_ctx is None:
        m_a = swa_m if sb is None else jnp.maximum(swa_m, sb)
        ws = jnp.exp(swa_m - m_a)
        l_a, acc_a = swa_l * ws + (jnp.exp(sb - m_a) if sb is not None else 0.0), swa_acc * ws[:, :, None]
    else:
        qf = q_rot.astype(cdt)
        if is_pre:
            n_s = int(g_ctx.shape[0])
            gm_ = jnp.zeros((int(qf.shape[0]), n_s), dtype=jnp.bool_).at[jnp.arange(int(qf.shape[0]), dtype=jnp.int32)[:, None], jnp.where(topk_val, jnp.clip(topk_idx, 0, n_s - 1), jnp.int32(n_s))].set(True, mode="drop") if (topk_idx is not None and topk_val is not None) else (val_l[:, None] & (jnp.arange(n_s, dtype=jnp.int32)[None, :] < ((pos_l + 1) // ratio)[:, None]))
            g_acc, g_l, g_m = _attn_stats(lax.dot_general(qf, g_ctx.astype(cdt), (((2,), (1,)), ((), ())), preferred_element_type=jnp.float32) * scale, gm_[:, None, :], g_ctx)
        elif topk_idx is not None and topk_val is not None:
            gs = g_ctx[jnp.arange(pos_l.shape[0], dtype=jnp.int32)[:, None], jnp.clip(topk_idx, 0, int(g_ctx.shape[1]) - 1)].astype(cdt)
            g_acc, g_l, g_m = _attn_stats(lax.dot_general(qf, gs, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32) * scale, topk_val[:, None, :], gs, batched=True)
        else:
            g_acc, g_l, g_m = _attn_stats(lax.dot_general(qf, g_ctx.astype(cdt), (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32) * scale, (val_l[:, None] & (jnp.arange(int(g_ctx.shape[1]), dtype=jnp.int32)[None, :] < ((pos_l + 1) // ratio)[:, None]))[:, None, :], g_ctx, batched=True)
        m_a = jnp.maximum(swa_m, g_m) if sb is None else jnp.maximum(jnp.maximum(swa_m, g_m), sb)
        ws, wg = jnp.exp(swa_m - m_a), jnp.exp(g_m - m_a)
        l_a = swa_l * ws + g_l * wg + (jnp.exp(sb - m_a) if sb is not None else 0.0)
        acc_a = swa_acc * ws[:, :, None] + g_acc * wg[:, :, None]
    return jnp.where(val_l[:, None, None] & (l_a[:, :, None] > 0.0), acc_a / jnp.maximum(l_a[:, :, None], 1e-12), jnp.float32(0.0)).astype(q_rot.dtype), kp, vp


def _moe_ffn_step(h_in: Any, ffn: Mapping[str, Any], *, params: Dsv41ModelParams, mc: sp.ParallelModeConfig, phase: str, ep_ax: Any, tp_ax: Optional[str], router_topk: str, image_mask: Optional[Any]) -> Any:
    jax, _, jnp = sbind.require_worker_jax()
    ids, wts = router.route_noaux_bias_topk(h_in, ffn["gate"], ffn.get("gate_bias"), topk=int(params.num_experts_per_tok), route_scale=float(params.routed_scaling_factor), score_func=str(params.score_func), norm_topk_prob=bool(params.norm_topk_prob), topk_impl=router_topk, gate_bias_vl=ffn.get("gate_bias_vl"), image_mask=image_mask, return_ids_first=True)
    ep_on = bool(mc.uses_ep_prefill if phase == "prefill" else mc.uses_ep_decode)
    ep_sz = int(mc.prefill_ep_size if phase == "prefill" else mc.decode_ep_size) if ep_on else 1
    tp_sz = int(mc.prefill_tp_size if phase == "prefill" else mc.decode_tp_size)
    w13, w2, s13, s2, act = ffn.get("w13"), ffn.get("w2"), ffn.get("w13_scale"), ffn.get("w2_scale"), q_mxfp.fuse_act_for_swiglu_limit(float(params.swiglu_limit))
    if w13 is not None and s13 is not None and str(jax.default_backend()) == "tpu" and ep_on and ep_sz > 1:
        from rtp_llm.tpu.worker.kernels.mxfp_moe import ep_moe_w4a8_decode, ep_moe_w4a8_prefill

        routed = (ep_moe_w4a8_prefill if phase == "prefill" else ep_moe_w4a8_decode)(h_in, wts, ids, w13, s13, w2, s2, ep_axis=ep_ax, ep_size=ep_sz, activation=act)
    else:
        routed = ep_moe.ep_moe_allgather_gmm(h_in, wts, ids, w13, w2, s13, s2, ep_axis=(ep_ax if ep_on else None), ep_size=ep_sz, tp_axis=tp_ax, tp_size=tp_sz, n_routed=int(params.num_routed_experts), activation=act, clamp_limit=float(params.swiglu_limit), w1=ffn.get("w1"), w3=ffn.get("w3"))
    if (sh := ffn.get("shared_experts")) is None:
        return routed
    gs, us = linear.fast_linear_pair_tpu(h_in, sh["w1"], sh.get("w1_scale"), sh["w3"], sh.get("w3_scale"), out_dtype=jnp.float32)
    shared = linear.fast_linear_tpu(base_norms.silu_mul(gs, us, clamp_limit=float(params.swiglu_limit), jnp=jnp).astype(h_in.dtype), sh["w2"], sh.get("w2_scale"), out_dtype=h_in.dtype)
    return (routed.astype(jnp.float32) + shared.astype(jnp.float32)).astype(h_in.dtype)


def _spmd_layer_step(res: Any, prev_m: Any, lw: Mapping[str, Any], kp: Any, vp: Any, pos_l: Any, val_l: Any, bt: Any, owner_dp: Any, *, cos_sin: Tuple[Any, Any], params: Dsv41ModelParams, mc: sp.ParallelModeConfig, phase: str, cp_ax: Optional[str], tp_ax: Optional[str], ep_ax: Any, comb_gated: bool, router_topk: str, has_prefix: bool, image_mask: Optional[Any], g_ctx: Any = None, topk_idx: Any = None, topk_val: Any = None, ratio: int = 0) -> Tuple[Any, Any, Any, Any]:
    eps, rd, hd = float(params.rms_norm_eps), int(params.qk_rope_head_dim), int(params.head_dim)
    tp_sz = int(mc.prefill_tp_size if phase == "prefill" else mc.decode_tp_size)
    loc_qh, (cos0, sin0) = int(params.num_q_heads) // (tp_sz if tp_ax else 1), cos_sin
    y, post, comb, prev_m = mhc_pre(res, lw["hc"]["attn_fn"], lw["hc"]["attn_scale"], lw["hc"]["attn_base"], prev_m, hc_mult=int(params.hc_mult), hc_sinkhorn_iters=int(params.hc_sinkhorn_iters), hc_eps=float(params.hc_eps), rms_eps=eps, comb_gated=comb_gated)
    h_in, attn = base_norms.rms_norm(y, lw["norms"]["attn_norm"], eps=eps, cast_before_scale=True), lw["attn"]
    qa_r, k_r = linear.fast_linear_pair_tpu(h_in, attn["wq_a"], attn.get("wq_a_scale"), attn["wkv"], attn.get("wkv_scale"))
    q = linear.fast_linear_tpu(base_norms.rms_norm(qa_r, attn["q_norm"], eps=eps, cast_before_scale=True), attn["wq_b"], attn.get("wq_b_scale")).reshape(int(h_in.shape[0]), loc_qh, hd)
    ao, kp, vp = _swa_and_dual_attention(rope.apply_tail_rope(q, cos0, sin0, rd), rope.apply_tail_rope(base_norms.rms_norm(k_r, attn["kv_norm"], eps=eps, cast_before_scale=True), cos0, sin0, rd), kp, vp, pos_l, val_l, bt, owner_dp, g_ctx=g_ctx, topk_idx=topk_idx, topk_val=topk_val, ratio=ratio, hd=hd, swa_win=int(params.sliding_window), sink=attn.get("sink"), mc=mc, phase=phase, cp_ax=cp_ax, tp_ax=tp_ax, has_prefix=has_prefix)
    res = mhc_post(mla_dsa.grouped_o_proj(ao, attn, cos0, sin0, rope_dim=rd, o_groups=int(params.o_groups), o_lora_rank=int(params.o_lora_rank), tp_axis=tp_ax, tp_size=tp_sz), res, post, comb)
    y2, post2, comb2, prev_m = mhc_pre(res, lw["hc"]["ffn_fn"], lw["hc"]["ffn_scale"], lw["hc"]["ffn_base"], prev_m, hc_mult=int(params.hc_mult), hc_sinkhorn_iters=int(params.hc_sinkhorn_iters), hc_eps=float(params.hc_eps), rms_eps=eps, comb_gated=comb_gated)
    return mhc_post(_moe_ffn_step(base_norms.rms_norm(y2, lw["norms"]["ffn_norm"], eps=eps, cast_before_scale=True), lw["ffn"], params=params, mc=mc, phase=phase, ep_ax=ep_ax, tp_ax=tp_ax, router_topk=router_topk, image_mask=image_mask), res, post2, comb2), prev_m, kp, vp


def _dsv41_phase_axes(plan: Dsv41SpmdPlan, phase: str) -> Tuple[Any, bool, int, int, int, Optional[str], Optional[str], bool, Any, Optional[str], Optional[str], Any]:
    from jax.sharding import PartitionSpec as P

    mc, is_pre = plan.mode_cfg, (phase == "prefill")
    mesh = plan.prefill_mesh if is_pre else plan.decode_mesh
    cp_sz = int(mc.prefill_cp_size) if is_pre else 1
    dp_sz = int(mc.decode_dp_size) if not is_pre else 1
    tp_sz = int(mc.prefill_tp_size if is_pre else mc.decode_tp_size)
    cp_ax = "cp" if (is_pre and cp_sz > 1) else None
    tp_ax = "tp" if tp_sz > 1 else None
    ep_on = bool(mc.uses_ep_prefill if is_pre else mc.uses_ep_decode)
    ep_ax = (mc.ep_axis_for_prefill if is_pre else mc.ep_axis_for_decode) if ep_on else None
    row_ax = cp_ax if (is_pre and cp_sz > 1) else ("dp" if (not is_pre and dp_sz > 1) else None)
    pool_ax = ("cp" if cp_sz > 1 else ("tp" if tp_sz > 1 else None)) if is_pre else ("dp" if dp_sz > 1 else None)
    pool_sp = P(pool_ax, None, None, None) if (mc.kv_layout == "page_sharded" and pool_ax) else P()
    return mesh, is_pre, cp_sz, dp_sz, tp_sz, cp_ax, tp_ax, ep_on, ep_ax, row_ax, pool_ax, pool_sp


