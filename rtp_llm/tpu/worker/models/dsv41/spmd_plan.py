# -*- coding: utf-8 -*-
"""DeepSeek V4.1 SPMD plan, weight sharding/loading, and per-layer attention/MoE step math."""
from __future__ import annotations

from dataclasses import dataclass, field
import functools
import math
import os
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.modules.base import linear, norms as base_norms, rope
from rtp_llm.tpu.worker.modules.hybrid.hyper_conn import mhc_post, mhc_pre
from rtp_llm.tpu.worker.modules.moe import ep_moe, router
from rtp_llm.tpu.worker.quant import mxfp as q_mxfp, tuned_v7
from rtp_llm.tpu.worker.runtime import batch_meta as bm, layer_compile as lcomp, spmd_mesh as sp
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
    DEFAULT_PREFILL_Q_BUCKETS,
    DEFAULT_PREFILL_S_MAX,
    Dsv41AttnWeights,
    Dsv41CompressorWeights,
    Dsv41EngramWeights,
    Dsv41FfnWeights,
    Dsv41GlobalLayerWeights,
    Dsv41HcWeights,
    Dsv41HostLayer,
    Dsv41IndexerWeights,
    Dsv41LayerWeights,
    Dsv41ModelParams,
    Dsv41NormsWeights,
    Dsv41SharedExpertsWeights,
    Dsv41SliceConfig,
    Dsv41StageWeights,
    Dsv41ZeroBufCache,
    EngramEmbedMmap,
    FFN_GATE_WEIGHT_SUFFIX,
    FFN_SHARED_EXPERT_SUFFIXES,
    HC_F32_SUFFIXES,
    INDEXER_K_SUFFIXES,
    INDEXER_Q_SUFFIXES,
    NORM_BF16_SUFFIXES,
    Slice4Weights,
    _mval,
    compute_p_max,
    expected_layer_names,
    is_spmd_active,
    layer_roles,
)
from .dsa_paged_attn import (
    decode_swa_and_dual_attn,
    ring_q_swa_and_sparse_attn,
    write_swa_kv_first,
)


@dataclass(frozen=True)
class Dsv41GlobalMeta:
    has_comp: bool
    r2_comp_lids: Tuple[int, ...]
    r1_comp_lids: Tuple[int, ...]
    kv_src_map: Dict[int, int]
    idx_src_map: Dict[int, int]
    ratio_map: Dict[int, int]
    cand_src_lid: int
    prefill: Dict[int, Dsv41GlobalLayerWeights]
    decode: Dict[int, Dsv41GlobalLayerWeights]


@dataclass
class Dsv41SpmdPools:
    k: List[Any]
    v: List[Any]
    blocks_per_rank: int
    kv_ranks: int
    block_size: int
    global_pools: Optional[Tuple[List[Any], List[Any], List[Any], List[Any], List[Any]]] = None


@dataclass
class Dsv41SpmdPlan:
    mode_cfg: Any
    prefill_mesh: Any
    decode_mesh: Any
    ep_mesh: Any
    stage_devices: Tuple[Any, ...]
    layer_ids: Tuple[int, ...] = ()
    prefill_layers: Tuple[Dsv41LayerWeights, ...] = ()
    decode_layers: Tuple[Dsv41LayerWeights, ...] = ()
    embed: Any = None
    final_norm: Any = None
    lm_head: Any = None
    spmd_pools: Optional[Dsv41SpmdPools] = None
    global_meta: Optional[Dsv41GlobalMeta] = None
    ffn_meta: Dict[int, qbind.BoundFfnMeta] = field(default_factory=dict)
    mhc_comb_gated: bool = False
    router_topk: str = "sort"
    dp_block_map: Dict[int, int] = field(default_factory=dict)
    dp_by_rank: Dict[Tuple[int, int], int] = field(default_factory=dict)
    dp_used: Dict[int, Dict[int, int]] = field(default_factory=dict)
    spmd_exec: Optional[SpmdStepExecutor] = None
    layer_exec: Optional[lcomp.CompiledLayerExecutor] = None
    prefill_q_buckets: Tuple[int, ...] = DEFAULT_PREFILL_Q_BUCKETS
    prefill_s_max: int = DEFAULT_PREFILL_S_MAX
    prefill_p_max: int = 0
    max_model_len: int = 0
    zero_buf_cache: Dict[Tuple[Any, ...], Dsv41ZeroBufCache] = field(default_factory=dict)
    decode_fmap_len: int = 1

    def parallel_summary(self) -> Dict[str, Any]:
        return self.mode_cfg.summary()

    @property
    def sharded_embed_prefill(self) -> Any:
        return self.embed

    @property
    def prefill_stable(self) -> Tuple[Dsv41LayerWeights, ...]:
        return self.prefill_layers

    @property
    def decode_stable(self) -> Tuple[Dsv41LayerWeights, ...]:
        return self.decode_layers

    @property
    def _layer_exec(self) -> Optional[lcomp.CompiledLayerExecutor]:
        return self.layer_exec


def build_dsv41_spmd_plan(cfg_map: Mapping[str, Any], devices: Optional[Sequence[Any]] = None) -> Dsv41SpmdPlan:
    jax, _, _ = sbind.require_worker_jax()
    devs = list(devices) if devices is not None else sp.select_worker_devices(jax.devices(), cfg_map)
    plan_spec = resolve_spmd_plan(
        cfg_map,
        is_moe=True,
        supports_pp=True,
        visible_devices=(len(devs) if devices is not None or _mval(cfg_map, "device_indices") is not None else None),
        require_cp_eq_dp=True,
    )
    ex = SpmdStepExecutor(plan_spec, cfg_map, devices=devs)
    sdevs = tuple(ex.decode_mesh.devices.flat)
    qb = tuple(bm.positive_buckets(_mval(cfg_map, "prefill_token_buckets") or DEFAULT_PREFILL_Q_BUCKETS, "prefill_token_buckets"))
    s_max = int(_mval(cfg_map, "prefill_s_max") or _mval(cfg_map, "max_prefill_seqs") or DEFAULT_PREFILL_S_MAX)
    p_max = int(_mval(cfg_map, "prefill_p_max") or 0)
    max_ml = int(_mval(cfg_map, "max_model_len") or _mval(cfg_map, "max_seq_len") or 0)
    return Dsv41SpmdPlan(
        plan_spec.mode,
        ex.prefill_mesh,
        ex.decode_mesh,
        sp.build_stage_mesh(sdevs, (len(sdevs),), ("ep",), ring_order=False),
        sdevs,
        mhc_comb_gated=bool(_mval(cfg_map, "mhc_comb_gated", False)),
        router_topk=router.router_topk_impl(cfg_map),
        spmd_exec=ex,
        layer_exec=lcomp.CompiledLayerExecutor(jax=jax, aot_dispatcher=ex.aot, label="dsv41"),
        prefill_q_buckets=qb,
        prefill_s_max=max(1, s_max),
        prefill_p_max=max(0, p_max),
        max_model_len=max(0, max_ml),
    )


def _dict_to_host_layer(lw: Mapping[str, Any]) -> Dsv41HostLayer:
    a, nm, h = lw["attn"], lw["norms"], lw["hc"]
    attn = Dsv41AttnWeights(
        wq_a=a["wq_a"], q_norm=a["q_norm"], wq_b=a["wq_b"], wkv=a["wkv"], kv_norm=a["kv_norm"],
        wo_a=a["wo_a"], wo_b=a["wo_b"],
        wq_a_scale=_mval(a, "wq_a_scale"), wq_b_scale=_mval(a, "wq_b_scale"), wkv_scale=_mval(a, "wkv_scale"),
        wo_a_scale=_mval(a, "wo_a_scale"), wo_b_scale=_mval(a, "wo_b_scale"),
        sink=a["sink"] if "sink" in a else _mval(lw, "sink"),
    )
    norms = Dsv41NormsWeights(attn_norm=nm["attn_norm"], ffn_norm=nm["ffn_norm"])
    hc = Dsv41HcWeights(
        attn_fn=h["attn_fn"], attn_scale=h["attn_scale"], attn_base=h["attn_base"],
        ffn_fn=h["ffn_fn"], ffn_scale=h["ffn_scale"], ffn_base=h["ffn_base"],
    )
    f = lw["ffn"]
    sh = _mval(f, "shared_experts") or _mval(f, "shared")
    shared = (
        Dsv41SharedExpertsWeights(w1=sh[0], w3=sh[1], w2=sh[2])
        if type(sh) is tuple
        else (
            Dsv41SharedExpertsWeights(
                w1=sh["w1"], w3=sh["w3"], w2=sh["w2"],
                w1_scale=_mval(sh, "w1_scale"), w3_scale=_mval(sh, "w3_scale"), w2_scale=_mval(sh, "w2_scale"),
            )
            if sh is not None
            else None
        )
    )
    ffn = Dsv41FfnWeights(
        gate=f["gate"], gate_bias=_mval(f, "gate_bias"), gate_bias_vl=_mval(f, "gate_bias_vl"),
        shared_experts=shared, w13=_mval(f, "w13"), w13_scale=_mval(f, "w13_scale"),
        w2=_mval(f, "w2"), w2_scale=_mval(f, "w2_scale"), w1=_mval(f, "w1"), w3=_mval(f, "w3"),
    )
    cm = _mval(lw, "compressor")
    comp = Dsv41CompressorWeights(wkv=cm["wkv"], norm=cm["norm"], wgate=_mval(cm, "wgate")) if cm is not None else None
    im = _mval(lw, "indexer")
    idx_w = (
        Dsv41IndexerWeights(
            wq_b=_mval(im, "wq_b"), wq_b_scale=_mval(im, "wq_b_scale"), weights_proj=_mval(im, "weights_proj"),
            wk=_mval(im, "wk"), k_norm=_mval(im, "k_norm"),
        )
        if im is not None
        else None
    )
    return Dsv41HostLayer(
        layer_id=int(lw["layer_id"]), ratio=int(_mval(lw, "ratio", 0)), roles=str(_mval(lw, "roles", "")),
        attn=attn, norms=norms, hc=hc, ffn=ffn, compressor=comp, indexer=idx_w,
        engram=(_mval(lw, "engram")),
    )


def _merge_host_layers(
    layers: Sequence[Union[Dsv41HostLayer, Mapping[str, Any]]],
    moe_bind: Optional[Mapping[int, Union[qbind.MoeGmmBind, Mapping[str, Any]]]],
) -> Tuple[List[Dsv41HostLayer], Dict[int, qbind.BoundFfnMeta]]:
    merged: List[Dsv41HostLayer] = []
    meta_by_lid: Dict[int, qbind.BoundFfnMeta] = {}
    bmap = moe_bind or {}
    for raw in layers:
        hl = raw if type(raw) is Dsv41HostLayer else _dict_to_host_layer(raw)
        b = _mval(bmap, hl.layer_id)
        if b is not None:
            ffn = hl.ffn
            if type(b) is qbind.MoeGmmBind:
                ffn = ffn._replace(w13=b.w13, w13_scale=b.w13_scale, w2=b.w2, w2_scale=b.w2_scale)
                meta_by_lid[hl.layer_id] = qbind.BoundFfnMeta(topk=int(b.topk), activation=str(b.activation))
            else:
                ffn = ffn._replace(
                    w13=b["w13"] if _mval(b, "w13") is not None else ffn.w13,
                    w13_scale=b["w13_scale"] if _mval(b, "w13_scale") is not None else ffn.w13_scale,
                    w2=b["w2"] if _mval(b, "w2") is not None else ffn.w2,
                    w2_scale=b["w2_scale"] if _mval(b, "w2_scale") is not None else ffn.w2_scale,
                )
                meta_by_lid[hl.layer_id] = qbind.BoundFfnMeta(
                    topk=int(_mval(b, "topk", 6)), activation=str(_mval(b, "activation", "silu"))
                )
            hl = Dsv41HostLayer(
                layer_id=hl.layer_id, ratio=hl.ratio, roles=hl.roles, attn=hl.attn,
                norms=hl.norms, hc=hl.hc, ffn=ffn, compressor=hl.compressor,
                indexer=hl.indexer, engram=hl.engram,
            )
        merged.append(hl)
    return merged, meta_by_lid


def _layer_spec_tree(
    lw: Union[Dsv41HostLayer, Dsv41LayerWeights], *, tp_ax: Optional[str], ep_ax: Any, tp_sz: int, ep_on: bool, o_groups: int
) -> Dsv41LayerWeights:
    from jax.sharding import PartitionSpec as P

    rep = P()
    tp_c = P(tp_ax, None) if tp_ax else rep
    tp_r = P(None, tp_ax) if tp_ax else rep
    tp_1 = P(tp_ax) if tp_ax else rep
    ep_0 = P(ep_ax) if (ep_on and ep_ax is not None) else rep
    gd = bool(tp_ax and (int(o_groups) % int(tp_sz) == 0))
    am = {"wq_b": tp_c, "wq_b_scale": tp_1, "sink": tp_1, "wo_a": tp_c if gd else rep, "wo_a_scale": tp_1 if gd else rep, "wo_b": tp_r if gd else rep}
    ep_keys = ("w1", "w2", "w3", "w13", "w13_scale", "w2_scale")
    attn_sp = Dsv41AttnWeights(*(None if v is None else _mval(am, k, rep) for k, v in zip(lw.attn._fields, lw.attn)))
    norms_sp = Dsv41NormsWeights(*(None if v is None else rep for v in lw.norms))
    hc_sp = Dsv41HcWeights(*(None if v is None else rep for v in lw.hc))
    sh_sp = (
        None
        if lw.ffn.shared_experts is None
        else Dsv41SharedExpertsWeights(*(None if v is None else rep for v in lw.ffn.shared_experts))
    )
    ffn_sp = Dsv41FfnWeights(*(
        None
        if v is None
        else (sh_sp if k == "shared_experts" else (ep_0 if k in ep_keys else rep))
        for k, v in zip(lw.ffn._fields, lw.ffn)
    ))
    return Dsv41LayerWeights(attn=attn_sp, norms=norms_sp, hc=hc_sp, ffn=ffn_sp)


def _place_by_spec(lw: Union[Dsv41HostLayer, Dsv41LayerWeights], spec: Dsv41LayerWeights, mesh: Any) -> Dsv41LayerWeights:
    jax, _, jnp = sbind.require_worker_jax()
    from jax.sharding import NamedSharding

    core = Dsv41LayerWeights(lw.attn, lw.norms, lw.hc, lw.ffn) if type(lw) is Dsv41HostLayer else lw
    return jax.tree_util.tree_map(
        lambda s, p: None if s is None else jax.device_put(jnp.asarray(s), NamedSharding(mesh, p)),
        core,
        spec,
        is_leaf=lambda x: x is None,
    )


def shard_stage_weights(
    plan: Dsv41SpmdPlan,
    layers: Sequence[Union[Dsv41HostLayer, Mapping[str, Any]]],
    *,
    embed: Any,
    final_norm: Any,
    lm_head: Any = None,
    params: Dsv41ModelParams,
    slice_cfg: Optional[Dsv41SliceConfig] = None,
    moe_bind: Optional[Mapping[int, Union[qbind.MoeGmmBind, Mapping[str, Any]]]] = None,
) -> Dsv41SpmdPlan:
    jax, _, jnp = sbind.require_worker_jax()
    mc = plan.mode_cfg
    merged, plan.ffn_meta = _merge_host_layers(layers, moe_bind)
    for hl in merged:
        is_eng = hl.engram is not None or (slice_cfg is not None and layer_roles(hl.layer_id, slice_cfg).is_engram)
        if is_eng:
            raise NotImplementedError(f"dsv41 TPU SPMD does not implement engram injection for layer {hl.layer_id}")
    plan.layer_ids = tuple(hl.layer_id for hl in merged)
    p_tp = "tp" if int(mc.prefill_tp_size) > 1 else None
    d_tp = "tp" if int(mc.decode_tp_size) > 1 else None
    p_ep = mc.ep_axis_for_prefill if mc.uses_ep_prefill else None
    d_ep = mc.ep_axis_for_decode if mc.uses_ep_decode else None
    same = int(mc.prefill_tp_size) == int(mc.decode_tp_size) and bool(mc.uses_ep_prefill) == bool(mc.uses_ep_decode) and p_ep == d_ep
    p_lyrs, d_lyrs = [], []
    for hl in merged:
        ps = _layer_spec_tree(hl, tp_ax=p_tp, ep_ax=p_ep, tp_sz=int(mc.prefill_tp_size), ep_on=mc.uses_ep_prefill, o_groups=int(params.o_groups))
        pl = _place_by_spec(hl, ps, plan.prefill_mesh)
        p_lyrs.append(pl)
        if same:
            d_lyrs.append(jax.tree_util.tree_map(
                lambda a, s: None if a is None else sp.zero_copy_mesh_alias(a, plan.decode_mesh, tuple(s)),
                pl, ps, is_leaf=lambda x: x is None,
            ))
        else:
            ds = _layer_spec_tree(hl, tp_ax=d_tp, ep_ax=d_ep, tp_sz=int(mc.decode_tp_size), ep_on=mc.uses_ep_decode, o_groups=int(params.o_groups))
            d_lyrs.append(_place_by_spec(hl, ds, plan.decode_mesh))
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
        for hl in merged:
            r_lid = slice_cfg.ratio_of(hl.layer_id)
            if r_lid > 0:
                kv_src = layer_roles(hl.layer_id, slice_cfg).kv_source_of
                if kv_src is None or kv_src not in lset:
                    raise ValueError(
                        f"dsv41 stage layer {hl.layer_id} (ratio={r_lid}) requires kv_source_of={kv_src} inside stage layers {plan.layer_ids}"
                    )
        r2 = tuple(i for i in slice_cfg.kv_source_layer_ids if slice_cfg.ratio_of(i) == 2 and i in lset)
        r1 = tuple(i for i in slice_cfg.kv_source_layer_ids if slice_cfg.ratio_of(i) == 1 and i in lset)
        has_comp = any(hl.compressor is not None or hl.indexer is not None for hl in merged)
        g_pre: Dict[int, Dsv41GlobalLayerWeights] = {}
        g_dec: Dict[int, Dsv41GlobalLayerWeights] = {}
        for hl in (merged if has_comp else ()):
            if hl.compressor is not None or hl.indexer is not None:
                gw_raw = Dsv41GlobalLayerWeights(compressor=hl.compressor, indexer=hl.indexer)
                gw = jax.tree_util.tree_map(
                    lambda sv: None if sv is None else jax.device_put(jnp.asarray(sv), rep_p),
                    gw_raw,
                    is_leaf=lambda x: x is None,
                )
                g_pre[hl.layer_id] = gw
                g_dec[hl.layer_id] = jax.tree_util.tree_map(
                    lambda a: None if a is None else sp.zero_copy_mesh_alias(a, plan.decode_mesh, ()),
                    gw,
                    is_leaf=lambda x: x is None,
                )
        plan.global_meta = Dsv41GlobalMeta(
            has_comp=has_comp,
            r2_comp_lids=r2,
            r1_comp_lids=r1,
            kv_src_map={l: layer_roles(l, slice_cfg).kv_source_of for l in plan.layer_ids},
            idx_src_map={l: layer_roles(l, slice_cfg).index_source_of for l in plan.layer_ids},
            ratio_map={l: slice_cfg.ratio_of(l) for l in plan.layer_ids},
            cand_src_lid=int(slice_cfg.candidate_source_layer_id),
            prefill=g_pre,
            decode=g_dec,
        )
    return plan


def init_spmd_pools(plan: Dsv41SpmdPlan, params: Dsv41ModelParams, *, blocks_per_rank: int, block_size: int, slice_cfg: Optional[Dsv41SliceConfig] = None) -> Dsv41SpmdPools:
    del slice_cfg
    jax, _, jnp = sbind.require_worker_jax()
    mc, n_lyrs = plan.mode_cfg, max(1, len(plan.layer_ids))
    kv_ranks = max(1, int(mc.decode_dp_size), int(mc.prefill_cp_size)) if mc.kv_layout == sp.KV_LAYOUT_PAGE_SHARDED else 1
    ppr, bs, hd = int(blocks_per_rank), int(block_size), int(params.head_dim)
    dt = jnp.bfloat16 if str(jax.default_backend()) == "tpu" else jnp.float32
    pre_ax = "cp" if int(mc.prefill_cp_size) > 1 else ("tp" if (int(mc.prefill_tp_size) > 1 and int(mc.decode_dp_size) > 1) else None)
    if mc.kv_layout == sp.KV_LAYOUT_PAGE_SHARDED:
        if pre_ax is not None and int(plan.prefill_mesh.shape[pre_ax]) != kv_ranks:
            raise sp.ParallelConfigError(f"dsv41 page_sharded prefill axis {pre_ax!r} size {int(plan.prefill_mesh.shape[pre_ax])} != kv_ranks={kv_ranks}")
        if int(mc.prefill_tp_size) > 1 and pre_ax is None:
            raise sp.ParallelConfigError(f"dsv41 page_sharded requires prefill_cp_size==kv_ranks or matching prefill_tp_size==decode_dp_size, got cp={mc.prefill_cp_size}, tp={mc.prefill_tp_size}, dp={mc.decode_dp_size}")
        if int(mc.decode_dp_size) > 1 and int(plan.decode_mesh.shape["dp"]) != kv_ranks:
            raise sp.ParallelConfigError(f"dsv41 page_sharded decode axis 'dp' size {int(plan.decode_mesh.shape['dp'])} != kv_ranks={kv_ranks}")
    use_pre = mc.kv_layout == sp.KV_LAYOUT_PAGE_SHARDED and int(mc.decode_dp_size) <= 1 and int(mc.prefill_cp_size) > 1
    sh = sp.make_sharding(plan.prefill_mesh, ("cp", None, None, None)) if use_pre else sp.make_sharding(plan.decode_mesh, ("dp", None, None, None) if kv_ranks > 1 else ())
    z = lambda shp, d=dt: jax.device_put(jnp.zeros(shp, dtype=d), sh)
    gpools = None
    if (gm := plan.global_meta) is not None:
        nr2, nr1, ihd, bs2 = max(1, len(gm.r2_comp_lids)), max(1, len(gm.r1_comp_lids)), int(params.indexer_head_dim), max(1, bs // 2)
        gpools = (
            [z((kv_ranks, ppr, bs2, hd)) for _ in range(nr2)],
            [z((kv_ranks, ppr, bs, hd)) for _ in range(nr1)],
            [z((kv_ranks, ppr, bs2, ihd)) for _ in range(nr2)],
            [z((kv_ranks, ppr, bs, ihd)) for _ in range(nr1)],
            [z((kv_ranks, ppr, bs, hd + 1), jnp.float32) for _ in range(nr2)],
        )
    pools = Dsv41SpmdPools(
        k=[z((kv_ranks, ppr, bs, hd)) for _ in range(n_lyrs)],
        v=[z((kv_ranks, ppr, bs, hd)) for _ in range(n_lyrs)],
        blocks_per_rank=ppr,
        kv_ranks=kv_ranks,
        block_size=bs,
        global_pools=gpools,
    )
    plan.spmd_pools = pools
    if plan.prefill_p_max <= 0:
        max_ml = int(plan.max_model_len or (ppr * bs))
        plan.prefill_p_max = compute_p_max(max_ml, bs, kv_num_blocks=ppr * kv_ranks)
    plan.zero_buf_cache.clear()
    plan.dp_block_map.clear()
    plan.dp_by_rank.clear()
    plan.dp_used.clear()
    return pools


@functools.lru_cache(maxsize=1)
def _mxfp_bind_fns() -> Tuple[Any, Any]:
    jax, lax, jnp = sbind.require_worker_jax()

    def _deq(wu: Any, su: Any) -> Any:
        wf = lax.bitcast_convert_type(wu, jnp.float8_e4m3fn).astype(jnp.float32)
        sf = q_mxfp.e8m0_to_fp32_bits(su, ff_policy="nan")
        return (wf.reshape(sf.shape[0], 32, sf.shape[1], 32) * sf[:, None, :, None]).reshape(sf.shape[0] * 32, sf.shape[1] * 32)

    return jax.jit(_deq), jax.jit(lambda w, s: _deq(w, s).astype(jnp.bfloat16))


def load_and_bind_stage_weights(runner: Any, cfg_map: Mapping[str, Any]) -> None:
    import numpy as np

    jax, _, _ = sbind.require_worker_jax()
    for lid in runner.layers:
        if layer_roles(lid, runner.slice_cfg).is_engram:
            raise NotImplementedError(f"dsv41 TPU SPMD does not implement engram injection for layer {lid}")
    t0, model_dir, lin_dt = time.perf_counter(), str(_mval(cfg_map, "model_path") or ""), str(_mval(cfg_map, "linear_dtype", "bf16"))
    source, devs = rcache.TensorSource.from_config(cfg_map, model_id="dsv41"), sp.select_worker_devices(jax.devices(), cfg_map)
    if is_spmd_active(cfg_map):
        mc_ = sp.resolve_parallel_mode(cfg_map)
        devs = sp.slice_stage_devices(devs, pp_size=mc_.pp_size, pp_rank=mc_.pp_rank)[: mc_.stage_devices_count]
    ldevs = {int(l): pps.stage_layer_device(int(l), runner.stage.layer_start, devs) for l in runner.layers}
    runner._layer_device_map = ldevs
    dev0, dev_l = (ldevs[runner.layers[0]], ldevs[runner.layers[-1]]) if runner.layers else (devs[0], devs[-1])
    p, act, (deq_f32_fn, deq_bf16_fn) = runner.params, q_mxfp.fuse_act_for_swiglu_limit(runner.params.swiglu_limit), _mxfp_bind_fns()
    fp8_d = bool(_mval(cfg_map, "fp8_dense", str(jax.default_backend()) == "tpu" and lin_dt == "bf16"))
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
                res[nm], res[f"{nm}_scale"] = qbind.quantize_mxfp8_to_row_fp8_device(wu, su, deq_f32_fn, device=dv)
            else:
                res[nm] = (deq_f32_fn if lin_dt == "f32" else deq_bf16_fn)(jax.device_put(wu, dv), jax.device_put(su, dv))
                res[nm].block_until_ready()
        return res

    gkeys = (("embed.weight",) if runner.stage.is_first_stage else ()) + (("norm.weight", "head.weight")[: 2 if (bool(_mval(cfg_map, "include_head", True)) and "head.weight" in source) else 1] if runner.stage.is_last_stage else ())
    gb = dict(source.iter_tensors([k for k in gkeys if k in source], allow_lru=False))
    emb_j = sbind.bf16_u16_to_jax(gb["embed.weight"], dev0) if runner.stage.is_first_stage and "embed.weight" in gb else None
    fn_j = sbind.bf16_u16_to_jax(gb["norm.weight"], dev_l) if runner.stage.is_last_stage and "norm.weight" in gb else None
    hd_j = sbind.bf16_u16_to_jax(gb["head.weight"], dev_l) if runner.stage.is_last_stage and "head.weight" in gb else None
    num_exp = _mval(cfg_map, "num_experts")
    n_exp = int(runner.slice_cfg.num_routed_experts if num_exp is None else num_exp)
    jax_layers: List[Dsv41HostLayer] = []
    engram_mmaps: Dict[int, EngramEmbedMmap] = {}
    runner._moe_gmm_bind = {}
    layer_req = [(lid, [k for k in expected_layer_names(lid, runner.slice_cfg, num_exp, False) if k in source]) for lid in runner.layers]
    for lid, buf in rcache.iter_layer_buffers(source, layer_req, allow_lru=False):
        roles, dv, pre = layer_roles(lid, runner.slice_cfg), ldevs[lid], f"layers.{lid}."
        am = _grp(buf, pre, ATTN_MXFP8_LINEAR_SUFFIXES, dv, 1)
        ab = {s.split(".")[1]: sbind.bf16_u16_to_jax(buf.pop(pre + s), dv) for s in ATTN_BF16_SUFFIXES}
        attn = Dsv41AttnWeights(
            wq_a=am["wq_a"], q_norm=ab["q_norm"], wq_b=am["wq_b"], wkv=am["wkv"], kv_norm=ab["kv_norm"],
            wo_a=am["wo_a"], wo_b=am["wo_b"],
            wq_a_scale=_mval(am, "wq_a_scale"), wq_b_scale=_mval(am, "wq_b_scale"), wkv_scale=_mval(am, "wkv_scale"),
            wo_a_scale=_mval(am, "wo_a_scale"), wo_b_scale=_mval(am, "wo_b_scale"),
            sink=put_f32(buf.pop(pre + "attn.attn_sink"), dv),
        )
        nm = {s.split(".")[0]: sbind.bf16_u16_to_jax(buf.pop(pre + s), dv) for s in NORM_BF16_SUFFIXES}
        norms = Dsv41NormsWeights(attn_norm=nm["attn_norm"], ffn_norm=nm["ffn_norm"])
        hm = {s.replace("hc_", "").replace(".", "_"): put_f32(buf.pop(pre + s), dv) for s in HC_F32_SUFFIXES}
        hc = Dsv41HcWeights(
            attn_fn=hm["attn_fn"], attn_scale=hm["attn_scale"], attn_base=hm["attn_base"],
            ffn_fn=hm["ffn_fn"], ffn_scale=hm["ffn_scale"], ffn_base=hm["ffn_base"],
        )
        if roles.is_kv_source:
            cm = {s.split("compressor.")[1].split(".")[0]: sbind.bf16_u16_to_jax(buf.pop(pre + s), dv) for s in (COMPRESSOR_RATIO2_SUFFIXES if roles.ratio == 2 else COMPRESSOR_RATIO1_SUFFIXES)}
            comp: Optional[Dsv41CompressorWeights] = Dsv41CompressorWeights(wkv=cm["wkv"], norm=cm["norm"], wgate=_mval(cm, "wgate"))
        else:
            comp = None
        isuf = (list(INDEXER_Q_SUFFIXES) if roles.is_index_source else []) + (list(INDEXER_K_SUFFIXES) if roles.is_kv_source else [])
        if isuf:
            im = _grp(buf, pre, isuf, dv, 2)
            idx_w: Optional[Dsv41IndexerWeights] = Dsv41IndexerWeights(
                wq_b=_mval(im, "wq_b"), wq_b_scale=_mval(im, "wq_b_scale"), weights_proj=_mval(im, "weights_proj"),
                wk=_mval(im, "wk"), k_norm=_mval(im, "k_norm"),
            )
        else:
            idx_w = None
        engram: Optional[Dsv41EngramWeights] = None
        bound = q_mxfp.bind_expert_layer({k: np.stack([q_mxfp.as_raw_u8_host(buf.pop(f"{pre}ffn.experts.{e}.{w}.{suf}"), w) for e in range(n_exp)]) for w in ("w1", "w2", "w3") for k, suf in ((w, "weight"), (f"{w}_scale", "scale"))}, inter=p.moe_intermediate_size, hidden=p.hidden_size)
        tuned_v7.validate_expert_weights(bound.w13_packed, bound.w13_scale_f32, bound.w2_packed, bound.w2_scale_f32, n_experts=n_exp, inter=p.moe_intermediate_size, hidden=p.hidden_size, fuse_act=act)
        runner._moe_gmm_bind[lid] = qbind.MoeGmmBind(
            w13=jax.device_put(bound.w13_packed, dv),
            w13_scale=jax.device_put(bound.w13_scale_f32, dv),
            w2=jax.device_put(bound.w2_packed, dv),
            w2_scale=jax.device_put(bound.w2_scale_f32, dv),
            topk=p.num_experts_per_tok,
            activation=act,
        )
        sm = _grp(buf, pre, FFN_SHARED_EXPERT_SUFFIXES, dv, 2)
        shared = Dsv41SharedExpertsWeights(
            w1=sm["w1"], w3=sm["w3"], w2=sm["w2"],
            w1_scale=_mval(sm, "w1_scale"), w3_scale=_mval(sm, "w3_scale"), w2_scale=_mval(sm, "w2_scale"),
        )
        ffn = Dsv41FfnWeights(
            gate=sbind.bf16_u16_to_jax(buf.pop(pre + FFN_GATE_WEIGHT_SUFFIX), dv),
            gate_bias=put_f32(buf.pop(pre + "ffn.gate.bias"), dv),
            gate_bias_vl=put_f32(buf.pop(pre + "ffn.gate.bias_vl"), dv) if (pre + "ffn.gate.bias_vl") in buf else None,
            shared_experts=shared,
        )
        jax_layers.append(Dsv41HostLayer(
            layer_id=lid, ratio=roles.ratio, roles=roles.describe(), attn=attn, norms=norms,
            hc=hc, ffn=ffn, compressor=comp, indexer=idx_w, engram=engram,
        ))
    runner._slice_weights = Slice4Weights(
        Dsv41StageWeights(embed=emb_j, final_norm=fn_j, head=hd_j, layers=tuple(jax_layers)),
        runner.layers, str(_mval(cfg_map, "expert_mode", "raw")), lin_dt,
        {"elapsed_s": round(time.perf_counter() - t0, 3)}, {"ok": True}, engram_mmaps,
    )
    runner._weights_ready = True


def _moe_ffn_step(h_in: Any, ffn: Dsv41FfnWeights, *, params: Dsv41ModelParams, mc: sp.ParallelModeConfig, phase: str, ep_ax: Any, tp_ax: Optional[str], router_topk: str, image_mask: Optional[Any]) -> Any:
    jax, _, jnp = sbind.require_worker_jax()
    ids, wts = router.route_noaux_bias_topk(h_in, ffn.gate, ffn.gate_bias, topk=int(params.num_experts_per_tok), route_scale=float(params.routed_scaling_factor), score_func=str(params.score_func), norm_topk_prob=bool(params.norm_topk_prob), topk_impl=router_topk, gate_bias_vl=ffn.gate_bias_vl, image_mask=image_mask, return_ids_first=True)
    ep_on = bool(mc.uses_ep_prefill if phase == "prefill" else mc.uses_ep_decode)
    ep_sz = int(mc.prefill_ep_size if phase == "prefill" else mc.decode_ep_size) if ep_on else 1
    tp_sz = int(mc.prefill_tp_size if phase == "prefill" else mc.decode_tp_size)
    w13, w2, s13, s2, act = ffn.w13, ffn.w2, ffn.w13_scale, ffn.w2_scale, q_mxfp.fuse_act_for_swiglu_limit(float(params.swiglu_limit))
    if w13 is not None and s13 is not None and str(jax.default_backend()) == "tpu" and ep_on and ep_sz > 1:
        from rtp_llm.tpu.worker.kernels.mxfp_moe import ep_moe_w4a8_decode, ep_moe_w4a8_prefill

        routed = (ep_moe_w4a8_prefill if phase == "prefill" else ep_moe_w4a8_decode)(h_in, wts, ids, w13, s13, w2, s2, ep_axis=ep_ax, ep_size=ep_sz, activation=act)
    else:
        routed = ep_moe.ep_moe_allgather_gmm(h_in, wts, ids, w13, w2, s13, s2, ep_axis=(ep_ax if ep_on else None), ep_size=ep_sz, tp_axis=tp_ax, tp_size=tp_sz, n_routed=int(params.num_routed_experts), activation=act, clamp_limit=float(params.swiglu_limit), w1=ffn.w1, w3=ffn.w3)
    if (sh := ffn.shared_experts) is None:
        return routed
    gs, us = linear.fast_linear_pair_tpu(h_in, sh.w1, sh.w1_scale, sh.w3, sh.w3_scale, out_dtype=jnp.float32)
    shared = linear.fast_linear_tpu(base_norms.silu_mul(gs, us, clamp_limit=float(params.swiglu_limit), jnp=jnp).astype(h_in.dtype), sh.w2, sh.w2_scale, out_dtype=h_in.dtype)
    return (routed.astype(jnp.float32) + shared.astype(jnp.float32)).astype(h_in.dtype)


def _spmd_layer_step(
    res: Any, prev_m: Any, lw: Dsv41LayerWeights, kp: Any, vp: Any, pos_l: Any, val_l: Any, bt: Any,
    *, cos_sin: Tuple[Any, Any], params: Dsv41ModelParams, mc: sp.ParallelModeConfig, phase: str,
    cp_ax: Optional[str], tp_ax: Optional[str], ep_ax: Any, comb_gated: bool, router_topk: str,
    image_mask: Optional[Any], seq_id_l: Any = None, kv_lens: Any = None,
    pool_ax: Optional[str] = None, ring_size: int = 1, g_pool: Any = None,
    g_ctx: Any = None, topk_idx: Any = None, topk_val: Any = None, ratio: int = 0,
) -> Tuple[Any, Any, Any, Any]:
    eps, rd, hd = float(params.rms_norm_eps), int(params.qk_rope_head_dim), int(params.head_dim)
    tp_sz = int(mc.prefill_tp_size if phase == "prefill" else mc.decode_tp_size)
    loc_qh, (cos0, sin0) = int(params.num_q_heads) // (tp_sz if tp_ax else 1), cos_sin
    y, post, comb, prev_m = mhc_pre(res, lw.hc.attn_fn, lw.hc.attn_scale, lw.hc.attn_base, prev_m, hc_mult=int(params.hc_mult), hc_sinkhorn_iters=int(params.hc_sinkhorn_iters), hc_eps=float(params.hc_eps), rms_eps=eps, comb_gated=comb_gated)
    h_in, attn = base_norms.rms_norm(y, lw.norms.attn_norm, eps=eps, cast_before_scale=True), lw.attn
    qa_r, k_r = linear.fast_linear_pair_tpu(h_in, attn.wq_a, attn.wq_a_scale, attn.wkv, attn.wkv_scale)
    q = linear.fast_linear_tpu(base_norms.rms_norm(qa_r, attn.q_norm, eps=eps, cast_before_scale=True), attn.wq_b, attn.wq_b_scale).reshape(int(h_in.shape[0]), loc_qh, hd)
    q_rot = rope.apply_tail_rope(q, cos0, sin0, rd)
    k_rot = rope.apply_tail_rope(base_norms.rms_norm(k_r, attn.kv_norm, eps=eps, cast_before_scale=True), cos0, sin0, rd)
    if phase == "prefill":
        kp, vp = write_swa_kv_first(kp, vp, k_rot, pos_l, val_l, seq_id_l, bt, cp_ax=cp_ax, cp_sz=int(mc.prefill_cp_size), pool_ax=pool_ax, ring_size=ring_size)
        ao = ring_q_swa_and_sparse_attn(q_rot, kp, vp, pos_l, val_l, seq_id_l, bt, kv_lens, g_pool=g_pool, topk_idx=topk_idx, ratio=ratio, hd=hd, swa_win=int(params.sliding_window), sink=attn.sink, pool_ax=pool_ax, ring_size=ring_size)
    else:
        ao, kp, vp = decode_swa_and_dual_attn(q_rot, k_rot, kp, vp, pos_l, val_l, bt, g_ctx=g_ctx, topk_idx=topk_idx, topk_val=topk_val, ratio=ratio, hd=hd, swa_win=int(params.sliding_window), sink=attn.sink)
    res = mhc_post(mla_dsa.grouped_o_proj(ao, attn, cos0, sin0, rope_dim=rd, o_groups=int(params.o_groups), o_lora_rank=int(params.o_lora_rank), tp_axis=tp_ax, tp_size=tp_sz), res, post, comb)
    y2, post2, comb2, prev_m = mhc_pre(res, lw.hc.ffn_fn, lw.hc.ffn_scale, lw.hc.ffn_base, prev_m, hc_mult=int(params.hc_mult), hc_sinkhorn_iters=int(params.hc_sinkhorn_iters), hc_eps=float(params.hc_eps), rms_eps=eps, comb_gated=comb_gated)
    return mhc_post(_moe_ffn_step(base_norms.rms_norm(y2, lw.norms.ffn_norm, eps=eps, cast_before_scale=True), lw.ffn, params=params, mc=mc, phase=phase, ep_ax=ep_ax, tp_ax=tp_ax, router_topk=router_topk, image_mask=image_mask), res, post2, comb2), prev_m, kp, vp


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
    pool_ax = (("cp" if cp_sz > 1 else ("tp" if tp_sz > 1 else None)) if is_pre else ("dp" if dp_sz > 1 else None)) if mc.kv_layout == "page_sharded" else None
    pool_sp = P(pool_ax, None, None, None) if pool_ax else P()
    return mesh, is_pre, cp_sz, dp_sz, tp_sz, cp_ax, tp_ax, ep_on, ep_ax, row_ax, pool_ax, pool_sp


