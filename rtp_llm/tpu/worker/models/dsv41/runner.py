# -*- coding: utf-8 -*-
"""DeepSeek V4.1 TPU worker runner and 5-tag PD KV wire helpers."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES,
    INPUT_CU_SEQLENS,
    INPUT_MODE,
    INPUT_POSITIONS,
    INPUT_Q_LENS,
    INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS,
    TensorPayload,
    attach_aux_hidden_states,
)
from rtp_llm.tpu.worker.modules.base import multimodal as mm
from rtp_llm.tpu.worker.modules.moe import ep_moe
from rtp_llm.tpu.worker.modules.speculative.dspark import (
    DSPARK_PHASE_COMMIT,
    DSPARK_PHASE_PROPOSE,
    forward_dspark_payload,
    validate_dspark_phase,
)
from rtp_llm.tpu.worker.runtime import (
    aot_compile as aot,
    async_chain as achain,
    batch_meta as bm,
    bf16_wire as bfw,
    kv_pools as kvp,
    pd_wire as pdw,
    spmd_mesh as sp,
)
from rtp_llm.tpu.worker.runtime.spmd_runner import TpuSpmdRunner
from rtp_llm.tpu.worker.weights import pp_stage_slice as pps, spec_bind as sbind

from .config import (
    ALL_TAGS,
    ArraySpec,
    DsaCacheSet,
    DsaForwardMeta,
    Dsv41LayerPlan,
    Dsv41ModelParams,
    Dsv41SliceConfig,
    SLICE4_BASE_LAYERS,
    TAG_CSA_STATE,
    TAG_GLOBAL_KV1,
    TAG_GLOBAL_KV2,
    TAG_SWA,
    _SPMD_COMP_TAGS,
    _SPMD_SWA_TAGS,
    build_dsv41_dspark_config,
    build_dsv41_dspark_pool_spec,
    build_layer_plans,
    is_spmd_active,
    mhc_comb_gated_enabled,
    resolve_aux_capture_layer_ids,
    resolve_dsv41_pp_stage,
)
from .dspark import build_spmd_dspark_runtime
from .spmd_plan import (
    Dsv41SpmdPlan,
    build_dsv41_spmd_plan,
    init_spmd_pools,
    load_and_bind_stage_weights,
    shard_stage_weights,
)
from .trunk import (
    Dsv41Tp20JitRuntime,
    _record_block_owner,
    _reorder_rows,
    ensure_stage_plan_for_tp20,
    release_spmd_blocks,
    resolve_tp20_jit_config,
    run_multibatch_prefill,
    run_spmd_stage_step,
)


class Dsv41SkeletonPending(RuntimeError):
    pass


def _spec_bb(spec: ArraySpec) -> int:
    return (1 if spec.dtype == "uint8" else 4) * math.prod(spec.shape[1:])


def _norm_tag(pools: DsaCacheSet, tag: Optional[str]) -> str:
    if tag is None:
        raise NotImplementedError("dsv41 multi-tag DsaCacheSet requires an explicit cache-group 'tag'")
    if type(tag) is not str or not tag.strip():
        raise TypeError(f"kv 'tag' must be a non-empty str, got {tag!r}")
    if (base := tag.strip().split("@", 1)[0].strip()) not in pools.tag_specs:
        raise KeyError(f"unknown dsv41 kv tag {base!r} (available: {pools.tags})")
    return base


def layer_block_nbytes(pools: DsaCacheSet, tag: str, layer: int) -> int:
    return sum(_spec_bb(s) for s in pools.arrays_of(_norm_tag(pools, tag), layer))


def _tag_blks_lyrs(pools: DsaCacheSet, blocks: List[int], layers: Optional[List[int]], tag: Optional[str]) -> Tuple[str, List[int], List[int]]:
    nt = _norm_tag(pools, tag)
    nb = pdw.validate_block_ids(blocks, pools.num_blocks(nt), "block")
    nl = list(pools.tag_spec(nt).layers) if layers is None else pdw.validate_layer_indices(layers, pools.tag_spec(nt).layers, nt)
    return nt, nb, nl


def read_blocks(pools: DsaCacheSet, blocks: List[int], layers: Optional[List[int]] = None, tag: Optional[str] = None) -> bytes:
    import numpy as np

    nt, nb, nl = _tag_blks_lyrs(pools, blocks, layers, tag)
    idx = np.asarray(nb, dtype=np.int32)
    return b"".join(pdw.read_device_blocks(pools.array(nt, l, s.sub), idx) for l in nl for s in pools.arrays_of(nt, l))


def write_blocks(pools: DsaCacheSet, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str] = None) -> int:
    import numpy as np

    if type(payload) not in (bytes, bytearray, memoryview):
        raise TypeError(f"payload must be bytes, got {type(payload).__name__}")
    raw, (nt, nb, nl) = bytes(payload), _tag_blks_lyrs(pools, blocks, layers, tag)
    exp = len(nb) * sum(layer_block_nbytes(pools, nt, l) for l in nl)
    if len(raw) != exp:
        raise ValueError(f"payload size mismatch (tag {nt!r}): got {len(raw)}, expected {exp}")
    idx, off = np.asarray(nb, dtype=np.int32), 0
    for l in nl:
        for s in pools.arrays_of(nt, l):
            seg = len(nb) * _spec_bb(s)
            pools.replace_array(nt, l, s.sub, pdw.write_device_blocks(pools.array(nt, l, s.sub), idx, raw[off : off + seg], s.shape[1:]))
            off += seg
    return exp


def kv_layers(pools: DsaCacheSet, tag: Optional[str] = None) -> Dict[Any, pdw.LayerReadyGroup]:
    if tag is None:
        return {t: pdw.LayerReadyGroup([pools._arrays[s.key] for s in pools.tag_spec(t).arrays if s.key in pools._arrays]) for t in pools.tags}
    nt = _norm_tag(pools, tag)
    return pdw.layer_ready_groups({int(l): [pools.array(nt, int(l), s.sub) for s in pools.arrays_of(nt, int(l))] for l in pools.tag_spec(nt).layers})


def _active_spmd(runner: Any, tag: Optional[str]) -> Optional[Tuple[Dsv41SpmdPlan, str]]:
    plan = runner._spmd_plan
    if plan is None or plan.spmd_pools is None:
        return None
    if tag is None:
        return plan, TAG_SWA
    if type(tag) is not str or not tag.strip():
        raise TypeError(f"kv 'tag' must be a non-empty str, got {tag!r}")
    base = tag.strip().split("@", 1)[0].strip().lower()
    if base in _SPMD_SWA_TAGS:
        return plan, TAG_SWA
    if base in _SPMD_COMP_TAGS:
        return plan, base
    raise KeyError(f"unknown dsv41 spmd kv tag {base!r}")


def _spmd_tag_entries(plan: Dsv41SpmdPlan, tag: str, layers: Optional[List[int]]) -> List[Tuple[int, str, int]]:
    if tag == TAG_SWA:
        known = list(plan.layer_ids)
        pos = {l: i for i, l in enumerate(known)}
        sel = known if layers is None else pdw.validate_layer_indices(layers, known, "spmd")
        return [(l, k, pos[l]) for l in sel for k in ("k", "v")]
    gm, gp = plan.global_meta, (plan.spmd_pools or {}).get("global_pools")
    if gm is None or gp is None:
        raise NotImplementedError(f"active dsv41 SPMD plan has no compressed pools for tag {tag!r}")
    r2, r1 = [int(l) for l in gm["r2_comp_lids"]], [int(l) for l in gm["r1_comp_lids"]]
    if tag == TAG_GLOBAL_KV2:
        raw = [(l, "g0", i) for i, l in enumerate(r2)]
    elif tag == TAG_GLOBAL_KV1:
        raw = [(l, "g1", i) for i, l in enumerate(r1)]
    elif tag == TAG_CSA_STATE:
        raw = [(l, "g4", i) for i, l in enumerate(r2)]
    else:
        raw = sorted([(l, "g2", i) for i, l in enumerate(r2)] + [(l, "g3", i) for i, l in enumerate(r1)])
    by_l = {l: (pk, li) for l, pk, li in raw}
    sel = [l for l, _, _ in raw] if layers is None else pdw.validate_layer_indices(layers, by_l.keys(), tag)
    return [(l, by_l[l][0], by_l[l][1]) for l in sel]


def _spmd_arr(pools: Dict[str, Any], pk: str, li: int, val: Any = None) -> Any:
    lst = pools[pk] if pk in ("k", "v") else pools["global_pools"][int(pk[1:])]
    if val is None:
        return lst[li]
    lst[li] = val


def _spmd_locs(pools: Mapping[str, Any], blocks: Sequence[int]) -> Tuple[List[int], List[int]]:
    ppr, kvr = int(pools["blocks_per_rank"]), int(pools.get("kv_ranks", 1))
    nb = pdw.validate_block_ids(blocks, ppr * kvr, "spmd block")
    return ([b // ppr if kvr > 1 else 0 for b in nb], [b % ppr for b in nb])


def _spmd_target(arr: Any) -> Tuple[Any, Any, Any]:
    sh = pdw.arr_sharding(arr)
    mesh = pdw.sharding_mesh(sh)
    return sh, mesh, (sp.make_sharding(mesh, ()) if mesh is not None else (sh or pdw.arr_device(arr)))


def _spmd_read(plan: Dsv41SpmdPlan, blocks: List[int], layers: Optional[List[int]], tag: str) -> bytes:
    import numpy as np

    jax, lax, jnp = sbind.require_worker_jax()
    pools, (ri, pi), parts = plan.spmd_pools, _spmd_locs(plan.spmd_pools, blocks), []
    r_np, p_np = np.asarray(ri, np.int32), np.asarray(pi, np.int32)
    for _, pk, li in _spmd_tag_entries(plan, tag, layers):
        arr = _spmd_arr(pools, pk, li)
        _, _, tgt = _spmd_target(arr)
        sub = arr[jax.device_put(r_np, tgt) if tgt is not None else r_np, jax.device_put(p_np, tgt) if tgt is not None else p_np]
        parts.append(np.ascontiguousarray(jax.device_get(lax.bitcast_convert_type(sub, jnp.uint16) if sub.dtype == jnp.bfloat16 else sub)).view(np.uint8).tobytes())
    return b"".join(parts)


def _spmd_write(plan: Dsv41SpmdPlan, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: str) -> int:
    import numpy as np

    if type(payload) not in (bytes, bytearray, memoryview):
        raise TypeError(f"payload must be bytes, got {type(payload).__name__}")
    jax, lax, jnp = sbind.require_worker_jax()
    pools, raw = plan.spmd_pools, bytes(payload)
    ri, pi = _spmd_locs(pools, blocks)
    r_np, p_np, ppr = np.asarray(ri, np.int32), np.asarray(pi, np.int32), int(pools["blocks_per_rank"])
    segs = []
    for _, pk, li in _spmd_tag_entries(plan, tag, layers):
        arr = _spmd_arr(pools, pk, li)
        bshp = tuple(map(int, arr.shape[2:]))
        segs.append((pk, li, (len(ri),) + bshp, len(ri) * math.prod(bshp) * kvp.dtype_itemsize(arr.dtype)))
    exp = sum(s[3] for s in segs)
    if len(raw) != exp:
        raise ValueError(f"spmd payload size (tag {tag!r}) {len(raw)} != expected {exp}")
    off = 0
    for pk, li, shp, sl in segs:
        arr, seg = _spmd_arr(pools, pk, li), raw[off : off + sl]
        off += sl
        sh, mesh, tgt = _spmd_target(arr)
        if arr.dtype == jnp.bfloat16:
            t = lax.bitcast_convert_type(jax.device_put(np.frombuffer(seg, np.uint16).reshape(shp), tgt), jnp.bfloat16)
        else:
            t = jax.device_put(np.frombuffer(seg, np.dtype(str(arr.dtype))).reshape(shp), tgt)
        rj, pj = jax.device_put(r_np, tgt), jax.device_put(p_np, tgt)
        updated = aot.step_jit(jax, donate_argnums=(0,), out_shardings=sh)(lambda a, r_i, p_i, v: a.at[r_i, p_i].set(v))(arr, rj, pj, t) if mesh is not None else arr.at[rj, pj].set(t)
        _spmd_arr(pools, pk, li, updated)
    for b, r, p in zip(blocks, ri, pi):
        _record_block_owner(plan, int(b), int(r), int(p), ppr)
    return exp


def runner_kv_read(runner: Any, blocks: List[int], layers: Optional[List[int]] = None, tag: Optional[str] = None) -> bytes:
    if (act := _active_spmd(runner, tag)) is not None:
        return _spmd_read(act[0], blocks, layers, act[1])
    return read_blocks(runner.pools, blocks, layers, tag)


def runner_kv_write(runner: Any, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str] = None) -> int:
    if (act := _active_spmd(runner, tag)) is not None:
        return _spmd_write(act[0], blocks, layers, payload, act[1])
    return write_blocks(runner.pools, blocks, layers, payload, tag)


def runner_kv_layers(runner: Any, tag: Optional[str] = None) -> Dict[Any, pdw.LayerReadyGroup]:
    if (act := _active_spmd(runner, tag)) is None:
        return kv_layers(runner.pools, tag)
    plan, nt = act
    if tag is None:
        out = {TAG_SWA: pdw.LayerReadyGroup(list(plan.spmd_pools["k"]) + list(plan.spmd_pools["v"]))}
        if plan.spmd_pools.get("global_pools") is not None:
            for t in _SPMD_COMP_TAGS:
                out[t] = pdw.LayerReadyGroup([_spmd_arr(plan.spmd_pools, pk, li) for _, pk, li in _spmd_tag_entries(plan, t, None)])
        return out
    by_l: Dict[int, List[Any]] = {}
    for l, pk, li in _spmd_tag_entries(plan, nt, None):
        by_l.setdefault(l, []).append(_spmd_arr(plan.spmd_pools, pk, li))
    return pdw.layer_ready_groups(by_l)


class Dsv41PdKvWireMixin(pdw.PdKvWireMixinBase):
    _spmd_plan: Any = None

    def _kv_wire_read(self, blocks: List[int], layers: Optional[List[int]], tag: Optional[str]) -> bytes:
        return runner_kv_read(self, blocks, layers, tag=tag)

    def _kv_wire_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str]) -> int:
        return runner_kv_write(self, blocks, layers, payload, tag=tag)

    def _kv_wire_layers(self, tag: Optional[str]) -> Dict[Any, pdw.LayerReadyGroup]:
        return runner_kv_layers(self, tag=tag)


def _wire_to_f32(val: Any) -> Optional[Any]:
    import numpy as np

    if val is None:
        return None
    val = val.to_wire() if type(val) is TensorPayload else val
    if type(val) in (tuple, list) and len(val) == 3 and type(val[0]) in (bytes, bytearray, memoryview):
        raw_b, dt, shp = bytes(val[0]), str(val[1]), tuple(int(d) for d in val[2])
        if dt == "bfloat16":
            return bfw.bf16_u16_to_f32(bfw.wire_to_bf16_u16(raw_b, shp))
        return np.frombuffer(raw_b, dtype=np.float32).reshape(shp).copy()
    return np.asarray(val, dtype=np.float32)


class _Dsv41StageFuture(achain.MultiTensorFuture):
    def __init__(self, hidden_dev: Any, aux_dev: Any, carry_dev: Any, prep: Mapping[str, Any], *, upstream_aux: Optional[Any] = None, is_last_stage: bool = True) -> None:
        super().__init__(hidden_dev, aux_dev)
        self._carry_fut = None if carry_dev is None else achain.MultiTensorFuture(carry_dev)
        self._prep, self._up_aux, self._is_last = prep, upstream_aux, bool(is_last_stage)

    def is_ready(self) -> bool:
        return super().is_ready() and (self._carry_fut is None or self._carry_fut.is_ready())

    def block_until_ready(self) -> None:
        super().block_until_ready()
        if self._carry_fut is not None:
            self._carry_fut.block_until_ready()

    def device_get(self) -> Any:
        import numpy as np

        return np.ascontiguousarray(_reorder_rows(super().device_get(), self._prep))

    def aux_wire(self, total_tokens: int) -> Optional[Tuple[bytes, str, List[int]]]:
        import numpy as np

        loc = self.get_aux_host()
        loc_r = None if loc is None else np.ascontiguousarray(_reorder_rows(loc, self._prep))
        if self._up_aux is not None and loc_r is not None:
            return bfw.hidden_to_wire(np.concatenate([bfw.f32_to_bf16_u16(self._up_aux), loc_r], axis=-1), int(total_tokens))
        if loc_r is not None:
            return bfw.hidden_to_wire(loc_r, int(total_tokens))
        return bfw.encode_bf16_wire(self._up_aux[: int(total_tokens)]) if self._up_aux is not None else None

    def extra_keys(self) -> Dict[str, Any]:
        import numpy as np

        if self._is_last or self._carry_fut is None:
            return {}
        return {"stage_carry": bfw.encode_bf16_wire(np.ascontiguousarray(_reorder_rows(self._carry_fut.device_get(), self._prep)))}


class Dsv41Runner(Dsv41PdKvWireMixin, TpuSpmdRunner):
    name, kv_copy_skip_reason = "dsv41_runner", "multi-tag DsaCacheSet page spaces are not addressable by tag-less kv_copy"

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.stage: Optional[pps.StageSelection] = None
        self.layer_plans: Tuple[Dsv41LayerPlan, ...] = ()
        self.block_size = self.pools = self.params = self.slice_cfg = self._slice_weights = self._spmd_plan = self._tp20_rt = self._aux_capture_layer_ids = self._dspark_cfg = self._dspark_pool_spec = self._dspark_draft = self._layer_exec = None
        self._moe_gmm_bind: Dict[int, Dict[str, Any]] = {}
        self._layer_device_map: Dict[int, Any] = {}
        self._async_dropped_handles: List[int] = []
        self._direct_jit_cache: Dict[Any, Any] = {}

    @property
    def layer_exec(self) -> Any:
        return self._layer_exec

    def _resolve_num_blocks_by_tag(self, cfg_map: Mapping[str, Any]) -> Dict[str, int]:
        if type(by_tag := cfg_map.get("num_blocks_by_tag")) is dict:
            return {t: int(by_tag[t]) for t in ALL_TAGS}
        nb = int(cfg_map.get("num_blocks") or cfg_map.get("kv_cache_num_blocks") or 16)
        return {t: nb for t in ALL_TAGS}

    def _resolve_spmd_blocks_per_rank(self, cfg_map: Mapping[str, Any], dp_size: int) -> int:
        if cfg_map.get("spmd_blocks_per_rank") is not None:
            return int(cfg_map["spmd_blocks_per_rank"])
        return max(4, -(-(self.pools.num_blocks(TAG_SWA) if self.pools is not None else 16) // max(1, int(dp_size))))

    def _extract_weights(self) -> Optional[Tuple[List[Dict[str, Any]], Any, Any, Any]]:
        if (syn := self.config.get("_synthetic_stage_weights")) is not None:
            lset = set(self.layers)
            return [lw for lw in syn["layers"] if int(lw["layer_id"]) in lset], syn.get("embed"), syn.get("final_norm"), syn.get("lm_head")
        if self._slice_weights is not None:
            j = self._slice_weights.jax
            return list(j["layers"]), j.get("embed"), j.get("final_norm"), j.get("head")
        return None

    def init(self) -> None:
        model_dir = str(self.config["model_path"])
        self.slice_cfg, self.params = Dsv41SliceConfig.from_model_dir(model_dir), Dsv41ModelParams.from_model_dir(model_dir)
        cfg_map = resolve_dsv41_pp_stage(self.config, self.slice_cfg.num_main_layers)
        hack_n = int(cfg_map.get("hack_layer_num") or 0)
        eff_n = min(self.slice_cfg.num_main_layers, hack_n) if (hack_n > 0 and cfg_map.get("layer_range") is None) else self.slice_cfg.num_main_layers
        self.stage, explicit = pps.resolve_stage_config(cfg_map, eff_n), cfg_map.get("layers")
        self.layers = tuple(int(i) for i in explicit) if explicit is not None else (tuple(self.stage.loaded_layers()) if (bool(cfg_map.get("full_model")) or pps.has_pp_or_stream(cfg_map) or is_spmd_active(cfg_map)) else SLICE4_BASE_LAYERS)
        if len(set(self.layers)) != len(self.layers):
            raise ValueError(f"duplicate slice layer IDs: {self.layers}")
        self.is_first_stage, self.is_last_stage = bool(self.stage.is_first_stage), bool(self.stage.is_last_stage)
        self.layer_plans, self.block_size = build_layer_plans(self.slice_cfg, self.layers), int(cfg_map.get("block_size", 128))
        self.page_size = self.block_size
        self.pools = DsaCacheSet(self.slice_cfg, self._resolve_num_blocks_by_tag(cfg_map), block_size=self.block_size, swa_phys_pad_tokens=int(cfg_map.get("swa_phys_pad_tokens", 4)))
        self._aux_capture_layer_ids = resolve_aux_capture_layer_ids(cfg_map, self.slice_cfg.num_main_layers, model_dir)
        self._init_async_runner(cfg_map, chain_name="dsv41_async_chain", capacity=max(64, int(cfg_map.get("max_batch_size") or 64)))
        if cfg_map.get("dry_run", False):
            self._weights_ready = False
            self._init_dspark(cfg_map, dry_run=True)
            return
        if cfg_map.get("_synthetic_stage_weights") is None:
            load_and_bind_stage_weights(self, cfg_map)
        if (ext := self._extract_weights()) is not None and (is_spmd_active(cfg_map) or resolve_tp20_jit_config(cfg_map).enabled):
            plan = build_dsv41_spmd_plan(cfg_map)
            self.spmd_exec = plan.spmd_exec
            shard_stage_weights(plan, ext[0], embed=ext[1], final_norm=ext[2], lm_head=ext[3], params=self.params, slice_cfg=self.slice_cfg, moe_bind=self._moe_gmm_bind)
            init_spmd_pools(plan, self.params, blocks_per_rank=self._resolve_spmd_blocks_per_rank(cfg_map, plan.mode_cfg.decode_dp_size), block_size=self.block_size, slice_cfg=self.slice_cfg)
            self._spmd_plan, self._layer_exec, self._weights_ready = plan, plan.layer_exec, True
            if (tp20 := resolve_tp20_jit_config(cfg_map)).enabled:
                use_fm = bool(self.token_substitutor is not None and self.token_substitutor.enabled and self.stage.is_first_stage)
                self._tp20_rt = Dsv41Tp20JitRuntime(plan, self.params, tp20, cfg_map=cfg_map, is_first_stage=bool(self.stage.is_first_stage), is_last_stage=bool(self.stage.is_last_stage), capture_layer_ids=self._aux_capture_layer_ids or (), has_future_map=use_fm)
                self._layer_exec = self._tp20_rt._layer_exec
                if tp20.warmup_matrix:
                    self._tp20_rt.warmup(future_map=self.ensure_stage_future_map() if use_fm else None)
        self._init_dspark(cfg_map, dry_run=False)

    def _init_dspark(self, cfg_map: Mapping[str, Any], *, dry_run: bool) -> None:
        if (self.stage is not None and not self.stage.is_last_stage) or (spec := build_dsv41_dspark_pool_spec(cfg_map, int(self.block_size or 128), head_dim=int(self.params.head_dim))) is None:
            self._dspark_draft = None
            return
        self._dspark_pool_spec, self._dspark_cfg = spec, build_dsv41_dspark_config(str(cfg_map["model_path"]), spec.num_layers, self._aux_capture_layer_ids)
        if not dry_run:
            ext = self._extract_weights()
            self._dspark_draft = build_spmd_dspark_runtime(self._dspark_cfg, spec, spmd_plan=self._spmd_plan, cfg_map=cfg_map, embed_weight=None if ext is None else ext[1], final_norm_weight=None if ext is None else ext[2], comb_gated=mhc_comb_gated_enabled(cfg_map))

    def state(self) -> Dict[str, Any]:
        extra: Dict[str, Any] = {
            "plan_ready": bool(self.layer_plans),
            "block_size": self.block_size,
            "dry_run": bool(self.config.get("dry_run", False)),
            "moe_gmm_bound": bool(self._moe_gmm_bind),
            "moe_gmm_layers": sorted(self._moe_gmm_bind),
            "prefill_chunk": ep_moe.resolve_chunk_gate(self.config.get("prefill_chunk"), None, what="prefill_chunk"),
            "tp_size": int(self.config.get("tp_size") or 1),
            "spmd_parallel": bool(self._spmd_plan is not None),
            "async_enabled": bool(self.async_enabled),
            **({"loaded_layers": list(self.layers)} if self.stage is not None else {}),
            **({"layer_devices": {int(k): str(v) for k, v in self._layer_device_map.items()}} if self._layer_device_map else {}),
            **({"parallel_summary": self._spmd_plan.parallel_summary(), "stage_devices": [sp.device_id(d) for d in self._spmd_plan.stage_devices]} if self._spmd_plan is not None else {}),
            **({"tp20_jit_buckets": self._tp20_rt.state()} if self._tp20_rt is not None else {}),
            **({"aux_capture_layer_ids": list(self._aux_capture_layer_ids), "aux_hidden_width": len(self._aux_capture_layer_ids) * int(self.params.hidden_size)} if self._aux_capture_layer_ids else {}),
            **({**self._dspark_pool_spec.state(), "dspark_target_layer_ids": (list(self._dspark_cfg.target_layer_ids) if self._dspark_cfg is not None else []), "dspark_draft_weights": bool(self._dspark_draft is not None)} if self._dspark_pool_spec is not None else {}),
            **({"async_dropped_handles": list(self._async_dropped_handles)} if self._async_dropped_handles else {}),
            **({"tags": list(self.pools.tags), "pools_summary": self.pools.summary()} if self.pools is not None else {}),
        }
        return self.base_state_panel(extra)

    def prepare_forward_meta(self, inputs: Dict[str, Any]) -> DsaForwardMeta:
        return DsaForwardMeta.from_protocol_inputs(inputs, {t: s.geometry for t, s in self.pools.tag_specs.items()}, self.pools.num_blocks_by_tag)

    def zero_blocks(self, updates: Sequence[Tuple[str, int]]) -> Dict[str, List[int]]:
        res = self.pools.zero_blocks(updates)
        if self._spmd_plan is not None and TAG_SWA in res:
            release_spmd_blocks(self._spmd_plan, res[TAG_SWA])
        return res

    def on_async_reset(self, dropped_handles: List[int]) -> None:
        super().on_async_reset(dropped_handles)
        self._async_dropped_handles, self._future_token_ids_map = [int(h) for h in dropped_handles], None

    def dspark_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return forward_dspark_payload(self._dspark_draft, inputs, phase=DSPARK_PHASE_PROPOSE)

    def dspark_commit(self, inputs: Dict[str, Any], hiddens: Any = None) -> Dict[str, Any]:
        return forward_dspark_payload(self._dspark_draft, ({**inputs, "seed_hiddens": hiddens} if hiddens is not None else inputs), phase=DSPARK_PHASE_COMMIT)

    def _ensure_ready(self) -> None:
        if self._spmd_plan is not None:
            return
        ext = self._extract_weights()
        if self.config.get("dry_run", False) or ext is None:
            raise Dsv41SkeletonPending("weights not loaded (dry_run=True)")
        self._spmd_plan = ensure_stage_plan_for_tp20(self.config, layer_weights=ext[0], embed=ext[1], final_norm=ext[2], lm_head=ext[3], params=self.params, num_blocks=self._resolve_spmd_blocks_per_rank(self.config, 1), block_size=int(self.block_size or 16), slice_cfg=self.slice_cfg, moe_bind=self._moe_gmm_bind)
        self.spmd_exec, self._layer_exec, self._weights_ready = self._spmd_plan.spmd_exec, self._spmd_plan.layer_exec, True

    def _parse_step(self, inputs: Mapping[str, Any], hidden_in: Any = None) -> Dict[str, Any]:
        import numpy as np

        phase = "prefill" if str(inputs.get("phase") or inputs.get(INPUT_MODE) or "decode") == "prefill" else "decode"
        tok_np = None if inputs.get(INPUT_TOKEN_IDS) is None else np.asarray(inputs[INPUT_TOKEN_IDS], dtype=np.int32).reshape(-1)
        pos_np = np.asarray(inputs[INPUT_POSITIONS], dtype=np.int32).reshape(-1) if inputs.get(INPUT_POSITIONS) is not None else np.arange(len(tok_np), dtype=np.int32)
        h_in, has_mm, tm = _wire_to_f32(hidden_in if hidden_in is not None else inputs.get("hidden_states")), False, inputs.get("text_tokens_mask")
        if (bool(self.stage.is_first_stage) if self.stage is not None else True) and inputs.get("mm_features") is not None and tok_np is not None:
            mm_f, mm_l = mm.decode_mm_features(inputs)
            if mm_f is not None and mm_l is not None and self._spmd_plan is not None and self._spmd_plan.embed is not None:
                h_in, has_mm = mm.compute_spmd_mm_embeds(self._spmd_plan, tok_np, mm_f, mm_l, tm), True
        return {
            "phase": phase,
            "toks": tok_np,
            "pos": pos_np,
            "h_in": h_in,
            "c_in": _wire_to_f32(inputs.get("stage_carry")),
            "up_aux": _wire_to_f32(inputs.get("aux_hidden_states")),
            "bt": None if inputs.get(INPUT_BLOCK_TABLES) is None else np.asarray(inputs[INPUT_BLOCK_TABLES], dtype=np.int32),
            "slots": None if inputs.get("slot_indices") is None else np.asarray(inputs["slot_indices"], dtype=np.int32).reshape(-1),
            "cu_q": inputs.get(INPUT_CU_SEQLENS),
            "has_mm": has_mm,
            "img_mask": None if tm is None else (np.asarray(tm, dtype=np.int32).reshape(-1) == 0),
            "cap_aux": bool(inputs.get("capture_aux_hidden") or self._aux_capture_layer_ids),
        }

    def _pack_wire(self, res: Mapping[str, Any], up_aux: Optional[Any], inputs: Mapping[str, Any]) -> Dict[str, Any]:
        import numpy as np

        h_np = np.asarray(res["hidden"], dtype=np.float32)
        if (self.stage is None or self.stage.is_last_stage) and res.get("aux_hidden") is None and up_aux is None and (li := bm.last_token_indices(inputs, int(h_np.shape[0]))):
            h_np = h_np[li]
        out: Dict[str, Any] = {"hidden_states": bfw.encode_bf16_wire(h_np)}
        if "stage_carry" in res:
            out["stage_carry"] = bfw.encode_bf16_wire(res["stage_carry"])
        loc_aux = res.get("aux_hidden")
        aux = np.concatenate([up_aux, loc_aux], axis=-1) if (up_aux is not None and loc_aux is not None) else (loc_aux if loc_aux is not None else up_aux)
        return attach_aux_hidden_states(out, bfw.encode_bf16_wire(aux)) if aux is not None else out

    def _update_future_tokens(self, inputs: Mapping[str, Any], slots: Optional[Any], n_tok: int, hidden_dev: Any = None) -> None:
        if self.token_substitutor is None or not self.token_substitutor.enabled:
            return
        sh = sp.make_sharding(self._spmd_plan.decode_mesh, ())
        lm_head = self._spmd_plan.lm_head if (hidden_dev is not None and self.stage.is_last_stage) else None
        inp = inputs if slots is None else {**inputs, "slot_indices": slots}
        self.update_future_map_greedy(hidden_dev, lm_head, inp, n_tok, sharding_or_device=sh, align_hidden=False)

    def _run_backend(self, inputs: Mapping[str, Any], *, hidden_in: Any = None, return_device: bool = False) -> Dict[str, Any]:
        self._ensure_ready()
        p = self._parse_step(inputs, hidden_in=hidden_in)
        is_f, is_l = (bool(self.stage.is_first_stage), bool(self.stage.is_last_stage)) if self.stage is not None else (True, True)
        fmap = self.ensure_stage_future_map() if (self.token_substitutor is not None and self.token_substitutor.enabled and is_f and p["phase"] == "decode" and not p["has_mm"]) else None
        caps = (self._aux_capture_layer_ids or ()) if p["cap_aux"] else ()
        _exec = lambda **kw: self._tp20_rt.run(capture_aux=p["cap_aux"], **kw) if self._tp20_rt is not None else run_spmd_stage_step(self._spmd_plan, params=self.params, is_first_stage=is_f, is_last_stage=is_l, capture_layer_ids=caps, jit_cache=self._direct_jit_cache, **kw)
        if not return_device and p["phase"] == "prefill" and p["cu_q"] is not None and len(p["cu_q"]) > 2:
            return self._pack_wire(run_multibatch_prefill(lambda **kw: _exec(phase="prefill", has_mm_embeds=p["has_mm"], **kw), cu_q=p["cu_q"], token_ids=p["toks"], hidden_in=p["h_in"], stage_carry=p["c_in"], positions=p["pos"], block_tables=p["bt"], slot_indices=p["slots"], image_mask=p["img_mask"]), p["up_aux"], inputs)
        res = _exec(phase=p["phase"], token_ids=p["toks"], hidden_in=p["h_in"], stage_carry=p["c_in"], positions=p["pos"], block_tables=p["bt"], slot_indices=p["slots"], has_mm_embeds=p["has_mm"], future_map=fmap, image_mask=p["img_mask"], return_device=return_device)
        if p["phase"] == "decode":
            self._update_future_tokens(inputs, p["slots"], int(p["pos"].size), res.get("hidden_dev"))
        return {**res, "up_aux": p["up_aux"]} if return_device else self._pack_wire(res, p["up_aux"], inputs)

    def _dispatch_step(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, Dict[str, Any]]:
        if (phase := validate_dspark_phase(inputs)) is not None:
            if self._dspark_draft is None:
                raise achain.PreEnqueueError(f"dspark {phase} requires DSpARK draft pool")
            if phase == DSPARK_PHASE_COMMIT:
                raw_h = inputs.get("seed_hiddens")
                if raw_h is None:
                    raise achain.PreEnqueueError("dspark commit requires seed_hiddens or seed_hiddens_handle")
                h_in = raw_h if type(raw_h).__module__.startswith(("jax", "jaxlib")) else _wire_to_f32(raw_h)
                out_dev = self._dspark_draft.commit_forward(inputs, h_in, return_device=True)
            else:
                out_dev = self._dspark_draft.propose_forward(inputs, return_device=True)
            rows, hid = int(out_dev.shape[0]), int(out_dev.shape[-1])
            return achain.JaxArrayFuture(out_dev), None, achain.make_forward_meta(rows, rows, hid, mode=str(inputs.get(INPUT_MODE) or "decode"))
        res = self._run_backend(inputs, return_device=True)
        prep = res["prep"]
        is_l = bool(self.stage.is_last_stage) if self.stage is not None else True
        hid_dim = int(self.params.hidden_size) if is_l else int(self.params.hc_mult) * int(self.params.hidden_size)
        return _Dsv41StageFuture(res["hidden_dev"], res.get("aux_dev"), res.get("carry_dev"), prep, upstream_aux=res.get("up_aux"), is_last_stage=is_l), None, achain.make_forward_meta(int(prep["n_tok"]), int(prep["t_pad"]), hid_dim, mode=str(inputs.get("phase") or inputs.get(INPUT_MODE) or "decode"))

    def _forward_chunked(self, inputs: Dict[str, Any], chunk: int) -> Dict[str, Any]:
        import numpy as np

        if str(inputs.get(INPUT_MODE) or inputs.get("phase") or "decode") != "prefill" or INPUT_CU_SEQLENS not in inputs or INPUT_SEQ_LENS not in inputs:
            return self._run_backend(inputs)
        cu_in, sl_in = [int(x) for x in inputs[INPUT_CU_SEQLENS]], [int(x) for x in inputs[INPUT_SEQ_LENS]]
        n_seq, rounds = len(sl_in), bm.prefill_chunk_rounds(cu_in, sl_in, chunk)
        if len(rounds) <= 1:
            return self._run_backend(inputs)
        toks_a = list(inputs[INPUT_TOKEN_IDS])
        pos_a = list(inputs[INPUT_POSITIONS]) if inputs.get(INPUT_POSITIONS) is not None else bm.infer_positions(cu_in, sl_in)
        tmask_a = list(inputs["text_tokens_mask"]) if inputs.get("text_tokens_mask") is not None else None
        base = {k: v for k, v in inputs.items() if k not in ("return_last_token_only", "last_token_only", "mm_features", "mm_feature_locs", "text_tokens_mask")}
        hs, auxs, rw = [], [], []
        for sl_r, st_r, w_r in rounds:
            rw.append(int(w_r[0]))
            cu_r = [0]
            for w in w_r:
                cu_r.append(cu_r[-1] + w)
            sub: Dict[str, Any] = {
                **base,
                INPUT_TOKEN_IDS: [toks_a[st_r[i] + j] for i in range(n_seq) for j in range(w_r[i])],
                INPUT_POSITIONS: [pos_a[st_r[i] + j] for i in range(n_seq) for j in range(w_r[i])],
                INPUT_CU_SEQLENS: cu_r,
                INPUT_SEQ_LENS: sl_r,
                INPUT_Q_LENS: w_r,
                **({"text_tokens_mask": [tmask_a[st_r[i] + j] for i in range(n_seq) for j in range(w_r[i])]} if tmask_a is not None else {}),
                **(mm.slice_multimodal_inputs(inputs, st_r[0], st_r[0] + w_r[0]) if (inputs.get("mm_features") is not None and n_seq == 1) else {}),
            }
            r = self._run_backend(sub)
            hs.append(_wire_to_f32(r["hidden_states"]))
            if "aux_hidden_states" in r:
                auxs.append(_wire_to_f32(r["aux_hidden_states"]))
        return self._pack_wire({"hidden": bm.reassemble_chunk_rows(np, hs, n_seq, rw), "aux_hidden": bm.reassemble_chunk_rows(np, auxs, n_seq, rw) if auxs else None}, None, inputs)

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if self.async_enabled:
            return super().forward(inputs)
        if (phase := validate_dspark_phase(inputs)) is not None:
            return forward_dspark_payload(self._dspark_draft, inputs, phase=phase)
        chunk = ep_moe.resolve_chunk_gate(self.config.get("prefill_chunk"), inputs.get("prefill_chunk"), what="prefill_chunk")
        if chunk is not None and bm.chunk_gate_triggers(inputs, chunk):
            return self._forward_chunked(inputs, chunk)
        return self._run_backend(inputs)

    def forward_stage(self, hidden_or_inputs: Any, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if inputs is None and type(hidden_or_inputs) is not dict:
            raise TypeError("Dsv41Runner.forward_stage requires inputs dict")
        return self._run_backend(dict(hidden_or_inputs), hidden_in=hidden_or_inputs.get("hidden_states")) if inputs is None else self._run_backend(inputs, hidden_in=hidden_or_inputs)


def runner_factory(config: Dict[str, Any]) -> Dsv41Runner:
    return Dsv41Runner(config)
