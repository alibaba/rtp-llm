# -*- coding: utf-8 -*-
"""Qwen3.8-Flash-Next device leaf plan, NVFP4/FP8 weight loading, and SPMD scan weights."""
from __future__ import annotations

import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, TypeVar

from rtp_llm.tpu.worker.modules.base import ple as ple_mod
from rtp_llm.tpu.worker.runtime import bf16_wire, pd_wire, spmd_mesh
from rtp_llm.tpu.worker.weights import (
    peer_clone,
    ple_device,
    quant_bind as qbind,
    remote_cache as rcache,
    safetensors_io as stio,
    spec_bind as sbind,
)
from rtp_llm.tpu.worker.weights.peer_clone import SpmdScanWeightsPack
from rtp_llm.tpu.worker.weights.ple_device import PLE_PLACEMENT_CPU, PLE_PLACEMENT_TPU, resolve_ple_placement

from . import weights_fp8

_place_repl = weights_fp8.place_repl
from .batch_types import (
    GdnLayerWeights,
    HyperConnectionWeights,
    MoeLayerWeights,
    PleLayerWeights,
    QsaIndexerWeights,
    QsaLayerWeights,
    SegmentLayer,
    _dev_kind,
    _is_tpu_dev,
    _np,
)
from .config import (
    Qwen38FlashNextConfig,
    parse_init_config,
    resolve_dense_fp8_weights,
    resolve_ple_dtype,
    resolve_truncated_source_config,
)
from .pools_store import _local_devices_for
from .weight_patterns import (
    Qwen38WeightDeviceError,
    Qwen38WeightError,
    _DTYPE_BYTES,
    _GDN_KEYS,
    _HC_KEYS,
    _ROOT_MAIN_KEYS,
    expert_bound_shapes,
    is_truncated_layer_weight,
    layer_i64_keys,
    layer_main_keys,
    load_shard_refs,
    main_shape_table,
    map_weight_name,
)

_KT = TypeVar("_KT")
_VT = TypeVar("_VT")

reblock_moe_shard_to_per_channel = weights_fp8.reblock_moe_shard_to_per_channel
quantize_2d_fp8 = weights_fp8.quantize_2d_fp8


@dataclass(frozen=True)
class DeviceLeafPlan:
    main_leaves: Tuple[Tuple[str, int, str], ...]
    host_leaves: Tuple[Tuple[str, str], ...]
    expert_layers: Tuple[Tuple[int, int, bool], ...]
    num_devices: int
    ple_layers: Tuple[int, ...]
    skipped_kinds: Tuple[str, ...] = ("vision", "mtp", "lm_head")
    quant_mode: str = "fp8"
    dense_fp8: bool = True
    ple_dtype: str = "F8_E4M3"

    def per_device_bytes(self, cfg: Qwen38FlashNextConfig) -> List[int]:
        out, sh = [0] * self.num_devices, main_shape_table(cfg)
        sh.setdefault("lm_head", (cfg.vocab_size, cfg.hidden_size))
        fp8 = self.expert_layers[0][2] if self.expert_layers else True
        for key, di, dt in self.main_leaves:
            out[di] += math.prod(sh[key]) * _DTYPE_BYTES[dt]
        h, i, e = cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts
        if cfg.is_nvfp4 and fp8:
            w13, w2 = expert_bound_shapes(cfg)
            eb = (math.prod(w13) + math.prod(w2)) * _DTYPE_BYTES["u8"]
            sc_b = (e * (h // 16) * 2 * i + e * (i // 16) * h) * _DTYPE_BYTES["bf16"]
        elif fp8:
            w13, w2 = expert_bound_shapes(cfg)
            eb = (math.prod(w13) + math.prod(w2)) * _DTYPE_BYTES["e4m3"]
            sc_b = (e * (-(-h // qbind.FP8_BLOCK_SIZE)) * 2 * i + e * (-(-i // qbind.FP8_BLOCK_SIZE)) * h) * 4
        else:
            eb, sc_b = (e * h * 2 * i + e * i * h) * _DTYPE_BYTES["bf16"], 0
        for _, di, _ in self.expert_layers:
            out[di] += eb + sc_b
        return out

    def summary(self) -> Dict[str, Any]:
        return {
            "main_leaves": len(self.main_leaves), "host_leaves": len(self.host_leaves),
            "expert_layers": len(self.expert_layers), "num_devices": self.num_devices,
            "ple_layers": list(self.ple_layers), "quant_mode": self.quant_mode,
            "dense_fp8": self.dense_fp8, "ple_dtype": self.ple_dtype,
        }


def device_leaf_plan(
    cfg: Qwen38FlashNextConfig, num_devices: int, fp8_weights: bool = True, *,
    quant_mode: Optional[str] = None, dense_fp8: Optional[bool] = None, ple_dtype: Optional[str] = None,
    include_lm_head: Optional[bool] = None,
) -> DeviceLeafPlan:
    if type(num_devices) is not int or num_devices < 1:
        raise Qwen38WeightDeviceError(f"num_devices must be int >= 1, got {num_devices!r}")
    with_lm = (not bool(cfg.tie_word_embeddings)) if include_lm_head is None else bool(include_lm_head)
    main_l = [(k, l % num_devices, "bf16") for l in range(cfg.num_hidden_layers) for k in layer_main_keys(cfg, l)]
    main_l.extend((k, 0, "bf16") for k in _ROOT_MAIN_KEYS)
    if with_lm:
        main_l.append(("lm_head", 0, "bf16"))
    host_l = tuple((k, "i64") for l in range(cfg.num_hidden_layers) for k in layer_i64_keys(cfg, l))
    exp_l = tuple((l, l % num_devices, bool(fp8_weights)) for l in range(cfg.num_hidden_layers))
    skipped = ("vision", "mtp") if with_lm else ("vision", "mtp", "lm_head")
    return DeviceLeafPlan(
        tuple(main_l), host_l, exp_l, int(num_devices), tuple(cfg.ple_layers),
        skipped_kinds=skipped,
        quant_mode=(cfg.quant_mode if quant_mode is None else str(quant_mode)),
        dense_fp8=(cfg.dense_fp8_default if dense_fp8 is None else bool(dense_fp8)),
        ple_dtype=(cfg.ple_dtype if ple_dtype is None else str(ple_dtype)),
    )


class Qwen38DeviceWeights:
    def __init__(
        self, main: Mapping[str, Any], experts: Mapping[int, qbind.DeviceMoeBound], i64: Mapping[str, Any],
        ple_table: Mapping[int, Any], devices: Sequence[Any], plan: DeviceLeafPlan, stats: Mapping[str, Any], *,
        ple_placement: Optional[str] = None, pending_tpu_ple: Optional[Tuple[Any, ...]] = None,
        prestacked_scan_pack: Optional[SpmdScanWeightsPack] = None,
        local_devices: Optional[Sequence[Any]] = None,
        ple_prefetch_handle: Optional[ple_device.PleShardPrefetchHandle] = None,
    ) -> None:
        self._main, self._experts, self._i64 = dict(main), dict(experts), dict(i64)
        self.ple_table, self.devices, self.plan = dict(ple_table), tuple(devices), plan
        self.local_devices = tuple(local_devices) if local_devices is not None else tuple(devices)
        self.stats, self._pending_tpu_ple, self._prestacked_scan_pack = dict(stats), pending_tpu_ple, prestacked_scan_pack
        self._ple_prefetch_handle: Optional[ple_device.PleShardPrefetchHandle] = ple_prefetch_handle
        if self.ple_table:
            kinds = {PLE_PLACEMENT_TPU if type(t) is ple_device.PleTableDevice else PLE_PLACEMENT_CPU for t in self.ple_table.values()}
            if len(kinds) > 1:
                raise Qwen38WeightDeviceError(f"mixed PLE placements: {sorted(kinds)}")
            self.ple_placement = next(iter(kinds))
        else:
            self.ple_placement = resolve_ple_placement({"ple_placement": ple_placement}) if ple_placement else PLE_PLACEMENT_CPU

    def materialize_tpu_ple(
        self, *, devices: Optional[Sequence[Any]] = None, preserve_device_order: bool = False,
    ) -> bool:
        if self._pending_tpu_ple is None:
            return False
        model_dir, refs, cfg, put, verify = self._pending_tpu_ple
        tdevs = tuple(devices) if devices is not None else self.devices
        pf_handle = self._ple_prefetch_handle
        allow_lru = ple_device.resolve_ple_allow_lru()
        pin_lru = ple_device.resolve_ple_pin_lru(allow_lru=allow_lru) if allow_lru else False
        for l in cfg.ple_layers:
            self.ple_table[l] = ple_device.stream_ple_table_to_device(
                model_dir, refs, cfg, l, tdevs, put, verify=verify,
                ple_dtype=self.plan.ple_dtype, preserve_device_order=preserve_device_order,
                allow_lru=allow_lru, pin_lru=pin_lru, prefetch_handle=pf_handle,
            )
        self.ple_placement, self._pending_tpu_ple, self._ple_prefetch_handle = PLE_PLACEMENT_TPU, None, None
        return True

    def _get(self, d: Mapping[_KT, _VT], k: _KT, lbl: str) -> _VT:
        if k not in d:
            raise Qwen38WeightDeviceError(f"missing {lbl} {k!r}")
        return d[k]

    def main_leaf(self, k: str) -> Any: return self._get(self._main, k, "main leaf")
    def expert_bound(self, l: int) -> qbind.DeviceMoeBound: return self._get(self._experts, l, "expert bound")
    def i64_leaf(self, k: str) -> Any: return self._get(self._i64, k, "i64 leaf")
    def __contains__(self, k: str) -> bool: return k in self._main
    def has_lm_head(self) -> bool: return "lm_head" in self._main
    def lm_head(self) -> Any: return self._main["lm_head"] if "lm_head" in self._main else self.main_leaf("model.embed_tokens")

    def summary(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "source": "self_load",
            "leaves": {"main": len(self._main), "i64_host": len(self._i64), "experts": len(self._experts)},
            "fp8_experts": bool(self.plan.expert_layers[0][2]) if self.plan.expert_layers else None,
            "quant_mode": self.plan.quant_mode, "dense_fp8": self.plan.dense_fp8, "ple_dtype": self.plan.ple_dtype,
            "devices": len(self.devices), "device_kinds": [_dev_kind(d) for d in self.devices[:4]],
            "ple_table_layers": sorted(self.ple_table), "ple_placement": self.ple_placement,
            "placement": "layer_round_robin",
        }
        if self.ple_placement == PLE_PLACEMENT_TPU and self.ple_table:
            out["ple_device_gib"] = round(sum(t.total_bytes for t in self.ple_table.values()) / 2**30, 2)
            out["ple_per_device_gib"] = [round(sum(t.per_device_bytes for t in self.ple_table.values()) / 2**30, 2) for _ in self.devices]
        out.update(self.stats)
        return out


def try_clone_qwen38_peer(
    model_dir: str, cfg: Qwen38FlashNextConfig, *, target_devs: Sequence[Any], fp8_weights: bool,
    ep_sz: int, projection_merged: bool, ple_placement: str, defer_tpu_ple: bool, verify: bool,
    quant_mode: Optional[str] = None, dense_fp8_weights: Optional[bool] = None, ple_dtype: Optional[str] = None,
) -> Optional[Qwen38DeviceWeights]:
    return peer_clone.try_clone_peer_for_decode(
        model_dir, cfg, target_devs=target_devs, fp8_weights=fp8_weights, ep_sz=ep_sz,
        projection_merged=projection_merged, ple_placement=ple_placement, defer_tpu_ple=defer_tpu_ple,
        verify=verify, plan_fn=device_leaf_plan, build_weights_fn=Qwen38DeviceWeights, load_refs_fn=load_shard_refs,
        quant_mode=(cfg.quant_mode if quant_mode is None else quant_mode),
        dense_fp8_weights=(bool(fp8_weights and cfg.dense_fp8_default) if dense_fp8_weights is None else dense_fp8_weights),
        ple_dtype=(cfg.ple_dtype if ple_dtype is None else ple_dtype),
    )


def load_qwen38_device_weights(
    model_dir: str, cfg: Qwen38FlashNextConfig, *, devices: Optional[Sequence[Any]] = None,
    init_cfg_map: Optional[Mapping[str, Any]] = None, fp8_weights: Optional[bool] = None,
    ple_placement: Optional[str] = None, verify: bool = True, defer_tpu_ple: bool = False,
    _map_weight_name: Any = None, _load_shard_refs: Any = None,
) -> Qwen38DeviceWeights:
    np = _np()
    jax, lax, jnp = sbind.require_worker_jax()
    devs = tuple(jax.devices()) if devices is None else tuple(devices)
    if not devs:
        raise Qwen38WeightDeviceError("devices must be non-empty")
    mfn = map_weight_name if _map_weight_name is None else _map_weight_name
    rfn = load_shard_refs if _load_shard_refs is None else _load_shard_refs
    parsed = parse_init_config(init_cfg_map) if init_cfg_map is not None else None
    fp8 = parsed.fp8_weights if parsed is not None else (True if fp8_weights is None else bool(fp8_weights))
    dense_fp8 = resolve_dense_fp8_weights(parsed, cfg) if parsed is not None else (fp8 and cfg.dense_fp8_default)
    ple_dt = resolve_ple_dtype(parsed, cfg) if parsed is not None else cfg.ple_dtype
    ple_place = resolve_ple_placement({"ple_placement": ple_placement}) if ple_placement is not None else (parsed.ple_placement if parsed is not None else PLE_PLACEMENT_CPU)
    put = sbind.DevicePutFace(jax, lax, jnp, devs)
    started = time.time()
    src_cfg, refs = resolve_truncated_source_config(model_dir, cfg, init_cfg_map), rfn(model_dir)
    include_lm = (not cfg.tie_word_embeddings) and ("lm_head.weight" in refs)
    plan = device_leaf_plan(
        cfg, len(devs), fp8_weights=fp8, quant_mode=cfg.quant_mode,
        dense_fp8=dense_fp8, ple_dtype=ple_dt, include_lm_head=include_lm,
    )
    by_l: Dict[int, Dict[str, stio.TensorRef]] = {}
    exp_refs: Dict[int, List[stio.TensorRef]] = {}
    r_refs: Dict[str, stio.TensorRef] = {}
    skipped = {k: {"tensors": 0, "bytes": 0} for k in ("vision", "mtp", "lm_head")}
    for name, ref in sorted(refs.items()):
        if is_truncated_layer_weight(name, cfg, src_cfg, shape=ref.shape, _map_weight_name=mfn):
            ent = skipped.setdefault("truncated", {"tensors": 0, "bytes": 0})
            ent["tensors"] += 1
            ent["bytes"] += ref.num_bytes
            continue
        m = mfn(name, cfg)
        exp_sh = m.expected_shape(cfg)
        if (exp_sh is not None and tuple(ref.shape) != tuple(exp_sh)) or ref.dtype not in m.expected_dtype:
            raise Qwen38WeightError(f"{name!r} shape/dtype {ref.shape}/{ref.dtype} != {exp_sh}/{m.expected_dtype}")
        sk = "vision" if m.family == "vision" else ("mtp" if name.startswith("mtp.") else ("lm_head" if (name == "lm_head.weight" and not include_lm) else None))
        if sk is not None:
            skipped[sk]["tensors"] += 1
            skipped[sk]["bytes"] += ref.num_bytes
            continue
        if m.family == "ple" and ".ngram_embedding." in name:
            continue
        if m.family == "moe" and m.pattern.per_expert:
            exp_refs.setdefault(int(m.layer), []).append(ref)
        else:
            (r_refs if m.layer is None else by_l.setdefault(int(m.layer), {}))[m.runner_key] = ref
    specs = []
    for l in range(cfg.num_hidden_layers):
        lr = by_l[l] if l in by_l else {}
        m_l = [(k, lr.pop(k)) for k in layer_main_keys(cfg, l) if k in lr]
        i_l = [(k, lr.pop(k)) for k in layer_i64_keys(cfg, l) if k in lr]
        if len(m_l) != len(layer_main_keys(cfg, l)) or len(i_l) != len(layer_i64_keys(cfg, l)):
            raise Qwen38WeightDeviceError("layer missing required leaves")
        specs.append((l, m_l, i_l, exp_refs[l] if l in exp_refs else []))
    _put_bf16 = lambda a, di: put.put_bf16_bits(a, di) if a.dtype == np.uint16 else put.put_bf16(a, di)
    root_keys = _ROOT_MAIN_KEYS + (("lm_head",) if include_lm else ())
    rlist = [(k, r_refs.pop(k)) for k in root_keys if k in r_refs]
    if len(rlist) != len(root_keys):
        raise Qwen38WeightDeviceError("missing root leaves")

    allow_lru = ple_device.resolve_ple_allow_lru()
    pin_lru = ple_device.resolve_ple_pin_lru(allow_lru=allow_lru) if allow_lru else False
    trunk_lru, trunk_lru_write = rcache.resolve_trunk_lru_policy(ple_allow_lru=allow_lru)

    def _fetch(l: int, mrefs: Any, irefs: Any, erefs: Any, spool: Any) -> Tuple[Any, Any]:
        arrs = stio.read_tensors_batch(model_dir, [r for _, r in mrefs] + [r for _, r in irefs] + list(erefs), bf16_as_u16=True, allow_lru=trunk_lru, allow_lru_write=trunk_lru_write, error=Qwen38WeightError)
        if not erefs:
            return arrs, None
        if cfg.is_nvfp4:
            stk = qbind.stack_expert_layer_nvfp4(
                arrs, num_experts=cfg.num_experts, hidden=cfg.hidden_size, inter=cfg.moe_intermediate_size,
                quantized=fp8, stack_pool=spool, error=Qwen38WeightDeviceError,
                refs=erefs, refs_by_name=refs, layer=l,
            )
            return arrs, stk
        stk = qbind.stack_expert_layer_fp8(
            arrs, num_experts=cfg.num_experts, hidden=cfg.hidden_size, inter=cfg.moe_intermediate_size,
            key_prefix=f"model.language_model.layers.{l}.mlp", fp8=fp8, stack_pool=spool, error=Qwen38WeightDeviceError,
        )
        return arrs, stk

    main: Dict[str, Any] = {}
    i64: Dict[str, Any] = {}
    experts: Dict[int, qbind.DeviceMoeBound] = {}
    pf, inflight_r, sync_window = min(4, max(1, len(specs))), deque(), 3
    r_fut = None
    ple_prefetch: Optional[ple_device.PleShardPrefetchHandle] = None
    want_ple_prefetch = bool(
        defer_tpu_ple and ple_place == PLE_PLACEMENT_TPU and cfg.ple_layers and (allow_lru or bool(rcache.resolve_peer_base_urls()))
    )

    def _maybe_start_ple_prefetch() -> None:
        nonlocal ple_prefetch
        if want_ple_prefetch and ple_prefetch is None:
            ple_prefetch = ple_device.prefetch_ple_shards(
                model_dir, refs, cfg, cfg.ple_layers, allow_lru=allow_lru, pin_lru=pin_lru, keep_in_memory=(not allow_lru), ple_dtype=ple_dt,
            )

    with ThreadPoolExecutor(max_workers=pf, thread_name_prefix="q38-fetch") as pool, ThreadPoolExecutor(max_workers=16, thread_name_prefix="q38-stack") as spool:
        it, pend, layer_step = iter(specs), deque(), 0
        try:
            for _, sp in zip(range(pf), it):
                pend.append((sp, pool.submit(_fetch, *sp, spool)))
            r_fut = pool.submit(
                stio.read_tensors_batch, model_dir, [r for _, r in rlist],
                bf16_as_u16=True, allow_lru=trunk_lru, allow_lru_write=trunk_lru_write, error=Qwen38WeightError,
            )
            if len(specs) <= pf:
                _maybe_start_ple_prefetch()
            while pend:
                (l, mrefs, irefs, _), fut = pend.popleft()
                if (nxt := next(it, None)) is not None:
                    pend.append((nxt, pool.submit(_fetch, *nxt, spool)))
                else:
                    _maybe_start_ple_prefetch()
                larrs, stk = fut.result()
                di, cur_r = l % len(devs), ()
                for k, r in mrefs:
                    a = larrs.pop(r.name)
                    main[k] = leaf = _put_bf16(a, di)
                    if verify:
                        sbind.verify_leaf_bits(put, leaf, a if a.dtype == np.uint16 else bf16_wire.f32_to_bf16_u16(a), k, error=Qwen38WeightDeviceError)
                if stk is not None:
                    w13, w2, w13s, w2s = stk
                    if cfg.is_nvfp4 and fp8:
                        w13d, w2d = put.put_u8(w13, di), put.put_u8(w2, di)
                        if verify:
                            vrows = sbind.verify_expert_rows(cfg.num_experts)
                            sbind.verify_expert_stack(put, w13d, w13, "u8", vrows, f"layers.{l}.moe.w13", error=Qwen38WeightDeviceError)
                            sbind.verify_expert_stack(put, w2d, w2, "u8", vrows, f"layers.{l}.moe.w2", error=Qwen38WeightDeviceError)
                        experts[l] = qbind.DeviceMoeBound(
                            l, w13d, w2d, put.put_bf16_bits(w13s, di), put.put_bf16_bits(w2s, di),
                            cfg.moe_intermediate_size, cfg.hidden_size, cfg.num_experts, False, put.target_device(di), quant_mode="nvfp4",
                        )
                    else:
                        tok = "e4m3" if fp8 else "bf16"
                        w13d, w2d = (put.put_e4m3(w13, di), put.put_e4m3(w2, di)) if fp8 else (put.put_bf16_bits(w13, di), put.put_bf16_bits(w2, di))
                        if verify:
                            vrows = sbind.verify_expert_rows(cfg.num_experts)
                            sbind.verify_expert_stack(put, w13d, w13, tok, vrows, f"layers.{l}.moe.w13", error=Qwen38WeightDeviceError)
                            sbind.verify_expert_stack(put, w2d, w2, tok, vrows, f"layers.{l}.moe.w2", error=Qwen38WeightDeviceError)
                        experts[l] = qbind.DeviceMoeBound(
                            l, w13d, w2d, put.put_f32(w13s, di) if fp8 else None, put.put_f32(w2s, di) if fp8 else None,
                            cfg.moe_intermediate_size, cfg.hidden_size, cfg.num_experts, fp8, put.target_device(di), quant_mode=("fp8" if fp8 else "bf16"),
                        )
                    cur_r = (w13d, w2d)
                for k, r in irefs:
                    i64[k] = larrs.pop(r.name)
                if cur_r:
                    inflight_r.append(cur_r)
                    if len(inflight_r) >= sync_window:
                        sbind.block_ready_tree(inflight_r.popleft())
                del larrs, stk
                layer_step += 1
                if layer_step % 16 == 0:
                    stio.trim_host_memory(f"q38-load-l{l}", force=True)
            while inflight_r:
                sbind.block_ready_tree(inflight_r.popleft())
            rarrs = r_fut.result()
        except Exception:
            if ple_prefetch is not None:
                ple_prefetch.cancel()
            raise
        finally:
            for _, f in pend:
                f.cancel()
            if r_fut is not None:
                r_fut.cancel()
    for k, r in rlist:
        main[k] = _put_bf16(rarrs.pop(r.name), 0)
    del rarrs
    ple_tbl, pend_ple = ple_device.prepare_ple_tables(
        model_dir, refs, cfg, cfg.ple_layers, devs, put,
        ple_placement=ple_place, defer_tpu_ple=defer_tpu_ple, verify=verify, ple_dtype=ple_dt,
        allow_lru=allow_lru, pin_lru=pin_lru, prefetch_handle=ple_prefetch,
    )
    stio.trim_host_memory("q38-load-done", force=True)
    if {k for k, _, _ in plan.main_leaves} != set(main) or {k for k, _ in plan.host_leaves} != set(i64) or {l for l, _, _ in plan.expert_layers} != set(experts):
        if ple_prefetch is not None:
            ple_prefetch.cancel()
        raise Qwen38WeightDeviceError("device leaf closure mismatch")
    per_d = plan.per_device_bytes(cfg)
    stats = {
        "device_bytes_gib": [round(b / 2**30, 2) for b in per_d],
        "device_total_gib": round(sum(per_d) / 2**30, 2),
        "skipped": {k: {"tensors": v["tensors"], "gib": round(v["bytes"] / 2**30, 2)} for k, v in skipped.items()},
        "verified": {"main_leaves": len(main), "expert_rows": len(experts) * len(sbind.verify_expert_rows(cfg.num_experts))} if verify else None,
        "seconds": round(time.time() - started, 1),
    }
    ldevs = put.local_devices or _local_devices_for(jax, devs)
    return Qwen38DeviceWeights(
        main, experts, i64, ple_tbl, devs, plan, stats,
        ple_placement=ple_place, pending_tpu_ple=pend_ple, local_devices=ldevs,
        ple_prefetch_handle=ple_prefetch,
    )


def _cat_rows(parts: Sequence[Any]) -> Any:
    np = _np()
    if all(type(p) is np.ndarray for p in parts):
        return np.concatenate(parts, axis=0)
    return sbind.require_worker_jax()[2].concatenate(parts, axis=0)


class DeviceLeafSegmentWeights:
    def __init__(self, dw: Qwen38DeviceWeights, cfg: Qwen38FlashNextConfig, *, projection_merged: bool = True) -> None:
        self.dw, self.cfg, self._proj_merged = dw, cfg, bool(projection_merged)
        self._lookups: Dict[int, Callable[..., Any]] = {}
        self._spmd_scan_cache: Optional[SpmdScanWeightsPack] = dw._prestacked_scan_pack
        dw_local = tuple(dw.local_devices)
        if not dw_local and dw.devices:
            try:
                jax_mod = sbind.require_worker_jax()[0]
                dw_local = _local_devices_for(jax_mod, dw.devices)
            except RuntimeError:
                dw_local = tuple(dw.devices)
        self._local_devices: Tuple[Any, ...] = dw_local

    def local_devices(self) -> Tuple[Any, ...]:
        return self._local_devices if self._local_devices else tuple(self.dw.devices)

    def device_of(self, l: int) -> Any:
        devs = self.local_devices()
        return devs[int(l) % len(devs)]

    def root_device(self) -> Any: return self.local_devices()[0]
    def embed(self) -> Any: return self.dw.main_leaf("model.embed_tokens")
    def has_lm_head(self) -> bool: return self.dw.has_lm_head()
    def lm_head(self) -> Any: return self.dw.lm_head()

    def mixer(self) -> HyperConnectionWeights:
        return HyperConnectionWeights(
            self.dw.main_leaf("model.mixer.hc_norm"), self.dw.main_leaf("model.mixer.mix_down"),
            self.dw.main_leaf("model.mixer.mix_up"), None,
        )

    def _hc(self, p: str) -> HyperConnectionWeights:
        w = HyperConnectionWeights(*(self.dw.main_leaf(f"{p}.{k}") for k in _HC_KEYS))
        return replace(w, down_inject=_cat_rows((w.mix_down, w.block_inject))) if (self._proj_merged and w.block_inject is not None) else w

    def lookup(self, layer: int) -> Optional[Callable[..., Any]]:
        if layer not in self.cfg.ple_layers:
            return None
        if layer not in self._lookups:
            p = f"layers.{layer}.ple.ple"
            self._lookups[int(layer)] = ple_mod.make_mmap_table_lookup(
                self.dw.ple_table[int(layer)], eos_token_id=self.cfg.eos_token_id,
                multipliers=[int(v) for v in self.dw.i64_leaf(f"{p}.layer_multipliers")],
                head_vocab_sizes=[int(v) for v in self.dw.i64_leaf(f"{p}.ngram_heads_vocab_sizes")],
                head_offsets=[int(v) for v in self.dw.i64_leaf(f"{p}.ngram_heads_offsets")],
                ngram_size=self.cfg.ngram_size, heads_per_ngram=self.cfg.heads_per_ngram,
            )
        return self._lookups[int(layer)]

    def layer(self, i: int) -> SegmentLayer:
        p, b = f"layers.{i}.", self.dw.expert_bound(i)
        moe_w = MoeLayerWeights(
            self.dw.main_leaf(f"{p}moe.gate"), {},
            (self.dw.main_leaf(f"{p}moe.shared.gate_proj"), self.dw.main_leaf(f"{p}moe.shared.up_proj"), self.dw.main_leaf(f"{p}moe.shared.down_proj")),
            self.dw.main_leaf(f"{p}moe.shared_gate"),
        )
        bound = qbind.MoeFp8Bound(b.w13, b.w2, b.w13_scale, b.w2_scale, b.inter, b.hidden, b.num_experts, b.fp8, quant_mode=b.quant_mode)
        lyr = SegmentLayer(i, self.device_of(i), self._hc(f"{p}attn_hc"), self._hc(f"{p}mlp_hc"), moe_w, bound, ple_lookup=self.lookup(i))
        if i in self.cfg.gdn_layers:
            g = GdnLayerWeights(**{k: self.dw.main_leaf(f"{p}gdn.{k}") for k in _GDN_KEYS})
            lyr.gdn = replace(g, in_proj_qkvz=_cat_rows((g.in_proj_qkv, g.in_proj_z)), in_proj_ba=_cat_rows((g.in_proj_b, g.in_proj_a))) if self._proj_merged else g
        else:
            q_proj, k_proj, v_proj = self.dw.main_leaf(f"{p}attn.q_proj"), self.dw.main_leaf(f"{p}attn.k_proj"), self.dw.main_leaf(f"{p}attn.v_proj")
            o_proj, q_norm, k_norm = self.dw.main_leaf(f"{p}attn.o_proj"), self.dw.main_leaf(f"{p}attn.q_norm"), self.dw.main_leaf(f"{p}attn.k_norm")
            idx_w = QsaIndexerWeights(
                index_qk_proj=self.dw.main_leaf(f"{p}attn.indexer.index_qk"),
                q_layernorm=self.dw.main_leaf(f"{p}attn.indexer.q_norm"),
                k_layernorm=self.dw.main_leaf(f"{p}attn.indexer.k_norm"),
            )
            qkv_idx = _cat_rows((q_proj, k_proj, v_proj, idx_w.index_qk_proj)) if self._proj_merged else None
            lyr.qsa = QsaLayerWeights(
                q_proj=q_proj, k_proj=k_proj, v_proj=v_proj, o_proj=o_proj,
                q_norm=q_norm, k_norm=k_norm, indexer=idx_w, qkv_idx_proj=qkv_idx,
            )
        if i in self.cfg.ple_layers:
            kp, vp = self.dw.main_leaf(f"{p}ple.key_proj"), self.dw.main_leaf(f"{p}ple.value_proj")
            kv_p = _cat_rows((kp, vp)) if self._proj_merged else None
            lyr.ple = PleLayerWeights(
                key_proj=kp, value_proj=vp,
                norm_key=self.dw.main_leaf(f"{p}ple.norm_key"),
                norm_query=self.dw.main_leaf(f"{p}ple.norm_query"),
                norm_conv=self.dw.main_leaf(f"{p}ple.norm_conv"),
                conv1d=self.dw.main_leaf(f"{p}ple.conv1d"),
                kv_proj=kv_p,
            )
        return lyr


def segment_pool_order(cfg: Qwen38FlashNextConfig) -> Dict[Tuple[str, int], int]:
    keys = (
        [k for i in cfg.gdn_layers for k in (("gdn_recurrent", int(i)), ("gdn_conv", int(i)))]
        + [("ple_conv", int(i)) for i in cfg.ple_layers]
        + [(k, int(i)) for i in cfg.full_attn_layers for k in ("qsa_k", "qsa_v", "indexer", "ring")]
    )
    return {k: idx for idx, k in enumerate(keys)}


def _dc_items(x: Any) -> Optional[Tuple[type, Tuple[Tuple[str, Any], ...]]]:
    tx = type(x)
    if tx is HyperConnectionWeights:
        return tx, (("hc_norm", x.hc_norm), ("mix_down", x.mix_down), ("mix_up", x.mix_up), ("block_inject", x.block_inject), ("down_inject", x.down_inject))
    if tx is GdnLayerWeights:
        return tx, (("in_proj_qkv", x.in_proj_qkv), ("in_proj_z", x.in_proj_z), ("in_proj_a", x.in_proj_a), ("in_proj_b", x.in_proj_b), ("out_proj", x.out_proj), ("conv1d", x.conv1d), ("A_log", x.A_log), ("dt_bias", x.dt_bias), ("norm", x.norm), ("in_proj_qkvz", x.in_proj_qkvz), ("in_proj_ba", x.in_proj_ba))
    if tx is MoeLayerWeights:
        return tx, (("gate", x.gate), ("experts", x.experts), ("shared", x.shared), ("shared_gate", x.shared_gate))
    if tx is qbind.MoeFp8Bound:
        return tx, (("w13_q", x.w13_q), ("w2_q", x.w2_q), ("w13_scale", x.w13_scale), ("w2_scale", x.w2_scale), ("inter", x.inter), ("hidden", x.hidden), ("num_experts", x.num_experts), ("fp8", x.fp8), ("activation", x.activation), ("quant_mode", x.quant_mode))
    if tx is SegmentLayer:
        return tx, (("idx", x.idx), ("device", x.device), ("attn_hc", x.attn_hc), ("mlp_hc", x.mlp_hc), ("moe_w", x.moe_w), ("bound", x.bound), ("gdn", x.gdn), ("qsa", x.qsa), ("ple", x.ple), ("ple_lookup", x.ple_lookup))
    return None


def flatten_segment_layer(obj: Any) -> Tuple[Tuple[Any, ...], Callable[[Sequence[Any]], Any]]:
    leaves: List[Any] = []

    def _w(x: Any) -> Any:
        if x is None or type(x) in (int, float, bool, str):
            return ("c", x)
        if type(x) is dict:
            return ("d", [(k, _w(v)) for k, v in x.items()])
        if type(x) in (list, tuple):
            return ("s", type(x), [_w(v) for v in x])
        tx = type(x)
        if tuple in tx.__mro__ and tx is not tuple:
            return ("nt", tx, [(k, _w(v)) for k, v in zip(x._fields, x)])
        if (dc := _dc_items(x)) is not None:
            cls, items = dc
            return ("dc", cls, [(k, ("c", v) if (cls is SegmentLayer and k in ("device", "ple_lookup")) else _w(v)) for k, v in items])
        leaves.append(x)
        return ("l", len(leaves) - 1)

    def _m(n: Any, fl: Sequence[Any]) -> Any:
        if n[0] == "c": return n[1]
        if n[0] == "l": return fl[n[1]]
        if n[0] == "d": return {k: _m(v, fl) for k, v in n[1]}
        if n[0] == "s": return n[1](_m(v, fl) for v in n[2])
        return n[1](**{k: _m(v, fl) for k, v in n[2]})

    spec = _w(obj)
    return tuple(leaves), (lambda flat: _m(spec, flat))


def make_dense_bound(lw: Any, *, lax: Any = None, jnp: Any = None) -> Any:
    if lw.bound.quant_mode == "nvfp4":
        return lw.bound
    if lw.bound.fp8 and lw.bound.w13_q.dtype.kind in ("u", "i") and lax is not None and jnp is not None:
        return qbind.MoeFp8Bound(
            lax.bitcast_convert_type(jnp.asarray(lw.bound.w13_q, jnp.uint8), jnp.float8_e4m3fn),
            lax.bitcast_convert_type(jnp.asarray(lw.bound.w2_q, jnp.uint8), jnp.float8_e4m3fn),
            lw.bound.w13_scale, lw.bound.w2_scale, lw.bound.inter, lw.bound.hidden, lw.bound.num_experts, True, quant_mode="fp8",
        )
    return lw.bound


def build_spmd_scan_weights(
    cfg: Qwen38FlashNextConfig, layers: Sequence[Any], mixer: Any, *,
    jax: Any, lax: Any, jnp: Any, mesh: Any, cp_sz: int, tp_sz: int, ep_sz: int,
    P: Any, ep_axes: Tuple[Any, ...] = ("cp", "tp"), dense_fp8_weights: Optional[bool] = None,
) -> SpmdScanWeightsPack:
    devs = list(mesh.devices.flat)
    dev_key = tuple(spmd_mesh.device_id(d, i) for i, d in enumerate(devs))
    is_tpu = any(_is_tpu_dev(d) for d in devs)
    is_nvfp4 = bool(cfg.is_nvfp4)
    dense_fp8 = bool(cfg.dense_fp8_default) if dense_fp8_weights is None else bool(dense_fp8_weights)
    if int(tp_sz) > 1 and int(cp_sz) == 1:
        return weights_fp8.build_tp_dense_scan_pack(
            cfg, layers, mixer, flatten_fn=flatten_segment_layer, make_bound_fn=make_dense_bound,
            jax=jax, lax=lax, jnp=jnp, mesh=mesh, cp_sz=cp_sz, tp_sz=tp_sz, ep_sz=ep_sz,
            P=P, ep_axes=ep_axes, dense_fp8=dense_fp8, devs=devs, dev_key=dev_key,
            is_tpu=is_tpu, is_nvfp4=is_nvfp4,
        )
    e_l = int(cfg.num_experts) // max(1, int(ep_sz))
    repl_sh = jax.sharding.NamedSharding(mesh, P())
    ep_sh = jax.sharding.NamedSharding(mesh, P(*ep_axes))
    stk_ep = jax.sharding.NamedSharding(mesh, P(None, *ep_axes))
    cf_l, gf_l, qf_l, pf_l = [], [], [], []
    scache: Dict[Any, Any] = {}
    c_rb = g_rb = q_rb = p_rb = None
    c_ep: Tuple[int, ...] = ()
    c_pairs: Tuple[Tuple[int, int], ...] = ()
    is_gdn, has_ple, g_sl, q_sl, p_sl = [], [], [], [], []
    for lw in layers:
        db = make_dense_bound(lw, lax=lax, jnp=jnp)
        cf, crb = flatten_segment_layer((lw.attn_hc, lw.mlp_hc, lw.moe_w, db))
        cf_l.append(cf)
        if c_rb is None:
            c_rb = crb
            pr = [
                (next((j for j, x in enumerate(cf) if x is qc), -1) if qc is not None else -1,
                 next((j for j, x in enumerate(cf) if x is sc), -1) if sc is not None else -1)
                for qc, sc in ((db.w13_q, db.w13_scale), (db.w2_q, db.w2_scale))
            ]
            c_ep = tuple(i for ab in pr for i in ab if i >= 0)
            c_pairs = tuple((q, s) for q, s in pr if q >= 0 and s >= 0)
        if lw.gdn is not None:
            gf, grb = flatten_segment_layer(lw.gdn)
            g_rb = g_rb or grb
            g_sl.append(len(gf_l))
            q_sl.append(0)
            gf_l.append(gf)
            is_gdn.append(True)
        else:
            qf, qrb = flatten_segment_layer(lw.qsa)
            q_rb = q_rb or qrb
            g_sl.append(0)
            q_sl.append(len(qf_l))
            qf_l.append(qf)
            is_gdn.append(False)
        if lw.ple is not None:
            pf, prb = flatten_segment_layer(lw.ple)
            p_rb = p_rb or prb
            p_sl.append(len(pf_l))
            pf_l.append(pf)
            has_ple.append(True)
        else:
            p_sl.append(0)
            has_ple.append(False)
    c_ep_set = set(c_ep) if ep_sz > 1 else set()
    kw = dict(cp_sz=cp_sz, tp_sz=tp_sz, ep_sz=ep_sz, e_l=e_l, devs=devs, ep_sh=ep_sh, repl_sh=repl_sh, stk_ep=stk_ep, jax=jax, lax=lax, jnp=jnp, scache=scache)
    c_st = weights_fp8.place_group(cf_l, c_ep_set, c_pairs, reblock=(is_tpu and not is_nvfp4), nvfp4_tpu=(is_tpu and is_nvfp4), **kw)
    g_st = weights_fp8.place_group(gf_l, set(), (), reblock=False, **kw)
    q_st = weights_fp8.place_group(qf_l, set(), (), reblock=False, **kw)
    p_st = weights_fp8.place_group(pf_l, set(), (), reblock=False, **kw)
    fp8_c, fp8_g, fp8_q = weights_fp8.build_fp8_dense(layers, devs, repl_sh, scache, jax, jnp) if (is_tpu and dense_fp8) else ((), (), ())
    m_raw, m_rb = flatten_segment_layer(mixer)
    m_fl = tuple(weights_fp8.place_repl(x, devs, repl_sh, jax, jnp) for x in m_raw)
    return SpmdScanWeightsPack(
        dev_key=dev_key, ep_sz=int(ep_sz), tp_sz=int(tp_sz), pre_stacked=True,
        c_stack=c_st, c_ep_set=tuple(sorted(c_ep_set)), c_rb=c_rb,
        c_specs=tuple(P(None, *ep_axes) if (ep_sz > 1 and k in c_ep_set) else P() for k in range(len(c_st))),
        g_stack=g_st, g_rb=g_rb, g_specs=(P(),) * len(g_st),
        q_stack=q_st, q_rb=q_rb, q_specs=(P(),) * len(q_st),
        p_stack=p_st, p_rb=p_rb, p_specs=(P(),) * len(p_st),
        fp8_active=bool(fp8_c or fp8_g or fp8_q),
        fp8_c_stack=fp8_c, fp8_c_specs=(P(),) * len(fp8_c),
        fp8_g_stack=fp8_g, fp8_g_specs=(P(),) * len(fp8_g),
        fp8_q_stack=fp8_q, fp8_q_specs=(P(),) * len(fp8_q),
        m_flat=m_fl, m_rb=m_rb, m_specs=(P(),) * len(m_fl),
        is_gdn=tuple(is_gdn), has_ple=tuple(has_ple),
        g_slots=tuple(g_sl), q_slots=tuple(q_sl), p_slots=tuple(p_sl),
        n_gdn=len(gf_l), n_qsa=len(qf_l), n_ple=len(pf_l),
    )


def _rewrap_scan(
    cache: SpmdScanWeightsPack, mesh: Any, P: Any, ep_spec: Any, jax: Any, expected_ep: int, expected_tp: int,
) -> Optional[SpmdScanWeightsPack]:
    return weights_fp8.rewrap_scan_pack(cache, mesh, P, ep_spec, jax, expected_ep, expected_tp)


def validate_scan_build_layers(
    layers: Sequence[Any], error_cls: Any, msg: str = "unstacked MoE buffers released and cached scan pack unavailable",
) -> None:
    if any(lw.bound is None or int(lw.bound.w13_q.size) == 0 or int(lw.bound.w2_q.size) == 0 for lw in layers):
        raise error_cls(msg)


def share_scan_cache_for_rs(cache: SpmdScanWeightsPack, rs: Any, P: Any, rs_axis: str = "b") -> Optional[SpmdScanWeightsPack]:
    if rs._ep_active:
        return _rewrap_scan(cache, rs._mesh, P, P(None, rs_axis, None), rs._jax, rs._n, 1)
    return _rewrap_scan(cache, rs._mesh, P, P(), rs._jax, 1, 1)


def share_scan_cache_for_prefill(
    cache: SpmdScanWeightsPack, mesh: Any, P: Any, cp_sz: int, tp_sz: int, ep_sz: int, jax: Any,
) -> Optional[SpmdScanWeightsPack]:
    if int(cp_sz) * int(tp_sz) != len(list(mesh.devices.flat)):
        return None
    return _rewrap_scan(cache, mesh, P, P(None, "cp", "tp"), jax, ep_sz, tp_sz)


def _slice_per_layer_scan_weights(
    sc: SpmdScanWeightsPack, P: Any,
) -> Tuple[Tuple[Tuple[Any, ...], ...], Tuple[Tuple[Any, ...], ...]]:
    cst, gst, qst, pst = sc.c_stack, sc.g_stack, sc.q_stack, sc.p_stack
    f8c, f8g, f8q = sc.fp8_c_stack, sc.fp8_g_stack, sc.fp8_q_stack
    is_gdn, has_ple = tuple(bool(x) for x in sc.is_gdn), tuple(bool(x) for x in sc.has_ple)
    g_sl, q_sl, p_sl = tuple(int(x) for x in sc.g_slots), tuple(int(x) for x in sc.q_slots), tuple(int(x) for x in sc.p_slots)
    _strip = lambda sp: P(*tuple(sp)[1:]) if len(tuple(sp)) > 1 else P()
    c_sp = tuple(_strip(s) for s in sc.c_specs)
    g_sp = tuple(_strip(s) for s in sc.g_specs)
    q_sp = tuple(_strip(s) for s in sc.q_specs)
    p_sp = tuple(_strip(s) for s in sc.p_specs)
    f8c_sp = tuple(_strip(s) for s in sc.fp8_c_specs)
    f8g_sp = tuple(_strip(s) for s in sc.fp8_g_specs)
    f8q_sp = tuple(_strip(s) for s in sc.fp8_q_specs)
    lw_all, lsp_all = [], []
    for idx in range(len(is_gdn)):
        wc, wf8c = tuple(a[idx] for a in cst), tuple(a[idx] for a in f8c)
        if is_gdn[idx]:
            gs = g_sl[idx]
            wa, wa_sp, wf8a, wf8a_sp = tuple(a[gs] for a in gst), g_sp, tuple(a[gs] for a in f8g), f8g_sp
        else:
            qs = q_sl[idx]
            wa, wa_sp, wf8a, wf8a_sp = tuple(a[qs] for a in qst), q_sp, tuple(a[qs] for a in f8q), f8q_sp
        wp, wp_sp = (tuple(a[p_sl[idx]] for a in pst), p_sp) if has_ple[idx] else ((), ())
        lw_all.append((wc, wa, wp, wf8c, wf8a))
        lsp_all.append((c_sp, wa_sp, wp_sp, f8c_sp, wf8a_sp))
    return tuple(lw_all), tuple(lsp_all)


__all__ = [
    "DeviceLeafPlan", "DeviceLeafSegmentWeights", "PleLayerWeights", "QsaIndexerWeights", "QsaLayerWeights",
    "Qwen38DeviceWeights", "SpmdScanWeightsPack", "_slice_per_layer_scan_weights",
    "build_spmd_scan_weights", "device_leaf_plan", "flatten_segment_layer", "load_qwen38_device_weights",
    "make_dense_bound", "quantize_2d_fp8", "reblock_moe_shard_to_per_channel", "segment_pool_order",
    "share_scan_cache_for_prefill", "share_scan_cache_for_rs", "try_clone_qwen38_peer", "validate_scan_build_layers",
]
