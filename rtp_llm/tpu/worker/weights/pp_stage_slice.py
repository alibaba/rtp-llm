# -*- coding: utf-8 -*-
"""Shared pipeline-parallel (PP2) stage selection, layer-range slicing, and ownership filters."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "StageSelection", "LayerSlicePlan", "resolve_stage_config", "resolve_pp_stage",
    "stage_layer_device", "assign_stage_layer_devices", "select_stage_devices",
    "has_pp_or_stream", "layer_in_scope", "filter_stage_tensor_names",
    "build_stage_layer_view",
]

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_NORM_NAMES = frozenset({"model.norm.weight", "model.language_model.norm.weight", "norm.weight"})
_LM_HEAD_PREFIXES = ("lm_head.", "head.")


@dataclass(frozen=True)
class StageSelection:
    layer_start: int
    layer_end: int
    is_first_stage: bool = True
    is_last_stage: bool = True
    pp_size: Optional[int] = None
    pp_rank: Optional[int] = None

    @property
    def num_stage_layers(self) -> int:
        return max(0, self.layer_end - self.layer_start)

    def loaded_layers(self) -> List[int]:
        return list(range(self.layer_start, self.layer_end))

    def owns_layer(self, layer_id: int) -> bool:
        return self.layer_start <= int(layer_id) < self.layer_end

    def includes_tensor(
        self,
        name: str,
        *,
        include_mtp: Optional[bool] = None,
        keep_embed_for_tied: bool = False,
        include_lm_head: bool = True,
    ) -> bool:
        if name.startswith("mtp.") or ".nextn." in name:
            return self.is_last_stage if include_mtp is None else bool(include_mtp)
        if (m := _LAYER_RE.search(name)) is not None:
            return self.layer_start <= int(m.group(1)) < self.layer_end
        if "embed_tokens" in name or name == "embed.weight":
            return self.is_first_stage or keep_embed_for_tied
        if name.startswith(_LM_HEAD_PREFIXES):
            return self.is_last_stage and bool(include_lm_head)
        if ".norm." in name or name in _NORM_NAMES:
            return self.is_last_stage
        return True

    def summary(self) -> Dict[str, Any]:
        return {
            "layer_start": self.layer_start,
            "layer_end": self.layer_end,
            "num_stage_layers": self.num_stage_layers,
            "is_first_stage": self.is_first_stage,
            "is_last_stage": self.is_last_stage,
            "pp_size": self.pp_size,
            "pp_rank": self.pp_rank,
        }


@dataclass(frozen=True)
class LayerSlicePlan:
    layers: Tuple[int, ...]
    names: Tuple[str, ...]
    fp32_exceptions: Tuple[str, ...] = ()
    skipped_mtp: Tuple[str, ...] = ()
    skipped_lm_head: Tuple[str, ...] = ()

    def summary(self) -> Dict[str, Any]:
        return {
            "layers": list(self.layers),
            "tensors": len(self.names),
            "fp32_exceptions": len(self.fp32_exceptions),
            "skipped_mtp": len(self.skipped_mtp),
            "skipped_lm_head": len(self.skipped_lm_head),
        }


def resolve_stage_config(cfg: Mapping[str, Any], num_hidden_layers: int) -> StageSelection:
    total, raw_range = int(num_hidden_layers), cfg.get("layer_range")
    if raw_range is None:
        start, end = 0, total
    else:
        if type(raw_range) in (str, bytes) or len(raw_range) != 2:
            raise ValueError(f"layer_range must be a 2-element [start, end), got {raw_range!r}")
        start, end = int(raw_range[0]), int(raw_range[1])
        if start < 0 or end > total or start >= end:
            raise ValueError(f"layer_range [{start}, {end}) out of bounds [0, {total})")
    raw_pp, raw_rank = cfg.get("pp_size"), cfg.get("pp_rank")
    return StageSelection(
        start,
        end,
        bool(cfg.get("is_first_stage", True)),
        bool(cfg.get("is_last_stage", True)),
        None if raw_pp is None else int(raw_pp),
        None if raw_rank is None else int(raw_rank),
    )


def resolve_pp_stage(
    cfg: Mapping[str, Any], num_hidden_layers: int, *, respect_hack_layer_num: bool = False
) -> StageSelection:
    total = int(num_hidden_layers)
    if respect_hack_layer_num and cfg.get("layer_range") is None and (hack_n := int(cfg.get("hack_layer_num") or 0)) > 0:
        total = min(total, hack_n)
    if cfg.get("layer_range") is not None:
        return resolve_stage_config(cfg, total)
    pp, rank = int(cfg.get("pp_size", 1) or 1), int(cfg.get("pp_rank", 0) or 0)
    if pp <= 1:
        return resolve_stage_config(cfg, total)
    if not 0 <= rank < pp:
        raise ValueError(f"pp_rank={rank} out of bounds for pp_size={pp}")
    if total < pp:
        raise ValueError(f"num_hidden_layers={total} < pp_size={pp}")
    base, rem = divmod(total, pp)
    start = rank * base + min(rank, rem)
    return StageSelection(
        start,
        start + base + (1 if rank < rem else 0),
        bool(cfg.get("is_first_stage", rank == 0)),
        bool(cfg.get("is_last_stage", rank == pp - 1)),
        pp,
        rank,
    )


def stage_layer_device(layer_idx: int, layer_start: int, devices: Sequence[Any]) -> Any:
    if not devices:
        raise ValueError("devices sequence must be non-empty")
    return devices[(int(layer_idx) - int(layer_start)) % len(devices)]


def assign_stage_layer_devices(layers: Sequence[int], layer_start: int, devices: Sequence[Any]) -> Dict[int, Any]:
    return {int(lid): stage_layer_device(int(lid), layer_start, devices) for lid in layers}


def select_stage_devices(
    mode_cfg: Any,
    devices: Optional[Sequence[Any]] = None,
    cfg_map: Optional[Mapping[str, Any]] = None,
    *,
    require_tpu_ring: bool = True,
) -> List[Any]:
    from rtp_llm.tpu.worker.runtime import spmd_mesh as sp
    from rtp_llm.tpu.worker.weights.spec_bind import require_worker_jax

    avail = list(devices) if devices is not None else sp.select_worker_devices(require_worker_jax()[0].devices(), cfg_map)
    need, pp, rank = max(1, int(mode_cfg.stage_devices_count)), max(1, int(mode_cfg.pp_size)), int(mode_cfg.pp_rank)
    has_idx = bool(cfg_map and cfg_map.get("device_indices") is not None)
    if pp > 1 and len(avail) >= pp * need and len(avail) % pp == 0:
        out = list(sp.slice_stage_devices(avail, pp_size=pp, pp_rank=rank)[:need])
    elif len(avail) < need:
        raise RuntimeError(f"PP stage pp_rank={rank} requires {need} devices, only {len(avail)} visible")
    elif not has_idx and need == 1 and cfg_map and cfg_map.get("device_index") is not None:
        d_idx = int(cfg_map["device_index"])
        if not 0 <= d_idx < len(avail):
            raise ValueError(f"device_index={d_idx} out of range [0, {len(avail)})")
        out = [avail[d_idx]]
    else:
        out = list(avail[:need])
    if require_tpu_ring and not has_idx and len(out) > 1 and (pp == 1 or len(out) % 8 == 0):
        on_tpu = True
        if devices is not None:
            try:
                on_tpu = require_worker_jax()[0].default_backend() == "tpu"
            except RuntimeError:
                on_tpu = False
        if on_tpu:
            return list(sp.order_tpu_ring_devices(out, pp_size=1))
    return out


def has_pp_or_stream(cfg: Mapping[str, Any], *, model_id: Optional[str] = None) -> bool:
    if (
        cfg.get("layer_range") is not None
        or cfg.get("is_first_stage") is False
        or cfg.get("is_last_stage") is False
        or bool(cfg.get("stage_device_rotate"))
    ):
        return True
    if type(cfg.get("pp_size")) is int and int(cfg["pp_size"]) > 1:
        return True
    from rtp_llm.tpu.worker.weights import remote_cache as rcache

    return rcache.manifest_configured(cfg, model_id=model_id)


def layer_in_scope(name: str, selected_layers: Sequence[int], *, layer_re: Any = None) -> bool:
    m = (_LAYER_RE if layer_re is None else layer_re).search(name)
    return m is None or int(m.group(1)) in selected_layers


def filter_stage_tensor_names(
    names: Iterable[str],
    stage: StageSelection,
    *,
    include_mtp: Optional[bool] = None,
    keep_embed_for_tied: bool = False,
    include_lm_head: bool = True,
) -> List[str]:
    return [
        n
        for n in names
        if stage.includes_tensor(
            n, include_mtp=include_mtp, keep_embed_for_tied=keep_embed_for_tied, include_lm_head=include_lm_head
        )
    ]


def build_stage_layer_view(
    stage: StageSelection,
    *,
    full_layers: Sequence[int] = (),
    dense_layers: Sequence[int] = (),
    moe_layers: Sequence[int] = (),
) -> Dict[str, Tuple[int, ...]]:
    owned = tuple(stage.loaded_layers())
    keep = set(owned)
    return {
        "backbone": owned,
        "full": tuple(int(l) for l in full_layers if int(l) in keep),
        "dense": tuple(int(l) for l in dense_layers if int(l) in keep),
        "moe": tuple(int(l) for l in moe_layers if int(l) in keep),
    }
