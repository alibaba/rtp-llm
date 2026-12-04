# -*- coding: utf-8 -*-
"""Unified SPMD mesh, ring ordering, sharding, collectives, and CP attention primitives (lazy JAX)."""

from __future__ import annotations

import dataclasses
import math
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

__all__ = [
    "AXIS_CP", "AXIS_DP", "AXIS_PP", "AXIS_TP", "DECODE_MODES", "KV_LAYOUTS", "KV_LAYOUT_HEAD_SHARDED",
    "KV_LAYOUT_PAGE_SHARDED", "KV_LAYOUT_REPLICATED", "KV_LAYOUT_ROTATE", "KV_LAYOUT_SINGLE", "PREFILL_MODES",
    "ParallelConfigError", "ParallelModeConfig", "all_stage_device_slices", "assemble_global_array_from_local_map",
    "build_decode_mesh", "build_model_sharding_specs", "build_prefill_mesh", "build_stage_mesh",
    "cp_allgather_attention_local", "cp_causal_attention", "cp_inv_perm", "cp_pad_len", "cp_ring_attention_local",
    "cp_shard_sequence", "cp_unshard_sequence", "cp_zigzag_perm", "device_id", "device_ids", "dp_kv_rank_for_slot",
    "ensure_local_device", "ep_moe_allgather_psum_scatter", "is_fully_addressable", "is_sharding_fully_addressable",
    "is_sharding_target", "make_sharding", "merge_attn_states_jax", "order_tpu_ring_devices", "place_replicated",
    "put_host_array_to_global_sharding", "put_replicated_for_array", "put_to_target", "resolve_dp_seq_ranks",
    "resolve_parallel_mode", "select_worker_devices", "shard_array", "shard_map_compat", "slice_stage_devices",
    "to_host_np", "tp_row_allreduce", "tp_row_reduce_scatter", "ulysses_head_to_seq", "ulysses_seq_to_head",
    "validate_kv_transition", "zero_array_preserving_sharding", "zero_copy_mesh_alias",
]

AXIS_PP, AXIS_CP, AXIS_DP, AXIS_TP = "pp", "cp", "dp", "tp"
PREFILL_MODES = ("single", "rotate", "tp", "tp_ep", "cp", "cp_ep", "cp_tp", "cp_tp_ep")
DECODE_MODES = ("single", "rotate", "tp", "tp_ep", "dp", "dp_ep", "dp_tp", "dp_tp_ep")
KV_LAYOUT_SINGLE, KV_LAYOUT_ROTATE, KV_LAYOUT_HEAD_SHARDED, KV_LAYOUT_PAGE_SHARDED, KV_LAYOUT_REPLICATED = (
    "single", "rotate", "head_sharded", "page_sharded", "replicated",
)
KV_LAYOUTS = (KV_LAYOUT_SINGLE, KV_LAYOUT_ROTATE, KV_LAYOUT_HEAD_SHARDED, KV_LAYOUT_PAGE_SHARDED, KV_LAYOUT_REPLICATED)
_DENSE_MAP = {"tp_ep": "tp", "cp_ep": "cp", "cp_tp_ep": "cp_tp", "dp_ep": "dp", "dp_tp_ep": "dp_tp"}
_DP_LIKE = frozenset({"cp", "cp_ep", "cp_tp", "cp_tp_ep", "dp", "dp_ep", "dp_tp", "dp_tp_ep"})
_EP_MODES = frozenset({"tp_ep", "cp_ep", "cp_tp_ep", "dp_ep", "dp_tp_ep"})


class ParallelConfigError(ValueError): pass


def _is_host_array(arr: Any) -> bool: return type(arr).__module__ in ("builtins", "numpy")
def is_sharding_target(obj: Any) -> bool: return obj is not None and any(cls.__name__.endswith("Sharding") for cls in type(obj).__mro__)
def _is_named_sharding(sh: Any) -> bool: return sh is not None and any("NamedSharding" in cls.__name__ for cls in type(sh).__mro__)
def is_sharding_fully_addressable(sh: Any) -> bool: return True if sh is None else len(sh.addressable_devices) >= len(sh.device_set)


def _int_opt(cfg: Mapping[str, Any], key: str, min_val: int = 1, default: Optional[int] = None) -> Optional[int]:
    if key not in cfg or cfg[key] is None:
        return default
    raw = cfg[key]
    if type(raw) is not int or raw < min_val:
        raise ParallelConfigError(f"{key} must be int >= {min_val}, got {raw!r}")
    return raw


def _norm_mode(raw: Any, valid: Tuple[str, ...], key: str) -> Optional[str]:
    if raw is None:
        return None
    if type(raw) is not str or not raw.strip():
        raise ParallelConfigError(f"{key} must be non-empty str in {valid}, got {raw!r}")
    val = raw.strip().lower()
    if val == "auto":
        return None
    if val not in valid:
        raise ParallelConfigError(f"{key}={raw!r} invalid; expected one of {valid}")
    return val


@dataclasses.dataclass(frozen=True)
class ParallelModeConfig:
    prefill_mode: str
    decode_mode: str
    requested_prefill_mode: str
    requested_decode_mode: str
    pp_size: int
    pp_rank: int
    stage_devices_count: int
    prefill_cp_size: int
    prefill_tp_size: int
    prefill_ep_size: int
    decode_dp_size: int
    decode_tp_size: int
    decode_ep_size: int
    is_moe: bool
    kv_layout: str
    legacy_source: str

    @property
    def uses_cp(self) -> bool: return self.prefill_cp_size > 1
    @property
    def uses_dp(self) -> bool: return self.decode_dp_size > 1
    @property
    def uses_ep_prefill(self) -> bool: return self.prefill_ep_size > 1
    @property
    def uses_ep_decode(self) -> bool: return self.decode_ep_size > 1
    @property
    def prefill_mesh_shape(self) -> Tuple[int, int]: return (self.prefill_cp_size, self.prefill_tp_size)
    @property
    def prefill_mesh_axes(self) -> Tuple[str, str]: return (AXIS_CP, AXIS_TP)
    @property
    def decode_mesh_shape(self) -> Tuple[int, int]: return (self.decode_dp_size, self.decode_tp_size)
    @property
    def decode_mesh_axes(self) -> Tuple[str, str]: return (AXIS_DP, AXIS_TP)
    @property
    def ep_axis_for_prefill(self) -> Union[str, Tuple[str, str]]:
        return (AXIS_CP, AXIS_TP) if (self.prefill_cp_size > 1 and self.prefill_tp_size > 1) else (AXIS_CP if self.prefill_cp_size > 1 else AXIS_TP)
    @property
    def ep_axis_for_decode(self) -> Union[str, Tuple[str, str]]:
        return (AXIS_DP, AXIS_TP) if (self.decode_dp_size > 1 and self.decode_tp_size > 1) else (AXIS_DP if self.decode_dp_size > 1 else AXIS_TP)

    def summary(self) -> Dict[str, Any]:
        return {
            "prefill_parallel_mode": self.prefill_mode, "decode_parallel_mode": self.decode_mode,
            "pp_size": self.pp_size, "pp_rank": self.pp_rank, "stage_devices_count": self.stage_devices_count,
            "cp_size": self.prefill_cp_size, "dp_size": self.decode_dp_size,
            "tp_size": self.decode_tp_size if self.decode_tp_size > 1 else self.prefill_tp_size,
            "ep_size": max(self.prefill_ep_size, self.decode_ep_size), "kv_pool_layout": self.kv_layout,
            "legacy_source": self.legacy_source,
        }


def validate_kv_transition(
    prefill_mode: str, decode_mode: str, prefill_tp_size: int, decode_tp_size: int, kv_layout: str = "auto"
) -> str:
    if kv_layout not in ("auto",) + KV_LAYOUTS:
        raise ParallelConfigError(f"kv_pool_layout={kv_layout!r} invalid; expected {('auto',) + KV_LAYOUTS}")
    p_dp, d_dp = prefill_mode in _DP_LIKE, decode_mode in _DP_LIKE
    if kv_layout != "auto":
        resolved = kv_layout
    elif p_dp or d_dp:
        resolved = KV_LAYOUT_PAGE_SHARDED
    elif "rotate" in (prefill_mode, decode_mode):
        resolved = KV_LAYOUT_ROTATE
    elif prefill_tp_size > 1 or decode_tp_size > 1:
        resolved = KV_LAYOUT_HEAD_SHARDED
    else:
        resolved = KV_LAYOUT_SINGLE
    if resolved == KV_LAYOUT_ROTATE and (p_dp or d_dp):
        raise ParallelConfigError(f"Incompatible KV layout {resolved!r} for {prefill_mode} -> {decode_mode}")
    if (resolved == KV_LAYOUT_HEAD_SHARDED or (prefill_mode != "single" and decode_mode != "single" and resolved != KV_LAYOUT_ROTATE)) and prefill_tp_size != decode_tp_size:
        raise ParallelConfigError(f"{resolved} KV requires matching tp_size ({prefill_tp_size} != {decode_tp_size})")
    return resolved


def _resolve_stage_dims(
    mode: str, primary_name: str, primary_cfg: Optional[int], tp_cfg: Optional[int],
    legacy_tp: Optional[int], ep_cfg: Optional[int], stage_vis: Optional[int],
) -> Tuple[int, int, int]:
    def _infer(other: int) -> int:
        if ep_cfg and ep_cfg > 1 and ep_cfg % max(1, other) == 0:
            return max(2, ep_cfg // max(1, other))
        vis_n = stage_vis if stage_vis is not None else 8
        return max(2, vis_n // max(1, other))

    if mode in ("single", "rotate"):
        p_sz, tp_sz = 1, 1
    elif mode in ("tp", "tp_ep"):
        p_sz, tp_sz = 1, (tp_cfg or legacy_tp or _infer(1))
        if tp_sz < 2:
            raise ParallelConfigError(f"mode={mode!r} requires tp_size >= 2, got {tp_sz}")
    elif mode in ("cp", "cp_ep", "dp", "dp_ep"):
        tp_sz, p_sz = 1, (primary_cfg if primary_cfg is not None else (legacy_tp or _infer(1)))
        if p_sz < 2:
            raise ParallelConfigError(f"mode={mode!r} requires {primary_name}_size >= 2, got {p_sz}")
    else:
        tp_sz = tp_cfg or 2
        p_sz = primary_cfg if primary_cfg is not None else _infer(tp_sz)
        if p_sz < 2 or tp_sz < 2:
            raise ParallelConfigError(f"mode={mode!r} requires {primary_name}_size>=2 and tp_size>=2, got ({p_sz}, {tp_sz})")
    return p_sz, tp_sz, ((p_sz * tp_sz) if mode in _EP_MODES else 1)


def resolve_parallel_mode(
    cfg_map: Optional[Mapping[str, Any]], *, is_moe: bool = True, supports_pp: bool = True,
    v7x_logical_per_chip: int = 2, visible_devices: Optional[int] = None,
) -> ParallelModeConfig:
    cfg = cfg_map or {}
    pp_size, pp_rank = _int_opt(cfg, "pp_size", 1, 1) or 1, _int_opt(cfg, "pp_rank", 0, 0) or 0
    if pp_size > 1 and not supports_pp:
        raise ParallelConfigError(f"pp_size={pp_size} unsupported for this model line")
    if pp_rank >= pp_size:
        raise ParallelConfigError(f"pp_rank={pp_rank} out of bounds for pp_size={pp_size}")
    eff_visible = visible_devices
    if eff_visible is None:
        jax_mod = sys.modules["jax"] if "jax" in sys.modules else None
        if jax_mod is not None:
            devs = jax_mod.devices()
            if len(devs) > 0:
                eff_visible = len(devs)
        if eff_visible is None and "jax_local_device_ids" in cfg and cfg["jax_local_device_ids"]:
            raw_ids = str(cfg["jax_local_device_ids"]).split(",")
            eff_visible = sum(1 for item in raw_ids if item.strip())
    stage_vis = None
    if eff_visible is not None:
        if int(eff_visible) < pp_size or int(eff_visible) % pp_size != 0:
            raise ParallelConfigError(f"visible_devices={eff_visible} not divisible by pp_size={pp_size}")
        stage_vis = int(eff_visible) // pp_size
    exp_pre = _norm_mode(cfg["prefill_parallel_mode"] if "prefill_parallel_mode" in cfg else None, PREFILL_MODES, "prefill_parallel_mode")
    exp_dec = _norm_mode(cfg["decode_parallel_mode"] if "decode_parallel_mode" in cfg else None, DECODE_MODES, "decode_parallel_mode")
    rotate_on, raw_mesh4 = bool(cfg["stage_device_rotate"] if "stage_device_rotate" in cfg else False), (cfg["glm53_mesh4"] if "glm53_mesh4" in cfg else None)
    mesh4_ranks = 4 * v7x_logical_per_chip if raw_mesh4 is True else (raw_mesh4 * v7x_logical_per_chip if type(raw_mesh4) is int and raw_mesh4 >= 2 else 0)
    raw_spmd_tp = _int_opt(cfg, "spmd_tp", 0, 0) or 0
    spmd_tp = 0 if raw_spmd_tp <= 1 else raw_spmd_tp
    raw_rs = cfg["segment_rs"] if "segment_rs" in cfg else None
    rs_n = (_int_opt(cfg, "segment_rs_n") or stage_vis or 8) if raw_rs is True else (raw_rs if type(raw_rs) is int and raw_rs >= 2 else 0)
    rs_ep, tp_cfg = bool(cfg["segment_rs_ep"] if "segment_rs_ep" in cfg else False), _int_opt(cfg, "tp_size")
    cp_cfg, dp_cfg, ep_cfg = (_int_opt(cfg, "cp_size") or _int_opt(cfg, "prefill_cp_size")), _int_opt(cfg, "dp_size"), _int_opt(cfg, "ep_size")
    ep_auto = ep_cfg is None or ep_cfg == 0 or ep_cfg > 1
    legacy_source = "explicit" if (exp_pre or exp_dec) else "single"
    if rotate_on:
        base_mode, base_src = "rotate", "stage_device_rotate"
    elif mesh4_ranks >= 2:
        base_mode, base_src = "tp_ep", "glm53_mesh4"
    elif spmd_tp >= 2:
        base_mode, base_src = ("tp_ep" if is_moe else "tp"), "spmd_tp"
    elif tp_cfg and tp_cfg > 1:
        base_mode, base_src = ("tp_ep" if (is_moe and ep_auto) else "tp"), "tp_size"
    else:
        base_mode, base_src = "single", "single"
    if exp_pre is not None:
        req_pre = exp_pre
    elif base_src != "single":
        req_pre, legacy_source = base_mode, base_src
    else:
        req_pre = ("cp_ep" if is_moe else "cp") if (cp_cfg and cp_cfg > 1) else "single"
    if exp_dec is not None:
        req_dec = exp_dec
    elif rs_n >= 2:
        req_dec = "dp_ep" if (is_moe and rs_ep) else "dp"
        if legacy_source == "single":
            legacy_source = "segment_rs"
    elif base_src != "single":
        req_dec = base_mode
        if legacy_source == "single":
            legacy_source = base_src
    else:
        req_dec = ("dp_ep" if is_moe else "dp") if (dp_cfg and dp_cfg > 1) else "single"
    eff_pre = req_pre if is_moe else (_DENSE_MAP[req_pre] if req_pre in _DENSE_MAP else req_pre)
    eff_dec = req_dec if is_moe else (_DENSE_MAP[req_dec] if req_dec in _DENSE_MAP else req_dec)
    legacy_tp = mesh4_ranks or (spmd_tp if spmd_tp >= 2 else None)
    p_cp, p_tp, p_ep = _resolve_stage_dims(eff_pre, "cp", cp_cfg, tp_cfg, legacy_tp, ep_cfg, stage_vis)
    d_dp, d_tp, d_ep = _resolve_stage_dims(eff_dec, "dp", dp_cfg, tp_cfg, (rs_n if rs_n >= 2 else legacy_tp), ep_cfg, stage_vis)
    need_stage = max(p_cp * p_tp, d_dp * d_tp, _int_opt(cfg, "stage_device_count", 1, 1) or 1)
    if stage_vis is not None and need_stage > stage_vis:
        raise ParallelConfigError(f"Stage requires {need_stage} devices > visible {stage_vis}")
    kv_layout = validate_kv_transition(eff_pre, eff_dec, p_tp, d_tp, kv_layout=str((cfg["kv_pool_layout"] if "kv_pool_layout" in cfg else None) or "auto").strip().lower())
    return ParallelModeConfig(eff_pre, eff_dec, req_pre, req_dec, pp_size, pp_rank, stage_vis if stage_vis is not None else need_stage, p_cp, p_tp, p_ep, d_dp, d_tp, d_ep, bool(is_moe), kv_layout, legacy_source)


def device_id(dev: Any, default: int = 0) -> int: return int(default) if dev is None else int(dev.id)
def device_ids(devs: Sequence[Any]) -> Tuple[int, ...]: return tuple(device_id(d, i) for i, d in enumerate(devs))


def slice_stage_devices(devices: Sequence[Any], pp_size: int = 1, pp_rank: int = 0) -> List[Any]:
    pp, rank, devs = int(pp_size), int(pp_rank), list(devices)
    if pp < 1 or not 0 <= rank < pp:
        raise ParallelConfigError(f"Invalid pp_rank={rank} for pp_size={pp}")
    if len(devs) < pp or len(devs) % pp != 0:
        raise ParallelConfigError(f"len(devices)={len(devs)} not divisible by pp_size={pp}")
    w = len(devs) // pp
    return devs[rank * w : (rank + 1) * w]


def all_stage_device_slices(devices: Sequence[Any], pp_size: int = 1) -> List[List[Any]]:
    return [slice_stage_devices(devices, pp_size=pp_size, pp_rank=r) for r in range(int(pp_size))]


def _is_tpu_device(device: Any) -> bool: return device.platform == "tpu"
def _device_process_index(device: Any) -> int: return int(device.process_index)


def _canonical_device_key(device: Any) -> Tuple[int, Tuple[int, ...], int, int]:
    return (_device_process_index(device), tuple(int(c) for c in device.coords), int(device.core_on_chip), device_id(device, 0))


def order_tpu_ring_devices(devices: Sequence[Any], *, pp_size: int = 1) -> List[Any]:
    devs, pp = list(devices), max(1, int(pp_size))
    if len(devs) <= 1 or not all(_is_tpu_device(d) for d in devs):
        return devs
    try:
        from jax.experimental import mesh_utils
    except Exception:  # noqa: BLE001
        mesh_utils = None
    width, ordered = (len(devs) // pp if (pp > 1 and len(devs) % pp == 0) else len(devs)), []
    for off in range(0, len(devs), width):
        sl_canon = sorted(devs[off : off + width], key=_canonical_device_key)
        chosen = sl_canon
        if mesh_utils is not None:
            for split in (False, True):
                try:
                    cand = mesh_utils.create_device_mesh((len(sl_canon),), devices=sl_canon, allow_split_physical_axes=split).reshape(-1).tolist()
                    if len(cand) == len(sl_canon) and {id(d) for d in cand} == {id(d) for d in sl_canon}:
                        chosen = cand
                        break
                except Exception:  # noqa: BLE001
                    continue
        ordered.extend(chosen)
    return ordered


def select_worker_devices(devices: Sequence[Any], cfg_map: Optional[Mapping[str, Any]] = None) -> List[Any]:
    devs, raw = list(devices), (None if (cfg_map is None or "device_indices" not in cfg_map) else cfg_map["device_indices"])
    if raw is None:
        return devs
    if type(raw) not in (list, tuple) or not raw:
        raise ParallelConfigError(f"device_indices must be non-empty list/tuple, got {raw!r}")
    out, seen = [], set()
    for v in raw:
        if type(v) is not int or not 0 <= v < len(devs) or v in seen:
            raise ParallelConfigError(f"device_indices entry {v!r} invalid or duplicate")
        seen.add(v)
        out.append(devs[v])
    return out


def build_stage_mesh(
    devices: Sequence[Any], shape: Sequence[int], axis_names: Sequence[str], *,
    pp_size: int = 1, pp_rank: int = 0, ring_order: bool = True,
) -> Any:
    import numpy as np
    from jax.sharding import Mesh
    stage_devs = slice_stage_devices(devices, pp_size=pp_size, pp_rank=pp_rank)
    if ring_order:
        stage_devs = order_tpu_ring_devices(stage_devs, pp_size=1)
    need = math.prod(int(s) for s in shape)
    if need > len(stage_devs):
        raise ParallelConfigError(f"Mesh shape {tuple(shape)} needs {need} devices, stage has {len(stage_devs)}")
    selected = stage_devs
    if need < len(stage_devs):
        by_proc: Dict[int, List[Any]] = {}
        for dev in stage_devs:
            by_proc.setdefault(_device_process_index(dev), []).append(dev)
        num_procs = len(by_proc)
        if num_procs > 1:
            if need % num_procs != 0:
                raise ParallelConfigError(f"Multi-host mesh shape {tuple(shape)} (need={need}) not divisible across {num_procs} processes")
            per_proc, selected = need // num_procs, []
            for p_idx in sorted(by_proc):
                p_devs = by_proc[p_idx]
                if len(p_devs) < per_proc:
                    raise ParallelConfigError(f"Process {p_idx} has {len(p_devs)} devices, needs {per_proc} for mesh {tuple(shape)}")
                selected.extend(p_devs[:per_proc])
            if ring_order:
                selected = order_tpu_ring_devices(selected, pp_size=1)
        else:
            selected = stage_devs[:need]
    return Mesh(np.asarray(selected, dtype=object).reshape(tuple(int(s) for s in shape)), tuple(axis_names))


def _build_mode_mesh(mode_cfg: ParallelModeConfig, shape: Tuple[int, int], axes: Tuple[str, str], devices: Optional[Sequence[Any]]) -> Any:
    import jax
    return build_stage_mesh(list(devices) if devices is not None else list(jax.devices()), shape, axes, pp_size=mode_cfg.pp_size, pp_rank=mode_cfg.pp_rank)


def build_prefill_mesh(mode_cfg: ParallelModeConfig, devices: Optional[Sequence[Any]] = None) -> Any:
    return _build_mode_mesh(mode_cfg, mode_cfg.prefill_mesh_shape, mode_cfg.prefill_mesh_axes, devices)


def build_decode_mesh(mode_cfg: ParallelModeConfig, devices: Optional[Sequence[Any]] = None) -> Any:
    return _build_mode_mesh(mode_cfg, mode_cfg.decode_mesh_shape, mode_cfg.decode_mesh_axes, devices)


def make_sharding(mesh: Any, spec: Sequence[Optional[Union[str, Tuple[str, ...]]]]) -> Any:
    import jax
    return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*spec))


def is_fully_addressable(arr: Any) -> bool:
    """Return True if ``arr`` resides solely on local addressable devices (or is NumPy)."""
    return True if _is_host_array(arr) else bool(arr.is_fully_addressable)


def ensure_local_device(jax_mod: Any, dev: Any) -> Any:
    """Return an addressable local device, mapping remote devices onto ``local_devices``."""
    if dev is None:
        return None
    if jax_mod is None:
        import jax as jax_mod
    local_devs = list(jax_mod.local_devices())
    if not local_devs:
        return dev
    if type(local_devs[0]).__module__.startswith(("jaxlib", "jax")) and not type(dev).__module__.startswith(("jaxlib", "jax")):
        return dev
    dev_id = int(dev.id)
    for ld in local_devs:
        if ld == dev:
            return dev
        if int(ld.id) == dev_id:
            return ld
    return local_devs[dev_id % len(local_devs)]


def to_host_np(jax_mod: Any, arr: Any, *, dtype: Any = None, copy: bool = False) -> Any:
    """Convert a NumPy or (possibly multi-host) JAX array safely to a host ``np.ndarray``."""
    import numpy as np
    if type(arr) is np.ndarray:
        out = arr if dtype is None else np.asarray(arr, dtype=dtype)
        return np.array(out, copy=True) if copy else out
    if not is_fully_addressable(arr):
        sh = arr.sharding if "sharding" in dir(arr) else None
        if sh is not None and "is_fully_replicated" in dir(sh) and sh.is_fully_replicated and arr.addressable_shards:
            arr = arr.addressable_data(0)
        else:
            if jax_mod is None:
                import jax as jax_mod
            gathered = jax_mod.experimental.multihost_utils.process_allgather(arr, tiled=True)
            out = np.asarray(gathered, dtype=dtype) if dtype is not None else np.asarray(gathered)
            return np.array(out, copy=True) if copy else out
    if jax_mod is not None:
        arr = jax_mod.device_get(arr)
    out = np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)
    return np.array(out, copy=True) if copy else out


def put_host_array_to_global_sharding(
    jax_mod: Any, host_arr: Any, global_shape: Sequence[int], sharding: Any, *, dtype: Any = None
) -> Any:
    """Place a replicated/sharded host or single-device array onto ``sharding`` using only local addressable devices."""
    shape_t, addr_devs = tuple(int(x) for x in global_shape), list(sharding.addressable_devices)
    is_repl = _is_named_sharding(sharding) and all(p is None for p in sharding.spec)
    if not _is_host_array(host_arr):
        cur_sh, cur_shards = host_arr.sharding, host_arr.addressable_shards
        if cur_sh is not None and addr_devs and cur_shards is not None and len(cur_sh.device_set) == len(sharding.device_set) and len(cur_shards) == len(addr_devs):
            if cur_sh == sharding and (dtype is None or host_arr.dtype == dtype):
                return host_arr
            placed = jax_mod.device_put(host_arr, sharding)
            return placed.astype(dtype) if (dtype is not None and placed.dtype != dtype) else placed
        if is_repl and addr_devs:
            src_buf = src_dev = None
            if "devices" in dir(host_arr):
                devs = list(host_arr.devices())
                if len(devs) == 1:
                    src_dev, src_buf = devs[0], host_arr
            if src_buf is None and cur_shards:
                s0 = cur_shards[0]
                if tuple(int(d) for d in s0.data.shape) == shape_t:
                    src_dev, src_buf = s0.device, s0.data
            if src_buf is None and "device" in dir(host_arr) and host_arr.device is not None:
                src_dev, src_buf = host_arr.device, host_arr
            if src_buf is not None:
                if dtype is not None and src_buf.dtype != dtype:
                    src_buf = src_buf.astype(dtype)
                return jax_mod.make_array_from_single_device_arrays(
                    shape_t, sharding, [src_buf if d == src_dev else jax_mod.device_put(src_buf, d) for d in addr_devs]
                )
    if is_repl and addr_devs:
        import numpy as np

        base = np.asarray(host_arr)
        if dtype is not None and base.dtype != dtype:
            try:
                base = np.asarray(base, dtype=dtype)
            except (TypeError, ValueError):
                pass
        per_dev: List[Any] = []
        for dev in addr_devs:
            buf = jax_mod.device_put(base, dev)
            if dtype is not None and buf.dtype != dtype:
                buf = buf.astype(dtype)
            per_dev.append(buf)
        return jax_mod.make_array_from_single_device_arrays(shape_t, sharding, per_dev)
    idx_map = sharding.addressable_devices_indices_map(shape_t)
    per_dev: List[Any] = []
    for dev in addr_devs:
        piece = host_arr[idx_map[dev]]
        if dtype is not None and piece.dtype != dtype:
            piece = piece.astype(dtype)
        buf = jax_mod.device_put(piece, dev)
        if dtype is not None and buf.dtype != dtype:
            buf = buf.astype(dtype)
        per_dev.append(buf)
    return jax_mod.make_array_from_single_device_arrays(shape_t, sharding, per_dev)


def place_replicated(jax_mod: Any, host_arr: Any, mesh: Any, *, dtype: Any = None) -> Any:
    """Place ``host_arr`` replicated across ``mesh`` using only local addressable devices."""
    import numpy as np
    if jax_mod is None:
        import jax as jax_mod
    if mesh is None:
        return put_to_target(jax_mod, host_arr, None, dtype=dtype)
    repl_sh = jax_mod.sharding.NamedSharding(mesh, jax_mod.sharding.PartitionSpec())
    return put_host_array_to_global_sharding(jax_mod, host_arr, np.shape(host_arr), repl_sh, dtype=dtype)


def put_to_target(jax_mod: Any, host_arr: Any, target: Any, *, dtype: Any = None) -> Any:
    """Place ``host_arr`` onto a local device or (possibly multi-host) sharding."""
    import numpy as np
    if jax_mod is None:
        import jax as jax_mod
    if target is None:
        import jax.numpy as jnp
        return jnp.asarray(host_arr, dtype=dtype) if dtype is not None else jnp.asarray(host_arr)
    if is_sharding_target(target):
        return put_host_array_to_global_sharding(jax_mod, host_arr, np.shape(host_arr), target, dtype=dtype)
    placed = jax_mod.device_put(host_arr, ensure_local_device(jax_mod, target))
    return placed.astype(dtype) if (dtype is not None and placed.dtype != dtype) else placed


def put_replicated_for_array(jax_mod: Any, target_arr: Any, host_arr: Any, *, dtype: Any = None) -> Any:
    """Place ``host_arr`` compatible with ``target_arr`` (single-device or replicated on its mesh)."""
    import numpy as np
    if jax_mod is None:
        import jax as jax_mod
    if _is_host_array(target_arr):
        return put_to_target(jax_mod, host_arr, None, dtype=dtype)
    devs = list(target_arr.devices())
    if len(devs) == 1:
        return put_to_target(jax_mod, host_arr, devs[0], dtype=dtype)
    sh = target_arr.sharding
    if sh is not None:
        if _is_named_sharding(sh):
            repl_sh = jax_mod.sharding.NamedSharding(sh.mesh, jax_mod.sharding.PartitionSpec())
            return put_host_array_to_global_sharding(jax_mod, host_arr, np.shape(host_arr), repl_sh, dtype=dtype)
        return put_to_target(jax_mod, host_arr, sh, dtype=dtype)
    return put_to_target(jax_mod, host_arr, None, dtype=dtype)


def assemble_global_array_from_local_map(
    jax_mod: Any, global_shape: Sequence[int], sharding: Any, dev_to_buf: Dict[Any, Any]
) -> Any:
    """Assemble a full-mesh ``jax.Array`` from per-addressable-device buffers."""
    shape_t, addr_devs, per_dev = tuple(int(x) for x in global_shape), list(sharding.addressable_devices), []
    for dev in addr_devs:
        if dev in dev_to_buf:
            per_dev.append(dev_to_buf[dev])
            continue
        key = device_id(dev, -1)
        if key in dev_to_buf:
            per_dev.append(dev_to_buf[key])
            continue
        raise KeyError(f"missing addressable buffer for device {dev!r} (id={key})")
    return jax_mod.make_array_from_single_device_arrays(shape_t, sharding, per_dev)


def shard_array(arr: Any, mesh: Any, spec: Sequence[Optional[Union[str, Tuple[str, ...]]]]) -> Any:
    import jax
    sharding = make_sharding(mesh, spec)
    return jax.device_put(arr, sharding) if not _is_host_array(arr) else put_host_array_to_global_sharding(jax, arr, arr.shape, sharding)


_ALIAS_SHARD_CACHE: Dict[Tuple[int, Tuple[Any, ...]], Any] = {}
_ALIAS_IDX_CACHE: Dict[Tuple[int, Tuple[int, ...]], Tuple[Any, ...]] = {}


def zero_copy_mesh_alias(arr: Any, mesh: Any, spec_tuple: Tuple[Any, ...]) -> Any:
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    sk = (id(mesh), spec_tuple)
    if (target := _ALIAS_SHARD_CACHE[sk] if sk in _ALIAS_SHARD_CACHE else None) is None:
        target = NamedSharding(mesh, P(*spec_tuple))
        if len(_ALIAS_SHARD_CACHE) < 256:
            _ALIAS_SHARD_CACHE[sk] = target
    if arr.sharding == target:
        return arr
    by_dev = {s.device: s for s in arr.addressable_shards}
    ik = (id(target), tuple(int(d) for d in arr.shape))
    if (titems := _ALIAS_IDX_CACHE[ik] if ik in _ALIAS_IDX_CACHE else None) is None:
        titems = tuple(target.addressable_devices_indices_map(arr.shape).items())
        if len(_ALIAS_IDX_CACHE) < 512:
            _ALIAS_IDX_CACHE[ik] = titems
    is_rep_tgt = not spec_tuple
    arr_sh = arr.sharding if "sharding" in dir(arr) else None
    arr_rep = bool(arr_sh is not None and "is_fully_replicated" in dir(arr_sh) and arr_sh.is_fully_replicated)
    if len(by_dev) == len(titems) and (all(d in by_dev and by_dev[d].index == idx for d, idx in titems) or (is_rep_tgt and arr_rep and all(d in by_dev for d, _ in titems))):
        target_devs = list(target.addressable_devices)
        if len(target_devs) == len(by_dev) and set(target_devs) == set(by_dev):
            return jax.make_array_from_single_device_arrays(arr.shape, target, [by_dev[d].data for d in target_devs])
    return jax.device_put(arr, target)


def zero_array_preserving_sharding(arr: Any) -> Any:
    if arr is None:
        return None
    if type(arr).__module__ == "numpy":
        import numpy as np
        return np.zeros_like(arr)
    import jax
    import jax.numpy as jnp
    sh = arr.sharding
    if _is_named_sharding(sh):
        return jax.jit(jnp.zeros_like, out_shardings=sh)(arr)
    return jax.device_put(jnp.zeros_like(arr), sh) if sh is not None else jnp.zeros_like(arr)


def build_model_sharding_specs(
    model_family: str, mode_cfg: ParallelModeConfig, *, phase: str = "decode"
) -> Dict[str, Tuple[Optional[Union[str, Tuple[str, ...]]], ...]]:
    fam, is_pre = model_family.strip().lower(), (phase == "prefill")
    tp_axis = AXIS_TP if (mode_cfg.prefill_tp_size if is_pre else mode_cfg.decode_tp_size) > 1 else None
    tok_axis = AXIS_CP if (is_pre and mode_cfg.uses_cp) else (AXIS_DP if (not is_pre and mode_cfg.uses_dp) else None)
    ep_axis = (mode_cfg.ep_axis_for_prefill if is_pre else mode_cfg.ep_axis_for_decode) if (mode_cfg.uses_ep_prefill if is_pre else mode_cfg.uses_ep_decode) else None
    kv_axis = AXIS_DP if (mode_cfg.kv_layout == KV_LAYOUT_PAGE_SHARDED and mode_cfg.uses_dp) else (AXIS_CP if (mode_cfg.kv_layout == KV_LAYOUT_PAGE_SHARDED and mode_cfg.uses_cp) else tp_axis)
    specs: Dict[str, Tuple[Optional[Union[str, Tuple[str, ...]]], ...]] = {
        "replicated": (), "tokens": (tok_axis, None), "kv_pool": (kv_axis, None), "attn_qkv": (tp_axis, None),
        "attn_o": (None, tp_axis), "dense_mlp_up": (tp_axis, None), "dense_mlp_down": (None, tp_axis),
        "moe_experts": (ep_axis, None), "moe_shared_up": (tp_axis, None), "moe_shared_down": (None, tp_axis),
    }
    if fam in ("qwen35", "qwen38", "kimi"):
        specs["recurrent_state"] = (AXIS_DP if mode_cfg.uses_dp else tp_axis, None)
    if fam in ("glm53", "kimi", "dsv41"):
        specs["mla_q_b"] = specs["mla_kv_uv"] = (tp_axis, None)
    return specs


def dp_kv_rank_for_slot(slot_idx: int, batch_bucket: int, dp_size: int) -> int:
    b, dp = int(batch_bucket), int(dp_size)
    if dp < 1 or b < dp or b % dp != 0 or not 0 <= slot_idx < b:
        raise ParallelConfigError(f"Invalid DP slot mapping slot={slot_idx}, bucket={b}, dp={dp}")
    return (int(slot_idx) * dp) // b


def resolve_dp_seq_ranks(
    block_tables: Sequence[Sequence[int]],
    seq_lens: Optional[Sequence[int]],
    q_lens: Optional[Sequence[int]],
    page_size: int,
    dp_size: int,
    pages_per_rank: int,
    *,
    num_blocks: Optional[int] = None,
    exc_type: type = ParallelConfigError,
) -> List[int]:
    dp, ppr, ps = int(dp_size), int(pages_per_rank), max(1, int(page_size))
    if dp < 1 or ppr < 1:
        raise exc_type(f"pages_per_rank={ppr} and dp_size={dp} must be >= 1")
    cap = int(num_blocks) if num_blocks is not None else dp * ppr
    ranks: List[int] = []
    for s, row in enumerate(block_tables):
        if seq_lens is not None and q_lens is not None:
            active_end = max(0, (int(seq_lens[s]) + int(q_lens[s]) + ps - 1) // ps)
            active = row[:active_end] if active_end > 0 else ()
        else:
            active = row
        r_set = set()
        for raw_b in active:
            b = int(raw_b)
            if b < 0:
                continue
            if cap > 0 and b >= cap:
                raise exc_type(f"seq {s} block_id={b} out of range [0, {cap})")
            r = (b // ppr) if dp > 1 else 0
            if dp > 1 and r >= dp:
                raise exc_type(f"seq {s} block_id={b} maps to rank {r} >= dp_size={dp}")
            r_set.add(r)
        if len(r_set) > 1:
            raise exc_type(f"seq {s} block_table spans multiple DP ranks {sorted(r_set)}")
        ranks.append(next(iter(r_set)) if r_set else 0)
    return ranks


def shard_map_compat(jax_mod: Any, fn: Any, *, mesh: Any, in_specs: Any, out_specs: Any) -> Any:
    if "shard_map" in dir(jax_mod):
        return jax_mod.shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)
    from jax.experimental.shard_map import shard_map as sm_fn
    return sm_fn(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_rep=False)


def ep_moe_allgather_psum_scatter(
    h_local: Any, topk_weights_local: Any, topk_ids_local: Any,
    local_moe_fn: Callable[[Any, Any, Any, Any], Any], axis_name: Union[str, Tuple[str, ...]],
) -> Any:
    from jax import lax
    return lax.psum_scatter(
        local_moe_fn(
            lax.all_gather(h_local, axis_name, axis=0, tiled=True),
            lax.all_gather(topk_weights_local, axis_name, axis=0, tiled=True),
            lax.all_gather(topk_ids_local, axis_name, axis=0, tiled=True),
            lax.axis_index(axis_name),
        ),
        axis_name, scatter_dimension=0, tiled=True,
    )


def ulysses_seq_to_head(x_seq_local: Any, axis_name: Union[str, Tuple[str, ...]], seq_axis: int = 0, head_axis: int = 1) -> Any:
    from jax import lax
    return lax.all_to_all(x_seq_local, axis_name, split_axis=head_axis, concat_axis=seq_axis, tiled=True)


def ulysses_head_to_seq(x_head_local: Any, axis_name: Union[str, Tuple[str, ...]], seq_axis: int = 0, head_axis: int = 1) -> Any:
    from jax import lax
    return lax.all_to_all(x_head_local, axis_name, split_axis=seq_axis, concat_axis=head_axis, tiled=True)


def tp_row_allreduce(x_local: Any, tp_axis: Union[str, Tuple[str, ...]] = AXIS_TP) -> Any:
    from jax import lax
    return lax.psum(x_local, tp_axis)


def tp_row_reduce_scatter(x_local: Any, tp_axis: Union[str, Tuple[str, ...]] = AXIS_TP, scatter_dimension: int = 0) -> Any:
    from jax import lax
    return lax.psum_scatter(x_local, tp_axis, scatter_dimension=scatter_dimension, tiled=True)


def cp_pad_len(seq_len: int, cp_size: int, *, zigzag: bool = True) -> int:
    cp = int(cp_size)
    if cp < 1:
        raise ValueError(f"cp_size must be >= 1, got {cp_size!r}")
    align = (2 * cp) if (zigzag and cp > 1) else cp
    return max(align, ((int(seq_len) + align - 1) // align) * align)


def cp_zigzag_perm(seq_len: int, cp_size: int) -> List[int]:
    t, cp = int(seq_len), int(cp_size)
    if cp <= 1:
        return list(range(t))
    n_c = 2 * cp
    if t <= 0 or t % n_c != 0:
        raise ValueError(f"zigzag CP requires seq_len={t} > 0 divisible by 2*cp_size={n_c}")
    cl = t // n_c
    return [i for r in range(cp) for c in (r, n_c - 1 - r) for i in range(c * cl, (c + 1) * cl)]


def cp_inv_perm(perm: Sequence[int]) -> List[int]:
    inv = [0] * len(perm)
    for dst, src in enumerate(perm):
        inv[int(src)] = dst
    return inv


def _cp_permute_sequence(arr: Any, cp_size: int, *, seq_axis: int, zigzag: bool, inverse: bool) -> Any:
    if int(cp_size) <= 1 or not zigzag:
        return arr
    perm = cp_zigzag_perm(int(arr.shape[seq_axis]), int(cp_size))
    idx = cp_inv_perm(perm) if inverse else perm
    if type(arr).__module__.startswith(("jax", "jaxlib")):
        import jax.numpy as jnp
        return jnp.take(arr, jnp.asarray(idx, dtype=jnp.int32), axis=seq_axis)
    import numpy as np
    return np.take(np.asarray(arr), idx, axis=seq_axis)


def cp_shard_sequence(arr: Any, cp_size: int, *, seq_axis: int = 1, zigzag: bool = True) -> Any:
    return _cp_permute_sequence(arr, cp_size, seq_axis=seq_axis, zigzag=zigzag, inverse=False)


def cp_unshard_sequence(arr: Any, cp_size: int, *, seq_axis: int = 1, zigzag: bool = True) -> Any:
    return _cp_permute_sequence(arr, cp_size, seq_axis=seq_axis, zigzag=zigzag, inverse=True)


def merge_attn_states_jax(acc_o: Any, acc_lse: Any, new_o: Any, new_lse: Any) -> Tuple[Any, Any]:
    import jax.numpy as jnp
    la, ln = acc_lse.astype(jnp.float32), new_lse.astype(jnp.float32)
    ml = jnp.maximum(la, ln)
    ms = jnp.where(jnp.isinf(ml), jnp.float32(0.0), ml)
    ea, en = jnp.exp(la - ms), jnp.exp(ln - ms)
    dr = ea + en
    dn = jnp.where(dr == 0.0, jnp.float32(1.0), dr)
    return (acc_o.astype(jnp.float32) * ea[..., None] + new_o.astype(jnp.float32) * en[..., None]) / dn[..., None], jnp.where(dr == 0.0, -jnp.inf, ms + jnp.log(dn))


def _local_block_attn_jax(
    q: Any, k: Any, v: Any, q_pos: Any, kv_pos: Any, q_seq_id: Optional[Any], kv_seq_id: Optional[Any],
    q_valid: Optional[Any], kv_valid: Optional[Any], sm_scale: float, causal: bool,
) -> Tuple[Any, Any]:
    import jax.numpy as jnp
    b, tq, hq, d = (int(x) for x in q.shape)
    hk = int(k.shape[2])
    if hq % hk != 0:
        raise ValueError(f"GQA requires num_q_heads={hq} divisible by num_kv_heads={hk}")
    g, tk = hq // hk, int(kv_pos.shape[1])
    mask = (kv_pos[:, None, :] <= q_pos[:, :, None]) if causal else jnp.ones((b, tq, tk), dtype=jnp.bool_)
    if q_seq_id is not None and kv_seq_id is not None:
        mask = mask & (q_seq_id[:, :, None] == kv_seq_id[:, None, :])
    if q_valid is not None:
        mask = mask & q_valid[:, :, None]
    if kv_valid is not None:
        mask = mask & kv_valid[:, None, :]
    logits = jnp.where(mask[:, None, None, :, :], jnp.einsum("bqhgd,bmhd->bhgqm", q.astype(jnp.float32).reshape(b, tq, hk, g, d), k.astype(jnp.float32)) * jnp.float32(sm_scale), -jnp.inf)
    mb = jnp.max(logits, axis=-1)
    ms = jnp.where(jnp.isinf(mb), jnp.float32(0.0), mb)
    pb = jnp.where(mask[:, None, None, :, :], jnp.exp(logits - ms[..., None]), jnp.float32(0.0))
    lb = jnp.sum(pb, axis=-1)
    lse = jnp.where(lb > 0.0, ms + jnp.log(jnp.maximum(lb, jnp.float32(1e-38))), -jnp.inf)
    ls = jnp.where(lb > 0.0, lb, jnp.float32(1.0)).transpose(0, 3, 1, 2)
    return (jnp.einsum("bhgqm,bmhd->bqhgd", pb, v.astype(jnp.float32)) / ls[..., None]).reshape(b, tq, hq, d), lse.reshape(b, hq, tq).transpose(0, 2, 1)


def cp_ring_attention_local(
    q: Any, k: Any, v: Any, q_pos: Any, kv_pos: Any, *, cp_axis: str = "cp", cp_size: int = 1,
    q_seq_id: Optional[Any] = None, kv_seq_id: Optional[Any] = None, q_valid: Optional[Any] = None,
    kv_valid: Optional[Any] = None, sm_scale: Optional[float] = None, causal: bool = True,
) -> Any:
    from jax import lax
    import jax.numpy as jnp
    scale = float(sm_scale) if sm_scale is not None else 1.0 / math.sqrt(int(q.shape[-1]))
    if int(cp_size) <= 1:
        return _local_block_attn_jax(q, k, v, q_pos, kv_pos, q_seq_id, kv_seq_id, q_valid, kv_valid, scale, causal)[0].astype(q.dtype)
    b, tq, hq, d = (int(x) for x in q.shape)
    perm = [(i, (i + 1) % int(cp_size)) for i in range(int(cp_size))]
    has_seq, has_kv_v = (q_seq_id is not None and kv_seq_id is not None), (kv_valid is not None)
    ks = kv_seq_id if has_seq else jnp.zeros(kv_pos.shape, dtype=jnp.int32)
    kv_v = kv_valid if has_kv_v else jnp.ones(kv_pos.shape, dtype=jnp.bool_)

    def body(_step: Any, carry: Tuple[Any, ...]) -> Tuple[Any, ...]:
        ao, al, ck, cv, cp_, cs, cvl = carry
        bo, bl = _local_block_attn_jax(q, ck, cv, q_pos, cp_, q_seq_id if has_seq else None, cs if has_seq else None, q_valid, cvl if has_kv_v else None, scale, causal)
        return (*merge_attn_states_jax(ao, al, bo, bl), *lax.ppermute((ck, cv, cp_, cs, cvl), axis_name=cp_axis, perm=perm))

    return lax.fori_loop(0, int(cp_size), body, (jnp.zeros((b, tq, hq, d), jnp.float32), jnp.full((b, tq, hq), -jnp.inf, jnp.float32), k, v, kv_pos, ks, kv_v))[0].astype(q.dtype)


def cp_allgather_attention_local(
    q: Any, k: Any, v: Any, q_pos: Any, kv_pos: Any, *, cp_axis: str = "cp", cp_size: int = 1,
    q_seq_id: Optional[Any] = None, kv_seq_id: Optional[Any] = None, q_valid: Optional[Any] = None,
    kv_valid: Optional[Any] = None, sm_scale: Optional[float] = None, causal: bool = True,
) -> Any:
    from jax import lax
    scale = float(sm_scale) if sm_scale is not None else 1.0 / math.sqrt(int(q.shape[-1]))
    if int(cp_size) > 1:
        k, v, kv_pos = lax.all_gather(k, cp_axis, axis=1, tiled=True), lax.all_gather(v, cp_axis, axis=1, tiled=True), lax.all_gather(kv_pos, cp_axis, axis=1, tiled=True)
        kv_seq_id = lax.all_gather(kv_seq_id, cp_axis, axis=1, tiled=True) if kv_seq_id is not None else None
        kv_valid = lax.all_gather(kv_valid, cp_axis, axis=1, tiled=True) if kv_valid is not None else None
    return _local_block_attn_jax(q, k, v, q_pos, kv_pos, q_seq_id, kv_seq_id, q_valid, kv_valid, scale, causal)[0].astype(q.dtype)


def cp_causal_attention(
    q: Any, k: Any, v: Any, positions: Any, *, mesh: Any, cp_axis: str = "cp", tp_axis: Optional[str] = None,
    method: str = "ring", seq_ids: Optional[Any] = None, valid_mask: Optional[Any] = None,
    sm_scale: Optional[float] = None, causal: bool = True,
) -> Any:
    import jax
    from jax.sharding import PartitionSpec as P
    if method not in ("ring", "allgather"):
        raise ValueError(f"CP attention method must be 'ring' or 'allgather', got {method!r}")
    cp_size, tp_size = int(mesh.shape[cp_axis]), (int(mesh.shape[tp_axis]) if tp_axis else 1)
    kv_hs = tp_axis if (tp_axis and int(k.shape[2]) % tp_size == 0 and int(k.shape[2]) >= tp_size) else None
    q_s, kv_s, pos_s = P(None, cp_axis, tp_axis, None), P(None, cp_axis, kv_hs, None), P(None, cp_axis)
    opt_f = (seq_ids is not None, valid_mask is not None)
    in_s = (q_s, kv_s, kv_s, pos_s) + tuple(pos_s for f in opt_f if f)
    fn = cp_ring_attention_local if method == "ring" else cp_allgather_attention_local

    def _run(*args: Any) -> Any:
        ql, kl, vl, pl = args[:4]
        sl = args[4] if opt_f[0] else None
        ml = args[4 + int(opt_f[0])] if opt_f[1] else None
        return fn(ql, kl, vl, pl, pl, cp_axis=cp_axis, cp_size=cp_size, q_seq_id=sl, kv_seq_id=sl, q_valid=ml, kv_valid=ml, sm_scale=sm_scale, causal=causal)

    return jax.jit(shard_map_compat(jax, _run, mesh=mesh, in_specs=in_s, out_specs=q_s))(*([q, k, v, positions] + [x for x, f in ((seq_ids, opt_f[0]), (valid_mask, opt_f[1])) if f]))
