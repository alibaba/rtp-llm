# -*- coding: utf-8 -*-
"""Host-side TPU parallelism config normalization and validation (L2, torch-free)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import logging
from typing import Any, Dict, Optional, Set, Tuple

from ..._spmd_parse import (
    parse_bool_flag,
    parse_host_port,
    parse_local_device_ids,
    parse_peer_addrs,
)

PREFILL_PARALLEL_MODES = ("auto", "cp", "tp", "cp_ep", "tp_ep", "single")
DECODE_PARALLEL_MODES = ("auto", "dp", "tp", "dp_ep", "tp_ep", "single")
CP_ROTATE_METHODS = ("disabled", "all_gather", "all_gather_with_overlap", "alltoall", "prefill_cp")


def _bounded_int(value: Any, name: str, *, default: int, min_val: int, allow_zero: bool = False) -> int:
    if value is None:
        return default
    if type(value) is bool:
        raise ValueError(f"{name} must be an integer, got bool {value!r}")
    parsed = int(value)
    if allow_zero and parsed == 0:
        return 0
    if parsed < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {value!r}")
    return parsed


def _pos_int(v: Any, name: str, default: int = 1, allow_zero: bool = False) -> int:
    return _bounded_int(v, name, default=default, min_val=1, allow_zero=allow_zero)


def _nn_int(v: Any, name: str, default: int = 0) -> int:
    return _bounded_int(v, name, default=default, min_val=0)


def _ovr(mapping: Optional[Mapping[str, Any]], key: str, fallback: Any) -> Any:
    if mapping is None or key not in mapping or mapping[key] is None:
        return fallback
    return mapping[key]


def _normalize_cp_method(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    text = (str(raw) if type(raw) in (str, int) else str(raw.name)).strip().lower().rsplit(".", 1)[-1]
    if not text or text == "none":
        return None
    if text not in CP_ROTATE_METHODS:
        raise ValueError(f"unsupported cp_rotate_method {raw!r}; expected one of {CP_ROTATE_METHODS}")
    return text


def _normalize_mode(raw: Any, allowed: Tuple[str, ...], what: str) -> Optional[str]:
    if raw is None or not (text := str(raw).strip().lower()):
        return None
    if text not in allowed:
        raise ValueError(f"unsupported {what} {raw!r}; expected one of {allowed}")
    return text


def _optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _optional_float(value: Any, name: str) -> Optional[float]:
    if value is None or value == "":
        return None
    if type(value) is bool:
        raise ValueError(f"{name} must be float, got bool {value!r}")
    return float(value)


@dataclass(frozen=True)
class TpuParallelConfig:
    """Resolved engine-side parallelism contract for TPU target/PD/async execution."""

    tp_size: int = 1
    ep_size: int = 1
    dp_size: int = 1
    pp_size: int = 1
    prefill_cp_size: int = 1
    cp_rotate_method: Optional[str] = None
    prefill_parallel_mode: str = "single"
    decode_parallel_mode: str = "single"
    world_size: int = 1
    world_rank: int = 0
    local_rank: int = 0
    tp_rank: int = 0
    dp_rank: int = 0
    pp_rank: int = 0
    explicit_prefill_mode: bool = False
    explicit_decode_mode: bool = False
    explicit_cp_rotate_method: bool = False
    jax_coordinator_address: Optional[str] = None
    jax_num_processes: int = 1
    jax_process_id: int = 0
    jax_local_device_ids: Optional[Tuple[int, ...]] = None
    spmd_peer_addrs: Tuple[Tuple[str, int], ...] = ()
    slice_topology: Optional[str] = None
    multihost_spmd: bool = False
    spmd_coordinator_timeout_s: Optional[float] = None
    local_world_size: int = 1

    @property
    def is_pp(self) -> bool:
        return self.pp_size > 1

    @property
    def is_dp(self) -> bool:
        return self.dp_size > 1

    @property
    def is_cp(self) -> bool:
        return self.prefill_cp_size > 1 or self.cp_rotate_method not in (None, "disabled")

    @property
    def is_ep(self) -> bool:
        return self.ep_size > 1

    @property
    def is_spmd_worker(self) -> bool:
        return self.world_size == 1 and any(
            v > 1 for v in (self.tp_size, self.ep_size, self.dp_size, self.pp_size, self.prefill_cp_size)
        )

    @property
    def tp_group_root(self) -> int:
        return 0 if (self.tp_size <= 1 or self.world_size <= 1) else max(0, self.world_rank - self.tp_rank)

    @property
    def topology_tag(self) -> str:
        return f"pp{self.pp_size}-dp{self.dp_size}-cp{self.prefill_cp_size}-tp{self.tp_size}-ep{self.ep_size}"

    def valid_world_sizes(self) -> Set[int]:
        sizes = {1, self.pp_size * self.tp_size, self.pp_size * self.dp_size * self.tp_size}
        if self.prefill_cp_size > 1:
            sizes |= {
                self.pp_size * self.prefill_cp_size * m
                for m in (1, self.dp_size, self.tp_size, self.dp_size * self.tp_size)
            }
        return sizes

    def to_worker_init_fragment(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            k: v
            for k, v in (
                ("tp_size", self.tp_size),
                ("ep_size", self.ep_size),
                ("dp_size", self.dp_size),
                ("pp_size", self.pp_size),
                ("prefill_cp_size", self.prefill_cp_size),
            )
            if v > 1
        }
        active_rot = self.explicit_cp_rotate_method and self.cp_rotate_method not in (None, "disabled")
        if active_rot:
            out["cp_rotate_method"] = self.cp_rotate_method
        if (
            any(v > 1 for v in (self.ep_size, self.dp_size, self.pp_size, self.prefill_cp_size))
            or self.explicit_prefill_mode
            or self.explicit_decode_mode
            or active_rot
        ):
            out["prefill_parallel_mode"] = self.prefill_parallel_mode
            out["decode_parallel_mode"] = self.decode_parallel_mode
        has_multihost = (
            self.jax_num_processes > 1
            or self.multihost_spmd
            or self.jax_coordinator_address is not None
            or self.jax_process_id != 0
            or self.jax_local_device_ids is not None
            or bool(self.spmd_peer_addrs)
            or self.slice_topology is not None
            or self.spmd_coordinator_timeout_s is not None
        )
        if has_multihost:
            if self.jax_coordinator_address is not None:
                out["jax_coordinator_address"] = self.jax_coordinator_address
            out["jax_num_processes"] = int(self.jax_num_processes)
            out["jax_process_id"] = int(self.jax_process_id)
            if self.jax_local_device_ids is not None:
                out["jax_local_device_ids"] = [int(d) for d in self.jax_local_device_ids]
            if self.spmd_peer_addrs:
                out["spmd_peer_addrs"] = [[str(h), int(p)] for h, p in self.spmd_peer_addrs]
            if self.slice_topology is not None:
                out["slice_topology"] = str(self.slice_topology)
            out["multihost_spmd"] = bool(self.multihost_spmd or self.jax_num_processes > 1)
            if self.spmd_coordinator_timeout_s is not None:
                out["spmd_coordinator_timeout_s"] = float(self.spmd_coordinator_timeout_s)
        return out


def _auto_mode(primary: bool, name: str, tp: int, ep: int) -> str:
    if primary:
        return f"{name}_ep" if ep > 1 else name
    if tp > 1:
        return "tp_ep" if ep > 1 else "tp"
    return "single"


def _resolve_modes(
    *,
    tp_size: int,
    ep_size: int,
    dp_size: int,
    prefill_cp_size: int,
    cp_rotate_method: Optional[str],
    prefill_override: Optional[str],
    decode_override: Optional[str],
) -> Tuple[str, str]:
    cp_on = prefill_cp_size > 1 or cp_rotate_method not in (None, "disabled")
    if prefill_override in (None, "auto"):
        pmode = _auto_mode(cp_on, "cp", tp_size, ep_size)
    else:
        if prefill_override in ("cp", "cp_ep") and not cp_on:
            raise ValueError(
                f"prefill_parallel_mode={prefill_override!r} requires prefill_cp_size > 1 or active cp_rotate_method"
            )
        if prefill_override in ("cp_ep", "tp_ep") and ep_size <= 1:
            raise ValueError(f"prefill_parallel_mode={prefill_override!r} requires ep_size > 1")
        if prefill_override == "tp" and tp_size < 1:
            raise ValueError("prefill_parallel_mode='tp' requires tp_size >= 1")
        pmode = prefill_override
    if decode_override in (None, "auto"):
        dmode = _auto_mode(dp_size > 1, "dp", tp_size, ep_size)
    else:
        if decode_override in ("dp", "dp_ep") and dp_size <= 1:
            raise ValueError(f"decode_parallel_mode={decode_override!r} requires dp_size > 1")
        if decode_override in ("dp_ep", "tp_ep") and ep_size <= 1:
            raise ValueError(f"decode_parallel_mode={decode_override!r} requires ep_size > 1")
        dmode = decode_override
    return pmode, dmode


def resolve_tpu_parallel_config(
    parallelism_config: Any, engine_cfg: Optional[Mapping[str, Any]] = None
) -> TpuParallelConfig:
    pc = parallelism_config
    tp = _pos_int(_ovr(engine_cfg, "tp_size", pc.tp_size if pc else None), "tp_size")
    dp = _pos_int(_ovr(engine_cfg, "dp_size", pc.dp_size if pc else None), "dp_size")
    pp = _pos_int(_ovr(engine_cfg, "pp_size", pc.pp_size if pc else None), "pp_size")
    ep_raw = _ovr(engine_cfg, "ep_size", pc.ep_size if pc else None)
    ep_p = _pos_int(ep_raw, "ep_size", 1, True)
    ep = max(1, tp * dp) if (ep_raw is not None and ep_p == 0) else ep_p
    cp_cfg = pc.prefill_cp_config if pc is not None else None
    cp_p = _pos_int(
        _ovr(engine_cfg, "prefill_cp_size", cp_cfg.prefill_cp_size if cp_cfg else None),
        "prefill_cp_size",
        1,
        True,
    )
    cp = 1 if cp_p == 0 else cp_p
    rot = _normalize_cp_method(_ovr(engine_cfg, "cp_rotate_method", cp_cfg.method if cp_cfg else None))
    p_ovr = _normalize_mode(
        (engine_cfg["prefill_parallel_mode"] if "prefill_parallel_mode" in engine_cfg else None) if engine_cfg else None,
        PREFILL_PARALLEL_MODES,
        "prefill_parallel_mode",
    )
    d_ovr = _normalize_mode(
        (engine_cfg["decode_parallel_mode"] if "decode_parallel_mode" in engine_cfg else None) if engine_cfg else None,
        DECODE_PARALLEL_MODES,
        "decode_parallel_mode",
    )
    pmode, dmode = _resolve_modes(
        tp_size=tp,
        ep_size=ep,
        dp_size=dp,
        prefill_cp_size=cp,
        cp_rotate_method=rot,
        prefill_override=p_ovr,
        decode_override=d_ovr,
    )
    ws = _pos_int(pc.world_size if pc else None, "world_size")
    wr = _nn_int(pc.world_rank if pc else None, "world_rank")
    raw_lws = pc.local_world_size if (pc and "local_world_size" in dir(pc)) else None
    lws = _pos_int(raw_lws, "local_world_size", default=min(ws, 1) if ws > 0 else 1)
    if lws > ws:
        logging.warning("Clamping local_world_size %d to world_size %d", lws, ws)
        lws = ws

    def _eng(key: str) -> Any:
        return (engine_cfg[key] if key in engine_cfg else None) if engine_cfg is not None else None

    jax_coordinator_address = _optional_str(_eng("jax_coordinator_address"))
    jax_num_processes = _pos_int(_eng("jax_num_processes"), "jax_num_processes", 1)
    jax_process_id = _nn_int(_eng("jax_process_id"), "jax_process_id", 0)
    jax_local_device_ids = parse_local_device_ids(_eng("jax_local_device_ids"))
    spmd_peer_addrs = parse_peer_addrs(_eng("spmd_peer_addrs"))
    slice_topology = _optional_str(_eng("slice_topology"))
    multihost_spmd = parse_bool_flag(_eng("multihost_spmd"), default=jax_num_processes > 1)
    spmd_coordinator_timeout_s = _optional_float(
        _eng("spmd_coordinator_timeout_s"), "spmd_coordinator_timeout_s"
    )
    return TpuParallelConfig(
        tp_size=tp,
        ep_size=ep,
        dp_size=dp,
        pp_size=pp,
        prefill_cp_size=cp,
        cp_rotate_method=rot,
        prefill_parallel_mode=pmode,
        decode_parallel_mode=dmode,
        world_size=ws,
        world_rank=wr,
        local_rank=_nn_int(pc.local_rank if pc else None, "local_rank"),
        tp_rank=_nn_int(pc.tp_rank if pc else None, "tp_rank", wr % tp),
        dp_rank=_nn_int(pc.dp_rank if pc else None, "dp_rank"),
        pp_rank=_nn_int(pc.pp_rank if pc else None, "pp_rank"),
        explicit_prefill_mode=p_ovr not in (None, "auto"),
        explicit_decode_mode=d_ovr not in (None, "auto"),
        explicit_cp_rotate_method=rot not in (None, "disabled"),
        jax_coordinator_address=jax_coordinator_address,
        jax_num_processes=jax_num_processes,
        jax_process_id=jax_process_id,
        jax_local_device_ids=jax_local_device_ids,
        spmd_peer_addrs=spmd_peer_addrs,
        slice_topology=slice_topology,
        multihost_spmd=multihost_spmd,
        spmd_coordinator_timeout_s=spmd_coordinator_timeout_s,
        local_world_size=lws,
    )


def validate_parallelism_topology(
    cfg: TpuParallelConfig, *, role: Optional[str] = None, pd_mode: bool = False
) -> None:
    if cfg.jax_num_processes < 1:
        raise ValueError(f"jax_num_processes must be >= 1, got {cfg.jax_num_processes}")
    if cfg.multihost_spmd and cfg.jax_num_processes <= 1:
        raise ValueError(f"multihost_spmd=True requires jax_num_processes > 1, got {cfg.jax_num_processes}")
    if cfg.jax_num_processes > 1:
        if cfg.jax_process_id < 0 or cfg.jax_process_id >= cfg.jax_num_processes:
            raise ValueError(
                f"jax_process_id={cfg.jax_process_id} out of bounds for jax_num_processes={cfg.jax_num_processes}"
            )
        if not cfg.jax_coordinator_address or ":" not in cfg.jax_coordinator_address:
            raise ValueError(
                f"jax_num_processes={cfg.jax_num_processes} requires non-empty jax_coordinator_address 'host:port', "
                f"got {cfg.jax_coordinator_address!r}"
            )
        parse_host_port(cfg.jax_coordinator_address, "jax_coordinator_address")
        if cfg.jax_process_id == 0 and cfg.spmd_peer_addrs and len(cfg.spmd_peer_addrs) != cfg.jax_num_processes - 1:
            raise ValueError(
                f"spmd_peer_addrs length {len(cfg.spmd_peer_addrs)} must equal "
                f"jax_num_processes - 1 ({cfg.jax_num_processes - 1})"
            )
    if cfg.jax_local_device_ids is not None:
        if not cfg.jax_local_device_ids:
            raise ValueError("jax_local_device_ids cannot be empty when specified")
        if len(set(cfg.jax_local_device_ids)) != len(cfg.jax_local_device_ids):
            raise ValueError(f"jax_local_device_ids must not contain duplicates: {cfg.jax_local_device_ids!r}")
    if cfg.spmd_coordinator_timeout_s is not None and cfg.spmd_coordinator_timeout_s <= 0:
        raise ValueError(f"spmd_coordinator_timeout_s must be > 0, got {cfg.spmd_coordinator_timeout_s}")

    for r, s, rn, sn in (
        (cfg.world_rank, cfg.world_size, "world_rank", "world_size"),
        (cfg.tp_rank, cfg.tp_size, "tp_rank", "tp_size"),
        (cfg.dp_rank, cfg.dp_size, "dp_rank", "dp_size"),
        (cfg.pp_rank, cfg.pp_size, "pp_rank", "pp_size"),
    ):
        if (sn != "world_size" or s > 1) and r >= s:
            raise ValueError(f"{rn}={r} out of bounds for {sn}={s}")
    if pd_mode and (str(role).upper() if role else "") == "DECODE" and cfg.prefill_cp_size > 1:
        raise ValueError(
            f"native TPU PD DECODE role cannot enable prefill CP "
            f"(TP=CP mismatch: tp_size={cfg.tp_size}, cp_size={cfg.prefill_cp_size})"
        )
    if pd_mode and cfg.world_size == 1 and cfg.tp_size > 1 and cfg.jax_num_processes <= 1:
        raise ValueError(
            f"native TPU PD cannot run single-process SPMD host with tp_size > 1 "
            f"(world_size=1, tp_size={cfg.tp_size}); use host tp_size=1 or distributed world_size >= tp_size"
        )
    if cfg.world_size not in (valid := cfg.valid_world_sizes()):
        raise ValueError(
            f"native TPU PD / engine parallelism mismatch (TP=CP / world factorization): "
            f"world_size={cfg.world_size} not in valid rank counts {sorted(valid)} for {cfg.topology_tag}"
        )


def project_cuda_graph_flags(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    from .engine_config import project_cuda_graph_flags as _project

    return _project(*args, **kwargs)
