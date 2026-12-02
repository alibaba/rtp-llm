# -*- coding: utf-8 -*-
"""Multi-host JAX distributed initialization, CLI wiring, and barrier helpers (L3)."""

from __future__ import annotations

import threading
from typing import Any, Dict, Optional

from rtp_llm.tpu._spmd_parse import parse_bool_flag, parse_host_port, parse_local_device_ids

__all__ = [
    "add_distributed_cli_args",
    "distributed_state",
    "ensure_jax_distributed_initialized",
    "extract_distributed_cli_args",
    "extract_distributed_config",
    "is_distributed_initialized",
    "is_multihost_pending",
    "merge_distributed_cli_into_config",
    "reset_distributed_state_for_tests",
    "sync_global_devices_if_multihost",
]

_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {
    "initialized": False,
    "key": None,
    "config": None,
    "multihost": False,
}


def reset_distributed_state_for_tests() -> None:
    """Reset module tracking state (intended for unit tests only)."""
    with _LOCK:
        _STATE["initialized"] = False
        _STATE["key"] = None
        _STATE["config"] = None
        _STATE["multihost"] = False


def is_distributed_initialized() -> bool:
    """Return True if ``ensure_jax_distributed_initialized`` completed."""
    with _LOCK:
        return bool(_STATE["initialized"])


def distributed_state() -> Dict[str, Any]:
    """Return a copy of the tracked distributed initialization state."""
    with _LOCK:
        cfg = _STATE["config"]
        return {
            "initialized": bool(_STATE["initialized"]),
            "multihost": bool(_STATE["multihost"]),
            "key": _STATE["key"],
            "config": dict(cfg) if cfg is not None else None,
        }


def _parse_int_opt(raw: Any, name: str) -> Optional[int]:
    if raw is None or raw == "":
        return None
    if type(raw) is bool:
        raise ValueError(f"{name} must be int, got bool {raw!r}")
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be int, got {raw!r}") from exc


def extract_distributed_config(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Normalize distributed settings from worker init / CLI config."""
    cfg = config if type(config) is dict else {}
    num_processes = _parse_int_opt(cfg.get("jax_num_processes"), "jax_num_processes")
    if num_processes is None:
        num_processes = 1
    if num_processes < 1:
        raise ValueError(f"jax_num_processes must be >= 1, got {num_processes}")

    process_id = _parse_int_opt(cfg.get("jax_process_id"), "jax_process_id")
    raw_coord = cfg.get("jax_coordinator_address")
    coord = raw_coord.strip() if type(raw_coord) is str and raw_coord.strip() else raw_coord

    local_device_ids = parse_local_device_ids(cfg.get("jax_local_device_ids"))
    multihost_spmd = parse_bool_flag(cfg.get("multihost_spmd"), default=(num_processes > 1))
    if multihost_spmd and num_processes <= 1:
        raise ValueError(f"multihost_spmd=True requires jax_num_processes > 1, got {num_processes}")

    if num_processes <= 1:
        if process_id not in (None, 0):
            raise ValueError(
                f"jax_process_id must be 0 or None when jax_num_processes={num_processes}, got {process_id}"
            )
        normalized_pid = 0
        normalized_coord = coord if type(coord) is str else None
    else:
        if process_id is None or process_id < 0 or process_id >= num_processes:
            raise ValueError(
                f"jax_process_id={process_id!r} out of bounds for jax_num_processes={num_processes}"
            )
        normalized_pid = process_id
        host, port = parse_host_port(coord, "jax_coordinator_address", string_only=True)
        normalized_coord = f"{host}:{port}"

    return {
        "jax_coordinator_address": normalized_coord,
        "jax_num_processes": num_processes,
        "jax_process_id": normalized_pid,
        "jax_local_device_ids": list(local_device_ids) if local_device_ids is not None else None,
        "multihost_spmd": multihost_spmd,
    }


def is_multihost_pending(config: Optional[Dict[str, Any]]) -> bool:
    """Return True when config specifies multi-host distributed mode not yet initialized."""
    with _LOCK:
        if _STATE["initialized"]:
            return False
    cfg = config if type(config) is dict else {}
    raw_num = cfg.get("jax_num_processes")
    if raw_num is not None and raw_num != "":
        try:
            if int(raw_num) > 1:
                return True
        except (TypeError, ValueError):
            pass
    raw_mh = cfg.get("multihost_spmd")
    if raw_mh is not None and raw_mh != "":
        try:
            return parse_bool_flag(raw_mh, default=False)
        except ValueError:
            pass
    return False


def ensure_jax_distributed_initialized(
    config: Optional[Dict[str, Any]] = None,
    *,
    jax_mod: Any = None,
) -> bool:
    """Idempotently initialize ``jax.distributed`` when ``jax_num_processes > 1``."""
    norm = extract_distributed_config(config)
    num_processes = norm["jax_num_processes"]
    key = (
        norm["jax_coordinator_address"],
        num_processes,
        norm["jax_process_id"],
        tuple(norm["jax_local_device_ids"]) if norm["jax_local_device_ids"] is not None else None,
    )

    with _LOCK:
        if num_processes <= 1:
            if _STATE["initialized"]:
                raw_cfg = config if type(config) is dict else {}
                if (
                    raw_cfg.get("jax_num_processes") is not None
                    or raw_cfg.get("jax_coordinator_address") is not None
                ):
                    raise RuntimeError(
                        f"jax.distributed already initialized with {_STATE['key']!r}; "
                        f"conflicting config {key!r}"
                    )
                return bool(_STATE["multihost"])
            return False

        if _STATE["initialized"]:
            if _STATE["key"] == key:
                return bool(_STATE["multihost"])
            raise RuntimeError(
                f"jax.distributed already initialized with {_STATE['key']!r}; "
                f"conflicting config {key!r}"
            )

        if jax_mod is None:
            import jax as jax_mod

        init_kwargs: Dict[str, Any] = {
            "coordinator_address": norm["jax_coordinator_address"],
            "num_processes": num_processes,
            "process_id": norm["jax_process_id"],
        }
        if norm["jax_local_device_ids"] is not None:
            init_kwargs["local_device_ids"] = list(norm["jax_local_device_ids"])

        jax_mod.distributed.initialize(**init_kwargs)
        _STATE["initialized"] = True
        _STATE["key"] = key
        _STATE["config"] = norm
        _STATE["multihost"] = True
        return True


def sync_global_devices_if_multihost(tag: str, *, jax_mod: Any = None) -> bool:
    """Synchronize all JAX processes on ``tag`` when ``jax.process_count() > 1``."""
    if jax_mod is None:
        try:
            import jax as jax_mod
        except ImportError:
            return False
    if int(jax_mod.process_count()) <= 1:
        return False
    jax_mod.experimental.multihost_utils.sync_global_devices(str(tag))
    return True


def add_distributed_cli_args(parser: Any) -> None:
    """Register multi-host JAX CLI flags on an ``argparse.ArgumentParser``."""
    parser.add_argument(
        "--jax-coordinator-address",
        default=None,
        dest="jax_coordinator_address",
        help="Multi-host JAX coordinator host:port",
    )
    parser.add_argument(
        "--jax-num-processes",
        type=int,
        default=None,
        dest="jax_num_processes",
        help="Number of JAX processes in multi-host SPMD slice",
    )
    parser.add_argument(
        "--jax-process-id",
        type=int,
        default=None,
        dest="jax_process_id",
        help="JAX process rank in [0, jax_num_processes)",
    )
    parser.add_argument(
        "--jax-local-device-ids",
        default=None,
        dest="jax_local_device_ids",
        help="Comma-separated local JAX device ids",
    )


def extract_distributed_cli_args(args: Any) -> Dict[str, Any]:
    """Extract non-None ``--jax-*`` CLI overrides from parsed ``argparse.Namespace``."""
    out: Dict[str, Any] = {}
    if args.jax_coordinator_address is not None:
        out["jax_coordinator_address"] = args.jax_coordinator_address
    if args.jax_num_processes is not None:
        out["jax_num_processes"] = args.jax_num_processes
    if args.jax_process_id is not None:
        out["jax_process_id"] = args.jax_process_id
    if args.jax_local_device_ids is not None:
        out["jax_local_device_ids"] = args.jax_local_device_ids
    return out


def merge_distributed_cli_into_config(
    config: Dict[str, Any],
    distributed_cli: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Merge CLI distributed overrides into init ``config``, raising on conflicts."""
    if not distributed_cli:
        return config
    for key, cli_val in distributed_cli.items():
        if cli_val is None:
            continue
        existing = config.get(key)
        if existing is not None:
            if key == "jax_local_device_ids":
                norm_cli = extract_distributed_config({"jax_local_device_ids": cli_val})[key]
                norm_cfg = extract_distributed_config({"jax_local_device_ids": existing})[key]
                if norm_cli != norm_cfg:
                    raise ValueError(
                        f"distributed CLI {key}={cli_val!r} conflicts with init config {existing!r}"
                    )
            elif str(existing) != str(cli_val):
                raise ValueError(
                    f"distributed CLI {key}={cli_val!r} conflicts with init config {existing!r}"
                )
        else:
            config[key] = cli_val
    return config
