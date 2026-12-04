"""Engine-side ``TPUConfig.engine_config`` access and host config projection."""

import logging
from collections.abc import Mapping
from typing import Any, Dict, List, Optional

_TRUTHY, _FALSY = ("1", "true", "yes", "on"), ("0", "false", "no", "off")


def active_engine_config(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if cfg is not None:
        return cfg
    try:
        from .tpu_config import get_active_tpu_config
        return dict(get_active_tpu_config().engine_config or {})
    except Exception:  # noqa: BLE001
        return {}


def cfg_value(cfg: Optional[Dict[str, Any]], key: str) -> Any:
    return active_engine_config(cfg).get(key)


def cfg_str(cfg: Optional[Dict[str, Any]], key: str, default: Optional[str] = None) -> Optional[str]:
    val = cfg_value(cfg, key)
    return default if val is None or str(val) == "" else str(val)


def cfg_bool(cfg: Optional[Dict[str, Any]], key: str, default: bool = False) -> bool:
    val = cfg_value(cfg, key)
    return default if val is None or val == "" else str(val).strip().lower() in _TRUTHY


def cfg_float(cfg: Optional[Dict[str, Any]], key: str, default: float) -> float:
    val = cfg_value(cfg, key)
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        logging.getLogger("rtp_llm.tpu.engine.runtime.spawn").warning("engine_config %s=%r is not numeric, using default %s", key, val, default)
        return default


def cfg_int(cfg: Optional[Dict[str, Any]], key: str, default: int) -> int:
    return int(cfg_float(cfg, key, float(default)))


def cfg_bool_opt(cfg: Optional[Dict[str, Any]], key: str) -> Optional[bool]:
    val = cfg_value(cfg, key)
    if val is None or val == "":
        return None
    if type(val) is bool:
        return val
    text = str(val).strip().lower()
    return True if text in _TRUTHY else (False if text in _FALSY else None)


def project_parallelism_to_fragment(fragment: Dict[str, Any], parallelism_config: Any = None, engine_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if parallelism_config is None and not engine_cfg:
        return fragment
    from .parallel_config import resolve_tpu_parallel_config, validate_parallelism_topology

    pcfg = resolve_tpu_parallel_config(parallelism_config, active_engine_config(engine_cfg))
    validate_parallelism_topology(pcfg, pd_mode=False)
    for k, v in pcfg.to_worker_init_fragment().items():
        fragment.setdefault(k, v)
    return fragment


def _positive_int_list(raw: Any) -> List[int]:
    return sorted({int(x) for x in raw if type(x) is not bool and int(x) > 0}) if type(raw) in (list, tuple, set, frozenset) else []


def _parse_optional_bool(raw: Any) -> Optional[bool]:
    if raw is None or type(raw) is bool:
        return raw
    if (text := str(raw).strip().lower()) in _TRUTHY:
        return True
    if text in _FALSY:
        return False
    raise ValueError(f"expected boolean value for enable_cuda_graph, got {raw!r}")


def project_cuda_graph_flags(fragment: Dict[str, Any], hw_kernel_config: Any = None, engine_cfg: Optional[Mapping[str, Any]] = None, *, disable_jit_when_false: Optional[bool] = None) -> Dict[str, Any]:
    explicit = _parse_optional_bool(engine_cfg.get("enable_cuda_graph") if engine_cfg is not None else None)
    hw_flag = _parse_optional_bool(hw_kernel_config.enable_cuda_graph) if (hw_kernel_config is not None and hw_kernel_config.enable_cuda_graph is not None) else None
    effective = explicit if explicit is not None else hw_flag
    if effective is None:
        return fragment
    fragment.setdefault("enable_cuda_graph", effective)
    controls_jit = disable_jit_when_false if disable_jit_when_false is not None else (bool(engine_cfg.get("cuda_graph_controls_jit") if engine_cfg is not None else False) or explicit is False)
    if effective:
        fragment.setdefault("decode_jit", True)
        fragment.setdefault("prefill_jit", True)
        if hw_kernel_config is not None:
            if bool(hw_kernel_config.enable_cuda_graph_debug_mode):
                fragment.setdefault("cuda_graph_debug_mode", True)
            if (dbs := _positive_int_list(hw_kernel_config.decode_capture_batch_sizes)):
                fragment.setdefault("decode_buckets", dbs)
            if (pbs := _positive_int_list(hw_kernel_config.generation_prefill_capture_token_buckets)):
                fragment.setdefault("prefill_token_buckets", pbs)
    elif controls_jit:
        fragment.setdefault("decode_jit", False)
        fragment.setdefault("prefill_jit", False)
    return fragment


def project_cuda_graph_to_fragment(fragment: Dict[str, Any], hw_kernel_config: Any = None, engine_cfg: Optional[Dict[str, Any]] = None, *, disable_jit_when_false: Optional[bool] = None) -> Dict[str, Any]:
    return project_cuda_graph_flags(fragment, hw_kernel_config, active_engine_config(engine_cfg), disable_jit_when_false=disable_jit_when_false)


_SHARD_CACHE_INIT_KEYS = (
    "shard_cache_dir", "shard_cache_bytes", "shard_cache_min_free_bytes", "peer_shard_base_urls",
    "allow_shm_shard_cache", "shard_lru_port", "ple_allow_lru", "ple_pin_lru",
    "trunk_allow_lru", "trunk_allow_lru_write",
)


def _strict_sync_debug_bool(val: Any) -> bool:
    t = type(val)
    if t is bool:
        return val
    if t in (int, float):
        return bool(val)
    if t is str:
        return val.strip().lower() in ("1", "true", "yes", "on")
    return False


def resolve_sync_debug(cfg: Optional[Dict[str, Any]] = None) -> bool:
    """Resolve typed TPUConfig ``sync_debug`` flag (env_key=None; never reads os.environ)."""
    if cfg is not None and "sync_debug" in cfg and cfg["sync_debug"] is not None:
        return _strict_sync_debug_bool(cfg["sync_debug"])
    try:
        from .tpu_config import get_active_tpu_config
        tpu_cfg = get_active_tpu_config()
    except Exception:
        tpu_cfg = None
    if tpu_cfg is not None:
        eng = tpu_cfg.engine_config
        if "sync_debug" in eng and eng["sync_debug"] is not None:
            return _strict_sync_debug_bool(eng["sync_debug"])
        wcfg = tpu_cfg.worker_init_config
        if "sync_debug" in wcfg and wcfg["sync_debug"] is not None:
            return _strict_sync_debug_bool(wcfg["sync_debug"])
    return False


def project_host_config_to_fragment(fragment: Dict[str, Any], *, parallelism_config: Any = None, hw_kernel_config: Any = None, engine_cfg: Optional[Dict[str, Any]] = None, disable_jit_when_false: Optional[bool] = None) -> Dict[str, Any]:
    cfg_map = active_engine_config(engine_cfg)
    project_parallelism_to_fragment(fragment, parallelism_config, cfg_map)
    project_cuda_graph_to_fragment(fragment, hw_kernel_config, cfg_map, disable_jit_when_false=disable_jit_when_false)
    for k in _SHARD_CACHE_INIT_KEYS:
        if k in cfg_map and cfg_map[k] is not None:
            fragment.setdefault(k, cfg_map[k])
    if resolve_sync_debug(cfg_map):
        fragment["sync_debug"] = True
        fragment["async_max_in_flight"] = 1
        fragment["async_token_subst"] = False
    else:
        fragment.setdefault("async_max_in_flight", 2)
    return fragment
