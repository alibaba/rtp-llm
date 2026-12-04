"""TPU backend engine-side configuration state, CLI argument group, and subprocess transport."""

import argparse
import json
import os
from typing import Any, Dict, Optional

TPU_WORKER_INIT_CONFIG_ENV, TPU_ENGINE_CONFIG_ENV = "TPU_WORKER_INIT_CONFIG", "TPU_ENGINE_CONFIG"


class TPUConfig:
    """Engine-side configuration for the TPU backend.

    Typed JSON options include ``sync_debug: bool = False`` (set via
    ``--tpu_engine_config '{"sync_debug": true}'`` or
    ``--tpu_worker_init_config '{"sync_debug": true}'``) to opt into
    synchronous step-by-step execution for debugging.
    """

    def __init__(self):
        self.worker_init_config: Dict[str, Any] = {}
        self.engine_config: Dict[str, Any] = {}

    def is_sync_debug(self) -> bool:
        """Return whether typed ``sync_debug`` is enabled (never reads env vars)."""
        for mapping in (self.engine_config, self.worker_init_config):
            if "sync_debug" in mapping and mapping["sync_debug"] is not None:
                val = mapping["sync_debug"]
                vt = type(val)
                if vt is bool:
                    return val
                if vt in (int, float):
                    return bool(val)
                if vt is str:
                    return val.strip().lower() in ("1", "true", "yes", "on")
                return False
        return False

    def to_worker_init_fragment(self) -> Dict[str, Any]:
        return {k: v for k, v in self.worker_init_config.items() if v is not None}

    def to_string(self):
        return f"worker_init_config_keys: [{','.join(sorted(self.to_worker_init_fragment()))}]"


class _ActiveTPUConfigState:
    active: Optional[TPUConfig] = None


_CONFIG_STATE = _ActiveTPUConfigState()


def _parse_json_object(raw: str, label: str, error_cls: type) -> Dict[str, Any]:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise error_cls(f"{label} invalid JSON: {exc}") from exc
    if type(payload) is not dict:
        raise error_cls(f"{label} must be a JSON object, got {type(payload).__name__}")
    return dict(payload)


def init_tpu_group_args(parser, tpu_config) -> None:
    """Register TPU CLI arguments and bind them to ``tpu_config``."""
    parse = lambda v: _parse_json_object(v, "--tpu_worker_init_config", argparse.ArgumentTypeError)
    g = parser.add_argument_group("TPU Configuration")
    g.add_argument("--tpu_worker_init_config", env_name=TPU_WORKER_INIT_CONFIG_ENV, bind_to=(tpu_config, "worker_init_config"), type=parse, default=None, help="JSON dict of TPU worker init config overrides.")
    g.add_argument("--tpu_engine_config", env_name=TPU_ENGINE_CONFIG_ENV, bind_to=(tpu_config, "engine_config"), type=parse, default=None, help="JSON dict of TPU engine process overrides.")


def set_active_tpu_config(cfg: TPUConfig) -> None:
    _CONFIG_STATE.active = cfg
    if (frag := cfg.to_worker_init_fragment()):
        os.environ[TPU_WORKER_INIT_CONFIG_ENV] = json.dumps(frag, sort_keys=True)
    if cfg.engine_config:
        os.environ[TPU_ENGINE_CONFIG_ENV] = json.dumps(cfg.engine_config, sort_keys=True)


def reset_active_tpu_config() -> None:
    _CONFIG_STATE.active = None


def get_active_tpu_config() -> TPUConfig:
    if _CONFIG_STATE.active is not None:
        return _CONFIG_STATE.active
    cfg = TPUConfig()
    if (raw := os.environ.get(TPU_WORKER_INIT_CONFIG_ENV)):
        cfg.worker_init_config = _parse_json_object(raw, TPU_WORKER_INIT_CONFIG_ENV, ValueError)
    if (raw_e := os.environ.get(TPU_ENGINE_CONFIG_ENV)):
        cfg.engine_config = _parse_json_object(raw_e, TPU_ENGINE_CONFIG_ENV, ValueError)
    return cfg


def _enum_upper(val: Any) -> str:
    return "" if (val is None or type(val) is int) else str(val if type(val) is str else val.name).rsplit(".", 1)[-1].upper()


def apply_qwen35_mixed_scheduler_default(*, model_type: Optional[str], role_type: Any, parallelism_config: Any, sp_config: Any, runtime_config: Any, model_config: Any = None) -> None:
    if model_type not in ("qwen_3_5_tpu", "qwen_3_5_dense_tpu") or _enum_upper(role_type) != "PDFUSION":
        return
    if parallelism_config is not None and int(parallelism_config.pp_size or 1) > 1:
        return
    if sp_config is not None and ((sp_config.type and _enum_upper(sp_config.type) != "NONE") or sp_config.model_type):
        return
    if model_config is not None and int(model_config.gen_num_per_cycle or 0) > 1:
        return
    fifo = runtime_config.fifo_scheduler_config if runtime_config is not None else None
    if fifo is not None and int(fifo.prefill_chunk_size or 0) <= 0 and fifo.pdfusion_scheduler_mode == "":
        fifo.pdfusion_scheduler_mode = "mixed"
