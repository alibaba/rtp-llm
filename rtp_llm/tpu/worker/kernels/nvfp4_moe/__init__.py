# -*- coding: utf-8 -*-
"""ModelOpt NVFP4 (group_size=16, E2M1 + F8_E4M3 per-16 + F32 tensor scale_2) MoE kernels.

Uses ``tokamax`` ``gmm_v2`` (with folded BF16 g16 scales and O(1)-scratch XLA fallback)
and ``moe_dispatch.ragged_a2a_schedule_and_dispatch`` for E0200-safe compacted EP dispatch.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, List


def _q() -> Any:
    return importlib.import_module(".quantize", __name__)


def _k() -> Any:
    return importlib.import_module(".kernels", __name__)


def _ep() -> Any:
    return importlib.import_module(".ep_dispatch", __name__)


_LOADERS: Dict[str, Callable[[], Any]] = {
    "NVFP4_GROUP_SIZE": lambda: _q().NVFP4_GROUP_SIZE,
    "concat_gate_up_nvfp4": lambda: _q().concat_gate_up_nvfp4,
    "dequant_nvfp4_g16": lambda: _q().dequant_nvfp4_g16,
    "dequant_nvfp4_g16_np": lambda: _q().dequant_nvfp4_g16_np,
    "fold_nvfp4_g16_scales_np": lambda: _q().fold_nvfp4_g16_scales_np,
    "has_native_fp4": lambda: _q().has_native_fp4,
    "nvfp4_ep_moe_forward": lambda: _ep().nvfp4_ep_moe_forward,
    "nvfp4_gmm": lambda: _k().nvfp4_gmm,
    "nvfp4_gmm_ref": lambda: _k().nvfp4_gmm_ref,
    "nvfp4_moe_ffn": lambda: _k().nvfp4_moe_ffn,
    "pack_nvfp4_kn_u8_np": lambda: _q().pack_nvfp4_kn_u8_np,
    "pack_nvfp4_to_tpu_rhs": lambda: _q().pack_nvfp4_to_tpu_rhs,
    "quantize_activations_nvfp4": lambda: _q().quantize_activations_nvfp4,
    "validate_nvfp4_scales": lambda: _q().validate_nvfp4_scales,
}

_SUBMODULES: Dict[str, Callable[[], Any]] = {
    "ep_dispatch": _ep,
    "kernels": _k,
    "quantize": _q,
}

__all__ = sorted(_LOADERS)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = _SUBMODULES[name]()
        globals()[name] = mod
        return mod
    if name not in _LOADERS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = _LOADERS[name]()
    globals()[name] = val
    return val


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(_LOADERS) | set(_SUBMODULES))
