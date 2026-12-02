# -*- coding: utf-8 -*-
"""ModelOpt NVFP4 (group_size=16, E2M1 + F8_E4M3 per-16 + F32 tensor scale_2) MoE kernels.

Upstream Gap Record (``ARCHITECTURE.md §6.2``):
    Verified upstream stack in this environment:
    ``tokamax==0.0.18.dev20261116``, ``tpu-inference==0.34.0``, and existing
    ``rtp_llm/tpu/worker/kernels/mxfp_moe``.
    1. ``tokamax`` ``gmm_v2`` TPU Pallas lowering requires ``rhs_qbs >= 256`` and
       falls back to full HBM BF16 dequantization when ``rhs_qbs == 16``.
    2. ``mxfp_moe`` and ``lowtok_fused`` target W4A8 MXFP4 with E8M0 group scales
       (``group_size >= 128`` / ``256``) and require ``K % 256 == 0`` for tile
       requantization; Qwen3.8 ``down_proj`` has ``K = 640`` (``640 % 128 == 0``,
       ``640 % 256 != 0``).
    3. ModelOpt NVFP4 uses 4-bit E2M1 nibbles packed in ``uint8`` (low=even K,
       high=odd K), per-16 ``F8_E4M3`` ``weight_scale``, per-tensor ``F32``
       ``weight_scale_2``, and per-tensor ``F32`` ``input_scale``.

    Therefore this package provides a self-contained NVFP4 g16 kernel and EP
    dispatcher with ``tile_k=128`` and ``group_size=16`` until upstream ``tokamax``
    adds native two-level g16 Pallas GMM support.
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
    "ep_nvfp4_moe_decode": lambda: _ep().ep_nvfp4_moe_decode,
    "ep_nvfp4_moe_prefill": lambda: _ep().ep_nvfp4_moe_prefill,
    "fold_nvfp4_g16_scales_np": lambda: _q().fold_nvfp4_g16_scales_np,
    "has_native_fp4": lambda: _q().has_native_fp4,
    "nvfp4_ep_moe_forward": lambda: _ep().nvfp4_ep_moe_forward,
    "nvfp4_gmm": lambda: _k().nvfp4_gmm,
    "nvfp4_gmm_ref": lambda: _k().nvfp4_gmm_ref,
    "nvfp4_moe_ffn": lambda: _k().nvfp4_moe_ffn,
    "pack_nvfp4_kn_u8_np": lambda: _q().pack_nvfp4_kn_u8_np,
    "pack_nvfp4_to_tpu_rhs": lambda: _q().pack_nvfp4_to_tpu_rhs,
    "pallas_nvfp4_g16_gmm": lambda: _k().pallas_nvfp4_g16_gmm,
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
    loader = _LOADERS.get(name)
    if loader is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = loader()
    globals()[name] = val
    return val


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(_LOADERS) | set(_SUBMODULES))
