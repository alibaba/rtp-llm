# -*- coding: utf-8 -*-
"""W4A8 (MXFP4 x MXFP8, OCP group-32) MoE kernel package for TPU v7x and CPU fallback."""

from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, List


def _q() -> Any:
    return importlib.import_module(".quantize", __name__)


def _k() -> Any:
    return importlib.import_module(".kernels", __name__)


def _ep() -> Any:
    return importlib.import_module(".ep_dispatch", __name__)


def _spmd() -> Any:
    return importlib.import_module(".spmd_ep_w4a8", __name__)


_LOADERS: Dict[str, Callable[[], Any]] = {
    "E8M0_BIAS": lambda: _q().E8M0_BIAS,
    "FP4_E2M1_MAX": lambda: _q().FP4_E2M1_MAX,
    "FP8_E4M3_MAX": lambda: _q().FP8_E4M3_MAX,
    "MXFP_GROUP_SIZE": lambda: _q().MXFP_GROUP_SIZE,
    "dequant_mxfp4_g32": lambda: _q().dequant_mxfp4_g32,
    "dequant_mxfp8_g32": lambda: _q().dequant_mxfp8_g32,
    "e8m0_to_fp32": lambda: _q().e8m0_to_fp32,
    "encode_e8m0_from_absmax": lambda: _q().encode_e8m0_from_absmax,
    "full_e8m0_unit": lambda: _q().full_e8m0_unit,
    "ingest_ocp_mxfp4_g32": lambda: _q().ingest_ocp_mxfp4_g32,
    "quantize_mxfp8_g32": lambda: _q().quantize_mxfp8_g32,
    "quantize_weight_mxfp4_g32": lambda: _q().quantize_weight_mxfp4_g32,
    "apply_moe_activation": lambda: _k().apply_moe_activation,
    "mxfp_moe_ffn": lambda: _k().mxfp_moe_ffn,
    "mxfp_moe_gemm": lambda: _k().mxfp_moe_gemm,
    "pallas_mxfp4_mxfp8_gmm": lambda: _k().pallas_mxfp4_mxfp8_gmm,
    "probe_tpu_mxfp_capabilities": lambda: _k().probe_tpu_mxfp_capabilities,
    "scaled_matmul_moe_3d": lambda: _k().scaled_matmul_moe_3d,
    "tokamax_w4a8_gmm": lambda: _k().tokamax_w4a8_gmm,
    "ep_combine_tokens": lambda: _ep().ep_combine_tokens,
    "ep_dispatch_mxfp8_allgather": lambda: _ep().ep_dispatch_mxfp8_allgather,
    "ep_dispatch_mxfp8_ragged_a2a": lambda: _ep().ep_dispatch_mxfp8_ragged_a2a,
    "ep_moe_w4a8_decode": lambda: _spmd().ep_moe_w4a8_decode,
    "ep_moe_w4a8_prefill": lambda: _spmd().ep_moe_w4a8_prefill,
    "mxfp_ep_moe_forward": lambda: _ep().mxfp_ep_moe_forward,
    "prepare_w4a8_expert_weights": lambda: _spmd().prepare_w4a8_expert_weights,
    "quantize_for_ep_dispatch": lambda: _ep().quantize_for_ep_dispatch,
}

__all__ = sorted(_LOADERS)


def __getattr__(name: str) -> Any:
    loader = _LOADERS.get(name)
    if loader is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = loader()
    globals()[name] = val
    return val


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(_LOADERS))
