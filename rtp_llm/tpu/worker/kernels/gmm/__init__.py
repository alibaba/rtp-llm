# SPDX-License-Identifier: Apache-2.0
"""MoE grouped GEMM facade backed by ``tokamax`` and ``tpu-inference`` wheels."""

import importlib
from typing import Any

from .._whl_loader import import_tokamax, import_tpu_inference

_GMM_V2 = "_src.ops.gmm_v2.gmm_v2"
_TUNED = "kernels.megablox.tuned_block_sizes"


def _gmm_moe_adapter() -> Any:
    return importlib.import_module(".gmm_moe_adapter", __name__)


def _tokamax_adapter() -> Any:
    return importlib.import_module(".tokamax_adapter", __name__)


def _tuned_v7() -> Any:
    return importlib.import_module("rtp_llm.tpu.worker.quant.tuned_v7")


_LOADERS = {
    "LhsRef": lambda: import_tokamax(_GMM_V2).LhsRef,
    "gmm_v2": lambda: import_tokamax(_GMM_V2).gmm_v2,
    "silu_and_mul_with_clamp": lambda: import_tokamax(_GMM_V2).silu_and_mul_with_clamp,
    "situ_and_mul": lambda: import_tokamax(_GMM_V2).situ_and_mul,
    "swigluoai": lambda: import_tokamax(_GMM_V2).swigluoai,
    "tokamax_gmm_v2": lambda: import_tokamax(_GMM_V2).gmm_v2,
    "get_default_gmm_block_sizes": lambda: import_tpu_inference(_TUNED).get_default_gmm_block_sizes,
    "get_tuned_block_sizes": lambda: import_tpu_inference(_TUNED).get_tuned_block_sizes,
    "fused_moe_gmm": lambda: _gmm_moe_adapter().fused_moe_gmm,
    "fused_moe_gmm_local": lambda: _gmm_moe_adapter().fused_moe_gmm_local,
    "prepare_routed_inputs": lambda: _gmm_moe_adapter().prepare_routed_inputs,
    "configure_tokamax_gmm": lambda: _tokamax_adapter().configure,
    "get_packing_factor": lambda: _tokamax_adapter().get_packing_factor,
    "gmm_tokamax_enabled": lambda: _tokamax_adapter().gmm_tokamax_enabled,
    "tokamax_adapter": _tokamax_adapter,
    "tokamax_gmm_call": lambda: _tokamax_adapter().tokamax_gmm_call,
    "build_dsv41_call": lambda: _tuned_v7().build_dsv41_call,
    "build_glm53_call": lambda: _tuned_v7().build_glm53_call,
    "contracts": _tuned_v7,
    "validate_expert_weights": lambda: _tuned_v7().validate_expert_weights,
    "validate_routing_inputs": lambda: _tuned_v7().validate_routing_inputs,
}

__all__ = sorted(_LOADERS)


def __getattr__(name: str) -> Any:
    loader = _LOADERS.get(name)
    if loader is not None:
        return loader()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(list(globals()) + list(__all__))
