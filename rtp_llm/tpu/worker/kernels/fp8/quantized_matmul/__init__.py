# SPDX-License-Identifier: Apache-2.0
"""W8A8 per-channel quantized matmul facade backed by ``tpu-inference`` wheel."""

from typing import Any

from ..._whl_loader import import_tpu_inference

_K = "kernels.quantized_matmul.kernel"
_U = "kernels.quantized_matmul.util"
_T = "kernels.quantized_matmul.tuned_block_sizes"

_LOADERS = {
    "get_vmem_limit": lambda: import_tpu_inference(_K).get_vmem_limit,
    "quantize_array": lambda: import_tpu_inference(_K).quantize_array,
    "quantized_matmul_kernel": lambda: import_tpu_inference(_K).quantized_matmul_kernel,
    "validate_inputs": lambda: import_tpu_inference(_K).validate_inputs,
    "xla_quantized_batched_matmul": lambda: import_tpu_inference(_U).xla_quantized_batched_matmul,
    "get_max_min": lambda: import_tpu_inference(_U).get_max_min,
    "quantize_block": lambda: import_tpu_inference(_U).quantize_block,
    "quantize_tensor": lambda: import_tpu_inference(_U).quantize_tensor,
    "TunedKey": lambda: import_tpu_inference(_T).TunedKey,
    "TunedValue": lambda: import_tpu_inference(_T).TunedValue,
    "get_device_vmem_limit": lambda: import_tpu_inference(_T).get_device_vmem_limit,
    "get_key": lambda: import_tpu_inference(_T).get_key,
    "get_tuned_block_sizes": lambda: import_tpu_inference(_T).get_tuned_block_sizes,
    "get_tpu_version": lambda: import_tpu_inference(_T).get_tpu_version,
    "kernel": lambda: import_tpu_inference(_K),
    "tuned_block_sizes": lambda: import_tpu_inference(_T),
    "util": lambda: import_tpu_inference(_U),
}

__all__ = sorted(tuple(_LOADERS) + ("xla_quantized_matmul",))


def xla_quantized_matmul(
    x: Any,
    w_q: Any,
    w_scale: Any,
    quantize_activation: bool = True,
) -> Any:
    """2D ``(m, k) @ (k, n)`` quantized matmul via wheel ``xla_quantized_batched_matmul``."""
    util_mod = import_tpu_inference(_U)
    return util_mod.xla_quantized_batched_matmul(
        x,
        w_q,
        w_scale,
        dimension_numbers=(((1,), (0,)), ((), ())),
        quantize_activation=quantize_activation,
    )


def __getattr__(name: str) -> Any:
    loader = _LOADERS.get(name)
    if loader is not None:
        return loader()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    return sorted(list(globals()) + list(__all__))
