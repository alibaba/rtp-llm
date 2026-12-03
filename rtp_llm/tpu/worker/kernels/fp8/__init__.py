# SPDX-License-Identifier: Apache-2.0
"""FP8 kernel package (lazy re-exports to ``worker.quant``)."""

from typing import Any

_LAZY_MAP = {
    "fp8_config": "rtp_llm.tpu.worker.quant.fp8",
    "kv_pool_fp8": "rtp_llm.tpu.worker.quant.kv_fp8",
    "quantize_kv": "rtp_llm.tpu.worker.quant.fp8",
    "quantize_weights": "rtp_llm.tpu.worker.quant.fp8",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_MAP:
        import importlib

        return importlib.import_module(_LAZY_MAP[name])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = list(_LAZY_MAP)
