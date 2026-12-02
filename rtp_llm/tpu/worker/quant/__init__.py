# SPDX-License-Identifier: Apache-2.0
"""Unified TPU worker quantization package (lazy submodule facade, zero top-level JAX/NumPy)."""

from __future__ import annotations

import importlib
from typing import Any, List

_SUBMODULES = ("fp8", "kv_fp8", "mxfp", "tuned_v7")
__all__ = list(_SUBMODULES)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))
