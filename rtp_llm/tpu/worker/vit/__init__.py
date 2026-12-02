# -*- coding: utf-8 -*-
"""TPU JAX Vision Transformer (ViT) runner package (L3)."""

from __future__ import annotations

import importlib
from typing import Any, List

_SUBMODULES = ("qwen4_vit_jax", "qwen4_vit_runner", "qwen4_vit_weights")
__all__ = list(_SUBMODULES)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))
