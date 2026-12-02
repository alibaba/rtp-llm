# -*- coding: utf-8 -*-
"""Unified TPU worker runtime foundations (L3, zero top-level JAX/torch)."""

from __future__ import annotations

import importlib
from typing import Any, Tuple

_SUBMODULES: Tuple[str, ...] = (
    "aot_compile",
    "async_chain",
    "async_spec_pipeline",
    "batch_meta",
    "bf16_wire",
    "compile_cache",
    "distributed",
    "kv_pools",
    "layer_compile",
    "pd_wire",
    "runner_base",
    "spmd_mesh",
    "spmd_runner",
)

__all__ = list(_SUBMODULES)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
