# -*- coding: utf-8 -*-
"""Unified TPU worker weight loading, streaming cache, quant binding, PP slicing, peer clone, and PLE."""

from __future__ import annotations

import importlib
from typing import Any, Tuple

_SUBMODULES: Tuple[str, ...] = (
    "peer_clone",
    "ple_device",
    "ple_mmap",
    "pp_stage_slice",
    "quant_bind",
    "remote_cache",
    "safetensors_io",
    "spec_bind",
)
__all__ = list(_SUBMODULES)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
