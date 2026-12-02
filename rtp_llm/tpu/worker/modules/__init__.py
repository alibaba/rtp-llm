# -*- coding: utf-8 -*-
"""Unified TPU worker neural-network building blocks (base, attention, moe, hybrid, speculative)."""
from __future__ import annotations

import importlib
from typing import Any, Tuple

_SUBMODULES: Tuple[str, ...] = ("attention", "base", "hybrid", "moe", "speculative")
__all__ = list(_SUBMODULES)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
