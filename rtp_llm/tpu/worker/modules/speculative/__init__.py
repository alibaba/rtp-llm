# -*- coding: utf-8 -*-
"""Unified TPU speculative execution modules (MTP and DSpARK)."""
from __future__ import annotations

import importlib
from typing import Any, Tuple

_SUBMODULES: Tuple[str, ...] = ("dspark", "mtp", "mtp_mixin")
__all__ = [*_SUBMODULES, "MtpRunnerMixin"]


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    if name == "MtpRunnerMixin":
        from .mtp_mixin import MtpRunnerMixin
        return MtpRunnerMixin
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
