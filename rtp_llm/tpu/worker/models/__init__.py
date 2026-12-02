# -*- coding: utf-8 -*-
"""Flat TPU worker model runners (lazy zero-JAX exports for all 8 model lines)."""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any, Dict, Tuple

_LAZY_RUNNERS: Dict[str, Tuple[str, str]] = {
    "Qwen3Runner": ("rtp_llm.tpu.worker.models.qwen3", "Qwen3Runner"),
    "Qwen35Runner": ("rtp_llm.tpu.worker.models.qwen35", "Qwen35Runner"),
    "Qwen38Runner": ("rtp_llm.tpu.worker.models.qwen38", "Qwen38Runner"),
    "KimiRunner": ("rtp_llm.tpu.worker.models.kimi", "KimiRunner"),
    "Dsv32Runner": ("rtp_llm.tpu.worker.models.dsv32", "Dsv32Runner"),
    "Dsv41Runner": ("rtp_llm.tpu.worker.models.dsv41", "Dsv41Runner"),
    "Glm5Runner": ("rtp_llm.tpu.worker.models.glm5", "Glm5Runner"),
    "Glm53Runner": ("rtp_llm.tpu.worker.models.glm53", "Glm53Runner"),
}

_LAZY_SUBMODULES = frozenset({"qwen3", "qwen35", "qwen38", "kimi", "dsv32", "dsv41", "glm5", "glm53"})

__all__ = sorted(tuple(_LAZY_RUNNERS) + tuple(_LAZY_SUBMODULES))


def __getattr__(name: str) -> Any:
    if name in _LAZY_RUNNERS:
        mod_path, attr = _LAZY_RUNNERS[name]
        return pkgutil.resolve_name(f"{mod_path}:{attr}")
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f"rtp_llm.tpu.worker.models.{name}")
    raise AttributeError(f"module 'rtp_llm.tpu.worker.models' has no attribute {name!r}")
