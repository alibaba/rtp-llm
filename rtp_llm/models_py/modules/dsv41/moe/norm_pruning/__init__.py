"""Norm-predictor + top-p routed-expert pruning for DSV4.1-Flash prefill and decode."""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

from .config import (
    DSV41_FLASH_BOTTLENECK,
    DSV41_FLASH_HIDDEN_SIZE,
    DSV41_FLASH_NUM_EXPERTS,
    DSV41_FLASH_NUM_LAYERS,
    NormPredictorConfig,
)
from .manager import NormPruningManager
from .predictor import NormPredictorLayer
from .prune_topk_triton import prune_topk_inplace, prune_topk_supported
from .top_p import INVALID_EXPERT_ID, prune_routes, select_top_p_mask

__all__ = [
    "INVALID_EXPERT_ID",
    "NormPredictorConfig",
    "NormPredictorLayer",
    "NormPruningManager",
    "get_norm_pruning_manager",
    "prune_routes",
    "prune_topk_inplace",
    "prune_topk_supported",
    "select_top_p_mask",
]

_MANAGER: Optional[NormPruningManager] = None
_MANAGER_RESOLVED = False


def get_norm_pruning_manager() -> Optional[NormPruningManager]:
    """Singleton built from env; ``None`` when ``DSV4_NORM_TOPP`` is unset or 0."""
    global _MANAGER, _MANAGER_RESOLVED
    if not _MANAGER_RESOLVED:
        _MANAGER = _build_manager()
        _MANAGER_RESOLVED = True
    return _MANAGER


def _build_manager() -> Optional[NormPruningManager]:
    raw_top_p = os.environ.get("DSV4_NORM_TOPP", "0").strip() or "0"
    try:
        top_p = float(raw_top_p)
    except ValueError as exc:
        raise ValueError(
            f"DSV4_NORM_TOPP must be a float in (0, 1], got {raw_top_p!r}"
        ) from exc
    if top_p == 0.0:
        return None
    if not 0.0 < top_p <= 1.0:
        raise ValueError(f"DSV4_NORM_TOPP must be in (0, 1], got {top_p}")
    predictor_dir = os.environ.get("DSV4_NORM_PREDICTOR_DIR")
    if not predictor_dir:
        raise ValueError(
            "DSV4_NORM_TOPP is enabled but DSV4_NORM_PREDICTOR_DIR is not set"
        )
    config = NormPredictorConfig.load(predictor_dir)
    config.require(
        hidden_size=DSV41_FLASH_HIDDEN_SIZE,
        bottleneck=DSV41_FLASH_BOTTLENECK,
        num_experts=DSV41_FLASH_NUM_EXPERTS,
        num_layers=DSV41_FLASH_NUM_LAYERS,
    )
    compute_dtype = (
        torch.float32
        if os.environ.get("DSV4_NORM_PREDICTOR_BF16", "1") == "0"
        else torch.bfloat16
    )
    audit = os.environ.get("DSV4_NORM_TOPP_AUDIT", "0") == "1"
    audit_interval = int(os.environ.get("DSV4_NORM_TOPP_AUDIT_INTERVAL", "500"))
    manager = NormPruningManager(
        config,
        top_p,
        compute_dtype,
        audit=audit,
        audit_interval=audit_interval,
    )
    logging.info(
        "[DSV4 norm-pruning] enabled top_p=%.3f layers=%d dtype=%s audit=%s dir=%s",
        top_p,
        len(config.layers),
        compute_dtype,
        audit,
        predictor_dir,
    )
    return manager
