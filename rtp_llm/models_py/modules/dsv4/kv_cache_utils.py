"""DeepSeek-V4 KV-cache tags and attention-input routing helpers."""

from __future__ import annotations

from collections import OrderedDict
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

try:
    from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs
except ImportError:
    PyAttentionInputs = PyModelInputs = None  # type: ignore[assignment]


SWA_KV, CSA_KV, HCA_KV, INDEXER_KV = "swa_kv", "csa_kv", "hca_kv", "indexer_kv"
INDEXER_STATE, CSA_STATE, HCA_STATE, DEFAULT_TAG = (
    "indexer_state",
    "csa_state",
    "hca_state",
    "default",
)
DSV4_KERNEL_ROW_TAGS: Tuple[str, ...] = (CSA_KV, HCA_KV, INDEXER_KV)
DSV4_PHYSICAL_ROW_TAGS: Tuple[str, ...] = (
    SWA_KV,
    CSA_STATE,
    HCA_STATE,
    INDEXER_STATE,
)
DSV4_TAGS: Tuple[str, ...] = DSV4_KERNEL_ROW_TAGS + DSV4_PHYSICAL_ROW_TAGS


def group_tags(kv_cache: Optional[Any]) -> List[str]:
    if kv_cache is None:
        return []
    tags = kv_cache.group_tags
    return [str(t) for t in tags] if tags else []


def _as_map_or_raw(ai: Any) -> Tuple[Optional[Dict[str, Any]], Any]:
    if ai is None:
        return None, None
    t = type(ai)
    if t is dict:
        return ai, ai
    if t is PyAttentionInputs:
        return None, ai
    if t is PyModelInputs:
        u = ai.attention_inputs
    elif t in (OrderedDict, MappingProxyType):
        return dict(ai.items()), ai
    else:
        try:
            u = ai.attention_inputs
        except AttributeError:
            u = ai
    if u is None:
        return None, None
    tu = type(u)
    if tu is dict:
        return u, u
    if tu is PyAttentionInputs:
        return None, u
    if tu in (OrderedDict, MappingProxyType):
        return dict(u.items()), u
    return None, u


def as_attention_inputs_by_tag(ai: Any, kc: Optional[Any] = None) -> Dict[str, Any]:
    m, raw = _as_map_or_raw(ai)
    if m is not None:
        return {str(t): v for t, v in m.items()}
    if raw is None:
        return {}
    tags = group_tags(kc)
    return {tags[0] if len(tags) == 1 else DEFAULT_TAG: raw}


def primary_attention_inputs(ai: Any, kc: Optional[Any] = None) -> Optional[Any]:
    del kc
    m, raw = _as_map_or_raw(ai)
    if m is None:
        return raw
    for tag in DSV4_TAGS:
        if tag in m:
            return m[tag]
    return next(iter(m.values()), None)


def _bt(ai, kc, keep: Optional[Iterable[str]] = None):
    by_tag = as_attention_inputs_by_tag(ai, kc)
    if not by_tag:
        return None
    wanted = None if keep is None else set(keep)
    tables: Dict[str, torch.Tensor] = {}
    for tag, ti in by_tag.items():
        if wanted is not None and tag not in wanted:
            continue
        bt = ti.kv_cache_kernel_block_id_device
        if bt is not None and bt.numel() > 0:
            tables[tag] = bt
    return tables or None


def build_block_tables_batched(kc: Optional[Any], ai: Any):
    return _bt(ai, kc)


def build_block_tables_for_tags(kc: Optional[Any], ai: Any, tags: Iterable[str]):
    return _bt(ai, kc, keep=tags)
