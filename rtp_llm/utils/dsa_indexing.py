import functools
from typing import Any, Optional, Sequence

from rtp_llm.utils.module_util import has_module


@functools.cache
def mqa_uses_mxfp8() -> bool:
    """Return True when DeepGEMM MQA consumes SM100 MXFP8 block-32 scales."""
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        return False
    if not has_module("deep_gemm"):
        return False
    import deep_gemm

    return (
        getattr(deep_gemm, "fp8_fp4_mqa_logits", None) is not None
        and getattr(deep_gemm, "fp8_mqa_logits", None) is None
    )


def _normalise_pattern_entry(entry: Any) -> str:
    if entry is None:
        return ""
    value = str(entry).strip().lower()
    if value in ("f", "full", "compute"):
        return "full"
    if value in ("s", "shared", "skip"):
        return "shared"
    return value


def _get_indexer_type(config: Any, layer_idx: int) -> Optional[str]:
    indexer_types = getattr(config, "indexer_types", None)
    if indexer_types is not None and 0 <= layer_idx < len(indexer_types):
        return _normalise_pattern_entry(indexer_types[layer_idx])

    pattern = getattr(config, "index_topk_pattern", None)
    if pattern is None:
        return None
    if isinstance(pattern, str):
        if 0 <= layer_idx < len(pattern):
            return _normalise_pattern_entry(pattern[layer_idx])
        return None
    if isinstance(pattern, Sequence) and 0 <= layer_idx < len(pattern):
        return _normalise_pattern_entry(pattern[layer_idx])
    return None


def dsa_layer_skips_topk(config: Any, layer_idx: int) -> bool:
    """Return True when this DSA layer reuses the previous layer's top-k."""
    if bool(getattr(config, "is_mtp", False)):
        return False

    layer_type = _get_indexer_type(config, layer_idx)
    if layer_type == "full":
        return False
    if layer_type == "shared":
        return True
    if layer_type not in (None, ""):
        raise ValueError(
            f"Unsupported DSA indexer type for layer {layer_idx}: {layer_type}"
        )

    freq = int(getattr(config, "index_topk_freq", 1) or 1)
    if freq <= 1:
        return False

    offset = getattr(config, "index_skip_topk_offset", None)
    if offset is not None:
        offset = int(offset)
        if offset <= 0:
            raise ValueError("index_skip_topk_offset must be positive")
        return max(layer_idx - offset + 1, 0) % freq != 0

    return max(layer_idx - 1, 0) % freq != 0


def dsa_layer_has_indexer(config: Any, layer_idx: int) -> bool:
    attn_config = getattr(config, "attn_config", None)
    if attn_config is not None and not bool(getattr(attn_config, "is_sparse", False)):
        return False
    return not dsa_layer_skips_topk(config, layer_idx)


def build_dsa_indexer_kv_slot_mapping(config: Any, num_layers: int) -> list[int]:
    """Map each logical DSA layer to the latest full layer's physical KV slot."""
    mapping: list[int] = []
    current_slot = -1
    for layer_idx in range(num_layers):
        if dsa_layer_has_indexer(config, layer_idx):
            current_slot += 1
        elif current_slot < 0:
            raise ValueError("DSA layer 0 cannot share Indexer KV before a full layer")
        mapping.append(current_slot)
    return mapping
