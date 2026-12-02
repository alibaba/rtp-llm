"""Group-128 MQA entry points restored in the ARM CUDA 13 DeepGEMM wheel."""

import platform
from typing import Optional, Tuple

import torch

_ARM64 = platform.machine().lower() in ("aarch64", "arm64")


def _device_capability(device) -> Optional[Tuple[int, int]]:
    if device is not None and torch.device(device).type != "cuda":
        return None
    try:
        return torch.cuda.get_device_capability(device)
    except (AssertionError, RuntimeError, ValueError):
        return None


def has_restored_api(deep_gemm) -> bool:
    return _ARM64 and callable(
        getattr(deep_gemm, "get_legacy_paged_mqa_logits_metadata", None)
    )


def restored_support(
    deep_gemm, device, num_heads: Optional[int] = None, block_kv: Optional[int] = None
) -> Optional[bool]:
    """Return None for wheels that use the original group-128 dispatch."""
    if not has_restored_api(deep_gemm):
        return None
    return (
        _device_capability(device) == (10, 0)
        and (num_heads is None or 0 < num_heads <= 128 and num_heads % 4 == 0)
        and (block_kv is None or block_kv in (32, 64, 128))
    )


def group128_metadata(deep_gemm, device, block_kv):
    supported = restored_support(deep_gemm, device, block_kv=block_kv)
    if supported is None:
        getter = getattr(deep_gemm, "get_paged_mqa_logits_metadata", None)
        return getter if callable(getter) else None
    if supported:
        return deep_gemm.get_legacy_paged_mqa_logits_metadata
    return None
