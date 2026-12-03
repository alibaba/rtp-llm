"""Select DeepGEMM's group-128 FP8 MQA ABI (FP32 KV scales and logits)."""

import re
from functools import lru_cache
from typing import Callable, Optional

import torch


@lru_cache(maxsize=8)
def _release_version(version: str) -> tuple:
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    return tuple(map(int, match.groups())) if match else ()


def _cuda_major(device) -> int:
    if device is not None and torch.device(device).type != "cuda":
        return 0
    return torch.cuda.get_device_capability(device)[0]


def _kernel_version(deep_gemm) -> tuple:
    # The restored API brings back the 2.8.0 group-128 kernels. In between,
    # the unsuffixed API names did not guarantee the group-128 ABI.
    if callable(getattr(deep_gemm, "get_legacy_paged_mqa_logits_metadata", None)):
        return (2, 8, 0)
    version = _release_version(getattr(deep_gemm, "__version__", ""))
    return version if version < (2, 8, 1) else ()


def _supports_heads(
    major: int, num_heads: Optional[int], version: tuple, *, paged: bool
) -> bool:
    if major not in (9, 10) or not version:
        return False
    if num_heads is None:
        return True
    if version < (2, 4, 2):
        # These kernels tile 128 heads and align prefill rows to four. The
        # 2.2 SM100 prefill kernel additionally preloads 52 weights per row.
        if paged and major == 9:
            return num_heads in (8, 16, 32, 64, 128)
        if not paged and major == 10 and (2, 2, 0) <= version < (2, 3, 0):
            return num_heads in (64, 128)
        return num_heads in (32, 64, 128)
    if major == 9 or version < (2, 6, 1):
        return num_heads in (32, 64)
    if version < (2, 8, 0):
        return num_heads in (8, 16, 32, 64)
    return 0 < num_heads <= 128 and num_heads % 4 == 0


def deepgemm_supports_block_kv(device, block_kv: int) -> bool:
    major = _cuda_major(device)
    return (major == 9 and block_kv == 64) or (
        major == 10 and block_kv in (32, 64, 128)
    )


def legacy_paged_metadata_getter(
    deep_gemm, device, block_kv: Optional[int] = None, num_heads: Optional[int] = None
) -> Optional[Callable]:
    """Return the split-256 schedule producer paired with fp8_paged_mqa_logits."""
    if not callable(getattr(deep_gemm, "fp8_paged_mqa_logits", None)):
        return None
    major = _cuda_major(device)
    if not _supports_heads(major, num_heads, _kernel_version(deep_gemm), paged=True):
        return None
    if block_kv not in (None, 64) and (major != 10 or block_kv not in (32, 128)):
        return None
    return legacy_schedule_getter(deep_gemm, block_kv)


def legacy_schedule_getter(
    deep_gemm, block_kv: Optional[int] = None, *, require_varlen: bool = False
) -> Optional[Callable]:
    """Find the split-256 schedule for either DeepGEMM or the fused CSA consumer."""
    getter = getattr(deep_gemm, "get_legacy_paged_mqa_logits_metadata", None)
    if callable(getter):
        return getter

    # Before 2.8.1 the unsuffixed getter produced split-KV=256. Later
    # wheels use that name for the MX kernel's schedule (384 on SM100).
    version = _release_version(getattr(deep_gemm, "__version__", ""))
    if not version or version >= (2, 8, 1):
        return None
    if require_varlen and version < (2, 5, 0):
        return None
    if block_kv == 32 and version < (2, 4, 2):
        return None
    if block_kv == 128 and version < (2, 8, 0):
        return None
    getter = getattr(deep_gemm, "get_paged_mqa_logits_metadata", None)
    return getter if callable(getter) else None


def supports_legacy_mqa(
    deep_gemm, device, num_heads: Optional[int] = None, max_seqlen_k: int = 0
) -> bool:
    """Whether fp8_mqa_logits accepts a bare FP8 Q and folded FP32 weights."""
    if not callable(getattr(deep_gemm, "fp8_mqa_logits", None)):
        return False
    version = _kernel_version(deep_gemm)
    return _supports_heads(_cuda_major(device), num_heads, version, paged=False) and (
        not max_seqlen_k or version >= (2, 2, 0)
    )


def paged_legacy_scores(
    deep_gemm, get_metadata, q, kv_cache, weights, lengths, block_table, max_context_len
):
    """Call the group-128 paged kernel with its supported query and length layout."""
    next_n = q.size(1)
    version = _kernel_version(deep_gemm)
    old_1d = version < (2, 2, 0)
    # A 1D length cannot represent multiple query lengths. Old 2D kernels
    # handle at most two queries, with 128 heads total per group on SM100.
    # Newer SM90 kernels still specialize next_n=1 and 2.
    max_native_next_n = next_n
    if next_n > 1:
        if old_1d:
            max_native_next_n = 1
        elif _cuda_major(q.device) == 9:
            max_native_next_n = 2
        elif version < (2, 4, 2):
            max_native_next_n = min(2, 128 // q.size(2))
    if next_n > max_native_next_n:
        q = q.reshape(-1, 1, *q.shape[2:])
        block_table = block_table.repeat_interleave(next_n, dim=0)
        lengths = lengths.reshape(-1, 1)
    lengths = (lengths.reshape(-1) if old_1d else lengths).contiguous()
    schedule = get_metadata(lengths, kv_cache.size(1), deep_gemm.get_num_sms())
    return deep_gemm.fp8_paged_mqa_logits(
        q.contiguous(),
        kv_cache,
        weights.contiguous(),
        lengths,
        block_table,
        schedule,
        max_context_len,
    )
