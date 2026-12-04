"""DSv4 Indexer FP8 score path via DeepGEMM with Triton fallback."""

from __future__ import annotations

import functools
import re as _re
from typing import Any, Optional

import torch

from rtp_llm.models_py.modules.dsv4.fp8._indexer_quant_triton import (
    INDEXER_ENTRY_BYTES,
    INDEXER_HEAD_DIM,
)


@functools.cache
def _deepgemm_caps() -> tuple[Any, bool, bool, bool]:
    """Probe optional deep_gemm entry points and legacy SM100 flag once."""
    try:
        import deep_gemm as dg
    except ImportError:
        return None, False, False, False
    try:
        _ = dg.fp8_paged_mqa_logits
        _ = dg.get_paged_mqa_logits_metadata
        has_dg = True
    except AttributeError:
        has_dg = False
    try:
        _ = dg.fp8_mqa_logits
        has_mqa = True
    except AttributeError:
        has_mqa = False
    try:
        dg_v = dg.__version__
    except AttributeError:
        dg_v = ""
    m = _re.match(r"(\d+)\.(\d+)\.(\d+)", dg_v if type(dg_v) is str else "")
    legacy_ok = bool(m) and tuple(map(int, m.groups())) < (2, 8, 1)
    return dg, has_dg, has_mqa, legacy_ok


_deep_gemm, _HAS_DEEP_GEMM, _HAS_DEEP_GEMM_MQA, _DEEP_GEMM_SM100_LEGACY_OK = (
    _deepgemm_caps()
)


@functools.cache
def _device_major_cached(dev_idx: int) -> int:
    return torch.cuda.get_device_capability(dev_idx)[0]


def _dev_idx(device) -> int:
    if device is None:
        return torch.cuda.current_device()
    if type(device) is int:
        return device
    idx = device.index if type(device) is torch.device else torch.device(device).index
    return idx if idx is not None else torch.cuda.current_device()


def _device_major(device) -> int:
    if type(device) is int or device is None or type(device) is torch.device:
        return _device_major_cached(_dev_idx(device))
    return torch.cuda.get_device_capability(device)[0]


def _sm100_needs_triton_fallback(device) -> bool:
    return _device_major(device) == 10 and not _DEEP_GEMM_SM100_LEGACY_OK


def deepgemm_supports_block_kv(device, block_kv: int) -> bool:
    major = _device_major(device)
    return False if major not in (9, 10) else (major == 10 if block_kv == 32 else True)


def supports_paged_mqa_logits(device, block_kv: Optional[int] = None) -> bool:
    if not _HAS_DEEP_GEMM or _sm100_needs_triton_fallback(device):
        return False
    return block_kv is None or deepgemm_supports_block_kv(device, block_kv)


def supports_mqa_logits(device) -> bool:
    return (
        _HAS_DEEP_GEMM_MQA
        and _device_major(device) in (9, 10)
        and not _sm100_needs_triton_fallback(device)
    )


def has_fp8_paged_mqa_logits() -> bool:
    return True


def has_fp8_mqa_logits() -> bool:
    return True


_num_sms_cache: dict[int, int] = {}


def _get_num_sms(device: torch.device) -> int:
    di = _dev_idx(device)
    if di in _num_sms_cache:
        return _num_sms_cache[di]
    c = torch.cuda.get_device_properties(di).multi_processor_count
    _num_sms_cache[di] = c
    return c


def fp8_paged_indexer_score(
    q_fp8: torch.Tensor,
    w_fold: torch.Tensor,
    kv_pool_uint8: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    block_size: int,
    max_ctx_len: int,
) -> torch.Tensor:
    """One-shot FP8 paged indexer logits via DeepGEMM (or legacy Triton fallback)."""
    kp, bt, cl = kv_pool_uint8, block_table, context_lens
    tot = kp.shape[0]
    assert q_fp8.dtype == torch.float8_e4m3fn and q_fp8.dim() == 4
    assert (
        q_fp8.shape[-1] == INDEXER_HEAD_DIM
        and w_fold.dtype == torch.float32
        and w_fold.dim() == 2
    )
    assert kp.dtype == torch.uint8 and kp.shape[-1] == INDEXER_ENTRY_BYTES
    assert (
        bt.dtype == torch.int32 == cl.dtype
        and bt.dim() == 2 == cl.dim()
        and tot % block_size == 0
    )
    kv_4d = kp.view(tot // block_size, block_size, 1, INDEXER_ENTRY_BYTES)
    if not supports_paged_mqa_logits(q_fp8.device, block_size):
        from rtp_llm.models_py.triton_kernels.legacy_fp8_indexer_score import (
            legacy_fp8_paged_mqa_logits,
        )

        return legacy_fp8_paged_mqa_logits(q_fp8, kv_4d, w_fold, cl, bt, max_ctx_len)
    sched = _deep_gemm.get_paged_mqa_logits_metadata(
        cl, block_size, _get_num_sms(q_fp8.device)
    )
    return _deep_gemm.fp8_paged_mqa_logits(
        q_fp8.contiguous(), kv_4d, w_fold.contiguous(), cl, bt, sched, max_ctx_len
    )


def _contiguous_16b_aligned(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    return t.clone() if t.numel() > 0 and (t.data_ptr() % 16) != 0 else t


def fp8_mqa_indexer_score(
    q_fp8: torch.Tensor,
    w_fold: torch.Tensor,
    k_quant: torch.Tensor,
    k_scale: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    *,
    clean_logits: bool = False,
    max_seqlen_k: int = 0,
) -> torch.Tensor:
    """One-shot non-paged FP8 indexer logits via DeepGEMM (or legacy Triton fallback)."""
    ks, ke, M = cu_seqlen_ks, cu_seqlen_ke, q_fp8.shape[0]
    assert q_fp8.dtype == torch.float8_e4m3fn == k_quant.dtype
    assert (
        q_fp8.dim() == 3
        and k_quant.dim() == 2
        and q_fp8.shape[-1] == INDEXER_HEAD_DIM == k_quant.shape[-1]
    )
    assert (
        w_fold.dtype == torch.float32 == k_scale.dtype
        and w_fold.dim() == 2
        and k_scale.dim() == 1
    )
    assert w_fold.shape[0] == M and k_scale.shape[0] == k_quant.shape[0]
    assert (
        ks.dtype == torch.int32 == ke.dtype
        and ks.dim() == 1 == ke.dim()
        and ks.shape[0] == M == ke.shape[0]
    )
    if not supports_mqa_logits(q_fp8.device):
        from rtp_llm.models_py.triton_kernels.legacy_fp8_indexer_score import (
            legacy_fp8_mqa_logits,
        )

        return legacy_fp8_mqa_logits(
            q_fp8,
            (k_quant, k_scale),
            w_fold,
            ks,
            ke,
            clean_logits=clean_logits,
            max_seqlen_k=max_seqlen_k,
        )
    a = _contiguous_16b_aligned
    return _deep_gemm.fp8_mqa_logits(
        a(q_fp8),
        (a(k_quant), a(k_scale)),
        a(w_fold),
        a(ks),
        a(ke),
        clean_logits,
        max_seqlen_k,
    )
