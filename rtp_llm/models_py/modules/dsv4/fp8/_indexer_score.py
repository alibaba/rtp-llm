"""DSv4 Indexer FP8-paged score path via DeepGEMM.

Wraps ``deep_gemm.fp8_paged_mqa_logits`` so it can drop into the indexer
decode loop in place of the bf16 ``v4_indexer_score`` Triton kernel
when the cache is FP8 packed (132B/slot).

End-to-end shape contract:

  q_fp8       [B, next_n, H, D]            float8_e4m3fn  (per-(t,h) quant)
  w_fold      [B*next_n, H]                fp32           (per-token Q
                                                            scale folded in)
  kv_cache    [num_blocks, block_size, 1, D+4]  uint8     (132B per slot:
                                                            128 FP8 K + 4B fp32 scale)
  context_lens[B, next_n]                  int32          (live K length per row)
  block_table [B, max_blocks]              int32          (logical→physical block id)

Returns ``[B*next_n, max_ctx_len] fp32`` logits — same semantics as
``v4_indexer_score``: each row is the per-K-token score after fused
einsum + ReLU + per-head weighted sum.

Caller is responsible for FP8 quantizing Q via
:func:`indexer_q_fp8_quant_fold`, building the block_table, and the
2D context_lens shape DeepGEMM requires.
"""

from __future__ import annotations

from typing import Optional

import torch

from rtp_llm.models_py.modules.dsv4.fp8._indexer_quant_triton import (
    INDEXER_ENTRY_BYTES,
    INDEXER_HEAD_DIM,
)


def get_fp8_paged_mqa_logits_metadata(backend, *args, **kwargs):
    """Pair legacy FP8 logits with its 256-token schedule when available."""
    try:
        metadata = backend.get_legacy_paged_mqa_logits_metadata
    except AttributeError:
        metadata = None
    if not callable(metadata):
        metadata = backend.get_paged_mqa_logits_metadata
    return metadata(*args, **kwargs)


try:
    import deep_gemm as _deep_gemm

    # DeepGEMM 2.8 renamed the group-128 MQA logits entry points to the
    # fp8_fp4_* family and switched q to a (tensor, sf|None) tuple.
    _HAS_DEEP_GEMM = hasattr(_deep_gemm, "fp8_paged_mqa_logits") and hasattr(
        _deep_gemm, "get_paged_mqa_logits_metadata"
    )
    _HAS_DEEP_GEMM_MQA = hasattr(_deep_gemm, "fp8_mqa_logits")
    # Newer wheels restore the group-128 FP32-weight/output APIs alongside
    # the MX APIs, with an explicit legacy metadata entry point. Older
    # 2.8.0 wheels use the shared metadata name; 2.8.1 rejects these calls
    # on SM100 and keeps the existing Triton fallback.
    import re as _re

    _match = _re.match(r"(\d+)\.(\d+)\.(\d+)", getattr(_deep_gemm, "__version__", ""))
    try:
        _legacy_metadata = _deep_gemm.get_legacy_paged_mqa_logits_metadata
    except AttributeError:
        _legacy_metadata = None
    _DEEP_GEMM_SM100_LEGACY_OK = callable(_legacy_metadata) or (
        bool(_match) and tuple(int(x) for x in _match.groups()) < (2, 8, 1)
    )
except ImportError:
    _deep_gemm = None
    _HAS_DEEP_GEMM = False
    _HAS_DEEP_GEMM_MQA = False
    _DEEP_GEMM_SM100_LEGACY_OK = False


def _sm100_needs_triton_fallback(device) -> bool:
    """Whether this wheel rejects the group-128 legacy logits calls on SM100."""
    return (
        torch.cuda.get_device_capability(device)[0] == 10
        and not _DEEP_GEMM_SM100_LEGACY_OK
    )


def deepgemm_supports_block_kv(device, block_kv: int) -> bool:
    """DeepGEMM's paged-MQA metadata contract per device generation.

    The restored legacy API accepts 64-token pages on SM90 and
    32/64/128-token pages on SM100. Preserve older vendor-wheel gates.
    """
    major = torch.cuda.get_device_capability(device)[0]
    if block_kv == 32:
        return major == 10
    if block_kv == 64:
        return major in (9, 10)
    try:
        legacy_metadata = _deep_gemm.get_legacy_paged_mqa_logits_metadata
    except AttributeError:
        legacy_metadata = None
    if callable(legacy_metadata):
        return block_kv == 128 and major == 10
    return True


def supports_paged_mqa_logits(device, block_kv: Optional[int] = None) -> bool:
    """Whether :func:`fp8_paged_indexer_score` takes the DeepGEMM path.

    Single source of truth shared by the production dispatch and the
    capability gates in the tests: the DeepGEMM entry points must exist, the
    wheel must accept the group-128 legacy call on this device, and (when
    ``block_kv`` is given) the block size must satisfy the metadata contract.
    """
    if not _HAS_DEEP_GEMM or _sm100_needs_triton_fallback(device):
        return False
    try:
        legacy_metadata = _deep_gemm.get_legacy_paged_mqa_logits_metadata
    except AttributeError:
        legacy_metadata = None
    if callable(legacy_metadata):
        if torch.cuda.get_device_capability(device)[0] not in (9, 10):
            return False
    return block_kv is None or deepgemm_supports_block_kv(device, block_kv)


def supports_mqa_logits(device) -> bool:
    """Whether :func:`fp8_mqa_indexer_score` takes the DeepGEMM path."""
    try:
        legacy_metadata = _deep_gemm.get_legacy_paged_mqa_logits_metadata
    except AttributeError:
        legacy_metadata = None
    if callable(legacy_metadata):
        if torch.cuda.get_device_capability(device)[0] not in (9, 10):
            return False
    return _HAS_DEEP_GEMM_MQA and not _sm100_needs_triton_fallback(device)


def has_fp8_paged_mqa_logits() -> bool:
    """Kernel availability — not a device/path decision (always usable).

    The group-128 paged kernel is always servable: DeepGEMM when the wheel
    accepts the call, the Triton fallback otherwise. Ask
    :func:`supports_paged_mqa_logits` which path actually runs.
    """
    return True


def has_fp8_mqa_logits() -> bool:
    """Kernel availability — not a device/path decision; see above."""
    return True


_sched_cache: Optional[torch.Tensor] = None
_num_sms_cache: int = 0


def _get_num_sms(device: torch.device) -> int:
    global _num_sms_cache
    if _num_sms_cache == 0:
        _num_sms_cache = torch.cuda.get_device_properties(device).multi_processor_count
    return _num_sms_cache


def fp8_paged_indexer_score(
    q_fp8: torch.Tensor,  # [B, next_n, H, D] float8_e4m3fn
    w_fold: torch.Tensor,  # [B*next_n, H]    fp32
    kv_pool_uint8: torch.Tensor,  # [total_slots, 132] uint8 — flat pool view
    block_table: torch.Tensor,  # [B, max_blocks] int32 — logical→physical
    context_lens: torch.Tensor,  # [B, next_n] int32 — live K length per row
    block_size: int,  # tokens per cache block
    max_ctx_len: int,  # output T dim
) -> torch.Tensor:
    """One-shot FP8 paged indexer logits via DeepGEMM.

    Returns ``[B*next_n, max_ctx_len] fp32`` — feed straight to topk.
    Padded columns past per-row ``context_lens[b, n]`` are left as
    whatever DeepGEMM writes (use ``clean_logits=True`` if the
    downstream topk needs ``-inf`` there; default False to save the
    extra mask).
    """
    assert q_fp8.dtype == torch.float8_e4m3fn, f"q_fp8 dtype={q_fp8.dtype}"
    assert q_fp8.dim() == 4 and q_fp8.shape[-1] == INDEXER_HEAD_DIM
    assert w_fold.dtype == torch.float32 and w_fold.dim() == 2
    assert kv_pool_uint8.dtype == torch.uint8
    assert kv_pool_uint8.shape[-1] == INDEXER_ENTRY_BYTES
    assert block_table.dtype == torch.int32 and block_table.dim() == 2
    assert context_lens.dtype == torch.int32 and context_lens.dim() == 2
    # DeepGEMM kv_cache shape: [num_blocks, block_size, 1, D+4] uint8.
    # Our pool is a flat [total_slots, 132] view; reshape into the 4D
    # layout (no copy — just a metadata change).
    total_slots = kv_pool_uint8.shape[0]
    assert (
        total_slots % block_size == 0
    ), f"total_slots={total_slots} not divisible by block_size={block_size}"
    num_blocks = total_slots // block_size
    kv_4d = kv_pool_uint8.view(num_blocks, block_size, 1, INDEXER_ENTRY_BYTES)

    if not supports_paged_mqa_logits(q_fp8.device, block_size):
        from rtp_llm.models_py.triton_kernels.legacy_fp8_indexer_score import (
            legacy_fp8_paged_mqa_logits,
        )

        return legacy_fp8_paged_mqa_logits(
            q_fp8, kv_4d, w_fold, context_lens, block_table, max_ctx_len
        )
    num_sms = _get_num_sms(q_fp8.device)
    schedule = get_fp8_paged_mqa_logits_metadata(
        _deep_gemm, context_lens, block_size, num_sms
    )
    return _deep_gemm.fp8_paged_mqa_logits(
        q_fp8.contiguous(),
        kv_4d,
        w_fold.contiguous(),
        context_lens,
        block_table,
        schedule,
        max_ctx_len,
    )


# ---------------------------------------------------------------------------
# Prefill (non-paged) wrapper around ``deep_gemm.fp8_mqa_logits``.
#
# Shape contract:
#   q_fp8        [M, H, D]    float8_e4m3fn  (M = total query tokens)
#   w_fold       [M, H]       fp32           (per-(token, head) Q scale folded in)
#   k_quant      [N, D]       float8_e4m3fn  (N = total key tokens — gathered
#                                              contiguous from the FP8 cache)
#   k_scale      [N]          float32
#   cu_seqlen_ks [M]          int32          (K start, inclusive)
#   cu_seqlen_ke [M]          int32          (K end,   exclusive)
#
# Returns ``[M, N] fp32`` logits — same semantics as ``v4_indexer_score``
# but laid out flat over total query tokens (the indexer prefill caller
# reshapes back to ``[B, S, T]``).
# ---------------------------------------------------------------------------


def fp8_mqa_indexer_score(
    q_fp8: torch.Tensor,  # [M, H, D] float8_e4m3fn
    w_fold: torch.Tensor,  # [M, H]    fp32
    k_quant: torch.Tensor,  # [N, D]    float8_e4m3fn
    k_scale: torch.Tensor,  # [N]       float32
    cu_seqlen_ks: torch.Tensor,  # [M]       int32
    cu_seqlen_ke: torch.Tensor,  # [M]       int32
    *,
    clean_logits: bool = False,
    max_seqlen_k: int = 0,
) -> torch.Tensor:
    """One-shot non-paged FP8 indexer logits via DeepGEMM.

    Returns ``[M, N] fp32`` (M = total Q tokens this chunk; N = total K
    tokens in the gathered workspace). Caller reshapes back to ``[B, S, T]``.

    ``clean_logits=False`` matches what we want — entries past
    ``cu_seqlen_ke[m]`` are left untouched; the topk-with-causal-mask path
    in :class:`Indexer.forward` re-applies its own ``q_pos`` causal cap.
    """
    assert q_fp8.dtype == torch.float8_e4m3fn and q_fp8.dim() == 3
    assert q_fp8.shape[-1] == INDEXER_HEAD_DIM
    assert w_fold.dtype == torch.float32 and w_fold.dim() == 2
    assert w_fold.shape[0] == q_fp8.shape[0]
    assert k_quant.dtype == torch.float8_e4m3fn and k_quant.dim() == 2
    assert k_quant.shape[-1] == INDEXER_HEAD_DIM
    assert k_scale.dtype == torch.float32 and k_scale.dim() == 1
    assert k_scale.shape[0] == k_quant.shape[0]
    assert cu_seqlen_ks.dtype == torch.int32 and cu_seqlen_ks.dim() == 1
    assert cu_seqlen_ke.dtype == torch.int32 and cu_seqlen_ke.dim() == 1
    assert cu_seqlen_ks.shape[0] == q_fp8.shape[0]
    assert cu_seqlen_ke.shape[0] == q_fp8.shape[0]

    if not supports_mqa_logits(q_fp8.device):
        from rtp_llm.models_py.triton_kernels.legacy_fp8_indexer_score import (
            legacy_fp8_mqa_logits,
        )

        return legacy_fp8_mqa_logits(
            q_fp8,
            (k_quant, k_scale),
            w_fold,
            cu_seqlen_ks,
            cu_seqlen_ke,
            clean_logits=clean_logits,
            max_seqlen_k=max_seqlen_k,
        )

    return _deep_gemm.fp8_mqa_logits(
        q_fp8.contiguous(),
        (k_quant.contiguous(), k_scale.contiguous()),
        w_fold.contiguous(),
        cu_seqlen_ks.contiguous(),
        cu_seqlen_ke.contiguous(),
        clean_logits,
        max_seqlen_k,
    )
