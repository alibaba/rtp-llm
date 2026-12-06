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

from contextlib import nullcontext
from functools import lru_cache
from inspect import Parameter, signature
from typing import Optional

import torch

from rtp_llm.models_py.kernels.cuda.deepgemm_mqa import (
    _is_cuda_runtime_device,
    _slice_relative_mqa_logits,
)
from rtp_llm.models_py.kernels.cuda.deepgemm_mqa import (
    _sm100_needs_triton_fallback as _shared_sm100_needs_triton_fallback,
)
from rtp_llm.models_py.kernels.cuda.deepgemm_mqa import (
    deepgemm_supports_block_kv as _shared_deepgemm_supports_block_kv,
)
from rtp_llm.models_py.kernels.cuda.deepgemm_mqa import (
    fp8_paged_mqa_uses_2d_context_lens as _shared_fp8_paged_mqa_uses_2d_context_lens,
)
from rtp_llm.models_py.kernels.cuda.deepgemm_mqa import (
    get_deepgemm_num_sms,
    get_fp8_paged_mqa_logits_metadata,
)
from rtp_llm.models_py.kernels.cuda.deepgemm_mqa import (
    prepare_fp8_paged_mqa_inputs as _shared_prepare_fp8_paged_mqa_inputs,
)
from rtp_llm.models_py.kernels.cuda.deepgemm_mqa import run_legacy_fp8_mqa_logits
from rtp_llm.models_py.kernels.cuda.deepgemm_mqa import (
    supports_mqa_logits as _shared_supports_mqa_logits,
)
from rtp_llm.models_py.kernels.cuda.deepgemm_mqa import (
    supports_paged_mqa_logits as _shared_supports_paged_mqa_logits,
)
from rtp_llm.models_py.modules.dsv4.fp8._compressor_consts import (
    INDEXER_ENTRY_BYTES,
    INDEXER_HEAD_DIM,
)
from rtp_llm.models_py.utils.arch import is_sm120


def fp8_paged_mqa_uses_2d_context_lens(backend=None) -> bool:
    """Whether ``backend.fp8_paged_mqa_logits`` expects 2D ``[B, next_n]`` lengths."""
    return _shared_fp8_paged_mqa_uses_2d_context_lens(
        _deep_gemm if backend is None else backend
    )


def prepare_fp8_paged_mqa_inputs(
    q_fp8: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    device: Optional[torch.device | str | int] = None,
    backend=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Adapt paged MQA inputs for DeepGEMM's length rank and next_n limits."""
    return _shared_prepare_fp8_paged_mqa_inputs(
        q_fp8,
        context_lens,
        block_table,
        device=device,
        backend=_deep_gemm if backend is None else backend,
    )


try:
    if not torch.cuda.is_available():
        raise ImportError("no CUDA device available for deep_gemm")
    import deep_gemm as _deep_gemm

    try:
        _HAS_DEEP_GEMM_SM120_PAGED_MQA = callable(
            _deep_gemm.fp8_fp4_paged_mqa_logits
        ) and callable(_deep_gemm.get_paged_mqa_logits_metadata)
    except AttributeError:
        _HAS_DEEP_GEMM_SM120_PAGED_MQA = False
    try:
        _HAS_DEEP_GEMM_SM120_MQA = callable(_deep_gemm.fp8_fp4_mqa_logits)
    except AttributeError:
        _HAS_DEEP_GEMM_SM120_MQA = False
except (ImportError, AttributeError, OSError, RuntimeError):
    _deep_gemm = None
    _HAS_DEEP_GEMM_SM120_PAGED_MQA = False
    _HAS_DEEP_GEMM_SM120_MQA = False


@lru_cache(maxsize=16)
def _mqa_supports_kwarg(op, name: str) -> bool:
    """Whether ``op`` accepts keyword argument ``name`` across pybind/Python."""
    try:
        sig = signature(op)
    except (TypeError, ValueError):
        try:
            doc = op.__doc__ or ""
        except AttributeError:
            doc = ""
        return f"{name}:" in doc or f"{name}=" in doc
    return name in sig.parameters or any(
        param.kind == Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )


def _sm120_mqa_optional_kwargs(
    op, *, clean_logits: bool, logits_dtype: torch.dtype = torch.float32
) -> dict:
    kwargs: dict = {}
    if _mqa_supports_kwarg(op, "clean_logits"):
        kwargs["clean_logits"] = bool(clean_logits)
    if _mqa_supports_kwarg(op, "logits_dtype"):
        kwargs["logits_dtype"] = logits_dtype
    return kwargs


_SM120_MQA_SUPPORTED_HEADS = (16, 32, 64)
_SM120_MQA_SUPPORTED_BLOCKS = (32, 64, 128, 256)


def _sm100_needs_triton_fallback(device, backend=None) -> bool:
    """Whether this wheel rejects the group-128 legacy logits calls on SM100."""
    return _shared_sm100_needs_triton_fallback(
        device, backend=_deep_gemm if backend is None else backend
    )


def deepgemm_supports_block_kv(device, block_kv: int, backend=None) -> bool:
    """DeepGEMM's legacy SM90/SM100 paged-MQA metadata contract."""
    return _shared_deepgemm_supports_block_kv(
        device, block_kv, backend=_deep_gemm if backend is None else backend
    )


def supports_paged_mqa_logits(
    device,
    block_kv: Optional[int] = None,
    *,
    num_heads: Optional[int] = None,
    backend=None,
) -> bool:
    """Whether legacy DeepGEMM SM90/SM100 paged MQA logits accepts ``device``."""
    return _shared_supports_paged_mqa_logits(
        device,
        block_kv,
        num_heads=num_heads,
        backend=_deep_gemm if backend is None else backend,
    )


def supports_mqa_logits(
    device, *, num_heads: Optional[int] = None, backend=None
) -> bool:
    """Whether legacy DeepGEMM SM90/SM100 MQA logits accepts ``device``."""
    return _shared_supports_mqa_logits(
        device,
        num_heads=num_heads,
        backend=_deep_gemm if backend is None else backend,
    )


def supports_dsv4_paged_mqa_logits(
    device, block_kv: Optional[int] = None, *, num_heads: Optional[int] = None
) -> bool:
    """Whether :func:`fp8_paged_indexer_score` takes a DeepGEMM fast path."""
    if not _is_cuda_runtime_device(device):
        return False
    if is_sm120(device):
        if not _HAS_DEEP_GEMM_SM120_PAGED_MQA:
            return False
        if num_heads is not None and int(num_heads) not in _SM120_MQA_SUPPORTED_HEADS:
            return False
        return block_kv is None or block_kv in _SM120_MQA_SUPPORTED_BLOCKS
    return supports_paged_mqa_logits(device, block_kv, num_heads=num_heads)


def supports_dsv4_mqa_logits(device, *, num_heads: Optional[int] = None) -> bool:
    """Whether :func:`fp8_mqa_indexer_score` takes a DeepGEMM fast path."""
    if not _is_cuda_runtime_device(device):
        return False
    if is_sm120(device):
        if not _HAS_DEEP_GEMM_SM120_MQA:
            return False
        return num_heads is None or int(num_heads) in _SM120_MQA_SUPPORTED_HEADS
    return supports_mqa_logits(device, num_heads=num_heads)


def has_fp8_paged_mqa_logits(
    device: Optional[torch.device | str | int] = None,
) -> bool:
    """Kernel availability — not a device/path decision (always usable).

    The group-128 paged kernel is always servable: DeepGEMM when the wheel
    accepts the call, the Triton fallback otherwise. Ask
    :func:`supports_paged_mqa_logits` which path actually runs.
    """
    return True


def has_fp8_mqa_logits(
    device: Optional[torch.device | str | int] = None,
) -> bool:
    """Kernel availability — not a device/path decision; see above."""
    return True


def _get_num_sms(device: torch.device) -> int:
    return get_deepgemm_num_sms(device, backend=_deep_gemm)


def _normalize_paged_mqa_inputs(
    ctx_in: torch.Tensor,
    bt_in: torch.Tensor,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        ctx_in.to(device=device, dtype=torch.int32).contiguous(),
        bt_in.to(device=device, dtype=torch.int32).contiguous(),
    )


def fp8_paged_indexer_score(
    q_fp8: torch.Tensor,  # [B, next_n, H, D] float8_e4m3fn
    w_fold: torch.Tensor,  # [B*next_n, H]    fp32
    kv_pool_uint8: torch.Tensor,  # [total_slots, 132] uint8 — flat pool view
    block_table: torch.Tensor,  # [B, max_blocks] int32 — logical→physical
    context_lens: torch.Tensor,  # [B, next_n] int32 — live K length per row
    block_size: int,  # tokens per cache block
    max_ctx_len: int,  # output T dim
) -> torch.Tensor:
    """One-shot FP8 paged indexer logits via DeepGEMM or checked fallback."""
    if q_fp8.dim() != 4:
        raise ValueError(f"q_fp8 must be 4D [B, N, H, D], got {q_fp8.shape}")
    if q_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError(f"q_fp8 dtype must be float8_e4m3fn, got {q_fp8.dtype}")
    B, next_n, H, D = q_fp8.shape
    rows = B * next_n
    if D != INDEXER_HEAD_DIM:
        raise ValueError(f"q_fp8 head dim must be {INDEXER_HEAD_DIM}, got {D}")
    if w_fold.dim() != 2 or tuple(w_fold.shape) != (rows, H):
        raise ValueError(
            f"w_fold shape must be {(rows, H)} for q_fp8, got {tuple(w_fold.shape)}"
        )
    if w_fold.dtype != torch.float32:
        raise ValueError(f"w_fold dtype must be float32, got {w_fold.dtype}")
    if (
        kv_pool_uint8.dtype != torch.uint8
        or kv_pool_uint8.dim() != 2
        or kv_pool_uint8.shape[-1] != INDEXER_ENTRY_BYTES
    ):
        raise ValueError(
            "kv_pool_uint8 must have shape [slots, 132] and dtype uint8, "
            f"got shape={tuple(kv_pool_uint8.shape)}, dtype={kv_pool_uint8.dtype}"
        )
    if block_table.dim() != 2:
        raise ValueError(
            f"block_table must be 2D [B, max_blocks], got {block_table.shape}"
        )
    if block_table.dtype != torch.int32:
        raise ValueError(f"block_table dtype must be int32, got {block_table.dtype}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if max_ctx_len < 0:
        raise ValueError(f"max_ctx_len must be non-negative, got {max_ctx_len}")

    device = q_fp8.device
    if rows == 0 or max_ctx_len == 0:
        return torch.empty((rows, max_ctx_len), dtype=torch.float32, device=device)

    lengths = context_lens.to(dtype=torch.int32).reshape(-1)
    if lengths.numel() == B and B != rows:
        lengths = lengths.repeat_interleave(next_n)
    elif lengths.numel() != rows:
        raise ValueError(
            f"context_lens has {lengths.numel()} entries; expected {B} or {rows}"
        )
    lengths = lengths.clamp(min=0, max=max_ctx_len)

    total_slots = kv_pool_uint8.shape[0]
    if total_slots % block_size != 0:
        raise ValueError(
            f"total_slots={total_slots} not divisible by block_size={block_size}"
        )
    num_blocks = total_slots // block_size
    if num_blocks == 0:
        raise ValueError("kv_pool_uint8 has no physical blocks for a non-empty context")
    if max_ctx_len > block_table.shape[1] * block_size:
        raise ValueError(
            f"max_ctx_len={max_ctx_len} exceeds block-table capacity "
            f"{block_table.shape[1] * block_size}"
        )
    if block_table.shape[0] not in (B, rows):
        raise ValueError(
            f"block_table has {block_table.shape[0]} rows; expected {B} or {rows}"
        )

    kv_4d = kv_pool_uint8.view(num_blocks, block_size, 1, INDEXER_ENTRY_BYTES)
    w_in = w_fold.contiguous()
    if next_n > 1 and block_table.shape[0] == rows:
        q_in = q_fp8.contiguous().reshape(rows, 1, H, D)
        ctx_in = lengths.reshape(rows, 1)
        bt_in = block_table
        bt_rows = bt_in
    else:
        q_in = q_fp8.contiguous()
        ctx_in = lengths.reshape(B, next_n)
        bt_in = block_table
        bt_rows = bt_in.repeat_interleave(next_n, dim=0) if next_n > 1 else bt_in

    if (
        q_fp8.is_cuda
        and is_sm120(device)
        and supports_dsv4_paged_mqa_logits(device, block_size, num_heads=H)
    ):
        ctx_dev, bt_dev = _normalize_paged_mqa_inputs(ctx_in, bt_in, device=device)
        bt_rows_dev = (
            bt_dev
            if bt_rows.shape == bt_dev.shape
            else bt_rows.to(device=device, dtype=torch.int32).contiguous()
        )
        lengths_dev = lengths.to(device=device, dtype=torch.int32)
        bt_safe = bt_dev.clamp(0, num_blocks - 1)
        ctx_sched = (
            ctx_dev.cummax(dim=-1).values.contiguous()
            if ctx_dev.shape[1] > 1
            else ctx_dev
        )
        with torch.cuda.device(device):
            num_sms = _get_num_sms(device)
            schedule = _deep_gemm.get_paged_mqa_logits_metadata(
                ctx_sched, block_size, num_sms
            )
            paged_op = _deep_gemm.fp8_fp4_paged_mqa_logits
            out = paged_op(
                (q_in, None),
                kv_4d,
                w_in,
                ctx_sched,
                bt_safe,
                schedule,
                max_ctx_len,
                **_sm120_mqa_optional_kwargs(
                    paged_op, clean_logits=False, logits_dtype=torch.float32
                ),
            )
            if out.dtype != torch.float32:
                out = out.float()
            num_pages = (max_ctx_len + block_size - 1) // block_size
            used_pages = bt_rows_dev[:, :num_pages]
            invalid_pages = (used_pages < 0) | (used_pages >= num_blocks)
            full_pages = max_ctx_len // block_size
            if full_pages > 0:
                out_blocks = out[:, : full_pages * block_size].view(
                    rows, full_pages, block_size
                )
                out_blocks.masked_fill_(
                    invalid_pages[:, :full_pages, None], float("-inf")
                )
            rem = max_ctx_len - full_pages * block_size
            if rem > 0:
                out[:, full_pages * block_size :].masked_fill_(
                    invalid_pages[:, full_pages : full_pages + 1], float("-inf")
                )
            cols = torch.arange(max_ctx_len, device=device, dtype=torch.int32)
            out.masked_fill_(
                cols.unsqueeze(0) >= lengths_dev.unsqueeze(1), float("-inf")
            )
            return out

    if (
        q_fp8.is_cuda
        and not is_sm120(device)
        and supports_paged_mqa_logits(device, block_size, num_heads=q_in.shape[-2])
    ):
        ctx_dev, bt_dev = _normalize_paged_mqa_inputs(ctx_in, bt_in, device=device)
        with torch.cuda.device(device):
            num_sms = _get_num_sms(device)
            q_leg, ctx_leg, bt_leg = prepare_fp8_paged_mqa_inputs(
                q_in, ctx_dev, bt_dev, device=device, backend=_deep_gemm
            )
            # Legacy SM90/SM100 schedulers size work from the row's final length;
            # monotonic cummax avoids under-scheduling decreasing MTP rows while
            # passing the original ctx_leg to logits preserves masking.
            ctx_sched = (
                ctx_leg.cummax(dim=1).values.contiguous()
                if (ctx_leg.dim() == 2 and ctx_leg.shape[1] > 1)
                else ctx_leg
            )
            schedule = get_fp8_paged_mqa_logits_metadata(
                _deep_gemm, ctx_sched, block_size, num_sms
            )
            return _deep_gemm.fp8_paged_mqa_logits(
                q_leg,
                kv_4d,
                w_in,
                ctx_leg,
                bt_leg,
                schedule,
                max_ctx_len,
            )

    from rtp_llm.models_py.triton_kernels.legacy_fp8_indexer_score import (
        legacy_fp8_paged_mqa_logits,
    )

    ctx_fb, bt_fb = _normalize_paged_mqa_inputs(ctx_in, bt_in, device=device)
    with torch.cuda.device(device) if q_fp8.is_cuda else nullcontext():
        return legacy_fp8_paged_mqa_logits(
            q_in,
            kv_4d,
            w_in,
            ctx_fb,
            bt_fb,
            max_ctx_len,
            clean_logits=True,
        )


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
    """One-shot non-paged FP8 indexer logits via DeepGEMM or checked fallback."""
    if max_seqlen_k < 0:
        raise ValueError(f"max_seqlen_k must be non-negative, got {max_seqlen_k}")
    assert q_fp8.dtype == torch.float8_e4m3fn and q_fp8.dim() == 3
    assert q_fp8.shape[-1] == INDEXER_HEAD_DIM
    assert w_fold.dtype == torch.float32 and w_fold.dim() == 2
    assert w_fold.shape[:2] == q_fp8.shape[:2]
    assert k_quant.dtype == torch.float8_e4m3fn and k_quant.dim() == 2
    assert k_quant.shape[-1] == INDEXER_HEAD_DIM
    assert k_scale.dtype == torch.float32 and k_scale.dim() == 1
    assert k_scale.shape[0] == k_quant.shape[0]
    assert cu_seqlen_ks.dtype == torch.int32 and cu_seqlen_ks.dim() == 1
    assert cu_seqlen_ke.dtype == torch.int32 and cu_seqlen_ke.dim() == 1
    assert cu_seqlen_ks.shape[0] == q_fp8.shape[0]
    assert cu_seqlen_ke.shape[0] == q_fp8.shape[0]

    M, H, _ = q_fp8.shape
    N = k_quant.shape[0]
    device = q_fp8.device
    if M == 0 or N == 0:
        cols = max_seqlen_k if max_seqlen_k > 0 else N
        if max_seqlen_k > 0:
            return torch.full(
                (M, cols), float("-inf"), dtype=torch.float32, device=device
            )
        return torch.empty((M, cols), dtype=torch.float32, device=device)

    if (
        q_fp8.is_cuda
        and is_sm120(device)
        and supports_dsv4_mqa_logits(device, num_heads=H)
    ):
        q_in = q_fp8.contiguous()
        k_in = k_quant.contiguous()
        ks_in = k_scale.contiguous()
        w_in = w_fold.contiguous()
        ks_native = (
            cu_seqlen_ks.to(device=device, dtype=torch.int32).clamp(0, N).contiguous()
        )
        ke_native = torch.maximum(
            cu_seqlen_ke.to(device=device, dtype=torch.int32).clamp(0, N),
            ks_native,
        ).contiguous()
        with torch.cuda.device(device):
            mqa_op = _deep_gemm.fp8_fp4_mqa_logits
            if max_seqlen_k == 0:
                opt_kwargs = _sm120_mqa_optional_kwargs(
                    mqa_op, clean_logits=bool(clean_logits), logits_dtype=torch.float32
                )
                out = mqa_op(
                    (q_in, None),
                    (k_in, ks_in),
                    w_in,
                    ks_native,
                    ke_native,
                    max_seqlen_k=0,
                    **opt_kwargs,
                )
                if out.dtype != torch.float32:
                    out = out.float()
                if clean_logits and "clean_logits" not in opt_kwargs:
                    cols_idx = torch.arange(
                        out.shape[1], device=device, dtype=torch.int32
                    )[None, :]
                    out = out.masked_fill(
                        (cols_idx < ks_native[:, None])
                        | (cols_idx >= ke_native[:, None]),
                        float("-inf"),
                    )
                return out
            raw = mqa_op(
                (q_in, None),
                (k_in, ks_in),
                w_in,
                ks_native,
                ke_native,
                max_seqlen_k=0,
                **_sm120_mqa_optional_kwargs(
                    mqa_op, clean_logits=False, logits_dtype=torch.float32
                ),
            )
            if raw.dtype != torch.float32:
                raw = raw.float()
            return _slice_relative_mqa_logits(
                raw,
                cu_seqlen_ks,
                cu_seqlen_ke,
                clean_logits=clean_logits,
                max_seqlen_k=max_seqlen_k,
            )

    if (
        q_fp8.is_cuda
        and not is_sm120(device)
        and supports_mqa_logits(device, num_heads=q_fp8.shape[-2])
    ):
        return run_legacy_fp8_mqa_logits(
            _deep_gemm,
            q_fp8,
            k_quant,
            k_scale,
            w_fold,
            cu_seqlen_ks,
            cu_seqlen_ke,
            clean_logits=clean_logits,
            max_seqlen_k=max_seqlen_k,
        )

    from rtp_llm.models_py.triton_kernels.legacy_fp8_indexer_score import (
        legacy_fp8_mqa_logits,
    )

    ks_fb = cu_seqlen_ks.to(device=device, dtype=torch.int32).contiguous()
    ke_fb = cu_seqlen_ke.to(device=device, dtype=torch.int32).contiguous()
    with torch.cuda.device(device) if q_fp8.is_cuda else nullcontext():
        out = legacy_fp8_mqa_logits(
            q_fp8,
            (k_quant, k_scale),
            w_fold,
            ks_fb,
            ke_fb,
            clean_logits=clean_logits,
            max_seqlen_k=0,
        )
    if max_seqlen_k == 0 and not clean_logits:
        return out
    return _slice_relative_mqa_logits(
        out,
        cu_seqlen_ks,
        cu_seqlen_ke,
        clean_logits=clean_logits,
        max_seqlen_k=max_seqlen_k,
    )
