"""Triton fused MTP (enorm || hnorm) RMSNorm + concat kernel for LongCat-2.5."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

_SINGLE_PASS_MAX_BLOCK = 8192


def is_supported(
    embed: torch.Tensor,
    target_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    raw_ids: Optional[torch.Tensor] = None,
) -> bool:
    """Return True when the Triton fused MTP enorm/hnorm kernel supports inputs."""
    if not (
        embed.is_cuda
        and target_hidden.is_cuda
        and enorm_weight.is_cuda
        and hnorm_weight.is_cuda
    ):
        return False
    if embed.dim() != 2 or target_hidden.dim() != 2:
        return False
    if embed.shape != target_hidden.shape:
        return False
    if embed.dtype != target_hidden.dtype:
        return False
    hidden_size = embed.shape[1]
    if hidden_size <= 0:
        return False
    if enorm_weight.shape != (hidden_size,) or hnorm_weight.shape != (hidden_size,):
        return False
    if embed.stride(-1) != 1 or target_hidden.stride(-1) != 1:
        return False
    if raw_ids is not None:
        if (
            not raw_ids.is_cuda
            or raw_ids.dim() != 1
            or raw_ids.shape[0] != embed.shape[0]
            or raw_ids.stride(0) != 1
        ):
            return False
    return True


@triton.jit
def _mtp_enorm_hnorm_cat_single_pass_kernel(
    embed_ptr,
    hidden_ptr,
    ew_ptr,
    hw_ptr,
    raw_ids_ptr,
    out_ptr,
    stride_et: tl.constexpr,
    stride_ht: tl.constexpr,
    stride_ot: tl.constexpr,
    hidden_size: tl.constexpr,
    eps,
    vocab_limit,
    BLOCK_H: tl.constexpr,
    HAS_RAW_IDS: tl.constexpr,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    branch = tl.program_id(1)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < hidden_size

    if branch == 0:
        out_row = out_ptr + tok_idx * stride_ot
        if HAS_RAW_IDS:
            rid = tl.load(raw_ids_ptr + tok_idx).to(tl.int64)
            if (rid < 0) or (rid >= vocab_limit):
                tl.store(
                    out_row + offs,
                    tl.zeros((BLOCK_H,), dtype=out_ptr.dtype.element_ty),
                    mask=mask,
                )
                return
        x_raw = tl.load(embed_ptr + tok_idx * stride_et + offs, mask=mask, other=0.0)
        w = tl.load(ew_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        out_row = out_ptr + tok_idx * stride_ot + hidden_size
        x_raw = tl.load(hidden_ptr + tok_idx * stride_ht + offs, mask=mask, other=0.0)
        w = tl.load(hw_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    x = x_raw.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden_size + eps)
    y = (x * rstd * w).to(x_raw.dtype)
    tl.store(out_row + offs, y, mask=mask)


@triton.jit
def _mtp_enorm_hnorm_cat_kernel(
    embed_ptr,
    hidden_ptr,
    ew_ptr,
    hw_ptr,
    raw_ids_ptr,
    out_ptr,
    stride_et: tl.constexpr,
    stride_ht: tl.constexpr,
    stride_ot: tl.constexpr,
    hidden_size: tl.constexpr,
    eps,
    vocab_limit,
    BLOCK_H: tl.constexpr,
    HAS_RAW_IDS: tl.constexpr,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    branch = tl.program_id(1)

    if branch == 0:
        in_row = embed_ptr + tok_idx * stride_et
        w_ptr = ew_ptr
        out_row = out_ptr + tok_idx * stride_ot
        if HAS_RAW_IDS:
            rid = tl.load(raw_ids_ptr + tok_idx).to(tl.int64)
            if (rid < 0) or (rid >= vocab_limit):
                zeros = tl.zeros((BLOCK_H,), dtype=out_ptr.dtype.element_ty)
                for start in range(0, hidden_size, BLOCK_H):
                    offs = start + tl.arange(0, BLOCK_H)
                    mask = offs < hidden_size
                    tl.store(out_row + offs, zeros, mask=mask)
                return
    else:
        in_row = hidden_ptr + tok_idx * stride_ht
        w_ptr = hw_ptr
        out_row = out_ptr + tok_idx * stride_ot + hidden_size

    sum_sq = tl.zeros((), dtype=tl.float32)
    for start in range(0, hidden_size, BLOCK_H):
        offs = start + tl.arange(0, BLOCK_H)
        mask = offs < hidden_size
        x = tl.load(in_row + offs, mask=mask, other=0.0).to(tl.float32)
        sum_sq += tl.sum(x * x, axis=0)

    rstd = tl.rsqrt(sum_sq / hidden_size + eps)

    for start in range(0, hidden_size, BLOCK_H):
        offs = start + tl.arange(0, BLOCK_H)
        mask = offs < hidden_size
        x_raw = tl.load(in_row + offs, mask=mask, other=0.0)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = (x_raw.to(tl.float32) * rstd * w).to(x_raw.dtype)
        tl.store(out_row + offs, y, mask=mask)


def _eager_mtp_enorm_hnorm_cat(
    embed: torch.Tensor,
    target_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
    raw_ids: Optional[torch.Tensor] = None,
    vocab_limit: Optional[int] = None,
) -> torch.Tensor:
    if raw_ids is not None and vocab_limit is not None:
        invalid = (raw_ids < 0) | (raw_ids >= int(vocab_limit))
        embed = embed.masked_fill(invalid.unsqueeze(-1), 0)
    e_f = embed.float()
    e_rstd = torch.rsqrt(e_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    e_norm = (e_f * e_rstd * enorm_weight.float()).to(embed.dtype)

    h_f = target_hidden.float()
    h_rstd = torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    h_norm = (h_f * h_rstd * hnorm_weight.float()).to(embed.dtype)
    return torch.cat([e_norm, h_norm], dim=-1)


def fused_mtp_enorm_hnorm_cat(
    embed: torch.Tensor,
    target_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float = 1e-5,
    *,
    raw_ids: Optional[torch.Tensor] = None,
    vocab_limit: Optional[int] = None,
) -> torch.Tensor:
    """Fused RMSNorm on ``embed`` and ``target_hidden`` concatenated to ``[T, 2*H]``.

    Matches LongCat-2.5 MTP input order: ``cat([enorm(embed), hnorm(target_hidden)], -1)``.
    When ``raw_ids`` and ``vocab_limit`` are provided, out-of-range token IDs
    (``raw_id < 0`` or ``raw_id >= vocab_limit``) are zeroed inline on the
    embedding branch without materializing a separate masked ``embed`` tensor.
    """
    t_tokens, hidden_size = embed.shape
    if t_tokens == 0:
        return torch.empty((0, 2 * hidden_size), device=embed.device, dtype=embed.dtype)

    has_raw_ids = raw_ids is not None and vocab_limit is not None
    if not is_supported(
        embed,
        target_hidden,
        enorm_weight,
        hnorm_weight,
        raw_ids=raw_ids if has_raw_ids else None,
    ):
        return _eager_mtp_enorm_hnorm_cat(
            embed,
            target_hidden,
            enorm_weight,
            hnorm_weight,
            eps,
            raw_ids=raw_ids if has_raw_ids else None,
            vocab_limit=vocab_limit,
        )

    out = torch.empty(
        (t_tokens, 2 * hidden_size), device=embed.device, dtype=embed.dtype
    )
    raw_ids_arg = raw_ids if (has_raw_ids and raw_ids is not None) else embed
    vocab_lim_i = int(vocab_limit) if (has_raw_ids and vocab_limit is not None) else 0
    block_single = triton.next_power_of_2(hidden_size)
    if block_single <= 4096 or (
        block_single <= _SINGLE_PASS_MAX_BLOCK and t_tokens < 32
    ):
        num_warps = 4 if block_single <= 2048 else 8
        _mtp_enorm_hnorm_cat_single_pass_kernel[(t_tokens, 2)](
            embed,
            target_hidden,
            enorm_weight,
            hnorm_weight,
            raw_ids_arg,
            out,
            embed.stride(0),
            target_hidden.stride(0),
            out.stride(0),
            hidden_size=hidden_size,
            eps=float(eps),
            vocab_limit=vocab_lim_i,
            BLOCK_H=block_single,
            HAS_RAW_IDS=has_raw_ids,
            num_warps=num_warps,
        )
        return out

    block_h = 4096 if hidden_size >= 4096 else 1024
    num_warps = 8 if block_h >= 2048 else 4
    _mtp_enorm_hnorm_cat_kernel[(t_tokens, 2)](
        embed,
        target_hidden,
        enorm_weight,
        hnorm_weight,
        raw_ids_arg,
        out,
        embed.stride(0),
        target_hidden.stride(0),
        out.stride(0),
        hidden_size=hidden_size,
        eps=float(eps),
        vocab_limit=vocab_lim_i,
        BLOCK_H=block_h,
        HAS_RAW_IDS=has_raw_ids,
        num_warps=num_warps,
    )
    return out
