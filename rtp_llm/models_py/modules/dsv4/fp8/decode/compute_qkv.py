"""DSv4 decode Q/KV projection — extracted from ``AttentionFP8._forward_decode_body``."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from rtp_llm.models_py.modules.dsv4._fused_rmsnorm_rope_triton import fused_rmsnorm_rope
from rtp_llm.models_py.modules.dsv4.fp8._fused_qnorm_quant_triton import (
    can_fuse_qnorm_fp8_ue8m0_quant,
    fused_rmsnorm_fp8_ue8m0_quant,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = tl, _HAS_TRITON = None, False  # type: ignore[assignment]

if _HAS_TRITON:

    @triton.jit(do_not_specialize=["sfr", "sp", "n_rows"])
    def _gather_freqs_cis_kernel(
        fp, pp, op, sfr, sp, n_rows, F: tl.constexpr, BF: tl.constexpr
    ):
        tok = tl.program_id(0)
        row = tl.maximum(tl.minimum(tl.load(pp + tok * sp).to(tl.int64), n_rows - 1), 0)
        offs = tl.arange(0, BF)
        m = offs < F
        tl.store(op + tok * F + offs, tl.load(fp + row * sfr + offs, mask=m), mask=m)


def _gather_freqs_cis_by_pos(
    freqs_table: torch.Tensor, pos: torch.Tensor
) -> torch.Tensor:
    if (
        _HAS_TRITON
        and freqs_table.is_cuda
        and pos.is_cuda
        and freqs_table.dtype == torch.complex64
        and freqs_table.ndim == 2
        and freqs_table.stride(1) == 1
        and pos.numel() > 0
        and freqs_table.shape[0] > 0
    ):
        tl_, nc = int(pos.numel()), int(freqs_table.shape[1])
        out = torch.empty((tl_, nc), dtype=freqs_table.dtype, device=freqs_table.device)
        bf = triton.next_power_of_2(nc)
        nw = 1 if bf <= 32 else (2 if bf <= 128 else 4)
        _gather_freqs_cis_kernel[(tl_,)](
            freqs_table.view(torch.int64),
            pos,
            out.view(torch.int64),
            int(freqs_table.stride(0)),
            int(pos.stride(0)),
            int(freqs_table.shape[0]),
            nc,
            bf,
            num_warps=nw,
        )
        return out
    fc = freqs_table.index_select(
        0, pos if pos.dtype == torch.long else pos.to(torch.long)
    )
    return fc if fc.is_contiguous() else fc.contiguous()


if TYPE_CHECKING:
    from rtp_llm.models_py.modules.dsv4.fp8.attention import AttentionFP8


class DecodeQKV(NamedTuple):
    qr: Optional[torch.Tensor]
    q: torch.Tensor
    kv: torch.Tensor
    freqs_cis: torch.Tensor


def _wq_b_supports_fused_quant(wq_b: object) -> bool:
    if wq_b is None:
        return False
    try:
        return callable(wq_b.forward_quantized) and wq_b.scale_ue8m0 is True
    except AttributeError:
        return False


def decode_compute_qkv(
    attn: "AttentionFP8",
    x: torch.Tensor,
    position_ids: torch.Tensor,
    return_freqs_cis: bool = True,
    return_qr: Optional[bool] = None,
) -> DecodeQKV:
    rd, pos = attn.rope_head_dim, position_ids.reshape(-1).to(
        device=attn.freqs_cis.device
    )
    if pos.dtype not in (torch.int32, torch.int64):
        pos = pos.to(dtype=torch.int32)
    allow_fused = bool(attn.allow_fused_qkv)
    reuse_x = (
        allow_fused
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.numel() > 0
        and attn._can_reuse_qkv_input_quant() is True
    )
    if reuse_x:
        x2d = x.reshape(-1, x.shape[-1])
        x_fp8, x_sc = attn.wq_a.quantize_input(
            x2d if x2d.is_contiguous() else x2d.contiguous()
        )
        qp = attn.wq_a.forward_quantized(x_fp8, x_sc).reshape(*x.shape[:-1], -1)
        kv_in = attn.wkv.forward_quantized(x_fp8, x_sc).reshape(*x.shape[:-1], -1)
    else:
        qp, kv_in = attn._lin(attn.wq_a, x), attn._lin(attn.wkv, x)
    qp2d = qp.reshape(-1, qp.shape[-1])
    wq_b = attn.wq_b
    fuse_q = (
        allow_fused
        and _wq_b_supports_fused_quant(wq_b)
        and can_fuse_qnorm_fp8_ue8m0_quant(qp2d, attn.q_norm, group_size=128)
    )
    if return_qr is not None:
        need_qr = bool(return_qr)
    else:
        need_qr = attn.compress_ratio == 4
    if fuse_q:
        on = qp2d if (need_qr and qp2d.is_contiguous() and qp2d.numel() > 0) else None
        qr2d, (qfp8, qsc) = fused_rmsnorm_fp8_ue8m0_quant(
            qp2d,
            attn.q_norm,
            eps=attn.eps,
            group_size=128,
            emit_norm=need_qr,
            out_norm=on,
        )
        qr = qr2d.reshape(*x.shape[:-1], -1) if qr2d is not None else None
        q = wq_b.forward_quantized(qfp8, qsc).reshape(
            *x.shape[:-1], attn.n_heads, attn.head_dim
        )
    else:
        qr_tmp = attn._rmsnorm_weighted(qp, attn.q_norm)
        q = attn._lin(attn.wq_b, qr_tmp).unflatten(-1, (attn.n_heads, attn.head_dim))
        qr = qr_tmp if need_qr else None
    fc, eps = attn.freqs_cis, attn.eps
    q = fused_rmsnorm_rope(
        q,
        None,
        fc,
        rd,
        eps=eps,
        position_ids=pos,
        inplace=bool(q.is_cuda and q.is_contiguous() and q.numel() > 0),
    )
    kv = fused_rmsnorm_rope(
        kv_in,
        attn.kv_norm,
        fc,
        rd,
        eps=eps,
        position_ids=pos,
        inplace=bool(kv_in.is_cuda and kv_in.is_contiguous() and kv_in.numel() > 0),
    )
    return DecodeQKV(
        qr=qr,
        q=q,
        kv=kv,
        freqs_cis=_gather_freqs_cis_by_pos(fc, pos) if return_freqs_cis else fc,
    )
