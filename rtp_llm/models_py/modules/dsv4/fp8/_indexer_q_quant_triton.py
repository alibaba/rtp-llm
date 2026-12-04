"""DSv4 Indexer Q per-(token, head) FP8 quant + weight fold."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.dsv4.fp8._kv_cache_utils import fast_launch

INDEXER_HEAD_DIM = 128
FP8_E4M3_MAX = 448.0


@functools.lru_cache(maxsize=1)
def _get_cuda_indexer_q_rope_op():
    try:
        from rtp_llm.ops import rtp_llm_ops

        return rtp_llm_ops.dsv4_indexer_q_rope_fp8_fold
    except Exception:
        return None


@triton.jit
def _load_rope_cs(
    f_ptr, fi, fb, fk, D: tl.constexpr, RDH: tl.constexpr, RS: tl.constexpr
):
    rp = tl.arange(0, D // 2) - (RS // 2)
    is_rp = (rp >= 0) & (rp < RDH)
    fb_p = f_ptr + fi * fb + tl.where(is_rp, rp, 0) * fk
    return (
        tl.load(fb_p, mask=is_rp, other=1.0),
        tl.load(fb_p + 1, mask=is_rp, other=0.0),
        is_rp,
    )


@triton.jit
def _rot_quant_store(
    q, w_ptr, qp, wp, off, D: tl.constexpr, fmax: tl.constexpr, IS2: tl.constexpr
):
    doff = tl.arange(0, D)
    if IS2:
        sc = tl.maximum(tl.max(tl.abs(q), axis=1) / fmax, 1e-12)
        qf = (q / sc[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        dst = off[:, None] * D + doff[None, :]
    else:
        sc = tl.maximum(tl.max(tl.abs(q), axis=0) / fmax, 1e-12)
        qf = (q / sc).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        dst = off * D + doff
    tl.store((qp + dst).to(tl.pointer_type(tl.uint8)), qf)
    tl.store(wp + off, tl.load(w_ptr + off).to(tl.float32) * sc)


@triton.jit(do_not_specialize=["BSH"])
def _indexer_q_fp8_fold_kernel(
    q_p, w_p, qp, wp, BSH, D: tl.constexpr, fmax: tl.constexpr, BR: tl.constexpr = 8
):
    rows = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    rm, doff = rows < BSH, tl.arange(0, D)
    q = tl.load(
        q_p + rows[:, None] * D + doff[None, :], mask=rm[:, None], other=0.0
    ).to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(q), axis=1) / fmax, 1e-12)
    qf = (q / sc[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    tl.store(
        (qp + rows[:, None] * D + doff[None, :]).to(tl.pointer_type(tl.uint8)),
        qf,
        mask=rm[:, None],
    )
    tl.store(
        wp + rows, tl.load(w_p + rows, mask=rm, other=0.0).to(tl.float32) * sc, mask=rm
    )


def indexer_q_fp8_quant_fold(q_bf16: torch.Tensor, weights: torch.Tensor):
    """Per-(token, head) FP8 quant of indexer Q + scale-fold into weights."""
    assert q_bf16.dim() == 4 and q_bf16.shape[-1] == INDEXER_HEAD_DIM
    assert q_bf16.dtype == torch.bfloat16 and q_bf16.is_contiguous()
    assert weights.shape == q_bf16.shape[:3]
    w = weights if weights.dtype in (torch.bfloat16, torch.float32) else weights.float()
    w = w.contiguous()
    B, S, H, D = q_bf16.shape
    BSH, dev = B * S * H, q_bf16.device
    qf = torch.empty(B, S, H, D, dtype=torch.float8_e4m3fn, device=dev)
    wf = torch.empty(B, S, H, dtype=torch.float32, device=dev)
    if BSH > 0:
        cfg = (q_bf16, w, qf, wf, BSH, D, FP8_E4M3_MAX, 8)
        fast_launch(
            _indexer_q_fp8_fold_kernel, (triton.cdiv(BSH, 8),), *cfg, num_warps=4
        )
    return qf, wf


@triton.jit(do_not_specialize=["BSH"])
def _indexer_q_rope_fp8_fold_kernel(
    q_p,
    w_p,
    f_p,
    qp,
    wp,
    BSH,
    fsn: tl.constexpr,
    fb,
    fk,
    D: tl.constexpr,
    RD: tl.constexpr,
    RDH: tl.constexpr,
    RS: tl.constexpr,
    fmax: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= BSH:
        return
    q = tl.load(q_p + pid * D + tl.arange(0, D)).to(tl.float32)
    c, s, is_rp = _load_rope_cs(f_p, pid // fsn, fb, fk, D, RDH, RS)
    qe, qo = tl.split(tl.reshape(q, (D // 2, 2)))
    qr = tl.interleave(
        tl.where(is_rp, qe * c - qo * s, qe), tl.where(is_rp, qo * c + qe * s, qo)
    )
    _rot_quant_store(
        qr.to(tl.bfloat16).to(tl.float32), w_p, qp, wp, pid, D, fmax, False
    )


@triton.jit(do_not_specialize=["fsn"])
def _indexer_q_rope_fp8_fold_group_heads_kernel(
    q_p,
    w_p,
    f_p,
    qp,
    wp,
    fsn,
    fb,
    fk,
    D: tl.constexpr,
    RD: tl.constexpr,
    RDH: tl.constexpr,
    RS: tl.constexpr,
    fmax: tl.constexpr,
    GH: tl.constexpr,
):
    fi = tl.program_id(0).to(tl.int64)
    rows = fi * fsn + tl.program_id(1).to(tl.int64) * GH + tl.arange(0, GH)
    q = tl.load(q_p + rows[:, None] * D + tl.arange(0, D)[None, :]).to(tl.float32)
    c, s, irp = _load_rope_cs(f_p, fi, fb, fk, D, RDH, RS)
    qe, qo = tl.split(tl.reshape(q, (GH, D // 2, 2)))
    c2, s2, m2 = c[None, :], s[None, :], irp[None, :]
    qr = tl.interleave(
        tl.where(m2, qe * c2 - qo * s2, qe), tl.where(m2, qo * c2 + qe * s2, qo)
    )
    _rot_quant_store(
        qr.to(tl.bfloat16).to(tl.float32), w_p, qp, wp, rows, D, fmax, True
    )


def _indexer_q_rope_fp8_quant_fold_impl(
    q_bf16: torch.Tensor,
    weights: torch.Tensor,
    freqs_cis: torch.Tensor,
    rope_head_dim: int,
    *,
    group_heads: int | None = None,
    allow_cuda: bool = True,
    out_q_fp8: torch.Tensor | None = None,
    out_w_fold: torch.Tensor | None = None,
):
    qb, rhd = q_bf16, rope_head_dim
    assert qb.dim() == 4 and qb.shape[-1] == INDEXER_HEAD_DIM
    assert qb.dtype == torch.bfloat16 and qb.is_cuda
    assert weights.shape == qb.shape[:3] and 0 < rhd <= qb.shape[-1] and rhd % 2 == 0
    qb = qb.contiguous()
    w = weights if weights.dtype in (torch.bfloat16, torch.float32) else weights.float()
    w, fc = w.contiguous(), freqs_cis.contiguous()
    B, S, H, D = qb.shape
    BSH, dev = B * S * H, qb.device
    if out_q_fp8 is not None:
        oq = out_q_fp8
        assert oq.shape == qb.shape and oq.dtype == torch.float8_e4m3fn
        assert oq.device == dev and oq.is_contiguous()
        qf = oq
    else:
        qf = torch.empty(B, S, H, D, dtype=torch.float8_e4m3fn, device=dev)
    if out_w_fold is not None:
        ow = out_w_fold
        assert ow.shape == w.shape and ow.dtype == torch.float32
        assert ow.device == dev and ow.is_contiguous()
        wf = ow
    else:
        wf = torch.empty(B, S, H, dtype=torch.float32, device=dev)
    if BSH == 0:
        return qf, wf

    ff = fc.view(-1, fc.shape[-1])
    nf = ff.shape[0]
    assert nf > 0 and BSH % nf == 0 and ff.shape[-1] == rhd // 2
    fri, fsn = torch.view_as_real(ff), BSH // nf

    if allow_cuda and group_heads is None:
        op = _get_cuda_indexer_q_rope_op()
        al_ok = (qb.data_ptr() & 15) == 0 == (qf.data_ptr() & 7)
        rp_ok = rhd != 64 or (fri.data_ptr() & 15) == 0
        if op is not None and D == INDEXER_HEAD_DIM and al_ok and rp_ok:
            op(
                qb.view(BSH, D),
                w.view(BSH),
                fri,
                qf.view(BSH, D),
                wf.view(BSH),
                fsn,
                rhd,
                FP8_E4M3_MAX,
            )
            return qf, wf

    if group_heads is not None:
        if group_heads not in (1, 2, 4, 8, 16):
            raise ValueError(f"invalid group_heads={group_heads}")
        sel = group_heads
    elif D == INDEXER_HEAD_DIM:
        ok = lambda c: (c != 16 or BSH >= 65536) and fsn % c == 0 and fsn // c <= 65535
        sel = next((c for c in (16, 8, 4, 2) if ok(c)), 1)
    else:
        sel = 1

    args = (qb, w, fri, qf, wf)
    tail = (fsn, fri.stride(0), fri.stride(1), D, rhd, rhd // 2, D - rhd, FP8_E4M3_MAX)
    if sel > 1 and D == INDEXER_HEAD_DIM and fsn % sel == 0 and fsn // sel <= 65535:
        fast_launch(
            _indexer_q_rope_fp8_fold_group_heads_kernel,
            (nf, fsn // sel),
            *args,
            *tail,
            sel,
            num_warps=4,
        )
    else:
        fast_launch(
            _indexer_q_rope_fp8_fold_kernel, (BSH,), *args, BSH, *tail, num_warps=4
        )
    return qf, wf


def indexer_q_rope_fp8_quant_fold(
    q_bf16: torch.Tensor,
    weights: torch.Tensor,
    freqs_cis: torch.Tensor,
    rope_head_dim: int,
    *,
    group_heads: int | None = None,
    out_q_fp8: torch.Tensor | None = None,
    out_w_fold: torch.Tensor | None = None,
):
    """Fused RoPE + per-(token, head) FP8 quant + scale fold."""
    kw = dict(
        group_heads=group_heads,
        allow_cuda=True,
        out_q_fp8=out_q_fp8,
        out_w_fold=out_w_fold,
    )
    return _indexer_q_rope_fp8_quant_fold_impl(
        q_bf16, weights, freqs_cis, rope_head_dim, **kw
    )
