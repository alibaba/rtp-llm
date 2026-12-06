"""RoPE-only Triton kernel for DeepSeek-V4 indexer prefill."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_DEFAULT_GROUP_HEADS = 8


@triton.jit
def _rope_only_kernel(
    xp,
    fp,
    rs,
    fn: tl.constexpr,
    fsb,
    fsk,
    RDH: tl.constexpr,
    INV: tl.constexpr,
    BRDH: tl.constexpr,
    GH: tl.constexpr,
):
    pid, po = tl.program_id(0).to(tl.int64), tl.arange(0, BRDH)
    fidx, m = pid // (fn // GH), po < RDH
    rows = xp + (pid * GH + tl.arange(0, GH))[:, None] * rs
    ro, io = 2 * po, 2 * po + 1
    re, im = tl.load(rows + ro[None, :], mask=m[None, :], other=0.0).to(
        tl.float32
    ), tl.load(rows + io[None, :], mask=m[None, :], other=0.0).to(tl.float32)
    fb = fp + fidx * fsb + po * fsk
    c, s = tl.load(fb, mask=m, other=1.0), tl.load(fb + 1, mask=m, other=0.0)
    if INV:
        s = -s
    tl.store(rows + ro[None, :], re * c[None, :] - im * s[None, :], mask=m[None, :])
    tl.store(rows + io[None, :], re * s[None, :] + im * c[None, :], mask=m[None, :])


def rope_only_inplace(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    *,
    inverse: bool = False,
    group_heads: int | None = None,
) -> torch.Tensor:
    """Apply RoPE in-place to ``x`` (typically ``q[..., -rd:]``)."""
    if x.numel() == 0 or freqs_cis.numel() == 0:
        return x
    assert (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and x.dim() >= 2
        and x.stride(-1) == 1
    )
    RD = x.shape[-1]
    assert RD % 2 == 0
    N, ff = x.numel() // RD, (
        freqs_cis if freqs_cis.is_contiguous() else freqs_cis.contiguous()
    ).view(-1, freqs_cis.shape[-1])
    N_freq = ff.shape[0]
    assert N % N_freq == 0 and ff.shape[-1] == RD // 2
    fn, fr = N // N_freq, torch.view_as_real(ff)
    sgh = _DEFAULT_GROUP_HEADS if group_heads is None else group_heads
    gh = sgh if (sgh in (2, 4, 8) and fn % sgh == 0 and RD <= 128) else 1
    _rope_only_kernel[(N // gh,)](
        x,
        fr,
        x.stride(-2),
        fn=fn,
        fsb=fr.stride(0),
        fsk=fr.stride(1),
        RDH=RD // 2,
        INV=inverse,
        BRDH=triton.next_power_of_2(RD // 2),
        GH=gh,
        num_warps=4,
    )
    return x
