"""Fused RMSNorm + partial RoPE Triton kernel for DeepSeek-V4."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

try:
    from rtp_llm.models_py.triton_kernels.fast_launch import fast_launch
except ImportError:  # pragma: no cover

    def fast_launch(jit_fn, grid, *args, **kwargs):
        return jit_fn[grid](*args, **kwargs)


@functools.lru_cache(maxsize=16)
def _get_dummy_rmsnorm_weight(device: torch.device) -> torch.Tensor:
    return torch.empty(1, dtype=torch.float32, device=device)


@functools.cache
def _get_cuda_rmsnorm_rope_op():
    try:
        from rtp_llm.ops import rtp_llm_ops

        return rtp_llm_ops.dsv4_fused_rmsnorm_rope
    except Exception:
        return None


@triton.jit
def _load_cs(
    freqs_ptr,
    pos_ptr,
    fidx,
    fs_b,
    fs_k,
    max_pos,
    cs_idx,
    mask,
    HAS_POS: tl.constexpr,
    INVERSE: tl.constexpr,
):
    ridx = (
        tl.maximum(tl.minimum(tl.load(pos_ptr + fidx).to(tl.int64), max_pos - 1), 0)
        if HAS_POS
        else fidx
    )
    fb = freqs_ptr + ridx * fs_b + cs_idx * fs_k
    sin = tl.load(fb + 1, mask=mask, other=0.0)
    return tl.load(fb, mask=mask, other=1.0), (-sin if INVERSE else sin)


@triton.jit(do_not_specialize=["max_pos"])
def _fused_rmsnorm_rope_kernel(
    x_ptr,
    w_ptr,
    freqs_ptr,
    pos_ptr,
    out_ptr,
    xs_n,
    os_n,
    fsn: tl.constexpr,
    fs_b,
    fs_k,
    max_pos,
    D: tl.constexpr,
    RD: tl.constexpr,
    RDH: tl.constexpr,
    NOPE_OFF: tl.constexpr,
    INVERSE: tl.constexpr,
    EPS: tl.constexpr,
    HAS_W: tl.constexpr,
    HAS_POS: tl.constexpr,
    BD: tl.constexpr,
    BRD: tl.constexpr,
    BRDH: tl.constexpr,
    EVEN_NOPE: tl.constexpr,
    GH: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    fidx, rows, doff = pid // (fsn // GH), pid * GH + tl.arange(0, GH), tl.arange(0, BD)
    dm = doff < D
    x_rows, out_rows = x_ptr + rows[:, None] * xs_n, out_ptr + rows[:, None] * os_n
    x = tl.load(x_rows + doff[None, :], mask=dm[None, :], other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=1) / D + EPS)
    y = x * inv[:, None]
    if HAS_W:
        y = y * tl.load(w_ptr + doff, mask=dm, other=0.0).to(tl.float32)[None, :]
    if RD == 0:
        tl.store(out_rows + doff[None, :], y, mask=dm[None, :])
    elif EVEN_NOPE:
        NP: tl.constexpr = BD // 2
        rp = tl.arange(0, NP) - (NOPE_OFF // 2)
        ir = (rp >= 0) & (rp < RDH)
        c, s = _load_cs(
            freqs_ptr,
            pos_ptr,
            fidx,
            fs_b,
            fs_k,
            max_pos,
            tl.where(ir, rp, 0),
            ir,
            HAS_POS,
            INVERSE,
        )
        ye, yo = tl.split(tl.reshape(y, (GH, NP, 2)))
        r1 = tl.where(ir[None, :], ye * c[None, :] - yo * s[None, :], ye)
        r2 = tl.where(ir[None, :], ye * s[None, :] + yo * c[None, :], yo)
        tl.store(out_rows + doff[None, :], tl.interleave(r1, r2), mask=dm[None, :])
    else:
        if NOPE_OFF > 0:
            tl.store(
                out_rows + doff[None, :], y, mask=(dm & (doff < NOPE_OFF))[None, :]
            )
        po, ro = tl.arange(0, BRDH), tl.arange(0, BRD)
        c, s = _load_cs(
            freqs_ptr,
            pos_ptr,
            fidx,
            fs_b,
            fs_k,
            max_pos,
            po,
            po < RDH,
            HAS_POS,
            INVERSE,
        )
        rm = ro < RD
        yr = (
            tl.load(x_rows + (NOPE_OFF + ro)[None, :], mask=rm[None, :], other=0.0).to(
                tl.float32
            )
            * inv[:, None]
        )
        if HAS_W:
            yr = (
                yr
                * tl.load(w_ptr + NOPE_OFF + ro, mask=rm, other=0.0).to(tl.float32)[
                    None, :
                ]
            )
        ye, yo = tl.split(tl.reshape(yr, (GH, BRDH, 2)))
        tl.store(
            out_rows + (NOPE_OFF + ro)[None, :],
            tl.interleave(
                ye * c[None, :] - yo * s[None, :], ye * s[None, :] + yo * c[None, :]
            ),
            mask=rm[None, :],
        )


def fused_rmsnorm_rope(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    freqs_cis: torch.Tensor,
    rope_head_dim: int,
    *,
    eps: float = 1e-6,
    inverse: bool = False,
    out: torch.Tensor | None = None,
    inplace: bool = False,
    group_heads: int | None = None,
    position_ids: torch.Tensor | None = None,
    _allow_cuda: bool = True,
) -> torch.Tensor:
    """Fused RMSNorm-over-last-dim + partial RoPE on the final ``rope_head_dim`` cols."""
    assert (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and x.is_contiguous()
        and freqs_cis.is_contiguous()
    )
    assert not (out is not None and inplace), "out and inplace are mutually exclusive"
    orig_shape, D = x.shape, x.shape[-1]
    assert rope_head_dim % 2 == 0 and rope_head_dim <= D
    x_flat = x.view(-1, D)
    N = x_flat.shape[0]
    if inplace:
        out_flat = x_flat
    elif out is not None:
        assert (
            out.shape == x.shape
            and out.dtype == x.dtype
            and out.is_cuda
            and out.is_contiguous()
        )
        out_flat = out.view(-1, D)
    else:
        out_flat = torch.empty_like(x_flat)
    if N == 0:
        return out_flat.view(*orig_shape)
    if weight is not None:
        assert (
            weight.shape == (D,)
            and weight.is_contiguous()
            and weight.is_cuda
            and weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
        )
    if position_ids is not None:
        assert freqs_cis.dim() == 2
        pf = position_ids.reshape(-1).to(device=x.device)
        pf = (
            pf if pf.dtype in (torch.int32, torch.int64) else pf.to(torch.int32)
        ).contiguous()
        N_freq, freqs_ri, has_pos = pf.shape[0], torch.view_as_real(freqs_cis), True
        max_pos = freqs_ri.shape[0]
        assert N % N_freq == 0 and freqs_ri.shape[1:] == (rope_head_dim // 2, 2)
    else:
        pf, max_pos, has_pos = None, 1, False
        freqs_ri = torch.view_as_real(freqs_cis.view(-1, freqs_cis.shape[-1]))
        N_freq = freqs_ri.shape[0]
        assert N % N_freq == 0 and freqs_ri.shape == (N_freq, rope_head_dim // 2, 2)
    fsn = N // N_freq
    if (
        _allow_cuda
        and group_heads is None
        and (op := _get_cuda_rmsnorm_rope_op()) is not None
    ):
        ok_ptrs = (
            (x_flat.data_ptr() & 15) == 0
            and (out_flat.data_ptr() & 15) == 0
            and (weight is None or (weight.data_ptr() & 15) == 0)
        )
        if (
            x.dtype == torch.bfloat16
            and (weight is None or weight.dtype in (torch.bfloat16, torch.float32))
            and D <= 1024
            and (D % 8) == 0
            and ok_ptrs
            and (rope_head_dim != 64 or (freqs_ri.data_ptr() & 15) == 0)
        ):
            op(x_flat, weight, freqs_ri, pf, out_flat, fsn, rope_head_dim, eps, inverse)
            return out_flat.view(*orig_shape)
    BD, BRD = triton.next_power_of_2(D), triton.next_power_of_2(max(rope_head_dim, 2))
    assert BD <= 4096
    gh = (
        group_heads
        if group_heads is not None
        else next(
            (g for g in (8, 4, 2) if D <= 512 and g * D <= 2048 and fsn % g == 0), 1
        )
    )
    if gh not in (1, 2, 4, 8):
        raise ValueError(f"invalid group_heads={gh}; expected 1, 2, 4, or 8")
    if gh > 1 and (D > 512 or fsn % gh != 0):
        gh = 1
    wt = weight if weight is not None else _get_dummy_rmsnorm_weight(x.device)
    nw = 8 if (BD > 512 or (gh > 1 and gh * BD >= 4096)) else 4
    fast_launch(
        _fused_rmsnorm_rope_kernel,
        (N // gh,),
        x_flat,
        wt,
        freqs_ri,
        pf,
        out_flat,
        x_flat.stride(0),
        out_flat.stride(0),
        fsn=fsn,
        fs_b=freqs_ri.stride(0),
        fs_k=freqs_ri.stride(1),
        max_pos=max_pos,
        D=D,
        RD=rope_head_dim,
        RDH=rope_head_dim // 2,
        NOPE_OFF=D - rope_head_dim,
        INVERSE=inverse,
        EPS=eps,
        HAS_W=weight is not None,
        HAS_POS=has_pos,
        BD=BD,
        BRD=BRD,
        BRDH=BRD // 2,
        EVEN_NOPE=(rope_head_dim > 0) and (D % 2) == 0,
        GH=gh,
        num_warps=nw,
        num_stages=1,
    )
    return out_flat.view(*orig_shape)


def _fused_rmsnorm_rope_triton(*args, **kwargs) -> torch.Tensor:
    return fused_rmsnorm_rope(*args, _allow_cuda=False, **kwargs)
