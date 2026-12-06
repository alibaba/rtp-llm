"""DeepSeek-V4 fused inverse-RoPE + per-token-group FP8 quant — single Triton kernel."""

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


_FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)


@functools.cache
def _get_cuda_inv_rope_fp8_quant_op():
    try:
        from rtp_llm.ops import rtp_llm_ops

        return rtp_llm_ops.dsv4_fused_inv_rope_fp8_quant
    except Exception:
        return None


@functools.cache
def _is_blackwell_idx(idx: int) -> bool:
    try:
        return torch.cuda.get_device_capability(idx)[0] >= 10
    except Exception:
        return False


def _is_blackwell(device) -> bool:
    try:
        return _is_blackwell_idx(
            device.index if device.index is not None else torch.cuda.current_device()
        )
    except Exception:
        return False


@triton.jit
def _quant_fp8_ue8m0_ieee(xc, fp8_max: tl.constexpr, eps: tl.constexpr):
    rb = (tl.maximum(tl.max(tl.abs(xc), axis=1), eps) * (1.0 / fp8_max)).to(
        tl.int32, bitcast=True
    )
    exp = tl.minimum(tl.maximum(((rb >> 23) & 0xFF) + ((rb & 0x7FFFFF) != 0), 1), 254)
    inv = tl.where(exp == 254, 1 << 22, (254 - exp) << 23).to(tl.float32, bitcast=True)
    return tl.clamp(xc * inv[:, None], -fp8_max, fp8_max).to(tl.float8e4nv), exp


@triton.jit(do_not_specialize=["num_tokens", "ss_k", "max_pos"])
def _fused_inv_rope_fp8_quant_group_heads(
    o_ptr,
    freqs_ptr,
    pos_ptr,
    fp8_ptr,
    scale_ptr,
    num_tokens,
    max_pos,
    q_len_per_b: tl.constexpr,
    heads_per_group: tl.constexpr,
    os_t,
    os_h,
    fs_b,
    fs_k,
    f8_g,
    f8_t,
    ss_g,
    ss_k,
    fp8_max: tl.constexpr,
    eps: tl.constexpr,
    QGS: tl.constexpr,
    CHUNKS: tl.constexpr,
    ROPE_START: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HPC: tl.constexpr,
    HAS_POS: tl.constexpr,
):
    ptok, g = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    h_idx = tl.program_id(2).to(tl.int64) * HPC + tl.arange(0, HPC)
    sc_base = scale_ptr + g * ss_g + ptok
    if ptok >= num_tokens:
        tl.store(sc_base + h_idx * ss_k, tl.zeros((HPC,), dtype=tl.int32))
        return
    HD: tl.constexpr = CHUNKS * QGS
    HALF: tl.constexpr = QGS // 2
    o_base = o_ptr + ptok * os_t + (g * heads_per_group + h_idx[:, None]) * os_h
    f_base = fp8_ptr + g * f8_g + ptok * f8_t + h_idx[:, None] * HD
    q_off, packed = tl.arange(0, QGS), tl.zeros((HPC,), dtype=tl.int32)
    for cidx in tl.static_range(CHUNKS - 1):
        cols = cidx * QGS + q_off
        xq, exp = _quant_fp8_ue8m0_ieee(
            tl.load(o_base + cols[None, :]).to(tl.float32), fp8_max, eps
        )
        tl.store(f_base + cols[None, :], xq)
        packed = packed | (exp << (cidx * 8))
    b_idx = ptok // q_len_per_b
    frow = (
        tl.maximum(tl.minimum(tl.load(pos_ptr + b_idx).to(tl.int64), max_pos - 1), 0)
        if HAS_POS
        else b_idx
    )
    rp = tl.arange(0, HALF) - (ROPE_START // 2)
    is_r = (rp >= 0) & (rp < (ROPE_DIM // 2))
    fb = freqs_ptr + frow * fs_b + tl.where(is_r, rp, 0) * fs_k
    cos_v, sin_v = tl.load(fb, mask=is_r, other=1.0), tl.load(
        fb + 1, mask=is_r, other=0.0
    )
    lc = (CHUNKS - 1) * QGS + q_off
    xe, xo = tl.split(
        tl.reshape(tl.load(o_base + lc[None, :]).to(tl.float32), (HPC, HALF, 2))
    )
    r1 = tl.where(is_r[None, :], xe * cos_v[None, :] + xo * sin_v[None, :], xe)
    r2 = tl.where(is_r[None, :], xo * cos_v[None, :] - xe * sin_v[None, :], xo)
    lq, exp_l = _quant_fp8_ue8m0_ieee(tl.interleave(r1, r2), fp8_max, eps)
    tl.store(f_base + lc[None, :], lq)
    tl.store(sc_base + h_idx * ss_k, packed | (exp_l << ((CHUNKS - 1) * 8)))


def _slice_buf(
    buf: torch.Tensor | None, dtype: torch.dtype, ng: int, M: int, w: int
) -> torch.Tensor | None:
    if buf is None:
        return None
    assert (
        buf.dtype == dtype
        and buf.shape[0] == ng
        and buf.shape[1] >= M
        and buf.shape[2] == w
    )
    return buf[:, :M, :]


def fused_inv_rope_fp8_quant(
    o: torch.Tensor,
    freqs_cis_per_b: torch.Tensor,
    n_groups: int,
    heads_per_group: int,
    nope_dim: int,
    rope_head_dim: int,
    quant_group_size: int = 128,
    eps: float = 1e-10,
    fp8_buf: torch.Tensor | None = None,
    scale_buf: torch.Tensor | None = None,
    impl: str | None = None,
    heads_per_cta: int | None = None,
    position_ids: torch.Tensor | None = None,
):
    """Fused inverse-RoPE + block-scaled FP8 quant returning ``(o_fp8, o_scale)``."""
    assert (
        o.is_cuda
        and o.dtype == torch.bfloat16
        and o.is_contiguous()
        and o.dim() in (3, 4)
    )
    assert (
        freqs_cis_per_b.is_cuda
        and freqs_cis_per_b.dtype == torch.complex64
        and freqs_cis_per_b.is_contiguous()
    )
    B, S, M, o_flat = (
        (o.shape[0], o.shape[1], o.shape[0] * o.shape[1], o.view(-1, *o.shape[2:]))
        if o.dim() == 4
        else (o.shape[0], 1, o.shape[0], o)
    )
    H, D = o.shape[-2], o.shape[-1]
    if position_ids is not None:
        assert freqs_cis_per_b.dim() == 2
        pf = position_ids.reshape(-1).to(device=o.device)
        pf = (
            pf if pf.dtype in (torch.int32, torch.int64) else pf.to(torch.int32)
        ).contiguous()
        pr = int(pf.shape[0])
        assert pr > 0 and M % pr == 0, f"M={M} incompatible with pos_rows={pr}"
        q_len_per_b, max_pos, has_pos = (
            (1 if pr == M else (S if o.dim() == 4 and pr == B else M // pr)),
            int(freqs_cis_per_b.shape[0]),
            True,
        )
    else:
        pf, max_pos, has_pos, fr = None, 1, False, int(freqs_cis_per_b.shape[0])
        assert (o.dim() != 4 or fr in (B, M)) and M % fr == 0
        q_len_per_b = (
            1 if (o.dim() == 4 and fr == M) else (S if o.dim() == 4 else M // fr)
        )
    assert (
        H == n_groups * heads_per_group
        and D == nope_dim + rope_head_dim
        and D % quant_group_size == 0
    )
    assert (
        rope_head_dim % 2 == 0
        and nope_dim % quant_group_size == (quant_group_size - rope_head_dim)
        and freqs_cis_per_b.shape[-1] == rope_head_dim // 2
    )
    assert (chunks := D // quant_group_size) <= 4
    d_per_g, packed_sf_k, tma_M = (
        heads_per_group * D,
        (heads_per_group * D // quant_group_size) // chunks,
        ((M + 3) // 4) * 4,
    )
    fp8_work = _slice_buf(fp8_buf, torch.float8_e4m3fn, n_groups, M, d_per_g)
    if fp8_work is None:
        fp8_work = torch.empty(
            (n_groups, M, d_per_g), dtype=torch.float8_e4m3fn, device=o.device
        )
    scale_work = _slice_buf(scale_buf, torch.int32, n_groups, M, packed_sf_k)
    if scale_work is None:
        scale_work = torch.empty(
            n_groups * packed_sf_k * tma_M, dtype=torch.int32, device=o.device
        ).as_strided((n_groups, M, packed_sf_k), (packed_sf_k * tma_M, 1, tma_M))
    if M == 0:
        return fp8_work.transpose(0, 1), scale_work.transpose(0, 1)
    tma_M, cuda_op = scale_work.stride(2), _get_cuda_inv_rope_fp8_quant_op()
    vals8 = (
        o_flat.stride(0),
        o_flat.stride(1),
        fp8_work.data_ptr(),
        fp8_work.stride(0),
        fp8_work.stride(1),
    )
    can_cuda = (
        cuda_op is not None
        and D == 512
        and nope_dim == 448
        and rope_head_dim == 64
        and quant_group_size == 128
        and o_flat.stride(2) == fp8_work.stride(2) == scale_work.stride(1) == 1
        and all((v & 7) == 0 for v in vals8)
        and (o_flat.data_ptr() & 15) == 0
        and (freqs_cis_per_b.data_ptr() & 15) == 0
    )
    sel = impl.lower() if impl is not None else ("cuda" if can_cuda else "optimized")
    if sel == "cuda":
        if not can_cuda:
            raise ValueError(
                "impl='cuda' requested but CUDA kernel/constraints unavailable"
            )
        st = (
            min(int(scale_buf.shape[1]), int(tma_M))
            if scale_buf is not None
            else int(tma_M)
        )
        cuda_op(
            o_flat,
            torch.view_as_real(freqs_cis_per_b),
            pf,
            fp8_work,
            scale_work,
            q_len_per_b,
            n_groups,
            heads_per_group,
            nope_dim,
            rope_head_dim,
            quant_group_size,
            _FP8_E4M3_MAX,
            eps,
            st,
        )
    elif sel in ("optimized", "legacy"):
        hpc = (
            1
            if sel == "legacy"
            else (
                heads_per_cta
                if heads_per_cta is not None
                else (8 if _is_blackwell(o.device) else 2)
            )
        )
        if hpc not in (1, 2, 4, 8):
            raise ValueError(f"invalid heads_per_cta={hpc}; expected 1, 2, 4, or 8")
        hpc, freqs_ri = (1 if heads_per_group % hpc != 0 else hpc), torch.view_as_real(
            freqs_cis_per_b
        )
        fast_launch(
            _fused_inv_rope_fp8_quant_group_heads,
            (tma_M, n_groups, heads_per_group // hpc),
            o_flat,
            freqs_ri,
            pf,
            fp8_work,
            scale_work,
            M,
            max_pos,
            q_len_per_b=q_len_per_b,
            heads_per_group=heads_per_group,
            os_t=o_flat.stride(0),
            os_h=o_flat.stride(1),
            fs_b=freqs_ri.stride(0),
            fs_k=freqs_ri.stride(1),
            f8_g=fp8_work.stride(0),
            f8_t=fp8_work.stride(1),
            ss_g=scale_work.stride(0),
            ss_k=scale_work.stride(2),
            fp8_max=_FP8_E4M3_MAX,
            eps=eps,
            QGS=quant_group_size,
            CHUNKS=chunks,
            ROPE_START=nope_dim % quant_group_size,
            ROPE_DIM=rope_head_dim,
            HPC=hpc,
            HAS_POS=has_pos,
            num_warps=1 if sel == "legacy" else min(8, max(2, (hpc * D) // 512)),
            num_stages=1,
        )
    else:
        raise ValueError(f"invalid impl={sel!r}; expected legacy|optimized|cuda")
    return fp8_work.transpose(0, 1), scale_work.transpose(0, 1)


def fused_inv_rope_fp8_quant_legacy(*args, **kwargs):
    kwargs["impl"] = "legacy"
    return fused_inv_rope_fp8_quant(*args, **kwargs)


def fused_inv_rope_fp8_quant_optimized(*args, **kwargs):
    kwargs["impl"] = "optimized"
    return fused_inv_rope_fp8_quant(*args, **kwargs)
