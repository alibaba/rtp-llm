"""Fused RMSNorm Triton lane for the hy4flash module package.

P1 of the glue-elimination plan (run/glue_elimination_plan.md): the eager
``hy4_rmsnorm`` body costs 5 torch kernels per call (pow / mean / rsqrt /
mul / downcast-mul) plus the fp32 widen copies — 304 norm-side
vectorized/unrolled launches and ~0.7 ms/step at the hack8 baseline, the
largest single-call-count glue family. This module replaces the whole
chain with ONE Triton launch per call.

Kernel-body provenance: the validated core is lifted from the in-repo
precedents — ``fused_kv_write.py``'s latent-norm region (bit-exact at
D=512, CI-pinned) and the dsv41 ``_fused_rmsnorm_rope`` discipline
(int64 pid BEFORE the row-stride multiply; masked BLOCK_D single tile;
var = sum/D not sum/BLOCK_D). Measured bounds from the design probes:
bit-exact at D in {128, 512, 768}; worst 1 bf16 ulp on 2/49152 elements
at D=3072 (Triton lane-sum vs torch tree-reduction order — the same
bound class as ``torch.nn.functional.rms_norm``).

Correctness contract: the multiply order ``(x*inv)*w`` and the single
tail downcast replicate ``hy4_rmsnorm``'s eager rounding exactly; the
add-variant replicates the eager ``(a+b)`` bf16 single-rounding before
the upcast (``s = (a+b) -> bf16 -> f32``).

Graph-capture safety: fixed shapes per call site (D is constexpr; N is
a grid dimension from the host), no D2H, no dynamic shapes — the
per-D JIT happens on the engine's pre-capture warmup forward (every
norm site fires there), the kv-write lifecycle precedent.
"""

import torch

from rtp_llm.models_py.modules.hy4flash._utils import _next_pow2, _supports_pdl

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only pools
    _HAS_TRITON = False

try:
    from triton.language.extra.cuda import (
        gdc_launch_dependents as _gdc_launch_dependents,
    )
except ImportError:  # pragma: no cover - CPU or older Triton
    pass


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["N", "aligned_m"])
    def _hy4_rmsnorm_kernel(
        x_ptr,  # *dtype [N, D] (stride(-1) == 1, row stride row_stride)
        w_ptr,  # *fp32/bf16 [D]
        out_ptr,  # *dtype [N, D]
        q_fp8_ptr,  # *fp8_e4m3 [N, D] (unused when not QUANT_UE8M0)
        q_s_ptr,  # *int32 [D//512, aligned_m] (unused when not QUANT_UE8M0)
        eps,
        N,
        row_stride,
        aligned_m,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        QUANT_UE8M0: tl.constexpr,
        OUT_BF16: tl.constexpr,
        USE_GDC: tl.constexpr = False,
    ):
        """out[n] = ((x[n] * rsqrt(mean(x[n]^2) + eps)) * w).to(x.dtype)"""
        # int64 BEFORE the row-stride multiply: prefill flattens [B, S, D]
        # to [B*S, D]; N can exceed 2^22 and ``pid * row_stride`` silently overflows
        # int32 (the dsv41 _fused_rmsnorm_rope pitfall).
        pid = tl.program_id(0).to(tl.int64)
        d_off = tl.arange(0, BLOCK_D)
        d_mask = d_off < D
        x = tl.load(x_ptr + pid * row_stride + d_off, mask=d_mask, other=0.0).to(
            tl.float32
        )
        w = tl.load(w_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
        if USE_GDC:
            # Release downstream PDL consumer (e.g. iHC Stage-1 WAIT_GDC) early
            # so it preloads residual/weights during this norm's reduction & store.
            _gdc_launch_dependents()
        var = tl.sum(x * x, axis=0) / D  # /D, NOT /BLOCK_D
        inv = tl.rsqrt(var + eps)
        y = x * inv * w  # left-associate (x*inv)*w — the eager order
        yb = y.to(out_ptr.dtype.element_ty)
        if OUT_BF16:
            tl.store(out_ptr + pid * D + d_off, yb, mask=d_mask)
        if QUANT_UE8M0:
            NUM_G4: tl.constexpr = D // 512
            PAD_G4: tl.constexpr = BLOCK_D // 512
            yf = yb.to(tl.float32)
            xg = tl.reshape(yf, (PAD_G4, 4, 128))
            am = tl.maximum(tl.max(tl.abs(xg), axis=2), 1e-4)
            bits = (am / 448.0).to(tl.int32, bitcast=True)
            exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
            scale_f = (exp << 23).to(tl.float32, bitcast=True)
            qf = tl.clamp(xg / scale_f[:, :, None], -448.0, 448.0).to(tl.float8e4nv)
            tl.store(
                q_fp8_ptr + pid * D + d_off,
                tl.reshape(qf, (BLOCK_D,)),
                mask=d_mask,
            )
            sh = tl.arange(0, 4) * 8
            packed = tl.sum((exp & 0xFF) << sh[None, :], axis=1)
            g4 = tl.arange(0, PAD_G4)
            tl.store(q_s_ptr + g4 * aligned_m + pid, packed, mask=g4 < NUM_G4)

    @triton.jit(do_not_specialize=["N"])
    def _hy4_add_rmsnorm_kernel(
        a_ptr,  # *dtype [N, D] flat view (contiguous)
        b_ptr,  # *dtype [N, D] flat view (contiguous)
        w_ptr,  # *fp32/bf16 [D]
        out_ptr,  # *dtype [N, D]
        eps,
        N,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_GDC: tl.constexpr = False,
    ):
        """out[n] = norm(a[n] + b[n]) — the eager add's bf16 single
        rounding is replicated: both halves upcast, summed in f32, then
        rounded to bf16 and re-upcast BEFORE the norm math (the eager
        ``(a+b)`` tensor is bf16 and ``hy4_rmsnorm`` upcasts it)."""
        pid = tl.program_id(0).to(tl.int64)
        d_off = tl.arange(0, BLOCK_D)
        d_mask = d_off < D
        a = tl.load(a_ptr + pid * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + pid * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
        if USE_GDC:
            _gdc_launch_dependents()
        # (a+b) rounded to bf16 then upcast — the eager sum's exact
        # rounding, replicated without materializing the intermediate.
        s = (a + b).to(tl.bfloat16).to(tl.float32)
        var = tl.sum(s * s, axis=0) / D
        inv = tl.rsqrt(var + eps)
        y = s * inv * w
        tl.store(
            out_ptr + pid * D + d_off,
            y.to(out_ptr.dtype.element_ty),
            mask=d_mask,
        )

    @triton.jit(do_not_specialize=["N", "aligned_m"])
    def _hy4_add_rmsnorm_with_sum_kernel(
        a_ptr,  # *dtype [N, D] contiguous
        b_ptr,  # *dtype [N, D] contiguous
        w_ptr,  # *fp32/bf16 [D]
        sum_ptr,  # *dtype [N, D] (a + b)
        out_ptr,  # *dtype [N, D] norm(a + b)
        q_fp8_ptr,  # *fp8_e4m3 [N, D] (unused when not QUANT_UE8M0)
        q_s_ptr,  # *int32 [D//512, aligned_m] (unused when not QUANT_UE8M0)
        eps,
        N,
        aligned_m,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        QUANT_UE8M0: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        """Fuses residual update ``sum = (a + b).to(bf16)`` AND ``norm(sum)``
        (+ optional UE8M0 FP8 quant) into ONE launch, eliminating both the
        separate residual add kernel, HBM re-read, and standalone FP8 quant."""
        pid = tl.program_id(0).to(tl.int64)
        d_off = tl.arange(0, BLOCK_D)
        d_mask = d_off < D
        a = tl.load(a_ptr + pid * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + pid * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        s_bf16 = (a + b).to(sum_ptr.dtype.element_ty)
        tl.store(sum_ptr + pid * D + d_off, s_bf16, mask=d_mask)
        s = s_bf16.to(tl.float32)
        var = tl.sum(s * s, axis=0) / D
        inv = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
        yb = (s * inv * w).to(out_ptr.dtype.element_ty)
        if OUT_BF16:
            tl.store(out_ptr + pid * D + d_off, yb, mask=d_mask)
        if QUANT_UE8M0:
            NUM_G4: tl.constexpr = D // 512
            PAD_G4: tl.constexpr = BLOCK_D // 512
            yf = yb.to(tl.float32)
            xg = tl.reshape(yf, (PAD_G4, 4, 128))
            am = tl.maximum(tl.max(tl.abs(xg), axis=2), 1e-4)
            bits = (am / 448.0).to(tl.int32, bitcast=True)
            exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
            scale_f = (exp << 23).to(tl.float32, bitcast=True)
            qf = tl.clamp(xg / scale_f[:, :, None], -448.0, 448.0).to(tl.float8e4nv)
            tl.store(
                q_fp8_ptr + pid * D + d_off,
                tl.reshape(qf, (BLOCK_D,)),
                mask=d_mask,
            )
            sh = tl.arange(0, 4) * 8
            packed = tl.sum((exp & 0xFF) << sh[None, :], axis=1)
            g4 = tl.arange(0, PAD_G4)
            tl.store(q_s_ptr + g4 * aligned_m + pid, packed, mask=g4 < NUM_G4)

    @triton.jit
    def _hy4_dual_rmsnorm_cat_kernel(
        a_ptr,  # *dtype [N, D] contiguous
        wa_ptr,  # *fp32/bf16 [D]
        b_ptr,  # *dtype [N, D] contiguous
        wb_ptr,  # *fp32/bf16 [D]
        out_ptr,  # *dtype [N, 2 * D] contiguous
        eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fuses ``cat([rmsnorm(a, wa), rmsnorm(b, wb)], dim=-1)`` into ONE launch."""
        pid = tl.program_id(0).to(tl.int64)
        d_off = tl.arange(0, BLOCK_D)
        d_mask = d_off < D
        a = tl.load(a_ptr + pid * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        inv_a = tl.rsqrt(tl.sum(a * a, axis=0) / D + eps)
        wa = tl.load(wa_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
        ya = a * inv_a * wa

        b = tl.load(b_ptr + pid * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        inv_b = tl.rsqrt(tl.sum(b * b, axis=0) / D + eps)
        wb = tl.load(wb_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
        yb = b * inv_b * wb

        out_base = out_ptr + pid * (2 * D)
        tl.store(out_base + d_off, ya.to(out_ptr.dtype.element_ty), mask=d_mask)
        tl.store(out_base + D + d_off, yb.to(out_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit(do_not_specialize=["N"])
    def _hy4_rmsnorm_3072_kernel(
        x_ptr,  # *dtype [N, 3072] contiguous
        w_ptr,  # *fp32/bf16 [3072]
        out_ptr,  # *dtype [N, 3072] contiguous
        eps,
        N,
        USE_GDC: tl.constexpr = False,
    ):
        """Unmasked 3x1024 RMSNorm specialized for Hy4-Flash D=3072: eliminates
        the 25% masked lane waste of BLOCK_D=4096 (-13% latency at prefill
        T=16384 while preserving early PDL release for downstream iHC Stage-1)."""
        pid = tl.program_id(0).to(tl.int64)
        c = tl.arange(0, 1024)
        xb = x_ptr + pid * 3072
        x0 = tl.load(xb + c).to(tl.float32)
        x1 = tl.load(xb + 1024 + c).to(tl.float32)
        x2 = tl.load(xb + 2048 + c).to(tl.float32)
        w0 = tl.load(w_ptr + c).to(tl.float32)
        w1 = tl.load(w_ptr + 1024 + c).to(tl.float32)
        w2 = tl.load(w_ptr + 2048 + c).to(tl.float32)
        if USE_GDC:
            _gdc_launch_dependents()
        inv = tl.rsqrt(tl.sum(x0 * x0 + x1 * x1 + x2 * x2, axis=0) / 3072.0 + eps)
        ob = out_ptr + pid * 3072
        tl.store(ob + c, (x0 * inv * w0).to(out_ptr.dtype.element_ty))
        tl.store(ob + 1024 + c, (x1 * inv * w1).to(out_ptr.dtype.element_ty))
        tl.store(ob + 2048 + c, (x2 * inv * w2).to(out_ptr.dtype.element_ty))


def _can_use_norm_kernel(x: torch.Tensor, gamma: torch.Tensor) -> bool:
    """Gate: CUDA + contiguous rows + 1-D gamma matching D + D <= 8192
    (single-tile BLOCK_D covering both Hy4-flash D=3072 and Hy4 D=6144).
    Every gate-miss takes the eager body below verbatim."""
    if not _HAS_TRITON or not x.is_cuda or x.device.type != "cuda":
        return False
    if x.dim() == 0 or not x.is_contiguous():
        return False
    d = x.shape[-1]
    if d < 1 or d > 8192 or not gamma.is_contiguous() or gamma.dim() != 1:
        return False
    return gamma.numel() == d


def _num_warps(block_d: int) -> int:
    if block_d >= 8192:
        return 16
    if block_d >= 2048:
        return 8
    if block_d <= 128:
        return 1
    return 4


def rmsnorm_fused(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    """Triton arm of ``hy4_rmsnorm`` — ONE launch. Caller gates via
    ``_can_use_norm_kernel``; bit-exact vs the eager body at the pinned
    geometries (see module docstring for the D=3072 1-ulp bound)."""
    d = x.shape[-1]
    flat = x.view(-1, d)
    n = flat.shape[0]
    out = torch.empty_like(flat)
    if d == 3072:
        _hy4_rmsnorm_3072_kernel[(n,)](
            flat,
            gamma,
            out,
            eps,
            n,
            USE_GDC=_supports_pdl(x.device),
            num_warps=4 if n >= 1024 else 8,
        )
        return out.view(x.shape)
    block_d = _next_pow2(d)
    _hy4_rmsnorm_kernel[(n,)](
        flat,
        gamma,
        out,
        out,
        out,
        eps,
        n,
        d,
        1,
        D=d,
        BLOCK_D=block_d,
        QUANT_UE8M0=False,
        OUT_BF16=True,
        USE_GDC=_supports_pdl(x.device),
        num_warps=_num_warps(block_d),
    )
    return out.view(x.shape)


def rmsnorm_strided(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    """``hy4_rmsnorm`` accepting uniform-row-stride slices (e.g. from concat GEMMs)."""
    if (
        _HAS_TRITON
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.dim() in (2, 3)
        and x.stride(-1) == 1
        and gamma.is_cuda
        and gamma.dim() == 1
        and gamma.is_contiguous()
        and gamma.numel() == int(x.shape[-1])
        and 1 <= int(x.shape[-1]) <= 8192
    ):
        d = int(x.shape[-1])
        if x.dim() == 2:
            flat = x
        else:
            b, s, _ = x.shape
            if b == 1 or s == 1 or x.stride(0) == s * x.stride(1):
                flat = x.view(b * s, d)
            else:
                flat = x.reshape(-1, d).contiguous()
        n = int(flat.shape[0])
        out = torch.empty((n, d), dtype=x.dtype, device=x.device)
        if n > 0:
            block_d = _next_pow2(d)
            _hy4_rmsnorm_kernel[(n,)](
                flat,
                gamma,
                out,
                out,
                out,
                eps,
                n,
                int(flat.stride(0)),
                1,
                D=d,
                BLOCK_D=block_d,
                QUANT_UE8M0=False,
                OUT_BF16=True,
                num_warps=_num_warps(block_d),
            )
        return out.view(*x.shape)
    from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm

    return hy4_rmsnorm(x, gamma, eps)


def rmsnorm_ue8m0(
    x: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    *,
    return_bf16: bool = True,
):
    """Fused ``hy4_rmsnorm`` + DeepGEMM UE8M0 group-128 quant in ONE launch.
    Returns ``(norm_bf16_or_None, q_fp8 [T, D], q_s [T, D//512])`` or
    ``(None, None, None)`` if ineligible."""
    if (
        not _can_use_norm_kernel(x, gamma)
        or x.dtype != torch.bfloat16
        or torch.is_grad_enabled()
        or torch.version.hip is not None
    ):
        return None, None, None
    d = int(x.shape[-1])
    if d % 512 != 0:
        return None, None, None
    flat = x.view(-1, d)
    n = int(flat.shape[0])
    if n == 0:
        return None, None, None
    aligned_m = ((n + 3) // 4) * 4
    num_k4 = d // 512
    norm_out = (
        torch.empty_like(flat)
        if return_bf16
        else torch.empty(1, dtype=torch.bfloat16, device=x.device)
    )
    q_fp8 = torch.empty((n, d), dtype=torch.float8_e4m3fn, device=x.device)
    q_s_raw = torch.empty((num_k4, aligned_m), dtype=torch.int32, device=x.device)
    block_d = _next_pow2(d)
    _hy4_rmsnorm_kernel[(n,)](
        flat,
        gamma,
        norm_out,
        q_fp8,
        q_s_raw,
        eps,
        n,
        d,
        aligned_m,
        D=d,
        BLOCK_D=block_d,
        QUANT_UE8M0=True,
        OUT_BF16=return_bf16,
        num_warps=_num_warps(block_d),
    )
    bf16_ret = norm_out.view(x.shape) if return_bf16 else None
    return bf16_ret, q_fp8, q_s_raw.transpose(0, 1)[:n, :]


def add_rmsnorm_fused(
    a: torch.Tensor, b: torch.Tensor, gamma: torch.Tensor, eps: float
) -> torch.Tensor:
    """Triton arm of the ``(a + b) -> rmsnorm`` chain (the MoE combine
    tail): ONE launch replacing the eager add + 5-kernel norm chain.
    Replicates the eager bf16 add rounding before the norm math."""
    d = a.shape[-1]
    fa = a.view(-1, d)
    fb = b.view(-1, d)
    n = fa.shape[0]
    out = torch.empty_like(fa)
    block_d = _next_pow2(d)
    _hy4_add_rmsnorm_kernel[(n,)](
        fa,
        fb,
        gamma,
        out,
        eps,
        n,
        D=d,
        BLOCK_D=block_d,
        USE_GDC=_supports_pdl(a.device),
        num_warps=_num_warps(block_d),
    )
    return out.view(a.shape)


def add_rmsnorm(
    a: torch.Tensor, b: torch.Tensor, gamma: torch.Tensor, eps: float
) -> torch.Tensor:
    """Gated dispatch for the MoE combine tail: fused when both addends
    are kernel-eligible tensors of identical shape/dtype, else the eager
    chain verbatim (handles the scalar-shared / shape-mismatch tails)."""
    if (
        _can_use_norm_kernel(a, gamma)
        and torch.is_tensor(b)
        and b.shape == a.shape
        and b.dtype == a.dtype
        and b.is_contiguous()
    ):
        return add_rmsnorm_fused(a, b, gamma, eps)
    combined = a + b
    from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm

    return hy4_rmsnorm(combined, gamma, eps)


def add_rmsnorm_with_sum(
    a: torch.Tensor,
    b: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    *,
    return_fp8_ue8m0: bool = False,
    return_bf16: bool = True,
):
    """Fused residual ``(a + b).to(bf16)`` + ``rmsnorm(a + b, gamma, eps)``
    (+ optional DeepGEMM UE8M0 group-128 quant) in ONE launch."""
    can_triton = (
        _can_use_norm_kernel(a, gamma)
        and torch.is_tensor(b)
        and b.shape == a.shape
        and b.dtype == a.dtype
        and b.is_contiguous()
    )
    if can_triton:
        d = int(a.shape[-1])
        fa = a.view(-1, d)
        fb = b.view(-1, d)
        n = int(fa.shape[0])
        quant = (
            return_fp8_ue8m0
            and a.dtype == torch.bfloat16
            and (d % 512) == 0
            and n > 0
            and not torch.is_grad_enabled()
            and torch.version.hip is None
        )
        sum_out = torch.empty_like(fa)
        block_d = _next_pow2(d)
        if quant:
            aligned_m = ((n + 3) // 4) * 4
            num_k4 = d // 512
            norm_out = (
                torch.empty_like(fa)
                if return_bf16
                else torch.empty(1, dtype=torch.bfloat16, device=a.device)
            )
            q_fp8 = torch.empty((n, d), dtype=torch.float8_e4m3fn, device=a.device)
            q_s_raw = torch.empty(
                (num_k4, aligned_m), dtype=torch.int32, device=a.device
            )
            _hy4_add_rmsnorm_with_sum_kernel[(n,)](
                fa,
                fb,
                gamma,
                sum_out,
                norm_out,
                q_fp8,
                q_s_raw,
                eps,
                n,
                aligned_m,
                D=d,
                BLOCK_D=block_d,
                QUANT_UE8M0=True,
                OUT_BF16=return_bf16,
                num_warps=_num_warps(block_d),
            )
            return (
                sum_out.view(a.shape),
                norm_out.view(a.shape) if return_bf16 else None,
                q_fp8,
                q_s_raw.transpose(0, 1)[:n, :],
            )
        norm_out = torch.empty_like(fa)
        _hy4_add_rmsnorm_with_sum_kernel[(n,)](
            fa,
            fb,
            gamma,
            sum_out,
            norm_out,
            norm_out,
            norm_out,
            eps,
            n,
            1,
            D=d,
            BLOCK_D=block_d,
            QUANT_UE8M0=False,
            OUT_BF16=True,
            num_warps=_num_warps(block_d),
        )
        if return_fp8_ue8m0:
            return sum_out.view(a.shape), norm_out.view(a.shape), None, None
        return sum_out.view(a.shape), norm_out.view(a.shape)
    from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm

    combined = a + b
    normed = hy4_rmsnorm(combined, gamma, eps)
    if return_fp8_ue8m0:
        return combined, normed, None, None
    return combined, normed


def dual_rmsnorm_cat(
    a: torch.Tensor,
    wa: torch.Tensor,
    b: torch.Tensor,
    wb: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused ``cat([hy4_rmsnorm(a, wa, eps), hy4_rmsnorm(b, wb, eps)], dim=-1)``
    in ONE Triton launch."""
    if (
        _can_use_norm_kernel(a, wa)
        and _can_use_norm_kernel(b, wb)
        and b.shape == a.shape
        and b.dtype == a.dtype
        and wa.device == a.device
        and wb.device == a.device
    ):
        d = a.shape[-1]
        fa = a.view(-1, d)
        fb = b.view(-1, d)
        n = fa.shape[0]
        out = torch.empty((n, 2 * d), dtype=a.dtype, device=a.device)
        block_d = _next_pow2(d)
        _hy4_dual_rmsnorm_cat_kernel[(n,)](
            fa,
            wa,
            fb,
            wb,
            out,
            eps,
            D=d,
            BLOCK_D=block_d,
            num_warps=_num_warps(block_d),
        )
        return out.view(*a.shape[:-1], 2 * d)
    from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm

    return torch.cat(
        (hy4_rmsnorm(a, wa, eps), hy4_rmsnorm(b, wb, eps)),
        dim=-1,
    )
