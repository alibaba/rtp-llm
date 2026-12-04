"""Fused RMSNorm Triton lane for the hy4flash module package."""
import torch
from rtp_llm.models_py.modules.hy4flash._utils import _next_pow2, _supports_pdl
try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only pools
    _HAS_TRITON = False
try:
    from triton.language.extra.cuda import (gdc_launch_dependents as _gdc_launch_dependents,)
except ImportError:  # pragma: no cover - CPU or older Triton
    pass
if _HAS_TRITON:
    @triton.jit(do_not_specialize=["N", "aligned_m"])
    def _hy4_rmsnorm_kernel(x_ptr, w_ptr, out_ptr, q_fp8_ptr, q_s_ptr, eps, N, row_stride, aligned_m, D: tl.constexpr,
        BLOCK_D: tl.constexpr, QUANT_UE8M0: tl.constexpr, OUT_BF16: tl.constexpr, USE_GDC: tl.constexpr = False,):
        """out[n] = ((x[n] * rsqrt(mean(x[n]^2) + eps)) * w).to(x.dtype)"""
        pid = tl.program_id(0).to(tl.int64)
        d_off = tl.arange(0, BLOCK_D)
        d_mask = d_off < D
        x = tl.load(x_ptr + pid * row_stride + d_off, mask=d_mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
        if USE_GDC:
            _gdc_launch_dependents()
        var = tl.sum(x * x, axis=0) / D
        inv = tl.rsqrt(var + eps)
        y = x * inv * w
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
            tl.store(q_fp8_ptr + pid * D + d_off, tl.reshape(qf, (BLOCK_D,)), mask=d_mask,)
            sh = tl.arange(0, 4) * 8
            packed = tl.sum((exp & 0xFF) << sh[None, :], axis=1)
            g4 = tl.arange(0, PAD_G4)
            tl.store(q_s_ptr + g4 * aligned_m + pid, packed, mask=g4 < NUM_G4)
    @triton.jit(do_not_specialize=["N"])
    def _hy4_add_rmsnorm_kernel(a_ptr, b_ptr, w_ptr, out_ptr, eps, N, D: tl.constexpr, BLOCK_D: tl.constexpr,
        USE_GDC: tl.constexpr = False,):
        "out[n] = norm(a[n] + b[n]) — the eager add's bf16 single"
        pid = tl.program_id(0).to(tl.int64)
        d_off = tl.arange(0, BLOCK_D)
        d_mask = d_off < D
        a = tl.load(a_ptr + pid * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + pid * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
        if USE_GDC:
            _gdc_launch_dependents()
        s = (a + b).to(tl.bfloat16).to(tl.float32)
        var = tl.sum(s * s, axis=0) / D
        inv = tl.rsqrt(var + eps)
        y = s * inv * w
        tl.store(out_ptr + pid * D + d_off, y.to(out_ptr.dtype.element_ty), mask=d_mask,)
    @triton.jit(do_not_specialize=["N", "aligned_m"])
    def _hy4_add_rmsnorm_with_sum_kernel(a_ptr, b_ptr, w_ptr, sum_ptr, out_ptr, q_fp8_ptr, q_s_ptr, eps, N, aligned_m,
        D: tl.constexpr, BLOCK_D: tl.constexpr, QUANT_UE8M0: tl.constexpr, OUT_BF16: tl.constexpr,):
        'Fuses residual update ``sum = (a + b).to(bf16)`` AND ``norm(sum)``'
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
            tl.store(q_fp8_ptr + pid * D + d_off, tl.reshape(qf, (BLOCK_D,)), mask=d_mask,)
            sh = tl.arange(0, 4) * 8
            packed = tl.sum((exp & 0xFF) << sh[None, :], axis=1)
            g4 = tl.arange(0, PAD_G4)
            tl.store(q_s_ptr + g4 * aligned_m + pid, packed, mask=g4 < NUM_G4)
    @triton.jit
    def _hy4_dual_rmsnorm_cat_kernel(a_ptr, wa_ptr, b_ptr, wb_ptr, out_ptr, eps, D: tl.constexpr,
        BLOCK_D: tl.constexpr,):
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
def _can_use_norm_kernel(x: torch.Tensor, gamma: torch.Tensor) -> bool:
    'Gate: CUDA + contiguous rows + 1-D gamma matching D + D <= 8192'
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
    d = x.shape[-1]
    flat = x.view(-1, d)
    n = flat.shape[0]
    out = torch.empty_like(flat)
    block_d = _next_pow2(d)
    _hy4_rmsnorm_kernel[(n,)](flat, gamma, out, out, out, eps, n, d, 1,
        D=d, BLOCK_D=block_d, QUANT_UE8M0=False, OUT_BF16=True,
        USE_GDC=_supports_pdl(x.device), num_warps=_num_warps(block_d),)
    return out.view(x.shape)
def rmsnorm_strided(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    """``hy4_rmsnorm`` accepting uniform-row-stride slices (e.g. from concat GEMMs)."""
    if (_HAS_TRITON and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and x.dim() in (2, 3)
        and x.stride(-1) == 1 and gamma.is_cuda and gamma.dim() == 1 and gamma.is_contiguous()
        and gamma.numel() == int(x.shape[-1]) and 1 <= int(x.shape[-1]) <= 8192):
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
        if (n > 0 and torch.version.hip is None and not torch.is_grad_enabled() and gamma.dtype == x.dtype
            and flat.is_contiguous()):
            try:
                import flashinfer
                out = torch.empty((n, d), dtype=x.dtype, device=x.device)
                flashinfer.norm.rmsnorm(flat, gamma, eps=float(eps), out=out)
                return out.view(*x.shape)
            except Exception:
                pass
        out = torch.empty((n, d), dtype=x.dtype, device=x.device)
        if n > 0:
            block_d = _next_pow2(d)
            _hy4_rmsnorm_kernel[(n,)](flat, gamma, out, out, out, eps, n, int(flat.stride(0)), 1, D=d,
                BLOCK_D=block_d, QUANT_UE8M0=False, OUT_BF16=True, num_warps=_num_warps(block_d),)
        return out.view(*x.shape)
    from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
    return hy4_rmsnorm(x, gamma, eps)
def rmsnorm_ue8m0(x: torch.Tensor, gamma: torch.Tensor, eps: float, *, return_bf16: bool = True,):
    'Fused ``hy4_rmsnorm`` + DeepGEMM UE8M0 group-128 quant in ONE launch.'
    if (not _can_use_norm_kernel(x, gamma) or x.dtype != torch.bfloat16 or torch.is_grad_enabled()
        or torch.version.hip is not None):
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
    norm_out = (torch.empty_like(flat) if return_bf16 else torch.empty(1, dtype=torch.bfloat16, device=x.device))
    q_fp8 = torch.empty((n, d), dtype=torch.float8_e4m3fn, device=x.device)
    q_s_raw = torch.empty((num_k4, aligned_m), dtype=torch.int32, device=x.device)
    block_d = _next_pow2(d)
    _hy4_rmsnorm_kernel[(n,)](flat, gamma, norm_out, q_fp8, q_s_raw, eps, n, d, aligned_m, D=d, BLOCK_D=block_d,
        QUANT_UE8M0=True, OUT_BF16=return_bf16, num_warps=_num_warps(block_d),)
    bf16_ret = norm_out.view(x.shape) if return_bf16 else None
    return bf16_ret, q_fp8, q_s_raw.transpose(0, 1)[:n, :]
def add_rmsnorm_fused(a: torch.Tensor, b: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    'Triton arm of the ``(a + b) -> rmsnorm`` chain (the MoE combine'
    d = a.shape[-1]
    fa = a.view(-1, d)
    fb = b.view(-1, d)
    n = fa.shape[0]
    out = torch.empty_like(fa)
    block_d = _next_pow2(d)
    _hy4_add_rmsnorm_kernel[(n,)](fa, fb, gamma, out, eps, n, D=d, BLOCK_D=block_d, USE_GDC=_supports_pdl(a.device),
        num_warps=_num_warps(block_d),)
    return out.view(a.shape)
def add_rmsnorm(a: torch.Tensor, b: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    'Gated dispatch for the MoE combine tail: fused when both addends'
    if (_can_use_norm_kernel(a, gamma) and torch.is_tensor(b) and b.shape == a.shape and b.dtype == a.dtype
        and b.is_contiguous()):
        return add_rmsnorm_fused(a, b, gamma, eps)
    combined = a + b
    from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
    return hy4_rmsnorm(combined, gamma, eps)
def add_rmsnorm_with_sum(a: torch.Tensor, b: torch.Tensor, gamma: torch.Tensor, eps: float, *,
    return_fp8_ue8m0: bool = False, return_bf16: bool = True,):
    'Fused residual ``(a + b).to(bf16)`` + ``rmsnorm(a + b, gamma, eps)``'
    can_triton = (_can_use_norm_kernel(a, gamma) and torch.is_tensor(b) and b.shape == a.shape and b.dtype == a.dtype
        and b.is_contiguous())
    if can_triton:
        d = int(a.shape[-1])
        fa = a.view(-1, d)
        fb = b.view(-1, d)
        n = int(fa.shape[0])
        quant = (return_fp8_ue8m0 and a.dtype == torch.bfloat16 and (d % 512) == 0 and n > 0
            and not torch.is_grad_enabled() and torch.version.hip is None)
        sum_out = torch.empty_like(fa)
        block_d = _next_pow2(d)
        if quant:
            aligned_m = ((n + 3) // 4) * 4
            num_k4 = d // 512
            norm_out = (torch.empty_like(fa) if return_bf16 else torch.empty(1, dtype=torch.bfloat16, device=a.device)
                )
            q_fp8 = torch.empty((n, d), dtype=torch.float8_e4m3fn, device=a.device)
            q_s_raw = torch.empty((num_k4, aligned_m), dtype=torch.int32, device=a.device)
            _hy4_add_rmsnorm_with_sum_kernel[(n,)](fa, fb, gamma, sum_out, norm_out, q_fp8, q_s_raw, eps, n,
                aligned_m, D=d, BLOCK_D=block_d, QUANT_UE8M0=True, OUT_BF16=return_bf16,
                num_warps=_num_warps(block_d),)
            return (sum_out.view(a.shape), norm_out.view(a.shape) if return_bf16 else None, q_fp8,
                q_s_raw.transpose(0, 1)[:n, :],)
        norm_out = torch.empty_like(fa)
        _hy4_add_rmsnorm_with_sum_kernel[(n,)](fa, fb, gamma, sum_out, norm_out, norm_out, norm_out, eps, n, 1, D=d,
            BLOCK_D=block_d, QUANT_UE8M0=False, OUT_BF16=True, num_warps=_num_warps(block_d),)
        if return_fp8_ue8m0:
            return sum_out.view(a.shape), norm_out.view(a.shape), None, None
        return sum_out.view(a.shape), norm_out.view(a.shape)
    from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
    combined = a + b
    normed = hy4_rmsnorm(combined, gamma, eps)
    if return_fp8_ue8m0:
        return combined, normed, None, None
    return combined, normed
def dual_rmsnorm_cat(a: torch.Tensor, wa: torch.Tensor, b: torch.Tensor, wb: torch.Tensor, eps: float,
    ) -> torch.Tensor:
    'Fused ``cat([hy4_rmsnorm(a, wa, eps), hy4_rmsnorm(b, wb, eps)], dim=-1)``'
    if (_can_use_norm_kernel(a, wa) and _can_use_norm_kernel(b, wb) and b.shape == a.shape and b.dtype == a.dtype
        and wa.device == a.device and wb.device == a.device):
        d = a.shape[-1]
        fa = a.view(-1, d)
        fb = b.view(-1, d)
        n = fa.shape[0]
        out = torch.empty((n, 2 * d), dtype=a.dtype, device=a.device)
        block_d = _next_pow2(d)
        _hy4_dual_rmsnorm_cat_kernel[(n,)](fa, wa, fb, wb, out, eps, D=d, BLOCK_D=block_d,
            num_warps=_num_warps(block_d),)
        return out.view(*a.shape[:-1], 2 * d)
    from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
    return torch.cat((hy4_rmsnorm(a, wa, eps), hy4_rmsnorm(b, wb, eps)), dim=-1,)
