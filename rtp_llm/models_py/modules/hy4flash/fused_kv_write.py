"""Hy4-flash fused KV-write and Q/KV norm+RoPE Triton kernels."""
from __future__ import annotations
from typing import Optional
import torch
try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments
    _HAS_TRITON = False
if _HAS_TRITON:
    from rtp_llm.models_py.modules.hy4flash.paged_kernels import (_quantize_mla_nope_ue8m0_1d,)
    @triton.jit
    def _hy4_fused_kv_norm_rope_kernel(x_ptr, w_ptr, cos_ptr, sin_ptr, out_ptr, x_stride_n, out_stride_n,
        cos_stride_n, sin_stride_n, NORM_DIM: tl.constexpr, RD_HALF: tl.constexpr, ROPE_OFFSET: tl.constexpr,
        EPS: tl.constexpr, QUANT_FREQS: tl.constexpr, BLOCK_D: tl.constexpr,):
        'out[n, 0:NORM_DIM] = ((x*inv) * w).to(bf16) with inv = rsqrt('
        pid = tl.program_id(0).to(tl.int64)
        x_row = x_ptr + pid * x_stride_n
        out_row = out_ptr + pid * out_stride_n
        d_off = tl.arange(0, BLOCK_D)
        d_mask = d_off < NORM_DIM
        x = tl.load(x_row + d_off, mask=d_mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / NORM_DIM
        inv = tl.rsqrt(var + EPS)
        w = tl.load(w_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
        y = x * inv * w
        tl.store(out_row + d_off, y.to(out_ptr.dtype.element_ty), mask=d_mask)
        pair_off = tl.arange(0, RD_HALF)
        real_off = ROPE_OFFSET + 2 * pair_off
        imag_off = real_off + 1
        real = tl.load(x_row + real_off).to(tl.float32)
        imag = tl.load(x_row + imag_off).to(tl.float32)
        cos = tl.load(cos_ptr + pid * cos_stride_n + pair_off)
        sin = tl.load(sin_ptr + pid * sin_stride_n + pair_off)
        if QUANT_FREQS:
            cos = cos.to(x_ptr.dtype.element_ty).to(tl.float32)
            sin = sin.to(x_ptr.dtype.element_ty).to(tl.float32)
        new_real = real * cos - imag * sin
        new_imag = real * sin + imag * cos
        tl.store(out_row + real_off, new_real.to(out_ptr.dtype.element_ty))
        tl.store(out_row + imag_off, new_imag.to(out_ptr.dtype.element_ty))
_MAX_NORM_DIM = 4096
def _next_pow2(n: int) -> int:
    'triton-free next_power_of_2 (the hc_pre _tile_width convention: no'
    return 1 << max(n - 1, 0).bit_length()
def _shape_ctx(t: torch.Tensor, *, extra: str = "") -> str:
    base = (f"shape={tuple(t.shape)}, stride={tuple(t.stride())}, " f"dtype={t.dtype}, device={t.device}")
    return f"{base}, {extra}" if extra else base
def _can_use_fused_kv_write(x: torch.Tensor) -> bool:
    'Availability gate: bf16 CUDA non-HIP, no-grad, non-empty, contiguous,'
    if not _HAS_TRITON:
        return False
    if not x.is_cuda:
        return False
    if torch.version.hip is not None:
        return False
    if torch.is_grad_enabled():
        return False
    if x.dtype != torch.bfloat16:
        return False
    if x.dim() != 3:
        return False
    if x.numel() == 0:
        return False
    if not x.is_contiguous():
        return False
    return True
def _launch_fused_kv_norm_rope(x2d: torch.Tensor, w: torch.Tensor, cos2d: torch.Tensor, sin2d: torch.Tensor,
    out2d: torch.Tensor, *, tokens: int, norm_dim: int, rd_half: int, rope_offset: int, eps: float, block: int,
    quant_freqs: bool, enable_fp_fusion: bool, num_warps: int,):
    'The Triton seam (the ``_launch_hc_pre`` convention): everything that'
    if not _HAS_TRITON:
        raise RuntimeError("HY4_FUSED_KV_TRITON: triton is unavailable; the fused KV-write " "kernel requires it. "
            + _shape_ctx(x2d, extra=f"tokens={tokens}, norm_dim={norm_dim}"))
    _hy4_fused_kv_norm_rope_kernel[(tokens,)](x2d, w, cos2d, sin2d, out2d, x2d.stride(0), out2d.stride(0),
        cos2d.stride(0), sin2d.stride(0), NORM_DIM=norm_dim, RD_HALF=rd_half, ROPE_OFFSET=rope_offset, EPS=eps,
        QUANT_FREQS=quant_freqs, BLOCK_D=block, num_warps=num_warps, enable_fp_fusion=enable_fp_fusion,)
def _check_weight_contract(x: torch.Tensor, weight: torch.Tensor, norm_dim: int):
    'Fail-loud weight checks (the kernel indexes raw flat offsets — a'
    if (weight.dtype not in (torch.float32, torch.bfloat16) or not weight.is_contiguous()):
        raise RuntimeError("HY4_FUSED_KV_WEIGHT: the fused KV-write kernel requires a "
            "contiguous fp32/bf16 kv_a_ln gamma; got dtype="
            f"{weight.dtype}, shape={tuple(weight.shape)}, contiguous="
            f"{weight.is_contiguous()}, device={weight.device}. This is an "
            "upstream weight bug (the loader keeps norm gammas dense). " + _shape_ctx(x, extra=f"norm_dim={norm_dim}")
            )
    if weight.device != x.device:
        raise RuntimeError("HY4_FUSED_KV_DEVICE: the fused KV-write operands live on "
            f"different devices: x={x.device}, weight={weight.device}. " + _shape_ctx(x, extra=f"norm_dim={norm_dim}")
            )
def _check_freqs_contract(x, cos, sin, lead, rd: int):
    'Fail-loud cos/sin checks: fp32, contiguous, per-token [lead..., rd]'
    for name, t in (("cos", cos), ("sin", sin)):
        if t.dtype != torch.float32:
            raise RuntimeError(f"HY4_FUSED_KV_FREQS: the fused KV-write kernel requires "
                f"fp32 {name} tables (the Hy4Rope.cos_sin output contract); "
                f"got {name}.dtype={t.dtype}, {name}.shape={tuple(t.shape)}. " + _shape_ctx(x, extra=f"rd={rd}"))
        if not t.is_contiguous():
            raise RuntimeError("HY4_FUSED_KV_FREQS: the fused KV-write kernel requires "
                f"contiguous {name} tables; got {name}.shape="
                f"{tuple(t.shape)}, {name}.stride={tuple(t.stride())}. The "
                "kernel reads raw flat offsets and would silently mis-read "
                "a strided table. " + _shape_ctx(x, extra=f"rd={rd}"))
        if t.dim() != 3 or tuple(t.shape) != lead + (rd,):
            raise RuntimeError("HY4_FUSED_KV_FREQS: the fused KV-write kernel requires "
                f"{name} shaped {lead + (rd,)} (the per-token duplicated-"
                f"halves table for x {tuple(x.shape)}); got {name}.shape="
                f"{tuple(t.shape)}. " + _shape_ctx(x, extra=f"rd={rd}"))
        if t.device != x.device:
            raise RuntimeError("HY4_FUSED_KV_DEVICE: the fused KV-write operands live on "
                f"different devices: x={x.device}, {name}={t.device}. " + _shape_ctx(x, extra=f"rd={rd}"))
def _check_out_contract(x: torch.Tensor, out: torch.Tensor | None):
    'Fail-loud ``out`` checks: shape/dtype/contiguity/device must match'
    if out is None:
        return
    if (tuple(out.shape) != tuple(x.shape) or out.dtype != x.dtype or not out.is_contiguous()):
        raise RuntimeError("HY4_FUSED_KV_OUT: the fused KV-write ``out`` must be a "
            f"contiguous {tuple(x.shape)} {x.dtype} tensor; got "
            f"shape={tuple(out.shape)}, dtype={out.dtype}, contiguous=" f"{out.is_contiguous()}. " + _shape_ctx(x))
    if out.device != x.device:
        raise RuntimeError("HY4_FUSED_KV_DEVICE: the fused KV-write operands live on "
            f"different devices: x={x.device}, out={out.device}. " + _shape_ctx(x))
def fused_kv_norm_rope(x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, eps: float,
    out: torch.Tensor | None = None,) -> torch.Tensor | None:
    'Fused KV-write row: rmsnorm over the latent region [0, NORM_DIM) +'
    if not _can_use_fused_kv_write(x):
        return None
    if weight is None:
        return None
    d_row = int(x.shape[-1])
    norm_dim = int(weight.numel())
    rd = d_row - norm_dim
    if norm_dim <= 0 or rd <= 0 or rd % 2 != 0 or norm_dim > _MAX_NORM_DIM:
        return None
    rd_half = rd // 2
    lead = tuple(x.shape[:-1])
    _check_weight_contract(x, weight, norm_dim)
    _check_freqs_contract(x, cos, sin, lead, rd)
    _check_out_contract(x, out)
    tokens = x.numel() // d_row
    x2d = x.view(tokens, d_row)
    out2d = out.view(tokens, d_row) if out is not None else torch.empty_like(x2d)
    cos2d = cos.reshape(tokens, rd)
    sin2d = sin.reshape(tokens, rd)
    block = _next_pow2(norm_dim)
    try:
        with torch.inference_mode():
            _launch_fused_kv_norm_rope(x2d, weight, cos2d, sin2d, out2d, tokens=tokens, norm_dim=norm_dim,
                rd_half=rd_half, rope_offset=norm_dim, eps=eps, block=block, quant_freqs=True, enable_fp_fusion=False,
                num_warps=4 if block <= 512 else 8,)
    except Exception as e:
        raise RuntimeError("HY4_FUSED_KV_LAUNCH: hy4 fused_kv_norm_rope Triton kernel " "failed: " + _shape_ctx(x,
            extra=(f"tokens={tokens}, d_row={d_row}, norm_dim={norm_dim}, " f"rd={rd}, eps={eps}, block={block}, "
            f"cos.shape={tuple(cos.shape)}, sin.shape={tuple(sin.shape)} " f"cause={type(e).__name__}: {e}"),)) from e
    return out2d.view(x.shape)
if _HAS_TRITON:
    @triton.jit
    def _hy4_q_rope_kernel(q_ptr, k_ptr, cos_ptr, sin_ptr, qout_ptr, kout_ptr, S, q_s0, q_s1, q_sH, k_s0, k_s1, k_sH,
        H: tl.constexpr, KH: tl.constexpr, R: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_I: tl.constexpr,):
        pid = tl.program_id(0).to(tl.int64)
        b_s = pid // S
        s = pid % S
        tok = b_s * S + s
        q_row = q_ptr + b_s * q_s0 + s * q_s1
        offs_i = tl.arange(0, BLOCK_I)
        imask = offs_i < R // 2
        cq = tl.load(cos_ptr + tok * R + offs_i, mask=imask, other=0.0)
        sq = tl.load(sin_ptr + tok * R + offs_i, mask=imask, other=0.0)
        cq = cq.to(tl.bfloat16).to(tl.float32)
        sq = sq.to(tl.bfloat16).to(tl.float32)
        offs_h = tl.arange(0, BLOCK_H)
        hmask = offs_h < H
        e_ptr = q_row + offs_h[:, None] * q_sH + 2 * offs_i[None, :]
        o_ptr = e_ptr + 1
        m2 = hmask[:, None] & imask[None, :]
        qe = tl.load(e_ptr, mask=m2, other=0.0).to(tl.float32)
        qo = tl.load(o_ptr, mask=m2, other=0.0).to(tl.float32)
        oe = qe * cq[None, :] - qo * sq[None, :]
        oo = qo * cq[None, :] + qe * sq[None, :]
        obase = qout_ptr + tok * H * R
        tl.store(obase + offs_h[:, None] * R + 2 * offs_i[None, :], oe.to(qout_ptr.dtype.element_ty), mask=m2,)
        tl.store(obase + offs_h[:, None] * R + 2 * offs_i[None, :] + 1, oo.to(qout_ptr.dtype.element_ty), mask=m2,)
        if KH > 0:
            k_row = k_ptr + b_s * k_s0 + s * k_s1
            ke = tl.load(k_row + 2 * offs_i, mask=imask, other=0.0).to(tl.float32)
            ko = tl.load(k_row + 2 * offs_i + 1, mask=imask, other=0.0).to(tl.float32)
            keo = ke * cq - ko * sq
            koo = ko * cq + ke * sq
            kob = kout_ptr + tok * KH * R
            tl.store(kob + 2 * offs_i, keo.to(kout_ptr.dtype.element_ty), mask=imask)
            tl.store(kob + 2 * offs_i + 1, koo.to(kout_ptr.dtype.element_ty), mask=imask)
def _valid_rope_freqs(cos: torch.Tensor, sin: torch.Tensor, B: int, S: int, rope_dim: int) -> bool:
    return (cos.is_cuda and sin.is_cuda and cos.dtype == torch.float32 and sin.dtype == torch.float32
        and cos.dim() == 3 and cos.shape[0] in (1, B) and tuple(cos.shape[1:]) == (S, rope_dim)
        and tuple(sin.shape) == tuple(cos.shape) and cos.stride() == sin.stride() and cos.stride(2) == 1
        and cos.stride(1) == rope_dim and (cos.shape[0] <= 1 or cos.stride(0) in (0, S * rope_dim)))
def _can_use_q_rope(q, k, cos, sin) -> bool:
    if not _HAS_TRITON or not q.is_cuda or torch.is_grad_enabled():
        return False
    if q.dtype != torch.bfloat16:
        return False
    if q.dim() != 4 or q.stride(3) != 1:
        return False
    R = q.shape[-1]
    if R % 2 != 0 or R > 512:
        return False
    lead = tuple(q.shape[:-2])
    for t in (cos, sin):
        if t.dtype != torch.float32 or not t.is_contiguous() or t.dim() != 3:
            return False
        if tuple(t.shape) != lead + (R,):
            return False
    if k is not None:
        if k.dtype != torch.bfloat16 or k.dim() != 4 or k.stride(3) != 1:
            return False
        if tuple(k.shape[:-2]) != lead or k.shape[-1] != R:
            return False
    return True
def fused_q_rope(q, k, cos, sin):
    'P4 Triton arm of ``apply_hy4_rope`` — q (and optionally k) rotated'
    B, S, H, R = q.shape
    qout = torch.empty(B, S, H, R, dtype=q.dtype, device=q.device)
    kout = None
    kh = 0
    if k is not None:
        kh = k.shape[2]
        kout = torch.empty_like(k)
    BLOCK_H = _next_pow2(max(H, 16))
    BLOCK_I = _next_pow2(max(R // 2, 16))
    _hy4_q_rope_kernel[(B * S,)](q, k if k is not None else q, cos, sin, qout, kout if kout is not None else qout, S,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0) if k is not None else 0,
        k.stride(1) if k is not None else 0, k.stride(2) if k is not None else 0, H=H, KH=kh, R=R, BLOCK_H=BLOCK_H,
        BLOCK_I=BLOCK_I, num_warps=4,)
    return qout, kout
if _HAS_TRITON:
    @triton.jit
    def _hy4_q_rope_strided_out_kernel(q_ptr, cos_ptr, sin_ptr, out_ptr, pad_ptr, S, q_s0, q_s1, q_sH, c_s0, c_s1,
        out_sT, out_sH, pad_sT, pad_sH, H: tl.constexpr, Q_HEADS: tl.constexpr, R: tl.constexpr, PAD_D: tl.constexpr,
        BH: tl.constexpr, BLOCK_I: tl.constexpr, POW2_R: tl.constexpr, ZERO_PAD: tl.constexpr,):
        '2D-grid (B*S, cdiv(Q_HEADS, BH)) interleaved Q-RoPE writing directly'
        pid = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1)
        b = pid // S
        s = pid % S
        h0 = pid_h * BH
        offs_h = h0 + tl.arange(0, BH)
        if ZERO_PAD:
            if h0 >= H:
                pmask = (offs_h >= H) & (offs_h < Q_HEADS)
                offs_c = tl.arange(0, 64)
                z = tl.zeros((BH, 64), dtype=pad_ptr.dtype.element_ty)
                pbase = pad_ptr + pid * pad_sT + offs_h[:, None] * pad_sH
                for col in tl.static_range(0, PAD_D, 64):
                    cmask = (col + offs_c) < PAD_D
                    tl.store(pbase + (col + offs_c)[None, :], z, mask=pmask[:, None] & cmask[None, :],)
                return
        q_row = q_ptr + b * q_s0 + s * q_s1
        c_off = b * c_s0 + s * c_s1
        hmask = offs_h < H
        if POW2_R:
            offs_r = tl.arange(0, R)
            offs_i = tl.arange(0, R // 2)
            cq = tl.load(cos_ptr + c_off + offs_i).to(tl.bfloat16).to(tl.float32)
            sq = tl.load(sin_ptr + c_off + offs_i).to(tl.bfloat16).to(tl.float32)
            qv = tl.load(q_row + offs_h[:, None] * q_sH + offs_r[None, :], mask=hmask[:, None], other=0.0,
                ).to(tl.float32)
            qe, qo = tl.split(tl.reshape(qv, (BH, R // 2, 2)))
            oe = qe * cq[None, :] - qo * sq[None, :]
            oo = qo * cq[None, :] + qe * sq[None, :]
            ov = tl.reshape(tl.join(oe, oo), (BH, R))
            tl.store(out_ptr + pid * out_sT + offs_h[:, None] * out_sH + offs_r[None, :],
                ov.to(out_ptr.dtype.element_ty), mask=hmask[:, None],)
        else:
            offs_i = tl.arange(0, BLOCK_I)
            imask = offs_i < R // 2
            cq = (tl.load(cos_ptr + c_off + offs_i, mask=imask, other=0.0).to(tl.bfloat16).to(tl.float32))
            sq = (tl.load(sin_ptr + c_off + offs_i, mask=imask, other=0.0).to(tl.bfloat16).to(tl.float32))
            m2 = hmask[:, None] & imask[None, :]
            e_ptr = q_row + offs_h[:, None] * q_sH + 2 * offs_i[None, :]
            qe = tl.load(e_ptr, mask=m2, other=0.0).to(tl.float32)
            qo = tl.load(e_ptr + 1, mask=m2, other=0.0).to(tl.float32)
            oe = qe * cq[None, :] - qo * sq[None, :]
            oo = qo * cq[None, :] + qe * sq[None, :]
            o_base = (out_ptr + pid * out_sT + offs_h[:, None] * out_sH + 2 * offs_i[None, :])
            tl.store(o_base, oe.to(out_ptr.dtype.element_ty), mask=m2)
            tl.store(o_base + 1, oo.to(out_ptr.dtype.element_ty), mask=m2)
        if ZERO_PAD:
            if h0 + BH > H:
                pmask = (offs_h >= H) & (offs_h < Q_HEADS)
                offs_c = tl.arange(0, 64)
                z = tl.zeros((BH, 64), dtype=pad_ptr.dtype.element_ty)
                pbase = pad_ptr + pid * pad_sT + offs_h[:, None] * pad_sH
                for col in tl.static_range(0, PAD_D, 64):
                    cmask = (col + offs_c) < PAD_D
                    tl.store(pbase + (col + offs_c)[None, :], z, mask=pmask[:, None] & cmask[None, :],)
    @triton.jit
    def _hy4_layernorm_partial_rope_kernel(x_ptr, w_ptr, b_ptr, cos_ptr, sin_ptr, out_ptr, starts_ptr, table_ptr,
        flags_ptr, S, x_sT, c_s0, c_s1, WIDTH, N_BLOCKS, D: tl.constexpr, R: tl.constexpr, SEQ: tl.constexpr,
        ROW: tl.constexpr, EPS: tl.constexpr, PAGED: tl.constexpr, VALIDATE: tl.constexpr,):
        'Fused LayerNorm(D=128) + trailing-64 interleaved M-RoPE (+ optional'
        pid = tl.program_id(0).to(tl.int64)
        b = pid // S
        s = pid % S
        offs_d = tl.arange(0, D)
        x = tl.load(x_ptr + pid * x_sT + offs_d).to(tl.float32)
        mean = tl.sum(x, axis=0) / D
        xc = x - mean
        var = tl.sum(xc * xc, axis=0) / D
        inv = tl.rsqrt(var + EPS)
        w = tl.load(w_ptr + offs_d).to(tl.float32)
        bias = tl.load(b_ptr + offs_d).to(tl.float32)
        normed = (xc * inv * w + bias).to(tl.bfloat16).to(tl.float32)
        pe_all, po_all = tl.split(tl.reshape(normed, (D // 2, 2)))
        offs_p = tl.arange(0, D // 2)
        rot_start: tl.constexpr = (D - R) // 2
        is_rot = offs_p >= rot_start
        rot_i = tl.where(is_rot, offs_p - rot_start, 0)
        c_off = b * c_s0 + s * c_s1
        cq = (tl.load(cos_ptr + c_off + rot_i, mask=is_rot, other=1.0).to(tl.bfloat16).to(tl.float32))
        sq = (tl.load(sin_ptr + c_off + rot_i, mask=is_rot, other=0.0).to(tl.bfloat16).to(tl.float32))
        out_e = pe_all * cq - po_all * sq
        out_o = po_all * cq + pe_all * sq
        res = tl.reshape(tl.join(out_e, out_o), (D,)).to(tl.bfloat16)
        if PAGED:
            slot = tl.load(starts_ptr + b) + s
            block = tl.minimum((slot // SEQ).to(tl.int32), WIDTH - 1)
            bid = tl.load(table_ptr + b * WIDTH + block)
            id_ok = (bid >= 0) & (bid < N_BLOCKS)
            if VALIDATE:
                if not id_ok:
                    tl.atomic_max(flags_ptr + b, 1)
            if id_ok:
                dst = bid.to(tl.int64) * ROW + (slot % SEQ) * D
                tl.store(out_ptr + dst + offs_d, res)
        else:
            tl.store(out_ptr + pid * D + offs_d, res)
    @triton.jit
    def _hy4_qkv_norm_rope_paged_write_kernel(qkv_ptr, q_ln_ptr, kv_ln_ptr, cos_ptr, sin_ptr, q_out_ptr, q_fp8_ptr,
        q_s_ptr, pool_ptr, pool_fp8_ptr, pool_f32_ptr, starts_ptr, table_ptr, flags_ptr, idx_ln_ptr, idx_pool_ptr,
        idx_pool_fp8_ptr, idx_pool_f32_ptr, idx_table_ptr, idx_flags_ptr, S, qkv_sT, c_s0, c_s1, aligned_m, WIDTH,
        N_BLOCKS, idx_k_off, IDX_WIDTH, IDX_N_BLOCKS, QL: tl.constexpr, KV_LORA: tl.constexpr, R_HALF: tl.constexpr,
        SEQ: tl.constexpr, ROW: tl.constexpr, IDX_D: tl.constexpr, IDX_SEQ: tl.constexpr, IDX_ROW: tl.constexpr,
        EPS: tl.constexpr, VALIDATE: tl.constexpr, QUANT_Q: tl.constexpr, OUT_BF16: tl.constexpr,
        HAS_IDX_K: tl.constexpr, FP8_KV: tl.constexpr, FP8_IDX_K: tl.constexpr,):
        'Fused q_a_ln (+ optional BF16 & UE8M0 FP8 dual output) + kv_a_ln +'
        pid = tl.program_id(0).to(tl.int64)
        b = pid // S
        s = pid % S
        KV_ENTRY: tl.constexpr = KV_LORA + 2 * R_HALF
        row_ptr = qkv_ptr + pid * qkv_sT
        offs_q = tl.arange(0, QL)
        qx = tl.load(row_ptr + offs_q).to(tl.float32)
        qinv = tl.rsqrt(tl.sum(qx * qx, axis=0) / QL + EPS)
        qw = tl.load(q_ln_ptr + offs_q).to(tl.float32)
        qb = (qx * qinv * qw).to(tl.bfloat16)
        if OUT_BF16:
            tl.store(q_out_ptr + pid * QL + offs_q, qb)
        if QUANT_Q:
            NUM_G4: tl.constexpr = QL // 512
            qg = tl.reshape(qb.to(tl.float32), (NUM_G4, 4, 128))
            q_am = tl.maximum(tl.max(tl.abs(qg), axis=2), 1e-4)
            q_bits = (q_am / 448.0).to(tl.int32, bitcast=True)
            q_exp = ((q_bits >> 23) & 0xFF) + tl.where((q_bits & 0x7FFFFF) != 0, 1, 0)
            q_scale_f = (q_exp << 23).to(tl.float32, bitcast=True)
            qf = tl.clamp(qg / q_scale_f[:, :, None], -448.0, 448.0).to(tl.float8e4nv)
            tl.store(q_fp8_ptr + pid * QL + offs_q, tl.reshape(qf, (QL,)))
            q_sh = tl.arange(0, 4) * 8
            q_packed = tl.sum((q_exp & 0xFF) << q_sh[None, :], axis=1)
            tl.store(q_s_ptr + tl.arange(0, NUM_G4) * aligned_m + pid, q_packed)
        slot = tl.load(starts_ptr + b) + s
        block = tl.minimum((slot // SEQ).to(tl.int32), WIDTH - 1)
        bid = tl.load(table_ptr + b * WIDTH + block)
        id_ok = (bid >= 0) & (bid < N_BLOCKS)
        if VALIDATE:
            if not id_ok:
                tl.atomic_max(flags_ptr + b, 1)
        if id_ok:
            offs_kv = tl.arange(0, KV_LORA)
            kvx = tl.load(row_ptr + QL + offs_kv).to(tl.float32)
            kvinv = tl.rsqrt(tl.sum(kvx * kvx, axis=0) / KV_LORA + EPS)
            kvw = tl.load(kv_ln_ptr + offs_kv).to(tl.float32)
            kv_bf = (kvx * kvinv * kvw).to(tl.bfloat16)
            offs_r = tl.arange(0, R_HALF)
            c_off = b * c_s0 + s * c_s1 + offs_r
            cq = tl.load(cos_ptr + c_off).to(tl.bfloat16).to(tl.float32)
            sq = tl.load(sin_ptr + c_off).to(tl.bfloat16).to(tl.float32)
            r_src = row_ptr + QL + KV_LORA + 2 * offs_r
            xe = tl.load(r_src).to(tl.float32)
            xo = tl.load(r_src + 1).to(tl.float32)
            oe = (xe * cq - xo * sq).to(tl.bfloat16)
            oo = (xo * cq + xe * sq).to(tl.bfloat16)
            if FP8_KV:
                row_byte = bid.to(tl.int64) * ROW + (slot % SEQ) * 656
                k_fp8_flat, k_scale_f = _quantize_mla_nope_ue8m0_1d(kv_bf.to(tl.float32))
                tl.store(pool_fp8_ptr + row_byte + offs_kv, k_fp8_flat)
                tl.store(pool_f32_ptr + (row_byte >> 2) + 128 + tl.arange(0, 4), k_scale_f,)
                r_dst = pool_ptr + (row_byte >> 1) + 264 + 2 * offs_r
                tl.store(r_dst, oe)
                tl.store(r_dst + 1, oo)
            else:
                dst_base = bid.to(tl.int64) * ROW + (slot % SEQ) * KV_ENTRY
                tl.store(pool_ptr + dst_base + offs_kv, kv_bf)
                r_dst = pool_ptr + dst_base + KV_LORA + 2 * offs_r
                tl.store(r_dst, oe)
                tl.store(r_dst + 1, oo)
        if HAS_IDX_K:
            idx_block = tl.minimum((slot // IDX_SEQ).to(tl.int32), IDX_WIDTH - 1)
            idx_bid = tl.load(idx_table_ptr + b * IDX_WIDTH + idx_block)
            idx_ok = (idx_bid >= 0) & (idx_bid < IDX_N_BLOCKS)
            if VALIDATE:
                if not idx_ok:
                    tl.atomic_max(idx_flags_ptr + b, 1)
            if idx_ok:
                offs_ik = tl.arange(0, IDX_D)
                ikx = tl.load(row_ptr + idx_k_off + offs_ik).to(tl.float32)
                ikinv = tl.rsqrt(tl.sum(ikx * ikx, axis=0) / IDX_D + EPS)
                ikw = tl.load(idx_ln_ptr + offs_ik).to(tl.float32)
                if FP8_IDX_K:
                    ikn = ikx * ikinv * ikw
                    idx_am = tl.maximum(tl.max(tl.abs(ikn), axis=0), 1e-12)
                    idx_sc = idx_am / 448.0
                    idx_q = tl.clamp(ikn / idx_sc, -448.0, 448.0).to(tl.float8e4nv)
                    idx_dst_byte = idx_bid.to(tl.int64) * IDX_ROW + (slot % IDX_SEQ) * 132
                    tl.store(idx_pool_fp8_ptr + idx_dst_byte + offs_ik, idx_q)
                    tl.store(idx_pool_f32_ptr + (idx_dst_byte >> 2) + 32, idx_sc)
                else:
                    idx_dst = idx_bid.to(tl.int64) * IDX_ROW + (slot % IDX_SEQ) * IDX_D
                    tl.store(idx_pool_ptr + idx_dst + offs_ik, (ikx * ikinv * ikw).to(tl.bfloat16),)
    @triton.jit(do_not_specialize=["S", "qkv_sT", "c_s0", "c_s1", "aligned_m", "idx_src_off",])
    def _hy4_qkv_norm_rope_kernel(qkv_ptr, q_ln_ptr, kv_ln_ptr, idx_ln_ptr, cos_ptr, sin_ptr, q_out_ptr, q_fp8_ptr,
        q_s_ptr, kv_out_ptr, kv_out_fp8_ptr, kv_out_f32_ptr, S, qkv_sT, c_s0, c_s1, aligned_m, idx_src_off,
        QL: tl.constexpr, KV_LORA: tl.constexpr, R_HALF: tl.constexpr, IDX_DIM: tl.constexpr, EPS: tl.constexpr,
        QUANT_Q: tl.constexpr, OUT_BF16: tl.constexpr, HAS_IDX_K: tl.constexpr, FP8_KV: tl.constexpr,
        FP8_IDX_K: tl.constexpr,):
        'Fused q_a_ln (+ optional UE8M0 FP8 quant) AND kv_a_ln + k_rope'
        pid = tl.program_id(0).to(tl.int64)
        b = pid // S
        s = pid % S
        KV_ENTRY: tl.constexpr = 328 if FP8_KV else (KV_LORA + 2 * R_HALF)
        IDX_PACKED_ELEMS: tl.constexpr = (66 if FP8_IDX_K else IDX_DIM) if HAS_IDX_K else 0
        PACKED_ENTRY: tl.constexpr = KV_ENTRY + IDX_PACKED_ELEMS
        PACKED_BYTES: tl.constexpr = PACKED_ENTRY * 2
        row_ptr = qkv_ptr + pid * qkv_sT
        offs_q = tl.arange(0, QL)
        qx = tl.load(row_ptr + offs_q).to(tl.float32)
        qinv = tl.rsqrt(tl.sum(qx * qx, axis=0) / QL + EPS)
        qw = tl.load(q_ln_ptr + offs_q).to(tl.float32)
        qb = (qx * qinv * qw).to(tl.bfloat16)
        if OUT_BF16:
            tl.store(q_out_ptr + pid * QL + offs_q, qb)
        if QUANT_Q:
            NUM_G4: tl.constexpr = QL // 512
            qg = tl.reshape(qb.to(tl.float32), (NUM_G4, 4, 128))
            q_am = tl.maximum(tl.max(tl.abs(qg), axis=2), 1e-4)
            q_bits = (q_am / 448.0).to(tl.int32, bitcast=True)
            q_exp = ((q_bits >> 23) & 0xFF) + tl.where((q_bits & 0x7FFFFF) != 0, 1, 0)
            q_scale_f = (q_exp << 23).to(tl.float32, bitcast=True)
            qf = tl.clamp(qg / q_scale_f[:, :, None], -448.0, 448.0).to(tl.float8e4nv)
            tl.store(q_fp8_ptr + pid * QL + offs_q, tl.reshape(qf, (QL,)))
            q_sh = tl.arange(0, 4) * 8
            q_packed = tl.sum((q_exp & 0xFF) << q_sh[None, :], axis=1)
            tl.store(q_s_ptr + tl.arange(0, NUM_G4) * aligned_m + pid, q_packed)
        offs_kv = tl.arange(0, KV_LORA)
        kvx = tl.load(row_ptr + QL + offs_kv).to(tl.float32)
        kvinv = tl.rsqrt(tl.sum(kvx * kvx, axis=0) / KV_LORA + EPS)
        kvw = tl.load(kv_ln_ptr + offs_kv).to(tl.float32)
        kv_bf = (kvx * kvinv * kvw).to(tl.bfloat16)
        offs_r = tl.arange(0, R_HALF)
        c_off = b * c_s0 + s * c_s1 + offs_r
        cq = tl.load(cos_ptr + c_off).to(tl.bfloat16).to(tl.float32)
        sq = tl.load(sin_ptr + c_off).to(tl.bfloat16).to(tl.float32)
        r_src = row_ptr + QL + KV_LORA + 2 * offs_r
        xe = tl.load(r_src).to(tl.float32)
        xo = tl.load(r_src + 1).to(tl.float32)
        oe = (xe * cq - xo * sq).to(tl.bfloat16)
        oo = (xo * cq + xe * sq).to(tl.bfloat16)
        if FP8_KV:
            k_fp8_flat, k_scale_f = _quantize_mla_nope_ue8m0_1d(kv_bf.to(tl.float32))
            tl.store(kv_out_fp8_ptr + pid * PACKED_BYTES + offs_kv, k_fp8_flat,)
            tl.store(kv_out_f32_ptr + pid * (PACKED_BYTES // 4) + 128 + tl.arange(0, 4), k_scale_f,)
            r_dst = kv_out_ptr + pid * PACKED_ENTRY + 264 + 2 * offs_r
            tl.store(r_dst, oe)
            tl.store(r_dst + 1, oo)
        else:
            kv_dst = kv_out_ptr + pid * PACKED_ENTRY
            tl.store(kv_dst + offs_kv, kv_bf)
            r_dst = kv_dst + KV_LORA + 2 * offs_r
            tl.store(r_dst, oe)
            tl.store(r_dst + 1, oo)
        if HAS_IDX_K:
            offs_ik = tl.arange(0, IDX_DIM)
            ikx = tl.load(row_ptr + idx_src_off + offs_ik).to(tl.float32)
            ikinv = tl.rsqrt(tl.sum(ikx * ikx, axis=0) / IDX_DIM + EPS)
            ikw = tl.load(idx_ln_ptr + offs_ik).to(tl.float32)
            if FP8_IDX_K:
                ikn = ikx * ikinv * ikw
                idx_am = tl.maximum(tl.max(tl.abs(ikn), axis=0), 1e-12)
                idx_sc = idx_am / 448.0
                idx_q = tl.clamp(ikn / idx_sc, -448.0, 448.0).to(tl.float8e4nv)
                tl.store(kv_out_fp8_ptr + pid * PACKED_BYTES + KV_ENTRY * 2 + offs_ik, idx_q,)
                tl.store(kv_out_f32_ptr + pid * (PACKED_BYTES // 4) + (KV_ENTRY // 2) + 32, idx_sc,)
            else:
                tl.store(kv_out_ptr + pid * PACKED_ENTRY + KV_ENTRY + offs_ik, (ikx * ikinv * ikw).to(tl.bfloat16),)
def fused_q_rope_into(q_rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, out: torch.Tensor, *,
    zero_pad_tensor: Optional[torch.Tensor] = None,) -> bool:
    'Rotate ``q_rot [B, S, H, R]`` bf16 and store directly into strided'
    if not _HAS_TRITON or not q_rot.is_cuda or torch.is_grad_enabled():
        return False
    if (q_rot.dtype != torch.bfloat16 or out.dtype != torch.bfloat16 or q_rot.dim() != 4 or out.dim() != 3
        or q_rot.stride(3) != 1 or out.stride(2) != 1):
        return False
    B, S, H, R = q_rot.shape
    T = B * S
    if tuple(out.shape) != (T, H, R) or R % 2 != 0 or R > 512:
        return False
    zero_pad = False
    q_heads = H
    pad_d = 64
    pad_sT = 0
    pad_sH = 0
    pad_t = out
    if zero_pad_tensor is not None:
        if (not zero_pad_tensor.is_cuda or zero_pad_tensor.dtype != torch.bfloat16 or zero_pad_tensor.dim() != 3
            or int(zero_pad_tensor.shape[0]) != T or int(zero_pad_tensor.shape[1]) <= H
            or zero_pad_tensor.stride(2) != 1):
            return False
        zero_pad = True
        q_heads = int(zero_pad_tensor.shape[1])
        pad_d = int(zero_pad_tensor.shape[2])
        pad_sT = int(zero_pad_tensor.stride(0))
        pad_sH = int(zero_pad_tensor.stride(1))
        pad_t = zero_pad_tensor
    if not _valid_rope_freqs(cos, sin, B, S, R):
        return False
    if T == 0:
        return True
    pow2_r = R >= 4 and (R & (R - 1)) == 0
    if T >= 128 and q_heads >= 16:
        BH = 16
        nw = 4
    elif q_heads >= 8:
        BH = 8
        nw = 2
    else:
        BH = _next_pow2(max(q_heads, 1))
        nw = 2
    BLOCK_I = _next_pow2(max(R // 2, 16))
    grid = (T, (q_heads + BH - 1) // BH)
    c_s0 = int(cos.stride(0)) if cos.shape[0] > 1 else 0
    _hy4_q_rope_strided_out_kernel[grid](q_rot, cos, sin, out, pad_t, S, q_rot.stride(0), q_rot.stride(1),
        q_rot.stride(2), c_s0, cos.stride(1), out.stride(0), out.stride(1), pad_sT, pad_sH, H=H, Q_HEADS=q_heads, R=R,
        PAD_D=pad_d, BH=BH, BLOCK_I=BLOCK_I, POW2_R=pow2_r, ZERO_PAD=zero_pad, num_warps=nw, enable_fp_fusion=False,)
    return True
def fused_partial_rope_inplace(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int,) -> bool:
    'Rotate the trailing ``rope_dim`` channels of ``x [B, S, H, D]`` bf16'
    if x.dim() != 4 or x.stride(-1) != 1 or x.shape[-1] < rope_dim:
        return False
    B, S, H, D = x.shape
    if x.stride(2) != D or not (B == 1 or S == 1 or x.stride(0) == S * x.stride(1)):
        return False
    tail = x[..., D - rope_dim :]
    return fused_q_rope_into(tail, cos, sin, tail.view(B * S, H, rope_dim))
def fused_layernorm_partial_rope(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, cos: torch.Tensor,
    sin: torch.Tensor, *, rope_dim: int = 64, eps: float = 1e-6, pool_flat: Optional[torch.Tensor] = None,
    starts: Optional[torch.Tensor] = None, table: Optional[torch.Tensor] = None, flags: Optional[torch.Tensor] = None,
    seq: int = 0, row_stride: int = 0, n_blocks: int = 0, validate: bool = True,) -> Optional[torch.Tensor]:
    'Fused LayerNorm(D=128) + trailing-64 M-RoPE for Hy4TokenIndexer.token_keys.'
    if not _HAS_TRITON or not x.is_cuda or torch.is_grad_enabled():
        return None
    if (x.dtype != torch.bfloat16 or x.dim() != 3 or x.stride(2) != 1 or int(x.shape[-1]) != 128 or rope_dim != 64):
        return None
    B, S, D = x.shape
    if not (B == 1 or S == 1 or x.stride(0) == S * x.stride(1)):
        return None
    if (not weight.is_cuda or not bias.is_cuda or not weight.is_contiguous() or not bias.is_contiguous()
        or weight.numel() != D or bias.numel() != D or not cos.is_cuda or not sin.is_cuda
        or cos.dtype != torch.float32 or sin.dtype != torch.float32 or cos.dim() != 3 or cos.shape[0] not in (1, B)
        or tuple(cos.shape[1:]) != (S, rope_dim) or tuple(sin.shape) != tuple(cos.shape)
        or cos.stride() != sin.stride() or cos.stride(2) != 1 or cos.stride(1) != rope_dim
        or (cos.shape[0] > 1 and cos.stride(0) not in (0, S * rope_dim))):
        return None
    paged = pool_flat is not None
    if paged:
        if (not pool_flat.is_cuda or pool_flat.dtype != torch.bfloat16 or starts is None or table is None):
            return None
        starts_c = starts.reshape(-1).to(device=x.device, dtype=torch.long)
        table_c = table.to(device=x.device, dtype=torch.int32).contiguous()
        width = int(table_c.shape[1])
        if validate and flags is not None:
            flags.zero_()
        out_t = pool_flat
    else:
        starts_c = x
        table_c = x
        width = 1
        out_t = torch.empty((B, S, D), dtype=x.dtype, device=x.device)
    if B * S > 0:
        x_flat = x.view(B * S, D)
        c_s0 = int(cos.stride(0)) if cos.shape[0] > 1 else 0
        _hy4_layernorm_partial_rope_kernel[(B * S,)](x_flat, weight, bias, cos, sin, out_t, starts_c, table_c,
            flags if (paged and flags is not None) else out_t, S, int(x_flat.stride(0)), c_s0, int(cos.stride(1)),
            width, n_blocks, D=128, R=64, SEQ=max(seq, 1), ROW=max(row_stride, 1), EPS=eps, PAGED=paged,
            VALIDATE=paged and validate and flags is not None, num_warps=4, enable_fp_fusion=False,)
    return out_t
def fused_qkv_norm_rope_paged_write(qkv: torch.Tensor, q_ln: torch.Tensor, kv_ln: torch.Tensor, cos: torch.Tensor,
    sin: torch.Tensor, pool_flat: torch.Tensor, starts: torch.Tensor, table: torch.Tensor,
    flags: Optional[torch.Tensor], *, q_lora: int, kv_lora: int, rope_dim: int, seq: int, row_stride: int,
    n_blocks: int, eps: float, validate: bool = True, return_q_fp8_ue8m0: bool = False, return_q_bf16: bool = False,
    idx_k_offset: int = 0, idx_k_ln: Optional[torch.Tensor] = None, idx_pool_flat: Optional[torch.Tensor] = None,
    idx_table: Optional[torch.Tensor] = None, idx_flags: Optional[torch.Tensor] = None, idx_seq: int = 0,
    idx_row_stride: int = 0, idx_n_blocks: int = 0,):
    'Consume concat ``[q_a; kv_a (; idx_hw; idx_k)]`` GEMM output, compute'
    if not _HAS_TRITON or not qkv.is_cuda or torch.is_grad_enabled():
        return None
    if (qkv.dtype != torch.bfloat16 or qkv.dim() != 3 or qkv.stride(2) != 1
        or pool_flat.dtype not in (torch.bfloat16, torch.uint8) or not pool_flat.is_cuda):
        return None
    fp8_kv = pool_flat.dtype == torch.uint8
    if fp8_kv and int(row_stride) % 656 != 0:
        return None
    if q_lora not in (512, 1024, 2048) or kv_lora != 512 or rope_dim != 64:
        return None
    if validate and flags is None:
        return None
    B, S, total = qkv.shape
    has_idx_k = idx_pool_flat is not None
    qkv_base_cols = q_lora + kv_lora + rope_dim
    fp8_idx_k = False
    if has_idx_k:
        fp8_idx_k = idx_pool_flat.dtype == torch.uint8
        min_idx_row = idx_seq * 132 if fp8_idx_k else 128
        if (idx_k_ln is None or idx_table is None or (validate and idx_flags is None) or not idx_pool_flat.is_cuda
            or idx_pool_flat.dtype not in (torch.bfloat16, torch.uint8)
            or (fp8_idx_k and int(idx_row_stride) % 132 != 0) or not idx_k_ln.is_cuda or not idx_k_ln.is_contiguous()
            or int(idx_k_ln.numel()) != 128 or idx_k_offset < qkv_base_cols or total < idx_k_offset + 128
            or idx_seq < 1 or idx_row_stride < min_idx_row or idx_n_blocks < 1):
            return None
    elif total != qkv_base_cols:
        return None
    if not (B == 1 or S == 1 or qkv.stride(0) == S * qkv.stride(1)):
        return None
    if (not q_ln.is_cuda or not kv_ln.is_cuda or not q_ln.is_contiguous() or not kv_ln.is_contiguous()
        or q_ln.numel() != q_lora or kv_ln.numel() != kv_lora or not _valid_rope_freqs(cos, sin, B, S, rope_dim)):
        return None
    starts_c = starts.reshape(-1).to(device=qkv.device, dtype=torch.long)
    table_c = table.to(device=qkv.device, dtype=torch.int32).contiguous()
    width = int(table_c.shape[1])
    flags_t = flags if flags is not None else table_c
    if validate and flags is not None:
        flags.zero_()
    if has_idx_k:
        idx_table_c = idx_table.to(device=qkv.device, dtype=torch.int32).contiguous()
        idx_width = int(idx_table_c.shape[1])
        idx_flags_t = idx_flags if idx_flags is not None else idx_table_c
        if validate and idx_flags is not None:
            idx_flags.zero_()
    else:
        idx_table_c = table_c
        idx_width = 1
        idx_flags_t = flags_t
    T = B * S
    c_s0 = int(cos.stride(0)) if cos.shape[0] > 1 else 0
    qkv_flat = qkv.view(T, total)
    out_bf16 = return_q_bf16 or not return_q_fp8_ue8m0
    pool_bf16_arg = pool_flat.view(torch.bfloat16) if fp8_kv else pool_flat
    pool_fp8_arg = pool_flat.view(torch.float8_e4m3fn) if fp8_kv else flags_t.view(torch.float8_e4m3fn)
    pool_f32_arg = pool_flat.view(torch.float32) if fp8_kv else flags_t.view(torch.float32)
    idx_pool_bf16_arg = idx_pool_flat if (has_idx_k and not fp8_idx_k) else qkv_flat
    idx_pool_fp8_arg = idx_pool_flat.view(torch.float8_e4m3fn) if fp8_idx_k else pool_fp8_arg
    idx_pool_f32_arg = idx_pool_flat.view(torch.float32) if fp8_idx_k else pool_f32_arg
    if return_q_fp8_ue8m0 and T == 0:
        fp8_pair = (torch.empty((0, q_lora), dtype=torch.float8_e4m3fn, device=qkv.device),
            torch.empty((0, q_lora // 512), dtype=torch.int32, device=qkv.device),)
        if out_bf16:
            return (torch.empty((B, S, q_lora), dtype=torch.bfloat16, device=qkv.device), fp8_pair,)
        return fp8_pair
    if return_q_fp8_ue8m0:
        aligned_m = ((T + 3) // 4) * 4
        q_fp8 = torch.empty((T, q_lora), dtype=torch.float8_e4m3fn, device=qkv.device)
        q_s_raw = torch.empty((q_lora // 512, aligned_m), dtype=torch.int32, device=qkv.device)
        q_out = (torch.empty((B, S, q_lora), dtype=torch.bfloat16, device=qkv.device) if out_bf16 else qkv_flat)
    else:
        aligned_m = 1
        q_fp8 = pool_fp8_arg
        q_s_raw = flags_t
        q_out = torch.empty((B, S, q_lora), dtype=torch.bfloat16, device=qkv.device)
        out_bf16 = True
    if T > 0:
        _hy4_qkv_norm_rope_paged_write_kernel[(T,)](qkv_flat, q_ln, kv_ln, cos, sin, q_out, q_fp8, q_s_raw,
            pool_bf16_arg, pool_fp8_arg, pool_f32_arg, starts_c, table_c, flags_t, idx_k_ln if has_idx_k else q_ln,
            idx_pool_bf16_arg, idx_pool_fp8_arg, idx_pool_f32_arg, idx_table_c, idx_flags_t, S,
            int(qkv_flat.stride(0)), c_s0, int(cos.stride(1)), aligned_m, width, n_blocks, idx_k_offset, idx_width,
            idx_n_blocks, QL=q_lora, KV_LORA=kv_lora, R_HALF=rope_dim // 2, SEQ=seq, ROW=row_stride, IDX_D=128,
            IDX_SEQ=max(idx_seq, 1), IDX_ROW=max(idx_row_stride, 1), EPS=eps, VALIDATE=validate,
            QUANT_Q=return_q_fp8_ue8m0, OUT_BF16=out_bf16, HAS_IDX_K=has_idx_k, FP8_KV=fp8_kv, FP8_IDX_K=fp8_idx_k,
            num_warps=4 if q_lora <= 1024 else 8, enable_fp_fusion=False,)
    if return_q_fp8_ue8m0:
        fp8_pair = (q_fp8, q_s_raw.transpose(0, 1)[:T, :])
        if out_bf16:
            return q_out, fp8_pair
        return fp8_pair
    return q_out
def fused_qkv_norm_rope(qkv: torch.Tensor, q_ln: torch.Tensor, kv_ln: torch.Tensor, cos: torch.Tensor,
    sin: torch.Tensor, *, q_lora: int, kv_lora: int, rope_dim: int, eps: float, return_q_fp8_ue8m0: bool = False,
    return_q_bf16: bool = False, idx_k_ln: Optional[torch.Tensor] = None, idx_src_off: int = 0, idx_dim: int = 0,
    fp8_kv: bool = False, fp8_idx_k: bool = False,) -> Optional[tuple]:
    'Consume concat ``[q_a; kv_a (; idx_hw; idx_k)]`` GEMM output,'
    if not _HAS_TRITON or not qkv.is_cuda or torch.is_grad_enabled():
        return None
    if (qkv.dtype != torch.bfloat16 or qkv.dim() != 3 or qkv.stride(2) != 1 or q_lora not in (512, 1024, 2048)
        or kv_lora != 512 or rope_dim != 64):
        return None
    B, S, total = qkv.shape
    has_idx_k = idx_k_ln is not None and idx_dim > 0
    if has_idx_k:
        if (idx_dim not in (64, 128, 256) or not idx_k_ln.is_cuda or not idx_k_ln.is_contiguous()
            or idx_k_ln.numel() != idx_dim or idx_src_off < q_lora + kv_lora + rope_dim
            or idx_src_off + idx_dim > total):
            return None
    elif total != q_lora + kv_lora + rope_dim:
        return None
    if not (B == 1 or S == 1 or qkv.stride(0) == S * qkv.stride(1)):
        return None
    if (not q_ln.is_cuda or not kv_ln.is_cuda or not q_ln.is_contiguous() or not kv_ln.is_contiguous()
        or q_ln.numel() != q_lora or kv_ln.numel() != kv_lora or not _valid_rope_freqs(cos, sin, B, S, rope_dim)):
        return None
    T = B * S
    if has_idx_k and int(idx_dim) % 2 != 0:
        return None
    use_fp8_idx = bool(fp8_idx_k and has_idx_k and int(idx_dim) == 128)
    idx_packed = (66 if use_fp8_idx else int(idx_dim)) if has_idx_k else 0
    packed_dim = (328 if fp8_kv else (kv_lora + rope_dim)) + idx_packed
    kv_out = torch.empty((B, S, packed_dim), dtype=torch.bfloat16, device=qkv.device)
    kv_fp8_arg = (
        kv_out.view(torch.float8_e4m3fn) if ((fp8_kv or use_fp8_idx) and T > 0) else q_ln.view(torch.float8_e4m3fn))
    kv_f32_arg = (kv_out.view(torch.float32) if ((fp8_kv or use_fp8_idx) and T > 0) else q_ln.view(torch.float32))
    c_s0 = int(cos.stride(0)) if cos.shape[0] > 1 else 0
    qkv_flat = qkv.view(T, total)
    idx_ln_arg = idx_k_ln if has_idx_k else kv_ln
    out_bf16 = return_q_bf16 or not return_q_fp8_ue8m0
    if return_q_fp8_ue8m0 and T == 0:
        fp8_pair = (torch.empty((0, q_lora), dtype=torch.float8_e4m3fn, device=qkv.device),
            torch.empty((0, q_lora // 512), dtype=torch.int32, device=qkv.device),)
        if out_bf16:
            return (torch.empty((B, S, q_lora), dtype=torch.bfloat16, device=qkv.device), fp8_pair,), kv_out
        return fp8_pair, kv_out
    if return_q_fp8_ue8m0:
        aligned_m = ((T + 3) // 4) * 4
        q_fp8 = torch.empty((T, q_lora), dtype=torch.float8_e4m3fn, device=qkv.device)
        q_s_raw = torch.empty((q_lora // 512, aligned_m), dtype=torch.int32, device=qkv.device)
        q_out = (torch.empty((B, S, q_lora), dtype=torch.bfloat16, device=qkv.device) if out_bf16 else qkv_flat)
    else:
        aligned_m = 1
        q_fp8 = kv_fp8_arg
        q_s_raw = cos.view(torch.int32)
        q_out = torch.empty((B, S, q_lora), dtype=torch.bfloat16, device=qkv.device)
        out_bf16 = True
    if T > 0:
        _hy4_qkv_norm_rope_kernel[(T,)](qkv_flat, q_ln, kv_ln, idx_ln_arg, cos, sin, q_out, q_fp8, q_s_raw, kv_out,
            kv_fp8_arg, kv_f32_arg, S, int(qkv_flat.stride(0)), c_s0, int(cos.stride(1)), aligned_m,
            int(idx_src_off) if has_idx_k else 0, QL=q_lora, KV_LORA=kv_lora, R_HALF=rope_dim // 2,
            IDX_DIM=int(idx_dim) if has_idx_k else 0, EPS=eps, QUANT_Q=return_q_fp8_ue8m0, OUT_BF16=out_bf16,
            HAS_IDX_K=has_idx_k, FP8_KV=fp8_kv, FP8_IDX_K=use_fp8_idx, num_warps=4 if q_lora <= 1024 else 8,
            enable_fp_fusion=False,)
    if return_q_fp8_ue8m0:
        fp8_pair = (q_fp8, q_s_raw.transpose(0, 1)[:T, :])
        if out_bf16:
            return (q_out, fp8_pair), kv_out
        return fp8_pair, kv_out
    return q_out, kv_out
