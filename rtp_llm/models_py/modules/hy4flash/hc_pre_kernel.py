"""Hy4-flash iHC pre-mix Triton kernel."""
from __future__ import annotations
import weakref
import torch
from rtp_llm.models_py.modules.hy4flash import norm_kernels
from rtp_llm.models_py.modules.hy4flash._utils import (_can_use_ihc, _next_pow2, _supports_pdl,)
try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments
    _HAS_TRITON = False
try:
    from triton.language.extra.cuda import (gdc_launch_dependents as _gdc_launch_dependents, gdc_wait as _gdc_wait,)
    _HAS_GDC = True
except ImportError:  # pragma: no cover - CPU or older Triton
    _HAS_GDC = False
def _can_use_hc_pre(t: torch.Tensor, hc_mult: int) -> bool:
    """Availability gate: shared ``_can_use_ihc`` plus 3-D/4-D rank restriction."""
    if t.dim() not in (3, 4):
        return False
    return _can_use_ihc(t, hc_mult)
if _HAS_TRITON:
    @triton.jit
    def _fmul_rn(a, b):
        ab, bb = tl.broadcast(a, b)
        return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [ab, bb], dtype=tl.float32, is_pure=True,
            pack=1,)
    @triton.jit
    def _fadd_rn(a, b):
        ab, bb = tl.broadcast(a, b)
        return tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [ab, bb], dtype=tl.float32, is_pure=True,
            pack=1,)
    @triton.jit(do_not_specialize=["tokens"])
    def _hy4_ihc_stage1_stream_split_kernel(aux_ptr, res_ptr, post_prev_ptr, w_ptr, part_ptr, tokens, C: tl.constexpr,
        N: tl.constexpr, OUT_ROWS: tl.constexpr, BLOCK_D: tl.constexpr, STEPS: tl.constexpr, SPLITS_C: tl.constexpr,
        NUM_SPLITS: tl.constexpr, PART_STRIDE: tl.constexpr, OP_MODE: tl.constexpr, USE_GDC: tl.constexpr,
        WAIT_GDC: tl.constexpr,):
        'Unified stream-parallel Stage-1 kernel for all iHC transitions'
        pid_t = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        m = pid_s // SPLITS_C
        c_blk = pid_s % SPLITS_C
        nc: tl.constexpr = N * C
        d_base = c_blk * (STEPS * BLOCK_D)
        j = tl.arange(0, OUT_ROWS)
        if OP_MODE == 1:
            pm = tl.load(post_prev_ptr + pid_t * N + m)
            if STEPS == 1:
                d = d_base + tl.arange(0, BLOCK_D)
                col_nc = m * C + d
                res_off = pid_t * nc + col_nc
                res_v = tl.load(res_ptr + res_off).to(tl.float32)
                w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                if WAIT_GDC:
                    _gdc_wait()
                if USE_GDC:
                    _gdc_launch_dependents()
                sub_v = tl.load(aux_ptr + pid_t * C + d).to(tl.float32)
                y_bf16 = _fadd_rn(_fmul_rn(pm, sub_v), res_v).to(res_ptr.dtype.element_ty)
                tl.store(res_ptr + res_off, y_bf16)
                x = y_bf16.to(tl.float32)
                sq = tl.sum(x * x, axis=0)
                dots = tl.sum(w * x[None, :], axis=1)
            else:
                acc_d = tl.zeros((OUT_ROWS, BLOCK_D), dtype=tl.float32)
                acc_sq = tl.zeros((BLOCK_D,), dtype=tl.float32)
                if WAIT_GDC:
                    d0 = d_base + tl.arange(0, BLOCK_D)
                    col_nc0 = m * C + d0
                    res_off0 = pid_t * nc + col_nc0
                    res_v0 = tl.load(res_ptr + res_off0).to(tl.float32)
                    w0 = tl.load(w_ptr + j[:, None] * nc + col_nc0[None, :])
                    _gdc_wait()
                    if USE_GDC:
                        _gdc_launch_dependents()
                    sub_v0 = tl.load(aux_ptr + pid_t * C + d0).to(tl.float32)
                    y0 = _fadd_rn(_fmul_rn(pm, sub_v0), res_v0).to(res_ptr.dtype.element_ty)
                    tl.store(res_ptr + res_off0, y0)
                    x0 = y0.to(tl.float32)
                    acc_sq += x0 * x0
                    acc_d += w0 * x0[None, :]
                    for step in range(1, STEPS):
                        d = d_base + step * BLOCK_D + tl.arange(0, BLOCK_D)
                        col_nc = m * C + d
                        sub_v = tl.load(aux_ptr + pid_t * C + d).to(tl.float32)
                        res_off = pid_t * nc + col_nc
                        res_v = tl.load(res_ptr + res_off).to(tl.float32)
                        y_bf16 = _fadd_rn(_fmul_rn(pm, sub_v), res_v).to(res_ptr.dtype.element_ty)
                        tl.store(res_ptr + res_off, y_bf16)
                        x = y_bf16.to(tl.float32)
                        acc_sq += x * x
                        w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                        acc_d += w * x[None, :]
                else:
                    if USE_GDC:
                        _gdc_launch_dependents()
                    for step in range(STEPS):
                        d = d_base + step * BLOCK_D + tl.arange(0, BLOCK_D)
                        col_nc = m * C + d
                        sub_v = tl.load(aux_ptr + pid_t * C + d).to(tl.float32)
                        res_off = pid_t * nc + col_nc
                        res_v = tl.load(res_ptr + res_off).to(tl.float32)
                        y_bf16 = _fadd_rn(_fmul_rn(pm, sub_v), res_v).to(res_ptr.dtype.element_ty)
                        tl.store(res_ptr + res_off, y_bf16)
                        x = y_bf16.to(tl.float32)
                        acc_sq += x * x
                        w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                        acc_d += w * x[None, :]
                dots = tl.sum(acc_d, axis=1)
                sq = tl.sum(acc_sq, axis=0)
        elif OP_MODE == 2:
            if USE_GDC:
                _gdc_launch_dependents()
            if STEPS == 1:
                d = d_base + tl.arange(0, BLOCK_D)
                col_nc = m * C + d
                off = pid_t * nc + col_nc
                res_v = tl.load(res_ptr + off).to(tl.float32)
                del_v = tl.load(aux_ptr + off).to(tl.float32)
                y_bf16 = _fadd_rn(res_v, del_v).to(res_ptr.dtype.element_ty)
                tl.store(res_ptr + off, y_bf16)
                x = y_bf16.to(tl.float32)
                sq = tl.sum(x * x, axis=0)
                w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                dots = tl.sum(w * x[None, :], axis=1)
            else:
                acc_d = tl.zeros((OUT_ROWS, BLOCK_D), dtype=tl.float32)
                acc_sq = tl.zeros((BLOCK_D,), dtype=tl.float32)
                for step in range(STEPS):
                    d = d_base + step * BLOCK_D + tl.arange(0, BLOCK_D)
                    col_nc = m * C + d
                    off = pid_t * nc + col_nc
                    res_v = tl.load(res_ptr + off).to(tl.float32)
                    del_v = tl.load(aux_ptr + off).to(tl.float32)
                    y_bf16 = _fadd_rn(res_v, del_v).to(res_ptr.dtype.element_ty)
                    tl.store(res_ptr + off, y_bf16)
                    x = y_bf16.to(tl.float32)
                    acc_sq += x * x
                    w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                    acc_d += w * x[None, :]
                dots = tl.sum(acc_d, axis=1)
                sq = tl.sum(acc_sq, axis=0)
        elif OP_MODE == 3:
            if STEPS == 1:
                d = d_base + tl.arange(0, BLOCK_D)
                col_nc = m * C + d
                w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                if WAIT_GDC:
                    _gdc_wait()
                if USE_GDC:
                    _gdc_launch_dependents()
                h_bf16 = tl.load(aux_ptr + pid_t * C + d)
                tl.store(res_ptr + pid_t * nc + col_nc, h_bf16)
                x = h_bf16.to(tl.float32)
                sq = tl.sum(x * x, axis=0)
                dots = tl.sum(w * x[None, :], axis=1)
            else:
                acc_d = tl.zeros((OUT_ROWS, BLOCK_D), dtype=tl.float32)
                acc_sq = tl.zeros((BLOCK_D,), dtype=tl.float32)
                if WAIT_GDC:
                    d0 = d_base + tl.arange(0, BLOCK_D)
                    col_nc0 = m * C + d0
                    w0 = tl.load(w_ptr + j[:, None] * nc + col_nc0[None, :])
                    _gdc_wait()
                    if USE_GDC:
                        _gdc_launch_dependents()
                    h0 = tl.load(aux_ptr + pid_t * C + d0)
                    tl.store(res_ptr + pid_t * nc + col_nc0, h0)
                    x0 = h0.to(tl.float32)
                    acc_sq += x0 * x0
                    acc_d += w0 * x0[None, :]
                    for step in range(1, STEPS):
                        d = d_base + step * BLOCK_D + tl.arange(0, BLOCK_D)
                        col_nc = m * C + d
                        h_bf16 = tl.load(aux_ptr + pid_t * C + d)
                        tl.store(res_ptr + pid_t * nc + col_nc, h_bf16)
                        x = h_bf16.to(tl.float32)
                        acc_sq += x * x
                        w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                        acc_d += w * x[None, :]
                else:
                    if USE_GDC:
                        _gdc_launch_dependents()
                    for step in range(STEPS):
                        d = d_base + step * BLOCK_D + tl.arange(0, BLOCK_D)
                        col_nc = m * C + d
                        h_bf16 = tl.load(aux_ptr + pid_t * C + d)
                        tl.store(res_ptr + pid_t * nc + col_nc, h_bf16)
                        x = h_bf16.to(tl.float32)
                        acc_sq += x * x
                        w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                        acc_d += w * x[None, :]
                dots = tl.sum(acc_d, axis=1)
                sq = tl.sum(acc_sq, axis=0)
        else:
            if USE_GDC:
                _gdc_launch_dependents()
            if STEPS == 1:
                d = d_base + tl.arange(0, BLOCK_D)
                col_nc = m * C + d
                x = tl.load(res_ptr + pid_t * nc + col_nc).to(tl.float32)
                sq = tl.sum(x * x, axis=0)
                w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                dots = tl.sum(w * x[None, :], axis=1)
            else:
                acc_d = tl.zeros((OUT_ROWS, BLOCK_D), dtype=tl.float32)
                acc_sq = tl.zeros((BLOCK_D,), dtype=tl.float32)
                for step in range(STEPS):
                    d = d_base + step * BLOCK_D + tl.arange(0, BLOCK_D)
                    col_nc = m * C + d
                    x = tl.load(res_ptr + pid_t * nc + col_nc).to(tl.float32)
                    acc_sq += x * x
                    w = tl.load(w_ptr + j[:, None] * nc + col_nc[None, :])
                    acc_d += w * x[None, :]
                dots = tl.sum(acc_d, axis=1)
                sq = tl.sum(acc_sq, axis=0)
        pbase = part_ptr + (pid_t * NUM_SPLITS + pid_s) * PART_STRIDE
        tl.store(pbase + j, dots)
        tl.store(pbase + OUT_ROWS, sq)
    @triton.jit
    def _hy4_ihc_quant_1024_tile(yb, toff, qbase, q_s_ptr, pid, aligned_m, g2_offset: tl.constexpr,):
        """Quantize one unmasked [8, 128] bf16 tile into DeepGEMM UE8M0 FP8."""
        yf = yb.to(tl.float32)
        am = tl.maximum(tl.max(tl.abs(yf), axis=1), 1e-4)
        bits = (am / 448.0).to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        scale_f = (exp << 23).to(tl.float32, bitcast=True)
        qf = tl.clamp(yf / scale_f[:, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(qbase + toff, qf)
        exp4 = tl.reshape(exp, (2, 4))
        sh = tl.arange(0, 4) * 8
        packed = tl.sum((exp4 & 0xFF) << sh[None, :], axis=1)
        g2 = tl.arange(0, 2) + g2_offset
        tl.store(q_s_ptr + g2 * aligned_m + pid, packed)
    @triton.jit(do_not_specialize=["tokens", "aligned_m"])
    def _hy4_ihc_epilogue_mix_rmsnorm_kernel(res_ptr, part_ptr, scale_ptr, base_ptr, gamma_ptr, post_out_ptr,
        hidden_out_ptr, q_fp8_ptr, q_s_ptr, tokens, aligned_m, magnitude, norm_eps, hc_eps, rms_eps, C: tl.constexpr,
        N: tl.constexpr, BLOCK_C: tl.constexpr, NUM_SPLITS: tl.constexpr, NUM_SPLITS_P2: tl.constexpr,
        PART_STRIDE: tl.constexpr, USE_GDC: tl.constexpr, QUANT_UE8M0: tl.constexpr = False,):
        'Fused Stage-2 epilogue: reduces split-stream partials, computes'
        pid = tl.program_id(0).to(tl.int64)
        nc: tl.constexpr = N * C
        NUM_G: tl.constexpr = BLOCK_C // 128
        j = tl.arange(0, N)
        pre_s = tl.load(scale_ptr)
        post_s = tl.load(scale_ptr + 1)
        base_pre = tl.load(base_ptr + j)
        base_post = tl.load(base_ptr + N + j)
        g = tl.arange(0, NUM_G)
        c = tl.arange(0, 128)
        d_off = g[:, None] * 128 + c[None, :]
        d_mask = d_off < C
        gw = tl.load(gamma_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
        if USE_GDC:
            _gdc_wait()
        s = tl.arange(0, NUM_SPLITS_P2)
        smask = s < NUM_SPLITS
        pbase = part_ptr + (pid * NUM_SPLITS + s[:, None]) * PART_STRIDE
        dots_pre = tl.sum(tl.load(pbase + j[None, :], mask=smask[:, None], other=0.0), axis=0)
        dots_post = tl.sum(tl.load(pbase + N + j[None, :], mask=smask[:, None], other=0.0), axis=0)
        sq = tl.sum(tl.load(part_ptr + (pid * NUM_SPLITS + s) * PART_STRIDE + 2 * N, mask=smask, other=0.0,), axis=0,)
        inv_rms = tl.rsqrt(sq / nc + norm_eps)
        pre = tl.sigmoid(dots_pre * inv_rms * pre_s + base_pre) + hc_eps
        post = magnitude * tl.sigmoid(dots_post * inv_rms * post_s + base_post) + hc_eps
        tl.store(post_out_ptr + pid * N + j, post)
        p0 = tl.sum(tl.where(j == 0, pre, 0.0), axis=0)
        p1 = tl.sum(tl.where(j == 1, pre, 0.0), axis=0)
        p2 = tl.sum(tl.where(j == 2, pre, 0.0), axis=0)
        p3 = tl.sum(tl.where(j == 3, pre, 0.0), axis=0)
        sbase = res_ptr + pid * nc + d_off
        acc = p0 * tl.load(sbase + 0 * C, mask=d_mask, other=0.0).to(tl.float32)
        acc += p1 * tl.load(sbase + 1 * C, mask=d_mask, other=0.0).to(tl.float32)
        acc += p2 * tl.load(sbase + 2 * C, mask=d_mask, other=0.0).to(tl.float32)
        acc += p3 * tl.load(sbase + 3 * C, mask=d_mask, other=0.0).to(tl.float32)
        mv = acc.to(tl.bfloat16).to(tl.float32)
        var = tl.sum(mv * mv) / C
        inv = tl.rsqrt(var + rms_eps)
        y = mv * inv * gw
        yb = y.to(hidden_out_ptr.dtype.element_ty)
        tl.store(hidden_out_ptr + pid * C + d_off, yb, mask=d_mask)
        if QUANT_UE8M0:
            NUM_G4: tl.constexpr = C // 512
            PAD_G4: tl.constexpr = BLOCK_C // 512
            yf = yb.to(tl.float32)
            am = tl.maximum(tl.max(tl.abs(yf), axis=1), 1e-4)
            bits = (am / 448.0).to(tl.int32, bitcast=True)
            exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
            scale_f = (exp << 23).to(tl.float32, bitcast=True)
            qf = tl.clamp(yf / scale_f[:, None], -448.0, 448.0).to(tl.float8e4nv)
            tl.store(q_fp8_ptr + pid * C + d_off, qf, mask=d_mask)
            exp4 = tl.reshape(exp, (PAD_G4, 4))
            sh = tl.arange(0, 4) * 8
            packed = tl.sum((exp4 & 0xFF) << sh[None, :], axis=1)
            g4 = tl.arange(0, PAD_G4)
            tl.store(q_s_ptr + g4 * aligned_m + pid, packed, mask=g4 < NUM_G4)
    @triton.jit(do_not_specialize=["tokens"])
    def _hy4_ihc_expand_streams_kernel(hidden_ptr, out_ptr, tokens, C: tl.constexpr, N: tl.constexpr,
        BLOCK_D: tl.constexpr,):
        """Zero-ATen stream replication [T, C] -> [T, N, C]."""
        pid_t = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d < C
        h = tl.load(hidden_ptr + pid_t * C + d, mask=d_mask, other=0.0)
        base = out_ptr + pid_t * (N * C) + d
        for m in tl.static_range(N):
            tl.store(base + m * C, h, mask=d_mask)
    @triton.jit(do_not_specialize=["tokens"])
    def _hy4_ihc_head_epilogue_rmsnorm_kernel(res_ptr, part_ptr, scale_ptr, base_ptr, gamma_ptr, out_ptr, tokens,
        norm_eps, hc_eps, rms_eps, C: tl.constexpr, N: tl.constexpr, BLOCK_C: tl.constexpr, NUM_SPLITS: tl.constexpr,
        NUM_SPLITS_P2: tl.constexpr, PART_STRIDE: tl.constexpr, USE_GDC: tl.constexpr,):
        """Stage-2 epilogue for final Hy4HyperHead collapse + final RMSNorm."""
        pid = tl.program_id(0).to(tl.int64)
        nc: tl.constexpr = N * C
        j = tl.arange(0, N)
        sc = tl.load(scale_ptr)
        bp = tl.load(base_ptr + j)
        d_off = tl.arange(0, BLOCK_C)
        d_mask = d_off < C
        gw = tl.load(gamma_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
        if USE_GDC:
            _gdc_wait()
        s = tl.arange(0, NUM_SPLITS_P2)
        smask = s < NUM_SPLITS
        pbase = part_ptr + (pid * NUM_SPLITS + s[:, None]) * PART_STRIDE
        dots = tl.sum(tl.load(pbase + j[None, :], mask=smask[:, None], other=0.0), axis=0)
        sq = tl.sum(tl.load(part_ptr + (pid * NUM_SPLITS + s) * PART_STRIDE + N, mask=smask, other=0.0,), axis=0,)
        inv_rms = tl.rsqrt(sq / nc + norm_eps)
        pre = tl.sigmoid(dots * inv_rms * sc + bp) + hc_eps
        p0 = tl.sum(tl.where(j == 0, pre, 0.0), axis=0)
        p1 = tl.sum(tl.where(j == 1, pre, 0.0), axis=0)
        p2 = tl.sum(tl.where(j == 2, pre, 0.0), axis=0)
        p3 = tl.sum(tl.where(j == 3, pre, 0.0), axis=0)
        sbase = res_ptr + pid * nc + d_off
        acc = p0 * tl.load(sbase + 0 * C, mask=d_mask, other=0.0).to(tl.float32)
        acc += p1 * tl.load(sbase + 1 * C, mask=d_mask, other=0.0).to(tl.float32)
        acc += p2 * tl.load(sbase + 2 * C, mask=d_mask, other=0.0).to(tl.float32)
        acc += p3 * tl.load(sbase + 3 * C, mask=d_mask, other=0.0).to(tl.float32)
        mv = acc.to(tl.bfloat16).to(tl.float32)
        var = tl.sum(mv * mv, axis=0) / C
        inv = tl.rsqrt(var + rms_eps)
        y = mv * inv * gw
        tl.store(out_ptr + pid * C + d_off, y.to(out_ptr.dtype.element_ty), mask=d_mask)
    @triton.jit(do_not_specialize=["tokens"])
    def _hy4_ihc_embed_lookup_kernel(embed_ptr, ids_ptr, out_ptr, tokens, D: tl.constexpr, BLOCK_D: tl.constexpr,
        USE_GDC: tl.constexpr = False,):
        """Zero-ATen vocab lookup supporting both int32 and int64 token IDs."""
        pid_t = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        tok_id = tl.load(ids_ptr + pid_t).to(tl.int64)
        if USE_GDC:
            _gdc_launch_dependents()
        d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d < D
        v = tl.load(embed_ptr + tok_id * D + d, mask=d_mask, other=0.0)
        tl.store(out_ptr + pid_t * D + d, v, mask=d_mask)
    @triton.jit(do_not_specialize=["rows"])
    def _hy4_ihc_tp_gather_transpose_kernel(in_ptr, out_ptr, rows, TP_SIZE: tl.constexpr, WIDTH: tl.constexpr,
        BLOCK_W: tl.constexpr,):
        """Zero-ATen [TP, rows, W] -> [rows, TP, W] contiguous transpose."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_w = tl.program_id(1).to(tl.int64)
        rows64 = rows.to(tl.int64)
        w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        w_mask = w < WIDTH
        for tp in tl.static_range(TP_SIZE):
            v = tl.load(in_ptr + (tp * rows64 + pid_r) * WIDTH + w, mask=w_mask, other=0.0,)
            tl.store(out_ptr + (pid_r * TP_SIZE + tp) * WIDTH + w, v, mask=w_mask,)
    @triton.jit
    def _hy4_fp32_to_bf16_hilo_kernel(fn_ptr, out_ptr, FN_ROWS: tl.constexpr, NC: tl.constexpr, BLOCK: tl.constexpr,):
        'Zero-ATen FP32 -> (hi, lo) BF16 split preserving ~16-bit mantissa'
        pid = tl.program_id(0).to(tl.int64)
        n_blks: tl.constexpr = NC // BLOCK
        r = pid // n_blks
        b = pid % n_blks
        offs = b * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(fn_ptr + r * NC + offs)
        hi = v.to(tl.bfloat16)
        lo = (v - hi.to(tl.float32)).to(tl.bfloat16)
        tl.store(out_ptr + r * NC + offs, hi)
        tl.store(out_ptr + (r + FN_ROWS) * NC + offs, lo)
    @triton.jit(do_not_specialize=["tokens"])
    def _hy4_ihc_prefill_combine_sq_3072_kernel(aux_ptr, res_ptr, post_prev_ptr, sq_ptr, tokens,
        OP_MODE: tl.constexpr,):
        'HBM-roofline unmasked 3x1024 prefill Stage-1 kernel for C=3072, N=4.'
        pid = tl.program_id(0).to(tl.int64)
        c = tl.arange(0, 1024)
        rbase = res_ptr + pid * 12288
        sq = tl.zeros((1024,), dtype=tl.float32)
        if OP_MODE == 1:
            p0 = tl.load(post_prev_ptr + pid * 4 + 0)
            p1 = tl.load(post_prev_ptr + pid * 4 + 1)
            p2 = tl.load(post_prev_ptr + pid * 4 + 2)
            p3 = tl.load(post_prev_ptr + pid * 4 + 3)
            abase = aux_ptr + pid * 3072
            for tile in tl.static_range(3):
                d = tile * 1024 + c
                sub = tl.load(abase + d).to(tl.float32)
                for m in tl.static_range(4):
                    pm = p0 if m == 0 else (p1 if m == 1 else (p2 if m == 2 else p3))
                    rv = tl.load(rbase + m * 3072 + d).to(tl.float32)
                    yb = _fadd_rn(_fmul_rn(pm, sub), rv).to(res_ptr.dtype.element_ty)
                    tl.store(rbase + m * 3072 + d, yb)
                    xf = yb.to(tl.float32)
                    sq += xf * xf
        elif OP_MODE == 2:
            abase = aux_ptr + pid * 12288
            for tile in tl.static_range(3):
                d = tile * 1024 + c
                for m in tl.static_range(4):
                    rv = tl.load(rbase + m * 3072 + d).to(tl.float32)
                    dv = tl.load(abase + m * 3072 + d).to(tl.float32)
                    yb = _fadd_rn(rv, dv).to(res_ptr.dtype.element_ty)
                    tl.store(rbase + m * 3072 + d, yb)
                    xf = yb.to(tl.float32)
                    sq += xf * xf
        elif OP_MODE == 3:
            abase = aux_ptr + pid * 3072
            for tile in tl.static_range(3):
                d = tile * 1024 + c
                hb = tl.load(abase + d)
                for m in tl.static_range(4):
                    tl.store(rbase + m * 3072 + d, hb)
                xf = hb.to(tl.float32)
                sq += 4.0 * (xf * xf)
        else:
            for tile in tl.static_range(3):
                d = tile * 1024 + c
                for m in tl.static_range(4):
                    xf = tl.load(rbase + m * 3072 + d).to(tl.float32)
                    sq += xf * xf
        tl.store(sq_ptr + pid, tl.sum(sq, axis=0))
    @triton.jit(do_not_specialize=["tokens", "aligned_m"])
    def _hy4_ihc_prefill_mix_rmsnorm_3072_kernel(res_ptr, sq_ptr, dots_hilo_ptr, scale_ptr, base_ptr, gamma_ptr,
        post_out_ptr, hidden_out_ptr, q_fp8_ptr, q_s_ptr, tokens, aligned_m, magnitude, norm_eps, hc_eps, rms_eps,
        OUT_ROWS: tl.constexpr, QUANT_UE8M0: tl.constexpr = False,):
        'HBM-roofline unmasked 3x[8, 128] prefill Stage-3 epilogue for'
        pid = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, 4)
        sq = tl.load(sq_ptr + pid)
        inv_rms = tl.rsqrt(sq / 12288.0 + norm_eps)
        dbase = dots_hilo_ptr + pid * (2 * OUT_ROWS)
        dots_pre = tl.load(dbase + j) + tl.load(dbase + OUT_ROWS + j)
        pre_s = tl.load(scale_ptr)
        base_pre = tl.load(base_ptr + j)
        pre = tl.sigmoid(dots_pre * inv_rms * pre_s + base_pre) + hc_eps
        if OUT_ROWS == 8:
            dots_post = tl.load(dbase + 4 + j) + tl.load(dbase + 12 + j)
            post_s = tl.load(scale_ptr + 1)
            base_post = tl.load(base_ptr + 4 + j)
            post = (magnitude * tl.sigmoid(dots_post * inv_rms * post_s + base_post) + hc_eps)
            tl.store(post_out_ptr + pid * 4 + j, post)
        p0 = tl.sum(tl.where(j == 0, pre, 0.0), axis=0)
        p1 = tl.sum(tl.where(j == 1, pre, 0.0), axis=0)
        p2 = tl.sum(tl.where(j == 2, pre, 0.0), axis=0)
        p3 = tl.sum(tl.where(j == 3, pre, 0.0), axis=0)
        g = tl.arange(0, 8)
        c = tl.arange(0, 128)
        t0 = g[:, None] * 128 + c[None, :]
        t1 = t0 + 1024
        t2 = t0 + 2048
        rbase = res_ptr + pid * 12288
        a0 = (p0 * tl.load(rbase + t0).to(tl.float32) + p1 * tl.load(rbase + 3072 + t0).to(tl.float32)
            + p2 * tl.load(rbase + 6144 + t0).to(tl.float32) + p3 * tl.load(rbase + 9216 + t0).to(tl.float32))
        a1 = (p0 * tl.load(rbase + t1).to(tl.float32) + p1 * tl.load(rbase + 3072 + t1).to(tl.float32)
            + p2 * tl.load(rbase + 6144 + t1).to(tl.float32) + p3 * tl.load(rbase + 9216 + t1).to(tl.float32))
        a2 = (p0 * tl.load(rbase + t2).to(tl.float32) + p1 * tl.load(rbase + 3072 + t2).to(tl.float32)
            + p2 * tl.load(rbase + 6144 + t2).to(tl.float32) + p3 * tl.load(rbase + 9216 + t2).to(tl.float32))
        m0 = a0.to(tl.bfloat16).to(tl.float32)
        m1 = a1.to(tl.bfloat16).to(tl.float32)
        m2 = a2.to(tl.bfloat16).to(tl.float32)
        inv = tl.rsqrt(tl.sum(m0 * m0 + m1 * m1 + m2 * m2) / 3072.0 + rms_eps)
        y0 = (m0 * inv * tl.load(gamma_ptr + t0).to(tl.float32)).to(hidden_out_ptr.dtype.element_ty)
        y1 = (m1 * inv * tl.load(gamma_ptr + t1).to(tl.float32)).to(hidden_out_ptr.dtype.element_ty)
        y2 = (m2 * inv * tl.load(gamma_ptr + t2).to(tl.float32)).to(hidden_out_ptr.dtype.element_ty)
        hbase = hidden_out_ptr + pid * 3072
        tl.store(hbase + t0, y0)
        tl.store(hbase + t1, y1)
        tl.store(hbase + t2, y2)
        if QUANT_UE8M0:
            qbase = q_fp8_ptr + pid * 3072
            _hy4_ihc_quant_1024_tile(y0, t0, qbase, q_s_ptr, pid, aligned_m, 0)
            _hy4_ihc_quant_1024_tile(y1, t1, qbase, q_s_ptr, pid, aligned_m, 2)
            _hy4_ihc_quant_1024_tile(y2, t2, qbase, q_s_ptr, pid, aligned_m, 4)
_PREFILL_GEMM_MIN_TOKENS = 1536
def _select_stream_split(tokens: int, hidden: int) -> tuple[int, int, int, int]:
    'Coarse static split-stream geometry ``(splits_c, block_d, steps, nw1)``'
    if hidden % 256 != 0:
        block_d = 128
        n_chunks = hidden // block_d
        target_c = 12 if tokens < 16 else (6 if tokens < 65 else (3 if tokens < 128 else 1))
        limit = min(n_chunks, max(1, target_c))
        splits_c = next((s for s in range(limit, 0, -1) if n_chunks % s == 0), 1)
        return splits_c, block_d, n_chunks // splits_c, 4
    if tokens < 32:
        block_d, target_c, nw1 = 256, 12, 2
    elif tokens < 192 and hidden % 512 == 0:
        block_d, target_c, nw1 = 512, 2, 4
    elif tokens < 65:
        block_d, target_c, nw1 = 256, 6, 4
    elif tokens < 128:
        block_d, target_c, nw1 = 256, 3, 4
    else:
        block_d = 512 if hidden % 512 == 0 else 256
        target_c = 1
        nw1 = 8 if block_d == 512 else 4
    n_chunks = hidden // block_d
    limit = min(n_chunks, max(1, target_c))
    splits_c = next((s for s in range(limit, 0, -1) if n_chunks % s == 0), 1)
    return splits_c, block_d, n_chunks // splits_c, nw1
def _check_gamma_and_hc_weights(device: torch.device, hidden: int, n: int, fn: torch.Tensor, scale: torch.Tensor,
    base: torch.Tensor, gamma: torch.Tensor, *, fn_rows: int,) -> bool:
    nc = n * hidden
    if (fn.dtype != torch.float32 or not fn.is_contiguous() or fn.device != device or tuple(fn.shape) != (fn_rows, nc)
        ):
        return False
    if (base.dtype != torch.float32 or not base.is_contiguous() or base.device != device or base.numel() != fn_rows):
        return False
    scale_expected = 2 if fn_rows == 2 * n else 1
    if (scale.dtype != torch.float32 or not scale.is_contiguous() or scale.device != device
        or scale.numel() != scale_expected):
        return False
    if (gamma.device != device or not gamma.is_contiguous() or gamma.dim() != 1 or gamma.numel() != hidden):
        return False
    return True
_FN_HILO_CACHE: dict[tuple, tuple] = {}
_FN_HILO_MAX_ENTRIES = 256
def _get_fn_hilo(fn: torch.Tensor) -> torch.Tensor:
    'Return ``[2 * FN_ROWS, 12288]`` (hi, lo) BF16 weight matrix, cached'
    fn_rows = int(fn.shape[0])
    dev = fn.device
    capturing = bool(dev.type == "cuda" and torch.cuda.is_current_stream_capturing())
    ver = -1 if fn.is_inference() else int(fn._version)
    key = (int(fn.data_ptr()), ver, fn_rows, int(dev.index if dev.index is not None else torch.cuda.current_device()),
        )
    if not capturing:
        hit = _FN_HILO_CACHE[key] if key in _FN_HILO_CACHE else None
        if hit is not None:
            ref, cached = hit
            if ref() is fn:
                return cached
            _FN_HILO_CACHE.pop(key, None)
    fn_hilo = torch.empty((2 * fn_rows, 12288), dtype=torch.bfloat16, device=dev)
    _hy4_fp32_to_bf16_hilo_kernel[(fn_rows * 12,)](fn, fn_hilo, FN_ROWS=fn_rows, NC=12288, BLOCK=1024, num_warps=4)
    if not capturing:
        if len(_FN_HILO_CACHE) >= _FN_HILO_MAX_ENTRIES:
            dead_keys = [k for k, (r, _) in _FN_HILO_CACHE.items() if r() is None]
            for dk in dead_keys:
                _FN_HILO_CACHE.pop(dk, None)
            if len(_FN_HILO_CACHE) >= _FN_HILO_MAX_ENTRIES:
                _FN_HILO_CACHE.pop(next(iter(_FN_HILO_CACHE)))
        _FN_HILO_CACHE[key] = (weakref.ref(fn), fn_hilo)
    return fn_hilo
def _launch_prefill_gemm_mix_rmsnorm(*, op_mode: int, aux_flat: torch.Tensor, res_flat: torch.Tensor,
    post_prev_flat: torch.Tensor, fn: torch.Tensor, scale2: torch.Tensor, base: torch.Tensor, gamma: torch.Tensor,
    lead: tuple, tokens: int, norm_eps: float, hc_eps: float, rms_eps: float, magnitude: float,
    return_fp8_ue8m0: bool, post_norm_w: torch.Tensor | None = None, post_norm_eps: float = 0.0,):
    'HBM-roofline prefill path (C=3072, N=4, T>=1536): decomposes per-token'
    dev = res_flat.device
    sq = torch.empty((tokens,), dtype=torch.float32, device=dev)
    next_post = torch.empty(lead + (4,), dtype=torch.float32, device=dev)
    hidden_out = torch.empty(lead + (3072,), dtype=torch.bfloat16, device=dev)
    fn_hilo = _get_fn_hilo(fn)
    if post_norm_w is not None and op_mode == 1:
        aux_flat = norm_kernels.rmsnorm_fused(aux_flat, post_norm_w, post_norm_eps)
    _hy4_ihc_prefill_combine_sq_3072_kernel[(tokens,)](
        aux_flat, res_flat, post_prev_flat, sq, tokens, OP_MODE=op_mode, num_warps=8)
    dots_hilo = torch.mm(res_flat.view(tokens, 12288), fn_hilo.t(), out_dtype=torch.float32)
    if return_fp8_ue8m0:
        aligned_m = ((tokens + 3) // 4) * 4
        q_fp8 = torch.empty((tokens, 3072), dtype=torch.float8_e4m3fn, device=dev)
        q_s_raw = torch.empty((6, aligned_m), dtype=torch.int32, device=dev)
    else:
        aligned_m = 1
        q_fp8 = hidden_out
        q_s_raw = sq
    _hy4_ihc_prefill_mix_rmsnorm_3072_kernel[(tokens,)](res_flat, sq, dots_hilo, scale2, base, gamma,
        next_post.view(tokens, 4), hidden_out.view(tokens, 3072), q_fp8, q_s_raw, tokens, aligned_m, magnitude,
        norm_eps, hc_eps, rms_eps, OUT_ROWS=8, QUANT_UE8M0=return_fp8_ue8m0, num_warps=4,)
    fp8_pair = (q_fp8, q_s_raw.transpose(0, 1)[:tokens, :]) if return_fp8_ue8m0 else None
    return next_post, hidden_out, fp8_pair
def _launch_prefill_gemm_head_rmsnorm(*, op_mode: int, aux_flat: torch.Tensor, res_flat: torch.Tensor,
    post_prev_flat: torch.Tensor, fn: torch.Tensor, scale1: torch.Tensor, base: torch.Tensor, gamma: torch.Tensor,
    lead: tuple, tokens: int, norm_eps: float, hc_eps: float, rms_eps: float, post_norm_w: torch.Tensor | None = None,
    post_norm_eps: float = 0.0,) -> torch.Tensor:
    """HBM-roofline prefill path (C=3072, N=4, T>=1536) for final head + RMSNorm."""
    dev = res_flat.device
    sq = torch.empty((tokens,), dtype=torch.float32, device=dev)
    out = torch.empty(lead + (3072,), dtype=torch.bfloat16, device=dev)
    fn_hilo = _get_fn_hilo(fn)
    if post_norm_w is not None and op_mode == 1:
        aux_flat = norm_kernels.rmsnorm_fused(aux_flat, post_norm_w, post_norm_eps)
    _hy4_ihc_prefill_combine_sq_3072_kernel[(tokens,)](
        aux_flat, res_flat, post_prev_flat, sq, tokens, OP_MODE=op_mode, num_warps=8)
    dots_hilo = torch.mm(res_flat.view(tokens, 12288), fn_hilo.t(), out_dtype=torch.float32)
    _hy4_ihc_prefill_mix_rmsnorm_3072_kernel[(tokens,)](res_flat, sq, dots_hilo, scale1, base, gamma, sq,
        out.view(tokens, 3072), out, sq, tokens, 1, 0.0, norm_eps, hc_eps, rms_eps, OUT_ROWS=4, QUANT_UE8M0=False,
        num_warps=4,)
    return out
def _launch_stage1_stage2_mix_rmsnorm(*, op_mode: int, aux_flat: torch.Tensor, res_flat: torch.Tensor,
    post_prev_flat: torch.Tensor, fn: torch.Tensor, scale2: torch.Tensor, base: torch.Tensor, gamma: torch.Tensor,
    lead: tuple, tokens: int, hidden: int, n: int, norm_eps: float, hc_eps: float, rms_eps: float, magnitude: float,
    return_fp8_ue8m0: bool, post_norm_w: torch.Tensor | None = None, post_norm_eps: float = 0.0,):
    if hidden == 3072 and n == 4 and tokens >= _PREFILL_GEMM_MIN_TOKENS:
        return _launch_prefill_gemm_mix_rmsnorm(op_mode=op_mode, aux_flat=aux_flat, res_flat=res_flat,
            post_prev_flat=post_prev_flat, fn=fn, scale2=scale2, base=base, gamma=gamma, lead=lead, tokens=tokens,
            norm_eps=norm_eps, hc_eps=hc_eps, rms_eps=rms_eps, magnitude=magnitude, return_fp8_ue8m0=return_fp8_ue8m0,
            post_norm_w=post_norm_w, post_norm_eps=post_norm_eps,)
    dev = res_flat.device
    if post_norm_w is not None and op_mode == 1:
        aux_flat = norm_kernels.rmsnorm_fused(aux_flat, post_norm_w, post_norm_eps)
    splits_c, block_d, steps, nw1 = _select_stream_split(tokens, hidden)
    num_splits = n * splits_c
    num_splits_p2 = _next_pow2(num_splits)
    part_stride = 16
    block_c = _next_pow2(hidden)
    nw2 = 16 if block_c >= 8192 else (8 if block_c >= 2048 else 4)
    use_pdl = _supports_pdl(dev)
    wait_gdc = use_pdl and (op_mode == 1 or op_mode == 3)
    pdl_s1_kw = {"launch_pdl": True} if wait_gdc else {}
    pdl_s2_kw = {"launch_pdl": True} if use_pdl else {}
    parts = torch.empty((tokens, num_splits, part_stride), dtype=torch.float32, device=dev)
    next_post = torch.empty(lead + (n,), dtype=torch.float32, device=dev)
    hidden_out = torch.empty(lead + (hidden,), dtype=torch.bfloat16, device=dev)
    quant = return_fp8_ue8m0 and (hidden % 512 == 0)
    if quant:
        aligned_m = ((tokens + 3) // 4) * 4
        q_fp8 = torch.empty((tokens, hidden), dtype=torch.float8_e4m3fn, device=dev)
        q_s_raw = torch.empty((hidden // 512, aligned_m), dtype=torch.int32, device=dev)
    else:
        aligned_m = 1
        q_fp8 = hidden_out
        q_s_raw = parts
    _hy4_ihc_stage1_stream_split_kernel[(tokens, num_splits)](aux_flat, res_flat, post_prev_flat, fn, parts, tokens,
        C=hidden, N=n, OUT_ROWS=2 * n, BLOCK_D=block_d, STEPS=steps,
        SPLITS_C=splits_c, NUM_SPLITS=num_splits, PART_STRIDE=part_stride,
        OP_MODE=op_mode, USE_GDC=use_pdl, WAIT_GDC=wait_gdc, num_warps=nw1, **pdl_s1_kw,)
    _hy4_ihc_epilogue_mix_rmsnorm_kernel[(tokens,)](res_flat, parts, scale2, base, gamma, next_post.view(tokens, n),
        hidden_out.view(tokens, hidden), q_fp8, q_s_raw, tokens, aligned_m,
        magnitude, norm_eps, hc_eps, rms_eps, C=hidden, N=n, BLOCK_C=block_c,
        NUM_SPLITS=num_splits, NUM_SPLITS_P2=num_splits_p2, PART_STRIDE=part_stride,
        USE_GDC=use_pdl, QUANT_UE8M0=quant, num_warps=nw2, **pdl_s2_kw,)
    fp8_pair = (q_fp8, q_s_raw.transpose(0, 1)[:tokens, :]) if quant else None
    return next_post, hidden_out, fp8_pair
def _validate_hc_streams(streams: torch.Tensor, hc_mult: int, fn: torch.Tensor, scale: torch.Tensor,
    base: torch.Tensor, gamma: torch.Tensor, *, fn_rows: int,):
    if not _HAS_TRITON or not _can_use_hc_pre(streams, hc_mult):
        return None
    hidden = int(streams.shape[-1])
    if hidden < 128 or hidden > 8192 or hidden % 128 != 0:
        return None
    dev = streams.device
    if not _check_gamma_and_hc_weights(dev, hidden, hc_mult, fn, scale, base, gamma, fn_rows=fn_rows):
        return None
    lead = tuple(streams.shape[:-2])
    tokens = streams.numel() // (hc_mult * hidden)
    return lead, tokens, hidden, dev, streams.view(tokens, hc_mult, hidden)
def _validate_hc_combine_args(post_prev: torch.Tensor, sublayer_out: torch.Tensor, residual: torch.Tensor,
    fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, gamma: torch.Tensor, hc_mult: int, *, fn_rows: int,
    post_norm_w: torch.Tensor | None = None,):
    parsed = _validate_hc_streams(residual, hc_mult, fn, scale, base, gamma, fn_rows=fn_rows)
    if parsed is None:
        return None
    lead, tokens, hidden, dev, res_flat = parsed
    if (sublayer_out.dtype != torch.bfloat16 or not sublayer_out.is_contiguous() or sublayer_out.device != dev
        or tuple(sublayer_out.shape) != lead + (hidden,)):
        return None
    if (post_prev.dtype != torch.float32 or not post_prev.is_contiguous() or post_prev.device != dev
        or tuple(post_prev.shape) != lead + (hc_mult,)):
        return None
    if post_norm_w is not None and (post_norm_w.device != dev or not post_norm_w.is_contiguous()
        or post_norm_w.dim() != 1 or post_norm_w.numel() != hidden):
        return None
    return (lead, tokens, hidden, res_flat, sublayer_out.view(tokens, hidden), post_prev.view(tokens, hc_mult),)
def ihc_combine_pre_mix_rmsnorm(post_prev: torch.Tensor, sublayer_out: torch.Tensor, residual: torch.Tensor,
    fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, gamma: torch.Tensor, *, norm_eps: float, hc_eps: float,
    rms_eps: float, magnitude: float, hc_mult: int = 4, return_fp8_ue8m0: bool = False,
    post_norm_w: torch.Tensor | None = None, post_norm_eps: float = 0.0,):
    'Fused 2-kernel 3-stage PDL/GDC iHC transition: optional sublayer post-norm'
    n = hc_mult
    parsed = _validate_hc_combine_args(post_prev, sublayer_out, residual, fn, scale, base, gamma, n, fn_rows=2 * n,
        post_norm_w=post_norm_w,)
    if parsed is None:
        return None
    lead, tokens, hidden, res_flat, out_flat, post_prev_flat = parsed
    next_post, hidden_out, fp8_pair = _launch_stage1_stage2_mix_rmsnorm(op_mode=1, aux_flat=out_flat,
        res_flat=res_flat, post_prev_flat=post_prev_flat, fn=fn, scale2=scale.reshape(2), base=base, gamma=gamma,
        lead=lead, tokens=tokens, hidden=hidden, n=n, norm_eps=norm_eps, hc_eps=hc_eps, rms_eps=rms_eps,
        magnitude=magnitude, return_fp8_ue8m0=return_fp8_ue8m0, post_norm_w=post_norm_w, post_norm_eps=post_norm_eps,)
    if return_fp8_ue8m0:
        return residual, next_post, hidden_out, fp8_pair
    return residual, next_post, hidden_out
def ihc_pre_mix_rmsnorm(streams: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor,
    gamma: torch.Tensor, *, norm_eps: float, hc_eps: float, rms_eps: float, magnitude: float, hc_mult: int = 4,
    return_fp8_ue8m0: bool = False,):
    'Fused 2-kernel PDL/GDC ``hc_pre`` + ``apply_mix`` + ``hy4_rmsnorm``'
    n = hc_mult
    parsed = _validate_hc_streams(streams, n, fn, scale, base, gamma, fn_rows=2 * n)
    if parsed is None:
        return None
    lead, tokens, hidden, _, res_flat = parsed
    post_out, hidden_out, fp8_pair = _launch_stage1_stage2_mix_rmsnorm(op_mode=0, aux_flat=res_flat,
        res_flat=res_flat, post_prev_flat=scale, fn=fn, scale2=scale.reshape(2), base=base, gamma=gamma, lead=lead,
        tokens=tokens, hidden=hidden, n=n, norm_eps=norm_eps, hc_eps=hc_eps, rms_eps=rms_eps, magnitude=magnitude,
        return_fp8_ue8m0=return_fp8_ue8m0,)
    if return_fp8_ue8m0:
        return post_out, hidden_out, fp8_pair
    return post_out, hidden_out
def ihc_add_pre_mix_rmsnorm(streams: torch.Tensor, delta: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor,
    base: torch.Tensor, gamma: torch.Tensor, *, norm_eps: float, hc_eps: float, rms_eps: float, magnitude: float,
    hc_mult: int = 4, return_fp8_ue8m0: bool = False,):
    'Fused in-place ``streams += delta`` (Engram) + ``hc_pre`` + ``apply_mix``'
    n = hc_mult
    parsed = _validate_hc_streams(streams, n, fn, scale, base, gamma, fn_rows=2 * n)
    if parsed is None:
        return None
    lead, tokens, hidden, dev, res_flat = parsed
    if (delta.dtype != torch.bfloat16 or not delta.is_contiguous() or delta.device != dev
        or tuple(delta.shape) != tuple(streams.shape)):
        return None
    post_out, hidden_out, fp8_pair = _launch_stage1_stage2_mix_rmsnorm(op_mode=2,
        aux_flat=delta.view(tokens, n, hidden), res_flat=res_flat, post_prev_flat=scale, fn=fn,
        scale2=scale.reshape(2), base=base, gamma=gamma, lead=lead, tokens=tokens, hidden=hidden, n=n,
        norm_eps=norm_eps, hc_eps=hc_eps, rms_eps=rms_eps, magnitude=magnitude, return_fp8_ue8m0=return_fp8_ue8m0,)
    if return_fp8_ue8m0:
        return streams, post_out, hidden_out, fp8_pair
    return streams, post_out, hidden_out
def ihc_expand_streams(hidden: torch.Tensor, hc_mult: int = 4) -> torch.Tensor | None:
    """Zero-ATen stream replication ``[..., C] -> [..., N, C]``."""
    if (not _HAS_TRITON or hc_mult != 4 or not hidden.is_cuda or hidden.dtype != torch.bfloat16
        or torch.version.hip is not None or torch.is_grad_enabled() or not hidden.is_contiguous()
        or hidden.dim() not in (2, 3) or hidden.numel() == 0):
        return None
    lead = tuple(hidden.shape[:-1])
    c = int(hidden.shape[-1])
    tokens = hidden.numel() // c
    out = torch.empty(lead + (hc_mult, c), dtype=hidden.dtype, device=hidden.device)
    block_d = 256 if c >= 256 else _next_pow2(max(c, 16))
    _hy4_ihc_expand_streams_kernel[(tokens, triton.cdiv(c, block_d))](hidden.view(tokens, c),
        out.view(tokens, hc_mult, c), tokens, C=c, N=hc_mult, BLOCK_D=block_d, num_warps=4,)
    return out
def ihc_expand_pre_mix_rmsnorm(hidden: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor,
    gamma: torch.Tensor, *, norm_eps: float, hc_eps: float, rms_eps: float, magnitude: float, hc_mult: int = 4,
    return_fp8_ue8m0: bool = False,):
    'Fused layer-0 stream expand ``[B, S, C] -> [B, S, N, C]`` + layer-0'
    if (not _HAS_TRITON or hc_mult != 4 or not hidden.is_cuda or hidden.dtype != torch.bfloat16
        or torch.version.hip is not None or torch.is_grad_enabled() or not hidden.is_contiguous()
        or hidden.dim() not in (2, 3) or hidden.numel() == 0):
        return None
    n = hc_mult
    c = int(hidden.shape[-1])
    if c < 128 or c > 8192 or c % 128 != 0 or (n * c) % 256 != 0:
        return None
    dev = hidden.device
    if not _check_gamma_and_hc_weights(dev, c, n, fn, scale, base, gamma, fn_rows=2 * n):
        return None
    lead = tuple(hidden.shape[:-1])
    tokens = hidden.numel() // c
    streams = torch.empty(lead + (n, c), dtype=torch.bfloat16, device=dev)
    post_out, norm_out, fp8_pair = _launch_stage1_stage2_mix_rmsnorm(op_mode=3, aux_flat=hidden.view(tokens, c),
        res_flat=streams.view(tokens, n, c), post_prev_flat=scale, fn=fn, scale2=scale.reshape(2), base=base,
        gamma=gamma, lead=lead, tokens=tokens, hidden=c, n=n, norm_eps=norm_eps, hc_eps=hc_eps, rms_eps=rms_eps,
        magnitude=magnitude, return_fp8_ue8m0=return_fp8_ue8m0,)
    if return_fp8_ue8m0:
        return streams, post_out, norm_out, fp8_pair
    return streams, post_out, norm_out
def _launch_head_rmsnorm(*, op_mode: int, aux_flat: torch.Tensor, res_flat: torch.Tensor,
    post_prev_flat: torch.Tensor, fn: torch.Tensor, scale1: torch.Tensor, base: torch.Tensor, gamma: torch.Tensor,
    lead: tuple, tokens: int, hidden: int, n: int, norm_eps: float, hc_eps: float, rms_eps: float,
    post_norm_w: torch.Tensor | None = None, post_norm_eps: float = 0.0,) -> torch.Tensor:
    if hidden == 3072 and n == 4 and tokens >= _PREFILL_GEMM_MIN_TOKENS:
        return _launch_prefill_gemm_head_rmsnorm(op_mode=op_mode, aux_flat=aux_flat, res_flat=res_flat,
            post_prev_flat=post_prev_flat, fn=fn, scale1=scale1, base=base, gamma=gamma, lead=lead, tokens=tokens,
            norm_eps=norm_eps, hc_eps=hc_eps, rms_eps=rms_eps, post_norm_w=post_norm_w, post_norm_eps=post_norm_eps,)
    dev = res_flat.device
    if post_norm_w is not None and op_mode == 1:
        aux_flat = norm_kernels.rmsnorm_fused(aux_flat, post_norm_w, post_norm_eps)
    splits_c, block_d, steps, nw1 = _select_stream_split(tokens, hidden)
    num_splits = n * splits_c
    num_splits_p2 = _next_pow2(num_splits)
    part_stride = 8
    block_c = _next_pow2(hidden)
    nw2 = 16 if block_c >= 8192 else (8 if block_c >= 2048 else 4)
    use_pdl = _supports_pdl(dev)
    wait_gdc = use_pdl and (op_mode == 1)
    pdl_s1_kw = {"launch_pdl": True} if wait_gdc else {}
    pdl_s2_kw = {"launch_pdl": True} if use_pdl else {}
    parts = torch.empty((tokens, num_splits, part_stride), dtype=torch.float32, device=dev)
    out = torch.empty(lead + (hidden,), dtype=torch.bfloat16, device=dev)
    _hy4_ihc_stage1_stream_split_kernel[(tokens, num_splits)](aux_flat, res_flat, post_prev_flat, fn, parts, tokens,
        C=hidden, N=n, OUT_ROWS=n, BLOCK_D=block_d, STEPS=steps,
        SPLITS_C=splits_c, NUM_SPLITS=num_splits, PART_STRIDE=part_stride,
        OP_MODE=op_mode, USE_GDC=use_pdl, WAIT_GDC=wait_gdc, num_warps=nw1, **pdl_s1_kw,)
    _hy4_ihc_head_epilogue_rmsnorm_kernel[(tokens,)](
        res_flat, parts, scale1, base, gamma, out.view(tokens, hidden), tokens,
        norm_eps, hc_eps, rms_eps, C=hidden, N=n, BLOCK_C=block_c,
        NUM_SPLITS=num_splits, NUM_SPLITS_P2=num_splits_p2, PART_STRIDE=part_stride,
        USE_GDC=use_pdl, num_warps=nw2, **pdl_s2_kw,)
    return out
def ihc_head_rmsnorm(streams: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor,
    gamma: torch.Tensor, *, norm_eps: float, hc_eps: float, rms_eps: float, hc_mult: int = 4,) -> torch.Tensor | None:
    'Fused final ``Hy4HyperHead`` collapse + ``final_ln`` RMSNorm in 2'
    n = hc_mult
    parsed = _validate_hc_streams(streams, n, fn, scale, base, gamma, fn_rows=n)
    if parsed is None:
        return None
    lead, tokens, hidden, _, res_flat = parsed
    return _launch_head_rmsnorm(op_mode=0, aux_flat=res_flat, res_flat=res_flat, post_prev_flat=scale, fn=fn,
        scale1=scale.reshape(1), base=base, gamma=gamma, lead=lead, tokens=tokens, hidden=hidden, n=n,
        norm_eps=norm_eps, hc_eps=hc_eps, rms_eps=rms_eps,)
def ihc_combine_head_rmsnorm(post_prev: torch.Tensor, sublayer_out: torch.Tensor, residual: torch.Tensor,
    fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, gamma: torch.Tensor, *, norm_eps: float, hc_eps: float,
    rms_eps: float, hc_mult: int = 4, post_norm_w: torch.Tensor | None = None, post_norm_eps: float = 0.0,
    ) -> torch.Tensor | None:
    'Fused last-layer [post-norm +] in-place ``combine`` + ``Hy4HyperHead``'
    n = hc_mult
    parsed = _validate_hc_combine_args(post_prev, sublayer_out, residual, fn, scale, base, gamma, n, fn_rows=n,
        post_norm_w=post_norm_w,)
    if parsed is None:
        return None
    lead, tokens, hidden, res_flat, out_flat, post_prev_flat = parsed
    return _launch_head_rmsnorm(op_mode=1, aux_flat=out_flat, res_flat=res_flat, post_prev_flat=post_prev_flat, fn=fn,
        scale1=scale.reshape(1), base=base, gamma=gamma, lead=lead, tokens=tokens, hidden=hidden, n=n,
        norm_eps=norm_eps, hc_eps=hc_eps, rms_eps=rms_eps, post_norm_w=post_norm_w, post_norm_eps=post_norm_eps,)
def ihc_embed_lookup(embed: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor | None:
    """Zero-ATen vocab lookup for CUDA bf16 embeddings (handles int32 & int64)."""
    if (not _HAS_TRITON or not embed.is_cuda or not input_ids.is_cuda or embed.device != input_ids.device
        or torch.version.hip is not None or torch.is_grad_enabled() or embed.dim() != 2
        or embed.dtype != torch.bfloat16 or not embed.is_contiguous()
        or input_ids.dtype not in (torch.int32, torch.int64) or not input_ids.is_contiguous()
        or input_ids.numel() == 0):
        return None
    d = int(embed.shape[1])
    tokens = int(input_ids.numel())
    out = torch.empty(tuple(input_ids.shape) + (d,), dtype=embed.dtype, device=embed.device)
    block_d = 512 if d >= 512 else _next_pow2(max(d, 16))
    use_pdl = _supports_pdl(embed.device)
    _hy4_ihc_embed_lookup_kernel[(tokens, triton.cdiv(d, block_d))](embed, input_ids.view(tokens),
        out.view(tokens, d), tokens, D=d, BLOCK_D=block_d, USE_GDC=use_pdl, num_warps=4,)
    return out
def ihc_tp_gather_transpose(gathered: torch.Tensor, tp_size: int, rows: int, width: int) -> torch.Tensor | None:
    """Zero-ATen ``gathered.reshape(tp, rows, w).transpose(0, 1).reshape(rows, tp*w)``."""
    if (not _HAS_TRITON or tp_size <= 1 or tp_size > 16 or rows <= 0 or width <= 0 or not gathered.is_cuda
        or torch.version.hip is not None or torch.is_grad_enabled() or gathered.dtype != torch.bfloat16
        or not gathered.is_contiguous() or gathered.numel() != tp_size * rows * width):
        return None
    out = torch.empty((rows, tp_size * width), dtype=gathered.dtype, device=gathered.device)
    block_w = 256 if width >= 256 else _next_pow2(max(width, 16))
    _hy4_ihc_tp_gather_transpose_kernel[(rows, triton.cdiv(width, block_w))](gathered.view(tp_size, rows, width),
        out.view(rows, tp_size, width), rows, TP_SIZE=tp_size, WIDTH=width, BLOCK_W=block_w, num_warps=4,)
    return out
