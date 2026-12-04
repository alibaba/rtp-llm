"""Fused MoE router & SM100/SM103 masked DeepGEMM kernels for Hy4-Flash.

Router chain (K1 + K2):
  * K1 logits: BF16 hidden dot FP32 gate rows with exact IEEE FP32 accumulation
    (split-C for T=1..3; uniform BT=16/BE=16/BC=32 IEEE ``tl.dot`` for T>=4 so
    prefix-reused suffixes match full-prompt routing bit-for-bit across all T
    while eliminating redundant gate_w reloads at T=6..96).
  * K2 select: single-pass Triton ``tl.topk`` over order-preserving uint64 keys
    (adapted from Inkling-2 ``_fused_sigmoid_topk_assign_kernel``), unbiased
    sigmoid gather from L1-hot logits, normalize, route-scale multiply, optional
    EP sentinel mapping, and optional ``pad_m`` zero/sentinel padding for
    ``stage_ep`` DP+EP — with PDL chaining between K1 and K2 on SM90+.

Masked SM100/SM103 MoE fast-path kernels (adapted from ERNIE-5.5
``latent_moe_fp8.py`` / ``situ_quant_triton.py``):
  * ``split_quant_silu_mul`` / ``quant_latent_fp8_ue8m0``: fuses latent/shared
    split from ``_routed_down_shared_w13``, 1x128 FP8 UE8M0 quantization
    (with optional 16B-aligned row-major scale padding for pre-AllGather FP8),
    ``pad_m`` zero-padding, and shared-expert SwiGLU into ONE launch.
  * ``decode_layout_and_scatter``: atomic-free deterministic layout + PDL-chained
    token/scale scatter into 3D TMA MN-major masked buffers (ZERO ``zero_()``
    FillFunctors, ZERO ``ep_sentinel_map`` / ``recompute_topk_ids`` / scale unpack).
  * ``silu_mul_clamp_ue8m0_masked``: vectorized ``[4, 128]`` SwiGLU-clamp + bit-op
    UE8M0 FP8 packed quant with dynamic ``expected_m`` CTA scaling.
  * ``ep_gather_weighted`` / ``copy_2d``: streamlined weighted routed combine.
"""

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only pools
    _HAS_TRITON = False


_UE8M0_ONE_PACKED = tl.constexpr(0x7F7F7F7F) if _HAS_TRITON else 0x7F7F7F7F


def _ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def _ceil_align(x: int, y: int) -> int:
    return _ceil_div(x, y) * y


if _HAS_TRITON:

    @triton.jit
    def _ieee_rn_div_f32(a, b):
        """Exact IEEE-754 round-to-nearest-even fp32 division."""
        return tl.inline_asm_elementwise(
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            args=[a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _quant_4x128_ue8m0_block(
        vals_4x128,
        gp,
        num_groups,
        eps,
        OUT_DTYPE: tl.constexpr,
    ):
        """Vectorized [4, 128] FP8 E4M3 quantization + packed int32 UE8M0 scale.

        Uses exact IEEE ``div.rn.f32`` on the 4 block amaxes, integer bit-ops for
        UE8M0 ceiling exponent extraction, and exact power-of-2 inverse multiply
        ``((254 - exp) << 23)`` (zero ``log2``/``exp2``/per-element div).
        """
        amax = tl.max(tl.abs(vals_4x128), axis=1)
        raw_s = _ieee_rn_div_f32(tl.maximum(amax, eps), 448.0)
        s_bits = raw_s.to(tl.int32, bitcast=True)
        ue8m0_exp = ((s_bits >> 23) & 0xFF) + ((s_bits & 0x7FFFFF) != 0).to(tl.int32)
        ue8m0_exp = tl.minimum(tl.maximum(ue8m0_exp, 1), 253)
        inv_s = ((254 - ue8m0_exp) << 23).to(tl.float32, bitcast=True)
        q = tl.clamp(vals_4x128 * inv_s[:, None], -448.0, 448.0).to(OUT_DTYPE)
        g_valid = (gp * 4 + tl.arange(0, 4)) < num_groups
        exp_valid = tl.where(g_valid, ue8m0_exp, 0)
        packed_scale = tl.sum(exp_valid << (tl.arange(0, 4) * 8), axis=0).to(tl.int32)
        return q, packed_scale

    @triton.jit
    def _route_sigmoid_topk_weights(
        row_in,
        bias_ptr,
        offs_e,
        emask,
        ko,
        kmask,
        K_PAD: tl.constexpr,
        SCALE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        acc = tl.load(row_in + offs_e, mask=emask, other=0.0).to(tl.float32)
        acc = tl.where(tl.abs(acc) < float("inf"), acc, 0.0)
        sig = tl.sigmoid(acc)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_e, mask=emask, other=0.0).to(tl.float32)
            bias = tl.where(tl.abs(bias) < float("inf"), bias, 0.0)
            choice = sig + bias
        else:
            choice = sig
        choice = tl.where(emask, choice + 0.0, float("-inf"))

        b_u32 = choice.to(tl.uint32, bitcast=True)
        b_key = tl.where((b_u32 & 0x80000000) == 0, b_u32 | 0x80000000, ~b_u32)
        packed = (b_key.to(tl.uint64) << 32) | (65535 - offs_e.to(tl.uint64))
        top_packed = tl.topk(packed, K_PAD)
        selected_idx = (65535 - (top_packed & 65535)).to(tl.int32)

        if HAS_BIAS:
            idx_safe = tl.where(kmask, selected_idx, 0)
            sel_acc = tl.load(row_in + idx_safe, mask=kmask, other=0.0).to(tl.float32)
            selected_val = tl.where(kmask, tl.sigmoid(sel_acc), 0.0)
        else:
            top_u32 = (top_packed >> 32).to(tl.uint32) & 0x7FFFFFFF
            selected_val = tl.where(kmask, top_u32.to(tl.float32, bitcast=True), 0.0)

        wsum = tl.sum(selected_val, axis=0)
        w = selected_val * ((1.0 / (wsum + 1e-20)) * SCALE)
        return w, selected_idx

    @triton.jit
    def _quant_1x32_mxfp8_block(x):
        x = tl.where(tl.abs(x) < float("inf"), x, 0.0)
        block_absmax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
        scale_raw = block_absmax / 448.0
        s_bits = scale_raw.to(tl.int32, bitcast=True)
        exp = ((s_bits >> 23) & 0xFF) + ((s_bits & 0x7FFFFF) != 0).to(tl.int32)
        exp = tl.minimum(tl.maximum(exp, 1), 254)
        scale = (exp << 23).to(tl.float32, bitcast=True)
        q = tl.clamp(x / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
        return q, exp

    @triton.jit
    def _silu_and_mul_store(
        gate_up_row,
        out_row,
        offs,
        INTER: tl.constexpr,
        MASKED: tl.constexpr,
        mask,
    ):
        if MASKED:
            g = tl.load(gate_up_row + offs, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(gate_up_row + INTER + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            g = tl.load(gate_up_row + offs).to(tl.float32)
            u = tl.load(gate_up_row + INTER + offs).to(tl.float32)
        s = (g * tl.sigmoid(g)).to(out_row.dtype.element_ty).to(tl.float32)
        out = (s * u).to(out_row.dtype.element_ty)
        if MASKED:
            tl.store(out_row + offs, out, mask=mask)
        else:
            tl.store(out_row + offs, out)

    @triton.jit
    def _hy4_router_logits_split_kernel(
        hidden_ptr,  # bf16 [T, C] contiguous
        gate_ptr,  # fp32 [E, C] contiguous
        logits_ptr,  # fp32 out [T, SPLITS, E]
        C,
        E: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SPLIT_SPAN: tl.constexpr,
        SPLITS: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        # grid: (T, cdiv(E, BLOCK_E), SPLITS)
        pid_t = tl.program_id(0).to(tl.int64)
        pid_e = tl.program_id(1)
        pid_s = tl.program_id(2)
        offs_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
        emask = offs_e < E
        c_start = pid_s * SPLIT_SPAN
        c_end = tl.minimum(c_start + SPLIT_SPAN, C)
        acc = tl.zeros((BLOCK_E, BLOCK_C), dtype=tl.float32)
        for c0 in range(c_start, c_end, BLOCK_C):
            offs_c = c0 + tl.arange(0, BLOCK_C)
            cmask = offs_c < c_end
            h = tl.load(hidden_ptr + pid_t * C + offs_c, mask=cmask, other=0.0).to(
                tl.float32
            )
            g = tl.load(
                gate_ptr + offs_e[:, None] * C + offs_c[None, :],
                mask=emask[:, None] & cmask[None, :],
                other=0.0,
            )
            acc += g * h[None, :]
        res = tl.sum(acc, axis=1)
        tl.store(
            logits_ptr + (pid_t * SPLITS + pid_s) * E + offs_e,
            res,
            mask=emask,
        )
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["T"])
    def _hy4_router_logits_bt4_kernel(
        hidden_ptr,  # bf16 [T, C] contiguous
        gate_ptr,  # fp32 [E, C] contiguous
        logits_ptr,  # fp32 out [T, SPLITS, E]
        T,
        C,
        E: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SPLIT_SPAN: tl.constexpr,
        SPLITS: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        # grid: (cdiv(T, 4), cdiv(E, BLOCK_E), SPLITS)
        pid_t = tl.program_id(0).to(tl.int64)
        pid_e = tl.program_id(1)
        pid_s = tl.program_id(2)
        t0 = pid_t * 4
        offs_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
        emask = offs_e < E
        c_start = pid_s * SPLIT_SPAN
        c_end = tl.minimum(c_start + SPLIT_SPAN, C)
        acc0 = tl.zeros((BLOCK_E, BLOCK_C), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_E, BLOCK_C), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_E, BLOCK_C), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_E, BLOCK_C), dtype=tl.float32)
        for c0 in range(c_start, c_end, BLOCK_C):
            offs_c = c0 + tl.arange(0, BLOCK_C)
            cmask = offs_c < c_end
            g = tl.load(
                gate_ptr + offs_e[:, None] * C + offs_c[None, :],
                mask=emask[:, None] & cmask[None, :],
                other=0.0,
            )
            h0 = tl.load(
                hidden_ptr + t0 * C + offs_c, mask=cmask & (t0 < T), other=0.0
            ).to(tl.float32)
            h1 = tl.load(
                hidden_ptr + (t0 + 1) * C + offs_c,
                mask=cmask & (t0 + 1 < T),
                other=0.0,
            ).to(tl.float32)
            h2 = tl.load(
                hidden_ptr + (t0 + 2) * C + offs_c,
                mask=cmask & (t0 + 2 < T),
                other=0.0,
            ).to(tl.float32)
            h3 = tl.load(
                hidden_ptr + (t0 + 3) * C + offs_c,
                mask=cmask & (t0 + 3 < T),
                other=0.0,
            ).to(tl.float32)
            acc0 += g * h0[None, :]
            acc1 += g * h1[None, :]
            acc2 += g * h2[None, :]
            acc3 += g * h3[None, :]
        if t0 < T:
            tl.store(
                logits_ptr + (t0 * SPLITS + pid_s) * E + offs_e,
                tl.sum(acc0, axis=1),
                mask=emask,
            )
        if t0 + 1 < T:
            tl.store(
                logits_ptr + ((t0 + 1) * SPLITS + pid_s) * E + offs_e,
                tl.sum(acc1, axis=1),
                mask=emask,
            )
        if t0 + 2 < T:
            tl.store(
                logits_ptr + ((t0 + 2) * SPLITS + pid_s) * E + offs_e,
                tl.sum(acc2, axis=1),
                mask=emask,
            )
        if t0 + 3 < T:
            tl.store(
                logits_ptr + ((t0 + 3) * SPLITS + pid_s) * E + offs_e,
                tl.sum(acc3, axis=1),
                mask=emask,
            )
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["T"])
    def _hy4_router_logits_dot_kernel(
        hidden_ptr,  # bf16 [T, C] contiguous
        gate_ptr,  # fp32 [E, C] contiguous
        logits_ptr,  # fp32 out [T, SPLITS, E]
        T,
        C,
        E: tl.constexpr,
        BT: tl.constexpr,
        BE: tl.constexpr,
        BC: tl.constexpr,
        SPLIT_SPAN: tl.constexpr,
        SPLITS: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        """Uniform IEEE FP32 ``tl.dot`` split-C router GEMM for all T >= 4.

        Reuses gate_w across BT=16 tokens per CTA (4x fewer gate_w reloads at
        T=6..96 vs BT=4) while preserving bit-identical IEEE FP32 accumulation
        across all T >= 4 (prefix-reuse suffix == full-prompt routing).
        """
        pid_t = tl.program_id(0).to(tl.int64)
        pid_e = tl.program_id(1)
        pid_s = tl.program_id(2)
        offs_t = pid_t * BT + tl.arange(0, BT)
        tmask = offs_t < T
        offs_e = pid_e * BE + tl.arange(0, BE)
        emask = offs_e < E
        c_start = pid_s * SPLIT_SPAN
        c_end = tl.minimum(c_start + SPLIT_SPAN, C)
        acc = tl.zeros((BT, BE), dtype=tl.float32)
        for c0 in range(c_start, c_end, BC):
            offs_c = c0 + tl.arange(0, BC)
            cmask = offs_c < c_end
            h = tl.load(
                hidden_ptr + offs_t[:, None] * C + offs_c[None, :],
                mask=tmask[:, None] & cmask[None, :],
                other=0.0,
            ).to(tl.float32)
            g = tl.load(
                gate_ptr + offs_e[:, None] * C + offs_c[None, :],
                mask=emask[:, None] & cmask[None, :],
                other=0.0,
            )
            acc = tl.dot(h, tl.trans(g), acc, input_precision="ieee")
        tl.store(
            logits_ptr + (offs_t[:, None] * SPLITS + pid_s) * E + offs_e[None, :],
            acc,
            mask=tmask[:, None] & emask[None, :],
        )
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=["T", "ep_start", "ep_window"])
    def _hy4_router_select_kernel(
        logits_ptr,  # fp32 [T, SPLITS, E]
        bias_ptr,  # fp32 [E] or unused (HAS_BIAS)
        weights_ptr,  # fp32 out [pad_m, K]
        ids_ptr,  # int32 out [pad_m, K]
        T,
        ep_start,
        ep_window,
        E: tl.constexpr,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        SCALE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        MAP_EP: tl.constexpr,
        SPLITS: tl.constexpr,
        BLOCK_E: tl.constexpr,
        WAIT_PDL: tl.constexpr = False,
    ):
        # grid: (pad_m,)
        # Fuses split-C combine + sigmoid + bias + single-pass tl.topk +
        # unbiased sigmoid gather + norm*scale + optional EP sentinel + pad_m fill.
        pid = tl.program_id(0).to(tl.int64)
        ko = tl.arange(0, K_PAD)
        kmask = ko < K
        if pid >= T:
            tl.store(
                weights_ptr + pid * K + ko,
                tl.zeros((K_PAD,), dtype=tl.float32),
                mask=kmask,
            )
            tl.store(
                ids_ptr + pid * K + ko,
                tl.full((K_PAD,), -1, dtype=tl.int32),
                mask=kmask,
            )
            return

        offs_e = tl.arange(0, BLOCK_E)
        emask = offs_e < E
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_e, mask=emask, other=0.0)
        if WAIT_PDL:
            tl.extra.cuda.gdc_wait()

        acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
        for s in tl.static_range(SPLITS):
            acc += tl.load(
                logits_ptr + (pid * SPLITS + s) * E + offs_e,
                mask=emask,
                other=0.0,
            )
        sig = tl.sigmoid(acc)
        choice = sig + bias if HAS_BIAS else sig
        choice = tl.where(emask, choice + 0.0, float("-inf"))

        # Order-preserving IEEE-754 float32 -> uint32 key (smaller index wins ties).
        b_u32 = choice.to(tl.uint32, bitcast=True)
        b_key = tl.where((b_u32 & 0x80000000) == 0, b_u32 | 0x80000000, ~b_u32)
        packed = (b_key.to(tl.uint64) << 32) | (65535 - offs_e.to(tl.uint64))
        top_packed = tl.topk(packed, K_PAD)
        selected_idx = (65535 - (top_packed & 65535)).to(tl.int32)

        if HAS_BIAS:
            # Re-gather only the K selected slots from L1/L2-hot split logits.
            idx_safe = tl.where(kmask, selected_idx, 0)
            sel_acc = tl.zeros((K_PAD,), dtype=tl.float32)
            for s in tl.static_range(SPLITS):
                sel_acc += tl.load(
                    logits_ptr + (pid * SPLITS + s) * E + idx_safe,
                    mask=kmask,
                    other=0.0,
                )
            selected_val = tl.where(kmask, tl.sigmoid(sel_acc), 0.0)
        else:
            # Sigmoid is strictly in [0, 1], so sign bit is 0 -> direct decode.
            top_u32 = (top_packed >> 32).to(tl.uint32) & 0x7FFFFFFF
            selected_val = tl.where(kmask, top_u32.to(tl.float32, bitcast=True), 0.0)

        wsum = tl.sum(selected_val, axis=0)
        inv = (1.0 / (wsum + 1e-20)) * SCALE
        w = selected_val * inv
        if MAP_EP:
            local = selected_idx - ep_start
            selected_idx = tl.where((local >= 0) & (local < ep_window), local, -1)
        tl.store(weights_ptr + pid * K + ko, w, mask=kmask)
        tl.store(ids_ptr + pid * K + ko, selected_idx, mask=kmask)

    @triton.jit
    def _hy4_silu_and_mul_kernel(
        gate_up_ptr,  # *bf16/fp16 [T, ROW_STRIDE] (stride(-1)==1)
        out_ptr,  # *bf16/fp16 [T, INTER] contiguous
        INTER,
        ROW_STRIDE,
        BLOCK_D: tl.constexpr,
    ):
        # grid: (T, cdiv(INTER, BLOCK_D))
        pid_t = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < INTER
        row = gate_up_ptr + pid_t * ROW_STRIDE
        g = tl.load(row + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(row + INTER + offs, mask=mask, other=0.0).to(tl.float32)
        s = (g * tl.sigmoid(g)).to(out_ptr.dtype.element_ty).to(tl.float32)
        out = (s * u).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + pid_t * INTER + offs, out, mask=mask)

    @triton.jit(
        do_not_specialize=[
            "local_T",
            "stride_in_m",
            "stride_fp8_m",
            "stride_s_m",
            "stride_s_k",
            "stride_sh_m",
        ]
    )
    def _hy4_split_quant_silu_mul_kernel(
        rd_sw13_ptr,  # bf16 [local_T, latent + 2*inter]
        out_fp8_ptr,  # fp8 [pad_m, latent]
        out_scale_ptr,  # int32 [pad_m, scale_cols] (row-major or MN-major)
        shared_act_ptr,  # bf16 [local_T, inter] (arbitrary row stride) or dummy
        local_T,
        stride_in_m,
        stride_fp8_m,
        stride_s_m,
        stride_s_k,
        stride_sh_m,
        LATENT: tl.constexpr,
        INTER: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        NUM_PACKED: tl.constexpr,
        SCALE_COLS: tl.constexpr,
        BLOCK_SH: tl.constexpr,
        HAS_SHARED: tl.constexpr,
    ):
        """Fuses split(rd_sw13) + latent FP8 UE8M0 quant + pad_m zero-fill + shared SwiGLU."""
        m = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1)

        if pid_b < NUM_PACKED:
            gp = pid_b
            offs_4 = tl.arange(0, 4)[:, None]
            offs_128 = tl.arange(0, 128)[None, :]
            col_offs = gp * 512 + offs_4 * 128 + offs_128
            col_mask = col_offs < LATENT
            stride_fp8_i64 = tl.cast(stride_fp8_m, tl.int64)
            stride_sm_i64 = tl.cast(stride_s_m, tl.int64)
            stride_sk_i64 = tl.cast(stride_s_k, tl.int64)
            if m < local_T:
                vals = tl.load(
                    rd_sw13_ptr + m * tl.cast(stride_in_m, tl.int64) + col_offs,
                    mask=col_mask,
                    other=0.0,
                ).to(tl.float32)
                q, packed_s = _quant_4x128_ue8m0_block(
                    vals,
                    gp,
                    NUM_GROUPS,
                    1e-10,
                    OUT_DTYPE=out_fp8_ptr.dtype.element_ty,
                )
                tl.store(out_fp8_ptr + m * stride_fp8_i64 + col_offs, q, mask=col_mask)
                tl.store(
                    out_scale_ptr + m * stride_sm_i64 + gp * stride_sk_i64,
                    packed_s,
                )
            else:
                zero_q = tl.zeros([4, 128], dtype=out_fp8_ptr.dtype.element_ty)
                tl.store(
                    out_fp8_ptr + m * stride_fp8_i64 + col_offs, zero_q, mask=col_mask
                )
                tl.store(
                    out_scale_ptr + m * stride_sm_i64 + gp * stride_sk_i64,
                    _UE8M0_ONE_PACKED,
                )
            if SCALE_COLS > NUM_PACKED:
                if gp == 0:
                    for pad_c in tl.static_range(NUM_PACKED, SCALE_COLS):
                        tl.store(
                            out_scale_ptr + m * stride_sm_i64 + pad_c * stride_sk_i64,
                            _UE8M0_ONE_PACKED,
                        )
        elif HAS_SHARED:
            if m >= local_T:
                return
            sb = pid_b - NUM_PACKED
            offs = sb * BLOCK_SH + tl.arange(0, BLOCK_SH)
            smask = offs < INTER
            _silu_and_mul_store(
                rd_sw13_ptr + m * tl.cast(stride_in_m, tl.int64) + LATENT,
                shared_act_ptr + m * tl.cast(stride_sh_m, tl.int64),
                offs,
                INTER=INTER,
                MASKED=True,
                mask=smask,
            )

    @triton.jit(do_not_specialize=["pad_m"])
    def _hy4_init_empty_stage_ep_send_kernel(
        fp8_ptr,
        scale_ptr,
        weights_ptr,
        ids_ptr,
        pad_m,
        LATENT: tl.constexpr,
        SCALE_COLS: tl.constexpr,
        TOPK: tl.constexpr,
        TOPK_PAD: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Initialize all 4 stage_ep send buffers for an idle rank (local_T == 0) in 1 launch."""
        m = tl.program_id(0).to(tl.int64)
        if m >= pad_m:
            return
        zero_fp8 = tl.zeros([BLOCK_K], dtype=fp8_ptr.dtype.element_ty)
        for k0 in tl.static_range(0, LATENT, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            tl.store(fp8_ptr + m * LATENT + offs_k, zero_fp8, mask=offs_k < LATENT)
        for c in tl.static_range(SCALE_COLS):
            tl.store(scale_ptr + m * SCALE_COLS + c, _UE8M0_ONE_PACKED)
        ko = tl.arange(0, TOPK_PAD)
        kmask = ko < TOPK
        tl.store(weights_ptr + m * TOPK + ko, 0.0, mask=kmask)
        tl.store(ids_ptr + m * TOPK + ko, -1, mask=kmask)

    @triton.jit(
        do_not_specialize=[
            "ep_start",
            "num_local_experts",
            "max_m",
            "total_entries",
        ]
    )
    def _hy4_decode_layout_kernel(
        topk_ids_ptr,
        masked_m_ptr,
        slot_row_idx_ptr,
        ep_start,
        num_local_experts,
        max_m,
        total_entries,
        CHUNK_TK: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        """Atomic-free deterministic slot assignment + masked_m count (zero zero_())."""
        e = tl.program_id(0).to(tl.int32)
        running_count: tl.int32 = 0
        for base in range(0, total_entries, CHUNK_TK):
            offs = base + tl.arange(0, CHUNK_TK)
            in_bounds = offs < total_entries
            gid = tl.load(topk_ids_ptr + offs, mask=in_bounds, other=-1).to(tl.int32)
            lid = gid - ep_start
            if e == 0:
                non_local = in_bounds & (
                    (gid < 0) | (lid < 0) | (lid >= num_local_experts)
                )
                tl.store(slot_row_idx_ptr + offs, -1, mask=non_local)
            is_match = in_bounds & (gid >= 0) & (lid == e)
            match_i32 = is_match.to(tl.int32)
            prefix = running_count + tl.cumsum(match_i32, axis=0) - match_i32
            running_count = running_count + tl.sum(match_i32, axis=0)
            dst = tl.where(prefix < max_m, e * max_m + prefix, -1)
            tl.store(slot_row_idx_ptr + offs, dst, mask=is_match)
        tl.store(masked_m_ptr + e, tl.minimum(running_count, max_m))
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(
        do_not_specialize=[
            "num_tokens",
            "max_m",
            "stride_zi_m",
            "stride_si_m",
            "stride_si_k",
            "stride_idx_t",
            "stride_zo_e",
            "stride_zo_m",
            "stride_so_e",
            "stride_so_m",
            "stride_so_k",
        ]
    )
    def _hy4_decode_scatter_kernel(
        z_fp8_ptr,
        z_scale_ptr,
        slot_row_idx_ptr,
        masked_z_fp8_ptr,
        masked_z_scale_ptr,
        num_tokens,
        max_m,
        stride_zi_m,
        stride_si_m,
        stride_si_k,
        stride_idx_t,
        stride_zo_e,
        stride_zo_m,
        stride_so_e,
        stride_so_m,
        stride_so_k,
        TOPK: tl.constexpr,
        HIDDEN_K: tl.constexpr,
        HIDDEN_K_PAD: tl.constexpr,
        SCALE_K: tl.constexpr,
        SCALE_K_PAD: tl.constexpr,
        WAIT_PDL: tl.constexpr = False,
    ):
        """Scatter pre-quantized FP8 tokens + packed UE8M0 scales directly to 3D TMA layout."""
        pid_t = tl.program_id(0)
        step_t = tl.num_programs(0)

        offs_k = tl.arange(0, HIDDEN_K_PAD)
        mask_k = offs_k < HIDDEN_K
        offs_sk = tl.arange(0, SCALE_K_PAD)
        mask_sk = offs_sk < SCALE_K

        stride_zi_i64 = tl.cast(stride_zi_m, tl.int64)
        stride_sim_i64 = tl.cast(stride_si_m, tl.int64)
        stride_sik_i64 = tl.cast(stride_si_k, tl.int64)
        stride_idx_i64 = tl.cast(stride_idx_t, tl.int64)
        stride_zoe_i64 = tl.cast(stride_zo_e, tl.int64)
        stride_zom_i64 = tl.cast(stride_zo_m, tl.int64)
        stride_soe_i64 = tl.cast(stride_so_e, tl.int64)
        stride_som_i64 = tl.cast(stride_so_m, tl.int64)
        stride_sok_i64 = tl.cast(stride_so_k, tl.int64)

        for t_i32 in range(pid_t, num_tokens, step_t):
            t = tl.cast(t_i32, tl.int64)
            z_val = tl.load(z_fp8_ptr + t * stride_zi_i64 + offs_k, mask=mask_k)
            s_val = tl.load(
                z_scale_ptr + t * stride_sim_i64 + offs_sk * stride_sik_i64,
                mask=mask_sk,
            )
            if WAIT_PDL:
                if t_i32 == pid_t:
                    tl.extra.cuda.gdc_wait()
            for j in tl.static_range(TOPK):
                flat_dst = tl.load(slot_row_idx_ptr + t * stride_idx_i64 + j).to(
                    tl.int32
                )
                if flat_dst >= 0:
                    e = tl.cast(flat_dst // max_m, tl.int64)
                    m = tl.cast(flat_dst % max_m, tl.int64)
                    tl.store(
                        masked_z_fp8_ptr
                        + e * stride_zoe_i64
                        + m * stride_zom_i64
                        + offs_k,
                        z_val,
                        mask=mask_k,
                    )
                    tl.store(
                        masked_z_scale_ptr
                        + e * stride_soe_i64
                        + m * stride_som_i64
                        + offs_sk * stride_sok_i64,
                        s_val,
                        mask=mask_sk,
                    )

    @triton.jit(
        do_not_specialize=[
            "stride_in_e",
            "stride_in_m",
            "stride_out_e",
            "stride_out_m",
            "stride_s_e",
            "stride_s_m",
            "stride_s_k",
        ]
    )
    def _hy4_silu_mul_clamp_ue8m0_masked_kernel(
        upgate_ptr,  # bf16 [E, max_m, 2*inter] layout: [up | gate]
        masked_m_ptr,  # int32 [E]
        out_fp8_ptr,  # fp8 [E, max_m, inter]
        out_scale_ptr,  # int32 [E, max_m, num_packed] (TMA MN-major)
        stride_in_e,
        stride_in_m,
        stride_out_e,
        stride_out_m,
        stride_s_e,
        stride_s_m,
        stride_s_k,
        clamp_limit,
        SIZE_N: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        HAS_CLAMP: tl.constexpr,
    ):
        """Vectorized [4, 128] masked SwiGLU-clamp + bit-op UE8M0 FP8 packed quant.

        Matches ``activation.py:_silu_and_mul_post_quant_packed_kernel`` bit-for-bit
        ([up | gate] half order, gate <= limit, |up| <= limit, bf16 round before
        1x128 UE8M0 quant with 1e-4 floor) while cutting CTA grid 4-16x and
        replacing serial log2/exp2/div loops with vectorized [4, 128] bit-ops.
        """
        e = tl.program_id(0).to(tl.int64)
        worker_m = tl.program_id(1)
        gp = tl.program_id(2)
        num_workers_m = tl.num_programs(1)

        valid_m = tl.load(masked_m_ptr + e)
        if worker_m >= valid_m:
            return

        offs_4 = tl.arange(0, 4)[:, None]
        offs_128 = tl.arange(0, 128)[None, :]
        col_offs = gp * 512 + offs_4 * 128 + offs_128
        col_mask = col_offs < SIZE_N

        in_e_ptr = upgate_ptr + e * tl.cast(stride_in_e, tl.int64)
        out_e_ptr = out_fp8_ptr + e * tl.cast(stride_out_e, tl.int64)
        scale_e_ptr = out_scale_ptr + e * tl.cast(stride_s_e, tl.int64)

        stride_im_i64 = tl.cast(stride_in_m, tl.int64)
        stride_om_i64 = tl.cast(stride_out_m, tl.int64)
        stride_sm_i64 = tl.cast(stride_s_m, tl.int64)
        stride_sk_i64 = tl.cast(stride_s_k, tl.int64)

        for m_idx in range(worker_m, valid_m, num_workers_m):
            m = tl.cast(m_idx, tl.int64)
            row_ptr = in_e_ptr + m * stride_im_i64
            up = tl.load(row_ptr + col_offs, mask=col_mask, other=0.0).to(tl.float32)
            gate = tl.load(row_ptr + SIZE_N + col_offs, mask=col_mask, other=0.0).to(
                tl.float32
            )
            if HAS_CLAMP:
                gate = tl.minimum(gate, clamp_limit)
                up = tl.clamp(up, -clamp_limit, clamp_limit)
            silu_gate = gate * tl.sigmoid(gate)
            act = (silu_gate * up).to(upgate_ptr.dtype.element_ty).to(tl.float32)
            act = tl.where(col_mask, act, 0.0)
            q, packed_s = _quant_4x128_ue8m0_block(
                act,
                gp,
                NUM_GROUPS,
                1e-4,
                OUT_DTYPE=out_fp8_ptr.dtype.element_ty,
            )
            tl.store(out_e_ptr + m * stride_om_i64 + col_offs, q, mask=col_mask)
            tl.store(scale_e_ptr + m * stride_sm_i64 + gp * stride_sk_i64, packed_s)

    @triton.jit(
        do_not_specialize=[
            "num_tokens",
            "total_down_rows",
            "stride_d_m",
            "stride_idx_t",
            "stride_w_t",
            "stride_o_t",
        ]
    )
    def _hy4_ep_gather_kernel(
        down_out_ptr,  # bf16 [E_local * max_m, latent]
        slot_row_idx_ptr,  # int32 [T, K]
        topk_weights_ptr,  # fp32 [T, K]
        routed_out_ptr,  # bf16 [T, latent] (arbitrary row stride)
        num_tokens,
        total_down_rows,
        stride_d_m,
        stride_idx_t,
        stride_w_t,
        stride_o_t,
        LATENT: tl.constexpr,
        TOPK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Streamlined FP32 weighted routed gather (no topk_ids load; strided out)."""
        pid_t = tl.program_id(0)
        pid_d = tl.program_id(1)
        step_t = tl.num_programs(0)

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < LATENT

        stride_dm_i64 = tl.cast(stride_d_m, tl.int64)
        stride_idx_i64 = tl.cast(stride_idx_t, tl.int64)
        stride_wt_i64 = tl.cast(stride_w_t, tl.int64)
        stride_ot_i64 = tl.cast(stride_o_t, tl.int64)

        for t_i32 in range(pid_t, num_tokens, step_t):
            t = tl.cast(t_i32, tl.int64)
            acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            for j in tl.static_range(TOPK):
                src_row = tl.load(slot_row_idx_ptr + t * stride_idx_i64 + j).to(
                    tl.int32
                )
                valid = (src_row >= 0) & (src_row < total_down_rows)
                safe_row = tl.where(valid, tl.cast(src_row, tl.int64), 0)
                w = tl.load(
                    topk_weights_ptr + t * stride_wt_i64 + j,
                    mask=valid,
                    other=0.0,
                ).to(tl.float32)
                val = tl.load(
                    down_out_ptr + safe_row * stride_dm_i64 + offs_d,
                    mask=valid & mask_d,
                    other=0.0,
                ).to(tl.float32)
                acc = acc + val * w
            tl.store(
                routed_out_ptr + t * stride_ot_i64 + offs_d,
                acc.to(routed_out_ptr.dtype.element_ty),
                mask=mask_d,
            )

    @triton.jit(do_not_specialize=["stride_src_m", "stride_dst_m"])
    def _hy4_copy_2d_kernel(
        src_ptr,
        dst_ptr,
        stride_src_m,
        stride_dst_m,
        WIDTH: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < WIDTH
        vals = tl.load(src_ptr + m * tl.cast(stride_src_m, tl.int64) + offs, mask=mask)
        tl.store(dst_ptr + m * tl.cast(stride_dst_m, tl.int64) + offs, vals, mask=mask)

    @triton.jit(do_not_specialize=["num_rows", "stride_src_m", "stride_dst_m"])
    def _hy4_copy_2d_vec_kernel(
        src_ptr,
        dst_ptr,
        num_rows,
        stride_src_m,
        stride_dst_m,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Unmasked multi-row vectorized 2D copy for large prefill (WIDTH % BLOCK_D == 0)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rmask = rows < num_rows
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        s_off = rows[:, None] * tl.cast(stride_src_m, tl.int64) + cols[None, :]
        d_off = rows[:, None] * tl.cast(stride_dst_m, tl.int64) + cols[None, :]
        vals = tl.load(src_ptr + s_off, mask=rmask[:, None])
        tl.store(dst_ptr + d_off, vals, mask=rmask[:, None])

    @triton.jit(
        do_not_specialize=[
            "T",
            "stride_in_m",
            "stride_w_m",
            "stride_i_m",
            "ep_start",
            "ep_window",
        ]
    )
    def _hy4_router_select_from_logits_kernel(
        logits_ptr,  # bf16 or fp32 [T, E] (arbitrary row stride)
        bias_ptr,  # fp32 [E] or unused (HAS_BIAS)
        weights_ptr,  # fp32 out [pad_m, K]
        ids_ptr,  # int32 or int64 out [pad_m, K]
        T,
        stride_in_m,
        stride_w_m,
        stride_i_m,
        ep_start,
        ep_window,
        E: tl.constexpr,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        SCALE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        MAP_EP: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Single-pass tl.topk over BF16/FP32 logits + unbiased sigmoid gather + norm*scale."""
        pid = tl.program_id(0).to(tl.int64)
        ko = tl.arange(0, K_PAD)
        kmask = ko < K
        sw = tl.cast(stride_w_m, tl.int64)
        si = tl.cast(stride_i_m, tl.int64)
        if pid >= T:
            tl.store(
                weights_ptr + pid * sw + ko,
                tl.zeros((K_PAD,), dtype=tl.float32),
                mask=kmask,
            )
            tl.store(
                ids_ptr + pid * si + ko,
                tl.full((K_PAD,), -1, dtype=ids_ptr.dtype.element_ty),
                mask=kmask,
            )
            return

        offs_e = tl.arange(0, BLOCK_E)
        emask = offs_e < E
        row_logits = logits_ptr + pid * tl.cast(stride_in_m, tl.int64)
        acc = tl.load(row_logits + offs_e, mask=emask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(acc)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_e, mask=emask, other=0.0).to(tl.float32)
            choice = sig + bias
        else:
            choice = sig
        choice = tl.where(emask, choice + 0.0, float("-inf"))

        b_u32 = choice.to(tl.uint32, bitcast=True)
        b_key = tl.where((b_u32 & 0x80000000) == 0, b_u32 | 0x80000000, ~b_u32)
        packed = (b_key.to(tl.uint64) << 32) | (65535 - offs_e.to(tl.uint64))
        top_packed = tl.topk(packed, K_PAD)
        selected_idx = (65535 - (top_packed & 65535)).to(tl.int32)

        if HAS_BIAS:
            idx_safe = tl.where(kmask, selected_idx, 0)
            sel_acc = tl.load(row_logits + idx_safe, mask=kmask, other=0.0).to(
                tl.float32
            )
            selected_val = tl.where(kmask, tl.sigmoid(sel_acc), 0.0)
        else:
            top_u32 = (top_packed >> 32).to(tl.uint32) & 0x7FFFFFFF
            selected_val = tl.where(kmask, top_u32.to(tl.float32, bitcast=True), 0.0)

        wsum = tl.sum(selected_val, axis=0)
        inv = (1.0 / (wsum + 1e-20)) * SCALE
        w = selected_val * inv
        if MAP_EP:
            local = selected_idx - ep_start
            selected_idx = tl.where((local >= 0) & (local < ep_window), local, -1)
        tl.store(weights_ptr + pid * sw + ko, w, mask=kmask)
        tl.store(
            ids_ptr + pid * si + ko,
            selected_idx.to(ids_ptr.dtype.element_ty),
            mask=kmask,
        )

    @triton.jit(
        do_not_specialize=[
            "T",
            "stride_in_m",
            "stride_fp8_m",
            "stride_sf_m",
            "stride_idx_m",
            "stride_w_m",
            "stride_sh_m",
        ]
    )
    def _hy4_route_pack_mega_moe_fp8_kernel(
        fused_in_ptr,  # bf16 [T, E + LATENT + 2*INTER]
        bias_ptr,  # fp32 [E] or dummy
        out_fp8_ptr,  # fp8 [T, LATENT] (MegaMoE buf.x)
        out_sf_ptr,  # int32 [T, LATENT // 128] (MegaMoE buf.x_sf, 1x32 packed UE8M0)
        out_idx_ptr,  # int64 [T, K] (MegaMoE buf.topk_idx)
        out_w_ptr,  # fp32 [T, K] (MegaMoE buf.topk_weights)
        shared_act_ptr,  # bf16 [T, INTER] (combine_buf[:, LATENT:]) or dummy
        T,
        stride_in_m,
        stride_fp8_m,
        stride_sf_m,
        stride_idx_m,
        stride_w_m,
        stride_sh_m,
        E: tl.constexpr,
        LATENT: tl.constexpr,
        INTER: tl.constexpr,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        SCALE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        DO_ROUTE: tl.constexpr,
        BLOCK_E: tl.constexpr,
        NUM_X_BLKS: tl.constexpr,
        X_SUBS: tl.constexpr,
        BLOCK_SH: tl.constexpr,
        FUSE_SHARED_IN_X: tl.constexpr,
    ):
        """ONE-launch fused (optional router) + 1x32 MXFP8 MegaMoE symm-buffer pack + shared SwiGLU."""
        m = tl.program_id(0).to(tl.int64)
        if m >= T:
            return
        pid_b = tl.program_id(1)
        row_in = fused_in_ptr + m * tl.cast(stride_in_m, tl.int64)
        route_off: tl.constexpr = 1 if DO_ROUTE else 0
        e_col_off: tl.constexpr = E if DO_ROUTE else 0

        if DO_ROUTE and pid_b == 0:
            offs_e = tl.arange(0, BLOCK_E)
            emask = offs_e < E
            ko = tl.arange(0, K_PAD)
            kmask = ko < K
            w, selected_idx = _route_sigmoid_topk_weights(
                row_in,
                bias_ptr,
                offs_e,
                emask,
                ko,
                kmask,
                K_PAD=K_PAD,
                SCALE=SCALE,
                HAS_BIAS=HAS_BIAS,
            )
            tl.store(out_w_ptr + m * tl.cast(stride_w_m, tl.int64) + ko, w, mask=kmask)
            tl.store(
                out_idx_ptr + m * tl.cast(stride_idx_m, tl.int64) + ko,
                selected_idx.to(out_idx_ptr.dtype.element_ty),
                mask=kmask,
            )
        elif pid_b < route_off + NUM_X_BLKS:
            blk = pid_b - route_off
            offs_4 = tl.arange(0, 4)[:, None]
            offs_32 = tl.arange(0, 32)[None, :]
            sf_shift = tl.arange(0, 4) * 8
            fp8_row = out_fp8_ptr + m * tl.cast(stride_fp8_m, tl.int64)
            sf_row = out_sf_ptr + m * tl.cast(stride_sf_m, tl.int64)
            for sub in tl.static_range(X_SUBS):
                gblk = blk * X_SUBS + sub
                cols = gblk * 128 + offs_4 * 32 + offs_32
                cmask = cols < LATENT
                x = tl.load(row_in + e_col_off + cols, mask=cmask, other=0.0).to(
                    tl.float32
                )
                q, exp = _quant_1x32_mxfp8_block(x)
                tl.store(fp8_row + cols, q, mask=cmask)
                packed_sf = tl.sum(exp << sf_shift, axis=0).to(tl.int32)
                tl.store(sf_row + gblk, packed_sf)
            if FUSE_SHARED_IN_X:
                offs = blk * BLOCK_SH + tl.arange(0, BLOCK_SH)
                smask = offs < INTER
                _silu_and_mul_store(
                    row_in + e_col_off + LATENT,
                    shared_act_ptr + m * tl.cast(stride_sh_m, tl.int64),
                    offs,
                    INTER=INTER,
                    MASKED=True,
                    mask=smask,
                )
        elif HAS_SHARED and not FUSE_SHARED_IN_X:
            sb = pid_b - route_off - NUM_X_BLKS
            offs = sb * BLOCK_SH + tl.arange(0, BLOCK_SH)
            smask = offs < INTER
            _silu_and_mul_store(
                row_in + e_col_off + LATENT,
                shared_act_ptr + m * tl.cast(stride_sh_m, tl.int64),
                offs,
                INTER=INTER,
                MASKED=True,
                mask=smask,
            )

    @triton.jit(
        do_not_specialize=[
            "T",
            "stride_in_m",
            "stride_fp8_m",
            "stride_sf_m",
            "stride_sh_m",
        ]
    )
    def _hy4_pack_mega_moe_fp8_prefill_kernel(
        rd_sw13_ptr,  # bf16 [T, LATENT + 2*INTER]
        out_fp8_ptr,  # fp8 [T, LATENT]
        out_sf_ptr,  # int32 [T, LATENT // 128]
        shared_act_ptr,  # bf16 [T, INTER] (or dummy if not HAS_SHARED)
        T,
        stride_in_m,
        stride_fp8_m,
        stride_sf_m,
        stride_sh_m,
        LATENT: tl.constexpr,
        INTER: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        FUSE_SHARED_IN_X: tl.constexpr,
        NUM_X_BLKS: tl.constexpr,
        BLOCK_SH: tl.constexpr,
    ):
        """HBM-roofline vectorized 1x32 MXFP8 pack + shared SwiGLU for prefill (LATENT % 512 == 0).

        Loads a full [16, 32] = 512-element tile in ONE 2D coalesced load and
        writes all 4 packed int32 UE8M0 scale words in ONE 16-byte store.
        """
        m = tl.program_id(0).to(tl.int64)
        if m >= T:
            return
        pid_b = tl.program_id(1)
        row_in = rd_sw13_ptr + m * tl.cast(stride_in_m, tl.int64)

        if pid_b < NUM_X_BLKS:
            blk = pid_b
            offs_16 = tl.arange(0, 16)[:, None]
            offs_32 = tl.arange(0, 32)[None, :]
            cols = blk * 512 + offs_16 * 32 + offs_32
            x = tl.load(row_in + cols).to(tl.float32)
            q, exp = _quant_1x32_mxfp8_block(x)
            tl.store(out_fp8_ptr + m * tl.cast(stride_fp8_m, tl.int64) + cols, q)
            exp_4x4 = tl.reshape(exp, (4, 4))
            packed_sf4 = tl.sum(exp_4x4 << (tl.arange(0, 4)[None, :] * 8), axis=1).to(
                tl.int32
            )
            tl.store(
                out_sf_ptr
                + m * tl.cast(stride_sf_m, tl.int64)
                + blk * 4
                + tl.arange(0, 4),
                packed_sf4,
            )
            if FUSE_SHARED_IN_X:
                offs = blk * BLOCK_SH + tl.arange(0, BLOCK_SH)
                _silu_and_mul_store(
                    row_in + LATENT,
                    shared_act_ptr + m * tl.cast(stride_sh_m, tl.int64),
                    offs,
                    INTER=INTER,
                    MASKED=False,
                    mask=offs,
                )
        elif HAS_SHARED and not FUSE_SHARED_IN_X:
            sb = pid_b - NUM_X_BLKS
            offs = sb * BLOCK_SH + tl.arange(0, BLOCK_SH)
            smask = offs < INTER
            _silu_and_mul_store(
                row_in + LATENT,
                shared_act_ptr + m * tl.cast(stride_sh_m, tl.int64),
                offs,
                INTER=INTER,
                MASKED=True,
                mask=smask,
            )

    @triton.jit(
        do_not_specialize=[
            "local_T",
            "stride_in_m",
            "stride_fp8_m",
            "stride_s_m",
            "stride_s_k",
            "stride_sh_m",
        ]
    )
    def _hy4_route_split_quant_silu_kernel(
        fused_in_ptr,  # bf16 [local_T, E + LATENT + 2*INTER]
        bias_ptr,  # fp32 [E] or dummy
        out_w_ptr,  # fp32 [eff_m, K]
        out_idx_ptr,  # int32 [eff_m, K]
        out_fp8_ptr,  # fp8 [eff_m, LATENT]
        out_scale_ptr,  # int32 [eff_m, scale_cols]
        shared_act_ptr,  # bf16 [local_T, INTER] or dummy
        local_T,
        stride_in_m,
        stride_fp8_m,
        stride_s_m,
        stride_s_k,
        stride_sh_m,
        E: tl.constexpr,
        LATENT: tl.constexpr,
        INTER: tl.constexpr,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        SCALE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        BLOCK_E: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        NUM_PACKED: tl.constexpr,
        SCALE_COLS: tl.constexpr,
        BLOCK_SH: tl.constexpr,
    ):
        """ONE-launch fused router + 1x128 UE8M0 latent quant + pad_m fill + shared SwiGLU."""
        m = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1)

        if pid_b == 0:
            ko = tl.arange(0, K_PAD)
            kmask = ko < K
            if m >= local_T:
                tl.store(
                    out_w_ptr + m * K + ko,
                    tl.zeros((K_PAD,), dtype=tl.float32),
                    mask=kmask,
                )
                tl.store(
                    out_idx_ptr + m * K + ko,
                    tl.full((K_PAD,), -1, dtype=tl.int32),
                    mask=kmask,
                )
                return
            offs_e = tl.arange(0, BLOCK_E)
            emask = offs_e < E
            row_in = fused_in_ptr + m * tl.cast(stride_in_m, tl.int64)
            w, selected_idx = _route_sigmoid_topk_weights(
                row_in,
                bias_ptr,
                offs_e,
                emask,
                ko,
                kmask,
                K_PAD=K_PAD,
                SCALE=SCALE,
                HAS_BIAS=HAS_BIAS,
            )
            tl.store(out_w_ptr + m * K + ko, w, mask=kmask)
            tl.store(out_idx_ptr + m * K + ko, selected_idx, mask=kmask)
        elif pid_b <= NUM_PACKED:
            gp = pid_b - 1
            offs_4 = tl.arange(0, 4)[:, None]
            offs_128 = tl.arange(0, 128)[None, :]
            col_offs = gp * 512 + offs_4 * 128 + offs_128
            col_mask = col_offs < LATENT
            stride_fp8_i64 = tl.cast(stride_fp8_m, tl.int64)
            stride_sm_i64 = tl.cast(stride_s_m, tl.int64)
            stride_sk_i64 = tl.cast(stride_s_k, tl.int64)
            if m < local_T:
                vals = tl.load(
                    fused_in_ptr + m * tl.cast(stride_in_m, tl.int64) + E + col_offs,
                    mask=col_mask,
                    other=0.0,
                ).to(tl.float32)
                q, packed_s = _quant_4x128_ue8m0_block(
                    vals,
                    gp,
                    NUM_GROUPS,
                    1e-10,
                    OUT_DTYPE=out_fp8_ptr.dtype.element_ty,
                )
                tl.store(out_fp8_ptr + m * stride_fp8_i64 + col_offs, q, mask=col_mask)
                tl.store(
                    out_scale_ptr + m * stride_sm_i64 + gp * stride_sk_i64,
                    packed_s,
                )
            else:
                zero_q = tl.zeros([4, 128], dtype=out_fp8_ptr.dtype.element_ty)
                tl.store(
                    out_fp8_ptr + m * stride_fp8_i64 + col_offs, zero_q, mask=col_mask
                )
                tl.store(
                    out_scale_ptr + m * stride_sm_i64 + gp * stride_sk_i64,
                    _UE8M0_ONE_PACKED,
                )
            if SCALE_COLS > NUM_PACKED:
                if gp == 0:
                    for pad_c in tl.static_range(NUM_PACKED, SCALE_COLS):
                        tl.store(
                            out_scale_ptr + m * stride_sm_i64 + pad_c * stride_sk_i64,
                            _UE8M0_ONE_PACKED,
                        )
        elif HAS_SHARED:
            if m >= local_T:
                return
            sb = pid_b - 1 - NUM_PACKED
            offs = sb * BLOCK_SH + tl.arange(0, BLOCK_SH)
            smask = offs < INTER
            _silu_and_mul_store(
                fused_in_ptr + m * tl.cast(stride_in_m, tl.int64) + E + LATENT,
                shared_act_ptr + m * tl.cast(stride_sh_m, tl.int64),
                offs,
                INTER=INTER,
                MASKED=True,
                mask=smask,
            )

    @triton.jit(do_not_specialize=["n_elems", "fill_val"])
    def _hy4_fill_1d_kernel(
        ptr,
        n_elems,
        fill_val,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elems
        val = tl.full((BLOCK,), fill_val, dtype=ptr.dtype.element_ty)
        tl.store(ptr + offs, val, mask=mask)

    @triton.jit(do_not_specialize=["T", "start", "window"])
    def _hy4_ep_sentinel_kernel(
        ids_ptr,  # int32/64 [T, K] global expert ids
        out_ptr,  # int32 [T, K] local ids with -1 sentinel
        start,
        window,
        T,
        K: tl.constexpr,
        BLOCK_TK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_TK + tl.arange(0, BLOCK_TK)
        mask = offs < T * K
        g = tl.load(ids_ptr + offs, mask=mask, other=-1)
        local = g - start
        in_win = (local >= 0) & (local < window)
        out = tl.where(in_win, local, -1)
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit(do_not_specialize=["N"])
    def _hy4_cast_i64_to_i32_kernel(
        src_ptr,
        dst_ptr,
        N,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        v = tl.load(src_ptr + offs, mask=mask, other=-1).to(tl.int32)
        tl.store(dst_ptr + offs, v, mask=mask)


def silu_and_mul(gate_up: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU activation over concatenated ``[gate, up]`` rows
    (``[..., 2 * inter] -> [..., inter]``) in ONE Triton launch, with clean
    eager fallback on CPU / grad / non-contiguous / fp32."""
    if (
        _HAS_TRITON
        and not torch.is_grad_enabled()
        and gate_up.is_cuda
        and (gate_up.is_contiguous() or (gate_up.dim() == 2 and gate_up.stride(1) == 1))
        and gate_up.dtype in (torch.bfloat16, torch.float16)
        and gate_up.dim() >= 2
        and gate_up.shape[-1] % 2 == 0
        and gate_up.numel() > 0
    ):
        inter = gate_up.shape[-1] // 2
        flat = gate_up.view(-1, 2 * inter) if gate_up.is_contiguous() else gate_up
        T = flat.shape[0]
        row_stride = flat.stride(0)
        out = torch.empty((T, inter), dtype=gate_up.dtype, device=gate_up.device)
        block_d = 256 if T < 32 else 1024
        grid = (T, triton.cdiv(inter, block_d))
        _hy4_silu_and_mul_kernel[grid](
            flat, out, inter, row_stride, BLOCK_D=block_d, num_warps=4
        )
        return out.view(*gate_up.shape[:-1], inter)
    gate, up = gate_up.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * up


def _can_use_router(hidden: torch.Tensor, gate_w: torch.Tensor, topk: int) -> bool:
    if not _HAS_TRITON or torch.is_grad_enabled():
        return False
    if not hidden.is_cuda or hidden.dtype != torch.bfloat16:
        return False
    if not hidden.is_contiguous() or not gate_w.is_contiguous():
        return False
    if hidden.dim() != 2 or gate_w.dtype != torch.float32:
        return False
    E, C = gate_w.shape
    if hidden.shape[1] != C or E > 4096 or topk > 32 or topk > E:
        return False
    return E in (64, 128, 256, 512, 1024) or E % 64 == 0


def router_fused(
    hidden: torch.Tensor,  # bf16 [T, C]
    gate_w: torch.Tensor,  # fp32 [E, C]
    bias: Optional[torch.Tensor],  # fp32 [E]
    topk: int,
    route_scale: float,
    *,
    ep_start: int = 0,
    ep_window: int = 0,
    pad_m: int = 0,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """-> (weights fp32 [eff_m, topk], ids int32 [eff_m, topk]) or (None, None)
    on gate miss (the eager router chain stays verbatim).

    When ``ep_window > 0``, fuses ``ep_sentinel_map(ids, ep_start, ep_window)``
    directly into K2. When ``pad_m > T``, pads rows ``[T, pad_m)`` with
    weights=0.0 and ids=-1 directly inside K2 (eliminating separate zero/full
    + copy launches in ``stage_ep``).
    """
    if not _can_use_router(hidden, gate_w, topk):
        return None, None
    T, C = hidden.shape
    E = gate_w.shape[0]
    eff_m = max(T, int(pad_m))
    weights = torch.empty((eff_m, topk), dtype=torch.float32, device=hidden.device)
    ids = torch.empty((eff_m, topk), dtype=torch.int32, device=hidden.device)
    if eff_m == 0:
        return weights, ids
    k_pad = max(triton.next_power_of_2(max(topk, 1)), 2)
    block_e_sel = triton.next_power_of_2(max(E, 32))
    sel_warps = 8 if block_e_sel >= 1024 else 4
    if T == 0:
        _hy4_router_select_kernel[(eff_m,)](
            weights,
            weights,
            weights,
            ids,
            0,
            ep_start,
            ep_window,
            E=E,
            K=topk,
            K_PAD=k_pad,
            SCALE=route_scale,
            HAS_BIAS=False,
            MAP_EP=False,
            SPLITS=1,
            BLOCK_E=block_e_sel,
            WAIT_PDL=False,
            num_warps=sel_warps,
        )
        return weights, ids

    use_pdl = torch.cuda.get_device_capability(hidden.device)[0] >= 9
    if C < 256:
        splits = 1
        span = C
    else:
        splits = 4
        span = triton.cdiv(C, splits)

    logits = torch.empty((T, splits, E), dtype=torch.float32, device=hidden.device)
    if T >= 4 and (E % 16) == 0 and (C % 32) == 0:
        dot_span = _ceil_align(triton.cdiv(C, splits), 32)
        _hy4_router_logits_dot_kernel[(triton.cdiv(T, 16), E // 16, splits)](
            hidden,
            gate_w,
            logits,
            T,
            C,
            E=E,
            BT=16,
            BE=16,
            BC=32,
            SPLIT_SPAN=dot_span,
            SPLITS=splits,
            USE_PDL=use_pdl,
            num_warps=4,
        )
    elif T >= 2 and (E % 16) == 0:
        block_e = 32 if (T >= 4 and (E % 32) == 0) else 16
        _hy4_router_logits_bt4_kernel[(triton.cdiv(T, 4), E // block_e, splits)](
            hidden,
            gate_w,
            logits,
            T,
            C,
            E=E,
            BLOCK_E=block_e,
            BLOCK_C=64,
            SPLIT_SPAN=span,
            SPLITS=splits,
            USE_PDL=use_pdl,
            num_warps=4,
        )
    else:
        block_e = 8
        _hy4_router_logits_split_kernel[(T, triton.cdiv(E, block_e), splits)](
            hidden,
            gate_w,
            logits,
            C,
            E=E,
            BLOCK_E=block_e,
            BLOCK_C=64,
            SPLIT_SPAN=span,
            SPLITS=splits,
            USE_PDL=use_pdl,
            num_warps=4,
        )

    select_kwargs = {
        "E": E,
        "K": topk,
        "K_PAD": k_pad,
        "SCALE": route_scale,
        "HAS_BIAS": bias is not None,
        "MAP_EP": ep_window > 0,
        "SPLITS": splits,
        "BLOCK_E": block_e_sel,
        "WAIT_PDL": use_pdl,
        "num_warps": sel_warps,
    }
    if use_pdl:
        select_kwargs["launch_pdl"] = True
    _hy4_router_select_kernel[(eff_m,)](
        logits,
        bias if bias is not None else weights,
        weights,
        ids,
        T,
        ep_start,
        ep_window,
        **select_kwargs,
    )
    return weights, ids


def router_select_from_logits(
    logits: torch.Tensor,  # bf16 or fp32 [T, E] (arbitrary row stride)
    bias: Optional[torch.Tensor],  # fp32 [E]
    topk: int,
    route_scale: float,
    *,
    ep_start: int = 0,
    ep_window: int = 0,
    pad_m: int = 0,
    out_weights: Optional[torch.Tensor] = None,
    out_ids: Optional[torch.Tensor] = None,
    ids_int64: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-launch Triton sigmoid + bias + tl.topk + norm*scale over BF16/FP32 logits."""
    T, E = int(logits.shape[0]), int(logits.shape[1])
    eff_m = max(T, int(pad_m))
    device = logits.device
    weights = (
        out_weights
        if out_weights is not None
        else torch.empty((eff_m, topk), dtype=torch.float32, device=device)
    )
    ids_dtype = torch.int64 if ids_int64 else torch.int32
    ids = (
        out_ids
        if out_ids is not None
        else torch.empty((eff_m, topk), dtype=ids_dtype, device=device)
    )
    if eff_m == 0:
        return weights, ids
    k_pad = max(triton.next_power_of_2(max(topk, 1)), 2)
    block_e = triton.next_power_of_2(max(E, 32))
    sel_warps = 8 if block_e >= 1024 else 4
    _hy4_router_select_from_logits_kernel[(eff_m,)](
        logits,
        bias if bias is not None else weights,
        weights,
        ids,
        T,
        logits.stride(0),
        weights.stride(0),
        ids.stride(0),
        ep_start,
        ep_window,
        E=E,
        K=topk,
        K_PAD=k_pad,
        SCALE=route_scale,
        HAS_BIAS=bias is not None,
        MAP_EP=ep_window > 0,
        BLOCK_E=block_e,
        num_warps=sel_warps,
    )
    return weights, ids


def cublas_router_bf16(
    hidden: torch.Tensor,  # bf16 [T, C]
    gate_w_bf16: torch.Tensor,  # bf16 [E, C]
    bias: Optional[torch.Tensor],
    topk: int,
    route_scale: float,
    *,
    ep_start: int = 0,
    ep_window: int = 0,
    pad_m: int = 0,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """BF16 Tensor-Core router via ``cublas_gemm_bf16_bf16_fp32`` + Triton topk."""
    if (
        not _HAS_TRITON
        or torch.is_grad_enabled()
        or not hidden.is_cuda
        or hidden.dtype != torch.bfloat16
        or gate_w_bf16.dtype != torch.bfloat16
        or hidden.dim() != 2
        or gate_w_bf16.dim() != 2
    ):
        return None, None
    E = int(gate_w_bf16.shape[0])
    if E > 4096 or topk > 32 or topk > E:
        return None, None
    T = int(hidden.shape[0])
    eff_m = max(T, int(pad_m))
    if T == 0:
        empty_logits = hidden.new_empty((0, E), dtype=torch.float32)
        return router_select_from_logits(
            empty_logits,
            bias,
            topk,
            route_scale,
            ep_start=ep_start,
            ep_window=ep_window,
            pad_m=eff_m,
        )
    try:
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        logits = rtp_llm_ops.cublas_gemm_bf16_bf16_fp32(
            hidden if hidden.is_contiguous() else hidden.contiguous(),
            gate_w_bf16 if gate_w_bf16.is_contiguous() else gate_w_bf16.contiguous(),
        )
    except (ImportError, AttributeError):
        logits = torch.nn.functional.linear(hidden, gate_w_bf16)
    return router_select_from_logits(
        logits,
        bias,
        topk,
        route_scale,
        ep_start=ep_start,
        ep_window=ep_window,
        pad_m=eff_m,
    )


_BF16_MEGA_GATE_CHECKED = False
_BF16_MEGA_GATE_FN = None
_BF16_MEGA_GATE_SIGMOID_OK: Optional[bool] = None
_MEGA_GATE_WARMED_STREAMS: set = set()


def _get_bf16_mega_gate_fn():
    global _BF16_MEGA_GATE_CHECKED, _BF16_MEGA_GATE_FN
    if not _BF16_MEGA_GATE_CHECKED:
        _BF16_MEGA_GATE_CHECKED = True
        try:
            import deep_gemm

            fn = deep_gemm.bf16_mega_gate
            _BF16_MEGA_GATE_FN = fn if callable(fn) else None
        except (ImportError, AttributeError):
            _BF16_MEGA_GATE_FN = None
    return _BF16_MEGA_GATE_FN


def bf16_mega_gate_sigmoid_supported() -> bool:
    """Whether the installed ``deep_gemm.bf16_mega_gate`` accepts sigmoid scoring.

    deep-gemm 2.8.2+ restricts ``bf16_mega_gate`` to ``scoring_func="sqrtsoftplus"``
    while Hy4-Flash routing is sigmoid-gated; 2.8.0+6d6aaad accepted "sigmoid".
    The result is probed once per process from the first eligible call and cached.
    """
    return _BF16_MEGA_GATE_SIGMOID_OK is not False


def _mega_gate_call(fn, *args, **kwargs):
    """Run ``bf16_mega_gate``; on a sigmoid-scoring rejection record it and return None.

    The rejection is a host-side DG_HOST_ASSERT (clean RuntimeError raised before
    any output write), so falling back to the cublas/eager router stays correct.
    """
    global _BF16_MEGA_GATE_SIGMOID_OK
    try:
        out = fn(*args, **kwargs)
    except RuntimeError as exc:
        if "scoring_func" not in str(exc):
            raise
        _BF16_MEGA_GATE_SIGMOID_OK = False
        return None
    _BF16_MEGA_GATE_SIGMOID_OK = True
    return out


def cast_i64_to_i32(src: torch.Tensor) -> torch.Tensor:
    """Zero-``at::native`` int64->int32 cast via Triton (contiguous CUDA)."""
    if src.dtype == torch.int32:
        return src
    if (
        _HAS_TRITON
        and not torch.is_grad_enabled()
        and src.is_cuda
        and src.is_contiguous()
    ):
        out = torch.empty(src.shape, dtype=torch.int32, device=src.device)
        n = int(src.numel())
        if n > 0:
            block = 1024
            _hy4_cast_i64_to_i32_kernel[(triton.cdiv(n, block),)](
                src, out, n, BLOCK=block, num_warps=4
            )
        return out
    return src.to(torch.int32)


def _bf16_mega_gate_eligible(
    hidden: torch.Tensor,
    gate_w_bf16: torch.Tensor,
    bias: Optional[torch.Tensor],
    topk: int,
):
    if torch.is_grad_enabled() or not hidden.is_cuda or torch.version.hip is not None:
        return None
    if (
        hidden.dtype != torch.bfloat16
        or gate_w_bf16.dtype != torch.bfloat16
        or hidden.dim() != 2
        or gate_w_bf16.dim() != 2
        or not hidden.is_contiguous()
        or not gate_w_bf16.is_contiguous()
    ):
        return None
    T, C = int(hidden.shape[0]), int(hidden.shape[1])
    E = int(gate_w_bf16.shape[0])
    if (
        int(gate_w_bf16.shape[1]) != C
        or C == 0
        or (C % 256) != 0
        or E not in (64, 128, 256, 384, 512)
        or topk < 1
        or topk > 32
        or topk > E
        or T > 65536
    ):
        return None
    if bias is not None and (
        not bias.is_cuda
        or bias.dtype != torch.float32
        or not bias.is_contiguous()
        or int(bias.numel()) != E
    ):
        return None
    if torch.cuda.get_device_capability(hidden.device)[0] != 10:
        return None
    if not bf16_mega_gate_sigmoid_supported():
        return None
    fn = _get_bf16_mega_gate_fn()
    if fn is None:
        return None
    dev_idx = (
        int(hidden.device.index)
        if hidden.device.index is not None
        else int(torch.cuda.current_device())
    )
    stream_key = (dev_idx, int(torch.cuda.current_stream(hidden.device).cuda_stream))
    if (
        torch.cuda.is_current_stream_capturing()
        and stream_key not in _MEGA_GATE_WARMED_STREAMS
    ):
        return None
    return fn, stream_key


def router_bf16_mega_gate_into(
    hidden: torch.Tensor,  # bf16 [T, C]
    gate_w_bf16: torch.Tensor,  # bf16 [E, C]
    bias: Optional[torch.Tensor],  # fp32 [E]
    topk: int,
    route_scale: float,
    out_idx: torch.Tensor,  # int64 [T, K] (e.g. MegaMoE buf.topk_idx[:T])
    out_weights: torch.Tensor,  # fp32 [T, K] (e.g. MegaMoE buf.topk_weights[:T])
    *,
    ep_rank: int = 0,
) -> bool:
    """In-place SM100/SM103 ``deep_gemm.bf16_mega_gate`` into preallocated buffers."""
    elig = _bf16_mega_gate_eligible(hidden, gate_w_bf16, bias, topk)
    if elig is None:
        return False
    T = int(hidden.shape[0])
    if (
        not out_idx.is_cuda
        or not out_weights.is_cuda
        or out_idx.dtype != torch.int64
        or out_weights.dtype != torch.float32
        or not out_idx.is_contiguous()
        or not out_weights.is_contiguous()
        or tuple(out_idx.shape) != (T, int(topk))
        or tuple(out_weights.shape) != (T, int(topk))
    ):
        return False
    fn, stream_key = elig
    if T == 0:
        return True
    if (
        _mega_gate_call(
            fn,
            hidden,
            gate_w_bf16,
            int(topk),
            False,
            0,
            float(route_scale),
            int(ep_rank),
            "sigmoid",
            bias=bias,
            out=(out_idx, out_weights),
        )
        is None
    ):
        return False
    if not torch.cuda.is_current_stream_capturing():
        _MEGA_GATE_WARMED_STREAMS.add(stream_key)
    return True


def router_bf16_mega_gate(
    hidden: torch.Tensor,  # bf16 [T, C]
    gate_w_bf16: torch.Tensor,  # bf16 [E, C]
    bias: Optional[torch.Tensor],  # fp32 [E]
    topk: int,
    route_scale: float,
    *,
    ep_rank: int = 0,
    ep_start: int = 0,
    ep_window: int = 0,
    want_i32: bool = True,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """SM100/SM103 BF16 Tensor-Core MoE router via ``deep_gemm.bf16_mega_gate``."""
    if _bf16_mega_gate_eligible(hidden, gate_w_bf16, bias, topk) is None:
        return None, None
    T = int(hidden.shape[0])
    if T == 0:
        id_dtype = torch.int32 if (want_i32 or ep_window > 0) else torch.int64
        return (
            torch.empty((0, topk), dtype=torch.float32, device=hidden.device),
            torch.empty((0, topk), dtype=id_dtype, device=hidden.device),
        )
    topk_idx = torch.empty((T, int(topk)), dtype=torch.int64, device=hidden.device)
    topk_weights = torch.empty(
        (T, int(topk)), dtype=torch.float32, device=hidden.device
    )
    if not router_bf16_mega_gate_into(
        hidden,
        gate_w_bf16,
        bias,
        topk,
        route_scale,
        topk_idx,
        topk_weights,
        ep_rank=ep_rank,
    ):
        return None, None
    if ep_window > 0:
        mapped = ep_sentinel_map(topk_idx, ep_start, ep_window)
        if mapped is not None:
            return topk_weights, mapped
    if want_i32:
        topk_idx = cast_i64_to_i32(topk_idx)
    return topk_weights, topk_idx


def _alloc_shared_act_out(
    src: torch.Tensor, T: int, inter_dim: int, shared_act_out: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    if inter_dim > 0 and shared_act_out is None:
        return torch.empty((T, inter_dim), dtype=src.dtype, device=src.device)
    return shared_act_out


def _alloc_latent_fp8_ue8m0(
    device: torch.device,
    eff_m: int,
    latent_dim: int,
    row_major_scale_align: int,
) -> Tuple[torch.Tensor, torch.Tensor, int, int, int]:
    num_groups = _ceil_div(latent_dim, 128)
    num_packed = _ceil_div(num_groups, 4)
    out_fp8 = torch.empty((eff_m, latent_dim), dtype=torch.float8_e4m3fn, device=device)
    if row_major_scale_align > 0:
        scale_cols = _ceil_align(num_packed, row_major_scale_align)
        out_scale = torch.empty((eff_m, scale_cols), dtype=torch.int32, device=device)
    else:
        scale_cols = num_packed
        aligned_m = max(_ceil_align(eff_m, 4), 4)
        out_scale = torch.empty(
            (num_packed, aligned_m), dtype=torch.int32, device=device
        ).transpose(0, 1)[:eff_m, :]
    return out_fp8, out_scale, num_groups, num_packed, scale_cols


def route_pack_mega_moe_fp8(
    fused_in: torch.Tensor,  # bf16 [T, E + latent + 2*inter]
    bias: Optional[torch.Tensor],
    out_fp8: torch.Tensor,  # fp8 [T, latent] (MegaMoE buf.x[:T])
    out_sf: torch.Tensor,  # int32 [T, latent // 128] (MegaMoE buf.x_sf[:T])
    out_idx: torch.Tensor,  # int64 [T, topk] (MegaMoE buf.topk_idx[:T])
    out_w: torch.Tensor,  # fp32 [T, topk] (MegaMoE buf.topk_weights[:T])
    expert_num: int,
    latent_dim: int,
    inter_dim: int,
    topk: int,
    route_scale: float,
    *,
    shared_act_out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """ONE-launch router + 1x32 MXFP8 MegaMoE symm-buffer pack + optional shared SwiGLU."""
    T = int(fused_in.shape[0])
    has_shared = inter_dim > 0
    shared_act_out = _alloc_shared_act_out(fused_in, T, inter_dim, shared_act_out)
    if T == 0:
        return shared_act_out
    x_subs = 4 if (T >= 256 and latent_dim % 512 == 0) else 1
    num_x_blks = latent_dim // (128 * x_subs)
    block_sh = 512 if inter_dim >= 512 else triton.next_power_of_2(max(inter_dim, 64))
    fuse_sh = bool(
        has_shared and x_subs == 4 and inter_dim == latent_dim and block_sh == 512
    )
    n_sh_blks = (
        0 if fuse_sh else (triton.cdiv(inter_dim, block_sh) if has_shared else 0)
    )
    k_pad = max(triton.next_power_of_2(max(topk, 1)), 2)
    block_e = triton.next_power_of_2(max(expert_num, 32))
    n_warps = 8 if block_e >= 1024 else 4
    sh_ptr = shared_act_out if shared_act_out is not None else out_fp8
    sh_stride = int(shared_act_out.stride(0)) if shared_act_out is not None else 1
    _hy4_route_pack_mega_moe_fp8_kernel[(T, 1 + num_x_blks + n_sh_blks)](
        fused_in,
        bias if bias is not None else out_w,
        out_fp8,
        out_sf,
        out_idx,
        out_w,
        sh_ptr,
        T,
        fused_in.stride(0),
        out_fp8.stride(0),
        out_sf.stride(0),
        out_idx.stride(0),
        out_w.stride(0),
        sh_stride,
        E=expert_num,
        LATENT=latent_dim,
        INTER=max(inter_dim, 1),
        K=topk,
        K_PAD=k_pad,
        SCALE=route_scale,
        HAS_BIAS=bias is not None,
        HAS_SHARED=has_shared,
        DO_ROUTE=True,
        BLOCK_E=block_e,
        NUM_X_BLKS=num_x_blks,
        X_SUBS=x_subs,
        BLOCK_SH=block_sh,
        FUSE_SHARED_IN_X=fuse_sh,
        num_warps=n_warps,
    )
    return shared_act_out


def pack_mega_moe_fp8_only(
    rd_sw13: torch.Tensor,  # bf16 [T, latent + 2*inter]
    out_fp8: torch.Tensor,  # fp8 [T, latent] (MegaMoE buf.x[:T])
    out_sf: torch.Tensor,  # int32 [T, latent // 128] (MegaMoE buf.x_sf[:T])
    latent_dim: int,
    inter_dim: int,
    *,
    shared_act_out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """ONE-launch 1x32 MXFP8 MegaMoE pack + optional shared SwiGLU (when routed via ``bf16_mega_gate``)."""
    T = int(rd_sw13.shape[0])
    has_shared = inter_dim > 0
    shared_act_out = _alloc_shared_act_out(rd_sw13, T, inter_dim, shared_act_out)
    if T == 0:
        return shared_act_out
    if T >= 256 and latent_dim % 512 == 0:
        num_x_blks = latent_dim // 512
        block_sh = (
            512 if inter_dim >= 512 else triton.next_power_of_2(max(inter_dim, 64))
        )
        fuse_sh = bool(has_shared and inter_dim == latent_dim and block_sh == 512)
        n_sh_blks = (
            0 if fuse_sh else (triton.cdiv(inter_dim, block_sh) if has_shared else 0)
        )
        sh_ptr = shared_act_out if shared_act_out is not None else out_fp8
        sh_stride = int(shared_act_out.stride(0)) if shared_act_out is not None else 1
        _hy4_pack_mega_moe_fp8_prefill_kernel[(T, num_x_blks + n_sh_blks)](
            rd_sw13,
            out_fp8,
            out_sf,
            sh_ptr,
            T,
            rd_sw13.stride(0),
            out_fp8.stride(0),
            out_sf.stride(0),
            sh_stride,
            LATENT=latent_dim,
            INTER=max(inter_dim, 1),
            HAS_SHARED=has_shared,
            FUSE_SHARED_IN_X=fuse_sh,
            NUM_X_BLKS=num_x_blks,
            BLOCK_SH=block_sh,
            num_warps=2,
        )
        return shared_act_out
    x_subs = 1
    num_x_blks = latent_dim // 128
    block_sh = 512 if inter_dim >= 512 else triton.next_power_of_2(max(inter_dim, 64))
    fuse_sh = False
    n_sh_blks = triton.cdiv(inter_dim, block_sh) if has_shared else 0
    sh_ptr = shared_act_out if shared_act_out is not None else out_fp8
    sh_stride = int(shared_act_out.stride(0)) if shared_act_out is not None else 1
    _hy4_route_pack_mega_moe_fp8_kernel[(T, num_x_blks + n_sh_blks)](
        rd_sw13,
        out_fp8,
        out_fp8,
        out_sf,
        out_fp8,
        out_fp8,
        sh_ptr,
        T,
        rd_sw13.stride(0),
        out_fp8.stride(0),
        out_sf.stride(0),
        1,
        1,
        sh_stride,
        E=1,
        LATENT=latent_dim,
        INTER=max(inter_dim, 1),
        K=1,
        K_PAD=2,
        SCALE=1.0,
        HAS_BIAS=False,
        HAS_SHARED=has_shared,
        DO_ROUTE=False,
        BLOCK_E=32,
        NUM_X_BLKS=num_x_blks,
        X_SUBS=x_subs,
        BLOCK_SH=block_sh,
        FUSE_SHARED_IN_X=fuse_sh,
        num_warps=4,
    )
    return shared_act_out


def route_split_quant_silu_mul(
    fused_in: torch.Tensor,  # bf16 [local_T, E + latent + 2*inter]
    bias: Optional[torch.Tensor],
    expert_num: int,
    latent_dim: int,
    inter_dim: int,
    topk: int,
    route_scale: float,
    *,
    pad_m: int = 0,
    row_major_scale_align: int = 0,
    shared_act_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """ONE-launch router + 1x128 UE8M0 latent quant + pad_m fill + shared SwiGLU."""
    local_T = int(fused_in.shape[0])
    eff_m = max(local_T, int(pad_m))
    device = fused_in.device
    out_w = torch.empty((eff_m, topk), dtype=torch.float32, device=device)
    out_idx = torch.empty((eff_m, topk), dtype=torch.int32, device=device)
    out_fp8, out_scale, num_groups, num_packed, scale_cols = _alloc_latent_fp8_ue8m0(
        device, eff_m, latent_dim, row_major_scale_align
    )
    shared_act = (
        torch.empty((local_T, inter_dim), dtype=fused_in.dtype, device=device)
        if shared_act_out is None
        else shared_act_out
    )

    if eff_m == 0:
        return out_w, out_idx, out_fp8, out_scale, shared_act

    block_sh = 512 if inter_dim >= 512 else triton.next_power_of_2(max(inter_dim, 64))
    n_sh_blocks = triton.cdiv(inter_dim, block_sh)
    k_pad = max(triton.next_power_of_2(max(topk, 1)), 2)
    block_e = triton.next_power_of_2(max(expert_num, 32))
    n_warps = 8 if block_e >= 1024 else 4
    grid = (eff_m, 1 + num_packed + n_sh_blocks)
    _hy4_route_split_quant_silu_kernel[grid](
        fused_in,
        bias if bias is not None else out_w,
        out_w,
        out_idx,
        out_fp8,
        out_scale,
        shared_act,
        local_T,
        fused_in.stride(0),
        out_fp8.stride(0),
        out_scale.stride(0),
        out_scale.stride(1),
        shared_act.stride(0),
        E=expert_num,
        LATENT=latent_dim,
        INTER=inter_dim,
        K=topk,
        K_PAD=k_pad,
        SCALE=route_scale,
        HAS_BIAS=bias is not None,
        HAS_SHARED=True,
        BLOCK_E=block_e,
        NUM_GROUPS=num_groups,
        NUM_PACKED=num_packed,
        SCALE_COLS=scale_cols,
        BLOCK_SH=block_sh,
        num_warps=n_warps,
    )
    return out_w, out_idx, out_fp8, out_scale, shared_act


def fill_1d_triton(tensor: torch.Tensor, value: int) -> None:
    """Zero-``at::native`` 1D Triton fill for uint8/int32 backing buffers."""
    n = int(tensor.numel())
    if n == 0:
        return
    block = 1024
    _hy4_fill_1d_kernel[(triton.cdiv(n, block),)](
        tensor, n, int(value), BLOCK=block, num_warps=4
    )


def split_quant_silu_mul(
    rd_sw13: torch.Tensor,
    latent_dim: int,
    inter_dim: int,
    *,
    pad_m: int = 0,
    row_major_scale_align: int = 0,
    shared_act_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused split of ``rd_sw13 [local_T, latent + 2*inter]`` ->
    ``(latent_fp8 [eff_m, latent], latent_scale [eff_m, cols], shared_act [local_T, inter])``.
    """
    local_T = int(rd_sw13.shape[0])
    eff_m = max(local_T, int(pad_m))
    device = rd_sw13.device
    out_fp8, out_scale, num_groups, num_packed, scale_cols = _alloc_latent_fp8_ue8m0(
        device, eff_m, latent_dim, row_major_scale_align
    )
    shared_act = (
        torch.empty((local_T, inter_dim), dtype=rd_sw13.dtype, device=device)
        if shared_act_out is None
        else shared_act_out
    )

    if eff_m == 0:
        return out_fp8, out_scale, shared_act

    block_sh = 512 if inter_dim >= 512 else triton.next_power_of_2(max(inter_dim, 64))
    n_sh_blocks = triton.cdiv(inter_dim, block_sh)
    grid = (eff_m, num_packed + n_sh_blocks)
    _hy4_split_quant_silu_mul_kernel[grid](
        rd_sw13,
        out_fp8,
        out_scale,
        shared_act,
        local_T,
        rd_sw13.stride(0),
        out_fp8.stride(0),
        out_scale.stride(0),
        out_scale.stride(1),
        shared_act.stride(0),
        LATENT=latent_dim,
        INTER=inter_dim,
        NUM_GROUPS=num_groups,
        NUM_PACKED=num_packed,
        SCALE_COLS=scale_cols,
        BLOCK_SH=block_sh,
        HAS_SHARED=True,
        num_warps=4,
    )
    return out_fp8, out_scale, shared_act


def quant_latent_fp8_ue8m0(
    latent_in: torch.Tensor,
    *,
    pad_m: int = 0,
    row_major_scale_align: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """1x128 FP8 UE8M0 quantization of ``latent_in [local_T, latent]`` with optional ``pad_m``."""
    local_T = int(latent_in.shape[0])
    latent_dim = int(latent_in.shape[1])
    eff_m = max(local_T, int(pad_m))
    out_fp8, out_scale, num_groups, num_packed, scale_cols = _alloc_latent_fp8_ue8m0(
        latent_in.device, eff_m, latent_dim, row_major_scale_align
    )

    if eff_m == 0:
        return out_fp8, out_scale

    _hy4_split_quant_silu_mul_kernel[(eff_m, num_packed)](
        latent_in,
        out_fp8,
        out_scale,
        out_fp8,  # unused when HAS_SHARED=False
        local_T,
        latent_in.stride(0),
        out_fp8.stride(0),
        out_scale.stride(0),
        out_scale.stride(1),
        1,
        LATENT=latent_dim,
        INTER=128,
        NUM_GROUPS=num_groups,
        NUM_PACKED=num_packed,
        SCALE_COLS=scale_cols,
        BLOCK_SH=128,
        HAS_SHARED=False,
        num_warps=4,
    )
    return out_fp8, out_scale


def init_empty_stage_ep_send(
    pad_m: int,
    latent_dim: int,
    scale_cols: int,
    topk: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate & initialize all 4 stage_ep FP8 send buffers for idle rank in 1 launch."""
    send_fp8 = torch.empty(
        (pad_m, latent_dim), dtype=torch.float8_e4m3fn, device=device
    )
    send_scale = torch.empty((pad_m, scale_cols), dtype=torch.int32, device=device)
    send_weights = torch.empty((pad_m, topk), dtype=torch.float32, device=device)
    send_ids = torch.empty((pad_m, topk), dtype=torch.int32, device=device)
    if pad_m > 0:
        block_k = min(512, triton.next_power_of_2(max(latent_dim, 16)))
        topk_pad = triton.next_power_of_2(max(topk, 4))
        _hy4_init_empty_stage_ep_send_kernel[(pad_m,)](
            send_fp8,
            send_scale,
            send_weights,
            send_ids,
            pad_m,
            LATENT=latent_dim,
            SCALE_COLS=scale_cols,
            TOPK=topk,
            TOPK_PAD=topk_pad,
            BLOCK_K=block_k,
            num_warps=4,
        )
    return send_fp8, send_scale, send_weights, send_ids


def decode_layout_and_scatter(
    z_fp8: torch.Tensor,
    z_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    masked_m: torch.Tensor,
    slot_row_idx: torch.Tensor,
    masked_z_fp8: torch.Tensor,
    masked_z_scale: torch.Tensor,
    ep_start: int,
    num_local_experts: int,
) -> None:
    """Deterministic layout + PDL-chained FP8 token/scale scatter into masked workspace."""
    num_tokens = int(z_fp8.shape[0])
    if num_tokens == 0:
        fill_1d_triton(masked_m, 0)
        return
    topk = int(topk_ids.shape[1])
    max_m = int(masked_z_fp8.shape[1])
    latent_dim = int(z_fp8.shape[1])
    scale_k = int(masked_z_scale.shape[2])
    total_entries = num_tokens * topk
    chunk_tk = min(1024, triton.next_power_of_2(max(total_entries, 16)))
    use_pdl = torch.cuda.get_device_capability(z_fp8.device)[0] >= 9

    _hy4_decode_layout_kernel[(num_local_experts,)](
        topk_ids,
        masked_m,
        slot_row_idx,
        ep_start,
        num_local_experts,
        max_m,
        total_entries,
        CHUNK_TK=chunk_tk,
        USE_PDL=use_pdl,
        num_warps=4 if chunk_tk >= 256 else 2,
    )

    hidden_k_pad = triton.next_power_of_2(max(latent_dim, 16))
    scale_k_pad = triton.next_power_of_2(max(scale_k, 4))
    scatter_warps = 8 if latent_dim >= 2048 else 4
    scatter_kwargs = {
        "TOPK": topk,
        "HIDDEN_K": latent_dim,
        "HIDDEN_K_PAD": hidden_k_pad,
        "SCALE_K": scale_k,
        "SCALE_K_PAD": scale_k_pad,
        "WAIT_PDL": use_pdl,
        "num_warps": scatter_warps,
    }
    if use_pdl:
        scatter_kwargs["launch_pdl"] = True
    _hy4_decode_scatter_kernel[(min(num_tokens, 1024),)](
        z_fp8,
        z_scale,
        slot_row_idx,
        masked_z_fp8,
        masked_z_scale,
        num_tokens,
        max_m,
        z_fp8.stride(0),
        z_scale.stride(0),
        z_scale.stride(1),
        slot_row_idx.stride(0),
        masked_z_fp8.stride(0),
        masked_z_fp8.stride(1),
        masked_z_scale.stride(0),
        masked_z_scale.stride(1),
        masked_z_scale.stride(2),
        **scatter_kwargs,
    )


def silu_mul_clamp_ue8m0_masked(
    upgate_out: torch.Tensor,
    masked_m: torch.Tensor,
    out_fp8: torch.Tensor,
    out_scale: torch.Tensor,
    *,
    clamp_limit: float = 0.0,
    expected_m: int = 1,
) -> None:
    """Vectorized [4, 128] masked SwiGLU-clamp + UE8M0 FP8 packed quant."""
    num_experts, max_m, two_n = upgate_out.shape
    size_n = two_n // 2
    num_groups = _ceil_div(size_n, 128)
    num_packed = _ceil_div(num_groups, 4)
    workers_m = min(
        max_m, max(1, min(16, triton.next_power_of_2(max(int(expected_m) * 2, 1))))
    )
    grid = (num_experts, workers_m, num_packed)
    _hy4_silu_mul_clamp_ue8m0_masked_kernel[grid](
        upgate_out,
        masked_m,
        out_fp8,
        out_scale,
        upgate_out.stride(0),
        upgate_out.stride(1),
        out_fp8.stride(0),
        out_fp8.stride(1),
        out_scale.stride(0),
        out_scale.stride(1),
        out_scale.stride(2),
        float(clamp_limit),
        SIZE_N=size_n,
        NUM_GROUPS=num_groups,
        HAS_CLAMP=clamp_limit > 0.0,
        num_warps=4,
    )


def ep_gather_weighted(
    down_out_2d: torch.Tensor,
    slot_row_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Streamlined weighted gather-sum from masked expert outputs ``[E*max_m, latent]``."""
    num_tokens = int(slot_row_idx.shape[0])
    latent_dim = int(down_out_2d.shape[1])
    if out is None:
        out = torch.empty(
            (num_tokens, latent_dim),
            dtype=down_out_2d.dtype,
            device=down_out_2d.device,
        )
    if num_tokens == 0:
        return out
    block_d = min(512, triton.next_power_of_2(max(latent_dim, 16)))
    grid = (min(num_tokens, 2048), triton.cdiv(latent_dim, block_d))
    _hy4_ep_gather_kernel[grid](
        down_out_2d,
        slot_row_idx,
        topk_weights,
        out,
        num_tokens,
        int(down_out_2d.shape[0]),
        down_out_2d.stride(0),
        slot_row_idx.stride(0),
        topk_weights.stride(0),
        out.stride(0),
        LATENT=latent_dim,
        TOPK=int(slot_row_idx.shape[1]),
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def copy_2d(src: torch.Tensor, dst: torch.Tensor) -> None:
    """Vectorized Triton 2D row copy into a strided destination view."""
    num_rows = int(src.shape[0])
    width = int(src.shape[1])
    if num_rows == 0 or width == 0:
        return
    if (
        num_rows >= 256
        and width % 512 == 0
        and src.stride(1) == 1
        and dst.stride(1) == 1
    ):
        block_m = 4
        block_d = 512
        _hy4_copy_2d_vec_kernel[(triton.cdiv(num_rows, block_m), width // block_d)](
            src,
            dst,
            num_rows,
            src.stride(0),
            dst.stride(0),
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return
    block_d = min(512, triton.next_power_of_2(max(width, 16)))
    _hy4_copy_2d_kernel[(num_rows, triton.cdiv(width, block_d))](
        src,
        dst,
        src.stride(0),
        dst.stride(0),
        WIDTH=width,
        BLOCK_D=block_d,
        num_warps=4,
    )


def ep_sentinel_map(
    topk_ids: torch.Tensor, start: int, window: int
) -> Optional[torch.Tensor]:
    """Global -> local expert id mapping with the -1 sentinel (the
    module-EP production idiom) in ONE launch; None on gate miss keeps
    the eager subtract/compare/full_like/where chain."""
    if not _HAS_TRITON or torch.is_grad_enabled():
        return None
    if not topk_ids.is_cuda or topk_ids.dim() != 2 or not topk_ids.is_contiguous():
        return None
    T, K = topk_ids.shape
    if topk_ids.dtype not in (torch.int32, torch.int64):
        return None
    out = torch.empty((T, K), dtype=torch.int32, device=topk_ids.device)
    BLOCK = 1024
    _hy4_ep_sentinel_kernel[(triton.cdiv(T * K, BLOCK),)](
        topk_ids, out, start, window, T, K=K, BLOCK_TK=BLOCK, num_warps=4
    )
    return out
