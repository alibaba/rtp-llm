"""Hy4-flash DFLY speculative draft-side Triton index and planning kernels.

Adapted from SGLang DFly speculative decoding kernels (Apache-2.0, sgl-project/sglang
PR #51672):
  * ``plan_dfly_inputs``: per-request draft query-block input/position/slot planning.
  * ``build_dfly_reuse_indices`` / ``build_dfly_reuse_mask``: sparse indices & dense
    reuse visibility mask with window-membership exclusion and capture-safe outputs.
  * ``build_draft_topk`` + ``dfly_full_width_lengths``: rolling compacted draft top-k.

All kernels are capture-safe (zero allocation or host sync into caller buffers), return
``None`` on gate miss so callers fall back cleanly, and raise ``RuntimeError`` with
``HY4_DFLY_KERNEL_*`` tags on shape/dtype/stride contract violations.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch

from rtp_llm.models_py.modules.hy4flash._utils import _next_pow2

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments
    _HAS_TRITON = False

# Kernel geometry bounds (the SGLang gate limits; a miss keeps eager).
_MAX_QUERY_WIDTH = 128
_MAX_WINDOW = 1024


if _HAS_TRITON:

    @triton.jit
    def _build_dfly_reuse_mask_kernel(
        Hist,
        Out,
        T,
        K,
        BLOCK_START,
        HIST_STRIDE,
        OUT_PLANE_STRIDE,
        WINDOW: tl.constexpr,
        WIDTH: tl.constexpr,
        HAS_HIST: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """One request's [S, K] bool mask rows (True = MASKED), the derived
        dense form of the reuse semantics ``Hy4DflyAttention._reuse_mask``
        builds eagerly: history scatter (ids in [0, block_start - window)),
        the local window [block_start - window, block_start), the causal
        triangle [block_start, block_start + s].

        Scatter form (the compare form measured 12.9 ms at the pin — the
        [K, T] cross-lane reductions serialize on one CTA): row s=0 of the
        OUTPUT doubles as the history-bit accumulator — zero it, scatter
        the valid ids into it (same-value writes, duplicates benign), then
        materialize every [S, K] row from the bits. ``tl.debug_barrier``
        orders the zero -> scatter -> read-back phases (a CTA-wide
        __syncthreads makes prior global writes visible)."""
        row = tl.program_id(0).to(tl.int64)
        base = Out + row * OUT_PLANE_STRIDE
        row0 = base  # s=0 doubles as the history-bit accumulator
        win_start = BLOCK_START - WINDOW
        if HAS_HIST:
            h0 = tl.full((), -1, dtype=tl.int32)
            if T > 0:
                h0 = tl.load(Hist + row * HIST_STRIDE).to(tl.int32)
            is_dense = h0 == -2
            is_recent = h0 == -3
            use_scatter = (~is_dense) & (~is_recent)
            if use_scatter:
                for k0 in range(0, K, BLOCK_K):
                    k = k0 + tl.arange(0, BLOCK_K)
                    tl.store(row0 + k, False, mask=k < K)
                tl.debug_barrier()
                for t0 in range(0, T, BLOCK_T):
                    t = t0 + tl.arange(0, BLOCK_T)
                    idx = tl.load(
                        Hist + row * HIST_STRIDE + t, mask=t < T, other=-1
                    ).to(tl.int64)
                    valid = (idx >= 0) & (idx < win_start)
                    tl.store(row0 + idx, True, mask=valid)
                tl.debug_barrier()
            rec_lo = tl.maximum(win_start - T, 0)
            for k0 in range(0, K, BLOCK_K):
                k = k0 + tl.arange(0, BLOCK_K)
                kmask = k < K
                window_v = (k >= win_start) & (k < BLOCK_START) & kmask
                row0_v = tl.load(row0 + k, mask=kmask & use_scatter, other=False)
                fallback_v = tl.where(
                    is_recent,
                    (k >= rec_lo) & (k < win_start) & kmask,
                    (k < win_start) & kmask,
                )
                hist_v = tl.where(use_scatter, row0_v, fallback_v)
                for s in tl.static_range(WIDTH):
                    causal = (k >= BLOCK_START) & (k <= BLOCK_START + s) & kmask
                    visible = window_v | causal | hist_v
                    tl.store(base + s * K + k, ~visible, mask=kmask)
        else:
            for k0 in range(0, K, BLOCK_K):
                k = k0 + tl.arange(0, BLOCK_K)
                kmask = k < K
                window_v = (k >= win_start) & (k < BLOCK_START) & kmask
                hist_v = (k < win_start) & kmask
                for s in tl.static_range(WIDTH):
                    causal = (k >= BLOCK_START) & (k <= BLOCK_START + s) & kmask
                    visible = window_v | causal | hist_v
                    tl.store(base + s * K + k, ~visible, mask=kmask)


if _HAS_TRITON:

    @triton.jit
    def _dfly_anchor_write_multi_kernel(
        feat_ptr,  # bf16 [B * S, DIM] contiguous
        starts_ptr,  # i32/i64 [B]
        table_ptr,  # i32 [B, WIDTH] contiguous
        flags_ptr,  # i32 [B] (unused when not VALIDATE)
        p0,
        p1,
        p2,
        p3,
        p4,
        p5,
        p6,
        p7,
        S,
        WIDTH,
        N_BLOCKS,
        layer_offset,
        DIM: tl.constexpr,
        SHARD: tl.constexpr,
        SEQ: tl.constexpr,
        ROW: tl.constexpr,
        N_CHUNK_LAYERS: tl.constexpr,
        VALIDATE: tl.constexpr,
        BLOCK_SHARD: tl.constexpr,
        ALLOW_NULL: tl.constexpr = 0,
    ):
        """Multi-layer sharded anchor write: scatters [B, S, DIM] directly into
        up to 8 dfly_anchor layer pools in ONE launch, zero-padding cols >= DIM
        in registers (eliminates F.pad, per-layer contiguous copies, arange,
        and per-layer flags allocations)."""
        pid_t = tl.program_id(0).to(tl.int64)
        local_l = tl.program_id(1)
        b = pid_t // S
        s = pid_t % S
        layer_idx = layer_offset + local_l

        start = tl.load(starts_ptr + b).to(tl.int64)
        slot = start + s
        block = tl.maximum(tl.minimum((slot // SEQ).to(tl.int32), WIDTH - 1), 0)
        bid = tl.load(table_ptr + b * WIDTH + block)
        id_ok = (bid >= 0) & (bid < N_BLOCKS)
        if VALIDATE:
            if ALLOW_NULL == 0:
                if not id_ok:
                    tl.atomic_max(flags_ptr + b, 1)
            else:
                if (not id_ok) & (bid != -1):
                    tl.atomic_max(flags_ptr + b, 1)
        if id_ok:
            offs = tl.arange(0, BLOCK_SHARD)
            in_shard = offs < SHARD
            dim_col = layer_idx * SHARD + offs
            in_dim = in_shard & (dim_col < DIM)
            val = tl.load(feat_ptr + pid_t * DIM + dim_col, mask=in_dim, other=0.0).to(
                p0.dtype.element_ty
            )
            dst_off = bid.to(tl.int64) * ROW + (slot % SEQ) * SHARD + offs
            if local_l == 0:
                tl.store(p0 + dst_off, val, mask=in_shard)
            if N_CHUNK_LAYERS > 1:
                if local_l == 1:
                    tl.store(p1 + dst_off, val, mask=in_shard)
            if N_CHUNK_LAYERS > 2:
                if local_l == 2:
                    tl.store(p2 + dst_off, val, mask=in_shard)
            if N_CHUNK_LAYERS > 3:
                if local_l == 3:
                    tl.store(p3 + dst_off, val, mask=in_shard)
            if N_CHUNK_LAYERS > 4:
                if local_l == 4:
                    tl.store(p4 + dst_off, val, mask=in_shard)
            if N_CHUNK_LAYERS > 5:
                if local_l == 5:
                    tl.store(p5 + dst_off, val, mask=in_shard)
            if N_CHUNK_LAYERS > 6:
                if local_l == 6:
                    tl.store(p6 + dst_off, val, mask=in_shard)
            if N_CHUNK_LAYERS > 7:
                if local_l == 7:
                    tl.store(p7 + dst_off, val, mask=in_shard)

    @triton.jit
    def _dfly_anchor_read_multi_kernel(
        idx_ptr,  # i32/i64 [B] — slots (FROM_BASES=0) or bases (FROM_BASES=1)
        table_ptr,  # i32 [B, WIDTH] contiguous
        out_ptr,  # bf16 [B, DIM] contiguous
        flags_ptr,  # i32 [B] (unused when not VALIDATE)
        out_starts_ptr,  # i64 [B] (unused when not EMIT_BOUNDS)
        out_ends_ptr,  # i64 [B] (unused when not EMIT_BOUNDS)
        p0,
        p1,
        p2,
        p3,
        p4,
        p5,
        p6,
        p7,
        WIDTH,
        N_BLOCKS,
        layer_offset,
        query_width,
        DIM: tl.constexpr,
        SHARD: tl.constexpr,
        SEQ: tl.constexpr,
        ROW: tl.constexpr,
        N_CHUNK_LAYERS: tl.constexpr,
        FROM_BASES: tl.constexpr,
        EMIT_BOUNDS: tl.constexpr,
        VALIDATE: tl.constexpr,
        BLOCK_SHARD: tl.constexpr,
    ):
        """Multi-layer sharded anchor gather: reads up to 8 indexer_kv shards
        straight into contiguous [B, DIM] in ONE launch. When FROM_BASES=True,
        masks base <= 0 rows to zero in registers and optionally emits int64
        starts/ends for the draft KV cache."""
        b = tl.program_id(0).to(tl.int64)
        local_l = tl.program_id(1)
        layer_idx = layer_offset + local_l

        raw = tl.load(idx_ptr + b).to(tl.int64)
        if FROM_BASES:
            active = raw > 0
            slot = tl.where(active, raw - 1, 0)
            if EMIT_BOUNDS and layer_idx == 0:
                tl.store(out_starts_ptr + b, raw)
                tl.store(out_ends_ptr + b, raw + query_width)
        else:
            active = True
            slot = raw

        block = tl.maximum(tl.minimum((slot // SEQ).to(tl.int32), WIDTH - 1), 0)
        bid = tl.load(table_ptr + b * WIDTH + block)
        id_ok = (bid >= 0) & (bid < N_BLOCKS)
        if VALIDATE:
            if active and not id_ok:
                tl.atomic_max(flags_ptr + b, 1)

        offs = tl.arange(0, BLOCK_SHARD)
        dim_col = layer_idx * SHARD + offs
        in_dim = (offs < SHARD) & (dim_col < DIM)
        rmem = in_dim & id_ok & active
        src_off = bid.to(tl.int64) * ROW + (slot % SEQ) * SHARD + offs

        val = tl.zeros((BLOCK_SHARD,), dtype=out_ptr.dtype.element_ty)
        if local_l == 0:
            val = tl.load(p0 + src_off, mask=rmem, other=0.0)
        if N_CHUNK_LAYERS > 1:
            if local_l == 1:
                val = tl.load(p1 + src_off, mask=rmem, other=0.0)
        if N_CHUNK_LAYERS > 2:
            if local_l == 2:
                val = tl.load(p2 + src_off, mask=rmem, other=0.0)
        if N_CHUNK_LAYERS > 3:
            if local_l == 3:
                val = tl.load(p3 + src_off, mask=rmem, other=0.0)
        if N_CHUNK_LAYERS > 4:
            if local_l == 4:
                val = tl.load(p4 + src_off, mask=rmem, other=0.0)
        if N_CHUNK_LAYERS > 5:
            if local_l == 5:
                val = tl.load(p5 + src_off, mask=rmem, other=0.0)
        if N_CHUNK_LAYERS > 6:
            if local_l == 6:
                val = tl.load(p6 + src_off, mask=rmem, other=0.0)
        if N_CHUNK_LAYERS > 7:
            if local_l == 7:
                val = tl.load(p7 + src_off, mask=rmem, other=0.0)

        tl.store(out_ptr + b * DIM + dim_col, val, mask=in_dim)

    @triton.jit
    def _dfly_clamp_embed_kernel(
        ids_ptr,  # i32/i64 [N] contiguous
        embed_ptr,  # bf16/fp16/fp32 [VOCAB, DIM]
        out_ptr,  # [N, DIM] contiguous
        embed_row_stride,
        vocab_size,
        DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused token-id range clamp [0, vocab) -> 0 + embedding gather in ONE
        launch (accepts int32/int64 ids natively; eliminates 6 eager ops)."""
        row = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1).to(tl.int64)
        raw_id = tl.load(ids_ptr + row).to(tl.int64)
        tok_id = tl.where((raw_id >= 0) & (raw_id < vocab_size), raw_id, 0)
        cols = tile * BLOCK_D + tl.arange(0, BLOCK_D)
        cmask = cols < DIM
        val = tl.load(embed_ptr + tok_id * embed_row_stride + cols, mask=cmask, other=0)
        tl.store(out_ptr + row * DIM + cols, val, mask=cmask)

    @triton.jit
    def _dfly_dual_rmsnorm_cat_strided_kernel(
        a_ptr,  # [N, D] row stride stride_a, last stride 1
        wa_ptr,  # [D]
        b_ptr,  # [N, D] row stride stride_b, last stride 1
        wb_ptr,  # [D]
        out_ptr,  # [N, 2 * D] contiguous
        stride_a,
        stride_b,
        eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """2D-grid (N, 2) parallel strided dual RMSNorm + concat (adapted from
        LongCat _mtp_enorm_hnorm_cat_single_pass_kernel). Handles non-contiguous
        embeddings[:, 0, :] slices at B > 1 and doubles CTA parallelism at small B."""
        row = tl.program_id(0).to(tl.int64)
        branch = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        if branch == 0:
            x = tl.load(a_ptr + row * stride_a + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            w = tl.load(wa_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            out_row = out_ptr + row * (2 * D)
        else:
            x = tl.load(b_ptr + row * stride_b + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            w = tl.load(wb_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            out_row = out_ptr + row * (2 * D) + D
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        y = (x * inv * w).to(out_ptr.dtype.element_ty)
        tl.store(out_row + offs, y, mask=mask)

    @triton.jit
    def _dfly_gated_residual_add_kernel(
        a_ptr,  # bf16 [N, D] (row stride stride_a, last stride 1)
        gate_ptr,  # bf16/fp32 [D]
        fused_ptr,  # bf16 [N, D] contiguous
        out_ptr,  # bf16 [N, D] contiguous
        stride_a,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        GATE_BF16: tl.constexpr,
    ):
        """Fused ``a + gate * fused`` matching eager bf16 rounding (enable_fp_fusion=False)."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        a = tl.load(a_ptr + row * stride_a + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        f = tl.load(fused_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        if GATE_BF16:
            prod = (g * f).to(tl.bfloat16).to(tl.float32)
        else:
            prod = g * f
        out = (a + prod).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * D + offs, out, mask=mask)

    @triton.jit
    def _dfly_slot0_add_rmsnorm_ue8m0_kernel(
        emb_ptr,  # bf16 [B * Q, D] contiguous
        fused_ptr,  # bf16 [B, D] contiguous — eh_proj output
        gate_ptr,  # bf16/fp32 [D]
        ln_ptr,  # bf16/fp32 [D] — layer-0 input_ln
        hidden_out_ptr,  # bf16 [B * Q, D] (may alias emb_ptr when INPLACE=True)
        norm_out_ptr,  # bf16 [B * Q, D]
        q_fp8_ptr,  # fp8 [B * Q, D] (unused when not QUANT_UE8M0)
        q_s_ptr,  # int32 [D//512, aligned_m] (unused when not QUANT_UE8M0)
        Q,
        aligned_m,
        eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        GATE_BF16: tl.constexpr,
        QUANT_UE8M0: tl.constexpr,
        INPLACE: tl.constexpr,
    ):
        """Fuses slot-0 gated fusion update (embeddings[:, 0] += gate * fused)
        AND layer-0 input_ln RMSNorm (+ optional UE8M0 FP8 quant) into ONE launch,
        eliminating embeddings.clone() and intermediate HBM round-trips."""
        pid = tl.program_id(0).to(tl.int64)
        b = pid // Q
        q = pid % Q
        d_off = tl.arange(0, BLOCK_D)
        d_mask = d_off < D

        x_raw = tl.load(emb_ptr + pid * D + d_off, mask=d_mask, other=0.0)
        x = x_raw.to(tl.float32)
        if q == 0:
            f = tl.load(fused_ptr + b * D + d_off, mask=d_mask, other=0.0).to(
                tl.float32
            )
            g = tl.load(gate_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
            if GATE_BF16:
                prod = (g * f).to(tl.bfloat16).to(tl.float32)
            else:
                prod = g * f
            xb = (x + prod).to(hidden_out_ptr.dtype.element_ty)
            tl.store(hidden_out_ptr + pid * D + d_off, xb, mask=d_mask)
            x = xb.to(tl.float32)
        elif not INPLACE:
            tl.store(hidden_out_ptr + pid * D + d_off, x_raw, mask=d_mask)

        var = tl.sum(x * x, axis=0) / D
        inv = tl.rsqrt(var + eps)
        w = tl.load(ln_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
        yb = (x * inv * w).to(norm_out_ptr.dtype.element_ty)
        tl.store(norm_out_ptr + pid * D + d_off, yb, mask=d_mask)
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
    def _dfly_norm_add_rmsnorm_ue8m0_kernel(
        hidden_ptr,  # bf16 [N, D] contiguous
        o_ptr,  # bf16 [N, D] contiguous (pre-post_proj_norm o_proj output)
        post_norm_ptr,  # bf16/fp32 [D] — attn.post_norm
        post_ln_ptr,  # bf16/fp32 [D] — layer.post_ln
        sum_ptr,  # bf16 [N, D] — hidden + post_norm(o)
        out_ptr,  # bf16 [N, D] — post_ln(sum) (unused when not OUT_BF16)
        q_fp8_ptr,  # fp8 [N, D] (unused when not QUANT_UE8M0)
        q_s_ptr,  # int32 [D//512, aligned_m] (unused when not QUANT_UE8M0)
        eps,
        aligned_m,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        QUANT_UE8M0: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        """Fuses attn post_proj_norm + residual add + post_attention_layernorm
        (+ optional UE8M0 FP8 quant for DenseMLP w13) into ONE launch, keeping
        exact intermediate bf16 rounding boundaries."""
        pid = tl.program_id(0).to(tl.int64)
        d_off = tl.arange(0, BLOCK_D)
        d_mask = d_off < D

        o = tl.load(o_ptr + pid * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        o_inv = tl.rsqrt(tl.sum(o * o, axis=0) / D + eps)
        pw = tl.load(post_norm_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
        attn_bf16 = (o * o_inv * pw).to(sum_ptr.dtype.element_ty)

        h = tl.load(hidden_ptr + pid * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        s_bf16 = (h + attn_bf16.to(tl.float32)).to(sum_ptr.dtype.element_ty)
        tl.store(sum_ptr + pid * D + d_off, s_bf16, mask=d_mask)

        s = s_bf16.to(tl.float32)
        s_inv = tl.rsqrt(tl.sum(s * s, axis=0) / D + eps)
        lw = tl.load(post_ln_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
        yb = (s * s_inv * lw).to(out_ptr.dtype.element_ty)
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
    def _dfly_cos_sin_from_inputs_kernel(
        src_ptr,  # i32/i64: [B] (mode 0), [B*Q] (mode 1), or [3*B*Q] (mode 2)
        inv_ptr,  # fp32 [R // 2]
        plane_ptr,  # int8 [R // 2] (used only when POS_MODE == 2)
        cos_ptr,  # fp32 [B, Q, R]
        sin_ptr,  # fp32 [B, Q, R]
        Q,
        R: tl.constexpr,
        BLOCK_R: tl.constexpr,
        POS_MODE: tl.constexpr,
    ):
        """Computes duplicated-halves (cos, sin) [B, Q, R] directly from raw
        int32/int64 combo_position_ids (flat or interleaved [t,h,w]) or bases
        [B] (base + q), eliminating _resolve_positions permute/reshape/long."""
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_R)
        rmask = offs < R // 2
        inv = tl.load(inv_ptr + offs, mask=rmask, other=0.0)
        if POS_MODE == 0:
            b = pid // Q
            q = pid % Q
            pos_sel = (tl.load(src_ptr + b).to(tl.int64) + q).to(tl.float32)
        elif POS_MODE == 1:
            pos_sel = tl.load(src_ptr + pid).to(tl.int64).to(tl.float32)
        else:
            p0 = tl.load(src_ptr + 3 * pid).to(tl.int64).to(tl.float32)
            p1 = tl.load(src_ptr + 3 * pid + 1).to(tl.int64).to(tl.float32)
            p2 = tl.load(src_ptr + 3 * pid + 2).to(tl.int64).to(tl.float32)
            plane = tl.load(plane_ptr + offs, mask=rmask, other=0)
            pos_sel = tl.where(plane == 1, p1, tl.where(plane == 2, p2, p0))
        freq = pos_sel * inv
        c = tl.cos(freq)
        sn = tl.sin(freq)
        tl.store(cos_ptr + pid * R + offs, c, mask=rmask)
        tl.store(cos_ptr + pid * R + R // 2 + offs, c, mask=rmask)
        tl.store(sin_ptr + pid * R + offs, sn, mask=rmask)
        tl.store(sin_ptr + pid * R + R // 2 + offs, sn, mask=rmask)

    @triton.jit
    def _dfly_propose_preamble_kernel(
        ids_ptr,  # i32/i64 [B * Q] contiguous
        embed_ptr,  # bf16 [VOCAB, DIM]
        bases_ptr,  # i32/i64 [B] contiguous
        table_ptr,  # int32 [B, tbl_width] contiguous
        flags_ptr,  # int32 [B] (unused when not VALIDATE)
        p0,
        p1,
        p2,
        p3,
        p4,
        p5,
        p6,
        p7,
        enorm_ptr,  # bf16/fp32 [DIM]
        hnorm_ptr,  # bf16/fp32 [DIM]
        pos_ptr,  # i32/i64 (unused when POS_MODE == 0)
        inv_ptr,  # fp32 [R // 2]
        plane_ptr,  # int8 [R // 2] (unused when POS_MODE != 2)
        emb_out_ptr,  # bf16 [B * Q, DIM]
        combined_ptr,  # bf16 [B, 2 * DIM]
        cos_ptr,  # fp32 [B * Q, R]
        sin_ptr,  # fp32 [B * Q, R]
        starts_out_ptr,  # i64 [B]
        ends_out_ptr,  # i64 [B]
        Q,
        embed_stride,
        vocab_size,
        tbl_width,
        n_blocks,
        eps,
        DIM: tl.constexpr,
        SHARD: tl.constexpr,
        SEQ: tl.constexpr,
        ROW: tl.constexpr,
        N_LAYERS: tl.constexpr,
        R: tl.constexpr,
        POS_MODE: tl.constexpr,
        VALIDATE: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Mega-fused DFLY propose preamble (4 Triton launches -> 1 launch):
        fuses clamp_embed + multi-layer anchor shard gather + dual RMSNorm cat
        (in-register, zero intermediate anchor buffer and zero re-read of
        embeddings[:, 0, :]) + direct RoPE cos/sin + int64 starts/ends.
        Grid: (B, Q + 1); roles 0..Q-1 gather embeddings[b, q] + cos/sin[b, q]
        (and role 0 normalizes into combined[b, :DIM]); role Q reads anchor
        shards p0..p{N_LAYERS-1}, emits starts/ends, and normalizes into
        combined[b, DIM:]."""
        b = tl.program_id(0).to(tl.int64)
        role = tl.program_id(1).to(tl.int64)
        d_off = tl.arange(0, BLOCK_D)
        d_mask = d_off < DIM

        if role < Q:
            t = b * Q + role
            raw_id = tl.load(ids_ptr + t).to(tl.int64)
            tok_id = tl.where((raw_id >= 0) & (raw_id < vocab_size), raw_id, 0)
            e_val = tl.load(
                embed_ptr + tok_id * embed_stride + d_off, mask=d_mask, other=0.0
            )
            tl.store(emb_out_ptr + t * DIM + d_off, e_val, mask=d_mask)
            if role == 0:
                ef = e_val.to(tl.float32)
                e_inv = tl.rsqrt(tl.sum(ef * ef, axis=0) / DIM + eps)
                ew = tl.load(enorm_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
                tl.store(
                    combined_ptr + b * (2 * DIM) + d_off,
                    (ef * e_inv * ew).to(combined_ptr.dtype.element_ty),
                    mask=d_mask,
                )
            r_off = tl.arange(0, BLOCK_R)
            r_mask = r_off < R // 2
            inv = tl.load(inv_ptr + r_off, mask=r_mask, other=0.0)
            if POS_MODE == 0:
                pos_sel = (tl.load(bases_ptr + b).to(tl.int64) + role).to(tl.float32)
            elif POS_MODE == 1:
                pos_sel = tl.load(pos_ptr + t).to(tl.int64).to(tl.float32)
            else:
                p0_v = tl.load(pos_ptr + 3 * t).to(tl.int64).to(tl.float32)
                p1_v = tl.load(pos_ptr + 3 * t + 1).to(tl.int64).to(tl.float32)
                p2_v = tl.load(pos_ptr + 3 * t + 2).to(tl.int64).to(tl.float32)
                plane = tl.load(plane_ptr + r_off, mask=r_mask, other=0)
                pos_sel = tl.where(plane == 1, p1_v, tl.where(plane == 2, p2_v, p0_v))
            freq = pos_sel * inv
            c = tl.cos(freq)
            sn = tl.sin(freq)
            tl.store(cos_ptr + t * R + r_off, c, mask=r_mask)
            tl.store(cos_ptr + t * R + R // 2 + r_off, c, mask=r_mask)
            tl.store(sin_ptr + t * R + r_off, sn, mask=r_mask)
            tl.store(sin_ptr + t * R + R // 2 + r_off, sn, mask=r_mask)
        else:
            base = tl.load(bases_ptr + b).to(tl.int64)
            tl.store(starts_out_ptr + b, base)
            tl.store(ends_out_ptr + b, base + Q)
            active = base > 0
            slot = tl.where(active, base - 1, 0)
            block_raw = slot // SEQ
            in_range = (block_raw >= 0) & (block_raw < tbl_width)
            block = tl.where(in_range, block_raw, 0).to(tl.int32)
            bid = tl.load(table_ptr + b * tbl_width + block)
            id_ok = in_range & (bid >= 0) & (bid < n_blocks)
            if VALIDATE:
                if active and not id_ok:
                    tl.store(flags_ptr + b, 1)
            valid = active & id_ok
            pool_row = tl.where(valid, bid.to(tl.int64), 0) * ROW + (slot % SEQ) * SHARD

            m0 = valid & (d_off < SHARD) & d_mask
            h_f32 = tl.load(p0 + pool_row + d_off, mask=m0, other=0.0).to(tl.float32)
            if N_LAYERS > 1:
                m1 = valid & (d_off >= SHARD) & (d_off < 2 * SHARD) & d_mask
                v1 = tl.load(p1 + pool_row + (d_off - SHARD), mask=m1, other=0.0).to(
                    tl.float32
                )
                h_f32 = tl.where(m1, v1, h_f32)
            if N_LAYERS > 2:
                m2 = valid & (d_off >= 2 * SHARD) & (d_off < 3 * SHARD) & d_mask
                v2 = tl.load(
                    p2 + pool_row + (d_off - 2 * SHARD), mask=m2, other=0.0
                ).to(tl.float32)
                h_f32 = tl.where(m2, v2, h_f32)
            if N_LAYERS > 3:
                m3 = valid & (d_off >= 3 * SHARD) & (d_off < 4 * SHARD) & d_mask
                v3 = tl.load(
                    p3 + pool_row + (d_off - 3 * SHARD), mask=m3, other=0.0
                ).to(tl.float32)
                h_f32 = tl.where(m3, v3, h_f32)
            if N_LAYERS > 4:
                m4 = valid & (d_off >= 4 * SHARD) & (d_off < 5 * SHARD) & d_mask
                v4 = tl.load(
                    p4 + pool_row + (d_off - 4 * SHARD), mask=m4, other=0.0
                ).to(tl.float32)
                h_f32 = tl.where(m4, v4, h_f32)
            if N_LAYERS > 5:
                m5 = valid & (d_off >= 5 * SHARD) & (d_off < 6 * SHARD) & d_mask
                v5 = tl.load(
                    p5 + pool_row + (d_off - 5 * SHARD), mask=m5, other=0.0
                ).to(tl.float32)
                h_f32 = tl.where(m5, v5, h_f32)
            if N_LAYERS > 6:
                m6 = valid & (d_off >= 6 * SHARD) & (d_off < 7 * SHARD) & d_mask
                v6 = tl.load(
                    p6 + pool_row + (d_off - 6 * SHARD), mask=m6, other=0.0
                ).to(tl.float32)
                h_f32 = tl.where(m6, v6, h_f32)
            if N_LAYERS > 7:
                m7 = valid & (d_off >= 7 * SHARD) & (d_off < 8 * SHARD) & d_mask
                v7 = tl.load(
                    p7 + pool_row + (d_off - 7 * SHARD), mask=m7, other=0.0
                ).to(tl.float32)
                h_f32 = tl.where(m7, v7, h_f32)

            h_inv = tl.rsqrt(tl.sum(h_f32 * h_f32, axis=0) / DIM + eps)
            hw = tl.load(hnorm_ptr + d_off, mask=d_mask, other=0.0).to(tl.float32)
            tl.store(
                combined_ptr + b * (2 * DIM) + DIM + d_off,
                (h_f32 * h_inv * hw).to(combined_ptr.dtype.element_ty),
                mask=d_mask,
            )


# ---------------------------------------------------------------------------
# shared gate / helpers (triton-free: the module stays CPU-importable)
# ---------------------------------------------------------------------------


def _normalize_device(device) -> torch.device:
    """Concrete device (a ``cuda`` device without index resolves to the
    current one, so ``torch.device("cuda")`` compares equal to ``cuda:0``
    tensors — no device sync, host metadata only)."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _shape_ctx(t: torch.Tensor, *, extra: str = "") -> str:
    base = (
        f"shape={tuple(t.shape)}, stride={tuple(t.stride())}, "
        f"dtype={t.dtype}, device={t.device}"
    )
    return f"{base}, {extra}" if extra else base


def _can_use_dfly_kernels(device, *, query_width: int, window: int) -> bool:
    """Shared availability axes: triton importable, CUDA non-HIP, inference,
    geometry in bounds. A miss keeps the caller's eager body verbatim."""
    if not _HAS_TRITON:
        return False
    if torch.is_grad_enabled():
        return False
    return (
        torch.device(device).type == "cuda"
        and torch.version.hip is None
        and 0 < query_width <= _MAX_QUERY_WIDTH
        and 0 <= window <= _MAX_WINDOW
    )


# ---------------------------------------------------------------------------
# K3: the derived dense reuse mask (our module-consumer form)
# ---------------------------------------------------------------------------


def _launch_build_dfly_reuse_mask(
    history_indices,
    out,
    *,
    width: int,
    window: int,
    cache_len: int,
    block_start: int,
    num_warps: int,
):
    """The K3 Triton seam: grid=(B,), BLOCK_K=1024 / BLOCK_T=256 tiles, the
    runtime-bound K/T loops, WIDTH/WINDOW/HAS_HIST constexprs."""
    if not _HAS_TRITON:
        raise RuntimeError(
            "HY4_DFLY_KERNEL_TRITON: triton is unavailable; the dfly reuse "
            "mask kernel requires it. "
            + _shape_ctx(out, extra=f"width={width}, cache_len={cache_len}")
        )
    if history_indices is None:
        hist, hist_t, hist_stride = None, 0, 0
    else:
        hist, hist_t, hist_stride = (
            history_indices,
            history_indices.shape[1],
            history_indices.stride(0),
        )
    _build_dfly_reuse_mask_kernel[(out.shape[0],)](
        hist,
        out,
        hist_t,
        cache_len,
        block_start,
        hist_stride,
        out.stride(0),
        WINDOW=window,
        WIDTH=width,
        HAS_HIST=history_indices is not None,
        BLOCK_K=1024,
        BLOCK_T=256,
        num_warps=num_warps,
    )


def build_dfly_reuse_mask(
    *,
    history_indices: Optional[torch.Tensor],
    batch_size: int,
    width: int,
    cache_len: int,
    window: int,
    device,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """The [B, S, K] bool MASKED tensor (True = invisible) that replaces
    ``Hy4DflyAttention._reuse_mask``'s ~10-op torch chain with ONE launch.

    ``history_indices`` ``[B, T]`` int32/int64 (the target topk snapshot's
    logical row ids; -1 invalid), or ``None`` for the full-history oracle
    form. ``cache_len`` K >= width (the block rows are K-S .. K-1);
    ``window`` = dfly_context_local_window. Bit-exact vs the eager
    ``_reuse_mask`` (integers). Entries >= cache_len in the snapshot are
    ignored here where the eager scatter would raise — the producer
    contract (snapshot positions < anchor <= K-S) keeps them in range.
    Returns ``None`` on a gate miss (the caller runs the eager body).
    """
    device = _normalize_device(device)
    if not _can_use_dfly_kernels(device, query_width=width, window=window):
        return None
    if batch_size <= 0 or cache_len < width:
        return None
    if history_indices is not None and (
        history_indices.device != device or not history_indices.is_contiguous()
    ):
        return None
    block_start = int(cache_len) - int(width)
    if out is None:
        out = torch.empty(
            (batch_size, width, cache_len), dtype=torch.bool, device=device
        )
    if (
        tuple(out.shape) != (batch_size, width, cache_len)
        or out.dtype != torch.bool
        or out.device != torch.device(device)
        or out.stride(2) != 1
        or out.stride(1) != cache_len
    ):
        raise RuntimeError(
            "HY4_DFLY_KERNEL_REUSE_MASK_OUT: expected a [B, S, K] bool "
            f"row-contiguous mask for B={batch_size}, S={width}, "
            f"K={cache_len} on {device}; got " + _shape_ctx(out)
        )
    if history_indices is not None:
        if (
            history_indices.dim() != 2
            or history_indices.shape[0] != batch_size
            or history_indices.dtype not in (torch.int32, torch.int64)
        ):
            raise RuntimeError(
                "HY4_DFLY_KERNEL_REUSE_MASK_HIST: history_indices must be "
                f"[B, T] int32/int64 for B={batch_size}; got "
                + _shape_ctx(history_indices)
            )
    try:
        _launch_build_dfly_reuse_mask(
            history_indices,
            out,
            width=width,
            window=int(window),
            cache_len=int(cache_len),
            block_start=block_start,
            num_warps=4,
        )
    except Exception as e:
        hist_desc = "None" if history_indices is None else tuple(history_indices.shape)
        raise RuntimeError(
            "HY4_DFLY_KERNEL_LAUNCH: the dfly reuse-mask Triton kernel "
            "failed: "
            + _shape_ctx(
                out,
                extra=(
                    f"batch_size={batch_size}, width={width}, "
                    f"cache_len={cache_len}, window={window}, "
                    f"block_start={block_start}, "
                    f"history_indices={hist_desc} "
                    f"cause={type(e).__name__}: {e}"
                ),
            )
        ) from e
    return out


# ---------------------------------------------------------------------------
# plane map (the producer/dedup semantics)
# ---------------------------------------------------------------------------


def dfly_producer_layers(index_layers) -> Tuple[int, ...]:
    """The distinct target index layers, in layer order: one top-k plane
    each (upstream ``dfly_utils.dfly_producer_layers``)."""
    return tuple(sorted(set(int(x) for x in index_layers)))


def dfly_draft_topk_planes(index_layers) -> Tuple[int, ...]:
    """The top-k plane each draft layer reads, for ``index_layers[i]`` of
    draft layer ``i``; draft layers sharing a target index layer share its
    plane (upstream ``dfly_utils.dfly_draft_topk_planes``)."""
    producers = dfly_producer_layers(index_layers)
    return tuple(producers.index(int(layer)) for layer in index_layers)


# ---------------------------------------------------------------------------
# Runtime fused DFLY decode/commit kernels (multi-layer anchor I/O, embed,
# strided dual-RMSNorm, slot0+input_ln, post_norm+add+post_ln, direct RoPE)
# ---------------------------------------------------------------------------


def _num_warps_for_d(block_d: int) -> int:
    if block_d >= 8192:
        return 16
    return 8 if block_d >= 2048 else 4


def _launch_dfly_anchor_write_chunk(
    features: torch.Tensor,
    starts: torch.Tensor,
    table: torch.Tensor,
    flags: torch.Tensor,
    chunk_pools,
    *,
    seq: int,
    row_stride: int,
    n_blocks: int,
    shard_elems: int,
    layer_offset: int,
    validate: bool,
    allow_null: bool = False,
):
    if not _HAS_TRITON:
        raise RuntimeError("HY4_DFLY_KERNEL_TRITON: triton unavailable")
    B, S, D = int(features.shape[0]), int(features.shape[1]), int(features.shape[2])
    n_chunk = len(chunk_pools)
    p = list(chunk_pools) + [chunk_pools[0]] * (8 - n_chunk)
    block_shard = _next_pow2(max(shard_elems, 16))
    _dfly_anchor_write_multi_kernel[(B * S, n_chunk)](
        features,
        starts,
        table,
        flags,
        p[0],
        p[1],
        p[2],
        p[3],
        p[4],
        p[5],
        p[6],
        p[7],
        S,
        int(table.shape[1]),
        n_blocks,
        layer_offset,
        DIM=D,
        SHARD=shard_elems,
        SEQ=seq,
        ROW=row_stride,
        N_CHUNK_LAYERS=n_chunk,
        VALIDATE=validate,
        BLOCK_SHARD=block_shard,
        ALLOW_NULL=1 if allow_null else 0,
        num_warps=4 if block_shard <= 1024 else 8,
    )


def dfly_write_anchor_shards(
    features: torch.Tensor,
    starts: torch.Tensor,
    table: torch.Tensor,
    pools,
    *,
    seq: int,
    row_stride: int,
    n_blocks: int,
    shard_elems: int,
    validate: bool = True,
    allow_null: bool = False,
) -> Optional[bool]:
    """Write ``[B, S, DIM]`` target hidden states into ``len(pools)`` sharded
    ``dfly_anchor`` pools in ONE Triton launch (chunked by 8 layers if >8).
    Returns ``True`` on hit, ``None`` on gate miss."""
    if not _HAS_TRITON or torch.is_grad_enabled() or torch.version.hip is not None:
        return None
    if (
        not features.is_cuda
        or not starts.is_cuda
        or not table.is_cuda
        or features.dim() != 3
        or not features.is_contiguous()
        or starts.dtype not in (torch.int32, torch.int64)
        or table.dtype != torch.int32
        or not table.is_contiguous()
        or not pools
        or shard_elems <= 0
        or shard_elems > 4096
    ):
        return None
    B, S, D = int(features.shape[0]), int(features.shape[1]), int(features.shape[2])
    if len(pools) * shard_elems < D:
        return None
    if B == 0 or S == 0:
        return True
    starts_1d = starts.reshape(-1)
    if starts_1d.shape[0] < B or not starts_1d.is_contiguous():
        return None
    if table.dim() != 2 or table.shape[0] < B or table.shape[1] <= 0:
        return None
    dev = features.device
    pool_dtype = pools[0].dtype
    if features.dtype != pool_dtype or starts_1d.device != dev or table.device != dev:
        return None
    for p in pools:
        if not p.is_cuda or p.device != dev or p.dtype != pool_dtype:
            return None
    flags = torch.zeros(B, dtype=torch.int32, device=dev) if validate else table
    n_layers = len(pools)
    for base_l in range(0, n_layers, 8):
        _launch_dfly_anchor_write_chunk(
            features,
            starts_1d,
            table,
            flags,
            pools[base_l : base_l + 8],
            seq=seq,
            row_stride=row_stride,
            n_blocks=n_blocks,
            shard_elems=shard_elems,
            layer_offset=base_l,
            validate=validate,
            allow_null=allow_null,
        )
    if validate and bool(flags.any()):
        raise RuntimeError(
            f"HY4_PAGED_BLOCK_ID: tag=dfly_anchor: invalid block id in "
            f"anchor shard write (pool [0, {n_blocks}))"
        )
    return True


def _launch_dfly_anchor_read_chunk(
    indices: torch.Tensor,
    table: torch.Tensor,
    out: torch.Tensor,
    flags: torch.Tensor,
    out_starts: torch.Tensor,
    out_ends: torch.Tensor,
    chunk_pools,
    *,
    dim: int,
    shard_elems: int,
    seq: int,
    row_stride: int,
    n_blocks: int,
    layer_offset: int,
    query_width: int,
    from_bases: bool,
    emit_bounds: bool,
    validate: bool,
):
    if not _HAS_TRITON:
        raise RuntimeError("HY4_DFLY_KERNEL_TRITON: triton unavailable")
    B = int(out.shape[0])
    n_chunk = len(chunk_pools)
    p = list(chunk_pools) + [chunk_pools[0]] * (8 - n_chunk)
    block_shard = _next_pow2(max(shard_elems, 16))
    _dfly_anchor_read_multi_kernel[(B, n_chunk)](
        indices,
        table,
        out,
        flags,
        out_starts,
        out_ends,
        p[0],
        p[1],
        p[2],
        p[3],
        p[4],
        p[5],
        p[6],
        p[7],
        int(table.shape[1]),
        n_blocks,
        layer_offset,
        query_width,
        DIM=dim,
        SHARD=shard_elems,
        SEQ=seq,
        ROW=row_stride,
        N_CHUNK_LAYERS=n_chunk,
        FROM_BASES=from_bases,
        EMIT_BOUNDS=emit_bounds,
        VALIDATE=validate,
        BLOCK_SHARD=block_shard,
        num_warps=4 if block_shard <= 1024 else 8,
    )


def dfly_read_anchor_shards(
    indices: torch.Tensor,
    table: torch.Tensor,
    pools,
    *,
    dim: int,
    shard_elems: int,
    seq: int,
    row_stride: int,
    n_blocks: int,
    from_bases: bool = False,
    query_width: int = 0,
    emit_bounds: bool = False,
    validate: bool = True,
):
    """Read ``len(pools)`` sharded ``indexer_kv`` anchor slices directly into
    contiguous ``[B, dim]`` in ONE Triton launch.

    When ``from_bases=True`` and ``emit_bounds=True``, returns
    ``(anchor [B, dim], starts_i64 [B], ends_i64 [B])``; otherwise returns
    ``anchor [B, dim]``. Returns ``None`` on gate miss."""
    if not _HAS_TRITON or torch.is_grad_enabled() or torch.version.hip is not None:
        return None
    if (
        not indices.is_cuda
        or not table.is_cuda
        or indices.dtype not in (torch.int32, torch.int64)
        or table.dtype != torch.int32
        or not table.is_contiguous()
        or not pools
        or shard_elems <= 0
        or shard_elems > 4096
        or dim <= 0
        or len(pools) * shard_elems < dim
    ):
        return None
    idx_1d = indices.reshape(-1)
    B = int(idx_1d.shape[0])
    if (
        not idx_1d.is_contiguous()
        or table.dim() != 2
        or table.shape[0] < B
        or table.shape[1] <= 0
    ):
        return None
    dev = pools[0].device
    pool_dtype = pools[0].dtype
    if idx_1d.device != dev or table.device != dev:
        return None
    for p in pools:
        if not p.is_cuda or p.device != dev or p.dtype != pool_dtype:
            return None
    out = torch.empty((B, dim), dtype=pool_dtype, device=dev)
    if emit_bounds:
        out_starts = torch.empty((B,), dtype=torch.int64, device=dev)
        out_ends = torch.empty((B,), dtype=torch.int64, device=dev)
    else:
        out_starts = idx_1d
        out_ends = idx_1d
    if B == 0:
        return (out, out_starts, out_ends) if emit_bounds else out
    flags = torch.zeros(B, dtype=torch.int32, device=dev) if validate else table
    n_layers = len(pools)
    for base_l in range(0, n_layers, 8):
        _launch_dfly_anchor_read_chunk(
            idx_1d,
            table,
            out,
            flags,
            out_starts,
            out_ends,
            pools[base_l : base_l + 8],
            dim=dim,
            shard_elems=shard_elems,
            seq=seq,
            row_stride=row_stride,
            n_blocks=n_blocks,
            layer_offset=base_l,
            query_width=query_width,
            from_bases=from_bases,
            emit_bounds=emit_bounds and base_l == 0,
            validate=validate,
        )
    if validate and bool(flags.any()):
        raise RuntimeError(
            f"HY4_PAGED_BLOCK_ID: tag=dfly_anchor: invalid block id in "
            f"anchor shard read (pool [0, {n_blocks}))"
        )
    return (out, out_starts, out_ends) if emit_bounds else out


def _launch_dfly_clamp_embed(
    ids_1d: torch.Tensor, embed: torch.Tensor, out_2d: torch.Tensor
):
    if not _HAS_TRITON:
        raise RuntimeError("HY4_DFLY_KERNEL_TRITON: triton unavailable")
    n_rows = int(ids_1d.shape[0])
    dim = int(embed.shape[1])
    block_d = 512 if dim >= 512 else _next_pow2(max(dim, 16))
    n_tiles = (dim + block_d - 1) // block_d
    _dfly_clamp_embed_kernel[(n_rows, n_tiles)](
        ids_1d,
        embed,
        out_2d,
        int(embed.stride(0)),
        int(embed.shape[0]),
        DIM=dim,
        BLOCK_D=block_d,
        num_warps=4,
    )


def dfly_clamp_embed(ids: torch.Tensor, embed: torch.Tensor) -> Optional[torch.Tensor]:
    """Fused ``embed[where((ids>=0)&(ids<vocab), ids, 0)]`` accepting int32/int64
    ids directly in ONE launch. Returns ``[*ids.shape, dim]`` or ``None``."""
    if not _HAS_TRITON or torch.is_grad_enabled() or torch.version.hip is not None:
        return None
    if (
        not ids.is_cuda
        or not embed.is_cuda
        or ids.device != embed.device
        or ids.dtype not in (torch.int32, torch.int64)
        or not ids.is_contiguous()
        or embed.dim() != 2
        or embed.stride(1) != 1
        or embed.shape[0] <= 0
        or embed.shape[1] <= 0
    ):
        return None
    n_rows = int(ids.numel())
    dim = int(embed.shape[1])
    out = torch.empty((*ids.shape, dim), dtype=embed.dtype, device=embed.device)
    if n_rows > 0:
        _launch_dfly_clamp_embed(ids.reshape(-1), embed, out.view(n_rows, dim))
    return out


def _launch_dfly_dual_rmsnorm_cat_strided(
    a_2d: torch.Tensor,
    wa: torch.Tensor,
    b_2d: torch.Tensor,
    wb: torch.Tensor,
    out_2d: torch.Tensor,
    eps: float,
):
    if not _HAS_TRITON:
        raise RuntimeError("HY4_DFLY_KERNEL_TRITON: triton unavailable")
    n = int(a_2d.shape[0])
    d = int(a_2d.shape[1])
    block_d = _next_pow2(d)
    _dfly_dual_rmsnorm_cat_strided_kernel[(n, 2)](
        a_2d,
        wa,
        b_2d,
        wb,
        out_2d,
        int(a_2d.stride(0)),
        int(b_2d.stride(0)),
        eps,
        D=d,
        BLOCK_D=block_d,
        num_warps=_num_warps_for_d(block_d),
    )


def _flatten_uniform_rows(x: torch.Tensor) -> Optional[torch.Tensor]:
    if x.dim() == 2:
        return x
    if x.dim() == 3:
        b, s, d = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        if b == 1 or s == 1 or x.stride(0) == s * x.stride(1):
            return x.view(b * s, d)
    return None


def dfly_dual_rmsnorm_cat(
    a: torch.Tensor,
    wa: torch.Tensor,
    b: torch.Tensor,
    wb: torch.Tensor,
    eps: float,
) -> Optional[torch.Tensor]:
    """2D-grid strided ``cat([rmsnorm(a, wa), rmsnorm(b, wb)], dim=-1)`` in ONE
    launch (supports non-contiguous ``embeddings[:, 0, :]`` slices at B > 1).
    Returns ``None`` on gate miss."""
    if not _HAS_TRITON or torch.is_grad_enabled() or torch.version.hip is not None:
        return None
    if (
        not a.is_cuda
        or not b.is_cuda
        or not wa.is_cuda
        or not wb.is_cuda
        or a.device != b.device
        or a.device != wa.device
        or a.device != wb.device
        or a.shape != b.shape
        or a.dtype != b.dtype
        or a.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or a.stride(-1) != 1
        or b.stride(-1) != 1
        or wa.dim() != 1
        or wb.dim() != 1
        or not wa.is_contiguous()
        or not wb.is_contiguous()
    ):
        return None
    d = int(a.shape[-1])
    if d < 1 or d > 8192 or wa.numel() != d or wb.numel() != d:
        return None
    fa = _flatten_uniform_rows(a)
    fb = _flatten_uniform_rows(b)
    if fa is None or fb is None:
        return None
    n = int(fa.shape[0])
    out = torch.empty((n, 2 * d), dtype=a.dtype, device=a.device)
    if n > 0:
        _launch_dfly_dual_rmsnorm_cat_strided(fa, wa, fb, wb, out, eps)
    return out.view(*a.shape[:-1], 2 * d)


def _launch_dfly_gated_residual_add(
    a_2d: torch.Tensor,
    gate: torch.Tensor,
    fused_2d: torch.Tensor,
    out_2d: torch.Tensor,
):
    if not _HAS_TRITON:
        raise RuntimeError("HY4_DFLY_KERNEL_TRITON: triton unavailable")
    n = int(a_2d.shape[0])
    d = int(a_2d.shape[1])
    block_d = _next_pow2(d)
    _dfly_gated_residual_add_kernel[(n,)](
        a_2d,
        gate,
        fused_2d,
        out_2d,
        int(a_2d.stride(0)),
        D=d,
        BLOCK_D=block_d,
        GATE_BF16=gate.dtype == torch.bfloat16,
        num_warps=_num_warps_for_d(block_d),
        enable_fp_fusion=False,
    )


def dfly_gated_residual_add(
    anchors: torch.Tensor,
    gate: torch.Tensor,
    fused: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Fused ``anchors + gate * fused`` for bf16 CUDA tensors (returns None on
    gate miss, e.g. fp32 gate promotion where eager returns fp32)."""
    if not _HAS_TRITON or torch.is_grad_enabled() or torch.version.hip is not None:
        return None
    if (
        not anchors.is_cuda
        or not gate.is_cuda
        or not fused.is_cuda
        or anchors.device != gate.device
        or anchors.device != fused.device
        or anchors.dtype != torch.bfloat16
        or fused.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or anchors.shape != fused.shape
        or anchors.stride(-1) != 1
        or not fused.is_contiguous()
        or gate.dim() != 1
        or not gate.is_contiguous()
    ):
        return None
    d = int(anchors.shape[-1])
    if d < 1 or d > 8192 or gate.numel() != d:
        return None
    fa = _flatten_uniform_rows(anchors)
    if fa is None:
        return None
    n = int(fa.shape[0])
    out = torch.empty((n, d), dtype=torch.bfloat16, device=anchors.device)
    if n > 0:
        _launch_dfly_gated_residual_add(fa, gate, fused.view(n, d), out)
    return out.view(*anchors.shape)


def _launch_dfly_slot0_add_rmsnorm_ue8m0(
    emb_2d: torch.Tensor,
    fused_2d: torch.Tensor,
    gate: torch.Tensor,
    ln_w: torch.Tensor,
    hidden_out_2d: torch.Tensor,
    norm_out_2d: torch.Tensor,
    q_fp8: torch.Tensor,
    q_s_raw: torch.Tensor,
    *,
    q_width: int,
    aligned_m: int,
    eps: float,
    quant_ue8m0: bool,
    inplace: bool,
):
    if not _HAS_TRITON:
        raise RuntimeError("HY4_DFLY_KERNEL_TRITON: triton unavailable")
    n = int(emb_2d.shape[0])
    d = int(emb_2d.shape[1])
    block_d = _next_pow2(d)
    _dfly_slot0_add_rmsnorm_ue8m0_kernel[(n,)](
        emb_2d,
        fused_2d,
        gate,
        ln_w,
        hidden_out_2d,
        norm_out_2d,
        q_fp8,
        q_s_raw,
        q_width,
        aligned_m,
        eps,
        D=d,
        BLOCK_D=block_d,
        GATE_BF16=gate.dtype == torch.bfloat16,
        QUANT_UE8M0=quant_ue8m0,
        INPLACE=inplace,
        num_warps=_num_warps_for_d(block_d),
        enable_fp_fusion=False,
    )


def dfly_slot0_add_rmsnorm_ue8m0(
    embeddings: torch.Tensor,
    fused_delta: torch.Tensor,
    gate: torch.Tensor,
    ln_weight: torch.Tensor,
    eps: float,
    *,
    return_fp8_ue8m0: bool = False,
    inplace: bool = False,
):
    """Fused slot-0 update (``embeddings[:, 0] += gate * fused_delta``) +
    layer-0 ``input_ln`` RMSNorm (+ optional UE8M0 FP8 quant) in ONE launch.

    Returns ``(hidden [B, Q, D], norm_bf16 [B, Q, D], q_fp8_or_None, q_s_or_None)``
    or ``None`` on gate miss."""
    if not _HAS_TRITON or torch.is_grad_enabled() or torch.version.hip is not None:
        return None
    if (
        not embeddings.is_cuda
        or not fused_delta.is_cuda
        or not gate.is_cuda
        or not ln_weight.is_cuda
        or embeddings.device != fused_delta.device
        or embeddings.device != gate.device
        or embeddings.device != ln_weight.device
        or embeddings.dtype != torch.bfloat16
        or fused_delta.dtype != torch.bfloat16
        or gate.dtype not in (torch.bfloat16, torch.float32)
        or ln_weight.dtype not in (torch.bfloat16, torch.float32)
        or embeddings.dim() != 3
        or fused_delta.dim() != 2
        or not embeddings.is_contiguous()
        or not fused_delta.is_contiguous()
        or gate.dim() != 1
        or not gate.is_contiguous()
        or ln_weight.dim() != 1
        or not ln_weight.is_contiguous()
    ):
        return None
    B, Q, D = (
        int(embeddings.shape[0]),
        int(embeddings.shape[1]),
        int(embeddings.shape[2]),
    )
    if (
        B <= 0
        or Q <= 0
        or D < 1
        or D > 8192
        or tuple(fused_delta.shape) != (B, D)
        or gate.numel() != D
        or ln_weight.numel() != D
    ):
        return None
    quant = bool(return_fp8_ue8m0 and (D % 512) == 0)
    n = B * Q
    emb_2d = embeddings.view(n, D)
    hidden_out_2d = emb_2d if inplace else torch.empty_like(emb_2d)
    norm_out_2d = torch.empty_like(emb_2d)
    if quant:
        aligned_m = ((n + 3) // 4) * 4
        q_fp8 = torch.empty((n, D), dtype=torch.float8_e4m3fn, device=embeddings.device)
        q_s_raw = torch.empty(
            (D // 512, aligned_m), dtype=torch.int32, device=embeddings.device
        )
        _launch_dfly_slot0_add_rmsnorm_ue8m0(
            emb_2d,
            fused_delta,
            gate,
            ln_weight,
            hidden_out_2d,
            norm_out_2d,
            q_fp8,
            q_s_raw,
            q_width=Q,
            aligned_m=aligned_m,
            eps=eps,
            quant_ue8m0=True,
            inplace=inplace,
        )
        return (
            hidden_out_2d.view(B, Q, D),
            norm_out_2d.view(B, Q, D),
            q_fp8,
            q_s_raw.transpose(0, 1)[:n, :],
        )
    _launch_dfly_slot0_add_rmsnorm_ue8m0(
        emb_2d,
        fused_delta,
        gate,
        ln_weight,
        hidden_out_2d,
        norm_out_2d,
        norm_out_2d,
        norm_out_2d,
        q_width=Q,
        aligned_m=1,
        eps=eps,
        quant_ue8m0=False,
        inplace=inplace,
    )
    return hidden_out_2d.view(B, Q, D), norm_out_2d.view(B, Q, D), None, None


def _launch_dfly_norm_add_rmsnorm_ue8m0(
    hidden_2d: torch.Tensor,
    o_2d: torch.Tensor,
    post_norm: torch.Tensor,
    post_ln: torch.Tensor,
    sum_2d: torch.Tensor,
    norm_2d: torch.Tensor,
    q_fp8: torch.Tensor,
    q_s_raw: torch.Tensor,
    *,
    aligned_m: int,
    eps: float,
    quant_ue8m0: bool,
    out_bf16: bool,
):
    if not _HAS_TRITON:
        raise RuntimeError("HY4_DFLY_KERNEL_TRITON: triton unavailable")
    n = int(hidden_2d.shape[0])
    d = int(hidden_2d.shape[1])
    block_d = _next_pow2(d)
    _dfly_norm_add_rmsnorm_ue8m0_kernel[(n,)](
        hidden_2d,
        o_2d,
        post_norm,
        post_ln,
        sum_2d,
        norm_2d,
        q_fp8,
        q_s_raw,
        eps,
        aligned_m,
        D=d,
        BLOCK_D=block_d,
        QUANT_UE8M0=quant_ue8m0,
        OUT_BF16=out_bf16,
        num_warps=_num_warps_for_d(block_d),
    )


def dfly_norm_add_rmsnorm_ue8m0(
    hidden: torch.Tensor,
    o_out: torch.Tensor,
    post_norm: torch.Tensor,
    post_ln: torch.Tensor,
    eps: float,
    *,
    return_fp8_ue8m0: bool = False,
    return_bf16: bool = True,
    inplace: bool = False,
):
    """Fused ``post_proj_norm(o_out)`` + ``sum = hidden + attn_out`` +
    ``post_ln(sum)`` (+ optional UE8M0 FP8 quant) in ONE launch.

    When ``inplace=True``, updates ``hidden`` in-place (each program reads and
    overwrites its own disjoint row) to eliminate per-layer residual buffers.
    Returns ``(sum_out, norm_bf16_or_None, q_fp8_or_None, q_s_or_None)`` or
    ``None`` on gate miss."""
    if not _HAS_TRITON or torch.is_grad_enabled() or torch.version.hip is not None:
        return None
    if (
        not hidden.is_cuda
        or not o_out.is_cuda
        or not post_norm.is_cuda
        or not post_ln.is_cuda
        or hidden.device != o_out.device
        or hidden.device != post_norm.device
        or hidden.device != post_ln.device
        or hidden.dtype != torch.bfloat16
        or o_out.dtype != torch.bfloat16
        or hidden.shape != o_out.shape
        or hidden.dim() < 2
        or not hidden.is_contiguous()
        or not o_out.is_contiguous()
        or post_norm.dim() != 1
        or post_ln.dim() != 1
        or not post_norm.is_contiguous()
        or not post_ln.is_contiguous()
    ):
        return None
    d = int(hidden.shape[-1])
    if d < 1 or d > 8192 or post_norm.numel() != d or post_ln.numel() != d:
        return None
    h2d = hidden.view(-1, d)
    o2d = o_out.view(-1, d)
    n = int(h2d.shape[0])
    if n == 0:
        return None
    quant = bool(return_fp8_ue8m0 and (d % 512) == 0)
    sum_out = h2d if inplace else torch.empty_like(h2d)
    if quant:
        aligned_m = ((n + 3) // 4) * 4
        norm_out = torch.empty_like(h2d) if return_bf16 else sum_out
        q_fp8 = torch.empty((n, d), dtype=torch.float8_e4m3fn, device=hidden.device)
        q_s_raw = torch.empty(
            (d // 512, aligned_m), dtype=torch.int32, device=hidden.device
        )
        _launch_dfly_norm_add_rmsnorm_ue8m0(
            h2d,
            o2d,
            post_norm,
            post_ln,
            sum_out,
            norm_out,
            q_fp8,
            q_s_raw,
            aligned_m=aligned_m,
            eps=eps,
            quant_ue8m0=True,
            out_bf16=return_bf16,
        )
        return (
            sum_out.view(hidden.shape),
            norm_out.view(hidden.shape) if return_bf16 else None,
            q_fp8,
            q_s_raw.transpose(0, 1)[:n, :],
        )
    norm_out = torch.empty_like(h2d)
    _launch_dfly_norm_add_rmsnorm_ue8m0(
        h2d,
        o2d,
        post_norm,
        post_ln,
        sum_out,
        norm_out,
        norm_out,
        norm_out,
        aligned_m=1,
        eps=eps,
        quant_ue8m0=False,
        out_bf16=True,
    )
    return sum_out.view(hidden.shape), norm_out.view(hidden.shape), None, None


def _launch_dfly_cos_sin_from_inputs(
    src: torch.Tensor,
    inv: torch.Tensor,
    plane_ids: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    q_width: int,
    rope_dim: int,
    pos_mode: int,
):
    if not _HAS_TRITON:
        raise RuntimeError("HY4_DFLY_KERNEL_TRITON: triton unavailable")
    t = int(cos.shape[0]) * int(cos.shape[1])
    block_r = _next_pow2(max(rope_dim // 2, 16))
    _dfly_cos_sin_from_inputs_kernel[(t,)](
        src,
        inv,
        plane_ids,
        cos,
        sin,
        q_width,
        R=rope_dim,
        BLOCK_R=block_r,
        POS_MODE=pos_mode,
        num_warps=2,
    )


def dfly_cos_sin_from_inputs(
    combo: Optional[torch.Tensor],
    bases: torch.Tensor,
    batch: int,
    q_width: int,
    inv: torch.Tensor,
    plane_ids: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Compute duplicated-halves ``(cos, sin) [B, Q, R]`` fp32 directly from
    raw ``combo_position_ids`` (int32/int64) or ``bases [B]`` (``base + q``)
    in ONE Triton launch. Returns ``None`` on gate miss (caller falls back to
    ``_resolve_positions`` + ``rope.cos_sin``)."""
    if not _HAS_TRITON or torch.is_grad_enabled() or torch.version.hip is not None:
        return None
    if (
        batch <= 0
        or q_width <= 0
        or not inv.is_cuda
        or inv.dtype != torch.float32
        or inv.dim() != 1
        or not inv.is_contiguous()
        or not plane_ids.is_cuda
        or plane_ids.device != inv.device
        or plane_ids.dtype != torch.int8
        or plane_ids.numel() != inv.numel()
        or not plane_ids.is_contiguous()
    ):
        return None
    rope_dim = int(inv.numel()) * 2
    if rope_dim <= 0 or rope_dim > 512:
        return None
    dev = inv.device
    if combo is not None and torch.is_tensor(combo) and combo.numel() > 0:
        if (
            not combo.is_cuda
            or combo.device != dev
            or combo.dtype not in (torch.int32, torch.int64)
            or not combo.is_contiguous()
        ):
            return None
        if combo.dim() == 1 and combo.numel() == 3 * batch * q_width:
            src, pos_mode = combo, 2
        elif combo.dim() == 1 and combo.numel() == batch * q_width:
            src, pos_mode = combo, 1
        elif combo.dim() == 2 and tuple(combo.shape) == (batch, q_width):
            src, pos_mode = combo.view(-1), 1
        elif combo.dim() == 3 and tuple(combo.shape) == (batch, q_width, 3):
            src, pos_mode = combo.view(-1), 2
        else:
            return None
    else:
        if (
            not torch.is_tensor(bases)
            or not bases.is_cuda
            or bases.device != dev
            or bases.dtype not in (torch.int32, torch.int64)
        ):
            return None
        b_1d = bases.reshape(-1)
        if b_1d.shape[0] < batch or not b_1d.is_contiguous():
            return None
        src, pos_mode = b_1d, 0
    cos = torch.empty((batch, q_width, rope_dim), dtype=torch.float32, device=dev)
    sin = torch.empty((batch, q_width, rope_dim), dtype=torch.float32, device=dev)
    _launch_dfly_cos_sin_from_inputs(
        src,
        inv,
        plane_ids,
        cos,
        sin,
        q_width=q_width,
        rope_dim=rope_dim,
        pos_mode=pos_mode,
    )
    return cos, sin


def _launch_dfly_propose_preamble(
    ids_1d: torch.Tensor,
    embed: torch.Tensor,
    bases_1d: torch.Tensor,
    table: torch.Tensor,
    flags: torch.Tensor,
    pools,
    enorm: torch.Tensor,
    hnorm: torch.Tensor,
    pos_src: torch.Tensor,
    inv: torch.Tensor,
    plane_ids: torch.Tensor,
    emb_out_2d: torch.Tensor,
    combined: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    starts_out: torch.Tensor,
    ends_out: torch.Tensor,
    *,
    batch: int,
    q_width: int,
    dim: int,
    shard_elems: int,
    seq: int,
    row_stride: int,
    n_blocks: int,
    eps: float,
    rope_dim: int,
    pos_mode: int,
    validate: bool,
):
    if not _HAS_TRITON:
        raise RuntimeError("HY4_DFLY_KERNEL_TRITON: triton unavailable")
    n_layers = len(pools)
    p = list(pools) + [pools[0]] * (8 - n_layers)
    block_d = _next_pow2(dim)
    block_r = _next_pow2(max(rope_dim // 2, 16))
    _dfly_propose_preamble_kernel[(batch, q_width + 1)](
        ids_1d,
        embed,
        bases_1d,
        table,
        flags,
        p[0],
        p[1],
        p[2],
        p[3],
        p[4],
        p[5],
        p[6],
        p[7],
        enorm,
        hnorm,
        pos_src,
        inv,
        plane_ids,
        emb_out_2d,
        combined,
        cos,
        sin,
        starts_out,
        ends_out,
        q_width,
        int(embed.stride(0)),
        int(embed.shape[0]),
        int(table.shape[1]),
        n_blocks,
        eps,
        DIM=dim,
        SHARD=shard_elems,
        SEQ=seq,
        ROW=row_stride,
        N_LAYERS=n_layers,
        R=rope_dim,
        POS_MODE=pos_mode,
        VALIDATE=validate,
        BLOCK_D=block_d,
        BLOCK_R=block_r,
        num_warps=_num_warps_for_d(block_d),
    )


def dfly_propose_preamble(
    *,
    ids_2d: torch.Tensor,
    embed: torch.Tensor,
    bases: torch.Tensor,
    table: torch.Tensor,
    pools,
    enorm: torch.Tensor,
    hnorm: torch.Tensor,
    eps: float,
    combo: Optional[torch.Tensor],
    inv: torch.Tensor,
    plane_ids: torch.Tensor,
    shard_elems: int,
    seq: int,
    row_stride: int,
    n_blocks: int,
    validate: bool = True,
):
    """Mega-fused DFLY propose preamble (4 Triton kernels -> 1 launch):
    clamps & gathers ``embeddings [B, Q, D]``, reads ``<=8`` sharded anchor
    pools directly in registers, computes ``combined [B, 2*D] =
    cat(rmsnorm(embeddings[:,0], enorm), rmsnorm(anchor, hnorm))``, emits
    ``(cos, sin) [B, Q, R]`` fp32 from raw ``combo`` or ``bases``, and outputs
    ``(starts_i64, ends_i64) [B]`` int64.

    Returns ``(embeddings, combined, (cos, sin), starts_i64, ends_i64)`` on
    hit, or ``None`` on gate miss."""
    if not _HAS_TRITON or torch.is_grad_enabled() or torch.version.hip is not None:
        return None
    if (
        not ids_2d.is_cuda
        or not embed.is_cuda
        or not bases.is_cuda
        or not table.is_cuda
        or not enorm.is_cuda
        or not hnorm.is_cuda
        or not inv.is_cuda
        or not plane_ids.is_cuda
        or ids_2d.dim() != 2
        or not ids_2d.is_contiguous()
        or ids_2d.dtype not in (torch.int32, torch.int64)
        or embed.dim() != 2
        or embed.dtype != torch.bfloat16
        or embed.stride(1) != 1
        or embed.shape[0] <= 0
        or bases.dtype not in (torch.int32, torch.int64)
        or table.dim() != 2
        or table.dtype != torch.int32
        or not table.is_contiguous()
        or not pools
        or len(pools) > 8
        or shard_elems <= 0
        or enorm.dim() != 1
        or not enorm.is_contiguous()
        or enorm.dtype not in (torch.bfloat16, torch.float32)
        or hnorm.dim() != 1
        or not hnorm.is_contiguous()
        or hnorm.dtype not in (torch.bfloat16, torch.float32)
        or inv.dim() != 1
        or inv.dtype != torch.float32
        or not inv.is_contiguous()
        or plane_ids.dim() != 1
        or plane_ids.dtype != torch.int8
        or not plane_ids.is_contiguous()
        or plane_ids.numel() != inv.numel()
    ):
        return None
    batch, q_width = int(ids_2d.shape[0]), int(ids_2d.shape[1])
    dim = int(embed.shape[1])
    rope_dim = int(inv.numel()) * 2
    if (
        batch <= 0
        or q_width <= 0
        or dim < 1
        or dim > 8192
        or len(pools) * shard_elems < dim
        or enorm.numel() != dim
        or hnorm.numel() != dim
        or rope_dim <= 0
        or rope_dim > 512
        or table.shape[0] < batch
        or table.shape[1] <= 0
    ):
        return None
    dev = embed.device
    bases_1d = bases.reshape(-1)
    if (
        bases_1d.shape[0] < batch
        or not bases_1d.is_contiguous()
        or ids_2d.device != dev
        or bases_1d.device != dev
        or table.device != dev
        or enorm.device != dev
        or hnorm.device != dev
        or inv.device != dev
        or plane_ids.device != dev
    ):
        return None
    for p in pools:
        if not p.is_cuda or p.device != dev or p.dtype != torch.bfloat16:
            return None

    if combo is not None and torch.is_tensor(combo) and combo.numel() > 0:
        if (
            not combo.is_cuda
            or combo.device != dev
            or combo.dtype not in (torch.int32, torch.int64)
            or not combo.is_contiguous()
        ):
            return None
        if combo.dim() == 1 and combo.numel() == 3 * batch * q_width:
            pos_src, pos_mode = combo, 2
        elif combo.dim() == 1 and combo.numel() == batch * q_width:
            pos_src, pos_mode = combo, 1
        elif combo.dim() == 2 and tuple(combo.shape) == (batch, q_width):
            pos_src, pos_mode = combo.view(-1), 1
        elif combo.dim() == 3 and tuple(combo.shape) == (batch, q_width, 3):
            pos_src, pos_mode = combo.view(-1), 2
        else:
            return None
    else:
        pos_src, pos_mode = bases_1d, 0

    embeddings = torch.empty((batch, q_width, dim), dtype=torch.bfloat16, device=dev)
    combined = torch.empty((batch, 2 * dim), dtype=torch.bfloat16, device=dev)
    cos = torch.empty((batch, q_width, rope_dim), dtype=torch.float32, device=dev)
    sin = torch.empty((batch, q_width, rope_dim), dtype=torch.float32, device=dev)
    starts_out = torch.empty((batch,), dtype=torch.int64, device=dev)
    ends_out = torch.empty((batch,), dtype=torch.int64, device=dev)
    flags = torch.zeros(batch, dtype=torch.int32, device=dev) if validate else table

    _launch_dfly_propose_preamble(
        ids_2d.view(-1),
        embed,
        bases_1d,
        table,
        flags,
        pools,
        enorm,
        hnorm,
        pos_src,
        inv,
        plane_ids,
        embeddings.view(batch * q_width, dim),
        combined,
        cos,
        sin,
        starts_out,
        ends_out,
        batch=batch,
        q_width=q_width,
        dim=dim,
        shard_elems=shard_elems,
        seq=seq,
        row_stride=row_stride,
        n_blocks=n_blocks,
        eps=eps,
        rope_dim=rope_dim,
        pos_mode=pos_mode,
        validate=validate,
    )
    if validate and bool(flags.any()):
        raise RuntimeError(
            f"HY4_PAGED_BLOCK_ID: tag=dfly_anchor: invalid block id in "
            f"anchor shard read (pool [0, {n_blocks}))"
        )
    return embeddings, combined, (cos, sin), starts_out, ends_out


# ---------------------------------------------------------------------------
# Target -> Draft Top-K Indexer Snapshot Bus & Device Ring Buffer (zero host sync)
# ---------------------------------------------------------------------------

_TOPK_RING_CAP = 8192
_TOPK_BUS_MAX_VERIFY_S = 16
_TARGET_TOPK_BUSES: Dict[int, "_TargetTopkBus"] = {}


if _HAS_TRITON:

    @triton.jit
    def _build_inv_page_base_kernel(
        table_ptr,  # int32 [B, TABLE_WIDTH]
        ends_ptr,  # int64 [B]
        inv_page_ptr,  # int32 [B, INV_STRIDE]
        TABLE_WIDTH,
        N_BLOCKS,
        SEQ: tl.constexpr,
        INV_STRIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Map ``inv_page[b, bid] = page * SEQ`` for all live pages ``page * SEQ < ends[b]``."""
        b = tl.program_id(0).to(tl.int64)
        end = tl.maximum(tl.load(ends_ptr + b).to(tl.int64), 0)
        page0 = tl.program_id(1).to(tl.int64) * BLOCK
        offs = page0 + tl.arange(0, BLOCK)
        page_base = offs * SEQ
        ok = (offs < TABLE_WIDTH) & (page_base < end)
        bid = tl.load(table_ptr + b * TABLE_WIDTH + offs, mask=ok, other=-1).to(
            tl.int64
        )
        valid = ok & (bid >= 0) & (bid < N_BLOCKS)
        tl.store(
            inv_page_ptr + b * INV_STRIDE + bid,
            page_base.to(tl.int32),
            mask=valid,
        )

    @triton.jit
    def _translate_target_topk_kernel(
        src_ptr,  # int32 [ROW_STRIDE_IN, W_IN]
        src_len_ptr,  # int32 [ROW_STRIDE_IN] (unused if not HAS_LEN)
        inv_page_ptr,  # int32 [B, INV_STRIDE] (unused if not IS_PHYS)
        ends_ptr,  # int64 [B]
        out_topk_ptr,  # int32 [PEND_B, PEND_S, TOPK]
        out_mode_ptr,  # int8 [PEND_B, PEND_S]
        W_IN,
        ROW_S,
        ROW_OFFSET,
        STRIDE_SLOTS,
        N_BLOCKS,
        PEND_S,
        SEQ: tl.constexpr,
        INV_STRIDE: tl.constexpr,
        TOPK: tl.constexpr,
        IS_PHYS: tl.constexpr,
        HAS_LEN: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Translate Target top-k indices (physical hy_kv slots or logical positions)
        into normalized logical positions ``[0, ends[b])`` padded with ``-1``."""
        b = tl.program_id(0).to(tl.int64)
        q = tl.program_id(1).to(tl.int64)
        src_row = b * ROW_S + ROW_OFFSET + q
        end = tl.maximum(tl.load(ends_ptr + b).to(tl.int64), 0)
        row_len = (
            tl.load(src_len_ptr + src_row).to(tl.int64)
            if HAS_LEN
            else tl.full((), 0, dtype=tl.int64) + W_IN
        )
        valid_limit = tl.minimum(tl.full((), 0, dtype=tl.int64) + W_IN, row_len)
        dst_base = out_topk_ptr + (b * PEND_S + q) * TOPK
        for k0 in range(0, TOPK, BLOCK):
            offs = k0 + tl.arange(0, BLOCK)
            k_mask = offs < TOPK
            in_mask = k_mask & (offs < valid_limit)
            raw = tl.load(src_ptr + src_row * W_IN + offs, mask=in_mask, other=-1).to(
                tl.int64
            )
            if IS_PHYS:
                raw_nonneg = in_mask & (raw >= 0)
                bid = raw // STRIDE_SLOTS
                in_page = raw - bid * STRIDE_SLOTS
                bid_ok = raw_nonneg & (bid >= 0) & (bid < N_BLOCKS) & (in_page < SEQ)
                safe_bid = tl.where(bid_ok, bid, 0)
                page_base = tl.load(
                    inv_page_ptr + b * INV_STRIDE + safe_bid, mask=bid_ok, other=-1
                ).to(tl.int64)
                pos = page_base + in_page
                ok = bid_ok & (page_base >= 0) & (pos < end)
                val = tl.where(ok, pos, -1).to(tl.int32)
            else:
                ok = in_mask & (raw >= 0) & (raw < end)
                val = tl.where(ok, raw, -1).to(tl.int32)
            tl.store(dst_base + offs, val, mask=k_mask)
        tl.store(out_mode_ptr + b * PEND_S + q, tl.cast(1, tl.int8))

    @triton.jit
    def _commit_target_topk_ring_kernel(
        starts_ptr,  # int64/int32 [B]
        idx_table_ptr,  # int32 [B, TABLE_WIDTH]
        pending_valid_ptr,  # int32 [1]
        pending_q_len_ptr,  # int32 [1]
        pending_starts_ptr,  # int64 [PEND_B]
        pending_mode_ptr,  # int8 [P, PEND_B, PEND_S]
        pending_topk_ptr,  # int32 [P, PEND_B, PEND_S, TOPK]
        ring_cursor_ptr,  # int32 [1]
        slot_to_entry_ptr,  # int32 [MAX_SLOTS]
        entry_stamp_ptr,  # int64 [RING_CAP]
        entry_valid_ptr,  # int8 [RING_CAP]
        entry_mode_ptr,  # int8 [RING_CAP, P]
        ring_data_ptr,  # int32 [RING_CAP, P, TOPK]
        TABLE_WIDTH,
        N_BLOCKS,
        MAX_SLOTS,
        PEND_B,
        PEND_S,
        PEND_BS_STRIDE,
        HAS_PENDING: tl.constexpr,
        WIDTH: tl.constexpr,
        SEQ: tl.constexpr,
        P: tl.constexpr,
        TOPK: tl.constexpr,
        RING_MASK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Commit Target's pending top-k planes into the persistent device ring keyed
        by Draft's ``dfly_anchor`` physical slot (or invalidate if no Target pending).
        """
        row_id = tl.program_id(0).to(tl.int64)
        b = row_id // WIDTH
        w = row_id - b * WIDTH
        pos = tl.load(starts_ptr + b).to(tl.int64) + w
        if pos < 0:
            return
        page = (pos // SEQ).to(tl.int32)
        in_page = pos - (pos // SEQ) * SEQ
        if page >= TABLE_WIDTH:
            return
        bid = tl.load(idx_table_ptr + b * TABLE_WIDTH + page).to(tl.int64)
        if (bid < 0) | (bid >= N_BLOCKS):
            return
        anchor_phys = bid * SEQ + in_page
        if (anchor_phys < 0) | (anchor_phys >= MAX_SLOTS):
            return

        if not HAS_PENDING:
            tl.store(slot_to_entry_ptr + anchor_phys, -1)
            return

        p_valid = tl.load(pending_valid_ptr)
        if (p_valid == 0) | (b >= PEND_B):
            tl.store(slot_to_entry_ptr + anchor_phys, -1)
            return

        p_q_len = tl.load(pending_q_len_ptr).to(tl.int64)
        p_start = tl.load(pending_starts_ptr + b).to(tl.int64)
        q = pos - p_start
        if (q < 0) | (q >= p_q_len) | (q >= PEND_S):
            tl.store(slot_to_entry_ptr + anchor_phys, -1)
            return

        cur_cursor = tl.load(ring_cursor_ptr).to(tl.int64)
        e = ((cur_cursor + row_id) & RING_MASK).to(tl.int32)
        e64 = e.to(tl.int64)
        p_bs_stride = tl.full((), 0, dtype=tl.int64) + PEND_BS_STRIDE
        bq_off = b * PEND_S + q
        for p in tl.static_range(P):
            m = tl.load(pending_mode_ptr + p * p_bs_stride + bq_off)
            tl.store(entry_mode_ptr + e64 * P + p, m)
            if m == 1:
                src_p = pending_topk_ptr + (p * p_bs_stride + bq_off) * TOPK
                dst_p = ring_data_ptr + (e64 * P + p) * TOPK
                for k0 in range(0, TOPK, BLOCK):
                    offs = k0 + tl.arange(0, BLOCK)
                    mask = offs < TOPK
                    val = tl.load(src_p + offs, mask=mask, other=-1)
                    tl.store(dst_p + offs, val, mask=mask)
        stamp = (anchor_phys << 32) | (pos & 0xFFFFFFFF)
        tl.store(entry_stamp_ptr + e64, stamp)
        tl.store(entry_valid_ptr + e64, tl.cast(1, tl.int8))
        tl.store(slot_to_entry_ptr + anchor_phys, e)

    @triton.jit
    def _lookup_dfly_history_snapshots_kernel(
        bases_ptr,  # int64 [B]
        idx_table_ptr,  # int32 [B, TABLE_WIDTH]
        slot_to_entry_ptr,  # int32 [MAX_SLOTS]
        entry_stamp_ptr,  # int64 [RING_CAP]
        entry_valid_ptr,  # int8 [RING_CAP]
        entry_mode_ptr,  # int8 [RING_CAP, P]
        ring_data_ptr,  # int32 [RING_CAP, P, TOPK]
        out_ptr,  # int32 [P, B, TOPK]
        B,
        TABLE_WIDTH,
        N_BLOCKS,
        MAX_SLOTS,
        SEQ: tl.constexpr,
        P: tl.constexpr,
        TOPK: tl.constexpr,
        RING_CAP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fetch committed Target top-k snapshots ``[P, B, TOPK]`` keyed by ``bases[b] - 1``.
        Writes ``-2`` (dense shortcut) when ``anchor_pos <= 0`` or Target used dense,
        or ``-3`` (ring miss fallback to recent-K) when no valid snapshot exists."""
        b = tl.program_id(0).to(tl.int64)
        p = tl.program_id(1).to(tl.int64)
        base = tl.load(bases_ptr + b).to(tl.int64)
        anchor_pos = base - 1
        dst_base = out_ptr + (p * B + b) * TOPK

        hit = tl.full((), False, dtype=tl.int1)
        e64 = tl.full((), 0, dtype=tl.int64)
        m = tl.cast(0, tl.int8)
        if anchor_pos > 0:
            page = (anchor_pos // SEQ).to(tl.int32)
            in_page = anchor_pos - (anchor_pos // SEQ) * SEQ
            if page < TABLE_WIDTH:
                bid = tl.load(idx_table_ptr + b * TABLE_WIDTH + page).to(tl.int64)
                if (bid >= 0) & (bid < N_BLOCKS):
                    anchor_phys = bid * SEQ + in_page
                    if (anchor_phys >= 0) & (anchor_phys < MAX_SLOTS):
                        e = tl.load(slot_to_entry_ptr + anchor_phys)
                        if (e >= 0) & (e < RING_CAP):
                            e64 = e.to(tl.int64)
                            ev = tl.load(entry_valid_ptr + e64)
                            if ev != 0:
                                expected = (anchor_phys << 32) | (
                                    anchor_pos & 0xFFFFFFFF
                                )
                                actual = tl.load(entry_stamp_ptr + e64)
                                if actual == expected:
                                    m = tl.load(entry_mode_ptr + e64 * P + p)
                                    if (m == 1) | (m == 2):
                                        hit = tl.full((), True, dtype=tl.int1)

        if hit & (m == 1):
            src_base = ring_data_ptr + (e64 * P + p) * TOPK
            for k0 in range(0, TOPK, BLOCK):
                offs = k0 + tl.arange(0, BLOCK)
                mask = offs < TOPK
                val = tl.load(src_base + offs, mask=mask, other=-1)
                tl.store(dst_base + offs, val, mask=mask)
        else:
            sentinel = tl.where((anchor_pos <= 0) | (hit & (m == 2)), -2, -3)
            for k0 in range(0, TOPK, BLOCK):
                offs = k0 + tl.arange(0, BLOCK)
                mask = offs < TOPK
                val = tl.where(offs == 0, sentinel, -1).to(tl.int32)
                tl.store(dst_base + offs, val, mask=mask)


@dataclass
class _TargetTopkBus:
    device: torch.device
    producers: Tuple[int, ...]
    producer_to_plane: Dict[int, int]
    topk: int
    active: bool
    max_b: int
    max_s: int
    max_n_blocks: int
    pending_valid_dev: torch.Tensor
    pending_q_len_dev: torch.Tensor
    pending_starts: torch.Tensor
    pending_ends: torch.Tensor
    pending_mode: torch.Tensor
    pending_topk: torch.Tensor
    inv_page_base: torch.Tensor
    inv_built: bool = False
    frozen: bool = False


@dataclass
class DflyTopkRing:
    device: torch.device
    producers: Tuple[int, ...]
    topk: int
    ring_cap: int
    max_slots: int
    slot_to_entry: torch.Tensor
    entry_stamp: torch.Tensor
    entry_valid: torch.Tensor
    entry_mode: torch.Tensor
    ring_data: torch.Tensor
    cursor: torch.Tensor
    frozen: bool = False


def _alloc_bus_tensors(
    bus: _TargetTopkBus, max_b: int, max_s: int, max_n_blocks: int
) -> None:
    p = max(len(bus.producers), 1)
    dev = bus.device
    bus.max_b = int(max_b)
    bus.max_s = int(max_s)
    bus.max_n_blocks = int(max_n_blocks)
    bus.pending_starts = torch.zeros((bus.max_b,), dtype=torch.int64, device=dev)
    bus.pending_ends = torch.zeros((bus.max_b,), dtype=torch.int64, device=dev)
    bus.pending_mode = torch.zeros(
        (p, bus.max_b, bus.max_s), dtype=torch.int8, device=dev
    )
    bus.pending_topk = torch.full(
        (p, bus.max_b, bus.max_s, bus.topk), -1, dtype=torch.int32, device=dev
    )
    bus.inv_page_base = torch.full(
        (bus.max_b, bus.max_n_blocks), -1, dtype=torch.int32, device=dev
    )


def register_target_topk_producers(
    device,
    producers: Sequence[int],
    topk: int,
    *,
    active: bool = True,
    max_batch: int = 64,
    max_q_len: int = _TOPK_BUS_MAX_VERIFY_S,
    max_n_blocks: int = 16384,
) -> Optional[_TargetTopkBus]:
    """Register Target producer layers -> Draft top-k bus on a CUDA device."""
    if not _HAS_TRITON or torch.version.hip is not None:
        return None
    dev = _normalize_device(device)
    if dev.type != "cuda":
        return None
    prod_t = tuple(int(x) for x in producers)
    topk_i = max(int(topk), 1)
    max_b = max(int(max_batch), 1)
    max_s = max(int(max_q_len), 1)
    max_nb = max(int(max_n_blocks), 1)
    idx = int(dev.index or 0)
    bus = _TARGET_TOPK_BUSES[idx] if idx in _TARGET_TOPK_BUSES else None
    if (
        bus is not None
        and bus.frozen
        and bus.producers == prod_t
        and bus.topk == topk_i
    ):
        if bus.max_b < max_b or bus.max_s < max_s or bus.max_n_blocks < max_nb:
            logging.warning(
                "[hy4_dfly] preserving frozen TargetTopkBus on %s instead of reallocating "
                "(requested producers=%s topk=%d max_b=%d max_s=%d max_nb=%d; "
                "frozen producers=%s topk=%d max_b=%d max_s=%d max_nb=%d)",
                dev,
                prod_t,
                topk_i,
                max_b,
                max_s,
                max_nb,
                bus.producers,
                bus.topk,
                bus.max_b,
                bus.max_s,
                bus.max_n_blocks,
            )
        bus.active = bool(active)
        if not torch.cuda.is_current_stream_capturing():
            bus.pending_valid_dev.zero_()
        return bus
    if (
        bus is not None
        and bus.producers == prod_t
        and bus.topk == topk_i
        and bus.max_b >= max_b
        and bus.max_s >= max_s
        and bus.max_n_blocks >= max_nb
    ):
        bus.active = bool(active)
        bus.pending_valid_dev.zero_()
        return bus
    bus = _TargetTopkBus(
        device=dev,
        producers=prod_t,
        producer_to_plane={lid: i for i, lid in enumerate(prod_t)},
        topk=topk_i,
        active=bool(active),
        max_b=max_b,
        max_s=max_s,
        max_n_blocks=max_nb,
        pending_valid_dev=torch.zeros((1,), dtype=torch.int32, device=dev),
        pending_q_len_dev=torch.zeros((1,), dtype=torch.int32, device=dev),
        pending_starts=torch.empty(0, dtype=torch.int64, device=dev),
        pending_ends=torch.empty(0, dtype=torch.int64, device=dev),
        pending_mode=torch.empty(0, dtype=torch.int8, device=dev),
        pending_topk=torch.empty(0, dtype=torch.int32, device=dev),
        inv_page_base=torch.empty(0, dtype=torch.int32, device=dev),
    )
    _alloc_bus_tensors(bus, max_b, max_s, max_nb)
    _TARGET_TOPK_BUSES[idx] = bus
    return bus


def get_registered_target_topk_bus(device) -> Optional[_TargetTopkBus]:
    """Return the device's registered Target->Draft top-k bus if present."""
    if not _HAS_TRITON or torch.version.hip is not None:
        return None
    dev = _normalize_device(device)
    if dev.type != "cuda":
        return None
    idx = int(dev.index or 0)
    return _TARGET_TOPK_BUSES[idx] if idx in _TARGET_TOPK_BUSES else None


def clear_pending_target_topk(device) -> None:
    """Clear the device bus's pending flag without host sync."""
    bus = get_registered_target_topk_bus(device)
    if bus is not None:
        bus.pending_valid_dev.zero_()


def _ensure_bus_capacity(
    bus: _TargetTopkBus, batch: int, capture_s: int, n_blocks: int
) -> bool:
    if batch <= bus.max_b and capture_s <= bus.max_s and n_blocks <= bus.max_n_blocks:
        return True
    if bus.frozen or torch.cuda.is_current_stream_capturing():
        return False
    _alloc_bus_tensors(
        bus,
        max(bus.max_b, batch),
        max(bus.max_s, capture_s),
        max(bus.max_n_blocks, n_blocks),
    )
    return True


def begin_target_topk_step(
    bus: _TargetTopkBus,
    batch: int,
    q_len: int,
    ends: torch.Tensor,
    write_starts: torch.Tensor,
) -> Optional[Tuple[int, int, int]]:
    """Prepare the Target bus for capturing producer top-k snapshots in one step.

    Returns ``(batch, capture_s, row_select)`` or ``None`` if this forward should
    not publish (e.g. batched ``B > 1`` long prefill ``S > max_s``).
    """
    bus.pending_valid_dev.zero_()
    bus.inv_built = False
    if batch <= 0 or q_len <= 0 or not bus.producers:
        return None
    if q_len <= bus.max_s:
        capture_s = q_len
        row_select = -1
    elif batch == 1:
        capture_s = 1
        row_select = q_len - 1
    else:
        return None
    if not _ensure_bus_capacity(bus, batch, capture_s, bus.max_n_blocks):
        return None
    if torch.cuda.is_current_stream_capturing():
        bus.frozen = True
    starts_1d = write_starts.reshape(-1)[:batch].to(
        device=bus.device, dtype=torch.int64
    )
    ends_1d = ends.reshape(-1)[:batch].to(device=bus.device, dtype=torch.int64)
    if row_select >= 0:
        bus.pending_starts[:1].copy_(starts_1d + row_select)
    else:
        bus.pending_starts[:batch].copy_(starts_1d)
    bus.pending_ends[:batch].copy_(ends_1d)
    bus.pending_q_len_dev.fill_(capture_s)
    bus.pending_mode[:, :batch, :capture_s].zero_()
    return (batch, capture_s, row_select)


def record_target_topk_layer(
    bus: _TargetTopkBus,
    layer_id: int,
    record: Optional[tuple],
    batch: int,
    q_len: int,
    capture_s: int,
    row_select: int,
    *,
    table: Optional[torch.Tensor] = None,
    seq: int = 0,
    stride_slots: int = 0,
    n_blocks: int = 0,
) -> None:
    """Record one Target producer layer into ``bus`` right after its attention."""
    lid = int(layer_id)
    plane = bus.producer_to_plane[lid] if lid in bus.producer_to_plane else None
    if plane is None or record is None:
        return
    kind = record[0]
    if kind == "dense":
        if torch.cuda.is_current_stream_capturing():
            bus.frozen = True
        bus.pending_mode[plane, :batch, :capture_s].fill_(2)
        return
    idx_out = record[1]
    len_out = record[2] if len(record) > 2 else None
    if idx_out is None or not idx_out.is_cuda:
        return
    is_phys = kind == "phys"
    if is_phys:
        if table is None or seq <= 0 or stride_slots < seq or n_blocks <= 0:
            return
        if not _ensure_bus_capacity(bus, batch, capture_s, n_blocks):
            return
        if torch.cuda.is_current_stream_capturing():
            bus.frozen = True
        if not bus.inv_built:
            tbl_c = (
                table
                if table.dtype == torch.int32 and table.is_contiguous()
                else table.to(device=bus.device, dtype=torch.int32).contiguous()
            )
            bus.inv_page_base[:batch, :n_blocks].fill_(-1)
            t_width = int(tbl_c.shape[1])
            _build_inv_page_base_kernel[(batch, max(1, triton.cdiv(t_width, 256)))](
                tbl_c,
                bus.pending_ends,
                bus.inv_page_base,
                t_width,
                int(n_blocks),
                SEQ=int(seq),
                INV_STRIDE=bus.max_n_blocks,
                BLOCK=256,
                num_warps=4,
            )
            bus.inv_built = True

    if torch.cuda.is_current_stream_capturing():
        bus.frozen = True
    w_in = int(idx_out.shape[-1])
    if w_in <= 0 or idx_out.numel() != batch * q_len * w_in:
        return
    src_2d = idx_out.reshape(batch * q_len, w_in)
    if src_2d.dtype != torch.int32 or not src_2d.is_contiguous():
        src_2d = src_2d.to(device=bus.device, dtype=torch.int32).contiguous()
    has_len = (
        len_out is not None and len_out.is_cuda and len_out.numel() == batch * q_len
    )
    if has_len:
        len_1d = len_out.reshape(batch * q_len)
        if len_1d.dtype != torch.int32 or not len_1d.is_contiguous():
            len_1d = len_1d.to(device=bus.device, dtype=torch.int32).contiguous()
    else:
        len_1d = bus.pending_q_len_dev
    row_off = max(row_select, 0)
    _translate_target_topk_kernel[(batch, capture_s)](
        src_2d,
        len_1d,
        bus.inv_page_base,
        bus.pending_ends,
        bus.pending_topk[plane],
        bus.pending_mode[plane],
        w_in,
        q_len,
        row_off,
        max(int(stride_slots), 1),
        max(int(n_blocks), 1),
        bus.max_s,
        SEQ=max(int(seq), 1),
        INV_STRIDE=bus.max_n_blocks,
        TOPK=bus.topk,
        IS_PHYS=is_phys,
        HAS_LEN=has_len,
        BLOCK=512,
        num_warps=4,
    )


def finish_target_topk_step(bus: _TargetTopkBus) -> None:
    """Publish Target's pending top-k planes on device without host sync."""
    if torch.cuda.is_current_stream_capturing():
        bus.frozen = True
    bus.pending_valid_dev.fill_(1)


def create_dfly_topk_ring(
    device,
    producers: Sequence[int],
    topk: int,
    *,
    max_slots: int = 131072,
    ring_cap: int = _TOPK_RING_CAP,
) -> Optional[DflyTopkRing]:
    """Allocate persistent Draft ring buffers keyed by ``dfly_anchor`` slots."""
    if not _HAS_TRITON or torch.version.hip is not None:
        return None
    dev = _normalize_device(device)
    if dev.type != "cuda":
        return None
    prod_t = tuple(int(x) for x in producers)
    p = max(len(prod_t), 1)
    topk_i = max(int(topk), 1)
    cap = _next_pow2(max(int(ring_cap), 16))
    slots = max(int(max_slots), 1)
    return DflyTopkRing(
        device=dev,
        producers=prod_t,
        topk=topk_i,
        ring_cap=cap,
        max_slots=slots,
        slot_to_entry=torch.full((slots,), -1, dtype=torch.int32, device=dev),
        entry_stamp=torch.full((cap,), -1, dtype=torch.int64, device=dev),
        entry_valid=torch.zeros((cap,), dtype=torch.int8, device=dev),
        entry_mode=torch.zeros((cap, p), dtype=torch.int8, device=dev),
        ring_data=torch.full((cap, p, topk_i), -1, dtype=torch.int32, device=dev),
        cursor=torch.zeros((1,), dtype=torch.int32, device=dev),
    )


def _ensure_ring_slots(ring: DflyTopkRing, seq: int, n_blocks: int) -> bool:
    need = int(seq) * int(n_blocks)
    if need <= ring.max_slots:
        return True
    if ring.frozen or torch.cuda.is_current_stream_capturing():
        return False
    ring.max_slots = need
    ring.slot_to_entry = torch.full((need,), -1, dtype=torch.int32, device=ring.device)
    ring.entry_valid.zero_()
    return True


def commit_target_topk_to_ring(
    ring: DflyTopkRing,
    device,
    starts_t: torch.Tensor,
    width: int,
    idx_table: torch.Tensor,
    idx_seq: int,
    idx_n_blocks: int,
    *,
    clear_pending: bool = True,
) -> None:
    """Commit Target's pending top-k snapshots into ``ring`` (or invalidate slots)."""
    if width <= 0 or idx_seq <= 0 or idx_n_blocks <= 0:
        return
    starts_1d = starts_t.reshape(-1)
    batch = int(starts_1d.shape[0])
    if batch <= 0:
        return
    if not _ensure_ring_slots(ring, idx_seq, idx_n_blocks):
        if clear_pending:
            clear_pending_target_topk(device)
        return
    if (
        starts_1d.dtype not in (torch.int32, torch.int64)
        or not starts_1d.is_contiguous()
    ):
        starts_1d = starts_1d.to(device=ring.device, dtype=torch.int64).contiguous()
    tbl_c = (
        idx_table
        if idx_table.dtype == torch.int32 and idx_table.is_contiguous()
        else idx_table.to(device=ring.device, dtype=torch.int32).contiguous()
    )
    bus = get_registered_target_topk_bus(device)
    has_pending = (
        bus is not None
        and bus.producers == ring.producers
        and bus.topk == ring.topk
        and len(ring.producers) > 0
    )
    if has_pending:
        p_valid = bus.pending_valid_dev
        p_qlen = bus.pending_q_len_dev
        p_starts = bus.pending_starts
        p_mode = bus.pending_mode
        p_topk = bus.pending_topk
        pend_b = bus.max_b
        pend_s = bus.max_s
    else:
        p_valid = ring.cursor
        p_qlen = ring.cursor
        p_starts = ring.entry_stamp
        p_mode = ring.entry_valid
        p_topk = ring.cursor
        pend_b = 0
        pend_s = 1
    if torch.cuda.is_current_stream_capturing():
        ring.frozen = True
        if has_pending and bus is not None:
            bus.frozen = True
    p_cnt = max(len(ring.producers), 1)
    n_rows = batch * int(width)
    _commit_target_topk_ring_kernel[(n_rows,)](
        starts_1d,
        tbl_c,
        p_valid,
        p_qlen,
        p_starts,
        p_mode,
        p_topk,
        ring.cursor,
        ring.slot_to_entry,
        ring.entry_stamp,
        ring.entry_valid,
        ring.entry_mode,
        ring.ring_data,
        int(tbl_c.shape[1]),
        int(idx_n_blocks),
        ring.max_slots,
        pend_b,
        pend_s,
        pend_b * pend_s,
        HAS_PENDING=has_pending,
        WIDTH=int(width),
        SEQ=int(idx_seq),
        P=p_cnt,
        TOPK=ring.topk,
        RING_MASK=ring.ring_cap - 1,
        BLOCK=512,
        num_warps=4,
    )
    ring.cursor.add_(n_rows)
    if clear_pending and bus is not None:
        bus.pending_valid_dev.zero_()


def lookup_dfly_history_snapshots(
    ring: DflyTopkRing,
    device,
    bases: torch.Tensor,
    idx_table: torch.Tensor,
    idx_seq: int,
    idx_n_blocks: int,
) -> Optional[torch.Tensor]:
    """Lookup ``[P, B, topk]`` history snapshots on device for ``bases``."""
    del device
    if not ring.producers:
        return None
    bases_1d = bases.reshape(-1)
    batch = int(bases_1d.shape[0])
    if batch <= 0 or idx_seq <= 0 or idx_n_blocks <= 0:
        return None
    if not _ensure_ring_slots(ring, idx_seq, idx_n_blocks):
        return None
    if torch.cuda.is_current_stream_capturing():
        ring.frozen = True
    if bases_1d.dtype not in (torch.int32, torch.int64) or not bases_1d.is_contiguous():
        bases_1d = bases_1d.to(device=ring.device, dtype=torch.int64).contiguous()
    tbl_c = (
        idx_table
        if idx_table.dtype == torch.int32 and idx_table.is_contiguous()
        else idx_table.to(device=ring.device, dtype=torch.int32).contiguous()
    )
    p_cnt = len(ring.producers)
    out = torch.empty((p_cnt, batch, ring.topk), dtype=torch.int32, device=ring.device)
    _lookup_dfly_history_snapshots_kernel[(batch, p_cnt)](
        bases_1d,
        tbl_c,
        ring.slot_to_entry,
        ring.entry_stamp,
        ring.entry_valid,
        ring.entry_mode,
        ring.ring_data,
        out,
        batch,
        int(tbl_c.shape[1]),
        int(idx_n_blocks),
        ring.max_slots,
        SEQ=int(idx_seq),
        P=p_cnt,
        TOPK=ring.topk,
        RING_CAP=ring.ring_cap,
        BLOCK=512,
        num_warps=4,
    )
    return out


__all__ = [
    "DflyTopkRing",
    "begin_target_topk_step",
    "build_dfly_reuse_mask",
    "clear_pending_target_topk",
    "commit_target_topk_to_ring",
    "create_dfly_topk_ring",
    "dfly_clamp_embed",
    "dfly_cos_sin_from_inputs",
    "dfly_draft_topk_planes",
    "dfly_dual_rmsnorm_cat",
    "dfly_gated_residual_add",
    "dfly_norm_add_rmsnorm_ue8m0",
    "dfly_producer_layers",
    "dfly_propose_preamble",
    "dfly_read_anchor_shards",
    "dfly_slot0_add_rmsnorm_ue8m0",
    "dfly_write_anchor_shards",
    "finish_target_topk_step",
    "get_registered_target_topk_bus",
    "lookup_dfly_history_snapshots",
    "record_target_topk_layer",
    "register_target_topk_producers",
]
