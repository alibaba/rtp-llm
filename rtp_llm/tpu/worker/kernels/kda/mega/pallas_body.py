# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Pure Pallas kernel body for native segment-ID KDA forward."""

from __future__ import annotations

from typing import cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

CHUNK_KIND_ALL_PAD = 0
CHUNK_KIND_FULL_IN_SEGMENT = 1
CHUNK_KIND_BOUNDARY = 2
CHUNK_KIND_PARTIAL_PAD = 3
CHUNK_FLAG_LAST_REAL = 4


def _load_and_gate(
    q_ref, k_ref, v_ref, g_ref, beta_ref, A_scale_ref, dt_bias_ref, *,
    BT, cumsum_scale, BATCH_FIRST, CLIP_BETA_IN_KERNEL, NORMALIZE_QK,
    use_gate_in_kernel, lower_bound, valid_mask=None,
):
    if BATCH_FIRST:
        q = q_ref[0].transpose(1, 0, 2).astype(jnp.float32)
        if valid_mask is not None:
            q = q * valid_mask[None, :, None]
        k = k_ref[0].transpose(1, 0, 2).astype(jnp.float32)
        if valid_mask is not None:
            k = k * valid_mask[None, :, None]
        v = v_ref[0].transpose(1, 0, 2).astype(jnp.float32)
        if valid_mask is not None:
            v = v * valid_mask[None, :, None]
        g_raw = g_ref[0].transpose(1, 0, 2).astype(jnp.float32)
        if valid_mask is not None:
            g_raw = g_raw * valid_mask[None, :, None]
    else:
        q = q_ref[:, 0, :, :].astype(jnp.float32)
        if valid_mask is not None:
            q = q * valid_mask[None, :, None]
        k = k_ref[:, 0, :, :].astype(jnp.float32)
        if valid_mask is not None:
            k = k * valid_mask[None, :, None]
        v = v_ref[:, 0, :, :].astype(jnp.float32)
        if valid_mask is not None:
            v = v * valid_mask[None, :, None]
        g_raw = g_ref[:, 0, :, :].astype(jnp.float32)
        if valid_mask is not None:
            g_raw = g_raw * valid_mask[None, :, None]
    beta = (
        beta_ref[0, 0].transpose(1, 0).astype(jnp.float32)
        if BATCH_FIRST and beta_ref.ndim == 4
        else beta_ref[:, 0, 0, 0, :].astype(jnp.float32)
    )
    if valid_mask is not None:
        beta = beta * valid_mask[None, :]
    if CLIP_BETA_IN_KERNEL:
        beta = jnp.clip(beta, 0, 1)
    if NORMALIZE_QK:
        q *= jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6)
        k *= jax.lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-6)
        q = q.astype(jnp.bfloat16).astype(jnp.float32)
        k = k.astype(jnp.bfloat16).astype(jnp.float32)

    g_f32 = g_raw
    if use_gate_in_kernel:
        dt_b = dt_bias_ref[:, 0, 0]
        if valid_mask is not None:
            g_f32 = g_f32 + dt_b[:, None, :] * valid_mask[None, :, None]
        else:
            g_f32 = g_f32 + dt_b[:, None, :]
        A_scale = A_scale_ref[:, 0, 0, 0]
        if lower_bound is None:
            g_f32 = -A_scale[:, None, None] * jax.nn.softplus(g_f32)
        else:
            g_f32 = lower_bound * jax.nn.sigmoid(A_scale[:, None, None] * g_f32)
        if valid_mask is not None:
            g_f32 = g_f32 * valid_mask[None, :, None]

    g_cumsum = g_f32 * cumsum_scale
    shift = 1
    while shift < BT:
        shifted = jnp.concatenate([jnp.zeros_like(g_cumsum[:, :shift]), g_cumsum[:, :-shift]], axis=1)
        g_cumsum = g_cumsum + shifted
        shift *= 2
    return q, k, v, beta, g_f32, g_cumsum


def _compute_qk_blocks(
    q, k, g_cumsum, beta_f32, *, BT, MB, QK_BC, safe_gate, scale, dot_precision,
):
    BC = QK_BC
    NC = BT // BC
    ref_idx = BC // 2 if safe_gate else 0
    row_iota_bc_bt = jax.lax.broadcasted_iota(jnp.int32, (BC, BT), 0)
    col_iota_bc_bt = jax.lax.broadcasted_iota(jnp.int32, (BC, BT), 1)
    dot_kw = {"precision": dot_precision} if dot_precision is not None else {}
    Aqk_rows, L_rows = [], []
    k_eng_prefix = None
    prev_gn = None
    for i_sc in range(NC):
        i_s = i_sc * BC
        q_i, k_i = q[:, i_s : i_s + BC], k[:, i_s : i_s + BC]
        g_i = g_cumsum[:, i_s : i_s + BC]
        beta_i = beta_f32[:, i_s : i_s + BC]
        gn = g_i[:, ref_idx : ref_idx + 1, :]
        diff_i = g_i - gn
        exp_i = jnp.exp2(diff_i)
        q_eg, k_eg = q_i * exp_i, k_i * exp_i
        j_end = i_s + BC
        k_eng_current = k_i * jnp.exp2(-diff_i)
        if i_sc == 0:
            k_eng_prefix = k_eng_current
        else:
            ref_decay = jnp.exp2(gn - prev_gn)
            k_eng_prefix = jnp.concatenate([cast(jax.Array, k_eng_prefix) * ref_decay, k_eng_current], axis=1)
        prev_gn = gn
        qk_eg = jnp.concatenate([q_eg, k_eg], axis=1)
        qk_dot_valid = jax.lax.dot_general(
            qk_eg, k_eng_prefix, (((2,), (2,)), ((0,), (0,))),
            preferred_element_type=jnp.float32, **dot_kw,
        )
        if j_end < BT:
            qk_dot = jnp.concatenate(
                [qk_dot_valid, jnp.zeros((MB, 2 * BC, BT - j_end), dtype=jnp.float32)], axis=2,
            )
        else:
            qk_dot = qk_dot_valid
        Aqk_r = qk_dot[:, :BC] * scale
        Akk_r = qk_dot[:, BC:] * beta_i
        ind = (col_iota_bc_bt >= i_s) & (col_iota_bc_bt < i_s + BC)
        cl = col_iota_bc_bt - i_s
        Aqk_r = jnp.where((~ind) | (row_iota_bc_bt >= cl), Aqk_r, 0.0)
        Akk_r = jnp.where((~ind) | (row_iota_bc_bt > cl), Akk_r, 0.0)
        Aqk_rows.append(Aqk_r)
        L_rows.append(Akk_r)
    return Aqk_rows, L_rows, k_eng_prefix, prev_gn


def _neumann_solve(
    L, v_beta, k_eg_beta, *, BT, MB, K_PAD, V_PAD, INV_BC, USE_NEUMANN,
    pack_head_inv, STORE_RESIDUALS, dot_precision,
):
    I_bt = jnp.eye(BT, dtype=jnp.float32)
    dot_kw = {"precision": dot_precision} if dot_precision is not None else {}

    def _dot(a, b):
        return jax.lax.dot_general(
            a, b, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32, **dot_kw,
        )

    if not USE_NEUMANN:
        raise NotImplementedError("mega KDA supports only the Kimi-K3 bfloat16 Neumann path")

    BC_inv = INV_BC
    NC_inv = BT // BC_inv
    inv_dt = jnp.float32
    L_inv = L.astype(inv_dt)
    solve_bt = BT
    solve_I = I_bt
    if pack_head_inv:
        pair_mb = MB // 2
        L_pair = L_inv.reshape(pair_mb, 2, BT, BT)
        z = jnp.zeros_like(L_pair[:, 0])
        L_inv = jnp.concatenate(
            [jnp.concatenate([L_pair[:, 0], z], axis=2), jnp.concatenate([z, L_pair[:, 1]], axis=2)], axis=1,
        )
        solve_bt = 2 * BT
        solve_I = jnp.eye(solve_bt, dtype=inv_dt)
    _idx = jnp.arange(solve_bt, dtype=jnp.int32)
    _blk = _idx // BC_inv
    _same = (_blk[:, None] == _blk[None, :]).astype(inv_dt)
    L_diag = L_inv * _same[None]
    F = L_inv - L_diag
    neg_Ld = -L_diag
    S = solve_I[None] + neg_Ld
    Mk = neg_Ld
    num_diag_steps = {4: 1, 8: 2, 16: 3, 32: 4, 64: 5}[BC_inv]
    for _ in range(num_diag_steps):
        Mk = _dot(Mk, Mk)
        S = _dot(S, solve_I[None] + Mk)
    P = S
    rhs = jnp.concatenate([v_beta.astype(inv_dt), k_eg_beta.astype(inv_dt)], axis=-1)
    if pack_head_inv:
        rhs = rhs.reshape(MB // 2, 2 * BT, V_PAD + K_PAD)
    A_inv = None
    if NC_inv == 1:
        result = _dot(P, rhs)
        A_inv = P
    else:
        F_and_rhs = jnp.concatenate([F, rhs], axis=-1)
        P_merged = _dot(P, F_and_rhs)
        G = P_merged[:, :, :solve_bt]
        P_rhs = P_merged[:, :, solve_bt:]
        H_mat = -G
        inv_I_G = solve_I[None] + H_mat
        Hk = H_mat
        log2_NC_inv = {2: 1, 4: 2, 8: 3, 16: 4, 32: 5}[NC_inv]
        num_horner_steps = log2_NC_inv - 1
        if num_horner_steps > 0:
            Hk = _dot(Hk, Hk)
            for _ in range(num_horner_steps - 1):
                merged_lhs = jnp.concatenate([inv_I_G, Hk], axis=1)
                merged_products = _dot(merged_lhs, Hk)
                inv_I_G = inv_I_G + merged_products[:, :solve_bt]
                Hk = merged_products[:, solve_bt:]
            inv_I_G = inv_I_G + _dot(inv_I_G, Hk)
        if STORE_RESIDUALS:
            rhs_and_inverse = jnp.concatenate([P_rhs, P], axis=-1)
            result_and_inverse = _dot(inv_I_G, rhs_and_inverse)
            result = result_and_inverse[:, :, : V_PAD + K_PAD]
            A_inv = result_and_inverse[:, :, V_PAD + K_PAD :]
        else:
            result = _dot(inv_I_G, P_rhs)
    if pack_head_inv:
        result = result.reshape(MB, BT, V_PAD + K_PAD)
    u = result[:, :, :V_PAD]
    w = result[:, :, V_PAD : V_PAD + K_PAD]
    return u, w, A_inv


def _fwd_mega_kernel_native_segids(
    chunk_kind_meta_ref, seg_first_meta_ref, seg_last_meta_ref, seg_ids_ref, q_ref, k_ref, v_ref, g_ref, beta_ref,
    h0_ref, A_scale_ref, dt_bias_ref, o_ref, ht_ref, Aqk_ref, Akk_ref, g_cumsum_out_ref, chunk_h_out_ref, scratch_ref,
    prev_seg_ref, final_state_dma_ref, state_dma_sem, *, NT, BT, N_max, scale, cumsum_scale, MB, K_PAD, V_PAD,
    OUTPUT_PRECISION, safe_gate, NORMALIZE_QK, use_gate_in_kernel, lower_bound, USE_NEUMANN, QK_BC, INV_BC,
    SKIP_STAGE4_MASK, PACK_HEAD_INV, CLIP_BETA_IN_KERNEL, PACKED_METADATA, HAS_H0, STORE_RESIDUALS, STORE_H,
    STORE_FINAL_STATE, BATCH_FIRST, MANUAL_H0_DMA, MANUAL_HT_DMA, OVERLAP_H0_DMA, OVERLAP_HT_DMA,
    RESIDUAL_CHUNK_LAYOUT,
):
    """Native segment_ids mega kernel body."""
    i_b = pl.program_id(1)
    i_c = pl.program_id(2)
    chain_start = i_c == 0
    t0 = i_c * BT

    def _load_token_segment_ids():
        seg_full = seg_ids_ref[i_b, :].astype(jnp.int32)
        if BT == 128:
            return seg_full
        seg_first_half = seg_full[:BT]
        seg_second_half = seg_full[BT : 2 * BT]
        use_second = ((i_c * BT) % 128) >= BT
        return jnp.where(use_second, seg_second_half, seg_first_half)

    if PACKED_METADATA:
        packed_metadata = chunk_kind_meta_ref[i_b, i_c]
        encoded_kind = packed_metadata & jnp.int32(0x7)
        first_seg = (packed_metadata >> jnp.int32(3)) & jnp.int32(0x3FFF)
        last_seg = packed_metadata >> jnp.int32(17)
    else:
        encoded_kind = chunk_kind_meta_ref[i_b, i_c]
        first_seg = seg_first_meta_ref[i_b, i_c]
        last_seg = seg_last_meta_ref[i_b, i_c]
    kind = encoded_kind & jnp.int32(0x3)
    is_last_real = (encoded_kind & jnp.int32(CHUNK_FLAG_LAST_REAL)) != 0

    def _dma_state_to_ht(src_ref, segment_id):
        h_start = pl.program_id(0) * MB
        cp = pltpu.make_async_copy(
            src_ref, ht_ref.at[segment_id - 1, pl.ds(h_start, MB), i_b, pl.ds(None), pl.ds(None)], state_dma_sem,
        )
        cp.start()
        cp.wait()

    def _read_h0(segment_id):
        return h0_ref[segment_id - 1, :, 0, :, :].astype(jnp.float32)

    def _prepare_segment_state():
        prev_seg = prev_seg_ref[0]
        seg_changed = (first_seg != prev_seg) | chain_start

        if STORE_FINAL_STATE:
            @pl.when(seg_changed & (~chain_start))
            def _save_prev():
                if MANUAL_HT_DMA:
                    _dma_state_to_ht(scratch_ref, prev_seg)
                else:
                    ht_ref[prev_seg - 1, ...] = scratch_ref[...].astype(ht_ref.dtype)[:, None, :, :]

        @pl.when(seg_changed)
        def _init():
            scratch_ref[...] = jnp.zeros([MB, K_PAD, V_PAD], dtype=jnp.float32)

        if HAS_H0:
            @pl.when(seg_changed)
            def _load_h0():
                if MANUAL_H0_DMA:
                    h_start = pl.program_id(0) * MB
                    cp = pltpu.make_async_copy(
                        h0_ref.at[first_seg - 1, pl.ds(h_start, MB), i_b, pl.ds(None), pl.ds(None)], scratch_ref,
                        state_dma_sem,
                    )
                    cp.start()
                    cp.wait()
                else:
                    scratch_ref[...] = _read_h0(first_seg)

    def _store_residuals(Aqk, A_inv, g_cumsum):
        if RESIDUAL_CHUNK_LAYOUT:
            Aqk_ref[:, 0, 0] = Aqk.astype(Aqk_ref.dtype)
            Akk_ref[:, 0, 0] = A_inv.astype(Akk_ref.dtype)
        else:
            Aqk_ref[:, 0] = Aqk.astype(Aqk_ref.dtype)
            Akk_ref[:, 0] = A_inv.astype(Akk_ref.dtype)
        g_cumsum_out_ref[:, 0] = g_cumsum.astype(g_cumsum_out_ref.dtype)

    @pl.when(kind == CHUNK_KIND_ALL_PAD)
    def _all_pad():
        if BATCH_FIRST:
            o_ref[0] = jnp.zeros([BT, MB, V_PAD], dtype=o_ref.dtype)
        else:
            o_ref[:, 0] = jnp.zeros([MB, BT, V_PAD], dtype=o_ref.dtype)
        if STORE_RESIDUALS:
            if RESIDUAL_CHUNK_LAYOUT:
                Aqk_ref[:, 0, 0] = jnp.zeros([MB, BT, BT], dtype=Aqk_ref.dtype)
                Akk_ref[:, 0, 0] = jnp.zeros([MB, BT, BT], dtype=Akk_ref.dtype)
            else:
                Aqk_ref[:, 0] = jnp.zeros([MB, BT, BT], dtype=Aqk_ref.dtype)
                Akk_ref[:, 0] = jnp.zeros([MB, BT, BT], dtype=Akk_ref.dtype)
            g_cumsum_out_ref[:, 0] = jnp.zeros([MB, BT, K_PAD], dtype=g_cumsum_out_ref.dtype)

    @pl.when(kind == CHUNK_KIND_FULL_IN_SEGMENT)
    def _full():
        _prepare_segment_state()
        q, k, v, beta, _, g_cumsum = _load_and_gate(
            q_ref, k_ref, v_ref, g_ref, beta_ref, A_scale_ref, dt_bias_ref,
            BT=BT, cumsum_scale=cumsum_scale, BATCH_FIRST=BATCH_FIRST,
            CLIP_BETA_IN_KERNEL=CLIP_BETA_IN_KERNEL, NORMALIZE_QK=NORMALIZE_QK,
            use_gate_in_kernel=use_gate_in_kernel, lower_bound=lower_bound,
        )
        beta_f32 = beta[:, :, None]
        Aqk_rows, L_rows, k_eng_prefix, prev_gn = _compute_qk_blocks(
            q, k, g_cumsum, beta_f32, BT=BT, MB=MB, QK_BC=QK_BC,
            safe_gate=safe_gate, scale=scale, dot_precision=OUTPUT_PRECISION,
        )
        g_last = g_cumsum[:, BT - 1 : BT, :]
        kg = cast(jax.Array, k_eng_prefix) * jnp.exp2(g_last - prev_gn)
        Aqk = jnp.concatenate(Aqk_rows, axis=1)
        L = jnp.concatenate(L_rows, axis=1)

        v_beta = v * beta_f32
        k_eg_beta = k * jnp.exp2(g_cumsum) * beta_f32
        u, w, A_inv = _neumann_solve(
            L, v_beta, k_eg_beta, BT=BT, MB=MB, K_PAD=K_PAD, V_PAD=V_PAD, INV_BC=INV_BC,
            USE_NEUMANN=USE_NEUMANN, pack_head_inv=PACK_HEAD_INV, STORE_RESIDUALS=STORE_RESIDUALS,
            dot_precision=OUTPUT_PRECISION,
        )

        b_h = scratch_ref[...]
        if STORE_H:
            chunk_h_out_ref[:, 0, 0] = b_h.astype(chunk_h_out_ref.dtype)
        b_qg = q * jnp.exp2(jnp.maximum(g_cumsum, -126.0))
        b_v_o = jnp.matmul(
            jnp.concatenate([w, b_qg], axis=1), b_h, precision=OUTPUT_PRECISION, preferred_element_type=jnp.float32,
        )
        b_v_new = u - b_v_o[:, :BT]
        b_o = b_v_o[:, BT:] * scale
        if SKIP_STAGE4_MASK:
            b_A = Aqk.astype(jnp.float32)
        else:
            m_s = (jnp.arange(BT)[:, None] >= jnp.arange(BT)[None, :]).astype(jnp.float32)
            b_A = jnp.where(m_s[None, :, :], Aqk.astype(jnp.float32), 0.0)
        b_o_h = jnp.matmul(
            jnp.concatenate([b_A, kg.transpose(0, 2, 1)], axis=1), b_v_new, precision=OUTPUT_PRECISION,
            preferred_element_type=jnp.float32,
        )
        b_o += b_o_h[:, :BT]
        if BATCH_FIRST:
            o_ref[0] = b_o.transpose(1, 0, 2).astype(o_ref.dtype)
        else:
            o_ref[:, 0] = b_o.astype(o_ref.dtype)

        b_gk_last = g_cumsum[:, BT - 1, :]
        b_h_new = b_h * jnp.exp2(b_gk_last)[:, :, None] + b_o_h[:, BT:]
        scratch_ref[...] = b_h_new
        if STORE_RESIDUALS:
            _store_residuals(Aqk, A_inv, g_cumsum)
        prev_seg_ref[...] = jnp.broadcast_to(first_seg, (128,))

        if STORE_FINAL_STATE:
            @pl.when(is_last_real)
            def _final():
                if MANUAL_HT_DMA:
                    _dma_state_to_ht(scratch_ref, first_seg)
                else:
                    ht_ref[first_seg - 1, ...] = b_h_new.astype(ht_ref.dtype)[:, None, :, :]

    @pl.when(kind == CHUNK_KIND_PARTIAL_PAD)
    def _partial():
        seg = _load_token_segment_ids()
        _prepare_segment_state()
        vm = (seg > 0).astype(jnp.float32)
        q, k, v, beta, _, g_cumsum = _load_and_gate(
            q_ref, k_ref, v_ref, g_ref, beta_ref, A_scale_ref, dt_bias_ref,
            BT=BT, cumsum_scale=cumsum_scale, BATCH_FIRST=BATCH_FIRST,
            CLIP_BETA_IN_KERNEL=CLIP_BETA_IN_KERNEL, NORMALIZE_QK=NORMALIZE_QK,
            use_gate_in_kernel=use_gate_in_kernel, lower_bound=lower_bound, valid_mask=vm,
        )
        beta_f32 = beta[:, :, None]
        Aqk_rows, L_rows, _, _ = _compute_qk_blocks(
            q, k, g_cumsum, beta_f32, BT=BT, MB=MB, QK_BC=QK_BC,
            safe_gate=safe_gate, scale=scale, dot_precision=OUTPUT_PRECISION,
        )
        Aqk = jnp.concatenate(Aqk_rows, axis=1)
        L = jnp.concatenate(L_rows, axis=1)
        v_beta = v * beta_f32
        k_eg_beta = k * jnp.exp2(g_cumsum) * beta_f32
        u, w, A_inv = _neumann_solve(
            L, v_beta, k_eg_beta, BT=BT, MB=MB, K_PAD=K_PAD, V_PAD=V_PAD, INV_BC=INV_BC,
            USE_NEUMANN=USE_NEUMANN, pack_head_inv=False, STORE_RESIDUALS=STORE_RESIDUALS,
            dot_precision=OUTPUT_PRECISION,
        )
        g_last = (g_cumsum * vm[None, :, None]).min(axis=1, keepdims=True)
        kg = k * jnp.exp2(g_last - g_cumsum) * vm[None, :, None]

        b_h = scratch_ref[...]
        if STORE_H:
            chunk_h_out_ref[:, 0, 0] = b_h.astype(chunk_h_out_ref.dtype)
        b_qg = q * jnp.exp2(jnp.maximum(g_cumsum, -126.0))
        b_v_o = jnp.matmul(
            jnp.concatenate([w, b_qg], axis=1), b_h, precision=OUTPUT_PRECISION, preferred_element_type=jnp.float32,
        )
        b_v_new = u - b_v_o[:, :BT]
        b_o = b_v_o[:, BT:] * scale
        if SKIP_STAGE4_MASK:
            b_A = Aqk.astype(jnp.float32)
        else:
            m_s = (jnp.arange(BT)[:, None] >= jnp.arange(BT)[None, :]).astype(jnp.float32)
            b_A = jnp.where(m_s[None, :, :], Aqk.astype(jnp.float32), 0.0)
        b_o_h = jnp.matmul(
            jnp.concatenate([b_A, kg.transpose(0, 2, 1)], axis=1), b_v_new, precision=OUTPUT_PRECISION,
            preferred_element_type=jnp.float32,
        )
        b_o += b_o_h[:, :BT]
        b_o = b_o * vm[None, :, None]
        if BATCH_FIRST:
            o_ref[0] = b_o.transpose(1, 0, 2).astype(o_ref.dtype)
        else:
            o_ref[:, 0] = b_o.astype(o_ref.dtype)

        b_gk_last = g_last[:, 0, :]
        b_h_new = b_h * jnp.exp2(b_gk_last)[:, :, None] + b_o_h[:, BT:]
        scratch_ref[...] = b_h_new
        if STORE_FINAL_STATE:
            if MANUAL_HT_DMA:
                _dma_state_to_ht(scratch_ref, first_seg)
            else:
                ht_ref[first_seg - 1, ...] = b_h_new.astype(ht_ref.dtype)[:, None, :, :]
        if STORE_RESIDUALS:
            _store_residuals(Aqk, A_inv, g_cumsum)
        prev_seg_ref[...] = jnp.broadcast_to(first_seg, (128,))

        if STORE_FINAL_STATE:
            @pl.when(is_last_real)
            def _final():
                if MANUAL_HT_DMA:
                    _dma_state_to_ht(scratch_ref, first_seg)
                else:
                    ht_ref[first_seg - 1, ...] = b_h_new.astype(ht_ref.dtype)[:, None, :, :]

    @pl.when(kind == CHUNK_KIND_BOUNDARY)
    def _boundary():
        seg = _load_token_segment_ids()
        _prepare_segment_state()

        if HAS_H0 and MANUAL_H0_DMA and OVERLAP_H0_DMA:
            h_start = pl.program_id(0) * MB
            h0_B_copy = pltpu.make_async_copy(
                h0_ref.at[last_seg - 1, pl.ds(h_start, MB), i_b, pl.ds(None), pl.ds(None)], final_state_dma_ref,
                state_dma_sem,
            )
            h0_B_copy.start()

        seg_A_mask = (seg == first_seg).astype(jnp.float32)
        seg_B_mask = (seg == last_seg).astype(jnp.float32)
        q, k, v, beta, g_f32, g_cumsum = _load_and_gate(
            q_ref, k_ref, v_ref, g_ref, beta_ref, A_scale_ref, dt_bias_ref,
            BT=BT, cumsum_scale=cumsum_scale, BATCH_FIRST=BATCH_FIRST,
            CLIP_BETA_IN_KERNEL=CLIP_BETA_IN_KERNEL, NORMALIZE_QK=NORMALIZE_QK,
            use_gate_in_kernel=use_gate_in_kernel, lower_bound=lower_bound,
        )
        mask_A = seg_A_mask[None, :, None]
        mask_B = seg_B_mask[None, :, None]
        g_A_total = jnp.sum(g_f32 * mask_A, axis=1, keepdims=True) * cumsum_scale
        g_loc = g_cumsum - g_A_total * mask_B

        beta_f32 = beta[:, :, None]
        Aqk_rows, L_rows, _, _ = _compute_qk_blocks(
            q, k, g_cumsum, beta_f32, BT=BT, MB=MB, QK_BC=QK_BC,
            safe_gate=safe_gate, scale=scale, dot_precision=None,
        )
        Aqk = jnp.concatenate(Aqk_rows, axis=1)
        L = jnp.concatenate(L_rows, axis=1)
        same_seg_L = (seg_A_mask[:, None] * seg_A_mask[None, :] + seg_B_mask[:, None] * seg_B_mask[None, :])
        L = L * same_seg_L[None]

        v_beta = v * beta_f32
        k_eg_beta = k * jnp.exp2(g_loc) * beta_f32
        u, w, A_inv = _neumann_solve(
            L, v_beta, k_eg_beta, BT=BT, MB=MB, K_PAD=K_PAD, V_PAD=V_PAD, INV_BC=INV_BC,
            USE_NEUMANN=USE_NEUMANN, pack_head_inv=PACK_HEAD_INV, STORE_RESIDUALS=STORE_RESIDUALS,
            dot_precision=None,
        )

        if HAS_H0:
            if MANUAL_H0_DMA:
                if OVERLAP_H0_DMA:
                    h0_B_copy.wait()
                else:
                    h_start = pl.program_id(0) * MB
                    cp = pltpu.make_async_copy(
                        h0_ref.at[last_seg - 1, pl.ds(h_start, MB), i_b, pl.ds(None), pl.ds(None)],
                        final_state_dma_ref, state_dma_sem,
                    )
                    cp.start()
                    cp.wait()
            else:
                final_state_dma_ref[...] = _read_h0(last_seg)
        else:
            final_state_dma_ref[...] = jnp.zeros([MB, K_PAD, V_PAD], dtype=jnp.float32)
        h_B_initial = final_state_dma_ref[...]

        g_last = g_cumsum[:, BT - 1 : BT, :]
        kg = k * jnp.exp2(g_last - g_cumsum)

        b_h = scratch_ref[...]
        if STORE_H:
            chunk_h_out_ref[:, 0, 0] = b_h.astype(chunk_h_out_ref.dtype)

        b_qg = q * jnp.exp2(jnp.maximum(g_loc, -126.0))
        b_v_o = jnp.matmul(
            jnp.concatenate([w, b_qg], axis=1), b_h, precision=OUTPUT_PRECISION, preferred_element_type=jnp.float32,
        )
        w_h = b_v_o[:, :BT]
        b_v_new = u - w_h
        state_o = b_v_o[:, BT:] * scale
        b_v_o_B = jnp.matmul(
            jnp.concatenate([w, b_qg], axis=1), h_B_initial, precision=OUTPUT_PRECISION,
            preferred_element_type=jnp.float32,
        )
        w_h_B = b_v_o_B[:, :BT]
        state_o_B = b_v_o_B[:, BT:] * scale

        Aqk_seg = Aqk * same_seg_L[None]
        if SKIP_STAGE4_MASK:
            Aqk_stage4 = Aqk_seg.astype(jnp.float32)
        else:
            m_s = (jnp.arange(BT)[:, None] >= jnp.arange(BT)[None, :]).astype(jnp.float32)
            Aqk_stage4 = jnp.where(m_s[None, :, :], Aqk_seg.astype(jnp.float32), 0.0)
        v_new_B = (u - w_h_B) * mask_B
        intra_rhs = b_v_new * mask_A + v_new_B
        intra_o = jnp.matmul(Aqk_stage4, intra_rhs, precision=OUTPUT_PRECISION, preferred_element_type=jnp.float32)
        b_o = (state_o + intra_o) * mask_A + (state_o_B + intra_o) * mask_B
        if BATCH_FIRST:
            o_ref[0] = b_o.transpose(1, 0, 2).astype(o_ref.dtype)
        else:
            o_ref[:, 0] = b_o.astype(o_ref.dtype)

        g_B_total = jnp.sum(g_f32 * mask_B, axis=1, keepdims=True) * cumsum_scale
        kg_A_exp = jnp.where(mask_A != 0, g_A_total - g_cumsum, 0.0)
        kg_A = k * jnp.exp2(kg_A_exp) * mask_A
        kg_B_exp = jnp.where(mask_B != 0, g_B_total - g_loc, 0.0)
        kg_B = k * jnp.exp2(kg_B_exp) * mask_B

        h_A_new = b_h * jnp.exp2(g_A_total[:, 0, :])[:, :, None] + jnp.matmul(
            kg_A.transpose(0, 2, 1), b_v_new * seg_A_mask[None, :, None], precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        if STORE_FINAL_STATE:
            if MANUAL_HT_DMA:
                final_state_dma_ref[...] = h_A_new
                if OVERLAP_HT_DMA:
                    h_start = pl.program_id(0) * MB
                    ht_A_copy = pltpu.make_async_copy(
                        final_state_dma_ref,
                        ht_ref.at[first_seg - 1, pl.ds(h_start, MB), i_b, pl.ds(None), pl.ds(None)], state_dma_sem,
                    )
                    ht_A_copy.start()
                else:
                    _dma_state_to_ht(final_state_dma_ref, first_seg)
            else:
                ht_ref[first_seg - 1, ...] = h_A_new.astype(ht_ref.dtype)[:, None, :, :]

        h_B_new = h_B_initial * jnp.exp2(g_B_total[:, 0, :])[:, :, None] + jnp.matmul(
            kg_B.transpose(0, 2, 1), v_new_B, precision=jax.lax.Precision.HIGHEST, preferred_element_type=jnp.float32,
        )
        scratch_ref[...] = h_B_new
        if STORE_FINAL_STATE and MANUAL_HT_DMA and OVERLAP_HT_DMA:
            ht_A_copy.wait()
        if STORE_FINAL_STATE and not MANUAL_HT_DMA:
            ht_ref[last_seg - 1, ...] = h_B_new.astype(ht_ref.dtype)[:, None, :, :]

        if STORE_RESIDUALS:
            _store_residuals(Aqk, A_inv, g_cumsum)
        prev_seg_ref[...] = jnp.broadcast_to(last_seg, (128,))

        if STORE_FINAL_STATE:
            @pl.when(is_last_real)
            def _final():
                if MANUAL_HT_DMA:
                    _dma_state_to_ht(scratch_ref, last_seg)
                else:
                    ht_ref[last_seg - 1, ...] = h_B_new.astype(ht_ref.dtype)[:, None, :, :]


def _fwd_mega_kernel_native_segids_packed(packed_metadata_ref, *args, **kwargs):
    return _fwd_mega_kernel_native_segids(
        packed_metadata_ref, packed_metadata_ref, packed_metadata_ref, *args, **kwargs,
    )
