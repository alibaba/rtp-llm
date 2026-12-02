# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

"""Inference-only native segment-ID KDA forward host dispatch & public facade."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import _envs as envs
from .pallas_body import (
    CHUNK_FLAG_LAST_REAL,
    CHUNK_KIND_ALL_PAD,
    CHUNK_KIND_BOUNDARY,
    CHUNK_KIND_FULL_IN_SEGMENT,
    CHUNK_KIND_PARTIAL_PAD,
    _fwd_mega_kernel_native_segids,
    _fwd_mega_kernel_native_segids_packed,
)

_RCP_LN2 = 1.0 / math.log(2)

_NATIVE_SEGIDS_STATIC_ARGNAMES = [
    "output_final_state", "scale", "chunk_size", "store_h", "store_v_new", "disable_recompute", "only_fwd",
    "safe_gate", "use_qk_l2norm_in_kernel", "use_gate_in_kernel", "lower_bound", "mini_batch", "N_max",
    "residual_chunk_layout", "batch_first",
]

__all__ = [
    "CHUNK_FLAG_LAST_REAL",
    "CHUNK_KIND_ALL_PAD",
    "CHUNK_KIND_BOUNDARY",
    "CHUNK_KIND_FULL_IN_SEGMENT",
    "CHUNK_KIND_PARTIAL_PAD",
    "_NATIVE_SEGIDS_STATIC_ARGNAMES",
    "_RCP_LN2",
    "_build_chunk_metadata",
    "_chunk_kda_fwd_native_segids",
    "_chunk_kda_fwd_native_segids_impl",
    "_fwd_mega_kernel_native_segids",
    "_fwd_mega_kernel_native_segids_packed",
    "align_up",
]


def align_up(x, align: int):
    return (x + align - 1) // align * align


def _build_chunk_metadata(segment_ids, chunk_size):
    """Build per-chunk metadata from segment IDs with zero denoting padding."""
    orig_ndim = segment_ids.ndim
    if orig_ndim == 1:
        segment_ids = segment_ids[None, :]
    batch, tokens = segment_ids.shape
    block_tokens = int(chunk_size)
    num_blocks = tokens // block_tokens
    seg = segment_ids.astype(jnp.int32).reshape(batch, num_blocks, block_tokens)
    seg_first = seg[:, :, 0]
    valid_mask = seg > 0
    pos = jnp.arange(block_tokens, dtype=jnp.int32)
    last_valid_idx = jnp.where(valid_mask, pos[None, None, :], -1).max(axis=2)
    has_any = last_valid_idx >= 0
    safe_idx = jnp.where(has_any, last_valid_idx, 0)
    seg_last = jnp.where(has_any, jnp.take_along_axis(seg, safe_idx[:, :, None], axis=2)[:, :, 0], 0)
    seg_prev = jnp.concatenate([jnp.zeros((batch, num_blocks, 1), dtype=jnp.int32), seg[:, :, :-1]], axis=2)
    is_new = (seg != seg_prev) & (seg > 0)
    distinct = is_new.sum(axis=2).astype(jnp.int32)
    has_pad = (seg == 0).any(axis=2)
    chunk_kind = jnp.where(
        distinct == 0,
        jnp.int32(CHUNK_KIND_ALL_PAD),
        jnp.where(
            distinct >= 2, jnp.int32(CHUNK_KIND_BOUNDARY),
            jnp.where(has_pad, jnp.int32(CHUNK_KIND_PARTIAL_PAD), jnp.int32(CHUNK_KIND_FULL_IN_SEGMENT)),
        ),
    )
    seg_id = jnp.where(chunk_kind == CHUNK_KIND_FULL_IN_SEGMENT, seg_first, 0).astype(jnp.int32)
    if orig_ndim == 1:
        return chunk_kind[0], seg_first[0], seg_last[0], seg_id[0]
    return chunk_kind, seg_first, seg_last, seg_id


def _chunk_kda_fwd_native_segids_impl(
    q: jax.Array, k: jax.Array, v: jax.Array, g: jax.Array, beta: jax.Array, segment_ids: jax.Array,
    initial_state=None, output_final_state=False, scale=1.0, chunk_size=64, store_h=False, store_v_new=False,
    disable_recompute=False, only_fwd=False, safe_gate=True, use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
    A_log=None, dt_bias=None, lower_bound=None, mini_batch=None, N_max=None, residual_chunk_layout=False,
    batch_first=False,
):
    """Native segment_ids mega kernel wrapper. No _align_seqs."""
    if batch_first:
        B, T, H, K = q.shape
    else:
        H, B, T, K = q.shape
    V = v.shape[-1]
    BT = chunk_size
    if only_fwd and (disable_recompute or store_h or store_v_new):
        raise ValueError("only_fwd=True is incompatible with backward-intermediate storage")
    if disable_recompute:
        store_h = True

    if segment_ids.ndim == 1:
        segment_ids = segment_ids[None, :]
        if B > 1:
            segment_ids = jnp.broadcast_to(segment_ids, (B, T))

    NT = T // BT
    packed_metadata = only_fwd and envs.KDA_PACKED_METADATA
    chunk_kind, seg_first, seg_last, seg_id = _build_chunk_metadata(segment_ids, BT)
    next_kind = jnp.concatenate([chunk_kind[:, 1:], jnp.zeros((B, 1), dtype=jnp.int32)], axis=1)
    is_last_real_chunk = (chunk_kind != CHUNK_KIND_ALL_PAD) & (next_kind == CHUNK_KIND_ALL_PAD)
    chunk_kind = chunk_kind | (is_last_real_chunk.astype(jnp.int32) * CHUNK_FLAG_LAST_REAL)
    if N_max is None:
        N_max = int(segment_ids.max())
    if packed_metadata and N_max >= 16384:
        packed_metadata = False

    K_PAD = int(align_up(K, 128))
    V_ALIGNED = int(align_up(V, 128))
    T_PAD_S = int(align_up(T, 128))
    NT_S = T_PAD_S // 128

    def _pad(x, t):
        p = t - x.shape[-1]
        return jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, p))) if p > 0 else x

    q_t, k_t, v_t, g_t = (_pad(q, K_PAD), _pad(k, K_PAD), _pad(v, V_ALIGNED), _pad(g, K_PAD))
    if segment_ids.shape[-1] < T_PAD_S:
        segment_ids = jnp.pad(segment_ids, ((0, 0), (0, T_PAD_S - segment_ids.shape[-1])))

    NT_meta = T // BT
    NT_meta_PAD = max(int(align_up(NT_meta, 128)), 128)
    chunk_kind_padded = jnp.pad(chunk_kind, ((0, 0), (0, NT_meta_PAD - NT_meta)), constant_values=CHUNK_KIND_ALL_PAD)
    seg_first_padded = jnp.pad(seg_first, ((0, 0), (0, NT_meta_PAD - NT_meta)))
    seg_last_padded = jnp.pad(seg_last, ((0, 0), (0, NT_meta_PAD - NT_meta)))

    env_mini_batch = envs.KDA_FWD_MB if only_fwd else None
    if mini_batch is None and env_mini_batch is not None:
        mini_batch = env_mini_batch
    if mini_batch is not None:
        MB = mini_batch
    elif only_fwd:
        MB = min(H, 32)
    else:
        MB = min(H, 8)
    while H % MB != 0:
        MB //= 2

    beta_batch_first = batch_first and only_fwd and MB == H
    beta_t = (beta.reshape(B, NT, BT, H) if beta_batch_first else beta.transpose(2, 0, 1).reshape(H, B, NT, 1, BT))

    use_neumann = q.dtype == jnp.bfloat16
    qk_bc = 16
    inv_bc = 8
    skip_stage4_mask = only_fwd
    pack_head_inv = only_fwd and MB % 2 == 0 and envs.KDA_PACK_HEAD_INV
    clip_beta_in_kernel = only_fwd
    overlap_h0_dma = only_fwd and envs.KDA_OVERLAP_H0_DMA
    overlap_ht_dma = only_fwd and envs.KDA_OVERLAP_HT_DMA
    _prec = jax.lax.Precision.DEFAULT if use_neumann else jax.lax.Precision.HIGHEST

    has_h0 = initial_state is not None
    state_dma_override = envs.KDA_MANUAL_STATE_DMA
    manual_state_dma = N_max >= 6 if state_dma_override is None else state_dma_override
    h0_dma_override = envs.KDA_MANUAL_H0_DMA
    manual_h0_dma = (only_fwd and has_h0 and (N_max > 6 if h0_dma_override is None else h0_dma_override))
    if has_h0:
        h0 = initial_state
        if h0.ndim == 4:
            h0 = h0[None, ...]
        if h0.shape[0] < B:
            h0 = jnp.broadcast_to(h0, (B,) + h0.shape[1:])

        h0 = h0[:, :, :, :, :].transpose(1, 2, 0, 3, 4)
        if K_PAD > K:
            h0 = jnp.pad(h0, ((0, 0), (0, 0), (0, 0), (0, K_PAD - K), (0, 0)))
        if V_ALIGNED > V:
            h0 = jnp.pad(h0, ((0, 0), (0, 0), (0, 0), (0, 0), (0, V_ALIGNED - V)))
        h0_in = h0.astype(jnp.float32)
    else:
        h0_in = None

    if use_gate_in_kernel and A_log is not None:
        H_A = A_log.shape[0]
        n_rep = H // H_A
        A_expanded = (jnp.repeat(A_log.astype(jnp.float32), n_rep) if n_rep > 1 else A_log.astype(jnp.float32))
        A_scale_in = jnp.exp(A_expanded).reshape(H, 1, 1, 1)
    else:
        A_scale_in = jnp.zeros((H, 1, 1, 1), dtype=jnp.float32)

    if use_gate_in_kernel and dt_bias is not None:
        assert A_log is not None
        H_A = A_log.shape[0]
        n_rep = H // H_A
        db_2d = dt_bias.reshape(-1)[: H_A * K].reshape(H_A, K).astype(jnp.float32)
        if n_rep > 1:
            db_2d = jnp.repeat(db_2d, n_rep, axis=0)
        db_in = db_2d[:, None, None, :].astype(jnp.float32)
        if K_PAD > K:
            db_in = jnp.pad(db_in, ((0, 0), (0, 0), (0, 0), (0, K_PAD - K)))
        db_in = jnp.broadcast_to(db_in, (H, 1, 1, K_PAD))
    else:
        db_in = jnp.zeros((H, 1, 1, K_PAD), dtype=jnp.float32)

    def _seg_map(h, b, c, *refs):
        block_128 = (c * BT) // 128
        return (0, block_128)

    def _in_map(h, b, c, *refs):
        return (b, c, h, 0) if batch_first else (h, b, c, 0)

    def _h0_map(h, b, c, *refs):
        return (0, h, b, 0, 0)

    def _out_map(h, b, c, *refs):
        return (h, b, c, 0)

    def _out_chunk_map(h, b, c, *refs):
        return (h, b, c, 0, 0)

    def _beta_map(h, b, c, *refs):
        return (b, c, 0, h) if beta_batch_first else (h, b, c, 0, 0)

    def _ht_map(h, b, c, *refs):
        return (0, h, b, 0, 0)

    seg_spec = pl.BlockSpec([B, 128], index_map=_seg_map)
    q_spec = pl.BlockSpec([1, BT, MB, K_PAD] if batch_first else [MB, 1, BT, K_PAD], index_map=_in_map)
    k_spec = pl.BlockSpec([1, BT, MB, K_PAD] if batch_first else [MB, 1, BT, K_PAD], index_map=_in_map)
    v_spec = pl.BlockSpec([1, BT, MB, V_ALIGNED] if batch_first else [MB, 1, BT, V_ALIGNED], index_map=_in_map)
    g_spec = pl.BlockSpec([1, BT, MB, K_PAD] if batch_first else [MB, 1, BT, K_PAD], index_map=_in_map)
    beta_spec = (
        pl.BlockSpec([1, 1, BT, MB], index_map=_beta_map)
        if beta_batch_first
        else pl.BlockSpec([MB, 1, 1, 1, BT], index_map=_beta_map)
    )
    h0_spec = (
        (
            pl.BlockSpec(memory_space=pl.ANY)
            if manual_h0_dma
            else pl.BlockSpec([N_max, MB, 1, K_PAD, V_ALIGNED], index_map=_h0_map)
        )
        if has_h0
        else None
    )

    def _alog_map(h, b, c, *refs):
        return (h, 0, 0, 0)

    def _dtbias_map(h, b, c, *refs):
        return (h, 0, 0, 0)

    alog_spec = pl.BlockSpec([MB, 1, 1, 1], index_map=_alog_map)
    dtbias_spec = pl.BlockSpec([MB, 1, 1, K_PAD], index_map=_dtbias_map)
    if batch_first:
        def _o_map(h, b, c, *refs):
            return (b, c, h, 0)

        o_spec = pl.BlockSpec([1, BT, MB, V_ALIGNED], index_map=_o_map)
    else:
        o_spec = pl.BlockSpec([MB, 1, BT, V_ALIGNED], index_map=_out_map)
    store_final_state = output_final_state or store_h
    ht_dma_override = envs.KDA_MANUAL_HT_DMA
    manual_ht_dma = (
        only_fwd
        and store_final_state
        and (manual_state_dma if ht_dma_override is None else ht_dma_override)
    )
    ht_spec = (
        (
            pl.BlockSpec(memory_space=pl.ANY)
            if manual_ht_dma
            else pl.BlockSpec([N_max, MB, 1, K_PAD, V_ALIGNED], index_map=_ht_map)
        )
        if store_final_state
        else None
    )

    store_residuals = not only_fwd
    store_chunk_h = store_residuals and store_h
    aqk_spec = (
        pl.BlockSpec(
            [MB, 1, 1, BT, BT] if residual_chunk_layout else [MB, 1, BT, BT],
            index_map=_out_chunk_map if residual_chunk_layout else _out_map,
        )
        if store_residuals
        else None
    )
    akk_spec = (
        pl.BlockSpec(
            [MB, 1, 1, BT, BT] if residual_chunk_layout else [MB, 1, BT, BT],
            index_map=_out_chunk_map if residual_chunk_layout else _out_map,
        )
        if store_residuals
        else None
    )
    g_cumsum_spec = (pl.BlockSpec([MB, 1, BT, K_PAD], index_map=_out_map) if store_residuals else None)
    chunk_h_spec = (
        pl.BlockSpec([MB, 1, 1, K_PAD, V_ALIGNED], index_map=lambda h, b, c, *r: (h, b, c, 0, 0))
        if store_chunk_h
        else None
    )

    aqk_shape = (
        jax.ShapeDtypeStruct((H, B, NT, BT, BT) if residual_chunk_layout else (H, B, T, BT), q.dtype)
        if store_residuals
        else None
    )
    akk_shape = (
        jax.ShapeDtypeStruct((H, B, NT, BT, BT) if residual_chunk_layout else (H, B, T, BT), q.dtype)
        if store_residuals
        else None
    )
    g_cumsum_shape = (jax.ShapeDtypeStruct((H, B, T, K_PAD), jnp.float32) if store_residuals else None)
    chunk_h_shape = (jax.ShapeDtypeStruct((H, B, NT, K_PAD, V_ALIGNED), jnp.float32) if store_chunk_h else None)

    grid = (H // MB, B, NT)
    if packed_metadata:
        native_kernel = _fwd_mega_kernel_native_segids_packed
        scalar_prefetch_count = 1
        packed_meta = (
            chunk_kind_padded.astype(jnp.int32)
            | (seg_first_padded.astype(jnp.int32) << jnp.int32(3))
            | (seg_last_padded.astype(jnp.int32) << jnp.int32(17))
        )
        scalar_inputs = (packed_meta,)
    else:
        native_kernel = _fwd_mega_kernel_native_segids
        scalar_prefetch_count = 3
        scalar_inputs = (chunk_kind_padded, seg_first_padded, seg_last_padded)

    o_out, ht_out, Aqk_out, Akk_out, g_cumsum_out, chunk_h_out = pl.pallas_call(
        functools.partial(
            native_kernel, NT=NT, BT=BT, N_max=N_max, scale=scale, cumsum_scale=_RCP_LN2, MB=MB, K_PAD=K_PAD,
            V_PAD=V_ALIGNED, OUTPUT_PRECISION=_prec, safe_gate=safe_gate, NORMALIZE_QK=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel, lower_bound=lower_bound, USE_NEUMANN=use_neumann, QK_BC=qk_bc,
            INV_BC=inv_bc, SKIP_STAGE4_MASK=skip_stage4_mask, PACK_HEAD_INV=pack_head_inv,
            CLIP_BETA_IN_KERNEL=clip_beta_in_kernel, PACKED_METADATA=packed_metadata, HAS_H0=has_h0,
            STORE_RESIDUALS=store_residuals, STORE_H=store_chunk_h, STORE_FINAL_STATE=store_final_state,
            BATCH_FIRST=batch_first, MANUAL_H0_DMA=manual_h0_dma, MANUAL_HT_DMA=manual_ht_dma,
            OVERLAP_H0_DMA=overlap_h0_dma, OVERLAP_HT_DMA=overlap_ht_dma, RESIDUAL_CHUNK_LAYOUT=residual_chunk_layout,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((B, T, H, V_ALIGNED) if batch_first else (H, B, T, V_ALIGNED), v.dtype),
            (jax.ShapeDtypeStruct((N_max, H, B, K_PAD, V_ALIGNED), jnp.float32) if store_final_state else None),
            aqk_shape, akk_shape, g_cumsum_shape, chunk_h_shape,
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=scalar_prefetch_count,
            grid=grid,
            in_specs=[seg_spec, q_spec, k_spec, v_spec, g_spec, beta_spec, h0_spec, alog_spec, dtbias_spec],
            out_specs=[o_spec, ht_spec, aqk_spec, akk_spec, g_cumsum_spec, chunk_h_spec],
            scratch_shapes=[
                pltpu.VMEM((MB, K_PAD, V_ALIGNED), jnp.float32), pltpu.VMEM((128,), jnp.int32),
                pltpu.VMEM((MB, K_PAD, V_ALIGNED), jnp.float32), pltpu.SemaphoreType.DMA,
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"), disable_bounds_checks=True,
            vmem_limit_bytes=(60 * 1024 * 1024) if MB > 4 else None,
        ),
    )(*scalar_inputs, segment_ids, q_t, k_t, v_t, g_t, beta_t, h0_in, A_scale_in, db_in)

    o_out = o_out[..., :V]
    if ht_out is not None:
        ht_out = ht_out[:, :, :, :K, :V].transpose(2, 0, 1, 3, 4)

    final_state = ht_out if store_final_state else None

    if g_cumsum_out is not None and K_PAD > K:
        g_cumsum_out = g_cumsum_out[:, :, :, :K]

    if chunk_h_out is not None:
        chunk_h_out = chunk_h_out[:, :, :, :K, :V]
    return (o_out, final_state, g_cumsum_out, Aqk_out, Akk_out, None, None, None, None, None, chunk_h_out, None)


_chunk_kda_fwd_native_segids = jax.jit(
    _chunk_kda_fwd_native_segids_impl, static_argnames=_NATIVE_SEGIDS_STATIC_ARGNAMES,
)
