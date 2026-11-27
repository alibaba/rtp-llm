"""Sparse paged FP8 attention for M3 Pro prefill and decode/verify.

The first implementation is a numerically direct Triton online-softmax kernel.
It consumes raw E4M3 Q/K and the shared main-K cache; V loads alias channels
``0:192`` of each K row.  It is intentionally model-local and accepts explicit
query metadata so the same implementation covers packed prefill and multi-token
target verification without CPU synchronization.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from .contracts import (
    INDEX_Q_HEADS,
    MAIN_Q_HEADS,
    MAIN_QK_DIM,
    MAIN_V_DIM,
    Q_HEADS_PER_INDEX_HEAD,
    SPARSE_BLOCK_SIZE,
    require_cuda_contiguous_last_dim,
    require_cuda_contiguous_on_device,
    require_e4m3,
)

_TL_MAIN_Q_HEADS = tl.constexpr(128)
_TL_MAIN_QK_DIM = tl.constexpr(256)
_TL_MAIN_V_DIM = tl.constexpr(192)
_TL_Q_HEADS_PER_INDEX_HEAD = tl.constexpr(8)
_TL_SPARSE_BLOCK_SIZE = tl.constexpr(16)


@triton.jit
def _plan_shared_prefill_pages(
    BLOCK_TABLE,
    SELECTED_BLOCKS,
    QUERY_BATCH_IDS,
    QUERY_POSITIONS,
    SEQUENCE_LENGTHS,
    PAGE_PLAN,
    table_stride_b,
    table_stride_page,
    selected_stride_m,
    selected_stride_k,
    num_requests,
    table_width,
    num_pages,
    TOPK: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    selected_idx = tl.arange(0, TOPK)
    batch = tl.load(QUERY_BATCH_IDS + query).to(tl.int64)
    valid_batch = (batch >= 0) & (batch < num_requests)
    seq_len = tl.load(SEQUENCE_LENGTHS + batch, mask=valid_batch, other=0).to(tl.int64)
    query_pos = tl.load(QUERY_POSITIONS + query).to(tl.int64)
    visible_end = tl.minimum(query_pos + 1, seq_len)
    logical = tl.load(
        SELECTED_BLOCKS + query * selected_stride_m + selected_idx * selected_stride_k
    ).to(tl.int64)
    valid_logical = (logical >= 0) & (logical < table_width)
    physical = tl.load(
        BLOCK_TABLE + batch * table_stride_b + logical * table_stride_page,
        mask=valid_batch & valid_logical,
        other=-1,
    ).to(tl.int64)
    valid_page = valid_batch & valid_logical & (physical >= 0) & (physical < num_pages)
    token_start = logical * _TL_SPARSE_BLOCK_SIZE
    visible_tokens = tl.minimum(
        tl.where(visible_end > token_start, visible_end - token_start, 0), _TL_SPARSE_BLOCK_SIZE
    ).to(tl.int32)
    # High bits encode the physical page, low five bits the visible token count.
    descriptor = tl.where(valid_page & (visible_tokens > 0), (physical.to(tl.int32) << 5) | visible_tokens, 0)
    tl.store(PAGE_PLAN + query * TOPK + selected_idx, descriptor)


@triton.jit
def _sparse_attention_kernel(
    Q,
    MAIN_CACHE,
    BLOCK_TABLE,
    SELECTED_BLOCKS,
    QUERY_BATCH_IDS,
    QUERY_POSITIONS,
    SEQUENCE_LENGTHS,
    Q_SCALE,
    K_SCALE,
    PAGE_PLAN,
    OUT,
    q_stride_m,
    q_stride_h,
    q_stride_d,
    cache_stride_page,
    cache_stride_token,
    cache_stride_d,
    scale_stride_page,
    scale_stride_token,
    table_stride_b,
    table_stride_page,
    selected_stride_m,
    selected_stride_h,
    selected_stride_k,
    out_stride_m,
    out_stride_h,
    out_stride_d,
    num_queries,
    num_pages,
    num_requests,
    table_width,
    page_size: tl.constexpr,
    TOPK: tl.constexpr,
    qk_scale: tl.constexpr,
    HAS_Q_SCALE: tl.constexpr,
    HAS_K_SCALE: tl.constexpr,
    BLOCK_QK: tl.constexpr,
    BLOCK_T: tl.constexpr,
    Q_GROUP: tl.constexpr,
    V_TILE: tl.constexpr,
    INDEX_DTYPE: tl.constexpr,
    HAS_PAGE_PLAN: tl.constexpr,
    HEAD_GROUPS_CONTIGUOUS: tl.constexpr,
    INTERLEAVE_QUERY_PAIRS: tl.constexpr,
    TRIM_VALUE_PADDING: tl.constexpr,
):
    if HEAD_GROUPS_CONTIGUOUS:
        groups: tl.constexpr = _TL_MAIN_Q_HEADS // Q_GROUP
        block = tl.program_id(0)
        if INTERLEAVE_QUERY_PAIRS:
            query = (block // (groups * 2)) * 2 + block % 2
            q_group = (block % (groups * 2)) // 2
        else:
            query = block // groups
            q_group = block % groups
    else:
        query = tl.program_id(0)
        q_group = tl.program_id(1)
    if Q_GROUP > _TL_Q_HEADS_PER_INDEX_HEAD:
        index_head = 0  # Shared selection has zero head stride.
    else:
        index_head = q_group // (_TL_Q_HEADS_PER_INDEX_HEAD // Q_GROUP)
    value_tile = tl.program_id(2)
    if query >= num_queries:
        return
    # FIX (int64 query-row offsets, restored from the Oct 2026 optimization
    # attention_reuse_k.py): production prefill reaches 160K queries; Q/OUT
    # row offsets then exceed INT32 (160K*128*256), which wraps and faults.
    # Keep every query-row address calculation in INT64 even when metadata
    # tensors are INT32.
    query = query.to(tl.int64)

    raw_batch = tl.load(QUERY_BATCH_IDS + query).to(INDEX_DTYPE)
    valid_batch = (raw_batch >= 0) & (raw_batch < num_requests)
    batch = tl.where(valid_batch, raw_batch, 0)
    query_pos = tl.load(QUERY_POSITIONS + query).to(INDEX_DTYPE)
    seq_len = tl.load(SEQUENCE_LENGTHS + batch, mask=valid_batch, other=0).to(
        INDEX_DTYPE
    )
    visible_end = tl.minimum(query_pos + 1, seq_len)
    q_in_group = tl.arange(0, Q_GROUP)
    q_head = q_group * Q_GROUP + q_in_group
    qk_d = tl.arange(0, BLOCK_QK)
    v_in_tile = tl.arange(0, V_TILE)
    v_d = value_tile * V_TILE + v_in_tile
    token_in_block = tl.arange(0, BLOCK_T)
    q = tl.load(
        Q
        + query * q_stride_m
        + q_head[:, None] * q_stride_h
        + qk_d[None, :] * q_stride_d,
        mask=(q_head[:, None] < _TL_MAIN_Q_HEADS) & (qk_d[None, :] < _TL_MAIN_QK_DIM),
        other=0.0,
    )
    query_scale = tl.full((Q_GROUP,), 1.0, tl.float32)
    if HAS_Q_SCALE:
        query_scale = tl.load(Q_SCALE + query * _TL_MAIN_Q_HEADS + q_head).to(
            tl.float32
        )

    running_max = tl.full((Q_GROUP,), float("-inf"), tl.float32)
    running_sum = tl.zeros((Q_GROUP,), tl.float32)
    accumulator = tl.zeros((Q_GROUP, V_TILE), tl.float32)
    if TRIM_VALUE_PADDING:
        tail_d = 128 + tl.arange(0, 64)
        tail_accumulator = tl.zeros((Q_GROUP, 64), tl.float32)

    # Keep this as a loop in generated code.  Unrolling the production TopK=128
    # case makes cold Triton compilation take minutes and bloats the kernel.
    for selected_idx in range(0, TOPK):
        if HAS_PAGE_PLAN:
            descriptor = tl.load(PAGE_PLAN + query * TOPK + selected_idx)
            physical_page = (descriptor >> 5).to(INDEX_DTYPE)
            in_page = token_in_block
            valid_token = token_in_block < (descriptor & 31)
        else:
            sparse_block = tl.load(
                SELECTED_BLOCKS
                + query * selected_stride_m
                + index_head * selected_stride_h
                + selected_idx * selected_stride_k,
            ).to(INDEX_DTYPE)
            token_pos = sparse_block * _TL_SPARSE_BLOCK_SIZE + token_in_block
            if page_size == _TL_SPARSE_BLOCK_SIZE:
                logical_page = sparse_block
                in_page = token_in_block
                page_in_range = (sparse_block >= 0) & (logical_page < table_width)
                physical_page = tl.load(
                    BLOCK_TABLE + batch * table_stride_b + logical_page * table_stride_page,
                    mask=valid_batch & page_in_range,
                    other=-1,
                ).to(INDEX_DTYPE)
            elif page_size == 64:
                logical_page = sparse_block // 4
                in_page = (sparse_block % 4) * 16 + token_in_block
                page_in_range = (sparse_block >= 0) & (logical_page < table_width)
                physical_page = tl.load(
                    BLOCK_TABLE + batch * table_stride_b + logical_page * table_stride_page,
                    mask=valid_batch & page_in_range,
                    other=-1,
                ).to(INDEX_DTYPE)
            elif page_size == 8:
                logical_page_0 = sparse_block * 2
                page_0_in_range = (sparse_block >= 0) & (logical_page_0 < table_width)
                page_1_in_range = (sparse_block >= 0) & (logical_page_0 + 1 < table_width)
                physical_page_0 = tl.load(
                    BLOCK_TABLE
                    + batch * table_stride_b
                    + logical_page_0 * table_stride_page,
                    mask=valid_batch & page_0_in_range,
                    other=-1,
                ).to(INDEX_DTYPE)
                physical_page_1 = tl.load(
                    BLOCK_TABLE
                    + batch * table_stride_b
                    + (logical_page_0 + 1) * table_stride_page,
                    mask=valid_batch & page_1_in_range,
                    other=-1,
                ).to(INDEX_DTYPE)
                second_page = token_in_block >= 8
                in_page = token_in_block % 8
                page_in_range = tl.where(second_page, page_1_in_range, page_0_in_range)
                physical_page = tl.where(second_page, physical_page_1, physical_page_0)
            else:
                logical_page = token_pos // page_size
                in_page = token_pos % page_size
                page_in_range = (sparse_block >= 0) & (logical_page < table_width)
                physical_page = tl.load(
                    BLOCK_TABLE + batch * table_stride_b + logical_page * table_stride_page,
                    mask=valid_batch & page_in_range,
                    other=-1,
                ).to(INDEX_DTYPE)
            valid_token = (
                (token_in_block < _TL_SPARSE_BLOCK_SIZE)
                & valid_batch
                & (token_pos >= 0)
                & (token_pos < visible_end)
                & page_in_range
                & (physical_page >= 0)
                & (physical_page < num_pages)
            )
        if page_size == _TL_SPARSE_BLOCK_SIZE or page_size == 64:
            k_page_offset = physical_page * cache_stride_page
            v_page_offset = physical_page * cache_stride_page
        else:
            k_page_offset = physical_page[None, :] * cache_stride_page
            v_page_offset = physical_page[:, None] * cache_stride_page

        k = tl.load(
            MAIN_CACHE
            + k_page_offset
            + in_page[None, :] * cache_stride_token
            + qk_d[:, None] * cache_stride_d,
            mask=valid_token[None, :] & (qk_d[:, None] < _TL_MAIN_QK_DIM),
            other=0.0,
        )
        key_scale = tl.full((BLOCK_T,), 1.0, tl.float32)
        if HAS_K_SCALE:
            key_scale = tl.load(
                K_SCALE
                + physical_page * scale_stride_page
                + in_page * scale_stride_token,
                mask=valid_token,
                other=0.0,
            ).to(tl.float32)
        scores = (
            tl.dot(q, k, out_dtype=tl.float32)
            * qk_scale
            * query_scale[:, None]
            * key_scale[None, :]
        )
        scores = tl.where(valid_token[None, :], scores, float("-inf"))
        block_max = tl.max(scores, axis=1)
        new_max = tl.maximum(running_max, block_max)
        alpha = tl.where(
            running_max == float("-inf"),
            0.0,
            tl.exp2((running_max - new_max) * 1.4426950408889634),
        )
        probability = tl.where(
            valid_token[None, :],
            tl.exp2((scores - new_max[:, None]) * 1.4426950408889634),
            0.0,
        )
        v_base = MAIN_CACHE + v_page_offset + in_page[:, None] * cache_stride_token
        v = tl.load(
            v_base + v_d[None, :] * cache_stride_d,
            mask=valid_token[:, None] & (v_d[None, :] < _TL_MAIN_V_DIM),
            other=0.0,
        ).to(tl.bfloat16)
        # Reassociate the per-token dequantization scale onto the much smaller
        # [head, token] operand.  This is algebraically identical to scaling
        # [token, value] and cuts scaled elements from 16*V_TILE to 8*16.
        probability_for_dot = probability.to(tl.bfloat16)
        if HAS_K_SCALE:
            probability_for_dot = (probability * key_scale[None, :]).to(tl.bfloat16)
        accumulator = accumulator * alpha[:, None] + tl.dot(
            probability_for_dot, v, out_dtype=tl.float32
        )
        if TRIM_VALUE_PADDING:
            # Reuse the same probability and keep the per-page update order.
            tail_v = tl.load(
                v_base + tail_d[None, :] * cache_stride_d,
                mask=valid_token[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            tail_accumulator = tail_accumulator * alpha[:, None] + tl.dot(
                probability_for_dot, tail_v, out_dtype=tl.float32
            )
        running_sum = running_sum * alpha + tl.sum(probability, axis=1)
        running_max = new_max

    output = tl.where(
        running_sum[:, None] > 0.0,
        accumulator / running_sum[:, None],
        0.0,
    )
    tl.store(
        OUT
        + query * out_stride_m
        + q_head[:, None] * out_stride_h
        + v_d[None, :] * out_stride_d,
        output,
        mask=(q_head[:, None] < _TL_MAIN_Q_HEADS) & (v_d[None, :] < _TL_MAIN_V_DIM),
    )
    if TRIM_VALUE_PADDING:
        tail_output = tl.where(
            running_sum[:, None] > 0.0,
            tail_accumulator / running_sum[:, None],
            0.0,
        )
        tl.store(
            OUT
            + query * out_stride_m
            + q_head[:, None] * out_stride_h
            + tail_d[None, :] * out_stride_d,
            tail_output,
        )


@triton.jit
def _sparse_attention_split_partial_kernel(
    Q,
    MAIN_CACHE,
    BLOCK_TABLE,
    SELECTED_BLOCKS,
    QUERY_BATCH_IDS,
    QUERY_POSITIONS,
    SEQUENCE_LENGTHS,
    Q_SCALE,
    K_SCALE,
    PARTIAL_MAX,
    PARTIAL_SUM,
    PARTIAL_ACC,
    q_stride_m,
    q_stride_h,
    q_stride_d,
    cache_stride_page,
    cache_stride_token,
    cache_stride_d,
    scale_stride_page,
    scale_stride_token,
    table_stride_b,
    table_stride_page,
    selected_stride_m,
    selected_stride_h,
    selected_stride_k,
    num_queries,
    num_pages,
    num_requests,
    table_width,
    page_size: tl.constexpr,
    qk_scale: tl.constexpr,
    HAS_Q_SCALE: tl.constexpr,
    HAS_K_SCALE: tl.constexpr,
    SPLIT: tl.constexpr,
    CHUNK: tl.constexpr,
    V_TILE: tl.constexpr,
    INDEX_DTYPE: tl.constexpr,
    PV_DTYPE: tl.constexpr,
    NORMALIZE_PV_SCALE: tl.constexpr,
    HEAD_TILE: tl.constexpr = 8,
    PREFETCH_PAGE_IDS: tl.constexpr = False,
):
    """Compute independently normalized attention partitions."""
    packed_query = tl.program_id(0)
    split = packed_query % SPLIT
    query = packed_query // SPLIT
    index_head = tl.program_id(1)
    value_tile = tl.program_id(2)
    if query >= num_queries:
        return
    # FIX (int64 query-row offsets, restored from the Oct 2026 optimization
    # attention_reuse_k.py): production prefill reaches 160K queries; Q/OUT
    # row offsets then exceed INT32 (160K*128*256), which wraps and faults.
    # Keep every query-row address calculation in INT64 even when metadata
    # tensors are INT32.
    query = query.to(tl.int64)
    raw_batch = tl.load(QUERY_BATCH_IDS + query).to(INDEX_DTYPE)
    valid_batch = (raw_batch >= 0) & (raw_batch < num_requests)
    batch = tl.where(valid_batch, raw_batch, 0)
    query_pos = tl.load(QUERY_POSITIONS + query).to(INDEX_DTYPE)
    seq_len = tl.load(SEQUENCE_LENGTHS + batch, mask=valid_batch, other=0).to(
        INDEX_DTYPE
    )
    visible_end = tl.minimum(query_pos + 1, seq_len)
    q_head = index_head * HEAD_TILE + tl.arange(0, HEAD_TILE)
    qk_d = tl.arange(0, 256)
    token_in_block = tl.arange(0, 16)
    v_d = value_tile * V_TILE + tl.arange(0, V_TILE)
    q = tl.load(
        Q
        + query * q_stride_m
        + q_head[:, None] * q_stride_h
        + qk_d[None, :] * q_stride_d
    )
    query_scale = tl.full((HEAD_TILE,), 1.0, tl.float32)
    if HAS_Q_SCALE:
        query_scale = tl.load(Q_SCALE + query * 128 + q_head).to(tl.float32)
    running_max = tl.full((HEAD_TILE,), float("-inf"), tl.float32)
    running_sum = tl.zeros((HEAD_TILE,), tl.float32)
    accumulator = tl.zeros((HEAD_TILE, V_TILE), tl.float32)
    if PREFETCH_PAGE_IDS:
        selected_indices = split * CHUNK + tl.arange(0, CHUNK)
        logical_pages = tl.load(
            SELECTED_BLOCKS + query * selected_stride_m + selected_indices * selected_stride_k,
        ).to(INDEX_DTYPE)
        in_range = (logical_pages >= 0) & (logical_pages < table_width)
        physical_pages = tl.load(
            BLOCK_TABLE + batch * table_stride_b + logical_pages * table_stride_page,
            mask=valid_batch & in_range,
            other=-1,
        ).to(INDEX_DTYPE)
    for local_idx in range(0, CHUNK):
        selected_idx = split * CHUNK + local_idx
        if PREFETCH_PAGE_IDS:
            lane = tl.arange(0, 1) + local_idx
            sparse_block = tl.sum(tl.gather(logical_pages, lane, 0), 0)
        else:
            sparse_block = tl.load(
                SELECTED_BLOCKS
                + query * selected_stride_m
                + index_head * selected_stride_h
                + selected_idx * selected_stride_k
            ).to(INDEX_DTYPE)
        token_pos = sparse_block * 16 + token_in_block
        if page_size == 16:
            logical_page = sparse_block
            in_page = token_in_block
            page_in_range = (sparse_block >= 0) & (logical_page < table_width)
            if PREFETCH_PAGE_IDS:
                physical_page = tl.sum(tl.gather(physical_pages, lane, 0), 0)
            else:
                physical_page = tl.load(
                    BLOCK_TABLE + batch * table_stride_b + logical_page * table_stride_page,
                    mask=valid_batch & page_in_range,
                    other=-1,
                ).to(INDEX_DTYPE)
        elif page_size == 64:
            logical_page = sparse_block // 4
            in_page = (sparse_block % 4) * 16 + token_in_block
            page_in_range = (sparse_block >= 0) & (logical_page < table_width)
            physical_page = tl.load(
                BLOCK_TABLE + batch * table_stride_b + logical_page * table_stride_page,
                mask=valid_batch & page_in_range,
                other=-1,
            ).to(INDEX_DTYPE)
        elif page_size == 8:
            logical_page_0 = sparse_block * 2
            page_0_in_range = (sparse_block >= 0) & (logical_page_0 < table_width)
            page_1_in_range = (sparse_block >= 0) & (logical_page_0 + 1 < table_width)
            physical_page_0 = tl.load(
                BLOCK_TABLE
                + batch * table_stride_b
                + logical_page_0 * table_stride_page,
                mask=valid_batch & page_0_in_range,
                other=-1,
            ).to(INDEX_DTYPE)
            physical_page_1 = tl.load(
                BLOCK_TABLE
                + batch * table_stride_b
                + (logical_page_0 + 1) * table_stride_page,
                mask=valid_batch & page_1_in_range,
                other=-1,
            ).to(INDEX_DTYPE)
            second_page = token_in_block >= 8
            in_page = token_in_block % 8
            page_in_range = tl.where(second_page, page_1_in_range, page_0_in_range)
            physical_page = tl.where(second_page, physical_page_1, physical_page_0)
        else:
            logical_page = token_pos // page_size
            in_page = token_pos % page_size
            page_in_range = (sparse_block >= 0) & (logical_page < table_width)
            physical_page = tl.load(
                BLOCK_TABLE + batch * table_stride_b + logical_page * table_stride_page,
                mask=valid_batch & page_in_range,
                other=-1,
            ).to(INDEX_DTYPE)
        valid_token = (
            valid_batch
            & (token_pos >= 0)
            & (token_pos < visible_end)
            & page_in_range
            & (physical_page >= 0)
            & (physical_page < num_pages)
        )
        if page_size == 16 or page_size == 64:
            k_page_offset = physical_page * cache_stride_page
            v_page_offset = physical_page * cache_stride_page
        else:
            k_page_offset = physical_page[None, :] * cache_stride_page
            v_page_offset = physical_page[:, None] * cache_stride_page
        k = tl.load(
            MAIN_CACHE
            + k_page_offset
            + in_page[None, :] * cache_stride_token
            + qk_d[:, None] * cache_stride_d,
            mask=valid_token[None, :],
            other=0.0,
        )
        key_scale = tl.full((16,), 1.0, tl.float32)
        if HAS_K_SCALE:
            key_scale = tl.load(
                K_SCALE
                + physical_page * scale_stride_page
                + in_page * scale_stride_token,
                mask=valid_token,
                other=0.0,
            ).to(tl.float32)
        scores = (
            tl.dot(q, k, out_dtype=tl.float32)
            * qk_scale
            * query_scale[:, None]
            * key_scale[None, :]
        )
        scores = tl.where(valid_token[None, :], scores, float("-inf"))
        block_max = tl.max(scores, axis=1)
        new_max = tl.maximum(running_max, block_max)
        alpha = tl.where(
            running_max == float("-inf"),
            0.0,
            tl.exp2((running_max - new_max) * 1.4426950408889634),
        )
        probability = tl.where(
            valid_token[None, :],
            tl.exp2((scores - new_max[:, None]) * 1.4426950408889634),
            0.0,
        )
        value = tl.load(
            MAIN_CACHE
            + v_page_offset
            + in_page[:, None] * cache_stride_token
            + v_d[None, :] * cache_stride_d,
            mask=valid_token[:, None] & (v_d[None, :] < 192),
            other=0.0,
        ).to(PV_DTYPE)
        # Scale the 8x16 probability tile rather than the 16xV_TILE value tile.
        probability_for_dot = probability.to(PV_DTYPE)
        pv_output_scale = tl.full((), 1.0, tl.float32)
        if HAS_K_SCALE:
            if NORMALIZE_PV_SCALE:
                pv_output_scale = tl.max(tl.abs(key_scale), axis=0)
                safe_scale = tl.where(pv_output_scale > 0.0, pv_output_scale, 1.0)
                probability_for_dot = (
                    probability * (key_scale / safe_scale)[None, :]
                ).to(PV_DTYPE)
            else:
                probability_for_dot = (probability * key_scale[None, :]).to(PV_DTYPE)
        pv = tl.dot(probability_for_dot, value, out_dtype=tl.float32)
        if NORMALIZE_PV_SCALE:
            pv *= pv_output_scale
        accumulator = accumulator * alpha[:, None] + pv
        running_sum = running_sum * alpha + tl.sum(probability, axis=1)
        running_max = new_max
    partial_row = (query * 128 + q_head) * SPLIT + split
    if value_tile == 0:
        tl.store(PARTIAL_MAX + partial_row, running_max)
        tl.store(PARTIAL_SUM + partial_row, running_sum)
    tl.store(
        PARTIAL_ACC + partial_row[:, None] * 192 + v_d[None, :],
        accumulator,
        mask=v_d[None, :] < 192,
    )


@triton.jit
def _sparse_attention_split_reduce_kernel(
    PARTIAL_MAX,
    PARTIAL_SUM,
    PARTIAL_ACC,
    OUT,
    out_stride_m,
    out_stride_h,
    out_stride_d,
    SPLIT: tl.constexpr,
    V_TILE: tl.constexpr,
):
    query = tl.program_id(0)
    index_head = tl.program_id(1)
    value_tile = tl.program_id(2)
    q_head = index_head * 8 + tl.arange(0, 8)
    split = tl.arange(0, SPLIT)
    v_d = value_tile * V_TILE + tl.arange(0, V_TILE)
    partial_row = (query * 128 + q_head[:, None]) * SPLIT + split[None, :]
    partial_max = tl.load(PARTIAL_MAX + partial_row)
    partial_sum = tl.load(PARTIAL_SUM + partial_row)
    global_max = tl.max(partial_max, axis=1)
    weight = tl.exp2((partial_max - global_max[:, None]) * 1.4426950408889634)
    denominator = tl.sum(partial_sum * weight, axis=1)
    partial_acc = tl.load(
        PARTIAL_ACC + partial_row[:, :, None] * 192 + v_d[None, None, :],
        mask=v_d[None, None, :] < 192,
        other=0.0,
    )
    numerator = tl.sum(partial_acc * weight[:, :, None], axis=1)
    output = tl.where(denominator[:, None] > 0.0, numerator / denominator[:, None], 0.0)
    tl.store(
        OUT
        + query * out_stride_m
        + q_head[:, None] * out_stride_h
        + v_d[None, :] * out_stride_d,
        output,
        mask=v_d[None, :] < 192,
    )


class M3ProSparseAttentionWorkspace(NamedTuple):
    """Reusable scratch buffers for the split decode/verify path.

    Decode Q1-Q4 keeps the partial accumulator in FP32.  Larger verify/prefill
    shapes use FP16 for the cross-kernel accumulator only; accumulation inside
    the partial kernel remains FP32.
    """

    partial_max: torch.Tensor
    partial_sum: torch.Tensor
    partial_acc: torch.Tensor


class _SplitConfig(NamedTuple):
    count: int
    value_tile: int
    partial_warps: int
    partial_stages: int
    reduce_warps: int


def _split_config(num_queries: int, topk: int) -> Optional[_SplitConfig]:
    """Return the measured SM103 TopK128 split route for a query shape."""
    if num_queries <= 0 or num_queries > 256 or topk != 128:
        return None
    if num_queries == 1:
        return _SplitConfig(16, 128, 4, 1, 4)
    if num_queries == 2:
        return _SplitConfig(16, 128, 2, 1, 8)
    if num_queries == 3:
        return _SplitConfig(8, 128, 2, 2, 2)
    if num_queries == 4:
        return _SplitConfig(8, 128, 2, 1, 2)
    if num_queries == 5:
        return _SplitConfig(16, 256, 1, 1, 4)
    if num_queries == 6:
        return _SplitConfig(8, 256, 1, 1, 8)
    if num_queries == 7:
        return _SplitConfig(8, 256, 1, 1, 2)
    if num_queries <= 9:
        return _SplitConfig(8, 256, 1, 1, 8)
    if num_queries <= 13:
        return _SplitConfig(16, 256, 1, 1, 4)
    if num_queries == 14:
        return _SplitConfig(4, 256, 1, 1, 1)
    if num_queries <= 18:
        return _SplitConfig(4, 256, 1, 1, 4)
    if num_queries <= 32:
        return _SplitConfig(16, 256, 1, 1, 4)
    if num_queries == 33:
        return _SplitConfig(2, 256, 1, 1, 1)
    if num_queries <= 37:
        return _SplitConfig(8, 256, 1, 1, 2)
    if num_queries == 38:
        return _SplitConfig(16, 256, 1, 1, 8)
    if num_queries <= 56:
        return _SplitConfig(16, 256, 1, 1, 4)
    if num_queries <= 112:
        return _SplitConfig(8, 256, 1, 1, 2)
    if num_queries <= 120:
        return _SplitConfig(8, 256, 1, 1, 8)
    if num_queries <= 240:
        return _SplitConfig(4, 256, 1, 1, 4)
    if num_queries <= 249:
        return _SplitConfig(4, 256, 1, 1, 8)
    return _SplitConfig(2, 256, 1, 1, 1)


def _index_dtype(*tensors: torch.Tensor):
    """Keep the common INT32 address path without truncating INT64 metadata."""
    return (
        tl.int64 if any(tensor.dtype == torch.int64 for tensor in tensors) else tl.int32
    )


def m3pro_sparse_attention_workspace(
    q: torch.Tensor, selected_blocks: torch.Tensor
) -> Optional[M3ProSparseAttentionWorkspace]:
    """Allocate reusable scratch for a fixed query-count/TopK launch shape.

    Model integration should allocate this once and reuse it with
    :func:`m3pro_sparse_attention_out` on the same CUDA stream.  Concurrent
    launches need distinct workspaces.
    """
    config = _split_config(q.shape[0], selected_blocks.shape[-1])
    if config is None:
        return None
    split_k = config.count
    partial_max = torch.empty(
        (q.shape[0], MAIN_Q_HEADS, split_k), dtype=torch.float32, device=q.device
    )
    partial_sum = torch.empty_like(partial_max)
    partial_acc_dtype = torch.float32 if q.shape[0] <= 4 else torch.float16
    partial_acc = torch.empty(
        (q.shape[0], MAIN_Q_HEADS, split_k, MAIN_V_DIM),
        dtype=partial_acc_dtype,
        device=q.device,
    )
    return M3ProSparseAttentionWorkspace(partial_max, partial_sum, partial_acc)


def _selection_strides(selected_blocks: torch.Tensor) -> tuple[int, int, int]:
    """Return row/head/topk strides for shared or legacy per-head selection."""
    if selected_blocks.dim() == 2:
        return selected_blocks.stride(0), 0, selected_blocks.stride(1)
    return (
        selected_blocks.stride(0),
        selected_blocks.stride(1),
        selected_blocks.stride(2),
    )


def _validate_attention_inputs(
    q: torch.Tensor,
    main_cache: torch.Tensor,
    block_table: torch.Tensor,
    selected_blocks: torch.Tensor,
    query_batch_ids: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    page_size: int,
) -> None:
    require_e4m3(q, "q")
    require_e4m3(main_cache, "main_cache")
    require_cuda_contiguous_last_dim(q, "q")
    require_cuda_contiguous_last_dim(main_cache, "main_cache")
    if main_cache.device != q.device:
        raise ValueError("main_cache must be on the same device as q")
    if q.dim() != 3 or tuple(q.shape[1:]) != (MAIN_Q_HEADS, MAIN_QK_DIM):
        raise ValueError(f"q must have shape [queries,{MAIN_Q_HEADS},{MAIN_QK_DIM}]")
    if main_cache.dim() != 3 or tuple(main_cache.shape[1:]) != (
        page_size,
        MAIN_QK_DIM,
    ):
        raise ValueError(
            f"main_cache must have shape [pages,{page_size},{MAIN_QK_DIM}]"
        )
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    if block_table.dim() != 2 or block_table.dtype not in (torch.int32, torch.int64):
        raise TypeError("block_table must be a 2-D int32/int64 tensor")
    require_cuda_contiguous_on_device(block_table, "block_table", q.device)
    shared_selection = (
        selected_blocks.dim() == 2 and selected_blocks.shape[0] == q.shape[0]
    )
    per_head_selection = selected_blocks.dim() == 3 and selected_blocks.shape[:2] == (
        q.shape[0],
        INDEX_Q_HEADS,
    )
    if not shared_selection and not per_head_selection:
        raise ValueError(
            "selected_blocks must have shape [queries,topk] or "
            f"[queries,{INDEX_Q_HEADS},topk]"
        )
    if selected_blocks.dtype not in (torch.int32, torch.int64):
        raise TypeError("selected_blocks must be int32 or int64")
    require_cuda_contiguous_on_device(selected_blocks, "selected_blocks", q.device)
    m = q.shape[0]
    for tensor, name in (
        (query_batch_ids, "query_batch_ids"),
        (query_positions, "query_positions"),
    ):
        if tensor.dim() != 1 or tensor.numel() != m:
            raise ValueError(f"{name} must be a CUDA vector with {m} entries")
        if tensor.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"{name} must be int32 or int64")
        require_cuda_contiguous_on_device(tensor, name, q.device)
    if (
        sequence_lengths.dim() != 1
        or sequence_lengths.numel() != block_table.shape[0]
        or not sequence_lengths.is_cuda
    ):
        raise ValueError("sequence_lengths must have one CUDA entry per request")
    if sequence_lengths.dtype not in (torch.int32, torch.int64):
        raise TypeError("sequence_lengths must be int32 or int64")
    require_cuda_contiguous_on_device(sequence_lengths, "sequence_lengths", q.device)
    if m and sequence_lengths.numel() == 0:
        raise ValueError("non-empty queries require at least one request")


@torch.no_grad()
def m3pro_sparse_attention(
    q: torch.Tensor,
    main_cache: torch.Tensor,
    block_table: torch.Tensor,
    selected_blocks: torch.Tensor,
    query_batch_ids: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    *,
    page_size: int,
    qk_scale: float = MAIN_QK_DIM**-0.5,
    output_dtype: torch.dtype = torch.bfloat16,
    query_scale: Optional[torch.Tensor] = None,
    key_scale_cache: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    workspace: Optional[M3ProSparseAttentionWorkspace] = None,
    validate_inputs: bool = True,
    enable_decode_head_tile_16: bool = False,
    prefetch_decode_page_ids: bool = False,
    enable_prefill_pair_query_order: bool = False,
) -> torch.Tensor:
    """Run checked attention or launch into prevalidated reusable buffers.

    Model integration should make one checked setup call, then use the alias
    :func:`m3pro_sparse_attention_out` with ``validate_inputs=False`` inside
    the decode loop.  A workspace may only be reused serially on one stream.
    """
    if validate_inputs:
        _validate_attention_inputs(
            q,
            main_cache,
            block_table,
            selected_blocks,
            query_batch_ids,
            query_positions,
            sequence_lengths,
            page_size,
        )
        if output_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError("output_dtype must be BF16, FP16, or FP32")
        if query_scale is not None and query_scale.shape != q.shape[:2]:
            raise ValueError("query_scale must have shape [queries,128]")
        if query_scale is not None and query_scale.dtype != torch.float32:
            raise TypeError("query_scale must be FP32")
        if query_scale is not None:
            require_cuda_contiguous_on_device(query_scale, "query_scale", q.device)
        if (
            key_scale_cache is not None
            and key_scale_cache.shape != main_cache.shape[:2]
        ):
            raise ValueError("key_scale_cache must have shape [pages,page_size]")
        if key_scale_cache is not None and key_scale_cache.dtype != torch.float32:
            raise TypeError("key_scale_cache must be FP32")
        if key_scale_cache is not None:
            require_cuda_contiguous_last_dim(key_scale_cache, "key_scale_cache")
            if key_scale_cache.device != q.device:
                raise ValueError("key_scale_cache must be on the same device as q")

    expected_output_shape = (q.shape[0], MAIN_Q_HEADS, MAIN_V_DIM)
    if output is None:
        if not validate_inputs:
            raise ValueError("prevalidated hot path requires output")
        output = torch.empty(expected_output_shape, dtype=output_dtype, device=q.device)
    elif validate_inputs:
        if output.shape != expected_output_shape:
            raise ValueError(f"output must have shape {expected_output_shape}")
        if output.dtype != output_dtype:
            raise TypeError("output dtype must match output_dtype")
        require_cuda_contiguous_last_dim(output, "output")
        if output.device != q.device:
            raise ValueError("output must be on the same device as q")

    split_config = _split_config(q.shape[0], selected_blocks.shape[-1])
    split_k = split_config.count if split_config is not None else 0
    if split_config is not None:
        if workspace is None:
            if not validate_inputs:
                raise ValueError("prevalidated split attention requires workspace")
            workspace = m3pro_sparse_attention_workspace(q, selected_blocks)
        assert workspace is not None
        if validate_inputs:
            expected_shapes = (
                (q.shape[0], MAIN_Q_HEADS, split_k),
                (q.shape[0], MAIN_Q_HEADS, split_k),
                (q.shape[0], MAIN_Q_HEADS, split_k, MAIN_V_DIM),
            )
            partial_acc_dtype = torch.float32 if q.shape[0] <= 4 else torch.float16
            expected_dtypes = (torch.float32, torch.float32, partial_acc_dtype)
            for tensor, name, expected_shape, expected_dtype in zip(
                workspace,
                (
                    "workspace.partial_max",
                    "workspace.partial_sum",
                    "workspace.partial_acc",
                ),
                expected_shapes,
                expected_dtypes,
            ):
                if tensor.shape != expected_shape:
                    raise ValueError(f"{name} must have shape {expected_shape}")
                if tensor.dtype != expected_dtype:
                    raise TypeError(f"{name} must be {expected_dtype}")
                require_cuda_contiguous_on_device(tensor, name, q.device)
    elif validate_inputs and workspace is not None:
        raise ValueError("workspace is only valid for queries<=256 and topk=128")

    if output.numel() == 0:
        return output
    topk = selected_blocks.shape[-1]
    selected_stride_m, selected_stride_h, selected_stride_k = _selection_strides(
        selected_blocks
    )
    index_dtype = _index_dtype(
        block_table,
        selected_blocks,
        query_batch_ids,
        query_positions,
        sequence_lengths,
    )
    if split_config is not None:
        assert workspace is not None
        split_value_tile = split_config.value_tile
        split_num_warps = split_config.partial_warps
        split_num_stages = split_config.partial_stages
        reduce_num_warps = split_config.reduce_warps
        # Q5 is launch/merge bound: FP16 PV is timing-neutral there, so keep
        # the established BF16 rounding boundary.  Q6+ has a measured gain.
        pv_dtype = tl.bfloat16 if q.shape[0] <= 5 else tl.float16
        normalize_pv_scale = q.shape[0] > 5
        partial_launch_options = {
            "num_warps": split_num_warps,
            "num_stages": split_num_stages,
        }
        if q.shape[0] > 5:
            partial_launch_options["maxnreg"] = 200
        head_tile = Q_HEADS_PER_INDEX_HEAD
        if (
            enable_decode_head_tile_16
            and q.shape[0] in (80, 120, 128, 192)
            and selected_blocks.ndim == 2
            and page_size == SPARSE_BLOCK_SIZE
            and query_scale is not None
            and key_scale_cache is not None
            and torch.cuda.get_device_capability(q.device) == (10, 3)
        ):
            head_tile = 16
            partial_launch_options["num_warps"] = 2
        partial_max, partial_sum, partial_acc = workspace
        _sparse_attention_split_partial_kernel[
            (
                q.shape[0] * split_k,
                MAIN_Q_HEADS // head_tile,
                triton.cdiv(MAIN_V_DIM, split_value_tile),
            )
        ](
            q,
            main_cache,
            block_table,
            selected_blocks,
            query_batch_ids,
            query_positions,
            sequence_lengths,
            query_scale if query_scale is not None else q,
            key_scale_cache if key_scale_cache is not None else main_cache,
            partial_max,
            partial_sum,
            partial_acc,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            main_cache.stride(0),
            main_cache.stride(1),
            main_cache.stride(2),
            key_scale_cache.stride(0) if key_scale_cache is not None else 0,
            key_scale_cache.stride(1) if key_scale_cache is not None else 0,
            block_table.stride(0),
            block_table.stride(1),
            selected_stride_m,
            selected_stride_h,
            selected_stride_k,
            q.shape[0],
            main_cache.shape[0],
            sequence_lengths.numel(),
            block_table.shape[1],
            page_size=page_size,
            qk_scale=float(qk_scale),
            HAS_Q_SCALE=query_scale is not None,
            HAS_K_SCALE=key_scale_cache is not None,
            SPLIT=split_k,
            CHUNK=128 // split_k,
            V_TILE=split_value_tile,
            INDEX_DTYPE=index_dtype,
            PV_DTYPE=pv_dtype,
            NORMALIZE_PV_SCALE=normalize_pv_scale,
            HEAD_TILE=head_tile,
            PREFETCH_PAGE_IDS=prefetch_decode_page_ids and head_tile == 16,
            **partial_launch_options,
        )
        _sparse_attention_split_reduce_kernel[
            (
                q.shape[0],
                INDEX_Q_HEADS,
                triton.cdiv(MAIN_V_DIM, split_value_tile),
            )
        ](
            partial_max,
            partial_sum,
            partial_acc,
            output,
            output.stride(0),
            output.stride(1),
            output.stride(2),
            SPLIT=split_k,
            V_TILE=split_value_tile,
            num_warps=reduce_num_warps,
        )
        return output
    q_group = 8
    if q.shape[0] == 1:
        value_tile = 32
        num_warps = 4
        num_stages = 5
    elif q.shape[0] < 16:
        value_tile = 128
        num_warps = 4
        num_stages = 2
    elif q.shape[0] < 32:
        value_tile = 128
        num_warps = 2
        num_stages = 2
    elif q.shape[0] < 128:
        value_tile = 256
        num_warps = 2
        num_stages = 1
    elif q.shape[0] < 256:
        value_tile = 128
        num_warps = 2
        num_stages = 1
    else:
        value_tile = 256
        num_warps = 2
        num_stages = 1
    use_pair_query_order = (
        enable_prefill_pair_query_order
        and q.shape[0] == 12000
        and selected_blocks.ndim == 2
        and topk == 128
        and page_size == SPARSE_BLOCK_SIZE
        and q.dtype == torch.float8_e4m3fn
        and main_cache.dtype == torch.float8_e4m3fn
        and main_cache.shape[0] < (1 << 26)
        and query_scale is not None
        and key_scale_cache is not None
        and torch.cuda.get_device_capability(q.device) == (10, 3)
    )
    page_plan = selected_blocks
    if use_pair_query_order:
        page_plan = torch.empty((q.shape[0], topk), dtype=torch.int32, device=q.device)
        _plan_shared_prefill_pages[(q.shape[0],)](
            block_table,
            selected_blocks,
            query_batch_ids,
            query_positions,
            sequence_lengths,
            page_plan,
            block_table.stride(0),
            block_table.stride(1),
            selected_stride_m,
            selected_stride_k,
            sequence_lengths.numel(),
            block_table.shape[1],
            main_cache.shape[0],
            TOPK=topk,
            num_warps=4,
        )
        q_group, num_warps, value_tile = 16, 2, 128
        grid = (q.shape[0] * (MAIN_Q_HEADS // q_group), 1, 1)
    else:
        grid = (
            q.shape[0],
            INDEX_Q_HEADS * (Q_HEADS_PER_INDEX_HEAD // q_group),
            triton.cdiv(MAIN_V_DIM, value_tile),
        )
    _sparse_attention_kernel[grid](
        q,
        main_cache,
        block_table,
        selected_blocks,
        query_batch_ids,
        query_positions,
        sequence_lengths,
        query_scale if query_scale is not None else q,
        key_scale_cache if key_scale_cache is not None else main_cache,
        page_plan,
        output,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        main_cache.stride(0),
        main_cache.stride(1),
        main_cache.stride(2),
        key_scale_cache.stride(0) if key_scale_cache is not None else 0,
        key_scale_cache.stride(1) if key_scale_cache is not None else 0,
        block_table.stride(0),
        block_table.stride(1),
        selected_stride_m,
        selected_stride_h,
        selected_stride_k,
        output.stride(0),
        output.stride(1),
        output.stride(2),
        q.shape[0],
        main_cache.shape[0],
        sequence_lengths.numel(),
        block_table.shape[1],
        page_size=page_size,
        TOPK=topk,
        qk_scale=float(qk_scale),
        HAS_Q_SCALE=query_scale is not None,
        HAS_K_SCALE=key_scale_cache is not None,
        BLOCK_QK=triton.next_power_of_2(MAIN_QK_DIM),
        BLOCK_T=triton.next_power_of_2(SPARSE_BLOCK_SIZE),
        Q_GROUP=q_group,
        V_TILE=value_tile,
        INDEX_DTYPE=index_dtype,
        HAS_PAGE_PLAN=use_pair_query_order,
        HEAD_GROUPS_CONTIGUOUS=use_pair_query_order,
        INTERLEAVE_QUERY_PAIRS=use_pair_query_order,
        TRIM_VALUE_PADDING=use_pair_query_order,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return output


@torch.no_grad()
def m3pro_sparse_attention_out(
    q: torch.Tensor,
    main_cache: torch.Tensor,
    block_table: torch.Tensor,
    selected_blocks: torch.Tensor,
    query_batch_ids: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    *,
    page_size: int,
    output: torch.Tensor,
    workspace: M3ProSparseAttentionWorkspace,
    qk_scale: float = MAIN_QK_DIM**-0.5,
    query_scale: Optional[torch.Tensor] = None,
    key_scale_cache: Optional[torch.Tensor] = None,
    validate_inputs: bool = False,
) -> torch.Tensor:
    """Allocation-free split-Q hot path for Q1-Q256 and TopK128.

    ``validate_inputs`` is accepted only to make accidental checked use
    explicit; callers must validate once through :func:`m3pro_sparse_attention`.
    """
    if validate_inputs:
        raise ValueError("validate once with m3pro_sparse_attention before hot use")
    config = _split_config(q.shape[0], selected_blocks.shape[-1])
    if config is None:
        raise ValueError("hot path requires queries in [1,256] and topk=128")
    split_k = config.count
    value_tile = config.value_tile
    pv_dtype = tl.bfloat16 if q.shape[0] <= 5 else tl.float16
    normalize_pv_scale = q.shape[0] > 5
    partial_launch_options = {
        "num_warps": config.partial_warps,
        "num_stages": config.partial_stages,
    }
    if q.shape[0] > 5:
        partial_launch_options["maxnreg"] = 200
    index_dtype = _index_dtype(
        block_table,
        selected_blocks,
        query_batch_ids,
        query_positions,
        sequence_lengths,
    )
    selected_stride_m, selected_stride_h, selected_stride_k = _selection_strides(
        selected_blocks
    )
    partial_max, partial_sum, partial_acc = workspace
    _sparse_attention_split_partial_kernel[
        (
            q.shape[0] * split_k,
            INDEX_Q_HEADS,
            triton.cdiv(MAIN_V_DIM, value_tile),
        )
    ](
        q,
        main_cache,
        block_table,
        selected_blocks,
        query_batch_ids,
        query_positions,
        sequence_lengths,
        query_scale if query_scale is not None else q,
        key_scale_cache if key_scale_cache is not None else main_cache,
        partial_max,
        partial_sum,
        partial_acc,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        main_cache.stride(0),
        main_cache.stride(1),
        main_cache.stride(2),
        key_scale_cache.stride(0) if key_scale_cache is not None else 0,
        key_scale_cache.stride(1) if key_scale_cache is not None else 0,
        block_table.stride(0),
        block_table.stride(1),
        selected_stride_m,
        selected_stride_h,
        selected_stride_k,
        q.shape[0],
        main_cache.shape[0],
        sequence_lengths.numel(),
        block_table.shape[1],
        page_size=page_size,
        qk_scale=float(qk_scale),
        HAS_Q_SCALE=query_scale is not None,
        HAS_K_SCALE=key_scale_cache is not None,
        SPLIT=split_k,
        CHUNK=128 // split_k,
        V_TILE=value_tile,
        INDEX_DTYPE=index_dtype,
        PV_DTYPE=pv_dtype,
        NORMALIZE_PV_SCALE=normalize_pv_scale,
        **partial_launch_options,
    )
    _sparse_attention_split_reduce_kernel[
        (q.shape[0], INDEX_Q_HEADS, triton.cdiv(MAIN_V_DIM, value_tile))
    ](
        partial_max,
        partial_sum,
        partial_acc,
        output,
        output.stride(0),
        output.stride(1),
        output.stride(2),
        SPLIT=split_k,
        V_TILE=value_tile,
        num_warps=config.reduce_warps,
    )
    return output


def m3pro_sparse_attention_reference(
    q: torch.Tensor,
    main_cache: torch.Tensor,
    block_table: torch.Tensor,
    selected_blocks: torch.Tensor,
    query_batch_ids: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    *,
    page_size: int,
    qk_scale: float = MAIN_QK_DIM**-0.5,
    query_scale: Optional[torch.Tensor] = None,
    key_scale_cache: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Independent PyTorch oracle for small correctness fixtures."""
    _validate_attention_inputs(
        q,
        main_cache,
        block_table,
        selected_blocks,
        query_batch_ids,
        query_positions,
        sequence_lengths,
        page_size,
    )
    rows = []
    for m in range(q.shape[0]):
        request = int(query_batch_ids[m])
        if request < 0 or request >= sequence_lengths.numel():
            rows.append(
                torch.zeros(
                    (MAIN_Q_HEADS, MAIN_V_DIM),
                    dtype=torch.float32,
                    device=q.device,
                )
            )
            continue
        visible_end = min(int(query_positions[m]) + 1, int(sequence_lengths[request]))
        head_rows = []
        for q_head in range(MAIN_Q_HEADS):
            if selected_blocks.dim() == 2:
                logical_blocks = selected_blocks[m].to(torch.int64)
            else:
                index_head = q_head // Q_HEADS_PER_INDEX_HEAD
                logical_blocks = selected_blocks[m, index_head].to(torch.int64)
            token_positions = (
                logical_blocks[:, None] * SPARSE_BLOCK_SIZE
                + torch.arange(SPARSE_BLOCK_SIZE, device=q.device)
            ).reshape(-1)
            valid = (token_positions >= 0) & (token_positions < visible_end)
            token_positions = token_positions[valid]
            if token_positions.numel() == 0:
                head_rows.append(
                    torch.zeros(MAIN_V_DIM, dtype=torch.float32, device=q.device)
                )
                continue
            logical_pages = torch.div(token_positions, page_size, rounding_mode="floor")
            in_page = torch.remainder(token_positions, page_size)
            physical_pages = block_table[request, logical_pages].to(torch.int64)
            valid_page = (physical_pages >= 0) & (physical_pages < main_cache.shape[0])
            physical_pages = physical_pages[valid_page]
            in_page = in_page[valid_page]
            cache_rows = main_cache[physical_pages, in_page].float()
            if key_scale_cache is not None:
                cache_rows = cache_rows * key_scale_cache[
                    physical_pages, in_page
                ].float().unsqueeze(-1)
            query = q[m, q_head].float()
            if query_scale is not None:
                query = query * query_scale[m, q_head].float()
            logits = torch.matmul(cache_rows[:, :MAIN_QK_DIM], query) * qk_scale
            probabilities = torch.softmax(logits, dim=0)
            head_rows.append(torch.matmul(probabilities, cache_rows[:, :MAIN_V_DIM]))
        rows.append(torch.stack(head_rows))
    if not rows:
        return torch.empty(
            (0, MAIN_Q_HEADS, MAIN_V_DIM), dtype=torch.float32, device=q.device
        )
    return torch.stack(rows)


def m3pro_sparse_attention_prefill(*args, **kwargs) -> torch.Tensor:
    return m3pro_sparse_attention(*args, **kwargs)


def m3pro_sparse_attention_decode_verify(*args, **kwargs) -> torch.Tensor:
    return m3pro_sparse_attention(*args, **kwargs)
