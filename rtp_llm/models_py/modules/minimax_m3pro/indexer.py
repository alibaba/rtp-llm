"""Shared sparse-page selection for MiniMax-M3Pro's compressed NVFP4 index."""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import (
    INDEX_DIM,
    INDEX_ENTRY_BYTES,
    INDEX_GROUP_SIZE,
    INDEX_PAYLOAD_BYTES,
    INDEX_SCALE_BYTES,
    PAGE_SIZE,
    _round_e2m1,
)

from rtp_llm.models_py.modules.minimax_m3pro.index_cache import (
    WINDOW_SIZE,
    WINDOWS_PER_PAGE as INDEX_WINDOWS,
)

INDEX_HEADS = 16
TOPK_BLOCKS = 128

_INDEX_DIM = tl.constexpr(INDEX_DIM)
_INDEX_GROUP_SIZE = tl.constexpr(INDEX_GROUP_SIZE)
_INDEX_PAYLOAD_BYTES = tl.constexpr(INDEX_PAYLOAD_BYTES)
_INDEX_SCALE_BYTES = tl.constexpr(INDEX_SCALE_BYTES)
_INDEX_ENTRY_BYTES = tl.constexpr(INDEX_ENTRY_BYTES)
_INDEX_HEADS = tl.constexpr(INDEX_HEADS)
_INDEX_WINDOWS = tl.constexpr(INDEX_WINDOWS)
_PAGE_SIZE = tl.constexpr(PAGE_SIZE)
_WINDOW_SIZE = tl.constexpr(WINDOW_SIZE)


class IndexSelection(NamedTuple):
    block_indices: torch.Tensor
    block_scores: torch.Tensor
    all_block_scores: Optional[torch.Tensor]


@triton.jit
def _quantize_query_kernel(values, payload, scales):
    row = tl.program_id(0).to(tl.int64)
    channels = tl.arange(0, _INDEX_DIM)
    x = tl.load(values + row * _INDEX_DIM + channels).to(tl.float32)
    groups = x.reshape((_INDEX_SCALE_BYTES, _INDEX_GROUP_SIZE))
    maximum = tl.max(tl.abs(groups), axis=1)
    maximum = tl.maximum(maximum, 6.0 * (2.0**-9))
    scale_fp8 = (maximum / 6.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    normalized = tl.minimum(
        tl.maximum(tl.div_rn(groups, scale_fp8.to(tl.float32)[:, None]), -6.0),
        6.0,
    ).reshape((_INDEX_DIM,))
    codes = _round_e2m1(normalized).reshape((_INDEX_PAYLOAD_BYTES, 2))
    even, odd = tl.split(codes)
    tl.store(
        payload + row * _INDEX_PAYLOAD_BYTES + tl.arange(0, _INDEX_PAYLOAD_BYTES),
        even | (odd << 4),
    )
    tl.store(
        scales + row * _INDEX_SCALE_BYTES + tl.arange(0, _INDEX_SCALE_BYTES),
        scale_fp8.to(tl.uint8, bitcast=True),
    )


@triton.jit
def _compressed_block_scores_kernel(
    q_payload,
    q_scales,
    index_cache,
    block_table,
    query_batch_ids,
    query_positions,
    sequence_lengths,
    out,
    table_stride_batch,
    table_stride_page,
    score_stride,
    num_requests,
    num_pages,
    num_blocks,
    score_columns,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    blocks_per_tile: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    block_start = tl.program_id(1) * blocks_per_tile
    blocks = block_start + tl.arange(0, blocks_per_tile)
    batch = tl.load(query_batch_ids + query).to(tl.int64)
    valid_batch = (batch >= 0) & (batch < num_requests)
    length = tl.load(sequence_lengths + batch, mask=valid_batch, other=0).to(tl.int64)
    position = tl.load(query_positions + query).to(tl.int64)
    visible = tl.maximum(tl.minimum(position + 1, length), 0)
    visible_blocks = tl.cdiv(visible, _PAGE_SIZE)
    scores = tl.full((blocks_per_tile,), -float("inf"), tl.float32)

    if block_start < tl.minimum(visible_blocks, num_blocks):
        pages = tl.load(
            block_table + batch * table_stride_batch + blocks * table_stride_page,
            mask=(blocks < visible_blocks) & (blocks < num_blocks),
            other=-1,
        ).to(tl.int64)
        valid_page = (pages >= 0) & (pages < num_pages)
        sink = valid_page & (blocks < init_blocks)
        local = valid_page & (blocks >= tl.maximum(visible_blocks - local_blocks, 0))
        # The forced pages stay eligible even when no window in them is complete.
        rank_page = valid_page & ~(sink | local)
        if tl.sum(rank_page.to(tl.int32), axis=0) > 0:
            # Pad the Q columns to the native NVFP4 MMA tile width.
            columns = tl.arange(0, 32)
            heads = query * _INDEX_HEADS + columns
            valid_head = columns < _INDEX_HEADS
            channels = tl.arange(0, _INDEX_PAYLOAD_BYTES)
            groups = tl.arange(0, _INDEX_SCALE_BYTES)
            q = tl.load(
                q_payload + heads[None, :] * _INDEX_PAYLOAD_BYTES + channels[:, None],
                mask=valid_head[None, :],
                other=0,
            )
            qs = tl.load(
                q_scales + heads[:, None] * _INDEX_SCALE_BYTES + groups[None, :],
                mask=valid_head[:, None],
                other=0,
            ).to(tl.float8e4nv, bitcast=True)

            windows = tl.arange(0, _INDEX_WINDOWS)
            complete = (
                blocks[:, None] * _PAGE_SIZE
                + (windows[None, :] + 1) * _WINDOW_SIZE
                <= visible
            )
            tile_rows: tl.constexpr = blocks_per_tile * _INDEX_WINDOWS
            load = (rank_page[:, None] & complete).reshape((tile_rows,))
            # The cache has separate payload and scale planes inside every page.
            safe_pages = tl.where(valid_page, pages, 0)
            tile_pages = safe_pages[:, None] + tl.zeros((1, _INDEX_WINDOWS), tl.int64)
            page_bases = tile_pages.reshape((tile_rows,)) * (_INDEX_WINDOWS * _INDEX_ENTRY_BYTES)
            window = tl.arange(0, tile_rows) % _INDEX_WINDOWS
            k = tl.load(
                index_cache + page_bases[:, None]
                + window[:, None] * _INDEX_PAYLOAD_BYTES + channels[None, :],
                mask=load[:, None],
                other=0,
            )
            ks = tl.load(
                index_cache + page_bases[:, None] + _INDEX_WINDOWS * _INDEX_PAYLOAD_BYTES
                + window[:, None] * _INDEX_SCALE_BYTES + groups[None, :],
                mask=load[:, None],
                other=0,
            ).to(tl.float8e4nv, bitcast=True)
            dots = tl.dot_scaled(k, ks, "e2m1", q, qs, "e2m1", out_dtype=tl.float32)
            scores_by_head = tl.where(valid_head[None, :], dots, -float("inf"))
            window_scores = tl.where(
                load, tl.max(scores_by_head, axis=1) * (_INDEX_DIM**-0.5), -float("inf")
            )
            scores = tl.max(window_scores.reshape((blocks_per_tile, _INDEX_WINDOWS)), axis=1)
            # Reserve the two highest finite FP16 scores for forced pages.
            scores = tl.where(
                scores > -float("inf"), tl.minimum(tl.maximum(scores, -65504.0), 65440.0), scores
            )

        scores = tl.where(sink, 65504.0, tl.where(local, 65472.0, scores))

    tl.store(out + query * score_stride + blocks, scores, mask=blocks < score_columns)


@triton.jit
def _sanitize_topk_kernel(values, indices, topk: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, tile)
    offsets = row * topk + col
    value = tl.load(values + offsets, mask=col < topk, other=-float("inf"))
    index = tl.load(indices + offsets, mask=col < topk, other=-1)
    tl.store(indices + offsets, tl.where(value > -float("inf"), index, -1), mask=col < topk)


def _select_fp16(scores, values, indices):
    queries = scores.shape[0]
    topk = indices.shape[1]
    torch.topk(scores, topk, dim=-1, sorted=False, out=(values, indices))
    _sanitize_topk_kernel[(queries,)](
        values, indices, topk, triton.next_power_of_2(topk)
    )


def quantize_index_q(
    values: torch.Tensor,
    *,
    payload_out: Optional[torch.Tensor] = None,
    scale_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[queries,heads,128]`` BF16/FP16 index queries to NVFP4."""
    if (
        not values.is_cuda
        or values.ndim != 3
        or values.shape[1] != INDEX_HEADS
        or values.shape[2] != INDEX_DIM
        or values.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or not values.is_contiguous()
    ):
        raise ValueError("index Q must be CUDA BF16/FP16/FP32 [queries,16,128]")
    payload_shape = (*values.shape[:2], INDEX_PAYLOAD_BYTES)
    scale_shape = (*values.shape[:2], INDEX_SCALE_BYTES)
    if payload_out is None:
        payload_out = torch.empty(
            payload_shape, dtype=torch.uint8, device=values.device
        )
    if scale_out is None:
        scale_out = torch.empty(scale_shape, dtype=torch.uint8, device=values.device)
    if (
        payload_out.shape != payload_shape
        or payload_out.dtype != torch.uint8
        or not payload_out.is_contiguous()
    ):
        raise ValueError("payload_out must be uint8 [queries,heads,64]")
    if (
        scale_out.shape != scale_shape
        or scale_out.dtype != torch.uint8
        or not scale_out.is_contiguous()
    ):
        raise ValueError("scale_out must be uint8 [queries,heads,8]")
    if payload_out.device != values.device or scale_out.device != values.device:
        raise ValueError("index Q outputs must share the input device")
    rows = values.shape[0] * values.shape[1]
    if rows:
        _quantize_query_kernel[(rows,)](values, payload_out, scale_out, num_warps=4)
    return payload_out, scale_out


def index_block_scores_out(
    q_payload: torch.Tensor,
    q_scales: torch.Tensor,
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_batch_ids: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    out: torch.Tensor,
    *,
    init_blocks: int = 1,
    local_blocks: int = 9,
) -> torch.Tensor:
    """Write the shared page scores, including any padded columns, in FP16."""
    queries = q_payload.shape[0]
    if q_payload.shape != (queries, INDEX_HEADS, INDEX_PAYLOAD_BYTES) or q_payload.dtype != torch.uint8:
        raise ValueError("index Q payload must be uint8 [queries,16,64]")
    if q_scales.shape != (queries, INDEX_HEADS, INDEX_SCALE_BYTES) or q_scales.dtype != torch.uint8:
        raise ValueError("index Q scales must be uint8 [queries,16,8]")
    if (
        index_cache.ndim != 3
        or index_cache.shape[1:] != (INDEX_WINDOWS, INDEX_ENTRY_BYTES)
        or index_cache.dtype != torch.uint8
    ):
        raise ValueError("index cache must be uint8 [pages,4,72]")
    if block_table.ndim != 2 or block_table.dtype not in (torch.int32, torch.int64):
        raise ValueError("index block table must be INT32 or INT64 [requests,blocks]")
    requests, blocks = block_table.shape
    for tensor, size in (
        (query_batch_ids, queries),
        (query_positions, queries),
        (sequence_lengths, requests),
    ):
        if tensor.shape != (size,) or tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError("index metadata must use one-dimensional INT32 or INT64 tensors")
    if (
        out.ndim != 2
        or out.shape[0] != queries
        or out.shape[1] < blocks
        or out.dtype != torch.float16
    ):
        raise ValueError("out must be FP16 [queries,capacity] with capacity >= blocks")
    if init_blocks < 0 or local_blocks < 0:
        raise ValueError("init_blocks and local_blocks must be nonnegative")
    contiguous = (q_payload, q_scales, index_cache, query_batch_ids, query_positions, sequence_lengths, out)
    if not q_payload.is_cuda or any(
        tensor.device != q_payload.device or not tensor.is_contiguous() for tensor in contiguous
    ) or block_table.device != q_payload.device:
        raise ValueError("indexer tensors must share a CUDA device and be contiguous except the block table")

    if out.numel():
        blocks_per_tile = 32
        _compressed_block_scores_kernel[(queries, triton.cdiv(out.shape[1], blocks_per_tile))](
            q_payload,
            q_scales,
            index_cache,
            block_table,
            query_batch_ids,
            query_positions,
            sequence_lengths,
            out,
            *block_table.stride(),
            out.stride(0),
            requests,
            index_cache.shape[0],
            blocks,
            out.shape[1],
            init_blocks,
            local_blocks,
            blocks_per_tile,
            num_warps=4,
        )
    return out


def index_score_topk_shared_out(
    q_payload: torch.Tensor,
    q_scales: torch.Tensor,
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_batch_ids: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    scores_out: torch.Tensor,
    values_out: torch.Tensor,
    indices_out: torch.Tensor,
    *,
    init_blocks: int = 1,
    local_blocks: int = 9,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select shared logical pages using caller-provided CUDA buffers."""
    queries = q_payload.shape[0]
    if indices_out.ndim != 2 or indices_out.dtype != torch.int64:
        raise ValueError("indices_out must be INT64 [queries,topk]")
    topk = indices_out.shape[1]
    if topk <= 0 or indices_out.shape[0] != queries:
        raise ValueError("indices_out must have one row per query and positive topk")
    if values_out.shape != indices_out.shape or values_out.dtype != torch.float16:
        raise ValueError("values_out must be FP16 [queries,topk]")
    if scores_out.ndim != 2 or scores_out.shape[1] < topk:
        raise ValueError("scores_out capacity must cover topk")
    if any(
        tensor.device != q_payload.device or not tensor.is_contiguous()
        for tensor in (values_out, indices_out)
    ):
        raise ValueError("TopK outputs must be contiguous on the Q device")
    index_block_scores_out(
        q_payload,
        q_scales,
        index_cache,
        block_table,
        query_batch_ids,
        query_positions,
        sequence_lengths,
        scores_out,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
    )
    if queries:
        _select_fp16(scores_out, values_out, indices_out)
    return indices_out, values_out


def index_score_topk_shared(
    q_payload: torch.Tensor,
    q_scales: torch.Tensor,
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_batch_ids: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    *,
    topk: int = TOPK_BLOCKS,
    init_blocks: int = 1,
    local_blocks: int = 9,
    return_all_scores: bool = False,
) -> IndexSelection:
    """Select a single page set from all 16 Q heads and four K windows."""
    if topk <= 0:
        raise ValueError("topk must be positive")
    queries = q_payload.shape[0]
    blocks = block_table.shape[1]
    scores = torch.empty((queries, max(blocks, topk)), dtype=torch.float16, device=q_payload.device)
    values = torch.empty((queries, topk), dtype=torch.float16, device=q_payload.device)
    indices = torch.empty((queries, topk), dtype=torch.int64, device=q_payload.device)
    index_score_topk_shared_out(
        q_payload,
        q_scales,
        index_cache,
        block_table,
        query_batch_ids,
        query_positions,
        sequence_lengths,
        scores,
        values,
        indices,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
    )
    return IndexSelection(
        indices.to(torch.int32), values, scores[:, :blocks] if return_all_scores else None
    )
