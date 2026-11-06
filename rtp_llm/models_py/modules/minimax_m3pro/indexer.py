"""Per-index-head block selection for MiniMax-M3Pro's Q4/K4 indexer."""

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
    _e2m1_to_float,
    _round_e2m1,
)

INDEX_HEADS = 16
TOPK_BLOCKS = 128

try:
    from rtp_llm.ops.compute_ops import rtp_llm_ops as _rtp_llm_ops
except (ImportError, OSError):
    try:
        from librtp_compute_ops import rtp_llm_ops as _rtp_llm_ops
    except (ImportError, OSError):
        _rtp_llm_ops = None

_INDEX_DIM = tl.constexpr(INDEX_DIM)
_INDEX_HEADS = tl.constexpr(INDEX_HEADS)
_INDEX_GROUP_SIZE = tl.constexpr(INDEX_GROUP_SIZE)
_INDEX_PAYLOAD_BYTES = tl.constexpr(INDEX_PAYLOAD_BYTES)
_INDEX_SCALE_BYTES = tl.constexpr(INDEX_SCALE_BYTES)
_INDEX_ENTRY_BYTES = tl.constexpr(INDEX_ENTRY_BYTES)
_PAGE_SIZE = tl.constexpr(PAGE_SIZE)


class IndexSelection(NamedTuple):
    block_indices: torch.Tensor
    block_scores: torch.Tensor
    all_block_scores: Optional[torch.Tensor]


def native_topk128_available() -> bool:
    return _rtp_llm_ops is not None and hasattr(_rtp_llm_ops, "topk_v3_k128")


@triton.jit
def _quantize_query_kernel(values, payload, scales, rows: tl.constexpr):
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
def _block_score_kernel(
    q_payload,
    q_scales,
    index_cache,
    block_table,
    query_batch_ids,
    query_positions,
    sequence_lengths,
    out,
    table_stride,
    out_stride_m,
    out_stride_h,
    num_queries,
    num_pages,
    num_requests,
    num_blocks,
    qk_scale: tl.constexpr,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    blocks_per_program: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    first_block = tl.program_id(1) * blocks_per_program
    if query >= num_queries or first_block >= num_blocks:
        return

    raw_batch = tl.load(query_batch_ids + query).to(tl.int64)
    valid_batch = (raw_batch >= 0) & (raw_batch < num_requests)
    batch = tl.where(valid_batch, raw_batch, 0)
    query_position = tl.load(query_positions + query).to(tl.int64)
    sequence_length = tl.load(sequence_lengths + batch, mask=valid_batch, other=0).to(
        tl.int64
    )
    visible_tokens = tl.maximum(tl.minimum(query_position + 1, sequence_length), 0)
    visible_blocks = (visible_tokens + _PAGE_SIZE - 1) // _PAGE_SIZE
    local_start = tl.maximum(visible_blocks - local_blocks, 0)

    heads = tl.arange(0, _INDEX_HEADS)
    channels = tl.arange(0, _INDEX_DIM)
    q_packed = tl.load(
        q_payload
        + (query * _INDEX_HEADS + heads[None, :]) * _INDEX_PAYLOAD_BYTES
        + channels[:, None] // 2
    )
    q_code = (q_packed.to(tl.int32) >> ((channels[:, None] % 2) * 4)) & 15
    q_scale_raw = tl.load(
        q_scales
        + (query * _INDEX_HEADS + heads[None, :]) * _INDEX_SCALE_BYTES
        + channels[:, None] // _INDEX_GROUP_SIZE
    )
    q = (
        _e2m1_to_float(q_code)
        * q_scale_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    ).to(tl.float16)

    block = first_block + tl.arange(0, blocks_per_program)
    block_valid = valid_batch & (block < num_blocks) & (block < visible_blocks)
    physical_page = tl.load(
        block_table + batch * table_stride + block,
        mask=block_valid,
        other=-1,
    ).to(tl.int64)
    block_valid &= (physical_page >= 0) & (physical_page < num_pages)
    token_lane = tl.arange(0, _PAGE_SIZE)
    page = tl.reshape(
        physical_page[:, None] + tl.zeros((blocks_per_program, _PAGE_SIZE), tl.int64),
        (blocks_per_program * _PAGE_SIZE,),
    )
    token_in_page = tl.reshape(
        token_lane[None, :] + tl.zeros((blocks_per_program, _PAGE_SIZE), tl.int32),
        (blocks_per_program * _PAGE_SIZE,),
    )
    logical_token = block[:, None] * _PAGE_SIZE + token_lane[None, :]
    token_valid = tl.reshape(
        block_valid[:, None] & (logical_token < visible_tokens),
        (blocks_per_program * _PAGE_SIZE,),
    )
    safe_page = tl.where(token_valid, page, 0)
    page_base = index_cache + safe_page[:, None] * (_PAGE_SIZE * _INDEX_ENTRY_BYTES)
    packed = tl.load(
        page_base
        + token_in_page[:, None] * _INDEX_PAYLOAD_BYTES
        + channels[None, :] // 2,
        mask=token_valid[:, None],
        other=0,
    )
    code = (packed.to(tl.int32) >> ((channels[None, :] % 2) * 4)) & 15
    scale_raw = tl.load(
        page_base
        + _PAGE_SIZE * _INDEX_PAYLOAD_BYTES
        + token_in_page[:, None] * _INDEX_SCALE_BYTES
        + channels[None, :] // _INDEX_GROUP_SIZE,
        mask=token_valid[:, None],
        other=0,
    )
    k = (
        _e2m1_to_float(code) * scale_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    ).to(tl.float16)
    token_scores = tl.dot(k, q, out_dtype=tl.float32) * qk_scale
    token_scores = tl.where(token_valid[:, None], token_scores, float("-inf"))
    scores = tl.max(
        token_scores.reshape((blocks_per_program, _PAGE_SIZE, _INDEX_HEADS)),
        axis=1,
    )
    forced_init = block[:, None] < init_blocks
    forced_local = block[:, None] >= local_start
    scores = tl.where(
        block_valid[:, None] & forced_init,
        1.0e30,
        tl.where(block_valid[:, None] & forced_local, 1.0e29, scores),
    )
    tl.store(
        out + query * out_stride_m + heads[None, :] * out_stride_h + block[:, None],
        scores,
        mask=block[:, None] < num_blocks,
    )


@triton.jit
def _sanitize_topk_kernel(values, indices, rows, topk: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, topk)
    value = tl.load(values + row * topk + col)
    index = tl.load(indices + row * topk + col)
    tl.store(indices + row * topk + col, tl.where(value > -float("inf"), index, -1))


def quantize_index_q(
    values: torch.Tensor,
    *,
    payload_out: Optional[torch.Tensor] = None,
    scale_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[queries,16,128]`` BF16/FP16 index queries to Q4."""
    if (
        not values.is_cuda
        or values.ndim != 3
        or tuple(values.shape[1:]) != (INDEX_HEADS, INDEX_DIM)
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
        raise ValueError("payload_out must be uint8 [queries,16,64]")
    if (
        scale_out.shape != scale_shape
        or scale_out.dtype != torch.uint8
        or not scale_out.is_contiguous()
    ):
        raise ValueError("scale_out must be uint8 [queries,16,8]")
    if payload_out.device != values.device or scale_out.device != values.device:
        raise ValueError("index Q outputs must share the input device")
    rows = values.shape[0] * INDEX_HEADS
    if rows:
        _quantize_query_kernel[(rows,)](
            values, payload_out, scale_out, rows=rows, num_warps=4
        )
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
    qk_scale: float = INDEX_DIM**-0.5,
    init_blocks: int = 1,
    local_blocks: int = 9,
) -> torch.Tensor:
    """Write scores ``[queries,16,logical_blocks]`` without allocations."""
    queries = q_payload.shape[0]
    if q_payload.shape != (queries, INDEX_HEADS, INDEX_PAYLOAD_BYTES):
        raise ValueError("q_payload must be [queries,16,64]")
    if q_scales.shape != (queries, INDEX_HEADS, INDEX_SCALE_BYTES):
        raise ValueError("q_scales must be [queries,16,8]")
    if q_payload.dtype != torch.uint8 or q_scales.dtype != torch.uint8:
        raise TypeError("Q4 query payload and scales must be uint8")
    if not q_payload.is_contiguous() or not q_scales.is_contiguous():
        raise ValueError("Q4 query payload and scales must be contiguous")
    if (
        index_cache.dtype != torch.uint8
        or index_cache.ndim != 3
        or tuple(index_cache.shape[1:]) != (PAGE_SIZE, INDEX_ENTRY_BYTES)
        or not index_cache.is_contiguous()
    ):
        raise ValueError("index_cache must be contiguous uint8 [pages,16,72]")
    if block_table.ndim != 2 or block_table.dtype not in (torch.int32, torch.int64):
        raise ValueError("block_table must be a 2-D integer tensor")
    if block_table.stride(1) != 1:
        raise ValueError("block_table must be contiguous in its block dimension")
    if (
        out.shape != (queries, INDEX_HEADS, block_table.shape[1])
        or out.dtype != torch.float32
    ):
        raise ValueError("out must be FP32 [queries,16,logical_blocks]")
    if out.stride(2) != 1:
        raise ValueError("out must be contiguous in its block dimension")
    for tensor, size, name in (
        (query_batch_ids, queries, "query_batch_ids"),
        (query_positions, queries, "query_positions"),
        (sequence_lengths, block_table.shape[0], "sequence_lengths"),
    ):
        if (
            tensor.ndim != 1
            or tensor.numel() != size
            or tensor.dtype not in (torch.int32, torch.int64)
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name} has the wrong shape or dtype")
    tensors = (
        q_payload,
        q_scales,
        index_cache,
        block_table,
        query_batch_ids,
        query_positions,
        sequence_lengths,
        out,
    )
    if any(
        not tensor.is_cuda or tensor.device != q_payload.device for tensor in tensors
    ):
        raise ValueError("all indexer tensors must share one CUDA device")
    if queries and block_table.shape[1]:
        blocks_per_program = 16
        _block_score_kernel[
            (queries, triton.cdiv(block_table.shape[1], blocks_per_program))
        ](
            q_payload,
            q_scales,
            index_cache,
            block_table,
            query_batch_ids,
            query_positions,
            sequence_lengths,
            out,
            block_table.stride(0),
            out.stride(0),
            out.stride(1),
            queries,
            index_cache.shape[0],
            block_table.shape[0],
            block_table.shape[1],
            qk_scale=float(qk_scale),
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            blocks_per_program=blocks_per_program,
            num_warps=8,
            num_stages=1,
        )
    return out


def index_score_topk_out(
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
    """Write score and TopK buffers without allocating hot-path tensors."""
    topk = indices_out.shape[-1]
    expected_output_shape = (*scores_out.shape[:-1], topk)
    if topk <= 0 or topk > scores_out.shape[-1]:
        raise ValueError("TopK output width must be in [1, logical_blocks]")
    if values_out.shape != expected_output_shape or values_out.dtype != torch.float32:
        raise ValueError("values_out must be FP32 [queries,16,topk]")
    if indices_out.shape != expected_output_shape or indices_out.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("indices_out must be INT32 or INT64 [queries,16,topk]")
    if (
        not values_out.is_cuda
        or not indices_out.is_cuda
        or values_out.device != scores_out.device
        or indices_out.device != scores_out.device
    ):
        raise ValueError("TopK outputs must share the score buffer CUDA device")
    if (
        not scores_out.is_contiguous()
        or not values_out.is_contiguous()
        or not indices_out.is_contiguous()
    ):
        raise ValueError("score and TopK buffers must be contiguous")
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
    if indices_out.dtype == torch.int32:
        if topk != TOPK_BLOCKS or not native_topk128_available():
            raise ValueError("INT32 TopK output requires the native Top128 operator")
        _rtp_llm_ops.topk_v3_k128(
            scores_out.view(-1, scores_out.shape[-1]),
            indices_out.view(-1, topk),
            values_out.view(-1, topk),
            scores_out.shape[-1],
        )
    else:
        torch.topk(
            scores_out,
            topk,
            dim=-1,
            sorted=False,
            out=(values_out, indices_out),
        )
    if values_out.numel():
        _sanitize_topk_kernel[(values_out.shape[0] * values_out.shape[1],)](
            values_out,
            indices_out,
            values_out.shape[0] * values_out.shape[1],
            topk=topk,
        )
    return indices_out, values_out


def index_score_topk(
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
    if topk <= 0:
        raise ValueError("topk must be positive")
    scores = torch.empty(
        (q_payload.shape[0], INDEX_HEADS, block_table.shape[1]),
        dtype=torch.float32,
        device=q_payload.device,
    )
    index_block_scores_out(
        q_payload,
        q_scales,
        index_cache,
        block_table,
        query_batch_ids,
        query_positions,
        sequence_lengths,
        scores,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
    )
    selected = min(topk, scores.shape[-1])
    values, indices = torch.topk(scores, selected, dim=-1, sorted=False)
    if selected < topk:
        pad = topk - selected
        values = torch.cat(
            (values, values.new_full((*values.shape[:-1], pad), -float("inf"))), -1
        )
        indices = torch.cat(
            (indices, indices.new_full((*indices.shape[:-1], pad), -1)), -1
        )
    if values.numel():
        _sanitize_topk_kernel[(values.shape[0] * values.shape[1],)](
            values, indices, values.shape[0] * values.shape[1], topk=topk
        )
    return IndexSelection(
        indices.to(torch.int32), values, scores if return_all_scores else None
    )
