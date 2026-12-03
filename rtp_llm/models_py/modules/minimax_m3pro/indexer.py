"""Block selection for MiniMax-M3Pro's Q4/K4 indexer."""

from __future__ import annotations

import os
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
from rtp_llm.models_py.modules.minimax_m3pro.lookahead import (
    INDEX_CENTROIDS,
    reduce_centroid_block_scores,
)

_DECODE_VERIFY_SCORE = os.environ.get("M3PRO_DECODE_VERIFY_SCORE")
if _DECODE_VERIFY_SCORE not in (None, "", "fp16", "nvfp4"):
    raise ValueError("M3PRO_DECODE_VERIFY_SCORE must be fp16 or nvfp4")

_SMALL_DECODE_TOPK_MIN_SCORE_WIDTH = 256
_SMALL_DECODE_TOPK_MAX_SCORE_WIDTH = 16384

_reported_decode_score_shapes = set()
_DECODE_SHARED_SCORE = (
    _DECODE_VERIFY_SCORE in (None, "nvfp4")
    and os.environ.get("M3PRO_DECODE_SHARED_SCORE", "1") == "1"
    and os.environ.get("M3PRO_ROLE", "decode").strip().lower() == "decode"
    and os.environ.get("RTP_LLM_DSPARK_TARGET_VERIFY_WIDTH") == "5"
)


def _decode_shared_score_geometry(queries, block_table):
    return (
        _DECODE_SHARED_SCORE
        and 5 <= queries <= 120
        and block_table.ndim == 2
        and queries == block_table.shape[0] * 5
        and 256 <= block_table.shape[1] <= 5122
        and block_table.stride() == (block_table.shape[1], 1)
    )


# W4 opts into grouped scoring with the configured shared/per-centroid output policy.
_W4_QUAD_CANDIDATE = True
_W4_QUERIES = (64, 96)
_W4_PAGE_COLUMNS = (5016, 5122)
_W4_CAPABILITY = (10, 3)
_reported_w4_score_shapes = set()


def _w4_score_policy_shared() -> bool:
    return os.environ.get("M3PRO_W4_SCORE_POLICY", "shared").strip().lower() == "shared"


def _w4_flag_on() -> bool:
    """Opt-in only: M3PRO_W4_QUAD_KERNEL defaults to OFF."""
    return os.environ.get("M3PRO_W4_QUAD_KERNEL", "0").strip() == "1"


def _w4_role_decode() -> bool:
    return os.environ.get("M3PRO_ROLE", "").strip().lower() in ("decode", "decoder")


def _w4_target_width_4() -> bool:
    """The real DSpARK target verify width, read from the process environment."""
    return os.environ.get("RTP_LLM_DSPARK_TARGET_VERIFY_WIDTH", "").strip() == "4"


def w4_native_gate(queries, block_table, device=None) -> bool:
    """Full native query_group=4 gate. Cheap checks first; capability last.

    Accepts only the verified dense block-table layout (row stride == page
    columns, contiguous in the block dimension). A 2-D score buffer is only ever
    handed to this path, never to the 3-D legacy kernel.
    """
    if not (_W4_QUAD_CANDIDATE and _w4_flag_on()):
        return False
    if _DECODE_VERIFY_SCORE != "nvfp4":
        return False
    if not _w4_role_decode():
        return False
    if not _w4_target_width_4():
        return False
    if queries not in _W4_QUERIES:
        return False
    if not isinstance(block_table, torch.Tensor) or not block_table.is_cuda:
        return False
    if block_table.ndim != 2 or block_table.dtype not in (torch.int32, torch.int64):
        return False
    rows, columns = tuple(block_table.shape)
    if rows != queries // 4 or columns not in _W4_PAGE_COLUMNS:
        return False
    if block_table.stride(1) != 1 or block_table.stride(0) != columns:
        return False
    if not block_table.is_contiguous():
        return False
    if device is None:
        device = block_table.device
    return tuple(torch.cuda.get_device_capability(device)) == _W4_CAPABILITY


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
_INDEX_CENTROIDS = tl.constexpr(INDEX_CENTROIDS)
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
def _pool_index_heads_to_q4(index_q, compress_query, out_payload, out_scales):
    row = tl.program_id(0).to(tl.int64)
    centroid = tl.program_id(1).to(tl.int64)
    channels = tl.arange(0, 128)
    head = centroid * 4 + tl.arange(0, 4)
    q = tl.load(index_q + (row * 16 + head[:, None]) * 128 + channels[None, :]).to(
        tl.float32
    )
    query = tl.load(compress_query + channels).to(tl.float32)
    logits = tl.sum(q * query[None, :], axis=1) * (128**-0.5)
    logits -= tl.max(logits, axis=0)
    weights = tl.exp(logits)
    weights /= tl.sum(weights, axis=0)
    pooled = tl.sum(q * weights[:, None], axis=0)
    # Preserve the BF16 store/reload boundary of the original two kernels.
    groups = pooled.to(tl.bfloat16).to(tl.float32).reshape((8, 16))
    maximum = tl.maximum(tl.max(tl.abs(groups), axis=1), 6.0 * (2.0**-9))
    scale = (maximum / 6.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    normalized = tl.minimum(
        tl.maximum(tl.div_rn(groups, scale.to(tl.float32)[:, None]), -6.0), 6.0
    ).reshape((128,))
    codes = _round_e2m1(normalized).reshape((64, 2))
    even, odd = tl.split(codes)
    index = row * 4 + centroid
    tl.store(out_payload + index * 64 + tl.arange(0, 64), even | (odd << 4))
    tl.store(out_scales + index * 8 + tl.arange(0, 8), scale.to(tl.uint8, bitcast=True))


@triton.jit
def _softmax_pool_index_heads_kernel(index_q, compress_query, out):
    row = tl.program_id(0).to(tl.int64)
    centroid = tl.program_id(1).to(tl.int64)
    group_head = tl.arange(0, 4)
    channels = tl.arange(0, _INDEX_DIM)
    head = centroid * 4 + group_head
    q = tl.load(
        index_q + (row * _INDEX_HEADS + head[:, None]) * _INDEX_DIM + channels[None, :]
    ).to(tl.float32)
    query = tl.load(compress_query + channels).to(tl.float32)
    logits = tl.sum(q * query[None, :], axis=1) * (_INDEX_DIM**-0.5)
    logits -= tl.max(logits, axis=0)
    weights = tl.exp(logits)
    weights /= tl.sum(weights, axis=0)
    pooled = tl.sum(q * weights[:, None], axis=0)
    tl.store(
        out + (row * _INDEX_CENTROIDS + centroid) * _INDEX_DIM + channels,
        pooled,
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
    query_heads: tl.constexpr,
    qk_scale: tl.constexpr,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    blocks_per_program: tl.constexpr,
    program_stride: tl.constexpr,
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
    # The graph-captured table is sized for the maximum context.  Bound the
    # launch grid and let each program walk strided chunks on device.  Programs
    # outside the visible prefix return immediately; long contexts still cover
    # every logical block without a host read or a graph-unsafe shape change.
    if first_block >= visible_blocks:
        return
    local_start = tl.maximum(visible_blocks - local_blocks, 0)

    # A four-column K@Q tile underutilizes the tensor core on current CUDA
    # targets.  Repeat the four semantic centroids to a 16-column MMA tile and
    # store only the first four results.  This preserves scores exactly while
    # trading redundant FLOPs for substantially better hardware utilization.
    compute_heads: tl.constexpr = _INDEX_HEADS if query_heads == 4 else query_heads
    heads = tl.arange(0, compute_heads)
    q_heads = heads % query_heads
    channels = tl.arange(0, _INDEX_DIM)
    q_packed = tl.load(
        q_payload
        + (query * query_heads + q_heads[None, :]) * _INDEX_PAYLOAD_BYTES
        + channels[:, None] // 2
    )
    q_code = (q_packed.to(tl.int32) >> ((channels[:, None] % 2) * 4)) & 15
    q_scale_raw = tl.load(
        q_scales
        + (query * query_heads + q_heads[None, :]) * _INDEX_SCALE_BYTES
        + channels[:, None] // _INDEX_GROUP_SIZE
    )
    q = (
        _e2m1_to_float(q_code)
        * q_scale_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    ).to(tl.float16)

    while (first_block < num_blocks) & (first_block < visible_blocks):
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
            physical_page[:, None]
            + tl.zeros((blocks_per_program, _PAGE_SIZE), tl.int64),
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
            _e2m1_to_float(code)
            * scale_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        ).to(tl.float16)
        token_scores = tl.dot(k, q, out_dtype=tl.float32) * qk_scale
        token_scores = tl.where(token_valid[:, None], token_scores, float("-inf"))
        scores = tl.max(
            token_scores.reshape((blocks_per_program, _PAGE_SIZE, compute_heads)),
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
            mask=(block[:, None] < num_blocks) & (heads[None, :] < query_heads),
        )
        first_block += program_stride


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
    """Quantize ``[queries,heads,128]`` BF16/FP16 index queries to Q4."""
    if (
        not values.is_cuda
        or values.ndim != 3
        or values.shape[1] not in (4, INDEX_HEADS)
        or values.shape[2] != INDEX_DIM
        or values.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or not values.is_contiguous()
    ):
        raise ValueError("index Q must be CUDA BF16/FP16/FP32 [queries,4|16,128]")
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
        _quantize_query_kernel[(rows,)](
            values, payload_out, scale_out, rows=rows, num_warps=4
        )
    return payload_out, scale_out


def quantize_pooled_index_q(
    index_q: torch.Tensor, compress_query: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool four BF16 index heads per centroid and emit packed Q4."""
    rows = index_q.shape[0]
    payload = torch.empty(
        (rows, INDEX_CENTROIDS, INDEX_PAYLOAD_BYTES),
        dtype=torch.uint8,
        device=index_q.device,
    )
    scales = torch.empty(
        (rows, INDEX_CENTROIDS, INDEX_SCALE_BYTES),
        dtype=torch.uint8,
        device=index_q.device,
    )
    _pool_index_heads_to_q4[(rows, INDEX_CENTROIDS)](
        index_q, compress_query, payload, scales, num_warps=4
    )
    return payload, scales


def softmax_pool_index_heads_out(
    index_q: torch.Tensor,
    compress_query: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Allocation-free CUDA implementation of the inferred 16-to-4 pooling."""
    if (
        not index_q.is_cuda
        or index_q.ndim != 3
        or tuple(index_q.shape[1:]) != (INDEX_HEADS, INDEX_DIM)
        or index_q.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or not index_q.is_contiguous()
    ):
        raise ValueError("index_q must be contiguous CUDA [queries,16,128]")
    if (
        compress_query.shape != (INDEX_DIM,)
        or compress_query.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or compress_query.device != index_q.device
        or not compress_query.is_contiguous()
    ):
        raise ValueError("compress_query must be contiguous CUDA [128]")
    if (
        out.shape != (index_q.shape[0], INDEX_CENTROIDS, INDEX_DIM)
        or out.dtype != index_q.dtype
        or out.device != index_q.device
        or not out.is_contiguous()
    ):
        raise ValueError("out must match contiguous [queries,4,128] on the Q device")
    if index_q.shape[0]:
        _softmax_pool_index_heads_kernel[(index_q.shape[0], INDEX_CENTROIDS)](
            index_q, compress_query, out, num_warps=4
        )
    return out


def _msa_supports_score_layout(out: torch.Tensor) -> bool:
    if out.is_contiguous() or not out.numel():
        return True
    # The wheel requires each outer stride to span all faster dimensions.
    # RTP can also write disjoint rows interleaved within that span.
    span = out.shape[-1]
    for stride, size in sorted(zip(out.stride()[:-1], out.shape[:-1])):
        if size > 1:
            if stride < span:
                return False
            span += (size - 1) * stride
    return True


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
    native_prefill: bool = False,
    w4_shared_out: bool = False,
    decode_shared_output: bool = False,
) -> torch.Tensor:
    """Write per-centroid or shared block scores into the caller's FP32 buffer."""
    queries = q_payload.shape[0]
    query_heads = q_payload.shape[1] if q_payload.ndim == 3 else 0
    if query_heads not in (4, INDEX_HEADS) or q_payload.shape != (
        queries,
        query_heads,
        INDEX_PAYLOAD_BYTES,
    ):
        raise ValueError("q_payload must be [queries,4|16,64]")
    if q_scales.shape != (queries, query_heads, INDEX_SCALE_BYTES):
        raise ValueError("q_scales must be [queries,heads,8]")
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
    if native_prefill and query_heads != INDEX_CENTROIDS:
        raise ValueError("native Prefill score requires four query centroids")
    w4_native = False
    if not native_prefill and query_heads == INDEX_CENTROIDS:
        w4_native = w4_native_gate(queries, block_table, q_payload.device)
    if w4_shared_out and not w4_native:
        # A 2-D buffer must never reach the 3-D legacy kernel: reject pre-launch.
        raise ValueError(
            "w4_shared_out=True requires the verified native query_group=4 gate "
            "(Decode role, RTP_LLM_DSPARK_TARGET_VERIFY_WIDTH=4, M3PRO_W4_QUAD_KERNEL=1, "
            "native nvfp4, SM103, rows == queries//4, page columns 5016/5122, "
            "dense block table)"
        )
    if decode_shared_output and (
        native_prefill
        or query_heads != INDEX_CENTROIDS
        or not _decode_shared_score_geometry(queries, block_table)
    ):
        raise ValueError("shared Decode score requires native W5 NVFP4 geometry")
    if native_prefill:
        expected_shape = (queries, block_table.shape[1])
    elif w4_native:
        # the gate decides the kernel; the caller's buffer policy decides the shape
        expected_shape = (
            (queries, block_table.shape[1])
            if out.ndim == 2
            else (queries, query_heads, block_table.shape[1])
        )
    elif decode_shared_output:
        expected_shape = (queries, block_table.shape[1])
    else:
        expected_shape = (queries, query_heads, block_table.shape[1])
    if out.shape != expected_shape or out.dtype != torch.float32:
        raise ValueError(f"out must be FP32 with shape {expected_shape}")
    if out.stride(-1) != 1:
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
    query_group = 8 if native_prefill else None
    quad_score_mode = "nvfp4" if decode_shared_output else _DECODE_VERIFY_SCORE
    if (
        not native_prefill
        and quad_score_mode
        and query_heads == INDEX_CENTROIDS
        and (decode_shared_output or queries in (80, 120))
    ):
        capability = torch.cuda.get_device_capability(q_payload.device)
        table_shape = tuple(block_table.shape)
        use_quad = capability == (10, 3) and (
            decode_shared_output
            or (table_shape[0] == queries // 5 and table_shape[1] in (5016, 5122))
        )
        geometry = (
            queries,
            table_shape,
            tuple(block_table.stride()),
            capability,
            use_quad,
        )
        if geometry not in _reported_decode_score_shapes:
            _reported_decode_score_shapes.add(geometry)
            mode = quad_score_mode if use_quad else "default"
            print(
                f"M3PRO_DECODE_SCORE queries={queries} pages={table_shape} "
                f"stride={tuple(block_table.stride())} capability={capability} mode={mode}",
                flush=True,
            )
        if use_quad:
            if quad_score_mode == "fp16":
                from .quad_query import quad_query_scores_out

                return quad_query_scores_out(
                    *tensors,
                    qk_scale=qk_scale,
                    init_blocks=init_blocks,
                    local_blocks=local_blocks,
                    query_group=5,
                )
            query_group = 5
    if w4_native and query_group is None:
        capability = tuple(torch.cuda.get_device_capability(q_payload.device))
        geometry = (
            queries,
            tuple(block_table.shape),
            tuple(block_table.stride()),
            capability,
            "w4_quad",
            out.ndim,
        )
        if geometry not in _reported_w4_score_shapes:
            _reported_w4_score_shapes.add(geometry)
            print(
                f"M3PRO_DECODE_SCORE queries={queries} pages={tuple(block_table.shape)} "
                f"stride={tuple(block_table.stride())} capability={capability} "
                f"mode=w4_quad group=4 out_ndim={out.ndim} "
                f"target_verify_width={os.environ.get('RTP_LLM_DSPARK_TARGET_VERIFY_WIDTH')}",
                flush=True,
            )
        query_group = 4
    if decode_shared_output and query_group != 5:
        raise ValueError("shared Decode score requires the SM103 native W5 kernel")

    # The CUDA 13 wheel handles four centroids. Preserve the Triton paths for
    # devices, index ranges and scalar arguments outside its launch contract.
    if (
        query_heads == INDEX_CENTROIDS
        and torch.version.cuda is not None
        and torch.version.cuda.startswith("13.")
        and torch.cuda.get_device_capability(q_payload.device) in ((10, 0), (10, 3))
        and queries <= 65535 * 32
        and block_table.shape[1] < 2**27
        and max(block_table.shape[0], index_cache.shape[0]) < 2**31
        and type(qk_scale) in (float, int)
        # Match the published wheel's host-scalar bound before dispatch.
        and abs(qk_scale) <= 3.402823466e38
        and all(type(n) is int and 0 <= n < 2**31 for n in (init_blocks, local_blocks))
        and _msa_supports_score_layout(out)
    ):
        try:
            from fmha_sm100 import sparse_main_scores
        except ImportError:
            pass
        else:
            # A 32-row group keeps large prefills within the CUDA grid Y limit.
            return sparse_main_scores(
                *tensors,
                qk_scale=qk_scale,
                init_blocks=init_blocks,
                local_blocks=local_blocks,
                query_group=32 if queries > 65535 else query_group,
                query_tile=8 if native_prefill else None,
            )

    if query_group is not None:
        from .quad_query_native import quad_query_scores_out

        complete_store = (decode_shared_output or native_prefill) and out.is_contiguous()
        return quad_query_scores_out(
            *tensors,
            qk_scale=qk_scale,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            blocks_per_program=8,
            num_warps=4,
            query_tile=8,
            query_group=query_group,
            single_owner_fast_path=not native_prefill or complete_store,
            native_nvfp4=True,
            complete_shared_store=complete_store,
        )
    if queries and block_table.shape[1]:
        blocks_per_program = 16
        block_programs = min(triton.cdiv(block_table.shape[1], blocks_per_program), 128)
        out.fill_(-float("inf"))
        _block_score_kernel[(queries, block_programs)](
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
            query_heads=query_heads,
            qk_scale=float(qk_scale),
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            blocks_per_program=blocks_per_program,
            program_stride=block_programs * blocks_per_program,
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
        raise ValueError("values_out must be FP32 [queries,heads,topk]")
    if indices_out.shape != expected_output_shape or indices_out.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("indices_out must be INT32 or INT64 [queries,heads,topk]")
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
    # Native Top128 already maps invalid winners to index -1.
    if indices_out.dtype != torch.int32 and values_out.numel():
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
        (q_payload.shape[0], q_payload.shape[1], block_table.shape[1]),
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
    native_prefill: bool = False,
    is_decode: bool = False,
) -> IndexSelection:
    """Select one shared page set from four compressed index centroids."""
    if q_payload.ndim != 3 or q_payload.shape[1] != INDEX_CENTROIDS:
        raise ValueError("shared selection requires Q4 payload [queries,4,64]")
    if topk <= 0:
        raise ValueError("topk must be positive")
    use_native_prefill = (
        native_prefill
        and q_payload.shape[0] > 0
        and block_table.ndim == 2
        and block_table.shape[0] > 0
        and block_table.shape[1] >= topk
        and q_payload.is_cuda
        and torch.cuda.get_device_capability(q_payload.device) == (10, 3)
        and native_topk128_available()
    )
    use_w4_shared = False
    if not use_native_prefill and _w4_score_policy_shared():
        use_w4_shared = w4_native_gate(
            q_payload.shape[0], block_table, q_payload.device
        )
    use_shared_decode = (
        is_decode
        and not native_prefill
        and _decode_shared_score_geometry(q_payload.shape[0], block_table)
        and q_payload.is_cuda
        and torch.cuda.get_device_capability(q_payload.device) == (10, 3)
    )
    shared_scores = use_native_prefill or use_w4_shared or use_shared_decode
    score_shape = (
        (q_payload.shape[0], block_table.shape[1])
        if shared_scores
        else (q_payload.shape[0], INDEX_CENTROIDS, block_table.shape[1])
    )
    score_buffer = torch.empty(
        score_shape,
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
        score_buffer,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        native_prefill=use_native_prefill,
        w4_shared_out=use_w4_shared,
        decode_shared_output=use_shared_decode,
    )
    scores = (
        score_buffer if shared_scores else reduce_centroid_block_scores(score_buffer)
    )
    selected = min(topk, scores.shape[-1])
    # D1a #3: the native fused Top-128 operator replaces the torch.topk
    # 4-kernel mbtopk decomposition (one kernel per call, ~62 calls/step at
    # decode). Guarded to the exact k=128 no-padding case; the generic
    # torch.topk path remains for every other configuration.
    use_native_topk = selected == topk == TOPK_BLOCKS and native_topk128_available()
    if use_native_topk:
        values = torch.empty(
            (scores.shape[0], topk), dtype=torch.float32, device=scores.device
        )
        indices = torch.empty(
            (scores.shape[0], topk), dtype=torch.int32, device=scores.device
        )
        use_small_decode_topk = (
            is_decode
            and 0 < scores.shape[0] <= 8
            and scores.shape[1] >= _SMALL_DECODE_TOPK_MIN_SCORE_WIDTH
            and query_batch_ids.dtype
            == query_positions.dtype
            == sequence_lengths.dtype
            == torch.int32
            and query_batch_ids.is_contiguous()
            and query_positions.is_contiguous()
            and sequence_lengths.is_contiguous()
            and torch.cuda.get_device_capability(scores.device) == (10, 3)
        )
        decode_topk = None
        if use_small_decode_topk:
            if scores.shape[1] <= _SMALL_DECODE_TOPK_MAX_SCORE_WIDTH:
                decode_topk = getattr(_rtp_llm_ops, "topk_v3_k128_small_decode", None)
            else:
                decode_topk = getattr(_rtp_llm_ops, "topk_v3_k128_adaptive_decode", None)
        if decode_topk is not None:
            decode_topk(
                scores,
                query_batch_ids,
                query_positions,
                sequence_lengths,
                indices,
                values,
            )
        else:
            _rtp_llm_ops.topk_v3_k128(
                scores.view(-1, scores.shape[-1]),
                indices.view(-1, topk),
                values.view(-1, topk),
                scores.shape[-1],
            )
    else:
        values, indices = torch.topk(scores, selected, dim=-1, sorted=False)
    if selected < topk:
        pad = topk - selected
        values = torch.cat(
            (values, values.new_full((values.shape[0], pad), -float("inf"))), -1
        )
        indices = torch.cat(
            (indices, indices.new_full((indices.shape[0], pad), -1)), -1
        )
    if not use_native_topk and values.numel():
        _sanitize_topk_kernel[(values.shape[0],)](
            values, indices, values.shape[0], topk=topk
        )
    return IndexSelection(
        indices.to(torch.int32), values, scores if return_all_scores else None
    )


def index_score_topk_shared_out(
    q_payload: torch.Tensor,
    q_scales: torch.Tensor,
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_batch_ids: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    centroid_scores_out: torch.Tensor,
    scores_out: torch.Tensor,
    values_out: torch.Tensor,
    indices_out: torch.Tensor,
    *,
    init_blocks: int = 1,
    local_blocks: int = 9,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocation-free shared selection for eager/CUDA-graph hot paths."""
    queries = q_payload.shape[0]
    logical_blocks = block_table.shape[1]
    topk = indices_out.shape[-1]
    score_capacity = scores_out.shape[1] if scores_out.ndim == 2 else 0
    if q_payload.ndim != 3 or q_payload.shape[1] != INDEX_CENTROIDS:
        raise ValueError("shared selection requires Q4 payload [queries,4,64]")
    if centroid_scores_out.shape != (queries, INDEX_CENTROIDS, logical_blocks):
        raise ValueError("centroid_scores_out must be FP32 [queries,4,blocks]")
    if centroid_scores_out.dtype != torch.float32:
        raise TypeError("centroid_scores_out must be FP32")
    if (
        scores_out.ndim != 2
        or scores_out.shape[0] != queries
        or score_capacity < max(logical_blocks, topk)
        or scores_out.dtype != torch.float32
    ):
        raise ValueError(
            "scores_out must be FP32 [queries,capacity] with capacity >= blocks,topk"
        )
    if values_out.shape != (queries, topk) or values_out.dtype != torch.float32:
        raise ValueError("values_out must be FP32 [queries,topk]")
    if indices_out.shape != (queries, topk) or indices_out.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("indices_out must be INT32 or INT64 [queries,topk]")
    outputs = (centroid_scores_out, scores_out, values_out, indices_out)
    if any(
        not tensor.is_cuda
        or tensor.device != q_payload.device
        or not tensor.is_contiguous()
        for tensor in outputs
    ):
        raise ValueError("shared selection outputs must be contiguous on the Q device")
    index_block_scores_out(
        q_payload,
        q_scales,
        index_cache,
        block_table,
        query_batch_ids,
        query_positions,
        sequence_lengths,
        centroid_scores_out,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
    )
    scores_out.fill_(-float("inf"))
    torch.amax(
        centroid_scores_out,
        dim=1,
        out=scores_out[:, :logical_blocks],
    )
    if indices_out.dtype == torch.int32:
        if topk != TOPK_BLOCKS or not native_topk128_available():
            raise ValueError("INT32 TopK output requires the native Top128 operator")
        _rtp_llm_ops.topk_v3_k128(scores_out, indices_out, values_out, score_capacity)
    else:
        torch.topk(
            scores_out,
            topk,
            dim=-1,
            sorted=False,
            out=(values_out, indices_out),
        )
    if indices_out.dtype != torch.int32 and values_out.numel():
        _sanitize_topk_kernel[(queries,)](values_out, indices_out, queries, topk=topk)
    return indices_out, values_out
