"""Paged sparse GQA attention for Qwen4 decode and context-style prefill.

The QSA indexer returns request-local absolute token indices.  This kernel maps
each selected token through the main MHA cache block table and performs GQA
attention without materialising gathered K/V tensors.  It is intentionally
Qwen4-specific: BF16 or FP8 E4M3 HND cache layout, token-level selections, and block id zero
reserved as the allocator sentinel.

The same B/S-shaped primitive serves ordinary decode, target verification, and
the correctness-first MTP draft incremental-prefill bridge (which invokes it
once per ragged request with ``B=1``).  Model-level routing remains explicitly
gated until indexer side-pool scoring/writes and prefix semantics are connected.
"""

import os

import torch
import triton
import triton.language as tl

_BLOCK_K = 64


def _validate_sparse_paged_indices(
    block_table: torch.Tensor,
    kv_lens: torch.Tensor,
    selected: torch.Tensor,
    *,
    page_size: int,
    cache_blocks: int,
    scratch_blocks: int = 0,
) -> None:
    """Check paged reads with one device-to-host verdict on valid inputs."""
    table_width = int(block_table.shape[1])
    invalid_lengths = (kv_lens < 0) | (kv_lens > table_width * page_size)
    if selected.numel():
        invalid_negative = selected < -1
        invalid_visible = (selected >= 0) & (selected >= kv_lens.unsqueeze(-1))
        logical_blocks = torch.clamp_min(selected, 0) // page_size
        invalid_logical = logical_blocks >= table_width
        # An invalid selected index must never reach gather before its error
        # is reported. Clamp only the lookup; invalid_logical retains the
        # original value for the verdict and the diagnostic below.
        safe_logical_blocks = logical_blocks.clamp(max=table_width - 1)
        physical = torch.gather(
            block_table.unsqueeze(1).expand(-1, selected.shape[1], -1),
            2,
            safe_logical_blocks.to(torch.long),
        )
        invalid_missing = (selected >= 0) & (physical <= 0)
        total_blocks = cache_blocks + scratch_blocks
        invalid_pool = (selected >= 0) & (
            (physical >= total_blocks)
            | ((scratch_blocks > 0) & (physical == cache_blocks))
        )
        invalid_selection = (
            invalid_negative
            | invalid_visible
            | invalid_logical
            | invalid_missing
            | invalid_pool
        )
        failed = invalid_lengths.any() | invalid_selection.any()
    else:
        failed = invalid_lengths.any()
    if not bool(failed.item()):
        return

    # Error paths may synchronize again to preserve the existing specific
    # diagnostics. No main-cache write has happened at this point.
    if bool(invalid_lengths.any().item()):
        raise ValueError("kv_lens exceed the block-table token capacity")
    if selected.numel():
        if bool(invalid_negative.any().item()):
            raise ValueError("selected indices may only use -1 as padding")
        if bool(invalid_visible.any().item()):
            raise ValueError("selected contains an index outside its row's kv_len")
        if bool(invalid_logical.any().item()):
            raise ValueError("selected index exceeds the block-table width")
        if bool(invalid_missing.any().item()):
            raise ValueError("selected index resolves to an unallocated cache block")
        max_physical = int(physical.masked_fill(selected < 0, 0).max().item())
        raise ValueError(
            f"block table physical id {max_physical} exceeds cache blocks {cache_blocks + scratch_blocks}"
        )


def main_kv_scale_view(cache, scale, *, kv_heads, page_size):
    """Validate the native per-token/head K/V dequant scale layout.

    The fused native writer currently casts to E4M3 and writes unit scales.
    Readers consume the stored scale rather than assuming that value, so PD
    copies and future scaled writers preserve the same cache contract.
    No tensor contents are read back during capture.
    """
    if cache.dtype == torch.bfloat16:
        return None
    if cache.dtype != torch.float8_e4m3fn:
        raise ValueError("QSA main KV must be BF16 or FP8 E4M3")
    pages = int(cache.shape[0])
    if scale is None or scale.dtype != torch.float32 or scale.device != cache.device:
        raise ValueError("FP8 main KV requires device-local FP32 K/V scales")
    shape = (pages, 2, kv_heads, page_size)
    if scale.ndim == 2:
        width = 2 * kv_heads * page_size
        if scale.shape[0] != pages or scale.shape[1] < width or scale.stride(1) != 1:
            raise ValueError("FP8 main KV packed scale geometry is invalid")
        return torch.as_strided(
            scale, shape, (scale.stride(0), kv_heads * page_size, page_size, 1)
        )
    if tuple(scale.shape) != shape or tuple(scale.stride()[1:]) != (
        kv_heads * page_size,
        page_size,
        1,
    ):
        raise ValueError("FP8 main KV scale geometry must be HND per-token/head")
    return scale


@triton.jit
def _sparse_paged_online_split_kernel(
    q_ptr,
    cache_ptr,
    cache_scale_ptr,
    scratch_ptr,
    scratch_scale_ptr,
    block_table_ptr,
    kv_lens_ptr,
    selected_ptr,
    partial_ptr,
    stride_q_b,
    stride_q_h,
    stride_q_s,
    stride_cache_page,
    stride_cache_kv,
    stride_cache_h,
    stride_cache_token,
    stride_scale_page,
    stride_scale_kv,
    stride_scale_h,
    stride_scale_token,
    stride_bt_b,
    stride_bt_block,
    stride_len_b,
    stride_len_s,
    stride_sel_b,
    stride_sel_s,
    selected_width,
    max_blocks,
    cache_blocks,
    scratch_blocks,
    stride_scratch_page,
    stride_scratch_scale_page,
    HAS_COUNT: tl.constexpr,
    PHYSICAL_LOCATORS: tl.constexpr,
    SEPARATE_SCRATCH: tl.constexpr,
    FP8_CACHE: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    QUERY_LEN,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCKS_PER_SPLIT: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    head = tl.program_id(2)
    query = tl.program_id(0).to(tl.int64) // NUM_SPLITS
    split = tl.program_id(0) % NUM_SPLITS
    kv_head = head // (H_Q // H_KV)
    rd = tl.arange(0, D)
    q = tl.load(
        q_ptr + batch * stride_q_b + head * stride_q_h + query * stride_q_s + rd
    ).to(tl.float32)
    row = selected_ptr + batch * stride_sel_b + query * stride_sel_s
    kv_len = tl.load(kv_lens_ptr + batch * stride_len_b + query * stride_len_s)
    maximum = tl.full((), float("-inf"), tl.float32)
    normalizer = tl.zeros((), tl.float32)
    acc = tl.zeros((D,), tl.float32)
    count = (
        tl.minimum(tl.maximum(tl.load(row + selected_width), 0), selected_width)
        if HAS_COUNT
        else selected_width
    )
    limit = tl.maximum(
        0,
        tl.minimum(
            BLOCKS_PER_SPLIT, tl.cdiv(count - split * BLOCK_K, NUM_SPLITS * BLOCK_K)
        ),
    )
    for block in range(limit):
        # Interleave chunks so a short valid prefix is not concentrated in
        # one partition when the selected tensor has a fixed wide capacity.
        offset = (block * NUM_SPLITS + split) * BLOCK_K + tl.arange(0, BLOCK_K)
        index = tl.load(row + offset, mask=offset < count, other=-1)
        logical = index // PAGE_SIZE
        if PHYSICAL_LOCATORS:
            physical = logical.to(tl.int64)
            valid = (
                (offset < count)
                & (index >= 0)
                & (physical > 0)
                & (physical < cache_blocks + scratch_blocks)
                & ((scratch_blocks == 0) | (physical != cache_blocks))
            )
        else:
            candidate = (offset < count) & (index >= 0) & (index < kv_len)
            physical = tl.load(
                block_table_ptr + batch * stride_bt_b + logical * stride_bt_block,
                mask=candidate & (logical < max_blocks),
                other=0,
            ).to(tl.int64)
            valid = (
                candidate
                & (logical < max_blocks)
                & (physical > 0)
                & (physical < cache_blocks + scratch_blocks)
                & ((scratch_blocks == 0) | (physical != cache_blocks))
            )
        cache_row = (
            kv_head * stride_cache_h
            + (index % PAGE_SIZE)[:, None] * stride_cache_token
            + rd[None, :]
        )
        key_ptr = cache_ptr + physical[:, None] * stride_cache_page + cache_row
        if SEPARATE_SCRATCH:
            staged = physical >= cache_blocks
            key_ptr = tl.where(
                staged[:, None],
                scratch_ptr + (physical[:, None] - cache_blocks) * stride_scratch_page + cache_row,
                key_ptr,
            )
        key = tl.load(key_ptr, mask=valid[:, None], other=0.0).to(tl.float32)
        if FP8_CACHE:
            scale_row = kv_head * stride_scale_h + (index % PAGE_SIZE) * stride_scale_token
            scale_ptr = cache_scale_ptr + physical * stride_scale_page + scale_row
            if SEPARATE_SCRATCH:
                scale_ptr = tl.where(
                    staged,
                    scratch_scale_ptr + (physical - cache_blocks) * stride_scratch_scale_page + scale_row,
                    scale_ptr,
                )
            key *= tl.load(scale_ptr, mask=valid, other=1.0)[:, None]
        score = tl.sum(q[None, :] * key, axis=1) * SCALE
        score = tl.where(valid, score, float("-inf"))
        next_max = tl.maximum(maximum, tl.max(score, axis=0))
        alpha = tl.where(next_max == float("-inf"), 0.0, tl.exp(maximum - next_max))
        weights = tl.where(valid, tl.exp(score - next_max), 0.0)
        value = tl.load(key_ptr + stride_cache_kv, mask=valid[:, None], other=0.0).to(
            tl.float32
        )
        if FP8_CACHE:
            value *= tl.load(scale_ptr + stride_scale_kv, mask=valid, other=1.0)[
                :, None
            ]
        acc = acc * alpha + tl.sum(weights[:, None] * value, axis=0)
        normalizer = normalizer * alpha + tl.sum(weights)
        maximum = next_max
    output_row = (batch * H_Q + head) * tl.cast(QUERY_LEN, tl.int64) + query
    if NUM_SPLITS == 1:
        out = tl.where(normalizer > 0, acc / normalizer, 0.0)
        tl.store(partial_ptr + output_row * D + rd, out.to(q_ptr.dtype.element_ty))
    else:
        base = partial_ptr + (output_row * NUM_SPLITS + split) * (D + 2)
        tl.store(base + rd, acc)
        tl.store(base + D, maximum)
        tl.store(base + D + 1, normalizer)


@triton.jit
def _merge_sparse_paged_splits_kernel(
    partial_ptr,
    out_ptr,
    gate_ptr,
    D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HEADS: tl.constexpr,
    QUERIES,
    WITH_GATE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    queries64 = tl.cast(QUERIES, tl.int64)
    splits = tl.arange(0, NUM_SPLITS)
    rd = tl.arange(0, D)
    base = partial_ptr + row * NUM_SPLITS * (D + 2)
    maxima = tl.load(base + splits * (D + 2) + D)
    sums = tl.load(base + splits * (D + 2) + D + 1)
    maximum = tl.max(maxima, axis=0)
    # Empty partitions contribute exactly zero, including an all-empty row.
    scale = tl.where(sums > 0, tl.exp(maxima - maximum), 0.0)
    partial = tl.load(base + splits[:, None] * (D + 2) + rd[None, :])
    numerator = tl.sum(partial * scale[:, None], axis=0)
    denominator = tl.sum(sums * scale, axis=0)
    out = tl.where(denominator > 0, numerator / denominator, 0.0)
    if WITH_GATE:
        batch = row // (HEADS * queries64)
        head = (row // queries64) % HEADS
        query = row % queries64
        offset = ((batch * queries64 + query) * HEADS + head) * D + rd
        gate = tl.load(gate_ptr + offset).to(tl.float32)
        sigmoid = tl.sigmoid(gate).to(tl.bfloat16).to(tl.float32)
        out = out.to(tl.bfloat16).to(tl.float32) * sigmoid
    else:
        offset = row * D + rd
    tl.store(out_ptr + offset, out.to(out_ptr.dtype.element_ty))


def sparse_paged_gqa_attn(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    kv_lens: torch.Tensor,
    selected: torch.Tensor,
    *,
    page_size: int,
    kv_head_num: int | None = None,
    kv_scale: torch.Tensor | None = None,
    block_k: int = _BLOCK_K,
    graph_capture: bool = False,
    output_gate: torch.Tensor | None = None,
    selected_has_count: bool = False,
    fp16_pv: bool = False,
    validate_selected: bool = True,
    _prepare_grouped_splits=None,
    _validated_plan=None,
    _physical_locators=False,
    _output_workspace=None,
    _scratch=None,
) -> torch.Tensor:
    """Attend to request-local token indices in a paged main MHA cache.

    Args:
        q: ``[B, H_q, S, D]`` BF16 CUDA queries after RoPE.
        kv_cache: HND cache ``[pages, 2, H_kv, page_size, D]`` or its packed
            two-dimensional HybridPool view.
        block_table: ``[B, max_blocks]`` int32 CUDA logical-to-physical map.
        kv_lens: ``[B, S]`` int32 CUDA visible main-KV lengths.
        selected: ``[B, S, K]`` int32 CUDA request-local token indices; ``-1``
            is padding.
        page_size: tokens per main MHA cache page.
        kv_head_num: local KV head count. Required for a packed HybridPool view,
            whose row stride may be padded by a larger cache group and therefore
            cannot be inferred from ``kv_cache.shape[1]``.
        graph_capture: capture only. The caller must validate the initial
            metadata before capture; replayed values are masked by the kernel.
        validate_selected: eager value checks. The model's trusted indexer
            path may skip these after its paged-geometry preflight; shape,
            dtype, strides and device checks still run here.
    """
    if q.dim() != 4 or q.dtype != torch.bfloat16 or not q.is_cuda:
        raise ValueError("q must be a rank-4 BF16 CUDA tensor")
    batch, q_heads, query_len, head_dim = q.shape
    if output_gate is not None and not (
        output_gate.shape == (batch, query_len, q_heads, head_dim)
        and output_gate.dtype == torch.bfloat16
        and output_gate.device == q.device
        and output_gate.is_contiguous()
    ):
        raise ValueError(
            "QSA output gate must be contiguous BF16 [B,S,H,D] on the query device"
        )
    if q_heads <= 0 or head_dim <= 0 or head_dim & (head_dim - 1):
        raise ValueError("query heads must be positive and head_dim a power of two")
    if page_size <= 0 or page_size & (page_size - 1):
        raise ValueError(f"page_size must be a positive power of two, got {page_size}")
    if block_k <= 0 or block_k & (block_k - 1):
        raise ValueError(f"block_k must be a positive power of two, got {block_k}")
    if (
        block_table.dim() != 2
        or tuple(block_table.shape[:1]) != (batch,)
        or block_table.dtype != torch.int32
    ):
        raise ValueError(f"block_table must be int32 [{batch}, max_blocks]")
    if kv_lens.shape != (batch, query_len) or kv_lens.dtype != torch.int32:
        raise ValueError(f"kv_lens must be int32 [{batch}, {query_len}]")
    if selected.dim() != 3 or selected.shape[:2] != (batch, query_len):
        raise ValueError(f"selected must have leading shape [{batch}, {query_len}]")
    if selected.dtype != torch.int32:
        raise ValueError("selected must be int32")

    if selected_has_count and selected.shape[-1] != 2052:
        raise ValueError("packed QSA requires 2051 token slots and one valid_count")

    if kv_cache.dim() == 2:
        if kv_head_num is None or kv_head_num <= 0:
            raise ValueError("kv_head_num is required for a packed HybridPool view")
        required_width = 2 * kv_head_num * page_size * head_dim
        if int(kv_cache.shape[1]) < required_width:
            raise ValueError(
                f"packed kv_cache width {kv_cache.shape[1]} is smaller than "
                f"the required main-cache width {required_width}"
            )
        if kv_cache.stride(1) != 1:
            raise ValueError("packed HybridPool rows must have contiguous elements")
        elem_stride = kv_cache.stride(1)
        kv_cache = torch.as_strided(
            kv_cache,
            (int(kv_cache.shape[0]), 2, kv_head_num, page_size, head_dim),
            (
                kv_cache.stride(0),
                kv_head_num * page_size * head_dim * elem_stride,
                page_size * head_dim * elem_stride,
                head_dim * elem_stride,
                elem_stride,
            ),
        )
    if kv_cache.dim() != 5 or int(kv_cache.shape[1]) != 2:
        raise ValueError("kv_cache must be [pages, 2, H_kv, page_size, D]")
    cache_blocks, _, kv_heads, cache_page_size, cache_head_dim = kv_cache.shape
    if kv_head_num is not None and kv_heads != kv_head_num:
        raise ValueError(
            f"kv_cache has {kv_heads} KV heads, expected kv_head_num={kv_head_num}"
        )
    if cache_page_size != page_size or cache_head_dim != head_dim:
        raise ValueError(
            "kv_cache page/head geometry does not match q: "
            f"cache={tuple(kv_cache.shape)}, page_size={page_size}, D={head_dim}"
        )
    if kv_heads <= 0 or q_heads % kv_heads:
        raise ValueError(
            f"query heads {q_heads} must be divisible by KV heads {kv_heads}"
        )
    tensors = (kv_cache, block_table, kv_lens, selected)
    if any(not tensor.is_cuda or tensor.device != q.device for tensor in tensors):
        raise ValueError(
            "q, kv_cache, block_table, kv_lens, and selected must share CUDA"
        )
    scale_view = main_kv_scale_view(
        kv_cache, kv_scale, kv_heads=kv_heads, page_size=page_size
    )
    scale_pointer = kv_cache if scale_view is None else scale_view
    scale_strides = (0, 0, 0, 0) if scale_view is None else scale_view.stride()
    expected_inner_strides = (
        kv_heads * page_size * head_dim,
        page_size * head_dim,
        head_dim,
        1,
    )
    if tuple(kv_cache.stride()[1:]) != expected_inner_strides:
        raise ValueError(
            "kv_cache must use HND inner layout; got strides "
            f"{tuple(kv_cache.stride())}"
        )
    if int(block_table.shape[1]) == 0:
        raise ValueError("block_table must contain at least one logical block")
    if _physical_locators != (_output_workspace is not None):
        raise ValueError("QSA direct locators and fixed attention workspace must be provided together")
    scratch_blocks = 0
    scratch_kv = kv_cache
    scratch_scale = scale_pointer
    if _scratch is not None:
        scratch_kv, raw_scratch_scale = _scratch
        if (
            scratch_kv.ndim != 5
            or scratch_kv.shape[1:] != kv_cache.shape[1:]
            or scratch_kv.stride()[1:] != kv_cache.stride()[1:]
            or scratch_kv.dtype != kv_cache.dtype
            or scratch_kv.device != kv_cache.device
            or scratch_kv.shape[0] <= 1
        ):
            raise ValueError("QSA scratch KV requires the resident cache's inner HND layout")
        scratch_blocks = scratch_kv.shape[0]
        scratch_scale = main_kv_scale_view(
            scratch_kv, raw_scratch_scale, kv_heads=kv_heads, page_size=page_size
        )
        if scratch_scale is None:
            scratch_scale = scratch_kv
    if _physical_locators and (_prepare_grouped_splits is not None or selected_has_count):
        raise ValueError("QSA direct locators require the unpacked resolver output")
    if _output_workspace is not None:
        output, partial = _output_workspace
        expected_output_stride = (
            (query_len * q_heads * head_dim, head_dim, q_heads * head_dim, 1)
            if output_gate is not None
            else (q_heads * query_len * head_dim, query_len * head_dim, head_dim, 1)
        )
        if (
            output.shape != q.shape
            or output.dtype != q.dtype
            or output.device != q.device
            or output.stride() != expected_output_stride
            or partial.ndim != 5
            or partial.shape[:3] != q.shape[:3]
            or partial.shape[-1] != head_dim + 2
            or partial.shape[-2] < 2
            or partial.shape[-2] & (partial.shape[-2] - 1)
            or partial.device != q.device
            or partial.dtype != torch.float32
            or not partial.is_contiguous()
            or not all(value.is_contiguous() for value in (q, block_table, kv_lens, selected))
        ):
            raise ValueError("QSA caller-owned workspace requires matching dense inputs and outputs")
    prevalidated = _physical_locators
    if _validated_plan is not None:
        from rtp_llm.models_py.kernels.cuda.qsa.contracts import PagedInputs

        prevalidated = (
            isinstance(_validated_plan, PagedInputs)
            and _validated_plan.validated_cache_blocks == cache_blocks
            and _validated_plan.page_size == page_size
            and _validated_plan.block_table is block_table
            and _validated_plan.kv_lens is kv_lens
            and _validated_plan.selected_indices is selected
            and not selected_has_count
        )
        if not prevalidated:
            raise ValueError("QSA validated plan does not own these paged operands")
    if graph_capture:
        warmup = os.environ.get("RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD") == "1"
        if not torch.cuda.is_current_stream_capturing() and not warmup:
            raise RuntimeError(
                "qwen4 sparse paged GQA graph_capture requires an active capture or graph warmup"
            )
    elif validate_selected and not prevalidated:
        if selected_has_count:
            count = selected[..., -1]
            slots = torch.arange(2051, device=selected.device)
            tokens = selected[..., :-1]
            invalid = (count < 0) | (count > 2051) | ((tokens >= 0).sum(-1) != count)
            invalid = (
                invalid.any() | ((tokens >= 0) != (slots < count.unsqueeze(-1))).any()
            )
            if bool(invalid.item()):
                raise ValueError("invalid packed QSA prefix/count")
        _validate_sparse_paged_indices(
            block_table,
            kv_lens,
            selected[..., :-1] if selected_has_count else selected,
            page_size=page_size,
            cache_blocks=cache_blocks,
            scratch_blocks=scratch_blocks,
        )

    q = q.contiguous()
    block_table = block_table.contiguous()
    kv_lens = kv_lens.contiguous()
    selected = selected.contiguous()
    output = torch.empty_like(q) if _output_workspace is None else _output_workspace[0]
    if batch == 0 or query_len == 0:
        return output

    # A model-specific grouped schedule can pack the validated selection and
    # choose its split count. Allocation, split execution and merge stay shared.
    splits = None
    if _prepare_grouped_splits is not None:
        selected, splits = _prepare_grouped_splits(
            q,
            kv_cache,
            selected,
            page_size=page_size,
            block_k=block_k,
            selected_has_count=selected_has_count,
            graph_capture=graph_capture,
            output_gate=output_gate,
            fp16_pv=fp16_pv,
        )
        selected_has_count = True

    selected_width = int(selected.shape[2]) - int(selected_has_count)
    if selected_width == 0:
        output.zero_()
        if output_gate is not None:
            output = output * torch.sigmoid(output_gate.transpose(1, 2))
        return output
    if (
        splits is None
        and not _physical_locators
        and _scratch is None
        and query_len >= 4
        and head_dim == 256
        and kv_heads in (1, 2)
        and q_heads % kv_heads == 0
        and q_heads // kv_heads in (3, 6, 12)
        and selected_width == 2051
        and torch.version.hip is None
        and torch.cuda.get_device_capability(q.device) in ((10, 0), (10, 3), (12, 0))
    ):
        from rtp_llm.models_py.kernels.cuda.qsa.chunk_paged_gqa import chunk_paged_gqa

        return chunk_paged_gqa(
            q,
            kv_cache,
            block_table,
            kv_lens,
            selected,
            scale=scale_view,
            selected_has_count=selected_has_count,
            output_gate=output_gate,
        )
    if _physical_locators:
        splits = int(_output_workspace[1].shape[-2])
    if splits is None:
        from rtp_llm.models_py.kernels.cuda.qsa.grouped_sparse_paged_fmha import (
            preferred_splits,
        )

        splits = preferred_splits(
            q, kv_cache, selected, page_size=page_size, block_k=block_k
        )
        if splits is None:
            splits = min(
                8, triton.next_power_of_2(triton.cdiv(selected_width, block_k))
            )

    if _output_workspace is None:
        partial = (
            torch.empty(
                (batch, q_heads, query_len, splits, head_dim + 2),
                dtype=torch.float32,
                device=q.device,
            )
            if splits > 1
            else output
        )
    from rtp_llm.models_py.kernels.cuda.qsa.grouped_sparse_paged_fmha import (
        grouped_sparse_paged_split,
        is_supported,
    )

    grouped_scratch = (
        (scratch_kv, None if scale_view is None else scratch_scale)
        if _scratch is not None
        else None
    )
    grouped = (
        _prepare_grouped_splits is not None
        or is_supported(
            q,
            kv_cache,
            block_table,
            kv_lens,
            selected,
            partial,
            page_size=page_size,
            splits=splits,
            block_k=block_k,
            scale=scale_view,
            selected_has_count=selected_has_count,
            physical_locators=_physical_locators,
            scratch=grouped_scratch,
        )
    )
    if grouped:
        grouped_sparse_paged_split(
            q,
            kv_cache,
            block_table,
            kv_lens,
            selected,
            partial,
            page_size=page_size,
            splits=splits,
            scale=scale_view,
            selected_has_count=selected_has_count,
            fp16_pv=fp16_pv,
            physical_locators=_physical_locators,
            scratch=grouped_scratch,
        )
    if not grouped:
        _sparse_paged_online_split_kernel[(query_len * splits, batch, q_heads)](
            q,
            kv_cache,
            scale_pointer,
            scratch_kv,
            scratch_scale,
            block_table,
            kv_lens,
            selected,
            partial,
            *q.stride()[:3],
            *kv_cache.stride()[:4],
            *scale_strides,
            *block_table.stride(),
            *kv_lens.stride(),
            *selected.stride()[:2],
            selected_width,
            int(block_table.shape[1]),
            cache_blocks,
            scratch_blocks,
            scratch_kv.stride(0),
            scratch_scale.stride(0),
            HAS_COUNT=selected_has_count,
            PHYSICAL_LOCATORS=_physical_locators,
            SEPARATE_SCRATCH=_scratch is not None,
            FP8_CACHE=scale_view is not None,
            H_Q=q_heads,
            H_KV=kv_heads,
            QUERY_LEN=query_len,
            PAGE_SIZE=page_size,
            D=head_dim,
            SCALE=1.0 / float(head_dim) ** 0.5,
            BLOCK_K=block_k,
            NUM_SPLITS=splits,
            BLOCKS_PER_SPLIT=triton.cdiv(selected_width, block_k * splits),
        )
    if splits > 1:
        if output_gate is not None and _output_workspace is None:
            # The owner consumes [B,S,H,D]. Store that layout directly, while
            # retaining the public attention result's logical [B,H,S,D] shape.
            output = torch.empty(
                (batch, query_len, q_heads, head_dim), device=q.device, dtype=q.dtype
            ).transpose(1, 2)
        _merge_sparse_paged_splits_kernel[(batch * q_heads * query_len,)](
            partial,
            output,
            output_gate if output_gate is not None else output,
            D=head_dim,
            NUM_SPLITS=splits,
            HEADS=q_heads,
            QUERIES=query_len,
            WITH_GATE=output_gate is not None,
        )
    elif output_gate is not None:
        output = output * torch.sigmoid(output_gate.transpose(1, 2))
    return output
