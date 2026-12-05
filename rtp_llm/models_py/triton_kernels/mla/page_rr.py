"""Shared MLA Page-RR cache movement and device coordinate kernels."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

_BLOCK_ELEMENTS = 4096


@dataclass
class _PrefixMetadata:
    # The descriptor owns staging until its async copy/graph replay is finished.
    host: torch.Tensor
    device: torch.Tensor
    ready: torch.cuda.Event
    producer_stream: int
    restore_tiles: int


def _metadata(descriptor, device):
    stream = torch.cuda.current_stream(device)
    metadata = descriptor._cuda_metadata
    if metadata is None or metadata.device.device != device:
        features = descriptor.feature_width
        tile_offsets = [0]
        for length in descriptor.prefix_lens:
            tile_offsets.append(
                tile_offsets[-1] + triton.cdiv(length * features, _BLOCK_ELEMENTS)
            )
        host = torch.tensor(
            (
                descriptor.request_indices + (0,),
                descriptor.global_page_starts + (0,),
                descriptor.prefix_lens + (0,),
                descriptor.local_page_offsets,
                descriptor.output_token_offsets,
                tuple(tile_offsets),
            ),
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
        metadata = _PrefixMetadata(
            host,
            host.to(device=device, non_blocking=True),
            torch.cuda.Event(),
            stream.cuda_stream,
            tile_offsets[-1],
        )
        metadata.ready.record(stream)
        object.__setattr__(descriptor, "_cuda_metadata", metadata)
    elif metadata.producer_stream != stream.cuda_stream:
        stream.wait_event(metadata.ready)
        metadata.device.record_stream(stream)
    return metadata


@triton.jit(do_not_specialize=["REQUESTS"])
def _request_for_index(Offsets, index, REQUESTS):
    # upper_bound skips empty requests, including consecutive empty prefixes.
    lo = 0
    hi = REQUESTS
    while lo < hi:
        mid = (lo + hi) // 2
        end = tl.load(Offsets + mid + 1)
        before_end = index < end
        hi = tl.where(before_end, mid, hi)
        lo = tl.where(before_end, lo, mid + 1)
    return lo


# Request sizes and pool bounds must reuse the kernels prepared by warmup.
@triton.jit(
    do_not_specialize=[
        "REQUESTS",
        "CACHE_BLOCKS",
        "TABLE_WIDTH",
        "TABLE_REQUEST_STRIDE",
    ]
)
def _pack_prefix_kernel(
    Cache,
    Table,
    Metadata,
    Output,
    REQUESTS,
    PAGE_TOKENS: tl.constexpr,
    KERNEL_PAGE_TOKENS: tl.constexpr,
    SHARDS: tl.constexpr,
    RANK: tl.constexpr,
    FEATURES: tl.constexpr,
    CACHE_BLOCKS,
    CACHE_BLOCK_STRIDE: tl.constexpr,
    CACHE_TOKEN_STRIDE: tl.constexpr,
    CACHE_FEATURE_STRIDE: tl.constexpr,
    INDEXER_FP8: tl.constexpr,
    ALLOW_RESERVED_ZERO: tl.constexpr,
    TABLE_WIDTH,
    TABLE_REQUEST_STRIDE,
    TABLE_PAGE_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    packed_page = tl.program_id(0).to(tl.int64)
    row_width = REQUESTS + 1
    request_indices = Metadata
    global_page_starts = Metadata + row_width
    prefix_lens = Metadata + 2 * row_width
    offsets = Metadata + 3 * row_width
    request = _request_for_index(offsets, packed_page, REQUESTS).to(tl.int64)
    packed_slot = packed_page - tl.load(offsets + request)
    prefix_len = tl.load(prefix_lens + request)
    global_page_start = tl.load(global_page_starts + request)
    first_relative_page = (RANK - global_page_start % SHARDS + SHARDS) % SHARDS
    relative_page = first_relative_page + packed_slot * SHARDS
    physical_pages = (prefix_len + PAGE_TOKENS - 1) // PAGE_TOKENS
    global_page = global_page_start + relative_page
    request_idx = tl.load(request_indices + request)
    # Ownership/payloads use physical pages; the live cache and table expose
    # kernel subpages. Mask the partial terminal page before reading its IDs.
    elements = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    token = elements // FEATURES
    feature = elements % FEATURES
    owned = (
        (relative_page < physical_pages)
        & (token < PAGE_TOKENS)
        & (relative_page * PAGE_TOKENS + token < prefix_len)
    )
    owner_local_page = global_page // SHARDS
    kernel_page = (
        owner_local_page * (PAGE_TOKENS // KERNEL_PAGE_TOKENS)
        + token // KERNEL_PAGE_TOKENS
    )
    in_table = kernel_page < TABLE_WIDTH
    block_id = tl.load(
        Table + request_idx * TABLE_REQUEST_STRIDE + kernel_page * TABLE_PAGE_STRIDE,
        mask=owned & in_table,
        other=0,
    ).to(tl.int64)
    valid_block = (
        (block_id >= (0 if ALLOW_RESERVED_ZERO else 1))
        & (block_id < CACHE_BLOCKS)
        & in_table
    )
    # debug=True is part of the launch contract: these checks remain enabled.
    tl.device_assert(
        (~owned) | valid_block,
        "packed owner page points to a null, reserved, or out-of-range block",
    )
    live = owned & valid_block
    if INDEXER_FP8:
        # The opaque 132-byte entry is block-planar: every K vector precedes
        # the page's FP32 scales. Its [page,132] view is not a token record.
        cache_offset = tl.where(
            feature < 128,
            (token % KERNEL_PAGE_TOKENS) * 128 + feature,
            KERNEL_PAGE_TOKENS * 128 + (token % KERNEL_PAGE_TOKENS) * 4 + feature - 128,
        )
    else:
        cache_offset = (
            token % KERNEL_PAGE_TOKENS
        ) * CACHE_TOKEN_STRIDE + feature * CACHE_FEATURE_STRIDE
    values = tl.load(
        Cache + block_id * CACHE_BLOCK_STRIDE + cache_offset,
        mask=live,
        other=0.0,
    )
    tl.store(
        Output + packed_page * PAGE_TOKENS * FEATURES + elements,
        values,
        mask=elements < PAGE_TOKENS * FEATURES,
    )


@triton.jit(do_not_specialize=["REQUESTS", "LOCAL_PAGES", "TOTAL_TOKENS"])
def _restore_prefix_kernel(
    Gathered,
    Metadata,
    Output,
    Suffix,
    REQUESTS,
    PAGE_TOKENS: tl.constexpr,
    SHARDS: tl.constexpr,
    LOCAL_PAGES,
    FEATURES: tl.constexpr,
    SUFFIX_WIDTH: tl.constexpr,
    INDEXER_FP8: tl.constexpr,
    TOTAL_TOKENS,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    row_width = REQUESTS + 1
    global_page_starts = Metadata + row_width
    prefix_lens = Metadata + 2 * row_width
    local_page_offsets = Metadata + 3 * row_width
    output_token_offsets = Metadata + 4 * row_width
    tile_offsets = Metadata + 5 * row_width
    request = _request_for_index(tile_offsets, tile, REQUESTS)
    elements = (tile - tl.load(tile_offsets + request)) * BLOCK + tl.arange(0, BLOCK)
    position = elements // FEATURES
    feature = elements % FEATURES
    relative_page = position // PAGE_TOKENS
    global_page_start = tl.load(global_page_starts + request)
    global_page = global_page_start + relative_page
    owner = global_page % SHARDS
    first_relative_page = (owner - global_page_start % SHARDS + SHARDS) % SHARDS
    packed_slot = (relative_page - first_relative_page) // SHARDS
    packed_page = tl.load(local_page_offsets + request) + packed_slot
    source = (
        (owner * LOCAL_PAGES + packed_page) * PAGE_TOKENS + position % PAGE_TOKENS
    ) * FEATURES + feature
    live = position < tl.load(prefix_lens + request)
    values = tl.load(Gathered + source, mask=live, other=0.0)
    output_token = tl.load(output_token_offsets + request) + position
    if SUFFIX_WIDTH:
        latent_width: tl.constexpr = FEATURES - SUFFIX_WIDTH
        is_latent = feature < latent_width
        tl.store(
            Output + output_token * latent_width + feature,
            values,
            mask=live & is_latent,
        )
        tl.store(
            Suffix + output_token * SUFFIX_WIDTH + feature - latent_width,
            values,
            mask=live & ~is_latent,
        )
    elif INDEXER_FP8:
        # Canonical workspace has contiguous K[N,128], then FP32 scales[N].
        # The gather payload remains interleaved bytes for the common reader.
        destination = tl.where(
            feature < 128,
            output_token * 128 + feature,
            TOTAL_TOKENS.to(tl.int64) * 128 + output_token * 4 + feature - 128,
        )
        tl.store(Output + destination, values, mask=live)
    else:
        tl.store(Output + output_token * FEATURES + feature, values, mask=live)


def pack_prefix_cuda(
    cache,
    table,
    descriptor,
    rank,
    output,
    *,
    indexer_fp8=False,
    allow_reserved_block_zero=False
):
    if indexer_fp8 and (cache.dtype != torch.uint8 or descriptor.feature_width != 132):
        raise ValueError("FP8 Indexer pages require 132 raw bytes per token")
    with torch.cuda.device(cache.device):
        metadata = _metadata(descriptor, cache.device)
        features = descriptor.feature_width
        _pack_prefix_kernel[
            (
                descriptor.total_local_pages,
                triton.cdiv(descriptor.page_tokens * features, _BLOCK_ELEMENTS),
            )
        ](
            cache,
            table,
            metadata.device,
            output,
            descriptor.batch_size,
            descriptor.page_tokens,
            cache.shape[1],
            descriptor.shard_size,
            rank,
            features,
            cache.shape[0],
            cache.stride(0),
            cache.stride(1),
            cache.stride(2),
            indexer_fp8,
            allow_reserved_block_zero,
            table.shape[1],
            table.stride(0),
            table.stride(1),
            _BLOCK_ELEMENTS,
            num_warps=4,
            debug=True,
        )


def restore_prefix_cuda(
    gathered, descriptor, output, *, indexer_fp8=False, suffix=None
):
    if indexer_fp8 and (
        gathered.dtype != torch.uint8 or descriptor.feature_width != 132
    ):
        raise ValueError("FP8 Indexer payload requires 132 raw bytes per token")
    with torch.cuda.device(gathered.device):
        metadata = _metadata(descriptor, gathered.device)
        _restore_prefix_kernel[(metadata.restore_tiles,)](
            gathered,
            metadata.device,
            output,
            output if suffix is None else suffix,
            descriptor.batch_size,
            descriptor.page_tokens,
            descriptor.shard_size,
            descriptor.total_local_pages,
            descriptor.feature_width,
            0 if suffix is None else suffix.shape[1],
            indexer_fp8,
            descriptor.total_tokens,
            _BLOCK_ELEMENTS,
            num_warps=4,
        )


@triton.jit(do_not_specialize=["table_width", "table_stride"])
def _page_rr_cache_slot(
    position,
    batch,
    active,
    table,
    table_width,
    table_stride,
    page_size: tl.constexpr,
    kernel_page_size: tl.constexpr,
    cp_size: tl.constexpr,
    cp_rank: tl.constexpr,
    check_owner: tl.constexpr = False,
    allow_reserved_block_zero: tl.constexpr = False,
):
    # Ownership uses physical pages; tables and cache writers use kernel subpages.
    global_page = position // page_size
    offset = position % page_size
    local_page = global_page // cp_size * (page_size // kernel_page_size)
    local_page += offset // kernel_page_size
    owner = active & (position >= 0) & (global_page % cp_size == cp_rank)
    in_table = (local_page >= 0) & (local_page < table_width)
    physical_page = tl.load(
        table + batch * table_stride + local_page, owner & in_table, other=-1
    )
    if check_owner:
        tl.device_assert((~active) | (position >= 0), "positions must be non-negative")
        tl.device_assert(
            (~owner) | in_table,
            "local block table width is insufficient for an owner page",
        )
        tl.device_assert(
            (~owner)
            | (~in_table)
            | (physical_page >= (0 if allow_reserved_block_zero else 1)),
            "owner page points to a null or unused local block",
        )
    slot = physical_page.to(tl.int64) * kernel_page_size + offset % kernel_page_size
    # Page zero is reserved for padding, and non-owner writes are no-ops.
    return tl.where(owner & in_table & (physical_page > 0), slot, -1)


@triton.jit(
    do_not_specialize=[
        "tokens",
        "table_width",
        "table_stride",
        "request_count",
        "fixed_q_len",
        "max_q_len",
    ]
)
def _prepare_prefill_metadata(
    padding_offset,
    prefix_lengths,
    valid_token_mask,
    table,
    slots,
    tokens,
    table_width,
    table_stride,
    request_count,
    fixed_q_len,
    max_q_len,
    page_size: tl.constexpr,
    kernel_page_size: tl.constexpr,
    cp_size: tl.constexpr,
    cp_rank: tl.constexpr,
    has_valid_mask: tl.constexpr,
    block: tl.constexpr,
    allow_reserved_block_zero: tl.constexpr = False,
):
    row = tl.program_id(0) * block + tl.arange(0, block)
    valid = row < tokens
    # Use the framework's packed-to-padded map for ragged requests, as in RoPE.
    if fixed_q_len:
        batch = row // fixed_q_len
        offset = row % fixed_q_len
    else:
        padded = row + tl.load(padding_offset + row, valid, other=0)
        batch = padded // max_q_len
        offset = padded % max_q_len
    active = valid
    if has_valid_mask:
        active = active & tl.load(valid_token_mask + row, valid, other=False)
    in_batch = (batch >= 0) & (batch < request_count)
    tl.device_assert((~active) | in_batch, "batch index out of range")
    position = tl.load(prefix_lengths + batch, valid & in_batch, other=0) + offset
    slot = _page_rr_cache_slot(
        position,
        batch,
        active & in_batch,
        table,
        table_width,
        table_stride,
        page_size,
        kernel_page_size,
        cp_size,
        cp_rank,
        check_owner=True,
        allow_reserved_block_zero=allow_reserved_block_zero,
    )
    tl.store(slots + row, slot, valid)


@triton.jit(
    do_not_specialize=[
        "rows",
        "table_width",
        "table_stride",
        "queries",
        "request_count",
    ]
)
def _prepare_decode_metadata(
    sequence_base,
    capture_lengths,
    cu_seqlens,
    valid_token_mask,
    table,
    query_tables,
    positions,
    slots,
    local_lengths,
    rows,
    table_width,
    table_stride,
    queries,
    page_size: tl.constexpr,
    kernel_page_size: tl.constexpr,
    cp_size: tl.constexpr,
    cp_rank: tl.constexpr,
    multi_query_update: tl.constexpr,
    graph_decode: tl.constexpr,
    mtp_update: tl.constexpr,
    has_valid_mask: tl.constexpr,
    block: tl.constexpr,
    table_block: tl.constexpr = 128,
    compact_queries: tl.constexpr = False,
    packed_draft_update: tl.constexpr = False,
    request_count=None,
    kv_lengths=None,
    causal_lengths=None,
):
    row = tl.program_id(0) * block + tl.arange(0, block)
    valid = row < rows
    active = valid
    if packed_draft_update:
        # Find the first request whose end exceeds this packed row. Empty
        # requests are skipped, and rows past the last end are inactive.
        lo = tl.full((block,), 0, tl.int32)
        hi = lo + request_count
        steps = request_count
        while steps > 0:
            mid = (lo + hi) // 2
            searching = valid & (lo < hi)
            end = tl.load(cu_seqlens + mid + 1, searching, other=0)
            before_end = row < end
            lo = tl.where(searching & ~before_end, mid + 1, lo)
            hi = tl.where(searching & before_end, mid, hi)
            steps = steps // 2
        active = valid & (lo < request_count)
        batch = tl.minimum(lo, request_count - 1)
        query_offset = row - tl.load(cu_seqlens + batch, active, other=0)
    else:
        batch = row // queries
        query_offset = row % queries
    if mtp_update:
        if not packed_draft_update:
            # Fixed request slots can carry empty rows during graph replay.
            query_count = tl.load(cu_seqlens + batch + 1, valid, other=0) - tl.load(
                cu_seqlens + batch, valid, other=0
            )
            active = active & (query_offset < query_count)
        if has_valid_mask:
            active = active & tl.load(valid_token_mask + row, valid, other=False)
    table_row = batch if compact_queries else row
    copy_row = valid & (query_offset == 0) if compact_queries else valid
    load_row = active if packed_draft_update else copy_row
    column = tl.program_id(1) * table_block + tl.arange(0, table_block)
    page = tl.load(
        table + batch[:, None] * table_stride + column[None, :],
        load_row[:, None] & (column[None, :] < table_width),
        other=0,
    )
    width = tl.maximum(table_width, 1)
    tl.store(
        query_tables + table_row[:, None] * width + column[None, :],
        page,
        copy_row[:, None] & (column[None, :] < width),
    )
    # Other column tiles only copy their disjoint part of the page table.
    valid = valid & (tl.program_id(1) == 0)
    active = active & (tl.program_id(1) == 0)
    base = tl.load(sequence_base + batch, active, other=0)
    if graph_decode:
        # CudaGraphRunner's synthetic q1 capture leaves plus_1 at zero.
        # Live replay (including padded requests) instead supplies >= 1.
        capture_base = tl.load(capture_lengths + batch, valid, other=0) + 1
        base = tl.where(base == 0, capture_base, base)
    position = base + query_offset if multi_query_update else base - 1
    position = tl.where(active, position, 0)
    tl.store(positions + row, position, valid)

    # Count keys <= this query in the rank's physical-page stripes. Each query
    # needs its own visible length, even when packed into a shared KV scan.
    end = tl.maximum(position + 1, 0)
    interval = page_size * cp_size
    length = end // interval * page_size + tl.minimum(
        tl.maximum(end % interval - cp_rank * page_size, 0), page_size
    )
    tl.device_assert(
        (~active) | (length <= table_width * kernel_page_size),
        "Page-RR Decode page table is too narrow for the local history",
    )
    tl.store(local_lengths + row, tl.where(active, length, 0), valid)
    if compact_queries:
        tl.store(
            kv_lengths + batch,
            tl.where(active, length, 0),
            valid & (query_offset == queries - 1),
        )
        # Preserve the request's final global bound alongside per-query
        # local bounds for consumers of compact Page-RR metadata.
        tl.store(
            causal_lengths + batch,
            tl.where(active, end, 0),
            valid & (query_offset == queries - 1),
        )

    slot = _page_rr_cache_slot(
        position,
        batch,
        active,
        table,
        table_width,
        table_stride,
        page_size,
        kernel_page_size,
        cp_size,
        cp_rank,
    )
    tl.store(slots + row, slot, valid)


@triton.jit(do_not_specialize=["total_direct_tokens"])
def _scatter_fp8_indexer_kv_kernel(
    Src,
    Slots,
    Dst,
    Cache,
    Direct,
    total_direct_tokens,
    KERNEL_PAGE: tl.constexpr,
    HAS_DIRECT: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + token)
    dst = tl.load(Dst + token) if HAS_DIRECT else tl.cast(-1, tl.int64)
    if (slot >= 0) | (dst >= 0):
        cols = tl.arange(0, 32)
        src_base = token * 33
        k_vals = tl.load(Src + src_base + cols)
        s_val = tl.load(Src + src_base + 32)
        if slot >= 0:
            block_idx = slot // KERNEL_PAGE
            block_off = slot % KERNEL_PAGE
            block_base = block_idx * (KERNEL_PAGE * 33)
            tl.store(Cache + block_base + block_off * 32 + cols, k_vals)
            tl.store(Cache + block_base + KERNEL_PAGE * 32 + block_off, s_val)
        if HAS_DIRECT:
            if dst >= 0:
                tl.store(Direct + dst * 32 + cols, k_vals)
                tl.store(
                    Direct + total_direct_tokens.to(tl.int64) * 32 + dst, s_val
                )


def scatter_fp8_indexer_kv_to_cache(
    gathered_u8: torch.Tensor,
    slots: torch.Tensor,
    cache_u8: torch.Tensor,
    kernel_page_size: int,
    *,
    direct_out: torch.Tensor | None = None,
    canonical_dst: torch.Tensor | None = None,
    total_direct_tokens: int = 0,
) -> None:
    """Scatter gathered [N, 132] FP8 Indexer records to block-planar cache and optional canonical buffer."""
    if (
        gathered_u8.dtype != torch.uint8
        or gathered_u8.ndim != 2
        or gathered_u8.shape[1] != 132
        or not gathered_u8.is_contiguous()
    ):
        raise ValueError("gathered FP8 Indexer buffer must be contiguous uint8[N, 132]")
    if (
        cache_u8.dtype != torch.uint8
        or cache_u8.ndim != 3
        or cache_u8.shape[1] != kernel_page_size
        or cache_u8.shape[2] != 132
        or not cache_u8.is_contiguous()
    ):
        raise ValueError("FP8 Indexer cache must be contiguous uint8[blocks, page, 132]")
    num_tokens = gathered_u8.shape[0]
    if not gathered_u8.is_cuda or cache_u8.device != gathered_u8.device:
        raise ValueError("FP8 scatter buffers must share a CUDA device")
    if (
        slots.shape != (num_tokens,)
        or slots.dtype != torch.int64
        or not slots.is_contiguous()
        or slots.device != gathered_u8.device
    ):
        raise ValueError("slots must be contiguous CUDA int64[N]")
    has_direct = direct_out is not None
    if has_direct:
        if (
            canonical_dst is None
            or canonical_dst.shape != (num_tokens,)
            or canonical_dst.dtype != torch.int64
            or not canonical_dst.is_contiguous()
            or canonical_dst.device != gathered_u8.device
            or direct_out.dtype != torch.uint8
            or direct_out.device != gathered_u8.device
            or direct_out.ndim != 2
            or direct_out.shape != (total_direct_tokens, 132)
            or not direct_out.is_contiguous()
        ):
            raise ValueError("invalid direct FP8 Indexer destination buffer")
    if num_tokens == 0:
        return
    src_i32 = gathered_u8.view(torch.int32).reshape(-1)
    cache_i32 = cache_u8.view(torch.int32).reshape(-1)
    direct_i32 = direct_out.view(torch.int32).reshape(-1) if has_direct else src_i32
    dst_ptr = canonical_dst if has_direct else slots
    with torch.cuda.device(gathered_u8.device):
        _scatter_fp8_indexer_kv_kernel[(num_tokens,)](
            src_i32,
            slots,
            dst_ptr,
            cache_i32,
            direct_i32,
            total_direct_tokens,
            KERNEL_PAGE=kernel_page_size,
            HAS_DIRECT=has_direct,
            num_warps=1,
        )


@triton.jit
def _scatter_fp8_sfa_kv_kernel(
    Src,
    Slots,
    Dst,
    Cache,
    Direct,
    HAS_DIRECT: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + token)
    dst = tl.load(Dst + token) if HAS_DIRECT else tl.cast(-1, tl.int64)
    if (slot >= 0) | (dst >= 0):
        cols = tl.arange(0, 128)
        mask = cols < 82
        vals = tl.load(Src + token * 82 + cols, mask=mask)
        if slot >= 0:
            tl.store(Cache + slot * 82 + cols, vals, mask=mask)
        if HAS_DIRECT:
            if dst >= 0:
                tl.store(Direct + dst * 82 + cols, vals, mask=mask)


def scatter_fp8_sfa_kv_to_cache(
    gathered_u8: torch.Tensor,
    slots: torch.Tensor,
    cache_u8: torch.Tensor,
    *,
    direct_out: torch.Tensor | None = None,
    canonical_dst: torch.Tensor | None = None,
) -> None:
    """Scatter gathered [N, 656] fp8_ds_mla records to paged cache and optional canonical buffer."""
    if (
        gathered_u8.dtype != torch.uint8
        or gathered_u8.ndim != 2
        or gathered_u8.shape[1] != 656
        or not gathered_u8.is_contiguous()
    ):
        raise ValueError("gathered FP8 SFA buffer must be contiguous uint8[N, 656]")
    if (
        cache_u8.dtype != torch.uint8
        or cache_u8.ndim != 3
        or cache_u8.shape[2] != 656
        or not cache_u8.is_contiguous()
    ):
        raise ValueError("FP8 SFA cache must be contiguous uint8[blocks, page, 656]")
    num_tokens = gathered_u8.shape[0]
    if not gathered_u8.is_cuda or cache_u8.device != gathered_u8.device:
        raise ValueError("FP8 scatter buffers must share a CUDA device")
    if (
        slots.shape != (num_tokens,)
        or slots.dtype != torch.int64
        or not slots.is_contiguous()
        or slots.device != gathered_u8.device
    ):
        raise ValueError("slots must be contiguous CUDA int64[N]")
    has_direct = direct_out is not None
    if has_direct:
        if (
            canonical_dst is None
            or canonical_dst.shape != (num_tokens,)
            or canonical_dst.dtype != torch.int64
            or not canonical_dst.is_contiguous()
            or canonical_dst.device != gathered_u8.device
            or direct_out.dtype != torch.uint8
            or direct_out.device != gathered_u8.device
            or direct_out.ndim != 2
            or direct_out.shape[1] != 656
            or not direct_out.is_contiguous()
        ):
            raise ValueError("invalid direct FP8 SFA destination buffer")
    if num_tokens == 0:
        return
    src_i64 = gathered_u8.view(torch.int64).reshape(-1)
    cache_i64 = cache_u8.view(torch.int64).reshape(-1)
    direct_i64 = direct_out.view(torch.int64).reshape(-1) if has_direct else src_i64
    dst_ptr = canonical_dst if has_direct else slots
    with torch.cuda.device(gathered_u8.device):
        _scatter_fp8_sfa_kv_kernel[(num_tokens,)](
            src_i64,
            slots,
            dst_ptr,
            cache_i64,
            direct_i64,
            HAS_DIRECT=has_direct,
            num_warps=4,
        )
