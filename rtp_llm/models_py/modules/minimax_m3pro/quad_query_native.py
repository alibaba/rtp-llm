"""Four or eight queries per FP16 block-score tile, with unchanged Q4/K4 storage."""

import triton
import triton.language as tl

from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import _e2m1_to_float


@triton.jit
def _max_with_nan(left, right):
    return tl.maximum(left, right, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _quad_query_block_scores(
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
    program_stride: tl.constexpr,
    query_tile: tl.constexpr,
    query_group: tl.constexpr,
    shared_scores: tl.constexpr,
    complete_shared_store: tl.constexpr,
    single_owner_fast_path: tl.constexpr,
    native_nvfp4: tl.constexpr,
):
    # A dot tile holds four centroid columns per query.
    # A tile crossing a request boundary processes each distinct request once.
    first_query = tl.program_id(0).to(tl.int64) * query_group
    first_block = tl.program_id(1) * blocks_per_program
    lanes = tl.arange(0, query_tile)
    width: tl.constexpr = 4 * query_tile
    columns = tl.arange(0, width)
    channels = tl.arange(0, 128)
    queries = first_query + columns // 4
    centroids = columns % 4
    lane_valid = (lanes < query_group) & (first_query + lanes < num_queries)
    column_valid = (columns // 4 < query_group) & (queries < num_queries)
    column_batches = tl.load(query_batch_ids + queries, mask=column_valid, other=-1)
    lane_batches = tl.load(
        query_batch_ids + first_query + lanes,
        mask=lane_valid,
        other=-1,
    )
    positions = tl.load(query_positions + queries, mask=column_valid, other=-1).to(tl.int64)

    owner_limit = query_group
    if single_owner_fast_path:
        first_owner = tl.load(query_batch_ids + first_query, mask=first_query < num_queries, other=-1)
        # Every lane participates, including masked lanes. Mixed owners and
        # the final partial tile keep the original owner loop.
        mismatches = tl.sum((lane_valid & (lane_batches != first_owner)).to(tl.int32), axis=0)
        owner_limit = tl.where(mismatches == 0, 1, query_group)
    for owner_lane in range(owner_limit):
        batch = tl.load(
            query_batch_ids + first_query + owner_lane,
            mask=first_query + owner_lane < num_queries,
            other=-1,
        ).to(tl.int64)
        earlier_owner = tl.sum(((lanes < owner_lane) & (lane_batches == batch)).to(tl.int32), 0)
        max_blocks = tl.full((), 0, tl.int64)
        if (batch >= 0) & (batch < num_requests) & (earlier_owner == 0):
            active = column_batches == batch
            length = tl.load(sequence_lengths + batch).to(tl.int64)
            visible = tl.where(active, tl.maximum(tl.minimum(positions + 1, length), 0), 0)
            visible_blocks = (visible + 15) // 16
            max_visible = tl.max(visible, axis=0)
            max_blocks = (max_visible + 15) // 16
            if (first_block < max_blocks) & (first_block < num_blocks):
                local_start = tl.maximum(visible_blocks - local_blocks, 0)
                q_row = queries * 4 + centroids
                if native_nvfp4:
                    packed_channels = tl.arange(0, 64)
                    scale_groups = tl.arange(0, 8)
                    packed_q = tl.load(
                        q_payload + q_row[None, :] * 64 + packed_channels[:, None],
                        mask=active[None, :],
                        other=0,
                    )
                    q_scale = tl.load(
                        q_scales + q_row[:, None] * 8 + scale_groups[None, :],
                        mask=active[:, None],
                        other=0,
                    ).to(tl.float8e4nv, bitcast=True)
                else:
                    packed_q = tl.load(
                        q_payload + q_row[None, :] * 64 + channels[:, None] // 2,
                        mask=active[None, :],
                        other=0,
                    )
                    q_codes = (packed_q.to(tl.int32) >> ((channels[:, None] % 2) * 4)) & 15
                    q_scale_raw = tl.load(
                        q_scales + q_row[None, :] * 8 + channels[:, None] // 16,
                        mask=active[None, :],
                        other=0,
                    )
                    q = (
                        _e2m1_to_float(q_codes)
                        * q_scale_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                    ).to(tl.float16)

                block_start = first_block
                while (block_start < num_blocks) & (block_start < max_blocks):
                    blocks = block_start + tl.arange(0, blocks_per_program)
                    page_ids = tl.load(
                        block_table + batch * table_stride + blocks,
                        mask=(blocks < num_blocks) & (blocks < max_blocks),
                        other=-1,
                    ).to(tl.int64)
                    page_valid = (page_ids >= 0) & (page_ids < num_pages)
                    token_lanes = tl.arange(0, 16)
                    flat_size: tl.constexpr = blocks_per_program * 16
                    logical_tokens = tl.reshape(blocks[:, None] * 16 + token_lanes[None, :], (flat_size,))
                    load_token = tl.reshape(
                        page_valid[:, None] & (blocks[:, None] * 16 + token_lanes[None, :] < max_visible),
                        (flat_size,),
                    )
                    pages = tl.reshape(
                        page_ids[:, None] + tl.zeros((blocks_per_program, 16), tl.int64),
                        (flat_size,),
                    )
                    tokens_in_page = tl.arange(0, flat_size) % 16
                    page_base = index_cache + tl.where(load_token, pages, 0)[:, None] * (16 * 72)
                    if native_nvfp4:
                        packed_k = tl.load(
                            page_base + tokens_in_page[:, None] * 64 + packed_channels[None, :],
                            mask=load_token[:, None],
                            other=0,
                        )
                        k_scale = tl.load(
                            page_base + 16 * 64 + tokens_in_page[:, None] * 8 + scale_groups[None, :],
                            mask=load_token[:, None],
                            other=0,
                        ).to(tl.float8e4nv, bitcast=True)
                        token_scores = tl.dot_scaled(
                            packed_k, k_scale, "e2m1", packed_q, q_scale, "e2m1",
                            out_dtype=tl.float32,
                        )
                    else:
                        packed_k = tl.load(
                            page_base + tokens_in_page[:, None] * 64 + channels[None, :] // 2,
                            mask=load_token[:, None],
                            other=0,
                        )
                        k_codes = (packed_k.to(tl.int32) >> ((channels[None, :] % 2) * 4)) & 15
                        k_scale_raw = tl.load(
                            page_base + 16 * 64 + tokens_in_page[:, None] * 8 + channels[None, :] // 16,
                            mask=load_token[:, None],
                            other=0,
                        )
                        k = (
                            _e2m1_to_float(k_codes)
                            * k_scale_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                        ).to(tl.float16)
                        token_scores = tl.dot(k, q, out_dtype=tl.float32)
                    token_scores = token_scores * qk_scale
                    valid_pair = load_token[:, None] & (logical_tokens[:, None] < visible[None, :])
                    token_scores = tl.where(valid_pair, token_scores, -float("inf"))
                    scores = tl.max(tl.reshape(token_scores, (blocks_per_program, 16, width)), axis=1)
                    visible_page = page_valid[:, None] & (blocks[:, None] < visible_blocks[None, :])
                    scores = tl.where(
                        visible_page & (blocks[:, None] < init_blocks),
                        1.0e30,
                        tl.where(visible_page & (blocks[:, None] >= local_start[None, :]), 1.0e29, scores),
                    )
                    if shared_scores:
                        reduced = tl.reduce(
                            tl.reshape(scores, (blocks_per_program, query_tile, 4)),
                            2,
                            _max_with_nan,
                        )
                        tl.store(
                            out + (first_query + lanes[None, :]) * out_stride_m
                            + blocks[:, None],
                            reduced,
                            mask=(lane_batches[None, :] == batch)
                            & (blocks[:, None] < num_blocks),
                        )
                    else:
                        tl.store(
                            out + queries[None, :] * out_stride_m
                            + centroids[None, :] * out_stride_h + blocks[:, None],
                            scores,
                            mask=active[None, :] & (blocks[:, None] < num_blocks),
                        )
                    block_start += program_stride
        if complete_shared_store:
            if earlier_owner == 0:
                # Each CTA fills only its strided tiles skipped by the dot loop.
                tail_start = first_block + tl.cdiv(tl.maximum(max_blocks - first_block, 0), program_stride) * program_stride
                owner_lanes = lane_valid & (lane_batches == batch)
                for tile_start in range(tail_start, num_blocks, program_stride):
                    blocks = tile_start + tl.arange(0, blocks_per_program)
                    tl.store(
                        out + (first_query + lanes[None, :]) * out_stride_m + blocks[:, None],
                        -float("inf"),
                        mask=owner_lanes[None, :] & (blocks[:, None] < num_blocks),
                    )


def quad_query_scores_out(
    q_payload,
    q_scales,
    index_cache,
    block_table,
    query_batch_ids,
    query_positions,
    sequence_lengths,
    out,
    *,
    qk_scale=128**-0.5,
    init_blocks=1,
    local_blocks=9,
    blocks_per_program=16,
    num_warps=8,
    query_tile=8,
    query_group=5,
    single_owner_fast_path=False,
    native_nvfp4=False,
    complete_shared_store=False,
):
    """Write per-centroid or shared scores for four packed index centroids."""
    queries, centroids, _ = q_payload.shape
    if centroids != 4:
        raise ValueError("quad-query tiling requires four centroid heads")
    if query_tile not in (4, 8, 16, 32):
        raise ValueError("query tile must contain 4, 8, 16, or 32 queries")
    if native_nvfp4 and (query_tile < 8 or blocks_per_program < 8):
        raise ValueError("native NVFP4 requires at least 8 queries and 8 blocks per program")
    if not 1 <= query_group <= query_tile:
        raise ValueError("live tile rows must fit the padded tile")
    if complete_shared_store:
        if not (
            native_nvfp4
            and query_group in (5, 8)
            and single_owner_fast_path
            and out.shape == (queries, block_table.shape[1])
            and out.is_contiguous()
        ):
            raise ValueError("full score store requires contiguous native shared output")
    else:
        out.fill_(-float("inf"))
    if not queries or not block_table.shape[1]:
        return out
    block_programs = min(triton.cdiv(block_table.shape[1], blocks_per_program), 128)
    _quad_query_block_scores[(triton.cdiv(queries, query_group), block_programs)](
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
        out.stride(1) if out.ndim == 3 else 0,
        queries,
        index_cache.shape[0],
        block_table.shape[0],
        block_table.shape[1],
        qk_scale=float(qk_scale),
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        blocks_per_program=blocks_per_program,
        program_stride=blocks_per_program * block_programs,
        query_tile=query_tile,
        query_group=query_group,
        shared_scores=out.ndim == 2,
        complete_shared_store=complete_shared_store,
        single_owner_fast_path=single_owner_fast_path,
        native_nvfp4=native_nvfp4,
        num_warps=num_warps,
        num_stages=1,
    )
    return out
