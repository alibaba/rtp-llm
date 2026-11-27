"""Four same-request queries per FP16 block-score tile, with unchanged Q4/K4 storage."""

import triton
import triton.language as tl

from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import _e2m1_to_float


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
    query_group: tl.constexpr,
    lanes_per_group: tl.constexpr,
):
    # Group five live verify rows before padding the MMA tile to eight rows.
    first_query = tl.program_id(0).to(tl.int64) * query_group
    first_block = tl.program_id(1) * blocks_per_program
    lanes = tl.arange(0, lanes_per_group)
    columns = tl.arange(0, lanes_per_group * 4)
    channels = tl.arange(0, 128)
    queries = first_query + columns // 4
    centroids = columns % 4
    column_valid = (columns // 4 < query_group) & (queries < num_queries)
    lane_valid = (lanes < query_group) & (first_query + lanes < num_queries)
    column_batches = tl.load(query_batch_ids + queries, mask=column_valid, other=-1)
    lane_batches = tl.load(query_batch_ids + first_query + lanes, mask=lane_valid, other=-1)
    positions = tl.load(query_positions + queries, mask=column_valid, other=-1).to(tl.int64)

    owner_limit = query_group
    if query_group == 5:
        first_owner = tl.load(query_batch_ids + first_query, mask=first_query < num_queries, other=-1)
        mismatched = tl.sum((lane_valid & (lane_batches != first_owner)).to(tl.int32), axis=0)
        owner_limit = tl.where(mismatched == 0, 1, query_group)
    for owner_lane in range(owner_limit):
        batch = tl.load(
            query_batch_ids + first_query + owner_lane,
            mask=first_query + owner_lane < num_queries,
            other=-1,
        ).to(tl.int64)
        earlier_owner = tl.sum(((lanes < owner_lane) & (lane_batches == batch)).to(tl.int32), 0)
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
                    token_scores = tl.dot(k, q, out_dtype=tl.float32) * qk_scale
                    valid_pair = load_token[:, None] & (logical_tokens[:, None] < visible[None, :])
                    token_scores = tl.where(valid_pair, token_scores, -float("inf"))
                    scores = tl.max(tl.reshape(token_scores, (blocks_per_program, 16, lanes_per_group * 4)), axis=1)
                    visible_page = page_valid[:, None] & (blocks[:, None] < visible_blocks[None, :])
                    scores = tl.where(
                        visible_page & (blocks[:, None] < init_blocks),
                        1.0e30,
                        tl.where(visible_page & (blocks[:, None] >= local_start[None, :]), 1.0e29, scores),
                    )
                    tl.store(
                        out + queries[None, :] * out_stride_m
                        + centroids[None, :] * out_stride_h + blocks[:, None],
                        scores,
                        mask=active[None, :] & (blocks[:, None] < num_blocks),
                    )
                    block_start += program_stride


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
    query_group=4,
):
    """Benchmark entry for the validated baseline's packed tensors with four centroids."""
    queries, centroids, _ = q_payload.shape
    if query_group not in (4, 5):
        raise ValueError("the tile supports four or five live queries")
    if centroids != 4:
        raise ValueError("quad-query tiling requires four centroid heads")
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
        out.stride(1),
        queries,
        index_cache.shape[0],
        block_table.shape[0],
        block_table.shape[1],
        qk_scale=float(qk_scale),
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        blocks_per_program=blocks_per_program,
        program_stride=blocks_per_program * block_programs,
        query_group=query_group,
        lanes_per_group=triton.next_power_of_2(query_group),
        num_warps=num_warps,
        num_stages=1,
    )
    return out
