"""Operator benchmark for the M3Pro sparse Decode pipeline."""

import argparse
import json
import os

import torch

from rtp_llm.models_py.modules.minimax_m3pro.attention import (
    m3pro_sparse_attention,
    m3pro_sparse_attention_out,
    m3pro_sparse_attention_workspace,
)
from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import (
    INDEX_ENTRY_BYTES,
    MAIN_ENTRY_BYTES,
    PAGE_SIZE,
    main_k_views,
    write_index_k,
    write_main_k,
)
from rtp_llm.models_py.modules.minimax_m3pro.indexer import (
    INDEX_HEADS,
    TOPK_BLOCKS,
    _rtp_llm_ops,
    index_block_scores_out,
    index_score_topk_out,
    native_topk128_available,
    quantize_index_q,
)


def _measure(call, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / iterations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--requests", type=int, default=None)
    parser.add_argument("--tokens", type=int, default=80_000)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(local_rank)
    if args.tokens % PAGE_SIZE:
        raise ValueError("tokens must be divisible by the 16-token page size")
    if args.tokens // PAGE_SIZE < TOPK_BLOCKS:
        raise ValueError("the benchmark requires at least 128 logical blocks")
    requests = args.requests or args.queries
    if requests <= 0 or args.queries % requests:
        raise ValueError("queries must be divisible by requests")
    queries_per_request = args.queries // requests
    if queries_per_request > args.tokens:
        raise ValueError("queries per request cannot exceed tokens")

    torch.manual_seed(47)
    device = torch.device("cuda")
    pages = args.tokens // PAGE_SIZE
    total_tokens = args.tokens * requests
    total_pages = pages * requests
    slots = torch.arange(total_tokens, dtype=torch.int64, device=device)
    main_cache = torch.empty(
        total_pages, PAGE_SIZE, MAIN_ENTRY_BYTES, dtype=torch.uint8, device=device
    )
    index_cache = torch.empty(
        total_pages, PAGE_SIZE, INDEX_ENTRY_BYTES, dtype=torch.uint8, device=device
    )
    write_main_k(
        torch.randn(total_tokens, 256, dtype=torch.bfloat16, device=device),
        slots,
        main_cache,
    )
    write_index_k(
        torch.randn(total_tokens, 128, dtype=torch.bfloat16, device=device),
        slots,
        index_cache,
    )
    main_k, main_scale = main_k_views(main_cache)

    q_values = torch.randn(args.queries, 128, 256, dtype=torch.float32, device=device)
    q_scale = (q_values.abs().amax(-1) / 448.0).clamp_min(1e-12)
    q = (q_values / q_scale.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    index_q = torch.randn(
        args.queries, INDEX_HEADS, 128, dtype=torch.bfloat16, device=device
    )
    index_q_payload = torch.empty(
        args.queries, INDEX_HEADS, 64, dtype=torch.uint8, device=device
    )
    index_q_scale = torch.empty(
        args.queries, INDEX_HEADS, 8, dtype=torch.uint8, device=device
    )
    block_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
        requests, pages
    )
    batch_ids = torch.arange(
        requests, dtype=torch.int32, device=device
    ).repeat_interleave(queries_per_request)
    positions = torch.arange(
        args.tokens - queries_per_request,
        args.tokens,
        dtype=torch.int32,
        device=device,
    ).repeat(requests)
    lengths = torch.full((requests,), args.tokens, dtype=torch.int32, device=device)
    scores = torch.empty(
        args.queries, INDEX_HEADS, pages, dtype=torch.float32, device=device
    )
    topk_values = torch.empty(
        args.queries,
        INDEX_HEADS,
        TOPK_BLOCKS,
        dtype=torch.float32,
        device=device,
    )
    topk_indices = torch.empty(
        args.queries,
        INDEX_HEADS,
        TOPK_BLOCKS,
        dtype=torch.int32 if native_topk128_available() else torch.int64,
        device=device,
    )
    output = torch.empty(args.queries, 128, 192, dtype=torch.bfloat16, device=device)
    workspace = m3pro_sparse_attention_workspace(q, topk_indices)
    attention = (
        m3pro_sparse_attention_out if workspace is not None else m3pro_sparse_attention
    )
    attention_kwargs = {} if workspace is not None else {"validate_inputs": False}

    def pipeline() -> None:
        quantize_index_q(index_q, payload_out=index_q_payload, scale_out=index_q_scale)
        index_score_topk_out(
            index_q_payload,
            index_q_scale,
            index_cache,
            block_table,
            batch_ids,
            positions,
            lengths,
            scores,
            topk_values,
            topk_indices,
        )
        attention(
            q,
            main_k,
            block_table,
            topk_indices,
            batch_ids,
            positions,
            lengths,
            page_size=PAGE_SIZE,
            query_scale=q_scale,
            key_scale_cache=main_scale,
            output=output,
            workspace=workspace,
            **attention_kwargs,
        )

    quantize_index_q(index_q, payload_out=index_q_payload, scale_out=index_q_scale)
    index_score_topk_out(
        index_q_payload,
        index_q_scale,
        index_cache,
        block_table,
        batch_ids,
        positions,
        lengths,
        scores,
        topk_values,
        topk_indices,
    )
    m3pro_sparse_attention(
        q,
        main_k,
        block_table,
        topk_indices,
        batch_ids,
        positions,
        lengths,
        page_size=PAGE_SIZE,
        query_scale=q_scale,
        key_scale_cache=main_scale,
        output=output,
        workspace=workspace,
    )
    eager_us = _measure(pipeline, args.warmup, args.iterations)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pipeline()
    graph_us = _measure(graph.replay, args.warmup, args.iterations)

    def score_only() -> None:
        index_block_scores_out(
            index_q_payload,
            index_q_scale,
            index_cache,
            block_table,
            batch_ids,
            positions,
            lengths,
            scores,
        )

    def topk_only() -> None:
        if topk_indices.dtype == torch.int32:
            _rtp_llm_ops.topk_v3_k128(
                scores.view(-1, pages),
                topk_indices.view(-1, TOPK_BLOCKS),
                topk_values.view(-1, TOPK_BLOCKS),
                pages,
            )
        else:
            torch.topk(
                scores,
                TOPK_BLOCKS,
                dim=-1,
                sorted=False,
                out=(topk_values, topk_indices),
            )

    def attention_only() -> None:
        attention(
            q,
            main_k,
            block_table,
            topk_indices,
            batch_ids,
            positions,
            lengths,
            page_size=PAGE_SIZE,
            query_scale=q_scale,
            key_scale_cache=main_scale,
            output=output,
            workspace=workspace,
            **attention_kwargs,
        )

    phase_us = {
        "index_q_quant": _measure(
            lambda: quantize_index_q(
                index_q, payload_out=index_q_payload, scale_out=index_q_scale
            ),
            args.warmup,
            args.iterations,
        ),
        "block_score": _measure(score_only, args.warmup, args.iterations),
        "top128": _measure(topk_only, args.warmup, args.iterations),
        "sparse_attention": _measure(attention_only, args.warmup, args.iterations),
    }
    print(
        json.dumps(
            {
                "boundary": "index_q_quant+block_score+top128+sparse_attention",
                "queries": args.queries,
                "requests": requests,
                "queries_per_request": queries_per_request,
                "tokens": args.tokens,
                "logical_blocks": pages,
                "index_heads": INDEX_HEADS,
                "topk_blocks_per_head": TOPK_BLOCKS,
                "local_rank": local_rank,
                "native_topk128": native_topk128_available(),
                "eager_us": eager_us,
                "cuda_graph_us": graph_us,
                "output_finite": bool(torch.isfinite(output).all()),
                "phase_us": phase_us,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
