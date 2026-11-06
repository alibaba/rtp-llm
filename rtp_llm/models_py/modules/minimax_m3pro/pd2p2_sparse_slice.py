"""Four-GPU P2+D2 smoke for M3Pro cache bytes and sparse Decode.

Launch with ``torchrun --nproc-per-node=4``. Ranks 0-1 encode and send the two
opaque cache pools; ranks 2-3 verify the bytes and replay the BS32/80K sparse
Decode operator boundary. This is a local NCCL functional slice, not an RDMA or
full-model serving benchmark.
"""

import json
import os

import torch
import torch.distributed as dist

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
    index_score_topk_out,
    native_topk128_available,
    quantize_index_q,
)

TOKENS = 80_000
QUERIES = 32
WARMUP = 20
ITERATIONS = 100


def _elapsed_us(call) -> float:
    for _ in range(WARMUP):
        call()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(ITERATIONS):
        call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / ITERATIONS


def _checksum(main_cache: torch.Tensor, index_cache: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (
            main_cache.sum(dtype=torch.int64),
            index_cache.sum(dtype=torch.int64),
        )
    )


def _decode_boundary(
    main_cache: torch.Tensor, index_cache: torch.Tensor
) -> tuple[float, bool]:
    pages = TOKENS // PAGE_SIZE
    device = main_cache.device
    main_k, main_scale = main_k_views(main_cache)
    q_values = torch.randn(QUERIES, 128, 256, dtype=torch.float32, device=device)
    q_scale = (q_values.abs().amax(-1) / 448.0).clamp_min(1e-12)
    q = (q_values / q_scale.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    index_q = torch.randn(
        QUERIES, INDEX_HEADS, 128, dtype=torch.bfloat16, device=device
    )
    index_q_payload = torch.empty(
        QUERIES, INDEX_HEADS, 64, dtype=torch.uint8, device=device
    )
    index_q_scale = torch.empty(
        QUERIES, INDEX_HEADS, 8, dtype=torch.uint8, device=device
    )
    block_table = torch.arange(pages, dtype=torch.int32, device=device).repeat(
        QUERIES, 1
    )
    batch_ids = torch.arange(QUERIES, dtype=torch.int32, device=device)
    positions = torch.full((QUERIES,), TOKENS - 1, dtype=torch.int32, device=device)
    lengths = positions + 1
    scores = torch.empty(
        QUERIES, INDEX_HEADS, pages, dtype=torch.float32, device=device
    )
    values = torch.empty(
        QUERIES, INDEX_HEADS, TOPK_BLOCKS, dtype=torch.float32, device=device
    )
    indices = torch.empty(
        QUERIES,
        INDEX_HEADS,
        TOPK_BLOCKS,
        dtype=torch.int32 if native_topk128_available() else torch.int64,
        device=device,
    )
    output = torch.empty(QUERIES, 128, 192, dtype=torch.bfloat16, device=device)
    workspace = m3pro_sparse_attention_workspace(q, indices)
    if workspace is None:
        raise RuntimeError("BS32/80K must use split sparse attention")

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
            values,
            indices,
        )
        m3pro_sparse_attention_out(
            q,
            main_k,
            block_table,
            indices,
            batch_ids,
            positions,
            lengths,
            page_size=PAGE_SIZE,
            query_scale=q_scale,
            key_scale_cache=main_scale,
            output=output,
            workspace=workspace,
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
        values,
        indices,
    )
    m3pro_sparse_attention(
        q,
        main_k,
        block_table,
        indices,
        batch_ids,
        positions,
        lengths,
        page_size=PAGE_SIZE,
        query_scale=q_scale,
        key_scale_cache=main_scale,
        output=output,
        workspace=workspace,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pipeline()
    graph_us = _elapsed_us(graph.replay)
    return graph_us, bool(torch.isfinite(output).all())


def main() -> None:
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=device)
    if dist.get_rank() != rank:
        raise RuntimeError(
            "pd2p2_sparse_slice requires local rank to equal global rank"
        )
    if dist.get_world_size() != 4:
        raise RuntimeError("pd2p2_sparse_slice requires exactly four ranks")
    torch.manual_seed(1000 + rank % 2)
    pages = TOKENS // PAGE_SIZE
    main_cache = torch.empty(
        pages, PAGE_SIZE, MAIN_ENTRY_BYTES, dtype=torch.uint8, device=device
    )
    index_cache = torch.empty(
        pages, PAGE_SIZE, INDEX_ENTRY_BYTES, dtype=torch.uint8, device=device
    )
    checksum = torch.empty(2, dtype=torch.int64, device=device)

    if rank < 2:
        slots = torch.arange(TOKENS, dtype=torch.int64, device=device)
        write_main_k(
            torch.randn(TOKENS, 256, dtype=torch.bfloat16, device=device),
            slots,
            main_cache,
        )
        write_index_k(
            torch.randn(TOKENS, 128, dtype=torch.bfloat16, device=device),
            slots,
            index_cache,
        )
        checksum.copy_(_checksum(main_cache, index_cache))

    dist.barrier()
    peer = rank + 2 if rank < 2 else rank - 2
    warmup_byte = torch.zeros(1, dtype=torch.uint8, device=device)
    warmup_op = dist.P2POp(dist.isend if rank < 2 else dist.irecv, warmup_byte, peer)
    for request in dist.batch_isend_irecv([warmup_op]):
        request.wait()
    torch.cuda.synchronize()
    dist.barrier()
    operations = (
        [
            dist.P2POp(dist.isend, main_cache, peer),
            dist.P2POp(dist.isend, index_cache, peer),
            dist.P2POp(dist.isend, checksum, peer),
        ]
        if rank < 2
        else [
            dist.P2POp(dist.irecv, main_cache, peer),
            dist.P2POp(dist.irecv, index_cache, peer),
            dist.P2POp(dist.irecv, checksum, peer),
        ]
    )
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for request in dist.batch_isend_irecv(operations):
        request.wait()
    end.record()
    end.synchronize()
    transfer_us = start.elapsed_time(end) * 1000.0

    checksum_ok = True
    graph_us = -1.0
    finite = True
    if rank >= 2:
        checksum_ok = bool(torch.equal(_checksum(main_cache, index_cache), checksum))
        graph_us, finite = _decode_boundary(main_cache, index_cache)

    metrics = torch.tensor(
        [rank, float(checksum_ok), transfer_us, graph_us, float(finite)],
        dtype=torch.float64,
        device=device,
    )
    gathered = [torch.empty_like(metrics) for _ in range(4)]
    dist.all_gather(gathered, metrics)
    if rank == 0:
        print(
            json.dumps(
                {
                    "boundary": "local_nccl_cache_bytes_then_decode_sparse_operator",
                    "roles": {"prefill": [0, 1], "decode": [2, 3]},
                    "tokens": TOKENS,
                    "queries": QUERIES,
                    "native_topk128": native_topk128_available(),
                    "ranks": [
                        {
                            "rank": int(item[0].item()),
                            "checksum_ok": bool(item[1].item()),
                            "local_transfer_us": item[2].item(),
                            "decode_graph_us": item[3].item(),
                            "output_finite": bool(item[4].item()),
                        }
                        for item in gathered
                    ],
                },
                sort_keys=True,
            )
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    if os.environ.get("LOCAL_WORLD_SIZE") != "4":
        raise RuntimeError("launch with torchrun --nproc-per-node=4")
    main()
