"""Compare BF16 Qwen expert route alignment or prefill tiling under CUDA Graph."""

import argparse
import json
from statistics import median
from types import SimpleNamespace

import torch

from rtp_llm.models_py.determinism.batch_invariant import (
    _MOE_GEMM_CONFIG,
    batch_invariant_experts,
    batch_invariant_moe_plan,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.triton_fused_executor import (
    TritonFusedMoeExecutor,
)
from rtp_llm.utils.model_weight import W


def bf16_randn(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.07


def elapsed_ms(graph):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(8):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 8


def measure(model_type, local_experts, intermediate, hidden, topk, ep, prefill):
    up = bf16_randn(local_experts, 2 * intermediate, hidden)
    down = bf16_randn(local_experts, hidden, intermediate)
    config = SimpleNamespace(
        ep_size=ep,
        ep_rank=0,
        expert_num=local_experts * ep,
        moe_k=topk,
        batch_invariant=True,
        model_config=SimpleNamespace(model_type=model_type),
    )
    executor = TritonFusedMoeExecutor(config, None, {W.moe_w1: up, W.moe_w2: down})
    assert executor._decode_alignment

    def baseline_plan(x, ids, weights):
        _, chunk_size = batch_invariant_moe_plan(x, up, down, ids, weights, ep_size=ep)
        return _MOE_GEMM_CONFIG, chunk_size

    def project(x, ids, weights, baseline_tile=False):
        return batch_invariant_experts(
            x,
            up,
            down,
            ids,
            weights,
            executor._project_experts,
            ep_size=ep,
            projection_plan=baseline_plan if baseline_tile else None,
        )

    threshold = (32 * local_experts + topk - 1) // topk
    sizes = (threshold - 1, threshold, 2048) if prefill else (1, 8, 31, 32, 33, 257)
    for rows in sorted(set(sizes)):
        x = bf16_randn(rows, hidden)
        ids = (
            torch.rand(rows, local_experts, device="cuda")
            .argsort()[:, :topk]
            .contiguous()
            .int()
        )
        weights = torch.rand(rows, topk, device="cuda")
        graphs = []
        outputs = []
        for candidate in (False, True):
            executor._decode_alignment = prefill or candidate
            baseline_tile = prefill and not candidate
            project(x, ids, weights, baseline_tile)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs.append(project(x, ids, weights, baseline_tile))
            graphs.append(graph)

        # Keep the same request at both ends as the expert histogram changes on replay.
        for active_experts in (1, 3, local_experts):
            ids.copy_(
                torch.randint(
                    active_experts, ids.shape, device="cuda", dtype=torch.int32
                )
            )
            for tensor in (ids, weights, x):
                tensor[-1].copy_(tensor[0].clone())
            for graph in graphs:
                graph.replay()
            assert torch.equal(
                outputs[0].view(torch.int16), outputs[1].view(torch.int16)
            )
            executor._decode_alignment = prefill
            solo = project(x[:1], ids[:1], weights[:1], baseline_tile=prefill)
            assert torch.equal(
                solo.view(torch.int16), outputs[1][-1:].view(torch.int16)
            )

        samples = [[], []]
        for trial in range(9):
            for version in (trial % 2, 1 - trial % 2):
                samples[version].append(elapsed_ms(graphs[version]))
        old, new = map(median, samples)
        print(
            json.dumps(
                dict(
                    model=model_type,
                    local_experts=local_experts,
                    ep=ep,
                    mode="prefill_tile" if prefill else "decode_alignment",
                    rows=rows,
                    before_ms=old,
                    after_ms=new,
                    speedup=old / new,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prefill", action="store_true", help="compare large expert tiles"
    )
    args = parser.parse_args()
    torch.manual_seed(1203)
    # Model type, local expert count, intermediate width, hidden width, top-k, EP.
    for shape in (
        ("qwen_3_moe", 128, 768, 2048, 8, 1),
        ("qwen35_moe", 256, 512, 2048, 8, 1),
        ("qwen35_moe", 512, 256, 4096, 10, 1),
        ("qwen35_moe", 128, 1024, 4096, 10, 4),
    ):
        measure(*shape, prefill=args.prefill)
    if args.prefill:
        measure("qwen35_moe", 64, 512, 2048, 8, 4, prefill=True)
