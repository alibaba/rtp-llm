"""Compare the original and native MXFP4 expert paths on a single SM10x GPU."""

import argparse
import json
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
    ExpertForwardPayload,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.triton_fused_executor import (
    BatchInvariantMXFP4Executor,
)
from rtp_llm.utils.model_weight import W


# (hidden size, intermediate size, number of local experts, EP size).
GEOMETRY = {"deepseek_v41": (5120, 2304, 96, 4), "deepseek_v4": (4096, 2048, 128, 2)}


def make_executor(model):
    hidden, intermediate, experts, ep = GEOMETRY[model]
    config = SimpleNamespace(
        ep_size=ep,
        ep_rank=0,
        tp_size=ep,
        tp_rank=0,
        dp_size=1,
        dp_rank=0,
        expert_num=experts * ep,
        moe_k=6,
        batch_invariant=True,
        moe_inter_dim=intermediate,
        hidden_size=hidden,
        swiglu_limit=6.0,
        moe_w1_layout="gate_up",
        model_config=SimpleNamespace(model_type=model),
    )

    def packed(shape):
        return torch.randint(-128, 128, shape, device="cuda", dtype=torch.int8)

    def scales(shape):
        return torch.randint(119, 127, shape, device="cuda", dtype=torch.uint8)

    weights = {
        W.moe_w1: packed((experts, 2 * intermediate, hidden // 2)),
        W.moe_w2: packed((experts, hidden, intermediate // 2)),
        W.moe_s1: scales((experts, 2 * intermediate, hidden // 32)),
        W.moe_s2: scales((experts, hidden, intermediate // 32)),
    }
    return BatchInvariantMXFP4Executor(config, None, weights)


def execute(executor, x, ids, weights):
    payload = ExpertForwardPayload(
        expert_x=x, expert_topk_ids=ids, expert_topk_weights=weights
    )
    return executor.execute(payload, "silu", None, None, False, None).fused_expert_output


def capture(executor, x, ids, weights):
    execute(executor, x, ids, weights)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = execute(executor, x, ids, weights)
    graph.replay()
    return graph, output


def time_graph(graph, replays):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / replays


def measure(executor, model, rows, rounds, replays):
    hidden, _, experts, ep = GEOMETRY[model]
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) * 0.2
    ids = (
        torch.rand(rows, experts * ep, device="cuda").argsort()[:, :6].int().contiguous()
    )
    weights = torch.rand(rows, 6, device="cuda") * 0.3

    # Original expert implementation on the same weights, routing tensors and stream.
    with patch.dict(
        executor.tile, native_mxfp4_unpack=False, num_warps=4, BLOCK_SIZE_N=64
    ):
        original = capture(executor, x, ids, weights)
    assert executor.tile["native_mxfp4_unpack"]
    optimized = capture(executor, x, ids, weights)
    graphs = (original[0], optimized[0])
    samples = [[], []]
    for trial in range(rounds):
        for version in (trial % 2, 1 - trial % 2):
            samples[version].append(time_graph(graphs[version], replays))

    for active_experts in (experts * ep, experts, 1):
        ids.copy_(
            torch.randint(active_experts, ids.shape, dtype=ids.dtype, device=ids.device)
        )
        if rows > 1:
            for tensor in (x, ids, weights):
                tensor[-1].copy_(tensor[0].clone())
        for graph in graphs:
            graph.replay()
        assert torch.equal(original[1].view(torch.int16), optimized[1].view(torch.int16))
        solo = execute(executor, x[-1:], ids[-1:], weights[-1:])
        assert torch.equal(optimized[1][-1:].view(torch.int16), solo.view(torch.int16))
    print(
        json.dumps(
            dict(
                model=model,
                rows=rows,
                median_us=[median(values) for values in samples],
                samples_us=samples,
                bitwise=True,
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=GEOMETRY, default=list(GEOMETRY))
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 4, 13, 16, 64, 512, 2048])
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--replays", type=int, default=8)
    args = parser.parse_args()
    if min(args.rounds, args.replays, *args.rows) < 1:
        parser.error("rounds, replays and row counts must be positive")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        parser.error("this benchmark requires an SM10x CUDA device")
    torch.manual_seed(10703)
    for model in args.models:
        executor = make_executor(model)
        for rows in args.rows:
            measure(executor, model, rows, args.rounds, args.replays)
        del executor


if __name__ == "__main__":
    main()
