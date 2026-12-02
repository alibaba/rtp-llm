"""Measure SM103 Qwen3.5/3.6 35B block-FP8 MoE through CUDA Graph replay."""

import argparse
import json
import os
from statistics import median
from unittest.mock import patch

import torch

from rtp_llm.test.batch_invariant.fp8_block_test import make_moe_case, randn


def capture(router, executor, hidden, ids, weights):
    def forward():
        payload = router.prepare(hidden, None, None, weights, ids)
        result = executor.execute(payload, "SiGLU", None, None, False, None)
        return result.fused_expert_output

    with patch.dict(os.environ, {"RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD": "1"}):
        for _ in range(2):
            forward()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = forward()
    return graph, output


def time_graph(graph, trials, replays):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(trials):
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        end.synchronize()
        times.append(1000 * start.elapsed_time(end) / replays)
    return times


def profile(graph):
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profiler:
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
    return {
        event.key: round(event.self_device_time_total / 3, 2)
        for event in profiler.key_averages()
        if event.self_device_time_total
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument("--replays", type=int, default=12)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if min(args.trials, args.replays) < 1:
        parser.error("--trials and --replays must be positive")

    torch.manual_seed(1234)
    config, _, router, executor = make_moe_case()
    if not executor._masked_bi_decode:
        raise RuntimeError("This benchmark requires SM103 and DeepGEMM UE8M0 support")
    executor.enable_cuda_graph = True
    target = randn((1, config.hidden_size))
    target_ids = torch.randperm(config.expert_num, device="cuda")[: config.moe_k].int()
    target_weights = torch.randn(config.moe_k, device="cuda").softmax(0)
    solo = None
    for rows, skewed in ((1, False), (8, False), (16, False), (32, False), (32, True)):
        hidden = randn((rows, config.hidden_size))
        scores = torch.rand(rows, config.expert_num, device="cuda")
        ids = scores.topk(config.moe_k)[1].int()
        if skewed:
            ids[:] = target_ids
        weights = torch.randn(rows, config.moe_k, device="cuda").softmax(-1)
        hidden[-1], ids[-1], weights[-1] = target[0], target_ids, target_weights
        record = {"rows": rows, "skewed": skewed}
        baseline = None
        for version, enabled in (("before", False), ("after", True)):
            # Compare the previous contiguous dispatch and size-based quantizer
            # with the current router and executor using identical weights.
            executor._masked_bi_decode = enabled
            router._use_v2_quant = enabled
            graph, result = capture(router, executor, hidden, ids, weights)
            for _ in range(3):
                graph.replay()
            values = result.view(torch.int16)
            if baseline is None:
                baseline = values.clone()
            if solo is None:
                solo = values[-1].clone()
            assert torch.equal(values, baseline) and torch.equal(values[-1], solo)
            times = time_graph(graph, args.trials, args.replays)
            record[version] = {"us": times, "median_us": median(times)}
            if args.profile and rows == 32 and not skewed:
                record[version]["kernels_us"] = profile(graph)
            del graph, result
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
