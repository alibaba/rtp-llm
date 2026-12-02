"""Compare the eager and fused batch-invariant MoE router on the same CUDA inputs."""

import json
import statistics
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.gate import (
    _select_routes_with_nonfinite_fallback,
)


def capture(original, ranking, topk, fused):
    with patch.dict("os.environ", MOE_GATE_FUSED=str(int(fused))):
        args = (original, ranking, topk, 2.5, True)
        _select_routes_with_nonfinite_fallback(*args, batch_invariant=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = _select_routes_with_nonfinite_fallback(
                *args, batch_invariant=True
            )
    return graph, outputs


def elapsed_us(graph, replays):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / replays


def measure(experts, topk, rows):
    original = torch.rand((rows, experts), device="cuda")
    ranking = torch.randn_like(original)
    graphs, outputs = zip(
        *(capture(original, ranking, topk, fused) for fused in (False, True))
    )
    for graph in graphs:
        for _ in range(10):
            graph.replay()
    (w0, ids0), (w1, ids1) = outputs
    assert torch.equal(w0.view(torch.int32), w1.view(torch.int32))
    assert torch.equal(ids0, ids1)
    samples = [[], []]
    for trial in range(9):
        for i in (trial % 2, 1 - trial % 2):
            samples[i].append(elapsed_us(graphs[i], 20))
    return dict(
        experts=experts,
        k=topk,
        rows=rows,
        before_us=statistics.median(samples[0]),
        after_us=statistics.median(samples[1]),
        before=samples[0],
        after=samples[1],
    )


if __name__ == "__main__":
    torch.manual_seed(41)
    for experts, topk in ((256, 6), (384, 6), (256, 8)):
        for rows in (1, 16, 128, 2048, 8192):
            print(json.dumps(measure(experts, topk, rows)), flush=True)
