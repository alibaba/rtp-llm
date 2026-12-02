"""Compare Qwen BI projections with a saved batch_invariant.py on an SM103 GPU.

Pass the original module path with --baseline. Optionally use --candidate to
test a source checkout against the same installed runtime and GPU.
"""

import argparse
import importlib.util
import json
import sys
from functools import partial
from pathlib import Path
from statistics import median

import torch

from rtp_llm.models_py.determinism import batch_invariant

# Per-rank matrices [N, K] as consumed by the LM head and full-attention layers.
# Qwen3.6 and Qwen3-30B have the same QKV and output sizes at TP1.
SHAPES = {
    "Qwen3-8B/TP1": ((151936, 4096), (6144, 4096), (4096, 4096)),
    "Qwen3-30B-A3B/TP1": ((151936, 2048), (5120, 2048), (2048, 4096)),
    "Qwen3.6-35B-A3B/TP1": ((248320, 2048), (5120, 2048), (2048, 4096)),
    "Qwen3.5-397B-A17B/TP4": ((62080, 4096), (2560, 4096), (4096, 2048)),
}


def load_projection(path, name):
    if path is None:
        return batch_invariant.batch_invariant_linear
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Triton resolves the source of a JIT function through its defining module.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.batch_invariant_linear


def capture(fn, x, weight, fp32):
    fn(x, weight, output_fp32=fp32)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn(x, weight, output_fp32=fp32)
    return graph, output


def elapsed(graph, replays):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / replays


def check_equal(actual, expected):
    bits = torch.int32 if actual.dtype == torch.float32 else torch.int16
    if not torch.equal(actual.view(bits), expected.view(bits)):
        raise AssertionError("BI projection produced different output bits")


def benchmark(baseline, candidate, model, op, shape, batches, samples, replays):
    packed_mlp = op in ("gate_up", "down")
    n, k = shape
    fp32 = op == "lm_head"
    storage_shape = (n, k) if fp32 or packed_mlp else (k, n)
    weight = torch.randn(storage_shape, dtype=torch.bfloat16, device="cuda")
    if not fp32 and not packed_mlp:
        weight = weight.T
    # Reuse a request from a solo decode at both ends of each batch.
    token = torch.randn(1, k, dtype=weight.dtype, device=weight.device)
    solo = baseline(token, weight, output_fp32=fp32)
    for m in batches:
        x = torch.randn(m, k, dtype=weight.dtype, device=weight.device)
        pairs = [capture(fn, x, weight, fp32) for fn in (baseline, candidate)]
        x[0].copy_(token[0])
        x[-1].copy_(token[0])
        for graph, output in pairs:
            graph.replay()
            check_equal(output[:1], solo)
            check_equal(output[-1:], solo)
        check_equal(pairs[1][1], pairs[0][1])
        if packed_mlp:
            check_equal(
                candidate(x, weight, output_fp32=True),
                baseline(x, weight, output_fp32=True),
            )
        times = [[], []]
        for graph, _ in pairs:
            for _ in range(4):
                graph.replay()
        for i in range(samples):
            for idx in (i % 2, 1 - i % 2):
                times[idx].append(elapsed(pairs[idx][0], replays))
        old, new = map(median, times)
        print(
            json.dumps(
                dict(
                    model=model,
                    op=op,
                    n=n,
                    k=k,
                    rows=m,
                    baseline_ms=old,
                    candidate_ms=new,
                    speedup=old / new,
                    bitwise_equal=True,
                )
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument(
        "--mlp-only", action="store_true", help="benchmark packed Qwen3-8B MLP weights"
    )
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--replays", type=int, default=8)
    args = parser.parse_args()
    torch.manual_seed(1202)
    before = load_projection(args.baseline, "qwen_bi_linear_before")
    after = load_projection(args.candidate, "qwen_bi_linear_after")
    if args.mlp_only:
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        for op, shape in (("gate_up", (24576, 4096)), ("down", (4096, 12288))):
            benchmark(
                partial(before, mlp_num_sms=sms),
                partial(after, mlp_num_sms=sms),
                "Qwen3-8B/TP1",
                op,
                shape,
                (63, 64, 127, 128, 255, 256, 2048),
                args.samples,
                args.replays,
            )
        return
    for model, shapes in SHAPES.items():
        for op, shape in zip(("lm_head", "qkv", "output"), shapes):
            batches = (
                (31, 32, 63, 64, 127, 128, 256) if op == "lm_head" else (511, 512, 2048)
            )
            benchmark(
                before, after, model, op, shape, batches, args.samples, args.replays
            )


if __name__ == "__main__":
    main()
