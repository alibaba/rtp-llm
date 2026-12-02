"""Compare baseline and candidate DeepSeek attention modules using CUDA Graph replay.

RTP-LLM, PyTorch and Triton must be available on the Python path. Example::

    python deepseek_attention_benchmark.py --baseline /tmp/before.py --candidate /tmp/after.py
"""

import argparse
import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path

import torch

from rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton import (
    quantize_and_insert_k_cache,
)
from rtp_llm.models_py.modules.dsv41.fp8._v41_fp4_triton import (
    quantize_and_insert_k_cache_fp4,
)
from rtp_llm.models_py.modules.dsv41.fp8._v41_swa_triton import (
    quantize_and_insert_swa_k_cache,
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def make_pool(entries, width, page_size, write):
    pool = torch.empty(
        (entries // page_size, page_size, width), device="cuda", dtype=torch.uint8
    )
    for begin in range(0, entries, 65536):
        count = min(entries - begin, 65536)
        values = torch.randn(count, 512, device="cuda", dtype=torch.bfloat16) * 0.25
        slots = torch.arange(begin, begin + count, device="cuda")
        write(values, pool, slots)
    return pool


def sample_indices(rows, capacity):
    return torch.stack(
        [
            torch.randperm(capacity, dtype=torch.int32, device="cuda")[:512]
            .sort()
            .values
            for _ in range(rows)
        ]
    )


def capture_graph(module, inputs, options):
    module.indexed_attention(*inputs, **options)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = module.indexed_attention(*inputs, **options)
    graph.replay()
    return graph, out


def time_graph(graph, iters):
    for _ in range(3):
        graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iters


def compare(modules, label, inputs, options, rounds, iters):
    captured = [capture_graph(module, inputs, options) for module in modules]
    before, after = [out.view(torch.uint8) for _, out in captured]
    identical = torch.equal(before, after)
    samples = [[], []]
    for group in range(rounds):
        for index in (0, 1) if group % 2 == 0 else (1, 0):
            samples[index].append(time_graph(captured[index][0], iters))
    print(
        json.dumps(
            dict(
                case=label,
                shape=list(inputs[0].shape),
                identical=identical,
                median_us=[statistics.median(x) for x in samples],
                samples_us=samples,
            )
        ),
        flush=True,
    )
    if not identical:
        raise AssertionError(f"Before and after disagree for {label}")


def run_case(modules, model, context, rounds, iters):
    name, heads, ratio, width, extra_width, writer, extra_writer = model
    capacity = context // ratio
    rows = 64
    integer = dict(device="cuda", dtype=torch.int32)
    sink = torch.randn(heads, device="cuda")
    q = torch.randn((rows, 1, heads, 512), device="cuda", dtype=torch.bfloat16)
    swa = make_pool(rows * 128, width, 128, writer)
    swa_ids = torch.arange(rows * 128, **integer).reshape(rows, 128)
    swa_len = torch.full((rows,), 128, **integer)
    compressed = make_pool(rows * capacity, extra_width, 64, extra_writer)
    extra_ids = (
        sample_indices(rows, capacity)
        + torch.arange(rows, **integer)[:, None] * capacity
    )
    options = dict(
        extra_kv=compressed,
        extra_indices=extra_ids,
        extra_lengths=torch.full((rows,), 512, **integer),
    )
    inputs = (q, swa, swa_ids, swa_len, sink, 512**-0.5)
    compare(
        modules,
        f"{name}-decode-{context}-swa+compressed",
        inputs,
        options,
        rounds,
        iters,
    )
    if context == 65536:
        compare(modules, f"{name}-decode-swa", inputs, {}, rounds, iters)

    rows = 512
    q = torch.randn((rows, heads, 512), device="cuda", dtype=torch.bfloat16)
    dense = (
        torch.randn(
            (capacity + rows + 128, 1, 512), device="cuda", dtype=torch.bfloat16
        )
        * 0.25
    )
    first_length = capacity - rows // ratio
    compressed_ids = torch.stack(
        [
            torch.randperm(first_length + r // ratio, **integer)[:512].sort().values
            for r in range(rows)
        ]
    )
    window = (
        capacity
        + torch.arange(rows, **integer)[:, None]
        + torch.arange(128, **integer)[None, :]
    )
    ids = torch.cat((compressed_ids, window), dim=1)
    inputs = (q, dense, ids, torch.full((rows,), 640, **integer), sink, 512**-0.5)
    compare(
        modules, f"{name}-prefill-{context}-swa+compressed", inputs, {}, rounds, iters
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--iters", type=int, default=16)
    args = parser.parse_args()
    files = (args.baseline, args.candidate)
    modules = [load_module(f"bench_flash_{i}", file) for i, file in enumerate(files)]
    torch.manual_seed(77601)
    print(
        json.dumps(
            dict(
                device=torch.cuda.get_device_name(),
                torch=torch.__version__,
                sha256=[
                    hashlib.sha256(file.read_bytes()).hexdigest() for file in files
                ],
                rounds=args.rounds,
                iterations_per_round=args.iters,
            )
        ),
        flush=True,
    )
    models = [
        (
            "V4-Flash-TP2",
            32,
            4,
            584,
            584,
            quantize_and_insert_k_cache,
            quantize_and_insert_k_cache,
        ),
        (
            "V4.1-Flash-TP4",
            16,
            2,
            528,
            288,
            quantize_and_insert_swa_k_cache,
            quantize_and_insert_k_cache_fp4,
        ),
    ]
    for context in (65536, 131072):
        for model in models:
            run_case(modules, model, context, args.rounds, args.iters)
