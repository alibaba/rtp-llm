"""Compare two BI paged attention implementations on the same SM103 GPU."""

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path

import torch


def load_attention(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.tiled_paged_attention


def capture(fn, inputs, decode):
    fn(*inputs, decode=decode)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn(*inputs, decode=decode)
    graph.replay()
    return graph, output


def elapsed_ms(graph, replays):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / replays


def compare(functions, geometry, length, rows, batch, rounds, replays):
    heads, kv_heads, dim = geometry
    pages = (length + 63) // 64
    device = "cuda"
    cache = torch.randn(
        batch * pages, 2, kv_heads, 64, dim, device=device, dtype=torch.bfloat16
    )
    q = torch.randn(batch * rows, heads, dim, device=device, dtype=cache.dtype)
    table = torch.randperm(batch * pages, device=device, dtype=torch.int32).reshape(
        batch, pages
    )
    cu = torch.arange(batch + 1, device=device, dtype=torch.int32) * rows
    lengths = torch.full((batch,), length, device=device, dtype=torch.int32)
    inputs = (q, cache, table, cu, lengths, rows)
    runs = [capture(fn, inputs, rows == 1) for fn in functions]

    # Replace the captured pages and lengths, including an unaligned prefix.
    for delta in (11, 0):
        lengths.fill_(length - delta)
        table.copy_(table.flip((1,)))
        for graph, _ in runs:
            graph.replay()
        if not torch.equal(runs[0][1].view(torch.int16), runs[1][1].view(torch.int16)):
            raise AssertionError((geometry, length, batch, rows, delta))
    samples = [[], []]
    for i in range(rounds):
        for j in (i % 2, 1 - i % 2):
            samples[j].append(elapsed_ms(runs[j][0], replays))
    print(
        json.dumps(
            dict(
                q_heads=heads,
                kv_heads=kv_heads,
                dim=dim,
                kv_length=length,
                batch=batch,
                query_rows=rows,
                bitwise_equal=True,
                median_ms=list(map(statistics.median, samples)),
                samples_ms=samples,
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--replays", type=int, default=4)
    args = parser.parse_args()
    torch.manual_seed(831)
    functions = [
        load_attention(args.baseline, "qwen_attention_before"),
        load_attention(args.candidate, "qwen_attention_after"),
    ]
    for geometry in ((32, 8, 128), (32, 4, 128), (16, 2, 256), (8, 1, 256)):
        for length in (65536, 131072):
            compare(functions, geometry, length, 2048, 1, args.rounds, args.replays)
            if geometry[2] == 256:
                compare(functions, geometry, length, 1, 16, args.rounds, args.replays)


if __name__ == "__main__":
    main()
