"""Compare the complete GLM-5.3 paged MLA forward against a prior source file."""

import argparse
import importlib.util
import json
import statistics
from types import SimpleNamespace

import torch

from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import (
    batch_invariant_sparse_mla as current,
)


def load_module(path):
    name = "prior_glm_batch_invariant_sparse_mla"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_inputs(rows, heads, context, topk, packed, phase, mixed):
    page = 64
    batch = rows if phase == "decode" else 1
    pages = (context + page - 1) // page
    block_table = (
        torch.randperm(batch * pages, device="cuda", dtype=torch.int32) + 1
    ).view(batch, -1)
    requests = torch.arange(rows, device="cuda", dtype=torch.int32) % batch
    lengths = [
        context if phase == "decode" else context - rows + i + 1 for i in range(rows)
    ]
    if mixed:
        lengths = [
            [0, 1, 17, 31, 32, 33, 129, 257, topk - 1, topk, context][i % 11]
            for i in range(rows)
        ]
    indices = torch.full((rows, topk), -1, device="cuda", dtype=torch.int32)
    for i, length in enumerate(lengths):
        if length:
            sample = (
                torch.randperm(length, device="cuda", dtype=torch.int32)[:topk]
                .sort()
                .values
            )
            indices[i, : len(sample)] = sample
    if mixed:
        indices[:, 5::13] = -1
        block_table[:, 7::23] = 0
    lengths = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    cache = torch.empty(
        (batch * pages + 1, page, 656 if packed else 1152),
        device="cuda",
        dtype=torch.uint8,
    )
    for group in cache.split(128):
        values = torch.randn(len(group), page, 576, device="cuda", dtype=torch.bfloat16)
        if packed:
            group[:, :, :512] = (
                values[:, :, :512].to(torch.float8_e4m3fn).view(torch.uint8)
            )
            group[:, :, 512:528] = torch.rand(len(group), page, 4, device="cuda").view(
                torch.uint8
            )
            group[:, :, 528:] = values[:, :, 512:].contiguous().view(torch.uint8)
        else:
            group.copy_(values.view(torch.uint8))
    query = torch.randn(rows, heads, 576, device="cuda", dtype=torch.bfloat16)
    return (
        query,
        cache,
        indices,
        SimpleNamespace(batch_indice_d=requests, expanded_seq_lens=lengths),
        block_table,
    )


def capture(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    graph.replay()
    return graph, out


def replay_ms(graph, iters):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    begin.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / iters


def run_case(modules, case, repeats=7, iters=8):
    rows, heads, context, topk, packed, phase, mixed = case
    torch.manual_seed(21379)
    q, cache, indices, params, table = make_inputs(*case)
    pairs = []
    for module in modules:
        op = module._PagedSparseMlaOp(heads, 512, 64, 192, 64, 1.0, topk)
        op.plan(params, table)
        pairs.append(capture(lambda: op.forward(q, cache, indices)))
    torch.testing.assert_close(
        pairs[0][1].view(torch.int16), pairs[1][1].view(torch.int16), rtol=0, atol=0
    )
    expected = pairs[0][1].clone().roll(1, dims=0)
    for tensor in (q, indices, params.batch_indice_d, params.expanded_seq_lens):
        tensor.copy_(tensor.roll(1, dims=0))
    for graph, result in pairs:
        graph.replay()
        torch.testing.assert_close(
            result.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
        )
        for _ in range(3):
            graph.replay()
    times = [[], []]
    for i in range(repeats):
        for k in (0, 1) if i % 2 == 0 else (1, 0):
            times[k].append(replay_ms(pairs[k][0], iters) * 1000)
    before, after = [round(statistics.median(x), 3) for x in times]
    print(
        json.dumps(
            dict(
                rows=rows,
                heads=heads,
                context=context,
                topk=topk,
                packed=packed,
                phase=phase,
                mixed=mixed,
                before_us=before,
                after_us=after,
                mismatches=0,
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--mixed-only", action="store_true")
    options = parser.parse_args()
    modules = [load_module(options.baseline), current]
    if not options.mixed_only:
        for rows in (1, 4, 8, 16, 32, 64, 128):
            for context in (65536, 131072):
                run_case(modules, (rows, 16, context, 2048, True, "decode", False))
        for rows in (32, 128, 256, 1024):
            run_case(modules, (rows, 16, 65536, 2048, True, "prefill", False))
    for packed in (True, False):
        for rows, heads, k in (
            (17, 16, 2048),
            (65, 16, 2048),
            (5, 64, 2048),
            (12, 64, 2048),
            (17, 32, 2048),
            (11, 8, 512),
            (1, 16, 64),
            (2, 20, 512),
            (11, 20, 640),
        ):
            run_case(modules, (rows, heads, 4096, k, packed, "decode", True))


if __name__ == "__main__":
    main()
