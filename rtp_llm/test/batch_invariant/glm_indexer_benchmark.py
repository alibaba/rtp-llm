"""Measure packed GLM/DeepSeek indexer selection with identical CUDA graph inputs."""

import argparse
import json
import statistics

import torch

from rtp_llm.models_py.triton_kernels.legacy_fp8_indexer_score import (
    _packed_fp8_paged_mqa_logits,
    packed_fp8_paged_mqa_topk,
)


def stable_sort_reference(q, cache, weights, requests, lengths, pages, topk):
    capacity = pages.size(1) * cache.size(1)
    count = min(topk, capacity)
    out = torch.empty((len(q), count), device=q.device, dtype=torch.int32)
    for begin in range(0, len(q), 32):
        rows = slice(begin, begin + 32)
        scores = _packed_fp8_paged_mqa_logits(
            q[rows], cache, weights[rows], requests[rows], lengths[rows], pages
        )
        indices = scores.argsort(descending=True, stable=True)[:, :count]
        unavailable = ~torch.isfinite(scores.gather(1, indices))
        selected = indices.masked_fill(unavailable, capacity).sort(dim=-1).values
        out[rows] = selected.masked_fill(selected == capacity, -1)
    return out


def make_inputs(rows, width, phase, topk):
    page_size = 64
    pages_per_request = width // page_size
    batch = rows if phase == "decode" else 1
    q = torch.randn(rows, 32, 128, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn(rows, 32, device="cuda")
    row = torch.arange(rows, dtype=torch.int32, device="cuda")
    requests = row % batch
    lengths = row % 8 + width - 7 if phase == "decode" else row + width - rows + 1
    num_pages = 1 + batch * pages_per_request
    pages = torch.arange(1, num_pages, dtype=torch.int32, device="cuda").view(batch, -1)
    packed = torch.empty((num_pages, page_size * 132), dtype=torch.uint8, device="cuda")
    for begin in range(0, len(packed), 256):
        group = packed[begin : begin + 256]
        k = torch.randn(len(group), page_size * 128, device="cuda")
        group[:, : page_size * 128] = k.to(torch.float8_e4m3fn).view(torch.uint8)
        group[:, page_size * 128 :] = torch.rand(
            len(group), page_size, device="cuda"
        ).view(torch.uint8)
    return q, packed.view(-1, page_size, 132), weights, requests, lengths, pages, topk


def measure(inputs, repeats, replays):
    graphs = []
    values = []
    for func in (stable_sort_reference, packed_fp8_paged_mqa_topk):
        func(*inputs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            values.append(func(*inputs))
        for _ in range(5):
            graph.replay()
        graphs.append(graph)
    torch.testing.assert_close(values[0], values[1], rtol=0, atol=0)
    times = [[], []]
    for i in range(repeats):
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(replays):
                graphs[j].replay()
            end.record()
            end.synchronize()
            times[j].append(start.elapsed_time(end) * 1000 / replays)
    return [round(statistics.median(samples), 3) for samples in times]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topk", type=int, nargs="+", default=[2048])
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--replays", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}))
    for k in args.topk:
        for rows, width, phase in (
            (128, k, "decode"),
            (256, k, "prefill"),
            (128, 16384, "decode"),
            (128, 32768, "decode"),
            (128, 65536, "decode"),
            (128, 131072, "decode"),
            (256, 65536, "prefill"),
            (256, 131072, "prefill"),
        ):
            torch.manual_seed(1281)
            inputs = make_inputs(rows, width, phase, k)
            old, new = measure(inputs, args.repeats, args.replays)
            print(
                json.dumps(
                    dict(
                        rows=rows,
                        width=width,
                        phase=phase,
                        k=k,
                        baseline_us=old,
                        optimized_us=new,
                        mismatches=0,
                    )
                ),
                flush=True,
            )
            del inputs


if __name__ == "__main__":
    main()
