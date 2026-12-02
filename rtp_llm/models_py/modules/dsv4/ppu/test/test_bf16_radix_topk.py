import unittest
import torch
from rtp_llm.models_py.kernels.ppu.attention.ppu_bf16_radix_topk import bf16_radix_topk


@unittest.skipUnless(torch.cuda.is_available(), 'requires PPU/CUDA')
class RadixTopKTest(unittest.TestCase):
    def test_invariant_prefill_compact_selection(self):
        from rtp_llm.models_py.kernels.ppu.attention.batch_invariant_topk import (
            bounded_indices, compact_topk,
        )

        k = 512
        for width in (0, 511, 512, 513, 1024, 1025, 2048):
            starts = torch.tensor([0, 3, 11, 1], device="cuda", dtype=torch.int32)
            ends = torch.tensor([width, min(17, width), 0, width], device="cuda", dtype=torch.int32)
            scores = torch.arange(4 * (width + 1), device="cuda").reshape(4, -1)[:, :width]
            scores = (scores % 23 - 11).to(torch.bfloat16)
            backing = torch.full((4, k + 1), -99, device="cuda", dtype=torch.int32)
            out = backing[:, :k]
            if width <= k:
                bounded_indices[(4,)](starts, ends, out, out.stride(0), width, k)
            else:
                compact_topk[(4,)](scores, starts, ends, out, scores.stride(0),
                                   out.stride(0), width, k, 1 << (width - 1).bit_length())
            expected = torch.full((4, k), -1, dtype=torch.int32)
            for row, (lo, hi) in enumerate(zip(starts.tolist(), ends.tolist())):
                selected = scores[row, lo:hi].cpu().argsort(descending=True, stable=True)[:k]
                expected[row, :selected.numel()] = selected.sort().values + lo
            self.assertTrue(torch.equal(out.cpu(), expected), width)
            self.assertTrue(torch.all(backing[:, -1] == -99).item())

    def test_invariant_decode_prefers_lowest_index_at_wide_cutoff(self):
        from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import topk_decode

        width, k = 65537, 512
        scores = torch.full((4, width + 7), -1.0, device='cuda')[:, :width]
        scores[1, 97::257] = 1.0
        scores[1, 32768:32768 + k - 1] = 2.0
        scores[3] = scores[1]
        lengths = torch.tensor([0, width, 127, width], dtype=torch.int32, device='cuda')
        expected = torch.cat((
            torch.tensor([97], dtype=torch.int32),
            torch.arange(32768, 32768 + k - 1, dtype=torch.int32),
        )).cuda()
        solo = torch.empty((1, k), dtype=torch.int32, device='cuda')
        mixed = torch.empty((4, k), dtype=torch.int32, device='cuda')
        topk_decode(scores[1:2], lengths[1:2], solo, exact_ties=True)
        self.assertTrue(torch.equal(solo[0], expected))
        topk_decode(scores, lengths, mixed, exact_ties=True)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            topk_decode(scores, lengths, mixed, exact_ties=True)
        for _ in range(3):
            mixed.fill_(-99)
            graph.replay()
            self.assertTrue(torch.equal(mixed[1], expected))
            self.assertTrue(torch.equal(mixed[3], expected))
            self.assertTrue(torch.all(mixed[0] == -1).item())
            self.assertTrue(torch.all(mixed[2, 127:] == -1).item())

    def test_native_decode_order_is_repeatable_and_graph_safe(self):
        from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import topk_decode

        torch.manual_seed(709)
        for k in (512, 1024):
            for width in (1024, 4120, 16384, 32768):
                x = torch.randn(4, width, device='cuda', dtype=torch.float32)
                lengths = torch.tensor([width, width - 1, 17, 0], device='cuda', dtype=torch.int32)
                out = torch.empty(4, k, device='cuda', dtype=torch.int32)
                expected = torch.full_like(out, -1)
                for row, end in enumerate(lengths.tolist()):
                    count = min(k, end)
                    expected[row, :count] = torch.argsort(
                        x[row, :end], descending=True, stable=True
                    )[:count].sort().values.int()
                for _ in range(12):
                    topk_decode(x, lengths, out)
                    self.assertTrue(torch.equal(out, expected), (k, width))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    topk_decode(x, lengths, out)
                for _ in range(3):
                    out.fill_(-99)
                    graph.replay()
                    self.assertTrue(torch.equal(out, expected), (k, width))

    def test_canonical_indices_preserve_padding_stride_and_graph(self):
        from rtp_llm.models_py.kernels.ppu.attention.ppu_bf16_radix_topk import canonicalize_topk_indices

        for k in (512, 1024):
            storage = torch.full((4, k + 11), -77, device='cuda', dtype=torch.int32)
            out = storage[:, :k]
            original = torch.full_like(out, -1)
            original[0] = torch.randperm(k, device='cuda', dtype=torch.int32)
            original[1, :17] = torch.arange(16, -1, -1, device='cuda', dtype=torch.int32)
            original[3] = 2 * torch.randperm(k, device='cuda', dtype=torch.int32)
            expected = original.masked_fill(original < 0, 2147483647).sort(dim=-1).values
            expected.masked_fill_(expected == 2147483647, -1)
            out.copy_(original)
            canonicalize_topk_indices(out)
            self.assertTrue(torch.equal(out, expected))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                canonicalize_topk_indices(out)
            for _ in range(3):
                out.copy_(original)
                graph.replay()
                self.assertTrue(torch.equal(out, expected))
                self.assertTrue(torch.all(storage[:, k:] == -77).item())

    def test_native_prefill_order_is_repeatable(self):
        from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import topk_bf16

        torch.manual_seed(708)
        for width in (1024, 4120, 16384, 32768):
            x = torch.randn(4, width, device='cuda', dtype=torch.bfloat16)
            starts = torch.zeros(4, device='cuda', dtype=torch.int32)
            ends = torch.tensor([width, width - 1, 17, 0], device='cuda', dtype=torch.int32)
            out = torch.empty(4, 512, device='cuda', dtype=torch.int32)
            expected = torch.full_like(out, -1)
            for row, end in enumerate(ends.tolist()):
                count = min(512, end)
                expected[row, :count] = torch.argsort(
                    x[row, :end], descending=True, stable=True
                )[:count].sort().values.int()
            for _ in range(12):
                topk_bf16(x, starts, ends, out)
                self.assertTrue(torch.equal(out, expected), width)

    def test_native_candidate_overflow_and_graph_replay(self):
        from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import topk_bf16, topk_decode

        for dtype, widths in ((torch.bfloat16, (2048, 16384)),
                              (torch.float32, (2048, 16384, 32768, 65537))):
            for width in widths:
                for k in (512, 1024):
                    with self.subTest(dtype=dtype, width=width, k=k):
                        x = torch.ones(4, width + 128, device='cuda', dtype=dtype)[:, :width]
                        x[:, width // 2:] = 1.0078125
                        x[1].fill_(100000)
                        x[1, width // 2:] = 200000
                        x[2].fill_(0)
                        x[2, ::2] = -0.0
                        lengths = torch.tensor([width, width, width, 17], device='cuda', dtype=torch.int32)
                        starts = torch.zeros_like(lengths)
                        out = torch.empty(4, k, device='cuda', dtype=torch.int32)

                        def run():
                            if dtype == torch.bfloat16:
                                topk_bf16(x, starts, lengths, out)
                            else:
                                topk_decode(x, lengths, out)

                        run()  # Compile and initialize before capture.
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            run()
                        for replay in range(3):
                            if replay == 1:
                                x[0].fill_(1)
                                x[0, :width // 2] = 1.0078125
                            graph.replay()
                            for row, length in enumerate(lengths.tolist()):
                                expected = torch.full((k,), -1, device='cuda', dtype=torch.int32)
                                count = min(k, length)
                                expected[:count] = torch.argsort(
                                    x[row, :length], descending=True, stable=True
                                )[:count].int()
                                self.assertTrue(torch.equal(out[row].sort().values, expected.sort().values),
                                                (row, replay, out[row, :8].tolist(), expected[:8].tolist()))

    def test_native_wide_selection_and_exact_retries(self):
        from rtp_llm.models_py.kernels.ppu.jit.ppu_fp4_indexer import topk_bf16

        torch.manual_seed(890618)
        for width in (8192, 32768, 65537, 262144):
            for k in (512, 1024):
                with self.subTest(width=width, k=k):
                    x = torch.randn(8, max(65536, ((width + 127) // 128) * 128),
                                    device='cuda', dtype=torch.bfloat16)[:, :width]
                    x[1].fill_(0)
                    x[2].fill_(100000)  # Values sharing the FP16 overflow bin.
                    x[2, ::2] = 200000
                    x[3].fill_(1)
                    x[3, ::2] = 1.0078125
                    x[4].fill_(-10)
                    x[4, 0] = float('inf')
                    x[5].fill_(0)
                    x[5, ::2] = -0.0
                    x[6, ::2] = float('-inf')
                    starts = torch.zeros(8, device='cuda', dtype=torch.int32)
                    ends = torch.full_like(starts, width)
                    ends[7] = 17
                    out = torch.empty(8, k, device='cuda', dtype=torch.int32)
                    expected = torch.full_like(out, -1)
                    for row, end in enumerate(ends.tolist()):
                        count = min(k, end)
                        expected[row, :count] = torch.argsort(
                            x[row, :end], descending=True, stable=True
                        )[:count].int()
                    expected = expected.sort().values
                    for _ in range(3):
                        topk_bf16(x, starts, ends, out)
                        self.assertTrue(torch.equal(out.sort().values, expected))

    def test_wide_scores_bounds_ties_and_stride(self):
        torch.manual_seed(890617)
        for width in (16385, 32768, 65537, 131072, 250000, 262144):
            for k in (512, 1024):
                with self.subTest(width=width, k=k):
                    x = torch.randn(8, width + 7, device='cuda').bfloat16()[:, :width]
                    x[1].fill_(0)
                    x[1, ::2] = -0.0
                    x[2].fill_(-2)
                    x[2, ::2] = 3
                    x[3, :2048] = float('inf')
                    x[3, 2048:4096] = float('-inf')
                    x[7].fill_(-10)
                    x[7, 0] = float('inf')  # K requires values beyond the maximum-key window.
                    starts = torch.tensor([0, 37, 8111, 0, width-17, 53, width, 0], device='cuda', dtype=torch.int32)
                    ends = torch.tensor([width, width-3, width, width, width, 53, width, width], device='cuda', dtype=torch.int32)
                    result = torch.empty(8, k, dtype=torch.int32, device='cuda')
                    bf16_radix_topk(x, starts, ends, result)
                    for row, (start, end) in enumerate(zip(starts.tolist(), ends.tolist())):
                        expected = torch.full((k,), -1, dtype=torch.int32, device='cuda')
                        count = min(k, end-start)
                        expected[:count] = torch.argsort(x[row, start:end], descending=True, stable=True)[:count].int() + start
                        self.assertTrue(torch.equal(result[row].sort().values, expected.sort().values), (width,k,row))
                    again = torch.empty_like(result)
                    bf16_radix_topk(x, starts, ends, again)
                    self.assertTrue(torch.equal(result, again))


if __name__ == '__main__':
    unittest.main()
