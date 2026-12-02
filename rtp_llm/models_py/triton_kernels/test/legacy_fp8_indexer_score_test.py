"""Compare both legacy cache layouts against FP32 scores on GB200."""

import unittest

import torch

from rtp_llm.models_py.triton_kernels.legacy_fp8_indexer_score import (
    _packed_fp8_paged_mqa_logits,
    legacy_fp8_mqa_logits,
    legacy_fp8_paged_mqa_logits,
    packed_fp8_paged_mqa_topk,
)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class LegacyFP8IndexerScoreTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4021)
        torch.backends.cuda.matmul.allow_tf32 = False

    def reference(self, q, k, scale, weight):
        return (
            torch.einsum("mhd,nd->mhn", q.float(), k.float()).relu()
            * weight.unsqueeze(-1)
        ).sum(1) * scale

    def test_ragged_fp32_weights_scales_and_mask(self):
        for heads, queries, keys in [(1, 1, 3), (7, 5, 67), (64, 17, 131)]:
            with self.subTest(heads=heads, queries=queries, keys=keys):
                q = torch.randn(queries, heads, 128, device="cuda").to(
                    torch.float8_e4m3fn
                )
                k = torch.randn(keys, 128, device="cuda").to(torch.float8_e4m3fn)
                scales = torch.rand(keys, device="cuda") * 0.01371 + 0.000123
                weights = torch.randn(queries, heads, 2, device="cuda")[..., 0]
                starts = torch.arange(queries, device="cuda", dtype=torch.int32) % keys
                ends = torch.minimum(
                    starts + keys // 2 + 1, torch.full_like(starts, keys)
                )
                actual = legacy_fp8_mqa_logits(q, (k, scales), weights, starts, ends)
                expected = self.reference(q, k, scales, weights)
                columns = torch.arange(keys, device="cuda")
                expected.masked_fill_(
                    (columns < starts[:, None]) | (columns >= ends[:, None]),
                    0.0,
                )
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

    def test_paged_next_n_permutation_and_context_lengths(self):
        batch, next_n, heads, page, pages = 3, 2, 64, 16, 12
        q = torch.randn(batch, next_n, heads, 128, device="cuda").to(
            torch.float8_e4m3fn
        )
        keys = torch.randn(pages, page, 128, device="cuda").to(torch.float8_e4m3fn)
        scales = torch.rand(pages, page, device="cuda") * 0.00457 + 0.000019
        # The fused pool is block-planar, matching the legacy DeepGEMM
        # contract the kernel preserves: each page stores page_size*128 K
        # bytes followed by page_size*4 scale bytes. The [pages, page, 1,
        # 132] shape is the nominal container DeepGEMM indexes internally.
        packed = torch.empty(pages, page * 132, dtype=torch.uint8, device="cuda")
        packed[:, : page * 128] = keys.view(torch.uint8).reshape(pages, page * 128)
        packed[:, page * 128 :] = scales.view(torch.uint8).reshape(pages, page * 4)
        packed = packed.view(pages, page, 1, 132)
        table = torch.randperm(pages, device="cuda").to(torch.int32).reshape(batch, 4)
        lens = torch.tensor(
            [[0, 3], [31, 42], [63, 64]], device="cuda", dtype=torch.int32
        )
        weights = torch.randn(batch * next_n, heads, device="cuda")
        actual = legacy_fp8_paged_mqa_logits(q, packed, weights, lens, table, 64)
        for b in range(batch):
            physical = table[b].long()
            k = keys[physical].reshape(-1, 128)
            scale = scales[physical].reshape(-1)
            expected = self.reference(
                q[b], k, scale, weights[b * next_n : (b + 1) * next_n]
            )
            expected.masked_fill_(
                torch.arange(64, device="cuda") >= lens[b, :, None], 0.0
            )
            torch.testing.assert_close(
                actual[b * next_n : (b + 1) * next_n], expected, rtol=2e-5, atol=2e-5
            )

    def test_packed_selection_matches_stable_sort_after_graph_replay(self):
        # Repeated keys put equal scores exactly at the cutoff. Scale signs
        # exercise both zero signs and both NaN signs in CUDA's stable radix sort.
        rows, heads, page = 7, 8, 64
        q = torch.ones((rows, heads, 128), device="cuda").to(torch.float8_e4m3fn)
        weights = torch.ones(rows, heads, device="cuda")
        for width, k in (
            (448, 512),
            (576, 512),
            (4096, 1024),
            (65536, 2048),
            (2368, 63),
            (3072, 2500),
        ):
            with self.subTest(width=width, k=k):
                pages = width // page
                table = torch.arange(1, pages + 1, device="cuda", dtype=torch.int32)
                table = table.unsqueeze(0).repeat(3, 1)
                table[1, ::5] = 0
                table[1, 1::5] = pages + 1
                table[2] = table[0].flip((0,))
                requests = torch.tensor(
                    [0, 0, 1, 2, -1, 3, 1], device="cuda", dtype=torch.int32
                )
                lengths = torch.tensor(
                    [width + 1, 0, width, width - 1, width, 17, 9],
                    device="cuda",
                    dtype=torch.int32,
                )
                packed = torch.empty(
                    (pages + 1, page * 132), dtype=torch.uint8, device="cuda"
                )
                packed[:, : page * 128].fill_(0x38)  # FP8 1.0
                scales = torch.zeros(pages + 1, page, device="cuda")
                scales[:, 1::2] = -0.0
                scales[:, 5::16] = -1.0
                scales[:, 7::16] = 1.0
                scales[:, 0] = float("nan")
                scales[:, 1] = -float("nan")
                scales[:, 2] = float("inf")
                scales[:, 3] = -float("inf")
                packed[:, page * 128 :] = scales.view(torch.uint8)
                cache = packed.view(-1, page, 132)
                inputs = (q, cache, weights, requests, lengths, table)
                packed_fp8_paged_mqa_topk(*inputs, k)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    actual = packed_fp8_paged_mqa_topk(*inputs, k)
                for iteration in range(2):
                    if iteration:
                        lengths.copy_(lengths.roll(1))
                        requests.copy_(requests.roll(-1))
                    graph.replay()
                    scores = _packed_fp8_paged_mqa_logits(*inputs)
                    order = scores.argsort(descending=True, stable=True)[:, :k]
                    valid = scores.gather(1, order).isfinite()
                    expected = order.masked_fill(~valid, width).sort(dim=-1).values
                    expected = expected.masked_fill(expected == width, -1).int()
                    self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
