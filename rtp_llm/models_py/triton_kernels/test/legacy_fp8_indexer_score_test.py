"""Compare both legacy cache layouts against FP32 scores on GB200."""

import unittest

import torch

from rtp_llm.models_py.triton_kernels.legacy_fp8_indexer_score import (
    legacy_fp8_mqa_logits,
    legacy_fp8_paged_mqa_logits,
)


class CompactLegacyFP8IndexerScoreTest(unittest.TestCase):
    def test_compact_scores_use_each_rows_key_start(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            with self.subTest(device=device):
                keys, width = 295, 131
                starts = torch.tensor(
                    [3, 151, 220, 287], dtype=torch.int32, device=device
                )
                ends = torch.tensor(
                    [134, 153, 220, 295], dtype=torch.int32, device=device
                )
                row_values = torch.arange(1, 5, device=device)
                key_values = torch.arange(keys, device=device) % 5 + 1
                q = (
                    row_values[:, None, None]
                    .expand(-1, 1, 256)
                    .to(torch.float8_e4m3fn)[..., ::2]
                )
                k = key_values[:, None].expand(-1, 256).to(torch.float8_e4m3fn)[:, ::2]
                scales = torch.arange(1, keys + 1, dtype=torch.float32, device=device)
                weights = torch.ones((4, 1), device=device)
                actual = legacy_fp8_mqa_logits(
                    q, (k, scales), weights, starts, ends, max_seqlen_k=width
                )
                cols = starts[:, None] + torch.arange(width, device=device)
                expected = (
                    row_values[:, None] * (cols % 5 + 1) * (cols + 1) * 128
                ).float()
                expected.masked_fill_(cols >= ends[:, None], 0.0)
                torch.testing.assert_close(actual, expected)

    def test_compact_empty_inputs_and_clean_logits(self):
        k = torch.empty(0, 128)
        scales = torch.empty(0)
        for rows in (0, 2):
            q = torch.empty(rows, 1, 128)
            weights = torch.empty(rows, 1)
            lengths = torch.zeros(rows, dtype=torch.int32)
            args = (q, (k, scales), weights, lengths, lengths)
            with self.subTest(rows=rows):
                actual = legacy_fp8_mqa_logits(*args, max_seqlen_k=3)
                torch.testing.assert_close(actual, torch.zeros(rows, 3))
                with self.assertRaisesRegex(ValueError, "clean_logits"):
                    legacy_fp8_mqa_logits(*args, max_seqlen_k=3, clean_logits=True)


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

    def test_varlen_block_diagonal_multi_request_and_clean_logits(self):
        # Exercises the multi-request concatenated K axis (B=4, disjoint [start, end))
        # and chunk-level early-exit for both clean_logits=False and clean_logits=True.
        # The concatenated axis crosses the 4096-key chunk boundary, and
        # request starts are deliberately unaligned with the 128-key tiles.
        batch, m_per_req, k_per_req, heads = 4, 32, 1153, 64
        m_total, k_total = batch * m_per_req, batch * k_per_req
        q = torch.randn(m_total, heads, 128, device="cuda").to(torch.float8_e4m3fn)
        k = torch.randn(k_total, 128, device="cuda").to(torch.float8_e4m3fn)
        scales = torch.rand(k_total, device="cuda") * 0.01 + 0.001
        weights = torch.randn(m_total, heads, device="cuda")
        req_ids = torch.arange(
            batch, device="cuda", dtype=torch.int32
        ).repeat_interleave(m_per_req)
        starts = req_ids * k_per_req
        ends = (
            starts
            + k_per_req
            - (torch.arange(m_total, device="cuda", dtype=torch.int32) % 37)
        )
        expected = self.reference(q, k, scales, weights)
        columns = torch.arange(k_total, device="cuda")
        oob = (columns < starts[:, None]) | (columns >= ends[:, None])
        for clean_logits, pad_val in [(False, 0.0), (True, float("-inf"))]:
            with self.subTest(clean_logits=clean_logits):
                actual = legacy_fp8_mqa_logits(
                    q, (k, scales), weights, starts, ends, clean_logits=clean_logits
                )
                ref = expected.masked_fill(oob, pad_val)
                torch.testing.assert_close(actual, ref, rtol=2e-5, atol=2e-5)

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


if __name__ == "__main__":
    unittest.main()
