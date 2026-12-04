"""Compare both legacy cache layouts against FP32 scores on GB200."""

import unittest

import torch

from rtp_llm.models_py.triton_kernels.legacy_fp8_indexer_score import (
    _score,
    legacy_fp8_mqa_logits,
    legacy_fp8_paged_mqa_logits,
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

    def _cache_size(self):
        dev = torch.cuda.current_device()
        if hasattr(_score, "device_caches") and dev in _score.device_caches:
            return len(_score.device_caches[dev][0])
        if hasattr(_score, "cache") and dev in _score.cache:
            return len(_score.cache[dev])
        return 0

    def test_no_recompile_across_dynamic_lengths(self):
        heads = 64
        # Ragged path: vary N across ==1, %16==0, and arbitrary lengths.
        ragged_lengths = [1, 16, 67, 131, 517, 533, 549]
        cache_after_first = None
        for keys in ragged_lengths:
            queries = 5
            q = torch.randn(queries, heads, 128, device="cuda").to(torch.float8_e4m3fn)
            k = torch.randn(keys, 128, device="cuda").to(torch.float8_e4m3fn)
            scales = torch.rand(keys, device="cuda") * 0.01371 + 0.000123
            weights = torch.randn(queries, heads, device="cuda")
            starts = torch.zeros(queries, device="cuda", dtype=torch.int32)
            ends = torch.full((queries,), keys, device="cuda", dtype=torch.int32)
            actual = legacy_fp8_mqa_logits(q, (k, scales), weights, starts, ends)
            expected = self.reference(q, k, scales, weights)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
            if cache_after_first is None:
                cache_after_first = self._cache_size()
                self.assertGreater(cache_after_first, 0)
            else:
                self.assertEqual(
                    self._cache_size(),
                    cache_after_first,
                    f"_score recompiled for ragged N={keys}",
                )

        # Paged path: vary max_context_len, table width, n_pages, and next_n.
        page = 16
        paged_cases = [
            (2, 1, 4, 1, 16),
            (2, 2, 8, 3, 37),
            (3, 1, 12, 4, 64),
            (2, 3, 16, 6, 96),
        ]
        paged_cache_after_first = None
        for batch, next_n, pages, table_w, max_ctx in paged_cases:
            with self.subTest(
                batch=batch, next_n=next_n, pages=pages, table_w=table_w, max_ctx=max_ctx
            ):
                q = torch.randn(batch, next_n, heads, 128, device="cuda").to(
                    torch.float8_e4m3fn
                )
                keys = torch.randn(pages, page, 128, device="cuda").to(
                    torch.float8_e4m3fn
                )
                scales = torch.rand(pages, page, device="cuda") * 0.00457 + 0.000019
                packed = torch.empty(
                    pages, page * 132, dtype=torch.uint8, device="cuda"
                )
                packed[:, : page * 128] = keys.view(torch.uint8).reshape(
                    pages, page * 128
                )
                packed[:, page * 128 :] = scales.view(torch.uint8).reshape(
                    pages, page * 4
                )
                packed = packed.view(pages, page, 1, 132)
                table = (
                    torch.randperm(batch * table_w, device="cuda").to(torch.int32)
                    % pages
                ).reshape(batch, table_w)
                lens = torch.randint(
                    0, max_ctx + 1, (batch, next_n), device="cuda", dtype=torch.int32
                )
                weights = torch.randn(batch * next_n, heads, device="cuda")
                actual = legacy_fp8_paged_mqa_logits(
                    q, packed, weights, lens, table, max_ctx
                )
                self.assertEqual(actual.shape, (batch * next_n, max_ctx))
                cols = torch.arange(max_ctx, device="cuda")
                for b in range(batch):
                    physical = table[b].long()
                    k = keys[physical].reshape(-1, 128)[:max_ctx]
                    scale = scales[physical].reshape(-1)[:max_ctx]
                    expected = self.reference(
                        q[b], k, scale, weights[b * next_n : (b + 1) * next_n]
                    )
                    expected.masked_fill_(cols >= lens[b, :, None], 0.0)
                    torch.testing.assert_close(
                        actual[b * next_n : (b + 1) * next_n],
                        expected,
                        rtol=2e-5,
                        atol=2e-5,
                    )
                if paged_cache_after_first is None:
                    paged_cache_after_first = self._cache_size()
                    self.assertGreater(paged_cache_after_first, 0)
                else:
                    self.assertEqual(
                        self._cache_size(),
                        paged_cache_after_first,
                        f"_score recompiled for paged case={(batch, next_n, pages, table_w, max_ctx)}",
                    )


if __name__ == "__main__":
    unittest.main()
