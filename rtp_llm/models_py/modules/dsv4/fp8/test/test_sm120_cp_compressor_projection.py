"""SM120 CP request batching must preserve standalone compressed-K numerics."""

import unittest
from types import SimpleNamespace

import torch

from rtp_llm.models_py.modules.dsv4.fp8.compressor import CompressorFP8
from rtp_llm.models_py.utils.arch import is_sm120


class SM120CPCompressorProjectionTest(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or not is_sm120(torch.device("cuda")):
            self.skipTest("SM120 required")
        torch.manual_seed(20260930)

    def test_batch_matches_standalone_requests(self):
        for output_dim in (512, 1024, 2048):
            weight = torch.randn(output_dim, 4096, device="cuda", dtype=torch.bfloat16)
            for lengths in ((10, 10), (2, 10, 18, 34), (10,) * 8, (10, 258), (0, 10)):
                with self.subTest(output_dim=output_dim, lengths=lengths):
                    inputs = [
                        torch.randn(n, 4096, device="cuda", dtype=torch.bfloat16)
                        for n in lengths
                    ]
                    compressor = SimpleNamespace(
                        _cp_ctx=SimpleNamespace(chunk_lengths_per_req=lengths),
                        _wkv_wgate_fused=weight,
                    )
                    expected = torch.cat(
                        [
                            CompressorFP8._project_prefill(
                                SimpleNamespace(_cp_ctx=None, _wkv_wgate_fused=weight),
                                x,
                            )
                            for x in inputs
                        ]
                    )
                    actual = CompressorFP8._project_prefill(
                        compressor, torch.cat(inputs)
                    )
                    self.assertEqual(actual.dtype, torch.float32)
                    self.assertTrue(torch.equal(actual, expected))

    def test_cached_suffix_matches_full_prefill(self):
        x = torch.randn(129, 4096, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(2048, 4096, device="cuda", dtype=torch.bfloat16)
        compressor = SimpleNamespace(_cp_ctx=None, _wkv_wgate_fused=weight)
        expected = CompressorFP8._project_prefill(compressor, x)
        for rows in (1, 4, 17, 63, 64, 65):
            for cp_ctx in (None, SimpleNamespace(chunk_lengths_per_req=(rows,))):
                compressor._cp_ctx = cp_ctx
                self.assertTrue(
                    torch.equal(
                        CompressorFP8._project_prefill(compressor, x[-rows:]),
                        expected[-rows:],
                    )
                )

    def test_rejects_inconsistent_request_chunks(self):
        x = torch.zeros(10, 16, device="cuda", dtype=torch.bfloat16)
        for lengths in ((2, 4), (-2, 12)):
            compressor = SimpleNamespace(
                _cp_ctx=SimpleNamespace(chunk_lengths_per_req=lengths),
                _wkv_wgate_fused=torch.zeros(
                    8, 16, device="cuda", dtype=torch.bfloat16
                ),
            )
            with self.assertRaisesRegex(ValueError, "CP request chunks"):
                CompressorFP8._project_prefill(compressor, x)

    def test_compressor_to_fp8_kv_bytes_invariant_across_tile_boundaries(self):
        from rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton import (
            quantize_and_insert_k_cache,
        )

        x = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(1024, 4096, device="cuda", dtype=torch.bfloat16)
        compressor = SimpleNamespace(_cp_ctx=None, _wkv_wgate_fused=weight)

        def run_to_kv_bytes(
            rows: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            proj = CompressorFP8._project_prefill(compressor, x[:rows])
            k_bf16 = proj[:, :512].to(torch.bfloat16).contiguous()
            kv_cache = torch.zeros((1, 64, 584), dtype=torch.uint8, device="cuda")
            slots = torch.arange(rows, dtype=torch.int64, device="cuda")
            quantize_and_insert_k_cache(k_bf16, kv_cache, slots)
            flat = kv_cache[0].reshape(-1)
            return (
                proj,
                flat[: rows * 576].clone(),
                flat[64 * 576 : 64 * 576 + rows * 8].clone(),
            )

        ref_proj, ref_data, ref_scales = run_to_kv_bytes(64)
        for rows in (1, 8, 9, 63, 64):
            with self.subTest(rows=rows):
                proj, data, scales = run_to_kv_bytes(rows)
                self.assertTrue(torch.equal(proj, ref_proj[:rows]))
                self.assertTrue(torch.equal(data, ref_data[: rows * 576]))
                self.assertTrue(torch.equal(scales, ref_scales[: rows * 8]))

    def test_indexer_weights_to_topk_invariant_across_tile_boundaries(self):
        from rtp_llm.models_py.modules.dsv4.fp8._indexer_q_quant_triton import (
            indexer_q_rope_fp8_quant_fold,
        )
        from rtp_llm.models_py.modules.dsv4.fp8._indexer_score import (
            fp8_mqa_indexer_score,
        )
        from rtp_llm.models_py.modules.dsv4.fp8.indexer import _project_weights

        heads, kv_len = 16, 256
        x = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(heads, 4096, device="cuda", dtype=torch.bfloat16)
        q = torch.randn(1, 64, heads, 128, device="cuda", dtype=torch.bfloat16)
        freqs = torch.complex(
            torch.cos(torch.arange(64 * 32, device="cuda").reshape(64, 32).float()),
            torch.sin(torch.arange(64 * 32, device="cuda").reshape(64, 32).float()),
        )
        k_quant = (
            torch.randn(kv_len, 128, device="cuda", dtype=torch.bfloat16)
            .clamp(-4, 4)
            .to(torch.float8_e4m3fn)
        )
        k_scale = torch.ones(kv_len, device="cuda", dtype=torch.float32)

        def run_to_topk(rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            w = _project_weights(x[:rows], weight)
            q_fp8, w_fold = indexer_q_rope_fp8_quant_fold(
                q[:, :rows].contiguous(), w.unsqueeze(0), freqs[:rows].contiguous(), 64
            )
            ks = torch.zeros(rows, dtype=torch.int32, device="cuda")
            ke = torch.full((rows,), kv_len, dtype=torch.int32, device="cuda")
            logits = fp8_mqa_indexer_score(
                q_fp8.squeeze(0),
                w_fold.squeeze(0),
                k_quant,
                k_scale,
                ks,
                ke,
                clean_logits=True,
            )
            topk_ids = torch.topk(logits, k=32, dim=-1).indices
            return w, logits, topk_ids

        ref_w, ref_logits, ref_topk = run_to_topk(64)
        for rows in (1, 8, 9, 63, 64):
            with self.subTest(rows=rows):
                w, logits, topk_ids = run_to_topk(rows)
                self.assertTrue(torch.equal(w, ref_w[:rows]))
                self.assertTrue(torch.equal(logits, ref_logits[:rows]))
                self.assertTrue(torch.equal(topk_ids, ref_topk[:rows]))


if __name__ == "__main__":
    unittest.main()
