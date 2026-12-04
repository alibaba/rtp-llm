import unittest
from types import SimpleNamespace

import torch

from rtp_llm.models_py.modules.base.cuda import indexer_op


class IndexerPagedFallbackCudaTest(unittest.TestCase):
    def test_block64_packed_fp32_scales_and_graph_replay(self):
        """Real pinned vendor capabilities, cache bytes and Triton; no kernel mocks."""
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import (
            flashmla_sparse_impl as sparse,
        )

        self.assertTrue(torch.cuda.is_available(), "CUDA hardware is required")
        self.assertEqual(torch.cuda.get_device_capability()[0], 10, "SM10x is required")
        self.assertIsNotNone(indexer_op.deep_gemm)
        if indexer_op._has_native_fp8_paged_mqa():
            self.skipTest("Native FP8 paged MQA is available; fallback is not selected")
        self.assertTrue(hasattr(indexer_op.deep_gemm, "fp8_fp4_paged_mqa_logits"))
        torch.manual_seed(314)
        device = torch.device("cuda")
        page, width, rows, heads = 64, 128, 4, 4
        keys = torch.randint(-2, 3, (4, page, width), device=device).to(
            torch.float8_e4m3fn
        )
        scales = torch.linspace(0.37, 1.29, 4 * page, device=device).view(4, page)
        # Block-planar legacy storage: all FP8 keys, then all FP32 scales.
        pool = torch.empty((4, page * 132), dtype=torch.uint8, device=device)
        pool[:, : page * width].copy_(keys.view(torch.uint8).reshape(4, -1))
        pool[:, page * width :].copy_(scales.view(torch.uint8).reshape(4, -1))
        cache = pool.view(4, page, 1, 132)
        q = torch.randint(-2, 3, (rows, 1, heads, width), device=device).to(
            torch.float8_e4m3fn
        )
        weights = torch.linspace(0.23, 1.17, rows * heads, device=device).view(
            rows, heads
        )
        table = torch.tensor(
            [[2, 0], [1, 3], [-1, -1]], dtype=torch.int32, device=device
        )
        mapping = torch.tensor([0, 0, 1, 2], dtype=torch.int32, device=device)
        lengths = torch.tensor([65, 66, 99, 0], dtype=torch.int32, device=device)
        impl = sparse.SparseMlaImpl.__new__(sparse.SparseMlaImpl)
        impl.seq_size_per_block = page
        impl.fmha_params = SimpleNamespace(
            kvlen_d=lengths, expanded_seq_lens=lengths, schedule_metadata=None
        )
        inputs = SimpleNamespace(
            is_prefill=True, is_target_verify=True, is_draft_extend=False
        )

        def forward(forbid_realloc):
            impl._refresh_paged_mqa_schedule_metadata(inputs, forbid_realloc)
            return indexer_op._fp8_paged_mqa_logits_compat(
                q,
                cache,
                weights,
                lengths,
                table.index_select(0, mapping),
                page,
                2 * page,
                schedule_metadata=impl.fmha_params.schedule_metadata,
            )

        def reference():
            # Independent dense score equation on original FP8 values, without
            # reading/reinterpreting the fused cache or calling the fallback.
            pages = table.long()[mapping.long()]
            gathered_keys = keys.float()[pages.clamp_min(0)].reshape(
                rows, 2 * page, width
            )
            gathered_scales = scales[pages.clamp_min(0)].reshape(rows, 2 * page)
            dots = torch.einsum("bhd,bnd->bhn", q[:, 0].float(), gathered_keys)
            expected = (dots.relu() * weights[:, :, None]).sum(1) * gathered_scales
            columns = torch.arange(2 * page, device=device)
            valid = (columns[None] < lengths[:, None]) & (
                pages.repeat_interleave(page, 1) >= 0
            )
            return expected.masked_fill(~valid, 0)

        eager = forward(False)
        torch.testing.assert_close(eager, reference(), rtol=1e-5, atol=1e-5)
        self.assertIsNone(impl.fmha_params.schedule_metadata)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward(True)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = forward(True)
        pointers = (
            q.data_ptr(),
            cache.data_ptr(),
            table.data_ptr(),
            lengths.data_ptr(),
            captured.data_ptr(),
        )
        for phase in ("target_verify", "draft_extend"):
            inputs.is_target_verify = phase == "target_verify"
            inputs.is_draft_extend = phase == "draft_extend"
            lengths.copy_(
                torch.tensor([63, 64, 128, 0], dtype=torch.int32, device=device)
            )
            mapping.copy_(torch.tensor([1, 1, 0, 2], dtype=torch.int32, device=device))
            # The planner refresh runs outside replay too and must not demand a
            # captured DeepGEMM schedule for the schedule-free fallback.
            impl._refresh_paged_mqa_schedule_metadata(inputs, True)
            graph.replay()
            torch.testing.assert_close(captured, reference(), rtol=1e-5, atol=1e-5)
            self.assertEqual(
                pointers,
                (
                    q.data_ptr(),
                    cache.data_ptr(),
                    table.data_ptr(),
                    lengths.data_ptr(),
                    captured.data_ptr(),
                ),
            )
            self.assertIsNone(impl.fmha_params.schedule_metadata)


if __name__ == "__main__":
    unittest.main()
