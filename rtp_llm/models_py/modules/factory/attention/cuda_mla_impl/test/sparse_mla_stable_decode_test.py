import unittest
from types import SimpleNamespace

import torch
from flash_mla import flash_mla_with_kvcache, get_mla_metadata

from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.batch_invariant_sparse_mla import (
    _PagedSparseMlaOp,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_impl import (
    SparseMlaFp8Op,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.test.sparse_mla_decode_op_test import (
    FP8KVCacheLayout,
    quantize_k_cache,
)


class SparseMlaStableDecodeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.q = torch.randn(13, 64, 576, device="cuda", dtype=torch.bfloat16)
        keys = torch.randn(34, 64, 1, 576, device="cuda", dtype=torch.bfloat16)
        self.cache = quantize_k_cache(keys, FP8KVCacheLayout.V32_FP8Sparse)
        self.indices = (
            torch.arange(2048, device="cuda", dtype=torch.int32)
            .expand(13, -1)
            .contiguous()
        )
        self.table = torch.arange(1, 34, device="cuda", dtype=torch.int32).unsqueeze(0)
        self.params = SimpleNamespace(
            batch_indice_h=torch.zeros(13, dtype=torch.int32),
            batch_indice_d=torch.zeros(13, device="cuda", dtype=torch.int32),
        )
        self.operator = SparseMlaFp8Op(
            64,
            512,
            64,
            192,
            64,
            1.0,
            2048,
            use_cuda_graph=True,
            deterministic_decode=True,
        )
        self.operator.plan(self.params, self.table)

    def reference(self):
        return torch.cat(
            [
                flash_mla_with_kvcache(
                    q=row.unsqueeze(0).unsqueeze(0),
                    k_cache=self.cache.view(torch.uint8),
                    block_table=self.table,
                    cache_seqlens=None,
                    head_dim_v=512,
                    tile_scheduler_metadata=get_mla_metadata()[0],
                    is_fp8_kvcache=True,
                    indices=torch.where(
                        indices >= 0,
                        indices
                        + self.table[int(self.params.batch_indice_h[i]), 0] * 64,
                        -1,
                    ).reshape(1, 1, -1),
                    softmax_scale=self.operator.scale,
                )[0].squeeze(0)
                for i, (row, indices) in enumerate(zip(self.q, self.indices))
            ],
            dim=0,
        )

    def forward(self):
        return self.operator.forward(self.q, self.cache, self.indices, layer_id=0)

    def _assert_reference_and_replay(self):
        expected = self.reference()
        for _ in range(3):
            torch.testing.assert_close(self.forward(), expected, rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = self.forward()
        pointer = self.operator._chunk_sched_meta[1].tile_scheduler_metadata.data_ptr()
        for _ in range(5):
            graph.replay()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
        self.q.mul_(0.5)
        expected = self.reference()
        graph.replay()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        self.assertEqual(
            pointer,
            self.operator._chunk_sched_meta[1].tile_scheduler_metadata.data_ptr(),
        )

    def test_prime_query_count_and_cuda_graph_replay_match_single_queries(self):
        self._assert_reference_and_replay()

    def test_default_decode_keeps_one_kernel_call(self):
        from unittest.mock import patch

        operator = SparseMlaFp8Op(64, 512, 64, 192, 64, 1.0, 2048)
        operator.plan(self.params, self.table)
        with patch(
            "rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_impl.flash_mla_with_kvcache",
            wraps=flash_mla_with_kvcache,
        ) as kernel:
            operator.forward(self.q, self.cache, self.indices, layer_id=0)
        self.assertEqual(kernel.call_count, 1)
        self.assertEqual(kernel.call_args.kwargs["q"].shape, (1, 13, 64, 576))

    def test_multiple_requests_with_padding_and_mtp_queries(self):
        keys = torch.randn(67, 64, 1, 576, device="cuda", dtype=torch.bfloat16)
        self.cache = quantize_k_cache(keys, FP8KVCacheLayout.V32_FP8Sparse)
        self.table = torch.stack(
            [
                torch.arange(1, 34, device="cuda", dtype=torch.int32),
                torch.arange(34, 67, device="cuda", dtype=torch.int32),
            ]
        )
        self.params.batch_indice_h[7:] = 1
        self.params.batch_indice_d.copy_(self.params.batch_indice_h)
        for i in range(13):
            self.indices[i, 512 + i * 64 :] = -1
        self.operator.plan(
            self.params,
            self.table,
            SimpleNamespace(is_prefill=True, is_target_verify=True),
        )
        self._assert_reference_and_replay()

    def test_graph_rejects_same_token_count_with_different_layout(self):
        with self.assertRaisesRegex(ValueError, "changed scheduler shape"):
            self.operator.plan(
                self.params, self.table, SimpleNamespace(is_prefill=True)
            )

    def test_graph_shape_guard_remains_enforced(self):
        changed = SimpleNamespace(batch_indice_h=torch.zeros(14, dtype=torch.int32))
        with self.assertRaisesRegex(ValueError, "changed scheduler shape"):
            self.operator.plan(changed, self.table)


class SparseMlaBatchInvarianceTest(unittest.TestCase):
    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3),
        "requires SM103",
    )
    def test_query_alone_and_across_split_dispatch_boundary(self):
        torch.manual_seed(781)
        rows, heads, topk, page = 65, 16, 2048, 64
        q = torch.randn(rows, heads, 576, device="cuda", dtype=torch.bfloat16)
        keys = torch.randn(67, page, 1, 576, device="cuda", dtype=torch.bfloat16)
        table = torch.randperm(66, device="cuda", dtype=torch.int32).view(2, 33) + 1
        req = torch.arange(rows, device="cuda", dtype=torch.int32) % 2
        lens = torch.tensor(
            [0, 1, 31, 32, 33, 513, 2047, 2048] * 9, device="cuda", dtype=torch.int32
        )[:rows]
        indices = torch.arange(topk, device="cuda", dtype=torch.int32).repeat(rows, 1)
        indices[:, 3::17] = -1

        def capture(start, stop, cache):
            op = _PagedSparseMlaOp(heads, 512, 64, 192, page, 1.375, topk)
            params = SimpleNamespace(
                expanded_seq_lens=lens[start:stop], batch_indice_d=req[start:stop]
            )
            op.plan(params, table)
            op.forward(q[start:stop], cache, indices[start:stop])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = op.forward(q[start:stop], cache, indices[start:stop])
            return graph, out

        for cache in (
            quantize_k_cache(keys, FP8KVCacheLayout.V32_FP8Sparse).flatten(2),
            keys.flatten(2),
        ):
            with self.subTest(cache_dtype=cache.dtype):
                full = capture(0, rows, cache)
                split = capture(0, 16, cache)
                single = capture(7, 8, cache)
                for _ in range(3):
                    for graph, _out in (full, split, single):
                        graph.replay()
                    expected = full[1][:16].view(torch.int16)
                    self.assertTrue(torch.equal(split[1].view(torch.int16), expected))
                    self.assertTrue(
                        torch.equal(single[1].view(torch.int16), expected[7:8])
                    )
                    for tensor in (q, req, lens):
                        tensor.copy_(tensor.roll(1, 0))


if __name__ == "__main__":
    unittest.main()
