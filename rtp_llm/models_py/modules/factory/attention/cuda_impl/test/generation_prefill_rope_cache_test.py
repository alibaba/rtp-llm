import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import rtp_llm.ops as rtp_ops
from rtp_llm.ops import AttentionConfigs, RopeStyle, get_rope_cache_once
from rtp_llm.ops.compute_ops import LayerKVCache, get_typemeta
from rtp_llm.ops.fused_rope_kvcache_op import FusedRopeKVCachePrefillOpQKVOut


class GenerationPrefillRopeCacheTest(unittest.TestCase):
    def test_mixed_request_maxima_do_not_overestimate_replay_positions(self):
        configs = SimpleNamespace(rope_config=SimpleNamespace(style=RopeStyle.Base))
        op = FusedRopeKVCachePrefillOpQKVOut(configs)
        op._graph_rope_cache = torch.empty(8192, 1)
        params = SimpleNamespace(
            input_lengths=torch.tensor([1, 5], dtype=torch.int32),
            prefix_lengths=torch.tensor([8188, 128], dtype=torch.int32),
        )
        cache = op._graph_rope_cache
        op._prepare_graph_rope_cache(params)
        self.assertIs(op._graph_rope_cache, cache)
        params.prefix_lengths[1] = 8188
        with self.assertRaisesRegex(RuntimeError, "captured RoPE cache"):
            op._prepare_graph_rope_cache(params)

    @staticmethod
    def inputs(length, *, graph, block_ids=None):
        cu = torch.tensor([0, length], dtype=torch.int32, device="cuda")
        return SimpleNamespace(
            is_prefill=True,
            is_cuda_graph=graph,
            context_parallel_info=None,
            kv_cache_kernel_block_id_device=block_ids,
            combo_position_ids=None,
            padding_offset=None,
            cu_seqlens_device=cu,
            cu_kv_seqlens_device=cu,
            input_lengths=torch.tensor([length], dtype=torch.int32),
            prefix_lengths=torch.zeros(1, dtype=torch.int32),
            sequence_lengths=torch.empty(0, dtype=torch.int32),
            context_total_kv_length=length,
            dtype=get_typemeta(torch.empty(0, dtype=torch.bfloat16)),
        )

    def test_total_bucket_owns_bounded_cache_and_preserves_real_positions(self):
        configs = AttentionConfigs()
        configs.head_num, configs.kv_head_num, configs.size_per_head = 2, 1, 128
        configs.max_seq_len = 1024
        configs.kernel_tokens_per_block = 16
        configs.rope_config.style = RopeStyle.Base
        configs.rope_config.dim = 128
        configs.rope_config.base = 10000
        configs.rope_config.scale = 1.0
        op = FusedRopeKVCachePrefillOpQKVOut(configs)
        inputs = self.inputs(6144, graph=True)
        params = op.prepare(inputs)
        original = get_rope_cache_once(configs.rope_config, configs.max_seq_len)
        self.assertEqual(original.data.shape[0], 1024)
        original_data = original.data.clone()
        self.assertEqual(op._graph_rope_cache.shape[0], 6144)
        torch.testing.assert_close(
            op._graph_rope_cache[:1024], original_data, atol=0, rtol=0
        )
        # The global once cache and all coefficients for real requests stay intact.
        torch.testing.assert_close(original.data, original_data, atol=0, rtol=0)
        primed_op = FusedRopeKVCachePrefillOpQKVOut(configs)
        primed_op.prepare(inputs)
        torch.testing.assert_close(
            primed_op._graph_rope_cache[:1024], original_data, atol=0, rtol=0
        )
        ptr = op._graph_rope_cache.data_ptr()
        torch.manual_seed(20261031)
        qkv = torch.randn(6144, 512, dtype=torch.bfloat16, device="cuda")
        eager_op = FusedRopeKVCachePrefillOpQKVOut(configs)
        eager_params = eager_op.prepare(self.inputs(1024, graph=False))
        expected = eager_op.forward(qkv[:1024].clone(), None, eager_params).clone()

        for _ in range(3):
            op.forward(qkv.clone(), None, params)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        graph_input = qkv.clone()
        with torch.cuda.graph(graph):
            result = op.forward(graph_input, None, params)
        for _ in range(2):
            graph_input.copy_(qkv)
            op.prepare(inputs)
            graph.replay()
            torch.testing.assert_close(result[:1024], expected, atol=0, rtol=0)
            self.assertTrue(torch.isfinite(result).all())
            self.assertEqual(op._graph_rope_cache.data_ptr(), ptr)
        with self.assertRaisesRegex(RuntimeError, "captured RoPE cache"):
            op.prepare(self.inputs(6145, graph=True))

    def test_fp8_kv_cache_without_scale_base(self):
        cfg = AttentionConfigs()
        cfg.head_num, cfg.kv_head_num, cfg.size_per_head = 14, 2, 64
        cfg.max_seq_len, cfg.tokens_per_block = 8192, 64
        cfg.kernel_tokens_per_block, cfg.need_rope_kv_cache = 64, True
        cfg.kv_cache_dtype = rtp_ops.KvCacheDataType.FP8
        cfg.rope_config.style = RopeStyle.Base
        cfg.rope_config.dim, cfg.rope_config.base = 64, 1000000
        rc = rtp_ops.RopeCache()
        rc.used, rc.dim, rc.base = True, 64, 1000000
        rc.data = rtp_ops.get_rope_cache(cfg.rope_config, cfg.max_seq_len, True)
        bids = torch.tensor([[0]], dtype=torch.int32, device="cuda")
        qkv = torch.randn(37, 18 * 64, dtype=torch.bfloat16, device="cuda")
        kv = torch.zeros(10, 2, 2, 64, 64, dtype=torch.float8_e4m3fn, device="cuda")
        cache = LayerKVCache(kv, 64, 0, "default", None)
        p_in = self.inputs(37, graph=False, block_ids=bids)
        d_in = self.inputs(1, graph=False, block_ids=bids)
        d_in.sequence_lengths = torch.tensor([37], dtype=torch.int32, device="cuda")
        rope_mod = rtp_ops.fused_rope_kvcache_op
        with patch.object(rope_mod, "get_rope_cache_once", return_value=rc):
            qout = rope_mod.FusedRopeKVCachePrefillOpQOut(cfg)
            dec = rope_mod.FusedRopeKVCacheDecodeOp(cfg)
            for op, x, inp in ((qout, qkv, p_in), (dec, qkv[:1], d_in)):
                out = op.forward(x.clone(), cache, op.prepare(inp))
                self.assertTrue(torch.isfinite(out).all())
                self.assertIs(op._dummy_scale, qout._dummy_scale)
            scales = torch.full((10, 2, 2, 64), float("nan"), device="cuda")
            ec = LayerKVCache(kv, 64, 0, "default", scales.view(10, -1))
            eo = FusedRopeKVCachePrefillOpQKVOut(cfg)
            eo.forward(qkv.clone(), ec, eo.prepare(p_in))
            self.assertIsNone(eo._dummy_scale)
            ones = torch.ones(2, 2, 37, dtype=torch.float32, device="cuda")
            self.assertTrue(torch.equal(scales[0, :, :, :37], ones))
            with rope_mod._DUMMY_KV_SCALE_LOCK:
                rope_mod._DUMMY_KV_SCALE_BY_DEVICE.clear()
            cg_op, cg = FusedRopeKVCachePrefillOpQKVOut(cfg), torch.cuda.CUDAGraph()
            cg_p = cg_op.prepare(self.inputs(37, graph=True, block_ids=bids))
            with torch.cuda.graph(cg):
                out = cg_op.forward(qkv, cache, cg_p)
            self.assertNotIn(qkv.device, rope_mod._DUMMY_KV_SCALE_BY_DEVICE)
            cg.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
