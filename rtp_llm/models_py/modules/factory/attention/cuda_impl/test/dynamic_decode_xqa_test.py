import unittest
from unittest import mock

import torch
import torch.nn.functional as F
from base_attention_test import BaseAttentionTest

from rtp_llm.models_py.modules.factory.attention.cuda_impl import xqa as xqa_mod
from rtp_llm.models_py.modules.factory.attention.cuda_impl.xqa import XQADecodeImpl
from rtp_llm.ops import KvCacheDataType, RopeStyle
from rtp_llm.ops.compute_ops import LayerKVCache


class DynamicDecodeXQATest(BaseAttentionTest):
    def _check_replay(self, fp8):
        config = self._create_config(
            head_num=8,
            head_num_kv=4,
            size_per_head=128,
            seq_size_per_block=64,
            data_type="bf16",
        )
        config.attn_configs.rope_config.style = RopeStyle.No
        config.attn_configs.need_rope_kv_cache = False
        config.attn_configs.kv_cache_dtype = (
            KvCacheDataType.FP8 if fp8 else KvCacheDataType.BASE
        )
        inputs = self._create_attention_inputs_base(2, [128, 128], 64, torch.bfloat16)
        inputs.decode_cu_seqlens = torch.arange(3, dtype=torch.int32)
        inputs.is_cuda_graph = True
        dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
        data = torch.randn(4, 2, 4, 64, 128, device="cuda").to(dtype)
        cache = LayerKVCache(data, 64, 0, "default")
        q = torch.randn(2, 8, 128, dtype=torch.bfloat16, device="cuda")
        impl = XQADecodeImpl(config.attn_configs, inputs, config.parallelism_config)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                impl.forward(q, cache)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = impl.forward(q, cache)

        for length in (63, 65, 127):
            inputs.sequence_lengths.fill_(length - 1)
            q.normal_()
            impl.prepare_cuda_graph(inputs)
            graph.replay()
            torch.cuda.synchronize()
            actual = captured.clone()
            eager = impl.forward(q, cache).clone()
            # At length 63, XQA selects a different sub-sequence partition
            # during eager execution than the captured replay path.
            replay_tolerance = 1e-2 if length == 63 else 1e-3
            torch.testing.assert_close(
                actual, eager, rtol=replay_tolerance, atol=replay_tolerance
            )
            for batch in range(2):
                # Read the same paged cache, including FP8 rounding, for SDPA.
                pages = data[batch * 2 : (batch + 1) * 2].float()
                k, v = [
                    pages[:, kind].permute(1, 0, 2, 3).reshape(4, 128, 128)
                    for kind in (0, 1)
                ]
                expected = F.scaled_dot_product_attention(
                    q[batch].float().unsqueeze(1),
                    k[:, :length].repeat_interleave(2, dim=0),
                    v[:, :length].repeat_interleave(2, dim=0),
                ).squeeze(1)
                # Match the existing FP8 decode suite's quantized-math tolerance.
                tolerance = 0.04 if fp8 else 0.02
                torch.testing.assert_close(
                    actual.reshape(2, 8, 128)[batch].float(),
                    expected,
                    rtol=tolerance,
                    atol=tolerance,
                )
        del graph, impl

    def test_bf16_kv_capture_replay(self):
        self._check_replay(False)

    def test_fp8_kv_capture_replay(self):
        self._check_replay(True)

    def test_real_init_requires_host_mirrors_and_replay_spec(self):
        cfg = self._create_config(head_num=8, head_num_kv=4, size_per_head=128, seq_size_per_block=64, data_type="bf16")
        ac = cfg.attn_configs
        ac.max_seq_len, ac.need_rope_kv_cache, ac.kv_cache_dtype = 128, True, KvCacheDataType.BASE
        ac.rope_config.style, ac.rope_config.dim, ac.rope_config.base, ac.rope_config.max_pos = RopeStyle.Base, cfg.size_per_head, 10000, 128
        inputs = self._create_attention_inputs_base(2, [128, 128], 64, torch.bfloat16)
        inputs.decode_cu_seqlens = torch.arange(3, dtype=torch.int32)
        inputs.is_cuda_graph = True
        inputs.sequence_lengths_plus_1_device = inputs.sequence_lengths.to(self.device) + 1
        impl = XQADecodeImpl(ac, inputs, cfg.parallelism_config)
        self.assertIsNotNone(impl.fmha_params.page_table)
        if impl._cg is None:
            self.assertTrue(impl.requires_host_mirrors)
            self.assertIsNone(impl.direct_graph_replay_spec(inputs))
            return
        saved_buf = impl.rope_kvcache_impl._sequence_lengths_device
        impl.rope_kvcache_impl._sequence_lengths_device = None
        self.assertIsNone(impl._get_fusable_rope_seq_lens_buffer())
        self.assertTrue(impl.requires_host_mirrors)
        self.assertIsNone(impl.direct_graph_replay_spec(inputs))
        valid_buf = saved_buf if (saved_buf is not None and saved_buf.is_cuda and saved_buf.dtype == torch.int32 and saved_buf.is_contiguous() and saved_buf.numel() == impl._cg.N) else torch.empty(impl._cg.N, dtype=torch.int32, device=self.device)
        impl.rope_kvcache_impl._sequence_lengths_device = valid_buf
        if impl.rope_params is not None:
            impl.rope_params.sequence_lengths = valid_buf
        self.assertIs(impl._get_fusable_rope_seq_lens_buffer(), valid_buf)
        self.assertFalse(impl.requires_host_mirrors)
        spec = impl.direct_graph_replay_spec(inputs)
        self.assertTrue(spec is not None and spec.is_decode and spec.cg_n == impl._cg.N and spec.fmha_block_tables.data_ptr() == impl.fmha_params.page_table.data_ptr())
        saved_cg, impl._cg = impl._cg, None
        self.assertTrue(impl.requires_host_mirrors)
        self.assertIsNone(impl.direct_graph_replay_spec(inputs))
        impl._cg = saved_cg
        saved_q, impl.fmha_impl._q_len_per_req = impl.fmha_impl._q_len_per_req, 2
        self.assertTrue(impl.requires_host_mirrors)
        self.assertIsNone(impl.direct_graph_replay_spec(inputs))
        impl.fmha_impl._q_len_per_req = saved_q
        with mock.patch.object(xqa_mod, "_prepare_cg_decode_kernel", None):
            self.assertTrue(impl.requires_host_mirrors)
            self.assertIsNone(impl.direct_graph_replay_spec(inputs))


if __name__ == "__main__":
    unittest.main()
