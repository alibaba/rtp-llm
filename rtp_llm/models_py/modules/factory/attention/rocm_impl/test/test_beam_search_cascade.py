import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch, sentinel

import torch

from rtp_llm.models_py.modules.base.rocm.norm import FusedQKRMSNorm
from rtp_llm.models_py.modules.factory.attention.attn_factory import AttnImplFactory
from rtp_llm.models_py.modules.factory.attention.rocm_impl.aiter import (
    supports_qk_norm_rope,
)
from rtp_llm.models_py.modules.factory.attention.rocm_impl.beam_search_cascade import (
    AiterCascadeDecodeImpl,
    _DecodeRopeMetadata,
)
from rtp_llm.models_py.triton_kernels.attention.beam_search_cascade import (
    TritonBeamSearchCascadeAttention,
)
from rtp_llm.models_py.triton_kernels.attention.rocm_qk_norm_rope import (
    decode_rope_coefficients,
    prefill_qk_norm_rope_cache,
    prefill_rope_coefficients,
    qk_norm_rope_cache,
)
from rtp_llm.ops import (
    AttentionConfigs,
    FMHAConfig,
    KvCacheDataType,
    RopeConfig,
    RopeStyle,
    get_rope_cache_once,
)
from rtp_llm.ops.compute_ops import (
    FusedRopeKVCacheDecodeOpAsm,
    FusedRopeKVCachePrefillOpAsm,
    LayerKVCache,
    PyAttentionInputs,
    get_typemeta,
)


def make_inputs():
    config = AttentionConfigs()
    config.head_num, config.kv_head_num, config.size_per_head = 16, 8, 128
    config.kernel_tokens_per_block = 16
    config.dtype = torch.bfloat16
    config.kv_cache_dtype = KvCacheDataType.BASE
    config.is_causal = True
    config.need_rope_kv_cache = False
    inputs = PyAttentionInputs()
    inputs.is_prefill = False
    inputs.is_target_verify = False
    inputs.is_cuda_graph = False
    inputs.input_lengths = torch.full((128,), 500, dtype=torch.int32)
    inputs.sequence_lengths = torch.full((128,), 500, dtype=torch.int32)
    inputs.kv_cache_kernel_block_id = torch.zeros((128, 32), dtype=torch.int32)
    return config, inputs


class RocmCascadeIntegrationTest(unittest.TestCase):
    def test_factory_selects_rocm_independently_of_flashinfer_disable_flag(self):
        configs, inputs = make_inputs()
        model = SimpleNamespace(
            getAttentionConfigs=lambda tp: configs,
            max_seq_len=512,
            quant_config=None,
        )
        parallel = SimpleNamespace(
            get_attn_tp_size=lambda: 1,
            prefill_cp_config=SimpleNamespace(is_enabled=lambda: False),
        )
        fmha = FMHAConfig()
        fmha.disable_flashinfer_native = True
        with patch.object(
            AiterCascadeDecodeImpl, "__init__", return_value=None
        ) as init:
            result = AttnImplFactory.get_fmha_impl(
                model,
                parallel,
                Mock(),
                inputs,
                fmha,
                is_cuda_graph=True,
                decode_cascade_max_requests=24,
            )
        self.assertIsInstance(result, AiterCascadeDecodeImpl)
        self.assertTrue(inputs.is_cuda_graph)
        self.assertEqual(init.call_args.args[3:5], (24, 512))

    def test_unsupported_modes_fall_back_to_registered_attention(self):
        for mode in ("disabled", "prefill", "verify", "quantized", "cp"):
            with self.subTest(mode=mode):
                configs, inputs = make_inputs()
                inputs.is_prefill = mode == "prefill"
                inputs.is_target_verify = mode == "verify"
                if mode == "quantized":
                    configs.kv_cache_dtype = KvCacheDataType.FP8
                model = SimpleNamespace(
                    getAttentionConfigs=lambda tp: configs,
                    max_seq_len=512,
                    quant_config=None,
                )
                parallel = SimpleNamespace(
                    get_attn_tp_size=lambda: 1,
                    prefill_cp_config=SimpleNamespace(is_enabled=lambda: mode == "cp"),
                )
                fallback = Mock(return_value=sentinel.fallback)
                with patch.dict(AttnImplFactory.FMHA_IMPL_REGISTRY, {"mha": fallback}):
                    result = AttnImplFactory.get_fmha_impl(
                        model,
                        parallel,
                        Mock(),
                        inputs,
                        decode_cascade_max_requests=0 if mode == "disabled" else 24,
                    )
                self.assertIs(result, sentinel.fallback)
                fallback.assert_called_once()

    def test_decode_writer_metadata_replays_current_rows(self):
        _, capture = make_inputs()
        capture.padding_offset = torch.zeros(1024, dtype=torch.int32).pin_memory()
        metadata = _DecodeRopeMetadata(capture, torch.device("cuda"))
        self.assertFalse(capture.sequence_lengths.is_cuda)
        self.assertEqual(metadata.inputs.padding_offset.numel(), 128)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            observed = torch.stack(
                (
                    metadata.inputs.sequence_lengths,
                    metadata.inputs.input_lengths,
                    metadata.inputs.padding_offset,
                )
            )

        for offset in (0, 1):
            _, current = make_inputs()
            lengths = torch.arange(128, dtype=torch.int32)
            current.sequence_lengths = (lengths + 500 + offset).pin_memory()
            current.input_lengths = (lengths + 490 - offset).pin_memory()
            current.padding_offset = (lengths + offset).pin_memory()
            metadata.update(current)
            graph.replay()
            expected = torch.stack(
                (
                    current.sequence_lengths,
                    current.input_lengths,
                    current.padding_offset,
                )
            )
            torch.testing.assert_close(observed.cpu(), expected)

    def test_fused_norm_rope_matches_native_query_and_packed_cache(self):
        config, inputs = make_inputs()
        config.tokens_per_block = 16
        config.max_seq_len = 512
        rope = RopeConfig()
        rope.dim, rope.base, rope.scale, rope.style = 128, 1000000, 1.0, RopeStyle.Base
        config.rope_config = rope
        device = torch.device("cuda")
        if not supports_qk_norm_rope(config, device):
            self.skipTest("gfx942 fusion requires BF16 Qwen attention geometry")

        torch.manual_seed(412)
        dtype = torch.bfloat16
        inputs.dtype = get_typemeta(torch.empty(1, dtype=dtype))
        weights = torch.randn(2, 128, dtype=dtype, device=device)
        norm = FusedQKRMSNorm(weights[0], weights[1], 16, 8, 128)
        # Exercise all launch tiles, including the one-row fallback on odd inputs.
        for prefill, rows in (
            (False, 128),
            (False, 127),
            (True, 128),
            (True, 124),
            (True, 127),
        ):
            with self.subTest(prefill=prefill, rows=rows):
                qkv = torch.randn(rows, 4096, dtype=dtype, device=device)
                inputs.is_prefill = prefill
                if prefill:
                    lengths = torch.tensor([46, 42, rows - 88], dtype=torch.int32)
                    start = torch.tensor([0, 46, 88, rows], dtype=torch.int32)
                    inputs.sequence_lengths = torch.empty(0, dtype=torch.int32)
                    row = torch.arange(3, dtype=torch.int32)
                    offsets = torch.repeat_interleave(
                        row * 46 - start[:-1], lengths.long()
                    )
                    table = torch.randperm(9, dtype=torch.int32).view(3, 3) + 1
                else:
                    lengths = torch.ones(rows, dtype=torch.int32)
                    start = torch.arange(rows + 1, dtype=torch.int32)
                    offsets = torch.zeros(rows, dtype=torch.int32)
                    inputs.sequence_lengths = torch.arange(rows, dtype=torch.int32) % 16
                    table = torch.randperm(rows, dtype=torch.int32).view(-1, 1) + 1
                inputs.padding_offset = offsets.cuda()
                inputs.input_lengths = lengths.pin_memory()
                inputs.cu_seqlens_device = start.cuda()
                inputs.cu_kv_seqlens_device = inputs.cu_seqlens_device
                inputs.prefix_lengths = torch.empty(0, dtype=torch.int32)
                inputs.kv_cache_kernel_block_id = table
                inputs.kv_cache_kernel_block_id_device = table.cuda()
                cache = LayerKVCache()
                cache.kv_cache_base = torch.full(
                    (table.numel() + 1, 2, 8, 16, 128), 17.0, device=device, dtype=dtype
                )
                fused_cache = cache.kv_cache_base.clone()

                if prefill:
                    writer = FusedRopeKVCachePrefillOpAsm(config)
                    writer.use_paged_fmha = True
                    writer.pad_query = False
                    coefficients = prefill_rope_coefficients(46, rope.base, device)
                    q = prefill_qk_norm_rope_cache(
                        qkv,
                        norm,
                        coefficients,
                        inputs.padding_offset,
                        inputs.kv_cache_kernel_block_id_device,
                        fused_cache,
                    )
                    oracle = writer.forward(
                        norm(qkv.clone()), cache, writer.prepare(inputs)
                    )[0]
                else:
                    writer = FusedRopeKVCacheDecodeOpAsm(config)
                    metadata = _DecodeRopeMetadata(inputs, device)
                    coefficients = get_rope_cache_once(
                        rope, config.max_seq_len, False, True
                    ).data
                    q = qk_norm_rope_cache(
                        qkv,
                        norm,
                        decode_rope_coefficients(coefficients),
                        metadata.inputs,
                        inputs.kv_cache_kernel_block_id_device,
                        fused_cache,
                    )
                    oracle = writer.forward(
                        norm(qkv.clone()), cache, writer.prepare(metadata.inputs)
                    )
                torch.testing.assert_close(q, oracle, atol=0, rtol=0)
                torch.testing.assert_close(
                    fused_cache, cache.kv_cache_base, atol=0, rtol=0
                )

    def test_adapter_forward_and_replay_update_use_existing_layout(self):
        configs, inputs = make_inputs()
        torch.manual_seed(20261021)
        q = torch.randn(128, 16, 128, dtype=torch.bfloat16, device="cuda")
        kv = torch.randn(160, 2, 8, 16, 128, dtype=q.dtype, device=q.device)
        table = torch.arange(32, dtype=torch.int32).expand(128, -1).clone()
        table[:, -1] = torch.arange(128) + 32
        inputs.kv_cache_kernel_block_id = table
        impl = AiterCascadeDecodeImpl.__new__(AiterCascadeDecodeImpl)
        impl.configs, impl.attn_inputs = configs, inputs
        impl.need_rope_kv_cache = False
        impl.write_cache_store_impl = None
        impl.rope_params = Mock()
        impl.cascade = TritonBeamSearchCascadeAttention(
            128, 16, 8, 128, 16, 32, q.dtype, q.device
        )
        cache = LayerKVCache()
        cache.kv_cache_base = kv
        impl.prepare_cuda_graph(inputs)
        out = impl.forward(q, cache).clone()
        expected = impl.cascade.run(q, kv).reshape(128, -1).clone()
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        inputs.kv_cache_kernel_block_id_device = table.cuda()
        inputs.sequence_lengths = inputs.sequence_lengths - 128
        impl.prepare_cuda_graph(inputs)
        impl.rope_params.update_kv_cache_offset.assert_called_once_with(
            inputs.kv_cache_kernel_block_id_device
        )
        self.assertEqual(int(impl.cascade.lengths_host[0]), 373)


if __name__ == "__main__":
    unittest.main()
