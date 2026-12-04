"""DSpark attention routing and packed request metadata without launching CUDA."""

import os
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

import torch
from rtp_llm.models_py.modules.base.cuda import indexer_op
from rtp_llm.models_py.modules.base.cuda.paged_mqa import (
    adaptive_target_layout,
    paged_mqa_context_lens,
)
from rtp_llm.models_py.modules.factory.attention import attn_factory
from rtp_llm.models_py.modules.factory.attention.cuda_impl import py_flashinfer_mha
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import (
    flashmla_sparse_impl,
)
from rtp_llm.ops import KvCacheDataType


class DSparkAttentionTest(TestCase):
    def test_noncausal_sm103_selects_paged_attention(self):
        config = SimpleNamespace(is_causal=False)
        inputs = SimpleNamespace(is_prefill=True)
        implementation = py_flashinfer_mha.PyFlashinferPagedPrefillImpl
        sentinel = Mock()
        sentinel.support_cuda_graph.return_value = True
        with (
            patch.object(py_flashinfer_mha, "is_sm_100", return_value=True),
            patch.object(implementation, "__new__", return_value=sentinel),
        ):
            actual = attn_factory.get_fmha_impl(
                config, None, inputs, is_cuda_graph=True, _is_dspark=True
            )
        self.assertIs(actual, sentinel)
        self.assertTrue(inputs.is_cuda_graph)

    def test_noncausal_embeddings_keep_existing_backend_registry(self):
        for model_type in ("bert", "qwen_2_embedding"):
            with self.subTest(model_type=model_type):
                attn_config = SimpleNamespace(is_causal=False, use_mla=False)
                model_config = SimpleNamespace(
                    model_type=model_type,
                    getAttentionConfigs=lambda _: attn_config,
                    quant_config=None,
                    max_seq_len=128,
                    force_sparse_mla=False,
                )
                parallelism = SimpleNamespace(get_attn_tp_size=lambda: 1)
                inputs = SimpleNamespace(is_prefill=True)
                sentinel = object()
                implementation = Mock(return_value=sentinel)
                implementation.__name__ = "ExistingEmbeddingAttention"
                implementation.support.return_value = True
                implementation.support_parallelism_config.return_value = True
                with patch.object(attn_factory, "PREFILL_MHA_IMPS", [implementation]):
                    result = attn_factory.AttnImplFactory.get_fmha_impl(
                        model_config, parallelism, None, inputs
                    )
                self.assertIs(result, sentinel)
                implementation.assert_called_once_with(attn_config, inputs, parallelism)

    def test_noncausal_plan_uses_fp8_kv_and_compact_live_rows(self):
        release = patch.object(
            py_flashinfer_mha, "release_py_flashinfer_workspace_buffer"
        )
        release.start()
        self.addCleanup(release.stop)
        config = SimpleNamespace(
            head_num=8,
            kv_head_num=2,
            size_per_head=128,
            kernel_tokens_per_block=64,
            dtype=torch.bfloat16,
            max_seq_len=8192,
            is_causal=False,
            kv_cache_dtype=KvCacheDataType.FP8,
        )
        lengths = torch.tensor([8, 3], dtype=torch.int32)
        prefixes = torch.tensor([63, 127], dtype=torch.int32)
        cu = torch.tensor([0, 8, 11], dtype=torch.int32)
        inputs = SimpleNamespace(
            is_cuda_graph=False,
            input_lengths=torch.tensor([8, 8], dtype=torch.int32),
            input_lengths_device=lengths,
            prefix_lengths=torch.zeros(2, dtype=torch.int32),
            prefix_lengths_device=prefixes,
            sequence_lengths=torch.empty(0, dtype=torch.int32),
            cu_seqlens=cu,
            kv_cache_kernel_block_id_device=torch.tensor([[7, 1], [8, 3]]),
            # An aligned-copy hint must not enlarge a noncausal request to 8.
            prefill_cuda_graph_copy_params=SimpleNamespace(max_seq_len=8),
        )
        params = SimpleNamespace(
            fill_params_mha_device=Mock(),
            decode_page_indptr_d=torch.tensor([0, 2, 5]),
            page_indice_d=torch.tensor([7, 1, 8, 3, 9]),
            paged_kv_last_page_len_d=torch.tensor([7, 2]),
        )
        wrapper = Mock()
        with (
            patch.object(
                py_flashinfer_mha,
                "get_py_flashinfer_workspace_buffer",
                return_value=torch.empty(1),
            ),
            patch.object(
                py_flashinfer_mha,
                "BatchPrefillWithPagedKVCacheWrapper",
                return_value=wrapper,
            ) as constructor,
            patch.object(py_flashinfer_mha, "check_attention_inputs"),
            patch.object(
                py_flashinfer_mha.rtp_llm_ops,
                "FlashInferMlaAttnParams",
                return_value=params,
            ),
        ):
            op = py_flashinfer_mha.PyFlashinferPrefillPagedAttnOp(config, inputs)
            op.prepare(inputs)
        self.assertEqual(constructor.call_args.kwargs["backend"], "fa2")
        self.assertIs(params.fill_params_mha_device.call_args.args[0], prefixes)
        self.assertIs(params.fill_params_mha_device.call_args.args[2], lengths)
        torch.testing.assert_close(wrapper.plan.call_args.args[0], cu)
        plan = wrapper.plan.call_args.kwargs
        self.assertFalse(plan["causal"])
        self.assertEqual(plan["q_data_type"], torch.bfloat16)
        self.assertEqual(plan["kv_data_type"], torch.float8_e4m3fn)
        self.assertEqual(plan["o_data_type"], torch.bfloat16)
        self.assertIsNone(op.prefill_cuda_graph_copy_params)

    def test_fp8_query_cache_quantization_uses_unit_scale_and_contiguous_input(self):
        value = torch.tensor([[500.0, -500.0, 1.25, 0.0]], dtype=torch.bfloat16)
        value = value[:, ::2]
        self.assertFalse(value.is_contiguous())

        def quantize(source, output, scale, is_static):
            self.assertTrue(source.is_contiguous())
            self.assertTrue(is_static)
            torch.testing.assert_close(scale, torch.ones(1))
            output.copy_(source.float().clamp(-448.0, 448.0).to(output.dtype))

        with patch.object(
            py_flashinfer_mha.rtp_llm_ops,
            "per_tensor_quant_fp8",
            side_effect=quantize,
        ):
            result = py_flashinfer_mha._quantize_dspark_kv(value)
        self.assertEqual(result.dtype, torch.float8_e4m3fn)
        torch.testing.assert_close(result.float(), torch.tensor([[448.0, 1.25]]))
        self.assertIs(py_flashinfer_mha._quantize_dspark_kv(result), result)

    def test_packed_indexer_uses_each_rows_request_page_table(self):
        # [1,3] catches silent equal partitioning; 3 requests/7 rows also
        # exercises a fractional graph capacity that is not divisible by B.
        for lengths in ([1, 3], [1, 2, 4]):
            with (
                self.subTest(lengths=lengths),
                patch.dict(os.environ, {"RTP_LLM_ADAPTIVE_VERIFICATION": "0"}),
            ):
                batch = len(lengths)
                rows = sum(lengths)
                request_ids = torch.repeat_interleave(
                    torch.arange(batch), torch.tensor(lengths)
                )
                table = torch.arange(batch * 2, dtype=torch.int32).reshape(batch, 2)
                inputs = SimpleNamespace(
                    is_target_verify=True,
                    is_packed_target_verify=True,
                    is_draft_extend=False,
                    kv_cache_kernel_block_id_device=table,
                )
                params = SimpleNamespace(
                    expanded_seq_lens=torch.arange(rows, dtype=torch.int32) + 1,
                    batch_indice_d=request_ids,
                    schedule_metadata=torch.ones(1),
                )
                owner = SimpleNamespace(
                    index_n_heads=1,
                    index_head_dim=2,
                    index_topk=1,
                    blocksize=2,
                    _head_dim_with_sf=lambda: 2,
                    _kv_cache_blocks=lambda _: torch.empty(
                        batch * 2, 2, 1, 2, dtype=torch.uint8
                    ),
                    _paged_topk_op=Mock(),
                )
                fake_gemm = SimpleNamespace(
                    fp8_paged_mqa_logits=Mock(return_value=torch.zeros(rows, 4))
                )
                with (
                    patch.object(indexer_op, "deep_gemm", fake_gemm),
                    patch.object(
                        indexer_op, "_get_topk_workspace", return_value=torch.empty(1)
                    ),
                ):
                    result = indexer_op.IndexerOp._get_topk_paged(
                        owner,
                        torch.zeros(rows, 1, 2),
                        torch.ones(rows, 1),
                        None,
                        params,
                        inputs,
                    )
                args = fake_gemm.fp8_paged_mqa_logits.call_args.args
                self.assertEqual(tuple(args[0].shape), (rows, 1, 1, 2))
                self.assertEqual(
                    tuple(paged_mqa_context_lens(inputs, params).shape), (rows, 1)
                )
                torch.testing.assert_close(args[4], table[request_ids])
                self.assertEqual(tuple(result.shape), (rows, 1))

    def test_packed_flag_preserves_legacy_adaptive_switch(self):
        for packed, legacy, expected in (
            (False, "0", False),
            (True, "0", True),
            (False, "1", True),
        ):
            with patch.dict(os.environ, {"RTP_LLM_ADAPTIVE_VERIFICATION": legacy}):
                self.assertEqual(
                    adaptive_target_layout(
                        SimpleNamespace(
                            is_target_verify=True, is_packed_target_verify=packed
                        )
                    ),
                    expected,
                )

    def test_sparse_replay_uses_device_lengths_with_legacy_fallback(self):
        host = torch.tensor([8, 8], dtype=torch.int32)
        device_alias = torch.tensor([1, 3], dtype=torch.int32)
        inputs = SimpleNamespace(input_lengths=host, input_lengths_device=device_alias)
        self.assertIs(
            flashmla_sparse_impl._device_lengths(inputs, "input_lengths"),
            device_alias,
        )
        inputs.input_lengths_device = None
        self.assertIs(
            flashmla_sparse_impl._device_lengths(inputs, "input_lengths"), host
        )


if __name__ == "__main__":
    main()
