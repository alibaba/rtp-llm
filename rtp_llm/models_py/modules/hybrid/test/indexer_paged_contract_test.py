import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from rtp_llm.models_py.modules.base.cuda import indexer_op
from rtp_llm.models_py.modules.hybrid import indexer as indexer_module
from rtp_llm.models_py.modules.hybrid.indexer import Indexer


class IndexerPagedContractTest(unittest.TestCase):
    def test_schedule_refresh_adapts_legacy_abi_and_preserves_capture_storage(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import (
            flashmla_sparse_impl as sparse,
        )

        for expected_dim in (1, 2):
            observed_dims = []

            def metadata(lengths, block, sms):
                observed_dims.append(lengths.dim())
                if lengths.dim() != expected_dim:
                    raise RuntimeError("unsupported context_lens rank")
                return lengths.flatten().clone()

            vendor = SimpleNamespace(
                get_paged_mqa_logits_metadata=metadata, get_num_sms=lambda: 1
            )
            for phase in ("decode", "target_verify", "draft_extend"):
                impl = sparse.SparseMlaImpl.__new__(sparse.SparseMlaImpl)
                impl.seq_size_per_block = 64
                lengths = torch.tensor([7, 11], dtype=torch.int32)
                impl.fmha_params = SimpleNamespace(
                    kvlen_d=lengths, expanded_seq_lens=lengths
                )
                inputs = SimpleNamespace(
                    input_lengths=torch.empty(0, dtype=torch.int32),
                    is_prefill=phase != "decode",
                    is_target_verify=phase == "target_verify",
                    is_draft_extend=phase == "draft_extend",
                )
                with (
                    self.subTest(context_dim=expected_dim, phase=phase),
                    patch.dict("sys.modules", {"deep_gemm": vendor}),
                    patch.object(indexer_op, "deep_gemm", vendor),
                    patch.object(indexer_op, "_paged_mqa_context_lens_dim", None),
                    patch.object(sparse, "is_sm10x", return_value=True),
                ):
                    impl._refresh_paged_mqa_schedule_metadata(inputs, False)
                    captured = impl.fmha_params.schedule_metadata
                    self.assertIsNone(indexer_op._paged_mqa_context_lens_dim)
                    # The first successful logits forward resolves the ABI.
                    indexer_op._paged_mqa_context_lens_dim = expected_dim
                    lengths.add_(17)
                    impl._refresh_paged_mqa_schedule_metadata(inputs, True)
                    self.assertIs(impl.fmha_params.schedule_metadata, captured)
                    torch.testing.assert_close(captured, lengths)
            self.assertEqual(
                observed_dims, ([2, 1, 1] if expected_dim == 1 else [2, 2]) * 3
            )

    def test_grouped_verify_schedule_preserves_rows_and_capture_storage(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import (
            flashmla_sparse_impl as sparse,
        )

        vendor = SimpleNamespace(
            get_num_sms=lambda: 1,
            get_paged_mqa_logits_metadata=lambda lengths, block, sms: lengths.clone(),
        )
        for target, widths, expected in (
            (True, [3, 3], 3),
            (True, [2, 4], 1),
            (False, [3, 3], 1),
        ):
            with (
                self.subTest(target=target, widths=widths),
                patch.dict("sys.modules", {"deep_gemm": vendor}),
                patch.object(indexer_op, "deep_gemm", vendor),
                patch.object(indexer_op, "_paged_mqa_context_lens_dim", 2),
                patch.object(sparse, "is_sm10x", return_value=True),
            ):
                impl = sparse.SparseMlaImpl.__new__(sparse.SparseMlaImpl)
                impl.seq_size_per_block = 64
                lengths = torch.arange(6, dtype=torch.int32)
                impl.fmha_params = SimpleNamespace(expanded_seq_lens=lengths)
                inputs = SimpleNamespace(
                    is_prefill=True,
                    is_cuda_graph=True,
                    uniform_verify_lengths=False,
                    is_target_verify=target,
                    is_draft_extend=not target,
                    input_lengths=torch.tensor(widths),
                    kv_cache_block_id_device=torch.empty(len(widths), 2),
                )
                impl._refresh_paged_mqa_schedule_metadata(inputs, False)
                captured = impl.fmha_params.schedule_metadata
                self.assertEqual(impl.fmha_params.schedule_next_n, expected)
                self.assertEqual(impl.requires_uniform_verify_lengths, expected > 1)
                self.assertEqual(tuple(captured.shape), (6 // expected, expected))
                lengths.add_(20)
                impl._refresh_paged_mqa_schedule_metadata(inputs, True)
                self.assertIs(captured, impl.fmha_params.schedule_metadata)
                torch.testing.assert_close(captured.flatten(), lengths)

    def test_sm10x_accepts_old_and_new_context_abis_with_cached_metadata(self):
        lengths = torch.tensor([7, 11], dtype=torch.int32)
        inputs = SimpleNamespace(
            kv_cache_kernel_block_id_device=torch.zeros(2, 1, dtype=torch.int32)
        )
        cache = SimpleNamespace(
            seq_size_per_block=64,
            kv_cache_base=torch.zeros(1, 64 * 132, dtype=torch.uint8),
        )
        for expected_dim in (1, 2):
            for precomputed in (False, True):
                metadata = torch.ones(1, dtype=torch.int32)
                params = SimpleNamespace(
                    expanded_seq_lens=lengths,
                    kvlen_d=lengths,
                    schedule_metadata=metadata if precomputed else None,
                )
                observed_dims = []

                def logits(q, kv, weights, context, table, schedule, max_len, **kw):
                    observed_dims.append(context.dim())
                    if context.dim() != expected_dim:
                        raise RuntimeError("unsupported context_lens rank")
                    torch.testing.assert_close(context.flatten(), lengths)
                    self.assertIs(schedule, metadata)
                    return torch.zeros(2, 64)

                vendor = SimpleNamespace(
                    fp8_paged_mqa_logits=logits,
                    get_paged_mqa_logits_metadata=Mock(return_value=metadata),
                    get_num_sms=lambda: 1,
                )
                with (
                    self.subTest(context_dim=expected_dim, precomputed=precomputed),
                    patch.object(indexer_op, "is_sm10x", return_value=True),
                    patch.object(indexer_op, "deep_gemm", vendor),
                    patch.object(indexer_op, "_paged_mqa_context_lens_dim", None),
                    patch.object(
                        indexer_op, "_get_topk_workspace", return_value=torch.empty(0)
                    ),
                ):
                    for _ in range(2):
                        result = self.make_operator()._get_topk_paged(
                            torch.zeros(2, 2, 128),
                            torch.ones(2, 2, 1),
                            cache,
                            params,
                            inputs,
                        )
                        self.assertEqual(result.shape, (2, 2))
                    self.assertEqual(
                        observed_dims, [2, 1, 1] if expected_dim == 1 else [2, 2]
                    )
                    if precomputed:
                        vendor.get_paged_mqa_logits_metadata.assert_not_called()

    def test_legacy_logits_use_the_legacy_schedule_entry(self):
        lengths = torch.tensor([7, 11], dtype=torch.int32)
        schedule = torch.tensor([[0, 0], [2, 0]], dtype=torch.int32)
        legacy = Mock(return_value=schedule)
        shared = Mock(side_effect=RuntimeError("varlen indices required"))

        def logits(q, kv, weights, context, table, metadata, max_len, **kw):
            self.assertIs(metadata, schedule)
            return torch.zeros(2, 64)

        vendor = SimpleNamespace(
            fp8_paged_mqa_logits=logits,
            get_legacy_paged_mqa_logits_metadata=legacy,
            get_paged_mqa_logits_metadata=shared,
            get_num_sms=lambda: 1,
        )
        with (
            patch.object(indexer_op, "deep_gemm", vendor),
            patch.object(indexer_op, "_paged_mqa_context_lens_dim", None),
        ):
            self.assertIs(
                indexer_op._get_paged_mqa_logits_metadata_compat(lengths, 64, 1),
                schedule,
            )
            result = indexer_op._fp8_paged_mqa_logits_compat(
                torch.empty(2, 1, 1, 1),
                torch.empty(0),
                torch.empty(0),
                lengths,
                torch.empty(0),
                64,
                64,
            )
        self.assertEqual(result.shape, (2, 64))
        shared.assert_not_called()
        self.assertEqual(legacy.call_count, 2)

    def test_stable_topk_dispatch_respects_architecture(self):
        for sm10x in (False, True):
            with (
                self.subTest(sm10x=sm10x),
                patch.object(indexer_op, "is_sm10x", return_value=sm10x),
            ):
                operator = indexer_op.IndexerOp(1, 128, 512, 0, stable_topk=True)
                self.assertEqual(
                    operator._paged_topk_backend,
                    "topk_v3_tie_break" if sm10x else "dsv4_persistent",
                )
                self.assertEqual(
                    operator._prefill_topk_backend,
                    "topk_v3_tie_break" if sm10x else "dsv4_per_row",
                )

    def test_paged_logits_keeps_legacy_fallback(self):
        operator = self.make_operator()
        lengths = torch.tensor([7, 11], dtype=torch.int32)
        inputs = SimpleNamespace(
            kv_cache_kernel_block_id_device=torch.zeros(2, 1, dtype=torch.int32)
        )
        params = SimpleNamespace(expanded_seq_lens=lengths, kvlen_d=lengths)
        cache = SimpleNamespace(
            seq_size_per_block=64,
            kv_cache_base=torch.zeros(1, 64 * 132, dtype=torch.uint8),
        )
        for sm10x in (False, True):
            with (
                self.subTest(sm10x=sm10x),
                patch.object(indexer_op, "is_sm10x", return_value=sm10x),
                patch.object(indexer_op, "deep_gemm", None),
                patch.object(
                    indexer_op,
                    "legacy_fp8_paged_mqa_logits",
                    return_value=torch.zeros(2, 64),
                ) as legacy,
                patch.object(
                    indexer_op, "_get_topk_workspace", return_value=torch.empty(0)
                ),
            ):
                result = operator._get_topk_paged(
                    torch.zeros(2, 2, 128), torch.ones(2, 2, 1), cache, params, inputs
                )
                self.assertEqual(result.shape, (2, 2))
                legacy.assert_called_once()
                torch.testing.assert_close(legacy.call_args.args[3].flatten(), lengths)

    def test_indexer_projection_accepts_compatible_fp8_and_falls_back(self):
        class Fp8Projection:
            def __init__(self, packed_scales):
                self.scale_ue8m0 = packed_scales
                self.forward = Mock()

            def __call__(self, *args, **kwargs):
                return self.forward(*args, **kwargs)

        bf16 = torch.ones(1, dtype=torch.bfloat16)
        fp8 = torch.ones(1).to(torch.float8_e4m3fn)
        with patch.object(indexer_module, "CudaFp8GEMMLinear", Fp8Projection):
            for packed, scale_dtype in ((False, torch.float32), (True, torch.int32)):
                for variant in ("matched", "mismatch", "no_scale", "other_linear"):
                    with self.subTest(packed=packed, variant=variant):
                        candidate = Fp8Projection(packed)
                        projection = Mock() if variant == "other_linear" else candidate
                        actual_dtype = scale_dtype
                        if variant == "mismatch":
                            actual_dtype = torch.float32 if packed else torch.int32
                        scales = (
                            None
                            if variant == "no_scale"
                            else torch.ones(1, dtype=actual_dtype)
                        )
                        Indexer._project_with_fp8(projection, bf16, fp8, scales)
                        if variant == "matched":
                            candidate.forward.assert_called_once_with(
                                fp8, input_scales=scales
                            )
                        else:
                            call = (
                                projection
                                if variant == "other_linear"
                                else candidate.forward
                            )
                            call.assert_called_once_with(bf16)

    def test_score_workspace_is_bounded_for_long_contexts(self):
        for keys in (128, 32768, 262144, 1048576):
            rows = indexer_op._fp8_mqa_logits_chunk_rows(32768, keys)
            padded_keys = ((keys + 255) // 256) * 256
            self.assertGreater(rows, 0)
            self.assertLessEqual(rows * padded_keys * 4, 256 * 1024 * 1024)
        self.assertEqual(indexer_op._fp8_mqa_logits_chunk_rows(1, 32768), 1)

    def test_resolved_fusion_policy_controls_cp_and_sparse_mla(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_impl import (
            SparseMlaImpl,
        )

        module = Indexer.__new__(Indexer)
        nn.Module.__init__(module)
        attention = SparseMlaImpl.__new__(SparseMlaImpl)
        for enabled in (False, True):
            module._fuse_kernels_enabled = enabled
            self.assertEqual(module._prefill_cp_fused_quant_enabled(), enabled)
            attention.configure_fusion(SimpleNamespace(enable_fuse_kernels=enabled))
            self.assertEqual(attention._fuse_qk_rope_cat_cache_mla, enabled)

    def make_indexer(self, *, fuse=True, cp=False):
        module = Indexer.__new__(Indexer)
        nn.Module.__init__(module)
        module.parallelism_config = SimpleNamespace(
            prefill_cp_config=SimpleNamespace(is_enabled=lambda: cp)
        )
        module._fuse_logits_head_gate = fuse
        module._fuse_kernels_enabled = fuse
        module._prefill_cp_fused_quant_enabled = Mock(return_value=True)
        q, scales = torch.zeros(4, 2, 128), torch.ones(4, 2, 1)
        module._fused_forward_decode = Mock(return_value=(q, scales, None))
        module._fused_forward_prefill_cp = Mock(return_value=(q, scales, None))
        module.packed_index_weight = None
        module._get_q_k_bf16 = Mock(return_value=(q, q, None))
        module._quantize_q_k = Mock(return_value=(q, scales))
        module._get_logits_head_gate = Mock(return_value=scales)
        module._compute_topk = Mock(return_value=torch.zeros(4, 2))
        return module

    def call_indexer(self, module, inputs, cp_params=None):
        return module(
            torch.zeros(4, 256),
            torch.zeros(4, 128),
            object(),
            object(),
            inputs,
            use_fast_path=False,
            cp_params=cp_params,
        )

    def test_decode_verify_and_extend_share_fused_qk_path(self):
        for phase in ("decode", "target_verify", "draft_extend"):
            with self.subTest(phase=phase):
                inputs = SimpleNamespace(
                    is_prefill=phase != "decode",
                    is_target_verify=phase == "target_verify",
                    is_draft_extend=phase == "draft_extend",
                )
                module = self.make_indexer(cp=True)
                self.call_indexer(module, inputs)
                module._fused_forward_decode.assert_called_once()
                module._fused_forward_prefill_cp.assert_not_called()
                module._get_q_k_bf16.assert_not_called()

    def test_prefill_keeps_its_cp_fused_qk_path(self):
        module = self.make_indexer(cp=True)
        self.call_indexer(
            module,
            SimpleNamespace(is_prefill=True),
            SimpleNamespace(full_rope_pos_ids=torch.arange(4), kv_cache_sharded=False),
        )
        module._fused_forward_prefill_cp.assert_called_once()
        module._fused_forward_decode.assert_not_called()

    def test_explicitly_disabled_fusion_keeps_reference_path(self):
        module = self.make_indexer(fuse=False)
        self.call_indexer(
            module,
            SimpleNamespace(is_prefill=True, is_target_verify=True),
        )
        module._get_q_k_bf16.assert_called_once()
        module._quantize_q_k.assert_called_once()
        module._fused_forward_decode.assert_not_called()

    def test_reference_decode_uses_local_positions_with_cp_configured(self):
        module = self.make_indexer(cp=True)
        module.index_n_heads, module.index_head_dim = 2, 128
        q, k = torch.zeros(4, 256), torch.zeros(4, 128)
        module.wq_b, module.wk = Mock(return_value=q), Mock(return_value=k)
        module.k_norm = Mock(side_effect=lambda value: value)
        module.indexer_op = Mock()
        module.indexer_op.apply_rope_and_rotate_q_k.return_value = (
            q.reshape(4, 2, 128),
            k,
        )
        positions = torch.arange(4)
        Indexer._get_q_k_bf16(
            module, q, k, SimpleNamespace(positions_d=positions), cp_params=None
        )
        module.indexer_op.apply_rope_and_rotate_q_k.assert_called_once()
        self.assertIs(
            module.indexer_op.apply_rope_and_rotate_q_k.call_args.args[2], positions
        )
        module.indexer_op.apply_rope_and_rotate_q_k_cp.assert_not_called()

    def test_cp_rope_hadamard_honors_fusion_switch(self):
        q, k = torch.zeros(4, 2, 128), torch.zeros(4, 128)
        positions = torch.arange(4)
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                operator = indexer_op.IndexerOp(
                    2, 128, 2, 64, enable_fuse_kernels=enabled
                )
                fused_output = (q + 1, k + 1)
                with (
                    patch.object(
                        indexer_op,
                        "_try_fused_prefill_rope_hadamard_qk",
                        return_value=fused_output,
                    ) as fused,
                    patch.object(
                        indexer_op, "_rotate_activation", side_effect=lambda x: x
                    ) as rotate,
                ):
                    actual_q, actual_k = operator.apply_rope_and_rotate_q_k_cp(
                        q, k, positions
                    )
                if enabled:
                    fused.assert_called_once()
                    rotate.assert_not_called()
                    self.assertIs(actual_q, fused_output[0])
                    self.assertIs(actual_k, fused_output[1])
                else:
                    fused.assert_not_called()
                    self.assertEqual(rotate.call_count, 2)
                    self.assertIs(actual_q, q)
                    self.assertIs(actual_k, k)

    def make_operator(self):
        operator = indexer_op.IndexerOp.__new__(indexer_op.IndexerOp)
        nn.Module.__init__(operator)
        operator.index_n_heads = 2
        operator.index_head_dim = 128
        operator.index_topk = 2
        operator.blocksize = 64
        operator.block_size = 128
        operator._paged_topk_backend = "dsv4_persistent"
        operator._paged_topk_op = Mock(side_effect=lambda *args: args[2].fill_(0))
        return operator

    def test_stable_topk_equal_scores_padding_and_graph_replay(self):
        if not indexer_op.is_sm10x():
            self.skipTest("stable TopK kernels require SM10x")
        operator = indexer_op.IndexerOp(1, 128, 512, 0, stable_topk=True)
        self.assertEqual(operator._paged_topk_backend, "topk_v3_tie_break")
        self.assertEqual(operator._prefill_topk_backend, "topk_v3_tie_break")
        width = 4099
        scores = (
            torch.arange(width, device="cuda", dtype=torch.float32)
            .remainder(17)
            .expand(4, -1)
            .contiguous()
        )
        starts = torch.zeros(4, device="cuda", dtype=torch.int32)
        ends = torch.tensor([0, 128, 512, width], device="cuda", dtype=torch.int32)
        columns = torch.arange(width, device="cuda").expand(4, -1)
        masked = torch.where(columns < ends.unsqueeze(1), scores, -torch.inf)
        expected = torch.argsort(masked, dim=1, descending=True, stable=True)[
            :, :512
        ].to(torch.int32)
        expected = torch.where(expected < ends.unsqueeze(1), expected, -1)
        expected = indexer_op._canonicalize_topk_indices(expected)
        output = torch.empty(4, 512, device="cuda", dtype=torch.int32)
        for _ in range(5):
            operator._run_stable_topk(scores, starts, ends, output, width)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            operator._run_stable_topk(scores, starts, ends, output, width)
        for _ in range(10):
            graph.replay()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)

    def check_decode_phase(self, phase):
        operator = self.make_operator()
        tokens_per_request = 1 if phase == "decode" else 3
        rows = 2 * tokens_per_request
        block_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        lengths = torch.arange(1, rows + 1, dtype=torch.int32)
        params = SimpleNamespace(
            expanded_seq_lens=lengths,
            schedule_next_n=1,
            batch_indice_d=torch.arange(2, dtype=torch.int32).repeat_interleave(
                tokens_per_request
            ),
            kvlen_d=lengths,
            schedule_metadata=torch.ones(1, dtype=torch.int32),
        )
        inputs = SimpleNamespace(
            is_target_verify=phase == "verify",
            is_draft_extend=phase == "draft_extend",
            kv_cache_kernel_block_id_device=block_table,
            decode_cu_seqlens_device=torch.tensor([0, 1, 2], dtype=torch.int32),
        )
        cache = SimpleNamespace(
            seq_size_per_block=64,
            kv_cache_base=torch.zeros(5, 64 * 132, dtype=torch.uint8),
        )
        logits = torch.zeros(rows, 128)
        kernel = Mock(return_value=logits)
        with (
            patch.object(indexer_op, "is_sm10x", return_value=True),
            patch.object(
                indexer_op, "deep_gemm", SimpleNamespace(fp8_paged_mqa_logits=kernel)
            ),
            patch.object(
                indexer_op, "_get_topk_workspace", return_value=torch.empty(0)
            ),
        ):
            result = operator._get_topk_paged(
                torch.zeros(rows, 2, 128), torch.ones(rows, 2, 1), cache, params, inputs
            )

        args = kernel.call_args.args
        self.assertEqual(args[1].shape, (5, 64, 1, 132))
        self.assertEqual(args[1].data_ptr(), cache.kv_cache_base.data_ptr())
        self.assertEqual(args[1].dtype, torch.uint8)
        torch.testing.assert_close(args[3], lengths.reshape(-1, 1))
        torch.testing.assert_close(
            args[4], block_table.repeat_interleave(tokens_per_request, dim=0)
        )
        self.assertEqual(result.shape, (rows, 2))
        torch.testing.assert_close(operator._paged_topk_op.call_args.args[1], lengths)

    def test_decode_uses_validated_packed_cache(self):
        self.check_decode_phase("decode")

    def test_target_verify_repeats_request_block_tables(self):
        self.check_decode_phase("verify")

    def test_draft_extend_repeats_request_block_tables(self):
        self.check_decode_phase("draft_extend")

    def test_ragged_draft_extend_maps_tokens_with_empty_padded_requests(self):
        operator = self.make_operator()
        table = torch.arange(12, dtype=torch.int32).reshape(4, 3)
        mapping = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2, 2], dtype=torch.int32)
        lengths = torch.arange(10, dtype=torch.int32) + 64
        params = SimpleNamespace(
            schedule_next_n=1,
            batch_indice_d=mapping,
            expanded_seq_lens=lengths,
            schedule_metadata=torch.ones(1, dtype=torch.int32),
        )
        inputs = SimpleNamespace(
            is_target_verify=False,
            is_draft_extend=True,
            kv_cache_kernel_block_id_device=table,
        )
        cache = SimpleNamespace(
            seq_size_per_block=64,
            kv_cache_base=torch.zeros(16, 64 * 132, dtype=torch.uint8),
        )
        kernel = Mock(return_value=torch.zeros(10, 192))
        with (
            patch.object(indexer_op, "is_sm10x", return_value=True),
            patch.object(
                indexer_op, "deep_gemm", SimpleNamespace(fp8_paged_mqa_logits=kernel)
            ),
            patch.object(
                indexer_op, "_get_topk_workspace", return_value=torch.empty(0)
            ),
        ):
            result = operator._get_topk_paged(
                torch.zeros(10, 2, 128), torch.ones(10, 2, 1), cache, params, inputs
            )
        torch.testing.assert_close(kernel.call_args.args[4], table[mapping.long()])
        torch.testing.assert_close(kernel.call_args.args[3], lengths.reshape(-1, 1))
        self.assertEqual(result.shape, (10, 2))

    def test_cache_geometry_mismatch_is_rejected_before_kernel(self):
        cache = SimpleNamespace(
            seq_size_per_block=32,
            kv_cache_base=torch.zeros(5, 64 * 132, dtype=torch.uint8),
        )
        with self.assertRaisesRegex(RuntimeError, "page geometry mismatch"):
            self.make_operator()._indexer_cache_view(cache)

    def test_ppu_deepgemm_mqa_retains_fast_path_while_cuda_blocks_non_sm90_sm100(self):
        from rtp_llm.models_py.kernels.cuda import deepgemm_mqa

        fake_dg = SimpleNamespace(
            __version__="2.8.0",
            fp8_mqa_logits=lambda *args, **kwargs: None,
            fp8_paged_mqa_logits=lambda *args, **kwargs: None,
            get_paged_mqa_logits_metadata=lambda *args, **kwargs: None,
        )
        cuda_dev = torch.device("cuda", 0)
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)),
            patch.object(deepgemm_mqa, "is_ppu", return_value=True),
        ):
            self.assertTrue(deepgemm_mqa.supports_mqa_logits(cuda_dev, backend=fake_dg))
            self.assertTrue(
                deepgemm_mqa.deepgemm_supports_block_kv(cuda_dev, 128, backend=fake_dg)
            )
            self.assertFalse(
                deepgemm_mqa.deepgemm_supports_block_kv(cuda_dev, 64, backend=fake_dg)
            )
            self.assertTrue(
                deepgemm_mqa.supports_paged_mqa_logits(cuda_dev, 128, backend=fake_dg)
            )
            self.assertFalse(
                deepgemm_mqa.supports_paged_mqa_logits(cuda_dev, 64, backend=fake_dg)
            )

        for cap in ((8, 9), (12, 0)):
            with (
                self.subTest(capability=cap),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "get_device_capability", return_value=cap),
                patch.object(deepgemm_mqa, "is_ppu", return_value=False),
            ):
                self.assertFalse(
                    deepgemm_mqa.supports_mqa_logits(cuda_dev, backend=fake_dg)
                )
                self.assertFalse(
                    deepgemm_mqa.supports_paged_mqa_logits(
                        cuda_dev, 64, backend=fake_dg
                    )
                )


if __name__ == "__main__":
    unittest.main()
