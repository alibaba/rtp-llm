import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import (
    INDEXER_KV_TAG,
    INDEXER_STATE_TAG,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_context import (
    Qwen4ExpQSARuntimeContext,
)
from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_compressor import (
    restore_indexer_cache,
)
from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_compressor import (
    write_indexer_cache as write_runtime_indexer_cache,
)
from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_prefill import (
    prepare_prefix_write_tables,
    write_prefix_prefill,
    write_zero_prefix_prefill,
)
from rtp_llm.models_py.modules.qwen4_exp.test.reference.scalar_cache_reference import (
    write_indexer_cache,
)
from rtp_llm.ops import RopeStyle


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class IndexerPrefillTritonTest(unittest.TestCase):
    def runtime_inputs(self, lengths):
        args = self.inputs(lengths)
        raw, cu, _, _, _, gamma, kv, table, state, state_table = args
        metadata = dict(
            is_prefill=True,
            is_target_verify=False,
            is_cuda_graph=False,
            is_s_padded=False,
            context_parallel_info=None,
            cache_store_inputs=None,
            input_lengths=torch.tensor(lengths, dtype=torch.int32),
            prefix_lengths=torch.zeros(len(lengths), dtype=torch.int32),
            sequence_lengths=torch.zeros(len(lengths), dtype=torch.int32),
            cu_seqlens_device=cu,
            cu_kv_seqlens_device=cu,
            combo_position_ids=torch.cat(
                [torch.arange(n, dtype=torch.int32) for n in lengths]
            ),
        )
        context = Qwen4ExpQSARuntimeContext(
            main_cache=SimpleNamespace(tag="full"),
            main_inputs=SimpleNamespace(**metadata),
            indexer_kv_cache=SimpleNamespace(
                tag=INDEXER_KV_TAG,
                kv_cache_base=kv.view(torch.uint8).reshape(kv.shape[0], -1),
                seq_size_per_block=128,
            ),
            indexer_kv_inputs=SimpleNamespace(
                **metadata, kv_cache_kernel_block_id_device=table
            ),
            indexer_state_cache=SimpleNamespace(
                tag=INDEXER_STATE_TAG,
                kv_cache_base=state.reshape(state.shape[0], -1),
                seq_size_per_block=128,
            ),
            indexer_state_inputs=SimpleNamespace(
                **metadata, kv_cache_block_id_device=state_table
            ),
        )
        indexer = SimpleNamespace(
            head_dim=128, compress_ratio=4, k_norm_gamma=gamma, norm_eps=1e-6
        )
        rope = SimpleNamespace(
            style=RopeStyle.Base,
            index_factor=1,
            dim=64,
            base=10_000,
            scale=1,
            indexer_is_neox_style=True,
        )
        return context, raw, indexer, rope, kv, state

    def test_runtime_metadata_fusion_preserves_cache_and_exact_undo(self):
        for lengths in ([129, 7], [4096, 131]):
            context, raw, indexer, rope, kv, state = self.runtime_inputs(lengths)
            before = kv.clone(), state.clone()
            ref_args = self.inputs(lengths)
            expected = self.reference(ref_args)
            result = context.write_prefill_indexer_cache(
                raw, indexer=indexer, rope_config=rope
            )
            torch.testing.assert_close(state, ref_args[8], atol=0, rtol=0)
            torch.testing.assert_close(kv, ref_args[6], atol=0.015625, rtol=0.008)
            for key in ("state_slots", "kv_slots", "completed"):
                torch.testing.assert_close(
                    result[3][key], expected[key], atol=0, rtol=0
                )
            self.assertIsNotNone(context._side_cache_undo)
            restore_indexer_cache(context._side_cache_undo)
            torch.testing.assert_close(kv, before[0], atol=0, rtol=0)
            torch.testing.assert_close(state, before[1], atol=0, rtol=0)

    def test_eager_fake_prefill_uses_masked_fallback_with_and_without_host_mirrors(
        self,
    ):
        for mirrors in (False, True):
            for lengths in ([1], [129, 1], [4]):
                with self.subTest(mirrors=mirrors, lengths=lengths):
                    context, raw, indexer, rope, kv, state = self.runtime_inputs(
                        lengths
                    )
                    # Keep the first row live in mixed batches; all rows in a
                    # singleton batch are the engine's fake prefill request.
                    context.indexer_kv_inputs.kv_cache_kernel_block_id_device[
                        -1
                    ].zero_()
                    context.indexer_state_inputs.kv_cache_block_id_device[-1].zero_()
                    for inputs in (
                        context.main_inputs,
                        context.indexer_kv_inputs,
                        context.indexer_state_inputs,
                    ):
                        inputs.is_s_padded = True
                    if mirrors:
                        context.main_inputs.cu_seqlens = (
                            context.main_inputs.cu_seqlens_device.cpu()
                        )
                        context.indexer_kv_inputs.kv_cache_kernel_block_id = (
                            context.indexer_kv_inputs.kv_cache_kernel_block_id_device.cpu()
                        )
                        context.indexer_state_inputs.kv_cache_block_id = (
                            context.indexer_state_inputs.kv_cache_block_id_device.cpu()
                        )
                    before = kv.clone(), state.clone()
                    with patch(
                        "rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_prefill.write_zero_prefix_prefill"
                    ) as fused:
                        _, _, _, result = context.write_prefill_indexer_cache(
                            raw, indexer=indexer, rope_config=rope
                        )
                    fused.assert_not_called()
                    self.assertEqual(result["num_state_writes"], sum(lengths[:-1]))
                    self.assertEqual(
                        result["num_kv_writes"], sum(n // 4 for n in lengths[:-1])
                    )
                    self.assertTrue(
                        bool((result["state_slots"][-lengths[-1] :] == -1).all())
                    )
                    self.assertTrue(
                        bool((result["kv_slots"][-lengths[-1] :] == -1).all())
                    )
                    torch.testing.assert_close(kv[0], before[0][0], rtol=0, atol=0)
                    torch.testing.assert_close(state[0], before[1][0], rtol=0, atol=0)
                    context.rollback_side_cache()
                    torch.testing.assert_close(kv, before[0], rtol=0, atol=0)
                    torch.testing.assert_close(state, before[1], rtol=0, atol=0)

    def test_runtime_uses_cpp_host_metadata_mirrors(self):
        context, raw, indexer, rope, _, _ = self.runtime_inputs([129, 7])
        context.main_inputs.cu_seqlens = context.main_inputs.cu_seqlens_device.cpu()
        context.indexer_kv_inputs.kv_cache_kernel_block_id = (
            context.indexer_kv_inputs.kv_cache_kernel_block_id_device.cpu()
        )
        context.indexer_state_inputs.kv_cache_block_id = (
            context.indexer_state_inputs.kv_cache_block_id_device.cpu()
        )
        from rtp_llm.models_py.modules.qwen4_exp.qsa import (
            indexer_prefill as indexer_prefill_triton,
        )

        with patch.object(
            indexer_prefill_triton,
            "_check_host_mirrors",
            wraps=indexer_prefill_triton._check_host_mirrors,
        ) as check:
            context.write_prefill_indexer_cache(raw, indexer=indexer, rope_config=rope)
        self.assertEqual(check.call_count, 1)
        self.assertIs(check.call_args.args[1], context.main_inputs.cu_seqlens)

    def test_runtime_metadata_fusion_keeps_all_write_preflights(self):
        for case in (
            "cu",
            "prefix",
            "position",
            "state_missing",
            "kv_oob",
            "alias_bad_cu",
        ):
            with self.subTest(case=case):
                context, raw, indexer, rope, kv, state = self.runtime_inputs([129, 7])
                before = kv.clone(), state.clone()
                if case in ("cu", "alias_bad_cu"):
                    context.main_inputs.cu_seqlens_device[1] = 128
                    if case == "alias_bad_cu":
                        table = (
                            context.indexer_kv_inputs.kv_cache_kernel_block_id_device
                        )
                        table[1, 0] = table[0, 0]
                elif case == "prefix":
                    context.main_inputs.prefix_lengths[0] = 128
                elif case == "position":
                    context.main_inputs.combo_position_ids[0] = 7
                elif case == "state_missing":
                    context.indexer_state_inputs.kv_cache_block_id_device[0, 0] = 0
                else:
                    context.indexer_kv_inputs.kv_cache_kernel_block_id_device[0, 0] = (
                        kv.shape[0]
                    )
                with self.assertRaises((RuntimeError, ValueError)):
                    context.write_prefill_indexer_cache(
                        raw, indexer=indexer, rope_config=rope
                    )
                self.assertIsNone(context._side_cache_undo)
                torch.testing.assert_close(kv, before[0], atol=0, rtol=0)
                torch.testing.assert_close(state, before[1], atol=0, rtol=0)

    def test_runtime_metadata_fallback_checks_cu_before_any_write(self):
        context, raw, indexer, rope, kv, state = self.runtime_inputs([129, 7])
        before = kv.clone(), state.clone()
        context.main_inputs.cu_seqlens_device[1] = 128
        with patch(
            "rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_prefill.write_zero_prefix_prefill",
            return_value=None,
        ):
            with self.assertRaisesRegex(RuntimeError, "cu_seqlens do not match"):
                context.write_prefill_indexer_cache(
                    raw, indexer=indexer, rope_config=rope
                )
        torch.testing.assert_close(kv, before[0], atol=0, rtol=0)
        torch.testing.assert_close(state, before[1], atol=0, rtol=0)

    def inputs(self, lengths):
        torch.manual_seed(412)
        b, maximum = len(lengths), max(lengths)
        pages = (maximum + 127) // 128
        blocks = b * pages + 1
        raw = torch.randn(sum(lengths), 128, device="cuda", dtype=torch.bfloat16)
        cu = torch.tensor(
            [0, *itertools.accumulate(lengths)], device="cuda", dtype=torch.int32
        )
        table = (
            torch.randperm(blocks - 1, device="cuda", dtype=torch.int32).reshape(
                b, pages
            )
            + 1
        )
        state_table = table.flip(0).contiguous()
        positions = torch.arange(maximum, device="cuda", dtype=torch.float32)
        freqs = 10_000.0 ** (-torch.arange(32, device="cuda", dtype=torch.float32) / 32)
        angles = positions[:, None] * freqs[None, :]
        cos = (
            torch.cat((angles.cos(), angles.cos()), -1)
            .bfloat16()
            .expand(b, -1, -1)
            .contiguous()
        )
        sin = (
            torch.cat((angles.sin(), angles.sin()), -1)
            .bfloat16()
            .expand(b, -1, -1)
            .contiguous()
        )
        gamma = torch.randn(128, device="cuda", dtype=torch.bfloat16) * 0.1
        kv = torch.randn(blocks, 32, 128, device="cuda", dtype=torch.bfloat16)
        state = torch.randn(blocks, 8, 128, device="cuda")
        return raw, cu, lengths, cos, sin, gamma, kv, table, state, state_table

    def reference(self, args):
        raw, cu, lengths, cos, sin, gamma, kv, table, state, state_table = args
        return write_indexer_cache(
            raw,
            cu,
            torch.zeros(len(lengths), device="cuda", dtype=torch.int32),
            cos,
            sin,
            gamma,
            kv,
            table,
            state,
            state_table,
            ratio=4,
            kv_tokens_per_block=128,
            state_tokens_per_block=128,
        )

    def fused(self, args):
        return write_zero_prefix_prefill(*args, page_size=128, norm_eps=1e-6)

    def test_cold_prefill_preserves_cached_bf16_rounding(self):
        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("The reference cache bytes were measured on SM120")
        args = list(self.inputs([4]))
        # Reproduce one four-token group from the cache parity test. Its
        # normalized channels 15 and 73 lie on BF16 rounding boundaries.
        first = 318 * 4 * 128
        bits = torch.arange(first, first + 4 * 128, dtype=torch.int64)
        for _ in range(2):
            bits = ((bits ^ (bits >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
        bits = bits ^ (bits >> 16)
        values = torch.ldexp(
            ((bits & 0xFFFF) - 32768).float(), ((bits >> 16) & 7).int() - 14
        )
        raw = args[0].new_empty((4, 5 * 128))[:, -128:]
        raw.copy_(values.reshape_as(raw))
        args[0] = raw
        args[3].fill_(1)
        args[4].zero_()
        args[5] = (torch.arange(128, device=raw.device, dtype=torch.float32) - 63) / 512
        with patch(
            "rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_prefill._metadata",
            side_effect=AssertionError("unused per-token metadata launch"),
        ):
            result = write_zero_prefix_prefill(
                *args,
                page_size=128,
                norm_eps=1e-6,
                emit_dense_keys=True,
                collect_stats=False,
            )
        self.assertEqual(result.keys(), {"block_keys", "undo"})
        cached = args[6][1, 0, [15, 73]]
        expected = cached.new_tensor([1.1640625, -0.12353515625])
        torch.testing.assert_close(cached, expected, rtol=0, atol=0)

    def test_packed_suffix_matches_runtime_cache_bytes_and_rollback(self):
        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("The packed suffix uses the SM120 indexer RMS reduction")
        torch.manual_seed(9)
        lengths, prefixes = [129, 3, 257], [128, 0, 256]
        raw, cu, _, _, _, gamma, _, _, _, _ = self.inputs(lengths)
        joint_qk = raw.new_empty((raw.shape[0], 5 * 128))
        joint_qk[:, -128:].copy_(raw)
        raw = joint_qk[:, -128:]
        raw[:4, 0] = raw.new_tensor([2**25, 1, -(2**25), 1])
        # A parallel sum loses a different small term than the eager four-key mean.
        small = 2.0**-26
        raw[:4, 2::2] = raw.new_tensor([1.0, small, -1.0, 3 * small])[:, None]
        device = raw.device
        cu_storage = torch.empty((cu.numel(), 2), device=device, dtype=cu.dtype)
        cu_storage[:, 0].copy_(cu)
        cu = cu_storage[:, 0]
        table = torch.arange(1, 16, device=device, dtype=torch.int32).view(3, 5)
        # A cached prefix may be shared between requests.
        table[2, 0] = table[0, 0]
        state_table = table.flip(0).contiguous()
        prefix_tensor = torch.tensor(prefixes, device=device)
        kv = torch.randn(16, 32, 128, device=device, dtype=torch.bfloat16)
        state = torch.randn(16, 8, 128, device=device)
        kv_before, state_before = kv.clone(), state.clone()
        kv_expected, state_expected = kv.clone(), state.clone()
        positions = torch.cat(
            [
                torch.arange(start, start + n, device=device)
                for start, n in zip(prefixes, lengths)
            ]
        )
        angles = (positions // 4 * 4)[:, None] * (
            10_000.0 ** (-torch.arange(32, device=device, dtype=torch.float32) / 32)
        )
        cos = angles.cos().repeat(1, 2).bfloat16()
        sin = angles.sin().repeat(1, 2).bfloat16()
        write_runtime_indexer_cache(
            raw,
            cu,
            prefix_tensor,
            cos,
            sin,
            gamma,
            kv_expected,
            table,
            state_expected,
            state_table,
            ratio=4,
            kv_tokens_per_block=128,
            state_tokens_per_block=128,
            rope_is_token_aligned=True,
        )
        tables = prepare_prefix_write_tables(
            cu, lengths, prefix_tensor, table, state_table, (16, 16)
        )
        self.assertIsNotNone(tables)
        with patch.object(
            torch.Tensor, "item", side_effect=AssertionError("GPU readback")
        ):
            undo = write_prefix_prefill(
                raw, cu, lengths, cos, sin, gamma, kv, state, tables, norm_eps=1e-6
            )
        torch.testing.assert_close(kv, kv_expected, rtol=0, atol=0)
        torch.testing.assert_close(state, state_expected, rtol=0, atol=0)
        restore_indexer_cache(undo)
        torch.testing.assert_close(kv, kv_before, rtol=0, atol=0)
        torch.testing.assert_close(state, state_before, rtol=0, atol=0)

        # Keep the generic path's last-write behaviour for aliased destinations.
        table[2, 2] = table[0, 1]
        self.assertIsNone(
            prepare_prefix_write_tables(
                cu, lengths, prefix_tensor, table, state_table, (16, 16)
            )
        )

    def test_suffix_page_selection_validates_ragged_strided_tables(self):
        lengths = [3, 129]
        cu = torch.tensor([0, 3, 132], device="cuda", dtype=torch.int32)
        prefixes = torch.tensor([0, 128], device="cuda", dtype=torch.int64)
        kv = torch.arange(1, 13, dtype=torch.int32, device="cuda").view(2, 6)[:, ::2]
        state = kv.clone()
        # Row zero has no complete four-token group and needs no KV page.
        kv[0, 0] = 0

        def prepare(partition=cu):
            return prepare_prefix_write_tables(
                partition, lengths, prefixes, kv, state, (13, 13)
            )

        suffix_kv, suffix_state = prepare()
        self.assertEqual(suffix_kv.tolist(), [[0, 3], [9, 11]])
        self.assertEqual(suffix_state.tolist(), [[1, 3], [9, 11]])
        state[1, 2] = state[0, 0]
        self.assertIsNone(prepare())
        # An aliased batch must still reject a bad partition or physical ID.
        with self.assertRaisesRegex(ValueError, "invalid cu_seqlens"):
            prepare(cu + 1)
        kv[1, 1] = 13
        with self.assertRaisesRegex(ValueError, "physical block"):
            prepare()

    def test_cpu_metadata_mirrors_avoid_scalar_gpu_readback(self):
        args = self.inputs([129, 7])
        host = dict(
            host_cu_seqlens=args[1].cpu(),
            host_kv_table=args[7].cpu(),
            host_state_table=args[9].cpu(),
        )
        with patch.object(
            torch.Tensor, "item", side_effect=AssertionError("GPU readback")
        ):
            result = write_zero_prefix_prefill(
                *args, page_size=128, norm_eps=1e-6, **host
            )
        self.assertIsNotNone(result)
        restore_indexer_cache(result["undo"])

        host["host_state_table"][0, 0] = 0
        with self.assertRaises(ValueError):
            write_zero_prefix_prefill(*args, page_size=128, norm_eps=1e-6, **host)
        host["host_state_table"][0, 0] = host["host_state_table"][1, 0]
        self.assertIsNone(
            write_zero_prefix_prefill(*args, page_size=128, norm_eps=1e-6, **host)
        )

    def test_host_staging_with_cuda_as_default_device(self):
        args = self.inputs([129, 17])
        expected = self.fused(args)
        expected_kv, expected_state = args[6].clone(), args[8].clone()
        restore_indexer_cache(expected["undo"])
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.device("cuda"):
            actual = self.fused(args)
        stream.synchronize()
        torch.testing.assert_close(args[6], expected_kv, rtol=0, atol=0)
        torch.testing.assert_close(args[8], expected_state, rtol=0, atol=0)
        restore_indexer_cache(actual["undo"])

    def test_emitted_selection_keys_match_old_preparation_and_preserve_cache(self):
        for lengths in ([1, 3], [4, 7, 129, 257], [4096, 131], [12288]):
            args = self.inputs(lengths)
            old = self.fused(args)
            legacy_kv, legacy_state = args[6].clone(), args[8].clone()
            restore_indexer_cache(old["undo"])
            result = write_zero_prefix_prefill(
                *args, page_size=128, norm_eps=1e-6, emit_dense_keys=True
            )
            torch.testing.assert_close(args[6], legacy_kv, rtol=0, atol=0)
            torch.testing.assert_close(args[8], legacy_state, rtol=0, atol=0)
            offset = 0
            for request, length in enumerate(lengths):
                groups = length // 4
                if groups:
                    raw = args[0][offset : offset + groups * 4].reshape(groups, 4, 128)
                    pooled = raw.mean(1).float()
                    normalized = (
                        pooled
                        * torch.rsqrt(pooled.square().mean(-1, keepdim=True) + 1e-6)
                        * (1 + args[5].float())
                    ).bfloat16()
                    cos, sin = (
                        args[3][request, : groups * 4 : 4],
                        args[4][request, : groups * 4 : 4],
                    )
                    rotary = normalized[:, :64]
                    partner = torch.cat((-rotary[:, 32:], rotary[:, :32]), -1)
                    expected = torch.cat(
                        (rotary * cos + partner * sin, normalized[:, 64:]), -1
                    )
                    torch.testing.assert_close(
                        result["block_keys"][request, :groups], expected, rtol=0, atol=0
                    )
                offset += length
            restore_indexer_cache(result["undo"])

    def test_ragged_long_prefill_cache_metadata_and_rollback(self):
        for lengths in ([1, 3], [4, 7, 127, 128, 129, 257], [4096, 131]):
            with self.subTest(lengths=lengths):
                args = self.inputs(lengths)
                before_kv, before_state = args[6].clone(), args[8].clone()
                ref_args = list(args)
                ref_args[6], ref_args[8] = before_kv.clone(), before_state.clone()
                reference = self.reference(ref_args)
                result = self.fused(args)
                self.assertIsNotNone(result)
                torch.testing.assert_close(args[8], ref_args[8], atol=0, rtol=0)
                torch.testing.assert_close(
                    args[6], ref_args[6], atol=0.015625, rtol=0.008
                )
                for key in ("state_slots", "kv_slots", "completed"):
                    torch.testing.assert_close(
                        result[key], reference[key], atol=0, rtol=0
                    )
                for key in ("num_state_writes", "num_kv_writes"):
                    self.assertEqual(result[key], reference[key])
                restore_indexer_cache(result["undo"])
                torch.testing.assert_close(args[6], before_kv, atol=0, rtol=0)
                torch.testing.assert_close(args[8], before_state, atol=0, rtol=0)

    def test_invalid_cu_or_required_page_fails_before_either_pool_mutates(self):
        for case in ("cu", "state_missing", "state_oob", "kv_missing", "kv_oob"):
            with self.subTest(case=case):
                args = list(self.inputs([129, 7]))
                before_kv, before_state = args[6].clone(), args[8].clone()
                if case == "cu":
                    args[1][1] = 128
                else:
                    table = args[9] if case.startswith("state") else args[7]
                    pool = args[8] if case.startswith("state") else args[6]
                    table[0, 0] = pool.shape[0] if case.endswith("oob") else 0
                with self.assertRaises(ValueError):
                    self.fused(args)
                torch.testing.assert_close(args[6], before_kv, atol=0, rtol=0)
                torch.testing.assert_close(args[8], before_state, atol=0, rtol=0)

    def test_full_context_grid_and_undo(self):
        args = self.inputs([262144, 129])
        before_kv, before_state = args[6].clone(), args[8].clone()
        result = self.fused(args)
        self.assertIsNotNone(result)
        self.assertEqual(result["num_kv_writes"], 262144 // 4 + 129 // 4)
        # The final compressed key is checked independently of the writer.
        raw, _, _, cos, sin, gamma, kv, table, state, state_table = args
        pooled = raw[262140:262144].float().mean(0).bfloat16()
        norm = (
            pooled.float()
            * torch.rsqrt(pooled.float().square().mean() + 1e-6)
            * (1 + gamma.float())
        ).bfloat16()
        partner = torch.cat((-norm[32:64], norm[:32]))
        expected = norm.clone()
        expected[:64] = (norm[:64].float() * cos[0, 262140].float()).bfloat16() + (
            partner.float() * sin[0, 262140].float()
        ).bfloat16()
        torch.testing.assert_close(
            kv[table[0, -1], 31], expected, atol=0.015625, rtol=0.008
        )
        torch.testing.assert_close(
            state[state_table[0, -1]], raw[262136:262144].float(), atol=0, rtol=0
        )
        restore_indexer_cache(result["undo"])
        torch.testing.assert_close(kv, before_kv, atol=0, rtol=0)
        torch.testing.assert_close(state, before_state, atol=0, rtol=0)

    def test_joint_qk_projection_strided_keys_and_float_norm_weight(self):
        args = list(self.inputs([257, 7]))
        projection = torch.randn(
            sum(args[2]), 5 * 128, device="cuda", dtype=torch.bfloat16
        )
        args[0] = projection[:, -128:]
        args[5] = args[5].float()
        self.assertFalse(args[0].is_contiguous())
        ref_args = list(args)
        ref_args[6], ref_args[8] = args[6].clone(), args[8].clone()
        reference = self.reference(ref_args)
        result = self.fused(args)
        self.assertIsNotNone(result)
        torch.testing.assert_close(args[8], ref_args[8], atol=0, rtol=0)
        torch.testing.assert_close(args[6], ref_args[6], atol=0.015625, rtol=0.008)
        for key in ("state_slots", "kv_slots", "completed"):
            torch.testing.assert_close(result[key], reference[key], atol=0, rtol=0)

    def test_unused_tail_pages_are_ignored_and_shared_pages_fall_back(self):
        args = list(self.inputs([257, 7]))
        args[7][1, 1:] = -1
        args[9][1, 1:] = args[8].shape[0] + 123
        self.assertIsNotNone(self.fused(args))
        for table_idx in (7, 9):
            args = list(self.inputs([128, 128]))
            args[table_idx][1, 0] = args[table_idx][0, 0]
            before_kv, before_state = args[6].clone(), args[8].clone()
            self.assertIsNone(self.fused(args))
            torch.testing.assert_close(args[6], before_kv, atol=0, rtol=0)
            torch.testing.assert_close(args[8], before_state, atol=0, rtol=0)

    def test_write_failure_restores_both_snapshots(self):
        args = self.inputs([129, 7])
        before_kv, before_state = args[6].clone(), args[8].clone()
        with patch(
            "rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_prefill._kv_write"
        ) as kernel:
            kernel.__getitem__.return_value.side_effect = RuntimeError(
                "injected KV launch failure"
            )
            with self.assertRaisesRegex(RuntimeError, "injected KV launch failure"):
                self.fused(args)
        torch.testing.assert_close(args[6], before_kv, atol=0, rtol=0)
        torch.testing.assert_close(args[8], before_state, atol=0, rtol=0)

    def test_partial_state_seals_correctly_on_next_decode(self):
        args = list(self.inputs([7]))
        ref_args = list(args)
        ref_args[6], ref_args[8] = args[6].clone(), args[8].clone()
        self.reference(ref_args)
        self.fused(args)
        tail = torch.randn(1, 128, device="cuda", dtype=torch.bfloat16)
        cu = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        start = torch.tensor([7], device="cuda", dtype=torch.int32)
        for x in (args, ref_args):
            x[3] = torch.cat((x[3], x[3][:, -1:]), dim=1)
            x[4] = torch.cat((x[4], x[4][:, -1:]), dim=1)
            write_indexer_cache(
                tail,
                cu,
                start,
                x[3],
                x[4],
                x[5],
                x[6],
                x[7],
                x[8],
                x[9],
                ratio=4,
                kv_tokens_per_block=128,
                state_tokens_per_block=128,
            )
        torch.testing.assert_close(args[8], ref_args[8], atol=0, rtol=0)
        torch.testing.assert_close(args[6], ref_args[6], atol=0.015625, rtol=0.008)


if __name__ == "__main__":
    unittest.main()
