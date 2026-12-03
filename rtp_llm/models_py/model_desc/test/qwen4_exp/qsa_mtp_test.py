import math
import weakref
from dataclasses import replace
from unittest import TestCase, main, skipUnless
from unittest.mock import patch

import torch

from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_context import (
    Qwen4ExpQSARuntimeContext,
)
from rtp_llm.models_py.model_desc.test.qwen4_exp.qsa_fixtures import QSARuntimeFixture
from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer import build_qsa_rope


class Qwen4ExpQSAMtpTest(QSARuntimeFixture, TestCase):
    @skipUnless(torch.cuda.is_available(), "CUDA is required for QSA page checks")
    def test_prefill_alias_verdict_is_scoped_to_live_tables_and_layout(self):
        from types import SimpleNamespace

        from rtp_llm.models_py.model_desc.qwen4_exp_runtime import qsa_geometry
        from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_compressor import (
            AlignedPrefillWritePlan,
        )
        from rtp_llm.models_py.modules.qwen4_exp.qsa.validation import DeviceChecks

        state = torch.tensor([3, 4], device="cuda", dtype=torch.int32)
        kv = torch.tensor([5, 6], device="cuda", dtype=torch.int32)
        context = SimpleNamespace(metadata_cache={})
        layout = object()

        def check(layout, *, readonly=True, invalid=False):
            checks = DeviceChecks()
            checks.prefill_metadata_readonly = readonly
            if invalid:
                checks.add(kv.new_tensor(True), "invalid layer position")
            plan = AlignedPrefillWritePlan(layout, state.clone(), kv.clone())
            return qsa_geometry._check_aligned_prefill_pages(
                context, checks, plan, (state, kv), None
            )

        with patch.object(
            qsa_geometry, "_has_aliased_pages", wraps=qsa_geometry._has_aliased_pages
        ) as sort_pages:
            self.assertFalse(check(layout))
            self.assertFalse(check(layout))
            with self.assertRaisesRegex(RuntimeError, "invalid layer position"):
                check(layout, invalid=True)
            self.assertEqual(sort_pages.call_count, 2)
            kv[1] = kv[0]
            self.assertTrue(check(layout))
            self.assertTrue(check(layout))
            self.assertEqual(sort_pages.call_count, 4)
            self.assertTrue(check(object()))
            self.assertTrue(check(layout, readonly=False))
            self.assertEqual(sort_pages.call_count, 8)

    @skipUnless(torch.cuda.is_available(), "CUDA is required for QSA MRoPE")
    def test_eager_prefill_mrope_shares_queries_but_reads_layer_history(self):
        from types import SimpleNamespace

        from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import INDEXER_ROPE_POS_TAG
        from rtp_llm.models_py.kernels.cuda.qsa.position_state import (
            group_position_rope,
        )
        from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_position_state import (
            QSAPositionState,
        )

        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("eager fused MRoPE requires SM120")
        device = torch.device("cuda")
        config = self.rope_config
        config.dim, config.mrope_dim1, config.mrope_dim2, config.mrope_dim3 = (
            64,
            12,
            10,
            10,
        )
        coords = torch.arange(21, device=device, dtype=torch.int32).reshape(7, 3) * 127
        inputs = self._inputs(
            prefix_lengths_device=torch.tensor([126], device=device, dtype=torch.int32),
            cu_seqlens_device=torch.tensor([0, 7], device=device, dtype=torch.int32),
            combo_position_ids=coords.reshape(-1),
        )
        table = torch.tensor([[1, 2]], device=device, dtype=torch.int32)
        pool = torch.zeros(3, 24, device=device, dtype=torch.int32)
        ctx = SimpleNamespace(
            main_inputs=inputs,
            position_state_inputs=self._inputs(state_table=table),
            position_state_cache=SimpleNamespace(
                tag=INDEXER_ROPE_POS_TAG, seq_size_per_block=128, kv_cache_base=pool
            ),
            metadata_cache={},
        )

        def reference(positions):
            return build_qsa_rope(
                positions.reshape(-1),
                config,
                token_count=7,
                dtype=torch.bfloat16,
                device=device,
            )

        for layer in (1, 2):
            ctx.position_state_cache.kv_cache_base = pool + layer * 301
            state = QSAPositionState(ctx, 4)
            args = state.group_rope_inputs(config, eager_prefill=True)
            query = state.target_query_rope(config, args[4])
            self.assertIs(query, state.target_query_rope(config, args[4]))
            expected = torch.stack(
                [torch.full_like(coords[0], layer * 301)] * 2
                + [coords[2]] * 4
                + [coords[6]]
            )
            for got, ref in zip(
                (*query, *group_position_rope(*args)),
                (*reference(coords), *reference(expected)),
            ):
                self.assertTrue(torch.equal(got, ref))

    @skipUnless(torch.cuda.is_available(), "CUDA is required for QSA prefix metadata")
    def test_prefix_rows_and_live_page_validation(self):
        from types import SimpleNamespace

        from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_geometry import (
            _validate_incremental_pages,
        )
        from rtp_llm.models_py.model_desc.qwen4_exp_runtime.step_metadata import (
            cached_prefill_geometry,
        )
        from rtp_llm.models_py.modules.qwen4_exp.qsa.validation import DeviceChecks

        device = torch.device("cuda")
        lengths, prefixes, ends = [3, 6], [0, 128], [3, 134]
        ctx = SimpleNamespace(
            metadata_cache={},
            main_inputs=self._inputs(
                input_lengths=torch.tensor(lengths, dtype=torch.int32),
                prefix_lengths=torch.tensor(prefixes, dtype=torch.int32),
            ),
        )
        meta = cached_prefill_geometry(ctx, lengths, prefixes, 4, device)
        p, cu, kv_cu = meta.prefixes, meta.cu_seqlens, meta.cu_kv_seqlens
        logical, visible, compressed = (
            meta.logical_positions,
            meta.visible_lengths,
            meta.compressed_lengths,
        )
        self.assertEqual(logical.tolist(), [0, 1, 2, 128, 129, 130, 131, 132, 133])
        self.assertEqual(visible.tolist(), [[1, 2, 3, 0, 0, 0], list(range(129, 135))])
        self.assertTrue(torch.equal(compressed, visible // 4))
        self.assertIs(meta, cached_prefill_geometry(ctx, lengths, prefixes, 4, device))
        table = torch.tensor([[0, 0], [1, 2]], dtype=torch.int32, device=device)
        state = torch.tensor([[1, 0], [0, 2]], dtype=torch.int32, device=device)

        # A local draft partition can differ from total KV length, but must be monotone.
        def validate(actual=cu, kv_actual=kv_cu, local=False):
            checks = DeviceChecks()
            _validate_incremental_pages(
                checks,
                actual,
                kv_actual,
                cu,
                kv_cu,
                p,
                prefixes,
                ends,
                table,
                state,
                3,
                3,
                128,
                128,
                4,
                local,
            )
            checks.verify()

        validate()
        validate(kv_actual=cu, local=True)
        with self.assertRaisesRegex(RuntimeError, "cu_kv_seqlens"):
            validate(kv_actual=cu)
        with self.assertRaisesRegex(RuntimeError, "local cu_kv_seqlens"):
            validate(kv_actual=cu.flip((0,)), local=True)
        with self.assertRaisesRegex(RuntimeError, "cu_seqlens"):
            validate(actual=cu + 1)
        table[1, 0] = 0
        with self.assertRaisesRegex(RuntimeError, "indexer_kv.*physical block"):
            validate()
        table[1, 0] = 1
        state[1, 1] = 3
        with self.assertRaisesRegex(RuntimeError, "indexer_state.*physical block"):
            validate()

    @skipUnless(torch.cuda.is_available(), "CUDA is required for the draft writer")
    def test_b16_draft_writer_and_undo_match_stepwise_writer(self):
        from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_compressor import (
            restore_indexer_cache,
        )
        from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_decode import (
            write_draft_window_with_undo_,
        )

        device = torch.device("cuda")
        lengths = torch.arange(16, dtype=torch.int32, device=device) % 5
        prefixes = 125 + torch.arange(16, dtype=torch.int32, device=device) % 4
        cu = torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)))
        table = torch.arange(1, 33, dtype=torch.int32, device=device).view(16, 2)
        raw = torch.randn(64, 160, dtype=torch.bfloat16, device=device)[:, :128]
        cos, sin, gamma = [
            torch.randn(shape, dtype=raw.dtype, device=device)
            for shape in ((64, 64), (64, 64), (128,))
        ]
        kv = torch.randn(33, 32, 128, dtype=raw.dtype, device=device)
        state = torch.randn(33, 8, 128, device=device)

        def run(cosine=cos, sine=sin):
            k, s = kv.clone(), state.clone()
            undo = write_draft_window_with_undo_(
                raw,
                cu,
                prefixes,
                lengths,
                cosine,
                sine,
                gamma,
                k,
                table,
                s,
                table,
                norm_eps=1e-6,
            )
            return k, s, undo

        with patch(
            "rtp_llm.models_py.modules.qwen4_exp.qsa.draft_writer.try_write_draft_window",
            return_value=None,
        ):
            ref_k, ref_s, _ = run()
        actual_k, actual_s, undo = run()
        self.assertTrue(torch.equal(actual_k, ref_k))
        self.assertTrue(torch.equal(actual_s, ref_s))
        restore_indexer_cache(undo)
        self.assertTrue(torch.equal(actual_k, kv))
        self.assertTrue(torch.equal(actual_s, state))
        # Draft windows can also arrive with strided RoPE coefficients.
        strided_cos = torch.stack((sin, cos), dim=-1)[:, :, 1]
        strided_sin = torch.stack((cos, sin), dim=-1)[:, :, 1]
        got_k, got_s, _ = run(strided_cos, strided_sin)
        self.assertTrue(torch.equal(got_k, ref_k))
        self.assertTrue(torch.equal(got_s, ref_s))

    @skipUnless(torch.cuda.is_available(), "CUDA is required for target verification")
    def test_target_metadata_cache_respects_input_ownership_and_graph_replay(self):
        self.kv_base = self.kv_base.cuda()
        self.state_base = self.state_base.cuda()
        self.indexer.k_norm_gamma = self.indexer.k_norm_gamma.cuda()
        context = self._target_verify_context()
        shared = {}
        object.__setattr__(context, "metadata_cache", shared)
        indexer = self._decode_indexer()

        def plan():
            return context._target_verify_geometry(
                indexer=indexer, token_count=4, device=self.kv_base.device
            )

        # All sparse layers share this forward's immutable length snapshot.
        eager = plan()
        self.assertIs(plan().visible_lengths, eager.visible_lengths)
        shared.clear()  # A new eager invocation owns a fresh metadata dictionary.
        self.assertIsNot(plan().visible_lengths, eager.visible_lengths)
        inputs = context.main_inputs
        host_prefix = inputs.prefix_lengths.cpu()
        host_length = inputs.input_lengths.cpu()
        for group in (inputs, context.indexer_kv_inputs, context.indexer_state_inputs):
            group.is_cuda_graph = group.is_s_padded = True
            group.input_lengths = host_length
            group.prefix_lengths = host_prefix
        prefix = host_prefix.cuda()
        inputs.prefix_lengths_device = prefix.view_as(prefix)
        captured_prefix = weakref.ref(inputs.prefix_lengths_device)
        first = plan()
        inputs.prefix_lengths_device = prefix.view_as(prefix)
        self.assertIs(plan().visible_lengths, first.visible_lengths)
        del first
        self.assertIsNotNone(captured_prefix())

        # Equal-valued distinct buffers can vary independently after capture.
        prefix2 = prefix.clone()
        shared.clear()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            inputs.prefix_lengths_device = prefix
            a = plan().visible_lengths
            inputs.prefix_lengths_device = prefix2
            b = plan().visible_lengths
        table = context.indexer_kv_inputs.kv_cache_kernel_block_id_device
        state = context.indexer_state_inputs.kv_cache_block_id_device
        for p, q, active in ((1, 4, True), (5, 2, False), (3, 6, True)):
            prefix.fill_(p)
            prefix2.fill_(q)
            table.fill_(3 if active else 0)
            state.zero_()
            graph.replay()
            offsets = torch.arange(1, 5, dtype=torch.int32, device="cuda")[None, :]
            for actual, expected in ((a, p), (b, q)):
                torch.testing.assert_close(
                    actual, (offsets + expected) * int(active), rtol=0, atol=0
                )

    @skipUnless(torch.cuda.is_available(), "CUDA is required for target verification")
    def test_eager_fake_target_verify_preserves_reserved_pages_and_returns_padding(
        self,
    ):
        for head_dim in (4, 128):
            for query_len in (1, 4):
                with self.subTest(head_dim=head_dim, query_len=query_len):
                    self.D = head_dim
                    self.KV_TOKENS_PER_BLOCK = self.STATE_TOKENS_PER_BLOCK = 128
                    self.kv_base = torch.randn(
                        7, 32 * head_dim, device="cuda", dtype=torch.bfloat16
                    ).view(torch.uint8)
                    self.state_base = torch.randn(8, 8 * head_dim, device="cuda")
                    self.indexer.k_norm_gamma = torch.randn(
                        head_dim, device="cuda"
                    ).bfloat16()
                    if head_dim == 128:
                        self.rope_config.dim = 64
                        self.rope_config.mrope_dim1 = 12
                        self.rope_config.mrope_dim2 = self.rope_config.mrope_dim3 = 10
                    context = self._target_verify_context(
                        q_len=query_len, committed_length=1
                    )
                    for inputs in (
                        context.main_inputs,
                        context.indexer_kv_inputs,
                        context.indexer_state_inputs,
                    ):
                        inputs.is_s_padded = True
                    context.indexer_kv_inputs.kv_cache_kernel_block_id_device.zero_()
                    context.indexer_state_inputs.kv_cache_block_id_device.zero_()
                    before = self.kv_base.clone(), self.state_base.clone()
                    selected = context.select_target_verify_tokens(
                        torch.randn(
                            query_len, 2, head_dim, device="cuda", dtype=torch.bfloat16
                        ),
                        torch.randn(
                            query_len, head_dim, device="cuda", dtype=torch.bfloat16
                        ),
                        indexer=self._decode_indexer(),
                        rope_config=self.rope_config,
                    )
                    self.assertTrue(bool((selected == -1).all()))
                    torch.testing.assert_close(self.kv_base, before[0], rtol=0, atol=0)
                    torch.testing.assert_close(
                        self.state_base, before[1], rtol=0, atol=0
                    )
                    context.rollback_side_cache()
                    torch.testing.assert_close(self.kv_base, before[0], rtol=0, atol=0)
                    torch.testing.assert_close(
                        self.state_base, before[1], rtol=0, atol=0
                    )

    @skipUnless(torch.cuda.is_available(), "CUDA is required for target preflight")
    def test_eager_target_padding_keeps_one_sided_missing_and_partial_pages_strict(
        self,
    ):
        self.kv_base = self.kv_base.cuda()
        self.state_base = self.state_base.cuda()
        self.indexer.k_norm_gamma = self.indexer.k_norm_gamma.cuda()
        for bad_region in ("kv", "state", "state_tail"):
            with self.subTest(bad_region=bad_region):
                context = self._target_verify_context(q_len=4, committed_length=7)
                for inputs in (
                    context.main_inputs,
                    context.indexer_kv_inputs,
                    context.indexer_state_inputs,
                ):
                    inputs.is_s_padded = True
                if bad_region == "kv":
                    context.indexer_kv_inputs.kv_cache_kernel_block_id_device.zero_()
                elif bad_region == "state":
                    context.indexer_state_inputs.kv_cache_block_id_device.zero_()
                else:
                    context.indexer_state_inputs.kv_cache_block_id_device[0, 1] = 0
                before = self.kv_base.clone(), self.state_base.clone()
                with self.assertRaisesRegex(RuntimeError, "unallocated"):
                    context._target_verify_geometry(
                        indexer=self._decode_indexer(),
                        token_count=4,
                        device=self.kv_base.device,
                    )
                self.assertIsNone(context._side_cache_undo)
                torch.testing.assert_close(self.kv_base, before[0], rtol=0, atol=0)
                torch.testing.assert_close(self.state_base, before[1], rtol=0, atol=0)

    def test_target_verify_wider_than_one_compression_group_is_rejected(self):
        q_len = self.RATIO + 1
        raw_keys = torch.randn(q_len, self.D, dtype=torch.bfloat16)
        q = torch.randn(q_len, 2, self.D, dtype=torch.bfloat16)
        self.kv_base.random_(0, 256)
        self.state_base.normal_()
        kv_before = self.kv_base.clone()
        state_before = self.state_base.clone()
        context = self._target_verify_context(q_len=q_len)
        indexer = self._decode_indexer()

        with patch(
            "rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_context.write_indexer_cache"
        ) as writer:
            with self.assertRaisesRegex(RuntimeError, "gamma\\+1=.*<= compress_ratio"):
                context.select_target_verify_tokens(
                    q,
                    raw_keys,
                    indexer=indexer,
                    rope_config=self.rope_config,
                )

        writer.assert_not_called()
        torch.testing.assert_close(self.kv_base, kv_before)
        torch.testing.assert_close(self.state_base, state_before)

    @skipUnless(torch.cuda.is_available(), "CUDA is required for target preflight")
    def test_target_verify_state_table_does_not_wrap_past_its_absolute_width(self):
        self.kv_base = self.kv_base.cuda()
        self.state_base = self.state_base.cuda()
        self.indexer.k_norm_gamma = self.indexer.k_norm_gamma.cuda()
        self.kv_base.random_(0, 256)
        self.state_base.normal_()
        kv_before = self.kv_base.clone()
        state_before = self.state_base.clone()
        context = self._target_verify_context(q_len=1, committed_length=8)
        context.indexer_state_inputs.kv_cache_block_id_device = torch.tensor(
            [[6]], dtype=torch.int32, device=self.state_base.device
        )
        raw_keys = torch.randn(
            1, self.D, dtype=torch.bfloat16, device=self.kv_base.device
        )
        q = torch.randn(1, 2, self.D, dtype=torch.bfloat16, device=self.kv_base.device)

        with patch(
            "rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_context.write_indexer_cache"
        ) as writer:
            with self.assertRaisesRegex(RuntimeError, "does not cover"):
                context.select_target_verify_tokens(
                    q,
                    raw_keys,
                    indexer=self._decode_indexer(),
                    rope_config=self.rope_config,
                )

        writer.assert_not_called()
        self.assertTrue(torch.equal(self.kv_base, kv_before))
        self.assertTrue(torch.equal(self.state_base, state_before))

    @skipUnless(torch.cuda.is_available(), "CUDA is required for paged scoring")
    def test_target_verify_uses_prefix_for_every_query_row(self):
        self.kv_base = self.kv_base.cuda()
        self.state_base = self.state_base.cuda()
        self.indexer.k_norm_gamma = self.indexer.k_norm_gamma.cuda()
        q_len = self.RATIO
        committed = 7
        context = self._target_verify_context(q_len=q_len, committed_length=committed)
        indexer = self._decode_indexer()
        raw_keys = torch.randn(
            q_len, self.D, dtype=torch.bfloat16, device=self.kv_base.device
        )
        q = torch.randn(
            q_len, 2, self.D, dtype=torch.bfloat16, device=self.kv_base.device
        )
        observed = {}

        def _score(
            q,
            weight,
            pool,
            table,
            lengths,
            *,
            block_size,
            max_ctx_len,
            validate_block_table,
        ):
            self.assertFalse(validate_block_table)
            observed.update(q=q, lengths=lengths, max_ctx_len=max_ctx_len)
            return torch.tensor(
                [[0.25, 3.0]] * q_len,
                dtype=torch.float32,
                device=q.device,
            )

        with patch(
            "rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score."
            "qsa_paged_indexer_score",
            side_effect=_score,
        ):
            selected = context.select_target_verify_tokens(
                q,
                raw_keys,
                indexer=indexer,
                rope_config=self.rope_config,
            )

        self.assertEqual(observed["q"].shape, (1, q_len, 2, self.D))
        torch.testing.assert_close(
            observed["lengths"],
            torch.full(
                (1, q_len),
                2,
                dtype=torch.int32,
                device=observed["lengths"].device,
            ),
        )
        self.assertEqual(observed["max_ctx_len"], 2)
        for row in range(q_len):
            visible = committed + row + 1
            valid = selected[row][selected[row] >= 0]
            self.assertTrue(bool(torch.all(valid < visible)))
            tail = torch.arange(8, visible, dtype=torch.int32, device=selected.device)
            if tail.numel():
                self.assertTrue(
                    set(tail.tolist()).issubset(set(valid.tolist())),
                    msg=f"row={row}, selected={valid.tolist()}",
                )

        kv_pool = self.kv_base.view(torch.bfloat16).view(7, 2, self.D)
        state_pool = self.state_base.view(8, 2 * self.RATIO, self.D)
        self.assertGreater(int(torch.count_nonzero(kv_pool[3, 1])), 0)
        torch.testing.assert_close(state_pool[6, 7], raw_keys[0].float())
        torch.testing.assert_close(state_pool[7, 0], raw_keys[1].float())
        torch.testing.assert_close(state_pool[7, 2], raw_keys[3].float())

    @skipUnless(torch.cuda.is_available(), "CUDA is required for target preflight")
    def test_target_preflight_plan_is_consumed_once(self):
        self.kv_base = self.kv_base.cuda()
        self.state_base = self.state_base.cuda()
        self.indexer.k_norm_gamma = self.indexer.k_norm_gamma.cuda()
        q_len = self.RATIO
        context = self._target_verify_context(q_len=q_len, committed_length=7)
        indexer = self._decode_indexer()
        raw_keys = torch.randn(q_len, self.D, dtype=torch.bfloat16, device="cuda")
        q = torch.randn(q_len, 2, self.D, dtype=torch.bfloat16, device="cuda")
        original = Qwen4ExpQSARuntimeContext._target_verify_geometry
        with (
            patch.object(
                Qwen4ExpQSARuntimeContext,
                "_target_verify_geometry",
                autospec=True,
                side_effect=original,
            ) as geometry,
            patch(
                "rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score."
                "qsa_paged_indexer_score",
                return_value=torch.zeros(q_len, 2, device="cuda"),
            ),
        ):
            context.validate_before_projection(
                indexer=indexer, token_count=q_len, device=raw_keys.device
            )
            context.select_target_verify_tokens(
                q, raw_keys, indexer=indexer, rope_config=self.rope_config
            )
        self.assertEqual(geometry.call_count, 1)
        self.assertIsNone(context._target_verify_plan)

    @skipUnless(torch.cuda.is_available(), "CUDA is required for paged scoring")
    def test_target_verify_never_overwrites_the_committed_partial_group(self):
        self.indexer.k_norm_gamma = self.indexer.k_norm_gamma.cuda()
        device = self.indexer.k_norm_gamma.device
        q_len = self.RATIO

        def _score(
            q,
            weight,
            pool,
            table,
            lengths,
            *,
            block_size,
            max_ctx_len,
            validate_block_table,
        ):
            self.assertFalse(validate_block_table)
            return torch.zeros(
                q.shape[0] * q.shape[1],
                max_ctx_len,
                dtype=torch.float32,
                device=q.device,
            )

        for residue in range(self.RATIO):
            with self.subTest(prefix_residue=residue):
                committed = 2 * self.RATIO + residue
                self.kv_base = torch.zeros(
                    7,
                    2 * self.D * 2,
                    dtype=torch.uint8,
                    device=device,
                )
                self.state_base = torch.zeros(
                    8,
                    2 * self.RATIO * self.D,
                    dtype=torch.float32,
                    device=device,
                )
                state_pool = self.state_base.view(8, 2 * self.RATIO, self.D)
                committed_slots = []
                for position in range(committed - residue, committed):
                    logical_block = position // self.STATE_TOKENS_PER_BLOCK
                    self.assertLess(logical_block, 2)
                    physical_block = (6, 7)[logical_block]
                    offset = position % (2 * self.RATIO)
                    value = torch.full(
                        (self.D,),
                        float(position + 1),
                        dtype=torch.float32,
                        device=device,
                    )
                    state_pool[physical_block, offset].copy_(value)
                    committed_slots.append((physical_block, offset, value.clone()))

                context = self._target_verify_context(
                    q_len=q_len, committed_length=committed
                )
                raw_keys = torch.randn(
                    q_len, self.D, dtype=torch.bfloat16, device=device
                )
                q = torch.randn(q_len, 2, self.D, dtype=torch.bfloat16, device=device)
                with patch(
                    "rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score."
                    "qsa_paged_indexer_score",
                    side_effect=_score,
                ):
                    context.select_target_verify_tokens(
                        q,
                        raw_keys,
                        indexer=self._decode_indexer(),
                        rope_config=self.rope_config,
                    )

                for physical_block, offset, expected in committed_slots:
                    torch.testing.assert_close(
                        state_pool[physical_block, offset], expected
                    )

    @skipUnless(torch.cuda.is_available(), "CUDA is required for paged scoring")
    def test_draft_incremental_prefill_is_ragged_and_visibility_bounded(self):
        device = torch.device("cuda")
        indexer = self._decode_indexer()
        indexer.k_norm_gamma = indexer.k_norm_gamma.to(device)
        kv_base = torch.zeros(12, 2 * self.D * 2, dtype=torch.uint8, device=device)
        state_base = torch.zeros(
            12, 2 * self.RATIO * self.D, dtype=torch.float32, device=device
        )
        kv_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32, device=device)
        state_table = torch.tensor([[5, 6], [7, 8]], dtype=torch.int32, device=device)
        lengths = [1, self.RATIO]
        prefixes = [self.RATIO * 2 - 1, self.RATIO * 2 - 1]
        context = self._draft_incremental_context(
            kv_base,
            state_base,
            prefixes=prefixes,
            lengths=lengths,
            kv_table=kv_table,
            state_table=state_table,
        )
        token_count = sum(lengths)
        q = torch.randn(token_count, 2, self.D, dtype=torch.bfloat16, device=device)
        raw = torch.randn(token_count, self.D, dtype=torch.bfloat16, device=device)
        observed = []

        def _score(
            q,
            weight,
            pool,
            table,
            lengths,
            *,
            block_size,
            max_ctx_len,
            validate_block_table,
        ):
            observed.append((q.shape, lengths.clone(), table.clone(), max_ctx_len))
            self.assertFalse(validate_block_table)
            rows = q.shape[0] * q.shape[1]
            return torch.arange(
                rows * max_ctx_len, dtype=torch.float32, device=device
            ).view(rows, max_ctx_len)

        with patch(
            "rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score."
            "qsa_paged_indexer_score",
            side_effect=_score,
        ):
            selected = context.select_draft_incremental_prefill_tokens(
                q,
                raw,
                indexer=indexer,
                rope_config=self._base_rope_config(3),
            )

        self.assertEqual(selected.shape, (token_count, 8 + self.RATIO - 1))
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0][0], (2, self.RATIO, 2, self.D))
        torch.testing.assert_close(
            observed[0][1],
            torch.tensor(
                [[2, 0, 0, 0], [2, 2, 2, 2]], dtype=torch.int32, device=device
            ),
        )
        visible_lengths = [8, 8, 9, 10, 11]
        for row, visible in enumerate(visible_lengths):
            valid = selected[row][selected[row] >= 0]
            self.assertTrue(bool(torch.all(valid < visible)))

        kv_pool = kv_base.view(torch.bfloat16).view(12, 2, self.D)
        state_pool = state_base.view(12, 2 * self.RATIO, self.D)
        self.assertGreater(int(torch.count_nonzero(kv_pool[1, 1])), 0)
        self.assertGreater(int(torch.count_nonzero(kv_pool[3, 1])), 0)
        torch.testing.assert_close(state_pool[5, 7], raw[0].float())
        torch.testing.assert_close(state_pool[7, 7], raw[1].float())
        torch.testing.assert_close(state_pool[8, 0], raw[2].float())
        torch.testing.assert_close(state_pool[8, 2], raw[4].float())

    @skipUnless(torch.cuda.is_available(), "CUDA is required for the draft writer")
    def test_short_draft_writer_matches_reference_and_rolls_back(self):
        device = torch.device("cuda")
        self.D = 128
        self.KV_TOKENS_PER_BLOCK = 128
        self.STATE_TOKENS_PER_BLOCK = 128
        self.indexer.k_norm_gamma = (torch.randn(128, device=device) * 0.1).bfloat16()
        indexer = self._decode_indexer()
        rope = self._base_rope_config(3)
        rope.dim = 64
        kv_initial = torch.zeros(12, 32 * 128 * 2, dtype=torch.uint8, device=device)
        state_initial = torch.randn(12, 8 * 128, dtype=torch.float32, device=device)
        kv_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32, device=device)
        state_table = torch.tensor([[5, 6], [7, 8]], dtype=torch.int32, device=device)
        for prefixes, lengths in (
            ([5, 127], [4, 4]),
            ([7, 127], [1, 4]),
            ([127, 5], [3, 2]),
        ):
            with self.subTest(prefixes=prefixes, lengths=lengths):
                q = torch.randn(
                    sum(lengths), 2, 128, dtype=torch.bfloat16, device=device
                )
                raw = torch.randn(
                    sum(lengths), 128, dtype=torch.bfloat16, device=device
                )

                def run(fused):
                    kv = kv_initial.clone()
                    state = state_initial.clone()
                    context = self._draft_incremental_context(
                        kv,
                        state,
                        prefixes=prefixes,
                        lengths=lengths,
                        kv_table=kv_table,
                        state_table=state_table,
                    )

                    def score(
                        q, weight, pool, table, lengths, *, max_ctx_len, **kwargs
                    ):
                        return torch.zeros(
                            q.shape[0] * q.shape[1],
                            max_ctx_len,
                            dtype=torch.float32,
                            device=device,
                        )

                    with patch(
                        "rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score."
                        "qsa_paged_indexer_score",
                        side_effect=score,
                    ):
                        selected = context.select_draft_incremental_prefill_tokens(
                            q, raw, indexer=indexer, rope_config=rope
                        )
                    return context, selected, kv, state

                reference, selected_ref, kv_ref, state_ref = run(False)
                candidate, selected, kv, state = run(True)
                torch.testing.assert_close(selected, selected_ref, rtol=0, atol=0)
                torch.testing.assert_close(state, state_ref, rtol=0, atol=0)
                torch.testing.assert_close(
                    kv.view(torch.bfloat16),
                    kv_ref.view(torch.bfloat16),
                    rtol=0.01,
                    atol=0.016,
                )
                candidate.rollback_side_cache()
                torch.testing.assert_close(kv, kv_initial, rtol=0, atol=0)
                torch.testing.assert_close(state, state_initial, rtol=0, atol=0)
                reference.finalize_side_cache()

    def test_draft_incremental_prefill_rejects_before_side_writer(self):
        q = torch.randn(1, 2, self.D, dtype=torch.bfloat16)
        raw = torch.randn(1, self.D, dtype=torch.bfloat16)
        cases = (
            (
                "explicit MTP draft",
                RuntimeError,
                self._draft_incremental_context(
                    self.kv_base,
                    self.state_base,
                    prefixes=[7],
                    lengths=[1],
                    is_mtp_draft=False,
                ),
                q,
                raw,
            ),
            (
                r"max\(input_lengths\).*<= compress_ratio",
                RuntimeError,
                self._draft_incremental_context(
                    self.kv_base,
                    self.state_base,
                    prefixes=[7],
                    lengths=[self.RATIO + 1],
                ),
                torch.randn(self.RATIO + 1, 2, self.D, dtype=torch.bfloat16),
                torch.randn(self.RATIO + 1, self.D, dtype=torch.bfloat16),
            ),
            (
                "logical cache positions",
                ValueError,
                self._draft_incremental_context(
                    self.kv_base,
                    self.state_base,
                    prefixes=[7],
                    lengths=[1],
                    position_overrides=[8],
                ),
                q,
                raw,
            ),
            (
                "unallocated",
                RuntimeError,
                self._draft_incremental_context(
                    self.kv_base,
                    self.state_base,
                    prefixes=[7],
                    lengths=[1],
                    state_table=torch.tensor([[0]], dtype=torch.int32),
                ),
                q,
                raw,
            ),
        )
        for expected, error_type, context, case_q, case_raw in cases:
            with (
                self.subTest(expected=expected),
                patch(
                    "rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_context."
                    "write_indexer_cache"
                ) as writer,
            ):
                kv_before = context.indexer_kv_cache.kv_cache_base.clone()
                state_before = context.indexer_state_cache.kv_cache_base.clone()
                with self.assertRaisesRegex(error_type, expected):
                    context.select_draft_incremental_prefill_tokens(
                        case_q,
                        case_raw,
                        indexer=self._decode_indexer(),
                        rope_config=self._base_rope_config(3),
                    )
                writer.assert_not_called()
                self.assertTrue(
                    torch.equal(context.indexer_kv_cache.kv_cache_base, kv_before)
                )
                self.assertTrue(
                    torch.equal(context.indexer_state_cache.kv_cache_base, state_before)
                )

    @skipUnless(torch.cuda.is_available(), "CUDA is required for paged scoring")
    def test_draft_incremental_prefill_accepted_continuation_completes_groups(self):
        device = torch.device("cuda")
        self.indexer.k_norm_gamma = self.indexer.k_norm_gamma.to(device)
        indexer = self._decode_indexer()
        kv_base = torch.zeros(8, 2 * self.D * 2, dtype=torch.uint8, device=device)
        state_base = torch.zeros(
            8, 2 * self.RATIO * self.D, dtype=torch.float32, device=device
        )
        kv_table = torch.tensor([[1, 2, 3]], dtype=torch.int32, device=device)
        state_table = torch.tensor([[4, 5, 6]], dtype=torch.int32, device=device)
        raw = torch.randn(8, self.D, dtype=torch.bfloat16, device=device)
        state_pool = state_base.view(8, 2 * self.RATIO, self.D)
        state_pool[4, :3].copy_(raw[:3].float())

        def _score(
            q,
            weight,
            pool,
            table,
            lengths,
            *,
            block_size,
            max_ctx_len,
            validate_block_table,
        ):
            self.assertFalse(validate_block_table)
            return torch.zeros(
                q.shape[0] * q.shape[1], max_ctx_len, dtype=torch.float32, device=device
            )

        with patch(
            "rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score."
            "qsa_paged_indexer_score",
            side_effect=_score,
        ):
            first = self._draft_incremental_context(
                kv_base,
                state_base,
                prefixes=[3],
                lengths=[2],
                kv_table=kv_table,
                state_table=state_table,
            ).select_draft_incremental_prefill_tokens(
                torch.randn(2, 2, self.D, dtype=torch.bfloat16, device=device),
                raw[3:5],
                indexer=indexer,
                rope_config=self._base_rope_config(3),
            )
            second = self._draft_incremental_context(
                kv_base,
                state_base,
                prefixes=[5],
                lengths=[3],
                kv_table=kv_table,
                state_table=state_table,
            ).select_draft_incremental_prefill_tokens(
                torch.randn(3, 2, self.D, dtype=torch.bfloat16, device=device),
                raw[5:8],
                indexer=indexer,
                rope_config=self._base_rope_config(3),
            )

        self.assertTrue(bool(torch.all(first[first >= 0] < 5)))
        per_row_visible = (6, 7, 8)
        for row, visible in enumerate(per_row_visible):
            valid = second[row][second[row] >= 0]
            self.assertTrue(bool(torch.all(valid < visible)))

        positions = torch.arange(8, dtype=torch.int32, device=device)
        transported = positions.unsqueeze(1).expand(-1, 3).reshape(-1)
        cos, sin = build_qsa_rope(
            transported,
            self._base_rope_config(3),
            token_count=8,
            dtype=torch.bfloat16,
            device=device,
            logical_positions=positions,
        )
        kv_pool = kv_base.view(torch.bfloat16).view(8, 2, self.D)
        torch.testing.assert_close(
            kv_pool[1, 0], self._expected(raw[:4], cos[0], sin[0], 0)
        )
        torch.testing.assert_close(
            kv_pool[1, 1], self._expected(raw[4:8], cos[4], sin[4], 4)
        )

    @skipUnless(torch.cuda.is_available(), "CUDA is required for paged scoring")
    def test_prefix_prefill_score_chunks_preserve_selection_and_bound_storage(self):
        from types import SimpleNamespace

        from rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score import (
            qsa_paged_indexer_score,
        )
        from rtp_llm.models_py.model_desc.qwen4_exp_runtime import qsa_prefill
        from rtp_llm.models_py.model_desc.qwen4_exp_runtime.qsa_selection import (
            select_qsa_paged_tokens,
        )

        torch.manual_seed(73)
        device = torch.device("cuda")
        lengths = [257, 3]
        prefixes = [3840, 256]
        rows = max(lengths)
        visible = (
            torch.tensor(prefixes, device=device)[:, None]
            + torch.arange(rows, device=device)
            + 1
        )
        valid = (
            torch.arange(rows, device=device)[None, :]
            < torch.tensor(lengths, device=device)[:, None]
        )
        visible = torch.where(valid, visible, 0).to(torch.int32)
        columns = max((p + n) // 4 for p, n in zip(prefixes, lengths))
        block_size = 32
        table_width = (columns + block_size - 1) // block_size
        table = torch.arange(
            1, 2 * table_width + 1, device=device, dtype=torch.int32
        ).view(2, table_width)
        pool = torch.randn(
            2 * table_width + 1, block_size, 128, device=device, dtype=torch.bfloat16
        )
        q = torch.randn(sum(lengths), 4, 128, device=device, dtype=torch.bfloat16)
        weights = torch.full((sum(lengths), 4), 1 / math.sqrt(128), device=device)
        row_map = torch.cat(
            (
                torch.arange(rows, device=device),
                torch.arange(rows, device=device).clamp_max(2) + lengths[0],
            )
        )
        for token_budget in (8, 2048):
            for zero_scores in (False, True):
                with self.subTest(token_budget=token_budget, zero_scores=zero_scores):
                    row_weights = torch.zeros_like(weights) if zero_scores else weights
                    logits = qsa_paged_indexer_score(
                        q[row_map].view(2, rows, 4, 128),
                        row_weights[row_map],
                        pool.flatten(0, 1),
                        table,
                        visible // 4,
                        block_size=block_size,
                        max_ctx_len=columns,
                    )
                    expected = select_qsa_paged_tokens(
                        logits,
                        visible.flatten(),
                        compress_ratio=4,
                        token_budget=token_budget,
                    )
                    expected = torch.cat(
                        (expected[: lengths[0]], expected[rows : rows + lengths[1]])
                    )
                    plan = SimpleNamespace(
                        lengths=lengths,
                        max_ctx_len=columns,
                        ratio=4,
                        token_budget=token_budget,
                        kv_pool=pool,
                        kv_table=table,
                        compressed_lengths=visible // 4,
                        visible_lengths=visible,
                        kv_entries_per_block=block_size,
                    )
                    budget = 16 * columns * 4
                    calls = []

                    def score(*args, **kwargs):
                        queries = args[0]
                        calls.append(tuple(queries.shape))
                        self.assertEqual(queries.shape[0], 1)
                        self.assertLessEqual(
                            queries.shape[0] * queries.shape[1] * columns * 4, budget
                        )
                        return qsa_paged_indexer_score(*args, **kwargs)

                    with (
                        patch.object(qsa_prefill, "_MAX_SCORE_WORKSPACE_BYTES", budget),
                        patch(
                            "rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score.qsa_paged_indexer_score",
                            side_effect=score,
                        ),
                    ):
                        actual = qsa_prefill._select_prefix_prefill_chunks(
                            q, row_weights, plan
                        )
                    self.assertGreater(len(calls), 2)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @skipUnless(torch.cuda.is_available(), "CUDA is required for paged scoring")
    def test_equal_suffixes_share_score_launch_with_request_local_pages(self):
        from types import SimpleNamespace

        from rtp_llm.models_py.kernels.cuda.qsa import indexer_paged_score
        from rtp_llm.models_py.model_desc.qwen4_exp_runtime import qsa_prefill

        batch, rows, page_size = 5, 64, 32
        torch.manual_seed(59)
        device = torch.device("cuda")
        prefixes = 2048 + torch.arange(batch, device=device) * 128
        visible = prefixes[:, None] + torch.arange(1, rows + 1, device=device)
        columns = int(visible[-1, -1]) // 4
        pages = (columns + page_size - 1) // page_size
        table = torch.arange(
            1, batch * pages + 1, device=device, dtype=torch.int32
        ).reshape(batch, pages)
        pool = torch.randn(
            1 + batch * pages, page_size, 128, dtype=torch.bfloat16, device=device
        )
        q = torch.randn(batch, rows, 4, 128, dtype=torch.bfloat16, device=device)
        weights = torch.randn(batch, rows, 4, device=device)
        weights[:, ::5] = 0  # Include exact ties.

        def select(first, end):
            plan = SimpleNamespace(
                lengths=[rows] * (end - first),
                max_ctx_len=columns,
                ratio=4,
                token_budget=2048,
                kv_pool=pool,
                kv_table=table[first:end],
                compressed_lengths=(visible[first:end] // 4).int(),
                visible_lengths=visible[first:end],
                kv_entries_per_block=page_size,
            )
            return qsa_prefill._select_prefix_prefill_chunks(
                q[first:end].flatten(0, 1),
                weights[first:end].flatten(0, 1),
                plan,
            )

        expected = torch.cat([select(i, i + 1) for i in range(batch)])
        budget = 2 * rows * columns * 4
        with (
            patch.object(qsa_prefill, "_MAX_SCORE_WORKSPACE_BYTES", budget),
            patch.object(
                indexer_paged_score,
                "qsa_paged_indexer_score",
                wraps=indexer_paged_score.qsa_paged_indexer_score,
            ) as scorer,
        ):
            actual = select(0, batch)
        self.assertEqual(
            [call.args[0].shape[:2] for call in scorer.call_args_list],
            [(2, rows), (2, rows), (1, rows)],
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @skipUnless(torch.cuda.is_available(), "CUDA is required for paged scoring")
    def test_long_prefix_score_keeps_one_mma_output_allocation(self):
        from rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score import (
            qsa_paged_indexer_score,
        )

        device = torch.device("cuda")
        columns = 65536
        q = torch.ones(1, 32, 4, 128, device=device, dtype=torch.bfloat16)
        weights = torch.ones(32, 4, device=device)
        pool = torch.ones(2 * 32, 128, device=device, dtype=torch.bfloat16)
        table = torch.ones(1, columns // 32, device=device, dtype=torch.int32)
        contexts = torch.full((1, 32), columns, device=device, dtype=torch.int32)
        qsa_paged_indexer_score(
            q, weights, pool, table, contexts, block_size=32, max_ctx_len=columns
        )
        with patch("torch.empty", wraps=torch.empty) as allocate:
            logits = qsa_paged_indexer_score(
                q, weights, pool, table, contexts, block_size=32, max_ctx_len=columns
            )
        allocations = [
            call
            for call in allocate.call_args_list
            if call.args and call.args[0] == (32, columns)
        ]
        self.assertEqual(len(allocations), 1)
        torch.testing.assert_close(logits, torch.full_like(logits, 512), rtol=0, atol=0)

    @skipUnless(torch.cuda.is_available(), "CUDA is required for paged scoring")
    def test_target_prefix_reuse_accepts_mixed_cold_and_hot_rows(self):
        device = torch.device("cuda")
        indexer = self._decode_indexer()
        indexer.k_norm_gamma = indexer.k_norm_gamma.to(device)
        kv_base = torch.zeros(16, 2 * self.D * 2, dtype=torch.uint8, device=device)
        state_base = torch.zeros(
            16, 2 * self.RATIO * self.D, dtype=torch.float32, device=device
        )
        context = self._draft_incremental_context(
            kv_base,
            state_base,
            prefixes=[0, 8],
            lengths=[8, 4],
            is_mtp_draft=False,
        )
        q = torch.randn(12, 2, self.D, dtype=torch.bfloat16, device=device)
        raw = torch.randn(12, self.D, dtype=torch.bfloat16, device=device)

        def _score(
            q,
            weight,
            pool,
            table,
            lengths,
            *,
            block_size,
            max_ctx_len,
            validate_block_table,
        ):
            self.assertFalse(validate_block_table)
            return torch.where(
                torch.arange(max_ctx_len, device=device)[None, :]
                < lengths.reshape(-1, 1),
                0.0,
                -float("inf"),
            )

        with patch(
            "rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score."
            "qsa_paged_indexer_score",
            side_effect=_score,
        ):
            selected = context.select_prefix_reuse_prefill_tokens(
                q,
                raw,
                indexer=indexer,
                rope_config=self.rope_config,
            )

        self.assertEqual(selected.shape, (12, 11))
        offset = 0
        for prefix, length in ((0, 8), (8, 4)):
            for local_idx in range(length):
                valid = selected[offset + local_idx]
                valid = valid[valid >= 0]
                self.assertTrue(bool(torch.all(valid < prefix + local_idx + 1)))
            offset += length

    @skipUnless(torch.cuda.is_available(), "CUDA is required for paged scoring")
    def test_target_prefix_writer_preserves_cache_and_selection_after_page_changes(
        self,
    ):
        self._check_target_prefix_writer([131, 135], packed=False)

    @skipUnless(torch.cuda.is_available(), "CUDA is required for paged scoring")
    def test_packed_target_writer_uses_remapped_suffix_pages(self):
        if torch.version.hip is not None or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            self.skipTest("packed prefix writer requires SM120")
        self._check_target_prefix_writer([132, 136], packed=True)

    def _check_target_prefix_writer(self, lengths, *, packed):
        from rtp_llm.models_py.model_desc.qwen4_exp_runtime import qsa_context
        from rtp_llm.models_py.modules.qwen4_exp.qsa import indexer_prefill

        self.D = self.KV_TOKENS_PER_BLOCK = self.STATE_TOKENS_PER_BLOCK = 128
        self.indexer.k_norm_gamma = torch.rand(128, device="cuda")
        indexer = self._decode_indexer(heads=4)
        rope = self._base_rope_config(3)
        rope.dim = 64
        kv = torch.randn(16, 32 * 128, dtype=torch.bfloat16, device="cuda").view(
            torch.uint8
        )
        state = torch.randn(16, 8 * 128, device="cuda")
        kv_table = torch.tensor(
            [[6, 1, 0], [2, 5, 3]], dtype=torch.int32, device="cuda"
        )
        state_table = torch.tensor(
            [[12, 9, 0], [8, 10, 7]], dtype=torch.int32, device="cuda"
        )
        context = self._draft_incremental_context(
            kv,
            state,
            prefixes=[0, 128],
            lengths=lengths,
            kv_table=kv_table,
            state_table=state_table,
            is_mtp_draft=False,
        )
        context.metadata_cache = {}
        q = torch.randn(sum(lengths), 4, 128, dtype=torch.bfloat16, device="cuda")
        raw = torch.randn(sum(lengths), 256, dtype=torch.bfloat16, device="cuda")[
            :, 128:
        ]
        before_kv, before_state = kv.clone(), state.clone()

        def select():
            return context.select_prefix_reuse_prefill_tokens(
                q, raw, indexer=indexer, rope_config=rope
            )

        for case in ("distinct", "remapped", "kv_alias", "state_alias"):
            with self.subTest(case=case):
                if case == "remapped":
                    kv_table[1, 1] = 4
                    state_table[0, 0] = 13
                elif case == "kv_alias":
                    kv_table[1, 2] = kv_table[0, 0]
                elif case == "state_alias":
                    kv_table[1, 2] = 3
                    state_table[1, 2] = state_table[0, 0]
                geometry = context._draft_incremental_prefill_geometry
                with patch.object(
                    type(context),
                    "_draft_incremental_prefill_geometry",
                    side_effect=lambda **kwargs: replace(
                        geometry(**kwargs), aligned_write=None
                    ),
                ):
                    expected = select()
                expected_kv, expected_state = kv.clone(), state.clone()
                context.rollback_side_cache()
                with (
                    patch.object(
                        qsa_context,
                        "write_indexer_cache",
                        wraps=qsa_context.write_indexer_cache,
                    ) as general_writer,
                    patch.object(
                        indexer_prefill,
                        "write_prefix_prefill",
                        wraps=indexer_prefill.write_prefix_prefill,
                    ) as packed_writer,
                ):
                    actual = select()
                self.assertEqual(
                    packed_writer.call_count,
                    int(packed and case in ("distinct", "remapped")),
                )
                self.assertEqual(
                    general_writer.call_count, int(case in ("kv_alias", "state_alias"))
                )
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(kv, expected_kv, rtol=0, atol=0)
                torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
                context.rollback_side_cache()
                torch.testing.assert_close(kv, before_kv, rtol=0, atol=0)
                torch.testing.assert_close(state, before_state, rtol=0, atol=0)

        # Reuse the same tensors with new page values. An invalid destination
        # must fail before either cache is changed.
        state_table[0, 0] = state.shape[0]
        with self.assertRaisesRegex(RuntimeError, "indexer_state"):
            select()
        torch.testing.assert_close(kv, before_kv, rtol=0, atol=0)
        torch.testing.assert_close(state, before_state, rtol=0, atol=0)

        if packed:
            return

        # A failure after the state write restores both snapshots and allows a retry.
        state_table[0, 0], state_table[1, 2] = 13, 7
        kv_table[1, 2] = 3
        index_copy = torch.Tensor.index_copy_
        failed = False

        def fail_first_kv_write(tensor, *args, **kwargs):
            nonlocal failed
            if tensor.data_ptr() == kv.data_ptr() and not failed:
                failed = True
                self.assertFalse(torch.equal(state, before_state))
                raise RuntimeError("injected KV copy failure")
            return index_copy(tensor, *args, **kwargs)

        with patch.object(torch.Tensor, "index_copy_", fail_first_kv_write):
            with self.assertRaisesRegex(RuntimeError, "injected KV copy failure"):
                select()
        torch.testing.assert_close(kv, before_kv, rtol=0, atol=0)
        torch.testing.assert_close(state, before_state, rtol=0, atol=0)
        select()
        context.rollback_side_cache()
        torch.testing.assert_close(kv, before_kv, rtol=0, atol=0)
        torch.testing.assert_close(state, before_state, rtol=0, atol=0)

    @skipUnless(torch.cuda.is_available(), "CUDA is required for stream-local layouts")
    def test_short_target_suffix_layout_is_reused_on_its_own_stream(self):
        from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_compressor import (
            build_aligned_prefill_write_layout,
        )

        device = torch.device("cuda", torch.cuda.current_device())

        def build():
            return build_aligned_prefill_write_layout(
                [1, 3],
                [128, 256],
                page_size=128,
                ratio=4,
                ring_entries=8,
                device=device,
            )

        layout = build()
        self.assertIs(layout, build())
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            other = build()
            self.assertIs(other, build())
            self.assertIsNot(layout, other)
            self.assertEqual(other.state_pages.tolist(), [[0, 1], [1, 2]])
            self.assertEqual(
                other.state_writes.tolist(), [[0, 1, 1, 1], [0, 0, 1, 2], [0, 1, 2, 3]]
            )
            self.assertEqual(tuple(other.kv_pages.shape), (2, 0))
            self.assertEqual(tuple(other.kv_writes.shape), (3, 0))

    @skipUnless(torch.cuda.is_available(), "CUDA is required for paged scoring")
    def test_target_prefix_writer_falls_back_for_different_page_sizes(self):
        from rtp_llm.models_py.model_desc.qwen4_exp_runtime import qsa_context

        self.D = self.KV_TOKENS_PER_BLOCK = 128
        self.STATE_TOKENS_PER_BLOCK = 256
        self.indexer.k_norm_gamma = torch.rand(self.D, device="cuda")
        indexer = self._decode_indexer(heads=4)
        rope = self._base_rope_config(3)
        rope.dim = 64
        raw = torch.randn(12, self.D, dtype=torch.bfloat16, device="cuda")
        q = torch.randn(12, 4, self.D, dtype=torch.bfloat16, device="cuda")
        kv = torch.randn(8, 32 * self.D, dtype=torch.bfloat16, device="cuda").view(
            torch.uint8
        )
        state = torch.randn(8, 8 * self.D, device="cuda")
        before_kv, before_state = kv.clone(), state.clone()
        context = self._draft_incremental_context(
            kv,
            state,
            prefixes=[128, 256],
            lengths=[5, 7],
            kv_table=torch.tensor(
                [[1, 2, 0], [3, 4, 5]], dtype=torch.int32, device="cuda"
            ),
            state_table=torch.tensor(
                [[6, 0], [7, 3]], dtype=torch.int32, device="cuda"
            ),
            is_mtp_draft=False,
        )
        with patch.object(
            qsa_context,
            "write_indexer_cache",
            wraps=qsa_context.write_indexer_cache,
        ) as writer:
            selected = context.select_prefix_reuse_prefill_tokens(
                q, raw, indexer=indexer, rope_config=rope
            )
            writer.assert_called_once()
        self.assertEqual(
            tuple(selected.shape),
            (12, indexer.token_budget + indexer.compress_ratio - 1),
        )
        self.assertFalse(torch.equal(kv, before_kv))
        self.assertFalse(torch.equal(state, before_state))
        context.rollback_side_cache()
        torch.testing.assert_close(kv, before_kv, rtol=0, atol=0)
        torch.testing.assert_close(state, before_state, rtol=0, atol=0)

    @skipUnless(torch.cuda.is_available(), "CUDA is required for paged scoring")
    def test_mtp_draft_prefix_reuse_accepts_local_cu_kv_coordinates(self):
        device = torch.device("cuda")
        indexer = self._decode_indexer()
        indexer.k_norm_gamma = indexer.k_norm_gamma.to(device)
        kv_base = torch.zeros(16, 2 * self.D * 2, dtype=torch.uint8, device=device)
        state_base = torch.zeros(
            16, 2 * self.RATIO * self.D, dtype=torch.float32, device=device
        )
        context = self._draft_incremental_context(
            kv_base,
            state_base,
            prefixes=[8],
            lengths=[8],
            is_mtp_draft=True,
        )
        local_cu_kv = torch.tensor([0, 8], dtype=torch.int32, device=device)
        for inputs in (
            context.main_inputs,
            context.indexer_kv_inputs,
            context.indexer_state_inputs,
        ):
            inputs.cu_kv_seqlens_device = local_cu_kv

        q = torch.randn(8, 2, self.D, dtype=torch.bfloat16, device=device)
        raw = torch.randn(8, self.D, dtype=torch.bfloat16, device=device)

        with patch(
            "rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score."
            "qsa_paged_indexer_score",
            side_effect=lambda q, weight, pool, table, lengths, **kwargs: torch.where(
                torch.arange(kwargs["max_ctx_len"], device=device)[None, :]
                < lengths.reshape(-1, 1),
                0.0,
                -float("inf"),
            ),
        ):
            selected = context.select_draft_prefix_reuse_prefill_tokens(
                q,
                raw,
                indexer=indexer,
                rope_config=self._base_rope_config(3),
            )

        self.assertEqual(selected.shape, (8, 8 + self.RATIO - 1))
        for row, visible in enumerate(range(9, 17)):
            valid = selected[row][selected[row] >= 0]
            self.assertTrue(bool(torch.all(valid < visible)))

    def test_paged_score_failure_can_rollback_the_side_cache(self):
        self.kv_base.random_(0, 256)
        self.state_base.normal_()
        kv_before = self.kv_base.clone()
        state_before = self.state_base.clone()
        context = self._single_request_context(
            self.kv_base,
            self.state_base,
            is_prefill=False,
            input_length=7,
            sequence_length=7,
            position_ids=[[7, 7, 7]],
        )

        with patch(
            "rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score."
            "qsa_paged_indexer_score",
            side_effect=RuntimeError("injected paged score failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "injected paged score failure"):
                context.select_decode_tokens(
                    torch.randn(1, 2, self.D, dtype=torch.bfloat16),
                    torch.randn(1, self.D, dtype=torch.bfloat16),
                    indexer=self._decode_indexer(),
                    rope_config=self.rope_config,
                )

        self.assertFalse(torch.equal(self.kv_base, kv_before))
        self.assertFalse(torch.equal(self.state_base, state_before))
        context.rollback_side_cache()
        self.assertTrue(torch.equal(self.kv_base, kv_before))
        self.assertTrue(torch.equal(self.state_base, state_before))
        context.rollback_side_cache()

    def test_main_attention_failure_after_selection_can_rollback_side_cache(self):
        self.kv_base.random_(0, 256)
        self.state_base.normal_()
        kv_before = self.kv_base.clone()
        state_before = self.state_base.clone()
        context = self._single_request_context(
            self.kv_base,
            self.state_base,
            is_prefill=False,
            input_length=7,
            sequence_length=7,
            position_ids=[[7, 7, 7]],
        )

        def _score(
            q,
            weight,
            pool,
            table,
            lengths,
            *,
            block_size,
            max_ctx_len,
            validate_block_table,
        ):
            self.assertFalse(validate_block_table)
            return torch.zeros((1, max_ctx_len), dtype=torch.float32)

        with patch(
            "rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score."
            "qsa_paged_indexer_score",
            side_effect=_score,
        ):
            context.select_decode_tokens(
                torch.randn(1, 2, self.D, dtype=torch.bfloat16),
                torch.randn(1, self.D, dtype=torch.bfloat16),
                indexer=self._decode_indexer(),
                rope_config=self.rope_config,
            )

        self.assertFalse(torch.equal(self.kv_base, kv_before))
        self.assertFalse(torch.equal(self.state_base, state_before))
        try:
            raise RuntimeError("injected main attention failure")
        except RuntimeError:
            context.rollback_side_cache()
        self.assertTrue(torch.equal(self.kv_base, kv_before))
        self.assertTrue(torch.equal(self.state_base, state_before))

    def test_side_cache_transaction_reentry_is_rejected(self):
        raw_keys = torch.randn(self.total_tokens, self.D, dtype=torch.bfloat16)
        context = self._context()
        context.write_prefill_indexer_cache(
            raw_keys, indexer=self.indexer, rope_config=self.rope_config
        )
        with self.assertRaisesRegex(RuntimeError, "already active"):
            context.write_prefill_indexer_cache(
                raw_keys, indexer=self.indexer, rope_config=self.rope_config
            )
        undo = context._side_cache_undo
        for select in (
            context.select_prefix_reuse_prefill_tokens,
            context.select_decode_tokens,
            context.select_target_verify_tokens,
            context.select_draft_graph_tokens,
        ):
            with self.subTest(select=select.__name__):
                with self.assertRaisesRegex(RuntimeError, "already active"):
                    select(
                        raw_keys[:, None, :],
                        raw_keys,
                        indexer=self.indexer,
                        rope_config=self.rope_config,
                    )
        self.assertIs(context._side_cache_undo, undo)
        context.rollback_side_cache()

    def test_actual_finalize_keeps_writes_and_allows_the_next_transaction(self):
        first_raw = torch.randn(self.total_tokens, self.D, dtype=torch.bfloat16)
        second_raw = torch.randn_like(first_raw)
        context = self._context()
        context.write_prefill_indexer_cache(
            first_raw, indexer=self.indexer, rope_config=self.rope_config
        )
        kv_after_first = self.kv_base.clone()
        state_after_first = self.state_base.clone()

        context.finalize_side_cache()
        self.assertTrue(torch.equal(self.kv_base, kv_after_first))
        self.assertTrue(torch.equal(self.state_base, state_after_first))
        context.write_prefill_indexer_cache(
            second_raw, indexer=self.indexer, rope_config=self.rope_config
        )
        context.finalize_side_cache()

        self.assertFalse(torch.equal(self.kv_base, kv_after_first))
        self.assertFalse(torch.equal(self.state_base, state_after_first))

    def test_decode_rejects_target_verify_prefix_and_non_text_mrope(self):
        q = torch.randn(1, 2, self.D, dtype=torch.bfloat16)
        raw = torch.randn(1, self.D, dtype=torch.bfloat16)
        indexer = self._decode_indexer()
        cases = (
            ("target-verify", RuntimeError, dict(target_verify=True)),
            ("prefix reuse", RuntimeError, dict(prefix_length=1)),
            ("text-only MRoPE", ValueError, dict(position_ids=[[7, 8, 7]])),
        )
        for expected, error_type, overrides in cases:
            values = dict(
                is_prefill=False,
                input_length=7,
                sequence_length=7,
                position_ids=[[7, 7, 7]],
            )
            values.update(overrides)
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(error_type, expected):
                    self._single_request_context(
                        self.kv_base, self.state_base, **values
                    ).select_decode_tokens(
                        q, raw, indexer=indexer, rope_config=self.rope_config
                    )


if __name__ == "__main__":
    main()
