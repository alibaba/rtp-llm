import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.model_desc.qwen4_exp_runtime.ple_cache_views import PLECacheViews
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.ple_commit_prepare import (
    prepare_commit_values,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.ple_state import (
    _PLETargetTransaction,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.ple_transaction import (
    PLETransactionCoordinator,
)


class PLECommitPrepareTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(torch.cuda.is_available(), "GPU test must execute on CUDA")
        torch.manual_seed(20261019)

    def fixture(self, batch, length, width, context, query, strided=False):
        def state(rows, tokens):
            value = torch.randn(
                rows,
                tokens,
                width * (2 if strided else 1),
                device="cuda",
                dtype=torch.bfloat16,
            )
            return value[:, :, ::2] if strided else value

        history = torch.randint(
            0, 250000, (batch, 2 * (context + query)), device="cuda", dtype=torch.int64
        )
        initial_context = history[:, : 2 * context : 2]
        ids = history[:, 2 * context :: 2]
        stage = SimpleNamespace(
            live_rows=None,
            initial_state=state(batch, length),
            candidate_state_inputs=state(batch, query),
            initial_context=initial_context,
            candidate_ids=ids,
            state_pool=torch.randn(
                batch + 3, length, width, device="cuda", dtype=torch.bfloat16
            ),
            ctx_pool=torch.randint(
                0, 250000, (batch + 3, context), device="cuda", dtype=torch.int64
            ),
        )
        accepted = torch.arange(batch, device="cuda", dtype=torch.int64) % query + 1
        state_blocks = torch.arange(1, batch + 1, device="cuda", dtype=torch.int64)
        ctx_blocks = state_blocks.flip(0).contiguous() + 1
        return stage, accepted, state_blocks, ctx_blocks

    def compare(self, args):
        stage = args[0]
        before = stage.state_pool.clone(), stage.ctx_pool.clone()
        actual = prepare_commit_values(*args)
        self.assertIsNotNone(actual)
        expected = PLETransactionCoordinator._prepare_ple_values_reference(*args)
        for a, b in zip(actual, expected):
            self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))
        self.assertTrue(torch.equal(stage.state_pool, before[0]))
        self.assertTrue(torch.equal(stage.ctx_pool, before[1]))
        pointers = {a.data_ptr() for a in actual}
        self.assertEqual(len(pointers), 4)
        self.assertNotIn(stage.state_pool.data_ptr(), pointers)
        self.assertNotIn(stage.ctx_pool.data_ptr(), pointers)
        return actual, expected

    def test_all_accepted_windows_and_strided_history(self):
        for batch in (1, 3, 7, 32):
            for length, width, context, query in (
                (1, 17, 1, 1),
                (2, 127, 2, 4),
                (4, 2560, 8, 7),
                (2, 10240, 3, 4),
            ):
                for strided in (False, True):
                    args = self.fixture(batch, length, width, context, query, strided)
                    self.compare(args)
                    for accepted in range(1, query + 1):
                        args[1].fill_(accepted)
                        self.compare(args)

    def test_undo_is_immutable_after_tentative_pool_writes(self):
        args = self.fixture(3, 2, 2560, 2, 4)
        actual, expected = self.compare(args)
        stage, _, state_blocks, ctx_blocks = args
        stage.state_pool.index_copy_(0, state_blocks, actual[0])
        stage.ctx_pool.index_copy_(0, ctx_blocks, actual[1])
        self.assertTrue(torch.equal(actual[2], expected[2]))
        self.assertTrue(torch.equal(actual[3], expected[3]))
        stage.state_pool.index_copy_(0, state_blocks, actual[2])
        stage.ctx_pool.index_copy_(0, ctx_blocks, actual[3])
        self.assertTrue(torch.equal(stage.state_pool[state_blocks], expected[2]))
        self.assertTrue(torch.equal(stage.ctx_pool[ctx_blocks], expected[3]))

    def test_graph_replay_reads_updated_accept_and_source(self):
        args = self.fixture(7, 2, 2560, 3, 4, strided=True)
        for _ in range(3):
            prepare_commit_values(*args)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = prepare_commit_values(*args)
        addresses = [x.data_ptr() for x in actual]
        for accepted in (1, 4, 2):
            args[1].fill_(accepted)
            args[0].candidate_state_inputs.normal_()
            args[0].state_pool.normal_()
            args[0].candidate_ids.add_(1)
            graph.replay()
            expected = PLETransactionCoordinator._prepare_ple_values_reference(*args)
            for a, b in zip(actual, expected):
                self.assertTrue(torch.equal(a, b))
            self.assertEqual(addresses, [x.data_ptr() for x in actual])

    def test_unsupported_layout_falls_back_without_writes(self):
        args = self.fixture(33, 2, 17, 2, 4)
        self.assertIsNone(prepare_commit_values(*args))
        args = self.fixture(3, 2, 17, 2, 4)
        args[0].state_pool = args[0].state_pool.to(torch.float32)
        self.assertIsNone(prepare_commit_values(*args))

    def transaction_fixture(self, batch=7):
        stage, accepted, state_blocks, ctx_blocks = self.fixture(batch, 2, 2560, 3, 4)
        stage.layer_idx = 1
        stage.page_size = 128
        stage.prefixes = torch.full((batch,), 127, device="cuda", dtype=torch.int64)
        stage.state_inputs = SimpleNamespace(
            kv_cache_block_id_device=state_blocks.int()[:, None].expand(-1, 3)
        )
        stage.ctx_inputs = SimpleNamespace(
            kv_cache_block_id_device=ctx_blocks.int()[:, None].expand(-1, 3)
        )
        coordinator = PLETransactionCoordinator({"1": object()}, lambda phase: None)
        coordinator.active_transaction = _PLETargetTransaction(
            batch, 4, stage.prefixes, frozenset({1}), {1: stage}
        )
        return coordinator, stage, accepted, state_blocks, ctx_blocks

    @unittest.skipUnless(
        torch.cuda.get_device_capability() == (12, 0), "fused metadata requires SM120"
    )
    def test_prepare_combines_verdict_and_values_completion_wait(self):
        owner, _, accepted, _, _ = self.transaction_fixture()
        complete = torch.cuda.Event()

        def prepare(*args, **kwargs):
            values = prepare_commit_values(*args, **kwargs)
            complete.record()
            return values

        with (
            patch(
                "rtp_llm.models_py.model_desc.qwen4_exp_runtime.ple_commit_prepare.prepare_commit_values",
                side_effect=prepare,
            ),
            patch.object(
                owner,
                "_synchronize_ple_transaction",
                side_effect=AssertionError(
                    "prepare inserted a second GPU completion wait"
                ),
            ),
        ):
            owner.prepare_speculative_target_commit(accepted.int())
        # query() cannot wait for GPU work: the combined verdict wait must also
        # have completed the immutable prepared values and undo buffers.
        self.assertTrue(complete.query())
        self.assertIsNotNone(owner.active_transaction.prepared_writes)

    def test_full_transaction_commit_rollback_and_finalize(self):
        owner, stage, accepted, sb, cb = self.transaction_fixture()
        before = stage.state_pool.clone(), stage.ctx_pool.clone()
        expected = PLETransactionCoordinator._prepare_ple_values_reference(
            stage, accepted, sb, cb
        )
        owner.prepare_speculative_target_commit(accepted.int())
        self.assertTrue(torch.equal(stage.state_pool, before[0]))
        self.assertTrue(torch.equal(stage.ctx_pool, before[1]))
        saved = owner.active_transaction
        owner.finish_speculative_target_commit(True)
        self.assertTrue(torch.equal(stage.state_pool[sb], expected[0]))
        self.assertTrue(torch.equal(stage.ctx_pool[cb], expected[1]))
        owner.finish_speculative_target_commit(False)
        self.assertTrue(torch.equal(stage.state_pool, before[0]))
        self.assertTrue(torch.equal(stage.ctx_pool, before[1]))
        owner.finish_speculative_target_commit(False)
        saved.prepared_writes = None
        saved.commit_started = saved.tentative_committed = False
        owner.active_transaction = saved
        owner.prepare_speculative_target_commit(accepted.int())
        owner.finish_speculative_target_commit(True)
        owner.finalize_speculative_target_commit()
        self.assertIsNone(owner.active_transaction)
        self.assertTrue(torch.equal(stage.state_pool[sb], expected[0]))

    @unittest.skipUnless(
        torch.cuda.get_device_capability() == (12, 0),
        "graph page verdict requires SM120",
    )
    def test_graph_boundary_writes_and_undo_match_separate_page_resolution(self):
        batch = 8
        owner, stage, _, _, _ = self.transaction_fixture(batch=batch)
        stage.state_pool = stage.state_pool.repeat(3, 1, 1)
        stage.ctx_pool = stage.ctx_pool.repeat(3, 1)
        table = torch.arange(
            1, 1 + 3 * batch, device="cuda", dtype=torch.int32
        ).reshape(batch, 3)
        stage.state_inputs.kv_cache_block_id_device = table.clone()
        stage.ctx_inputs.kv_cache_block_id_device = table.flip(0).contiguous()
        # A missing state checkpoint and an out-of-range context checkpoint
        # park independently on the final block. Row 1 always ends on page 1.
        stage.state_inputs.kv_cache_block_id_device[1, 0] = 0
        stage.ctx_inputs.kv_cache_block_id_device[1, 0] = 99
        original = stage.state_pool.clone(), stage.ctx_pool.clone()
        cases = [
            ([124, 130, 200], [4, 2, 4], False),
            ([126, 128, 128], [4, 2, 1], True),
            ([132, 128, 145], [1, 3, 2], False),
        ]
        for prefixes, counts, distinct_boundary in cases:
            with self.subTest(prefixes=prefixes):
                stage.prefixes.copy_(
                    torch.tensor(prefixes + [160] * (batch - 3), device="cuda")
                )
                accepted = torch.tensor(
                    counts + [4] * (batch - 3), device="cuda", dtype=torch.int32
                )
                committed = []
                for fused in (False, True):
                    tx = _PLETargetTransaction(
                        batch,
                        4,
                        stage.prefixes,
                        frozenset({1}),
                        {1: stage},
                        graph_key=batch,
                    )
                    owner.active_transaction = tx
                    with (
                        nullcontext()
                        if fused
                        else patch(
                            "rtp_llm.models_py.model_desc.qwen4_exp_runtime.ple_commit_metadata.begin_accepted_pair_resolution",
                            return_value=None,
                        )
                    ):
                        owner.prepare_speculative_target_commit(accepted)
                    if fused:
                        self.assertEqual(
                            bool(tx.prepared_writes[0].boundary_slots),
                            distinct_boundary,
                        )
                    self.assertTrue(torch.equal(stage.state_pool, original[0]))
                    self.assertTrue(torch.equal(stage.ctx_pool, original[1]))
                    owner.finish_speculative_target_commit(True)
                    committed.append((stage.state_pool.clone(), stage.ctx_pool.clone()))
                    owner.finish_speculative_target_commit(False)
                    self.assertTrue(torch.equal(stage.state_pool, original[0]))
                    self.assertTrue(torch.equal(stage.ctx_pool, original[1]))
                self.assertTrue(torch.equal(committed[0][0], committed[1][0]))
                self.assertTrue(torch.equal(committed[0][1], committed[1][1]))

    def test_pair_verdict_matches_sequential_with_independent_tables(self):
        owner, stage, accepted, _, _ = self.transaction_fixture()
        stage.state_inputs.kv_cache_block_id_device = (
            torch.arange(7 * 6, device="cuda", dtype=torch.int32).reshape(7, 6) % 9 + 1
        )[:, ::2]
        for prefixes in (0, 127, 128, 383, -1, 384, 2**40):
            stage.prefixes.fill_(prefixes)
            pages = (stage.prefixes + accepted - 1) // stage.page_size
            expected_error = None
            expected = []
            try:
                for inputs, tag, pool in (
                    (stage.state_inputs, "ple_state", stage.state_pool),
                    (stage.ctx_inputs, "ple_ngram_ctx", stage.ctx_pool),
                ):
                    expected.append(
                        PLECacheViews._commit_physical_blocks(
                            inputs, tag, pages, pool.shape[0], pool.device
                        )
                    )
            except RuntimeError as exc:
                expected_error = str(exc).split("'", 2)[-1]
            if expected_error is not None:
                with self.assertRaises(RuntimeError) as caught:
                    PLECacheViews._commit_physical_block_pair(stage, accepted)
                self.assertEqual(
                    str(caught.exception).split("'", 2)[-1], expected_error
                )
            else:
                actual = PLECacheViews._commit_physical_block_pair(stage, accepted)
                self.assertIsNotNone(actual)
                self.assertTrue(torch.equal(actual[0], expected[0][0]))
                self.assertEqual(actual[1], expected[0][1])
                self.assertTrue(torch.equal(actual[2], expected[1][0]))
                self.assertEqual(actual[3], expected[1][1])

    def test_gpu_invalid_accept_and_destinations_never_write_pools(self):
        for failure in ("accept", "missing", "overflow", "duplicate", "context"):
            owner, stage, accepted, _, _ = self.transaction_fixture()
            before = stage.state_pool.clone(), stage.ctx_pool.clone()
            if failure == "accept":
                accepted[0] = 0
            else:
                inputs = (
                    stage.ctx_inputs if failure == "context" else stage.state_inputs
                )
                table = inputs.kv_cache_block_id_device.clone()
                table[0].fill_(0 if failure in ("missing", "context") else 999)
                if failure == "duplicate":
                    table[0].copy_(table[1])
                inputs.kv_cache_block_id_device = table
            from rtp_llm.models_py.model_desc.qwen4_exp_runtime.ple_commit_metadata import (
                drain_async_verdicts,
            )

            with self.assertRaises(RuntimeError):
                owner.prepare_speculative_target_commit(accepted.int())
                drain_async_verdicts(stage.state_pool.device)
            self.assertTrue(torch.equal(stage.state_pool, before[0]))
            self.assertTrue(torch.equal(stage.ctx_pool, before[1]))
            owner.finish_speculative_target_commit(False)

    def test_invalid_table_layout_never_writes_pools(self):
        for fused in (True, False):
            for region in ("state", "ctx"):
                with self.subTest(fused=fused, region=region):
                    owner, stage, accepted, _, _ = self.transaction_fixture()
                    before = stage.state_pool.clone(), stage.ctx_pool.clone()
                    inputs = getattr(stage, region + "_inputs")
                    inputs.kv_cache_block_id_device = (
                        inputs.kv_cache_block_id_device.long()
                    )
                    resolution = (
                        nullcontext()
                        if fused
                        else patch(
                            "rtp_llm.models_py.model_desc.qwen4_exp_runtime."
                            "ple_commit_metadata.begin_accepted_pair_resolution",
                            return_value=None,
                        )
                    )
                    with (
                        resolution,
                        self.assertRaisesRegex(RuntimeError, "must be int32"),
                    ):
                        owner.prepare_speculative_target_commit(accepted.int())
                    self.assertIsNone(owner.active_transaction.prepared_writes)
                    torch.testing.assert_close(
                        stage.state_pool, before[0], atol=0, rtol=0
                    )
                    torch.testing.assert_close(
                        stage.ctx_pool, before[1], atol=0, rtol=0
                    )
                    owner.finish_speculative_target_commit(False)

    @unittest.skipUnless(
        torch.cuda.get_device_capability() == (12, 0), "fused metadata requires SM120"
    )
    def test_graph_boundary_slot_matches_reference_across_independent_tables(self):
        from rtp_llm.models_py.model_desc.qwen4_exp_runtime.ple_commit_metadata import (
            begin_accepted_pair_resolution,
        )

        owner, stage, accepted, _, _ = self.transaction_fixture(batch=7)
        transaction = owner.active_transaction
        transaction.graph_key = 1
        # Include negative and zero prefixes, exact page alignment, crossings,
        # different state/context strides, and slots parked on a final page.
        stage.prefixes.copy_(
            torch.tensor([-1, 0, 127, 128, 129, 255, 256], device="cuda")
        )
        stage.state_pool = stage.state_pool.repeat(3, 1, 1)
        stage.ctx_pool = stage.ctx_pool.repeat(3, 1)
        table = torch.arange(1, 22, device="cuda", dtype=torch.int32).reshape(7, 3)
        stage.state_inputs.kv_cache_block_id_device = table.repeat_interleave(2, dim=1)[
            :, ::2
        ]
        stage.ctx_inputs.kv_cache_block_id_device = table.flip(1).repeat_interleave(
            3, dim=1
        )[:, ::3]
        stage.state_inputs.kv_cache_block_id_device[2, 0] = 0
        stage.ctx_inputs.kv_cache_block_id_device[5, 1] = 1000
        for n in (2, 3, 4):
            accepted.fill_(n)
            resolution = begin_accepted_pair_resolution(transaction, accepted.int())
            _, state_rows, ctx_rows = resolution.pending[0]
            golden = owner._prepare_boundary_slots(
                stage, resolution.accepted, state_rows, ctx_rows, 4, graph_capture=True
            )[0]
            result = owner._prepare_boundary_slots(
                stage,
                resolution.accepted,
                state_rows,
                ctx_rows,
                4,
                graph_capture=True,
                resolved_slot=resolution.boundary_slot,
            )[0]
            resolution.verify()
            for field in vars(golden):
                self.assertTrue(
                    torch.equal(getattr(golden, field), getattr(result, field)), field
                )

    def test_rollback_retry_refreshes_distinct_boundary_and_final_pages(self):
        owner, stage, _, _, _ = self.transaction_fixture(batch=3)
        stage.state_pool = stage.state_pool.repeat(2, 1, 1)
        stage.ctx_pool = stage.ctx_pool.repeat(2, 1)
        table = torch.arange(1, 10, device="cuda", dtype=torch.int32).reshape(3, 3)
        stage.state_inputs.kv_cache_block_id_device = table
        stage.ctx_inputs.kv_cache_block_id_device = table.flip(0).contiguous()
        before_state, before_context = stage.state_pool.clone(), stage.ctx_pool.clone()
        for attempt, lengths in enumerate(((1, 2, 4), (4, 1, 2), (2, 4, 1))):
            with self.subTest(accepted=lengths):
                owner.active_transaction = _PLETargetTransaction(
                    3, 4, stage.prefixes, frozenset({1}), {1: stage}
                )
                accepted = torch.tensor(lengths, device="cuda", dtype=torch.int32)
                owner.prepare_speculative_target_commit(accepted)
                self.assertTrue(torch.equal(stage.state_pool, before_state))
                self.assertTrue(torch.equal(stage.ctx_pool, before_context))
                owner.finish_speculative_target_commit(True)
                expected_state, expected_context = (
                    before_state.clone(),
                    before_context.clone(),
                )
                # Prefix 127 crosses the 128-token boundary after one token.
                # Check each page against independent history concatenation.
                for row, count in enumerate(lengths):
                    final_page = (127 + count - 1) // stage.page_size
                    for page, tokens in {0: 1, final_page: count}.items():
                        state_block = int(table[row, page].item())
                        context_block = int(
                            stage.ctx_inputs.kv_cache_block_id_device[row, page].item()
                        )
                        expected_state[state_block] = torch.cat(
                            (
                                stage.initial_state[row],
                                stage.candidate_state_inputs[row, :tokens],
                            )
                        )[-stage.initial_state.shape[1] :]
                        expected_context[context_block] = torch.cat(
                            (
                                stage.initial_context[row],
                                stage.candidate_ids[row, :tokens],
                            )
                        )[-stage.initial_context.shape[1] :]
                self.assertTrue(torch.equal(stage.state_pool, expected_state))
                self.assertTrue(torch.equal(stage.ctx_pool, expected_context))
                if attempt < 2:
                    owner.finish_speculative_target_commit(False)
                    owner.finish_speculative_target_commit(False)
                    self.assertTrue(torch.equal(stage.state_pool, before_state))
                    self.assertTrue(torch.equal(stage.ctx_pool, before_context))
                else:
                    owner.finalize_speculative_target_commit()
                self.assertIsNone(owner.active_transaction)


if __name__ == "__main__":
    unittest.main()
