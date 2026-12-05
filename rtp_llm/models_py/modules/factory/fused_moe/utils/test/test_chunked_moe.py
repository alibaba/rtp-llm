import itertools
import tempfile
import unittest
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn

from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.workspace import (
    MoeWorkspace,
    workspace_for,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe import (
    _mega_output_capacity,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
    DEFAULT_MOE_CHUNK_TOKENS,
    ChunkedFp8Fp4MoeLayer,
    cp_padded_tokens_per_rank_bound,
    moe_decode_forward,
    planned_moe_tokens,
    resolve_moe_max_tokens_per_rank,
    run_moe_chunks,
    synchronized_moe_chunk_plan,
)
from rtp_llm.models_py.utils.expert_load_monitor import ExpertLoadContext
from rtp_llm.models_py.utils.profiler import (
    disable_record_function_ranges,
    record_function_ranges_enabled,
)


def _mixed_phase_worker(rank, rendezvous):
    from rtp_llm.models_py.model_desc.glm5 import Glm5ModelBase

    torch.distributed.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        model = SimpleNamespace(moe_config=SimpleNamespace(moe_strategy="mega_moe"))
        layers = [SimpleNamespace(_prepared_policy=object(), _is_decode_role=False)]
        # A long prefill peer, pure decode, then an empty peer next to prefill.
        for counts, phases, expected_chunks in (
            ((11, 1), (True, False), 3),
            ((2, 3), (False, False), 1),
            ((0, 9), (False, True), 3),
        ):
            tokens = counts[rank]
            allow_graph = Glm5ModelBase.prepare_moe_forward(model, tokens, phases[rank])
            assert allow_graph == (not any(phases))
            planned_tokens, any_prefill = model._moe_forward_plan
            assert planned_tokens == max(counts)
            x = torch.ones(tokens, 4)
            calls = []

            def execute(start, end, out):
                # Model the symmetric kernel rendezvous: extra/missing calls
                # on either rank time out instead of silently passing.
                torch.distributed.barrier()
                calls.append((start, end))
                return x[start:end] * 3

            with synchronized_moe_chunk_plan(
                layers,
                tokens,
                x.device,
                is_decode_forward=not any_prefill,
                synchronized_tokens=planned_tokens,
            ):
                result = run_moe_chunks(
                    x, 4, execute, is_decode_forward=not any_prefill
                )
            assert len(calls) == expected_chunks, calls
            torch.testing.assert_close(result, x * 3)
    finally:
        torch.distributed.destroy_process_group()


class MixedPhaseMoeTest(unittest.TestCase):
    def test_prefill_decode_and_empty_ranks_share_kernel_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _mixed_phase_worker,
                args=("file://" + directory + "/rendezvous",),
                nprocs=2,
                join=True,
            )


class _FakeMoe(nn.Module):
    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity
        # Specialized layers still own chunking when the legacy executor has
        # no prepared policy. Match the real wrapper chain in stack-plan tests.
        self.fused_moe = SimpleNamespace(
            fused_experts=SimpleNamespace(_prepared_policy=None)
        )
        self.token_chunks = []
        self.input_id_chunks = []
        self.output_buffers = []
        self.ranges_enabled = []

    def forward(
        self,
        x,
        input_ids,
        expert_load=None,
        observer=None,
        out=None,
    ):
        if x.size(0) > self.capacity:
            raise RuntimeError("chunk overflow")
        self.token_chunks.append(x.size(0))
        self.input_id_chunks.append(None if input_ids is None else input_ids.clone())
        self.ranges_enabled.append(record_function_ranges_enabled())
        if expert_load is not None:
            expert_load.expert_token_counts.add_(
                torch.tensor([x.size(0), x.size(0) * 2])
            )
        result = x * 3
        if out is not None:
            out.copy_(result)
            result = out
            self.output_buffers.append(out)
        if observer is not None:
            observer("final_y", result)
        return result


def _fake_layer(dim=4, capacity=5, is_decode_role=False, moe_workspace=None):
    layer = ChunkedFp8Fp4MoeLayer.__new__(ChunkedFp8Fp4MoeLayer)
    nn.Module.__init__(layer)
    layer.layer_id = 0
    layer.dim = dim
    layer.max_tokens_per_rank = capacity
    layer._is_decode_role = is_decode_role
    layer.chunking_enabled = True
    layer._observer_factory = None
    layer._record_function_scope = nullcontext
    layer._moe_workspace = (
        moe_workspace if moe_workspace is not None else MoeWorkspace()
    )
    layer._moe = _FakeMoe(capacity)
    layer.strategy_name = "local_loop"
    return layer


class ChunkedMoeTest(unittest.TestCase):
    def test_public_runner_preserves_backend_output_for_single_chunk(self):
        x = torch.ones(3, 4)
        expected = x * 2
        call = mock.Mock(return_value=expected)
        with mock.patch(
            "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer.synchronize_moe_chunk_tokens"
        ) as sync:
            actual = run_moe_chunks(x, 4, call, synchronized_tokens=3)
        self.assertIs(actual, expected)
        call.assert_called_once_with(0, 3, None)
        sync.assert_not_called()

    def test_public_runner_copies_results_and_keeps_peer_chunk_count(self):
        x = torch.arange(20, dtype=torch.float32).view(5, 4)
        calls = []

        def call(start, end, out):
            calls.append((start, end))
            self.assertIsNotNone(out)
            return x[start:end] * 3

        with mock.patch(
            "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer.synchronize_moe_chunk_tokens",
            return_value=11,
        ) as sync:
            actual = run_moe_chunks(x, 4, call)
        sync.assert_called_once_with(5, x.device)
        self.assertEqual(calls, [(0, 4), (4, 5), (5, 5)])
        torch.testing.assert_close(actual, x * 3)

    def test_public_runner_executes_all_chunks_on_empty_rank(self):
        x = torch.empty(0, 4)
        calls = []

        def call(start, end, out):
            calls.append((start, end))
            out.copy_(x)

        actual = run_moe_chunks(x, 4, call, synchronized_tokens=9)
        self.assertEqual(calls, [(0, 0), (0, 0), (0, 0)])
        self.assertEqual(actual.shape, x.shape)

    def test_public_runner_keeps_supplied_output_for_inplace_callbacks(self):
        x = torch.arange(20, dtype=torch.float32).view(5, 4)
        for capacity in (3, 8):
            with self.subTest(capacity=capacity):
                output = torch.empty_like(x)

                def call(start, end, out):
                    out.copy_(x[start:end] * 2)

                actual = run_moe_chunks(
                    x, capacity, call, synchronized_tokens=5, out=output
                )
                self.assertIs(actual, output)
                torch.testing.assert_close(actual, x * 2)
    def test_monitor_context_sums_chunks_until_next_step_reset(self):
        layer = _fake_layer(capacity=3)
        counts = torch.zeros((2,), dtype=torch.int32)
        context = ExpertLoadContext(counts)
        output = layer(torch.ones(7, 4), expert_load=context)
        self.assertEqual(counts.tolist(), [7, 14])
        torch.testing.assert_close(output, torch.full((7, 4), 3.0))
        layer(torch.ones(2, 4), expert_load=context)
        self.assertEqual(counts.tolist(), [9, 18])
        counts.zero_()
        layer(torch.ones(2, 4), expert_load=context)
        self.assertEqual(counts.tolist(), [2, 4])
        layer(torch.ones(1, 4), expert_load=None)
        self.assertEqual(counts.tolist(), [2, 4])

    def test_observer_receives_positions_for_each_chunk(self):
        layer = _fake_layer(dim=2, capacity=3)
        records = []

        def factory(positions):
            def observe(kind, tensor):
                records.append((kind, positions.clone(), tensor.clone()))

            return observe

        layer._observer_factory = factory
        x = torch.arange(14, dtype=torch.float32).view(7, 2)
        layer(x, positions=torch.arange(7), expert_load=None)
        self.assertEqual(
            [p.tolist() for _, p, _ in records], [[0, 1, 2], [3, 4, 5], [6]]
        )
        torch.testing.assert_close(torch.cat([t for _, _, t in records]), x * 3)

    def test_caller_controls_profiling_scope(self):
        layer = _fake_layer()
        layer._record_function_scope = disable_record_function_ranges
        layer(torch.ones(7, 4), expert_load=None)
        self.assertEqual(layer._moe.ranges_enabled, [False, False])
        self.assertTrue(record_function_ranges_enabled())

    def test_disabled_chunking_skips_stack_and_layer_synchronization(self):
        layer = _fake_layer()
        layer.strategy_name = "mega_moe_se"
        layer.chunking_enabled = False
        with (
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.all_reduce") as sync,
        ):
            with synchronized_moe_chunk_plan([layer], 3, torch.device("cpu")):
                layer(torch.ones(3, 4), expert_load=None)
        sync.assert_not_called()

    def test_prefill_budget_shrinks_to_moe_chunk_capacity(self):
        self.assertEqual(
            resolve_moe_max_tokens_per_rank(1048576, 65536, 1, 8, chunk_tokens=4096),
            4096,
        )

    def test_cp_prefill_budget_is_partitioned_before_chunking(self):
        self.assertEqual(
            resolve_moe_max_tokens_per_rank(1048576, 8192, 4, 8, chunk_tokens=65536),
            2048,
        )

    def test_chunk_helpers(self):
        self.assertEqual(cp_padded_tokens_per_rank_bound(200002, 4), 50002)
        self.assertEqual(
            resolve_moe_max_tokens_per_rank(
                200002, 200002, 4, 8, chunking_enabled=False
            ),
            50002,
        )
        self.assertEqual(
            resolve_moe_max_tokens_per_rank(200002, 200002, 4, 8),
            DEFAULT_MOE_CHUNK_TOKENS,
        )

    def test_cp_budget_covers_independently_padded_requests(self):
        for cp_size in (2, 3, 4):
            for lengths in itertools.product(range(1, 10), repeat=3):
                padded_local = sum(
                    2 * ((length + 2 * cp_size - 1) // (2 * cp_size))
                    for length in lengths
                )
                capacity = resolve_moe_max_tokens_per_rank(
                    9,
                    sum(lengths),
                    cp_size,
                    8,
                    max_context_batch_size=3,
                    chunking_enabled=False,
                )
                self.assertGreaterEqual(capacity, padded_local)
        self.assertEqual(
            resolve_moe_max_tokens_per_rank(
                4096, 12288, 2, 8, max_context_batch_size=3, chunk_tokens=4096
            ),
            4096,
        )

    def test_nonchunked_forward_reuses_final_output_storage(self):
        shared_ws = MoeWorkspace()
        draft_ws = MoeWorkspace()
        sub_ws = shared_ws.get_or_create(dict)
        self.assertIs(
            workspace_for(SimpleNamespace(moe_workspace=shared_ws)), shared_ws
        )
        layer = _fake_layer(dim=3, capacity=5, moe_workspace=shared_ws)
        layer2 = _fake_layer(dim=3, capacity=5, moe_workspace=shared_ws)
        draft_layer = _fake_layer(dim=3, capacity=5, moe_workspace=draft_ws)
        x = torch.arange(4 * 3, dtype=torch.float32).view(4, 3)

        first = layer(x, expert_load=None)
        bucket = shared_ws._caches[("fp8_fp4_final_out", x.device.type, x.device.index)]
        self.assertEqual(bucket[(3, x.dtype)].size(0), layer.max_tokens_per_rank)
        second = layer2(x + 1, expert_load=None)
        draft_out = draft_layer(x + 5, expert_load=None)

        self.assertTrue(torch.equal(second, (x + 1) * 3))
        self.assertTrue(torch.equal(draft_out, (x + 5) * 3))
        self.assertEqual(
            first.untyped_storage().data_ptr(),
            second.untyped_storage().data_ptr(),
        )
        # Distinct model owners isolate final outputs so draft never clobbers target.
        self.assertNotEqual(
            draft_out.untyped_storage().data_ptr(),
            second.untyped_storage().data_ptr(),
        )
        # Caching in MoeWorkspace preserves keyed get_or_create coexistence.
        self.assertIs(shared_ws.get_or_create(dict), sub_ws)
        self.assertTrue(
            all(
                buf.untyped_storage().data_ptr() == second.untyped_storage().data_ptr()
                for buf in layer._moe.output_buffers + layer2._moe.output_buffers
            )
        )

        # Eager and graph contexts share the device bucket, and graph growth
        # retains retired buffers so captured pointers stay valid.
        with mock.patch.object(shared_ws, "is_graph_context", return_value=True):
            graph_small = layer._get_or_create_final_out(2, 3, x.dtype, x.device)
            graph_large = layer._get_or_create_final_out(9, 3, x.dtype, x.device)
        self.assertIsNot(graph_small, graph_large)
        self.assertIn(graph_small, shared_ws._retired_graph_buffers)
        self.assertEqual(
            graph_small.untyped_storage().data_ptr(),
            shared_ws._retired_graph_buffers[-1].untyped_storage().data_ptr(),
        )

    def test_speculative_decode_budget_accounts_for_generated_tokens(self):
        self.assertEqual(
            resolve_moe_max_tokens_per_rank(
                1048576,
                1048576,
                4,
                1024,
                is_decode_role=True,
                is_speculative=True,
                gen_num_per_cycle=4,
            ),
            5120,
        )

    def test_non_speculative_decode_budget_uses_one_token_per_request(self):
        self.assertEqual(
            resolve_moe_max_tokens_per_rank(
                1048576,
                1048576,
                4,
                1024,
                is_decode_role=True,
                is_speculative=False,
                gen_num_per_cycle=4,
            ),
            1024,
        )

    def test_chunking_preserves_tokens_and_input_ids(self):
        layer = _fake_layer(dim=3, capacity=5)
        x = torch.arange(17 * 3, dtype=torch.float32).view(17, 3)
        input_ids = torch.arange(100, 117)
        output = layer(x, input_ids=input_ids, expert_load=None)
        self.assertTrue(torch.equal(output, x * 3))
        self.assertEqual(layer._moe.token_chunks, [5, 5, 5, 2])
        self.assertEqual(
            [chunk.tolist() for chunk in layer._moe.input_id_chunks],
            [
                [100, 101, 102, 103, 104],
                [105, 106, 107, 108, 109],
                [110, 111, 112, 113, 114],
                [115, 116],
            ],
        )
        self.assertEqual(len(layer._moe.output_buffers), 4)
        output_storage = output.untyped_storage().data_ptr()
        for buf in layer._moe.output_buffers:
            self.assertEqual(buf.untyped_storage().data_ptr(), output_storage)

    def test_decode_rejects_oversized_input(self):
        layer = _fake_layer(capacity=4, is_decode_role=True)
        with self.assertRaisesRegex(ValueError, "decode MoE input tokens=5"):
            layer(torch.zeros(5, 4), input_ids=torch.arange(5), expert_load=None)
        self.assertEqual(layer._moe.token_chunks, [])

    def test_pdfusion_decode_forward_skips_world_token_sync(self):
        layer = _fake_layer(capacity=4)
        layer.strategy_name = "mega_moe_se"
        with (
            mock.patch(
                "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer.dist.is_available",
                return_value=True,
            ),
            mock.patch(
                "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer.dist.is_initialized",
                return_value=True,
            ),
            mock.patch(
                "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer.dist.all_reduce"
            ) as all_reduce,
        ):
            output = layer(
                torch.ones(3, 4),
                input_ids=torch.arange(3),
                is_decode_forward=True,
                expert_load=None,
            )

        all_reduce.assert_not_called()
        self.assertEqual(layer._moe.token_chunks, [3])
        self.assertTrue(torch.equal(output, torch.full((3, 4), 3.0)))

    def test_pdfusion_decode_forward_does_not_chunk_oversized_input(self):
        layer = _fake_layer(capacity=4)
        with self.assertRaisesRegex(ValueError, "decode MoE input tokens=5"):
            layer(
                torch.zeros(5, 4),
                input_ids=torch.arange(5),
                is_decode_forward=True,
                expert_load=None,
            )
        self.assertEqual(layer._moe.token_chunks, [])

    def test_input_ids_are_optional(self):
        layer = _fake_layer(dim=3, capacity=5)
        x = torch.arange(7 * 3, dtype=torch.float32).view(7, 3)
        output = layer(x, expert_load=None)
        self.assertTrue(torch.equal(output, x * 3))
        self.assertEqual(layer._moe.token_chunks, [5, 2])
        self.assertEqual(layer._moe.input_id_chunks, [None, None])

    def test_cuda_graph_capture_rejects_oversized_input(self):
        layer = _fake_layer(capacity=4)
        with mock.patch.object(torch.cuda, "is_available", return_value=True):
            with mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ):
                with self.assertRaisesRegex(
                    ValueError, "CUDA graph capture MoE input tokens=5"
                ):
                    layer(
                        torch.zeros(5, 4), input_ids=torch.arange(5), expert_load=None
                    )
        self.assertEqual(layer._moe.token_chunks, [])

    def test_input_ids_must_match_flattened_tokens(self):
        layer = _fake_layer(dim=2, capacity=4)
        with self.assertRaisesRegex(ValueError, "input_ids has 4 tokens, expected 5"):
            layer(torch.zeros(5, 2), input_ids=torch.arange(4), expert_load=None)

    def test_mega_output_capacity_uses_aligned_buffer_capacity(self):
        buffer = type("Buffer", (), {"num_max_tokens_per_rank": 384})()
        self.assertEqual(_mega_output_capacity(buffer, 17), 384)

    def test_synchronizes_chunk_plan_once_for_the_layer_stack(self):
        first = _fake_layer()
        second = _fake_layer()
        first.strategy_name = "mega_moe_se"
        second.strategy_name = "mega_moe_se"
        layers = [SimpleNamespace(ffn=first), SimpleNamespace(ffn=second)]

        def set_remote_max(token_count, **_):
            token_count.fill_(9)

        with (
            mock.patch(
                "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer.dist.is_available",
                return_value=True,
            ),
            mock.patch(
                "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer.dist.is_initialized",
                return_value=True,
            ),
            mock.patch(
                "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer.dist.all_reduce",
                side_effect=set_remote_max,
            ) as all_reduce,
        ):
            with synchronized_moe_chunk_plan(layers, 3, torch.device("cpu")):
                self.assertEqual(
                    first._synchronized_chunk_tokens(3, torch.device("cpu")), 9
                )
                self.assertEqual(
                    second._synchronized_chunk_tokens(3, torch.device("cpu")), 9
                )
                first(torch.ones(3, 4))
                second(torch.ones(3, 4))

        all_reduce.assert_called_once()
        self.assertEqual(first._moe.token_chunks, [3, 0])
        self.assertEqual(second._moe.token_chunks, [3, 0])

    def test_cp_executor_does_not_exchange_stack_plan(self):
        layer = _fake_layer(capacity=4)
        layer.strategy_name = "fp8_fp4_pure_cp"
        x = torch.empty(0, 4)
        with (
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.all_reduce") as reduce,
        ):
            with synchronized_moe_chunk_plan([SimpleNamespace(ffn=layer)], 0, x.device):
                self.assertIsNone(planned_moe_tokens())
                self.assertEqual(layer(x).shape, x.shape)
            reduce.assert_not_called()

    def test_single_round_executor_uses_chunk_policy_in_forward(self):
        layer = _fake_layer(capacity=4)
        layer.strategy_name = "test_single_round"
        layer.fused_moe.fused_experts.single_round_dispatch = True
        layer._moe.capacity = 9  # The transport has its own round capacity.
        x = torch.ones(9, 4)
        torch.testing.assert_close(layer(x), x * 3)
        self.assertEqual(layer._moe.token_chunks, [9])

        with synchronized_moe_chunk_plan([layer], 9, x.device, is_decode_forward=True):
            self.assertTrue(moe_decode_forward())
            torch.testing.assert_close(layer(x), x * 3)
        self.assertFalse(moe_decode_forward())
        self.assertEqual(layer._moe.token_chunks, [9, 9])

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ),
            self.assertRaisesRegex(
                ValueError, "CUDA graph capture.*max_tokens_per_rank"
            ),
        ):
            layer(x)
        self.assertEqual(layer._moe.token_chunks, [9, 9])

    def test_mega_fp8_stack_plan_does_not_add_standalone_collectives(self):
        layer = _fake_layer()
        layer.strategy_name = "mega_moe_fp8"
        x = torch.ones(3, 4)
        with (
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.all_reduce") as reduce,
        ):
            layer(x)
            reduce.assert_not_called()
            with synchronized_moe_chunk_plan([layer], 3, x.device):
                self.assertEqual(planned_moe_tokens(), 3)
                layer(x)
            self.assertEqual(reduce.call_count, 1)

    def test_mixed_non_mega_layer_ignores_synchronized_token_count(self):
        mega = _fake_layer()
        local = _fake_layer()
        mega.strategy_name = "mega_moe_se"
        local.strategy_name = "local_loop"
        layers = [SimpleNamespace(ffn=mega), SimpleNamespace(ffn=local)]

        def set_remote_max(token_count, **_):
            token_count.fill_(9)

        with (
            mock.patch(
                "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer.dist.is_available",
                return_value=True,
            ),
            mock.patch(
                "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer.dist.is_initialized",
                return_value=True,
            ),
            mock.patch(
                "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer.dist.all_reduce",
                side_effect=set_remote_max,
            ),
        ):
            with synchronized_moe_chunk_plan(layers, 3, torch.device("cpu")):
                self.assertEqual(
                    mega._synchronized_chunk_tokens(3, torch.device("cpu")), 9
                )
                self.assertEqual(
                    local._synchronized_chunk_tokens(3, torch.device("cpu")), 3
                )


if __name__ == "__main__":
    unittest.main()
