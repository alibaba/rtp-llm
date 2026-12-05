import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import rtp_llm.models_py.model_desc.deepseek_v41_base_dspark_model as dspark_model_module
from rtp_llm.models_py.model_desc.deepseek_v41_base_dspark_model import (
    DeepSeekV4DSparkModel,
)
from rtp_llm.models_py.speculative.dspark_proposer_mixin import map_context_rows
from rtp_llm.ops.compute_ops import PyModelInputs


def _dspark_harness(gamma: int = 5) -> DeepSeekV4DSparkModel:
    model = DeepSeekV4DSparkModel.__new__(DeepSeekV4DSparkModel)
    model._commit_wkv_projection = None
    model._gen_num_per_cycle = gamma
    model._dspark_query_width = gamma
    model._dspark_commit_cp_enabled = False
    model._dspark_kv_cache_sharded = False
    model.tp_size = 2
    model.tp_rank = 0
    model._v4_args = type(
        "Args", (), {"window_size": 128, "dim": 8, "vocab_size": 17}
    )()
    return model


class DSparkCudaGraphContractTest(unittest.TestCase):
    def test_cp_commit_gather_preserves_metadata_and_kv_shapes(self) -> None:
        from rtp_llm.models_py.distributed import collective_torch

        shards = (
            (torch.arange(6, dtype=torch.int32)[1:], True),
            (torch.arange(5, dtype=torch.int32), True),
            (torch.arange(0, 5 * 1024, 2, dtype=torch.bfloat16).reshape(5, 512), False),
        )
        for shard, retain in shards:
            expected = torch.cat([shard + rank for rank in range(4)])
            for use_fast_path in (True, False):
                with (
                    patch.object(
                        dspark_model_module,
                        "try_commit_all_gather",
                        return_value=expected if use_fast_path else None,
                    ) as fast,
                    patch.object(
                        collective_torch, "all_gather", return_value=expected
                    ) as fallback,
                ):
                    actual = dspark_model_module._gather_commit_shards(
                        shard, retain=retain
                    )
                    self.assertEqual(actual.shape, (20, *shard.shape[1:]))
                    self.assertEqual(actual.dtype, shard.dtype)
                    (arg,) = fast.call_args.args
                    self.assertIs(arg, shard)
                    self.assertEqual(fast.call_args.kwargs, {"retain": retain})
                    if use_fast_path:
                        fallback.assert_not_called()
                    else:
                        fallback.assert_called_once()
                        (local,), kwargs = fallback.call_args
                        self.assertIs(local, shard)
                        self.assertEqual(kwargs, {"group": collective_torch.Group.TP})
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_only_eager_cp_prefill_commit_reuses_the_workspace(self) -> None:
        model = _dspark_harness()
        model._dspark_commit_cp_enabled = True
        model.tp_size = 4
        model.kv_cache = object()
        device = torch.device("cuda", 0)
        model._forward_device = Mock(return_value=device)
        model.run_commit_step = Mock()
        for fields, should_reuse in (
            ({}, True),
            ({"is_prefill": False}, False),
            ({"is_target_verify": True}, False),
            ({"is_cuda_graph": True}, False),
            ({"context_parallel_info": None}, False),
        ):
            with self.subTest(fields=fields):
                attn = {
                    "is_prefill": True,
                    "is_target_verify": False,
                    "is_cuda_graph": False,
                    "context_parallel_info": SimpleNamespace(
                        prefill_qkv_padding_mask=torch.ones(20)
                    ),
                }
                attn.update(fields)
                inputs = SimpleNamespace(attention_inputs=SimpleNamespace(**attn))
                with patch.object(
                    dspark_model_module,
                    "reuse_prefill_cp_collectives",
                    return_value=nullcontext(),
                ) as reuse:
                    result = model.forward_commit(inputs)
                self.assertIs(result, model.run_commit_step.return_value)
                model.run_commit_step.assert_called_with(inputs, device)
                if should_reuse:
                    reuse.assert_called_once_with(device, cp_size=model.tp_size)
                else:
                    reuse.assert_not_called()

    def test_cp_swa_uses_logical_entries_without_byte_padding(self) -> None:
        model = _dspark_harness()
        model.kv_cache = SimpleNamespace(get_entries_per_block=lambda _tag: 136)
        attn = SimpleNamespace(
            _ensure_freqs_cis_bound=lambda: None,
            _swa_entries_per_block=lambda: 160,
            _pool_view_3d_fp8=lambda _region: None,
        )
        model.v4 = SimpleNamespace(layers=[SimpleNamespace(attn=attn)])
        with (
            patch.object(
                dspark_model_module, "cached_swa_region", return_value="swa_kv"
            ),
            patch.object(
                dspark_model_module, "bind_attn_cache", return_value=nullcontext()
            ),
        ):
            with model._swa_cache_bound(0, torch.tensor([[1]], dtype=torch.int32)) as (
                _,
                entries,
                _,
            ):
                self.assertEqual(entries, 136)

    def test_prefill_host_plan_keeps_gathered_rows_and_is_shared_only_in_forward(self):
        host = torch.tensor([[2, 7], [9, 2]], dtype=torch.int32)
        table = host.clone()
        cp = object()
        requests = torch.tensor([1, -1, 0, 1], dtype=torch.int32)
        positions = torch.tensor([11, -1, 3, 12], dtype=torch.int32)
        ends = torch.tensor([4, 13], dtype=torch.int32)
        attn = SimpleNamespace(
            _cp_ctx=cp,
            _swa_cp_byte_sliced=lambda: True,
            _pool_raw_u8=lambda _: torch.empty(13, 4096, dtype=torch.uint8),
        )
        planned = (object(), object())
        cache = {}
        with (
            patch(
                "rtp_llm.models_py.modules.dsv41.fp8._v41_swa_metadata.try_host_slot_metadata",
                return_value=planned,
            ) as planner,
            patch.object(
                dspark_model_module,
                "compute_swa_slot_mapping_from_positions",
                side_effect=AssertionError("synchronous compaction fallback"),
            ),
        ):
            for _ in range(3):
                result = DeepSeekV4DSparkModel._commit_slot_metadata(
                    attn,
                    table,
                    requests,
                    positions,
                    ends,
                    136,
                    512,
                    cache,
                    host_block_table=host,
                )
                self.assertIs(result, planned)
            planner.assert_called_once()
            args, kwargs = planner.call_args
            self.assertIs(args[0], table)
            self.assertIs(args[1], host)
            self.assertIs(args[2], cp)
            self.assertIs(kwargs["request_ids"], requests)
            self.assertIs(kwargs["positions"], positions)
            DeepSeekV4DSparkModel._commit_slot_metadata(
                attn,
                table,
                requests,
                positions,
                ends,
                136,
                512,
                {},
                host_block_table=host,
            )
            self.assertEqual(planner.call_count, 2)

    def test_forward_uses_fixed_role_entrypoints(self) -> None:
        model = _dspark_harness(gamma=3)
        model.v4 = SimpleNamespace(
            embed=SimpleNamespace(weight=torch.empty((1, 8), dtype=torch.bfloat16))
        )
        model.kv_cache = None
        model._dspark_width = 3
        model._dspark_hidden_dim = 8
        propose_inputs = PyModelInputs()
        propose_inputs.input_ids = torch.zeros(3, dtype=torch.int32)

        with self.assertRaises(RuntimeError):
            model.forward(propose_inputs)

        propose_outputs = model.forward_propose(propose_inputs)
        self.assertEqual(tuple(propose_outputs.hidden_states.shape), (3, 8))
        self.assertEqual(propose_outputs.hidden_states.dtype, torch.bfloat16)

        commit_inputs = PyModelInputs()
        commit_inputs.input_ids = torch.zeros(4, dtype=torch.int32)
        commit_outputs = model.forward_commit(commit_inputs)
        self.assertEqual(tuple(commit_outputs.hidden_states.shape), (0, 8))

    def test_padded_bucket_rows_have_no_attention_work(self) -> None:
        model = _dspark_harness()
        prefix_lengths = torch.tensor([10, 0], dtype=torch.int32)
        active = torch.tensor([True, False])
        # Row zero owns one physical block. Row one is CUDA-graph padding
        # and deliberately has no block allocation.
        block_table = torch.tensor([[1], [0]], dtype=torch.int32)

        indices, topk_length = model._build_noncausal_indices(
            prefix_lengths,
            active,
            block_table,
            entries_per_block=256,
            tokens_per_block=256,
        )

        self.assertEqual(tuple(indices.shape), (10, 256))
        self.assertEqual(topk_length.tolist(), [15, 0])
        self.assertTrue(torch.all(indices[5:] == -1))
        self.assertTrue(torch.all(indices[:5, :15] >= 0))

    def test_runtime_gamma_controls_query_width(self) -> None:
        model = _dspark_harness(gamma=3)
        prefix_lengths = torch.tensor([10, 0], dtype=torch.int32)
        active = torch.tensor([True, False])
        block_table = torch.tensor([[1], [0]], dtype=torch.int32)

        indices, topk_length = model._build_noncausal_indices(
            prefix_lengths,
            active,
            block_table,
            entries_per_block=256,
            tokens_per_block=256,
        )

        self.assertEqual(tuple(indices.shape), (6, 256))
        self.assertEqual(topk_length.tolist(), [13, 0])

    def test_proposal_metadata_fallback_preserves_padding(self) -> None:
        model = _dspark_harness(gamma=3)
        query_positions = torch.tensor([[10, 11, 12], [-1, -1, -1]])
        prefix_lengths = torch.tensor([10, 0], dtype=torch.int32)
        active = torch.tensor([True, False])
        block_table = torch.tensor([[1], [0]], dtype=torch.int32)
        cache = {}

        with patch.object(
            dspark_model_module, "try_build_dspark_metadata", return_value=None
        ):
            metadata = model._proposal_metadata(
                query_positions, prefix_lengths, active, block_table, 256, 256, cache
            )

        self.assertEqual(metadata.query_slots.tolist(), [266, 267, 268, -1, -1, -1])
        self.assertEqual(metadata.topk_length.tolist(), [13, 0])
        self.assertTrue(torch.all(metadata.global_indices[3:] == -1))
        self.assertEqual(cache, {})

    def test_proposal_metadata_reuse_is_scoped_to_forward_and_geometry(self) -> None:
        model = _dspark_harness(gamma=3)
        prefix_lengths = torch.tensor([10], dtype=torch.int32)
        query_positions = torch.tensor([[10, 11, 12]])
        active = torch.tensor([True])
        block_table = torch.tensor([[1]], dtype=torch.int32)
        cache = {}

        def build_reference(
            positions,
            prefixes,
            active_rows,
            table,
            *,
            entries_per_block,
            tokens_per_block,
            **_kwargs,
        ):
            indices, lengths = model._build_noncausal_indices(
                prefixes, active_rows, table, entries_per_block, tokens_per_block
            )
            slots = model._global_pool_slots(
                table,
                torch.zeros(3, dtype=torch.long),
                positions.reshape(-1),
                entries_per_block,
                tokens_per_block,
            )
            return dspark_model_module.DSparkMetadata(slots, indices, lengths)

        with patch.object(
            dspark_model_module,
            "try_build_dspark_metadata",
            side_effect=build_reference,
        ) as build:
            first = model._proposal_metadata(
                query_positions, prefix_lengths, active, block_table, 256, 256, cache
            )
            for _ in range(2):
                self.assertIs(
                    model._proposal_metadata(
                        query_positions,
                        prefix_lengths,
                        active,
                        block_table,
                        256,
                        256,
                        cache,
                    ),
                    first,
                )
            self.assertEqual(build.call_count, 1)

            other_geometry = model._proposal_metadata(
                query_positions, prefix_lengths, active, block_table, 134, 256, cache
            )
            self.assertEqual(other_geometry.query_slots.tolist(), [144, 145, 146])
            self.assertEqual(build.call_count, 2)

            next_forward = model._proposal_metadata(
                query_positions + 1,
                prefix_lengths + 1,
                active,
                block_table,
                256,
                256,
                {},
            )
            self.assertEqual(next_forward.query_slots.tolist(), [267, 268, 269])
            self.assertEqual(build.call_count, 3)

    def test_runtime_gamma_controls_output_width(self) -> None:
        model = _dspark_harness(gamma=3)
        model.init_dspark_proposer(
            width=3,
            noise_token_id=1,
            aux_feature_dim=24,
            hidden_dim=8,
        )

        outputs = model.dspark_empty_outputs(2, torch.device("cpu"))

        self.assertEqual(tuple(outputs.hidden_states.shape), (6, 8))

    def test_commit_metadata_reuses_only_matching_pool_geometry(self) -> None:
        from rtp_llm.models_py.modules.dsv41.fp8._swa_cp_byte_sliced import (
            build_cp_byte_sliced_slot_compaction,
        )

        table = torch.tensor([[2, 5], [2, 0]], dtype=torch.int32)
        # Gathered CP order, including padding and a shared physical page.
        requests = torch.tensor([0, 1, 0, -1, 0, 1], dtype=torch.int32)
        positions = torch.tensor([14, 14, 16, -1, 17, 15], dtype=torch.int32)
        ends = torch.tensor([18, 16], dtype=torch.int32)
        cache = {}
        compaction_calls = []

        def compact(slots, *, full_entries_per_block, **_kwargs):
            compaction_calls.append(slots)
            return build_cp_byte_sliced_slot_compaction(
                slots,
                full_entries_per_block,
                num_blocks=8,
                validation_site="test",
                negative_mode="skip_minus_one",
            )

        attention = SimpleNamespace(
            layer_id=0,
            _swa_cp_byte_sliced=lambda: True,
            _pool_raw_u8=lambda _region: torch.empty((8, 4), dtype=torch.uint8),
            _build_swa_cp_byte_compaction=compact,
        )

        def reference_slots(**kwargs):
            # Scalar reference preserves the last ring generation within
            # each logical block, rather than deduplicating request rows.
            entries = kwargs["pool_entries_per_block"]
            span = kwargs["tokens_per_block_for_block_table"]
            result = []
            for req, pos in zip(requests.tolist(), kwargs["positions"].tolist()):
                if req < 0 or pos < 0 or pos // span >= table.shape[1]:
                    result.append(-1)
                    continue
                end = min(((pos // span) + 1) * span, int(ends[req]))
                block = int(table[req, pos // span])
                result.append(
                    block * entries + pos % entries
                    if block > 0 and pos + entries >= end
                    else -1
                )
            return torch.tensor(result, dtype=torch.long)

        build_metadata = dspark_model_module.DeepSeekV4DSparkModel._commit_slot_metadata
        with patch.object(
            dspark_model_module,
            "compute_swa_slot_mapping_from_positions",
            side_effect=reference_slots,
        ) as mapper:
            first = build_metadata(
                attention, table, requests, positions, ends, 8, 16, cache
            )
            for layer_id in (1, 2):
                attention.layer_id = layer_id
                self.assertIs(
                    build_metadata(
                        attention, table, requests, positions, ends, 8, 16, cache
                    ),
                    first,
                )
            self.assertEqual(mapper.call_count, 1)
            self.assertEqual(len(compaction_calls), 1)
            self.assertEqual(first[0].tolist(), [22, 22, 40, -1, 41, 23])
            self.assertEqual(first[1].unique_blocks.tolist(), [2, 5])
            self.assertEqual(first[1].compact_slots.tolist(), [6, 6, 8, -1, 9, 7])

            # Different ring capacity or table span must build independently.
            other = build_metadata(
                attention, table, requests, positions, ends, 16, 16, cache
            )
            self.assertIsNot(first, other)
            self.assertEqual(other[0].tolist(), [46, 46, 80, -1, 81, 47])
            build_metadata(attention, table, requests, positions, ends, 8, 32, cache)
            self.assertEqual(mapper.call_count, 3)

            # A new forward can mutate the same input objects in place; a
            # new local dictionary must rebuild rather than key by identity.
            positions[0] = 13
            next_forward = build_metadata(
                attention, table, requests, positions, ends, 8, 16, {}
            )
            self.assertEqual(next_forward[0][0].item(), 21)
            self.assertEqual(mapper.call_count, 4)

            # Replicated caches never inherit a byte-sliced compaction.
            attention._swa_cp_byte_sliced = lambda: False
            replicated = build_metadata(
                attention, table, requests, positions, ends, 8, 16, cache
            )
            self.assertIsNone(replicated[1])
            self.assertEqual(mapper.call_count, 5)
            self.assertEqual(len(compaction_calls), 4)

    def test_commit_cache_lifetime_is_local_even_after_layer_failure(self) -> None:
        model = _dspark_harness()
        model.v4 = SimpleNamespace(layers=[object(), object(), object()])
        model.kv_cache = object()
        model._swa_block_table = lambda *_args: torch.tensor([[1]], dtype=torch.int32)
        contexts = []
        caches = []
        fail = False

        def commit_layer(layer_idx, *_args, **kwargs):
            cache = kwargs["metadata_by_geometry"]
            contexts.append(kwargs["cp_ctx"])
            caches.append(cache)
            if cache is not None:
                cache["test-marker"] = True
            if fail and layer_idx == 1:
                raise RuntimeError("injected layer failure")

        model._commit_layer_features = commit_layer
        rows = torch.zeros((2, 4), dtype=torch.bfloat16)
        req = torch.zeros(2, dtype=torch.int32)
        pos = torch.tensor([0, 1], dtype=torch.int32)
        ends = torch.tensor([2], dtype=torch.int32)
        inputs = SimpleNamespace(attention_inputs=object())
        cp = SimpleNamespace(cp_size=4, cp_rank=0, kv_cache_sharded=True)
        with (
            patch.object(
                dspark_model_module, "cached_swa_region", return_value="decoder_swa_kv"
            ),
            patch.object(
                dspark_model_module, "require_pool_tokens_per_block", return_value=16
            ),
            patch.object(
                dspark_model_module,
                "create_tagged_cache_store_writer",
                return_value=None,
            ),
            patch.object(
                dspark_model_module._profiler,
                "make_layer_forward_range",
                return_value=lambda _: nullcontext(),
            ),
            patch(
                "rtp_llm.models_py.distributed.collective_torch.all_gather",
                side_effect=lambda tensor, **_kwargs: torch.cat((tensor, tensor)),
            ),
        ):
            model.commit_feature_rows(rows, req, pos, ends, inputs, commit_ctx=cp)
            self.assertTrue(all(cache is caches[0] for cache in caches))
            self.assertTrue(all(context is cp for context in contexts))
            self.assertEqual(len(caches), 3)

            fail = True
            with self.assertRaisesRegex(RuntimeError, "injected layer failure"):
                model.commit_feature_rows(rows, req, pos, ends, inputs, commit_ctx=cp)
            self.assertIs(caches[3], caches[4])
            self.assertIsNot(caches[3], caches[0])

            fail = False
            model.commit_feature_rows(rows, req, pos, ends, inputs, commit_ctx=cp)
            self.assertIsNot(caches[5], caches[3])
            self.assertTrue(all(cache is caches[5] for cache in caches[5:8]))

            # Non-CP dense/graph commits keep the prior per-layer path.
            model.commit_feature_rows(rows, req, pos, ends, inputs)
            self.assertEqual(caches[8:], [None, None, None])

    def test_padded_graph_slot_maps_no_rows_with_prefix_sum_starts(self) -> None:
        # A graph bucket of two requests replays a one-request batch. Rows
        # are front-packed, so the padded slot's derived start equals the
        # packed span end and its zero length maps no rows; the buffer's
        # padding tail rows must all stay invalid.
        lengths = torch.tensor([3, 0], dtype=torch.int32)
        starts = (lengths.cumsum(0) - lengths).to(torch.int32)
        prefix = torch.tensor([10, 0], dtype=torch.int32)

        req, positions = map_context_rows(starts, lengths, prefix, row_count=12)

        self.assertEqual(req[:3].tolist(), [0, 0, 0])
        self.assertEqual(positions[:3].tolist(), [7, 8, 9])
        self.assertTrue(torch.all(req[3:] == -1))
        self.assertTrue(torch.all(positions[3:] == -1))

    def test_dense_verify_rows_map_full_fixed_width_blocks(self) -> None:
        # Decode-tail commit preserves every target verify row, independent
        # of rejection. Rows past the fixed-width batch span are graph-bucket
        # padding and must stay invalid.
        lengths = torch.tensor([4, 4], dtype=torch.int32)
        starts = (lengths.cumsum(0) - lengths).to(torch.int32)
        committed_ends = torch.tensor([123, 367], dtype=torch.int32)

        req, positions = map_context_rows(starts, lengths, committed_ends, row_count=12)

        expected_req = torch.full((12,), -1, dtype=torch.int32)
        expected_req[:4] = 0
        expected_req[4:8] = 1
        expected_positions = torch.full((12,), -1, dtype=torch.int32)
        expected_positions[:4] = torch.tensor([119, 120, 121, 122], dtype=torch.int32)
        expected_positions[4:8] = torch.tensor([363, 364, 365, 366], dtype=torch.int32)
        self.assertTrue(torch.equal(req, expected_req))
        self.assertTrue(torch.equal(positions, expected_positions))

    def test_cp_row_map_derives_from_forward_cp_metadata(self) -> None:
        model = _dspark_harness(gamma=3)
        model._dspark_commit_cp_enabled = True
        starts = torch.tensor([0], dtype=torch.int32)
        lengths = torch.tensor([4], dtype=torch.int32)
        committed_ends = torch.tensor([14], dtype=torch.int32)
        cp_ctx = SimpleNamespace(
            global_positions=torch.tensor([10, 13], dtype=torch.int64),
            local_is_real=torch.tensor([True, True]),
            req_id_per_token=torch.tensor([0, 0], dtype=torch.int32),
            cp_size=2,
            cp_rank=0,
            kv_cache_sharded=False,
        )
        cp_inputs = SimpleNamespace(
            attention_inputs=SimpleNamespace(
                context_parallel_info=SimpleNamespace(
                    prefill_qkv_padding_mask=torch.ones(4, dtype=torch.bool),
                    prefill_prefix_lengths_cpu=torch.tensor([10], dtype=torch.int32),
                ),
                prefix_lengths=torch.tensor([10], dtype=torch.int32),
                input_lengths_device=torch.tensor([2], dtype=torch.int32),
            )
        )

        with patch.object(
            dspark_model_module, "build_cp_context_for_forward", return_value=cp_ctx
        ) as build_mock:
            req, positions, commit_ctx = model.map_commit_rows(
                starts, lengths, committed_ends, row_count=2, inputs=cp_inputs
            )

        self.assertEqual(req.tolist(), [0, 0])
        self.assertEqual(positions.tolist(), [10, 13])
        # The derived ctx travels as a return value, never as model state.
        self.assertIs(commit_ctx, cp_ctx)
        # The ctx is derived from THIS forward's metadata, sized by its rows.
        self.assertEqual(build_mock.call_args.args[3], 2)
        self.assertIs(
            build_mock.call_args.kwargs["prefix_lengths_host"],
            cp_inputs.attention_inputs.context_parallel_info.prefill_prefix_lengths_cpu,
        )
        self.assertIs(
            build_mock.call_args.kwargs["chunk_lengths_device"],
            cp_inputs.attention_inputs.input_lengths_device,
        )

        # A dense forward (no CP-split prefill stream) uses the packed layout
        # even on a CP-enabled engine.
        dense_inputs = SimpleNamespace(
            attention_inputs=SimpleNamespace(
                context_parallel_info=None,
                prefix_lengths=torch.tensor([10], dtype=torch.int32),
            )
        )
        req, positions, commit_ctx = model.map_commit_rows(
            starts, lengths, committed_ends, row_count=4, inputs=dense_inputs
        )

        self.assertEqual(req.tolist(), [0, 0, 0, 0])
        self.assertEqual(positions.tolist(), [10, 11, 12, 13])
        self.assertIsNone(commit_ctx)

    def test_cuda_graph_metadata_owner_is_persistent(self) -> None:
        model = _dspark_harness()
        metadata = model.prepare_fmha_impl(inputs=None, is_cuda_graph=True)

        self.assertIsNotNone(metadata)
        self.assertFalse(metadata._sched_meta_capturing)
        self.assertEqual(metadata.sched_meta_cache, {})
        self.assertTrue(metadata.support_cuda_graph())
        self.assertTrue(metadata.cuda_graph_uses_device_metadata)
        self.assertTrue(metadata.cuda_graph_preparation_in_graph)
        metadata.prepare_cuda_graph(None)

    def test_capture_transitions_rebuild_the_schedule(self) -> None:
        metadata = _dspark_harness().prepare_fmha_impl(None, is_cuda_graph=True)
        key = (2, None)
        metadata.sched_meta_cache[key] = object()
        captured, eager = object(), object()
        create = Mock(side_effect=[(captured, None), (eager, None)])
        with (
            patch.dict(
                sys.modules, {"flash_mla": SimpleNamespace(get_mla_metadata=create)}
            ),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(
                torch.cuda,
                "is_current_stream_capturing",
                side_effect=[True, True, False, False],
            ),
        ):
            for expected in (captured, captured, eager, eager):
                scheduler = dspark_model_module.get_or_build_sched_meta(
                    metadata, batch_size=2, q_len=5, num_heads=16, topk=128
                )
                self.assertIs(scheduler, expected)
        self.assertEqual(create.call_count, 2)
        self.assertFalse(metadata._sched_meta_capturing)

    def test_commit_write_uses_request_ids_positions_and_committed_ends(self) -> None:
        """The DSpARK commit call must not reconstruct positions from a QSL."""

        class FakeAttention:
            layer_id = 0
            compress_ratio = 0
            rope_head_dim = 2
            head_dim = 4
            eps = 1e-6

            def __init__(self) -> None:
                self._kv_cache = None
                self._block_tables_by_type = {}
                self._cp_ctx = None
                self.freqs_cis = torch.zeros((32, 2), dtype=torch.float32)
                self.wkv = object()
                self.kv_norm = object()

            def _ensure_freqs_cis_bound(self) -> None:
                pass

            def _pool_entries_per_block(self, _region: int) -> int:
                return 134

            def _swa_entries_per_block(self) -> int:
                return 134

            def _swa_cp_byte_sliced(self) -> bool:
                return False

            def _pool_view_3d_fp8(self, _region: int) -> torch.Tensor:
                return torch.zeros((2, 134, 1), dtype=torch.uint8)

            def _lin(self, _weight: object, x: torch.Tensor) -> torch.Tensor:
                return x

        model = _dspark_harness(gamma=1)
        attention = FakeAttention()
        model.v4 = SimpleNamespace(
            layers=[SimpleNamespace(attn=attention)],
        )
        model.kv_cache = object()

        context_req_ids = torch.tensor([0, 0, -1, -1], dtype=torch.int32)
        context_positions = torch.tensor([10, 11, -1, -1], dtype=torch.int32)
        prefix_lengths = torch.tensor([12], dtype=torch.int32)
        expected_slots = torch.tensor([144, 145, -1, -1], dtype=torch.long)

        with (
            patch.object(
                dspark_model_module,
                "swa_kv_norm_rope",
                return_value=torch.zeros((4, 4), dtype=torch.bfloat16),
            ),
            patch.object(
                dspark_model_module,
                "compute_swa_slot_mapping_from_positions",
                return_value=expected_slots,
            ) as slot_mapper,
            patch.object(
                dspark_model_module,
                "decode_write_swa_fp8",
            ) as cache_writer,
        ):
            model._commit_layer_features(
                layer_idx=0,
                main_x=torch.zeros((4, 4), dtype=torch.bfloat16),
                context_req_ids=context_req_ids,
                context_positions=context_positions,
                committed_ends=prefix_lengths,
                block_table=torch.tensor([[1]], dtype=torch.int32),
                tokens_per_block=256,
                batch_size=1,
            )

        kwargs = slot_mapper.call_args.kwargs
        self.assertTrue(torch.equal(kwargs["req_id_per_token"], context_req_ids))
        self.assertTrue(torch.equal(kwargs["positions"], context_positions))
        self.assertTrue(torch.equal(kwargs["seq_lens"], prefix_lengths))
        self.assertTrue(
            torch.equal(kwargs["block_table"], torch.tensor([[1]], dtype=torch.int32))
        )
        self.assertEqual(kwargs["num_tokens"], 4)
        self.assertEqual(kwargs["pool_entries_per_block"], 134)
        self.assertEqual(kwargs["tokens_per_block_for_block_table"], 256)
        self.assertEqual(kwargs["ring_entries"], 134)
        self.assertTrue(
            torch.equal(cache_writer.call_args.kwargs["slot_mapping"], expected_slots)
        )

    def test_cp_project_then_gather_selects_cache_writer(self) -> None:
        """CP gathers projected KV and honors replicated/byte-sliced pools."""

        class FakeAttention:
            layer_id = 0
            compress_ratio = 0
            rope_head_dim = 2
            head_dim = 4
            eps = 1e-6

            def __init__(self, byte_sliced: bool, entry_bytes: int) -> None:
                self._byte_sliced = byte_sliced
                self._entry_bytes = entry_bytes
                self._kv_cache = None
                self._block_tables_by_type = {}
                self._cp_ctx = None
                self.freqs_cis = torch.zeros((32, 2), dtype=torch.float32)
                self.wkv = object()
                self.kv_norm = object()
                self.raw_pool = torch.zeros((64,), dtype=torch.uint8)
                self.compaction = object()

            def _ensure_freqs_cis_bound(self) -> None:
                pass

            def _swa_entries_per_block(self) -> int:
                return 16

            def _swa_cp_byte_sliced(self) -> bool:
                return self._byte_sliced

            def _pool_view_3d_fp8(self, _region: int) -> torch.Tensor:
                return torch.zeros((4, 16, self._entry_bytes), dtype=torch.uint8)

            def _pool_raw_u8(self, _region: int) -> torch.Tensor:
                return self.raw_pool

            def _build_swa_cp_byte_compaction(self, *_args, **_kwargs):
                return self.compaction

            def _lin(self, _weight: object, x: torch.Tensor) -> torch.Tensor:
                return x

        local_kv = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
        gathered_kv = torch.cat((local_kv, local_kv + 10), dim=0)
        gathered_req_ids = torch.tensor([0, 0, 0, 0], dtype=torch.int32)
        gathered_positions = torch.tensor([10, 12, 11, 13], dtype=torch.int32)
        expected_slots = torch.tensor([26, 28, 27, 29], dtype=torch.long)

        for byte_sliced, entry_bytes, reuse_metadata in (
            (False, 584, False),
            (True, 584, False),
            (False, 528, False),
            (True, 528, False),
            (False, 584, True),
            (True, 584, True),
            (False, 528, True),
            (True, 528, True),
        ):
            with self.subTest(
                byte_sliced=byte_sliced,
                entry_bytes=entry_bytes,
                reuse_metadata=reuse_metadata,
            ):
                model = _dspark_harness(gamma=1)
                attention = FakeAttention(byte_sliced, entry_bytes)
                model.v4 = SimpleNamespace(layers=[SimpleNamespace(attn=attention)])
                model.kv_cache = object()
                commit_cp_ctx = SimpleNamespace(cp_rank=1, cp_size=2)
                launch_order = []

                def project(*_args, **_kwargs):
                    launch_order.append("project")
                    return local_kv

                def map_slots(*_args, **_kwargs):
                    launch_order.append("metadata")
                    return expected_slots

                with (
                    patch.object(
                        dspark_model_module,
                        "swa_kv_norm_rope",
                        side_effect=project,
                    ),
                    patch(
                        "rtp_llm.models_py.distributed.collective_torch.all_gather",
                        return_value=gathered_kv,
                    ) as all_gather,
                    patch.object(
                        dspark_model_module,
                        "compute_swa_slot_mapping_from_positions",
                        side_effect=map_slots,
                    ) as slot_mapper,
                    patch.object(
                        dspark_model_module, "decode_write_swa_fp8"
                    ) as regular_writer,
                    patch(
                        "rtp_llm.models_py.modules.dsv41.fp8._swa_kv_insert_triton."
                        "quantize_and_insert_k_cache_cp_byte_sliced"
                    ) as sliced_writer,
                    patch(
                        "rtp_llm.models_py.modules.dsv41.fp8._v41_swa_triton."
                        "quantize_and_insert_swa_k_cache"
                    ) as v41_regular_writer,
                    patch(
                        "rtp_llm.models_py.modules.dsv41.fp8._v41_swa_triton."
                        "quantize_and_insert_k_cache_cp_byte_sliced"
                    ) as v41_sliced_writer,
                ):
                    model._commit_layer_features(
                        layer_idx=0,
                        main_x=torch.zeros((2, 4), dtype=torch.bfloat16),
                        context_req_ids=torch.tensor([0, 0], dtype=torch.int32),
                        context_positions=torch.tensor([10, 12], dtype=torch.int32),
                        committed_ends=torch.tensor([14], dtype=torch.int32),
                        block_table=torch.tensor([[1]], dtype=torch.int32),
                        tokens_per_block=16,
                        batch_size=1,
                        gathered_req_ids=gathered_req_ids,
                        gathered_positions=gathered_positions,
                        cp_ctx=commit_cp_ctx,
                        metadata_by_geometry={} if reuse_metadata else None,
                    )

                all_gather.assert_called_once()
                self.assertEqual(
                    launch_order,
                    (
                        ["metadata", "project"]
                        if reuse_metadata
                        else ["project", "metadata"]
                    ),
                )
                self.assertTrue(
                    torch.equal(
                        slot_mapper.call_args.kwargs["positions"],
                        gathered_positions,
                    )
                )
                if byte_sliced:
                    regular_writer.assert_not_called()
                    v41_regular_writer.assert_not_called()
                    chosen_writer = (
                        v41_sliced_writer if entry_bytes == 528 else sliced_writer
                    )
                    other_writer = (
                        sliced_writer if entry_bytes == 528 else v41_sliced_writer
                    )
                    other_writer.assert_not_called()
                    chosen_writer.assert_called_once()
                    kwargs = chosen_writer.call_args.kwargs
                    self.assertEqual(kwargs["cp_rank"], 1)
                    self.assertEqual(kwargs["cp_size"], 2)
                    self.assertIs(kwargs["compaction"], attention.compaction)
                    self.assertTrue(
                        torch.equal(chosen_writer.call_args.args[2], expected_slots)
                    )
                else:
                    sliced_writer.assert_not_called()
                    v41_sliced_writer.assert_not_called()
                    if entry_bytes == 528:
                        regular_writer.assert_not_called()
                        v41_regular_writer.assert_called_once()
                        written_kv = v41_regular_writer.call_args.args[0]
                        self.assertIs(
                            v41_regular_writer.call_args.args[2], expected_slots
                        )
                    else:
                        v41_regular_writer.assert_not_called()
                        regular_writer.assert_called_once()
                        written_kv = regular_writer.call_args.kwargs["kv"]
                    self.assertTrue(torch.equal(written_kv, gathered_kv))

    def test_v41_proposal_writer_flattens_graph_rows(self) -> None:
        kv = torch.randn((2, 5, 512), dtype=torch.bfloat16)
        slots = torch.arange(10, dtype=torch.int32)
        pool = torch.zeros((2, 136, 528), dtype=torch.uint8)
        with (
            patch.object(dspark_model_module, "decode_write_swa_fp8") as v4_writer,
            patch(
                "rtp_llm.models_py.modules.dsv41.fp8._v41_swa_triton."
                "quantize_and_insert_swa_k_cache"
            ) as v41_writer,
        ):
            dspark_model_module._write_dspark_swa(
                kv=kv,
                slot_mapping=slots,
                swa_pool_3d=pool,
                bsz=2,
                q_len=5,
                head_dim=512,
            )
        v4_writer.assert_not_called()
        v41_writer.assert_called_once()
        rows, written_pool, written_slots = v41_writer.call_args.args
        self.assertEqual(rows.shape, (10, 512))
        self.assertEqual(rows.data_ptr(), kv.data_ptr())
        self.assertIs(written_pool, pool)
        self.assertIs(written_slots, slots)

    def test_proposal_fused_cache_write_and_fallback_precede_attention(self) -> None:
        model = _dspark_harness()
        x = torch.randn(2, 5, 8, dtype=torch.bfloat16)
        positions = torch.arange(10).view(2, 5)
        slots = torch.arange(10, dtype=torch.int32)
        indices = torch.zeros(2, 5, 128, dtype=torch.int32)
        pool = torch.zeros(2, 136, 528, dtype=torch.uint8)
        for written in (False, True):
            with self.subTest(swa_written=written):
                order = []
                mega = SimpleNamespace(
                    supports_input=lambda _x: True,
                    supports_decode=lambda *_args: True,
                    decode=Mock(
                        side_effect=lambda *_a, **_kw: order.append("attention") or x
                    ),
                    project_output=lambda output, _weight: output,
                )
                attn = SimpleNamespace(
                    _mega_attention=mega,
                    head_dim=512,
                    wo_b=object(),
                    _prefill_output_all_reduce=lambda _x: None,
                )
                model._swa_cache_bound = lambda *_args: nullcontext((attn, 136, pool))
                model._proposal_metadata = lambda *_args: (slots, indices, None)
                qkv = SimpleNamespace(q=x, kv=x, swa_written=written)
                with (
                    patch.object(
                        dspark_model_module,
                        "decode_compute_qkv",
                        side_effect=lambda *_a, **_kw: order.append("project") or qkv,
                    ) as project,
                    patch.object(
                        dspark_model_module,
                        "_write_dspark_swa",
                        side_effect=lambda **_kw: order.append("write"),
                    ) as writer,
                ):
                    actual = model._forward_dspark_attention(
                        0,
                        x,
                        positions,
                        torch.zeros(2),
                        torch.arange(2),
                        None,
                        136,
                        None,
                        {},
                    )
                self.assertIs(project.call_args.kwargs["swa_pool"], pool)
                self.assertIs(project.call_args.kwargs["swa_slots"], slots)
                self.assertEqual(writer.call_count, int(not written))
                self.assertEqual(
                    order,
                    (
                        ["project", "attention"]
                        if written
                        else ["project", "write", "attention"]
                    ),
                )
                torch.testing.assert_close(actual, x)

    def test_v41_commit_only_block_keeps_minimal_weights_and_cache_geometry(
        self,
    ) -> None:
        from rtp_llm.models_py.modules.dsv41.attn_type import SWA_KV
        from rtp_llm.models_py.modules.dsv41.block import Block
        from rtp_llm.models_py.modules.dsv41.fp8.attention_v41_commit import (
            CommitOnlyAttentionV41FP8,
        )
        from rtp_llm.utils.model_weight import W

        weights = {
            W.v4_attn_wkv_w: torch.empty((512, 8), dtype=torch.bfloat16),
            W.v4_attn_wkv_s: torch.ones((1, 1)),
            W.v4_attn_kv_norm: torch.ones((512,), dtype=torch.bfloat16),
        }
        with (
            patch(
                "rtp_llm.models_py.modules.dsv41.fp8.attention._v4_fp8_linear",
                return_value=torch.nn.Identity(),
            ) as make_linear,
            patch(
                "rtp_llm.models_py.modules.dsv41.fp8.attention.precompute_freqs_cis",
                return_value=torch.ones((16, 32), dtype=torch.complex64),
            ),
        ):
            block = Block(
                layer_id=0,
                dim=8,
                n_heads=64,
                q_lora_rank=8,
                head_dim=512,
                rope_head_dim=64,
                o_lora_rank=8,
                o_groups=8,
                window_size=128,
                compress_ratio=0,
                compress_rope_theta=10000.0,
                rope_theta=10000.0,
                rope_factor=1.0,
                beta_fast=32,
                beta_slow=1,
                original_seq_len=0,
                max_batch_size=4,
                max_seq_len=16,
                index_n_heads=64,
                index_head_dim=128,
                index_topk=512,
                moe_inter_dim=8,
                n_routed_experts=1,
                n_activated_experts=1,
                n_shared_experts=0,
                score_func="softmax",
                route_scale=1.0,
                swiglu_limit=0.0,
                n_hash_layers=0,
                vocab_size=17,
                hc_mult=4,
                hc_sinkhorn_iters=1,
                hc_eps=1e-6,
                layer_weights=weights,
                commit_only=True,
                v41_config={},
                shared_attention={},
            )
        make_linear.assert_called_once()
        attn = block.attn
        self.assertIsInstance(attn, CommitOnlyAttentionV41FP8)
        self.assertEqual(attn._pool_spec[SWA_KV], (torch.uint8, 528))
        self.assertIsNone(attn.wq_a)
        self.assertIsNone(attn.wo_b)
        self.assertIsNone(attn.compressor)
        self.assertIsNone(block.ffn)
        for cp_size, stride in ((1, 72192), (4, 18048)):
            with self.subTest(cp_size=cp_size):
                raw = torch.zeros((2, stride), dtype=torch.uint8)
                attn._kv_cache = SimpleNamespace(
                    get_layer_cache=lambda *_args: SimpleNamespace(kv_cache_base=raw),
                    get_entries_per_block=lambda _tag: 136,
                )
                attn._cp_ctx = SimpleNamespace(cp_size=cp_size, kv_cache_sharded=True)
                self.assertEqual(attn._swa_entries_per_block(), 136)


if __name__ == "__main__":
    unittest.main()
