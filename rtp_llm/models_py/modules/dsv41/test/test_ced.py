"""CPU/Gloo contracts for checkpoint-aware CED and its dependency cone.

The toy decoder below is an independent numerical oracle: global KV is frozen
encoder state, while only local SWA propagates dependencies between tokens.
It also demonstrates why replaying just one SWA window is not exact.
"""

import ast
import importlib
import logging
import os
import sys
import tempfile
import time
import types
import unittest
import weakref
from collections import namedtuple
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import fields, replace
from datetime import timedelta
from pathlib import Path
from typing import Optional
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from rtp_llm.models_py.utils.expert_load_monitor import (
    ExpertLoadContext,
    expert_load_for_layer,
)


def _load_helpers():
    """Import complete helpers, replacing only the native collective boundary."""
    root = Path(__file__).resolve().parents[5]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    packages = {}
    for name in (
        "rtp_llm",
        "rtp_llm.models_py",
        "rtp_llm.models_py.distributed",
        "rtp_llm.models_py.modules",
        "rtp_llm.models_py.modules.dsv41",
        "rtp_llm.models_py.modules.dsv41.prefill",
        "rtp_llm.models_py.modules.dsv41.fp8",
    ):
        module = types.ModuleType(name)
        module.__path__ = [str(root.joinpath(*name.split(".")))]
        packages[name] = module
    collective = types.ModuleType("rtp_llm.models_py.distributed.collective_torch")
    collective.Group = types.SimpleNamespace(TP="TP")
    collective._get_group = mock.Mock(return_value=object())
    collective.broadcast = mock.Mock()
    collective.all_gather = mock.Mock(side_effect=AssertionError("unexpected gather"))
    packages[collective.__name__] = collective
    # No native ops, CUDA packages, or prefill.forward import is needed.
    with mock.patch.dict(sys.modules, packages):
        cp = importlib.import_module("rtp_llm.models_py.modules.dsv41.cp")
        ced = importlib.import_module("rtp_llm.models_py.modules.dsv41.prefill.ced")
        bounded = importlib.import_module(
            "rtp_llm.models_py.modules.dsv41.bounded_replay"
        )
        index_plan = importlib.import_module(
            "rtp_llm.models_py.modules.dsv41.fp8._v41_prefill_index_plan"
        )
        kv_workspace = importlib.import_module(
            "rtp_llm.models_py.modules.dsv41.fp8._v41_prefill_kv_workspace"
        )
        prefill_meta = importlib.import_module(
            "rtp_llm.models_py.modules.dsv41.fp8.prefill_meta"
        )
    return cp, ced, collective, bounded, index_plan, kv_workspace, prefill_meta


(
    _CP,
    _CED,
    _COLLECTIVE,
    _BOUNDED,
    _INDEX_PLAN,
    _KV_WORKSPACE,
    _PREFILL_META,
) = _load_helpers()


def _swa_owner(bounded):
    """Run complete production methods, isolating unrelated GPU boundaries.

    Importing attention_v41 needs native/CUDA packages unavailable to this CPU
    suite. Compile its unchanged methods, not a copied SWA planner algorithm.
    """
    path = Path(_CED.__file__).parent.parent / "fp8/attention_v41.py"
    tree = ast.parse(path.read_text())
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "AttentionV41FP8"
    )
    names = {
        "_host_prefill_lengths",
        "_host_prefill_prefixes",
        "_swa_prefill_workspace",
        "_prefill_chunk_meta",
        "_forward_prefill",
        "_prefill_produce",
        "_prefill_produce_source",
        "_prefill_query",
    }
    methods = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert {n.name for n in methods} == names
    namespace = {
        "__name__": "rtp_llm.models_py.modules.dsv41.fp8.attention_v41",
        "__package__": "rtp_llm.models_py.modules.dsv41.fp8",
        "torch": torch,
        "F": F,
        "prefill_index_plan": _INDEX_PLAN,
        "prefill_kv_workspace": _KV_WORKSPACE,
    }
    exec(
        compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), namespace
    )
    owner = types.SimpleNamespace(
        swa_bounded_replay=bounded,
        window_size=128,
        compress_ratio=1,
        layer_id=21,
        kv_source_layer_id=20,
        is_kv_source=False,
        _kv_cache=object(),
        _shared_attention={},
        _begin_forward=mock.Mock(),
        _source_pool=mock.Mock(return_value=object()),
        _global_region=lambda: 2,
        _swa_prefill_concat=mock.Mock(
            side_effect=AssertionError("unexpected cached prefix read")
        ),
        _prepare_swa_fresh_store=mock.Mock(return_value=None),
        _prefill_write_swa_fp8_paged=mock.Mock(),
        _prefill_sparse_attention=mock.Mock(),
        _prefill_output_buffer=mock.Mock(return_value=None),
    )
    for name in names:
        setattr(owner, name, types.MethodType(namespace[name], owner))
    return owner


def _cp4_layout(length):
    """Independent input oracle: assign paired front/back eighths to ranks."""
    padded = ((length + 7) // 8) * 8
    eighths = torch.arange(padded).chunk(8)
    ranks = [torch.cat((eighths[r], eighths[7 - r])) for r in range(4)]
    restore = torch.argsort(torch.cat(ranks))
    info = types.SimpleNamespace(
        prefill_qkv_padding_mask=(torch.arange(padded) < length).to(torch.int32),
        prefill_qkv_restore_indice=restore.to(torch.int32),
        prefill_actual_input_lengths_cpu=torch.tensor([length], dtype=torch.int32),
        prefill_cp_chunk_lengths=torch.tensor([padded // 4], dtype=torch.int32),
    )
    return ranks, info


def _model():
    layers = [
        types.SimpleNamespace(
            attn=types.SimpleNamespace(
                layer_id=i,
                kv_source_layer_id=20,
                index_source_layer_id=20 + ((i - 20) // 4) * 4,
                compress_ratio=1,
                window_size=128,
                is_kv_source=i == 20,
                is_index_source=i % 4 == 0,
            ),
            engram=None,
            ffn_hc=types.SimpleNamespace(pre_mix_out=None),
        )
        for i in range(40)
    ]
    return types.SimpleNamespace(
        args=types.SimpleNamespace(
            v41_config=object(),
            n_layers=40,
            ep_size=4,
            window_size=128,
            dim=5120,
            hc_mult=4,
            n_hash_layers=0,
        ),
        layers=layers,
        fp8_kv_cache=True,
        capture_aux_hidden_layer_ids=(37, 38, 39),
        _mtp_hidden_buffer=None,
        _note_aux_hidden_rows=mock.Mock(),
    )


def _context(length, rank, prefix=0, *, device="cpu", permuted=False):
    positions, info = _cp4_layout(length)
    if permuted:
        # Still a complete engine inverse map, but not the usual rank pairing.
        positions = [positions[(r + 1) % 4].flip(0) for r in range(4)]
        info.prefill_qkv_restore_indice = torch.argsort(torch.cat(positions)).int()
    ctx = _CP.build_cp_context(
        info,
        cp_size=4,
        cp_rank=rank,
        chunk_length=len(positions[rank]),
        device=torch.device("cpu"),
        position_offset=prefix,
        kv_cache_sharded=True,
    )
    if permuted:
        ctx = replace(
            ctx,
            relative_positions=positions[rank],
            global_positions=positions[rank] + prefix,
            local_is_real=positions[rank] < length,
        )
    # Move only tensor storage. Avoid importing unrelated CUDA metadata kernels
    # in the standalone real-NCCL test, which uses this same actual CPContext.
    if torch.device(device).type != "cpu":
        ctx = replace(
            ctx,
            **{
                f.name: getattr(ctx, f.name).to(device)
                for f in fields(ctx)
                if f.init and isinstance(getattr(ctx, f.name), torch.Tensor)
            },
        )
    return ctx, positions


def _plan(
    length,
    rank,
    selected,
    prefix=0,
    *,
    group=None,
    device="cpu",
    permuted=False,
    candidate_publication=False,
):
    original, positions = _context(
        length, rank, prefix, device=device, permuted=permuted
    )
    context, exchange, groups = _CED._query_layout(
        original, selected, group, keep_candidate_rows=candidate_publication
    )
    if candidate_publication:
        context = replace(context, swa_replay_start=length - 128)
    plan = _CED.CEDPlan(
        original,
        context,
        torch.tensor([0, context.chunk_length], dtype=torch.int32, device=device),
        exchange,
        groups,
        (37, 38, 39),
    )
    return plan, positions


def _cache_fixture(length, prefix=0, *, ring=136, dtype=torch.uint8, region=None):
    region = _CED.SWA_KV if region is None else region
    columns = (prefix + length + 511) // 512 + 4
    ids = torch.zeros((2, 1, columns), dtype=torch.int32)
    # Group 0 is deliberately dense but belongs to another pool (encoder SWA
    # for bounded mode). Only the requested region's host IDs may be used.
    ids[0] = 99
    for column in range(31, columns, 32):
        ids[1, 0, column] = 1000 + column
    ids[1, 0, -1] = 919  # allocation reserve, outside the request
    element_size = torch.empty((), dtype=dtype).element_size()
    # alignDsv41Fp8KvBlockBytes pads the full native block to 512 bytes
    # before CP4 byte slicing; padding is not another ring entry.
    full_stride_bytes = ((ring * 528 + 511) // 512) * 512
    base = torch.empty((2, full_stride_bytes // (4 * element_size)), dtype=dtype)
    cache = types.SimpleNamespace(
        group_tags=(
            "other_pool" if region == _CED.SWA_KV else _CED.SWA_KV,
            region,
        ),
        group_seq_size_per_block=(512, 512),
        get_layer_cache=mock.Mock(
            return_value=types.SimpleNamespace(kv_cache_base=base)
        ),
    )
    attn = types.SimpleNamespace(
        is_prefill=True,
        is_target_verify=False,
        is_cuda_graph=False,
        kv_cache_block_id_host=ids,
    )
    cache.get_seq_size_per_block = lambda tag: cache.group_seq_size_per_block[
        cache.group_tags.index(tag)
    ]
    return attn, cache


def _compact_oracle(full, selected, rank):
    """Select by global row identity, then independently pair canonical eighths."""
    positions, _ = _cp4_layout(selected.numel())
    padded = full.new_zeros((sum(len(p) for p in positions), *full.shape[1:]))
    padded[: len(selected)] = full.index_select(0, selected.to(full.device))
    return padded.index_select(0, positions[rank].to(full.device))


def _batch_cp4_layout(lengths):
    """Build engine request-wise padding/inverse maps independently of CED."""
    rank_positions = [[] for _ in range(4)]
    masks, chunks = [], []
    offset = 0
    for length in lengths:
        positions, info = _cp4_layout(length)
        for rank in range(4):
            rank_positions[rank].append(positions[rank] + offset)
        masks.append(info.prefill_qkv_padding_mask)
        chunks.append(len(positions[0]))
        offset += len(info.prefill_qkv_padding_mask)
    ranks = [torch.cat(parts) for parts in rank_positions]
    info = types.SimpleNamespace(
        prefill_qkv_padding_mask=torch.cat(masks),
        prefill_qkv_restore_indice=torch.argsort(torch.cat(ranks)).int(),
        prefill_actual_input_lengths_cpu=torch.tensor(lengths, dtype=torch.int32),
        prefill_cp_chunk_lengths=torch.tensor(chunks, dtype=torch.int32),
    )
    return ranks, info


def _batch_compact_oracle(full, lengths, rank):
    outputs, offset = [], 0
    for length in lengths:
        selected = torch.arange(max(0, length - 128), length)
        outputs.append(_compact_oracle(full[offset : offset + length], selected, rank))
        offset += length
    return torch.cat(outputs)


def _fixture_attention_by_tag(attn, cache):
    try:
        block_ids = attn.kv_cache_block_id_host
    except AttributeError:
        return {}
    return {
        tag: types.SimpleNamespace(kv_cache_block_id=block_ids[i])
        for i, tag in enumerate(cache.group_tags)
    }


_CED.as_attention_inputs_by_tag = _fixture_attention_by_tag


class _SingleThreadTest(unittest.TestCase):
    def setUp(self):
        # Runtime imports inside the extracted attention methods resolve the
        # already loaded helper, without importing native package initializers.
        metadata = types.ModuleType(
            "rtp_llm.models_py.modules.dsv41.fp8._v41_prefill_metadata"
        )
        metadata.try_chunk_metadata = mock.Mock(return_value=None)
        for name, module in ((_CP.__name__, _CP), (metadata.__name__, metadata)):
            if name in sys.modules:
                self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
            else:
                self.addCleanup(sys.modules.pop, name, None)
            sys.modules[name] = module

    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)


class CedCheckpointTest(_SingleThreadTest):
    def assert_positions(self, prefix, length, ids, span=512, ring=136):
        actual = _CED.checkpoint_positions(prefix, length, ids, span, ring)
        # Scalar set oracle; deliberately no interval-merging implementation.
        required = set()
        endpoints = {prefix + length}
        for column, block in enumerate(ids):
            if (
                block > 0
                and column * span < prefix + length
                and (column + 1) * span > prefix
            ):
                endpoints.add(min((column + 1) * span, prefix + length))
        for stop in endpoints:
            for absolute in range(max(prefix, stop - max(3072, 19 * 127 + ring)), stop):
                required.add(absolute - prefix)
        self.assertEqual(actual.device.type, "cpu")
        self.assertEqual(actual.dtype, torch.int64)
        self.assertEqual(actual.tolist(), sorted(required))
        return actual

    def test_nonperiodic_ids_holes_reserve_and_cached_prefix(self):
        for prefix, length in ((0, 32769), (16387, 32769), (32767, 32768)):
            ids = [0] * 160
            for column in (0, 1, 11, 29, 31, 32, 44, 62, 80, 120, 159):
                ids[column] = 137 + column * 5
            ids[17] = -1
            with self.subTest(prefix=prefix, length=length):
                actual = self.assert_positions(prefix, length, ids)
                changed_ids = [99999 if i > 0 else i for i in ids]
                self.assertTrue(
                    torch.equal(
                        actual, self.assert_positions(prefix, length, changed_ids)
                    )
                )

    def test_overlap_adjacent_windows_partial_end_and_no_allocated_blocks(self):
        ids = [0] * 100
        for column in (15, 16, 22, 63, 64, 99):
            ids[column] = column + 1
        self.assert_positions(13, 32769, ids)
        tail = self.assert_positions(16384, 32769, [0] * 150)
        self.assertEqual(tail.tolist(), list(range(32769 - 3072, 32769)))
        self.assertEqual(self.assert_positions(8190, 3, [1] * 40).tolist(), [0, 1, 2])

    def test_actual_ring_stride_can_require_more_than_3072(self):
        rows = self.assert_positions(123, 32768, [], ring=800)
        self.assertEqual(len(rows), 19 * 127 + 800)

    def test_every_allocated_cache_write_has_all_decoder_ancestors(self):
        prefix, length, span, ring = 16387, 32769, 512, 136
        ids = [0] * 104
        for i in (31, 32, 51, 63, 64, 90, 95, 96, 103):
            ids[i] = 300 + i
        retained = set(self.assert_positions(prefix, length, ids).tolist())
        for column, block in enumerate(ids):
            stop = min((column + 1) * span, prefix + length)
            if block <= 0 or column * span >= stop or stop <= prefix:
                continue
            # Required physical ring rows, including speculative lookahead,
            # depend on fresh ancestors at every depth, not just the last logit.
            for row in range(max(prefix, column * span, stop - ring), stop):
                for depth in range(1, 20):
                    self.assertTrue(
                        set(
                            range(
                                max(prefix, row - depth * 127) - prefix,
                                row - prefix + 1,
                            )
                        ).issubset(retained)
                    )


class CedCreationTest(_SingleThreadTest):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.rank = 0
        for patch in (
            mock.patch.object(torch.Tensor, "is_cuda", new=property(lambda t: True)),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            mock.patch.object(
                torch.cuda, "_lazy_init", side_effect=AssertionError("GPU call")
            ),
            mock.patch.object(torch.distributed, "is_initialized", return_value=True),
            mock.patch.object(torch.distributed, "get_world_size", return_value=4),
            mock.patch.object(
                torch.distributed, "get_rank", side_effect=lambda g: self.rank
            ),
            mock.patch.object(
                torch.distributed,
                "all_to_all_single",
                side_effect=AssertionError("create must not transport"),
            ),
        ):
            self.stack.enter_context(patch)

    def fixture(self, length=32769, prefix=0, **cache_kw):
        ctx, _ = _context(length, self.rank, prefix)
        attn, cache = _cache_fixture(length, prefix, **cache_kw)
        return _model(), ctx, attn, cache

    def test_full_output_gate_requires_explicit_false_for_both_flags(self):
        for logits in (False, True, None, 0):
            for hidden in (False, True, None, 0):
                with self.subTest(logits=logits, hidden=hidden):
                    inputs = types.SimpleNamespace(
                        need_all_logits=logits, need_all_hidden_states=hidden
                    )
                    self.assertEqual(
                        _CED.permits_ced(inputs), logits is False and hidden is False
                    )
        self.assertFalse(_CED.permits_ced(types.SimpleNamespace()))
        self.assertFalse(_CED.permits_ced(types.SimpleNamespace(need_all_logits=False)))
        self.assertFalse(
            _CED.permits_ced(types.SimpleNamespace(need_all_hidden_states=False))
        )

    def test_sparse_cache_plan_preserves_true_prefix_and_fresh_geometry(self):
        for length, prefix in ((32768, 0), (32769, 16387), (131072, 0)):
            for rank in range(4):
                self.rank = rank
                with self.subTest(length=length, prefix=prefix, rank=rank):
                    model, original, attn, cache = self.fixture(length, prefix)
                    original._full_prefill_positions_cache = (object(),) * 4
                    attn.cache_store_inputs = object()  # formal cache/PD is allowed
                    plan = _CED.CEDPlan.create(model, original, attn, cache)
                    self.assertIsNotNone(plan)
                    ctx = plan.context
                    self.assertIs(plan.original_context, original)
                    self.assertIs(ctx.cp_info, original.cp_info)
                    self.assertIsNone(ctx._full_prefill_positions_cache)
                    self.assertIsNotNone(original._full_prefill_positions_cache)
                    self.assertEqual(ctx.seq_len_full, length)
                    self.assertEqual(ctx.seq_len_total, prefix + length)
                    self.assertEqual(ctx.prefix_length, prefix)
                    self.assertEqual(ctx.prefix_lengths_host, (prefix,))
                    self.assertEqual(ctx.input_lengths_global_host, (length,))
                    self.assertEqual(ctx.cu_seqlens_global.tolist(), [0, length])
                    self.assertEqual(ctx.prefix_lengths.tolist(), [prefix])
                    self.assertEqual(ctx.chunk_lengths_per_req, (ctx.chunk_length,))
                    self.assertEqual(plan.cu_seqlens.tolist(), [0, ctx.chunk_length])
                    self.assertTrue(
                        torch.equal(
                            ctx.global_positions, ctx.relative_positions + prefix
                        )
                    )
                    selected = _CED.checkpoint_positions(
                        prefix,
                        length,
                        attn.kv_cache_block_id_host[1, 0].tolist(),
                        512,
                        136,
                    )
                    self.assertTrue(torch.equal(ctx.gather_restore_positions, selected))
                    cache.get_layer_cache.assert_called_once_with(21, _CED.SWA_KV)

    def test_exact_checkpoint_uses_selected_pool_without_group_padding(self):
        model, ctx, attn, cache = self.fixture(prefix=16387)
        selected = attn.kv_cache_block_id_host[1]
        inputs_by_tag = {
            cache.group_tags[0]: types.SimpleNamespace(
                kv_cache_block_id=torch.full((1, selected.shape[1] + 17), 99)
            ),
            cache.group_tags[1]: types.SimpleNamespace(kv_cache_block_id=selected),
        }
        with mock.patch.object(
            _CED, "as_attention_inputs_by_tag", return_value=inputs_by_tag
        ):
            plan = _CED.CEDPlan.create(model, ctx, attn, cache)
        self.assertIsNotNone(plan)
        expected = _CED.checkpoint_positions(
            ctx.prefix_length, ctx.seq_len_full, selected[0].tolist(), 512, 136
        )
        self.assertTrue(torch.equal(plan.context.gather_restore_positions, expected))

    def test_native_tma_aligned_stride_preserves_136_ring_entries(self):
        for dtype in (torch.uint8, torch.bfloat16, torch.int32):
            with self.subTest(dtype=dtype):
                model, ctx, attn, cache = self.fixture(prefix=16387, dtype=dtype)
                base = cache.get_layer_cache.return_value.kv_cache_base
                self.assertEqual(136 * 528, 71808)
                self.assertEqual(base.shape[1] * base.element_size(), 18048)
                self.assertEqual(18048 * ctx.cp_size, 72192)
                self.assertEqual(72192 % 528, 384)
                with mock.patch.object(
                    _CED, "checkpoint_positions", wraps=_CED.checkpoint_positions
                ) as checkpoints:
                    plan = _CED.CEDPlan.create(model, ctx, attn, cache)
                self.assertIsNotNone(plan)
                # The 3072 minimum halo masks small ring-count errors in the
                # resulting positions, so inspect the actual planner argument.
                checkpoints.assert_called_once_with(
                    ctx.prefix_length,
                    ctx.seq_len_full,
                    attn.kv_cache_block_id_host[1, 0].tolist(),
                    512,
                    136,
                )

    def test_bounded_policy_default_off_preserves_exact_plan(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertIs(_BOUNDED.enabled(), False)
        for value in ("0", "false", "off", "no", "1", "true", "yes", "on"):
            with (
                self.subTest(value=value),
                mock.patch.dict(
                    "os.environ", {"DSV41_SWA_BOUNDED_REPLAY": value}, clear=True
                ),
            ):
                self.assertEqual(
                    _BOUNDED.enabled(), value in ("1", "true", "yes", "on")
                )
        for rank in range(4):
            self.rank = rank
            args = self.fixture(prefix=16387)
            default = _CED.CEDPlan.create(*args)
            explicit = _CED.CEDPlan.create(*args, bounded_replay=False)
            self.assertIsNone(default.context.swa_replay_start)
            self.assertIsNone(explicit.context.swa_replay_start)
            self.assertTrue(
                torch.equal(
                    default.context.gather_restore_positions,
                    explicit.context.gather_restore_positions,
                )
            )
            self.assertGreater(default.context.gather_restore_positions.numel(), 128)
            for field in ("send_indices", "receive_positions"):
                self.assertTrue(
                    torch.equal(
                        getattr(default.exchange, field),
                        getattr(explicit.exchange, field),
                    )
                )
            self.assertEqual(default.exchange.send_sizes, explicit.exchange.send_sizes)
            self.assertEqual(
                default.exchange.receive_sizes, explicit.exchange.receive_sizes
            )

    def test_bounded_final128_uses_fresh_offset_and_true_absolute_positions(self):
        for length, prefix in (
            (129, 16387),
            (257, 16387),
            (32768, 0),
            (32769, 16387),
            (131072, 32768),
            (131073, 0),
        ):
            for rank in range(4):
                self.rank = rank
                with self.subTest(length=length, prefix=prefix, rank=rank):
                    model, original, attn, cache = self.fixture(
                        length, prefix, region=_CED.DECODER_SWA_KV
                    )
                    # Bounded mode deliberately does not preserve checkpoints;
                    # native policy must make decoder/draft pools non-reusable.
                    attn.kv_cache_block_id_host[1].fill_(9)
                    with mock.patch.object(
                        _CED,
                        "checkpoint_positions",
                        side_effect=AssertionError(
                            "checkpoint plan used in bounded mode"
                        ),
                    ):
                        plan = _CED.CEDPlan.create(
                            model, original, attn, cache, bounded_replay=True
                        )
                    self.assertIsNotNone(plan)
                    cache.get_layer_cache.assert_called_once_with(
                        21, _CED.DECODER_SWA_KV
                    )
                    self.assertEqual(plan.context.swa_replay_start, length - 128)
                    self.assertEqual(
                        plan.exchange.candidate_rows_host,
                        tuple(
                            torch.where(
                                original.local_is_real
                                & (original.global_positions >= prefix + length - 128)
                            )[0].tolist()
                        ),
                    )
                    self.assertIsNone(original.swa_replay_start)
                    self.assertEqual(plan.context.chunk_length, 32)
                    self.assertEqual(plan.context.seq_len_full, length)
                    self.assertEqual(plan.context.prefix_length, prefix)
                    self.assertTrue(plan.context.local_is_real.all())
                    selected = torch.arange(length - 128, length)
                    self.assertTrue(
                        torch.equal(plan.context.gather_restore_positions, selected)
                    )
                    expected_rows, _ = _cp4_layout(128)
                    self.assertTrue(
                        torch.equal(
                            plan.context.global_positions,
                            expected_rows[rank] + prefix + length - 128,
                        )
                    )

    def test_bounded_minimum_does_not_inherit_exact_half_cost_gate(self):
        # A None plan means no CP compaction, not permission to read decoder
        # prefix cache. The separately tested bounded SWA consumer handles it.
        for length in (127, 128):
            with self.subTest(length=length):
                args = self.fixture(
                    length=length, prefix=16387, region=_CED.DECODER_SWA_KV
                )
                self.assertIsNone(_CED.CEDPlan.create(*args, bounded_replay=True))
                self.assertIsNone(args[1].swa_replay_start)
        for length in (129, 255, 256, 257):
            with self.subTest(length=length):
                plan = _CED.CEDPlan.create(
                    *self.fixture(
                        length=length, prefix=16387, region=_CED.DECODER_SWA_KV
                    ),
                    bounded_replay=True,
                )
                self.assertIsNotNone(plan)
                self.assertEqual(plan.context.chunk_length, 32)
                self.assertEqual(plan.context.swa_replay_start, length - 128)

    def test_bounded_requires_exactly_one_native_decoder_region(self):
        self.assertEqual(_CED.DECODER_SWA_KV, "decoder_swa_kv")
        for regions in (
            ("other_pool", _CED.SWA_KV),
            (_CED.DECODER_SWA_KV, _CED.DECODER_SWA_KV),
        ):
            with self.subTest(regions=regions):
                args = self.fixture()
                args[3].group_tags = regions
                self.assertIsNone(_CED.CEDPlan.create(*args, bounded_replay=True))
                args[3].get_layer_cache.assert_not_called()

    def test_aligned_byte_stride_uses_element_size_and_excludes_padding(self):
        # Above the 3072 halo floor, one extra/missing ring entry changes
        # selected rows. int32 also detects ignoring base.element_size().
        model, ctx, attn, cache = self.fixture(ring=801, dtype=torch.int32)
        base = cache.get_layer_cache.return_value.kv_cache_base
        self.assertEqual(base.shape[1] * base.element_size() * ctx.cp_size, 423424)
        self.assertEqual(423424 % 528, 496)
        plan = _CED.CEDPlan.create(model, ctx, attn, cache)
        self.assertIsNotNone(plan)
        expected = _CED.checkpoint_positions(
            0, ctx.seq_len_full, attn.kv_cache_block_id_host[1, 0].tolist(), 512, 801
        )
        self.assertTrue(torch.equal(plan.context.gather_restore_positions, expected))

    def test_dense_short_and_unsupported_requests_fall_back(self):
        changes = (
            ("dense", lambda m, c, a, k: a.kv_cache_block_id_host[1].fill_(1)),
            (
                "multiple_requests",
                lambda m, c, a, k: setattr(
                    c, "input_lengths_global_host", (1, c.seq_len_full - 1)
                ),
            ),
            (
                "wrong_prefix_host",
                lambda m, c, a, k: setattr(c, "prefix_lengths_host", (99,)),
            ),
            ("decode", lambda m, c, a, k: setattr(a, "is_prefill", False)),
            ("verify", lambda m, c, a, k: setattr(a, "is_target_verify", True)),
            ("graph", lambda m, c, a, k: setattr(a, "is_cuda_graph", True)),
            (
                "missing_host_ids",
                lambda m, c, a, k: delattr(a, "kv_cache_block_id_host"),
            ),
            (
                "wrong_host_shape",
                lambda m, c, a, k: setattr(
                    a, "kv_cache_block_id_host", a.kv_cache_block_id_host[:, 0]
                ),
            ),
            (
                "two_swa_groups",
                lambda m, c, a, k: setattr(k, "group_tags", (_CED.SWA_KV, _CED.SWA_KV)),
            ),
            (
                "zero_span",
                lambda m, c, a, k: setattr(k, "group_seq_size_per_block", (512, 0)),
            ),
            (
                "undersized_byte_stride",
                lambda m, c, a, k: setattr(
                    k.get_layer_cache.return_value,
                    "kv_cache_base",
                    # Full stride 524 is just below one 528-byte entry.
                    torch.empty(2, 131, dtype=torch.uint8),
                ),
            ),
            (
                "empty_cache",
                lambda m, c, a, k: setattr(
                    k.get_layer_cache.return_value, "kv_cache_base", torch.empty(0, 528)
                ),
            ),
        )
        for name, change in changes:
            with self.subTest(name=name):
                args = self.fixture()
                change(*args)
                self.assertIsNone(_CED.CEDPlan.create(*args))
        self.assertIsNone(_CED.CEDPlan.create(*self.fixture(length=32767)))
        self.assertIsNone(
            _CED.CEDPlan.create(*self.fixture(), prepare_hidden_fn=lambda: None)
        )
        model, ctx, attn, cache = self.fixture()
        self.assertIsNone(_CED.CEDPlan.create(model, ctx, attn, None))

    def test_model_and_dspark_contracts_are_not_weakened(self):
        self.assertTrue(_CED._supported_model(_model()))
        for captures in ((), (37,), (38, 39), (37, 38, 39)):
            model = _model()
            model.capture_aux_hidden_layer_ids = captures
            self.assertTrue(_CED._supported_model(model))
        changes = (
            lambda m: setattr(m, "fp8_kv_cache", False),
            lambda m: setattr(m.args, "window_size", 256),
            lambda m: setattr(m.args, "dim", 4096),
            lambda m: setattr(m.args, "n_hash_layers", 1),
            lambda m: setattr(m, "capture_aux_hidden_layer_ids", (37, 37)),
            lambda m: setattr(m, "capture_aux_hidden_layer_ids", (36, 38, 39)),
            lambda m: setattr(m.layers[24].attn, "index_source_layer_id", 20),
            lambda m: setattr(m.layers[21].attn, "kv_source_layer_id", 21),
            lambda m: setattr(m.layers[24].attn, "is_index_source", False),
            lambda m: setattr(m.layers[39], "engram", object()),
        )
        for change in changes:
            model = _model()
            change(model)
            self.assertFalse(_CED._supported_model(model))
        model = _model()
        model.capture_aux_hidden_layer_ids = ()
        model._mtp_hidden_buffer = torch.empty(1)
        self.assertFalse(_CED._supported_model(model))


class CedTransportDispatchTest(unittest.TestCase):
    def test_one_rank_denial_keeps_the_entire_group_off_the_symmetric_backend(self):
        import torch.distributed._symmetric_memory as symmetric_memory

        ranks = tuple(str(rank) for rank in range(4))
        reachable = set(ranks)
        available = [("node", rank, reachable, True) for rank in ranks]
        cases = (
            (
                "cp_rank_mismatch",
                [[("node", "0", reachable, False), *available[1:]]],
                0,
                0,
            ),
            ("missing_op", [available[:3] + [("node", "3", reachable, False)]], 0, 0),
            (
                "old_copy_runtime",
                [[("node", "0", reachable, False), *available[1:]]],
                0,
                0,
            ),
            (
                "missing_peer",
                [available[:3] + [("node", "3", reachable - {"2"}, True)]],
                0,
                0,
            ),
            ("allocation_denied", [available, [True, False, True, True]], 1, 0),
            (
                "no_multicast",
                [available, [True] * 4, [True, False, True, True]],
                1,
                1,
            ),
        )

        def properties(device):
            match device:
                case torch.device(index=index):
                    device = index
            return types.SimpleNamespace(uuid=str(device), major=10)

        for reason, votes, expected_allocations, expected_rendezvous in cases:
            cp_rank = 1 if reason == "cp_rank_mismatch" else 0
            with self.subTest(reason=reason), ExitStack() as stack:
                runtime = mock.Mock()
                runtime.cudaDriverGetVersion.return_value = (0, 13020)
                runtime.cudaRuntimeGetVersion.return_value = (
                    0,
                    12080 if reason == "old_copy_runtime" else 13020,
                )
                runtime.cudaMemcpyFlags.cudaMemcpyFlagPreferOverlapWithCompute = 1
                stack.enter_context(
                    mock.patch.dict(
                        sys.modules,
                        {"cuda.bindings": types.SimpleNamespace(runtime=runtime)},
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        torch.cuda,
                        "get_device_properties",
                        side_effect=properties,
                    )
                )
                stack.enter_context(
                    mock.patch.object(torch.cuda, "device_count", return_value=4)
                )
                stack.enter_context(
                    mock.patch.object(
                        torch.cuda, "can_device_access_peer", return_value=True
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        torch.ops,
                        "symm_mem",
                        types.SimpleNamespace(
                            multimem_all_gather_out=mock.Mock(),
                            one_shot_all_reduce_copy_out=mock.Mock(),
                        ),
                    )
                )
                agreement = stack.enter_context(
                    mock.patch.object(_CED._cp_collectives, "_all", side_effect=votes)
                )
                allocate = stack.enter_context(
                    mock.patch.object(symmetric_memory, "empty", return_value=object())
                )
                rendezvous = stack.enter_context(
                    mock.patch.object(
                        symmetric_memory,
                        "rendezvous",
                        return_value=types.SimpleNamespace(multicast_ptr=1),
                    )
                )
                workspace = _CED._cp_collectives._initialize(
                    types.SimpleNamespace(
                        group_name="tp", rank=lambda: 0, size=lambda: 4
                    ),
                    torch.device("cuda", 0),
                    cp_rank=cp_rank,
                )
                self.assertIsNone(workspace)
                self.assertEqual(agreement.call_count, len(votes))
                self.assertEqual(
                    agreement.call_args_list[0].args[1][1:],
                    ("0", reachable, cp_rank == 0 and reason != "old_copy_runtime"),
                )
                self.assertEqual(allocate.call_count, expected_allocations)
                self.assertEqual(rendezvous.call_count, expected_rendezvous)

    def test_peer_transport_keeps_rank_order_and_transposes_restore(self):
        matrix = ((0, 2, 0, 0), (0, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 0))
        group = object()
        exchange = _CED._RowExchange(
            original_rows=2,
            compact_rows=3,
            send_indices=torch.empty(0, dtype=torch.long),
            receive_positions=torch.tensor([2, 0, 1]),
            send_sizes=matrix[1],
            receive_sizes=tuple(row[1] for row in matrix),
            group=group,
            splits_matrix=matrix,
        )
        directions = []

        def transport(received, value, actual_group, actual_matrix, *, rows, transpose):
            send = value.index_select(0, rows)
            self.assertIs(actual_group, group)
            self.assertIs(actual_matrix, matrix)
            directions.append(transpose)
            if transpose:
                self.assertEqual(received.numel(), 0)
                self.assertEqual(send.tolist(), [5, 6, 7])
            else:
                self.assertEqual(send.numel(), 0)
                received.copy_(torch.tensor([5, 6, 7]))
            return True

        with (
            mock.patch.object(
                _CED._cp_collectives, "try_all_to_all_into", side_effect=transport
            ),
            mock.patch.object(torch.distributed, "all_to_all_single") as fallback,
        ):
            compact = exchange.compact(torch.tensor([0, 0]))
            self.assertEqual(compact.tolist(), [6, 7, 5])
            self.assertEqual(exchange.restore(compact).tolist(), [0, 0])
        self.assertEqual(directions, [False, True])
        fallback.assert_not_called()


class CedBatchedBoundedReplayTest(_SingleThreadTest):
    # Only admission's CUDA/process-group checks are mocked. Layout and every
    # payload transformation execute the production CPU tensor implementation.
    setUp = CedCreationTest.setUp

    @staticmethod
    def cases():
        return (
            ((257,), (16387,)),
            ((17, 513), (0, 30723)),
            ((2048,) * 32, (30720,) * 32),
            (
                (1, 7, 17, 127, 128, 129, 513, 2049) * 4,
                tuple(0 if i % 8 < 4 else 16387 + 513 * i for i in range(32)),
            ),
        )

    def plans(self, lengths, prefixes):
        ranks, info = _batch_cp4_layout(lengths)
        plans = []
        for rank in range(4):
            self.rank = rank
            ctx = _CP.build_cp_context(
                info,
                cp_size=4,
                cp_rank=rank,
                chunk_length=len(ranks[rank]),
                device=torch.device("cpu"),
                position_offset=torch.tensor(prefixes, dtype=torch.int64),
                kv_cache_sharded=True,
            )
            attn, cache = _cache_fixture(
                max(lengths), max(prefixes), region=_CED.DECODER_SWA_KV
            )
            attn.kv_cache_block_id_host = attn.kv_cache_block_id_host.expand(
                -1, len(lengths), -1
            ).clone()
            plan = _CED.CEDPlan.create(_model(), ctx, attn, cache, bounded_replay=True)
            self.assertIsNotNone(plan, f"bounded replay fell back for B={len(lengths)}")
            plans.append(plan)
        return plans, ranks, info

    def test_b4_reuse95k_routes_last_128_rows_from_rank_zero(self):
        plans, _, _ = self.plans((5120,) * 4, (97280,) * 4)
        matrix = ((128, 128, 128, 128), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0))
        for rank, plan in enumerate(plans):
            exchange = plan.exchange
            self.assertEqual(exchange.splits_matrix, matrix)
            self.assertEqual(exchange.send_sizes, matrix[rank])
            self.assertEqual(exchange.receive_sizes, (128, 0, 0, 0))

    def test_b1_b2_b32_create_actual_per_request_tail_and_keep_write_geometry(self):
        for lengths, prefixes in self.cases():
            with self.subTest(lengths=lengths, prefixes=prefixes):
                plans, source_rows, info = self.plans(lengths, prefixes)
                global_rows = torch.full_like(info.prefill_qkv_padding_mask, -1)
                global_rows[info.prefill_qkv_padding_mask.bool()] = torch.arange(
                    sum(lengths), dtype=global_rows.dtype
                )
                original_owner = {
                    position: rank
                    for rank, rows in enumerate(source_rows)
                    for position in global_rows[rows].tolist()
                    if position >= 0
                }
                compact_rows = [
                    _batch_compact_oracle(
                        torch.arange(1, sum(lengths) + 1), lengths, rank
                    )
                    for rank in range(4)
                ]
                matrix = [[0] * 4 for _ in range(4)]
                for destination, rows in enumerate(compact_rows):
                    for position in rows.tolist():
                        if position:
                            matrix[original_owner[position - 1]][destination] += 1
                matrix = tuple(tuple(row) for row in matrix)
                for rank, plan in enumerate(plans):
                    self.assertEqual(plan.exchange.splits_matrix, matrix)
                    self.assertEqual(
                        plan.exchange.receive_sizes, tuple(row[rank] for row in matrix)
                    )
                starts = tuple(max(0, n - 128) for n in lengths)
                selected, absolute, request_ids, offset = [], [], [], 0
                for req, (length, prefix) in enumerate(zip(lengths, prefixes)):
                    tail = torch.arange(starts[req], length)
                    selected.append(tail + offset)
                    absolute.append(torch.arange(length) + prefix)
                    request_ids.append(torch.full((length,), req, dtype=torch.int32))
                    offset += length
                selected = torch.cat(selected)
                local_lengths = tuple(((min(n, 128) + 7) // 8) * 2 for n in lengths)
                local_cu = [0]
                for n in local_lengths:
                    local_cu.append(local_cu[-1] + n)
                for rank, plan in enumerate(plans):
                    ctx, original = plan.context, plan.original_context
                    self.assertLess(ctx.chunk_length, original.chunk_length)
                    self.assertEqual(ctx.chunk_lengths_per_req, local_lengths)
                    self.assertEqual(plan.cu_seqlens.tolist(), local_cu)
                    self.assertEqual(ctx.padded_seq_len, 4 * local_cu[-1])
                    self.assertEqual(ctx.input_lengths_global_host, lengths)
                    self.assertEqual(ctx.prefix_lengths_host, prefixes)
                    self.assertEqual(ctx.seq_len_full, sum(lengths))
                    self.assertEqual(
                        ctx.seq_len_total, max(p + n for p, n in zip(prefixes, lengths))
                    )
                    for name in (
                        "cp_info",
                        "input_lengths_global",
                        "cu_seqlens_global",
                        "prefix_lengths",
                    ):
                        self.assertIs(getattr(ctx, name), getattr(original, name))
                    torch.testing.assert_close(ctx.gather_restore_positions, selected)
                    self.assertEqual(_CP.cp_swa_replay_starts(ctx), starts)
                    self.assertEqual(
                        ctx.swa_replay_start, starts[0] if len(lengths) == 1 else None
                    )
                    self.assertIsNone(original.swa_replay_start)
                    self.assertIsNone(original.swa_replay_starts_host)
                    expected_absolute = _batch_compact_oracle(
                        torch.cat(absolute), lengths, rank
                    )
                    expected_requests = _batch_compact_oracle(
                        torch.cat(request_ids), lengths, rank
                    )
                    real = ctx.local_is_real
                    torch.testing.assert_close(
                        ctx.global_positions[real], expected_absolute[real]
                    )
                    torch.testing.assert_close(
                        ctx.req_id_per_token[real], expected_requests[real]
                    )
                    for req, (lo, hi) in enumerate(zip(local_cu, local_cu[1:])):
                        self.assertTrue((ctx.req_id_per_token[lo:hi] == req).all())
                        self.assertTrue(
                            (
                                ctx.global_positions[lo:hi]
                                >= prefixes[req] + starts[req]
                            ).all()
                        )
                        self.assertTrue(
                            (
                                ctx.global_positions[lo:hi]
                                < prefixes[req] + lengths[req]
                            ).all()
                        )
                self.assertEqual(
                    sum(int(p.context.local_is_real.sum()) for p in plans),
                    len(selected),
                )
                if lengths == (2048,) * 32:
                    self.assertEqual(plans[0].context.chunk_length, 1024)
                    self.assertEqual(plans[0].original_context.chunk_length, 16384)

    def test_batched_transport_is_bijection_and_compact_restore_payloads(self):
        for lengths, prefixes in self.cases():
            with self.subTest(lengths=lengths):
                plans, ranks, info = self.plans(lengths, prefixes)
                full = torch.arange(sum(lengths) * 3).reshape(-1, 3)
                padded = torch.full((len(info.prefill_qkv_padding_mask), 3), -919)
                padded[info.prefill_qkv_padding_mask.bool()] = full
                local = [padded[rows] for rows in ranks]
                expected = [_batch_compact_oracle(full, lengths, r) for r in range(4)]
                sends = [
                    x.index_select(0, p.exchange.send_indices)
                    for x, p in zip(local, plans)
                ]
                compact = []
                for rank, plan in enumerate(plans):
                    ex = plan.exchange
                    received = []
                    for peer, peer_plan in enumerate(plans):
                        sizes = peer_plan.exchange.send_sizes
                        self.assertEqual(sizes[rank], ex.receive_sizes[peer])
                        start = sum(sizes[:rank])
                        received.append(sends[peer][start : start + sizes[rank]])

                    def receive(out, send, **kwargs):
                        torch.testing.assert_close(send, sends[rank])
                        self.assertEqual(
                            kwargs["input_split_sizes"], list(ex.send_sizes)
                        )
                        self.assertEqual(
                            kwargs["output_split_sizes"], list(ex.receive_sizes)
                        )
                        out.copy_(torch.cat(received))

                    with mock.patch.object(
                        torch.distributed, "all_to_all_single", side_effect=receive
                    ):
                        actual = ex.compact(local[rank])
                    torch.testing.assert_close(actual, expected[rank], rtol=0, atol=0)
                    compact.append(actual)
                restored = torch.zeros_like(full)
                selected = plans[0].context.gather_restore_positions
                restored[selected] = full[selected]
                torch.testing.assert_close(
                    _CP._cp_restore_gathered_full_2d(
                        torch.cat(compact), plans[0].context
                    ),
                    restored,
                    rtol=0,
                    atol=0,
                )
                inverse_sends = [
                    x[p.exchange.receive_positions] for x, p in zip(compact, plans)
                ]
                for rank, plan in enumerate(plans):
                    received = []
                    for peer, peer_plan in enumerate(plans):
                        sizes = peer_plan.exchange.receive_sizes
                        start = sum(sizes[:rank])
                        received.append(
                            inverse_sends[peer][start : start + sizes[rank]]
                        )

                    def restore_receive(out, send, **kwargs):
                        self.assertTrue(send.is_contiguous())
                        torch.testing.assert_close(send, inverse_sends[rank])
                        self.assertEqual(
                            kwargs["input_split_sizes"],
                            list(plan.exchange.receive_sizes),
                        )
                        self.assertEqual(
                            kwargs["output_split_sizes"], list(plan.exchange.send_sizes)
                        )
                        out.copy_(torch.cat(received))

                    expected_local = torch.zeros_like(local[rank])
                    expected_local[plan.exchange.send_indices] = local[rank][
                        plan.exchange.send_indices
                    ]
                    with mock.patch.object(
                        torch.distributed,
                        "all_to_all_single",
                        side_effect=restore_receive,
                    ):
                        actual = plan.exchange.restore(compact[rank])
                    torch.testing.assert_close(actual, expected_local, rtol=0, atol=0)

    def test_batched_candidate_and_indexer_rows_keep_original_owner_identity(self):
        for lengths, prefixes in self.cases():
            with self.subTest(lengths=lengths):
                plans, _, info = self.plans(lengths, prefixes)
                selected = plans[0].context.gather_restore_positions
                original_rows = plans[0].original_context.chunk_length
                source = info.prefill_qkv_restore_indice[
                    info.prefill_qkv_padding_mask.bool()
                ].long()[selected]
                full = (
                    torch.arange(sum(lengths) * 3, dtype=torch.float64).reshape(-1, 3)
                    / 16
                )
                weight = torch.tensor(
                    [[1.0, 2.0, 4.0], [-2.0, 0.0, 1.0]], dtype=torch.float64
                )
                projected = F.linear(full, weight)
                for rank, plan in enumerate(plans):
                    expected_rows = tuple(
                        sorted(
                            (
                                source[source // original_rows == rank] % original_rows
                            ).tolist()
                        )
                    )
                    self.assertEqual(plan.exchange.candidate_rows_host, expected_rows)
                    with plan.candidate_publication(shared := {}):
                        self.assertEqual(shared["ced_candidate_rows"], expected_rows)
                    self.assertNotIn("ced_candidate_rows", shared)
                    compact = _batch_compact_oracle(full, lengths, rank)
                    with mock.patch.object(_CED.F, "linear", wraps=F.linear) as linear:
                        actual = plan.project_indexer_weights(compact, weight)
                    torch.testing.assert_close(
                        actual,
                        _batch_compact_oracle(projected, lengths, rank),
                        rtol=0,
                        atol=0,
                    )
                    self.assertEqual(linear.call_count, len(plan.indexer_groups))
                    for call in linear.call_args_list:
                        self.assertEqual(call.args[0].shape, (original_rows, 3))
                    destinations = torch.cat([dst for dst, _ in plan.indexer_groups])
                    self.assertEqual(
                        len(destinations.unique()),
                        int(plan.context.local_is_real.sum()),
                    )


class CedLayoutTest(_SingleThreadTest):
    def test_query_layout_uses_cpu_mirrors_without_reading_device_maps(self):
        selected = torch.tensor([0, 9, 18, 27, 36, 45, 54, 63, 64])
        for rank in range(4):
            original, _ = _context(65, rank, 16387, permuted=True)
            expected, expected_exchange, _ = _CED._query_layout(
                original, selected, None
            )
            info = original.cp_info
            info.prefill_qkv_restore_indice_cpu = info.prefill_qkv_restore_indice
            info.prefill_qkv_padding_mask_cpu = info.prefill_qkv_padding_mask
            info.prefill_qkv_restore_indice = info.prefill_qkv_restore_indice.to("meta")
            info.prefill_qkv_padding_mask = info.prefill_qkv_padding_mask.to("meta")
            actual, exchange, _ = _CED._query_layout(original, selected, None)
            self.assertEqual(exchange.send_sizes, expected_exchange.send_sizes)
            self.assertEqual(exchange.receive_sizes, expected_exchange.receive_sizes)
            torch.testing.assert_close(
                exchange.send_indices, expected_exchange.send_indices
            )
            torch.testing.assert_close(
                actual.global_positions, expected.global_positions
            )
            self.assertEqual(
                actual.first_position_host, int(actual.global_positions[0])
            )

    def test_identity_receives_reuse_owned_storage_and_ragged_or_reordered_scatter(
        self,
    ):
        seen = set()
        for length, selected, permuted in (
            (16384, torch.arange(16256, 16384), False),
            (65, torch.arange(64), False),
            (65, torch.tensor([0, 9, 18, 27, 36, 45, 54, 63, 64]), False),
            (65, torch.arange(64), True),
            (65, torch.tensor([0]), False),
        ):
            for rank in range(4):
                plan, positions = _plan(length, rank, selected, permuted=permuted)
                exchange = plan.exchange
                order = exchange.receive_positions.tolist()
                identity = order == list(range(plan.context.chunk_length))
                self.assertEqual(exchange.receive_is_identity, identity)
                seen.add("identity" if identity else "scatter")
                if len(order) < plan.context.chunk_length:
                    seen.add("ragged")
                elif not identity:
                    seen.add("reordered")
                if not order:
                    seen.add("empty")
                for dtype, trailing in ((torch.int64, ()), (torch.bfloat16, (2, 3))):
                    padded = sum(len(rows) for rows in positions)
                    full = (
                        torch.arange(padded)
                        .to(dtype)
                        .reshape(padded, *([1] * len(trailing)))
                        .expand(padded, *trailing)
                    )
                    value = full[positions[rank]]
                    expected = _compact_oracle(full, selected, rank)
                    destinations = []

                    def receive(destination, send, **kwargs):
                        self.assertTrue(send.is_contiguous())
                        destinations.append(destination)
                        destination.copy_(
                            expected.index_select(0, exchange.receive_positions)
                        )

                    with mock.patch.object(
                        torch.distributed, "all_to_all_single", side_effect=receive
                    ):
                        actual = exchange.compact(value)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    self.assertTrue(actual.is_contiguous())
                    self.assertEqual(actual is destinations[0], identity)
                    self.assertIsNone(actual._base)
                    self.assertNotEqual(actual.data_ptr(), value.data_ptr())
                    if identity:
                        # Older/manual descriptors default to the original copy path.
                        conservative = replace(exchange, receive_is_identity=False)
                        with mock.patch.object(
                            torch.distributed, "all_to_all_single", side_effect=receive
                        ):
                            copied = conservative.compact(value)
                        self.assertIsNot(copied, destinations[-1])
                        torch.testing.assert_close(copied, actual, rtol=0, atol=0)
        self.assertEqual(seen, {"identity", "scatter", "ragged", "reordered", "empty"})

    def test_inverse_map_split_sizes_and_original_owner_row_collisions(self):
        selected = torch.tensor([0, 9, 18, 27, 36, 45, 54, 63, 64])
        for permuted in (False, True):
            plans = [
                _plan(65, rank, selected, 16387, permuted=permuted)[0]
                for rank in range(4)
            ]
            for rank, plan in enumerate(plans):
                ctx, ex = plan.context, plan.exchange
                self.assertEqual(ctx.chunk_length, 4)
                self.assertEqual(int(ctx.local_is_real.sum()), sum(ex.receive_sizes))
                self.assertEqual(sum(ex.send_sizes), len(ex.send_indices))
                self.assertEqual(sum(ex.receive_sizes), len(ex.receive_positions))
                for peer in range(4):
                    self.assertEqual(
                        ex.send_sizes[peer], plans[peer].exchange.receive_sizes[rank]
                    )
                self.assertTrue(
                    torch.equal(ctx.global_positions, ctx.relative_positions + 16387)
                )
                self.assertEqual(ctx.seq_len_full, 65)
                self.assertTrue(
                    (ctx.relative_positions[~ctx.local_is_real] == 64).all()
                )
            # Rank0's first two compact rows come from different original owners,
            # both at local row 0. A single scatter-to-original-M would collide.
            if not permuted:
                groups = plans[0].indexer_groups
                original_rows = torch.cat([g[1] for g in groups])
                self.assertLess(len(original_rows.unique()), len(original_rows))

    def test_indexer_projection_matches_each_original_owner_gemm(self):
        selected = torch.tensor([0, 9, 18, 27, 36, 45, 54, 63, 64])
        x = torch.arange(65 * 5, dtype=torch.float64).reshape(65, 5) / 64
        weight = torch.arange(15, dtype=torch.float64).reshape(3, 5) / 16
        expected = F.linear(x, weight)
        for rank in range(4):
            plan, _ = _plan(65, rank, selected)
            compact = _compact_oracle(x, selected, rank)
            with mock.patch.object(_CED.F, "linear", wraps=F.linear) as linear:
                actual = plan.project_indexer_weights(compact, weight)
            torch.testing.assert_close(
                actual, _compact_oracle(expected, selected, rank), rtol=0, atol=0
            )
            self.assertEqual(linear.call_count, len(plan.indexer_groups))
            for call in linear.call_args_list:
                self.assertEqual(
                    call.args[0].shape, (plan.original_context.chunk_length, 5)
                )
            destinations = torch.cat([g[0] for g in plan.indexer_groups])
            self.assertEqual(len(destinations.unique()), len(destinations))
            self.assertTrue((actual[~plan.context.local_is_real] == 0).all())

    def test_gather_scatter_restores_fresh_coordinates_and_zeros_gaps(self):
        selected = torch.tensor([0, 9, 18, 27, 36, 45, 54, 63, 64])
        full = torch.arange(65 * 3).reshape(65, 3)
        payloads = [_compact_oracle(full, selected, r) for r in range(4)]
        plan, _ = _plan(65, 0, selected, 16387)
        expected = torch.zeros_like(full)
        expected[selected] = full[selected]
        for provided in (False, True):
            output = torch.full_like(full, -919) if provided else None
            actual = _CP._cp_restore_gathered_full_2d(
                torch.cat(payloads), plan.context, out=output
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if provided:
                self.assertIs(actual, output)


class CedVectorizedLayoutParityTest(_SingleThreadTest):
    """The vectorized row-layout builder must be byte-identical to the loop.

    The production path (``DSV41_CED_VECTOR_LAYOUT`` default) replaces the
    per-request Python loop with searchsorted + repeat_interleave
    constructions. These tests compare every layout/exchange field against
    the retained reference loop under randomized multi-request selections,
    including ragged counts, per-request prefixes and every CP rank.
    """

    def layouts(self, lengths, prefixes, selected, keep_candidate_rows, env="both"):
        ranks, info = _batch_cp4_layout(lengths)
        values = ("1", "0") if env == "both" else (env,)
        outputs = []
        for env_value in values:
            per_rank = []
            for rank in range(4):
                ctx = _CP.build_cp_context(
                    info,
                    cp_size=4,
                    cp_rank=rank,
                    chunk_length=len(ranks[rank]),
                    device=torch.device("cpu"),
                    position_offset=torch.tensor(prefixes, dtype=torch.int64),
                    kv_cache_sharded=True,
                )
                with mock.patch.dict(
                    os.environ, {"DSV41_CED_VECTOR_LAYOUT": env_value}
                ):
                    context, exchange, groups = _CED._query_layout(
                        ctx,
                        selected,
                        group=None,
                        keep_candidate_rows=keep_candidate_rows,
                    )
                per_rank.append((context, exchange, groups))
            outputs.append(per_rank)
        return outputs

    def compare(self, outputs):
        vectorized, reference = outputs
        for (ctx_a, ex_a, groups_a), (ctx_b, ex_b, groups_b) in zip(
            vectorized, reference
        ):
            for name in (
                "chunk_length",
                "padded_seq_len",
                "relative_positions",
                "global_positions",
                "first_position_host",
                "local_is_real",
                "unpad_restore",
                "chunk_lengths_per_req",
                "req_id_per_token",
                "gather_restore_positions",
            ):
                va, vb = getattr(ctx_a, name), getattr(ctx_b, name)
                if isinstance(va, torch.Tensor):
                    self.assertTrue(
                        torch.equal(va, vb),
                        f"context field {name} differs (dtype {va.dtype})",
                    )
                    self.assertEqual(va.dtype, vb.dtype, name)
                else:
                    self.assertEqual(va, vb, name)
            for name in (
                "original_rows",
                "compact_rows",
                "send_indices",
                "receive_positions",
                "send_sizes",
                "receive_sizes",
                "candidate_rows_host",
                "projection_groups_host",
                "receive_is_identity",
            ):
                va, vb = getattr(ex_a, name), getattr(ex_b, name)
                if isinstance(va, torch.Tensor):
                    self.assertTrue(torch.equal(va, vb), f"exchange {name} differs")
                    self.assertEqual(va.dtype, vb.dtype, name)
                else:
                    self.assertEqual(va, vb, name)
            self.assertEqual(len(groups_a), len(groups_b))
            for (local_a, rows_a), (local_b, rows_b) in zip(groups_a, groups_b):
                self.assertTrue(torch.equal(local_a, local_b))
                self.assertTrue(torch.equal(rows_a, rows_b))

    @staticmethod
    def _selected(lengths, seed):
        generator = torch.Generator().manual_seed(seed)
        parts, offset = [], 0
        for length in lengths:
            # Every request contributes at least one selected row.
            upper = min(length, 40)
            count = max(1, int(torch.randint(1, upper + 1, (1,), generator=generator)))
            rows = torch.randperm(length, generator=generator)[:count].sort().values
            parts.append(rows + offset)
            offset += length
        return torch.cat(parts)

    def test_bounded_and_random_selections_match_reference_loop(self):
        cases = (
            ((257,), (16387,)),
            ((17, 513), (0, 30723)),
            ((2048,) * 32, (30720,) * 32),
            (
                (1, 7, 17, 127, 128, 129, 513, 2049) * 4,
                tuple(0 if i % 8 < 4 else 16387 + 513 * i for i in range(32)),
            ),
            ((65, 4097, 33), (5, 12289, 0)),
        )
        for lengths, prefixes in cases:
            for keep in (False, True):
                with self.subTest(lengths=lengths, keep=keep):
                    # Bounded-style tails (the production selection shape).
                    tails, offset = [], 0
                    for length in lengths:
                        tails.append(
                            torch.arange(offset + max(0, length - 128), offset + length)
                        )
                        offset += length
                    self.compare(
                        self.layouts(lengths, prefixes, torch.cat(tails), keep)
                    )
                    # Random sparse sorted selections (checkpoint-style).
                    self.compare(
                        self.layouts(
                            lengths,
                            prefixes,
                            self._selected(lengths, seed=sum(lengths) + int(keep)),
                            keep,
                        )
                    )

    def test_bounded_replay_selected_matches_reference_concat(self):
        for lengths in ((257,), (17, 513), (2048,) * 32, (1, 3, 129, 8193)):
            with self.subTest(lengths=lengths):
                starts = tuple(max(n - 128, 0) for n in lengths)
                parts, offset = [], 0
                for length, start in zip(lengths, starts):
                    parts.append(
                        torch.arange(offset + start, offset + length, dtype=torch.int64)
                    )
                    offset += length
                expected = torch.cat(parts)
                actual = _CED._bounded_replay_selected(lengths, starts)
                self.assertEqual(actual.dtype, torch.int64)
                self.assertTrue(torch.equal(actual, expected))
                self.assertTrue((actual[1:] > actual[:-1]).all())


class CedHostLayoutTest(_SingleThreadTest):
    def setUp(self):
        super().setUp()
        environment = mock.patch.dict(os.environ, {"DSV41_CED_VECTOR_LAYOUT": "1"})
        environment.start()
        self.addCleanup(environment.stop)

    def assert_layout_equal(self, reference, actual):
        checker = CedVectorizedLayoutParityTest()
        checker.compare([[actual], [reference]])

        def tensor_pairs():
            ctx, exchange, groups = reference
            actual_ctx, actual_exchange, actual_groups = actual
            for first, second in (
                (ctx.relative_positions, actual_ctx.relative_positions),
                (ctx.global_positions, actual_ctx.global_positions),
                (ctx.local_is_real, actual_ctx.local_is_real),
                (ctx.unpad_restore, actual_ctx.unpad_restore),
                (ctx.req_id_per_token, actual_ctx.req_id_per_token),
                (ctx.prefix_lengths, actual_ctx.prefix_lengths),
                (ctx.input_lengths_global, actual_ctx.input_lengths_global),
                (ctx.cu_seqlens_global, actual_ctx.cu_seqlens_global),
                (ctx.gather_restore_positions, actual_ctx.gather_restore_positions),
                (exchange.send_indices, actual_exchange.send_indices),
                (exchange.receive_positions, actual_exchange.receive_positions),
                (exchange._layout_host_buffer, actual_exchange._layout_host_buffer),
            ):
                if first is not None:
                    yield first, second
            for (local, rows), (actual_local, actual_rows) in zip(
                groups, actual_groups, strict=True
            ):
                yield local, actual_local
                yield rows, actual_rows

        for a, b in tensor_pairs():
            if a.is_contiguous():
                self.assertEqual(a.stride(), b.stride())
            else:
                self.assertTrue(b.is_contiguous())
            self.assertEqual(a.device, b.device)

    def test_target_builds_selected_rows_without_full_tensor_indexing(self):
        lengths, prefixes = (4096,) * 16, (28672,) * 16
        ranks, info = _batch_cp4_layout(lengths)
        selected = _CED._bounded_replay_selected(lengths, (3968,) * 16)
        for rank in range(4):
            ctx = _CP.build_cp_context(
                info,
                cp_size=4,
                cp_rank=rank,
                chunk_length=len(ranks[rank]),
                device=torch.device("cpu"),
                position_offset=torch.tensor(prefixes, dtype=torch.int64),
                kv_cache_sharded=True,
            )
            expected = _CED._query_layout_fallback(
                ctx, selected, None, keep_candidate_rows=True
            )
            with (
                mock.patch.object(
                    _CED,
                    "_query_layout_fallback",
                    side_effect=AssertionError("fallback"),
                ),
                mock.patch.object(
                    torch, "repeat_interleave", side_effect=AssertionError("full rows")
                ),
                mock.patch.object(
                    torch, "nonzero", side_effect=AssertionError("full mask")
                ),
            ):
                actual_selected = _CED._bounded_replay_selected(lengths, (3968,) * 16)
                actual = _CED._query_layout(
                    ctx, actual_selected, None, keep_candidate_rows=True
                )
            self.assert_layout_equal(expected, actual)
            self.assertEqual(actual[0].chunk_length, 512)

    def test_permuted_restore_and_noncanonical_mask_preserve_fallback(self):
        selected = torch.tensor([0, 9, 18, 27, 36, 45, 54, 63, 64])
        for rank in range(4):
            ctx, _ = _context(65, rank, 16387, permuted=True)
            for noncanonical in (False, True):
                if noncanonical:
                    ctx.cp_info.prefill_qkv_padding_mask = (
                        ctx.cp_info.prefill_qkv_padding_mask.roll(1)
                    )
                expected = _CED._query_layout_fallback(
                    ctx, selected, None, keep_candidate_rows=True
                )
                with mock.patch.object(
                    _CED, "_query_layout_fallback", wraps=_CED._query_layout_fallback
                ) as fallback:
                    actual = _CED._query_layout(
                        ctx, selected, None, keep_candidate_rows=True
                    )
                self.assertEqual(fallback.call_count, int(noncanonical))
                self.assert_layout_equal(expected, actual)

    def test_packed_upload_preserves_types_strides_and_independent_forward_storage(
        self,
    ):
        arrays = (
            np.arange(27, dtype=np.int64)[1::3],
            np.array([True, False, True], dtype=np.bool_),
            np.arange(14, dtype=np.int32)[::2],
            np.empty(0, dtype=np.int64),
            np.arange(6, dtype=np.int64)[::-1],
        )
        values, host = _CED._upload_layout_arrays(arrays, torch.device("cpu"))
        later, later_host = _CED._upload_layout_arrays(arrays, torch.device("cpu"))
        self.assertNotEqual(host.data_ptr(), later_host.data_ptr())
        for value, array, unchanged in zip(values, arrays, later):
            self.assertTrue(np.array_equal(value.numpy(), array))
            self.assertEqual(value.numpy().dtype, array.dtype)
            self.assertEqual(value.stride(), (1,))
            self.assertEqual(value.untyped_storage().data_ptr(), host.data_ptr())
            self.assertEqual(value.storage_offset() * value.element_size() % 16, 0)
            value.zero_()
            self.assertTrue(np.array_equal(unchanged.numpy(), array))

    def test_packed_layout_all_ranks_and_ragged_noncontiguous_selection(self):
        lengths, prefixes = (1, 7, 129, 513), (0, 31, 30723, 8191)
        chosen = torch.tensor([0, 1, 7, 8, 19, 136, 137, 150, 649])
        # A real, noncontiguous host selection must not be read as packed bytes.
        selected_storage = torch.full((2 * chosen.numel(),), -1, dtype=torch.int64)
        selected_storage[::2] = chosen
        selected = selected_storage[::2]
        saw_empty_peer = False
        for cp in (1, 2, 4):
            rank_parts, masks, chunks, offset = [[] for _ in range(cp)], [], [], 0
            for length in lengths:
                padded = ((length + 2 * cp - 1) // (2 * cp)) * (2 * cp)
                halves = torch.arange(padded).chunk(2 * cp)
                for rank in range(cp):
                    rank_parts[rank].append(
                        torch.cat((halves[rank], halves[2 * cp - 1 - rank])) + offset
                    )
                masks.append((torch.arange(padded) < length).int())
                chunks.append(padded // cp)
                offset += padded
            ranks = [torch.cat(parts) for parts in rank_parts]
            for permuted in (False, True):
                source = (
                    [positions.flip(0) for positions in reversed(ranks)]
                    if permuted
                    else ranks
                )
                info = types.SimpleNamespace(
                    prefill_qkv_padding_mask=torch.cat(masks),
                    prefill_qkv_restore_indice=torch.argsort(torch.cat(source)).int(),
                    prefill_actual_input_lengths_cpu=torch.tensor(
                        lengths, dtype=torch.int32
                    ),
                    prefill_cp_chunk_lengths=torch.tensor(chunks, dtype=torch.int32),
                )
                for rank in range(cp):
                    with self.subTest(cp=cp, rank=rank, permuted=permuted):
                        ctx = _CP.build_cp_context(
                            info,
                            cp_size=cp,
                            cp_rank=rank,
                            chunk_length=len(ranks[rank]),
                            device=torch.device("cpu"),
                            position_offset=torch.tensor(prefixes, dtype=torch.int64),
                            kv_cache_sharded=cp > 1,
                        )
                        reference = _CED._query_layout_fallback(
                            ctx, selected, None, keep_candidate_rows=True
                        )
                        actual = _CED._host_query_layout(
                            ctx, selected, None, keep_candidate_rows=True
                        )
                        self.assertIsNotNone(actual)
                        self.assert_layout_equal(reference, actual)
                        context, exchange, groups = actual
                        self.assertEqual(
                            exchange.splits_matrix, reference[1].splits_matrix
                        )
                        self.assertEqual(
                            exchange.send_sizes, exchange.splits_matrix[rank]
                        )
                        self.assertEqual(
                            exchange.receive_sizes,
                            tuple(row[rank] for row in exchange.splits_matrix),
                        )
                        owner = exchange._layout_host_buffer.data_ptr()
                        for value in (
                            exchange.send_indices,
                            exchange.receive_positions,
                            context.relative_positions,
                            context.global_positions,
                            context.local_is_real,
                            context.unpad_restore,
                            context.req_id_per_token,
                            context.gather_restore_positions,
                            *(v for pair in groups for v in pair),
                        ):
                            self.assertEqual(value.untyped_storage().data_ptr(), owner)
                            self.assertEqual(
                                value.storage_offset() * value.element_size() % 16, 0
                            )
                        saw_empty_peer |= (
                            0 in exchange.send_sizes or 0 in exchange.receive_sizes
                        )
        self.assertTrue(saw_empty_peer)

    def test_invalid_selection_retains_exception_type_and_message(self):
        ctx, _ = _context(65, 0)
        for selected in (
            torch.empty(0, dtype=torch.int64),
            torch.tensor([-1, 0]),
            torch.tensor([0, 65]),
            torch.tensor([[1, 3]]),
        ):
            with self.subTest(selected=selected):
                try:
                    _CED._query_layout_fallback(ctx, selected, None)
                except Exception as expected:
                    with self.assertRaises(type(expected)) as actual:
                        _CED._query_layout(ctx, selected, None)
                    self.assertEqual(str(actual.exception), str(expected))
                else:
                    self.fail("invalid fixture unexpectedly accepted")


class V41KVWorkspaceTest(_SingleThreadTest):
    def test_same_global_reuses_buffer_and_only_updates_swa(self):
        shared = {}
        global_kv = torch.arange(15).reshape(5, 3).bfloat16()
        original = global_kv.clone()
        swa = torch.full((4, 3), -1.0, dtype=global_kv.dtype)
        output = _KV_WORKSPACE.combine_kv(shared, [(global_kv, None)], [swa])
        pointer = output.data_ptr()
        self.assertNotEqual(pointer, global_kv.data_ptr())
        for value in (7.0, -3.0, 11.0):
            swa.fill_(value)
            updated = _KV_WORKSPACE.combine_kv(shared, [(global_kv, None)], [swa])
            self.assertIs(updated, output)
            self.assertEqual(updated.data_ptr(), pointer)
            self.assertTrue(torch.equal(updated[:5], original))
            self.assertTrue(torch.equal(updated[5:], swa))
            self.assertTrue(torch.equal(global_kv, original))

    def test_equal_shape_new_global_rebuilds_and_releases_old_source(self):
        shared = {}
        global_kv = torch.full((5, 3), 2.0, dtype=torch.bfloat16)
        swa = torch.full((4, 3), -1.0, dtype=global_kv.dtype)
        output = _KV_WORKSPACE.combine_kv(shared, [(global_kv, None)], [swa])
        source_ref, output_ref = weakref.ref(global_kv), weakref.ref(output)
        del global_kv, output
        self.assertIsNotNone(source_ref())
        self.assertIsNotNone(output_ref())

        new_global = torch.full((5, 3), 19.0, dtype=torch.bfloat16)
        swa.fill_(7.0)
        output = _KV_WORKSPACE.combine_kv(shared, [(new_global, None)], [swa])
        self.assertIsNone(source_ref())
        self.assertIsNone(output_ref())
        self.assertTrue(torch.equal(output, torch.cat((new_global, swa))))
        self.assertTrue(torch.equal(new_global, torch.full_like(new_global, 19.0)))

    def test_swa_shape_change_rebuilds_and_releases_old_buffer(self):
        shared = {}
        global_kv = torch.arange(15).reshape(5, 3).bfloat16()
        original = global_kv.clone()
        output = _KV_WORKSPACE.combine_kv(
            shared, [(global_kv, None)], [torch.zeros(4, 3, dtype=global_kv.dtype)]
        )
        for rows in (2, 7):
            with self.subTest(rows=rows):
                output_ref = weakref.ref(output)
                del output
                self.assertIsNotNone(output_ref())
                swa = torch.full((rows, 3), -rows, dtype=global_kv.dtype)
                output = _KV_WORKSPACE.combine_kv(shared, [(global_kv, None)], [swa])
                self.assertIsNone(output_ref())
                self.assertEqual(output.shape, (5 + rows, 3))
                self.assertTrue(torch.equal(output, torch.cat((original, swa))))
                self.assertTrue(torch.equal(global_kv, original))

    def test_release_drops_workspace_at_last_consumer_and_forward_exit(self):
        for last_layer in (2, None):
            with self.subTest(last_layer=last_layer):
                layers = {
                    i: types.SimpleNamespace(kv_source_layer_id=1) for i in (1, 2)
                }
                global_kv = torch.ones(5, 3, dtype=torch.bfloat16)
                shared = {"layers": layers, "global": {1: [(global_kv, None)]}}
                output = _KV_WORKSPACE.combine_kv(
                    shared,
                    shared["global"][1],
                    [torch.zeros(4, 3, dtype=global_kv.dtype)],
                )
                source_ref, output_ref = weakref.ref(global_kv), weakref.ref(output)
                del global_kv, output
                _PREFILL_META.release_v41_prefill_shared(shared, 1)
                self.assertIsNotNone(source_ref())
                self.assertIsNotNone(output_ref())

                _PREFILL_META.release_v41_prefill_shared(shared, last_layer)
                self.assertIsNone(source_ref())
                self.assertIsNone(output_ref())
                self.assertNotIn("prefill_kv_workspace", shared)
                self.assertFalse(shared.get("global"))
                self.assertIs(shared["layers"], layers)


class CedCandidatePublicationTest(_SingleThreadTest):
    @staticmethod
    def selection_namespace():
        path = Path(_CED.__file__).parent.parent / "fp8/attention_v41.py"
        tree = ast.parse(path.read_text())
        names = {
            "select_candidate_blocks",
            "mask_candidate_logits",
            "_apply_prefill_candidates",
        }
        nodes = [
            n
            for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.ImportFrom) and n.module == "bisect")
        ]
        cls = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "AttentionV41FP8"
        )
        nodes.append(
            next(
                n
                for n in cls.body
                if isinstance(n, ast.FunctionDef) and n.name == "_select_indices"
            )
        )
        namespace = {"torch": torch, "F": F}
        exec(
            compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"),
            namespace,
        )
        return namespace

    def test_host_rows_follow_actual_inverse_map_prefix_and_padding(self):
        for length, prefix in (
            (129, 0),
            (257, 16387),
            (16385, 0),
            (32768, 0),
            (131073, 32768),
        ):
            for permuted in (False, True):
                selected = torch.arange(length - 128, length)
                total = 0
                for rank in range(4):
                    plan, positions = _plan(
                        length,
                        rank,
                        selected,
                        prefix,
                        permuted=permuted,
                        candidate_publication=True,
                    )
                    expected = tuple(
                        i
                        for i, p in enumerate(positions[rank].tolist())
                        if length - 128 <= p < length
                    )
                    self.assertEqual(plan.exchange.candidate_rows_host, expected)
                    self.assertTrue(all(type(i) is int for i in expected))
                    total += len(expected)
                self.assertEqual(total, 128)
        exact, _ = _plan(32768, 0, torch.arange(32768 - 3072, 32768))
        self.assertIsNone(exact.exchange.candidate_rows_host)
        with exact.candidate_publication(shared := {}):
            self.assertNotIn("ced_candidate_rows", shared)

    def test_publish_keeps_whole_chunk_shape_stride_and_source_logits(self):
        ns = self.selection_namespace()
        seen = []

        def select(logits, visible, block, count, **kwargs):
            seen.append((logits.shape, logits.stride(), logits.data_ptr()))
            kwargs["out"].copy_(
                ns["select_candidate_blocks"](logits, visible, block, count)
            )
            return kwargs["out"], None

        ns["prefill_candidates"] = types.SimpleNamespace(select_candidates=select)
        backing = torch.zeros(12, 35)
        logits = backing[:, 1:34]
        logits[:, ::7] = 2.0  # Exact ties; retained chunks keep their full shape.
        visible = torch.arange(21, 33)
        logits.masked_fill_(torch.arange(33)[None] >= visible[:, None], -torch.inf)
        before = logits.clone()
        baseline = {"candidates": torch.full((12, 3), -1, dtype=torch.int32)}
        retained = {
            "candidates": baseline["candidates"].clone(),
            "ced_candidate_rows": (4, 11),
        }
        apply = ns["_apply_prefill_candidates"]
        for shared in (baseline, retained):
            for start in range(0, 12, 4):
                rows = slice(start, start + 4)
                apply(shared, logits[rows], visible[rows], rows, 4, 3, True)
        self.assertEqual(len(seen), 5)
        self.assertEqual(seen[:3][1:], seen[3:])
        self.assertTrue(
            torch.equal(retained["candidates"][4:], baseline["candidates"][4:])
        )
        self.assertTrue((retained["candidates"][:4] == -1).all())
        self.assertTrue(torch.equal(logits, before))
        # Empty original-owner ranks do no work, even if their new CP rank receives rows.
        with mock.patch.dict(ns, prefill_candidates=mock.Mock()) as _:
            shared = {"ced_candidate_rows": ()}
            apply(shared, logits, visible, slice(0, 12), 4, 3, True)
            ns["prefill_candidates"].select_candidates.assert_not_called()

    def test_full_selector_keeps_all_l20_topk_and_retained_candidates(self):
        ns = self.selection_namespace()
        calls = []

        def candidate_fallback(logits, *args, **kwargs):
            calls.append((logits.shape, logits.stride()))
            return None

        ns.update(
            prefill_candidates=types.SimpleNamespace(
                select_candidates=candidate_fallback
            ),
            prefill_deepselect=types.SimpleNamespace(is_available=lambda device: False),
            prefill_indexer=types.SimpleNamespace(
                PrefillIndexerKeys=type("Packed", (), {})
            ),
            prefill_topk=types.SimpleNamespace(try_select_tokens=lambda *a, **k: None),
            rope_only=lambda q, freqs, dim: q,
            fp8_roundtrip=lambda q: q,
        )
        torch.manual_seed(23)
        x, qr, keys = torch.randn(193, 2), torch.randn(193, 2), torch.randn(257, 2)
        positions = torch.arange(193) + 64
        reqs = torch.zeros(193, dtype=torch.long)
        outputs = []
        for rows in (None, (130, 170), ()):
            shared = {"global": {20: [(torch.empty(257, 2), keys)]}}
            if rows is not None:
                shared["ced_candidate_rows"] = rows
            owner = types.SimpleNamespace(
                _shared_attention=shared,
                is_index_source=True,
                layer_id=20,
                kv_source_layer_id=20,
                index_topk=4,
                index_n_heads=1,
                index_head_dim=2,
                compress_ratio=1,
                rope_head_dim=0,
                index_wq=None,
                index_weights=torch.tensor([[0.5, -0.25]]),
                freqs_cis=torch.empty(257, 0),
                _lin=lambda linear, value: value,
                v41_config={
                    "candidate_source_layer_id": 20,
                    "candidate_topk_blocks": 3,
                    "candidate_block_size": 4,
                },
            )
            calls.clear()
            topk = ns["_select_indices"](
                owner, x, qr, positions, reqs, request_row_slices=(slice(0, 193),)
            )
            outputs.append((topk, shared["candidates"], list(calls)))
        self.assertTrue(torch.equal(outputs[0][0], outputs[1][0]))
        self.assertTrue(torch.equal(outputs[0][0], outputs[2][0]))
        self.assertEqual(len(outputs[0][2]), 4)
        self.assertEqual(outputs[1][2], outputs[0][2][2:3])
        self.assertEqual(outputs[2][2], [])
        self.assertTrue(torch.equal(outputs[1][1][128:192], outputs[0][1][128:192]))
        self.assertTrue((outputs[1][1][:128] == -1).all())
        self.assertTrue((outputs[2][1] == -1).all())

    def test_consumers_and_unknown_row_mapping_keep_original_path(self):
        ns = self.selection_namespace()
        ns["prefill_candidates"] = types.SimpleNamespace(
            build_flags=lambda *a: None,
            select_candidates=mock.Mock(return_value=None),
        )
        logits = torch.arange(48).float().view(6, 8)
        shared = {
            "candidates": torch.tensor([[0, 2]]).int().expand(6, -1).clone(),
            "ced_candidate_rows": (),
        }
        expected = ns["mask_candidate_logits"](logits.clone(), shared["candidates"], 2)
        ns["_apply_prefill_candidates"](
            shared, logits, torch.full((6,), 8), slice(0, 6), 2, 2, False
        )
        self.assertTrue(torch.equal(logits, expected))
        for mapping in (slice(None), torch.tensor([1, 3])):
            subset = logits[mapping]
            ns["_apply_prefill_candidates"](
                shared, subset, torch.full((subset.shape[0],), 8), mapping, 2, 2, True
            )
        self.assertEqual(ns["prefill_candidates"].select_candidates.call_count, 2)

    def test_publication_scope_cleans_up_on_failure_and_forward_uses_it_only_at_l20(
        self,
    ):
        plan, _ = _plan(
            32768, 0, torch.arange(32640, 32768), candidate_publication=True
        )
        path = Path(_CED.__file__).parent / "forward.py"
        tree = ast.parse(path.read_text())
        loop = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.For)
            and isinstance(n.target, ast.Tuple)
            and [e.id for e in n.target.elts] == ["layer_idx", "layer_call"]
        )
        # Execute the original layer-call loop with only model/kernel boundaries mocked.
        code = compile(ast.Module(body=[loop], type_ignores=[]), str(path), "exec")
        for exact, absent, fail in (
            (False, False, False),
            (False, False, True),
            (True, False, False),
            (False, True, False),
        ):
            shared, seen = {}, []
            plan.context = replace(
                plan.context, swa_replay_start=None if exact else 32640
            )

            def compact(v4, h, ids, state):
                self.assertNotIn("ced_candidate_rows", state)
                return h, ids

            def layer(i):
                def call(h, *args, **kwargs):
                    active = i == 20 and not exact and not absent
                    self.assertEqual("ced_candidate_rows" in shared, active)
                    if active:
                        self.assertEqual(
                            shared["ced_candidate_rows"],
                            plan.exchange.candidate_rows_host,
                        )
                    seen.append(i)
                    if i == 20 and fail:
                        raise RuntimeError("layer failure")
                    return h

                return call

            state = dict(
                logging=logging,
                host_swa_tables={},
                layer_calls=[layer(i) for i in range(40)],
                use_prefill_fast_path=False,
                routing_metadata=None,
                routing_kwargs={},
                engram_prefetch=None,
                expert_token_counts=None,
                expert_load_for_layer=expert_load_for_layer,
                ced_in_l20=False,
                ced_requested=False,
                ced_tail=None if absent else plan,
                prefill_write_by_region=None,
                attn_inputs=None,
                shared_prefill=shared,
                layer_forward_range=lambda i: nullcontext(),
                nullcontext=nullcontext,
                h=torch.empty(1),
                input_ids=torch.empty(1),
                positions=None,
                cu_seqlens=None,
                v4=types.SimpleNamespace(
                    layers=[torch.nn.Module() for _ in range(40)],
                    _propagate_cp_ctx=lambda cp: None,
                    swa_bounded_replay=False,
                ),
                kv_cache=None,
                block_tables_by_type=None,
                ws=None,
                capture_ids=(),
                _rt_on=False,
                write_cache_store_impl=None,
                release_v41_prefill_shared=lambda *a: None,
                clear_prefill_meta_shared_fp8=lambda *a: None,
                build_and_propagate_prefill_meta_fp8=lambda *a, **k: None,
                _profiler=types.SimpleNamespace(
                    record_function_range=lambda *a: nullcontext()
                ),
            )
            with mock.patch.object(plan, "compact", side_effect=compact):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "layer failure"):
                        exec(code, state)
                else:
                    exec(code, state)
                    self.assertEqual(seen, list(range(40)))
            self.assertNotIn("ced_candidate_rows", shared)


def _l20_common(ctx, freqs):
    values = dict(
        seqlen=ctx.chunk_length,
        seqlen_full=ctx.seq_len_full,
        cp_ctx=ctx,
        cp_on=True,
        freqs_cis=freqs,
        cu_seqlens=torch.tensor([0, ctx.chunk_length]),
        input_lengths=torch.tensor([ctx.chunk_length]),
        prefix_lengths=ctx.prefix_lengths,
        position_ids=ctx.global_positions,
        req_id_per_token=ctx.req_id_per_token,
        max_seqlen_q=ctx.chunk_length,
        request_row_slices=(slice(0, ctx.chunk_length),),
        swa_meta=object(),
        workspace=object(),
        batch_size=1,
    )
    return namedtuple("EncoderBoundaryCommon", values)(**values)


class CedRouterProjectionTest(_SingleThreadTest):
    def test_native_route_uses_original_peer_rows_and_invalid_padding(self):
        plan, _ = _plan(129, 0, torch.arange(1, 129))
        plan.exchange.receive_sizes = (1, 0, 1, 0)
        plan.indexer_groups = (
            (torch.tensor([2]), torch.tensor([5])),
            (torch.tensor([0]), torch.tensor([9])),
        )
        x = torch.tensor([[13.0], [17.0], [19.0]])
        physical = torch.tensor([[31]], dtype=torch.int32)
        count = torch.tensor([1], dtype=torch.int32)
        ffn = types.SimpleNamespace(
            gate=types.SimpleNamespace(topk=1),
            eplb_layer=types.SimpleNamespace(
                logical_to_physical=physical, logical_count=count
            ),
        )

        def native(full, gate, owner, *, to_physical_map, logical_count):
            self.assertIs(gate, ffn.gate)
            self.assertIs(to_physical_map, physical)
            self.assertIs(logical_count, count)
            self.assertEqual(full.shape[0], plan.original_context.chunk_length)
            ids = (owner * 100 + torch.arange(full.shape[0]))[:, None]
            return full, ids

        name = "rtp_llm.models_py.modules.dsv41.moe.mega_gate"
        with mock.patch.dict(
            sys.modules, {name: types.SimpleNamespace(mega_gate=native)}
        ):
            with plan.original_native_routing(ffn):
                weights, ids = ffn._ced_native_routing(x)
        torch.testing.assert_close(weights, torch.tensor([[13.0], [0.0], [19.0]]))
        torch.testing.assert_close(ids, torch.tensor([[209], [-1], [5]]))
        with self.assertRaises(AttributeError):
            _ = ffn._ced_native_routing

    @staticmethod
    def _ffn(gate, rows_per_chunk=16384, enabled=True):
        return types.SimpleNamespace(
            gate=gate,
            max_tokens_per_rank=rows_per_chunk,
            _should_chunk=lambda rows: enabled and rows > rows_per_chunk,
        )

    @staticmethod
    def _gate():
        # Execute the production gate without importing native model bindings.
        path = Path(_CED.__file__).parent.parent / "moe/gate.py"
        tree = ast.parse(path.read_text())
        nodes = [
            node
            for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))
            and node.name in ("Gate", "_select_routes_with_nonfinite_fallback")
        ]
        ns = dict(
            torch=torch, nn=torch.nn, F=F, os=os, _use_fused_gate=lambda *a: False
        )
        prefix = ast.parse("from __future__ import annotations").body
        exec(
            compile(
                ast.Module(body=prefix + nodes, type_ignores=[]), str(path), "exec"
            ),
            ns,
        )
        gate = ns["Gate"].__new__(ns["Gate"])
        torch.nn.Module.__init__(gate)
        gate.weight = torch.arange(15).reshape(3, 5).float() / 16
        gate.bias = torch.zeros(3)
        gate.bias_vl = None
        gate.hash = False
        gate.topk = 2
        gate.score_func = "softmax"
        gate.route_scale = 1.0
        gate._dbg_prefix = None
        return gate

    @staticmethod
    def _reference_router_chunk_groups(plan, rows_per_chunk, *, gate_rows=0):
        groups = []
        for compact_rows, original_rows in plan.exchange.projection_groups_host:
            chunks = {}
            for dst, src in zip(compact_rows, original_rows):
                outer_start = src // rows_per_chunk * rows_per_chunk
                stop = min(
                    outer_start + rows_per_chunk, plan.original_context.chunk_length
                )
                start = outer_start
                if gate_rows > 0:
                    start += (src - outer_start) // gate_rows * gate_rows
                    stop = min(stop, start + gate_rows)
                destinations, sources = chunks.setdefault((start, stop), ([], []))
                destinations.append(dst)
                sources.append(src - start)
            groups.extend(
                (destinations, sources, stop - start)
                for (start, stop), (destinations, sources) in chunks.items()
            )
        return groups

    def _assert_router_groups_equal(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for (dst, src, span), (expected_dst, expected_src, expected_span) in zip(
            actual, expected
        ):
            self.assertEqual(dst.dtype, torch.int64)
            self.assertEqual(src.dtype, torch.int64)
            self.assertEqual(dst.tolist(), expected_dst)
            self.assertEqual(src.tolist(), expected_src)
            self.assertEqual(span, expected_span)

    def test_router_chunk_groups_match_reference_order_owners_and_ragged_chunks(self):
        cases = [
            ((), 64, 32, 0),
            ((((), ()),), 64, 32, 0),
            (
                (((10, 3, 7, 20), (70, 5, 71, 6)), ((1, 2), (10, 70))),
                96,
                32,
                0,
            ),
            ((((10, 3, 7, 20, 33), (94, 40, 6, 41, 63)),), 95, 32, 8),
            ((((1, 2, 3), (4, 5)),), 64, 32, 0),
        ]
        rng = np.random.default_rng(1234)
        for _ in range(12):
            host_groups = []
            for _ in range(int(rng.integers(0, 4))):
                count = int(rng.integers(0, 900))
                host_groups.append(
                    (
                        tuple(rng.permutation(count)),
                        tuple(rng.integers(0, 32768, count)),
                    )
                )
            cases.append(
                (
                    tuple(host_groups),
                    32768,
                    int(rng.choice([16384, 32768, 32767])),
                    int(rng.choice([0, 4096, 32768])),
                )
            )
        for case, (host_groups, length, rows, gate_rows) in enumerate(cases):
            with self.subTest(case=case):
                plan = _CED.CEDPlan(
                    original_context=types.SimpleNamespace(chunk_length=length),
                    context=types.SimpleNamespace(global_positions=torch.empty(0)),
                    cu_seqlens=torch.empty(0),
                    exchange=types.SimpleNamespace(projection_groups_host=host_groups),
                    indexer_groups=(),
                    _capture_ids=(),
                )
                with mock.patch.object(
                    _CED, "_upload_layout_arrays", wraps=_CED._upload_layout_arrays
                ) as upload:
                    actual = plan._router_chunk_groups(rows, gate_rows=gate_rows)
                self._assert_router_groups_equal(
                    actual,
                    self._reference_router_chunk_groups(
                        plan, rows, gate_rows=gate_rows
                    ),
                )
                self.assertEqual(upload.call_count, int(bool(actual)))

    def test_router_real_cp4_maps_share_one_upload_and_retain_both_host_slabs(self):
        for length in (131072, 131073):
            owners, _ = _cp4_layout(length)
            original_m = len(owners[0])
            local_rows = [
                0,
                1,
                16382,
                16383,
                16384,
                16385,
                original_m - 2,
                original_m - 1,
            ]
            selected = torch.cat([rows[local_rows] for rows in owners])
            selected = selected[selected < length].sort().values
            for rank in range(4):
                with self.subTest(length=length, rank=rank):
                    plan, _ = _plan(length, rank, selected, candidate_publication=True)
                    slabs = []
                    for gate_rows in (0, 8192):
                        with mock.patch.object(
                            _CED,
                            "_upload_layout_arrays",
                            wraps=_CED._upload_layout_arrays,
                        ) as upload:
                            actual = plan._router_chunk_groups(
                                16384, gate_rows=gate_rows
                            )
                        upload.assert_called_once()
                        self._assert_router_groups_equal(
                            actual,
                            self._reference_router_chunk_groups(
                                plan, 16384, gate_rows=gate_rows
                            ),
                        )
                        slabs.append(plan._router_groups_host[-1])
                        for dst, src, _ in actual:
                            self.assertEqual(
                                dst.untyped_storage().data_ptr(), slabs[-1].data_ptr()
                            )
                            self.assertEqual(
                                src.untyped_storage().data_ptr(), slabs[-1].data_ptr()
                            )
                    self.assertEqual(len(plan._router_groups_host), 2)
                    for retained, uploaded in zip(plan._router_groups_host, slabs):
                        self.assertIs(retained, uploaded)
                    self.assertNotEqual(slabs[0].data_ptr(), slabs[1].data_ptr())

    def test_router_scope_restores_absent_none_and_nested_callbacks_on_exception(self):
        outer, _ = _plan(
            65,
            0,
            torch.tensor([0, 9, 18, 27, 36, 45, 54, 63, 64]),
            candidate_publication=True,
        )
        inner, _ = _plan(129, 0, torch.arange(1, 129), candidate_publication=True)
        gate = self._gate()
        ffn = self._ffn(gate)
        for existing in ("absent", None, F.linear):
            if existing != "absent":
                gate._ced_row_projection = existing
            with self.assertRaisesRegex(RuntimeError, "inner failure"):
                with outer.router_projection(ffn):
                    self.assertEqual(
                        gate._ced_row_projection, outer.project_indexer_weights
                    )
                    with inner.router_projection(ffn):
                        self.assertEqual(
                            gate._ced_row_projection, inner.project_indexer_weights
                        )
                    self.assertEqual(
                        gate._ced_row_projection, outer.project_indexer_weights
                    )
                    with outer.router_projection(ffn):
                        raise RuntimeError("inner failure")
            if existing == "absent":
                self.assertFalse(hasattr(gate, "_ced_row_projection"))
            else:
                self.assertIs(gate._ced_row_projection, existing)
                del gate._ced_row_projection

    def test_router_projection_reuses_original_owner_rows_and_dtype(self):
        selected = torch.tensor([0, 9, 18, 27, 36, 45, 54, 63, 64])
        gate = self._gate()
        for dtype in (torch.bfloat16, torch.float32):
            full = (torch.arange(65 * 5).reshape(65, 5) / 64).to(dtype)
            weight = gate.weight.to(dtype)
            expected = F.linear(full, weight)
            for rank in range(4):
                plan, _ = _plan(65, rank, selected, candidate_publication=True)
                x = _compact_oracle(full, selected, rank)
                torch.testing.assert_close(
                    gate._project_scores(x, weight), F.linear(x, weight), rtol=0, atol=0
                )
                with plan.router_projection(self._ffn(gate)):
                    with mock.patch.object(_CED.F, "linear", wraps=F.linear) as linear:
                        result = gate._project_scores(x, weight)
                    self.assertEqual(linear.call_count, len(plan.indexer_groups))
                    for call in linear.call_args_list:
                        self.assertEqual(
                            call.args[0].shape[0], plan.original_context.chunk_length
                        )
                        self.assertEqual(call.args[0].dtype, dtype)
                torch.testing.assert_close(
                    result, _compact_oracle(expected, selected, rank), rtol=0, atol=0
                )

    def test_router_keeps_original_chunk_m_offsets_partial_chunk_and_owner(self):
        linear = F.linear

        def m_sensitive_linear(x, weight):
            # CPU GEMM need not change its arithmetic with M. Make the recipe
            # observable to catch a numerically silent full-M/local-row mistake.
            return linear(x, weight) + x.shape[0] / 16

        for length in (131072, 131073):
            owners, _ = _cp4_layout(length)
            original_m = len(owners[0])
            local_rows = sorted(
                {0, 1, 16382, 16383, 16384, 16385, original_m - 2, original_m - 1}
            )
            selected = torch.cat([rows[local_rows] for rows in owners])
            selected = selected[selected < length].sort().values
            full = (torch.arange(length * 5).reshape(length, 5) % 127).double() / 128
            weight = self._gate().weight.double()
            for chunking in (False, True):
                chunk_rows = 16384 if chunking else original_m
                expected = torch.empty(length, weight.shape[0], dtype=torch.float64)
                for owner_rows in owners:
                    real = owner_rows < length
                    owner_x = torch.zeros(original_m, 5, dtype=torch.float64)
                    owner_x[real] = full[owner_rows[real]]
                    for start in range(0, original_m, chunk_rows):
                        stop = min(start + chunk_rows, original_m)
                        values = m_sensitive_linear(owner_x[start:stop], weight)
                        valid = real[start:stop]
                        expected[owner_rows[start:stop][valid]] = values[valid]
                observed_m = set()
                for rank in range(4):
                    plan, _ = _plan(length, rank, selected, candidate_publication=True)
                    gate = self._gate()
                    ffn = self._ffn(gate, 16384, enabled=chunking)
                    plan._prepare_router_projection(ffn)
                    x = _compact_oracle(full, selected, rank)
                    with mock.patch.object(
                        torch.Tensor,
                        "cpu",
                        side_effect=AssertionError("D2H in router scope"),
                    ):
                        with plan.router_projection(ffn):
                            with mock.patch.object(
                                _CED.F, "linear", side_effect=m_sensitive_linear
                            ) as project:
                                result = gate._project_scores(x, weight)
                        observed_m.update(
                            call.args[0].shape[0] for call in project.call_args_list
                        )
                    torch.testing.assert_close(
                        result,
                        _compact_oracle(expected, selected, rank),
                        rtol=0,
                        atol=0,
                    )
                    self.assertFalse(hasattr(gate, "_ced_row_projection"))
                expected_m = {
                    min(chunk_rows, original_m - start)
                    for start in range(0, original_m, chunk_rows)
                }
                self.assertEqual(observed_m, expected_m)

    def test_router_preserves_independent_gate_chunks_inside_original_moe_chunks(self):
        linear = F.linear

        def m_sensitive_linear(x, weight):
            return linear(x, weight) + x.shape[0] / 16

        for original_m, moe_rows, gate_rows in (
            (32800, 65536, 32768),
            (32856, 65536, 32768),
            (70002, 47003, 32768),
        ):
            with self.subTest(original_m=original_m, moe_rows=moe_rows):
                length = original_m * 4
                owners, _ = _cp4_layout(length)
                nested_spans, outer_spans = [], []
                for outer in range(0, original_m, moe_rows):
                    outer_stop = min(outer + moe_rows, original_m)
                    outer_spans.append((outer, outer_stop))
                    for start in range(outer, outer_stop, gate_rows):
                        nested_spans.append((start, min(start + gate_rows, outer_stop)))
                rows = sorted(
                    {row for start, stop in nested_spans for row in (start, stop - 1)}
                )
                selected = torch.cat([owner[rows] for owner in owners]).sort().values
                for dtype, spans in (
                    (torch.bfloat16, nested_spans),
                    (torch.float32, outer_spans),
                ):
                    full = (
                        (torch.arange(length * 5).reshape(length, 5) % 127) / 128
                    ).to(dtype)
                    weight = self._gate().weight.to(dtype)
                    expected = torch.empty(length, 3, dtype=dtype)
                    for owner in owners:
                        for start, stop in spans:
                            expected[owner[start:stop]] = m_sensitive_linear(
                                full[owner[start:stop]], weight
                            )
                    observed = set()
                    for rank in range(4):
                        plan, _ = _plan(
                            length, rank, selected, candidate_publication=True
                        )
                        gate = self._gate()
                        gate._prefill_gate_chunk_rows = gate_rows
                        ffn = self._ffn(gate, moe_rows)
                        plan._prepare_router_projection(ffn)
                        with (
                            torch.inference_mode(),
                            mock.patch.object(
                                torch.Tensor, "is_cuda", new=property(lambda t: True)
                            ),
                            plan.router_projection(ffn),
                            mock.patch.object(
                                _CED.F, "linear", side_effect=m_sensitive_linear
                            ) as project,
                        ):
                            actual = gate._project_scores(
                                _compact_oracle(full, selected, rank), weight
                            )
                        observed.update(
                            call.args[0].shape[0] for call in project.call_args_list
                        )
                        torch.testing.assert_close(
                            actual,
                            _compact_oracle(expected, selected, rank),
                            rtol=0,
                            atol=0,
                        )
                        self.assertFalse(hasattr(gate, "_ced_row_projection"))
                    self.assertEqual(observed, {stop - start for start, stop in spans})

    def test_router_scope_follows_actual_moe_chunk_policy(self):
        path = Path(_CED.__file__).parent.parent / "moe/moe_layer.py"
        cls = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.ClassDef) and n.name == "MoE"
        )
        method = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "_should_chunk"
        )
        enabled = mock.Mock(return_value=True)
        ns = dict(torch=torch, chunked_moe_enabled=enabled)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), ns)
        plan, _ = _plan(
            131072, 0, torch.arange(130944, 131072), candidate_publication=True
        )
        gate = self._gate()
        ffn = types.SimpleNamespace(
            gate=gate,
            max_tokens_per_rank=16384,
            _is_decode_role=False,
            _strategy=types.SimpleNamespace(name="mega"),
        )
        ffn._should_chunk = types.MethodType(ns["_should_chunk"], ffn)
        for policy, decode, capture, expect_chunk in (
            (True, False, False, True),
            (False, False, False, False),
            (True, True, False, False),
            (True, False, True, False),
        ):
            enabled.return_value = policy
            ffn._is_decode_role = decode
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=capture
                ),
                mock.patch.object(
                    plan, "_router_chunk_groups", wraps=plan._router_chunk_groups
                ) as groups,
            ):
                if not expect_chunk:
                    with self.assertRaisesRegex(
                        ValueError, "exceeds max_tokens_per_rank=16384"
                    ):
                        plan._prepare_router_projection(ffn)
                    groups.assert_not_called()
                    continue
                plan._prepare_router_projection(ffn)
                prepared_calls = groups.call_count
                with plan.router_projection(ffn):
                    self.assertEqual(groups.call_count, int(expect_chunk))
                    self.assertEqual(groups.call_count, prepared_calls)
                    if expect_chunk:
                        groups.assert_called_once_with(16384)
                    else:
                        self.assertEqual(
                            gate._ced_row_projection, plan.project_indexer_weights
                        )

    def test_router_maps_prepare_once_only_after_split_admission(self):
        plan, _ = _plan(
            131073, 0, torch.arange(130945, 131073), candidate_publication=True
        )
        gate = self._gate()
        ffn = self._ffn(gate)
        block = types.SimpleNamespace(
            forward_prefill_ced_l20=mock.Mock(),
            attn=types.SimpleNamespace(
                _prefill_produce=mock.Mock(), _prefill_query=mock.Mock()
            ),
            attn_hc=types.SimpleNamespace(pre_mix_out=None),
            ffn=ffn,
        )
        v4 = types.SimpleNamespace(layers=[None] * 20 + [block])
        supported = mock.Mock(return_value=False)
        module = types.SimpleNamespace(can_preserve_compact_mhc=supported)
        with (
            mock.patch.dict(
                sys.modules, {"rtp_llm.models_py.modules.dsv41.hc.v41_mega_mhc": module}
            ),
            mock.patch.object(
                plan, "_router_chunk_groups", wraps=plan._router_chunk_groups
            ) as build,
        ):
            self.assertFalse(plan.can_split_l20(v4))
            self.assertIsNone(plan._router_groups)
            build.assert_not_called()
            supported.return_value = True
            self.assertTrue(plan.can_split_l20(v4))
            prepared = plan._router_groups
            self.assertTrue(plan.can_split_l20(v4))
            self.assertIs(plan._router_groups, prepared)
            build.assert_called_once_with(16384)
        x = torch.ones(plan.context.chunk_length, 5)
        with (
            mock.patch.object(
                torch,
                "tensor",
                side_effect=AssertionError("mapping tensor created in L20"),
            ),
            mock.patch.object(
                plan,
                "_router_chunk_groups",
                side_effect=AssertionError("mapping rebuilt in L20"),
            ),
        ):
            with plan.router_projection(ffn):
                projected = gate._project_scores(x, gate.weight)
            torch.testing.assert_close(
                projected, F.linear(x, gate.weight), rtol=0, atol=0
            )
        self.assertFalse(hasattr(gate, "_ced_row_projection"))

    def test_gate_forward_routes_through_projection_in_both_precision_modes(self):
        gate = self._gate()
        x = torch.ones(4, 5, dtype=torch.bfloat16)
        projected = torch.tensor([[1.0, 3.0, -1.0]]).expand(4, -1)
        parent = types.ModuleType("rtp_llm.models_py.modules.dsv41")
        parent._record_tensor = types.SimpleNamespace(ENABLED=False)
        for fp32 in ("0", "1"):
            callback = mock.Mock(side_effect=lambda x, w: projected.to(x.dtype))
            gate._ced_row_projection = callback
            with (
                mock.patch.dict(os.environ, DSV4_GATE_FP32=fp32),
                mock.patch.dict(sys.modules, {parent.__name__: parent}),
            ):
                weights, indices = gate(x)
            callback.assert_called_once()
            dtype = torch.float32 if fp32 == "1" else torch.bfloat16
            self.assertEqual(
                tuple(t.dtype for t in callback.call_args.args), (dtype, dtype)
            )
            expected_weights, expected_indices = projected.softmax(-1).topk(2, dim=-1)
            torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)
            self.assertTrue(torch.equal(indices, expected_indices))

    def test_mega_and_mega_se_gate_pack_consume_gate_projection(self):
        root = Path(_CED.__file__).parent.parent / "moe/strategies"
        for filename, classname, getter in (
            ("mega.py", "MegaMoEStrategy", "_get_gate_pack_kernels"),
            ("mega_se.py", "MegaMoEStrategySE", "_get_mega_se_gate_pack_kernels"),
        ):
            path = root / filename
            cls = next(
                n
                for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.ClassDef) and n.name == classname
            )
            method = next(
                n
                for n in cls.body
                if isinstance(n, ast.FunctionDef) and n.name == "forward_with_gate_pack"
            )
            pack = mock.Mock()
            ns = dict(
                torch=torch,
                record_function_range=lambda *a: nullcontext(),
                sync_cuda_graph_warmup_ranks=lambda *a: None,
                FP4_BLOCK=32,
            )
            ns[getter] = lambda: (pack, pack, None)
            exec(
                compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
                ns,
            )
            buf = types.SimpleNamespace(
                num_max_tokens_per_rank=4,
                x=torch.empty(4, 5),
                x_sf=torch.empty(4, 1),
                topk_idx=torch.empty(4, 2),
                topk_weights=torch.empty(4, 2),
                shared_l1_acts_sf=torch.empty(4, 1),
            )
            owner = types.SimpleNamespace(
                _mega_buf=buf,
                _mega_y=torch.zeros(4, 5),
                _mega_l1_w=None,
                _mega_l1_sf=None,
                _mega_l2_w=None,
                _mega_l2_sf=None,
                cfg=types.SimpleNamespace(layer_id=20, swiglu_limit=0, ep_rank=0),
                fake_balance_expert=None,
                _maybe_pre_kernel_barrier=lambda *a: None,
                _validate_capacity=lambda *a: None,
                finalize_routing=lambda *a: None,
                _block_m=lambda *a: 128,
                _launch=mock.Mock(),
            )
            owner._gate_pack_views = lambda tokens: (
                buf.x[:tokens],
                buf.x_sf[:tokens],
                buf.topk_idx[:tokens],
                buf.topk_weights[:tokens],
                owner._mega_y[:tokens],
            )
            gate = self._gate()
            scores = torch.full((4, 3), 7, dtype=torch.bfloat16)
            gate._ced_row_projection = mock.Mock(return_value=scores)
            dg = types.ModuleType("deep_gemm")
            dg.fp8_fp4_mega_moe = mock.Mock()
            for hash_gate in (False, True):
                gate.hash = hash_gate
                gate.tid2eid = torch.zeros(4, 2, dtype=torch.long)
                gate._ced_row_projection.reset_mock()
                pack.reset_mock()
                with mock.patch.dict(sys.modules, deep_gemm=dg):
                    ns["forward_with_gate_pack"](
                        owner,
                        torch.ones(4, 5, dtype=torch.bfloat16),
                        gate,
                        torch.arange(4),
                        expert_load=None,
                    )
                gate._ced_row_projection.assert_called_once()
                pack.assert_called_once()
                self.assertIs(pack.call_args.args[1], scores)


class CedEncoderSplitTest(_SingleThreadTest):
    def test_domain_transition_releases_cached_attention_plan_views(self):
        path = Path(_CED.__file__).parent.parent / "prefill_workspace.py"
        spec = importlib.util.spec_from_file_location("ced_workspace_lifetime", path)
        workspace_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(workspace_module)
        for split_l20 in (False, True):
            with self.subTest(split_l20=split_l20):
                workspace = workspace_module.PrefillWorkspace(
                    torch.device("cpu"),
                    q_rows=4,
                    q_dim=4,
                    reserve_cp=False,
                    align_bytes=1,
                )
                indices = torch.zeros((4, 640), dtype=torch.int32)
                lengths = torch.ones(4, dtype=torch.int32)
                previous = weakref.ref(indices)
                workspace.attention_metadata(
                    torch.ones((4, 2), dtype=torch.complex64), indices, lengths, 4, 2
                )
                shared = {
                    "prefill_index_plan": (object(), indices, lengths),
                    "topk": {20: torch.ones((4, 2), dtype=torch.int32)},
                    "candidates": None,
                }
                del indices, lengths
                self.assertIsNotNone(previous())
                attn = types.SimpleNamespace(
                    _shared_attention=shared,
                    _prefill_meta_shared=types.SimpleNamespace(workspace=workspace),
                )
                block = types.SimpleNamespace(
                    attn=attn,
                    attn_hc=types.SimpleNamespace(pre_mix_out=torch.ones(4, 2)),
                    ffn_hc=types.SimpleNamespace(pre_mix_out=torch.ones(4, 2)),
                )
                model = types.SimpleNamespace(layers=[None] * 20 + [block])
                plan, _ = _plan(129, 0, torch.arange(1, 129))
                # Only isolate transport; execute the complete transition and
                # real workspace cache, including both strong ownership chains.
                plan.exchange.compact = lambda tensor: tensor
                hidden, ids = torch.ones(4, 2), torch.arange(4)
                if split_l20:
                    plan.compact_l20(block, hidden, hidden, hidden, ids)
                else:
                    plan.compact(model, hidden, ids, shared)
                self.assertIsNone(previous())
                self.assertIsNone(workspace._attention_metadata)
                self.assertNotIn("prefill_index_plan", shared)

    def test_early_admission_waits_before_reading_peer_vote(self):
        for accepted in (True, False):
            with self.subTest(accepted=accepted):
                plan, _ = _plan(129, 0, torch.arange(1, 129))
                references = ((32, 32768, True),)
                ready = torch.ones((), dtype=torch.int32)

                def complete():
                    ready.fill_(accepted)

                work = mock.Mock()
                work.wait.side_effect = complete
                plan._early_admission = (ready, work, references)
                self.assertEqual(
                    plan.prepare_early_indexer(None, None, None),
                    references if accepted else None,
                )
                work.wait.assert_called_once_with()
                self.assertIsNone(plan._early_admission)
                self.assertEqual(plan.early_indexer_fallback, not accepted)

    def test_split_minimum_counts_fresh_rows_before_model_checks_or_uploads(self):
        for fresh in (129, 16384, 32768, 65535):
            for prefix in (0, 131072):
                plan, _ = _plan(
                    fresh,
                    0,
                    torch.arange(fresh - 128, fresh),
                    prefix,
                    candidate_publication=True,
                )
                with mock.patch.object(
                    plan,
                    "_prepare_router_projection",
                    side_effect=AssertionError("short prefill prepared maps"),
                ):
                    # No model interface or mHC capability may be consulted.
                    self.assertFalse(plan.can_split_l20(object()))
                self.assertIsNone(plan._router_groups)
                with plan.candidate_publication(shared := {}):
                    self.assertIn("ced_candidate_rows", shared)

    def test_unavailable_split_interface_retains_stage0_plan(self):
        supports_mhc = mock.Mock(return_value=True)
        modules = mock.patch.dict(
            sys.modules,
            {
                "rtp_llm.models_py.modules.dsv41.hc.v41_mega_mhc": types.SimpleNamespace(
                    can_preserve_compact_mhc=supports_mhc
                )
            },
        )
        modules.start()
        self.addCleanup(modules.stop)
        plan, _ = _plan(
            65536, 0, torch.arange(65408, 65536), candidate_publication=True
        )
        block = types.SimpleNamespace(
            forward_prefill_ced_l20=mock.Mock(),
            attn=types.SimpleNamespace(
                _prefill_produce=mock.Mock(), _prefill_query=mock.Mock()
            ),
            attn_hc=types.SimpleNamespace(pre_mix_out=None),
            ffn_hc=object(),
            ffn_norm=object(),
            ffn=types.SimpleNamespace(
                gate=types.SimpleNamespace(_project_scores=F.linear),
                _should_chunk=mock.Mock(return_value=False),
            ),
        )
        v4 = types.SimpleNamespace(layers=[None] * 20 + [block])
        self.assertTrue(plan.can_split_l20(v4))
        supports_mhc.assert_called_once_with(
            block.attn_hc,
            block.ffn_hc,
            block.ffn_norm,
            use_prepared=True,
            original_tokens=16384,
            compact_tokens=32,
        )
        supports_mhc.return_value = False
        self.assertFalse(plan.can_split_l20(v4))
        supports_mhc.return_value = True
        supports_mhc.reset_mock()
        # The FFN uses the synchronized pre-compaction plan. A tiny local
        # compact batch can still be chunked and cannot use global row maps.
        with mock.patch(
            "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer.planned_moe_tokens",
            return_value=32768,
        ):
            block.ffn._should_chunk.side_effect = lambda tokens: tokens > 16384
            self.assertFalse(plan.can_split_l20(v4))
            block.ffn._should_chunk.assert_called_with(32768)
        block.ffn._should_chunk.side_effect = None
        block.ffn._should_chunk.return_value = True
        self.assertFalse(plan.can_split_l20(v4))
        block.ffn._should_chunk.return_value = False
        for owner, field in (
            (block, "forward_prefill_ced_l20"),
            (block.attn, "_prefill_produce"),
            (block.attn, "_prefill_query"),
            (block.ffn.gate, "_project_scores"),
            (block.ffn, "_should_chunk"),
        ):
            with mock.patch.object(owner, field, None):
                self.assertFalse(plan.can_split_l20(v4))
                with plan.candidate_publication(shared := {}):
                    self.assertEqual(
                        shared["ced_candidate_rows"], plan.exchange.candidate_rows_host
                    )
        block.attn_hc = types.SimpleNamespace()
        self.assertFalse(plan.can_split_l20(v4))
        block.attn_hc.pre_mix_out = None
        with mock.patch.object(block, "ffn", None):
            self.assertFalse(plan.can_split_l20(v4))
        with mock.patch.object(block.ffn, "gate", None):
            self.assertFalse(plan.can_split_l20(v4))
        plan.context = replace(plan.context, swa_replay_start=None)
        self.assertFalse(plan.can_split_l20(v4))
        supports_mhc.assert_not_called()

    def test_unsplit_swa_only_keeps_cold_and_prefix_order_and_outputs(self):
        for prefix in (0, 127):
            owner = _swa_owner(False)
            owner.compress_ratio = 0
            owner.head_dim = 2
            common = types.SimpleNamespace(
                cp_on=False,
                cp_ctx=None,
                any_cont=bool(prefix),
                topk_idxs=torch.tensor([[0, -1], [1, 0]], dtype=torch.int32),
                swa_meta=types.SimpleNamespace(
                    combined_indices=torch.tensor([[127, 126], [128, 127]]),
                    combined_lens=torch.tensor([2, 2]),
                    topk_length_kv_full=torch.tensor([1, 2]),
                ),
            )
            qkv = types.SimpleNamespace(
                kv_full=torch.arange(4).reshape(2, 2).bfloat16(),
                qr=torch.empty(2, 2),
            )
            source = qkv.kv_full.clone()
            concat = torch.empty(prefix + 2, 2)
            events = []
            owner._prefill_common_setup = lambda *a: common
            owner._prefill_compute_qkv = lambda *a, **kw: qkv
            owner._swa_prefill_concat = lambda *a: (
                events.append("read-prefix"),
                concat,
            )[1]
            owner._prefill_write_swa_fp8_paged = lambda meta, kv: events.append("write")
            owner._produce_global = mock.Mock(
                side_effect=AssertionError("SWA has no global source")
            )
            marker = object()
            owner._prefill_sparse_attention.side_effect = lambda *a, **kw: (
                events.append("attention"),
                marker,
            )[1]
            ns = owner._prefill_query.__func__.__globals__
            with mock.patch.dict(ns, dispose_tensor=lambda t: events.append("dispose")):
                result = owner._forward_prefill(torch.empty(2, 2), torch.arange(2))
            self.assertIs(result, marker)
            self.assertEqual(
                events,
                (
                    ["read-prefix", "write", "dispose", "attention"]
                    if prefix
                    else ["write", "attention", "dispose"]
                ),
            )
            launch = owner._prefill_sparse_attention.call_args.kwargs
            expected_kv = concat if prefix else qkv.kv_full
            self.assertEqual(launch["kv"].data_ptr(), expected_kv.data_ptr())
            expected_indices = (
                common.swa_meta.combined_indices if prefix else common.topk_idxs
            )
            self.assertTrue(torch.equal(launch["indices"].squeeze(1), expected_indices))
            self.assertTrue(torch.equal(qkv.kv_full, source))

    def test_forward_compacts_inside_l20_once_and_keeps_cache_and_aux_callbacks(self):
        path = Path(_CED.__file__).parent / "forward.py"
        loop = next(
            n
            for n in ast.walk(ast.parse(path.read_text()))
            if isinstance(n, ast.For)
            and isinstance(n.target, ast.Tuple)
            and [e.id for e in n.target.elts] == ["layer_idx", "layer_call"]
        )
        plan, _ = _plan(
            32768, 0, torch.arange(32640, 32768), candidate_publication=True
        )
        shared, seen, writes, captures = {}, [], [], []
        original = plan.original_context
        expert_token_counts = torch.zeros((40, 3), dtype=torch.int32)

        def layer(i):
            def call(h, ids, positions, cu, **kwargs):
                self.assertNotIn("ced_candidate_rows", shared)
                self.assertNotEqual(i, 20)
                self.assertEqual(
                    kwargs["expert_load"].expert_token_counts.data_ptr(),
                    expert_token_counts[i].data_ptr(),
                )
                expected_ctx = original if i < 20 else plan.context
                self.assertEqual(h.shape[0], expected_ctx.chunk_length)
                self.assertIs(positions, expected_ctx.global_positions)
                seen.append(i)
                return h

            return call

        def split(h, ids, positions, supplied_plan, **kwargs):
            self.assertIs(supplied_plan, plan)
            self.assertEqual(
                kwargs["expert_load"].expert_token_counts.data_ptr(),
                expert_token_counts[20].data_ptr(),
            )
            self.assertIs(positions, original.global_positions)
            self.assertNotIn("ced_candidate_rows", shared)
            seen.append(20)
            return h[:32], ids[:32]

        layers = [torch.nn.Module() for _ in range(40)]
        layers[20].forward_prefill_ced_l20 = split
        v4 = types.SimpleNamespace(
            layers=layers,
            swa_bounded_replay=False,
            _propagate_cp_ctx=mock.Mock(),
            capture_aux_hidden=lambda i, h: captures.append((i, h.shape[0])),
        )
        rebuild = mock.Mock()
        state = dict(
            logging=logging,
            host_swa_tables={},
            layer_calls=[layer(i) for i in range(40)],
            use_prefill_fast_path=False,
            routing_metadata=None,
            routing_kwargs={},
            engram_prefetch=None,
            expert_token_counts=expert_token_counts,
            expert_load_for_layer=expert_load_for_layer,
            ced_in_l20=True,
            ced_requested=False,
            ced_tail=plan,
            prefill_write_by_region=None,
            attn_inputs=None,
            shared_prefill=shared,
            layer_forward_range=lambda i: nullcontext(),
            nullcontext=nullcontext,
            h=torch.empty(original.chunk_length, 4, 3),
            input_ids=torch.arange(original.chunk_length),
            positions=original.global_positions,
            cu_seqlens=torch.tensor([0, original.chunk_length]),
            cp_ctx=original,
            v4=v4,
            kv_cache=types.SimpleNamespace(get_layer_caches=lambda i: i),
            block_tables_by_type=object(),
            ws=object(),
            capture_ids=(37, 38, 39),
            _rt_on=False,
            write_cache_store_impl=writes.append,
            release_v41_prefill_shared=lambda *a: None,
            clear_prefill_meta_shared_fp8=mock.Mock(),
            build_and_propagate_prefill_meta_fp8=rebuild,
            _profiler=types.SimpleNamespace(
                record_function_range=lambda *a: nullcontext()
            ),
        )
        with mock.patch.object(
            plan, "compact", side_effect=AssertionError("double compact")
        ):
            exec(
                compile(ast.Module(body=[loop], type_ignores=[]), str(path), "exec"),
                state,
            )
        self.assertEqual(seen, list(range(40)))
        self.assertEqual(writes, list(range(40)))
        self.assertEqual(captures, [(37, 32), (38, 32), (39, 32)])
        v4._propagate_cp_ctx.assert_called_once_with(plan.context)
        rebuild.assert_called_once()
        self.assertIs(
            rebuild.call_args.kwargs["position_ids"], plan.context.global_positions
        )
        self.assertIs(
            rebuild.call_args.kwargs["prefix_lengths"], original.prefix_lengths
        )
        self.assertEqual(rebuild.call_args.kwargs["input_lengths"].tolist(), [32])

    def test_source_phase_finishes_full_writes_without_selecting_queries(self):
        owner = _swa_owner(False)
        events = []
        x = torch.arange(258).reshape(129, 2).float()
        common = types.SimpleNamespace(
            cp_on=False,
            cp_ctx=None,
            batch_size=1,
            input_lengths=torch.tensor([129]),
            prefix_lengths=torch.tensor([16384]),
            position_ids=torch.arange(16384, 16513),
            req_id_per_token=torch.zeros(129, dtype=torch.int32),
            any_cont=True,
        )
        qkv = types.SimpleNamespace(qr=x, kv_full=x.clone())
        owner.is_kv_source = True
        owner._prefill_common_setup = mock.Mock(return_value=common)
        owner._prefill_compute_qkv = mock.Mock(return_value=qkv)
        old_prefix = torch.full((127, 2), 7.0)

        def snapshot(qkv, common, *, fresh_store=None):
            self.assertIsNone(fresh_store)
            events.append("read-prefix")
            return [torch.cat((old_prefix, qkv.kv_full))], [16384 - 127]

        def write(common, values):
            events.append("write-swa")
            self.assertEqual(values.shape[0], 129)
            old_prefix.fill_(-999)

        def global_write(values, positions, reqs, starts, lengths, **kwargs):
            events.append("write-global")
            self.assertIs(values, x)
            self.assertEqual(positions.tolist(), list(range(16384, 16513)))
            self.assertEqual(lengths.tolist(), [129])

        owner._swa_prefill_workspace = snapshot
        owner._prefill_write_swa_fp8_paged = write
        owner._produce_global = global_write
        owner._select_indices = mock.Mock(
            side_effect=AssertionError("query before transition")
        )
        prepared = owner._prefill_produce(x, common.position_ids)
        self.assertEqual(events, ["read-prefix", "write-swa", "write-global"])
        self.assertIs(prepared[1], qkv)
        self.assertTrue((prepared[2][0][:127] == 7).all())
        owner._select_indices.assert_not_called()

    def test_l20_queries_keep_prefix_halo_and_full_global_visibility(self):
        length, prefix = 129, 16384
        plan, _ = _plan(
            length, 0, torch.arange(1, length), prefix, candidate_publication=True
        )
        query_ctx = replace(plan.context, swa_replay_start=None)
        common = _l20_common(query_ctx, torch.empty(32, 1))
        owner = _swa_owner(False)
        end, swstart = prefix + length, prefix - 127
        global_kv = torch.full((end, 2), 11.0)
        swa = torch.arange(swstart, end).float()[:, None].expand(-1, 2).clone()
        owner._shared_attention["global"] = {20: [(global_kv, None)]}
        owner._select_indices = mock.Mock(
            return_value=torch.tensor([[0, -1]], dtype=torch.int32).expand(32, -1)
        )
        qkv = types.SimpleNamespace(qr=torch.empty(32, 2), kv_full=object())
        weights = torch.empty(32, 1)
        # The CPU fixture takes the eager index plan with no normalized input.
        owner._prefill_query(
            None, common, qkv, [swa], [swstart], indexer_weights=weights
        )
        self.assertIs(
            owner._select_indices.call_args.kwargs["indexer_weights"], weights
        )
        launch = owner._prefill_sparse_attention.call_args.kwargs
        self.assertEqual(launch["kv"].shape, (end + 256, 1, 2))
        for row, pos in enumerate(query_ctx.global_positions.tolist()):
            indices = launch["indices"][row]
            expected = [0] + [end + p - swstart for p in range(pos - 127, pos + 1)]
            self.assertEqual(indices[:129].tolist(), expected)
        self.assertEqual(query_ctx.global_positions[0].item(), end - 128)
        first_swa = launch["indices"][0, 1].item()
        self.assertEqual(launch["kv"][first_swa, 0, 0].item(), end - 255)
        owner._prefill_write_swa_fp8_paged.assert_not_called()
        self.assertIsNone(common.cp_ctx.swa_replay_start)
        self.assertEqual(plan.context.swa_replay_start, 1)

    def test_block_exchanges_delayed_state_and_keeps_source_and_query_domains_separate(
        self,
    ):
        root = Path(_CED.__file__).parent.parent
        ns = {
            "torch": torch,
            "F": F,
            "Tuple": tuple,
            "Optional": Optional,
            "ExpertLoadContext": ExpertLoadContext,
        }
        fallback = ast.parse((root / "hc/fallback_impl.py").read_text())
        nodes = [
            next(
                n
                for n in fallback.body
                if isinstance(n, ast.FunctionDef) and n.name == "_hc_split_sinkhorn"
            )
        ]
        delayed = ast.parse((root / "hc/delayed.py").read_text())
        nodes.append(
            next(
                n
                for n in delayed.body
                if isinstance(n, ast.FunctionDef) and n.name == "collapse_delayed"
            )
        )
        cls = next(
            n
            for n in delayed.body
            if isinstance(n, ast.ClassDef) and n.name == "DelayedHCUnit"
        )
        nodes += [
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name in ("_pre_impl", "_post_impl")
        ]
        block_ast = ast.parse((root / "block.py").read_text())
        cls = next(
            n
            for n in block_ast.body
            if isinstance(n, ast.ClassDef) and n.name == "Block"
        )
        nodes.append(
            next(
                n
                for n in cls.body
                if isinstance(n, ast.FunctionDef)
                and n.name == "forward_prefill_ced_l20"
            )
        )
        ns["_prefill_fast_norm"] = lambda norm, x: norm(x)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(root), "exec"), ns)

        def hc(previous):
            unit = types.SimpleNamespace(
                hc_mult=4,
                dim=3,
                fn=torch.zeros(24, 12),
                base=torch.linspace(-1, 1, 24),
                scale=torch.ones(3),
                norm_eps=1e-6,
                hc_eps=1e-6,
                hc_sinkhorn_iters=4,
                _previous_ref=lambda: previous,
                pre_mix_out=None,
            )
            unit.pre = types.MethodType(ns["_pre_impl"], unit)
            unit.post = types.MethodType(ns["_post_impl"], unit)
            return unit

        class Norm:
            weight = torch.ones(3)

            def __call__(self, x):
                return (
                    x.float()
                    * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
                ).to(x.dtype)

        for fail in (False, True):
            plan, _ = _plan(
                1024, 0, torch.arange(896, 1024), candidate_publication=True
            )
            rows = torch.empty(32, dtype=torch.long)
            for compact_rows, source_rows in plan.indexer_groups:
                rows[compact_rows] = source_rows
            plan.exchange.compact = lambda value: value.index_select(0, rows)
            hidden = (
                torch.arange(256 * 12).reshape(256, 4, 3).float() / 123
            ).bfloat16()
            ids = torch.arange(256) + 10000  # Preserve vision/sentinel IDs verbatim.
            previous = types.SimpleNamespace(
                pre_mix_out=torch.tensor([0.1, 0.2, 0.3, 0.4]).expand(256, 4)
            )
            a, f = hc(previous), hc(None)
            f._previous_ref = lambda: a
            expected_pre, expected_post, expected_comb = a.pre(hidden)
            original_mix = a.pre_mix_out.clone()
            norm = Norm()
            expected_norm = norm(expected_pre)
            expected_attn = expected_norm[rows] * 0.5
            expected_residual = a.post(
                expected_attn, hidden[rows], expected_post[rows], expected_comb[rows]
            )
            expected_ffn_readout = ns["collapse_delayed"](
                expected_residual, original_mix[rows]
            )
            freqs = torch.arange(1024)[:, None]
            common = _l20_common(
                plan.original_context, freqs[plan.original_context.global_positions]
            )
            fullkv = torch.arange(1024 * 3).reshape(1024, 3).bfloat16()
            QKV = namedtuple("QKV", "qr q kv_full")
            events = []
            global_state = object()
            attn = types.SimpleNamespace(
                _shared_attention={"global": {20: global_state}},
                _cp_ctx=plan.original_context,
                index_weights=torch.ones(1, 3, dtype=torch.bfloat16),
                freqs_cis=freqs,
                can_fuse_prefill_attn_norm_input_quant=lambda *args: False,
                _set_compressor_pool_context=lambda: events.append("bind"),
                _clear_compressor_pool_context=lambda: events.append("clear"),
            )

            def produce(x, positions, quant):
                events.append("producer")
                self.assertEqual(x.shape[0], 256)
                self.assertIs(attn._cp_ctx, plan.original_context)
                self.assertTrue(torch.equal(x, expected_norm))
                return common, QKV(x.clone(), None, fullkv), [fullkv], [0], None

            def query(x, meta, qkv, swa, starts, *, indexer_weights):
                events.append("query")
                self.assertIsNone(x)
                self.assertEqual(qkv.qr.shape[0], 32)
                self.assertEqual(meta.request_row_slices, (slice(0, 32),))
                self.assertTrue(torch.equal(meta.freqs_cis, common.freqs_cis[rows]))
                self.assertIs(meta.workspace, common.workspace)
                self.assertIs(meta.prefix_lengths, common.prefix_lengths)
                self.assertIsNone(meta.cp_ctx.swa_replay_start)
                self.assertIs(attn._cp_ctx, meta.cp_ctx)
                self.assertTrue(torch.equal(a.pre_mix_out, original_mix[rows]))
                self.assertIsNone(f.pre_mix_out)
                self.assertIs(qkv.kv_full, fullkv)
                self.assertIs(swa[0], fullkv)
                self.assertIs(attn._shared_attention["global"][20], global_state)
                self.assertEqual(
                    attn._shared_attention["ced_indexer_projection"],
                    plan.project_indexer_weights,
                )
                torch.testing.assert_close(
                    indexer_weights, F.linear(expected_norm, attn.index_weights)[rows]
                )
                if fail:
                    raise RuntimeError("query failure")
                return qkv.qr * 0.5

            @contextmanager
            def bind(attn, *args, **kwargs):
                previous_ctx = attn._cp_ctx
                attn._cp_ctx = kwargs.get("cp_ctx", previous_ctx)
                try:
                    yield
                finally:
                    attn._cp_ctx = previous_ctx

            attn._prefill_produce, attn._prefill_query = produce, query
            gate = CedRouterProjectionTest._gate()

            def ffn(x, ids, expert_load):
                self.assertIsNone(expert_load)
                self.assertEqual(gate._ced_row_projection, plan.project_indexer_weights)
                return x * 0.25

            block = types.SimpleNamespace(
                layer_id=20,
                engram=None,
                attn=attn,
                attn_hc=a,
                ffn_hc=f,
                attn_norm=norm,
                ffn_norm=norm,
                _prefill_fast_hc_impls=lambda: (a.pre, f.pre, a.post, f.post),
                _try_mega_mhc=mock.Mock(return_value=None),
                _sync_after_first_cp_prefill_attention=lambda: None,
                ffn=mock.Mock(
                    side_effect=ffn,
                    gate=gate,
                    _should_chunk=mock.Mock(return_value=False),
                ),
            )
            with mock.patch.dict(
                sys.modules,
                {
                    "rtp_llm.models_py.modules.dsv41.fp8.attention": types.SimpleNamespace(
                        bind_attn_cache=bind
                    )
                },
            ):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "query failure"):
                        ns["forward_prefill_ced_l20"](
                            block,
                            hidden,
                            ids,
                            common.position_ids,
                            plan,
                            expert_load=None,
                        )
                    block.ffn.assert_not_called()
                else:
                    result, result_ids = ns["forward_prefill_ced_l20"](
                        block, hidden, ids, common.position_ids, plan, expert_load=None
                    )
                    self.assertEqual(result.shape, (32, 4, 3))
                    self.assertTrue(torch.equal(result_ids, ids[rows]))
                    self.assertTrue(
                        torch.equal(
                            block.ffn.call_args.args[0], norm(expected_ffn_readout)
                        )
                    )
                    self.assertEqual(f.pre_mix_out.shape, (32, 4))
                    self.assertEqual(
                        block._try_mega_mhc.call_args.kwargs,
                        {"original_tokens": plan.original_context.chunk_length},
                    )
            self.assertFalse(hasattr(gate, "_ced_row_projection"))
            self.assertEqual(events, ["bind", "producer", "query", "clear"])
            self.assertIs(attn._cp_ctx, plan.original_context)
            self.assertTrue(
                torch.equal(
                    hidden,
                    (
                        torch.arange(256 * 12).reshape(256, 4, 3).float() / 123
                    ).bfloat16(),
                )
            )

    def test_l20_veto_keeps_stage0_prepared_megamoe(self):
        path = Path(_CED.__file__).parent.parent / "block.py"
        block_class = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.ClassDef) and n.name == "Block"
        )
        method = next(
            n
            for n in block_class.body
            if isinstance(n, ast.FunctionDef) and n.name == "forward_prefill_ced_l20"
        )
        x, ids, positions = object(), object(), object()
        ffn, attn = mock.Mock(), mock.Mock()
        attn.can_fuse_prefill_attn_norm_input_quant.return_value = False
        attn._prefill_produce.return_value = (None,) * 5
        plan = mock.Mock(early_indexer=True, early_indexer_fallback=False)
        plan.original_context.chunk_length = 256
        plan.candidate_publication.return_value = nullcontext()

        def veto(*args):
            plan.early_indexer_fallback = True

        plan.prepare_early_indexer.side_effect = veto
        hc_pre = mock.Mock(return_value=(x, None, None))
        hc_post = mock.Mock(return_value=x)
        block = types.SimpleNamespace(
            attn=attn,
            attn_norm=mock.Mock(),
            ffn=ffn,
            _prefill_fast_hc_impls=lambda: (hc_pre, hc_pre, hc_post, hc_post),
            _try_mega_mhc=mock.Mock(return_value=(x, x, None, None)),
            _sync_after_first_cp_prefill_attention=mock.Mock(),
        )
        scope = dict(
            Optional=Optional,
            ExpertLoadContext=ExpertLoadContext,
            MoE=type(ffn),
            nullcontext=nullcontext,
            _prefill_fast_norm=lambda norm, value: value,
        )
        exec(
            compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
            scope,
        )
        with mock.patch.dict(
            sys.modules,
            {
                "rtp_llm.models_py.modules.dsv41.fp8.attention": types.SimpleNamespace(
                    bind_attn_cache=lambda *args, **kwargs: nullcontext()
                )
            },
        ):
            result = scope["forward_prefill_ced_l20"](
                block, x, ids, positions, plan, None
            )
        prepared = ffn.prepare_mhc_inputs.return_value
        block._try_mega_mhc.assert_called_once_with(
            attn._prefill_query.return_value,
            x,
            None,
            None,
            original_tokens=None,
            moe_inputs=prepared,
        )
        ffn.assert_called_once_with(x, ids, expert_load=None, mhc_inputs=prepared)
        plan.compact_l20.assert_not_called()
        self.assertEqual(result, (x, ids))


class BoundedSwaConsumerTest(_SingleThreadTest):
    def test_writer_keeps_slot_alignment_and_only_writes_replay_rows(self):
        path = Path(_CED.__file__).parent.parent / "fp8/attention_v41.py"
        cls = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.ClassDef) and n.name == "AttentionV41FP8"
        )
        method = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "_prefill_write_swa_fp8_paged"
        )
        codec = mock.Mock()
        namespace = {"torch": torch, "swa_codec": codec}
        exec(
            compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
            namespace,
        )
        from collections import namedtuple

        Compaction = namedtuple("Compaction", "unique_blocks compact_slots")
        owner = types.SimpleNamespace(
            head_dim=2,
            window_size=128,
            _swa_cp_byte_sliced=lambda: True,
            _pool_raw_u8=lambda region: object(),
            _swa_entries_per_block=lambda: 136,
        )
        namespace["SWA_KV"] = 7
        for length in (129, 512, 513, 32768):
            slots = torch.arange(length, dtype=torch.int64) + 1000
            compact_slots = torch.arange(length, dtype=torch.int64) + 2000
            blocks = torch.tensor([17, 31])
            meta = types.SimpleNamespace(
                slot_mapping=slots, slot_compaction=Compaction(blocks, compact_slots)
            )
            cp = types.SimpleNamespace(
                swa_replay_start=length - 128,
                cp_rank=2,
                cp_size=4,
                gather_restore_positions=torch.arange(length - 128, length),
            )
            common = types.SimpleNamespace(cp_ctx=cp, swa_meta=meta)
            kv = torch.arange(256).reshape(128, 2).bfloat16()
            namespace[method.name](owner, common, kv)
            call = codec.quantize_and_insert_k_cache_cp_byte_sliced.call_args
            self.assertEqual(call.args[0].data_ptr(), kv.data_ptr())
            torch.testing.assert_close(call.args[0], kv, rtol=0, atol=0)
            self.assertEqual(
                call.args[2].tolist(), list(range(1000 + length - 128, 1000 + length))
            )
            actual = call.kwargs["compaction"]
            self.assertIs(actual.unique_blocks, blocks)
            self.assertEqual(
                actual.compact_slots.tolist(),
                list(range(2000 + length - 128, 2000 + length)),
            )
            self.assertIs(meta.slot_mapping, slots)
            self.assertIs(meta.slot_compaction.compact_slots, compact_slots)

    def fixture(self, *, length=385, prefix=16387, compact=True, bounded=True):
        selected = torch.arange(length - 128, length)
        if compact:
            plan, _ = _plan(length, 0, selected, prefix)
            ctx = replace(plan.context, swa_replay_start=length - 128)
        else:
            ctx, _ = _context(length, 0, prefix)
        common = types.SimpleNamespace(
            cp_ctx=ctx,
            cp_on=True,
            any_cont=prefix > 0,
            batch_size=1,
            prefix_lengths=ctx.prefix_lengths,
            req_id_per_token=ctx.req_id_per_token,
        )
        full = torch.full((length, 2), torch.nan, dtype=torch.float64)
        real_rows = 128 if compact else length
        full[-real_rows:] = (
            torch.arange(real_rows * 2, dtype=torch.float64).reshape(real_rows, 2) / 32
            + 1
        )
        owner = _swa_owner(bounded)
        qkv = types.SimpleNamespace(
            kv_full=full[-128:].clone() if compact else full,
            qr=torch.zeros(ctx.chunk_length, 2),
        )
        return owner, common, qkv

    def test_actual_workspace_keeps_compact_storage_and_absolute_origin(self):
        owner, common, qkv = self.fixture()
        buffers, starts = owner._swa_prefill_workspace(qkv, common)
        self.assertEqual(starts, [16387 + 385 - 128])
        self.assertEqual(buffers[0].shape, (128, 2))
        self.assertEqual(buffers[0].data_ptr(), qkv.kv_full.data_ptr())
        self.assertTrue(torch.isfinite(buffers[0]).all())
        owner._swa_prefill_concat.assert_not_called()

    def test_actual_sparse_indices_exclude_missing_history_and_keep_global_kv(self):
        owner, common, qkv = self.fixture()
        ctx = common.cp_ctx
        end, origin = ctx.seq_len_total, ctx.prefix_length + ctx.swa_replay_start
        global_kv = torch.full((end, 2), 2.0, dtype=torch.float64)
        selected = (
            torch.tensor([0, end // 2, -1], dtype=torch.int32)
            .expand(ctx.chunk_length, -1)
            .clone()
        )
        owner._shared_attention["global"] = {20: [(global_kv, None)]}
        # L20's cached plan is stale once the SWA domain changes at L21.
        owner._shared_attention["prefill_chunk_meta"] = object()
        owner._shared_attention["prefill_index_plan"] = object()
        owner._prefill_common_setup = mock.Mock(return_value=common)
        owner._prefill_compute_qkv = mock.Mock(return_value=qkv)
        owner._select_indices = mock.Mock(return_value=selected)
        marker = object()
        owner._prefill_sparse_attention.return_value = marker
        result = owner._forward_prefill(
            torch.zeros(ctx.chunk_length, 2), ctx.global_positions
        )
        self.assertIs(result, marker)
        launch = owner._prefill_sparse_attention.call_args.kwargs
        kv, indices, lengths = (
            launch["kv"].squeeze(1),
            launch["indices"].squeeze(1),
            launch["topk_length"],
        )
        self.assertEqual(kv.shape, (end + 128, 2))
        self.assertTrue(torch.equal(kv[:end], global_kv))
        self.assertEqual(indices.shape[1] % 64, 0)
        for row, position in enumerate(ctx.global_positions.tolist()):
            expected_swa = list(range(max(origin, position - 127), position + 1))
            expected = [0, end // 2] + [end + p - origin for p in expected_swa]
            self.assertEqual(lengths[row].item(), len(expected))
            self.assertEqual(indices[row, : len(expected)].tolist(), expected)
            self.assertTrue((indices[row, len(expected) :] == -1).all())
            self.assertTrue(
                torch.isfinite(kv[indices[row, : len(expected)].long()]).all()
            )
        # Writer receives compact KV and slices both original/compacted slots.
        self.assertIs(owner._prefill_write_swa_fp8_paged.call_args.args[1], qkv.kv_full)

    def test_noncompacted_bounded_path_never_reads_decoder_prefix_cache(self):
        for length in (128, 256):
            owner, common, qkv = self.fixture(length=length, compact=False)
            buffers, starts = owner._swa_prefill_workspace(qkv, common)
            self.assertSequenceEqual(starts, [common.cp_ctx.prefix_length])
            self.assertEqual(buffers[0].data_ptr(), qkv.kv_full.data_ptr())
            self.assertEqual(buffers[0].shape[0], length)
            owner._swa_prefill_concat.assert_not_called()
        for length in (127, 128):
            cold, common, qkv = self.fixture(length=length, prefix=0, compact=False)
            buffers, starts = cold._swa_prefill_workspace(qkv, common)
            self.assertSequenceEqual(starts, [0])
            self.assertEqual(len(buffers[0]), length)
            cold._swa_prefill_concat.assert_not_called()

    def test_disabled_workspace_keeps_cached_prefix_and_cold_paths(self):
        owner, common, qkv = self.fixture(compact=False, bounded=False)
        prefix = common.cp_ctx.prefix_length
        merged = torch.ones(1, 385 + 127, 2)
        owner._swa_prefill_concat = mock.Mock(return_value=merged)
        buffers, starts = owner._swa_prefill_workspace(qkv, common)
        self.assertEqual(starts, [prefix - 127])
        self.assertEqual(buffers[0].shape[0], 385 + 127)
        owner._swa_prefill_concat.assert_called_once_with(qkv, common, fresh_store=None)
        cold, common, qkv = self.fixture(prefix=0, compact=False, bounded=False)
        buffers, starts = cold._swa_prefill_workspace(qkv, common)
        self.assertEqual(starts, [0])
        self.assertEqual(buffers[0].data_ptr(), qkv.kv_full.data_ptr())
        cold._swa_prefill_concat.assert_not_called()

    def test_noncompacted_batched_chunk_offsets_use_fresh_lengths_only(self):
        owner = _swa_owner(True)
        common = types.SimpleNamespace(
            cp_ctx=None,
            cp_on=False,
            any_cont=True,
            batch_size=2,
            input_lengths=torch.tensor([128, 256]),
            prefix_lengths=torch.tensor([511, 1024]),
        )
        full = torch.arange(384 * 2).reshape(384, 2)
        swa, starts = owner._swa_prefill_workspace(
            types.SimpleNamespace(kv_full=full), common
        )
        self.assertEqual([len(rows) for rows in swa], [128, 256])
        self.assertEqual(starts, [511, 1024])
        globals_by_req = [(torch.zeros(639, 2), None), (torch.zeros(1280, 2), None)]
        requests = torch.tensor([1, 0, 1, 0])
        offsets, sizes, origins = owner._prefill_chunk_meta(
            globals_by_req, swa, starts, requests, full.device, common=common
        )
        self.assertEqual(offsets.flatten().tolist(), [767, 0, 767, 0])
        self.assertEqual(sizes.flatten().tolist(), [1280, 639, 1280, 639])
        self.assertEqual(origins.flatten().tolist(), [1024, 511, 1024, 511])
        owner._swa_prefill_concat.assert_not_called()


def _transport_cases():
    # A single selected row leaves three ranks with zero receives; [0..4]
    # leaves three ranks with zero sends. All still join every collective.
    yield 65, 0, torch.tensor([0]), False
    yield 65, 16387, torch.arange(5), False
    yield 65, 16387, torch.tensor([0, 9, 18, 27, 36, 45, 54, 63, 64]), False
    yield 65, 16387, torch.tensor([0, 9, 18, 27, 36, 45, 54, 63, 64]), True
    for length, prefix in ((32768, 0), (32769, 16387), (131072, 0)):
        attn, _ = _cache_fixture(length, prefix)
        selected = _CED.checkpoint_positions(
            prefix, length, attn.kv_cache_block_id_host[1, 0].tolist(), 512, 136
        )
        yield length, prefix, selected, False
    # Final128 transport geometry; create/marker semantics are tested above.
    for length, prefix, permuted in (
        (129, 0, False),
        (512, 0, False),
        (16384, 0, False),
        (16385, 0, False),
        (129, 16387, False),
        (257, 16387, False),
        (32769, 16387, False),
        (32769, 0, True),
        (131073, 0, False),
    ):
        yield length, prefix, torch.arange(length - 128, length), permuted


def _exercise_transport(rank, device, group):
    """Actual compact, reverse all-to-all, aux aliasing and KV scatter.

    Shared by the CPU/Gloo unittest and the standalone real-NCCL artifact.
    Only descriptors/model metadata are fake; payload collectives are real.
    """
    results = []
    for length, prefix, selected, permuted in _transport_cases():
        bounded = len(selected) == 128 and torch.equal(
            selected, torch.arange(length - 128, length)
        )
        plan, original_positions = _plan(
            length,
            rank,
            selected,
            prefix,
            group=group,
            device=device,
            permuted=permuted,
            candidate_publication=bounded,
        )
        model = _model()
        rows = original_positions[rank].to(device)
        padded = len(torch.cat(original_positions))
        positions = torch.arange(padded, device=device)
        # Mixed dtypes, arbitrary trailing dimensions, large IDs and sentinels.
        hidden = (positions % 127).bfloat16()[:, None, None] + torch.arange(
            12, device=device
        ).bfloat16().reshape(1, 3, 4)
        ids = positions + (1 << 33)
        pre_mix = torch.stack((positions.float(), -positions.float()), dim=1)
        topk = torch.stack(
            (positions.int(), -torch.ones_like(positions, dtype=torch.int32)), dim=1
        )
        # The real candidate producer skips pruning when all global blocks
        # fit its top-8 selection. None is a valid cross-layer shared value.
        candidates = (
            None
            if (prefix + length + 2047) // 2048 <= 8
            else (positions // 8).int()[:, None]
        )
        payloads = (hidden, ids, pre_mix, topk, candidates)
        model.layers[20].ffn_hc.pre_mix_out = pre_mix[rows]
        global_kv = object()
        shared = {
            "global": {20: global_kv},
            "topk": {20: topk[rows]},
            "candidates": candidates[rows] if candidates is not None else None,
        }
        if bounded and candidates is not None:
            ns = CedCandidatePublicationTest.selection_namespace()

            def publish(logits, values, *args, out, **kwargs):
                out.copy_(values[:, None].int())
                return out, None

            ns["prefill_candidates"] = types.SimpleNamespace(select_candidates=publish)
            shared["candidates"].fill_(-1)
            with plan.candidate_publication(shared):
                for start in range(0, rows.numel(), 512):
                    stop = min(start + 512, rows.numel())
                    ns["_apply_prefill_candidates"](
                        shared,
                        torch.empty((stop - start, 8), device=device),
                        candidates[rows[start:stop], 0],
                        slice(start, stop),
                        8,
                        1,
                        True,
                    )
            assert "ced_candidate_rows" not in shared
            expected_owner_rows = plan.exchange.candidate_rows_host
            if not expected_owner_rows:
                assert (shared["candidates"] == -1).all()
        for key in _CED._DERIVED_KEYS:
            shared[key] = object()
        actual_h, actual_ids = plan.compact(model, hidden[rows], ids[rows], shared)
        actual = (
            actual_h,
            actual_ids,
            model.layers[20].ffn_hc.pre_mix_out,
            shared["topk"][20],
            shared["candidates"],
        )
        for value, full in zip(actual, payloads):
            if full is None:
                assert value is None
                continue
            torch.testing.assert_close(
                value, _compact_oracle(full, selected, rank), rtol=0, atol=0
            )
        assert shared["global"][20] is global_kv
        assert not any(key in shared for key in _CED._DERIVED_KEYS)
        assert shared["ced_indexer_projection"].__self__ is plan
        selected_device = selected.to(device)
        expected_h = torch.zeros_like(hidden)
        expected_h[selected_device] = hidden[selected_device]
        restored_h = plan.restore_rows(actual_h)
        torch.testing.assert_close(restored_h, expected_h[rows], rtol=0, atol=0)

        # All three target captures occupy distinct columns, with aliased
        # compact input/full output and spare capacity after the output view.
        aux_full = torch.stack(
            tuple((positions % 41 + 50 * i).bfloat16() for i in range(3)), dim=1
        )
        compact_aux = _compact_oracle(aux_full, selected, rank)
        model._mtp_hidden_buffer = torch.full(
            (plan.original_context.chunk_length + 3, 3),
            -7,
            dtype=torch.bfloat16,
            device=device,
        )
        model._mtp_hidden_buffer[: plan.context.chunk_length].copy_(compact_aux)
        address = model._mtp_hidden_buffer.data_ptr()
        plan.restore_aux(model)
        expected_aux = torch.zeros_like(aux_full)
        expected_aux[selected_device] = aux_full[selected_device]
        torch.testing.assert_close(
            model._mtp_hidden_buffer[: len(rows)], expected_aux[rows], rtol=0, atol=0
        )
        assert model._mtp_hidden_buffer.data_ptr() == address
        assert (model._mtp_hidden_buffer[len(rows) :] == -7).all()
        model._note_aux_hidden_rows.assert_called_once_with(
            len(rows), is_cuda_graph=False
        )

        compact_kv = actual_h.flatten(1).contiguous()
        gathered = compact_kv.new_empty((4 * compact_kv.shape[0], compact_kv.shape[1]))
        torch.distributed.all_gather_into_tensor(gathered, compact_kv, group=group)
        out = hidden.new_full((length, 12), -999)
        restored_kv = _CP._cp_restore_gathered_full_2d(gathered, plan.context, out=out)
        assert restored_kv is out
        torch.testing.assert_close(
            restored_kv, expected_h[:length].flatten(1), rtol=0, atol=0
        )
        if len(selected) == 128 and torch.equal(
            selected, torch.arange(length - 128, length)
        ):
            replay_ctx = replace(plan.context, swa_replay_start=length - 128)
            with mock.patch.object(_COLLECTIVE, "_get_group", return_value=group):
                compact_result = _CP.cp_all_gather_full_varlen(
                    compact_kv, replay_ctx, replay_only=True
                )
            torch.testing.assert_close(
                compact_result, hidden[selected_device].flatten(1), rtol=0, atol=0
            )
            assert compact_result.shape == (128, 12)
            assert (
                compact_result.untyped_storage().nbytes()
                == compact_result.numel() * compact_result.element_size()
            )
        # Detect a skipped zero-count participant or mismatched collective order.
        heartbeat = torch.tensor([rank + 1], device=device)
        torch.distributed.all_reduce(heartbeat, group=group)
        assert heartbeat.item() == 10
        results.append(
            dict(
                length=length,
                prefix=prefix,
                selected=len(selected),
                permuted=permuted,
                send_sizes=plan.exchange.send_sizes,
                receive_sizes=plan.exchange.receive_sizes,
            )
        )
    return results


def _exercise_l20_transport(rank, device, group):
    """Exercise the actual in-Block transition, including complex RoPE rows."""
    for length, prefix, permuted in (
        (129, 0, False),
        (129, 16387, False),
        (32769, 16387, True),
        (131073, 0, False),
    ):
        selected = torch.arange(length - 128, length)
        plan, original_positions = _plan(
            length,
            rank,
            selected,
            prefix,
            group=group,
            device=device,
            permuted=permuted,
            candidate_publication=True,
        )
        positions = torch.arange(sum(map(len, original_positions)), device=device)
        rows = original_positions[rank].to(device)
        hidden = (positions % 47).bfloat16()[:, None, None].expand(-1, 4, 3).clone()
        post = torch.stack((positions.float(), -positions.float()), -1)
        comb = post[:, :, None].expand(-1, -1, 2).clone()
        mix = post + 7
        ids = positions + (1 << 33)
        freqs = torch.complex(positions.float(), -positions.float())[:, None]
        global_kv, global_keys = object(), object()
        shared = {
            "global": {20: [(global_kv, global_keys)]},
            "topk": {},
            "candidates": None,
        }
        for key in _CED._DERIVED_KEYS:
            shared[key] = object()
        block = types.SimpleNamespace(
            layer_id=20,
            attn=types.SimpleNamespace(_shared_attention=shared),
            attn_hc=types.SimpleNamespace(pre_mix_out=mix[rows]),
            ffn_hc=types.SimpleNamespace(pre_mix_out=None),
        )
        actual = plan.compact_l20(
            block, hidden[rows], post[rows], comb[rows], ids[rows]
        )
        for compact, full in zip(actual, (hidden, post, comb, ids)):
            torch.testing.assert_close(
                compact, _compact_oracle(full, selected, rank), rtol=0, atol=0
            )
        torch.testing.assert_close(
            block.attn_hc.pre_mix_out,
            _compact_oracle(mix, selected, rank),
            rtol=0,
            atol=0,
        )
        assert block.ffn_hc.pre_mix_out is None
        assert shared["global"][20][0] == (global_kv, global_keys)
        assert not any(key in shared for key in _CED._DERIVED_KEYS)
        common = _l20_common(plan.original_context, freqs[rows])
        freqs_table = freqs.new_zeros((prefix + freqs.shape[0], 1))
        freqs_table[prefix:] = freqs
        query = plan.l20_query_metadata(common, freqs_table)
        torch.testing.assert_close(
            query.freqs_cis, _compact_oracle(freqs, selected, rank), rtol=0, atol=0
        )
        assert query.cp_ctx.swa_replay_start is None
        assert plan.context.swa_replay_start == length - 128
        assert query.prefix_lengths is common.prefix_lengths
        assert query.seqlen_full == length
        assert query.cp_ctx.input_lengths_global_host == (length,)
        assert query.workspace is common.workspace
        assert query.swa_meta is None
        assert query.request_row_slices == (slice(0, 32),)
        assert (
            query.cp_ctx.global_positions.tolist()
            == _compact_oracle(positions + prefix, selected, rank).tolist()
        )
        restored = plan.restore_rows(actual[0])
        expected = torch.zeros_like(hidden)
        expected[selected.to(device)] = hidden[selected.to(device)]
        torch.testing.assert_close(restored, expected[rows], rtol=0, atol=0)
        heartbeat = torch.tensor([rank + 1], device=device)
        torch.distributed.all_reduce(heartbeat, group=group)
        assert heartbeat.item() == 10


def _exercise_batched_transport(rank, group, device="cpu"):
    device = torch.device(device)
    results = []
    for lengths, prefixes in CedBatchedBoundedReplayTest.cases():
        ranks, info = _batch_cp4_layout(lengths)
        original = _CP.build_cp_context(
            info,
            cp_size=4,
            cp_rank=rank,
            chunk_length=len(ranks[rank]),
            device=torch.device("cpu"),
            position_offset=torch.tensor(prefixes),
            kv_cache_sharded=True,
        )
        selected, offset = [], 0
        for length in lengths:
            selected.append(torch.arange(max(0, length - 128), length) + offset)
            offset += length
        selected = torch.cat(selected)
        starts = tuple(max(0, length - 128) for length in lengths)
        if device.type == "cuda":
            original = replace(
                original,
                **{
                    f.name: getattr(original, f.name).to(device)
                    for f in fields(original)
                    if f.init and isinstance(getattr(original, f.name), torch.Tensor)
                },
            )
            attn, cache = _cache_fixture(
                max(lengths), max(prefixes), region=_CED.DECODER_SWA_KV
            )
            attn.kv_cache_block_id_host = attn.kv_cache_block_id_host.expand(
                -1, len(lengths), -1
            ).clone()
            with mock.patch.object(_COLLECTIVE, "_get_group", return_value=group):
                plan = _CED.CEDPlan.create(
                    _model(), original, attn, cache, bounded_replay=True
                )
            assert plan is not None, "real CUDA batched create fell back"
            context, exchange = plan.context, plan.exchange
        else:
            context, exchange, _ = _CED._query_layout(
                original, selected, group, keep_candidate_rows=True
            )
            context = replace(
                context,
                swa_replay_start=starts[0] if len(starts) == 1 else None,
                swa_replay_starts_host=starts if len(starts) > 1 else None,
            )
        mask = info.prefill_qkv_padding_mask.to(device).bool()
        for dtype in (torch.int64, torch.bfloat16):
            full = (
                torch.arange(sum(lengths) * 3, device=device).reshape(-1, 3) % 127
            ).to(dtype)
            padded = torch.full((len(mask), 3), -919, dtype=dtype, device=device)
            padded[mask] = full
            rank_rows = ranks[rank].to(device)
            local = padded[rank_rows]
            compact = exchange.compact(local)
            torch.testing.assert_close(
                compact, _batch_compact_oracle(full, lengths, rank), rtol=0, atol=0
            )
            restored = exchange.restore(compact)
            expected = torch.zeros_like(full)
            selected_device = selected.to(device)
            expected[selected_device] = full[selected_device]
            padded.zero_()
            padded[mask] = expected
            torch.testing.assert_close(restored, padded[rank_rows], rtol=0, atol=0)
            gathered = torch.empty(
                context.padded_seq_len, 3, dtype=dtype, device=device
            )
            torch.distributed.all_gather_into_tensor(gathered, compact, group=group)
            torch.testing.assert_close(
                _CP._cp_restore_gathered_full_2d(gathered, context),
                expected,
                rtol=0,
                atol=0,
            )
            with mock.patch.object(_COLLECTIVE, "_get_group", return_value=group):
                replay = _CP.cp_all_gather_full_varlen(
                    compact, context, replay_only=True
                )
            torch.testing.assert_close(replay, full[selected_device], rtol=0, atol=0)
            assert replay.shape == (sum(min(n, 128) for n in lengths), 3)
            assert (
                replay.untyped_storage().nbytes()
                == replay.numel() * replay.element_size()
            )
        results.append(
            dict(
                batch=len(lengths),
                lengths=lengths,
                prefixes=prefixes,
                original_rows=original.chunk_length,
                compact_rows=context.chunk_length,
                selected=len(selected),
                send_sizes=exchange.send_sizes,
                receive_sizes=exchange.receive_sizes,
            )
        )
    return results


def _gloo_worker(rank, rendezvous):
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    try:
        _exercise_transport(rank, torch.device("cpu"), torch.distributed.group.WORLD)
        _exercise_l20_transport(
            rank, torch.device("cpu"), torch.distributed.group.WORLD
        )
        _exercise_batched_transport(rank, torch.distributed.group.WORLD)
    finally:
        torch.distributed.destroy_process_group()


@unittest.skipUnless(
    torch.distributed.is_available() and torch.distributed.is_gloo_available(),
    "Gloo unavailable",
)
class CedGlooTransportTest(unittest.TestCase):
    def test_four_process_roundtrip_including_zero_participants(self):
        with tempfile.TemporaryDirectory(prefix="ced-gloo-") as directory:
            ctx = torch.multiprocessing.spawn(
                _gloo_worker,
                args=("file://" + directory + "/store",),
                nprocs=4,
                join=False,
            )
            deadline = time.monotonic() + 90
            try:
                while not ctx.join(timeout=1):
                    if time.monotonic() > deadline:
                        self.fail("CED Gloo transport exceeded 90 seconds")
            finally:
                # Only children owned by this test; never touch external jobs.
                for process in ctx.processes:
                    if process.is_alive():
                        process.terminate()
                for process in ctx.processes:
                    process.join(timeout=5)


def _toy_decoder(encoder, window, layers, start=0):
    """Uniform causal SWA plus query-dependent attention to full encoder KV."""
    hidden = encoder[start:].clone()
    positions = torch.arange(start, encoder.shape[0])
    visible = torch.arange(encoder.shape[0])[None, :] <= positions[:, None]
    counts = torch.arange(1, hidden.shape[0] + 1).clamp(max=window)[:, None]
    outputs = []
    for _ in range(layers):
        # Each query still sees the entire causal encoder KV, even in tail mode.
        scores = hidden @ encoder.T / encoder.shape[1] ** 0.5
        global_out = scores.masked_fill(~visible, -torch.inf).softmax(-1) @ encoder
        local_out = (
            F.pad(hidden, (0, 0, window - 1, 0)).unfold(0, window, 1).sum(-1) / counts
        )
        hidden = 0.6 * hidden + 0.3 * local_out + 0.1 * torch.tanh(global_out)
        outputs.append(hidden)
    return outputs


def _explicit_truncated_swa_decoder(
    encoder, window, layers, start, *, include_zero_holes=False
):
    """Independent scalar-row oracle: enumerate only materialized SWA keys.

    The adversarial option models the incorrect zero-filled full-KV domain.
    Global encoder keys remain fully visible up to each absolute query row.
    """
    state = {row: encoder[row].clone() for row in range(start, len(encoder))}
    zero = torch.zeros_like(encoder[0])
    outputs = []
    for _ in range(layers):
        following = {}
        for row, query in state.items():
            global_keys = encoder[: row + 1]
            scores = global_keys @ query / encoder.shape[1] ** 0.5
            global_out = scores.softmax(0) @ global_keys
            left = max(0 if include_zero_holes else start, row - window + 1)
            local_keys = torch.stack(
                [state.get(key, zero) for key in range(left, row + 1)]
            )
            following[row] = (
                0.6 * query + 0.3 * local_keys.mean(0) + 0.1 * global_out.tanh()
            )
        state = following
        outputs.append(torch.stack(list(state.values())))
    return outputs


class BoundedReplayApproximationTest(_SingleThreadTest):
    def test_actual_dspark_indices_read_only_live128_and_current_queries(self):
        path = (
            Path(_CP.__file__).parents[2]
            / "model_desc/deepseek_v41_base_dspark_model.py"
        )
        tree = ast.parse(path.read_text())
        cls = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "DeepSeekV4DSparkModel"
        )
        methods = [
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef)
            and n.name in ("_global_pool_slots", "_build_noncausal_indices")
        ]
        namespace = {"torch": torch, "Tuple": tuple}
        exec(
            compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"),
            namespace,
        )
        owner = types.SimpleNamespace(
            _gen_num_per_cycle=7,
            _v4_args=types.SimpleNamespace(window_size=128),
            _global_pool_slots=namespace["_global_pool_slots"].__func__,
        )
        build = types.MethodType(namespace["_build_noncausal_indices"], owner)
        for end in (131072, 131073, 131199, 131200):
            with self.subTest(end=end):
                table = torch.zeros(1, 260, dtype=torch.int32)
                table[0, 255:258] = torch.tensor([13, 37, 5])
                indices, lengths = build(
                    torch.tensor([end]), torch.tensor([True]), table, 136, 512
                )
                expected = [
                    int(table[0, p // 512]) * 136 + p % 136
                    for p in range(end - 128, end + 7)
                ]
                self.assertEqual(lengths.tolist(), [135])
                self.assertEqual(indices.shape, (7, 256))
                expected_tensor = torch.tensor(expected, dtype=torch.int32)
                self.assertTrue(
                    torch.equal(indices[:, :135], expected_tensor.expand(7, -1))
                )
                self.assertTrue((indices[:, 135:] == -1).all())
                # All physical cells except actual context/query writes remain
                # poisoned. Do not assert equality of unused ring slack.
                pool = torch.full((38 * 136,), torch.nan)
                pool[expected_tensor.long()] = torch.arange(135).float()
                self.assertTrue(torch.isfinite(pool[indices[:, :135].long()]).all())

    def test_final128_matches_explicit_truncated_oracle_not_full_decoder(self):
        encoder = torch.zeros(384, 2, dtype=torch.float64)
        encoder[:256, 0] = 1
        encoder[256:, 1] = 0.25
        full = _toy_decoder(encoder, 128, 19)
        replay = _toy_decoder(encoder, 128, 19, start=256)
        explicit = _explicit_truncated_swa_decoder(encoder, 128, 19, 256)
        for got, expected in zip(replay, explicit):
            torch.testing.assert_close(got, expected, rtol=1e-12, atol=1e-12)
        self.assertGreater((replay[-1][-1] - full[-1][-1]).abs().max().item(), 1e-3)
        # All three target captures are approximate; layout equality does not
        # imply equality with the full model or with exact CED.
        for got, expected in zip(replay[-3:], full[-3:]):
            self.assertGreater((got - expected[-128:]).abs().max().item(), 1e-3)

    def test_zero_filled_omitted_history_is_not_a_masked_key(self):
        encoder = torch.ones(384, 2, dtype=torch.float64)
        replay = _explicit_truncated_swa_decoder(encoder, 128, 19, 256)
        contaminated = _explicit_truncated_swa_decoder(
            encoder, 128, 19, 256, include_zero_holes=True
        )
        # Even zero-valued omitted keys change the attention denominator.
        self.assertGreater((replay[0][0] - contaminated[0][0]).abs().max().item(), 0.1)
        self.assertGreater(
            (replay[-1][-1] - contaminated[-1][-1]).abs().max().item(), 1e-3
        )

    def test_live128_survives_two_block_crossings_and_speculative_rollback(self):
        window, span, ring, gamma = 128, 512, 136, 7

        def write(cache, positions):
            for position in positions:
                cache[(position // span, position % ring)] = position

        def check(cache, positions):
            for position in positions:
                self.assertEqual(
                    cache.get((position // span, position % ring)), position
                )

        for residue in (0, 1, 7, 127, 128, 135, 136, 255, 505, 511):
            end = 131072 + residue
            initial = {}
            write(initial, range(end - window, end))
            draft, target = initial.copy(), initial.copy()
            write(draft, range(end, end + gamma))
            check(draft, range(end - window, end + gamma))
            write(target, range(end, end + gamma + 1))
            for query in range(end, end + gamma + 1):
                check(target, range(query - window + 1, query + 1))
            write(draft, range(end, end + gamma + 1))
            for advance in range(1, gamma + 2):
                with self.subTest(residue=residue, accepted_advance=advance):
                    committed = end + advance
                    next_draft = draft.copy()
                    write(next_draft, range(committed, committed + gamma))
                    check(next_draft, range(committed - window, committed + gamma))
        # Replay length 128 does NOT permit shrinking physical ring capacity.
        end, bad_ring = 4096 + 256, 128
        slots = {p % bad_ring: p for p in range(end - window, end)}
        slots.update({p % bad_ring: p for p in range(end, end + gamma)})
        self.assertNotEqual(slots[(end - window) % bad_ring], end - window)


class CedDependencyConeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_full_and_tail_match_inside_cone_including_aux_windows(self):
        generator = torch.Generator().manual_seed(41)
        for window, layers in ((3, 4), (5, 7)):
            with self.subTest(window=window, layers=layers):
                keep = window + layers * (window - 1)
                encoder = torch.randn(keep + 37, 3, generator=generator).double()
                start = encoder.shape[0] - keep
                full = _toy_decoder(encoder, window, layers)
                tail = _toy_decoder(encoder, window, layers, start)
                for depth, (expected, actual) in enumerate(zip(full, tail), 1):
                    halo = depth * (window - 1)
                    torch.testing.assert_close(
                        actual[halo:], expected[start + halo :], rtol=1e-12, atol=1e-12
                    )
                # Three target captures feed parallel draft KV projections;
                # all three must describe the same absolute last-W positions.
                expected_aux = torch.cat([h[-window:] for h in full[-3:]], dim=1)
                actual_aux = torch.cat([h[-window:] for h in tail[-3:]], dim=1)
                torch.testing.assert_close(
                    actual_aux, expected_aux, rtol=1e-12, atol=1e-12
                )
                projection = torch.randn(9, 4, generator=generator).double()
                torch.testing.assert_close(
                    actual_aux @ projection,
                    expected_aux @ projection,
                    rtol=1e-12,
                    atol=1e-12,
                )

    def test_one_less_halo_row_corrupts_required_aux_boundary(self):
        window, layers = 5, 4
        keep = window + layers * (window - 1)
        # Place an impulse at the earliest required ancestor of the first aux
        # row. A shortened tail loses it; a sufficient tail must preserve it.
        encoder = torch.zeros(64, 2, dtype=torch.float64)
        encoder[-keep, 0] = 1
        full = _toy_decoder(encoder, window, layers)[-1]
        enough = _toy_decoder(encoder, window, layers, 64 - keep)[-1]
        short = _toy_decoder(encoder, window, layers, 64 - keep + 1)[-1]
        torch.testing.assert_close(enough[-window:], full[-window:], rtol=0, atol=1e-14)
        self.assertGreater((short[-window] - full[-window]).abs().max().item(), 1e-6)

    def test_128_rows_only_is_not_exact_for_19_decoder_layers(self):
        encoder = torch.zeros(384, 2, dtype=torch.float64)
        encoder[:256, 0] = 1
        encoder[256:, 1] = 0.25
        full = _toy_decoder(encoder, window=128, layers=19)
        replay = _toy_decoder(encoder, window=128, layers=19, start=256)
        # Keeping full global KV does not recover decoder-side SWA history.
        self.assertGreater((full[-1][-1] - replay[-1][-1]).abs().max().item(), 1e-3)
        for expected, actual in zip(full[-3:], replay[-3:]):
            self.assertGreater((expected[-128:] - actual).abs().max().item(), 1e-3)


class CedTopologyLayoutTest(_SingleThreadTest):
    def test_non_power_of_two_and_wide_cp_layout_matches_reference(self):
        lengths, prefixes = (17, 129, 513), (3, 128, 4099)
        selected = torch.tensor([0, 5, 16, 17, 45, 145, 146, 200, 600, 658])
        for cp in (1, 2, 3, 4, 5, 8):
            original_chunks = tuple(((n + 2 * cp - 1) // (2 * cp)) * 2 for n in lengths)
            for rank in range(cp):
                with self.subTest(cp=cp, rank=rank):
                    reference, vectorized = [[] for _ in range(7)], [
                        [] for _ in range(7)
                    ]
                    _CED._reference_query_layout_loop(
                        lengths,
                        prefixes,
                        original_chunks,
                        selected,
                        cp,
                        rank,
                        *reference,
                    )
                    _CED._vectorized_query_layout_rows(
                        lengths,
                        prefixes,
                        original_chunks,
                        selected,
                        cp,
                        rank,
                        *vectorized,
                    )
                    for expected, actual in zip(reference[:-1], vectorized[:-1]):
                        self.assertTrue(
                            torch.equal(torch.cat(expected), torch.cat(actual))
                        )
                    self.assertEqual(reference[-1], vectorized[-1])


if __name__ == "__main__":
    unittest.main()
