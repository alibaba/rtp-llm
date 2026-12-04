"""V4.1 broadcast prefill-meta per-forward cache.

Covers ``AttentionV41FP8._build_shared_prefill_meta``'s
``prefill_meta_common`` cache in the shared per-forward state:

* bucket builds with the SAME rope kind and the SAME input tensors return
  the first build's meta object without re-running the SWA planner
  (``AttentionFP8._build_shared_prefill_meta`` is invoked once);
* a different rope kind (base vs compressed) or different input-tensor
  identities rebuild;
* ``_begin_forward`` drops the cache so a later forward cannot observe a
  stale entry;
* the request-slices decoration is applied to the cached result exactly
  like the fresh build.
"""

import ast
import os
import sys
import unittest
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock, patch

import torch

_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rtp_llm.models_py.modules.dsv41.attn_type import DECODER_SWA_KV, SWA_KV
from rtp_llm.models_py.modules.dsv41.fp8._v41_indexer_source import IndexerKeySource
from rtp_llm.models_py.modules.dsv41.fp8.attention import AttentionFP8  # noqa: E402
from rtp_llm.models_py.modules.dsv41.fp8.attention import bind_attn_cache
from rtp_llm.models_py.modules.dsv41.fp8.attention_v41 import (  # noqa: E402
    AttentionV41FP8,
)
from rtp_llm.models_py.modules.dsv41.fp8.prefill_meta import (
    _flat_optional,
    build_and_propagate_prefill_meta_fp8,
    clear_prefill_meta_shared_fp8,
    release_v41_prefill_shared,
)
from rtp_llm.models_py.modules.dsv41.prefill_workspace import PrefillWorkspace


def _tagged_cache(**kwargs):
    cache = SimpleNamespace(**kwargs)
    mapping = kwargs.get("layer_region_to_group_id")
    original = kwargs.get("get_layer_cache", lambda *args: SimpleNamespace())

    def get_layer_cache(layer, tag):
        if mapping is not None and mapping[layer].get(tag, -1) < 0:
            raise RuntimeError("layer does not own tag")
        return original(layer, tag)

    cache.get_layer_cache = get_layer_cache
    cache.get_seq_size_per_block = lambda tag: kwargs["group_seq_size_per_block"][
        kwargs["group_tags"].index(tag)
    ]
    return cache


class _FakeMeta(NamedTuple):
    batch_size: int = 1
    seqlen: int = 8
    cp_on: bool = False
    freqs_cis: object = None
    request_row_slices: object = None
    workspace: object = None
    swa_meta: object = None
    cp_ctx: object = None


def _make_attn(ratio: int, layer_id: int, shared: dict) -> AttentionV41FP8:
    attn = AttentionV41FP8.__new__(AttentionV41FP8)
    torch.nn.Module.__init__(attn)
    attn.layer_id = layer_id
    attn.compress_ratio = ratio
    attn.window_size = 128
    attn._shared_attention = shared
    shared.setdefault("layers", {})[layer_id] = attn
    # Rope-construction parameters (model-level constants in production).
    attn._rope_base = 160000
    attn._rope_max_seq_len = 131200
    attn._rope_o_seq_len = 131200
    attn._rope_factor = 16.0
    attn._rope_beta_fast = 32
    attn._rope_beta_slow = 1
    attn._rope_dim = 64
    attn._cp_ctx = None
    attn._kv_cache = None
    attn._block_tables_by_type = None
    return attn


class _ParentCalls:
    def __init__(self):
        self.count = 0
        self.seen_args = []

    # ``super()._build_shared_prefill_meta`` looks the attribute up on
    # ``AttentionFP8``; a plain callable class attribute is NOT bound, so the
    # call receives exactly the override's forwarded (x, start_pos, **kwargs).
    def __call__(self, *args, **kwargs):
        self.count += 1
        self.seen_args.append((args, kwargs))
        return _FakeMeta()


def _inputs():
    return dict(
        sp_per_req=torch.zeros(1, dtype=torch.int64),
        cu_seqlens=torch.tensor([0, 8], dtype=torch.int64),
        batch_size=1,
        input_lengths=torch.tensor([8], dtype=torch.int32),
        prefix_lengths=torch.tensor([0], dtype=torch.int32),
        position_ids=torch.arange(8, dtype=torch.int64),
        req_id_per_token=torch.zeros(8, dtype=torch.int32),
        max_seqlen_q=8,
    )


class V41PrefillMetaCacheTest(unittest.TestCase):
    def test_flat_optional_preserves_identity_or_normalizes_strided_input(self):
        source = torch.arange(17)
        self.assertIsNone(_flat_optional(None))
        self.assertIs(_flat_optional(source), source)
        self.assertTrue(torch.equal(_flat_optional(source[::2]), source[::2]))
        self.assertTrue(_flat_optional(source[::2]).is_contiguous())
        self.assertTrue(torch.equal(_flat_optional(source.view(1, 17)), source))

    def test_cross_region_query_reuse_checks_window_context_and_input_identity(self):
        from rtp_llm.models_py.modules.dsv41.fp8 import _swa_ops_triton as swa_ops
        from rtp_llm.models_py.modules.dsv41.fp8.attention import SwaPrefillMeta

        x, inputs = torch.zeros(8, 5120), _inputs()
        owner = _make_attn(0, 0, {})
        owner.rope_head_dim = 64
        owner.freqs_cis = torch.arange(32 * 8).reshape(32, 8).float()

        def swa(**kwargs):
            values = dict.fromkeys(SwaPrefillMeta._fields)
            values.update(
                slot_mapping=torch.tensor([len(builds)]),
                query_start_loc=kwargs["cu_seqlens"],
                combined_seq_lens=kwargs["prefix_lengths"] + kwargs["input_lengths"],
                topk_length_kv_full=kwargs["topk_length_kv_full"],
                combined_gather_len_max=0,
                M=0,
                prefix_len_max=0,
            )
            builds.append(kwargs)
            return SwaPrefillMeta(**values)

        builds = []
        with (
            patch.object(owner, "_build_swa_prefill_meta_varlen", side_effect=swa),
            patch.object(owner, "_ensure_freqs_cis_bound"),
            patch.object(
                swa_ops,
                "compute_window_topk_and_length_varlen",
                return_value=(
                    torch.zeros(8, 128, dtype=torch.int32),
                    torch.ones(8, dtype=torch.int32),
                ),
            ) as topk,
        ):
            source = AttentionFP8._build_shared_prefill_meta(owner, x, 0, **inputs)
            reused = AttentionFP8._build_shared_prefill_meta(
                owner,
                x,
                0,
                **inputs,
                reuse_query_meta=(128, source),
                reuse_freqs_meta=source,
            )
            self.assertEqual(topk.call_count, 1)
            self.assertIs(reused.topk_idxs, source.topk_idxs)
            self.assertIs(reused.freqs_cis, source.freqs_cis)
            self.assertIs(reused.row_seqlens_full, source.row_seqlens_full)
            self.assertIsNot(reused.swa_meta.slot_mapping, source.swa_meta.slot_mapping)
            self.assertIs(builds[-1]["reuse_query_swa_meta"], source.swa_meta)
            for changed in (
                dict(reuse_query_meta=(127, source)),
                dict(reuse_query_meta=(128, source._replace(cp_ctx=object()))),
                dict(
                    reuse_query_meta=(
                        128,
                        source._replace(position_ids=inputs["position_ids"].clone()),
                    )
                ),
            ):
                before = topk.call_count
                AttentionFP8._build_shared_prefill_meta(
                    owner, x, 0, **inputs, **changed
                )
                self.assertEqual(topk.call_count, before + 1)
                self.assertIsNone(builds[-1]["reuse_query_swa_meta"])

    def test_workspace_views_release_with_plan_and_at_forward_exit(self):
        workspace = PrefillWorkspace(
            torch.device("cpu"), q_rows=4, q_dim=8, reserve_cp=False, align_bytes=1
        )
        layers = {
            i: SimpleNamespace(
                index_source_layer_id=2,
                _prefill_meta_shared=SimpleNamespace(workspace=workspace),
            )
            for i in (2, 3)
        }
        indices = torch.zeros(9, 8, dtype=torch.int32)
        reference = weakref.ref(indices)
        lengths = torch.ones(9, dtype=torch.int32)
        freqs = torch.ones(9, 2, dtype=torch.complex64)
        workspace.attention_metadata(freqs, indices, lengths, 9, 4)
        shared = {
            "layers": layers,
            "topk": {2: object()},
            "prefill_index_plan": (indices, lengths),
        }
        del indices
        with patch.object(
            workspace,
            "clear_attention_metadata",
            wraps=workspace.clear_attention_metadata,
        ) as clear:
            release_v41_prefill_shared(shared, 2)
            self.assertIsNotNone(reference())
            clear.assert_not_called()
            release_v41_prefill_shared(shared, 3)
            self.assertIsNone(reference())
            clear.assert_called_once_with()
            self.assertNotIn("prefill_index_plan", shared)
            release_v41_prefill_shared(shared, 3)
            clear.assert_called_once_with()

            # Final cleanup also drops views if no index plan was registered.
            indices = torch.zeros(9, 8, dtype=torch.int32)
            reference = weakref.ref(indices)
            workspace.attention_metadata(freqs, indices, lengths, 9, 4)
            del indices
            release_v41_prefill_shared(shared)
            self.assertIsNone(reference())
            self.assertEqual(clear.call_count, 2)
            self.assertIs(shared["layers"], layers)

    def test_release_rechecks_changed_consumers_and_noncontiguous_layers(self):
        future = SimpleNamespace(
            kv_source_layer_id=2, index_source_layer_id=4, is_index_source=True
        )
        # Registry insertion order need not follow execution order. Missing
        # source attributes retain the existing None-source semantics.
        layers = {9: future, 3: SimpleNamespace(), 1: SimpleNamespace()}
        shared = {
            "layers": layers,
            "global": {
                None: IndexerKeySource("dense", object()),
                2: IndexerKeySource("dense", object()),
                7: IndexerKeySource("dense", object()),
            },
            "topk": {4: object(), 7: object()},
            "candidates": object(),
            "prefill_chunk_meta": object(),
            "prefill_index_plan": object(),
        }
        release_v41_prefill_shared(shared, 1)
        self.assertEqual(set(shared["global"]), {None, 2})
        self.assertEqual(set(shared["topk"]), {4})
        self.assertIn("candidates", shared)

        future.kv_source_layer_id = 7
        future.index_source_layer_id = 7
        future.is_index_source = False
        release_v41_prefill_shared(shared, 3)
        self.assertEqual(shared["global"], {})
        self.assertEqual(shared["topk"], {})
        self.assertNotIn("prefill_chunk_meta", shared)
        self.assertNotIn("prefill_index_plan", shared)
        self.assertNotIn("candidates", shared)
        self.assertIs(shared["layers"], layers)

    def test_exception_exit_joins_async_work_before_releasing_metadata(self):
        events = []
        global_rows = torch.ones(3, 8)
        reference = weakref.ref(global_rows)
        shared = {"global": {2: IndexerKeySource("dense", [(global_rows, object())])}}

        def wait(kind):
            # Pending producers still depend on the same metadata/storage
            # when their completion is handed to the forward stream.
            self.assertIsNotNone(reference())
            self.assertIn("global", shared)
            events.append(kind)

        def clear():
            self.assertEqual(set(events), {"pool.wait", "state.wait"})
            events.append("clear")

        workspace = SimpleNamespace(clear_attention_metadata=clear)
        shared["layers"] = {
            2: SimpleNamespace(
                _prefill_meta_shared=SimpleNamespace(workspace=workspace)
            )
        }
        shared["prefill_pool_ready"] = SimpleNamespace(wait=lambda: wait("pool.wait"))
        shared["prefill_state_ready"] = SimpleNamespace(wait=lambda: wait("state.wait"))
        del global_rows
        with self.assertRaisesRegex(ValueError, "query projection failed"):
            try:
                raise ValueError("query projection failed")
            finally:
                release_v41_prefill_shared(shared)
        self.assertEqual(events[-1], "clear")
        self.assertEqual(len(events), 3)
        self.assertIsNone(reference())
        for key in ("global", "prefill_pool_ready", "prefill_state_ready"):
            self.assertNotIn(key, shared)

    def test_state_prefetch_aborted_before_pool_publication_is_joined_once(self):
        events = []
        shared = {
            "layers": {},
            "prefill_state_ready": SimpleNamespace(
                wait=lambda: events.append("state.wait")
            ),
        }
        with self.assertRaisesRegex(RuntimeError, "QKV failed"):
            try:
                raise RuntimeError("QKV failed")
            finally:
                release_v41_prefill_shared(shared)
        release_v41_prefill_shared(shared)
        self.assertEqual(events, ["state.wait"])
        self.assertEqual(shared, {"layers": {}})

    def test_shared_tensors_live_until_their_last_consumer(self):
        layers = {
            i: SimpleNamespace(
                kv_source_layer_id=2 if i < 8 else 8,
                index_source_layer_id=2 if i < 4 else (4 if i < 8 else 8),
                is_index_source=i in (2, 4, 8),
            )
            for i in range(2, 10)
        }
        shared = {
            "layers": layers,
            "global": {2: IndexerKeySource("dense", torch.ones(2))},
            "topk": {2: torch.ones(2)},
            "candidates": torch.ones(2),
            "prefill_chunk_meta": torch.ones(2),
        }
        shared["prefill_index_plan"] = (shared["topk"][2], torch.ones(2))
        global_ref = weakref.ref(shared["global"][2].keys)
        topk_ref = weakref.ref(shared["topk"][2])
        candidate_ref = weakref.ref(shared["candidates"])

        release_v41_prefill_shared(shared, 2)
        self.assertIsNotNone(global_ref())
        self.assertIsNotNone(topk_ref())
        release_v41_prefill_shared(shared, 3)
        self.assertIsNone(topk_ref())
        self.assertNotIn("prefill_index_plan", shared)
        self.assertIsNotNone(global_ref())
        release_v41_prefill_shared(shared, 7)
        self.assertIsNone(global_ref())
        self.assertNotIn("prefill_chunk_meta", shared)
        self.assertIsNotNone(candidate_ref())
        release_v41_prefill_shared(shared, 8)
        self.assertIsNone(candidate_ref())
        self.assertIs(shared["layers"], layers)

    def test_broadcast_releases_bucket_cache_after_success_or_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                shared = {}
                layers = [_make_attn(r, i, shared) for i, r in enumerate((0, 2, 1))]
                model = SimpleNamespace(
                    layers=[SimpleNamespace(attn=a) for a in layers]
                )
                for attn in layers:
                    attn._prefill_meta_shared = object()
                calls = []

                def parent(*args, **kwargs):
                    calls.append(1)
                    if fail and len(calls) == 2:
                        raise RuntimeError("second bucket failed")
                    return _FakeMeta()

                with (
                    patch.object(AttentionFP8, "_build_shared_prefill_meta", parent),
                    patch.object(AttentionFP8, "_ensure_freqs_cis_bound"),
                ):

                    def build():
                        build_and_propagate_prefill_meta_fp8(
                            model,
                            torch.zeros(8, 5120),
                            0,
                            None,
                            None,
                            workspace=None,
                            **_inputs(),
                        )

                    if fail:
                        with self.assertRaisesRegex(
                            RuntimeError, "second bucket failed"
                        ):
                            build()
                        self.assertTrue(
                            all(a._prefill_meta_shared is None for a in layers)
                        )
                    else:
                        build()
                        self.assertTrue(
                            all(a._prefill_meta_shared is not None for a in layers)
                        )
                self.assertEqual(len(calls), 2 if fail else 3)
                self.assertNotIn("prefill_meta_common", shared)

    def test_broadcast_reuse_restores_full_swa_and_preserves_parent_rope(self):
        shared = {}
        attn = _make_attn(2, 2, shared)
        x, inputs = torch.zeros(8, 5120), _inputs()
        full_swa, current_freqs = object(), object()
        source = _FakeMeta(swa_meta=full_swa, freqs_cis=object())
        # A prior same-key entry must not bypass parent RoPE identity checks.
        self._build(attn, x, 0, inputs)
        with patch.object(
            AttentionFP8,
            "_build_shared_prefill_meta",
            return_value=_FakeMeta(swa_meta=None, freqs_cis=current_freqs),
        ) as parent:
            actual = attn._build_shared_prefill_meta(
                x, 0, **inputs, reuse_common_meta=source, reuse_freqs_meta=source
            )
        self.assertEqual(parent.call_count, 1)
        self.assertIs(parent.call_args.kwargs["reuse_common_meta"], source)
        self.assertIs(parent.call_args.kwargs["reuse_freqs_meta"], source)
        self.assertIs(actual.swa_meta, full_swa)
        self.assertIs(actual.freqs_cis, current_freqs)
        self.assertEqual(actual.request_row_slices, (slice(0, 8),))
        self.assertEqual(attn.compress_ratio, 2)

    def test_reuse_exception_restores_ratio_and_does_not_publish(self):
        attn = _make_attn(1, 20, {})
        with patch.object(
            AttentionFP8,
            "_build_shared_prefill_meta",
            side_effect=RuntimeError("reuse failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "reuse failed"):
                attn._build_shared_prefill_meta(
                    torch.zeros(8, 5120),
                    0,
                    **_inputs(),
                    reuse_common_meta=_FakeMeta(swa_meta=object()),
                )
        self.assertEqual(attn.compress_ratio, 1)
        self.assertEqual(attn._shared_attention["prefill_meta_common"], {})

    def _build(self, attn, x, start_pos, inputs):
        with patch.object(
            AttentionFP8, "_build_shared_prefill_meta", _ParentCalls()
        ) as parent:
            meta = attn._build_shared_prefill_meta(x, start_pos, **inputs)
            return meta, parent

    def test_same_rope_kind_and_inputs_reuse_first_build(self):
        shared = {}
        layer2 = _make_attn(2, 2, shared)
        layer20 = _make_attn(1, 20, shared)
        x = torch.zeros(8, 5120, dtype=torch.bfloat16)
        inputs = _inputs()

        meta2, parent = self._build(layer2, x, 0, inputs)
        self.assertEqual(parent.count, 1)
        # Second compressed-rope bucket (layer 20, ratio 1): identical inputs,
        # same rope parameters -> served from the cache, parent not re-run.
        meta20, parent20 = self._build(layer20, x, 0, inputs)
        self.assertEqual(parent20.count, 0)
        self.assertIs(meta2, meta20)
        self.assertEqual(len(shared["prefill_meta_common"]), 1)

    def test_base_rope_rebuilds_then_compressed_reuses(self):
        shared = {}
        layer0 = _make_attn(0, 0, shared)
        layer2 = _make_attn(2, 2, shared)
        layer20 = _make_attn(1, 20, shared)
        x = torch.zeros(8, 5120, dtype=torch.bfloat16)
        inputs = _inputs()

        meta0, parent0 = self._build(layer0, x, 0, inputs)
        self.assertEqual(parent0.count, 1)
        meta2, parent2 = self._build(layer2, x, 0, inputs)
        self.assertEqual(parent2.count, 1)
        self.assertIsNot(meta0, meta2)
        meta20, parent20 = self._build(layer20, x, 0, inputs)
        self.assertEqual(parent20.count, 0)
        self.assertIs(meta2, meta20)
        # Two rope kinds cached.
        self.assertEqual(len(shared["prefill_meta_common"]), 2)

    def test_different_input_identity_rebuilds(self):
        shared = {}
        layer2 = _make_attn(2, 2, shared)
        x = torch.zeros(8, 5120, dtype=torch.bfloat16)
        meta_a, parent_a = self._build(layer2, x, 0, _inputs())
        self.assertEqual(parent_a.count, 1)
        # Fresh input tensors (new forward) -> miss.
        meta_b, parent_b = self._build(layer2, x, 0, _inputs())
        self.assertEqual(parent_b.count, 1)
        self.assertIsNot(meta_a, meta_b)
        self.assertEqual(len(shared["prefill_meta_common"]), 2)

    def test_different_scalars_rebuild(self):
        shared = {}
        layer2 = _make_attn(2, 2, shared)
        x = torch.zeros(8, 5120, dtype=torch.bfloat16)
        inputs = _inputs()
        meta_a, _ = self._build(layer2, x, 0, inputs)
        inputs2 = dict(inputs, max_seqlen_q=16)
        meta_b, parent_b = self._build(layer2, x, 0, inputs2)
        self.assertEqual(parent_b.count, 1)
        self.assertIsNot(meta_a, meta_b)

    def test_begin_forward_drops_cache(self):
        shared = {}
        layer0 = _make_attn(0, 0, shared)
        layer2 = _make_attn(2, 2, shared)
        x = torch.zeros(8, 5120, dtype=torch.bfloat16)
        inputs = _inputs()
        self._build(layer2, x, 0, inputs)
        self.assertIn("prefill_meta_common", shared)
        # The min-layer-id layer clears the per-forward shared state.
        layer0._begin_forward()
        self.assertNotIn("prefill_meta_common", shared)
        # After the clear, the same inputs rebuild.
        _, parent = self._build(layer2, x, 0, inputs)
        self.assertEqual(parent.count, 1)

    def test_request_slices_applied_to_cached_result(self):
        shared = {}
        layer2 = _make_attn(2, 2, shared)
        layer20 = _make_attn(1, 20, shared)
        x = torch.zeros(8, 5120, dtype=torch.bfloat16)
        inputs = _inputs()
        # Production request slices are mandatory even with a stale A/B env.
        with patch.dict(os.environ, {"DSV41_PREFILL_REQUEST_SLICES": "0"}):
            meta2, parent = self._build(layer2, x, 0, inputs)
            self.assertEqual(parent.count, 1)
            self.assertEqual(meta2.request_row_slices, (slice(0, 8),))
            meta20, parent20 = self._build(layer20, x, 0, inputs)
            self.assertEqual(parent20.count, 0)
            self.assertEqual(meta20.request_row_slices, (slice(0, 8),))
            self.assertIs(meta2, meta20)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for actual SWA planner")
class V41CommonMetaIntegrationTest(unittest.TestCase):
    def assert_meta_equal(self, got, want):
        if isinstance(want, torch.Tensor):
            self.assertEqual(got.dtype, want.dtype)
            self.assertEqual(got.shape, want.shape)
            self.assertTrue(torch.equal(got, want))
        elif isinstance(want, tuple):
            self.assertEqual(len(got), len(want))
            for a, b in zip(got, want):
                self.assert_meta_equal(a, b)
        else:
            self.assertEqual(got, want)

    def fixture(self, rank, prefixes, *, bound=True, compressed_first=False):
        lengths = (9, 3, 5)
        chunks = tuple(2 * ((n + 7) // 8) for n in lengths)
        positions, requests = [], []
        for b, (n, p, chunk) in enumerate(zip(lengths, prefixes, chunks)):
            half = chunk // 2
            local = list(range(rank * half, (rank + 1) * half)) + list(
                range((7 - rank) * half, (8 - rank) * half)
            )
            positions.extend(p + min(i, n - 1) for i in local)
            requests.extend([b] * chunk)
        device = "cuda"
        tensor = lambda values, dtype=torch.int32: torch.tensor(
            values, device=device, dtype=dtype
        )
        cp = SimpleNamespace(
            cp_size=4,
            cp_rank=rank,
            kv_cache_sharded=True,
            seq_len_full=sum(lengths),
            chunk_lengths_per_req=chunks,
            input_lengths_global=tensor(lengths),
            cu_seqlens_global=tensor([0, 9, 12, 17]),
            global_positions=tensor(positions, torch.int64),
        )
        ratios = (2, 1, 2, 1) if compressed_first else (0, 2, 1, 2, 1)
        normal_count = len(ratios) - 2
        raw = [
            torch.zeros((8, 18048), device=device, dtype=torch.uint8) for _ in range(2)
        ]
        mapping = []
        for i in range(len(ratios)):
            row = {}
            row[SWA_KV if i < normal_count else DECODER_SWA_KV] = int(i >= normal_count)
            mapping.append(row)
        cache = (
            _tagged_cache(
                group_tags=[SWA_KV, DECODER_SWA_KV],
                layer_region_to_group_id=mapping,
                seq_size_per_block=128,
                group_seq_size_per_block=[128, 128],
                get_layer_cache=lambda layer, region: SimpleNamespace(
                    kv_cache_base=raw[int(layer >= normal_count)]
                ),
            )
            if bound
            else None
        )
        tables = (
            {
                SWA_KV: tensor([[1, 2]] * 3),
                DECODER_SWA_KV: tensor([[3, 4]] * 3),
            }
            if bound
            else None
        )
        base = torch.arange(4096 * 32, device=device, dtype=torch.float32).reshape(
            4096, 32
        )
        compressed = base + 0.5
        layers = []
        for i, ratio in enumerate(ratios):
            a = _make_attn(ratio, i, {})
            a.rope_head_dim = 64
            a.head_dim = 512
            a._cp_ctx = cp
            a.freqs_cis = compressed if ratio else base
            a._pool_spec = {SWA_KV: (torch.uint8, 528)}
            layers.append(a)
        x = torch.zeros(sum(chunks), 5120, device=device, dtype=torch.bfloat16)
        inputs = dict(
            sp_per_req=tensor(prefixes, torch.int64),
            cu_seqlens=tensor([0, chunks[0], sum(chunks[:2]), sum(chunks)]),
            batch_size=3,
            input_lengths=tensor(chunks),
            prefix_lengths=tensor(prefixes),
            position_ids=cp.global_positions,
            req_id_per_token=tensor(requests),
            max_seqlen_q=max(chunks),
        )
        return layers, x, inputs, cache, tables, normal_count

    def test_actual_parent_cp4_broadcast_exact_region_rope_and_reentry(self):
        from rtp_llm.models_py.modules.dsv41.fp8 import _swa_ops_triton as swa_ops

        for rank in range(4):
            for prefixes, bound, compressed_first in (
                ((127, 0, 129), True, False),
                ((0, 0, 0), True, False),
                ((127, 0, 129), False, False),
                ((1, 0, 513), True, True),
            ):
                with self.subTest(
                    rank=rank,
                    prefixes=prefixes,
                    bound=bound,
                    compressed_first=compressed_first,
                ):
                    layers, x, inputs, cache, tables, normal_count = self.fixture(
                        rank, prefixes, bound=bound, compressed_first=compressed_first
                    )
                    expected = []
                    for a in layers:
                        with bind_attn_cache(a, cache, tables):
                            expected.append(
                                a._build_shared_prefill_meta(x, 0, **inputs)
                            )
                        a._shared_attention.pop("prefill_meta_common", None)
                    model = SimpleNamespace(
                        layers=[SimpleNamespace(attn=a) for a in layers]
                    )
                    workspace = object()
                    calls = []
                    planner = AttentionFP8._build_swa_prefill_meta_varlen

                    def counted(attn, *args, **kwargs):
                        calls.append(attn._swa_cache_region)
                        return planner(attn, *args, **kwargs)

                    with (
                        patch.object(
                            AttentionFP8, "_build_swa_prefill_meta_varlen", counted
                        ),
                        patch.object(
                            swa_ops,
                            "compute_window_topk_and_length_varlen",
                            wraps=swa_ops.compute_window_topk_and_length_varlen,
                        ) as topk,
                    ):
                        build_and_propagate_prefill_meta_fp8(
                            model, x, 0, cache, tables, workspace=workspace, **inputs
                        )
                    self.assertEqual(len(calls), 2 if bound else 1)
                    flat_window_needed = not (bound and any(prefixes))
                    self.assertEqual(topk.call_count, int(flat_window_needed))
                    if flat_window_needed:
                        self.assertEqual(
                            layers[0]._prefill_meta_shared.topk_idxs.ndim, 2
                        )
                        self.assertEqual(
                            layers[0]._prefill_meta_shared.topk_idxs.dtype,
                            torch.int32,
                        )
                    else:
                        self.assertIsNone(layers[0]._prefill_meta_shared.topk_idxs)
                        self.assertIsNone(
                            layers[0]._prefill_meta_shared.swa_meta.topk_length_kv_full
                        )
                    for a, want in zip(layers, expected):
                        got = a._prefill_meta_shared
                        for field in want._fields:
                            if field not in ("workspace", "cp_ctx"):
                                self.assert_meta_equal(
                                    getattr(got, field), getattr(want, field)
                                )
                        self.assertIs(got.workspace, workspace)
                        self.assertIsNone(a._kv_cache)
                        self.assertEqual(got.freqs_cis_source_id, id(a.freqs_cis))
                    source = layers[0]._prefill_meta_shared.swa_meta
                    for a in layers[:normal_count]:
                        self.assertIs(a._prefill_meta_shared.swa_meta, source)
                    if bound:
                        other = layers[-1]._prefill_meta_shared.swa_meta
                        self.assertIsNot(other, source)
                        self.assertIs(layers[-2]._prefill_meta_shared.swa_meta, other)
                        self.assertIsNot(other.slot_mapping, source.slot_mapping)
                        self.assertIs(other.query_start_loc, source.query_start_loc)
                        self.assertIs(other.combined_seq_lens, source.combined_seq_lens)
                        self.assertIs(
                            layers[-1]._prefill_meta_shared.topk_idxs,
                            layers[0]._prefill_meta_shared.topk_idxs,
                        )
                    # Full real parent must honor a different table identity even
                    # with an existing same-rope-kind cache entry and reuse source.
                    a = layers[1]
                    source_meta = layers[0]._prefill_meta_shared
                    with bind_attn_cache(a, cache, tables):
                        same = a._build_shared_prefill_meta(
                            x,
                            0,
                            **inputs,
                            reuse_common_meta=source_meta,
                            reuse_freqs_meta=a._prefill_meta_shared,
                        )
                        self.assertIs(same.freqs_cis, a._prefill_meta_shared.freqs_cis)
                        a.freqs_cis = a.freqs_cis + 7
                        different = a._build_shared_prefill_meta(
                            x,
                            0,
                            **inputs,
                            reuse_common_meta=source_meta,
                            reuse_freqs_meta=same,
                        )
                        self.assertTrue(
                            torch.equal(
                                different.freqs_cis,
                                a.freqs_cis.index_select(0, inputs["position_ids"]),
                            )
                        )
                        self.assertIsNot(different.freqs_cis, same.freqs_cis)
                        self.assertIs(different.swa_meta, source_meta.swa_meta)
                    # Same identities on a new broadcast still rebuild; errors
                    # clear propagated state, and a subsequent invocation recovers.
                    calls.clear()
                    with patch.object(
                        AttentionFP8, "_build_swa_prefill_meta_varlen", counted
                    ):
                        build_and_propagate_prefill_meta_fp8(
                            model, x, 0, cache, tables, workspace=workspace, **inputs
                        )
                    self.assertEqual(len(calls), 2 if bound else 1)
                    with patch.object(
                        layers[1],
                        "_build_shared_prefill_meta",
                        side_effect=RuntimeError("injected"),
                    ):
                        with self.assertRaisesRegex(RuntimeError, "injected"):
                            build_and_propagate_prefill_meta_fp8(
                                model,
                                x,
                                0,
                                cache,
                                tables,
                                workspace=workspace,
                                **inputs,
                            )
                    self.assertTrue(all(a._prefill_meta_shared is None for a in layers))
                    build_and_propagate_prefill_meta_fp8(
                        model, x, 0, cache, tables, workspace=workspace, **inputs
                    )


class V41SwaWriteReuseDispatchTest(unittest.TestCase):
    def test_group_tags_reach_v41_metadata_host_table_in_either_order(self):
        for regions in (
            (SWA_KV, DECODER_SWA_KV),
            (DECODER_SWA_KV, SWA_KV),
        ):
            with self.subTest(regions=regions):
                self.assertTrue(all(isinstance(region, str) for region in regions))
                ids = regions
                shared = {}
                layers = [_make_attn(0 if i == 0 else 1, i, shared) for i in range(40)]
                mapping = [{} for _ in layers]
                for i, attn in enumerate(layers):
                    attn.swa_bounded_replay = i >= 20
                    region = DECODER_SWA_KV if i >= 20 else SWA_KV
                    mapping[i][region] = ids.index(region)
                cache = _tagged_cache(
                    group_tags=regions, layer_region_to_group_id=mapping
                )
                host = torch.stack(
                    [
                        torch.full(
                            (32, 3), (ids.index(region) + 1) * 10, dtype=torch.int32
                        )
                        for region in ids
                    ]
                )
                tables = {region: host[ids.index(region)].clone() for region in ids}
                model = SimpleNamespace(
                    layers=[SimpleNamespace(attn=a) for a in layers]
                )
                calls = []

                def parent(attn, *args, **kwargs):
                    region = attn._swa_cache_region
                    received = kwargs.get("host_swa_table")
                    self.assertIsInstance(received, torch.Tensor)
                    self.assertEqual(
                        received.data_ptr(), host[ids.index(region)].data_ptr()
                    )
                    self.assertTrue(torch.equal(received, host[ids.index(region)]))
                    calls.append((attn.layer_id, region))
                    return _FakeMeta(swa_meta=object())

                with (
                    patch.object(AttentionFP8, "_build_shared_prefill_meta", parent),
                    patch.object(AttentionFP8, "_ensure_freqs_cis_bound"),
                ):
                    build_and_propagate_prefill_meta_fp8(
                        model,
                        torch.zeros(8, 1),
                        0,
                        cache,
                        tables,
                        host_swa_tables={
                            region: host[ids.index(region)] for region in ids
                        },
                        workspace=None,
                        stop_layer=21,
                        **_inputs(),
                    )
                    self.assertEqual(
                        calls, [(0, SWA_KV), (1, SWA_KV), (20, DECODER_SWA_KV)]
                    )
                    calls.clear()
                    build_and_propagate_prefill_meta_fp8(
                        model,
                        torch.zeros(8, 1),
                        0,
                        cache,
                        tables,
                        first_layer=21,
                        host_swa_tables={
                            region: host[ids.index(region)] for region in ids
                        },
                        workspace=None,
                        **_inputs(),
                    )
                    self.assertEqual(calls, [(21, DECODER_SWA_KV)])
                    retained = layers[21]._prefill_meta_shared
                    layers[-1]._set_prefill_meta_shared(None)
                    layers[-1].compress_ratio = 2
                    calls.clear()
                    build_and_propagate_prefill_meta_fp8(
                        model,
                        torch.zeros(8, 1),
                        0,
                        cache,
                        tables,
                        first_layer=21,
                        host_swa_tables={
                            region: host[ids.index(region)] for region in ids
                        },
                        workspace=None,
                        fill_missing=True,
                        **_inputs(),
                    )
                    self.assertEqual(calls, [(39, DECODER_SWA_KV)])
                    self.assertIs(layers[21]._prefill_meta_shared, retained)
                    self.assertIsNotNone(layers[-1]._prefill_meta_shared)

    def test_write_only_requires_compressed_bounded_consumer(self):
        for ratio in (0, 1, 2):
            for bounded in (False, True):
                attn = _make_attn(ratio, 21, {})
                attn.swa_bounded_replay = bounded
                with patch.object(
                    AttentionFP8, "_build_shared_prefill_meta", return_value=_FakeMeta()
                ) as parent:
                    attn._build_shared_prefill_meta(torch.zeros(8, 1), 0, **_inputs())
                self.assertEqual(
                    parent.call_args.kwargs["swa_write_only"], bounded and ratio != 0
                )
                self.assertEqual(attn.compress_ratio, ratio)

    def test_remaining_layers_reuse_only_same_region_and_original_write_domain(self):
        from rtp_llm.models_py.modules.dsv41.fp8.prefill_meta import (
            clear_prefill_meta_shared_fp8,
        )

        for changed in (
            None,
            "table",
            "missing_table",
            "cache",
            "prefix",
            "fresh",
            "cu",
            "rank",
            "size",
            "sharded",
            "host",
        ):
            with self.subTest(changed=changed):
                shared = {}
                layers = [_make_attn(0 if i == 0 else 1, i, shared) for i in range(40)]
                mapping = [{} for _ in layers]
                for i in range(40):
                    mapping[i][SWA_KV if i < 20 else DECODER_SWA_KV] = int(i >= 20)
                cache = _tagged_cache(
                    group_tags=(SWA_KV, DECODER_SWA_KV),
                    layer_region_to_group_id=mapping,
                )
                tables = {
                    SWA_KV: torch.tensor([[1]]),
                    DECODER_SWA_KV: torch.tensor([[2]]),
                }
                cp = SimpleNamespace(
                    cp_size=4,
                    cp_rank=0,
                    kv_cache_sharded=True,
                    seq_len_full=256,
                    input_lengths_global=torch.tensor([256]),
                    cu_seqlens_global=torch.tensor([0, 256]),
                    prefix_lengths=torch.tensor([1000]),
                    input_lengths_global_host=(256,),
                    prefix_lengths_host=(1000,),
                )
                for a in layers:
                    a.swa_bounded_replay = a.layer_id >= 20
                    a._cp_ctx = cp
                model = SimpleNamespace(
                    layers=[SimpleNamespace(attn=a) for a in layers]
                )
                calls = []

                def parent(attn, *args, **kwargs):
                    calls.append((attn.layer_id, kwargs.get("reuse_swa_write_meta")))
                    return _FakeMeta(
                        cp_ctx=attn._cp_ctx,
                        swa_meta=SimpleNamespace(
                            # A slot is numeric; cache identity is carried separately by tag.
                            slot_mapping=torch.tensor(
                                [(SWA_KV, DECODER_SWA_KV).index(attn._swa_cache_region)]
                            ),
                            slot_compaction=object(),
                        ),
                    )

                with (
                    patch.object(AttentionFP8, "_build_shared_prefill_meta", parent),
                    patch.object(AttentionFP8, "_ensure_freqs_cis_bound"),
                ):
                    previous = build_and_propagate_prefill_meta_fp8(
                        model,
                        torch.zeros(8, 1),
                        0,
                        cache,
                        tables,
                        workspace=object(),
                        stop_layer=21,
                        **_inputs(),
                    )
                    self.assertEqual(set(previous), {SWA_KV, DECODER_SWA_KV})
                    self.assertEqual(calls[-1], (20, None))
                    self.assertEqual(
                        previous[DECODER_SWA_KV].slot_mapping.tolist(), [1]
                    )
                    self.assertFalse(hasattr(previous[DECODER_SWA_KV], "workspace"))
                    new_cp = SimpleNamespace(**vars(cp))
                    if changed == "table":
                        tables = {
                            **tables,
                            DECODER_SWA_KV: tables[DECODER_SWA_KV].clone(),
                        }
                    elif changed == "missing_table":
                        # Two absent tables must never establish identity reuse.
                        previous[DECODER_SWA_KV] = previous[DECODER_SWA_KV]._replace(
                            block_table=None
                        )
                        tables = {SWA_KV: tables[SWA_KV], DECODER_SWA_KV: None}
                    elif changed == "cache":
                        cache = SimpleNamespace(**vars(cache))
                    elif changed in ("prefix", "fresh", "cu"):
                        name = {
                            "prefix": "prefix_lengths",
                            "fresh": "input_lengths_global",
                            "cu": "cu_seqlens_global",
                        }[changed]
                        setattr(new_cp, name, getattr(cp, name).clone())
                    elif changed == "rank":
                        new_cp.cp_rank = 1
                    elif changed == "size":
                        new_cp.cp_size = 2
                    elif changed == "sharded":
                        new_cp.kv_cache_sharded = False
                    elif changed == "host":
                        new_cp.prefix_lengths_host = (999,)
                    for a in layers:
                        a._cp_ctx = new_cp
                    clear_prefill_meta_shared_fp8(model)
                    calls.clear()
                    build_and_propagate_prefill_meta_fp8(
                        model,
                        torch.zeros(4, 1),
                        0,
                        cache,
                        tables,
                        workspace=None,
                        first_layer=21,
                        reuse_write_by_region=previous,
                        **_inputs(),
                    )
                self.assertEqual([i for i, _ in calls], [21])
                self.assertEqual(
                    calls[0][1] is previous[DECODER_SWA_KV], changed is None
                )
                self.assertTrue(
                    all(a._prefill_meta_shared is None for a in layers[:21])
                )
                self.assertTrue(
                    all(a._prefill_meta_shared is not None for a in layers[21:])
                )

    def test_stop_layer_skips_only_tail_buckets_and_rebuilds_after_compaction(self):
        for separate_decoder in (False, True):
            for options in ({}, {"stop_layer": None}, {"stop_layer": 21}):
                with self.subTest(decoder=separate_decoder, options=options):
                    shared = {}
                    layers = [
                        _make_attn(0 if i == 0 else 1, i, shared) for i in range(40)
                    ]
                    mapping = [
                        (
                            {DECODER_SWA_KV: 1}
                            if separate_decoder and i >= 21
                            else {SWA_KV: 0}
                        )
                        for i in range(40)
                    ]
                    cache = _tagged_cache(
                        group_tags=(SWA_KV, DECODER_SWA_KV),
                        layer_region_to_group_id=mapping,
                    )
                    tables = {
                        SWA_KV: torch.tensor([[1]]),
                        DECODER_SWA_KV: torch.tensor([[2]]),
                    }
                    model = SimpleNamespace(
                        layers=[SimpleNamespace(attn=a) for a in layers]
                    )
                    for attn in layers:
                        attn._prefill_meta_shared = object()
                    calls = []

                    def parent(attn, *args, **kwargs):
                        calls.append(attn.layer_id)
                        return _FakeMeta()

                    with (
                        patch.object(
                            AttentionFP8, "_build_shared_prefill_meta", parent
                        ),
                        patch.object(AttentionFP8, "_ensure_freqs_cis_bound"),
                    ):
                        previous = build_and_propagate_prefill_meta_fp8(
                            model,
                            torch.zeros(8, 1),
                            0,
                            cache,
                            tables,
                            workspace=object(),
                            **options,
                            **_inputs(),
                        )
                        skipped = separate_decoder and options.get("stop_layer") == 21
                        self.assertEqual(
                            calls,
                            [0, 1, 21] if separate_decoder and not skipped else [0, 1],
                        )
                        self.assertTrue(
                            all(a._prefill_meta_shared is not None for a in layers[:21])
                        )
                        for attn in layers[21:]:
                            self.assertEqual(attn._prefill_meta_shared is None, skipped)
                            if not separate_decoder:
                                self.assertIs(
                                    attn._prefill_meta_shared,
                                    layers[1]._prefill_meta_shared,
                                )

                        clear_prefill_meta_shared_fp8(model)
                        calls.clear()
                        build_and_propagate_prefill_meta_fp8(
                            model,
                            torch.zeros(4, 1),
                            0,
                            cache,
                            tables,
                            workspace=None,
                            first_layer=21,
                            reuse_write_by_region=previous,
                            **_inputs(),
                        )
                    self.assertEqual(calls, [21])
                    self.assertTrue(
                        all(a._prefill_meta_shared is None for a in layers[:21])
                    )
                    self.assertTrue(
                        all(a._prefill_meta_shared is not None for a in layers[21:])
                    )


class V41CedMetadataPrologueTest(unittest.TestCase):
    @staticmethod
    def _prologue():
        path = Path(__file__).resolve().parents[2] / "prefill/forward.py"
        tree = ast.parse(path.read_text())
        for forward in tree.body:
            match forward:
                case ast.FunctionDef(name="forward_layers"):
                    break
        else:
            raise AssertionError("forward_layers not found")
        assignments = {}
        for index, node in enumerate(forward.body):
            match node:
                case ast.Assign(targets=[ast.Name(id=name), *_]):
                    assignments[name] = index
        body = forward.body[
            assignments["ced_tail"] : assignments["layer_forward_range"]
        ]
        prefix = ast.parse("from __future__ import annotations").body
        return compile(
            ast.Module(body=prefix + body, type_ignores=[]), str(path), "exec"
        )

    @staticmethod
    def _state(*, allow_ced=True):
        events = Mock()
        return dict(
            torch=torch,
            allow_ced=allow_ced,
            _env_flag=lambda name: True,
            shared_prefill={},
            _rt_on=False,
            _fwd_dbg=SimpleNamespace(enabled=lambda: False),
            CEDPlan=SimpleNamespace(create=events.create),
            v4=SimpleNamespace(
                fp8_kv_cache=True,
                swa_bounded_replay=True,
                args=SimpleNamespace(swa_replay_tokens=4),
                layers=[None] * 40,
            ),
            cp_ctx=SimpleNamespace(
                first_position_host=0,
                input_lengths_global_host=(8,),
                prefix_lengths=torch.tensor([0]),
                req_id_per_token=torch.zeros(8, dtype=torch.int32),
            ),
            attn_inputs=None,
            kv_cache=object(),
            block_tables_by_type={},
            prepare_hidden_fn=None,
            record_range_ctx=nullcontext,
            positions=torch.arange(8),
            cu_seqlens=None,
            h=torch.zeros(8, 1),
            ws=object(),
            host_block_table_for_tag=lambda *args: None,
            host_block_tables=lambda *args: None,
            build_and_propagate_prefill_meta_fp8=events.build,
            clear_prefill_meta_shared_fp8=events.clear,
            release_v41_prefill_shared=events.release,
            events=events,
        )

    def test_initial_build_limits_decoder_bucket_only_when_ced_requested(self):
        code = self._prologue()
        for allow_ced, stop_layer in ((False, None), (True, 21)):
            with self.subTest(allow_ced=allow_ced):
                state = self._state(allow_ced=allow_ced)
                exec(code, state)
                events = state["events"]
                events.create.assert_not_called()
                events.build.assert_called_once()
                self.assertEqual(
                    events.build.call_args.kwargs["stop_layer"], stop_layer
                )

    def test_initial_build_failure_propagates_before_late_ced_plan(self):
        code = self._prologue()
        state = self._state()
        events = state["events"]
        error = RuntimeError("initial metadata failed")
        events.build.side_effect = error
        with self.assertRaisesRegex(RuntimeError, "initial metadata failed") as raised:
            exec(code, state)
        self.assertIs(raised.exception, error)
        events.create.assert_not_called()
        events.build.assert_called_once()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class V41SwaHostPlanCudaTest(unittest.TestCase):
    @staticmethod
    def builder_fixture(batch, bounded):
        host, table, cp = V41SwaHostPlanCudaTest.fixture(batch)
        lengths, prefixes = cp.input_lengths_global_host, cp.prefix_lengths_host
        chunks = tuple(((n + 7) // 8) * 2 for n in lengths)
        positions, requests, cu = [], [], [0]
        for req, (n, prefix, chunk) in enumerate(zip(lengths, prefixes, chunks)):
            half = chunk // 2
            local = list(range(half)) + list(range(7 * half, 8 * half))
            positions.extend(prefix + min(i, n - 1) for i in local)
            requests.extend([req] * chunk)
            cu.append(cu[-1] + chunk)
        cp.global_positions = torch.tensor(positions, dtype=torch.long, device="cuda")
        cp.seq_len_full = sum(lengths)
        raw = torch.empty((33, 18048), device="cuda", dtype=torch.uint8)
        attn = _make_attn(0, 21, {})
        attn.swa_bounded_replay = bounded
        attn.head_dim = 512
        attn._cp_ctx = cp
        attn._pool_spec = {SWA_KV: (torch.uint8, 528)}
        attn._kv_cache = _tagged_cache(
            group_tags=[SWA_KV],
            group_seq_size_per_block=[512],
            seq_size_per_block=512,
            get_layer_cache=lambda *args: SimpleNamespace(kv_cache_base=raw),
        )
        attn._block_tables_by_type = {SWA_KV: table}
        kwargs = dict(
            seqlen=sum(chunks),
            device=table.device,
            any_cont=any(prefixes),
            batch_size=batch,
            cu_seqlens=torch.tensor(cu, dtype=torch.int32, device="cuda"),
            input_lengths=torch.tensor(chunks, dtype=torch.int32, device="cuda"),
            prefix_lengths=cp.prefix_lengths,
            position_ids=cp.global_positions,
            req_id_per_token=torch.tensor(requests, dtype=torch.int32, device="cuda"),
            topk_length_kv_full=torch.ones(
                sum(chunks), device="cuda", dtype=torch.int32
            ),
        )
        return attn, host, kwargs

    def test_bounded_metadata_keeps_writes_skips_prefix_and_reuses_storage(self):
        for batch in (1, 32, 64):
            owner, host, kwargs = self.builder_fixture(batch, True)
            old = owner._build_swa_prefill_meta_varlen(**kwargs)
            new = owner._build_swa_prefill_meta_varlen(
                **kwargs, host_swa_table=host, write_only=True
            )
            self.assertTrue(torch.equal(new.slot_mapping, old.slot_mapping))
            self.assertTrue(
                torch.equal(
                    new.slot_compaction.unique_blocks, old.slot_compaction.unique_blocks
                )
            )
            self.assertTrue(
                torch.equal(
                    new.slot_compaction.compact_slots, old.slot_compaction.compact_slots
                )
            )
            for field in (
                "cache_slot_mapping",
                "cache_compaction",
                "combined_indices",
                "combined_lens",
                "slot_in_flat",
                "combined_gather_lens",
            ):
                self.assertIsNone(getattr(new, field))
            with patch.object(
                owner,
                "_build_swa_cp_byte_compaction",
                side_effect=AssertionError("unexpected rebuild"),
            ):
                reused = owner._build_swa_prefill_meta_varlen(
                    **kwargs, host_swa_table=host, write_only=True, reuse_write_meta=new
                )
            self.assertIs(reused.slot_mapping, new.slot_mapping)
            self.assertIs(reused.slot_compaction, new.slot_compaction)
            # Exact / pure-SWA still consumes all prefix and combined metadata.
            with patch(
                "rtp_llm.models_py.modules.dsv41.fp8._swa_ops_triton.compute_prefill_gather_lens",
                side_effect=AssertionError("CP must not build unused gather lengths"),
            ):
                full = owner._build_swa_prefill_meta_varlen(
                    **kwargs, host_swa_table=host
                )
            self.assertIsNone(full.combined_gather_lens)
            if kwargs["any_cont"]:
                expected = torch.tensor(
                    [min(p, 127) for p in owner._cp_ctx.prefix_lengths_host],
                    device="cuda",
                    dtype=torch.int32,
                )
                torch.testing.assert_close(
                    full.cache_gather_lens, expected, rtol=0, atol=0
                )
            for field in old._fields:
                a, b = getattr(full, field), getattr(old, field)
                if isinstance(a, torch.Tensor):
                    self.assertTrue(torch.equal(a, b), field)
                elif isinstance(a, tuple):
                    for x, y in zip(a, b):
                        self.assertTrue(
                            torch.equal(x, y) if isinstance(x, torch.Tensor) else x == y
                        )
                else:
                    self.assertEqual(a, b)

    @staticmethod
    def fixture(batch, extreme=False):
        lengths = tuple((1, 129, 513, 2049, 5987)[i % 5] for i in range(batch))
        if extreme:
            lengths = (131073,) + (1,) * (batch - 1)
        prefixes = tuple((0, 17, 511, 16387, 30720, 98304)[i % 6] for i in range(batch))
        columns = (max(p + n for p, n in zip(prefixes, lengths)) + 511) // 512 + 1
        host = (torch.arange(batch * columns).reshape(batch, columns) % 31 + 1).int()
        host[:, ::7] = 0
        host[:, 1::11] = -3
        offsets = [0]
        for n in lengths:
            offsets.append(offsets[-1] + n)
        cp = SimpleNamespace(
            cp_size=4,
            cp_rank=0,
            kv_cache_sharded=True,
            prefix_lengths_host=prefixes,
            input_lengths_global_host=lengths,
            prefix_lengths=torch.tensor(prefixes, device="cuda", dtype=torch.int64),
            input_lengths_global=torch.tensor(
                lengths, device="cuda", dtype=torch.int32
            ),
            cu_seqlens_global=torch.tensor(offsets, device="cuda", dtype=torch.int32),
        )
        return host, host.cuda(), cp

    @staticmethod
    def reference(table, cp, read):
        from rtp_llm.models_py.modules.dsv41.fp8 import _swa_ops_triton as ops
        from rtp_llm.models_py.modules.dsv41.fp8._swa_cp_byte_sliced import (
            build_cp_byte_sliced_slot_compaction,
        )
        from rtp_llm.models_py.modules.dsv41.fp8.attention import (
            _build_suffix_pool_slot_mapping,
        )

        gather = cp.prefix_lengths.clamp(max=127).int() if read else None
        if read:
            slots = _build_suffix_pool_slot_mapping(
                block_table=table,
                seq_lens=cp.prefix_lengths,
                gather_lens=gather,
                entries_per_block=136,
                tokens_per_block_for_block_table=512,
                ring_entries=136,
            )
        else:
            slots = ops.compute_swa_slot_mapping(
                table,
                cp.cu_seqlens_global,
                (cp.prefix_lengths + cp.input_lengths_global).int(),
                sum(cp.input_lengths_global_host),
                pool_entries_per_block=136,
                tokens_per_block_for_block_table=512,
                ring_entries=136,
            )
        compact = build_cp_byte_sliced_slot_compaction(
            slots, 136, 33, "swa.test", "skip_any" if read else "skip_minus_one", gather
        )
        return slots, compact

    def test_host_plan_matches_original_slots_alias_dedup_and_empty(self):
        from rtp_llm.models_py.modules.dsv41.fp8._v41_swa_metadata import (
            try_host_slot_metadata,
            try_suffix_slots,
        )

        for batch, extreme in ((1, False), (32, False), (64, False), (64, True)):
            for empty in (False, True):
                host, table, cp = self.fixture(batch, extreme)
                if empty:
                    host.fill_(-1)
                    table.fill_(-1)
                for read in (False, True):
                    with self.subTest(
                        batch=batch, extreme=extreme, empty=empty, read=read
                    ):
                        expected = self.reference(table, cp, read)
                        actual = try_host_slot_metadata(
                            table,
                            host,
                            cp,
                            entries=136,
                            span=512,
                            num_blocks=33,
                            read=read,
                        )
                        self.assertIsNotNone(actual)
                        self.assertTrue(torch.equal(actual[0], expected[0]))
                        for got, want in zip(actual[1], expected[1]):
                            if isinstance(got, torch.Tensor):
                                self.assertTrue(torch.equal(got, want))
                            else:
                                self.assertEqual(got, want)
                        if read:
                            fused = try_suffix_slots(
                                table,
                                cp.prefix_lengths,
                                cp.prefix_lengths.clamp(max=127).int(),
                                max_gather=max(
                                    min(p, 127) for p in cp.prefix_lengths_host
                                ),
                                entries=136,
                                span=512,
                                ring=136,
                            )
                            self.assertTrue(torch.equal(fused, expected[0]))

    def test_invalid_device_metadata_rejected_before_launch(self):
        from rtp_llm.models_py.modules.dsv41.fp8 import _v41_swa_metadata as metadata
        from rtp_llm.models_py.modules.dsv41.fp8._v41_swa_metadata import (
            try_host_slot_metadata,
        )

        host, table, original = self.fixture(32)
        with (
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            patch.object(
                metadata,
                "_upload",
                side_effect=AssertionError("host upload during graph capture"),
            ),
        ):
            self.assertIsNone(
                try_host_slot_metadata(
                    table, host, original, entries=136, span=512, num_blocks=33
                )
            )
        for name in ("prefix_lengths", "input_lengths_global", "cu_seqlens_global"):
            for bad in (
                None,
                getattr(original, name).cpu(),
                getattr(original, name)[:-1],
                getattr(original, name).float(),
            ):
                cp = SimpleNamespace(**vars(original))
                setattr(cp, name, bad)
                self.assertIsNone(
                    try_host_slot_metadata(
                        table, host, cp, entries=136, span=512, num_blocks=33
                    )
                )


if __name__ == "__main__":
    unittest.main()
