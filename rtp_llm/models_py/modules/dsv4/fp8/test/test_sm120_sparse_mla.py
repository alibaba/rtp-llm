import gc
import sys
import unittest
import weakref
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.models_py.modules.dsv4.fp8 import flashinfer_sparse_mla
from rtp_llm.models_py.modules.dsv4.fp8._indexer_score import _slice_relative_mqa_logits
from rtp_llm.models_py.modules.dsv4.fp8.flashinfer_sparse_mla import (
    SM120_EXTRA_TOPK_WIDTHS,
    canonical_topk,
    run,
    sparse_mla_available,
    token_lens,
    validate_sm120_head_count,
    validate_sm120_sparse_envelope,
    validate_sm120_swa_topk_width,
)


class Sm120SparseMlaCanonicalTest(unittest.TestCase):
    def test_native_head_counts_include_padded_eight_head_case(self):
        for heads in (8, 16, 32, 64, 128):
            validate_sm120_head_count(heads)
        for bad in (0, 4, 12, 256):
            with self.assertRaises(ValueError):
                validate_sm120_head_count(bad)

    def test_sparse_mla_available_reflects_provider_load(self):
        for provider, expected in ((None, False), (Mock(), True)):
            with self.subTest(provider=provider):
                with patch.object(
                    flashinfer_sparse_mla,
                    "_load_sm120_sparse_mla",
                    return_value=provider,
                ):
                    self.assertIs(sparse_mla_available(), expected)

    def test_run_rejects_invalid_prefill_page_or_extra_width(self):
        provider = Mock()
        query = torch.zeros((1, 16, 512), dtype=torch.bfloat16)
        swa_indices = torch.zeros((1, 128), dtype=torch.int32)
        swa_lens = torch.ones((1,), dtype=torch.int32)
        out = torch.full_like(query, 7)
        sinks = torch.zeros((16,), dtype=torch.float32)

        with patch.object(
            flashinfer_sparse_mla, "_load_sm120_sparse_mla", return_value=provider
        ):
            bad_page_cache = torch.zeros((1, 128, 584), dtype=torch.uint8)
            extra_cache = torch.zeros((1, 2, 584), dtype=torch.uint8)
            with self.assertRaises(ValueError):
                run(
                    query=query,
                    swa_cache=bad_page_cache,
                    swa_indices=swa_indices,
                    swa_lens=swa_lens,
                    out=out,
                    scale=1.0,
                    sinks=sinks,
                    is_prefill=True,
                )
            good_cache = torch.zeros((1, 64, 584), dtype=torch.uint8)
            with self.assertRaises(ValueError):
                run(
                    query=query,
                    swa_cache=good_cache,
                    swa_indices=swa_indices,
                    swa_lens=swa_lens,
                    out=out,
                    scale=1.0,
                    sinks=sinks,
                    extra_cache=extra_cache,
                    extra_indices=torch.zeros((1, 65), dtype=torch.int32),
                    extra_lens=swa_lens,
                    is_prefill=True,
                )

        provider.assert_not_called()
        self.assertTrue(torch.all(out == 7))

    def test_none_length_compacts_non_negative_slots(self):
        indices = torch.tensor([[11, -1, 13, -1], [-1, 7, 8, 9]], dtype=torch.int64)
        canonical, lengths = canonical_topk(indices, None, (4, 8))
        self.assertEqual(canonical.dtype, torch.int32)
        self.assertEqual(lengths.tolist(), [2, 3])
        self.assertEqual(canonical.tolist(), [[11, 13, -1, -1], [7, 8, 9, -1]])

    def test_short_explicit_length_is_preserved(self):
        indices = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
        canonical, lengths = canonical_topk(indices, torch.tensor([2]), (4, 8))
        self.assertEqual(canonical.tolist(), [[1, 2, -1, -1]])
        self.assertEqual(lengths.tolist(), [2])

    def test_unsupported_width_padding_keeps_invalid_slots(self):
        indices = torch.tensor([[4, -1, 9]], dtype=torch.int32)
        canonical, lengths = canonical_topk(indices, None, (4, 8))
        self.assertEqual(canonical.shape, (1, 4))
        self.assertEqual(canonical.tolist(), [[4, 9, -1, -1]])
        self.assertEqual(lengths.tolist(), [2])

    def test_explicit_length_ignores_holes_and_tail(self):
        indices = torch.tensor([[5, -1, 7, 8]], dtype=torch.int32)
        canonical, lengths = canonical_topk(indices, torch.tensor([2]), (4, 8))
        self.assertEqual(canonical.tolist(), [[5, -1, -1, -1]])
        self.assertEqual(lengths.tolist(), [1])

    def test_length_is_clamped_to_kernel_width(self):
        indices = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
        canonical, lengths = canonical_topk(indices, torch.tensor([99]), (4, 8))
        self.assertEqual(canonical.tolist(), [[1, 2, 3, 4]])
        self.assertEqual(lengths.tolist(), [4])

    def test_normalization_preserves_shared_length_views(self):
        storage = torch.tensor([-1, 17, 9, 23], dtype=torch.int32)
        before = storage.clone()
        lengths = storage[::2]
        result = token_lens(lengths, 2, 4, lengths.device)
        torch.testing.assert_close(storage, before)
        self.assertEqual(result.tolist(), [0, 4])
        result.fill_(1)
        torch.testing.assert_close(storage, before)

    def test_canonicalization_preserves_out_of_range_lengths(self):
        indices = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32)
        lengths = torch.tensor([-1, 99], dtype=torch.int32)
        canonical, normalized = canonical_topk(indices, lengths, (4, 8))
        self.assertEqual(lengths.tolist(), [-1, 99])
        self.assertEqual(normalized.tolist(), [0, 4])
        self.assertEqual(canonical.tolist(), [[-1] * 4, [5, 6, 7, 8]])

    def test_width_overflow_fails(self):
        with self.assertRaises(RuntimeError):
            canonical_topk(torch.zeros(1, 9, dtype=torch.int32), None, (4, 8))

    def test_normal_decode_width_and_envelope_bounds(self):
        self.assertEqual(
            validate_sm120_swa_topk_width(513, context="DeepSeek-V4 decode"),
            1024,
        )
        with self.assertRaises(ValueError):
            validate_sm120_swa_topk_width(1025, context="DeepSeek-V4 decode")
        validate_sm120_sparse_envelope(
            window_size=128,
            max_seq_len=1_048_576,
            compress_ratios=[0, 4, 128],
            index_topk=512,
        )
        validate_sm120_sparse_envelope(
            window_size=128,
            max_seq_len=1_048_576,
            compress_ratios=[0, 0, 0],
            dspark_gamma=896,
        )
        for kwargs in (
            dict(
                window_size=129,
                max_seq_len=65536,
                compress_ratios=[0, 4, 128],
                index_topk=512,
            ),
            dict(
                window_size=128,
                max_seq_len=1_048_704,
                compress_ratios=[0, 4, 128],
                index_topk=512,
            ),
            dict(
                window_size=128,
                max_seq_len=65536,
                compress_ratios=[0, 4, 128],
                index_topk=8193,
            ),
            dict(
                window_size=128,
                max_seq_len=65536,
                compress_ratios=[0, 4, 128],
                dspark_gamma=897,
            ),
            dict(
                window_size=128,
                max_seq_len=65536,
                compress_ratios=[0, 0, 0],
                dspark_gamma=897,
            ),
        ):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                validate_sm120_sparse_envelope(**kwargs)

    def test_hca_long_context_widths_cover_one_million_tokens(self):
        for source_width, expected_width in (
            (0, 2),
            (1, 2),
            (1562, 2048),
            (2049, 4096),
            (4097, 8192),
            (8192, 8192),
        ):
            with self.subTest(source_width=source_width):
                indices = torch.arange(source_width, dtype=torch.int32).view(1, -1)
                canonical, lengths = canonical_topk(
                    indices, None, SM120_EXTRA_TOPK_WIDTHS
                )
                self.assertEqual(canonical.shape, (1, expected_width))
                self.assertEqual(lengths.tolist(), [source_width])

        with self.assertRaises(RuntimeError):
            canonical_topk(
                torch.zeros(1, 8193, dtype=torch.int32),
                None,
                SM120_EXTRA_TOPK_WIDTHS,
            )

    def test_sm120_mqa_finalize_relative_max_seqlen_k(self):
        out = torch.tensor(
            [
                [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
                [20.0, 21.0, 22.0, 23.0, 24.0, 25.0],
            ],
            dtype=torch.float32,
        )
        starts = torch.tensor([1, 3], dtype=torch.int32)
        ends = torch.tensor([4, 5], dtype=torch.int32)

        rel_4 = _slice_relative_mqa_logits(
            out.clone(), starts, ends, clean_logits=False, max_seqlen_k=4
        )
        expected_4 = torch.tensor(
            [
                [11.0, 12.0, 13.0, float("-inf")],
                [23.0, 24.0, float("-inf"), float("-inf")],
            ],
            dtype=torch.float32,
        )
        torch.testing.assert_close(rel_4, expected_4, equal_nan=True)

        rel_2 = _slice_relative_mqa_logits(
            out.clone(), starts, ends, clean_logits=False, max_seqlen_k=2
        )
        torch.testing.assert_close(
            rel_2,
            torch.tensor([[11.0, 12.0], [23.0, 24.0]], dtype=torch.float32),
        )

        cleaned = _slice_relative_mqa_logits(
            out.clone(), starts, ends, clean_logits=True, max_seqlen_k=0
        )
        expected_clean = torch.tensor(
            [
                [float("-inf"), 11.0, 12.0, 13.0, float("-inf"), float("-inf")],
                [
                    float("-inf"),
                    float("-inf"),
                    float("-inf"),
                    23.0,
                    24.0,
                    float("-inf"),
                ],
            ],
            dtype=torch.float32,
        )
        torch.testing.assert_close(cleaned, expected_clean, equal_nan=True)

        empty_cols = _slice_relative_mqa_logits(
            torch.empty((2, 0), dtype=torch.float32),
            starts,
            ends,
            clean_logits=False,
            max_seqlen_k=4,
        )
        self.assertEqual(tuple(empty_cols.shape), (2, 4))
        self.assertTrue(torch.isneginf(empty_cols).all())

        with self.assertRaisesRegex(ValueError, "max_seqlen_k"):
            _slice_relative_mqa_logits(
                out, starts, ends, clean_logits=False, max_seqlen_k=-1
            )


class AttentionFp8OomRetryTest(unittest.TestCase):
    def test_swa_oom_retry_releases_failed_frame_before_empty_cache(self):
        from rtp_llm.models_py.modules.dsv4.fp8.attention import AttentionFP8

        layer = AttentionFP8.__new__(AttentionFP8)
        torch.nn.Module.__init__(layer)
        layer.oom_defrag_retry = True
        layer._dispose_kv_full = lambda *_args, **_kwargs: None

        sentinel_ref = None
        expected_out = torch.ones((2, 4), dtype=torch.bfloat16)
        attempts = 0
        observations = []

        class _HeldBuffer:
            pass

        def flaky_forward(**_kwargs):
            nonlocal attempts, sentinel_ref
            attempts += 1
            if attempts == 1:
                buf = _HeldBuffer()
                sentinel_ref = weakref.ref(buf)
                raise torch.OutOfMemoryError("synthetic OOM after output alloc")
            return expected_out

        layer._flash_mla_sparse_fwd_chunked_projected = flaky_forward
        qkv = SimpleNamespace(
            q=SimpleNamespace(device=torch.device("cuda", 0)),
            kv_full=torch.empty((2, 4), dtype=torch.bfloat16),
        )
        common = SimpleNamespace(
            cp_on=False,
            topk_idxs=torch.zeros((2, 1), dtype=torch.int32),
            swa_meta=SimpleNamespace(
                topk_length_kv_full=torch.ones((2,), dtype=torch.int32)
            ),
            freqs_cis=None,
            workspace=None,
        )

        def fake_empty_cache():
            gc.collect()
            observations.append(
                (
                    sys.exc_info()[1] is None,
                    sentinel_ref is not None and sentinel_ref() is None,
                )
            )

        with (
            patch("torch.cuda.device", side_effect=lambda *_a: nullcontext()),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch("torch.cuda.empty_cache", side_effect=fake_empty_cache),
        ):
            actual = layer._attn_fp8_swa_via_kv_full(qkv, common)

        self.assertIs(actual, expected_out)
        self.assertEqual(attempts, 2)
        self.assertEqual(observations, [(True, True)])


class FlashInferSparseMlaWorkspaceAndProbeTest(unittest.TestCase):
    @staticmethod
    @contextmanager
    def _mock_workspace_cuda(
        device_side_effect=None,
        capturing_fn=None,
        extra_patches=(),
    ):
        state = {"capturing": False, "warmup": False, "allocs": []}

        def fake_zeros(size, dtype=None, device=None):
            buf = torch.tensor([len(state["allocs"]) + 1], dtype=torch.uint8)
            state["allocs"].append(buf)
            return buf

        dev_ctx = (
            patch("torch.cuda.device", side_effect=device_side_effect)
            if device_side_effect is not None
            else patch("torch.cuda.device", return_value=nullcontext())
        )
        cap_fn = capturing_fn or (lambda: state["capturing"])
        with (
            patch("torch.cuda.is_available", return_value=True),
            dev_ctx,
            patch("torch.cuda.is_current_stream_capturing", side_effect=cap_fn),
            patch.object(
                flashinfer_sparse_mla,
                "cuda_graph_warmup_forward_enabled",
                side_effect=lambda: state["warmup"],
            ),
            patch("torch.zeros", side_effect=fake_zeros),
        ):
            with ExitStack() as stack:
                for p in extra_patches:
                    stack.enter_context(p)
                yield state

    def test_workspace_shares_device_scratch_across_phases_and_isolates_owners(self):
        owner_a = flashinfer_sparse_mla.FlashInferSparseMlaWorkspace()
        owner_b = flashinfer_sparse_mla.FlashInferSparseMlaWorkspace()
        dev = torch.device("cuda", 0)
        with self._mock_workspace_cuda() as st:
            ws_eager = flashinfer_sparse_mla.workspace(dev, owner=owner_a)
            self.assertIs(flashinfer_sparse_mla.workspace(dev, owner=owner_a), ws_eager)
            self.assertNotIn(("cuda", 0), owner_a._graph_warmed)

            # Capture after only eager run() fails fast on an un-warmed owner slot.
            st["capturing"] = True
            with self.assertRaises(RuntimeError):
                flashinfer_sparse_mla.workspace(dev, owner=owner_a)
            with self.assertRaises(RuntimeError):
                flashinfer_sparse_mla.workspace(dev, for_graph=False, owner=owner_a)

            st["capturing"] = False
            ws_graph_a = flashinfer_sparse_mla.warmup(dev, owner=owner_a)
            ws_graph_b = flashinfer_sparse_mla.warmup(dev, owner=owner_b)
            # Eager and graph reuse one device buffer per owner while separate owners stay isolated.
            self.assertIs(ws_graph_a, ws_eager)
            self.assertIsNot(ws_graph_a, ws_graph_b)

            st["capturing"] = True
            self.assertIs(
                flashinfer_sparse_mla.workspace(dev, owner=owner_a), ws_graph_a
            )
            self.assertIs(
                flashinfer_sparse_mla.workspace(dev, owner=owner_b), ws_graph_b
            )

            # Warmup forward populates graph readiness cleanly too.
            st["capturing"] = False
            st["warmup"] = True
            owner_c = flashinfer_sparse_mla.FlashInferSparseMlaWorkspace()
            ws_graph_c = flashinfer_sparse_mla.workspace(dev, owner=owner_c)
            st["capturing"] = True
            st["warmup"] = False
            self.assertIs(
                flashinfer_sparse_mla.workspace(dev, owner=owner_c), ws_graph_c
            )

    def test_ownerless_default_workspace_is_eager_only(self):
        dev = torch.device("cuda", 0)
        saved_default_buffers = dict(flashinfer_sparse_mla._DEFAULT_WORKSPACE._buffers)
        flashinfer_sparse_mla._DEFAULT_WORKSPACE._buffers.clear()
        try:
            with self._mock_workspace_cuda() as st:
                eager_ws = flashinfer_sparse_mla.workspace(dev)
                self.assertIn(
                    ("cuda", 0), flashinfer_sparse_mla._DEFAULT_WORKSPACE._buffers
                )
                self.assertIsNotNone(eager_ws)

                with self.assertRaises(RuntimeError):
                    flashinfer_sparse_mla.warmup(dev)

                st["warmup"] = True
                with self.assertRaises(RuntimeError):
                    flashinfer_sparse_mla.workspace(dev)

                st["warmup"] = False
                st["capturing"] = True
                with self.assertRaises(RuntimeError):
                    flashinfer_sparse_mla.workspace(dev)
        finally:
            flashinfer_sparse_mla._DEFAULT_WORKSPACE._buffers.clear()
            flashinfer_sparse_mla._DEFAULT_WORKSPACE._buffers.update(
                saved_default_buffers
            )

    def test_independent_ownerless_prepare_prefill_handles_isolate_graph_workspaces(
        self,
    ):
        from rtp_llm.models_py.modules.dsv4.fp8.attention_backend import (
            _SM120,
            SparsePrefillInputs,
        )

        recorded_workspaces = []
        q = torch.zeros(1, 16, 512, dtype=torch.bfloat16)
        cache = torch.zeros(2, 64, 584, dtype=torch.uint8)
        indices = torch.zeros(1, 128, dtype=torch.int32)
        lengths = torch.ones(1, dtype=torch.int32)
        sink = torch.zeros(16, dtype=torch.float32)
        real_workspace_key = flashinfer_sparse_mla._workspace_key
        extra = (
            patch.object(
                flashinfer_sparse_mla,
                "_workspace_key",
                side_effect=lambda _dev, **kw: real_workspace_key(
                    torch.device("cuda", 0), **kw
                ),
            ),
            patch.object(
                flashinfer_sparse_mla,
                "_load_sm120_sparse_mla",
                return_value=lambda **kw: recorded_workspaces.append(
                    kw["workspace_buffer"]
                ),
            ),
        )
        kw = dict(
            n_heads=16,
            q=q,
            kv=None,
            indices=indices,
            topk_length=lengths,
            head_dim=512,
            softmax_scale=0.25,
            attn_sink=sink,
            prefill_workspace=None,
            backend_inputs=SparsePrefillInputs(swa_cache=cache),
        )
        with self._mock_workspace_cuda(extra_patches=extra) as st:
            handle_a = _SM120.prepare_prefill(**kw)
            handle_b = _SM120.prepare_prefill(**kw)
            st["warmup"] = True
            handle_a.forward(0, 1)
            handle_b.forward(0, 1)
            st["warmup"] = False
            st["capturing"] = True
            handle_a.forward(0, 1)
            handle_b.forward(0, 1)

            handle_c = _SM120.prepare_prefill(**kw)
            with self.assertRaises(RuntimeError):
                handle_c.forward(0, 1)

        self.assertEqual(len(st["allocs"]), 2)
        self.assertEqual(len(recorded_workspaces), 4)
        ws_a_warm, ws_b_warm, ws_a_cap, ws_b_cap = recorded_workspaces
        self.assertIsNot(ws_a_warm, ws_b_warm)
        self.assertIs(ws_a_cap, ws_a_warm)
        self.assertIs(ws_b_cap, ws_b_warm)

    def test_capture_check_uses_target_device_not_ambient_device(self):
        current_dev = 0
        capturing_by_device = {0: False, 1: False}

        class _FakeCudaDevice:
            def __init__(self, target):
                self._target = int(torch.device(target).index)
                self._prev = None

            def __enter__(self):
                nonlocal current_dev
                self._prev = current_dev
                current_dev = self._target
                return self

            def __exit__(self, *_args):
                nonlocal current_dev
                current_dev = self._prev
                return False

        owner = flashinfer_sparse_mla.FlashInferSparseMlaWorkspace()
        dev1 = torch.device("cuda", 1)
        with self._mock_workspace_cuda(
            device_side_effect=_FakeCudaDevice,
            capturing_fn=lambda: capturing_by_device[current_dev],
        ) as st:
            ws_eager_1 = flashinfer_sparse_mla.workspace(dev1, owner=owner)
            self.assertIs(ws_eager_1, st["allocs"][0])

            capturing_by_device[1] = True
            with self.assertRaises(RuntimeError):
                flashinfer_sparse_mla.workspace(dev1, owner=owner)
            with self.assertRaises(RuntimeError):
                flashinfer_sparse_mla.workspace(dev1, for_graph=False, owner=owner)
            self.assertEqual(current_dev, 0)

            capturing_by_device[1] = False
            ws_graph_1 = flashinfer_sparse_mla.warmup(dev1, owner=owner)
            self.assertIs(ws_graph_1, ws_eager_1)

            capturing_by_device[1] = True
            self.assertIs(
                flashinfer_sparse_mla.workspace(dev1, owner=owner), ws_graph_1
            )
            self.assertEqual(current_dev, 0)

    def test_forward_decode_empty_rows_and_out_of_pool_slot_exclusion(self) -> None:
        empty_q = torch.empty((0, 1, 16, 512), dtype=torch.bfloat16)
        empty_idx = torch.empty((0, 1, 128), dtype=torch.int32)
        kv_cache = torch.zeros((2, 64, 584), dtype=torch.uint8)
        sink = torch.zeros((16,), dtype=torch.float32)
        empty_out = flashinfer_sparse_mla.forward_decode(
            empty_q, kv_cache, sink, empty_idx, softmax_scale=0.1
        )
        self.assertEqual(tuple(empty_out.shape), (0, 1, 16, 512))

        pool_capacity = 2 * 64
        canon, eff_lens = flashinfer_sparse_mla.canonical_topk(
            torch.tensor(
                [[0, pool_capacity, -1], [pool_capacity + 5, 1, 2]], dtype=torch.int32
            ),
            None,
            (3,),
            max_slot=pool_capacity,
        )
        self.assertEqual(eff_lens.tolist(), [1, 2])
        self.assertEqual(canon.tolist(), [[0, -1, -1], [1, 2, -1]])

    def test_canonical_topk_remap_padding_preserves_all_invalid_rows(self) -> None:
        canon, eff_lens = flashinfer_sparse_mla.canonical_topk(
            torch.tensor(
                [[3, -1, 5, -1], [-1, 7, -1, -1], [-1, -1, -1, -1]], dtype=torch.int32
            ),
            torch.tensor([3, 2, 0], dtype=torch.int32),
            (4,),
            remap_padding=True,
        )
        self.assertEqual(eff_lens.tolist(), [2, 1, 0])
        self.assertEqual(
            canon.tolist(),
            [[3, 5, 3, 3], [7, 7, 7, 7], [-1, -1, -1, -1]],
        )


if __name__ == "__main__":
    unittest.main()
