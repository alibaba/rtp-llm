"""Eager SM120 EP all-to-all coordination regressions.

``Fp8Fp4A2aDecodeExecutor._forward_all_to_all`` is the path fused/speculative
PDFUSION decode takes when CUDA graphs are off. These tests drive the real
executor body with a scripted ``torch.distributed`` so the collective
sequence and split extents a rank actually issues are asserted directly,
without needing GPUs: uneven batches, idle ranks, oversized rounds, and
count/order mismatches. The fake collective backend validates every call's
split sums against the real tensor extents, and the mocked compute leaves
produce correctly shaped payloads, so invalid extents cannot pass
silently. They prove CPU-level coordination invariants only; multi-GPU
correctness stays a hardware gate.
"""

import gc
import sys
import types
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from rtp_llm.models_py.modules.factory.fused_moe.defs.decode_plan import (
    cache_eager_a2a_recv_counts,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors import (
    fp8_fp4_a2a_decode as fp8_fp4_a2a_decode_mod,
)

DIM = 128  # scale_end = DIM + DIM // 32 = 132 (4-byte aligned slices)
TOPK = 2


def _fake_flashinfer():
    fake = types.ModuleType("flashinfer")

    # Keep the real byte layout: activation payload stays fp8-sized and the
    # scale tail is (rows, cols // 32) uint8, as the executor expects.
    def mxfp8_quantize(x, is_sf_swizzled_layout=False):
        return (
            x.to(torch.float8_e4m3fn),
            torch.zeros((x.size(0), max(1, x.size(1) // 32)), dtype=torch.uint8),
        )

    fake.mxfp8_quantize = mxfp8_quantize
    return fake


class _FakeDist:
    """Minimal dist backend that replays a fixed group's send counts and
    rejects collectives whose split sizes do not match the real extents."""

    def __init__(self, world, rank, send_counts_by_rank):
        self.group = SimpleNamespace(WORLD=object())
        self.world = world
        self.rank = rank
        self.send_counts_by_rank = send_counts_by_rank
        self.calls = []

    def get_world_size(self, group=None):
        return self.world

    def get_rank(self, group=None):
        return self.rank

    def all_gather_into_tensor(self, out, inp, group=None):
        self.calls.append(("gather", tuple(int(v) for v in inp.view(-1).tolist())))
        out.copy_(
            torch.tensor(self.send_counts_by_rank, dtype=out.dtype).view(out.shape)
        )

    def all_to_all_single(
        self, out, inp, output_split_sizes=None, input_split_sizes=None, group=None
    ):
        assert output_split_sizes is not None and input_split_sizes is not None
        assert len(output_split_sizes) == self.world
        assert len(input_split_sizes) == self.world
        assert sum(output_split_sizes) == out.size(0), (
            output_split_sizes,
            tuple(out.shape),
        )
        assert sum(input_split_sizes) == inp.size(0), (
            input_split_sizes,
            tuple(inp.shape),
        )
        assert out.size(1) == inp.size(1)
        self.calls.append(
            (
                "a2a",
                list(output_split_sizes),
                list(input_split_sizes),
            )
        )
        if out.numel():
            out.zero_()


def _executor(world):
    executor = fp8_fp4_a2a_decode_mod.Fp8Fp4A2aDecodeExecutor.__new__(
        fp8_fp4_a2a_decode_mod.Fp8Fp4A2aDecodeExecutor
    )
    # Bypass the real constructor but keep nn.Module bookkeeping, so
    # patch.object can delete its instance attribute on exit.
    torch.nn.Module.__init__(executor)
    executor.cfg = SimpleNamespace(n_routed_experts=world * 2)
    executor._chunk_tokens = 1024
    return executor


def _combine_mock(dim):
    def fake_compute(
        recv_buf, n_rows, x_arg, x_end, scale_end, weight_end, *, expert_load=None
    ):
        # The real return path sends one combine row per received row, with
        # the activation width restored to fp32.
        return torch.zeros((n_rows, dim), dtype=torch.float32)

    return fake_compute


def _run(executor, fake, x, weights, indices, *, compute_side_effect=None):
    with (
        patch("torch.distributed", fake),
        patch.dict(sys.modules, {"flashinfer": _fake_flashinfer()}),
        patch.object(
            executor,
            "_compute_received",
            side_effect=compute_side_effect or _combine_mock(x.size(1)),
        ),
        patch.object(
            fp8_fp4_a2a_decode_mod,
            "fp32_peer_sum",
            side_effect=lambda payload, world, output: output,
        ),
    ):
        return executor._forward_all_to_all(x, weights, indices)


def _inputs(rows, dim=DIM, topk=TOPK):
    x = torch.zeros((rows, dim), dtype=torch.float32)
    weights = torch.ones((rows, topk), dtype=torch.float32)
    indices = torch.zeros((rows, topk), dtype=torch.int64)
    return x, weights, indices


class Sm120DecodeA2ACoordinationTest(unittest.TestCase):
    def test_all_idle_round_performs_only_the_count_gather(self):
        fake = _FakeDist(4, 2, [0] * 4)
        x, weights, indices = _inputs(0)
        out = _run(_executor(4), fake, x, weights, indices)
        self.assertEqual([call[0] for call in fake.calls], ["gather"])
        self.assertEqual(out.shape, (0, x.size(1)))

    def test_count_mismatch_is_rejected_before_any_dispatch(self):
        fake = _FakeDist(4, 3, [1, 2, 2, 9])  # rank 3 reports 9, has 2
        x, weights, indices = _inputs(2)
        with self.assertRaisesRegex(RuntimeError, "collective protocol"):
            _run(_executor(4), fake, x, weights, indices)
        self.assertEqual([call[0] for call in fake.calls], ["gather"])

    def test_skewed_hot_rank_at_sum_limit_triggers_chunked_dispatch(self):
        world, counts = 4, [13, 1, 1, 1]
        with patch.object(fp8_fp4_a2a_decode_mod, "_A2A_PAYLOAD_TOKEN_BOUND", 16):
            self.assertTrue(fp8_fp4_a2a_decode_mod._a2a_payload_bound_exceeded(counts))
            for rank in range(world):
                fake = _FakeDist(world, rank, counts)
                executor = _executor(world)
                x, weights, indices = _inputs(counts[rank])
                with patch.object(executor, "_chunk_tokens", 16):
                    _run(executor, fake, x, weights, indices)
                a2a_calls = [call for call in fake.calls if call[0] == "a2a"]
                self.assertEqual(len(a2a_calls), 8)
                for _, out_splits, in_splits in a2a_calls:
                    self.assertLessEqual(sum(out_splits), 16)
                    self.assertLessEqual(sum(in_splits), 16)

    def test_send_buffer_storage_released_before_compute_received(self):
        world, rank, counts = 2, 0, [3, 2]
        executor = _executor(world)
        x, weights, indices = _inputs(counts[rank])

        for retain_sibling_view, expected in (
            (False, [(False, False)]),
            (True, [(False, True)]),
        ):
            with self.subTest(retain_sibling_view=retain_sibling_view):
                fake = _FakeDist(world, rank, counts)
                dispatch_view_ref = None
                dispatch_storage_ref = None
                leaked_views = []
                seen_alive_in_compute = []
                orig_a2a = fake.all_to_all_single

                def tracking_a2a(
                    output, input, output_split_sizes, input_split_sizes, group=None
                ):
                    nonlocal dispatch_view_ref, dispatch_storage_ref
                    if dispatch_view_ref is None:
                        self.assertIsNotNone(input._base)
                        dispatch_view_ref = weakref.ref(input)
                        dispatch_storage_ref = StorageWeakRef(input.untyped_storage())
                        if retain_sibling_view:
                            leaked_views.append(input[:, :4].view(torch.float32))
                    return orig_a2a(
                        output,
                        input,
                        output_split_sizes,
                        input_split_sizes,
                        group=group,
                    )

                def check_released_compute(
                    recv_buf,
                    n_rows,
                    x_in,
                    x_end,
                    scale_end,
                    weight_end,
                    *,
                    expert_load=None
                ):
                    gc.collect()
                    seen_alive_in_compute.append(
                        (
                            (
                                dispatch_view_ref() is not None
                                if dispatch_view_ref
                                else True
                            ),
                            (
                                not dispatch_storage_ref.expired()
                                if dispatch_storage_ref
                                else True
                            ),
                        )
                    )
                    leaked_views.clear()
                    return torch.zeros((n_rows, x_in.size(1)), dtype=torch.float32)

                fake.all_to_all_single = tracking_a2a
                _run(
                    executor,
                    fake,
                    x,
                    weights,
                    indices,
                    compute_side_effect=check_released_compute,
                )
                self.assertEqual(seen_alive_in_compute, expected)

    def test_eager_recv_counts_cached_across_layers_within_forward(self):
        world, rank, counts = 2, 0, [3, 2]
        fake = _FakeDist(world, rank, counts)
        executor = _executor(world)
        x, weights, indices = _inputs(counts[rank])

        with cache_eager_a2a_recv_counts():
            for _ in range(3):
                _run(executor, fake, x, weights, indices)

        gather_calls = [c for c in fake.calls if c[0] == "gather"]
        a2a_calls = [c for c in fake.calls if c[0] == "a2a"]
        self.assertEqual(len(gather_calls), 1)
        self.assertEqual(len(a2a_calls), 6)

    def test_eager_recv_counts_cache_isolated_across_forwards(self):
        world, rank, counts = 2, 0, [3, 2]
        fake = _FakeDist(world, rank, counts)
        executor = _executor(world)
        x, weights, indices = _inputs(counts[rank])

        with cache_eager_a2a_recv_counts():
            _run(executor, fake, x, weights, indices)
            _run(executor, fake, x, weights, indices)
        with cache_eager_a2a_recv_counts():
            _run(executor, fake, x, weights, indices)
        _run(executor, fake, x, weights, indices)

        gather_calls = [c for c in fake.calls if c[0] == "gather"]
        self.assertEqual(len(gather_calls), 3)

    def test_eager_recv_counts_invalid_error_not_cached(self):
        world, rank, counts = 2, 0, [3, -1]
        fake = _FakeDist(world, rank, counts)
        executor = _executor(world)
        x, weights, indices = _inputs(counts[rank])

        with cache_eager_a2a_recv_counts():
            with self.assertRaisesRegex(RuntimeError, "invalid token counts"):
                _run(executor, fake, x, weights, indices)
            with self.assertRaisesRegex(RuntimeError, "invalid token counts"):
                _run(executor, fake, x, weights, indices)

        gather_calls = [c for c in fake.calls if c[0] == "gather"]
        self.assertEqual(len(gather_calls), 2)


if __name__ == "__main__":
    unittest.main()
