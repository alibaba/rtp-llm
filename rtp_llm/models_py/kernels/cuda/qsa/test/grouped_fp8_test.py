import unittest
from unittest.mock import patch

import torch

import rtp_llm.models_py.kernels.cuda.qsa.grouped_sparse_paged_fmha as grouped
from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import (
    prepare_decode_physical_slots,
    sparse_paged_gqa_attn,
    supports_b2_decode_slots,
)
from rtp_llm.models_py.kernels.cuda.qsa.test.reference.sparse_paged import _reference


class GroupedFp8Test(unittest.TestCase):
    def fixture(self, heads, kv_heads, queries):
        torch.manual_seed(763)
        q = torch.randn(8, heads, queries, 256, device="cuda", dtype=torch.bfloat16)
        scale = torch.rand(35, 2, kv_heads, 128, device="cuda") * 0.8 + 0.2
        source = torch.randn(35, 2, kv_heads, 128, 256, device="cuda") * 0.3
        cache = (source / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
        table = torch.stack(
            [
                torch.arange(1, 33, device="cuda", dtype=torch.int32).roll(i)
                for i in range(8)
            ]
        )
        lengths = torch.full((8, queries), 3000, device="cuda", dtype=torch.int32)
        lengths[2] = 97
        lengths[5] = 0
        selected = torch.arange(2051, device="cuda", dtype=torch.int32).repeat(
            8, queries, 1
        )
        selected = torch.where(selected < lengths.unsqueeze(-1), selected, -1)
        return q, cache, scale, table, lengths, selected

    def run_grouped(
        self, q, cache, scale, table, lengths, selected, kv_heads, **kwargs
    ):
        return sparse_paged_gqa_attn(
            q,
            cache,
            table,
            lengths,
            selected,
            page_size=128,
            kv_head_num=kv_heads,
            kv_scale=scale,
            **kwargs,
        )

    def test_measured_tp2_split_dispatch_and_fallback(self):
        for batch, queries, splits in (
            (1, 1, 32),
            (1, 4, 32),
            (4, 1, 32),
            (4, 4, 32),
            (2, 4, 8),
            (8, 4, 8),
        ):
            q, cache, scale, table, lengths, selected = self.fixture(12, 1, queries)
            q, table, lengths, selected = (
                t[:batch].contiguous() for t in (q, table, lengths, selected)
            )
            with patch.object(
                grouped,
                "grouped_sparse_paged_split",
                wraps=grouped.grouped_sparse_paged_split,
            ) as called:
                actual = self.run_grouped(q, cache, scale, table, lengths, selected, 1)
                self.assertEqual(called.call_args.kwargs["splits"], splits)
            expected = _reference(
                q, cache.float() * scale.unsqueeze(-1), table, lengths, selected
            )
            torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    def test_b2_slot_graph_refreshes_page_table_and_lengths(self):
        q, cache, scale, table, lengths, selected = self.fixture(12, 1, 1)
        q, table, lengths, selected = (
            t[:2].contiguous() for t in (q, table, lengths, selected)
        )
        if not supports_b2_decode_slots(
            selected, cache, q_heads=12, kv_heads=1, head_dim=256, page_size=128
        ):
            self.skipTest("B2 slot path requires SM120")
        operands = (q, cache, scale, table, lengths, selected, 1)

        self.run_grouped(*operands, graph_capture=True)
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        with torch.cuda.graph(graph):
            main = torch.cuda.current_stream()
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                slots = prepare_decode_physical_slots(
                    selected, table, lengths, cache_blocks=cache.shape[0], page_size=128
                )
            main.wait_stream(stream)
            slots.record_stream(main)
            actual = self.run_grouped(
                *operands, graph_capture=True, _prepared_decode_slots=slots
            )

        for length in (3000, 97, 0):
            lengths.fill_(length)
            table.copy_(table.flip(-1))
            selected.masked_fill_(selected >= length, -1)
            graph.replay()
            expected = self.run_grouped(*operands)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    @staticmethod
    def fp64_reference(q, cache, scale, table, lengths, selected):
        # Independent dense attention after the reader's BF16 dequant boundary.
        dequantized = (cache.float() * scale.unsqueeze(-1)).to(torch.bfloat16)
        result = torch.zeros_like(q)
        for batch in range(q.shape[0]):
            for query in range(q.shape[2]):
                indices = selected[batch, query]
                indices = indices[(indices >= 0) & (indices < lengths[batch, query])]
                if not indices.numel():
                    continue
                pages = table[batch, indices.long() // 128].long()
                valid = (pages > 0) & (pages < cache.shape[0])
                pages, indices = pages[valid], indices[valid]
                if not indices.numel():
                    continue
                keys = dequantized[pages, 0, 0, indices.long() % 128].double()
                values = dequantized[pages, 1, 0, indices.long() % 128].double()
                scores = q[batch, :, query].double() @ keys.T / 16.0
                result[batch, :, query] = (scores.softmax(-1) @ values).to(result.dtype)
        return result

    def test_tuned_tp2_short_long_and_cancellation_against_fp64(self):
        for batch, queries in ((1, 4), (4, 1), (4, 4)):
            for history in (129, 1023, 4096):
                q, cache, scale, table, lengths, selected = self.fixture(12, 1, queries)
                q, table, lengths, selected = (
                    t[:batch].contiguous() for t in (q, table, lengths, selected)
                )
                lengths.fill_(history)
                # Include duplicate indices and holes in the selected set.
                selected.masked_fill_(selected >= history, -1)
                selected[..., 1] = selected[..., 0]
                selected[..., 7] = -1
                # Alternate signs and use a wide, non-unit scale distribution.
                cache[:, 1].copy_(
                    (
                        cache[:, 1].float()
                        * torch.where(
                            torch.arange(128, device="cuda")[:, None] % 2 == 0,
                            1.0,
                            -1.0,
                        )
                    ).to(cache.dtype)
                )
                scale.mul_(torch.linspace(0.01, 4.0, 128, device="cuda"))
                actual = self.run_grouped(q, cache, scale, table, lengths, selected, 1)
                expected = self.fp64_reference(
                    q, cache, scale, table, lengths, selected
                )
                torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
                nrmse = (actual.float() - expected.float()).square().mean().sqrt() / (
                    expected.float().square().mean().sqrt() + 1e-8
                )
                self.assertLess(float(nrmse), 1e-3)

    def test_tuned_tp2_graph_refreshes_pages_scales_and_selected(self):
        for batch, queries in ((1, 4), (4, 1), (4, 4)):
            q, cache, scale, table, lengths, selected = self.fixture(12, 1, queries)
            q, table, lengths, selected = (
                t[:batch].contiguous() for t in (q, table, lengths, selected)
            )
            for _ in range(2):
                self.run_grouped(q, cache, scale, table, lengths, selected, 1)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = self.run_grouped(
                    q, cache, scale, table, lengths, selected, 1, graph_capture=True
                )
            for factor in (0.5, 2.0):
                q.mul_(0.75)
                scale.mul_(factor)
                table.copy_(table.flip(1))
                table[0, 0] = 0
                selected.copy_(selected.flip(-1))
                graph.replay()
                expected = self.fp64_reference(
                    q, cache, scale, table, lengths, selected
                )
                torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
            lengths.zero_()
            graph.replay()
            torch.testing.assert_close(actual, torch.zeros_like(actual), atol=0, rtol=0)
            graph.reset()

    def test_tp2_tp4_tp8_and_two_kv_heads_with_scaled_padded_cache(self):
        for heads, kv_heads in [(3, 1), (6, 1), (12, 1), (24, 2)]:
            for queries in (1, 4):
                with self.subTest(heads=heads, kv_heads=kv_heads, queries=queries):
                    q, cache, scale, table, lengths, selected = self.fixture(
                        heads, kv_heads, queries
                    )
                    packed = torch.empty(
                        35, cache[0].numel() + 37, device="cuda", dtype=cache.dtype
                    )
                    packed[:, : cache[0].numel()].copy_(cache.flatten(1))
                    packed_scale = torch.full(
                        (35, scale[0].numel() + 13), float("nan"), device="cuda"
                    )
                    packed_scale[:, : scale[0].numel()].copy_(scale.flatten(1))
                    expected = _reference(
                        q, cache.float() * scale.unsqueeze(-1), table, lengths, selected
                    )
                    with patch.object(
                        grouped,
                        "grouped_sparse_paged_split",
                        wraps=grouped.grouped_sparse_paged_split,
                    ) as called:
                        got = self.run_grouped(
                            q, packed, packed_scale, table, lengths, selected, kv_heads
                        )
                        self.assertEqual(called.call_count, 1)
                    torch.testing.assert_close(got, expected, atol=2e-2, rtol=2e-2)
                    self.assertTrue(
                        torch.isnan(packed_scale[:, scale[0].numel() :]).all()
                    )

    def test_graph_updates_fp8_values_scales_pages_and_zero_rows(self):
        q, cache, scale, table, lengths, selected = self.fixture(12, 1, 4)
        for _ in range(2):
            self.run_grouped(q, cache, scale, table, lengths, selected, 1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = self.run_grouped(
                q, cache, scale, table, lengths, selected, 1, graph_capture=True
            )
        for factor in (0.5, 2.0):
            q.mul_(0.75)
            scale.mul_(factor)
            cache.copy_((torch.randn_like(cache.float()) * 0.3).to(cache.dtype))
            table.copy_(table.flip(1))
            graph.replay()
            torch.cuda.synchronize()
            expected = _reference(
                q, cache.float() * scale.unsqueeze(-1), table, lengths, selected
            )
            torch.testing.assert_close(got, expected, atol=2e-2, rtol=2e-2)
        lengths.zero_()
        graph.replay()
        torch.testing.assert_close(got, torch.zeros_like(got))

    def test_small_batches_and_intermediate_query_lengths(self):
        for batch in range(1, 9):
            queries = 1 + batch % 4
            with self.subTest(batch=batch, queries=queries):
                q, cache, scale, table, lengths, selected = self.fixture(12, 1, queries)
                q, table, lengths, selected = (
                    x[:batch].contiguous() for x in (q, table, lengths, selected)
                )
                with patch.object(
                    grouped,
                    "grouped_sparse_paged_split",
                    wraps=grouped.grouped_sparse_paged_split,
                ) as called:
                    got = self.run_grouped(q, cache, scale, table, lengths, selected, 1)
                    self.assertEqual(called.call_count, 1)
                torch.testing.assert_close(
                    got,
                    _reference(
                        q, cache.float() * scale.unsqueeze(-1), table, lengths, selected
                    ),
                    atol=2e-2,
                    rtol=2e-2,
                )

    def test_two_kv_graph_live_selected_tail_and_invalid_pages(self):
        q, cache, scale, table, lengths, selected = self.fixture(24, 2, 3)
        q, table, lengths, selected = (
            x[:7].contiguous() for x in (q, table, lengths, selected)
        )
        selected.fill_(-1)
        selected[..., -3:] = torch.tensor(
            [90, 91, 92], device="cuda", dtype=torch.int32
        )
        selected.masked_fill_(selected >= lengths.unsqueeze(-1), -1)
        for _ in range(2):
            self.run_grouped(q, cache, scale, table, lengths, selected, 2)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = self.run_grouped(
                q, cache, scale, table, lengths, selected, 2, graph_capture=True
            )
        for tail in ([0, 1, 2], [90, 91, 92]):
            selected[..., -3:] = torch.tensor(tail, device="cuda", dtype=torch.int32)
            scale.mul_(0.75)
            table.copy_(table.flip(1))
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(
                got,
                _reference(
                    q, cache.float() * scale.unsqueeze(-1), table, lengths, selected
                ),
                atol=2e-2,
                rtol=2e-2,
            )
        selected.fill_(-1)
        graph.replay()
        torch.testing.assert_close(got, torch.zeros_like(got))
        selected[..., -3:] = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
        table.fill_(cache.shape[0])
        graph.replay()
        torch.testing.assert_close(got, torch.zeros_like(got))

    def test_automatic_routing_keeps_unprofitable_small_shapes_on_fallback(self):
        for batch, heads, queries in [(1, 3, 1), (2, 12, 1), (3, 12, 1), (1, 6, 4)]:
            with self.subTest(batch=batch, heads=heads, queries=queries):
                q, cache, scale, table, lengths, selected = self.fixture(
                    heads, 1, queries
                )
                q, table, lengths, selected = (
                    x[:batch].contiguous() for x in (q, table, lengths, selected)
                )
                with patch.object(
                    grouped,
                    "grouped_sparse_paged_split",
                    wraps=grouped.grouped_sparse_paged_split,
                ) as called:
                    got = self.run_grouped(q, cache, scale, table, lengths, selected, 1)
                    self.assertEqual(called.call_count, 0)
                torch.testing.assert_close(
                    got,
                    _reference(
                        q, cache.float() * scale.unsqueeze(-1), table, lengths, selected
                    ),
                    atol=2e-2,
                    rtol=2e-2,
                )

    def test_fp8_grouped_kernel_is_selected_automatically(self):
        q, cache, scale, table, lengths, selected = self.fixture(12, 1, 1)
        with patch.object(
            grouped,
            "grouped_sparse_paged_split",
            wraps=grouped.grouped_sparse_paged_split,
        ) as called:
            got = self.run_grouped(q, cache, scale, table, lengths, selected, 1)
            self.assertEqual(called.call_count, 1)
        torch.testing.assert_close(
            got,
            _reference(
                q, cache.float() * scale.unsqueeze(-1), table, lengths, selected
            ),
            atol=2e-2,
            rtol=2e-2,
        )

    def gate_fixture(self, batch, queries):
        q, cache, scale, table, lengths, selected = self.fixture(12, 1, queries)
        q, table, lengths, selected = [
            t[:batch].contiguous() for t in (q, table, lengths, selected)
        ]
        gate = torch.randn(batch, queries, 12, 256, device="cuda", dtype=torch.bfloat16)
        return q, cache, scale, table, lengths, selected, gate

    def run_gated_core(self, tensors, gated, graph=False):
        q, cache, scale, table, lengths, selected, gate = tensors
        return sparse_paged_gqa_attn(
            q,
            cache,
            table,
            lengths,
            selected,
            page_size=128,
            kv_head_num=1,
            kv_scale=scale,
            graph_capture=graph,
            output_gate=gate if gated else None,
        )

    def test_exact_gate_rounding_and_owner_layout(self):
        for batch in (1, 4):
            for queries in (1, 4):
                tensors = self.gate_fixture(batch, queries)
                gate = tensors[-1]
                gate.flatten()[:3] = torch.tensor(
                    [float("-inf"), float("inf"), float("nan")],
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                expected = self.run_gated_core(tensors, False).transpose(
                    1, 2
                ) * torch.sigmoid(gate)
                actual = self.run_gated_core(tensors, True).transpose(1, 2)
                torch.testing.assert_close(
                    actual, expected, rtol=0, atol=0, equal_nan=True
                )
                self.assertTrue(actual.is_contiguous())

    def test_graph_refreshes_gates_and_fp32_page_scales(self):
        tensors = self.gate_fixture(4, 4)
        for _ in range(3):
            self.run_gated_core(tensors, True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = self.run_gated_core(tensors, True, graph=True)
        for seed in (7370, 7371, 7372):
            torch.manual_seed(seed)
            tensors[-1].normal_()
            tensors[2].uniform_(0.2, 1)
            expected = (
                self.run_gated_core(tensors, False).transpose(1, 2)
                * torch.sigmoid(tensors[-1])
            ).transpose(1, 2)
            graph.replay()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
