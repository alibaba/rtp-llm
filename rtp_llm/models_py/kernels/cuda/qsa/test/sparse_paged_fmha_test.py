import os
import unittest
from unittest.mock import patch

import torch

import rtp_llm.models_py.kernels.cuda.qsa.grouped_sparse_paged_fmha as grouped
from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import (
    _merge_sparse_paged_splits_kernel,
    _validate_sparse_paged_indices,
    sparse_paged_gqa_attn,
)
from rtp_llm.models_py.kernels.cuda.qsa.test.reference.sparse_paged import _reference

_DEVICE = "cuda"


class GroupedLaunchPolicyTest(unittest.TestCase):
    def launch(self, batch, heads, kv_heads, queries, dim, table_width):
        calls = []

        class Recorder:
            def __getitem__(self, grid):
                return lambda *args, **kwargs: calls.append((grid, kwargs))

        q = torch.empty(batch, heads, queries, dim, device="meta", dtype=torch.bfloat16)
        cache = torch.empty(2, 2, kv_heads, 4, dim, device="meta", dtype=q.dtype)
        table = torch.empty(batch, table_width, device="meta", dtype=torch.int32)
        lengths = torch.empty(batch, queries, device="meta", dtype=torch.int32)
        selected = torch.empty(batch, queries, 1, device="meta", dtype=torch.int32)
        with patch.object(grouped, "_grouped_sparse_paged_split_kernel", Recorder()):
            grouped.grouped_sparse_paged_split(
                q, cache, table, lengths, selected, q, page_size=4, splits=1
            )
        return calls[0]

    def test_long_grid_also_respects_x_limit(self):
        grid, _ = self.launch(128, 128, 128, 131072, 1, 1)
        self.assertLessEqual(grid[0], 2**31 - 1)
        self.assertLessEqual(grid[1], 65535)
        self.assertGreaterEqual(grid[0] * grid[1], 128 * 128 * 131072)

    def test_wide_block_table_requires_wide_addressing(self):
        _, options = self.launch(3, 1, 1, 1, 8, 2**30 + 1)
        self.assertTrue(options["WIDE_ADDRESS"])


class SparsePagedIndexValidationTest(unittest.TestCase):
    def test_split_merge_reads_beyond_signed_int32_element_offset(self):
        dim, splits = 256, 8
        stride = splits * (dim + 2)
        first_bad_row = (2**31 + stride - 1) // stride
        rows = first_bad_row + 2
        partial = torch.zeros((rows, splits, dim + 2), device="cuda")
        values = torch.tensor([1, 2, 3], device="cuda", dtype=torch.bfloat16)
        partial[-3:, :, :dim] = values[:, None, None]
        partial[-3:, :, dim + 1] = 1
        output = torch.empty((rows, dim), device="cuda", dtype=torch.bfloat16)
        _merge_sparse_paged_splits_kernel[(rows,)](
            partial,
            output,
            output,
            D=dim,
            NUM_SPLITS=splits,
            HEADS=1,
            QUERIES=rows,
            WITH_GATE=False,
        )
        torch.testing.assert_close(
            output[-3:], values[:, None].expand(3, dim), rtol=0, atol=0
        )
        self.assertEqual(int(torch.count_nonzero(output[:-3])), 0)

    def test_long_incremental_prefill_keeps_split_grid_within_limits(self):
        q = torch.zeros((1, 1, 8192, 32), device="cuda", dtype=torch.bfloat16)
        cache = torch.zeros((2, 2, 1, 128, 32), device="cuda", dtype=q.dtype)
        cache[1, 1, 0, 0] = torch.arange(32, device="cuda", dtype=q.dtype)
        table = torch.ones((1, 1), device="cuda", dtype=torch.int32)
        lengths = torch.ones((1, 8192), device="cuda", dtype=torch.int32)
        selected = torch.full((1, 8192, 257), -1, device="cuda", dtype=torch.int32)
        selected[..., 0] = 0
        out = sparse_paged_gqa_attn(q, cache, table, lengths, selected, page_size=128)
        torch.testing.assert_close(
            out, cache[1, 1, 0, 0].expand_as(out), rtol=0, atol=0
        )

    def test_valid_indices_use_one_scalar_read(self):
        table = torch.tensor([[1, 2]], dtype=torch.int32)
        lengths = torch.tensor([[5]], dtype=torch.int32)
        selected = torch.tensor([[[0, 4, -1]]], dtype=torch.int32)
        original_item = torch.Tensor.item
        calls = []

        def count_item(tensor, *args, **kwargs):
            calls.append(1)
            return original_item(tensor, *args, **kwargs)

        with patch.object(torch.Tensor, "item", count_item):
            _validate_sparse_paged_indices(
                table, lengths, selected, page_size=4, cache_blocks=3
            )
        self.assertEqual(len(calls), 1)

    def test_error_priority_and_safe_lookup_for_invalid_indices(self):
        table = torch.tensor([[1, 0]], dtype=torch.int32)
        lengths = torch.tensor([[5]], dtype=torch.int32)
        cases = (
            (torch.tensor([[9]], dtype=torch.int32), [[[0]]], "capacity"),
            (lengths, [[[-2]]], "only use -1"),
            (lengths, [[[5]]], "outside its row's kv_len"),
            (lengths, [[[1000000]]], "outside its row's kv_len"),
            (lengths, [[[4]]], "unallocated"),
        )
        for kv_lens, indices, message in cases:
            with self.subTest(message=message, indices=indices):
                with self.assertRaisesRegex(ValueError, message):
                    _validate_sparse_paged_indices(
                        table,
                        kv_lens,
                        torch.tensor(indices, dtype=torch.int32),
                        page_size=4,
                        cache_blocks=3,
                    )
        table = torch.tensor([[1, 3]], dtype=torch.int32)
        _validate_sparse_paged_indices(
            table,
            lengths,
            torch.tensor([[[0]]], dtype=torch.int32),
            page_size=4,
            cache_blocks=3,
        )
        with self.assertRaisesRegex(ValueError, "exceeds cache blocks"):
            _validate_sparse_paged_indices(
                table,
                lengths,
                torch.tensor([[[4]]], dtype=torch.int32),
                page_size=4,
                cache_blocks=3,
            )

    def test_long_query_grid_preserves_batch_head_and_split_mapping(self):
        # One selected token has an exact V oracle. Exercise both sides of
        # CUDA's grid.y limit, multiple head tiles, batches and split reduction.
        for batch, heads, kv_heads, queries, width in (
            (1, 1, 1, 65535, 1),
            (2, 1, 1, 65536, 1),
            (1, 2, 2, 32767, 1),
            (2, 2, 2, 32768, 65),
            (1, 17, 1, 32768, 1),
        ):
            with self.subTest(shape=(batch, heads, kv_heads, queries, width)):
                q = torch.zeros(
                    batch, heads, queries, 8, device="cuda", dtype=torch.bfloat16
                )
                cache = (
                    torch.arange((batch + 1) * 2 * kv_heads * 4 * 8, device="cuda")
                    .remainder(127)
                    .to(q.dtype)
                    .reshape(batch + 1, 2, kv_heads, 4, 8)
                )
                table = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)[
                    :, None
                ]
                lengths = torch.full(
                    (batch, queries), 4, device="cuda", dtype=torch.int32
                )
                selected = torch.full(
                    (batch, queries, width), -1, device="cuda", dtype=torch.int32
                )
                selected[..., -1] = torch.arange(queries, device="cuda") % 4
                actual = sparse_paged_gqa_attn(
                    q,
                    cache,
                    table,
                    lengths,
                    selected,
                    page_size=4,
                    kv_head_num=kv_heads,
                    validate_selected=False,
                )
                expected = cache[table[:, 0].long(), 1][
                    :, :, torch.arange(queries, device="cuda") % 4
                ].repeat_interleave(heads // kv_heads, dim=1)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_padded_two_dimensional_attention_and_merge_grids(self):
        # Shrink the x limit to exercise padding and 64-bit row reconstruction
        # on real hardware without allocating multi-gigabyte operands.
        with patch.object(grouped, "_MAX_GRID_X", 257, create=True):
            self.test_long_query_grid_preserves_batch_head_and_split_mapping()


class SparsePagedGqaAttentionTest(unittest.TestCase):
    def test_ragged_multi_token_decode_matches_reference(self):
        torch.manual_seed(13)
        batch, q_heads, kv_heads, query_len, head_dim = 2, 6, 2, 3, 64
        page_size, cache_blocks = 4, 7
        q = torch.randn(
            batch,
            q_heads,
            query_len,
            head_dim,
            device=_DEVICE,
            dtype=torch.bfloat16,
        )
        cache = torch.randn(
            cache_blocks,
            2,
            kv_heads,
            page_size,
            head_dim,
            device=_DEVICE,
            dtype=torch.bfloat16,
        )
        block_table = torch.tensor(
            [[1, 4, 5], [2, 3, 6]], dtype=torch.int32, device=_DEVICE
        )
        kv_lens = torch.tensor(
            [[5, 6, 7], [8, 9, 10]], dtype=torch.int32, device=_DEVICE
        )
        selected = torch.full(
            (batch, query_len, 7), -1, dtype=torch.int32, device=_DEVICE
        )
        selected[0, 0, :4] = torch.tensor([0, 1, 3, 4], device=_DEVICE)
        selected[0, 1, :5] = torch.tensor([0, 2, 3, 4, 5], device=_DEVICE)
        selected[0, 2, :5] = torch.tensor([0, 1, 4, 5, 6], device=_DEVICE)
        selected[1, 0, :5] = torch.tensor([0, 3, 4, 6, 7], device=_DEVICE)
        selected[1, 1, :6] = torch.tensor([0, 2, 4, 5, 7, 8], device=_DEVICE)
        selected[1, 2, :6] = torch.tensor([0, 1, 3, 6, 8, 9], device=_DEVICE)

        got = sparse_paged_gqa_attn(
            q,
            cache,
            block_table,
            kv_lens,
            selected,
            page_size=page_size,
            kv_head_num=kv_heads,
        )
        expected = _reference(q, cache, block_table, kv_lens, selected)

        torch.testing.assert_close(got, expected, atol=2e-2, rtol=2e-2)

    def test_all_padding_selection_returns_zero(self):
        q = torch.randn(1, 2, 1, 64, device=_DEVICE, dtype=torch.bfloat16)
        cache = torch.randn(2, 2, 1, 4, 64, device=_DEVICE, dtype=torch.bfloat16)
        block_table = torch.tensor([[1]], dtype=torch.int32, device=_DEVICE)
        kv_lens = torch.tensor([[4]], dtype=torch.int32, device=_DEVICE)
        selected = torch.full((1, 1, 7), -1, dtype=torch.int32, device=_DEVICE)

        got = sparse_paged_gqa_attn(
            q, cache, block_table, kv_lens, selected, page_size=4
        )

        torch.testing.assert_close(got, torch.zeros_like(got))

    def test_packed_hybrid_pool_view_matches_5d_cache(self):
        torch.manual_seed(17)
        batch, q_heads, kv_heads, head_dim = 1, 4, 2, 64
        page_size, cache_blocks = 4, 3
        q = torch.randn(
            batch, q_heads, 1, head_dim, device=_DEVICE, dtype=torch.bfloat16
        )
        cache = torch.randn(
            cache_blocks,
            2,
            kv_heads,
            page_size,
            head_dim,
            device=_DEVICE,
            dtype=torch.bfloat16,
        )
        block_table = torch.tensor([[1, 2]], dtype=torch.int32, device=_DEVICE)
        kv_lens = torch.tensor([[6]], dtype=torch.int32, device=_DEVICE)
        selected = torch.tensor([[[0, 2, 4, 5]]], dtype=torch.int32, device=_DEVICE)

        expected = sparse_paged_gqa_attn(
            q, cache, block_table, kv_lens, selected, page_size=page_size
        )
        required_width = cache[0].numel()
        packed = torch.zeros(
            cache_blocks,
            required_width + 37,
            device=_DEVICE,
            dtype=torch.bfloat16,
        )
        packed[:, :required_width].copy_(cache.view(cache_blocks, -1))
        got = sparse_paged_gqa_attn(
            q,
            packed,
            block_table,
            kv_lens,
            selected,
            page_size=page_size,
            kv_head_num=kv_heads,
        )

        torch.testing.assert_close(got, expected)

    def test_rejects_invalid_selected_metadata_before_launch(self):
        q = torch.zeros(1, 2, 1, 64, device=_DEVICE, dtype=torch.bfloat16)
        cache = torch.zeros(3, 2, 1, 4, 64, device=_DEVICE, dtype=torch.bfloat16)
        block_table = torch.tensor([[1, 0]], dtype=torch.int32, device=_DEVICE)
        kv_lens = torch.tensor([[5]], dtype=torch.int32, device=_DEVICE)

        with self.assertRaisesRegex(ValueError, "unallocated"):
            sparse_paged_gqa_attn(
                q,
                cache,
                block_table,
                kv_lens,
                torch.tensor([[[4]]], dtype=torch.int32, device=_DEVICE),
                page_size=4,
            )
        with self.assertRaisesRegex(ValueError, "outside.*kv_len"):
            sparse_paged_gqa_attn(
                q,
                cache,
                block_table,
                kv_lens,
                torch.tensor([[[5]]], dtype=torch.int32, device=_DEVICE),
                page_size=4,
            )

    def test_cuda_graph_replay_uses_updated_page_table_lengths_and_selection(self):
        torch.manual_seed(23)
        q = torch.randn(1, 2, 1, 64, dtype=torch.bfloat16, device=_DEVICE)
        cache = torch.randn(3, 2, 1, 4, 64, dtype=torch.bfloat16, device=_DEVICE)
        table = torch.tensor([[1, 2]], dtype=torch.int32, device=_DEVICE)
        lengths = torch.tensor([[5]], dtype=torch.int32, device=_DEVICE)
        selected = torch.tensor([[[0, 1, 4, -1]]], dtype=torch.int32, device=_DEVICE)

        with self.assertRaisesRegex(RuntimeError, "active capture"):
            sparse_paged_gqa_attn(
                q, cache, table, lengths, selected, page_size=4, graph_capture=True
            )
        # Warm the Triton specialization and validate the initial page mapping.
        eager = sparse_paged_gqa_attn(q, cache, table, lengths, selected, page_size=4)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = sparse_paged_gqa_attn(
                q, cache, table, lengths, selected, page_size=4, graph_capture=True
            )

        graph.replay()
        torch.testing.assert_close(output, eager, atol=2e-2, rtol=2e-2)
        table.copy_(torch.tensor([[2, 1]], dtype=torch.int32, device=_DEVICE))
        lengths.copy_(torch.tensor([[7]], dtype=torch.int32, device=_DEVICE))
        selected.copy_(
            torch.tensor([[[0, 4, 6, -1]]], dtype=torch.int32, device=_DEVICE)
        )
        graph.replay()
        torch.testing.assert_close(
            output, _reference(q, cache, table, lengths, selected), atol=2e-2, rtol=2e-2
        )
        self.assertFalse(torch.equal(output, eager))

        # A stale selection must never dereference a freed or reserved page
        # after the scheduler refreshes a graph-owned device block table.
        selected.copy_(
            torch.tensor([[[4, -1, -1, -1]]], dtype=torch.int32, device=_DEVICE)
        )
        for physical in (0, cache.shape[0] + 7):
            table[0, 1] = physical
            graph.replay()
            torch.testing.assert_close(output, torch.zeros_like(output))
        table[0, 1] = 1
        selected[0, 0, 0] = 1000000
        graph.replay()
        torch.testing.assert_close(output, torch.zeros_like(output))

    def test_cuda_graph_replay_ragged_batch_keeps_padding_inert(self):
        torch.manual_seed(37)
        q = torch.randn(2, 2, 3, 64, dtype=torch.bfloat16, device=_DEVICE)
        cache = torch.randn(7, 2, 1, 4, 64, dtype=torch.bfloat16, device=_DEVICE)
        table = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32, device=_DEVICE)
        lengths = torch.tensor(
            [[4, 5, 6], [8, 9, 0]], dtype=torch.int32, device=_DEVICE
        )
        selected = torch.tensor(
            [
                [[0, 1, 2, 3], [0, 2, 3, 4], [0, 1, 4, 5]],
                [[0, 3, 4, 7], [0, 2, 5, 8], [-1, -1, -1, -1]],
            ],
            dtype=torch.int32,
            device=_DEVICE,
        )
        initial = sparse_paged_gqa_attn(q, cache, table, lengths, selected, page_size=4)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = sparse_paged_gqa_attn(
                q, cache, table, lengths, selected, page_size=4, graph_capture=True
            )

        graph.replay()
        torch.testing.assert_close(output, initial, atol=2e-2, rtol=2e-2)
        table.copy_(
            torch.tensor([[3, 2, 1], [6, 5, 4]], dtype=torch.int32, device=_DEVICE)
        )
        lengths.copy_(
            torch.tensor([[3, 5, 6], [7, 9, 0]], dtype=torch.int32, device=_DEVICE)
        )
        selected.copy_(
            torch.tensor(
                [
                    [[0, 1, 2, -1], [0, 2, 3, 4], [0, 2, 4, 5]],
                    [[0, 2, 4, 6], [0, 3, 5, 8], [0, 1, 2, 3]],
                ],
                dtype=torch.int32,
                device=_DEVICE,
            )
        )
        graph.replay()
        torch.testing.assert_close(
            output,
            _reference(q, cache, table, lengths, selected),
            atol=2e-2,
            rtol=2e-2,
        )
        torch.testing.assert_close(output[1, :, 2], torch.zeros_like(output[1, :, 2]))
        self.assertFalse(torch.equal(output, initial))


class SparsePagedOnlineSplitTest(unittest.TestCase):
    def _inputs(self, width, head_dim=64):
        torch.manual_seed(41)
        q = torch.randn(2, 6, 4, head_dim, device=_DEVICE, dtype=torch.bfloat16)
        cache = torch.randn(
            19, 2, 2, 32, head_dim, device=_DEVICE, dtype=torch.bfloat16
        )
        table = torch.tensor(
            [[9, 2, 7, 4, 1, 8, 3, 6, 5], [18, 11, 16, 13, 10, 17, 12, 15, 14]],
            device=_DEVICE,
            dtype=torch.int32,
        )
        lengths = torch.tensor(
            [[131, 197, 257, 0], [17, 193, 263, 281]],
            device=_DEVICE,
            dtype=torch.int32,
        )
        selected = torch.randint(
            0, 281, (2, 4, width), device=_DEVICE, dtype=torch.int32
        )
        selected.masked_fill_(selected >= lengths.unsqueeze(-1), -1)
        # Leave whole partitions empty while retaining duplicated valid indices
        # in the other partitions, and test an entirely empty query row.
        selected[:, :, 64:128] = -1
        return q, cache, table, lengths, selected

    def test_all_split_counts_match_float_reference(self):
        inputs = self._inputs(257)
        expected = _reference(*inputs)
        with self.subTest(mode="automatic"):
            actual = sparse_paged_gqa_attn(*inputs, page_size=32)
            torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-2)
            torch.testing.assert_close(
                actual[0, :, 3], torch.zeros_like(actual[0, :, 3])
            )

    def test_strided_query_for_single_and_multiple_splits(self):
        for width in (5, 257):
            q, cache, table, lengths, selected = self._inputs(width)
            batch, heads, queries, dim = q.shape
            expected = sparse_paged_gqa_attn(
                q, cache, table, lengths, selected, page_size=32
            )
            for inner_stride in (1, 2):
                packed = q.new_empty((batch, queries, heads + 2, dim * inner_stride))
                view = packed[:, :, :heads, ::inner_stride].transpose(1, 2)
                view.copy_(q)
                actual = sparse_paged_gqa_attn(
                    view, cache, table, lengths, selected, page_size=32
                )
                self.assertTrue(actual.is_contiguous())
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_wide_selection_and_padded_pool_match_original(self):
        inputs = self._inputs(2051, head_dim=256)
        q, cache, table, lengths, selected = inputs
        expected = _reference(*inputs)
        width = cache[0].numel()
        packed = torch.empty(
            cache.shape[0], width + 37, device=_DEVICE, dtype=cache.dtype
        )
        packed[:, :width].copy_(cache.flatten(1))
        with self.subTest(mode="automatic"):
            actual = sparse_paged_gqa_attn(
                q, packed, table, lengths, selected, page_size=32, kv_head_num=2
            )
            torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-2)

    def test_split_graph_replay_refreshes_all_inputs_and_masks_bad_pages(self):
        q, cache, table, lengths, selected = self._inputs(2051)
        sparse_paged_gqa_attn(q, cache, table, lengths, selected, page_size=32)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = sparse_paged_gqa_attn(
                q, cache, table, lengths, selected, page_size=32, graph_capture=True
            )
        q.normal_()
        cache.normal_()
        table.copy_(table.flip(1))
        lengths.fill_(97)
        selected.fill_(-1)
        selected[:, :, :65].copy_(torch.arange(65, device=_DEVICE)[None, None, :])
        graph.replay()
        torch.testing.assert_close(
            actual,
            _reference(q, cache, table, lengths, selected),
            atol=2e-3,
            rtol=1e-2,
        )
        for invalid in (0, cache.shape[0] + 7):
            table.fill_(invalid)
            graph.replay()
            torch.testing.assert_close(actual, torch.zeros_like(actual))
        table.fill_(1)
        selected.fill_(1000000)
        graph.replay()
        torch.testing.assert_close(actual, torch.zeros_like(actual))


class GroupedSparsePagedAttentionTest(unittest.TestCase):
    def assert_attention_close(self, actual, expected):
        # Match the single-BF16-PV contract used by chunk QSA, including rows
        # with near-zero elements where pointwise relative error is unstable.
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.device, expected.device)
        self.assertTrue(bool(actual.isfinite().all()))
        self.assertTrue(bool(expected.isfinite().all()))
        a, b = actual.double(), expected.double()
        norm = b.norm(dim=-1)
        error = (a - b).norm(dim=-1) / norm.clamp_min(1e-30)
        self.assertLess(float(error.max()), 8e-3)
        torch.testing.assert_close(a[norm == 0], b[norm == 0], atol=0, rtol=0)

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            if os.environ.get("QWEN4_REQUIRE_GROUPED_SM120_TESTS") == "1":
                raise RuntimeError("SM120 grouped acceptance must execute on SM120")
            raise unittest.SkipTest("grouped path requires SM120")

    def inputs(self, query_len=4, batch=8):
        torch.manual_seed(1317 + query_len)
        q = torch.randn(batch, 3, query_len, 256, device="cuda", dtype=torch.bfloat16)
        cache = torch.randn(
            batch * 3 + 1, 2, 1, 128, 256, device="cuda", dtype=torch.bfloat16
        )
        table = torch.arange(1, batch * 3 + 1, device="cuda", dtype=torch.int32).view(
            batch, 3
        )
        lengths = torch.full((batch, query_len), 383, device="cuda", dtype=torch.int32)
        lengths[0, 0] = 0
        selected = torch.randint(
            383, (batch, query_len, 2051), device="cuda", dtype=torch.int32
        )
        selected.masked_fill_(selected >= lengths.unsqueeze(-1), -1)
        selected[:, :, 64:128] = -1
        return q, cache, table, lengths, selected

    def original(self, inputs):
        q, cache, table, lengths, selected = inputs
        if cache.ndim == 2:
            cache = cache[:, : 2 * 128 * 256].reshape(cache.shape[0], 2, 1, 128, 256)
        return _reference(q, cache, table, lengths, selected)

    def test_grouped_padded_hybrid_pool_and_graph(self):
        import rtp_llm.models_py.kernels.cuda.qsa.grouped_sparse_paged_fmha as candidate

        q, cache, table, lengths, selected = self.inputs()
        q = q.transpose(1, 2).contiguous().transpose(1, 2)
        width = cache[0].numel()
        packed = torch.full(
            (cache.shape[0], width + 37),
            float("nan"),
            device="cuda",
            dtype=cache.dtype,
        )
        packed[:, :width].copy_(cache.flatten(1))
        inputs = (q, packed, table, lengths, selected)
        with patch.object(
            candidate,
            "grouped_sparse_paged_split",
            wraps=candidate.grouped_sparse_paged_split,
        ) as invoked:
            actual = sparse_paged_gqa_attn(*inputs, page_size=128, kv_head_num=1)
            self.assertEqual(invoked.call_count, 1)
            self.assertIs(invoked.call_args.args[0], q)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = sparse_paged_gqa_attn(
                    *inputs, page_size=128, kv_head_num=1, graph_capture=True
                )
            self.assertEqual(invoked.call_count, 2)
        graph.replay()
        self.assert_attention_close(actual, self.original(inputs))
        packed[:, :width].normal_()
        q.normal_()
        table.copy_(table.flip(1))
        graph.replay()
        self.assert_attention_close(actual, self.original(inputs))
        self.assertTrue(torch.isnan(packed[:, width:]).all())

    def test_grouped_live_graph_inputs_and_invalid_pages(self):
        import rtp_llm.models_py.kernels.cuda.qsa.grouped_sparse_paged_fmha as candidate

        for query_len in (1, 2, 3, 4):
            inputs = self.inputs(query_len)
            q, cache, table, lengths, selected = inputs
            expected = self.original(inputs)
            with patch.object(
                candidate,
                "grouped_sparse_paged_split",
                wraps=candidate.grouped_sparse_paged_split,
            ) as invoked:
                actual = sparse_paged_gqa_attn(*inputs, page_size=128, kv_head_num=1)
                self.assertEqual(invoked.call_count, 1)
            self.assert_attention_close(actual, expected)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = sparse_paged_gqa_attn(
                    *inputs, page_size=128, kv_head_num=1, graph_capture=True
                )
            for scale in (0.0, 1.0, 4.0):
                q.normal_().mul_(scale)
                cache.normal_()
                graph.replay()
                self.assert_attention_close(actual, self.original(inputs))
            lengths.fill_(97)
            selected.fill_(-1)
            selected[:, :, :65].copy_(torch.arange(65, device="cuda")[None, None, :])
            table.copy_(table.flip(1))
            graph.replay()
            self.assert_attention_close(actual, self.original(inputs))
            for invalid in (0, cache.shape[0] + 7):
                table.fill_(invalid)
                graph.replay()
                torch.testing.assert_close(actual, torch.zeros_like(actual))
            table.fill_(1)
            selected.fill_(1000000)
            graph.replay()
            torch.testing.assert_close(actual, torch.zeros_like(actual))

    def test_general_geometry_uses_grouped_tensor_core_kernel(self):
        import rtp_llm.models_py.kernels.cuda.qsa.grouped_sparse_paged_fmha as candidate

        heads = list(self.inputs())
        heads[0] = heads[0].repeat(1, 2, 1, 1)
        heads[1] = heads[1].repeat(1, 1, 3, 1, 1)
        width = list(self.inputs())
        width[-1] = torch.cat((width[-1], width[-1][:, :, :1]), dim=-1)
        cases = (
            ("heads", heads, 3, 64, 8),
            ("block", self.inputs(), 1, 32, 8),
            ("query_len", self.inputs(query_len=5), 1, 64, 8),
            ("selection", width, 1, 64, 8),
        )
        for name, inputs, kv_heads, block, splits in cases:
            with self.subTest(name=name):
                options = dict(page_size=128, kv_head_num=kv_heads, block_k=block)
                expected = self.original(inputs)
                with patch.object(
                    candidate,
                    "grouped_sparse_paged_split",
                    wraps=candidate.grouped_sparse_paged_split,
                ) as called:
                    actual = sparse_paged_gqa_attn(*inputs, **options)
                self.assertEqual(called.call_count, 1)
                self.assert_attention_close(actual, expected)

    def test_tail_only_selection_and_zero_length_graph_replay(self):
        inputs = self.inputs()
        q, cache, table, lengths, selected = inputs
        lengths.fill_(3)
        selected.fill_(-1)
        selected[:, :, 2047] = 0
        sparse_paged_gqa_attn(*inputs, page_size=128, kv_head_num=1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = sparse_paged_gqa_attn(
                *inputs, page_size=128, kv_head_num=1, graph_capture=True
            )
        for slot in (2047, 2048, 2050):
            selected.fill_(-1)
            selected[:, :, slot] = 0
            graph.replay()
            self.assert_attention_close(actual, self.original(inputs))
        selected.fill_(-1)
        selected[:, :, 2048:].copy_(torch.arange(3, device="cuda")[None, None, :])
        graph.replay()
        expected = self.original(inputs)
        self.assert_attention_close(actual, expected)
        # Keep selected entries valid-looking while length changes. Replay
        # must read the new device length and overwrite old split states.
        lengths.zero_()
        graph.replay()
        torch.testing.assert_close(actual, torch.zeros_like(actual))
        lengths.fill_(3)
        graph.replay()
        self.assert_attention_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
