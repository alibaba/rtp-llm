import os
import unittest
from unittest.mock import patch

import torch

from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import (
    _merge_sparse_paged_splits_kernel,
    _validate_sparse_paged_indices,
    sparse_paged_gqa_attn,
)
from rtp_llm.models_py.kernels.cuda.qsa.test.reference.sparse_paged import _reference

_DEVICE = "cuda"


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
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = sparse_paged_gqa_attn(
                    *inputs, page_size=128, kv_head_num=1, graph_capture=True
                )
            self.assertEqual(invoked.call_count, 2)
        graph.replay()
        torch.testing.assert_close(actual, self.original(inputs), atol=2e-3, rtol=1e-2)
        packed[:, :width].normal_()
        q.normal_()
        table.copy_(table.flip(1))
        graph.replay()
        torch.testing.assert_close(actual, self.original(inputs), atol=2e-3, rtol=1e-2)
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
            torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-2)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = sparse_paged_gqa_attn(
                    *inputs, page_size=128, kv_head_num=1, graph_capture=True
                )
            for scale in (0.0, 1.0, 4.0):
                q.normal_().mul_(scale)
                cache.normal_()
                graph.replay()
                torch.testing.assert_close(
                    actual, self.original(inputs), atol=2e-3, rtol=1e-2
                )
            lengths.fill_(97)
            selected.fill_(-1)
            selected[:, :, :65].copy_(torch.arange(65, device="cuda")[None, None, :])
            table.copy_(table.flip(1))
            graph.replay()
            torch.testing.assert_close(
                actual, self.original(inputs), atol=2e-3, rtol=1e-2
            )
            for invalid in (0, cache.shape[0] + 7):
                table.fill_(invalid)
                graph.replay()
                torch.testing.assert_close(actual, torch.zeros_like(actual))
            table.fill_(1)
            selected.fill_(1000000)
            graph.replay()
            torch.testing.assert_close(actual, torch.zeros_like(actual))

    def test_unsupported_geometry_uses_existing_kernel(self):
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
                expected = sparse_paged_gqa_attn(*inputs, **options)
                with patch.object(
                    candidate,
                    "grouped_sparse_paged_split",
                    side_effect=AssertionError("unsupported path launched"),
                ):
                    actual = sparse_paged_gqa_attn(*inputs, **options)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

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
            torch.testing.assert_close(
                actual, self.original(inputs), atol=2e-3, rtol=1e-2
            )
        selected.fill_(-1)
        selected[:, :, 2048:].copy_(torch.arange(3, device="cuda")[None, None, :])
        graph.replay()
        expected = self.original(inputs)
        torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-2)
        # Keep selected entries valid-looking while length changes. Replay
        # must read the new device length and overwrite old split states.
        lengths.zero_()
        graph.replay()
        torch.testing.assert_close(actual, torch.zeros_like(actual))
        lengths.fill_(3)
        graph.replay()
        torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-2)


class GroupedSparsePagedAttentionSm103Test(unittest.TestCase):
    """The narrow sm_103 domain: BF16 KV, one query per request, GQA group 12.

    `GroupedSparsePagedAttentionTest` above exercises group 3 and query_len up
    to 4, which sm_103 deliberately does not admit, so it still skips there.
    This class covers exactly what the sm_103 dispatch accepts, and pins the
    two exclusions that keep it honest: FP8 KV (where grouped folds the page
    scale into BF16 before QK while the general kernel keeps FP32) and
    query_len > 1.
    """

    SUPPORTED = ((12, 0), (10, 3), (10, 0))

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required")
        cls.capability = torch.cuda.get_device_capability()
        if cls.capability not in cls.SUPPORTED:
            raise unittest.SkipTest(f"grouped sm_10x domain excludes {cls.capability}")

    def inputs(self, query_len=1, batch=32, heads=12, dtype=torch.bfloat16):
        torch.manual_seed(2609 + query_len + batch)
        q = torch.randn(batch, heads, query_len, 256, device="cuda",
                        dtype=torch.bfloat16)
        cache = torch.randn(batch * 3 + 1, 2, 1, 128, 256, device="cuda",
                            dtype=torch.bfloat16)
        if dtype == torch.float8_e4m3fn:
            cache = cache.to(dtype)
        table = torch.arange(1, batch * 3 + 1, device="cuda",
                             dtype=torch.int32).view(batch, 3)
        lengths = torch.full((batch, query_len), 383, device="cuda",
                             dtype=torch.int32)
        lengths[0, 0] = 0  # zero-length row
        selected = torch.randint(383, (batch, query_len, 2051), device="cuda",
                                 dtype=torch.int32)
        selected.masked_fill_(selected >= lengths.unsqueeze(-1), -1)
        selected[1] = -1  # all-invalid row
        return q, cache, table, lengths, selected

    def _scale_for(self, cache):
        return torch.ones((cache.shape[0], 2, 1, 128), device="cuda",
                          dtype=torch.float32)

    def test_grouped_dispatches_and_matches_reference(self):
        import rtp_llm.models_py.kernels.cuda.qsa.grouped_sparse_paged_fmha as candidate

        inputs = self.inputs()
        with patch.object(
            candidate,
            "grouped_sparse_paged_split",
            wraps=candidate.grouped_sparse_paged_split,
        ) as invoked:
            actual = sparse_paged_gqa_attn(*inputs, page_size=128, kv_head_num=1)
            self.assertEqual(invoked.call_count, 1, "grouped path must dispatch")
        q, cache, table, lengths, selected = inputs
        torch.testing.assert_close(
            actual, _reference(q, cache, table, lengths, selected),
            atol=2e-3, rtol=1e-2,
        )

    def test_grouped_graph_replay_tracks_live_metadata(self):
        import rtp_llm.models_py.kernels.cuda.qsa.grouped_sparse_paged_fmha as candidate

        inputs = self.inputs()
        q, cache, table, lengths, selected = inputs
        with patch.object(
            candidate,
            "grouped_sparse_paged_split",
            wraps=candidate.grouped_sparse_paged_split,
        ) as invoked:
            sparse_paged_gqa_attn(*inputs, page_size=128, kv_head_num=1)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = sparse_paged_gqa_attn(
                    *inputs, page_size=128, kv_head_num=1, graph_capture=True
                )
            self.assertEqual(invoked.call_count, 2)
        graph.replay()
        torch.testing.assert_close(
            actual, _reference(q, cache, table, lengths, selected),
            atol=2e-3, rtol=1e-2,
        )
        # Replay must follow new queries, KV, block table, lengths and selection.
        q.normal_()
        cache.normal_()
        table.copy_(table.flip(1))
        lengths.fill_(255)
        lengths[0, 0] = 0
        selected.random_(0, 255)
        selected.masked_fill_(selected >= lengths.unsqueeze(-1), -1)
        selected[1] = -1
        graph.replay()
        torch.testing.assert_close(
            actual, _reference(q, cache, table, lengths, selected),
            atol=2e-3, rtol=1e-2,
        )
        # Unallocated and out-of-pool pages must read as zero, not stale data.
        for invalid in (0, cache.shape[0] + 7):
            table.fill_(invalid)
            graph.replay()
            torch.testing.assert_close(actual, torch.zeros_like(actual))

    def test_sm103_excludes_fp8_kv_and_multi_query(self):
        import rtp_llm.models_py.kernels.cuda.qsa.grouped_sparse_paged_fmha as candidate

        sm120 = self.capability == (12, 0)
        fp8 = self.inputs(dtype=torch.float8_e4m3fn)
        with patch.object(
            candidate,
            "grouped_sparse_paged_split",
            wraps=candidate.grouped_sparse_paged_split,
        ) as invoked:
            sparse_paged_gqa_attn(
                *fp8, page_size=128, kv_head_num=1,
                kv_scale=self._scale_for(fp8[1]),
            )
            self.assertEqual(invoked.call_count, 1 if sm120 else 0)
        multi = self.inputs(query_len=2)
        with patch.object(
            candidate,
            "grouped_sparse_paged_split",
            wraps=candidate.grouped_sparse_paged_split,
        ) as invoked:
            sparse_paged_gqa_attn(*multi, page_size=128, kv_head_num=1)
            self.assertEqual(invoked.call_count, 1 if sm120 else 0)


if __name__ == "__main__":
    unittest.main()
