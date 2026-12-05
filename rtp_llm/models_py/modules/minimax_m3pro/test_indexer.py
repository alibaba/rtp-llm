import unittest
from unittest import mock

import torch

from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import (
    INDEX_ENTRY_BYTES,
    PAGE_SIZE,
)
from rtp_llm.models_py.modules.minimax_m3pro.indexer import (
    _select_fp16,
    INDEX_HEADS,
    INDEX_WINDOWS,
    index_score_topk_shared,
    index_score_topk_shared_out,
    quantize_index_q,
)


def _dequant(payload, scales):
    codes = torch.stack((payload & 15, payload >> 4), -1).flatten(-2).long()
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=payload.device,
    )
    return table[codes] * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)


def _reference(q, keys, table, batch_ids, positions, lengths, init_blocks, local_blocks):
    result = torch.full((len(q), table.shape[1]), -torch.inf, dtype=torch.float16)
    for row, (batch, position) in enumerate(zip(batch_ids.tolist(), positions.tolist())):
        if batch < 0 or batch >= len(lengths):
            continue
        visible = min(position + 1, int(lengths[batch]))
        visible_pages = (max(visible, 0) + PAGE_SIZE - 1) // PAGE_SIZE
        for page, physical in enumerate(table[batch].tolist()[:visible_pages]):
            if not 0 <= physical < len(keys):
                continue
            if page < init_blocks:
                result[row, page] = 65504.0
            elif page >= visible_pages - local_blocks:
                result[row, page] = 65472.0
            else:
                complete = (visible - page * PAGE_SIZE) // (PAGE_SIZE // INDEX_WINDOWS)
                if complete:
                    dots = q[row] @ keys[physical, :complete].T
                    result[row, page] = (dots.max() * (128**-0.5)).clamp(-65504, 65440)
    return result


class M3ProIndexerReferenceTest(unittest.TestCase):
    def test_window_boundary_and_forced_partial_page(self):
        q = torch.zeros((4, INDEX_HEADS, 128))
        q[:, -1] = 1
        keys = torch.zeros((1, INDEX_WINDOWS, 128))
        keys[0, :, 0] = torch.tensor([1, 4, 8, 16])
        table = torch.tensor([[0]])
        ids = torch.zeros(4, dtype=torch.int64)
        positions = torch.tensor([0, 3, 6, 7])
        lengths = torch.tensor([7])
        scores = _reference(q, keys, table, ids, positions, lengths, 0, 0)
        expected = torch.tensor([-torch.inf, 128**-0.5, 128**-0.5, 128**-0.5], dtype=torch.float16)
        torch.testing.assert_close(scores[:, 0], expected, rtol=0, atol=0)
        forced_scores = _reference(q, keys, table, ids, positions, lengths, 1, 1)
        self.assertTrue(bool((forced_scores == 65504).all()))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class M3ProIndexerTest(unittest.TestCase):
    def test_quantize_rejects_noncontiguous_projection_view(self):
        values = torch.randn(
            2, INDEX_HEADS * 2, 128, dtype=torch.bfloat16, device="cuda"
        )[:, ::2, :]
        self.assertFalse(values.is_contiguous())
        with self.assertRaisesRegex(ValueError, "index Q"):
            quantize_index_q(values)

    def setUp(self):
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("native NVFP4 scoring requires SM100/SM103")

    def test_compressed_scores_and_graph_replay(self):
        torch.manual_seed(71)
        queries, pages = 12, 40
        payload, scales = quantize_index_q(
            torch.randn(queries, INDEX_HEADS, 128, device="cuda", dtype=torch.bfloat16)
        )
        k_payload = torch.randint(0, 256, (pages, INDEX_WINDOWS, 64), dtype=torch.uint8)
        k_scales = torch.randint(0x28, 0x31, (pages, INDEX_WINDOWS, 8), dtype=torch.uint8)
        cache = torch.cat((k_payload.flatten(1), k_scales.flatten(1)), dim=1)
        cache = cache.view(pages, INDEX_WINDOWS, INDEX_ENTRY_BYTES).cuda()
        # Interleave the logical table with unused entries to exercise its strides.
        interleaved = torch.full((2, 2 * pages), -1, dtype=torch.int32, device="cuda")
        table = interleaved[:, ::2]
        table[0] = torch.randperm(pages, device="cuda")
        table[1] = torch.randperm(pages, device="cuda")
        table[0, 2] = -1
        table[1, 1] = pages
        batch_ids = torch.tensor([0, 1, 0, 0, 0, 1, 1, 0, -1, 2, 0, 1], dtype=torch.int32, device="cuda")
        positions = torch.tensor([0, 3, 16, 19, 23, 30, 33, 31, 80, 80, -1, 610], dtype=torch.int64, device="cuda")
        lengths = torch.tensor([pages * PAGE_SIZE, pages * PAGE_SIZE - 43], dtype=torch.int32, device="cuda")
        quantized_q = _dequant(payload.cpu(), scales.cpu())
        quantized_k = _dequant(k_payload, k_scales)
        scores = torch.empty((queries, pages + 4), dtype=torch.float16, device="cuda")
        values = torch.empty_like(scores)
        indices = torch.empty_like(scores, dtype=torch.int64)
        inputs = payload, scales, cache, table, batch_ids, positions, lengths

        def launch():
            index_score_topk_shared_out(
                *inputs, scores, values, indices, init_blocks=0, local_blocks=0
            )

        def check():
            expected = _reference(
                quantized_q, quantized_k, table.cpu(), batch_ids.cpu(),
                positions.cpu(), lengths.cpu(), 0, 0,
            )
            torch.testing.assert_close(scores[:, :pages].cpu(), expected, rtol=1e-3, atol=2e-3)
            self.assertTrue(bool(torch.isneginf(scores[:, pages:]).all()))
            for row in range(queries):
                valid = indices[row] >= 0
                expected_pages = torch.isfinite(expected[row]).nonzero().flatten()
                actual_pages = indices[row, valid].sort().values.cpu()
                torch.testing.assert_close(actual_pages, expected_pages, rtol=0, atol=0)
                self.assertTrue(bool(torch.isneginf(values[row, ~valid]).all()))
                torch.testing.assert_close(
                    values[row, valid],
                    scores[row, indices[row, valid]],
                    rtol=0,
                    atol=0,
                )

        launch()
        check()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        positions[0] = 7
        positions[2] = 18
        positions[-1] = pages * PAGE_SIZE + 9
        graph.replay()
        check()

        selection = index_score_topk_shared(
            *inputs, topk=2, init_blocks=1, local_blocks=1, return_all_scores=True
        )
        self.assertEqual(selection.block_scores.dtype, torch.float16)
        self.assertEqual(selection.block_indices.dtype, torch.int32)
        self.assertEqual(selection.block_indices[0].sort().values.tolist(), [-1, 0])
        self.assertEqual(selection.block_indices[7].sort().values.tolist(), [0, 1])
        self.assertEqual(selection.all_block_scores[7, :2].tolist(), [65504, 65472])
        self.assertEqual(selection.block_indices[8].tolist(), [-1, -1])

        with mock.patch(
            "rtp_llm.models_py.modules.minimax_m3pro.indexer._MAX_SCORE_SCRATCH_BYTES",
            2 * pages * 5,
        ):
            tiled = index_score_topk_shared(*inputs, topk=2, init_blocks=1, local_blocks=1)
        torch.testing.assert_close(tiled.block_scores.sort(dim=-1).values,
                                   selection.block_scores.sort(dim=-1).values, rtol=0, atol=0)
        for row in (0, 7, 8):
            torch.testing.assert_close(tiled.block_indices[row].sort().values,
                                       selection.block_indices[row].sort().values, rtol=0, atol=0)


    def test_fp16_topk_high_ids_and_padding(self):
        for width in (5000, 65536, 65537):
            with self.subTest(width=width):
                scores = torch.full((2, width), -float("inf"), dtype=torch.float16, device="cuda")
                scores[0, 7:9] = -0.5
                scores[0, -2:] = 0.75
                scores[1, 19:185] = 2
                values = torch.empty((2, 128), dtype=scores.dtype, device=scores.device)
                ids = torch.empty((2, 128), dtype=torch.int64, device=scores.device)
                _select_fp16(scores, values, ids)
                valid = ids[0] >= 0
                self.assertEqual(ids[0, valid].sort().values.tolist(), [7, 8, width - 2, width - 1])
                self.assertTrue(bool(((ids[1] >= 19) & (ids[1] < 185)).all()))
                self.assertEqual(ids[1].unique().numel(), 128)
                torch.testing.assert_close(values.sort(descending=True).values, scores.topk(128).values)

    def test_zero_padded_mma_columns_do_not_win(self):
        device = "cuda"
        q_payload = torch.full((1, INDEX_HEADS, 64), 0x22, dtype=torch.uint8, device=device)
        q_scales = torch.full((1, INDEX_HEADS, 8), 0x38, dtype=torch.uint8, device=device)
        cache = torch.full(
            (1, INDEX_WINDOWS, INDEX_ENTRY_BYTES), 0x38, dtype=torch.uint8, device=device
        )
        cache.flatten(1)[:, : INDEX_WINDOWS * 64] = 0xAA
        table = torch.zeros((1, 1), dtype=torch.int32, device=device)
        batch = torch.zeros(1, dtype=torch.int32, device=device)
        position = torch.full_like(batch, 3)
        result = index_score_topk_shared(
            q_payload, q_scales, cache, table, batch, position, position + 1,
            topk=1, init_blocks=0, local_blocks=0,
        )
        expected = torch.tensor([[-128**0.5]], dtype=torch.float16, device=device)
        torch.testing.assert_close(result.block_scores, expected, rtol=0, atol=0)
        self.assertEqual(result.block_indices.tolist(), [[0]])


if __name__ == "__main__":
    unittest.main()
