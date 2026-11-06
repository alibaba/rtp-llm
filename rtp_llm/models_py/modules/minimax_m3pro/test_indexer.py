import unittest

import torch

from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import (
    INDEX_ENTRY_BYTES,
    PAGE_SIZE,
    read_index_k,
    write_index_k,
)
from rtp_llm.models_py.modules.minimax_m3pro.indexer import (
    INDEX_HEADS,
    _rtp_llm_ops,
    index_score_topk,
    index_score_topk_out,
    native_topk128_available,
    quantize_index_q,
)


def _dequant_q(payload, scales):
    code = torch.stack((payload & 15, payload >> 4), -1).flatten(-2).long()
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=payload.device,
    )
    return table[code] * scales.view(torch.float8_e4m3fn).float().repeat_interleave(
        16, -1
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class M3ProIndexerTest(unittest.TestCase):
    def test_quantize_rejects_noncontiguous_projection_view(self):
        values = torch.randn(
            2, INDEX_HEADS * 2, 128, dtype=torch.bfloat16, device="cuda"
        )[:, ::2, :]
        self.assertEqual(values.stride(2), 1)
        self.assertFalse(values.is_contiguous())
        with self.assertRaisesRegex(ValueError, "index Q"):
            quantize_index_q(values)

    @unittest.skipUnless(native_topk128_available(), "native Top128 required")
    def test_native_topk128_unaligned_nondefault_stream_and_overlap(self):
        torch.manual_seed(59)
        base = torch.randn(32, 5001, dtype=torch.float32, device="cuda")
        scores = base[:, 1:]
        values = torch.empty(32, 128, dtype=torch.float32, device="cuda")
        indices = torch.empty(32, 128, dtype=torch.int32, device="cuda")
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            _rtp_llm_ops.topk_v3_k128(scores, indices, values, 5000)
        stream.synchronize()
        expected_values, expected_indices = torch.topk(
            scores, 128, dim=-1, sorted=False
        )
        torch.testing.assert_close(
            torch.sort(values, dim=-1).values,
            torch.sort(expected_values, dim=-1).values,
            rtol=0,
            atol=0,
        )
        self.assertTrue(
            torch.equal(
                torch.sort(indices.to(torch.int64), dim=-1).values,
                torch.sort(expected_indices, dim=-1).values,
            )
        )
        contiguous_scores = scores.contiguous()
        aliased_values = contiguous_scores.view(-1)[: 32 * 128].view(32, 128)
        with self.assertRaisesRegex(RuntimeError, "single memory location"):
            _rtp_llm_ops.topk_v3_k128(
                contiguous_scores,
                indices,
                aliased_values,
                contiguous_scores.shape[-1],
            )

    def test_per_head_scores_and_forced_blocks(self):
        torch.manual_seed(29)
        pages = 8
        keys = torch.randn(pages * PAGE_SIZE, 128, device="cuda", dtype=torch.bfloat16)
        cache = torch.zeros(
            pages, PAGE_SIZE, INDEX_ENTRY_BYTES, dtype=torch.uint8, device="cuda"
        )
        slots = torch.arange(keys.shape[0], device="cuda", dtype=torch.int64)
        write_index_k(keys, slots, cache)
        q = torch.randn(2, INDEX_HEADS, 128, device="cuda", dtype=torch.bfloat16)
        q_payload, q_scales = quantize_index_q(q)
        block_table = torch.tensor(
            [[3, 1, 7, 0], [5, 2, 6, 4]], device="cuda", dtype=torch.int32
        )
        batch_ids = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        positions = torch.tensor([53, 39], device="cuda", dtype=torch.int32)
        lengths = torch.tensor([54, 40], device="cuda", dtype=torch.int32)
        actual = index_score_topk(
            q_payload,
            q_scales,
            cache,
            block_table,
            batch_ids,
            positions,
            lengths,
            topk=4,
            init_blocks=1,
            local_blocks=1,
            return_all_scores=True,
        )
        q_ref = _dequant_q(q_payload, q_scales).float()
        expected = torch.full_like(actual.all_block_scores, -float("inf"))
        for row in range(2):
            visible_blocks = (
                min(int(positions[row]) + 1, int(lengths[row])) + 15
            ) // 16
            for block in range(visible_blocks):
                page = int(block_table[row, block])
                token_count = min(16, int(lengths[row]) - block * 16)
                logical_slots = page * 16 + torch.arange(token_count, device="cuda")
                k_ref = read_index_k(cache, logical_slots).float()
                expected[row, :, block] = torch.einsum(
                    "hd,td->ht", q_ref[row], k_ref
                ).amax(-1) / (128**0.5)
            expected[row, :, 0] = 1e30
            expected[row, :, visible_blocks - 1] = 1e29
        torch.testing.assert_close(
            actual.all_block_scores, expected, rtol=2e-3, atol=2e-3
        )
        for row in range(2):
            self.assertTrue((actual.block_indices[row] == 0).any(-1).all())
            last = (min(int(positions[row]) + 1, int(lengths[row])) + 15) // 16 - 1
            self.assertTrue((actual.block_indices[row] == last).any(-1).all())

    def test_partial_final_block_ignores_stale_cache_rows(self):
        cache = torch.zeros(
            2, PAGE_SIZE, INDEX_ENTRY_BYTES, dtype=torch.uint8, device="cuda"
        )
        keys = torch.zeros(2 * PAGE_SIZE, 128, dtype=torch.bfloat16, device="cuda")
        keys[PAGE_SIZE] = 1
        keys[PAGE_SIZE + 1 :] = 100
        slots = torch.arange(keys.shape[0], dtype=torch.int64, device="cuda")
        write_index_k(keys, slots, cache)
        q = torch.ones(1, INDEX_HEADS, 128, dtype=torch.bfloat16, device="cuda")
        q_payload, q_scales = quantize_index_q(q)
        result = index_score_topk(
            q_payload,
            q_scales,
            cache,
            torch.tensor([[0, 1]], dtype=torch.int32, device="cuda"),
            torch.tensor([0], dtype=torch.int32, device="cuda"),
            torch.tensor([PAGE_SIZE], dtype=torch.int32, device="cuda"),
            torch.tensor([PAGE_SIZE + 1], dtype=torch.int32, device="cuda"),
            topk=1,
            init_blocks=0,
            local_blocks=0,
            return_all_scores=True,
        )
        q_ref = _dequant_q(q_payload, q_scales).float()
        visible_k = read_index_k(
            cache, torch.tensor([PAGE_SIZE], dtype=torch.int64, device="cuda")
        ).float()
        expected = torch.einsum("hd,td->h", q_ref[0], visible_k) / (128**0.5)
        torch.testing.assert_close(
            result.all_block_scores[0, :, 1], expected, rtol=2e-3, atol=2e-3
        )

    def test_topk_out_replays_in_cuda_graph(self):
        torch.manual_seed(41)
        queries = 2
        logical_blocks = 128
        cache = torch.zeros(
            logical_blocks,
            PAGE_SIZE,
            INDEX_ENTRY_BYTES,
            dtype=torch.uint8,
            device="cuda",
        )
        keys = torch.randn(
            logical_blocks * PAGE_SIZE,
            128,
            dtype=torch.bfloat16,
            device="cuda",
        )
        slots = torch.arange(keys.shape[0], dtype=torch.int64, device="cuda")
        write_index_k(keys, slots, cache)
        q = torch.randn(queries, INDEX_HEADS, 128, dtype=torch.bfloat16, device="cuda")
        q_payload = torch.empty(
            queries, INDEX_HEADS, 64, dtype=torch.uint8, device="cuda"
        )
        q_scales = torch.empty(
            queries, INDEX_HEADS, 8, dtype=torch.uint8, device="cuda"
        )
        block_table = torch.arange(
            logical_blocks, dtype=torch.int32, device="cuda"
        ).repeat(queries, 1)
        batch_ids = torch.arange(queries, dtype=torch.int32, device="cuda")
        positions = torch.full(
            (queries,), logical_blocks * PAGE_SIZE - 1, dtype=torch.int32, device="cuda"
        )
        lengths = positions + 1
        scores = torch.empty(
            queries, INDEX_HEADS, logical_blocks, dtype=torch.float32, device="cuda"
        )
        values = torch.empty(
            queries, INDEX_HEADS, 128, dtype=torch.float32, device="cuda"
        )
        indices = torch.empty(
            queries, INDEX_HEADS, 128, dtype=torch.int64, device="cuda"
        )

        def run():
            quantize_index_q(q, payload_out=q_payload, scale_out=q_scales)
            index_score_topk_out(
                q_payload,
                q_scales,
                cache,
                block_table,
                batch_ids,
                positions,
                lengths,
                scores,
                values,
                indices,
                init_blocks=1,
                local_blocks=9,
            )

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        q.copy_(torch.randn_like(q))
        graph.replay()
        replay_scores = scores.clone()
        replay_indices = indices.clone()
        run()
        torch.testing.assert_close(scores, replay_scores, rtol=0, atol=0)
        self.assertTrue(torch.equal(indices, replay_indices))

    @unittest.skipUnless(native_topk128_available(), "native Top128 required")
    def test_native_topk128_matches_torch_and_replays_in_cuda_graph(self):
        torch.manual_seed(53)
        queries = 1
        logical_blocks = 512
        cache = torch.zeros(
            logical_blocks,
            PAGE_SIZE,
            INDEX_ENTRY_BYTES,
            dtype=torch.uint8,
            device="cuda",
        )
        keys = torch.randn(
            logical_blocks * PAGE_SIZE,
            128,
            dtype=torch.bfloat16,
            device="cuda",
        )
        write_index_k(
            keys,
            torch.arange(keys.shape[0], dtype=torch.int64, device="cuda"),
            cache,
        )
        q = torch.randn(queries, INDEX_HEADS, 128, dtype=torch.bfloat16, device="cuda")
        q_payload = torch.empty(
            queries, INDEX_HEADS, 64, dtype=torch.uint8, device="cuda"
        )
        q_scales = torch.empty(
            queries, INDEX_HEADS, 8, dtype=torch.uint8, device="cuda"
        )
        block_table = torch.arange(
            logical_blocks, dtype=torch.int32, device="cuda"
        ).repeat(queries, 1)
        batch_ids = torch.zeros(queries, dtype=torch.int32, device="cuda")
        positions = torch.full(
            (queries,), logical_blocks * PAGE_SIZE - 1, dtype=torch.int32, device="cuda"
        )
        lengths = positions + 1
        scores = torch.empty(
            queries, INDEX_HEADS, logical_blocks, dtype=torch.float32, device="cuda"
        )
        values = torch.empty(
            queries, INDEX_HEADS, 128, dtype=torch.float32, device="cuda"
        )
        indices = torch.empty(
            queries, INDEX_HEADS, 128, dtype=torch.int32, device="cuda"
        )

        def run():
            quantize_index_q(q, payload_out=q_payload, scale_out=q_scales)
            index_score_topk_out(
                q_payload,
                q_scales,
                cache,
                block_table,
                batch_ids,
                positions,
                lengths,
                scores,
                values,
                indices,
            )

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        q.copy_(torch.randn_like(q))
        graph.replay()
        torch.cuda.synchronize()
        expected_values, expected_indices = torch.topk(
            scores, 128, dim=-1, sorted=False
        )
        torch.testing.assert_close(
            torch.sort(values, dim=-1).values,
            torch.sort(expected_values, dim=-1).values,
            rtol=0,
            atol=0,
        )
        self.assertTrue(
            torch.equal(
                torch.sort(indices.to(torch.int64), dim=-1).values,
                torch.sort(expected_indices, dim=-1).values,
            )
        )


if __name__ == "__main__":
    unittest.main()
