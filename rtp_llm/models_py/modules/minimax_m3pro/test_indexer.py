import unittest
from unittest.mock import patch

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
    index_block_scores_out,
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

    @unittest.skipUnless(
        _rtp_llm_ops is not None and hasattr(_rtp_llm_ops, "topk_v3_k128_small_decode"),
        "native small Decode Top128 required",
    )
    def test_small_decode_topk128_causal_bounds_and_graph_replay(self):
        torch.manual_seed(63)
        width = 20003
        scores = torch.stack(
            [torch.randperm(width + 1, device="cuda").float() / width for _ in range(5)]
        )[:, 1:]
        scores[0, :10] = 1.0e29
        scores[0, :1] = 1.0e30
        scores[0, 42:71] = -float("inf")
        scores[1].fill_(-float("inf"))
        scores[4].fill_(0.5)
        indices = torch.empty(5, 128, dtype=torch.int32, device="cuda")
        values = torch.empty(5, 128, dtype=torch.float32, device="cuda")
        batch_ids = torch.empty(5, dtype=torch.int32, device="cuda")
        positions = torch.empty_like(batch_ids)
        lengths = torch.empty(3, dtype=torch.int32, device="cuda")

        def update_metadata(ids, pos, seq):
            for target, data in ((batch_ids, ids), (positions, pos), (lengths, seq)):
                target.copy_(torch.tensor(data, device="cuda", dtype=torch.int32))

        def select():
            _rtp_llm_ops.topk_v3_k128_small_decode(
                scores,
                batch_ids,
                positions,
                lengths,
                indices,
                values,
            )

        def check(ids, pos, seq):
            for row, (batch, position) in enumerate(zip(ids, pos)):
                tokens = (
                    max(0, min(position + 1, seq[batch]))
                    if 0 <= batch < len(seq)
                    else 0
                )
                valid_blocks = min(width, (tokens + PAGE_SIZE - 1) // PAGE_SIZE)
                valid_ids = indices[row] >= 0
                chosen = indices[row, valid_ids].long()
                self.assertTrue(bool((chosen < valid_blocks).all()))
                self.assertEqual(torch.unique(chosen).numel(), chosen.numel())
                torch.testing.assert_close(
                    values[row, valid_ids],
                    scores[row, chosen],
                    rtol=0,
                    atol=0,
                )
                self.assertTrue(bool(torch.isneginf(values[row, ~valid_ids]).all()))
                expected = (
                    scores[row, :valid_blocks].topk(min(valid_blocks, 128)).values
                )
                expected = expected[torch.isfinite(expected)]
                torch.testing.assert_close(
                    values[row, valid_ids].sort().values,
                    expected.sort().values,
                    rtol=0,
                    atol=0,
                )
            self.assertTrue(set(range(10)).issubset(indices[0].tolist()))

        first = (
            [0, 0, 1, -1, 2],
            [79998, 79998, 3000, 400, 4000],
            [80000, 5 * PAGE_SIZE, 4001],
        )
        second = (
            [0, 0, 1, 9, 2],
            [290000, 290000, -1, 400, 30000],
            [300000, 3000, 30001],
        )
        update_metadata(*first)
        select()
        check(*first)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            select()
        graph.replay()
        check(*first)
        update_metadata(*second)
        graph.replay()
        check(*second)

    def test_four_centroid_default_uses_msa_on_graph_replay(self):
        if not (
            torch.version.cuda
            and torch.version.cuda.startswith("13.")
            and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
        ):
            self.skipTest("MSA scores require CUDA 13 on SM100/SM103")
        import fmha_sm100

        from rtp_llm.models_py.modules.minimax_m3pro.quad_query_native import (
            quad_query_scores_out,
        )

        torch.manual_seed(71)
        pages, queries = 20, 3
        cache = torch.zeros(
            pages, PAGE_SIZE, INDEX_ENTRY_BYTES, device="cuda", dtype=torch.uint8
        )
        keys = torch.randn(pages * PAGE_SIZE, 128, device="cuda", dtype=torch.bfloat16)
        write_index_k(keys, torch.arange(len(keys), device="cuda"), cache)
        q, scales = quantize_index_q(
            torch.randn(queries, 4, 128, device="cuda", dtype=torch.bfloat16)
        )
        table = torch.arange(pages, device="cuda", dtype=torch.int32).repeat(queries, 1)
        ids = torch.arange(queries, device="cuda", dtype=torch.int32)
        positions = torch.full_like(ids, pages * PAGE_SIZE - 1)
        lengths = positions + 1
        inputs = q, scales, cache, table, ids, positions, lengths
        out = torch.empty((queries, 4, pages + 1), device="cuda")[..., :pages]
        expected = torch.empty_like(out)
        with patch.object(
            fmha_sm100, "sparse_main_scores", wraps=fmha_sm100.sparse_main_scores
        ) as score:
            self.assertIs(index_block_scores_out(*inputs, out), out)
            score.assert_called_once()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            index_block_scores_out(*inputs, out)
        positions[0] = 3
        table[1, 0] = -1
        out.fill_(float("nan"))
        graph.replay()
        quad_query_scores_out(
            *inputs,
            expected,
            query_group=1,
            blocks_per_program=8,
            num_warps=4,
            native_nvfp4=True,
        )
        self.assertTrue(torch.equal(out.view(torch.int32), expected.view(torch.int32)))

    def test_four_centroid_fallback_layout_and_fp32_scale_limit(self):
        pages = 3
        q = torch.zeros(2, 4, 64, dtype=torch.uint8, device="cuda")
        scales = torch.full((2, 4, 8), 0x38, dtype=torch.uint8, device="cuda")
        cache = torch.zeros(pages, 16, 72, dtype=torch.uint8, device="cuda")
        table = torch.arange(pages, device="cuda", dtype=torch.int32).repeat(2, 1)
        ids = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        lengths = torch.tensor([16, 48], device="cuda", dtype=torch.int32)
        inputs = q, scales, cache, table, ids, lengths - 1, lengths
        expected = torch.zeros((2, 4, pages), device="cuda")
        expected[0, :, 1:] = -float("inf")
        storage = torch.full((10, pages), 7.0, device="cuda")
        # Row starts, in pages: [0,2,4,6] and [3,5,7,9]. Rows 1 and 8 are padding.
        interleaved = storage.as_strided((2, 4, pages), (3 * pages, 2 * pages, 1))
        for out, scale in (
            (interleaved, 1.0),
            (torch.empty_like(expected), torch.finfo(torch.float32).max),
        ):
            with self.subTest(strides=out.stride(), scale=scale):
                out.fill_(float("nan"))
                self.assertIs(
                    index_block_scores_out(
                        *inputs,
                        out,
                        qk_scale=scale,
                        init_blocks=0,
                        local_blocks=0,
                    ),
                    out,
                )
                self.assertTrue(torch.equal(out, expected))
        self.assertTrue((storage[[1, 8]] == 7.0).all())

    def test_native_prefill_strided_and_contiguous_scores_match(self):
        if torch.cuda.get_device_capability() != (10, 3):
            self.skipTest("SM103 native FP4 required")
        device = "cuda"
        blocks = 1035  # Include a partial tile beyond the 1024th page.
        batch_ids = torch.tensor(
            [0] * 8 + [1, 2, 1, -1, 2, 0, 3, 1, 2], device=device, dtype=torch.int32
        )
        positions = torch.tensor(
            [16401, 16447, 16463, 47, 31, 16, 15, -1, 48, 64, 7, 48, 0, 12, 32, 63, 0],
            device=device,
            dtype=torch.int32,
        )
        lengths = torch.tensor(
            [blocks * PAGE_SIZE, 50, 0], device=device, dtype=torch.int32
        )
        pages = 4
        block_table = (
            torch.arange(blocks, device=device, dtype=torch.int32) % pages
        ).repeat(3, 1)
        block_table[0, 1] = -1
        block_table[0, 1024] = pages
        block_table[1, 0] = -1
        cache = torch.zeros(
            pages, PAGE_SIZE, INDEX_ENTRY_BYTES, dtype=torch.uint8, device=device
        )
        keys = torch.ones(pages * PAGE_SIZE, 128, dtype=torch.bfloat16, device=device)
        write_index_k(keys, torch.arange(keys.shape[0], device=device), cache)
        q_payload, q_scales = quantize_index_q(
            torch.ones(batch_ids.numel(), 4, 128, dtype=torch.bfloat16, device=device)
        )
        # Exercise the same score computation with and without row padding.
        baseline = torch.empty((batch_ids.numel(), blocks + 1), device=device)[
            :, :blocks
        ]
        candidate = torch.full((batch_ids.numel(), blocks), float("nan"), device=device)
        for scores in (baseline, candidate):
            index_block_scores_out(
                q_payload,
                q_scales,
                cache,
                block_table,
                batch_ids,
                positions,
                lengths,
                scores,
                native_prefill=True,
            )
        self.assertTrue(
            torch.equal(candidate.view(torch.int32), baseline.view(torch.int32))
        )
        self.assertTrue(torch.isneginf(candidate[[7, 9, 11, 12, 14, 16]]).all())
        self.assertEqual(candidate[0, 0].item(), torch.tensor(1e30).item())
        self.assertEqual(candidate[0, 1025].item(), torch.tensor(1e29).item())
        self.assertTrue(torch.isneginf(candidate[0, [1, 1024, 1034]]).all())
        if native_topk128_available():
            values = torch.empty((batch_ids.numel(), 128), device=device)
            expected_values = torch.empty_like(values)
            indices = torch.empty_like(values, dtype=torch.int32)
            expected_indices = torch.empty_like(indices)
            _rtp_llm_ops.topk_v3_k128(
                baseline.contiguous(), expected_indices, expected_values, blocks
            )
            _rtp_llm_ops.topk_v3_k128(candidate, indices, values, blocks)
            self.assertTrue(torch.equal(indices, expected_indices))
            self.assertTrue(torch.equal(values, expected_values))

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
