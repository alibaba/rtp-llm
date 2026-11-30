import math
import unittest

import torch
import triton

from rtp_llm.models_py.kernels.cuda.qsa.indexer_paged_score import (
    qsa_paged_indexer_score,
)

_H, _D = 4, 128
_DEV = "cuda"


def _ref(q, w, pool, bt, ctx, bs):
    M, H = q.shape[:2]
    max_ctx = int(ctx.max())
    out = torch.full((M, max_ctx), float("-inf"), device=_DEV)
    for row in range(M):
        T = int(ctx.view(-1)[row])
        if T == 0:
            continue
        for t in range(T):
            bi = t // bs
            ei = t % bs
            if bi >= bt.shape[1]:
                continue
            pbt = int(bt[row // ctx.shape[1], bi])
            if pbt <= 0:
                continue
            k = pool[pbt * bs + ei].float()
            score = float(
                sum(
                    w[row, h].item()
                    * torch.nn.functional.relu(q[row, h].float() @ k).item()
                    for h in range(H)
                )
            )
            out[row, t] = score
    return out


class PagedScoreTest(unittest.TestCase):
    def test_new_request_geometry_reuses_compiled_kernel(self):
        def score(batch, queries, context, width, blocks):
            q = torch.ones(batch, queries, 1, _D, device=_DEV, dtype=torch.bfloat16)
            weights = torch.ones(batch * queries, 1, device=_DEV)
            pool = torch.ones(blocks * 32, _D, device=_DEV, dtype=torch.bfloat16)
            table = torch.ones(batch, width, device=_DEV, dtype=torch.int32)
            lengths = torch.full(
                (batch, queries), context, device=_DEV, dtype=torch.int32
            )
            return qsa_paged_indexer_score(
                q, weights, pool, table, lengths, block_size=32, max_ctx_len=context
            )

        score(1, 3, 97, 4, 5)
        compiles = []
        with triton.knobs.compilation.scope():
            triton.knobs.compilation.listener = (
                lambda *, cache_hit, **_: compiles.append(cache_hit)
            )
            for geometry in ((2, 5, 99, 5, 6), (3, 7, 103, 6, 7)):
                actual = score(*geometry)
                torch.testing.assert_close(
                    actual, torch.full_like(actual, float(_D)), rtol=0, atol=0
                )
        self.assertNotIn(False, compiles)

    def test_physical_block_beyond_signed_int32_element_offset(self):
        block = 2**19
        pool = torch.empty(((block + 1) * 32, _D), dtype=torch.bfloat16, device=_DEV)
        pool[-32:].fill_(1)
        q = torch.ones((1, 1, 1, _D), dtype=torch.bfloat16, device=_DEV)
        w = torch.ones((1, 1), dtype=torch.float32, device=_DEV)
        bt = torch.tensor([[block]], dtype=torch.int32, device=_DEV)
        ctx = torch.tensor([[32]], dtype=torch.int32, device=_DEV)
        result = qsa_paged_indexer_score(
            q, w, pool, bt, ctx, block_size=32, max_ctx_len=32
        )
        torch.testing.assert_close(
            result, torch.full((1, 32), float(_D), device=_DEV), rtol=0, atol=0
        )

    def test_graph_replay_reads_refreshed_block_table_and_length(self):
        q = torch.ones(1, 1, 1, _D, dtype=torch.bfloat16, device=_DEV)
        w = torch.ones(1, 1, dtype=torch.float32, device=_DEV)
        pool = torch.zeros(12, _D, dtype=torch.bfloat16, device=_DEV)
        pool[4:8].fill_(1)
        pool[8:12].fill_(2)
        bt = torch.tensor([[1]], dtype=torch.int32, device=_DEV)
        ctx = torch.tensor([[4]], dtype=torch.int32, device=_DEV)

        def score():
            return qsa_paged_indexer_score(
                q,
                w,
                pool,
                bt,
                ctx,
                block_size=4,
                max_ctx_len=4,
                validate_block_table=False,
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            score()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = score()
        bt.fill_(2)
        ctx.fill_(2)
        graph.replay()
        torch.testing.assert_close(replayed, score())
        self.assertEqual(float(replayed[0, 0]), 2.0 * _D)
        self.assertTrue(bool(torch.isneginf(replayed[0, 2:]).all()))

    def test_wide_graph_scores_only_live_tiles_and_refreshes_tail(self):
        batch, lanes, block_size, columns = 2, 4, 32, 32771
        rows = batch * lanes
        q = torch.ones(batch, lanes, _H, _D, dtype=torch.bfloat16, device=_DEV)
        weights = torch.tensor([-2.0, 0.5, 1.0, 0.25], device=_DEV).repeat(rows, 1)
        pool = torch.arange(8, device=_DEV, dtype=torch.bfloat16)
        pool = (
            pool[:, None, None].expand(-1, block_size, _D).reshape(-1, _D).contiguous()
        )
        table = (torch.arange(2 * 1024, device=_DEV) % 7 + 1).int().view(batch, 1024)
        lengths = torch.tensor(
            [[0, 1, 2048, 2176], [1793, 2559, 2688, 32771]],
            device=_DEV,
            dtype=torch.int32,
        )

        def score():
            return qsa_paged_indexer_score(
                q,
                weights,
                pool,
                table,
                lengths,
                block_size=block_size,
                max_ctx_len=columns,
                validate_block_table=False,
            )

        score()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = score()
        logical = torch.arange(columns, device=_DEV) // block_size
        for _ in range(2):
            graph.replay()
            physical = table[:, logical.clamp_max(table.shape[1] - 1)]
            valid = (logical < table.shape[1]) & (physical > 0) & (physical < 8)
            visible = torch.arange(columns, device=_DEV) < lengths[:, :, None]
            expected = (physical[:, None, :] * (-0.25 * _D)).masked_fill(
                ~(valid[:, None, :] & visible), -torch.inf
            )
            torch.testing.assert_close(
                actual, expected.reshape_as(actual), rtol=0, atol=0
            )
            lengths.copy_(lengths.flip((0, 1)))
            table[:, 1::4] = 0
            table[:, 2::4] = 8

    def test_negative_weight_is_applied_after_relu(self):
        # dot(q, k) is positive.  The expected negative contribution proves
        # the kernel implements weight * relu(dot), not relu(weight * dot).
        q = torch.ones(1, 1, 1, _D, dtype=torch.bfloat16, device=_DEV)
        w = torch.tensor([[-0.5]], dtype=torch.float32, device=_DEV)
        pool = torch.zeros(2, _D, dtype=torch.bfloat16, device=_DEV)
        pool[1].fill_(1)
        bt = torch.tensor([[1]], dtype=torch.int32, device=_DEV)
        ctx = torch.tensor([[1]], dtype=torch.int32, device=_DEV)

        got = qsa_paged_indexer_score(q, w, pool, bt, ctx, block_size=1, max_ctx_len=1)

        self.assertEqual(float(got[0, 0]), -0.5 * _D)

    def test_missing_and_unallocated_logical_blocks_are_negative_infinity(self):
        q = torch.ones(1, 1, 1, _D, dtype=torch.bfloat16, device=_DEV)
        w = torch.ones(1, 1, dtype=torch.float32, device=_DEV)
        pool = torch.ones(2, _D, dtype=torch.bfloat16, device=_DEV)
        # Logical block zero is unallocated; the context also extends past the
        # one-entry block table.  Neither region may become a selectable zero.
        bt = torch.zeros(1, 1, dtype=torch.int32, device=_DEV)
        ctx = torch.tensor([[2]], dtype=torch.int32, device=_DEV)

        got = qsa_paged_indexer_score(q, w, pool, bt, ctx, block_size=1, max_ctx_len=2)

        self.assertTrue(torch.isneginf(got).all())

    def test_out_of_range_physical_block_is_rejected(self):
        q = torch.ones(1, 1, 1, _D, dtype=torch.bfloat16, device=_DEV)
        w = torch.ones(1, 1, dtype=torch.float32, device=_DEV)
        pool = torch.ones(2, _D, dtype=torch.bfloat16, device=_DEV)
        # Pool capacity is physical IDs [0, 2); ID 2 would read out of bounds.
        bt = torch.tensor([[2]], dtype=torch.int32, device=_DEV)
        ctx = torch.tensor([[1]], dtype=torch.int32, device=_DEV)

        with self.assertRaisesRegex(ValueError, "outside kv_pool capacity"):
            qsa_paged_indexer_score(q, w, pool, bt, ctx, block_size=1, max_ctx_len=1)

        # The runtime validates required blocks before scoring.  Its fast path
        # must still prevent a bad ID from becoming an out-of-bounds pool read.
        logits = qsa_paged_indexer_score(
            q,
            w,
            pool,
            bt,
            ctx,
            block_size=1,
            max_ctx_len=1,
            validate_block_table=False,
        )
        self.assertTrue(torch.isneginf(logits).all())

    def test_matches_torch_reference(self):
        torch.manual_seed(0)
        B, next_n = 3, 1
        bs = 64
        mblk = 16
        q = (torch.randn(B, next_n, _H, _D, device=_DEV) * 0.3).to(torch.bfloat16)
        w = torch.full((B * next_n, _H), 1.0 / math.sqrt(_D), device=_DEV)
        pool = (torch.randn(mblk * bs, _D, device=_DEV) * 0.3).to(torch.bfloat16)
        ctx = torch.randint(1, bs, (B, next_n), dtype=torch.int32, device=_DEV)
        bt = torch.zeros(B, mblk, dtype=torch.int32, device=_DEV)
        bt[:, 0] = 1  # block_id>0 valid; 0=sentinel

        paged = qsa_paged_indexer_score(
            q,
            w,
            pool,
            bt,
            ctx,
            block_size=bs,
            max_ctx_len=int(ctx.max()),
        )
        fast = qsa_paged_indexer_score(
            q,
            w,
            pool,
            bt,
            ctx,
            block_size=bs,
            max_ctx_len=int(ctx.max()),
            validate_block_table=False,
        )
        ref = _ref(q.reshape(-1, _H, _D), w, pool, bt, ctx, bs)
        torch.testing.assert_close(paged, ref, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(fast, paged)

    def test_next_n_rows_reuse_their_batch_block_table(self):
        torch.manual_seed(1)
        B, next_n = 2, 3
        bs = 4
        q = (torch.randn(B, next_n, _H, _D, device=_DEV) * 0.3).to(torch.bfloat16)
        w = torch.full((B * next_n, _H), 1.0 / math.sqrt(_D), device=_DEV)
        pool = (torch.randn(5 * bs, _D, device=_DEV) * 0.3).to(torch.bfloat16)
        # All tokens of one batch share its logical-to-physical block mapping.
        bt = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32, device=_DEV)
        ctx = torch.tensor([[1, 5, 8], [2, 6, 7]], dtype=torch.int32, device=_DEV)

        paged = qsa_paged_indexer_score(
            q, w, pool, bt, ctx, block_size=bs, max_ctx_len=8
        )
        ref = _ref(q.reshape(-1, _H, _D), w, pool, bt, ctx, bs)

        torch.testing.assert_close(paged, ref, atol=1e-3, rtol=1e-3)

    def test_long_context_scores_follow_physical_blocks_and_mask_lengths(self):
        B, bs, mcl = 4, 64, 4096
        blocks = mcl // bs
        gains = torch.arange(1, B + 1, device=_DEV)
        q = torch.ones(B, 1, _H, _D, device=_DEV, dtype=torch.bfloat16)
        q *= gains[:, None, None, None]
        w = torch.full((B, _H), 1.0 / _H, device=_DEV)
        # Each physical block has a known constant key. Different batch rows
        # traverse different permutations of those blocks.
        pool = (
            torch.arange(blocks + 1, device=_DEV, dtype=torch.bfloat16)
            .view(-1, 1, 1)
            .expand(-1, bs, _D)
            .reshape(-1, _D)
            .contiguous()
        )
        bt = (
            (
                torch.arange(blocks, device=_DEV)
                + 17 * torch.arange(B, device=_DEV)[:, None]
            )
            % blocks
            + 1
        ).to(torch.int32)
        ctx = torch.tensor(
            [[4096], [4095], [2049], [0]], dtype=torch.int32, device=_DEV
        )
        logits = qsa_paged_indexer_score(
            q,
            w,
            pool,
            bt,
            ctx,
            block_size=bs,
            max_ctx_len=mcl,
        )
        expected = bt.repeat_interleave(bs, dim=1).float() * (_D * gains[:, None])
        expected.masked_fill_(torch.arange(mcl, device=_DEV) >= ctx, float("-inf"))
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
