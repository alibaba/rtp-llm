"""CPU contract tests for the mean-pool indexer compression writer.

Verifies that the pooled keys produced by :func:`compress_prefill` match the
reference ``Qwen4ExpQSAIndexer.pooled_block_keys_all`` and expose the bf16 layout
consumed by the production paged scorer.
"""

import unittest
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.base.common.zero_centered_rms_norm import (
    exact_head_rms_norm,
)
from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer import (
    Qwen4ExpQSAIndexer,
    apply_partial_rope,
)
from rtp_llm.models_py.modules.qwen4_exp.qsa.indexer_compressor import (
    AlignedPrefillWritePlan,
    _write_indexer_cache_vectorized,
    build_aligned_prefill_write_layout,
    restore_indexer_cache,
    write_aligned_prefill_cache,
    write_indexer_cache,
)

_H = 4
_D = 128
_HIDDEN = 32
_RATIO = 4
_BUDGET = 32
_EPS = 1e-6


def compress_prefill(
    hidden_states: torch.Tensor,  # [B, T, D]
    qk_proj: torch.Tensor,  # [(n_heads+1)*head_dim, D]
    k_norm_gamma: torch.Tensor,  # [head_dim]
    cos: torch.Tensor,  # [B, T, rotary_dim] (full-range)
    sin: torch.Tensor,  # [B, T, rotary_dim]
    *,
    ratio: int,
    head_dim: int,
    norm_eps: float = 1e-6,
) -> dict:
    """Full prefill compression returning the compressed pool entries + raw keys.

    This is the **flat-buffer form**: instead of writing to framework-managed paged
    pools, it returns tensors that let the caller (or a test) verify the compressed
    content by placing it in a pool buffer.

    Returns a dict::

        raw_keys      [B, T, D] fp32
        pooled_k      [B, nb, D] bf16          (one per **complete** block)
        block_starts  [B, nb] int64            first token index of each block
        num_blocks    [B] int64                how many complete blocks per batch

    The caller can copy ``pooled_k[i, b]`` directly into the bf16 view of the
    ``indexer_kv`` pool at slot ``i * num_blocks + b``.
    """
    B, T, _ = hidden_states.shape
    device = hidden_states.device
    n_heads = qk_proj.shape[0] // head_dim - 1
    qk = hidden_states @ qk_proj.T
    _, raw_k = qk.split([n_heads * head_dim, head_dim], dim=-1)
    raw_keys = raw_k.float()  # [B, T, D] fp32

    num_blocks_full = T // ratio
    # Truncate raw_keys to the token positions that form complete blocks.
    grouped = raw_keys[:, : num_blocks_full * ratio]  # [B, nb*ratio, D]
    grouped = grouped.unflatten(1, (num_blocks_full, ratio))  # [B, nb, ratio, D]
    # Mean in fp32 (upstream orders the summation the same way).
    pooled = grouped.mean(dim=2).to(raw_k.dtype)  # [B, nb, D]

    # Apply k_layernorm (with +1) and partial RoPE at each block's first position.
    pooled = exact_head_rms_norm(pooled, k_norm_gamma[None, None, :], norm_eps)
    block_starts = torch.arange(num_blocks_full, device=device) * ratio  # [nb]
    pooled_rotated = apply_partial_rope(
        pooled,
        cos[:, block_starts],
        sin[:, block_starts],
    )
    pooled_k = pooled_rotated.to(torch.bfloat16).contiguous()

    return {
        "raw_keys": raw_keys,
        "pooled_k": pooled_k,
        "block_starts": block_starts.expand(B, -1),
        "num_blocks": torch.full(
            (B,), num_blocks_full, dtype=torch.long, device=device
        ),
    }


def _build_indexer(device="cpu"):
    return Qwen4ExpQSAIndexer(
        qk_proj=torch.randn((_H + 1) * _D, _HIDDEN, device=device) * 0.05,
        q_norm_gamma=torch.rand(_D, device=device),
        k_norm_gamma=torch.rand(_D, device=device),
        n_heads=_H,
        kv_heads=1,
        head_dim=_D,
        token_budget=_BUDGET,
        compress_ratio=_RATIO,
        norm_eps=_EPS,
    )


class IndexerCompressorTest(unittest.TestCase):
    def test_pooled_keys_match_reference_block_by_block(self):
        torch.manual_seed(42)
        seq_len = 48
        dev = "cpu"

        indexer = _build_indexer(dev)
        hidden = torch.randn(2, seq_len, _HIDDEN, device=dev)
        angles = torch.rand(2, seq_len, _D // 2, device=dev) * 6.28
        cos = angles.cos().repeat_interleave(2, dim=-1)
        sin = angles.sin().repeat_interleave(2, dim=-1)

        ref_q, ref_raw = indexer.project(hidden)
        ref_pooled = indexer.pooled_block_keys_all(ref_raw, cos, sin)

        result = compress_prefill(
            hidden,
            indexer.qk_proj,
            indexer.k_norm_gamma,
            cos,
            sin,
            ratio=_RATIO,
            head_dim=_D,
            norm_eps=_EPS,
        )
        our_pooled = result["pooled_k"]

        self.assertEqual(our_pooled.dtype, torch.bfloat16)
        self.assertNotIn("pooled_scale", result)
        torch.testing.assert_close(
            our_pooled,
            ref_pooled.to(torch.bfloat16),
            atol=0,
            rtol=0,
            msg="pooled keys differ from reference",
        )

    def test_ragged_lengths(self):
        dev = "cpu"
        indexer = _build_indexer(dev)

        for T in (1, 3, 4, 5, 7):
            hidden = torch.randn(1, T, _HIDDEN, device=dev)
            angles = torch.rand(1, T, _D // 2, device=dev) * 6.28
            cos = angles.cos().repeat_interleave(2, dim=-1)
            sin = angles.sin().repeat_interleave(2, dim=-1)

            ref_q, ref_raw = indexer.project(hidden)
            ref_pooled = indexer.pooled_block_keys_all(ref_raw, cos, sin)

            result = compress_prefill(
                hidden,
                indexer.qk_proj,
                indexer.k_norm_gamma,
                cos,
                sin,
                ratio=_RATIO,
                head_dim=_D,
                norm_eps=_EPS,
            )
            nb = result["pooled_k"].shape[1]
            if nb > 0:
                torch.testing.assert_close(
                    result["pooled_k"],
                    ref_pooled.to(torch.bfloat16),
                    atol=0,
                    rtol=0,
                    msg=f"T={T} pooled keys mismatch",
                )
            self.assertEqual(ref_pooled.shape[1], nb)


class IndexerCacheWriterTest(unittest.TestCase):
    D = 8
    RATIO = 4
    KV_TOKENS_PER_BLOCK = 8
    STATE_TOKENS_PER_BLOCK = 8
    RING_ENTRIES = 8

    def setUp(self):
        torch.manual_seed(7)
        self.gamma = torch.rand(self.D)
        angles = torch.arange(32, dtype=torch.float32)[:, None] * torch.tensor(
            [[0.03, 0.05]]
        )
        self.cos = angles.cos().repeat_interleave(2, dim=-1)
        self.sin = angles.sin().repeat_interleave(2, dim=-1)

    def _pools(self, kv_blocks=7, state_blocks=8):
        kv_pool = torch.zeros(
            kv_blocks,
            self.KV_TOKENS_PER_BLOCK // self.RATIO,
            self.D,
            dtype=torch.bfloat16,
        )
        state_pool = torch.zeros(
            state_blocks, self.RING_ENTRIES, self.D, dtype=torch.float32
        )
        return kv_pool, state_pool

    def _expected(self, raw_keys, block_start):
        pooled = raw_keys.float().mean(dim=0).to(raw_keys.dtype)
        pooled = exact_head_rms_norm(pooled, self.gamma, _EPS)
        return apply_partial_rope(
            pooled, self.cos[block_start], self.sin[block_start]
        ).to(torch.bfloat16)

    def _write(
        self,
        raw_keys,
        cu_seqlens,
        start_positions,
        kv_pool,
        kv_block_table,
        state_pool,
        state_block_table,
        **kwargs,
    ):
        return write_indexer_cache(
            raw_keys,
            torch.tensor(cu_seqlens, dtype=torch.int32),
            torch.tensor(start_positions, dtype=torch.int64),
            self.cos,
            self.sin,
            self.gamma,
            kv_pool,
            torch.tensor(kv_block_table, dtype=torch.int32),
            state_pool,
            torch.tensor(state_block_table, dtype=torch.int32),
            ratio=self.RATIO,
            kv_tokens_per_block=self.KV_TOKENS_PER_BLOCK,
            state_tokens_per_block=self.STATE_TOKENS_PER_BLOCK,
            norm_eps=_EPS,
            **kwargs,
        )

    def test_ragged_batch_uses_each_requests_own_physical_blocks(self):
        first = torch.randn(5, self.D, dtype=torch.bfloat16)
        second = torch.randn(8, self.D, dtype=torch.bfloat16)
        raw = torch.cat([first, second])
        kv_pool, state_pool = self._pools()

        result = self._write(
            raw,
            [0, 5, 13],
            [0, 0],
            kv_pool,
            [[3, 5], [1, 4]],
            state_pool,
            [[6], [2]],
        )

        self.assertEqual(result["num_kv_writes"], 3)
        torch.testing.assert_close(kv_pool[3, 0], self._expected(first[:4], 0))
        torch.testing.assert_close(kv_pool[1, 0], self._expected(second[:4], 0))
        torch.testing.assert_close(kv_pool[1, 1], self._expected(second[4:8], 4))
        self.assertEqual(int(result["kv_slots"][3]), 6)
        self.assertEqual(int(result["kv_slots"][8]), 2)
        self.assertEqual(int(result["kv_slots"][12]), 3)
        torch.testing.assert_close(state_pool[6, 4], first[4].float())
        torch.testing.assert_close(state_pool[2, 7], second[7].float())

    def test_vectorized_writer_matches_reference_for_ragged_prefill(self):
        first = torch.randn(5, self.D, dtype=torch.bfloat16)
        second = torch.randn(8, self.D, dtype=torch.bfloat16)
        raw = torch.cat([first, second])
        reference_kv, reference_state = self._pools()
        vector_kv, vector_state = self._pools()
        cu = torch.tensor([0, 5, 13], dtype=torch.int32)
        starts = torch.tensor([0, 0], dtype=torch.int64)
        kv_table = torch.tensor([[3, 5], [1, 4]], dtype=torch.int32)
        state_table = torch.tensor([[6], [2]], dtype=torch.int32)
        positions = torch.cat([torch.arange(5), torch.arange(8)])
        block_starts = positions - positions.remainder(self.RATIO)
        token_rope_cos = self.cos.index_select(0, block_starts)
        token_rope_sin = self.sin.index_select(0, block_starts)

        reference = write_indexer_cache(
            raw,
            cu,
            starts,
            self.cos,
            self.sin,
            self.gamma,
            reference_kv,
            kv_table,
            reference_state,
            state_table,
            ratio=self.RATIO,
            kv_tokens_per_block=self.KV_TOKENS_PER_BLOCK,
            state_tokens_per_block=self.STATE_TOKENS_PER_BLOCK,
            norm_eps=_EPS,
            capture_undo=True,
        )
        vectorized = _write_indexer_cache_vectorized(
            raw,
            cu,
            starts,
            token_rope_cos,
            token_rope_sin,
            self.gamma,
            vector_kv,
            kv_table,
            vector_state,
            state_table,
            ratio=self.RATIO,
            kv_tokens_per_block=self.KV_TOKENS_PER_BLOCK,
            state_tokens_per_block=self.STATE_TOKENS_PER_BLOCK,
            norm_eps=_EPS,
            invalid_block_policy="raise",
            capture_undo=True,
            rope_is_token_aligned=True,
        )

        torch.testing.assert_close(vector_kv, reference_kv)
        torch.testing.assert_close(vector_state, reference_state)
        for key in ("state_slots", "kv_slots", "completed"):
            self.assertTrue(torch.equal(vectorized[key], reference[key]))
        self.assertEqual(vectorized["num_state_writes"], reference["num_state_writes"])
        self.assertEqual(vectorized["num_kv_writes"], reference["num_kv_writes"])

        restore_indexer_cache(vectorized["undo"])
        self.assertEqual(int(torch.count_nonzero(vector_kv)), 0)
        self.assertEqual(int(torch.count_nonzero(vector_state)), 0)

    def test_decode_completes_a_prefill_tail_from_the_state_ring(self):
        block = torch.randn(self.RATIO, self.D, dtype=torch.bfloat16)
        kv_pool, state_pool = self._pools()
        kv_table = [[4]]
        state_table = [[2]]

        prefill = self._write(
            block[:3],
            [0, 3],
            [0],
            kv_pool,
            kv_table,
            state_pool,
            state_table,
        )
        self.assertEqual(prefill["num_kv_writes"], 0)

        decode = self._write(
            block[3:],
            [0, 1],
            [3],
            kv_pool,
            kv_table,
            state_pool,
            state_table,
        )
        self.assertEqual(decode["num_kv_writes"], 1)
        self.assertEqual(int(decode["kv_slots"][0]), 8)
        torch.testing.assert_close(kv_pool[4, 0], self._expected(block, 0))

    def test_aligned_suffix_without_a_complete_group_only_writes_state(self):
        raw = torch.randn(4, self.D, dtype=torch.bfloat16)
        kv_pool, state_pool = self._pools()
        kv_pool.fill_(1)
        state_pool.fill_(2)
        before_kv, before_state = kv_pool.clone(), state_pool.clone()
        expected_kv, expected_state = before_kv.clone(), before_state.clone()
        self._write(
            raw,
            [0, 1, 4],
            [8, 16],
            expected_kv,
            [[1, 2, 0], [3, 4, 5]],
            expected_state,
            [[1, 4, 0], [2, 3, 6]],
        )
        layout = build_aligned_prefill_write_layout(
            [1, 3],
            [8, 16],
            page_size=8,
            ratio=self.RATIO,
            ring_entries=self.RING_ENTRIES,
            device=raw.device,
        )
        plan = AlignedPrefillWritePlan(
            layout,
            torch.tensor([4, 6], dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
        )
        undo = write_aligned_prefill_cache(
            raw,
            self.cos,
            self.sin,
            self.gamma,
            kv_pool,
            state_pool,
            plan,
            ratio=self.RATIO,
            norm_eps=_EPS,
        )
        self.assertEqual(undo.kv_slots.numel(), 0)
        torch.testing.assert_close(kv_pool, expected_kv, rtol=0, atol=0)
        torch.testing.assert_close(state_pool, expected_state, rtol=0, atol=0)
        self.assertFalse(torch.equal(state_pool, before_state))
        restore_indexer_cache(undo)
        torch.testing.assert_close(kv_pool, before_kv, rtol=0, atol=0)
        torch.testing.assert_close(state_pool, before_state, rtol=0, atol=0)

    def test_ragged_prefix_pads_validated_pages_without_building_write_slots(self):
        layout = build_aligned_prefill_write_layout(
            [129, 3, 257],
            [128, 0, 256],
            page_size=128,
            ratio=4,
            ring_entries=8,
            device=torch.device("cpu"),
        )
        plan = AlignedPrefillWritePlan(
            layout,
            state_blocks=torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32),
            kv_blocks=torch.tensor([7, 8, 9], dtype=torch.int32),
        )

        kv, state = plan.padded_block_tables()

        self.assertEqual(kv.tolist(), [[7, 0, 0], [0, 0, 0], [8, 9, 0]])
        self.assertEqual(state.tolist(), [[1, 2, 0], [3, 0, 0], [4, 5, 6]])
        self.assertNotIn("write_indices", vars(layout))

    def test_vectorized_prewrite_errors_preserve_both_pools(self):
        raw = torch.randn(8, self.D, dtype=torch.bfloat16)
        kv_pool, state_pool = self._pools()
        state_table = torch.tensor([[0], [state_pool.shape[0]]], dtype=torch.int32)

        def write(policy="raise", collect_stats=True):
            return _write_indexer_cache_vectorized(
                raw,
                torch.tensor([0, 4, 8], dtype=torch.int32),
                torch.zeros(2, dtype=torch.int64),
                self.cos,
                self.sin,
                self.gamma,
                kv_pool,
                torch.tensor([[1], [2]], dtype=torch.int32),
                state_pool,
                state_table,
                ratio=self.RATIO,
                kv_tokens_per_block=self.KV_TOKENS_PER_BLOCK,
                state_tokens_per_block=self.STATE_TOKENS_PER_BLOCK,
                norm_eps=_EPS,
                invalid_block_policy=policy,
                capture_undo=True,
                rope_is_token_aligned=False,
                collect_stats=collect_stats,
            )

        for policy in ("raise", "skip"):
            with self.subTest(policy=policy):
                with self.assertRaisesRegex(IndexError, "indexer_state physical block"):
                    write(policy)
        state_table[1, 0] = 3
        with self.assertRaisesRegex(ValueError, "indexer_state.*unallocated"):
            write()
        state_table[0, 0] = 2
        with patch.object(
            torch.Tensor, "sum", side_effect=RuntimeError("stats failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "stats failed"):
                write()
        self.assertEqual(int(torch.count_nonzero(kv_pool)), 0)
        self.assertEqual(int(torch.count_nonzero(state_pool)), 0)
        result = write(collect_stats=False)
        self.assertNotIn("num_state_writes", result)
        restore_indexer_cache(result["undo"])

    def test_second_logical_block_obeys_noncontiguous_block_tables(self):
        raw = torch.randn(4, self.D, dtype=torch.bfloat16)
        kv_pool, state_pool = self._pools()

        result = self._write(
            raw,
            [0, 4],
            [8],
            kv_pool,
            [[2, 5]],
            state_pool,
            [[3, 4]],
        )

        self.assertEqual(int(result["kv_slots"][-1]), 10)
        torch.testing.assert_close(kv_pool[5, 0], self._expected(raw, 8))
        torch.testing.assert_close(state_pool[4, 3], raw[3].float())
        self.assertEqual(int(torch.count_nonzero(kv_pool[2])), 0)

    def test_state_logical_block_past_table_fails_before_either_pool_is_written(self):
        raw = torch.randn(4, self.D, dtype=torch.bfloat16)
        kv_pool, state_pool = self._pools()
        kv_pool.random_(-3, 3)
        state_pool.normal_()
        kv_before = kv_pool.clone()
        state_before = state_pool.clone()

        with self.assertRaisesRegex(ValueError, "outside block_table width"):
            self._write(
                raw,
                [0, 4],
                [8],
                kv_pool,
                [[2, 5]],
                state_pool,
                [[3]],
            )

        self.assertTrue(torch.equal(kv_pool, kv_before))
        self.assertTrue(torch.equal(state_pool, state_before))

    def test_invalid_blocks_raise_before_mutation_or_explicitly_skip(self):
        raw = torch.randn(4, self.D, dtype=torch.bfloat16)
        kv_pool, state_pool = self._pools()

        with self.assertRaisesRegex(ValueError, "block_id must be > 0"):
            self._write(
                raw,
                [0, 4],
                [0],
                kv_pool,
                [[1]],
                state_pool,
                [[0]],
            )
        self.assertEqual(int(torch.count_nonzero(kv_pool)), 0)
        self.assertEqual(int(torch.count_nonzero(state_pool)), 0)

        skipped = self._write(
            raw,
            [0, 4],
            [0],
            kv_pool,
            [[0]],
            state_pool,
            [[0]],
            invalid_block_policy="skip",
        )
        self.assertEqual(skipped["num_state_writes"], 0)
        self.assertEqual(skipped["num_kv_writes"], 0)
        self.assertTrue(skipped["completed"][-1])
        self.assertTrue((skipped["state_slots"] == -1).all())
        self.assertTrue((skipped["kv_slots"] == -1).all())

    def test_padding_rows_preserve_reserved_pages_and_match_live_only_writes(self):
        for writer in (write_indexer_cache, _write_indexer_cache_vectorized):
            for padding_length in (1, 4, 9):
                with self.subTest(writer=writer.__name__, length=padding_length):
                    raw = torch.randn(5 + padding_length, self.D, dtype=torch.bfloat16)
                    kv, state = self._pools()
                    kv.random_(-3, 3)
                    state.normal_()
                    before = kv.clone(), state.clone()
                    expected_kv, expected_state = kv.clone(), state.clone()
                    self._write(
                        raw[:5],
                        [0, 5],
                        [0],
                        expected_kv,
                        [[3, 5]],
                        expected_state,
                        [[6, 7]],
                    )
                    result = writer(
                        raw,
                        torch.tensor([0, 5, raw.shape[0]], dtype=torch.int32),
                        torch.zeros(2, dtype=torch.int64),
                        self.cos,
                        self.sin,
                        self.gamma,
                        kv,
                        torch.tensor([[3, 5], [0, 0]], dtype=torch.int32),
                        state,
                        torch.tensor([[6, 7], [0, 0]], dtype=torch.int32),
                        ratio=self.RATIO,
                        kv_tokens_per_block=self.KV_TOKENS_PER_BLOCK,
                        state_tokens_per_block=self.STATE_TOKENS_PER_BLOCK,
                        norm_eps=_EPS,
                        capture_undo=True,
                        rope_is_token_aligned=False,
                        invalid_block_policy="raise",
                        is_s_padded=True,
                    )
                    torch.testing.assert_close(kv, expected_kv, rtol=0, atol=0)
                    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
                    self.assertTrue(bool((result["state_slots"][5:] == -1).all()))
                    self.assertTrue(bool((result["kv_slots"][5:] == -1).all()))
                    self.assertFalse(bool(result["completed"][5:].any()))
                    restore_indexer_cache(result["undo"])
                    torch.testing.assert_close(kv, before[0], rtol=0, atol=0)
                    torch.testing.assert_close(state, before[1], rtol=0, atol=0)

    def test_padding_does_not_hide_partially_missing_or_out_of_range_live_pages(self):
        for writer in (write_indexer_cache, _write_indexer_cache_vectorized):
            for bad_kv, bad_state in (
                ([0, 0], [0, 0]),
                ([0, 1], [0, 0]),
                ([1, 0], [0, 0]),
                ([0, 0], [1, 0]),
                ([1, 0], [1, 0]),
                ([7, 1], [1, 2]),
                ([1, 2], [8, 1]),
                ([-1, 0], [-1, 0]),
            ):
                padded = any(bad_kv) or any(bad_state)
                with self.subTest(writer=writer.__name__, kv=bad_kv, state=bad_state):
                    kv, state = self._pools()
                    before = kv.clone(), state.clone()
                    with self.assertRaises((ValueError, IndexError)):
                        writer(
                            torch.randn(13, self.D, dtype=torch.bfloat16),
                            torch.tensor([0, 4, 13], dtype=torch.int32),
                            torch.zeros(2, dtype=torch.int64),
                            self.cos,
                            self.sin,
                            self.gamma,
                            kv,
                            torch.tensor([[3, 5], bad_kv], dtype=torch.int32),
                            state,
                            torch.tensor([[6, 7], bad_state], dtype=torch.int32),
                            ratio=self.RATIO,
                            kv_tokens_per_block=self.KV_TOKENS_PER_BLOCK,
                            state_tokens_per_block=self.STATE_TOKENS_PER_BLOCK,
                            norm_eps=_EPS,
                            capture_undo=True,
                            rope_is_token_aligned=False,
                            invalid_block_policy="raise",
                            is_s_padded=bool(padded),
                        )
                    torch.testing.assert_close(kv, before[0], rtol=0, atol=0)
                    torch.testing.assert_close(state, before[1], rtol=0, atol=0)

    def test_capture_undo_deduplicates_wrapped_destinations_and_restores(self):
        raw = torch.randn(12, self.D, dtype=torch.bfloat16)
        kv_pool, state_pool = self._pools()
        kv_pool.random_(-3, 3)
        state_pool.normal_()
        kv_before = kv_pool.clone()
        state_before = state_pool.clone()

        result = self._write(
            raw,
            [0, 12],
            [0],
            kv_pool,
            [[4, 4]],
            state_pool,
            [[2, 2]],
            capture_undo=True,
        )

        undo = result["undo"]
        self.assertEqual(int(undo.state_slots.numel()), self.RING_ENTRIES)
        self.assertEqual(int(undo.kv_slots.numel()), 2)
        self.assertFalse(torch.equal(kv_pool, kv_before))
        self.assertFalse(torch.equal(state_pool, state_before))
        restore_indexer_cache(undo)
        self.assertTrue(torch.equal(kv_pool, kv_before))
        self.assertTrue(torch.equal(state_pool, state_before))


if __name__ == "__main__":
    unittest.main()
