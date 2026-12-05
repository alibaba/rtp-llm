import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import (
    INDEXER_KV_TAG,
    INDEXER_STATE_TAG,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.draft_prefill_graph import (
    DraftPrefillGraphReplay,
    draft_graph_lanes,
    draft_graph_rows,
)


class DraftPrefillGraphTest(unittest.TestCase):
    def test_fixed_capacity_mapping_handles_padding_and_changed_lengths(self):
        for lengths, prefixes in (([1, 4, 0], [7, 127, 0]), ([3, 2, 1], [125, 5, 9])):
            cu = [0]
            for length in lengths:
                cu.append(cu[-1] + length)
            inputs = SimpleNamespace(
                input_lengths_device=torch.tensor(lengths, dtype=torch.int32),
                prefix_lengths_device=torch.tensor(prefixes, dtype=torch.int32),
                cu_seqlens_device=torch.tensor(cu, dtype=torch.int32),
            )
            sources, inverse, valid, positions, visible = draft_graph_rows(inputs, 12)
            packed = torch.arange(12)
            recovered = packed.index_select(0, sources).index_select(0, inverse)
            torch.testing.assert_close(recovered[valid], packed[: cu[-1]])
            expected_positions = [
                p + i for p, n in zip(prefixes, lengths) for i in range(n)
            ]
            self.assertEqual(positions[valid].tolist(), expected_positions)
            self.assertTrue(torch.all(visible[inputs.input_lengths_device == 0] == 0))

    def test_short_capacity_mapping_and_prewrite_bounds(self):
        for lanes in (1, 2, 3):
            lengths = [lanes, 1, 0]
            inputs = SimpleNamespace(
                input_lengths_device=torch.tensor(lengths, dtype=torch.int32),
                prefix_lengths_device=torch.tensor([127, 5, 0], dtype=torch.int32),
                cu_seqlens_device=torch.tensor(
                    [0, lanes, lanes + 1, lanes + 1], dtype=torch.int32
                ),
            )
            sources, inverse, valid, _, visible = draft_graph_rows(inputs, 3 * lanes)
            packed = torch.arange(3 * lanes)
            recovered = packed.index_select(0, sources).index_select(0, inverse)
            torch.testing.assert_close(recovered[valid], packed[: lanes + 1])
            self.assertEqual(visible.shape, (3, lanes))
        inputs.input_lengths_device = torch.zeros(0, dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "capacity"):
            draft_graph_lanes(inputs, 4)
        inputs.input_lengths_device = torch.ones(3, dtype=torch.int32)
        for bad in (0, 5, 15):
            with self.assertRaisesRegex(RuntimeError, "capacity"):
                draft_graph_lanes(inputs, bad)
        hook, groups, delegate = self._replay()
        hook.token_capacity = 6
        with self.assertRaisesRegex(RuntimeError, "capacity"):
            hook.prepare_cuda_graph(groups)
        delegate.prepare_cuda_graph.assert_not_called()

    def _replay(self, *, device="cpu"):
        lengths = torch.tensor([1, 4, 0], dtype=torch.int32)
        prefixes = torch.tensor([7, 127, 0], dtype=torch.int32)
        cu = torch.tensor([0, 1, 5, 5], dtype=torch.int32)
        positions = (
            torch.tensor(
                [7, 127, 128, 129, 130] + [0] * 7, device=device, dtype=torch.int32
            )
            .unsqueeze(1)
            .expand(-1, 3)
            .contiguous()
            .flatten()
        )
        tables = torch.tensor([[1, 2], [3, 4], [0, 0]], dtype=torch.int32)
        groups = {}
        for tag in ("full", INDEXER_KV_TAG, INDEXER_STATE_TAG):
            groups[tag] = SimpleNamespace(
                input_lengths=lengths,
                prefix_lengths=prefixes,
                cu_seqlens=cu,
                cu_seqlens_device=cu.to(device).clone(),
                input_lengths_device=lengths.to(device),
                prefix_lengths_device=prefixes.to(device),
                combo_position_ids=positions,
                kv_cache_kernel_block_id=tables.clone(),
                kv_cache_block_id_device=tables.to(device).clone(),
            )
        delegate = Mock()
        hook = DraftPrefillGraphReplay(
            {"full": delegate},
            [
                ("full", 12, 128, False),
                (INDEXER_KV_TAG, 12, 32, True),
                (INDEXER_STATE_TAG, 12, 128, False),
            ],
            3,
            12,
        )
        return hook, groups, delegate

    def test_replay_checks_all_pools_before_delegate(self):
        hook, groups, delegate = self._replay()
        self.assertNotIsInstance(hook, dict)
        hook.prepare_cuda_graph(groups)
        delegate.prepare_cuda_graph.assert_called_once_with(groups["full"])
        delegate.reset_mock()
        groups[INDEXER_KV_TAG].kv_cache_kernel_block_id[1, 0] = 0
        with self.assertRaisesRegex(RuntimeError, "unallocated"):
            hook.prepare_cuda_graph(groups)
        delegate.prepare_cuda_graph.assert_not_called()

    def test_replay_empties_reserved_dp_alignment_batch(self):
        hook, groups, delegate = self._replay()
        anchor = groups["full"]
        anchor.is_s_padded = True
        anchor.cu_kv_seqlens_device = anchor.cu_seqlens_device.clone()
        anchor.padding_offset = torch.zeros(12, dtype=torch.int32)
        for inputs in groups.values():
            inputs.kv_cache_kernel_block_id.zero_()
            inputs.kv_cache_block_id_device.zero_()

        hook.prepare_cuda_graph(groups)

        self.assertFalse(anchor.input_lengths_device.any())
        self.assertFalse(anchor.prefix_lengths_device.any())
        self.assertFalse(anchor.cu_seqlens_device.any())
        self.assertFalse(anchor.cu_kv_seqlens_device.any())
        self.assertFalse(anchor.combo_position_ids.any())
        for token_idx in range(12):
            tgt = token_idx + int(anchor.padding_offset[token_idx].item())
            self.assertEqual(tgt // 4, 3)
            self.assertEqual(tgt % 4, 0)
        delegate.prepare_cuda_graph.assert_called_once_with(anchor)

    def test_replay_resolves_state_pages_from_refreshed_kernel_table(self):
        hook, groups, delegate = self._replay()
        state = groups[INDEXER_STATE_TAG]
        physical = state.kv_cache_block_id_device
        expanded = physical[..., None] * 2 + torch.arange(2, dtype=torch.int32)
        state.kv_cache_kernel_block_id_device = torch.where(
            physical[..., None] > 0, expanded, 0
        ).flatten(1)
        state.kv_cache_block_id_device = None
        state.kv_cache_block_id = torch.zeros_like(physical)
        state.is_cuda_graph = True
        hook.state_cache = SimpleNamespace(
            get_seq_size_per_block=lambda tag: 256,
            get_kernel_seq_size_per_block=lambda tag: 128,
        )
        hook.bounds[-1] = (INDEXER_STATE_TAG, 12, 256, False)
        hook.prepare_cuda_graph(groups)
        delegate.prepare_cuda_graph.assert_called_once_with(groups["full"])
        delegate.reset_mock()
        state.kv_cache_kernel_block_id_device[1, :2].zero_()
        with self.assertRaisesRegex(RuntimeError, "raw-state pages"):
            hook.prepare_cuda_graph(groups)
        delegate.prepare_cuda_graph.assert_not_called()

    def test_replay_ignores_unused_host_cu_padding_tail(self):
        hook, groups, delegate = self._replay()
        groups["full"].cu_seqlens[-1] = 12
        hook.prepare_cuda_graph(groups)
        delegate.prepare_cuda_graph.assert_called_once()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA replay mirrors are required")
    def test_device_cu_validation_uses_existing_verdict_without_host_copy(self):
        hook, groups, delegate = self._replay(device="cuda")
        groups["full"].cu_seqlens[1] = 999  # Public host mirror can be stale.
        reads = []
        original_item, original_tolist = torch.Tensor.item, torch.Tensor.tolist

        def item(tensor, *args, **kwargs):
            if tensor.is_cuda:
                reads.append(1)
            return original_item(tensor, *args, **kwargs)

        def tolist(tensor, *args, **kwargs):
            self.assertFalse(tensor.is_cuda, "draft graph copied device CU to host")
            return original_tolist(tensor, *args, **kwargs)

        with (
            patch.object(torch.Tensor, "item", item),
            patch.object(torch.Tensor, "tolist", tolist),
        ):
            hook.prepare_cuda_graph(groups)
        self.assertEqual(len(reads), 1)
        delegate.prepare_cuda_graph.assert_called_once()
        delegate.reset_mock()
        groups["full"].cu_seqlens_device[1] = 999
        with self.assertRaisesRegex(RuntimeError, "cu_seqlens"):
            hook.prepare_cuda_graph(groups)
        delegate.prepare_cuda_graph.assert_not_called()

    def test_replay_canonicalizes_transported_media_positions_in_place(self):
        hook, groups, delegate = self._replay()
        anchor = groups["full"]
        storage = anchor.combo_position_ids.data_ptr()
        for prefixes in ([7, 127, 0], [5, 125, 0]):
            anchor.prefix_lengths.copy_(torch.tensor(prefixes, dtype=torch.int32))
            anchor.combo_position_ids.fill_(999)
            hook.prepare_cuda_graph(groups)
            expected = [prefixes[0], *range(prefixes[1], prefixes[1] + 4)] + [0] * 7
            torch.testing.assert_close(
                anchor.combo_position_ids,
                torch.tensor(expected, dtype=torch.int32).repeat_interleave(3),
            )
            self.assertEqual(anchor.combo_position_ids.data_ptr(), storage)
            delegate.prepare_cuda_graph.assert_called_once_with(anchor)
            delegate.reset_mock()

    def test_replay_rejects_state_pages_positions_and_length_changes(self):
        for defect in ("state", "position_capacity", "length", "cu"):
            with self.subTest(defect=defect):
                hook, groups, delegate = self._replay()
                anchor = groups["full"]
                if defect == "state":
                    groups[INDEXER_STATE_TAG].kv_cache_block_id_device[1, 1] = 12
                elif defect == "position_capacity":
                    anchor.combo_position_ids = anchor.combo_position_ids[:-1]
                elif defect == "length":
                    anchor.input_lengths[2] = 5
                else:
                    anchor.cu_seqlens_device[2] = 6
                with self.assertRaises(RuntimeError):
                    hook.prepare_cuda_graph(groups)
                delegate.prepare_cuda_graph.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA replay mirrors are required")
    def test_replay_uses_device_state_table_with_stale_host_table(self):
        hook, groups, delegate = self._replay(device="cuda")
        groups[INDEXER_STATE_TAG].kv_cache_block_id = torch.zeros(
            3, 2, dtype=torch.int32
        )
        hook.prepare_cuda_graph(groups)
        delegate.prepare_cuda_graph.assert_called_once()
        groups[INDEXER_STATE_TAG].kv_cache_block_id_device[1, 1] = 0
        with self.assertRaisesRegex(RuntimeError, "raw-state pages"):
            hook.prepare_cuda_graph(groups)

    def test_fused_rope_padding_sentinel_routes_live_and_tail_writes_without_corruption(
        self,
    ):
        from rtp_llm.models_py.modules.qwen4_exp.qsa.host_paged_reader import (
            suppress_live_writes,
        )
        from rtp_llm.ops import fused_rope_kvcache_op
        from rtp_llm.ops.fused_rope_kvcache_op import FusedRopeKVCachePrefillOpQKVOut

        page_size = 128
        lanes = 4
        bucket = 8
        graph_batch = 2

        def _cpu_block_array(block_ids):
            k = block_ids * 2
            v = block_ids * 2 + 1
            return torch.stack((k, v), dim=1).unsqueeze(1).contiguous()

        def _compute_sentinel_padding_offset(lengths):
            padding = [0] * bucket
            packed = 0
            for batch_idx, length in enumerate(lengths):
                offset = batch_idx * lanes - packed
                for j in range(length):
                    padding[packed + j] = offset
                packed += length
            sentinel_tgt = graph_batch * lanes
            for token_idx in range(packed, bucket):
                padding[token_idx] = sentinel_tgt - token_idx
            return torch.tensor(padding, dtype=torch.int32)

        def _make_attn_inputs(lengths, prefixes, block_table):
            cu = [0]
            cu_kv = [0]
            for length, prefix in zip(lengths, prefixes):
                cu.append(cu[-1] + length)
                cu_kv.append(cu_kv[-1] + prefix + length)
            return SimpleNamespace(
                kv_cache_kernel_block_id_device=block_table,
                padding_offset=_compute_sentinel_padding_offset(lengths),
                combo_position_ids=torch.zeros(bucket * 3, dtype=torch.int32),
                cu_seqlens_device=torch.tensor(cu, dtype=torch.int32),
                cu_kv_seqlens_device=torch.tensor(cu_kv, dtype=torch.int32),
                input_lengths=torch.tensor(lengths, dtype=torch.int32),
                prefix_lengths=torch.tensor(prefixes, dtype=torch.int32),
                prefix_lengths_device=torch.tensor(prefixes, dtype=torch.int32),
                sequence_lengths=torch.zeros(graph_batch, dtype=torch.int32),
                context_total_kv_length=cu_kv[-1],
                dtype="bf16",
                is_cuda_graph=True,
                is_prefill=True,
                is_target_verify=False,
                context_parallel_info=None,
            )

        attn_configs = SimpleNamespace(
            head_num=64,
            kv_head_num=4,
            size_per_head=256,
            kernel_tokens_per_block=page_size,
            max_seq_len=32768,
            use_logn_attn=False,
            rope_config=SimpleNamespace(style=0),
        )
        op = FusedRopeKVCachePrefillOpQKVOut(attn_configs)
        capture_table = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int32)
        capture_inputs = _make_attn_inputs([4, 4], [120, 250], capture_table)

        fake_kernel = SimpleNamespace(convert_offset_to_block_array=_cpu_block_array)
        with (
            patch.object(
                fused_rope_kvcache_op, "_get_fused_rope_kvcache", return_value=fake_kernel
            ),
            patch.object(
                fused_rope_kvcache_op, "get_scalar_type", return_value=torch.bfloat16
            ),
            patch.object(op, "_prepare_graph_rope_cache"),
        ):
            params = op.prepare_with_padding_sentinel(capture_inputs)
            cu_ptr = params.cu_seqlens.data_ptr()
            prefix_ptr = params.prefix_lengths_device.data_ptr()
            offset_ptr = params.kv_cache_offset.data_ptr()

            self.assertEqual(tuple(params.cu_seqlens.shape), (graph_batch + 2,))
            self.assertEqual(
                tuple(params.prefix_lengths_device.shape), (graph_batch + 1,)
            )
            self.assertEqual(
                tuple(params.kv_cache_offset.shape), (graph_batch + 1, 1, 2, 3)
            )
            self.assertEqual(int(params.prefix_lengths_device[graph_batch].item()), 0)
            self.assertTrue(torch.all(params.kv_cache_offset[graph_batch, :, 0, :] == 0))
            self.assertTrue(torch.all(params.kv_cache_offset[graph_batch, :, 1, :] == 1))

            # Replay sequence mirrors wm226: rows=2 tokens=5 followed by rows=2 tokens=3 and tokens=2,
            # including page-boundary prefix=127 with len=1 where page 1 is unallocated (block 0).
            replay_cases = (
                ([3, 2], [120, 250], torch.tensor([[3, 4, 0], [5, 6, 7]], dtype=torch.int32)),
                ([4, 1], [124, 127], torch.tensor([[8, 9, 0], [10, 0, 0]], dtype=torch.int32)),
                ([2, 1], [126, 255], torch.tensor([[11, 0, 0], [12, 13, 0]], dtype=torch.int32)),
                ([1, 2], [127, 126], torch.tensor([[14, 0, 0], [15, 0, 0]], dtype=torch.int32)),
                ([1, 1], [127, 255], torch.tensor([[16, 0, 0], [17, 18, 0]], dtype=torch.int32)),
            )
            for lengths, prefixes, table in replay_cases:
                with self.subTest(lengths=lengths, prefixes=prefixes):
                    replay_inputs = _make_attn_inputs(lengths, prefixes, table)
                    params.padding_offset.copy_(replay_inputs.padding_offset)
                    op.refresh_padding_sentinel_params(params, replay_inputs)

                    self.assertEqual(params.cu_seqlens.data_ptr(), cu_ptr)
                    self.assertEqual(params.prefix_lengths_device.data_ptr(), prefix_ptr)
                    self.assertEqual(params.kv_cache_offset.data_ptr(), offset_ptr)

                    batch_size = int(params.cu_seqlens.size(0)) - 1
                    self.assertEqual(batch_size, graph_batch + 1)
                    self.assertEqual(int(params.cu_seqlens[graph_batch + 1].item()), sum(lengths))
                    self.assertEqual(int(params.prefix_lengths_device[graph_batch].item()), 0)

                    # Simulate prefill_fused_rope_kvcache.cu for every blockIdx.x in 0..bucket-1.
                    live_slots = []
                    for b, (length, prefix) in enumerate(zip(lengths, prefixes)):
                        for j in range(length):
                            live_slots.append((b, j, prefix + j))

                    live_blocks = {
                        int(table[b, pos // page_size].item())
                        for b, _, pos in live_slots
                    }
                    self.assertNotIn(0, live_blocks)

                    for token_idx in range(bucket):
                        tgt = token_idx + int(params.padding_offset[token_idx].item())
                        batch_idx = tgt // params.max_seq_len
                        seq_idx = tgt % params.max_seq_len
                        self.assertGreaterEqual(batch_idx, 0)
                        self.assertLess(batch_idx, batch_size)
                        prefix_len = int(params.prefix_lengths_device[batch_idx].item())
                        dst_kv_seq_idx = seq_idx + prefix_len
                        page = dst_kv_seq_idx // page_size
                        self.assertLess(page, params.kv_cache_offset.shape[3])
                        k_off = int(params.kv_cache_offset[batch_idx, 0, 0, page].item())
                        v_off = int(params.kv_cache_offset[batch_idx, 0, 1, page].item())
                        if token_idx < len(live_slots):
                            exp_b, exp_j, exp_pos = live_slots[token_idx]
                            self.assertEqual((batch_idx, seq_idx, dst_kv_seq_idx), (exp_b, exp_j, exp_pos))
                            exp_blk = int(table[exp_b, exp_pos // page_size].item())
                            self.assertEqual((k_off, v_off), (exp_blk * 2, exp_blk * 2 + 1))
                        else:
                            self.assertEqual(batch_idx, graph_batch)
                            self.assertEqual((seq_idx, dst_kv_seq_idx), (0, 0))
                            self.assertEqual((k_off, v_off), (0, 1))

            # Verify HiSparse row-error masking preserves sentinel block-0 routing.
            row_errors = torch.tensor([0, 2], dtype=torch.int32)
            masked = suppress_live_writes(params.kv_cache_offset, row_errors)
            self.assertEqual(masked.shape, params.kv_cache_offset.shape)
            torch.testing.assert_close(masked[0], params.kv_cache_offset[0])
            self.assertTrue(torch.all(masked[1, :, 0, :] == 0))
            self.assertTrue(torch.all(masked[1, :, 1, :] == 1))
            self.assertTrue(torch.all(masked[graph_batch, :, 0, :] == 0))
            self.assertTrue(torch.all(masked[graph_batch, :, 1, :] == 1))


if __name__ == "__main__":
    unittest.main()
