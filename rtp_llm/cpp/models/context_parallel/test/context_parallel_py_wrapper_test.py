import unittest

import torch

from rtp_llm.cpp.models.context_parallel.test import (
    libth_context_parallel_py_wrapper_test as cp_test,
)


class TestContextParallelProcessor(unittest.TestCase):
    def __init__(self, methodName: str = "runTest") -> None:
        super().__init__(methodName)
        self.fake_input_tokens = [
            45231,
            12089,
            58934,
            2341,
            61234,
            9876,
            34567,
            51234,
            8901,
            43210,
            15678,
            29345,
            48901,
            5234,
            62345,
            18765,
            38901,
            54321,
            7890,
            41234,
            26789,
            52345,
            13456,
            39012,
            55678,
            4567,
            47890,
            21345,
            59012,
            11234,
            35678,
            49012,
        ]

    def test_capture_restore_collective_order(self):
        if torch.version.cuda is None:
            self.skipTest("prefill CP requires CUDA")

        def unexpected(*args):
            self.fail("unexpected collective")

        def gather(recv, mode, send, inplace):
            self.assertEqual((mode, inplace), (0, False))  # TP, explicit send
            calls.append("gather")
            if fail_gather:
                raise RuntimeError("injected collective failure")
            recv[0].copy_(torch.cat([send[0], send[0] + 10]))

        cp_test.register_comm_ops(unexpected, unexpected, gather, unexpected, unexpected)
        self.addCleanup(cp_test.clear_comm_ops)
        args = torch.tensor([[3]]), torch.tensor([1, 0]), torch.tensor([1, 1])
        fail_gather = False
        for votes, expected_calls, expected_rows in (
            (None, ["gather"], 2),  # ordinary CP: no votes
            ([False], ["vote"], 0),
            ([True, False], ["vote", "gather", "vote"], 0),
            ([True, True], ["vote", "gather", "vote"], 2),
        ):
            with self.subTest(votes=votes):
                calls = []
                decisions = iter(votes or ())

                def vote():
                    calls.append("vote")
                    return next(decisions)

                rows, hidden = cp_test.capture_restore(*args, vote if votes is not None else None)
                self.assertEqual(calls, expected_calls)
                self.assertEqual(rows, expected_rows)
                if rows:
                    self.assertEqual(hidden.tolist(), [[13], [3]])

        fail_gather = True
        calls = []
        decisions = iter([True])
        with self.assertRaisesRegex(RuntimeError, "injected collective failure"):
            cp_test.capture_restore(*args, vote)
        self.assertEqual(calls, ["vote", "gather"])

    def test_basic_split(self):
        """Test basic load balance split with simple parameters"""
        # Test with 16 tokens, 2 ranks, chunk size 8
        total_tokens = self.fake_input_tokens[:16]
        input_tokens = []
        shuffle_indices = []
        cp_rank = 0
        cp_size = 2
        cp_chunk_size = 8
        cp_padding_size = 0
        expect_shuffle_indices = [0, 1, 2, 3, 12, 13, 14, 15]
        expect_input_tokens = [total_tokens[i] for i in expect_shuffle_indices]

        result, input_tokens, shuffle_indices = (
            cp_test.context_parallel_load_balance_split(
                total_tokens,
                input_tokens,
                shuffle_indices,
                cp_rank,
                cp_size,
                cp_chunk_size,
                cp_padding_size,
            )
        )
        self.assertTrue(result)
        self.assertEqual(len(input_tokens), cp_chunk_size)
        self.assertEqual(len(shuffle_indices), cp_chunk_size)
        self.assertEqual(input_tokens, expect_input_tokens)
        self.assertEqual(shuffle_indices, expect_shuffle_indices)

    def test_with_padding(self):
        """Test load balance split with padding"""
        # Test with padding
        total_tokens = self.fake_input_tokens[:14]  # 14 tokens
        input_tokens = []
        shuffle_indices = []
        cp_rank = 0
        cp_size = 2
        cp_chunk_size = 8
        cp_padding_size = 2
        expect_shuffle_indices = [0, 1, 2, 3, 12, 13, 14, 15]
        expect_input_tokens = [total_tokens[i] for i in expect_shuffle_indices[0:6]] + [
            0,
            0,
        ]

        result, input_tokens, shuffle_indices = (
            cp_test.context_parallel_load_balance_split(
                total_tokens,
                input_tokens,
                shuffle_indices,
                cp_rank,
                cp_size,
                cp_chunk_size,
                cp_padding_size,
            )
        )
        self.assertTrue(result)
        self.assertEqual(len(input_tokens), cp_chunk_size)
        self.assertEqual(len(shuffle_indices), cp_chunk_size)
        self.assertEqual(input_tokens, expect_input_tokens)
        self.assertEqual(shuffle_indices, expect_shuffle_indices)

    def test_multimodal_deepstack_follows_feature_runs(self):
        combo_tokens = torch.arange(14, dtype=torch.int32)
        feature = torch.arange(24, dtype=torch.float32).reshape(12, 2)
        deepstack = torch.arange(48, dtype=torch.float32).reshape(2, 12, 2)
        position_ids = torch.arange(42, dtype=torch.int32).reshape(14, 3)

        (
            features,
            extra_input,
            locs,
            remapped_position_ids,
            _,
        ) = cp_test.remap_multimodal_inputs(
            combo_tokens,
            position_ids.flatten(),
            [feature],
            [deepstack.flatten()],
            torch.tensor([2], dtype=torch.int32),
            0,
            2,
        )

        self.assertEqual(locs.tolist(), [2, 4])
        self.assertEqual(len(features), 2)
        self.assertEqual(len(extra_input), 2)
        torch.testing.assert_close(features[0], feature[0:2])
        torch.testing.assert_close(features[1], feature[10:12])
        torch.testing.assert_close(
            extra_input[0].reshape(2, 2, 2), deepstack[:, 0:2, :]
        )
        torch.testing.assert_close(
            extra_input[1].reshape(2, 2, 2), deepstack[:, 10:12, :]
        )
        torch.testing.assert_close(
            remapped_position_ids.reshape(8, 3)[:6],
            position_ids[[0, 1, 2, 3, 12, 13]],
        )
        self.assertTrue(
            torch.equal(
                remapped_position_ids.reshape(8, 3)[6:],
                torch.zeros(2, 3, dtype=torch.int32),
            )
        )

    def test_multimodal_remap_does_not_require_side_inputs(self):
        combo_tokens = torch.arange(14, dtype=torch.int32)
        feature = torch.arange(4, dtype=torch.float32).reshape(2, 2)

        (
            features,
            extra_input,
            locs,
            remapped_position_ids,
            _,
        ) = cp_test.remap_multimodal_inputs(
            combo_tokens,
            torch.empty(0, dtype=torch.int32),
            [feature],
            [],
            torch.tensor([2], dtype=torch.int32),
            0,
            2,
        )

        self.assertEqual(locs.tolist(), [2])
        self.assertEqual(len(features), 1)
        self.assertEqual(len(extra_input), 0)
        self.assertEqual(remapped_position_ids.numel(), 0)
        torch.testing.assert_close(features[0], feature)

    def test_multimodal_input_invariants_are_validated(self):
        combo_tokens = torch.arange(14, dtype=torch.int32)
        feature = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        cases = (
            (
                [feature],
                [],
                torch.empty(0, dtype=torch.int32),
                r"multimodal_features \(1\) and mm_features_locs \(0\) length mismatch",
            ),
            (
                [feature],
                [feature.flatten(), feature.flatten()],
                torch.tensor([2], dtype=torch.int32),
                r"mm_extra_input \(2\) and multimodal_features \(1\) length mismatch",
            ),
            (
                [torch.arange(2, dtype=torch.float32)],
                [],
                torch.tensor([2], dtype=torch.int32),
                "must be 2-D",
            ),
            (
                [torch.empty((0, 2), dtype=torch.float32)],
                [],
                torch.tensor([2], dtype=torch.int32),
                "tokens and hidden must be positive",
            ),
            (
                [feature],
                [torch.arange(3, dtype=torch.float32)],
                torch.tensor([2], dtype=torch.int32),
                "not divisible",
            ),
            (
                [feature],
                [],
                torch.tensor([-1], dtype=torch.int32),
                "must be non-negative",
            ),
        )

        for features, extra_input, locs, error_pattern in cases:
            with self.subTest(error_pattern=error_pattern):
                with self.assertRaisesRegex(RuntimeError, error_pattern):
                    cp_test.remap_multimodal_inputs(
                        combo_tokens,
                        torch.empty(0, dtype=torch.int32),
                        features,
                        extra_input,
                        locs,
                        0,
                        2,
                    )

    def test_multimodal_linear_scan_handles_ordered_boundaries(self):
        combo_tokens = torch.arange(14, dtype=torch.int32)
        uncached_feature_tail = torch.arange(8, dtype=torch.float32).reshape(4, 2)[2:4]
        adjacent_feature = torch.arange(10, 14, dtype=torch.float32).reshape(2, 2)
        other_rank_feature = torch.arange(20, 28, dtype=torch.float32).reshape(4, 2)
        tail_feature = torch.arange(30, 34, dtype=torch.float32).reshape(2, 2)

        (
            features,
            extra_input,
            locs,
            remapped_position_ids,
            _,
        ) = cp_test.remap_multimodal_inputs(
            combo_tokens,
            torch.empty(0, dtype=torch.int32),
            [
                uncached_feature_tail,
                adjacent_feature,
                other_rank_feature,
                tail_feature,
            ],
            [],
            torch.tensor([0, 2, 4, 12], dtype=torch.int32),
            0,
            2,
        )

        self.assertEqual(locs.tolist(), [0, 2, 4])
        self.assertTrue(locs.is_pinned())
        self.assertEqual(len(features), 3)
        self.assertEqual(len(extra_input), 0)
        self.assertEqual(remapped_position_ids.numel(), 0)
        torch.testing.assert_close(features[0], uncached_feature_tail)
        torch.testing.assert_close(features[1], adjacent_feature)
        torch.testing.assert_close(features[2], tail_feature)

    def test_prefix_reuse_generates_absolute_text_position_ids(self):
        _, _, _, position_ids, shuffle_indices = cp_test.remap_multimodal_inputs(
            torch.arange(8, dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            [],
            [],
            torch.empty(0, dtype=torch.int32),
            0,
            2,
            torch.tensor([8], dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
        )

        self.assertEqual(shuffle_indices.cpu().tolist(), [0, 1, 6, 7])
        self.assertEqual(position_ids.tolist(), [4, 5, 10, 11])

    def test_prefix_reuse_zeros_padding_position_ids(self):
        _, _, _, position_ids, shuffle_indices = cp_test.remap_multimodal_inputs(
            torch.arange(7, dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            [],
            [],
            torch.empty(0, dtype=torch.int32),
            0,
            2,
            torch.tensor([7], dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
        )

        self.assertEqual(shuffle_indices.cpu().tolist(), [0, 1, 6, 7])
        self.assertEqual(position_ids.tolist(), [4, 5, 10, 0])

    def test_rank_chunk_fully_inside_image_slices_feature_and_deepstack(self):
        combo_tokens = torch.arange(14, dtype=torch.int32)
        feature = torch.arange(20, dtype=torch.float32).reshape(10, 2)
        deepstack = torch.arange(40, dtype=torch.float32).reshape(2, 10, 2)
        position_ids = torch.arange(42, dtype=torch.int32).reshape(14, 3)

        features, extra_input, locs, remapped_position_ids, _ = (
            cp_test.remap_multimodal_inputs(
                combo_tokens,
                position_ids.flatten(),
                [feature],
                [deepstack.flatten()],
                torch.tensor([2], dtype=torch.int32),
                1,
                2,
            )
        )

        self.assertEqual(locs.tolist(), [0])
        self.assertEqual(len(features), 1)
        self.assertEqual(len(extra_input), 1)
        torch.testing.assert_close(features[0], feature[2:10])
        torch.testing.assert_close(
            extra_input[0].reshape(2, 8, 2), deepstack[:, 2:10, :]
        )
        torch.testing.assert_close(
            remapped_position_ids.reshape(8, 3), position_ids[4:12]
        )

    def test_multiple_prefill_stream_offsets(self):
        combo_tokens = torch.arange(16, dtype=torch.int32)
        position_ids = torch.arange(16, dtype=torch.int32)
        second_stream_feature = torch.arange(4, dtype=torch.float32).reshape(2, 2)

        features, _, locs, remapped_position_ids, shuffle_indices = (
            cp_test.remap_multimodal_inputs(
                combo_tokens,
                position_ids,
                [second_stream_feature],
                [],
                torch.tensor([7], dtype=torch.int32),
                0,
                2,
                torch.tensor([6, 10], dtype=torch.int32),
                torch.empty(0, dtype=torch.int32),
            )
        )

        self.assertEqual(
            shuffle_indices.cpu().tolist(),
            [0, 1, 6, 7, 0, 1, 2, 9, 10, 11],
        )
        self.assertEqual(locs.tolist(), [5])
        self.assertEqual(len(features), 1)
        torch.testing.assert_close(features[0], second_stream_feature)
        torch.testing.assert_close(
            remapped_position_ids,
            torch.tensor([0, 1, 0, 0, 6, 7, 8, 15, 0, 0], dtype=torch.int32),
        )

    def test_normalized_partial_reuse_tail_is_split_within_second_stream(self):
        combo_tokens = torch.arange(9, dtype=torch.int32)
        position_ids = torch.arange(9, dtype=torch.int32)
        feature_tail = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        deepstack_tail = torch.arange(16, dtype=torch.float32).reshape(2, 4, 2)

        cases = (
            (0, slice(0, 2), [0, 3, 4, 5, 0, 0]),
            (1, slice(2, 4), [1, 2, 6, 7, 8, 0]),
        )
        for cp_rank, expected_slice, expected_positions in cases:
            with self.subTest(cp_rank=cp_rank):
                features, extra_input, locs, remapped_positions, _ = (
                    cp_test.remap_multimodal_inputs(
                        combo_tokens,
                        position_ids,
                        [feature_tail],
                        [deepstack_tail.flatten()],
                        torch.tensor([4], dtype=torch.int32),
                        cp_rank,
                        2,
                        torch.tensor([4, 5], dtype=torch.int32),
                        torch.empty(0, dtype=torch.int32),
                    )
                )

                self.assertEqual(locs.tolist(), [2])
                self.assertEqual(len(features), 1)
                self.assertEqual(len(extra_input), 1)
                torch.testing.assert_close(features[0], feature_tail[expected_slice])
                torch.testing.assert_close(
                    extra_input[0].reshape(2, 2, 2),
                    deepstack_tail[:, expected_slice, :],
                )

                torch.testing.assert_close(
                    remapped_positions,
                    torch.tensor(expected_positions, dtype=torch.int32),
                )

    def test_mixed_decode_prefill_keeps_decode_rows_in_source_map(self):
        decode_tokens = torch.tensor([100, 101], dtype=torch.int32)
        prefill_tokens = torch.arange(14, dtype=torch.int32)
        combo_tokens = torch.cat([decode_tokens, prefill_tokens])
        feature = torch.arange(4, dtype=torch.float32).reshape(2, 2)

        features, _, locs, _, _ = cp_test.remap_multimodal_inputs(
            combo_tokens,
            torch.empty(0, dtype=torch.int32),
            [feature],
            [],
            torch.tensor([4], dtype=torch.int32),
            0,
            2,
            torch.tensor([1, 1, 14], dtype=torch.int32),
            torch.tensor([0, 0], dtype=torch.int32),
        )
        self.assertEqual(locs.tolist(), [4])
        self.assertEqual(len(features), 1)
        torch.testing.assert_close(features[0], feature)

    def test_multimodal_linear_scan_rejects_unordered_ranges(self):
        combo_tokens = torch.arange(14, dtype=torch.int32)
        feature = torch.arange(4, dtype=torch.float32).reshape(2, 2)

        with self.assertRaisesRegex(
            RuntimeError,
            "multimodal feature ranges must be sorted and non-overlapping",
        ):
            cp_test.remap_multimodal_inputs(
                combo_tokens,
                torch.empty(0, dtype=torch.int32),
                [feature, feature],
                [],
                torch.tensor([4, 2], dtype=torch.int32),
                0,
                2,
            )

    def test_multimodal_linear_scan_rejects_overlapping_ranges(self):
        combo_tokens = torch.arange(14, dtype=torch.int32)
        feature = torch.arange(8, dtype=torch.float32).reshape(4, 2)

        with self.assertRaisesRegex(
            RuntimeError,
            "multimodal feature ranges must be sorted and non-overlapping",
        ):
            cp_test.remap_multimodal_inputs(
                combo_tokens,
                torch.empty(0, dtype=torch.int32),
                [feature, feature],
                [],
                torch.tensor([2, 4], dtype=torch.int32),
                0,
                2,
            )

    def test_token_side_inputs_follow_cp_split(self):
        combo_tokens = torch.arange(14, dtype=torch.int32)
        text_tokens_mask = torch.arange(14, dtype=torch.int32)
        token_type_ids = torch.arange(100, 114, dtype=torch.int32)

        remapped_mask, remapped_types = cp_test.remap_token_fields(
            combo_tokens,
            text_tokens_mask,
            token_type_ids,
            0,
            2,
        )

        expected_indices = torch.tensor([0, 1, 2, 3, 12, 13], dtype=torch.long)
        torch.testing.assert_close(
            remapped_mask[:6], text_tokens_mask.index_select(0, expected_indices)
        )
        torch.testing.assert_close(
            remapped_types[:6], token_type_ids.index_select(0, expected_indices)
        )
        self.assertTrue(
            torch.equal(remapped_mask[6:], torch.zeros(2, dtype=torch.int32))
        )
        self.assertTrue(
            torch.equal(remapped_types[6:], torch.zeros(2, dtype=torch.int32))
        )

    def test_token_side_input_length_mismatch_is_rejected(self):
        combo_tokens = torch.arange(14, dtype=torch.int32)

        with self.assertRaisesRegex(
            RuntimeError, "text_tokens_mask must be a 1-D global per-token tensor"
        ):
            cp_test.remap_token_fields(
                combo_tokens,
                torch.ones(13, dtype=torch.int32),
                torch.ones(14, dtype=torch.int32),
                0,
                2,
            )

    def test_multiple_ranks(self):
        """Test load balance split across multiple ranks"""
        total_tokens = self.fake_input_tokens[:32]
        cp_size = 4
        cp_chunk_size = 8
        cp_padding_size = 0

        expect_shuffle_indices = [
            [0, 1, 2, 3, 28, 29, 30, 31],
            [4, 5, 6, 7, 24, 25, 26, 27],
            [8, 9, 10, 11, 20, 21, 22, 23],
            [12, 13, 14, 15, 16, 17, 18, 19],
        ]
        expect_input_tokens = [
            [total_tokens[i] for i in indices] for indices in expect_shuffle_indices
        ]

        for cp_rank in range(cp_size):
            with self.subTest(cp_rank=cp_rank):
                input_tokens = []
                shuffle_indices = []
                result, input_tokens, shuffle_indices = (
                    cp_test.context_parallel_load_balance_split(
                        total_tokens,
                        input_tokens,
                        shuffle_indices,
                        cp_rank,
                        cp_size,
                        cp_chunk_size,
                        cp_padding_size,
                    )
                )
                self.assertTrue(result)
                self.assertEqual(input_tokens, expect_input_tokens[cp_rank])
                self.assertEqual(shuffle_indices, expect_shuffle_indices[cp_rank])


class TestHandleInputsWithEngram(unittest.TestCase):
    def test_real_rows_and_padding_are_fully_initialized(self):
        # Each source element is distinct, including genuine -1 history, so a
        # partial copy or an uninitialized padding column cannot pass equality.
        for decode, lengths in (
            (3, ()),
            (0, (1, 5, 17)),
            (2, (1, 5, 17)),
            (0, (4096,) * 16),
        ):
            for cp_size in (1, 2, 4):
                total = decode + sum(lengths)
                tokens = torch.arange(total, dtype=torch.int32)
                input_lengths = torch.tensor((1,) * decode + lengths, dtype=torch.int32)
                sequence_lengths = torch.full((decode,), 10, dtype=torch.int32)
                windows = torch.arange(total * 4, dtype=torch.int32).reshape(-1, 4)
                windows[::3, 0] = -1
                original_windows = windows.clone()
                for rank in range(cp_size):
                    with self.subTest(
                        decode=decode, lengths=lengths, cp=cp_size, rank=rank
                    ):
                        actual, shuffle, local_lengths = (
                            cp_test.handle_inputs_with_engram(
                                tokens,
                                input_lengths,
                                sequence_lengths,
                                windows,
                                rank,
                                cp_size,
                            )
                        )
                        expected_parts = [windows[:decode]]
                        source_offset = decode
                        shuffle_offset = 0
                        for request, length in enumerate(lengths):
                            chunk = int(local_lengths[decode + request])
                            indices = shuffle[shuffle_offset : shuffle_offset + chunk]
                            valid = (indices >= 0) & (indices < length)
                            expected = torch.full((chunk, 4), -1, dtype=torch.int32)
                            expected[valid] = windows[
                                source_offset + indices[valid].long()
                            ]
                            expected_parts.append(expected)
                            source_offset += length
                            shuffle_offset += chunk
                        self.assertTrue(torch.equal(actual, torch.cat(expected_parts)))
                        self.assertEqual(actual.dtype, torch.int32)
                        self.assertEqual(actual.device.type, "cpu")
                        self.assertEqual(actual.stride(), (4, 1))
                        self.assertTrue(actual.is_pinned())
                        self.assertTrue(torch.equal(windows, original_windows))


class TestHandleInputsWithHidden(unittest.TestCase):
    def test_cpu_and_cuda_inputs_keep_multistream_token_hidden_alignment(self):
        total_tokens = torch.tensor(
            [10, 11, 12, 13, 14, 15, 20, 21, 22], dtype=torch.int32
        )
        input_lengths = torch.tensor([6, 3], dtype=torch.int32)
        sequence_lengths = torch.empty((0,), dtype=torch.int32)
        hidden_states = torch.arange(1, 19, dtype=torch.float32).reshape(9, 2)
        expected_tokens = ([10, 11, 0, 0, 20, 0], [12, 13, 14, 15, 21, 22])
        expected_shuffle = ([0, 1, 6, 7, 0, 3], [2, 3, 4, 5, 1, 2])
        expected_hidden = (
            [[1, 2], [3, 4], [0, 0], [0, 0], [13, 14], [0, 0]],
            [[5, 6], [7, 8], [9, 10], [11, 12], [15, 16], [17, 18]],
        )

        for token_device in ("cpu", "cuda"):
            for hidden_device in ("cpu", "cuda"):
                for rank in range(2):
                    with self.subTest(
                        token_device=token_device, hidden_device=hidden_device, rank=rank
                    ):
                        tokens, lengths, hidden, shuffle = (
                            cp_test.handle_inputs_with_hidden(
                                total_tokens.to(token_device),
                                input_lengths,
                                sequence_lengths,
                                hidden_states.to(hidden_device),
                                rank,
                                2,
                            )
                        )
                        self.assertEqual(tokens.tolist(), expected_tokens[rank])
                        self.assertEqual(lengths.tolist(), [4, 2])
                        self.assertEqual(shuffle.tolist(), expected_shuffle[rank])
                        torch.testing.assert_close(
                            hidden,
                            torch.tensor(expected_hidden[rank], dtype=torch.float32),
                            rtol=0,
                            atol=0,
                        )

    def test_padding_only_rank_preserves_local_hidden_for_cpu_and_cuda_tokens(self):
        local_hidden = torch.tensor([[11.0, 12.0], [21.0, 22.0]], device="cuda")
        for token_device in ("cpu", "cuda"):
            with self.subTest(token_device=token_device):
                tokens, lengths, hidden, shuffle = cp_test.handle_inputs_with_hidden(
                    torch.tensor([42], dtype=torch.int32, device=token_device),
                    torch.tensor([1], dtype=torch.int32),
                    torch.empty((0,), dtype=torch.int32),
                    local_hidden,
                    2,
                    4,
                    prefer_local_hidden_states=True,
                )
                self.assertEqual(tokens.tolist(), [0, 0])
                self.assertEqual(lengths.tolist(), [2])
                self.assertEqual(shuffle.tolist(), [2, 5])
                torch.testing.assert_close(hidden, local_hidden.cpu(), rtol=0, atol=0)

    def test_online_global_hidden_geometry_splits_even_with_local_preference(self):
        # Production regression: 772 real rows pad to 776 under CP4, so each
        # rank consumes 194 rows. Buffer capability must not reclassify the
        # unambiguously global 772-row tensor as local.
        total_tokens = torch.arange(772, dtype=torch.int32)
        hidden_states = torch.arange(772 * 2, dtype=torch.float32).view(772, 2)

        _, lengths, hidden, _ = cp_test.handle_inputs_with_hidden(
            total_tokens,
            torch.tensor([772], dtype=torch.int32),
            torch.empty((0,), dtype=torch.int32),
            hidden_states,
            0,
            4,
            prefer_local_hidden_states=True,
        )

        self.assertTrue(torch.equal(lengths, torch.tensor([194], dtype=torch.int32)))
        self.assertEqual(hidden.shape, (194, 2))

    def test_hidden_states_split_with_input_tokens(self):
        total_tokens = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int32)
        input_lengths = torch.tensor([6], dtype=torch.int32)
        sequence_lengths = torch.empty((0,), dtype=torch.int32)
        hidden_states = torch.tensor(
            [
                [0.0, 0.5],
                [1.0, 1.5],
                [2.0, 2.5],
                [3.0, 3.5],
                [4.0, 4.5],
                [5.0, 5.5],
            ],
            dtype=torch.float32,
        )

        tokens0, lengths0, hidden0, shuffle0 = cp_test.handle_inputs_with_hidden(
            total_tokens, input_lengths, sequence_lengths, hidden_states, 0, 2
        )
        self.assertTrue(
            torch.equal(tokens0, torch.tensor([10, 11, 0, 0], dtype=torch.int32))
        )
        self.assertTrue(torch.equal(lengths0, torch.tensor([4], dtype=torch.int32)))
        self.assertTrue(
            torch.equal(shuffle0, torch.tensor([0, 1, 6, 7], dtype=torch.int32))
        )
        self.assertTrue(
            torch.equal(
                hidden0,
                torch.tensor(
                    [[0.0, 0.5], [1.0, 1.5], [0.0, 0.0], [0.0, 0.0]],
                    dtype=torch.float32,
                ),
            )
        )

        tokens1, lengths1, hidden1, shuffle1 = cp_test.handle_inputs_with_hidden(
            total_tokens, input_lengths, sequence_lengths, hidden_states, 1, 2
        )
        self.assertTrue(
            torch.equal(tokens1, torch.tensor([12, 13, 14, 15], dtype=torch.int32))
        )
        self.assertTrue(torch.equal(lengths1, torch.tensor([4], dtype=torch.int32)))
        self.assertTrue(
            torch.equal(shuffle1, torch.tensor([2, 3, 4, 5], dtype=torch.int32))
        )
        self.assertTrue(
            torch.equal(
                hidden1,
                torch.tensor(
                    [[2.0, 2.5], [3.0, 3.5], [4.0, 4.5], [5.0, 5.5]],
                    dtype=torch.float32,
                ),
            )
        )

    def test_handle_inputs_keeps_caller_lengths_global(self):
        """MTP+CP snapshots the caller's lengths to rebuild the draft batch."""
        total_tokens = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int32)
        input_lengths = torch.tensor([6], dtype=torch.int32)

        caller_view, published, _, global_snapshot = (
            cp_test.handle_inputs_caller_lengths(total_tokens, input_lengths, 0, 2)
        )
        self.assertTrue(torch.equal(caller_view, torch.tensor([6], dtype=torch.int32)))
        self.assertTrue(torch.equal(published, torch.tensor([4], dtype=torch.int32)))
        self.assertTrue(
            torch.equal(input_lengths, torch.tensor([6], dtype=torch.int32))
        )
        self.assertEqual(published.device.type, "cpu")
        self.assertTrue(published.is_pinned())
        self.assertEqual(global_snapshot.tolist(), [6])

    def test_cp_host_lengths_cover_ragged_ranks_and_preserve_mixed_device_inputs(self):
        lengths = [1, 3, 5, 13, 37, 1025]
        for cp_size in (2, 4):
            for cp_rank in range(cp_size):
                for decode_rows in (0, 2):
                    for pinned in (False, True):
                        with self.subTest(
                            cp_size=cp_size,
                            cp_rank=cp_rank,
                            decode_rows=decode_rows,
                            pinned=pinned,
                        ):
                            original = [1] * decode_rows + lengths
                            # A strided caller view also verifies that CP's host
                            # planning snapshot is independently contiguous.
                            backing = torch.empty(
                                len(original) * 2,
                                dtype=torch.int32,
                                pin_memory=pinned,
                            )
                            caller = backing[::2]
                            caller.copy_(torch.tensor(original, dtype=torch.int32))
                            tokens = torch.arange(sum(original), dtype=torch.int32)
                            sequences = torch.tensor(
                                [7, 11][:decode_rows], dtype=torch.int32
                            )
                            caller_view, local, sequence_view, global_snapshot = (
                                cp_test.handle_inputs_caller_lengths(
                                    tokens, caller, cp_rank, cp_size, sequences
                                )
                            )
                            self.assertEqual(caller_view.data_ptr(), caller.data_ptr())
                            self.assertEqual(caller.tolist(), original)
                            self.assertEqual(global_snapshot.tolist(), original)
                            self.assertTrue(global_snapshot.is_pinned())
                            self.assertTrue(global_snapshot.is_contiguous())
                            self.assertNotEqual(
                                global_snapshot.data_ptr(), caller.data_ptr()
                            )
                            expected = [1] * decode_rows + [
                                2 * ((length + 2 * cp_size - 1) // (2 * cp_size))
                                for length in lengths
                            ]
                            self.assertEqual(local.tolist(), expected)
                            self.assertEqual(local.is_cuda, decode_rows > 0)
                            self.assertEqual(sequence_view.is_cuda, decode_rows > 0)
                            if decode_rows == 0:
                                self.assertTrue(local.is_pinned())
                            local.fill_(-99)
                            self.assertEqual(caller.tolist(), original)
                            self.assertEqual(global_snapshot.tolist(), original)

    def test_rank_local_hidden_states_pass_through_standard_split(self):
        """MTP/DSpARK draft commit may re-enter CP with local feature rows."""
        total_tokens = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int32)
        input_lengths = torch.tensor([6], dtype=torch.int32)
        sequence_lengths = torch.empty((0,), dtype=torch.int32)
        rank_local_hidden = torch.tensor(
            [[20.0, 20.5], [21.0, 21.5], [22.0, 22.5], [23.0, 23.5]],
            dtype=torch.float32,
        )

        tokens, lengths, hidden, shuffle = cp_test.handle_inputs_with_hidden(
            total_tokens,
            input_lengths,
            sequence_lengths,
            rank_local_hidden,
            0,
            2,
            prefer_local_hidden_states=True,
        )

        self.assertTrue(
            torch.equal(tokens, torch.tensor([10, 11, 0, 0], dtype=torch.int32))
        )
        self.assertTrue(torch.equal(lengths, torch.tensor([4], dtype=torch.int32)))
        self.assertTrue(
            torch.equal(shuffle, torch.tensor([0, 1, 6, 7], dtype=torch.int32))
        )
        # The features already follow this rank's target-prefill layout. The
        # ordinary CP input processor must not apply the shuffle a second time.
        self.assertTrue(torch.equal(hidden, rank_local_hidden))

    def test_configured_local_hidden_is_not_split_when_row_counts_are_ambiguous(self):
        # Only the ambiguous equal-row-count case needs a model preference.
        total_tokens = torch.tensor([10, 11], dtype=torch.int32)
        input_lengths = torch.tensor([2], dtype=torch.int32)
        sequence_lengths = torch.empty((0,), dtype=torch.int32)
        local_hidden = torch.tensor([[11.0, 11.5], [99.0, 99.5]], dtype=torch.float32)

        tokens, lengths, hidden, shuffle = cp_test.handle_inputs_with_hidden(
            total_tokens,
            input_lengths,
            sequence_lengths,
            local_hidden,
            1,
            2,
            prefer_local_hidden_states=True,
        )

        self.assertTrue(torch.equal(tokens, torch.tensor([11, 0], dtype=torch.int32)))
        self.assertTrue(torch.equal(lengths, torch.tensor([2], dtype=torch.int32)))
        self.assertTrue(torch.equal(shuffle, torch.tensor([1, 2], dtype=torch.int32)))
        self.assertTrue(torch.equal(hidden, local_hidden))

    def test_ambiguous_global_hidden_uses_default_split(self):
        total_tokens = torch.tensor([10, 11], dtype=torch.int32)
        input_lengths = torch.tensor([2], dtype=torch.int32)
        sequence_lengths = torch.empty((0,), dtype=torch.int32)
        global_hidden = torch.tensor([[10.0, 10.5], [11.0, 11.5]], dtype=torch.float32)

        _, _, hidden, _ = cp_test.handle_inputs_with_hidden(
            total_tokens,
            input_lengths,
            sequence_lengths,
            global_hidden,
            1,
            2,
        )

        self.assertTrue(
            torch.equal(
                hidden,
                torch.tensor([[11.0, 11.5], [0.0, 0.0]], dtype=torch.float32),
            )
        )

    def test_invalid_hidden_row_count_fails_with_both_expected_layouts(self):
        with self.assertRaisesRegex(RuntimeError, r"rows=3, global=6, local=4"):
            cp_test.handle_inputs_with_hidden(
                torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int32),
                torch.tensor([6], dtype=torch.int32),
                torch.empty((0,), dtype=torch.int32),
                torch.zeros((3, 2), dtype=torch.float32),
                0,
                2,
            )


class TestGenerateQKVRestoreIndices(unittest.TestCase):
    def test_basic_restore_indices(self):
        """Test basic QKV restore indices generation"""
        # Create chunk lengths for 2 ranks
        prefill_cp_chunk_lengths = torch.tensor([8, 8], dtype=torch.int32)
        cp_size = 2

        expect_restore_indices = torch.tensor(
            [
                0,
                1,
                2,
                3,
                16,
                17,
                18,
                19,
                20,
                21,
                22,
                23,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                24,
                25,
                26,
                27,
                28,
                29,
                30,
                31,
                12,
                13,
                14,
                15,
            ],
            dtype=torch.int32,
        )

        restore_indices = cp_test.generate_qkv_restore_indices(
            prefill_cp_chunk_lengths, cp_size
        )
        self.assertTrue(torch.equal(restore_indices, expect_restore_indices))

    def test_different_chunk_sizes(self):
        """Test with different chunk sizes across ranks"""
        # Create uneven chunk lengths
        prefill_cp_chunk_lengths = torch.tensor([2, 4, 8, 2], dtype=torch.int32)
        cp_size = 4

        restore_indices = cp_test.generate_qkv_restore_indices(
            prefill_cp_chunk_lengths, cp_size
        )
        # rank0:[0,7,8,9,22,23,24,25,26,27,52,53,54,55,56,63]
        # rank1:[1,6,10,11,20,21,28,29,30,31,48,49,50,51,57,62]
        # rank2:[2,5,12,13,18,19,32,33,34,35,44,45,46,47,58,61]
        # rank3:[3,4,14,15,16,17,36,37,38,39,40,41,42,43,59,60]
        # gather all rank position_ids and then argsort
        expect_restore_indices = torch.tensor(
            [
                0,
                16,
                32,
                48,
                49,
                33,
                17,
                1,
                2,
                3,
                18,
                19,
                34,
                35,
                50,
                51,
                52,
                53,
                36,
                37,
                20,
                21,
                4,
                5,
                6,
                7,
                8,
                9,
                22,
                23,
                24,
                25,
                38,
                39,
                40,
                41,
                54,
                55,
                56,
                57,
                58,
                59,
                60,
                61,
                42,
                43,
                44,
                45,
                26,
                27,
                28,
                29,
                10,
                11,
                12,
                13,
                14,
                30,
                46,
                62,
                63,
                47,
                31,
                15,
            ],
            dtype=torch.int32,
        )
        self.assertTrue(torch.equal(restore_indices, expect_restore_indices))


class TestGenerateQKVPaddingMask(unittest.TestCase):
    def test_with_padding(self):
        """Test padding mask with actual padding"""
        # Some ranks have padding
        prefill_cp_chunk_lengths = torch.tensor([4, 8, 2, 6], dtype=torch.int32)
        prefill_cp_padding_lengths = torch.tensor([0, 2, 0, 2], dtype=torch.int32)
        cp_size = 2
        padding_mask = cp_test.generate_qkv_padding_mask(
            prefill_cp_chunk_lengths, prefill_cp_padding_lengths, cp_size
        )
        expect_padding_mask = torch.ones(
            cp_size * torch.sum(prefill_cp_chunk_lengths), dtype=torch.int32
        )
        expect_padding_mask[22:24] = 0
        expect_padding_mask[38:] = 0
        self.assertTrue(torch.equal(expect_padding_mask, padding_mask))

    def test_no_padding(self):
        """Test when there is no padding"""
        prefill_cp_chunk_lengths = torch.tensor([8, 8, 8], dtype=torch.int32)
        prefill_cp_padding_lengths = torch.tensor([0, 0, 0], dtype=torch.int32)
        cp_size = 4

        padding_mask = cp_test.generate_qkv_padding_mask(
            prefill_cp_chunk_lengths, prefill_cp_padding_lengths, cp_size
        )

        expect_padding_mask = torch.ones(
            cp_size * torch.sum(prefill_cp_chunk_lengths), dtype=torch.bool
        )
        self.assertTrue(torch.equal(expect_padding_mask, padding_mask))


class TestComputeLocalLastHidden(unittest.TestCase):
    """Validate the CP gather-last-hidden path (handleOutputsLastHidden).

    handleOutputsLastHidden = computeLocalLastHidden (per rank, no comm) +
    all-reduce-sum across ranks. Here we drive computeLocalLastHidden for every
    rank in-process and sum the results to simulate the all-reduce, then check it
    reconstructs exactly the rows the legacy full-gather path would index_select.
    """

    @staticmethod
    def _pad_to(value: int, multiple: int) -> int:
        return ((value + multiple - 1) // multiple) * multiple

    def _run_case(self, stream_lens, cp_size, hidden_dim=3):
        # Per-stream padded length must be divisible by 2 * cp_size (see plan()).
        padded_lens = [self._pad_to(s, 2 * cp_size) for s in stream_lens]
        chunk_lens = [p // cp_size for p in padded_lens]
        padding_lens = [p - s for p, s in zip(padded_lens, stream_lens)]

        chunk_lengths = torch.tensor(chunk_lens, dtype=torch.int32)
        padding_lengths = torch.tensor(padding_lens, dtype=torch.int32)

        restore_indice = cp_test.generate_qkv_restore_indices(chunk_lengths, cp_size)
        padding_mask = cp_test.generate_qkv_padding_mask(
            chunk_lengths, padding_lengths, cp_size
        )

        total_token_size = int(chunk_lengths.sum().item())  # per-rank chunk length
        p_total = cp_size * total_token_size
        self.assertEqual(restore_indice.numel(), p_total)
        self.assertEqual(padding_mask.numel(), p_total)

        # Deterministic, all-nonzero per-position hidden in original padded order.
        # Padding rows are never an lm_output position and never gathered, so any
        # leak of a padding/wrong row would show up as a value mismatch.
        base = torch.arange(1, p_total + 1, dtype=torch.float32).unsqueeze(1)
        scale = torch.tensor([[1.0, 10.0, 100.0][:hidden_dim]], dtype=torch.float32)
        orig_hidden_padded = base * scale  # [p_total, hidden_dim]

        # Lay the original rows out in chunk-concat (flat) order: all_hidden_flat is
        # what the all-gather would produce; rank r owns rows [r*tts, (r+1)*tts).
        all_hidden_flat = torch.zeros((p_total, hidden_dim), dtype=torch.float32)
        all_hidden_flat.index_copy_(
            0, restore_indice.to(torch.long), orig_hidden_padded
        )
        rank_chunks = all_hidden_flat.reshape(cp_size, total_token_size, hidden_dim)

        # Reference restored hidden (original valid-seq order), like handleOutputs.
        valid_indices = torch.nonzero(padding_mask).squeeze(-1)
        restored = orig_hidden_padded.index_select(0, valid_indices.to(torch.long))

        # Pick last valid token of each stream (positions into valid-seq order).
        ends = []
        acc = 0
        for s in stream_lens:
            acc += s
            ends.append(acc - 1)
        lm_output_indexes = torch.tensor(ends, dtype=torch.int32)
        num_lm = lm_output_indexes.numel()

        expected = restored.index_select(0, lm_output_indexes.to(torch.long))

        # Per-rank contribution + simulated all-reduce-sum, plus an ownership count.
        summed = torch.zeros((num_lm, hidden_dim), dtype=torch.float32)
        contributors = torch.zeros(num_lm, dtype=torch.long)
        for r in range(cp_size):
            local_buf = cp_test.compute_local_last_hidden(
                rank_chunks[r].contiguous(),
                restore_indice,
                padding_mask,
                lm_output_indexes,
                r,
                cp_size,
            )
            self.assertEqual(list(local_buf.shape), [num_lm, hidden_dim])
            summed += local_buf
            contributors += (local_buf.abs().sum(dim=1) > 0).to(torch.long)

        # 1) Summing the per-rank buffers reconstructs exactly the gathered rows.
        self.assertTrue(
            torch.equal(summed, expected),
            f"summed != expected\nsummed={summed}\nexpected={expected}",
        )
        # 2) Each output row is contributed by exactly one rank (zigzag bijection).
        self.assertTrue(
            torch.equal(contributors, torch.ones(num_lm, dtype=torch.long)),
            f"each row must have exactly one owner, got {contributors.tolist()}",
        )

    def test_single_stream_no_padding(self):
        # 16 tokens, cp=2 -> 16 % 4 == 0, no padding.
        self._run_case(stream_lens=[16], cp_size=2)

    def test_single_stream_with_padding(self):
        # 14 tokens, cp=2 -> padded to 16, 2 padding tokens.
        self._run_case(stream_lens=[14], cp_size=2)

    def test_single_stream_cp4(self):
        # 32 tokens, cp=4 -> 32 % 8 == 0, no padding.
        self._run_case(stream_lens=[32], cp_size=4)

    def test_multi_stream_with_padding(self):
        # Two streams, both need padding under cp=2.
        self._run_case(stream_lens=[6, 10], cp_size=2)

    def test_multi_stream_cp4_with_padding(self):
        self._run_case(stream_lens=[10, 20, 7], cp_size=4)


if __name__ == "__main__":
    unittest.main()
