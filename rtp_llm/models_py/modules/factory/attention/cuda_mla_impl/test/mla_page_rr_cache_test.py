"""CPU layout/routing references plus supplemental single-GPU checks."""

import unittest
from unittest import mock

import torch

from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import (
    mla_page_rr_cache_gather as page_rr,
)
from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_page_rr_cache_gather import (
    MlaPageRRCacheGather,
    build_mla_page_rr_slot_mapping,
)


class MlaPageRRPrefixGatherTest(unittest.TestCase):
    def test_both_prefix_paths_gather_into_rank_major_storage(self) -> None:
        cache = torch.full((1, 4096, 132), 7, dtype=torch.uint8)
        blocks = torch.tensor([[0]], dtype=torch.int32)
        adapter = MlaPageRRCacheGather(page_tokens=4096, shard_size=8, shard_rank=0)
        descriptor = adapter.build_prefix_chunk_descriptor(
            (0,), (0,), (4096,), feature_width=132
        )
        collective = page_rr.collective_torch

        def gather_peer_pages(tensor, group, output):
            self.assertEqual(group, page_rr.Group.TP)
            output.copy_(tensor.expand_as(output))
            return output

        with (
            mock.patch.object(page_rr, "_pack_mla_page_rr_prefix", return_value=cache),
            mock.patch.object(
                page_rr,
                "_restore_mla_page_rr_prefix",
                side_effect=lambda pages, _: pages,
            ),
            mock.patch.object(collective, "_get_group"),
            mock.patch.object(torch.distributed, "get_world_size", return_value=8),
            mock.patch.object(
                collective, "_all_gather_impl", side_effect=gather_peer_pages
            ),
        ):
            full = adapter.read_prefix(cache, blocks, (4096,))
            chunk = adapter.gather_prefix_chunk(
                cache, blocks, descriptor, indexer_fp8=True
            )

        expected = cache.unsqueeze(0).expand(8, -1, -1, -1)
        torch.testing.assert_close(full, expected)
        torch.testing.assert_close(chunk, expected)

    def test_prefill_prefix_pack_accepts_warmup_block_zero(self) -> None:
        adapter = MlaPageRRCacheGather(page_tokens=64, shard_size=2, shard_rank=0)
        cache = torch.ones((2, 64, 576), device="cuda", dtype=torch.bfloat16)
        blocks = torch.zeros((1, 1), device=cache.device, dtype=torch.int32)
        payload = adapter._pack_prefix(
            cache, blocks, (64,), allow_reserved_block_zero=True
        )
        torch.testing.assert_close(payload, cache[:1])


class MlaPageRRChunkDescriptorTest(unittest.TestCase):
    def test_descriptor_tracks_nonzero_starts_and_original_requests(self) -> None:
        for page_tokens, shard_size in ((128, 2), (1024, 8), (8192, 16)):
            with self.subTest(page_tokens=page_tokens, shard_size=shard_size):
                adapter = MlaPageRRCacheGather(page_tokens, shard_size, 0)
                descriptor = adapter.build_prefix_chunk_descriptor(
                    request_indices=(7, 2),
                    prefix_starts=(page_tokens, page_tokens * (shard_size + 1)),
                    prefix_lens=(page_tokens * shard_size + 1, page_tokens - 1),
                    feature_width=576,
                )

                self.assertEqual(descriptor.request_indices, (7, 2))
                self.assertEqual(
                    descriptor.global_page_starts,
                    (1, shard_size + 1),
                )
                self.assertEqual(descriptor.local_page_offsets, (0, 2, 3))
                self.assertEqual(
                    descriptor.output_token_offsets,
                    (0, page_tokens * shard_size + 1, page_tokens * (shard_size + 1)),
                )
                self.assertEqual(descriptor.total_local_pages, 3)

    def test_descriptor_rejects_invalid_chunk_vectors(self) -> None:
        adapter = MlaPageRRCacheGather(1024, 8, 0, kernel_page_tokens=128)
        invalid = (
            ("same length", (0, 1), (0,), (1,)),
            ("physical-page aligned", (0,), (128,), (1,)),
            ("positive", (0,), (0,), (0,)),
        )
        for message, request_indices, starts, lengths in invalid:
            with self.subTest(message=message), self.assertRaisesRegex(
                (TypeError, ValueError), message
            ):
                adapter.build_prefix_chunk_descriptor(
                    request_indices=request_indices,
                    prefix_starts=starts,
                    prefix_lens=lengths,
                    feature_width=576,
                )


class MlaPageRRSlotMappingTest(unittest.TestCase):
    PAGE_TOKENS = 128
    SHARD_SIZE = 8

    def test_interspersed_zigzag_padding_does_not_validate_or_write(self):
        adapter = MlaPageRRCacheGather(8, 2, 0, kernel_page_tokens=4)
        slots = adapter.slot_mapping(
            torch.tensor([0, -1, 16, -1, 8]),
            torch.tensor([0, 99, 0, -1, 0]),
            torch.tensor([[1, 2, 3, 4]]),
            valid_token_mask=torch.tensor([True, False, True, False, True]),
        )
        torch.testing.assert_close(slots, torch.tensor([4, -1, 12, -1, -1]))

    def test_split_page_mapping_matches_physical_page_fan_in(self):
        # Independent physical-page transfer oracle: each owner publishes a
        # whole allocator page, not one kernel subpage from every TP rank.
        for page_tokens in (128, 256, 512, 1024, 2048, 4096, 8192):
            subpages = page_tokens // 128
            for shards in (8, 16):
                for length in (
                    127,
                    128,
                    129,
                    256,
                    382,
                    page_tokens - 1,
                    page_tokens,
                    page_tokens + 1,
                    shards * page_tokens + 129,
                ):
                    with self.subTest(
                        page_tokens=page_tokens, shards=shards, length=length
                    ):
                        positions = torch.arange(length)
                        requests = torch.zeros_like(positions)
                        table = (
                            torch.tensor([2, 5])[:, None] * subpages
                            + torch.arange(subpages)
                        ).reshape(1, -1)
                        stores = []
                        for rank in range(shards):
                            adapter = MlaPageRRCacheGather(
                                page_tokens, shards, rank, kernel_page_tokens=128
                            )
                            slots = adapter.slot_mapping(positions, requests, table)
                            store = torch.full(
                                (6 * page_tokens,), -1, dtype=torch.int64
                            )
                            valid = slots >= 0
                            store[slots[valid]] = positions[valid]
                            stores.append(store)
                        pages = []
                        for page in range((length + page_tokens - 1) // page_tokens):
                            physical_id = (2, 5)[page // shards]
                            pages.append(
                                stores[page % shards][
                                    physical_id
                                    * page_tokens : (physical_id + 1)
                                    * page_tokens
                                ]
                            )
                        torch.testing.assert_close(
                            torch.cat(pages)[:length], positions, rtol=0, atol=0
                        )

    def _block_table(self, rank: int, *, dtype: torch.dtype) -> torch.Tensor:
        return torch.tensor(
            [
                [100 + rank * 10, 101 + rank * 10],
                [200 + rank * 10, 201 + rank * 10],
            ],
            dtype=dtype,
        )

    def _reference(
        self,
        positions: torch.Tensor,
        batch_indices: torch.Tensor,
        block_table: torch.Tensor,
        rank: int,
        shard_size: int,
    ) -> torch.Tensor:
        slots = []
        for position, batch_idx in zip(positions.tolist(), batch_indices.tolist()):
            global_page = position // self.PAGE_TOKENS
            if global_page % shard_size != rank:
                slots.append(-1)
                continue
            local_page = global_page // shard_size
            block_id = int(block_table[batch_idx, local_page])
            slots.append(block_id * self.PAGE_TOKENS + position % self.PAGE_TOKENS)
        return torch.tensor(slots, dtype=torch.int64)

    def test_all_ranks_match_boundary_mixed_batch_reference(self) -> None:
        positions = torch.tensor(
            [
                0,
                127,
                128,
                255,
                7 * 128 + 127,
                8 * 128,
                8 * 128 + 127,
                15 * 128 + 17,
                2 * 128 + 3,
                6 * 128 + 127,
                9 * 128 + 9,
            ],
            dtype=torch.int32,
        )
        batch_indices = torch.tensor(
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=torch.int32
        )
        for shard_size in (8, 16):
            owned_by_rank = []
            owned_pages_by_rank = []

            for rank in range(shard_size):
                with self.subTest(shard_size=shard_size, rank=rank):
                    block_table = self._block_table(rank, dtype=torch.int32)
                    actual = build_mla_page_rr_slot_mapping(
                        positions,
                        batch_indices,
                        block_table,
                        self.PAGE_TOKENS,
                        shard_size,
                        rank,
                    )
                    expected = self._reference(
                        positions, batch_indices, block_table, rank, shard_size
                    )
                    self.assertEqual(actual.dtype, torch.int64)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    owned_by_rank.append(actual >= 0)
                    owned_pages_by_rank.append(
                        {
                            (int(batch_idx), int(position) // self.PAGE_TOKENS)
                            for position, batch_idx, slot in zip(
                                positions.tolist(),
                                batch_indices.tolist(),
                                actual.tolist(),
                            )
                            if slot >= 0
                        }
                    )

            ownership_count = torch.stack(owned_by_rank).sum(dim=0)
            torch.testing.assert_close(
                ownership_count,
                torch.ones_like(ownership_count),
                rtol=0,
                atol=0,
            )
            replicated_pages = {
                (int(batch_idx), int(position) // self.PAGE_TOKENS)
                for position, batch_idx in zip(
                    positions.tolist(), batch_indices.tolist()
                )
            }
            self.assertEqual(set().union(*owned_pages_by_rank), replicated_pages)
            for left_rank in range(shard_size):
                for right_rank in range(left_rank + 1, shard_size):
                    self.assertTrue(
                        owned_pages_by_rank[left_rank].isdisjoint(
                            owned_pages_by_rank[right_rank]
                        )
                    )

    def test_partial_terminal_leaves_unused_tail_ranks_unwritten(self) -> None:
        positions = torch.tensor([0, 127, 128, 129], dtype=torch.int64)
        batch_indices = torch.zeros(4, dtype=torch.int64)
        owner_tables = {
            0: torch.tensor([[30]], dtype=torch.int64),
            1: torch.tensor([[31]], dtype=torch.int64),
        }

        actual_by_rank = []
        for rank in range(self.SHARD_SIZE):
            block_table = (
                owner_tables[rank]
                if rank in owner_tables
                else torch.tensor([[-1]], dtype=torch.int64)
            )
            actual_by_rank.append(
                build_mla_page_rr_slot_mapping(
                    positions,
                    batch_indices,
                    block_table,
                    self.PAGE_TOKENS,
                    self.SHARD_SIZE,
                    rank,
                )
            )

        torch.testing.assert_close(
            actual_by_rank[0],
            torch.tensor([30 * 128, 30 * 128 + 127, -1, -1]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            actual_by_rank[1],
            torch.tensor([-1, -1, 31 * 128, 31 * 128 + 1]),
            rtol=0,
            atol=0,
        )
        for rank in range(2, self.SHARD_SIZE):
            torch.testing.assert_close(
                actual_by_rank[rank],
                torch.full((4,), -1, dtype=torch.int64),
                rtol=0,
                atol=0,
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_mapping_matches_cpu_reference(self) -> None:
        positions = torch.tensor(
            [0, 127, 128, 8 * 128 + 23, 15 * 128 + 127], dtype=torch.int32
        )
        batch_indices = torch.tensor([0, 0, 0, 1, 1], dtype=torch.int32)
        block_table = self._block_table(0, dtype=torch.int32)
        expected = self._reference(
            positions,
            batch_indices,
            block_table,
            rank=0,
            shard_size=self.SHARD_SIZE,
        )

        actual = build_mla_page_rr_slot_mapping(
            positions.cuda(),
            batch_indices.cuda(),
            block_table.cuda(),
            self.PAGE_TOKENS,
            self.SHARD_SIZE,
            0,
        )

        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    def test_owner_page_requires_allocated_local_block(self) -> None:
        for unused_block in (-1, 0):
            with self.subTest(unused_block=unused_block):
                with self.assertRaisesRegex(RuntimeError, "owner page.*null or unused"):
                    build_mla_page_rr_slot_mapping(
                        torch.tensor([128], dtype=torch.int32),
                        torch.tensor([0], dtype=torch.int32),
                        torch.tensor([[unused_block]], dtype=torch.int32),
                        self.PAGE_TOKENS,
                        self.SHARD_SIZE,
                        1,
                    )

    def test_physical_padding_tail_skips_reserved_block_zero(self) -> None:
        actual = build_mla_page_rr_slot_mapping(
            torch.tensor([0, 1, 0, 1], dtype=torch.int32),
            torch.tensor([0, 0, 1, 1], dtype=torch.int32),
            torch.tensor([[17], [0]], dtype=torch.int32),
            self.PAGE_TOKENS,
            self.SHARD_SIZE,
            0,
            valid_token_count=2,
        )

        torch.testing.assert_close(
            actual,
            torch.tensor(
                [17 * self.PAGE_TOKENS, 17 * self.PAGE_TOKENS + 1, -1, -1],
                dtype=torch.int64,
            ),
            rtol=0,
            atol=0,
        )

    def test_owner_page_requires_sufficient_table_width(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "block table width"):
            build_mla_page_rr_slot_mapping(
                torch.tensor([8 * 128], dtype=torch.int64),
                torch.tensor([0], dtype=torch.int64),
                torch.tensor([[17]], dtype=torch.int64),
                self.PAGE_TOKENS,
                self.SHARD_SIZE,
                0,
            )

    def test_metadata_contract_fails_fast(self) -> None:
        positions = torch.tensor([0], dtype=torch.int32)
        batch_indices = torch.tensor([0], dtype=torch.int32)
        block_table = torch.tensor([[1]], dtype=torch.int32)

        invalid_calls = (
            (
                "positions must be 1D",
                (positions.view(1, 1), batch_indices, block_table, 128, 8, 0),
            ),
            (
                "batch_indices must be 1D",
                (positions, batch_indices.view(1, 1), block_table, 128, 8, 0),
            ),
            (
                "same length",
                (positions.repeat(2), batch_indices, block_table, 128, 8, 0),
            ),
            (
                "local_block_table must be 2D",
                (positions, batch_indices, block_table.view(-1), 128, 8, 0),
            ),
            (
                "same dtype",
                (positions.to(torch.int64), batch_indices, block_table, 128, 8, 0),
            ),
            (
                "integer dtype",
                (
                    positions.float(),
                    batch_indices.float(),
                    block_table.float(),
                    128,
                    8,
                    0,
                ),
            ),
            (
                "same device",
                (positions, batch_indices, block_table.to("meta"), 128, 8, 0),
            ),
        )
        for message, args in invalid_calls:
            with self.subTest(message=message):
                with self.assertRaisesRegex((TypeError, ValueError), message):
                    build_mla_page_rr_slot_mapping(*args)

    def test_position_and_batch_values_fail_fast(self) -> None:
        block_table = torch.tensor([[1]], dtype=torch.int64)
        with self.assertRaisesRegex(RuntimeError, "positions must be non-negative"):
            build_mla_page_rr_slot_mapping(
                torch.tensor([-1]),
                torch.tensor([0]),
                block_table,
                128,
                8,
                0,
            )
        with self.assertRaisesRegex(RuntimeError, "batch index out of range"):
            build_mla_page_rr_slot_mapping(
                torch.tensor([0]),
                torch.tensor([1]),
                block_table,
                128,
                8,
                0,
            )


class MlaPageRRCapacityTest(unittest.TestCase):
    def test_split_page_capacity_counts_kernel_columns(self):
        adapter = MlaPageRRCacheGather(1024, 8, 0, kernel_page_tokens=128)
        adapter.validate_block_table_capacity(torch.empty((1, 8)), (8192,))
        with self.assertRaisesRegex(RuntimeError, "rank-local block table"):
            adapter.validate_block_table_capacity(torch.empty((1, 8)), (8193,))
        adapter.validate_block_table_capacity(torch.empty((1, 16)), (8193,))
        non_owner = MlaPageRRCacheGather(1024, 8, 7, kernel_page_tokens=128)
        non_owner.validate_block_table_capacity(torch.empty((1, 0)), (1024,))

    def test_split_page_geometry_rejects_invalid_kernel_granularity(self):
        for physical, kernel in ((1024, 0), (1024, -1), (128, 256), (1024, 192)):
            with self.subTest(physical=physical, kernel=kernel), self.assertRaises(
                ValueError
            ):
                MlaPageRRCacheGather(physical, 8, 0, kernel_page_tokens=kernel)

    def test_adapter_validates_rank_local_capacity(self) -> None:
        adapter = MlaPageRRCacheGather(
            page_tokens=4,
            shard_size=2,
            shard_rank=1,
        )
        adapter.validate_block_table_capacity(
            torch.empty((2, 1), dtype=torch.int32),
            (5, 8),
        )
        with self.assertRaisesRegex(RuntimeError, "rank-local block table"):
            adapter.validate_block_table_capacity(
                torch.empty((2, 1), dtype=torch.int32),
                (13, 8),
            )


if __name__ == "__main__":
    unittest.main()
