"""Draft Graph replay over a sealed Host Main prefix."""

import unittest

import torch

from rtp_llm.models.qwen4_exp.qwen4_exp_cache_tags import (
    INDEXER_KV_TAG,
    INDEXER_STATE_TAG,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.draft_prefill_graph import (
    DraftPrefillGraphReplay,
)

MAIN_TAG = "main"
PAGE = 128
POOL = 64
COLUMNS = 6
CAPACITY = 2
# prefix 391 sits in page 3 (391 // 128 == 3), so pages 0-2 are sealable and
# page 3 still receives this step's writes.
PREFIX = 3 * PAGE + 7
WRITE_PAGE = PREFIX // PAGE


class _Impl:
    """Records that the replay entry reached the per-group preparation."""

    def __init__(self):
        self.prepared = 0

    def prepare_cuda_graph(self, inputs):
        self.prepared += 1


class _GroupInputs:
    def __init__(self, lengths, prefixes, table, *, host_pages=None, generations=None,
                 row_errors=None):
        self.input_lengths = lengths
        self.prefix_lengths = prefixes
        self.input_lengths_device = lengths
        self.prefix_lengths_device = prefixes
        self.kv_cache_kernel_block_id = table
        self.kv_cache_kernel_block_id_device = table
        self.kv_cache_block_id_device = table
        self.kv_cache_block_id = table
        self.combo_position_ids = torch.zeros(CAPACITY, dtype=torch.int32)
        self.cu_seqlens = None
        self.cu_seqlens_device = None
        self.cu_kv_seqlens_device = None
        self.is_prefill = True
        self.qsa_host_pages = host_pages
        self.qsa_host_row_generations = generations
        self.qsa_host_row_errors = row_errors


def _directory(rows, sealed_columns, generation, *, stale=False, drop=False):
    """Build the uint8 HostGatherPage directory the model hands to the kernels."""
    records = torch.zeros((rows, COLUMNS, 4), dtype=torch.int64)
    for row in range(rows):
        for column in sealed_columns:
            if drop:
                continue
            records[row, column, 0] = 0x7F000000 + column  # mapped address
            records[row, column, 1] = 11 + column  # page generation
            records[row, column, 2] = PAGE * 64  # payload bytes
            records[row, column, 3] = generation[row] + (1 if stale else 0)
    return records.view(torch.uint8).reshape(rows, COLUMNS, 32)


class DraftHostPrefixTest(unittest.TestCase):
    def _replay(self, *, sealed, stale=False, drop=False, host_backed=True):
        # One live row whose first `sealed` Main pages were sealed to Host:
        # the Coordinator cleared those Device slots to NULL_BLOCK_IDX.
        lengths = torch.tensor([1, 0], dtype=torch.int32)
        prefixes = torch.tensor([PREFIX, 0], dtype=torch.int32)
        rows = lengths.numel()
        main_table = torch.zeros((rows, COLUMNS), dtype=torch.int32)
        main_table[0, :4] = torch.tensor([11, 12, 13, 14], dtype=torch.int32)
        main_table[0, :sealed] = -1
        side_table = torch.full((rows, COLUMNS), 1, dtype=torch.int32)
        generation = [71, 72]
        row_errors = torch.zeros(rows, dtype=torch.int32)
        host_pages = (
            _directory(rows, range(sealed), generation, stale=stale, drop=drop)
            if host_backed
            else None
        )
        main = _GroupInputs(
            lengths,
            prefixes,
            main_table,
            host_pages=host_pages,
            generations=torch.tensor(generation, dtype=torch.int64) if host_backed else None,
            row_errors=row_errors,
        )
        groups = {
            MAIN_TAG: main,
            INDEXER_KV_TAG: _GroupInputs(lengths, prefixes, side_table),
            INDEXER_STATE_TAG: _GroupInputs(lengths, prefixes, side_table),
        }
        cu = torch.tensor([0, 1, 1], dtype=torch.int32)
        for value in groups.values():
            value.cu_seqlens_device = cu
            value.cu_seqlens = cu
        impl = _Impl()
        bounds = [
            (MAIN_TAG, POOL, PAGE, False),
            (INDEXER_KV_TAG, POOL, PAGE // 4, True),
            (INDEXER_STATE_TAG, POOL, PAGE, False),
        ]
        replay = DraftPrefillGraphReplay({MAIN_TAG: impl}, bounds, 1, CAPACITY)
        replay.prepare_cuda_graph(groups)
        return impl, row_errors

    def test_sealed_host_prefix_replays_through_the_draft_entry(self):
        # Device-only history is the pre-existing baseline.
        impl, errors = self._replay(sealed=0)
        self.assertEqual(impl.prepared, 1)
        self.assertEqual(errors.tolist(), [0, 0])
        # Three sealed Host pages plus the resident page holding the writes.
        impl, errors = self._replay(sealed=WRITE_PAGE)
        self.assertEqual(impl.prepared, 1)
        self.assertEqual(errors.tolist(), [0, 0])

    def test_sealing_the_write_position_page_rejects_the_replay(self):
        # prefix=391, length=1: page 3 holds position 391, so it must stay
        # resident even though pages 0-2 are already on Host.
        self.assertEqual(WRITE_PAGE, 3)
        with self.assertRaises(RuntimeError):
            self._replay(sealed=WRITE_PAGE + 1)

    def test_stale_or_missing_host_records_fail_only_their_row(self):
        # A lease that moved on is a liveness fact about this request. The
        # replay proceeds and the row carries the verdict for the reader.
        impl, errors = self._replay(sealed=WRITE_PAGE, stale=True)
        self.assertEqual(impl.prepared, 1)
        self.assertEqual(errors.tolist(), [2, 0])
        impl, errors = self._replay(sealed=WRITE_PAGE, drop=True)
        self.assertEqual(impl.prepared, 1)
        self.assertEqual(errors.tolist(), [3, 0])

    def test_device_only_group_keeps_rejecting_a_cleared_page(self):
        # Without a Host directory the same cleared slot is unreadable.
        with self.assertRaises(RuntimeError):
            self._replay(sealed=WRITE_PAGE, host_backed=False)

    def test_sealed_pages_must_be_a_prefix(self):
        lengths = torch.tensor([1, 0], dtype=torch.int32)
        prefixes = torch.tensor([PREFIX, 0], dtype=torch.int32)
        table = torch.tensor(
            [[11, -1, 13, 14, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=torch.int32
        )
        generation = [71, 72]
        main = _GroupInputs(
            lengths,
            prefixes,
            table,
            host_pages=_directory(2, [1], generation),
            generations=torch.tensor(generation, dtype=torch.int64),
            row_errors=torch.zeros(2, dtype=torch.int32),
        )
        side = _GroupInputs(lengths, prefixes, torch.ones((2, COLUMNS), dtype=torch.int32))
        groups = {MAIN_TAG: main, INDEXER_KV_TAG: side, INDEXER_STATE_TAG: side}
        cu = torch.tensor([0, 1, 1], dtype=torch.int32)
        for value in groups.values():
            value.cu_seqlens_device = cu
        bounds = [
            (MAIN_TAG, POOL, PAGE, False),
            (INDEXER_KV_TAG, POOL, PAGE // 4, True),
            (INDEXER_STATE_TAG, POOL, PAGE, False),
        ]
        replay = DraftPrefillGraphReplay({MAIN_TAG: _Impl()}, bounds, 1, CAPACITY)
        with self.assertRaises(RuntimeError):
            replay.prepare_cuda_graph(groups)


if __name__ == "__main__":
    unittest.main()
