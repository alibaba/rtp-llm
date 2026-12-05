"""Check Page-RR JIT reuse against the current owner-local table contract."""

import contextlib
import unittest
from itertools import accumulate
from types import SimpleNamespace

import torch

from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.page_rr_mla_metadata import (
    PageRRMlaMetadata,
)
from rtp_llm.models_py.triton_kernels.mla import page_rr

PAGE, KERNEL = 4096, 128


def source_table(batch, pages, tp, rank):
    """Enumerate owned logical pages independently of production slot helpers."""
    owned = list(range(rank, pages, tp))
    columns = len(owned) * (PAGE // KERNEL)
    host = torch.arange(1, batch * columns + 1, dtype=torch.int32).reshape(
        batch, columns
    )
    storage = torch.zeros((batch, columns + 5), dtype=torch.int32, device="cuda")
    table = storage[:, :columns]
    table.copy_(host)
    maps = []
    for request in range(batch):
        slots = {}
        for local_page, logical_page in enumerate(owned):
            for subpage in range(PAGE // KERNEL):
                physical = int(host[request, local_page * (PAGE // KERNEL) + subpage])
                for offset in range(KERNEL):
                    position = logical_page * PAGE + subpage * KERNEL + offset
                    slots[position] = physical * KERNEL + offset
        maps.append(slots)
    return table, maps


def _expected_slot(slots: dict[int, int], position: int) -> int:
    return slots[position] if position in slots else -1


@contextlib.contextmanager
def compile_attempts(kernel):
    """Count JIT lookups, including disk hits, rather than only compilation."""
    from triton import knobs

    kernel.device_caches.clear()
    attempts, previous = [], knobs.runtime.jit_cache_hook

    def listen(**event):
        if event["fn"].jit_function is kernel:
            attempts.append(event["key"])
        if previous is not None:
            return previous(**event)
        return None

    knobs.runtime.jit_cache_hook = listen
    try:
        yield attempts
    finally:
        knobs.runtime.jit_cache_hook = previous


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA/Triton")
class PageRRJitWarmupTest(unittest.TestCase):
    def test_prefill_request_shapes_reuse_jit(self):
        with compile_attempts(page_rr._prepare_prefill_metadata) as attempts:
            for lengths, pages in (([7], 2), ([0, 2, 7], 4)):
                batch = len(lengths)
                table, maps = source_table(batch, pages, 2, 1)
                prefixes = [PAGE - 2 + 3 * r for r in range(batch)]
                padding = [
                    r * max(lengths) + j - row
                    for row, (r, j) in enumerate(
                        (r, j) for r, n in enumerate(lengths) for j in range(n)
                    )
                ]
                valid_mask = torch.ones(sum(lengths), dtype=torch.bool, device="cuda")
                valid_mask[-1] = False
                inputs = SimpleNamespace(
                    is_warmup=False,
                    valid_token_mask=valid_mask,
                    input_lengths=torch.tensor(lengths, dtype=torch.int32),
                    prefix_lengths=torch.tensor(prefixes, dtype=torch.int32),
                    input_lengths_device=torch.tensor(
                        lengths, dtype=torch.int32, device="cuda"
                    ),
                    prefix_lengths_device=torch.tensor(
                        prefixes, dtype=torch.int32, device="cuda"
                    ),
                    cu_seqlens_device=torch.tensor(
                        list(accumulate([0] + lengths)),
                        dtype=torch.int32,
                        device="cuda",
                    ),
                    kv_cache_kernel_block_id_device=table,
                    padding_offset=torch.tensor(
                        padding, dtype=torch.int32, device="cuda"
                    ),
                )
                metadata = PageRRMlaMetadata(PAGE, KERNEL, 2, 1)
                metadata.prepare_prefill(inputs)
                expected = [
                    _expected_slot(maps[r], prefixes[r] + j)
                    for r, n in enumerate(lengths)
                    for j in range(n)
                ]
                expected[-1] = -1
                self.assertEqual(metadata.slot_mapping.cpu().tolist(), expected)
        self.assertEqual(len(attempts), 1, attempts)

    def test_decode_request_shapes_reuse_jit(self):
        for mtp in (False, True):
            with compile_attempts(page_rr._prepare_decode_metadata) as attempts:
                for batch, query, pages in ((1, 1, 2), (3, 4 if mtp else 1, 4)):
                    table, maps = source_table(batch, pages, 2, 1)
                    lengths = (
                        ([0] + [query] * (batch - 1))
                        if mtp and batch > 1
                        else [query] * batch
                    )
                    rows = batch * query
                    starts = [PAGE - 1 + r for r in range(batch)]
                    base = torch.tensor(starts, dtype=torch.int32, device="cuda")
                    inputs = SimpleNamespace(
                        input_lengths=torch.tensor(lengths, dtype=torch.int32),
                        is_target_verify=False,
                        is_draft_extend=mtp,
                        is_cuda_graph=False,
                        prefix_lengths_device=base,
                        sequence_lengths_plus_1_device=base + 1,
                        kv_cache_kernel_block_id_device=table,
                        cu_seqlens_device=torch.tensor(
                            list(accumulate([0] + lengths)),
                            dtype=torch.int32,
                            device="cuda",
                        ),
                        # Zero-length request slots are suppressed by cu_seqlens
                        # without compacting subsequent requests into their rows.
                        valid_token_mask=torch.ones(
                            rows, dtype=torch.bool, device="cuda"
                        ),
                    )
                    metadata = PageRRMlaMetadata(PAGE, KERNEL, 2, 1)
                    metadata.prepare_decode(inputs, query_rows=rows)
                    positions = [
                        starts[r] + j if j < n else 0
                        for r, n in enumerate(lengths)
                        for j in range(query)
                    ]
                    slots = [
                        _expected_slot(maps[r], starts[r] + j) if j < n else -1
                        for r, n in enumerate(lengths)
                        for j in range(query)
                    ]
                    self.assertEqual(
                        metadata.positions_d.cpu().tolist(),
                        positions,
                    )
                    self.assertEqual(
                        metadata.slot_mapping.cpu().tolist(),
                        slots,
                    )
            self.assertEqual(len(attempts), 1, attempts)

    def test_packed_draft_update_addresses_live_rows_on_graph_replay(self):
        table, maps = source_table(batch=3, pages=4, tp=2, rank=1)
        prefixes = [PAGE + 3, PAGE + 11, PAGE + 19]
        prefix = torch.tensor(prefixes, device="cuda", dtype=torch.int32)
        cu = torch.tensor([0, 3, 4, 5], device="cuda", dtype=torch.int32)
        mask = torch.arange(6, device="cuda") < 4
        inputs = SimpleNamespace(
            input_lengths=cu[1:] - cu[:-1],
            is_target_verify=False,
            is_draft_extend=True,
            is_cuda_graph=True,
            prefix_lengths_device=prefix,
            kv_cache_kernel_block_id_device=table,
            cu_seqlens_device=cu,
            valid_token_mask=mask,
        )
        metadata = PageRRMlaMetadata(PAGE, KERNEL, 2, 1)
        metadata.prepare_decode(inputs, query_rows=6, packed_draft_update=True)

        def check_rows(rows):
            padding = mask.numel() - len(rows)
            self.assertEqual(metadata.local_causal_lens.shape, (6, 1))
            self.assertEqual(
                metadata.positions_d.tolist(),
                [prefixes[request] + offset for request, offset in rows]
                + [0] * padding,
            )
            self.assertEqual(
                metadata.slot_mapping.tolist(),
                [maps[request][prefixes[request] + offset] for request, offset in rows]
                + [-1] * padding,
            )
            torch.testing.assert_close(
                metadata.query_block_tables[: len(rows)],
                table[[request for request, _ in rows]],
            )
            self.assertFalse(metadata.query_block_tables[len(rows) :].any().item())
            self.assertFalse(metadata.local_causal_lens[len(rows) :].any().item())

        check_rows([(0, 0), (0, 1), (0, 2), (1, 0)])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            metadata.prepare_decode(
                inputs, forbid_realloc=True, query_rows=6, packed_draft_update=True
            )
        cu.copy_(torch.tensor([0, 1, 1, 3], device="cuda", dtype=torch.int32))
        inputs.input_lengths.copy_(cu[1:] - cu[:-1])
        mask.copy_(torch.arange(6, device="cuda") < 3)
        graph.replay()
        check_rows([(0, 0), (2, 0), (2, 1)])

    def test_compact_target_verify_shapes_reuse_jit(self):
        query = 4
        with compile_attempts(page_rr._prepare_decode_metadata) as attempts:
            for batch, pages in ((1, 2), (3, 4)):
                table, maps = source_table(batch, pages, 2, 1)
                starts = [PAGE - 1 + r for r in range(batch)]
                base = torch.tensor(starts, dtype=torch.int32, device="cuda")
                inputs = SimpleNamespace(
                    input_lengths=torch.full((batch,), query, dtype=torch.int32),
                    is_target_verify=True,
                    is_draft_extend=False,
                    is_cuda_graph=False,
                    prefix_lengths_device=base,
                    kv_cache_kernel_block_id_device=table,
                )
                metadata = PageRRMlaMetadata(PAGE, KERNEL, 2, 1)
                for increment in (0, 1):
                    if increment:
                        base.add_(1)
                    metadata.prepare_decode(
                        inputs,
                        forbid_realloc=bool(increment),
                        query_rows=batch * query,
                        compact_queries=True,
                    )
                    positions = [
                        [start + increment + j for j in range(query)]
                        for start in starts
                    ]
                    # Count independently enumerated owner-local keys, including
                    # the query that straddles the first rank-1 ownership page.
                    lengths = [
                        [sum(key <= position for key in maps[r]) for position in row]
                        for r, row in enumerate(positions)
                    ]
                    self.assertEqual(metadata.local_causal_lens.shape, (batch, query))
                    self.assertEqual(metadata.local_causal_lens.dtype, torch.int32)
                    self.assertEqual(metadata.local_causal_lens.cpu().tolist(), lengths)
                    self.assertEqual(metadata.local_seq_lens.shape, (batch,))
                    self.assertEqual(metadata.local_seq_lens.dtype, torch.int32)
                    self.assertTrue(metadata.local_seq_lens.is_contiguous())
                    self.assertEqual(
                        metadata.local_seq_lens.cpu().tolist(),
                        [max(row) for row in lengths],
                    )
                    self.assertEqual(metadata.global_causal_lens.shape, (batch,))
                    self.assertEqual(metadata.global_causal_lens.dtype, torch.int32)
                    self.assertTrue(metadata.global_causal_lens.is_contiguous())
                    self.assertEqual(
                        metadata.global_causal_lens.cpu().tolist(),
                        [row[-1] + 1 for row in positions],
                    )
                    self.assertEqual(metadata.query_block_tables.shape, table.shape)
                    self.assertEqual(metadata.query_block_tables.dtype, torch.int32)
                    self.assertTrue(metadata.query_block_tables.is_contiguous())
                    self.assertEqual(
                        metadata.query_block_tables.cpu().tolist(), table.cpu().tolist()
                    )
                    self.assertEqual(
                        metadata.positions_d.cpu().tolist(),
                        [position for row in positions for position in row],
                    )
                    self.assertEqual(
                        metadata.slot_mapping.cpu().tolist(),
                        [
                            _expected_slot(maps[r], position)
                            for r, row in enumerate(positions)
                            for position in row
                        ],
                    )
        self.assertEqual(len(attempts), 1, attempts)


if __name__ == "__main__":
    unittest.main()
