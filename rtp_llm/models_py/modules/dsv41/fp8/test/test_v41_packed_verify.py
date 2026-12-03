"""Packed target geometry, physical cache ownership and live graph metadata."""

import itertools
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from rtp_llm.models_py.modules.dsv41.attn_type import DECODER_SWA_KV, SWA_KV
from rtp_llm.models_py.modules.dsv41.fp8.decode.packed_metadata import (
    allocate_packed_decode_metadata,
    packed_execution_shape,
    packed_pool_slots,
    packed_row_mapping,
    update_packed_decode_metadata,
)


def _fixture(device, lengths=(1, 2, 6)):
    batch = len(lengths)
    groups, width = packed_execution_shape(batch, sum(lengths))
    specs = {SWA_KV: (256, 128, 5), DECODER_SWA_KV: (140, 128, 5)}
    meta = allocate_packed_decode_metadata(
        max_batch_size=groups,
        request_capacity=batch,
        q_len=width,
        window_size=128,
        head_dim=512,
        max_seq_len=640,
        compress_ratios=[0],
        index_topk=512,
        device=torch.device(device),
        paged_pool_specs=specs,
    )
    lens = torch.tensor(lengths, dtype=torch.int32, device=device)
    prefixes = torch.tensor(
        list(itertools.islice(itertools.cycle((127, 255, 7, 510)), batch)),
        dtype=torch.int32,
        device=device,
    )
    inputs = SimpleNamespace(
        input_lengths=torch.full((batch,), -123, dtype=torch.int32),
        prefix_lengths=torch.full((batch,), -456, dtype=torch.int32),
        input_lengths_device=lens,
        prefix_lengths_device=prefixes,
        cu_seqlens_device=torch.cat((lens.new_zeros(1), lens.cumsum(0).int())),
    )
    tables = {
        tag: torch.arange(1, batch * 5 + 1, dtype=torch.int32, device=device).reshape(
            batch, 5
        )
        + index * batch * 5
        for index, tag in enumerate(specs)
    }
    entries = {tag: spec[0] for tag, spec in specs.items()}
    spans = {tag: spec[1] for tag, spec in specs.items()}
    return meta, inputs, tables, entries, spans


_CAPACITY_CASES = {
    4: (
        (4, [1, 3, 6, 6]),
        (3, [6, 6, 4, 0]),
        (3, [4, 6, 6, 0]),
        (1, [6, 4, 4, 2]),
        (3, [2, 4, 6, 4]),  # Legacy fixed3 fake geometry remains valid.
        (4, [6, 6, 3, 1]),
        # W=8 then W=7: a long live prefix must never borrow the padded request's KV blocks.
        (3, [9, 1, 2, 4]),
        (3, [1, 8, 3, 4]),
    ),
    8: (
        (8, [4] * 8),
        (5, [6, 6, 6, 6, 6, 2, 0, 0]),
        (8, [1, 1, 3, 5, 6, 6, 4, 6]),
    ),
    16: ((9, [6] * 9 + [4, 4, 2, 0, 0, 0, 0]),),
}


def _capacity_fixture(device, batch, width=4):
    specs = {SWA_KV: (256, 128, 5), DECODER_SWA_KV: (140, 128, 5)}
    meta = allocate_packed_decode_metadata(
        max_batch_size=batch,
        q_len=width,
        window_size=128,
        head_dim=512,
        max_seq_len=640,
        compress_ratios=[0],
        index_topk=512,
        device=torch.device(device),
        paged_pool_specs=specs,
    )
    inputs = SimpleNamespace(
        input_lengths_device=torch.full(
            (batch,), width, dtype=torch.int32, device=device
        ),
        prefix_lengths_device=torch.zeros(batch, dtype=torch.int32, device=device),
        cu_seqlens_device=torch.arange(batch + 1, dtype=torch.int32, device=device)
        * width,
    )
    tables = {
        tag: torch.zeros((batch, 5), dtype=torch.int32, device=device) for tag in specs
    }
    return meta, inputs, tables, specs


def _set_capacity_case(inputs, tables, live, lengths, step):
    device = inputs.input_lengths_device.device
    batch = len(lengths)
    prefixes = [7 + 3 * request + 5 * step for request in range(live)]
    prefixes += [0] * (batch - live)
    inputs.input_lengths_device.copy_(torch.tensor(lengths, device=device))
    inputs.prefix_lengths_device.copy_(torch.tensor(prefixes, device=device))
    inputs.cu_seqlens_device.copy_(
        torch.tensor([0, *itertools.accumulate(lengths)], device=device)
    )
    for tag_index, table in enumerate(tables.values()):
        blocks = (torch.arange(batch, device=device) + step).remainder(batch) + 1
        blocks += tag_index * batch
        table.copy_(blocks[:, None].expand_as(table))
        table[live:].zero_()
    return prefixes


def _capacity_oracle(lengths, prefixes, tables, entries, spans, live):
    # Explicit request-major enumeration is independent of device prefix-search.
    return [
        [
            request,
            prefix + offset,
            int(request < live),
            (
                int(tables[SWA_KV][request, (prefix + offset) // spans[SWA_KV]])
                * entries[SWA_KV]
                + (prefix + offset) % entries[SWA_KV]
                if request < live
                else -1
            ),
        ]
        for request, (length, prefix) in enumerate(zip(lengths, prefixes))
        for offset in range(length)
    ]


class PackedVerifyCPU(unittest.TestCase):
    def test_nonintegral_shapes_keep_query_ownership_and_inactive_request_slots(self):
        for lengths, groups, width in (
            (
                [9, 2, 2, 4],
                17,
                1,
            ),  # tail crosses the first live request's block boundary
            ([1, 3, 3, 6], 13, 1),  # prime token count
            ([2, 3, 3, 6], 7, 2),  # largest admissible exact divisor is 2
            ([2, 4, 3, 6], 5, 3),
            ([3, 4, 3, 6], 4, 4),  # historical divisible shape
        ):
            with self.subTest(lengths=lengths):
                args = _fixture("cpu", lengths)
                meta, inputs, tables, entries, spans = args
                update_packed_decode_metadata(*args, valid_request_count=3)
                self.assertEqual((meta.batch_size, meta.q_len_per_req), (groups, width))
                self.assertEqual(meta.total_tokens, sum(lengths))
                padding = groups - len(lengths)
                for view in (meta, meta.decoder_swa_metadata):
                    self.assertEqual(view.packed_request_capacity, 4)
                    self.assertEqual(
                        view.input_lengths.tolist(), lengths + [0] * padding
                    )
                    self.assertEqual(
                        view.decode_cu_seq_per_req.tolist(),
                        [0, *itertools.accumulate(lengths)] + [sum(lengths)] * padding,
                    )
                    self.assertEqual(
                        view.start_pos.tolist(), [127, 255, 7, 510] + [0] * padding
                    )
                    self.assertEqual(
                        view.decode_seq_start_per_req.tolist(), view.start_pos.tolist()
                    )
                    self.assertEqual(
                        view.valid_requests.tolist(),
                        [True] * 3 + [False] * (groups - 3),
                    )
                self.assertEqual(
                    meta.req_id_per_token.tolist(),
                    [
                        request
                        for request, length in enumerate(lengths)
                        for _ in range(length)
                    ],
                )
                for tag, src in tables.items():
                    dst = meta.pool_block_tables[tag]
                    torch.testing.assert_close(dst[:4], src)
                    self.assertEqual(torch.count_nonzero(dst[4:]).item(), 0)

    def test_capacity_commit_maps_real_rows_and_skips_partial_zero_ghosts(self):
        from rtp_llm.models_py.model_desc.deepseek_v41_base_dspark_model import (
            DeepSeekV4DSparkModel,
        )
        from rtp_llm.models_py.speculative.dspark_proposer_mixin import map_context_rows

        for live, lengths in (
            (3, [6, 6, 4, 0]),
            (5, [6, 6, 6, 6, 6, 2, 0, 0]),
            (9, [6] * 9 + [4, 4, 2, 0, 0, 0, 0]),
        ):
            with self.subTest(live=live, graph_batch=len(lengths)):
                lens = torch.tensor(lengths, dtype=torch.int32)
                starts = lens.cumsum(0).int() - lens
                prefixes = [11 + 7 * request for request in range(live)]
                ends = torch.tensor(
                    [prefix + length for prefix, length in zip(prefixes, lengths)]
                    + [0] * (len(lengths) - live),
                    dtype=torch.int32,
                )
                real_rows = sum(lengths[:live])
                req, positions = map_context_rows(starts, lens, ends, sum(lengths))
                expected = [
                    (request, prefix + offset)
                    for request, (prefix, length) in enumerate(zip(prefixes, lengths))
                    for offset in range(length)
                ]
                self.assertEqual(
                    list(zip(req[:real_rows].tolist(), positions[:real_rows].tolist())),
                    expected,
                )
                table = torch.arange(1, len(lengths) + 1, dtype=torch.int32)[:, None]
                table[live:].zero_()
                slots = DeepSeekV4DSparkModel._global_pool_slots(
                    table, req, positions, 134, 256
                )
                self.assertEqual(
                    slots[:real_rows].tolist(),
                    [
                        (request + 1) * 134 + position % 134
                        for request, position in expected
                    ],
                )
                # Positive physical ghost lengths have negative committed
                # positions; zero ghosts map no rows. Neither may write KV.
                self.assertTrue(positions[real_rows:].lt(0).all())
                self.assertTrue(slots[real_rows:].eq(-1).all())

    def test_capacity_metadata_also_accepts_zero_and_one_budget_banks(self):
        for width, lengths in ((1, [2, 1, 1, 0]), (2, [3, 3, 2, 0])):
            meta, inputs, tables, specs = _capacity_fixture("cpu", 4, width)
            prefixes = _set_capacity_case(inputs, tables, 3, lengths, 0)
            entries = {tag: spec[0] for tag, spec in specs.items()}
            spans = {tag: spec[1] for tag, spec in specs.items()}
            update_packed_decode_metadata(
                meta, inputs, tables, entries, spans, valid_request_count=3
            )
            expected = _capacity_oracle(lengths, prefixes, tables, entries, spans, 3)
            self.assertEqual(meta.total_tokens, 4 * width)
            self.assertEqual(
                meta.req_id_per_token.tolist(), [row[0] for row in expected]
            )
            self.assertEqual(meta.position_ids.tolist(), [row[1] for row in expected])
            self.assertEqual(meta.valid_requests.tolist(), [True, True, True, False])

    def test_capacity_reuse_keeps_partial_and_zero_ghosts_unallocated(self):
        for batch, cases in _CAPACITY_CASES.items():
            meta, inputs, tables, specs = _capacity_fixture("cpu", batch)
            entries = {tag: spec[0] for tag, spec in specs.items()}
            spans = {tag: spec[1] for tag, spec in specs.items()}
            pointers = [meta.position_ids.data_ptr(), meta.req_id_per_token.data_ptr()]
            for step, (live, lengths) in enumerate(cases):
                with self.subTest(batch=batch, live=live, lengths=lengths):
                    self.assertEqual(sum(lengths), batch * 4)
                    prefixes = _set_capacity_case(inputs, tables, live, lengths, step)
                    update_packed_decode_metadata(
                        meta, inputs, tables, entries, spans, valid_request_count=live
                    )
                    expected = _capacity_oracle(
                        lengths, prefixes, tables, entries, spans, live
                    )
                    actual = torch.stack(
                        (
                            meta.req_id_per_token,
                            meta.position_ids,
                            meta.valid_requests[meta.req_id_per_token.long()].int(),
                            meta.pool_write_slot_mappings[SWA_KV].int(),
                        ),
                        dim=1,
                    )
                    torch.testing.assert_close(
                        actual.long(), torch.tensor(expected), rtol=0, atol=0
                    )
                    self.assertEqual(meta.total_tokens, batch * 4)
                    self.assertEqual(meta.q_len_per_req, 4)
                    self.assertEqual(
                        pointers,
                        [
                            meta.position_ids.data_ptr(),
                            meta.req_id_per_token.data_ptr(),
                        ],
                    )
                    real_q = sum(lengths[:live])
                    for writes in meta.pool_write_slot_mappings.values():
                        self.assertTrue(writes[real_q:].eq(-1).all())
                    self.assertTrue(meta.swa_global_slots[real_q:].eq(-1).all())
                    self.assertTrue(
                        meta.decoder_swa_metadata.swa_global_slots[real_q:].eq(-1).all()
                    )

    def test_device_live_count_updates_padding_without_scalar_readback(self):
        meta, inputs, tables, entries, spans = _fixture("cpu")
        live = torch.tensor(3, dtype=torch.int32)
        mask_pointer = meta.valid_requests.data_ptr()
        for count in (3, 0, 2, 1, 3):
            live.fill_(count)
            with (
                mock.patch.object(
                    torch.Tensor,
                    "__int__",
                    side_effect=AssertionError("scalar readback"),
                ),
                mock.patch.object(
                    torch.Tensor, "item", side_effect=AssertionError("scalar readback")
                ),
                mock.patch.object(
                    torch.Tensor,
                    "__bool__",
                    side_effect=AssertionError("scalar readback"),
                ),
            ):
                update_packed_decode_metadata(
                    meta, inputs, tables, entries, spans, valid_request_count=live
                )
            self.assertEqual(meta.valid_requests.data_ptr(), mask_pointer)
            self.assertEqual(
                meta.valid_requests.tolist(), [i < count for i in range(3)]
            )
            self.assertIs(meta.decoder_swa_metadata.valid_requests, meta.valid_requests)
        for bad_count in (
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor(2, dtype=torch.int64),
            torch.tensor(2.0),
        ):
            with self.assertRaisesRegex(ValueError, "contiguous device int32"):
                update_packed_decode_metadata(
                    meta, inputs, tables, entries, spans, valid_request_count=bad_count
                )

    def test_budget_metadata_banks_keep_rank_and_padding_state_independent(self):
        # Each captured budget owns a different static token capacity. Updating
        # one rank/budget must neither resize it nor overwrite another graph's
        # request/position/cache metadata when async preparation switches back.
        banks = {
            (rank, budget): _fixture("cpu", (budget + 1,) * 4)
            for rank in range(2)
            for budget in range(6)
        }

        def watched(meta):
            return (
                meta.position_ids,
                meta.req_id_per_token,
                meta.input_lengths,
                meta.valid_requests,
                meta.swa_global_slots,
                meta.decoder_swa_metadata.swa_global_slots,
                *meta.pool_block_tables.values(),
                *meta.pool_write_slot_mappings.values(),
            )

        pointers = {}
        snapshots = {}
        for key, (meta, inputs, tables, entries, spans) in banks.items():
            update_packed_decode_metadata(meta, inputs, tables, entries, spans)
            pointers[key] = [value.data_ptr() for value in watched(meta)]
            snapshots[key] = [value.clone() for value in watched(meta)]

        layouts = ([1, 1], [1, 3], [1, 2, 6], [2, 4, 6], [4, 6], [6])
        for step, budgets in enumerate(
            ((0, 5), (4, 1), (1, 3), (5, 0), (2, 4), (3, 2), (0, 5))
        ):
            for rank, budget in enumerate(budgets):
                with self.subTest(step=step, rank=rank, budget=budget):
                    key = (rank, budget)
                    meta, inputs, tables, entries, spans = banks[key]
                    real_lengths = list(layouts[budget])
                    if step % 2:
                        real_lengths.reverse()
                    live = len(real_lengths)
                    lengths = real_lengths + [budget + 1] * (4 - live)
                    prefixes = [7 + 31 * rank + 9 * step + b for b in range(live)]
                    prefixes += [0] * (4 - live)
                    inputs.input_lengths_device.copy_(torch.tensor(lengths))
                    inputs.prefix_lengths_device.copy_(torch.tensor(prefixes))
                    inputs.cu_seqlens_device.copy_(
                        torch.tensor([0, *itertools.accumulate(lengths)])
                    )
                    for index, table in enumerate(tables.values()):
                        table.fill_(1 + index * 100 + rank * 30 + step * 3)
                        table[live:].zero_()

                    update_packed_decode_metadata(
                        meta,
                        inputs,
                        tables,
                        entries,
                        spans,
                        valid_request_count=live,
                    )
                    expected = [
                        (request, prefix + offset)
                        for request, (length, prefix) in enumerate(
                            zip(lengths, prefixes)
                        )
                        for offset in range(length)
                    ]
                    self.assertEqual(
                        list(
                            zip(
                                meta.req_id_per_token.tolist(),
                                meta.position_ids.tolist(),
                            )
                        ),
                        expected,
                    )
                    self.assertEqual(
                        meta.valid_requests.tolist(),
                        [True] * live + [False] * (4 - live),
                    )
                    self.assertEqual(
                        [value.data_ptr() for value in watched(meta)], pointers[key]
                    )
                    self.assertIs(
                        meta.decoder_swa_metadata.input_lengths, meta.input_lengths
                    )
                    real_rows = sum(real_lengths)
                    for tag, writes in meta.pool_write_slot_mappings.items():
                        expected_writes = [
                            (
                                int(tables[tag][request, position // spans[tag]])
                                * entries[tag]
                                + position % entries[tag]
                                if request < live
                                else -1
                            )
                            for request, position in expected
                        ]
                        self.assertEqual(writes.tolist(), expected_writes)
                    self.assertTrue(meta.swa_global_slots[real_rows:].eq(-1).all())
                    self.assertTrue(
                        meta.decoder_swa_metadata.swa_global_slots[real_rows:]
                        .eq(-1)
                        .all()
                    )
                    snapshots[key] = [value.clone() for value in watched(meta)]
                    for other_key, (other_meta, *_rest) in banks.items():
                        for actual, previous in zip(
                            watched(other_meta), snapshots[other_key]
                        ):
                            torch.testing.assert_close(actual, previous, rtol=0, atol=0)

    def test_zero_budget_and_full_width_keep_exact_request_positions(self):
        for lengths in ((1, 1, 1), (6, 6, 6)):
            meta, inputs, tables, entries, spans = _fixture("cpu", lengths)
            update_packed_decode_metadata(meta, inputs, tables, entries, spans)
            self.assertEqual(meta.total_tokens, sum(lengths))
            self.assertEqual(meta.q_len_per_req, lengths[0])
            self.assertEqual(
                meta.position_ids.tolist(),
                [
                    int(inputs.prefix_lengths_device[b]) + j
                    for b, length in enumerate(lengths)
                    for j in range(length)
                ],
            )

    def test_all_integral_budget_layouts_include_zero_one_and_gamma(self):
        for batch in range(1, 5):
            prefixes = [127, 255, 7, 510][:batch]
            for lengths in itertools.product(range(1, 7), repeat=batch):
                if sum(lengths) % batch:
                    continue
                request, positions, cu = packed_row_mapping(
                    torch.tensor(lengths), torch.tensor(prefixes), sum(lengths)
                )
                expected = [
                    (b, prefixes[b] + offset)
                    for b, length in enumerate(lengths)
                    for offset in range(length)
                ]
                self.assertEqual(
                    list(zip(request.tolist(), positions.tolist())), expected
                )
                self.assertEqual(cu[-1].item(), sum(lengths))

    def test_page_and_ring_mapping_uses_real_request_not_execution_group(self):
        request, positions, _ = packed_row_mapping(
            torch.tensor([1, 5]), torch.tensor([127, 255]), 6
        )
        table = torch.tensor([[7, 9, 0, 11], [17, 19, 23, 29]])
        actual = packed_pool_slots(table, request, positions, 140, 128)
        expected = [
            int(table[b, p // 128]) * 140 + p % 140 for b, p in zip(request, positions)
        ]
        self.assertEqual(actual.tolist(), expected)
        uniform = torch.arange(2).repeat_interleave(3)
        self.assertFalse(
            torch.equal(actual, packed_pool_slots(table, uniform, positions, 140, 128))
        )
        table[1, 2] = 0
        self.assertEqual(
            packed_pool_slots(table, request, positions, 140, 128)[-1].item(), -1
        )

    def test_metadata_rebuild_changes_layout_at_fixed_addresses(self):
        meta, inputs, tables, entries, spans = _fixture("cpu")
        watched = (
            meta.position_ids,
            meta.req_id_per_token,
            meta.swa_global_slots,
            meta.input_lengths,
        )
        pointers = [tensor.data_ptr() for tensor in watched]
        for lengths in ([1, 2, 6], [6, 2, 1], [3, 3, 3]):
            inputs.input_lengths_device.copy_(torch.tensor(lengths))
            inputs.cu_seqlens_device.copy_(
                torch.tensor([0, *itertools.accumulate(lengths)])
            )
            update_packed_decode_metadata(
                meta, inputs, tables, entries, spans, valid_request_count=2
            )
            self.assertEqual([tensor.data_ptr() for tensor in watched], pointers)
            expected = [b for b, length in enumerate(lengths) for _ in range(length)]
            self.assertEqual(meta.req_id_per_token.tolist(), expected)
            self.assertEqual(meta.valid_requests.tolist(), [True, True, False])
            self.assertIs(meta.decoder_swa_metadata.input_lengths, meta.input_lengths)
            self.assertIs(
                meta.decoder_swa_metadata.req_id_per_token, meta.req_id_per_token
            )
            self.assertFalse(
                torch.equal(
                    meta.swa_global_slots, meta.decoder_swa_metadata.swa_global_slots
                )
            )
            for row, b in enumerate(expected):
                position = int(meta.position_ids[row])
                valid_positions = range(max(0, position - 127), position + 1)
                for tag, selected in (
                    (SWA_KV, meta),
                    (DECODER_SWA_KV, meta.decoder_swa_metadata),
                ):
                    oracle = [
                        int(tables[tag][b, p // 128]) * entries[tag] + p % entries[tag]
                        for p in valid_positions
                    ]
                    oracle += [-1] * (128 - len(oracle))
                    self.assertEqual(selected.swa_global_slots[row].tolist(), oracle)


class PackedTaggedTableCapacityCPU(unittest.TestCase):
    @staticmethod
    def _fixture(bounded=True):
        from rtp_llm.models_py.modules.dsv41.fp8.decode.decode_fmha_impl import (
            DSv4DecodeFmhaImplConfigFP8,
        )
        from rtp_llm.ops.compute_ops import PyAttentionInputs

        # Live TP1 service: physical reserve expands to a 34-column native
        # kernel table; the former max_seq/kernel+1 estimate was only 33.
        geometry = {
            SWA_KV: (160, 256),
            "global_kv_2": (64, 128),
            "indexer_kv": (128, 128),
            "csa_state": (4, 256),
            "global_kv_1": (128, 128),
            DECODER_SWA_KV: (160, 256),
        }
        if not bounded:
            geometry.pop(DECODER_SWA_KV)
        config = DSv4DecodeFmhaImplConfigFP8(
            max_batch_size=4,
            q_len=3,
            window_size=128,
            head_dim=512,
            max_seq_len=4096,
            compress_ratios=[0],
            index_topk=512,
            paged_pool_specs={tag: (*shape, 33) for tag, shape in geometry.items()},
            group_tags=list(geometry),
            packed_target_verify=True,
        )
        tagged = {}
        for index, tag in enumerate(geometry):
            attn = PyAttentionInputs()
            attn.input_lengths = torch.tensor([1, 2, 3, 6], dtype=torch.int32)
            attn.prefix_lengths = torch.tensor([127, 255, 510, 4090], dtype=torch.int32)
            attn.cu_seqlens_device = torch.tensor([0, 1, 3, 6, 12], dtype=torch.int32)
            attn.kv_cache_kernel_block_id_device = (
                torch.arange(1, 137, dtype=torch.int32).reshape(4, 34) + index * 1000
            )
            attn.is_target_verify = True
            attn.is_packed_target_verify = True
            tagged[tag] = attn
        return config, tagged

    def _assert_swa_slots(self, meta, tagged):
        children = [(SWA_KV, meta)]
        if DECODER_SWA_KV in tagged:
            children.append((DECODER_SWA_KV, meta.decoder_swa_metadata))
        for tag, selected in children:
            table = tagged[tag].kv_cache_kernel_block_id_device
            requests = meta.req_id_per_token.tolist()
            positions = meta.position_ids.tolist()
            expected = [
                (
                    int(table[r, p // 256]) * 160 + p % 160
                    if table[r, p // 256] > 0
                    else -1
                )
                for r, p in zip(requests, positions)
            ]
            self.assertEqual(meta.pool_write_slot_mappings[tag].tolist(), expected)
            # Last real position is 4095; native reserve columns are retained
            # byte-for-byte but do not enter valid request reads/writes.
            for row, (request, position) in enumerate(zip(requests, positions)):
                visible = range(max(0, position - 127), position + 1)
                expected_reads = [
                    (
                        int(table[request, p // 256]) * 160 + p % 160
                        if table[request, p // 256] > 0
                        else -1
                    )
                    for p in visible
                ]
                expected_reads += [-1] * (128 - len(expected_reads))
                self.assertEqual(
                    selected.swa_global_slots[row].tolist(), expected_reads
                )

    def test_prime_capture_keeps_request_count_separate_from_compute_shape(self):
        from rtp_llm.models_py.modules.dsv41.fp8.decode.decode_fmha_impl import (
            DSv4DecodeFmhaImplFP8,
        )

        config, tagged = self._fixture()
        config.max_batch_size, config.q_len = 13, 1
        config.packed_request_capacity = 4
        for attn in tagged.values():
            attn.input_lengths.copy_(torch.tensor([1, 3, 3, 6]))
            attn.cu_seqlens_device.copy_(torch.tensor([0, 1, 4, 7, 13]))
        impl = DSv4DecodeFmhaImplFP8(config, torch.device("cpu"), tagged)
        self.assertEqual(impl.cuda_graph_valid_request_count_device.item(), 4)
        self._assert_swa_slots(impl.metadata, tagged)
        impl.prepare_cuda_graph(tagged, valid_request_count=2)
        self.assertEqual(
            impl.metadata.valid_requests.tolist(), [True] * 2 + [False] * 11
        )
        with self.assertRaisesRegex(ValueError, "captured batch"):
            impl.prepare_cuda_graph(tagged, valid_request_count=5)

    def test_captured_packed_preparation_consumes_live_device_count(self):
        from rtp_llm.models_py.modules.dsv41.fp8.decode.decode_fmha_impl import (
            DSv4DecodeFmhaImplFP8,
        )

        config, tagged = self._fixture()
        impl = DSv4DecodeFmhaImplFP8(config, torch.device("cpu"), tagged)
        self.assertFalse(impl.cuda_graph_preparation_in_graph)
        count = impl.cuda_graph_valid_request_count_device
        for live in (3, 1, 0, 4):
            count.fill_(live)
            with (
                mock.patch("torch.cuda.is_current_stream_capturing", return_value=True),
                mock.patch.object(
                    torch.Tensor,
                    "__int__",
                    side_effect=AssertionError("scalar readback"),
                ),
                mock.patch.object(
                    torch.Tensor, "item", side_effect=AssertionError("scalar readback")
                ),
                mock.patch.object(
                    torch.Tensor,
                    "__bool__",
                    side_effect=AssertionError("scalar readback"),
                ),
            ):
                impl.prepare_in_graph(tagged)
            self.assertTrue(impl.cuda_graph_preparation_in_graph)
            self.assertEqual(
                impl.metadata.valid_requests.tolist(), [i < live for i in range(4)]
            )
        with mock.patch.object(impl, "_update_replay_metadata") as update:
            impl.prepare_cuda_graph(tagged, valid_request_count=count)
            update.assert_not_called()

    def test_real_tagged_constructor_and_replay_preserve_full_native_table(self):
        from rtp_llm.models_py.modules.dsv41.fp8.decode.decode_fmha_impl import (
            DSv4DecodeFmhaImplFP8,
        )

        config, tagged = self._fixture()
        impl = DSv4DecodeFmhaImplFP8(config, torch.device("cpu"), tagged)
        meta = impl.metadata
        pointers = {
            tag: value.data_ptr() for tag, value in meta.pool_block_tables.items()
        }
        for tag, value in meta.pool_block_tables.items():
            self.assertEqual(tuple(value.shape), (4, 34))
            torch.testing.assert_close(
                value, tagged[tag].kv_cache_kernel_block_id_device
            )
        self._assert_swa_slots(meta, tagged)
        for attn in tagged.values():
            attn.input_lengths.copy_(torch.tensor([6, 3, 2, 1]))
            attn.prefix_lengths.copy_(torch.tensor([510, 1023, 2047, 4090]))
            attn.cu_seqlens_device.copy_(torch.tensor([0, 6, 9, 11, 12]))
            attn.kv_cache_kernel_block_id_device.add_(10000)
            attn.kv_cache_kernel_block_id_device[3].zero_()
        impl.prepare_cuda_graph(tagged, valid_request_count=3)
        self.assertEqual(meta.valid_requests.tolist(), [True, True, True, False])
        for tag, value in meta.pool_block_tables.items():
            self.assertEqual(value.data_ptr(), pointers[tag])
            torch.testing.assert_close(
                value, tagged[tag].kv_cache_kernel_block_id_device
            )
        self._assert_swa_slots(meta, tagged)

    def test_eager_uses_same_native_capacity_and_rejects_missing_unknown_or_growth(
        self,
    ):
        from rtp_llm.models_py.modules.dsv41.decode.forward import build_metadata_eager
        from rtp_llm.models_py.modules.dsv41.kv_cache_utils import (
            as_tagged_attention_inputs,
        )

        config, tagged = self._fixture()
        args = SimpleNamespace(
            max_seq_len=4096,
            v41_config=object(),
            window_size=128,
            head_dim=512,
            compress_ratios=[0],
            n_layers=1,
            index_topk=512,
        )
        meta = build_metadata_eager(
            args,
            as_tagged_attention_inputs(tagged),
            torch.device("cpu"),
            config.paged_pool_specs,
            fp8_kv_cache=True,
            total_tokens=12,
        )
        self._assert_swa_slots(meta, tagged)
        tables = {
            tag: value.kv_cache_kernel_block_id_device for tag, value in tagged.items()
        }
        entries = {tag: spec[0] for tag, spec in config.paged_pool_specs.items()}
        spans = {tag: spec[1] for tag, spec in config.paged_pool_specs.items()}
        attn = as_tagged_attention_inputs(tagged)
        for bad, message in (
            (
                {tag: value for tag, value in tables.items() if tag != SWA_KV},
                "complete block table for swa_kv",
            ),
            (
                {**tables, "unregistered_pool": torch.ones(4, 34)},
                "unknown block table tags",
            ),
            (
                {**tables, SWA_KV: torch.ones(4, 35)},
                "swa_kv: src_shape=\\(4, 35\\), dst_shape=\\(4, 34\\)",
            ),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                update_packed_decode_metadata(meta, attn, bad, entries, spans)
        for tag, value in meta.pool_block_tables.items():
            self.assertEqual(value.shape[1], 34)
            torch.testing.assert_close(value, tables[tag])

    def test_unbounded_layout_without_decoder_swa_uses_native_capacity(self):
        from rtp_llm.models_py.modules.dsv41.decode.forward import build_metadata_eager
        from rtp_llm.models_py.modules.dsv41.fp8.decode.decode_fmha_impl import (
            DSv4DecodeFmhaImplFP8,
        )
        from rtp_llm.models_py.modules.dsv41.kv_cache_utils import (
            as_tagged_attention_inputs,
        )

        config, tagged = self._fixture(bounded=False)
        impl = DSv4DecodeFmhaImplFP8(config, torch.device("cpu"), tagged)
        impl.prepare_cuda_graph(tagged, valid_request_count=4)
        self.assertIsNone(impl.metadata.decoder_swa_metadata)
        self._assert_swa_slots(impl.metadata, tagged)
        args = SimpleNamespace(
            max_seq_len=4096,
            v41_config=object(),
            window_size=128,
            head_dim=512,
            compress_ratios=[0],
            n_layers=1,
            index_topk=512,
        )
        eager = build_metadata_eager(
            args,
            as_tagged_attention_inputs(tagged),
            torch.device("cpu"),
            config.paged_pool_specs,
            fp8_kv_cache=True,
            total_tokens=12,
        )
        self.assertIsNone(eager.decoder_swa_metadata)
        self.assertEqual(set(eager.pool_block_tables), set(tagged))
        for tag, value in eager.pool_block_tables.items():
            self.assertEqual(tuple(value.shape), (4, 34))
            torch.testing.assert_close(value, impl.metadata.pool_block_tables[tag])
        self._assert_swa_slots(eager, tagged)

    def test_eager_metadata_tracks_changing_budget_for_same_requests(self):
        from rtp_llm.models_py.modules.dsv41.decode.forward import build_metadata_eager
        from rtp_llm.models_py.modules.dsv41.kv_cache_utils import (
            as_tagged_attention_inputs,
        )

        config, tagged = self._fixture()
        args = SimpleNamespace(
            max_seq_len=4096,
            v41_config=object(),
            window_size=128,
            head_dim=512,
            compress_ratios=[0],
            n_layers=1,
            index_topk=512,
        )
        # Keep B=4 and the physical tables fixed while crossing every average
        # budget, including shrinking after full width and returning to b=2.
        for lengths, width in (
            ([1, 2, 3, 6], 3),
            ([1, 1, 1, 1], 1),
            ([1, 1, 1, 5], 2),
            ([4, 6, 5, 5], 5),
            ([6, 6, 6, 6], 6),
            ([2, 6, 3, 5], 4),
            ([1, 3, 3, 6], 1),
            ([2, 3, 3, 6], 2),
            ([6, 3, 2, 1], 3),
        ):
            with self.subTest(lengths=lengths):
                for attn in tagged.values():
                    attn.input_lengths.copy_(torch.tensor(lengths))
                    attn.cu_seqlens_device.copy_(
                        torch.tensor([0, *itertools.accumulate(lengths)])
                    )
                meta = build_metadata_eager(
                    args,
                    as_tagged_attention_inputs(tagged),
                    torch.device("cpu"),
                    config.paged_pool_specs,
                    fp8_kv_cache=True,
                    total_tokens=sum(lengths),
                )
                self.assertFalse(meta.is_cuda_graph)
                self.assertEqual(meta.q_len_per_req, width)
                self.assertEqual(meta.batch_size, sum(lengths) // width)
                self.assertEqual(meta.packed_request_capacity, 4)
                self.assertEqual(meta.total_tokens, sum(lengths))
                self.assertEqual(
                    meta.req_id_per_token.tolist(),
                    [r for r, length in enumerate(lengths) for _ in range(length)],
                )
                self._assert_swa_slots(meta, tagged)


class PackedHiddenHandoffCPU(unittest.TestCase):
    @staticmethod
    def _capture(rows, capacity=None):
        from rtp_llm.models_py.modules.dsv41.transformer import V4Transformer

        capture = SimpleNamespace(
            layers=[None] * 40,
            _mtp_hidden_buffer=torch.full((capacity or rows, 6), -999.0),
            _mtp_hidden_valid_tokens=111,
        )
        V4Transformer.set_aux_hidden_capture_layer_ids(capture, (37, 38, 39))
        return capture

    def test_capture_hc_mean_layer_columns_and_explicit_graph_rows(self):
        from rtp_llm.models_py.model_desc.deepseek_v41_base_model import DeepSeekV4Model
        from rtp_llm.models_py.modules.dsv41.transformer import V4Transformer

        capture = self._capture(9, capacity=12)
        address = capture._mtp_hidden_buffer.data_ptr()
        # Arrival order deliberately differs from the configured column order.
        for rows, shape in ((9, (3, 3, 4, 2)), (6, (6, 4, 2))):
            expected = []
            for layer in (39, 37, 38):
                base = torch.arange(rows * 2).reshape(rows, 1, 2).float()
                hidden = base + torch.tensor([0, 2, 8, 14]).view(1, 4, 1)
                hidden += 100 * layer + rows
                V4Transformer.capture_aux_hidden(capture, layer, hidden.reshape(shape))
            for layer in (37, 38, 39):
                expected.append(
                    torch.arange(rows * 2).reshape(rows, 2) + 100 * layer + rows + 6
                )
            expected = torch.cat(expected, dim=-1).float()
            view = DeepSeekV4Model.get_mtp_target_hidden_states(
                SimpleNamespace(v4=capture), rows
            )
            torch.testing.assert_close(view, expected, rtol=0, atol=0)
            self.assertEqual(view.data_ptr(), address)
            self.assertEqual(capture._mtp_hidden_valid_tokens, 111)
            # Explicit graph row count cannot expose stale capacity/tail rows.
            self.assertEqual(tuple(view.shape), (rows, 6))
        self.assertTrue((capture._mtp_hidden_buffer[9:] == -999).all())

    def test_packed_capture_matches_selected_dense_aux_for_same_layer_inputs(self):
        from rtp_llm.models_py.modules.dsv41.transformer import V4Transformer

        dense = self._capture(12)
        packed = self._capture(6)
        # Real requests [1, 5] cross the artificial execution-group boundary.
        rows = torch.tensor([0, 6, 7, 8, 9, 10])
        for layer in (38, 39, 37):
            hidden = torch.arange(12 * 4 * 2).float().reshape(2, 6, 4, 2)
            hidden = hidden * (layer - 35) + layer * 100
            selected = hidden.flatten(0, 1).index_select(0, rows)
            V4Transformer.capture_aux_hidden(dense, layer, hidden)
            V4Transformer.capture_aux_hidden(
                packed, layer, selected.reshape(2, 3, 4, 2)
            )
        torch.testing.assert_close(
            packed._mtp_hidden_buffer,
            dense._mtp_hidden_buffer.index_select(0, rows),
            rtol=0,
            atol=0,
        )
        self.assertFalse(
            torch.equal(packed._mtp_hidden_buffer, dense._mtp_hidden_buffer[:6])
        )

    def test_real_decode_loop_captures_layer_input_before_inplace_update(self):
        from unittest.mock import patch

        from rtp_llm.models_py.modules.dsv41.decode import forward as decode
        from rtp_llm.models_py.modules.dsv41.transformer import V4Transformer

        class Layer:
            def __init__(self, layer_id):
                self.layer_id = layer_id
                self.engram = None
                self.engram_hashes = None

            def forward_decode(self, hidden, *args, **kwargs):
                return hidden.add_(self.layer_id + 1)

        capture = self._capture(9)
        capture.layers = [Layer(i) for i in range(5)]
        V4Transformer.set_aux_hidden_capture_layer_ids(capture, (1, 3, 4))
        capture.capture_aux_hidden = (
            lambda layer, hidden: V4Transformer.capture_aux_hidden(
                capture, layer, hidden
            )
        )
        capture._note_aux_hidden_rows = (
            lambda rows, is_cuda_graph: V4Transformer._note_aux_hidden_rows(
                capture, rows, is_cuda_graph
            )
        )
        capture._hc_head_reduce = lambda hidden: hidden.mean(dim=-2)
        capture.norm = lambda hidden: hidden
        original = torch.arange(3 * 3 * 4 * 2).reshape(3, 3, 4, 2).float()
        meta = SimpleNamespace(batch_size=3, q_len_per_req=3, is_cuda_graph=True)
        with (
            patch.object(decode._rt, "ENABLED", False),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch.object(
                decode, "prepare_model_gate_routing_metadata", return_value=None
            ),
            patch.object(
                decode, "forward_decode_layer", wraps=decode.forward_decode_layer
            ) as forward,
        ):
            decode.forward_layers(
                capture,
                None,
                torch.arange(9),
                meta,
                expert_token_counts=None,
                prepare_hidden_fn=lambda **kwargs: original.clone(),
            )
        pooled = original.mean(dim=-2).reshape(9, 2)
        expected = torch.cat([pooled + delta for delta in (1, 6, 10)], dim=-1)
        torch.testing.assert_close(capture._mtp_hidden_buffer, expected, rtol=0, atol=0)
        # Capture the resolved layer entry through the callback without forcing
        # the preceding layer to materialize its delayed MHC output.
        self.assertEqual(
            [c.kwargs["preserve_output"] for c in forward.call_args_list],
            [False, False, False, False, False],
        )
        self.assertEqual(
            [c.kwargs["capture_input"] is not None for c in forward.call_args_list],
            [False, True, False, True, True],
        )
        self.assertEqual(capture._mtp_hidden_valid_tokens, 111)

    def test_capture_to_commit_preserves_rows_after_reorder_shrink_and_padding(self):
        from rtp_llm.models_py.model_desc.deepseek_v41_base_dspark_model import (
            DeepSeekV4DSparkModel,
        )
        from rtp_llm.models_py.modules.dsv41.transformer import V4Transformer

        model = DeepSeekV4DSparkModel.__new__(DeepSeekV4DSparkModel)
        model.kv_cache = None
        model._dspark_commit_cp_enabled = False
        model._dspark_aux_feature_dim = model._dspark_hidden_dim = 6
        model.combine_hidden_states = lambda features: features
        seen = []
        model.commit_feature_rows = (
            lambda hidden, req, pos, ends, inputs, **kwargs: seen.append(
                (hidden.clone(), req.tolist(), pos.tolist(), ends.tolist())
            )
        )
        capture = self._capture(18, capacity=19)
        address = capture._mtp_hidden_buffer.data_ptr()
        # True request identity is encoded in features. Host mirrors are poison;
        # device metadata is mutated in place at equal shape on the first two calls.
        lens_buffer = torch.zeros(3, dtype=torch.int32)
        prefix_buffer = torch.zeros(3, dtype=torch.int32)
        rounds = [
            ([41, 7, 9], [1, 2, 6], [127, 255, 7]),
            ([9, 41, 7], [6, 1, 2], [10, 128, 256]),
            ([9, 41, 7], [1, 1, 1], [10, 128, 256]),
            ([9, 41, 7], [1, 1, 4], [10, 128, 256]),
            ([9, 41, 7], [6, 6, 6], [10, 128, 256]),
            ([9, 41, 7], [6, 3, 6], [10, 128, 256]),
            ([9, 41, 7], [5, 1, 6], [10, 128, 256]),
            ([9, 41, 7], [6, 1, 2], [10, 128, 256]),
            ([7, 9], [1, 5], [258, 11]),
            ([7], [1], [259]),
            ([9], [6], [16]),
        ]
        for identities, lengths, prefixes in rounds:
            batch = len(lengths)
            rows = [
                (request, prefixes[request] + offset, stable)
                for request, (stable, length) in enumerate(zip(identities, lengths))
                for offset in range(length)
            ]
            for layer in (39, 37, 38):
                values = torch.tensor(
                    [
                        [
                            stable * 100 + pos * 2 + channel + layer
                            for channel in range(2)
                        ]
                        for _, pos, stable in rows
                    ]
                ).float()
                hidden = values[:, None, :] + torch.tensor([0, 2, 4, 6]).view(1, 4, 1)
                V4Transformer.capture_aux_hidden(capture, layer, hidden)
            lens_buffer[:batch].copy_(torch.tensor(lengths))
            prefix_buffer[:batch].copy_(torch.tensor(prefixes))
            attn = SimpleNamespace(
                input_lengths=torch.full((batch,), 777, dtype=torch.int32),
                prefix_lengths=torch.full((batch,), 888, dtype=torch.int32),
                input_lengths_device=lens_buffer[:batch],
                prefix_lengths_device=prefix_buffer[:batch],
                context_parallel_info=None,
            )
            # One graph-capacity tail row must be masked by the real row windows.
            inputs = SimpleNamespace(
                attention_inputs=attn,
                input_hiddens=capture._mtp_hidden_buffer[: len(rows) + 1],
            )
            model.run_commit_step(inputs, torch.device("cpu"))
            actual, req, positions, ends = seen[-1]
            self.assertEqual(req, [row[0] for row in rows] + [-1])
            self.assertEqual(positions, [row[1] for row in rows] + [-1])
            self.assertEqual(ends, [p + n for p, n in zip(prefixes, lengths)])
            expected = torch.tensor(
                [
                    [
                        stable * 100 + pos * 2 + channel + layer + 3
                        for layer in (37, 38, 39)
                        for channel in range(2)
                    ]
                    for _, pos, stable in rows
                ]
            ).float()
            torch.testing.assert_close(actual[:-1], expected, rtol=0, atol=0)
            self.assertEqual(capture._mtp_hidden_buffer.data_ptr(), address)

    def test_next_proposal_anchor_and_visible_context_follow_accepted_prefix(self):
        from rtp_llm.models_py.model_desc.deepseek_v41_base_dspark_model import (
            DeepSeekV4DSparkModel,
        )

        model = DeepSeekV4DSparkModel.__new__(DeepSeekV4DSparkModel)
        model.kv_cache = None
        model._dspark_width = model._dspark_query_width = model._gen_num_per_cycle = 5
        model._dspark_noise_token_id = 123
        model._v4_args = SimpleNamespace(window_size=128)
        observed = []
        model.forward_query_block = (
            lambda ids, pos, prefixes, active, *args: observed.append(
                (ids.clone(), pos.clone(), prefixes.clone(), active.clone())
            )
        )
        model.compute_draft_outputs = lambda hidden: hidden
        # Previous lengths [1,2,6] and accepted [0,0,5] produce prefix advances
        # [1,1,6]. Reorder and shrink to request C, A; correction/bonus is anchor.
        prefixes = torch.tensor([13, 128], dtype=torch.int32)
        anchors = torch.tensor([[9003, 91, 92, 93, 94], [9001, 81, 82, 83, 84]])
        attn = SimpleNamespace(
            prefix_lengths=torch.tensor([-99, -99]), prefix_lengths_device=prefixes
        )
        model.run_propose_step(
            SimpleNamespace(input_ids=anchors.flatten(), attention_inputs=attn),
            None,
            torch.device("cpu"),
        )
        ids, positions, actual_prefix, active = observed[-1]
        self.assertEqual(
            ids.tolist(), [[9003, 123, 123, 123, 123], [9001, 123, 123, 123, 123]]
        )
        self.assertEqual(
            positions.tolist(), [[13, 14, 15, 16, 17], [128, 129, 130, 131, 132]]
        )
        table = torch.tensor([[9, 19], [41, 51]], dtype=torch.int32)
        slots, lengths = model._build_noncausal_indices(
            actual_prefix, active, table, 256, 256
        )
        for request, prefix in enumerate(prefixes.tolist()):
            visible = range(max(0, prefix - 128), prefix + 5)
            expected = [int(table[request, p // 256]) * 256 + p % 256 for p in visible]
            expected += [-1] * (slots.shape[-1] - len(expected))
            for query in range(5):
                self.assertEqual(slots[request * 5 + query].tolist(), expected)
            self.assertEqual(lengths[request].item(), min(prefix, 128) + 5)


class PackedVerifyCUDA(unittest.TestCase):
    @torch.inference_mode()
    def test_fractional_replay_reads_and_writes_only_current_request_pages(self):
        # b=3.4 gives C=18 (6 x 3) and prime C=71 (71 x 1) for these buckets.
        for group, capacity in ((4, 18), (16, 71)):
            with self.subTest(group=group):
                initial = [
                    capacity // group + (r < capacity % group) for r in range(group)
                ]
                args = _fixture("cuda", initial)
                meta, inputs, tables, entries, spans = args
                live = inputs.input_lengths_device.new_tensor(group)
                update_packed_decode_metadata(*args, valid_request_count=live)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    update_packed_decode_metadata(*args, valid_request_count=live)

                for step, batch in enumerate((group, 1, group - 1, group)):
                    drafts = (34 * batch + 9) // 10
                    lengths = [
                        1 + min(5, max(0, drafts - 5 * ((r + step) % batch)))
                        for r in range(batch)
                    ]
                    real_rows = sum(lengths)
                    lengths += [
                        min(5, max(0, capacity - real_rows - 5 * ghost))
                        for ghost in range(group - batch)
                    ]
                    prefixes = [
                        (127, 255, 383, 1)[(r + step) % 4] for r in range(batch)
                    ]
                    prefixes += [0] * (group - batch)
                    for tensor, values in (
                        (inputs.input_lengths_device, lengths),
                        (inputs.prefix_lengths_device, prefixes),
                        (inputs.cu_seqlens_device, [0, *itertools.accumulate(lengths)]),
                    ):
                        tensor.copy_(tensor.new_tensor(values))
                    live.fill_(batch)
                    pages = {}
                    for pool, (tag, table) in enumerate(tables.items()):
                        # Distinct physical pages for every request, column and pool.
                        # Rotate both axes so stale graph bindings pick a wrong page.
                        ids = torch.arange(1, table.numel() + 1).reshape(table.shape)
                        ids = ids.roll((step, -step), (0, 1)) + pool * table.numel()
                        ids[batch:] = 0
                        pages[tag] = ids.tolist()
                        table.copy_(ids)
                    graph.replay()

                    # Enumerate the original requests, without using device owners,
                    # cumulative lengths, or the slot translator under test.
                    queries = [
                        (r, prefixes[r] + offset)
                        for r, length in enumerate(lengths)
                        for offset in range(length)
                    ]
                    self.assertEqual(len(queries), capacity)
                    self.assertEqual(
                        meta.req_id_per_token.tolist(), [r for r, _ in queries]
                    )
                    for tag, view in (
                        (SWA_KV, meta),
                        (DECODER_SWA_KV, meta.decoder_swa_metadata),
                    ):

                        def slot(owner, pos):
                            if owner >= batch:
                                return -1
                            page = pages[tag][owner][pos // spans[tag]]
                            return page * entries[tag] + pos % entries[tag]

                        writes = [slot(r, pos) for r, pos in queries]
                        windows = []
                        for r, pos in queries:
                            start = max(0, pos + 1 - meta.window_size)
                            window = [slot(r, t) for t in range(start, pos + 1)]
                            window.extend([-1] * (meta.window_size - len(window)))
                            windows.append(window)
                        self.assertEqual(
                            meta.pool_write_slot_mappings[tag].tolist(), writes
                        )
                        self.assertEqual(
                            view.swa_global_slots.reshape(capacity, -1).tolist(),
                            windows,
                        )

    @torch.inference_mode()
    def test_prime_capacity_graph_keeps_four_request_slots_for_thirteen_rows(self):
        lengths = [1, 3, 3, 6]
        args = _fixture("cuda", lengths)
        meta, inputs, tables, entries, spans = args
        live = torch.tensor(4, dtype=torch.int32, device="cuda")
        update_packed_decode_metadata(*args, valid_request_count=live)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            update_packed_decode_metadata(*args, valid_request_count=live)
        for lengths, count in (([6, 2, 4, 1], 4), ([3, 5, 5, 0], 3)):
            inputs.input_lengths_device.copy_(torch.tensor(lengths, device="cuda"))
            inputs.cu_seqlens_device.copy_(
                torch.tensor([0, *itertools.accumulate(lengths)], device="cuda")
            )
            live.fill_(count)
            tables[SWA_KV].add_(1)
            graph.replay()
            self.assertEqual(meta.input_lengths.tolist(), lengths + [0] * 9)
            self.assertEqual(
                meta.valid_requests.tolist(), [True] * count + [False] * (13 - count)
            )
            request, positions, _ = packed_row_mapping(
                inputs.input_lengths_device, inputs.prefix_lengths_device, 13
            )
            torch.testing.assert_close(meta.req_id_per_token.long(), request)
            torch.testing.assert_close(meta.position_ids.long(), positions)
            expected = packed_pool_slots(
                tables[SWA_KV], request, positions, entries[SWA_KV], spans[SWA_KV]
            )
            torch.testing.assert_close(
                meta.pool_write_slot_mappings[SWA_KV].long(), expected
            )
            self.assertEqual(
                torch.count_nonzero(meta.pool_block_tables[SWA_KV][4:]).item(), 0
            )

    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("SM10x CUDA required")

    @torch.inference_mode()
    def test_capacity_replay_matches_eager_metadata_and_fp8_kv_bytes(self):
        from rtp_llm.models_py.modules.dsv41.fp8.decode.write_swa import (
            decode_write_swa_fp8,
        )

        for batch, cases in _CAPACITY_CASES.items():
            with self.subTest(captured_batch=batch):
                meta, inputs, tables, specs = _capacity_fixture("cuda", batch)
                eager, _, _, _ = _capacity_fixture("cuda", batch)
                entries = {tag: spec[0] for tag, spec in specs.items()}
                spans = {tag: spec[1] for tag, spec in specs.items()}
                live_count = torch.tensor(batch, dtype=torch.int32, device="cuda")
                kv = torch.zeros((batch * 4, 512), dtype=torch.bfloat16, device="cuda")
                pools = {
                    tag: torch.full(
                        (2 * batch + 1, count, 584),
                        165,
                        dtype=torch.uint8,
                        device="cuda",
                    )
                    for tag, count in entries.items()
                }
                eager_pools = {tag: pool.clone() for tag, pool in pools.items()}

                def execute(selected, selected_pools):
                    update_packed_decode_metadata(
                        selected,
                        inputs,
                        tables,
                        entries,
                        spans,
                        valid_request_count=live_count,
                    )
                    for tag, pool in selected_pools.items():
                        decode_write_swa_fp8(
                            kv,
                            selected.pool_write_slot_mappings[tag],
                            pool,
                            batch,
                            4,
                            512,
                        )
                    return torch.stack(
                        (
                            selected.req_id_per_token,
                            selected.position_ids,
                            selected.valid_requests[
                                selected.req_id_per_token.long()
                            ].int(),
                            selected.pool_write_slot_mappings[SWA_KV].int(),
                        ),
                        dim=1,
                    )

                _set_capacity_case(inputs, tables, batch, [4] * batch, 0)
                execute(meta, pools)  # Compile before capture.
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = execute(meta, pools)
                for pool in pools.values():
                    pool.fill_(165)
                pointers = (meta.position_ids.data_ptr(), output.data_ptr())
                for step, (live, lengths) in enumerate(cases):
                    prefixes = _set_capacity_case(inputs, tables, live, lengths, step)
                    live_count.fill_(live)
                    kv.copy_(
                        (
                            torch.arange(batch * 4 * 512, device="cuda").reshape_as(kv)
                            % 97
                            + 1
                            + step
                        )
                        .to(torch.bfloat16)
                        .div_(32)
                    )
                    graph.replay()
                    expected_output = execute(eager, eager_pools)
                    torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
                    oracle = _capacity_oracle(
                        lengths,
                        prefixes,
                        {tag: table.cpu() for tag, table in tables.items()},
                        entries,
                        spans,
                        live,
                    )
                    torch.testing.assert_close(
                        output.long().cpu(), torch.tensor(oracle), rtol=0, atol=0
                    )
                    self.assertEqual(
                        pointers, (meta.position_ids.data_ptr(), output.data_ptr())
                    )
                    for tag, pool in pools.items():
                        # Compare every byte, including untouched blocks and the
                        # reserved block0; same-slot rewrites must stay idempotent.
                        torch.testing.assert_close(
                            pool, eager_pools[tag], rtol=0, atol=0
                        )
                        self.assertTrue(pool[0].eq(165).all().item())
                    real_q = sum(lengths[:live])
                    for writes in meta.pool_write_slot_mappings.values():
                        self.assertTrue(writes[real_q:].eq(-1).all().item())

    @torch.inference_mode()
    def test_packed_preparation_captures_device_live_count(self):
        meta, inputs, tables, entries, spans = _fixture("cuda")
        live = torch.tensor(3, dtype=torch.int32, device="cuda")
        # Warm up allocations and capture the same metadata update invoked by
        # prepare_in_graph, including the live-count device input.
        update_packed_decode_metadata(
            meta, inputs, tables, entries, spans, valid_request_count=live
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            update_packed_decode_metadata(
                meta, inputs, tables, entries, spans, valid_request_count=live
            )
            valid = meta.valid_requests.clone()
            positions = meta.position_ids.clone()
            requests = meta.req_id_per_token.clone()
        for lengths, count in (([6, 2, 1], 2), ([3, 3, 3], 0), ([1, 2, 6], 3)):
            inputs.input_lengths_device.copy_(torch.tensor(lengths, device="cuda"))
            inputs.cu_seqlens_device.copy_(
                torch.tensor([0, *itertools.accumulate(lengths)], device="cuda")
            )
            live.fill_(count)
            graph.replay()
            expected_request, expected_positions, _ = packed_row_mapping(
                inputs.input_lengths_device, inputs.prefix_lengths_device, 9
            )
            torch.testing.assert_close(requests.long(), expected_request)
            torch.testing.assert_close(positions.long(), expected_positions)
            self.assertEqual(valid.tolist(), [i < count for i in range(3)])

    @torch.inference_mode()
    def test_graph_reads_changed_request_lengths_and_page_tables(self):
        meta, inputs, tables, entries, spans = _fixture("cuda")
        update_packed_decode_metadata(meta, inputs, tables, entries, spans)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            positions = meta.position_ids.clone()
            requests = meta.req_id_per_token.clone()
            slots = meta.swa_global_slots.clone()
            decoder_slots = meta.decoder_swa_metadata.swa_global_slots.clone()
        for lengths, live in (
            ([1, 2, 6], 3),
            ([6, 2, 1], 2),
            ([3, 3, 3], 1),
            ([2, 6, 1], 3),
        ):
            inputs.input_lengths_device.copy_(torch.tensor(lengths, device="cuda"))
            inputs.cu_seqlens_device.copy_(
                torch.tensor([0, *itertools.accumulate(lengths)], device="cuda")
            )
            inputs.prefix_lengths_device.add_(1)
            for table in tables.values():
                table.copy_(table.roll(1, dims=1))
            update_packed_decode_metadata(
                meta, inputs, tables, entries, spans, valid_request_count=live
            )
            graph.replay()
            torch.testing.assert_close(positions, meta.position_ids, rtol=0, atol=0)
            torch.testing.assert_close(requests, meta.req_id_per_token, rtol=0, atol=0)
            torch.testing.assert_close(slots, meta.swa_global_slots, rtol=0, atol=0)
            torch.testing.assert_close(
                decoder_slots,
                meta.decoder_swa_metadata.swa_global_slots,
                rtol=0,
                atol=0,
            )

    @torch.inference_mode()
    def test_compressor_matches_dense_selected_prefix_cache_bytes(self):
        from rtp_llm.models_py.modules.dsv41.attn_type import CSA_STATE, INDEXER_KV
        from rtp_llm.models_py.modules.dsv41.fp8 import _v41_decode_global as producer
        from rtp_llm.models_py.modules.dsv41.fp8.test.test_v41_decode_global import (
            _case,
            _clone_case,
        )

        for lengths, ratio in itertools.product(((1, 2, 6), (2, 3, 6)), (1, 2)):
            groups, width = packed_execution_shape(len(lengths), sum(lengths))
            dense = _case("cuda", ratio, len(lengths), 6)
            packed = _clone_case(dense)
            chosen = torch.tensor(
                [b * 6 + j for b, length in enumerate(lengths) for j in range(length)],
                device="cuda",
            )
            packed.x = (
                dense.x.flatten(0, 1)
                .index_select(0, chosen)
                .reshape(groups, width, -1)
                .contiguous()
            )
            packed.req_ids = dense.req_ids.index_select(0, chosen)
            packed.positions = dense.positions.index_select(0, chosen)
            pad = groups - len(lengths)
            packed_lengths = torch.nn.functional.pad(
                torch.tensor(lengths, device="cuda"), (0, pad)
            )
            packed.starts = torch.nn.functional.pad(dense.starts, (0, pad))
            packed.owner._block_tables_by_type = {
                tag: torch.nn.functional.pad(table, (0, 0, 0, pad))
                for tag, table in packed.owner._block_tables_by_type.items()
            }
            initial = {
                tag: pool.clone() for tag, pool in packed.owner._test_pools.items()
            }
            self.assertTrue(
                producer.try_produce_global(
                    dense.owner, dense.x, dense.positions, dense.req_ids, dense.starts
                )
            )
            self.assertTrue(
                producer.try_produce_global(
                    packed.owner,
                    packed.x,
                    packed.positions,
                    packed.req_ids,
                    packed.starts,
                    input_lengths=packed_lengths,
                )
            )
            for tag, actual in packed.owner._test_pools.items():
                mask = torch.zeros_like(actual, dtype=torch.bool)
                table = packed.owner._block_tables_by_type[tag]
                for b, length in enumerate(lengths):
                    for position in range(
                        int(packed.starts[b]), int(packed.starts[b]) + length
                    ):
                        if tag == CSA_STATE:
                            if ratio == 2:
                                block = int(table[b, (position // 256) % 2])
                                mask[block * 8 + position % 8] = True
                        elif (position + 1) % ratio == 0:
                            block = int(table[b, position // 128])
                            offset = position % 128 // ratio
                            if tag == INDEXER_KV:
                                flat = mask[block].view(-1)
                                flat[offset * 64 : (offset + 1) * 64] = True
                                flat[
                                    128 * 64 + offset * 4 : 128 * 64 + (offset + 1) * 4
                                ] = True
                            else:
                                mask[block, offset] = True
                torch.testing.assert_close(
                    actual[mask].view(torch.uint8),
                    dense.owner._test_pools[tag][mask].view(torch.uint8),
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    actual[~mask].view(torch.uint8),
                    initial[tag][~mask].view(torch.uint8),
                    rtol=0,
                    atol=0,
                )

    @torch.inference_mode()
    def test_capacity_indexer_compaction_and_topk_follow_live_owner(self):
        from rtp_llm.models_py.modules.dsv41.fp8 import _v41_decode_indexer as indexer
        from rtp_llm.models_py.modules.dsv41.fp8 import _v41_decode_topk as decode_topk
        from rtp_llm.models_py.modules.dsv41.fp8.test.test_v41_decode_indexer import (
            make_case,
        )

        batch, width, capacity, topk = 4, 4, 1024, 512
        rows = batch * width
        for ratio, logical in ((1, 128), (2, 64)):
            for padded in (False, True):
                with self.subTest(ratio=ratio, pad_invisible=padded):
                    case, _ = make_case(batch, width, capacity, 128, logical, ratio)
                    original_table = case["block_table"].clone()
                    original_q = case["q"].clone()
                    case["weights"].fill_(1.0)
                    # Full lookup, as in production; Q is nonzero and each
                    # replay uses the real request's absolute RoPE position.
                    frequency_positions = torch.arange(2 * capacity, device="cuda")
                    angles = (
                        frequency_positions[:, None]
                        * torch.linspace(0.0001, 0.01, 32, device="cuda")[None]
                    )
                    case["freqs_cis"] = torch.polar(torch.ones_like(angles), angles)
                    owners = torch.empty(rows, dtype=torch.int32, device="cuda")
                    positions = torch.empty(rows, dtype=torch.int64, device="cuda")
                    keys = indexer.DecodeIndexerKeys(
                        case["pool"], case["block_table"], capacity, logical
                    )

                    def set_case(lengths, phase):
                        owner_list = [
                            request
                            for request, length in enumerate(lengths)
                            for _ in range(length)
                        ]
                        prefix = [700 * ratio, 900 * ratio, 120 * ratio, 0]
                        position_list = [
                            prefix[request] + offset
                            for request, length in enumerate(lengths)
                            for offset in range(length)
                        ]
                        owners.copy_(torch.tensor(owner_list, device="cuda"))
                        positions.copy_(torch.tensor(position_list, device="cuda"))
                        case["context_lens"].copy_(
                            ((positions + 1) // ratio).reshape(batch, width)
                        )
                        case["q"].copy_(original_q * (1 + phase * 0.25))
                        case["block_table"].copy_(original_table)
                        # Request1 has >900 visible entries, while request2
                        # owns only its short prefix's pages. Reading tile2's
                        # table for rows8/9 must not zero request1's scores.
                        short_length = (prefix[2] + lengths[2]) // ratio
                        pages = (short_length + logical - 1) // logical
                        case["block_table"][2, pages:] = 0
                        case["block_table"][3].zero_()
                        if phase:
                            # Change a reserve-page sentinel at the same
                            # address without extending the visible prefix.
                            case["block_table"][2, pages] = original_table[2, pages]

                    def execute():
                        metadata = indexer.get_decode_metadata(
                            {},
                            keys,
                            positions,
                            batch_size=batch,
                            query_len=width,
                            compress_ratio=ratio,
                            request_ids=owners,
                        )
                        if metadata is None:
                            raise AssertionError(
                                "Fused native indexer metadata required"
                            )
                        logits = indexer.score_decode_indexer(
                            **case,
                            positions=positions,
                            metadata=metadata,
                            request_ids=owners,
                            # Force compaction even on development revisions
                            # with a BF16 DirectIndexLogits optimization.
                            preserve_score_dtype=False,
                            pad_invisible=padded,
                        )
                        selected = decode_topk.select_tokens(
                            logits, metadata.lengths, topk
                        )
                        return logits, selected, metadata

                    set_case([4] * batch, 0)
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            execute()
                    torch.cuda.current_stream().wait_stream(stream)
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        actual, selected, metadata = execute()
                    # Initialize every captured request's safe-table row,
                    # including the zero-page request3. It becomes a zero-
                    # length ghost in subsequent replays, just as in reuse.
                    graph.replay()
                    torch.cuda.synchronize()
                    pointers = (
                        owners.data_ptr(),
                        positions.data_ptr(),
                        actual.data_ptr(),
                    )
                    for phase, lengths in enumerate(([5, 5, 6, 0], [6, 6, 4, 0])):
                        with self.subTest(phase=phase, lengths=lengths):
                            set_case(lengths, phase)
                            graph.replay()
                            torch.cuda.synchronize()
                            # Independent dense geometry: one real query per
                            # scorer request with its owner's explicit table.
                            # This native path cannot infer owner as row//4.
                            oracle = dict(case)
                            oracle["q"] = case["q"].reshape(rows, 1, 32, 128)
                            oracle["weights"] = case["weights"].reshape(rows, 1, 32)
                            oracle["context_lens"] = case["context_lens"].reshape(
                                rows, 1
                            )
                            oracle["block_table"] = case["block_table"].index_select(
                                0, owners.long()
                            )
                            expected = indexer.score_decode_indexer(
                                **oracle,
                                positions=positions,
                                preserve_score_dtype=False,
                                pad_invisible=padded,
                            )
                            visible_lengths = case["context_lens"].flatten().int()
                            expected_selected = decode_topk.select_tokens(
                                expected, visible_lengths, topk
                            )
                            self.assertEqual(
                                pointers,
                                (
                                    owners.data_ptr(),
                                    positions.data_ptr(),
                                    actual.data_ptr(),
                                ),
                            )
                            torch.testing.assert_close(
                                metadata.paged.tables,
                                case["block_table"].clamp_min(0)[owners.long()],
                                rtol=0,
                                atol=0,
                            )
                            for row in (8, 9):
                                count = int(visible_lengths[row])
                                self.assertEqual(int(owners[row]), 1)
                                self.assertGreater(count, topk)
                                self.assertGreater(
                                    expected[row, :count].min().item(), 0
                                )
                                zeroed = (
                                    (actual[row, :count] == 0)
                                    & (expected[row, :count] > 0)
                                ).sum()
                                print(
                                    f"ratio={ratio} padded={padded} phase={phase} "
                                    f"row={row} owner=1 tile=2 zeroed_scores={int(zeroed)}"
                                )
                            with self.subTest(stage="native_scores_after_compaction"):
                                visible = (
                                    torch.arange(capacity, device="cuda")[None]
                                    < visible_lengths[:, None]
                                )
                                torch.testing.assert_close(
                                    actual[visible], expected[visible], rtol=0, atol=0
                                )
                            with self.subTest(stage="native_topk_score_multiset"):
                                # Score multisets avoid imposing an arbitrary
                                # tie order on either native TopK algorithm.
                                actual_scores = actual[8:10].gather(
                                    1, selected[8:10].long()
                                )
                                expected_scores = expected[8:10].gather(
                                    1, expected_selected[8:10].long()
                                )
                                torch.testing.assert_close(
                                    actual_scores.sort(-1).values,
                                    expected_scores.sort(-1).values,
                                    rtol=0,
                                    atol=0,
                                )

    @torch.inference_mode()
    def test_indexer_fused_and_uncached_match_per_query_table_oracle(self):
        from rtp_llm.models_py.modules.dsv41.fp8 import _v41_decode_indexer as indexer
        from rtp_llm.models_py.modules.dsv41.fp8.test.test_v41_decode_indexer import (
            make_case,
        )

        for ratio, logical in ((1, 128), (2, 64)):
            case, _ = make_case(2, 3, 2053, 128, logical, ratio)
            request = torch.tensor([0, 1, 1, 1, 1, 1], device="cuda", dtype=torch.int32)
            positions = case["context_lens"].flatten().long() * ratio - 1
            keys = indexer.DecodeIndexerKeys(
                case["pool"], case["block_table"], 2053, logical
            )
            plan = indexer.get_decode_metadata(
                {},
                keys,
                positions,
                batch_size=2,
                query_len=3,
                compress_ratio=ratio,
                request_ids=request,
            )
            self.assertIsNotNone(plan)
            torch.testing.assert_close(plan.paged.request_ids, request, rtol=0, atol=0)
            torch.testing.assert_close(
                plan.paged.tables,
                case["block_table"].clamp_min(0).int()[request.long()],
                rtol=0,
                atol=0,
            )
            oracle = dict(case)
            oracle["q"] = case["q"].reshape(6, 1, 32, 128)
            oracle["weights"] = case["weights"].reshape(6, 1, 32)
            oracle["block_table"] = case["block_table"].index_select(0, request.long())
            oracle["context_lens"] = case["context_lens"].reshape(6, 1)
            expected = indexer.score_decode_indexer(**oracle, preserve_score_dtype=True)
            for metadata in (None, plan):
                actual = indexer.score_decode_indexer(
                    **case,
                    metadata=metadata,
                    request_ids=request,
                    preserve_score_dtype=True,
                )
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_sparse_plan_uses_real_request_pages_and_validity(self):
        from rtp_llm.models_py.modules.dsv41.fp8 import _v41_sparse_decode as sparse

        table = torch.tensor(
            [[11, 13, 17, 19], [23, 29, 31, 37]], device="cuda", dtype=torch.int32
        )
        request = torch.tensor([0, 1, 1, 1, 1, 1], device="cuda", dtype=torch.int32)
        lengths = torch.tensor(
            [1, 31, 127, 128, 129, 511], device="cuda", dtype=torch.int32
        )
        candidates = torch.full((6, 512), -1, device="cuda", dtype=torch.int32)
        for row, length in enumerate(lengths.tolist()):
            count = (length + 7) // 8
            candidates[row, :count] = torch.arange(
                count, device="cuda", dtype=torch.int32
            ).flip(0)
        self.assertTrue(sparse.is_supported(candidates))
        valid = torch.tensor([True, False], device="cuda")
        plan = sparse.make_plan(
            candidates,
            lengths,
            table,
            query_len=3,
            request_ids=request,
            valid_requests=valid,
        )
        torch.testing.assert_close(
            plan.table, table.index_select(0, request.long()), rtol=0, atol=0
        )
        torch.testing.assert_close(
            plan.compact_lengths,
            torch.tensor([1, 0, 0, 0, 0, 0], device="cuda", dtype=torch.int32),
            rtol=0,
            atol=0,
        )
        for row, length in enumerate(lengths.tolist()):
            torch.testing.assert_close(
                plan.blocks[row][plan.active[row]],
                torch.arange((length + 7) // 8, device="cuda", dtype=torch.int32),
                rtol=0,
                atol=0,
            )

    def test_capacity_sparse_plan_masks_by_owner_instead_of_fixed_width_tile(self):
        from rtp_llm.models_py.modules.dsv41.fp8 import _v41_sparse_decode as sparse

        for batch, live, lengths in (
            (4, 1, [6, 4, 4, 2]),
            (4, 3, [6, 6, 4, 0]),
            (8, 5, [6, 6, 6, 6, 6, 2, 0, 0]),
        ):
            meta, inputs, tables, specs = _capacity_fixture("cuda", batch)
            _set_capacity_case(inputs, tables, live, lengths, 0)
            update_packed_decode_metadata(
                meta,
                inputs,
                tables,
                {tag: spec[0] for tag, spec in specs.items()},
                {tag: spec[1] for tag, spec in specs.items()},
                valid_request_count=live,
            )
            candidates = torch.full(
                (batch * 4, 512), -1, dtype=torch.int32, device="cuda"
            )
            candidates[:, 0] = 0
            plan = sparse.make_plan(
                candidates,
                torch.ones(batch * 4, dtype=torch.int32, device="cuda"),
                tables[SWA_KV],
                query_len=4,
                request_ids=meta.req_id_per_token,
                valid_requests=meta.valid_requests,
            )
            real_q = sum(lengths[:live])
            expected = torch.zeros(batch * 4, dtype=torch.int32, device="cuda")
            expected[:real_q] = 1
            torch.testing.assert_close(plan.compact_lengths, expected, rtol=0, atol=0)


class PackedFusedMetadataEquivalence(unittest.TestCase):
    """The Triton fusions must be selected and match the eager chain exactly."""

    _FUSED = (
        "packed_pool_slots_fused",
        "packed_swa_abs_idx_fused",
        "packed_valid_requests_fused",
        "try_snapshot_block_tables",
    )
    _WATCHED = (
        "start_pos",
        "input_lengths",
        "position_ids",
        "position_ids_long",
        "req_id_per_token",
        "req_id_per_token_long",
        "decode_seq_start_per_req",
        "decode_cu_seq_per_req",
        "valid_requests",
        "swa_abs_idx",
        "swa_topk_length",
        "topk_buffer_compressed",
        "swa_global_slots",
    )

    @classmethod
    def _snapshot(cls, meta):
        values = {name: getattr(meta, name).clone() for name in cls._WATCHED}
        values["tables"] = {
            tag: table.clone() for tag, table in meta.pool_block_tables.items()
        }
        values["writes"] = {
            tag: slots.clone() for tag, slots in meta.pool_write_slot_mappings.items()
        }
        values["decoder_slots"] = meta.decoder_swa_metadata.swa_global_slots.clone()
        return values

    def _assert_same(self, expected, actual):
        for name, value in expected.items():
            if isinstance(value, dict):
                for tag, tensor in value.items():
                    torch.testing.assert_close(
                        actual[name][tag], tensor, rtol=0, atol=0
                    )
            else:
                torch.testing.assert_close(actual[name], value, rtol=0, atol=0)

    def test_cpu_falls_back_to_the_eager_chain(self):
        from rtp_llm.models_py.modules.dsv41.fp8.decode import (
            _fused_prepare_meta_triton,
        )

        originals = {
            name: getattr(_fused_prepare_meta_triton, name) for name in self._FUSED
        }
        selected = []

        def tracking(*args, _name, _original, **kwargs):
            chosen = _original(*args, **kwargs)
            selected.append((_name, chosen))
            return chosen

        for name in self._FUSED:
            setattr(
                _fused_prepare_meta_triton,
                name,
                lambda *args, _name=name, **kwargs: tracking(
                    *args, _name=_name, _original=originals[_name], **kwargs
                ),
            )
        try:
            meta, inputs, tables, entries, spans = _fixture("cpu")
            update_packed_decode_metadata(meta, inputs, tables, entries, spans)
        finally:
            for name, original in originals.items():
                setattr(_fused_prepare_meta_triton, name, original)
        # Every helper declines CPU tensors, so the eager chain must produce the
        # same graph-stable buffers the fused path would have written.
        self.assertEqual(len(selected), 7)
        self.assertFalse(any(chosen for _, chosen in selected), selected)
        self.assertEqual(meta.valid_requests.tolist(), [True, True, True])
        for row, (request, position) in enumerate(
            zip(meta.req_id_per_token.tolist(), meta.position_ids.tolist())
        ):
            visible = range(max(0, position - 127), position + 1)
            expected = [
                int(tables[SWA_KV][request, p // 128]) * 256 + p % 256 for p in visible
            ]
            expected += [-1] * (128 - len(expected))
            self.assertEqual(meta.swa_global_slots[row].tolist(), expected)

    def test_fused_helpers_are_selected_and_match_the_eager_chain(self):
        from rtp_llm.models_py.modules.dsv41.fp8.decode import (
            _fused_prepare_meta_triton,
            packed_metadata,
        )

        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        originals = {
            name: getattr(_fused_prepare_meta_triton, name) for name in self._FUSED
        }
        selected = []

        def tracking(*args, _name, _original, **kwargs):
            chosen = _original(*args, **kwargs)
            selected.append((_name, chosen))
            return chosen

        for name in self._FUSED:
            setattr(
                _fused_prepare_meta_triton,
                name,
                lambda *args, _name=name, **kwargs: tracking(
                    *args, _name=_name, _original=originals[_name], **kwargs
                ),
            )
        try:
            fused_meta, inputs, tables, entries, spans = _fixture("cuda")
            live = torch.tensor(3, dtype=torch.int32, device="cuda")
            update_packed_decode_metadata(
                fused_meta, inputs, tables, entries, spans, valid_request_count=live
            )
            with mock.patch.object(
                packed_metadata, "_load_fused_kernels", return_value=None
            ):
                eager_meta, inputs, tables, entries, spans = _fixture("cuda")
                update_packed_decode_metadata(
                    eager_meta, inputs, tables, entries, spans, valid_request_count=live
                )
        finally:
            for name, original in originals.items():
                setattr(_fused_prepare_meta_triton, name, original)
        # Two SWA tags x (write, read) plus the three scalar fusions.
        self.assertEqual(
            [name for name, _ in selected],
            [
                "packed_valid_requests_fused",
                "packed_swa_abs_idx_fused",
                "try_snapshot_block_tables",
                "packed_pool_slots_fused",
                "packed_pool_slots_fused",
                "packed_pool_slots_fused",
                "packed_pool_slots_fused",
            ],
        )
        self.assertTrue(all(chosen for _, chosen in selected), selected)
        self._assert_same(self._snapshot(eager_meta), self._snapshot(fused_meta))


if __name__ == "__main__":
    unittest.main()
