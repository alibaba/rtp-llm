"""Geometry and native-score equivalence for request-relative Prefill tiles."""

import os
from functools import wraps
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.dsv41.fp8 import _v41_sparse_prefill_indexer as sparse
from rtp_llm.models_py.modules.dsv41.fp8._v41_prefill_indexer import PrefillIndexerKeys
from rtp_llm.models_py.modules.dsv41.ppu import local_prefill_indexer as batch


class LocalPrefillIndexerLayoutTest(unittest.TestCase):
    @patch.object(batch, "_try_gather_l20_indexer_keys", return_value=None)
    def test_l20_indexer_only_bank_reuses_split_reads_until_a_full_pool_write(self, _gather):
        group, = batch.score_groups((slice(0, 1), slice(1, 2)), (3, 5), 2, 32)
        raw = [(torch.full((count, 64), i, dtype=torch.int8),
                torch.full((count,), i, dtype=torch.int32)) for i, count in enumerate(group.counts, 1)]
        calls = []

        def read_pool(key, request, count, *, split_indexer):
            self.assertEqual(key, (20, "indexer_kv"))
            self.assertTrue(split_indexer)
            self.assertEqual(count, group.counts[request])
            calls.append(request)
            return raw[request]

        def signature(source, *, owners):
            self.assertEqual(source, 20)
            owners.extend(raw)
            return "pool-stamp"

        cache = SimpleNamespace(
            _local_sg_source_enabled=False, _local_source_cache_eligible=lambda: True,
            _local_source_native_read_stats={"closed": False}, _local_source_signature=signature,
            _cp_shared_global_epoch=1, _try_read_local_source_pool=read_pool,
            read_indexer_fp4=lambda source, rid, global_entries: raw[rid],
        )
        reference = batch._pack_keys(cache, 20, group)
        shared = {}
        first = batch._try_l20_indexer_only_keys(cache, 20, group, shared, "stream")
        torch.testing.assert_close(first.quant, reference.quant, rtol=0, atol=0)
        torch.testing.assert_close(first.scale, reference.scale, rtol=0, atol=0)
        self.assertIs(batch._try_l20_indexer_only_keys(cache, 20, group, shared, "stream"), first)
        self.assertEqual(calls, [0, 1])

        cache._cp_shared_global_epoch += 1
        raw[0][0].fill_(9)
        new = batch._try_l20_indexer_only_keys(cache, 20, group, shared, "stream")
        self.assertIsNot(new, first)
        self.assertEqual(int(new.quant[0, 0]), 9)
        self.assertEqual(calls, [0, 1, 0, 1])
        cache._local_source_native_read_stats["closed"] = True
        self.assertIsNone(batch._try_l20_indexer_only_keys(cache, 20, group, shared, "stream"))

    def test_large_score_tile_reuses_the_hierarchical_selector(self):
        logits = SimpleNamespace(shape=(9007, 65536))
        output = SimpleNamespace(shape=(9007, 512))
        self.assertEqual(tuple(batch.dense_selection_tiles(logits, output, True)),
                         (slice(0, 4096), slice(4096, 8192), slice(8192, 9007)))
        self.assertEqual(tuple(batch.dense_selection_tiles(logits, output, False)), (slice(0, 9007),))
        logits.shape = (9007, 16911)
        self.assertEqual(tuple(batch.dense_selection_tiles(logits, output, True)), (slice(0, 9007),))

    def test_ragged_shapes_and_budget(self):
        spans = (slice(0, 3), slice(3, 8), slice(8, 15))
        group, = batch.score_groups(spans, (257, 511, 777), 15, 32, score_bytes=8192)
        self.assertEqual(group.offsets, (0, 512, 1024))
        self.assertEqual(group.bank_rows, 1801)
        self.assertEqual(group.width, 777)
        self.assertEqual(tuple(group.tiles()), (slice(0, 4), slice(4, 8), slice(8, 12), slice(12, 15)))
        self.assertIsNone(batch.score_groups(spans, (257, 511, 777), 15, 32, score_bytes=4096))
        self.assertIsNone(batch.score_groups((slice(0, 3), slice(4, 8)), (10, 20), 8, 32))

    def test_large_banks_partition_without_dropping_requests(self):
        groups = batch.score_groups(
            (slice(0, 3), slice(3, 10), slice(10, 16)), (656001, 394002, 701), 16, 32,
            sparse_width=16384,
        )
        self.assertEqual([(g.first_request, g.rows) for g in groups], [(0, slice(0, 3)), (1, slice(3, 16))])
        self.assertEqual(groups[1].offsets, (0, 394240))


@unittest.skipUnless(os.environ.get("RTP_V41_TEST_LOCAL_WORKSPACE_DEVICE") == "1", "explicit PPU test")
class LocalPrefillIndexerDeviceTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1337)
        self.spans = (slice(0, 3), slice(3, 8), slice(8, 15))
        self.counts = (257, 511, 777)
        self.q = batch._quantized_indexer_query(torch.randn(15, 32, 128, device="cuda", dtype=torch.bfloat16))
        self.weights = torch.rand((15, 32), device="cuda", dtype=torch.float32)
        self.keys = []
        for count in self.counts:
            quant = batch._quantized_indexer_query(torch.randn(count, 128, device="cuda", dtype=torch.bfloat16))
            self.keys.append(PrefillIndexerKeys(quant.values, quant.scales))
        self.visible = torch.tensor(
            (0, 17, 257, 201, 255, 256, 510, 511, 4, 127, 255, 512, 690, 776, 777),
            device="cuda", dtype=torch.int32,
        )
        group, = batch.score_groups(self.spans, self.counts, 15, 32)
        cache = SimpleNamespace(read_indexer_fp4=lambda layer, rid, global_entries:
                                (self.keys[rid].quant, self.keys[rid].scale))
        self.bank = batch._pack_keys(cache, 20, group)
        self.offsets = torch.tensor(
            [start for span, start in zip(self.spans, group.offsets) for _ in range(span.start, span.stop)],
            device="cuda", dtype=torch.int32,
        )
        self.row_counts = torch.tensor(
            [count for span, count in zip(self.spans, self.counts) for _ in range(span.start, span.stop)],
            device="cuda", dtype=torch.int32,
        )

    def _query(self, span):
        return SimpleNamespace(values=self.q.values[span], scales=self.q.scales[span])

    @torch.no_grad()
    def test_l20_direct_page_gather_matches_ragged_legacy_bank(self):
        group = batch.ScoreGroup(1, slice(0, 2), (257, 69), (0, 512), 581, 257, 2)
        page_bytes = 256 * 68
        host = torch.randint(0, 256, (5, page_bytes + 32), dtype=torch.uint8)
        table = torch.tensor([[-1, -1, -1, -1], [4, -1, 0, -1], [2, -1, -1, -1]], device="cuda")
        pool = SimpleNamespace(tensor=host.cuda(), table=table[:, ::2])
        keys = batch._gather_l20_indexer_keys(pool, group)
        banks = []
        for physical, count in (((4, 0), 257), ((2,), 69)):
            pages = host[list(physical)]
            payload = pages[:, :256 * 64].contiguous().view(-1, 64)[:count].view(torch.int8)
            scales = pages[:, 256 * 64:page_bytes].contiguous().view(torch.int32).view(-1)[:count]
            banks.append((payload, scales))
        expected = batch._join_key_banks(banks, group)
        torch.testing.assert_close(keys.quant.cpu(), expected.quant, rtol=0, atol=0)
        torch.testing.assert_close(keys.scale.cpu(), expected.scale, rtol=0, atol=0)

        uniform = batch.ScoreGroup(1, slice(0, 2), (256, 256), (0, 256), 512, 256, 2)
        packed = batch._gather_l20_indexer_keys(pool, uniform, uniform_count=256)
        baseline = batch._gather_l20_indexer_keys(pool, uniform)
        torch.testing.assert_close(packed.quant, baseline.quant, rtol=0, atol=0)
        torch.testing.assert_close(packed.scale, baseline.scale, rtol=0, atol=0)

    @torch.no_grad()
    def test_l20_page_store_preserves_untouched_bytes(self):
        from rtp_llm.models_py.modules.dsv41.ppu.graph_cache_kernels import write_local_prefill_segments

        segments = [(3, 254, 4, 1), (0, 17, 5, 7)]
        for width, planar in ((528, False), (288, False), (68, True)):
            with self.subTest(width=width):
                packed = torch.randint(0, 256, (12, width), dtype=torch.uint8)
                expected = torch.full((5, 256 * width + 32), 231, dtype=torch.uint8)
                pool = SimpleNamespace(tensor=expected.cuda(), entries=256)
                write_local_prefill_segments(pool, packed.cuda(), segments, planar=planar)
                for block, start, count, source in segments:
                    for row in range(count):
                        entry = (start + row) % 256
                        value = packed[source + row]
                        if planar:
                            expected[block, entry * 64:(entry + 1) * 64] = value[:64]
                            scale = 256 * 64 + entry * 4
                            expected[block, scale:scale + 4] = value[64:]
                        else:
                            expected[block, entry * width:(entry + 1) * width] = value
                torch.testing.assert_close(pool.tensor.cpu(), expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_l20_indexed_ptpc_matches_quantizing_selected_rows(self):
        from rtp_llm.models_py.modules.dsv41.ppu.ptpc_quant import (
            quantize_ptpc_activation,
            try_quantize_ptpc_indexed_activation,
        )

        hidden = torch.randn((131, 5120), dtype=torch.bfloat16, device="cuda")
        index = torch.tensor([121, 0, 55, 130, 11, 67, 55], device="cuda")
        quant, scale = try_quantize_ptpc_indexed_activation(hidden, index)
        expected_q, expected_s = quantize_ptpc_activation(hidden[index])
        torch.testing.assert_close(quant.view(torch.uint8), expected_q.view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(scale, expected_s, rtol=0, atol=0)

    @torch.no_grad()
    def test_l20_indexer_q_pack_and_bounds_match_legacy(self):
        from rtp_llm.models_py.modules.dsv41.ppu.local_prefill_indexer_quant import try_pack_l20_queries

        for requests in (1, 2, 4):
            with self.subTest(requests=requests):
                rows = requests * 140
                query = torch.randn((rows, 32, 128), device="cuda", dtype=torch.bfloat16)
                query[0, :, :32] = 0
                query[1, :, 32:64] = -0.0
                positions = torch.arange(131072 - rows, 131072, device="cuda") * 2 - 131072
                positions[0] = -3
                positions[1] = 131080
                req_ids = (torch.arange(rows, device="cuda", dtype=torch.int32) % requests) + 3
                packed, starts, visible, ends = try_pack_l20_queries(
                    query, positions, req_ids, 3, requests, 131072,
                )
                reference = batch._quantized_indexer_query(query)
                legacy_starts = (req_ids - 3) * 131072
                legacy_visible = (positions + 1).clamp(0, 131072).int()
                torch.testing.assert_close(packed.values, reference.values, rtol=0, atol=0)
                torch.testing.assert_close(packed.scales, reference.scales, rtol=0, atol=0)
                torch.testing.assert_close(starts, legacy_starts, rtol=0, atol=0)
                torch.testing.assert_close(visible, legacy_visible, rtol=0, atol=0)
                torch.testing.assert_close(ends, legacy_starts + legacy_visible, rtol=0, atol=0)

    @torch.no_grad()
    def test_dense_scores_match_each_request_with_odd_row_boundaries(self):
        logits = batch.dense_logits(self.q, self.bank, self.weights, self.offsets, self.visible, max(self.counts))
        for span, keys in zip(self.spans, self.keys):
            visible = self.visible[span]
            expected = batch.dense_logits(
                self._query(span), keys, self.weights[span], torch.zeros_like(visible), visible, len(keys),
            )
            torch.testing.assert_close(logits[span, :len(keys)], expected, rtol=0, atol=0)
            self.assertTrue(logits[span, len(keys):].isneginf().all())

    @torch.no_grad()
    def test_wide_dense_group_resumes_after_second_tile_allocation_failure(self):
        if batch.deepselect_ops(torch.empty(1, device="cuda", dtype=torch.bfloat16)) is None:
            self.skipTest("requires the DeepSelect wheel")
        rows, width, k = 57345, 65536, batch.token_topk.K
        spans = (slice(0, 32768), slice(32768, rows))
        groups = batch.score_groups(spans, (width, width), rows, 32)
        query = torch.randn((rows, 32, 128), device="cuda", dtype=torch.bfloat16)
        weights = torch.rand((rows, 32), device="cuda")
        keys = [batch._quantized_indexer_query(torch.randn(width, 128, device="cuda", dtype=torch.bfloat16))
                for _ in spans]
        cache = SimpleNamespace(read_indexer_fp4=lambda _layer, request, **_:
                                (keys[request].values, keys[request].scales))
        tokens = torch.arange(rows, device="cuda")
        context = SimpleNamespace(positions=4095 + tokens.remainder(16) * 2,
                                  request_ids=(tokens >= spans[0].stop).long())

        def run(output, shared):
            return batch.run(
                groups, query, weights, context, cache, shared, output,
                source=2, ratio=2, candidates=None, block=8, candidate_k=0, dense=True,
                publish=False, local_token_topk=True,
                store_dense_topk=lambda *args, **kwargs: self.fail("DeepSelect declined an admitted tile"),
                sparse_plan=None,
            )

        reference = torch.empty((rows, k), device="cuda", dtype=torch.int32)
        self.assertEqual(run(reference, {}), [(32768, width), (24577, width)])

        output = torch.empty_like(reference)
        score = batch.dense_logits

        def fail_second_tile(q, keys, weights, starts, visible, width, **kwargs):
            if visible.numel() == 24577:
                raise torch.cuda.OutOfMemoryError("injected wide score allocation failure")
            return score(q, keys, weights, starts, visible, width, **kwargs)

        shared = {}
        with patch.object(batch, "dense_logits", side_effect=fail_second_tile):
            self.assertEqual(run(output, shared), [(32768, width), *((8192, width),) * 3, (1, width)])
        self.assertTrue(shared["single_dense_allocation_failed"])
        torch.testing.assert_close(output[:32768], reference[:32768], rtol=0, atol=0)

        # The wide and narrow launches can select different IDs tied at the
        # BF16 cutoff. Validate those rows against an independent TopK.
        different = (output != reference).any(dim=1).nonzero().flatten()
        bank = batch._pack_keys(cache, 2, groups[0])
        for selected_rows in different.split(128):
            if not selected_rows.numel():
                continue
            packed = batch._quantized_indexer_query(query[selected_rows])
            starts = context.request_ids[selected_rows].int() * width
            visible = ((context.positions[selected_rows] + 1) // 2).int()
            scores = batch.dense_logits(packed, bank, weights[selected_rows], starts, visible, width)
            expected = scores.topk(k, dim=1).values
            for ids in (output[selected_rows], reference[selected_rows]):
                self.assertTrue(bool(((ids >= 0) & (ids < visible[:, None])).all()))
                self.assertTrue(bool((ids.sort(dim=1).values.diff(dim=1) > 0).all()))
                selected = scores.gather(1, ids.long()).sort(dim=1, descending=True).values
                torch.testing.assert_close(selected, expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_dense_single_deepselect_ignores_unwritten_tail(self):
        wheel = batch.deepselect_ops(torch.empty(1, device="cuda", dtype=torch.bfloat16))
        if wheel is None:
            self.skipTest("requires the DeepSelect wheel")
        for rows in (16384, 32768):
            with self.subTest(rows=rows):
                self._check_dense_single_deepselect_ignores_unwritten_tail(wheel, rows)

    def _check_dense_single_deepselect_ignores_unwritten_tail(self, wheel, rows):
        width, k = 65536, batch.token_topk.K
        scores = torch.empty((rows, width), device="cuda", dtype=torch.bfloat16)
        score_bits = scores.view(torch.int16)
        ends = torch.empty(rows, device="cuda", dtype=torch.int32)
        lengths = (0, 1, 511, 512, 513, 1025, 3073, 8193, 16385, 32769, 63489, 65535, 65536)
        for group, end in enumerate(lengths):
            part = slice(rows * group // len(lengths), rows * (group + 1) // len(lengths))
            ends[part].fill_(end)
            scores[part, :end].fill_(-1)
            scores[part, max(0, end - k):end].fill_(1)
            if group % 2:
                score_bits[part, end::2].fill_(0x7FC1)
                score_bits[part, end + 1::2].fill_(-63)  # BF16 0xffc1
            else:
                scores[part, end:].fill_(float("inf"))

        alignment, select, page_transform = wheel
        calls = []

        @wraps(select)
        def record_select(*args, **kwargs):
            calls.append(kwargs["abort_when_nan_found"])
            return select(*args, **kwargs)

        poisoned = torch.empty((rows, k), device="cuda", dtype=torch.int32)
        masked = torch.empty_like(poisoned)
        with patch.object(batch, "deepselect_ops", return_value=(alignment, record_select, page_transform)):
            with patch.dict(os.environ):
                os.environ.pop(batch._DEEPSELECT_UNMASKED_TAIL_ENV, None)
                self.assertTrue(batch._try_dense_topk_nan_retry(scores, ends, poisoned, wide=True, single=True))
            self.assertEqual(calls, [False])
            batch._mask_tail_kernel[(rows,)](scores, ends, width, scores.stride(0), 512)
            with patch.dict(os.environ, {batch._DEEPSELECT_UNMASKED_TAIL_ENV: "0"}):
                self.assertTrue(batch._try_dense_topk_nan_retry(scores, ends, masked, wide=True, single=True))
        self.assertEqual(calls, [False, False])

        column = torch.arange(k, device="cuda", dtype=torch.int32)
        expected = torch.where(column < ends[:, None], (ends - k).clamp_min(0)[:, None] + column, -1)
        torch.testing.assert_close(poisoned, expected, rtol=0, atol=0)
        torch.testing.assert_close(poisoned, masked, rtol=0, atol=0)

    @torch.no_grad()
    def test_sparse_scores_and_relative_remap_match_each_request(self):
        candidates = torch.tensor((2, 0, 5, 2, 14, 19, -1, 53), device="cuda", dtype=torch.int32)
        candidates = candidates.expand(15, -1).contiguous()
        plan = sparse.prepare_plan(
            candidates, self.visible, len(self.bank), ppu=True,
            row_key_offsets=self.offsets, row_key_counts=self.row_counts,
        )
        logits = sparse.score(self.q.values, self.q.scales, self.bank, self.weights, plan)
        columns = torch.arange(plan.sparse_columns, device="cuda").expand(15, -1).contiguous()
        output = torch.empty_like(columns, dtype=torch.int32)
        remapped = sparse.remap(columns, plan, logits=logits, out=output)
        self.assertIs(remapped, output)
        for span, keys in zip(self.spans, self.keys):
            reference = sparse.prepare_plan(candidates[span], self.visible[span], len(keys), ppu=True)
            q = self._query(span)
            expected = sparse.score(q.values, q.scales, keys, self.weights[span], reference)
            live = columns[span] < reference.end[:, None]
            torch.testing.assert_close(logits[span][live], expected[live], rtol=0, atol=0)
            expected_positions = sparse.remap(columns[span], reference, logits=expected)
            torch.testing.assert_close(remapped[span], expected_positions, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
