import platform
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.loop_swa_mla import (
    loop_swa_forward_scope,
    plan_loop_swa,
    shared_loop_swa_plan,
    view_loop_swa_pages,
)


def i32(values, device="cpu"):
    return torch.tensor(values, device=device, dtype=torch.int32)


class LoopSwaPlanTest(unittest.TestCase):
    def test_shared_plan_expires_before_same_shape_next_forward(self):
        attention = SimpleNamespace()
        table = i32([[1, 2, 3]])
        params = SimpleNamespace(
            batch_indice_d=i32([0]), qo_indptr_d=i32([0, 1]), kvlen_d=i32([128])
        )

        def plan():
            return shared_loop_swa_plan(
                attention, table, params, 64, stage_prefill=True
            )

        with loop_swa_forward_scope(attention):
            first = plan()
            for _ in range(27):
                self.assertIs(plan(), first)
            self.assertEqual(first.write_slots.tolist(), [191])
        self.assertIsNone(attention._loop_swa_plan_cache)
        params.kvlen_d.fill_(129)
        with loop_swa_forward_scope(attention):
            second = plan()
            self.assertIsNot(second, first)
            self.assertEqual(second.write_slots.tolist(), [192])
        with self.assertRaisesRegex(RuntimeError, "aborted"):
            with loop_swa_forward_scope(attention):
                plan()
                raise RuntimeError("aborted")
        self.assertIsNone(attention._loop_swa_plan_cache)
        first = plan()
        params.kvlen_d.fill_(130)
        second = plan()
        self.assertIsNot(second, first)
        self.assertEqual(second.write_slots.tolist(), [193])

    def test_shared_plan_separates_distinct_cache_tables(self):
        attention = SimpleNamespace()
        params = SimpleNamespace(
            batch_indice_d=i32([0]), qo_indptr_d=i32([0, 1]), kvlen_d=i32([1])
        )
        with loop_swa_forward_scope(attention):
            first = shared_loop_swa_plan(
                attention, i32([[1]]), params, 64, stage_prefill=True
            )
            second = shared_loop_swa_plan(
                attention, i32([[2]]), params, 64, stage_prefill=True
            )
            self.assertEqual(first.write_slots.tolist(), [64])
            self.assertEqual(second.write_slots.tolist(), [128])

    def test_raw_group_storage_view_writes_through(self):
        raw = torch.zeros((3, 64 * 656), dtype=torch.uint8)
        pages = view_loop_swa_pages(raw, 64)
        self.assertEqual(tuple(pages.shape), (3, 64, 656))
        pages[1, 12, 345] = 99
        self.assertEqual(raw[1, 12 * 656 + 345].item(), 99)

    def test_decode_respects_request_and_window_boundaries(self):
        # Request 0 ends at logical row 128, request 1 starts at row 0.
        plan = plan_loop_swa(
            i32([[3, 5, 4], [8, -1, -1]]),
            i32([0, 1]),
            i32([0, 1, 2]),
            i32([129, 1]),
            64,
            stage_prefill=False,
        )
        self.assertIsNone(plan.prefix_slots)
        self.assertEqual(plan.write_slots.tolist(), [4 * 64, 8 * 64])
        self.assertEqual(
            plan.attention_indices[0].tolist(),
            list(range(3 * 64 + 1, 4 * 64)) + list(range(5 * 64, 6 * 64)) + [4 * 64],
        )
        self.assertEqual(plan.attention_indices[1].tolist(), [-1] * 127 + [8 * 64])

    def test_prefill_reads_all_fresh_rows_even_when_earliest_pages_are_missing(self):
        plan = plan_loop_swa(
            i32([[-1, 3, 5], [8, 0, -1]]),
            i32([0] * 131 + [1] * 3),
            i32([0, 131, 134]),
            i32([131, 3]),
            64,
            stage_prefill=True,
        )
        # Temporary prefix segments 0..253 are unused. Fresh rows 254..387
        # must be visible, including logical row 0 of request 0 (no page).
        self.assertTrue(torch.all(plan.prefix_slots == -1))
        self.assertEqual(plan.write_slots[:64].tolist(), [-1] * 64)
        self.assertEqual(plan.attention_indices[0].tolist(), [-1] * 127 + [254])
        self.assertEqual(plan.attention_indices[130].tolist(), list(range(257, 385)))
        self.assertEqual(
            plan.attention_indices[133].tolist(), [-1] * 125 + [385, 386, 387]
        )

    def test_chunked_prefill_combines_cached_prefix_and_current_chunk(self):
        plan = plan_loop_swa(
            i32([[-1, 5, 7, 2]]),
            i32([0, 0]),
            i32([0, 2]),
            i32([194]),
            64,
            stage_prefill=True,
        )
        # Query 192 reads old logical rows 65..191 and its own staged row.
        self.assertEqual(
            plan.prefix_slots.tolist(),
            list(range(5 * 64 + 1, 6 * 64)) + list(range(7 * 64, 8 * 64)),
        )
        self.assertEqual(plan.write_slots.tolist(), [2 * 64, 2 * 64 + 1])
        self.assertEqual(plan.attention_indices[0].tolist(), list(range(128)))
        self.assertEqual(plan.attention_indices[1].tolist(), list(range(1, 129)))

    def test_graph_padding_never_writes_a_real_request(self):
        # Captured target-verify shape is four rows; only two are live. The
        # padded rows get request 0 even though its physical page exists.
        target = plan_loop_swa(
            i32([[1, 2], [0, 0]]),
            i32([0, 0, 0, 0]),
            i32([0, 2, 2]),
            i32([66, 0]),
            64,
            stage_prefill=True,
        )
        self.assertEqual(target.active_queries.tolist(), [True, True, False, False])
        self.assertEqual(target.write_slots.tolist(), [128, 129, -1, -1])
        self.assertTrue(torch.all(target.attention_indices[2:] == -1))

        # CUDA Graph decode uses a zero KV length for an unused batch row.
        decode = plan_loop_swa(
            i32([[1, 2], [0, 0]]),
            i32([0, 1]),
            i32([0, 1, 2]),
            i32([66, 0]),
            64,
            stage_prefill=False,
        )
        self.assertEqual(decode.active_queries.tolist(), [True, False])
        self.assertEqual(decode.write_slots.tolist(), [129, -1])
        self.assertTrue(torch.all(decode.attention_indices[1] == -1))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class LoopSwaPrefixGatherTest(unittest.TestCase):
    def test_prefix_gather_replays_slots_and_preserves_all_packed_bytes(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.loop_swa_copy import gather_swa_prefix_rows
        for rows in (0, 127, 1778):
            for strided in (False, True):
                with self.subTest(rows=rows, strided=strided):
                    raw = torch.randint(256, (64, 64, 1312 if strided else 656), device="cuda", dtype=torch.uint8)
                    source = raw[..., ::2] if strided else raw
                    slot_storage = torch.randint(-5, 64 * 64, (max(rows, 1) * 2,), device="cuda", dtype=torch.int64)
                    slots = slot_storage[::2][:rows]
                    output = torch.full(((rows + 64) // 64, 64, 656), 137, device="cuda", dtype=torch.uint8)
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        gather_swa_prefix_rows(source, output, slots)
                    torch.cuda.current_stream().wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        gather_swa_prefix_rows(source, output, slots)
                    for _ in range(3):
                        raw.random_(256); slot_storage.random_(-5, 64 * 64)
                        output.fill_(137)
                        expected = output.clone()
                        safe = slots.clamp_min(0)
                        expected.flatten(0, 1)[:rows].copy_(source[safe // 64, safe % 64])
                        graph.replay()
                        torch.testing.assert_close(output, expected, rtol=0, atol=0)

    def test_prefix_gather_keeps_64_bit_byte_offsets(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.loop_swa_copy import gather_swa_prefix_rows
        pages = (1 << 31) // (64 * 656) + 2
        source = torch.empty((pages, 64, 656), device="cuda", dtype=torch.uint8)
        source[0, 0].fill_(17); source[-1, -1].fill_(231)
        slots = torch.tensor([-1, pages * 64 - 1], device="cuda", dtype=torch.int64)
        output = torch.full((1, 64, 656), 137, device="cuda", dtype=torch.uint8)
        gather_swa_prefix_rows(source, output, slots)
        self.assertTrue(torch.all(output[0, 0] == 17))
        self.assertTrue(torch.all(output[0, 1] == 231))
        self.assertTrue(torch.all(output[0, 2:] == 137))



@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10,
    "requires SM10x for two-bank native FlashMLA",
)
class LoopSwaNativeTest(unittest.TestCase):
    def test_staged_row_copy_replays_changed_slots_without_touching_padding(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.loop_swa_copy import (
            copy_staged_swa_rows,
        )

        source = (
            torch.arange(3 * 64 * 656, device="cuda").to(torch.uint8).view(3, 64, 656)
        )
        destination = torch.full_like(source, 137)
        slots = i32([64, -1, 129], "cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            copy_staged_swa_rows(source, destination, slots, 127)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            copy_staged_swa_rows(source, destination, slots, 127)
        for mapping in ([65, -1, 130], [-1, 66, -1]):
            slots.copy_(i32(mapping, "cuda"))
            source.add_(1)
            destination.fill_(137)
            expected = destination.clone().flatten(0, 1)
            for row, slot in enumerate(mapping):
                if slot >= 0:
                    expected[slot].copy_(source.flatten(0, 1)[127 + row])
            graph.replay()
            torch.testing.assert_close(
                destination.flatten(0, 1), expected, rtol=0, atol=0
            )

    def test_prefill_quantizes_once_and_publishes_identical_resident_rows(self):
        self._check_prefill_quantizes_once_and_publishes_identical_resident_rows(
            unit_fp8_scales=False
        )

    def test_prefill_quantizes_once_and_publishes_identical_resident_rows_unit_fp8(
        self,
    ):
        self._check_prefill_quantizes_once_and_publishes_identical_resident_rows(
            unit_fp8_scales=True
        )

    def _check_prefill_quantizes_once_and_publishes_identical_resident_rows(
        self, *, unit_fp8_scales
    ):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_impl import (
            SparseMlaImpl,
        )
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_kv_cache_write_op import (
            MlaKVCacheWriteOp,
        )
        from rtp_llm.ops import KvCacheDataType
        from rtp_llm.ops.compute_ops import LayerKVCache

        tokens = 130
        params = SimpleNamespace(
            batch_indice_d=i32([0] * tokens, "cuda"),
            qo_indptr_d=i32([0, tokens], "cuda"),
            kvlen_d=i32([tokens], "cuda"),
        )
        writer = MlaKVCacheWriteOp(KvCacheDataType.FP8, unit_fp8_scales=unit_fp8_scales)
        impl = object.__new__(SparseMlaImpl)
        impl.__dict__.update(
            fmha_params=params,
            attn_inputs=SimpleNamespace(is_prefill=True),
            kv_cache_write_op=writer,
            rope_params=params,
        )
        resident = LayerKVCache(
            torch.full((3, 64 * 656), 137, device="cuda", dtype=torch.uint8),
            64,
            54,
            "loop_swa_kv",
        )
        published = []
        inputs = SimpleNamespace(
            kv_cache_kernel_block_id_device=i32([[-1, 1, 2]], "cuda"),
            is_prefill=True,
            cache_store_inputs=object(),
            cache_store_writer=SimpleNamespace(
                write=lambda _, cache: published.append(cache)
            ),
        )
        values = torch.randn(tokens, 512, device="cuda", dtype=torch.bfloat16)
        rope = torch.randn(tokens, 64, device="cuda", dtype=torch.bfloat16)
        with patch.object(writer, "forward", wraps=writer.forward) as write:
            staged, plan = impl._prepare_loop_swa_bank(values, rope, resident, inputs)
            self.assertEqual(write.call_count, 1)
        expected = torch.full((3 * 64, 656), 137, device="cuda", dtype=torch.uint8)
        expected[64:130] = staged.flatten(0, 1)[127 + 64 : 127 + 130]
        torch.testing.assert_close(
            resident.kv_cache_base.view(-1, 656), expected, rtol=0, atol=0
        )
        if unit_fp8_scales:
            written = resident.kv_cache_base.view(-1, 656)[64:130]
            torch.testing.assert_close(
                written[:, :512], values[64:].to(torch.float8_e4m3fn).view(torch.uint8)
            )
            torch.testing.assert_close(
                written[:, 512:528].view(torch.float32),
                torch.ones_like(written[:, 512:528].view(torch.float32)),
            )
            torch.testing.assert_close(
                written[:, 528:].view(torch.bfloat16),
                rope[64:].to(torch.float8_e4m3fn).to(torch.bfloat16),
            )
        self.assertEqual(plan.write_slots[:64].tolist(), [-1] * 64)
        self.assertEqual(published, [resident])
        # CMP supplies already quantized/rotated fresh rows. Both routes must
        # publish exactly the same read bank and resident bytes, including gaps.
        expected_staged = staged.flatten(0, 1)[:127 + tokens].clone()
        packed = LayerKVCache(torch.zeros((3, 64, 656), device="cuda", dtype=torch.uint8), 64)
        writer.forward(values, rope, packed, params,
                       slot_mapping_override=torch.arange(tokens, device="cuda", dtype=torch.int64))
        resident.kv_cache_base.fill_(137)
        with patch.object(writer, "forward", side_effect=AssertionError("fresh rows must not be requantized")):
            cmp_staged, _ = impl._prepare_loop_swa_bank(
                values, rope, resident, inputs,
                packed_fresh=packed.kv_cache_base.view(3, 64, 656),
            )
        torch.testing.assert_close(cmp_staged.flatten(0, 1)[:127 + tokens], expected_staged, rtol=0, atol=0)
        torch.testing.assert_close(resident.kv_cache_base.view(-1, 656), expected, rtol=0, atol=0)

    def test_plan_operations_are_captured_after_warmup_and_refresh_on_replay(self):
        attention = SimpleNamespace()
        table = i32([[1, 2, 3]], "cuda")
        params = SimpleNamespace(
            batch_indice_d=i32([0], "cuda"),
            qo_indptr_d=i32([0, 1], "cuda"),
            kvlen_d=i32([128], "cuda"),
        )

        def forward():
            with loop_swa_forward_scope(attention):
                plan = shared_loop_swa_plan(
                    attention, table, params, 64, stage_prefill=True
                )
                self.assertIs(
                    shared_loop_swa_plan(
                        attention, table, params, 64, stage_prefill=True
                    ),
                    plan,
                )
                return plan.write_slots, plan.attention_indices

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            forward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            slots, indices = forward()
        for length in (129, 65):
            params.kvlen_d.fill_(length)
            graph.replay()
            expected_slots, expected_indices = forward()
            torch.testing.assert_close(slots, expected_slots, rtol=0, atol=0)
            torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)

    # A constant tile is stored as E4M3 448 with an FP32 scale of value / 448.
    # Blackwell's V3.2 kernel converts that scale to UE8M0. Test values are
    # 448 times powers of two so both the stored and consumed scales are exact.

    def test_one_softmax_keeps_both_versions_of_the_same_position(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_impl import (
            SparseMlaFp8Op,
            SparseMlaImpl,
        )
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_kv_cache_write_op import (
            MlaKVCacheWriteOp,
        )
        from rtp_llm.ops import KvCacheDataType
        from rtp_llm.ops.compute_ops import LayerKVCache

        device = "cuda"
        dtype = torch.bfloat16
        global_value, swa_value = 0.875, 3.5
        for prefill, tokens in ((False, 1), (True, 1), (True, 130)):
            with self.subTest(prefill=prefill, tokens=tokens):
                pass1 = LayerKVCache()
                pass1.kv_cache_base = torch.zeros(
                    (2, 64, 656), device=device, dtype=torch.uint8
                )
                pass2 = LayerKVCache(
                    torch.zeros((3, 64 * 656), device=device, dtype=torch.uint8),
                    64,
                    54,
                    "loop_swa_kv",
                )
                table = i32([[1]], device)
                # The first page can be unallocated during long prefill.
                # The temporary SWA bank must still hold its freshly projected rows.
                swa_table = i32([[-1, 1, 2]], device) if tokens > 1 else table
                params = SimpleNamespace(
                    batch_indice_d=torch.zeros(
                        tokens, device=device, dtype=torch.int32
                    ),
                    qo_indptr_d=i32([0, tokens], device),
                    kvlen_d=i32([tokens], device),
                )
                attn_op = SparseMlaFp8Op(64, 512, 64, 128, 64, 1.0, 128)
                attn_op.block_table = table
                attn_op.mla_params = params
                write = MlaKVCacheWriteOp(KvCacheDataType.FP8)
                impl = object.__new__(SparseMlaImpl)
                impl.__dict__.update(
                    fmha_impl=attn_op,
                    fmha_params=params,
                    attn_inputs=SimpleNamespace(is_prefill=prefill),
                    rope_impl=SimpleNamespace(forward=lambda *_: None),
                    rope_params=params,
                    kv_cache_write_op=write,
                    _loop_bank_sched_meta={},
                    _apply_input_bmm=lambda q, _: q,
                    _apply_output_bmm=lambda output, _: output,
                    kv_lora_rank=512,
                    nope_head_dim=512,
                )
                rope = torch.zeros((1, 64), device=device, dtype=dtype)
                # All logits are zero. At position 0 the global and SWA
                # values are distinct, so both must enter the joint mean.
                write.forward(
                    torch.full((1, 512), global_value, device=device, dtype=dtype),
                    rope,
                    pass1,
                    params,
                    slot_mapping_override=torch.tensor([64], device=device),
                )
                topk = torch.full((tokens, 128), -1, device=device, dtype=torch.int32)
                topk[:, 0] = 0
                result = impl._forward_loop_swa(
                    torch.zeros((tokens, 64, 576), device=device, dtype=dtype),
                    torch.full((tokens, 512), swa_value, device=device, dtype=dtype),
                    rope.expand(tokens, -1).contiguous(),
                    pass2,
                    pass1,
                    SimpleNamespace(
                        kv_cache_kernel_block_id_device=swa_table,
                        is_prefill=prefill,
                        cache_store_writer=None,
                    ),
                    54,
                    topk,
                )
                window = torch.arange(1, tokens + 1, device=device).clamp_max(128)
                expected = ((global_value + swa_value * window) / (1 + window)).to(
                    dtype
                )
                torch.testing.assert_close(
                    result,
                    expected[:, None, None].expand_as(result),
                    atol=0.05,
                    rtol=0,
                )

    def test_chunked_ring_prefix_reuse_matches_same_shape_resident_prefill(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_impl import (
            SparseMlaFp8Op,
            SparseMlaImpl,
        )
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_kv_cache_write_op import (
            MlaKVCacheWriteOp,
        )
        from rtp_llm.ops import KvCacheDataType
        from rtp_llm.ops.compute_ops import LayerKVCache

        device = "cuda"
        dtype = torch.bfloat16
        page_size, ring_size, retained_pages, topk = 64, 6, 3, 2048
        write = MlaKVCacheWriteOp(KvCacheDataType.FP8)

        def make_caches(global_pages, window_pages):
            global_cache = LayerKVCache()
            global_cache.kv_cache_base = torch.zeros(
                (global_pages + 1, page_size, 656), device=device, dtype=torch.uint8
            )
            window_cache = LayerKVCache(
                torch.zeros(
                    (window_pages + 1, page_size * 656),
                    device=device,
                    dtype=torch.uint8,
                ),
                page_size,
                54,
                "loop_swa_kv",
            )
            return global_cache, window_cache

        def logical_rows(cache, table, positions):
            pages = view_loop_swa_pages(cache.kv_cache_base, page_size)
            return pages[table[positions // page_size], positions % page_size]

        def copy_prefix_pages(src_cache, src_table, dst_cache, dst_table, pages):
            src = view_loop_swa_pages(src_cache.kv_cache_base, page_size)
            dst = view_loop_swa_pages(dst_cache.kv_cache_base, page_size)
            dst.index_copy_(0, dst_table[pages].long(), src[src_table[pages]])

        for chunk_lengths in ((256,) * 8 + (4,), (256, 192, 59)):
            with self.subTest(chunk_lengths=chunk_lengths):
                total = sum(chunk_lengths)
                reused = total - chunk_lengths[-1]
                pages = (total + page_size - 1) // page_size
                reuse_pages = reused // page_size
                self.assertEqual(reused % page_size, 0)
                positions = torch.arange(total, device=device)
                columns = torch.arange(512, device=device)
                global_values = (((positions[:, None] * 3 + columns) % 17 - 8) / 16).to(
                    dtype
                )
                window_values = (
                    ((positions[:, None] * 5 + columns * 3) % 29 - 14) / 16
                ).to(dtype)
                generator = torch.Generator(device=device).manual_seed(42)
                query = (
                    torch.randn(
                        (total, 64, 576),
                        device=device,
                        dtype=dtype,
                        generator=generator,
                    )
                    / 16
                )
                rope = torch.zeros((total, 64), device=device, dtype=dtype)
                # Each row selects up to 2048 causal Pass 1 positions. Reuse
                # and fresh runs receive exactly the same projected Q/K/topk.
                global_selection = (positions + 1 - topk).clamp_min(0)[
                    :, None
                ] + torch.arange(topk, device=device)
                global_selection = global_selection.masked_fill(
                    global_selection > positions[:, None], -1
                ).int()

                attn_op = SparseMlaFp8Op(64, 512, 64, 128, page_size, 1.0, topk)
                impl = object.__new__(SparseMlaImpl)
                impl.__dict__.update(
                    fmha_impl=attn_op,
                    attn_inputs=SimpleNamespace(is_prefill=True),
                    rope_impl=SimpleNamespace(forward=lambda *_: None),
                    kv_cache_write_op=write,
                    _loop_bank_sched_meta={},
                    _apply_input_bmm=lambda q, _: q,
                    _apply_output_bmm=lambda output, _: output,
                    kv_lora_rank=512,
                    nope_head_dim=512,
                )

                def forward(caches, global_table, window_table, begin, end):
                    pass1, window = caches
                    count = end - begin
                    params = SimpleNamespace(
                        batch_indice_d=torch.zeros(
                            count, device=device, dtype=torch.int32
                        ),
                        qo_indptr_d=i32([0, count], device),
                        kvlen_d=i32([end], device),
                    )
                    impl.fmha_params = impl.rope_params = attn_op.mla_params = params
                    attn_op.block_table = global_table.unsqueeze(0)
                    current = positions[begin:end]
                    write.forward(
                        global_values[begin:end],
                        rope[begin:end],
                        pass1,
                        params,
                        slot_mapping_override=(
                            global_table[current // page_size] * page_size
                            + current % page_size
                        ),
                    )
                    return impl._forward_loop_swa(
                        query[begin:end],
                        window_values[begin:end],
                        rope[begin:end],
                        window,
                        pass1,
                        SimpleNamespace(
                            kv_cache_kernel_block_id_device=window_table.unsqueeze(0),
                            is_prefill=True,
                            cache_store_writer=None,
                        ),
                        54,
                        global_selection[begin:end],
                    )

                dense = make_caches(pages, pages)
                cold = make_caches(pages, ring_size)
                dense_table = i32(list(range(1, pages + 1)), device)
                cold_global = dense_table.flip(0)
                # The last six canonical slots own the physical banks, as in
                # BlockIds::copyCyclicKernelBlocks. Earlier chunks wrap onto
                # those same slots, while the terminal slots remain canonical.
                cold_window = i32(
                    [
                        ring_size - (pages - 1 - position) % ring_size
                        for position in range(pages)
                    ],
                    device,
                )
                begin = 0
                for length in chunk_lengths:
                    end = begin + length
                    reference = forward(dense, dense_table, dense_table, begin, end)
                    actual = forward(cold, cold_global, cold_window, begin, end)
                    torch.testing.assert_close(actual, reference, atol=0.008, rtol=0.01)
                    begin = end

                # Remap cache-hit pages into a new allocation. Only the SWA
                # tail is resident, while all fully written Pass 1 pages load.
                warm = make_caches(pages, retained_pages + 1)
                warm_window = i32(
                    [-1] * (reuse_pages - retained_pages) + [3, 1, 4, 2], device
                )
                prefix_pages = slice(0, reuse_pages)
                tail_pages = slice(reuse_pages - retained_pages, reuse_pages)
                copy_prefix_pages(
                    cold[0], cold_global, warm[0], dense_table, prefix_pages
                )
                copy_prefix_pages(
                    cold[1], cold_window, warm[1], warm_window, tail_pages
                )
                for src, dst, table, old_positions in (
                    (dense[0], warm[0], dense_table, positions[:reused]),
                    (dense[1], warm[1], warm_window, positions[reused - 127 : reused]),
                ):
                    torch.testing.assert_close(
                        logical_rows(dst, table, old_positions),
                        logical_rows(src, dense_table, old_positions),
                        atol=0,
                        rtol=0,
                    )

                actual = forward(warm, dense_table, warm_window, reused, total)
                torch.testing.assert_close(actual, reference, atol=0.008, rtol=0.01)
                torch.testing.assert_close(
                    logical_rows(warm[1], warm_window, positions[reused:]),
                    logical_rows(dense[1], dense_table, positions[reused:]),
                    atol=0,
                    rtol=0,
                )

    def test_cross_page_target_verify_rejection_matches_accepted_only_decode(self):
        self._check_cross_page_target_verify_rejection_matches_accepted_only_decode(
            unit_fp8_scales=False
        )

    @unittest.skipUnless(
        platform.machine() == "x86_64" and (torch.version.cuda or "").startswith("13."),
        "requires CUDA13 x86 for GLM5.4 V32 FlashMLA",
    )
    def test_cross_page_target_verify_rejection_matches_accepted_only_decode_unit_fp8(
        self,
    ):
        self._check_cross_page_target_verify_rejection_matches_accepted_only_decode(
            unit_fp8_scales=True
        )

    def _check_cross_page_target_verify_rejection_matches_accepted_only_decode(
        self, *, unit_fp8_scales
    ):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_impl import (
            SparseMlaFp8Op,
            SparseMlaImpl,
        )
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_kv_cache_write_op import (
            MlaKVCacheWriteOp,
        )
        from rtp_llm.ops import KvCacheDataType
        from rtp_llm.ops.compute_ops import LayerKVCache

        device, dtype = "cuda", torch.bfloat16
        page_size, window, topk = 64, 128, 2048
        anchor, verify_width = 1023, 4
        global_table = i32(list(range(17, 0, -1)), device)
        # Only the tail is resident. Physical pages do not follow logical order.
        window_table = i32([-1] * 13 + [4, 1, 5, 2], device)
        tables = (global_table, window_table)
        write = MlaKVCacheWriteOp(KvCacheDataType.FP8, unit_fp8_scales=unit_fp8_scales)
        attn_op = SparseMlaFp8Op(64, 512, 64, 128, page_size, 1.0, topk)
        if unit_fp8_scales:
            from rtp_llm.models_py.utils.flash_mla_v32 import load_v32_sparse_decode

            attn_op.glm54_v32_decode = load_v32_sparse_decode(64)
        impl = object.__new__(SparseMlaImpl)
        impl.__dict__.update(
            fmha_impl=attn_op,
            rope_impl=SimpleNamespace(forward=lambda *_: None),
            kv_cache_write_op=write,
            _loop_bank_sched_meta={},
            _apply_input_bmm=lambda q, _: q,
            _apply_output_bmm=lambda output, _: output,
            kv_lora_rank=512,
            nope_head_dim=512,
        )

        def rope(rows):
            return torch.zeros((rows, 64), device=device, dtype=dtype)

        def cache_rows(cache, table, logical):
            pages = view_loop_swa_pages(cache.kv_cache_base, page_size)
            return pages[table[logical // page_size], logical % page_size]

        def write_rows(cache, table, logical, values):
            storage = LayerKVCache()
            storage.kv_cache_base = view_loop_swa_pages(cache.kv_cache_base, page_size)
            write.forward(
                values[:, None].expand(-1, 512).contiguous(),
                rope(logical.numel()),
                storage,
                SimpleNamespace(),
                slot_mapping_override=(
                    table[logical // page_size] * page_size + logical % page_size
                ),
            )

        def make_cache(global_bytes=None, window_bytes=None):
            pass1 = LayerKVCache()
            pass1.kv_cache_base = (
                torch.zeros((18, page_size, 656), device=device, dtype=torch.uint8)
                if global_bytes is None
                else global_bytes.clone()
            )
            swa_storage = (
                torch.zeros((6, page_size * 656), device=device, dtype=torch.uint8)
                if window_bytes is None
                else window_bytes.clone()
            )
            return pass1, LayerKVCache(swa_storage, page_size, 54, "loop_swa_kv")

        fixed_topk = i32([5, 896, 1022], device)

        def forward(caches, begin, global_values, swa_values, *, target_verify):
            count = global_values.numel()
            logical = torch.arange(begin, begin + count, device=device)
            params = SimpleNamespace(
                batch_indice_d=torch.zeros(count, device=device, dtype=torch.int32),
                qo_indptr_d=i32([0, count], device),
                kvlen_d=i32([begin + count], device),
            )
            impl.fmha_params = impl.rope_params = attn_op.mla_params = params
            # Target verify presents prefix + four Q rows, so it stages the
            # SWA read bank. Single-token decode reads resident SWA directly.
            impl.attn_inputs = SimpleNamespace(is_prefill=target_verify)
            attn_op.block_table = global_table.unsqueeze(0)
            write_rows(caches[0], global_table, logical, global_values)
            selected = torch.full((count, topk), -1, device=device, dtype=torch.int32)
            selected[:, :3] = fixed_topk
            selected[:, 3] = logical
            return impl._forward_loop_swa(
                torch.zeros((count, 64, 576), device=device, dtype=dtype),
                swa_values[:, None].expand(-1, 512).contiguous(),
                rope(count),
                caches[1],
                caches[0],
                SimpleNamespace(
                    kv_cache_kernel_block_id_device=window_table.unsqueeze(0),
                    is_prefill=target_verify,
                    cache_store_writer=None,
                ),
                54,
                selected,
            )

        def check_joint_mean(result, begin, global_values, swa_values):
            # With zero Q each chosen version of a token has the same weight.
            # Compute the causal mean in logical coordinates, independent of
            # planner indices, packed bytes and physical block numbering.
            expected = torch.stack(
                [
                    (
                        global_values[fixed_topk].float().sum()
                        + global_values[pos].float()
                        + swa_values[pos + 1 - window : pos + 1].float().sum()
                    )
                    / (window + fixed_topk.numel() + 1)
                    for pos in range(begin, begin + result.shape[0])
                ]
            ).to(dtype)
            torch.testing.assert_close(
                result, expected[:, None, None].expand_as(result), atol=0.04, rtol=0
            )

        global_positions = torch.arange(anchor, device=device)
        resident_positions = global_positions[13 * page_size :]
        history_global = 0.4375 * (2 ** (global_positions % 3)).to(dtype)
        history_swa = 0.875 * (2 ** (global_positions % 4)).to(dtype)
        initial = make_cache()
        write_rows(initial[0], global_table, global_positions, history_global)
        write_rows(
            initial[1],
            window_table,
            resident_positions,
            history_swa[resident_positions],
        )
        old_positions = (global_positions, resident_positions)
        initial_bytes = tuple(cache.kv_cache_base for cache in initial)
        verify_global = torch.tensor([3.5, 14, 28, 56], device=device, dtype=dtype)
        verify_swa = torch.tensor([1.75, 28, 56, 112], device=device, dtype=dtype)
        verify_positions = torch.arange(anchor, anchor + verify_width, device=device)
        speculative = make_cache(*initial_bytes)
        verify_result = forward(
            speculative, anchor, verify_global, verify_swa, target_verify=True
        )
        check_joint_mean(
            verify_result,
            anchor,
            torch.cat((history_global, verify_global)),
            torch.cat((history_swa, verify_swa)),
        )
        for after, before, table, positions in zip(
            speculative, initial, tables, old_positions
        ):
            self.assertTrue(
                torch.equal(
                    cache_rows(after, table, positions),
                    cache_rows(before, table, positions),
                )
            )

        next_global = torch.tensor([0.875], device=device, dtype=dtype)
        next_swa = torch.tensor([3.5], device=device, dtype=dtype)
        for accept_len in (1, 2, 4):
            with self.subTest(accept_len=accept_len):
                # accept_len counts the old anchor plus accepted draft rows.
                # The sampled correction/bonus is the next, unexecuted anchor.
                next_anchor = anchor + accept_len
                actual = make_cache(*(cache.kv_cache_base for cache in speculative))
                reference = make_cache(*initial_bytes)
                for cache, table, values in zip(
                    reference, tables, (verify_global, verify_swa)
                ):
                    write_rows(
                        cache, table, verify_positions[:accept_len], values[:accept_len]
                    )
                actual_output = forward(
                    actual, next_anchor, next_global, next_swa, target_verify=False
                )
                expected_output = forward(
                    reference, next_anchor, next_global, next_swa, target_verify=False
                )
                torch.testing.assert_close(
                    actual_output, expected_output, atol=0, rtol=0
                )
                check_joint_mean(
                    actual_output,
                    next_anchor,
                    torch.cat(
                        (history_global, verify_global[:accept_len], next_global)
                    ),
                    torch.cat((history_swa, verify_swa[:accept_len], next_swa)),
                )
                initialized = (
                    torch.arange(next_anchor + 1, device=device),
                    torch.arange(13 * page_size, next_anchor + 1, device=device),
                )
                for got, expected, after_verify, table, valid in zip(
                    actual, reference, speculative, tables, initialized
                ):
                    self.assertTrue(
                        torch.equal(
                            cache_rows(got, table, valid),
                            cache_rows(expected, table, valid),
                        )
                    )
                    if accept_len < verify_width:
                        rewritten = i32([next_anchor], device)
                        self.assertFalse(
                            torch.equal(
                                cache_rows(got, table, rewritten),
                                cache_rows(after_verify, table, rewritten),
                            )
                        )
                        stale = verify_positions[accept_len + 1 :]
                        if stale.numel():
                            self.assertTrue(
                                torch.equal(
                                    cache_rows(got, table, stale),
                                    cache_rows(after_verify, table, stale),
                                )
                            )
                            self.assertFalse(
                                torch.equal(
                                    cache_rows(got, table, stale),
                                    cache_rows(expected, table, stale),
                                )
                            )

    def test_native_topk_2048_excludes_unselected_history_and_future_window_rows(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_impl import (
            SparseMlaFp8Op,
            SparseMlaImpl,
        )
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_kv_cache_write_op import (
            MlaKVCacheWriteOp,
        )
        from rtp_llm.ops import KvCacheDataType
        from rtp_llm.ops.compute_ops import LayerKVCache

        device = "cuda"
        dtype = torch.bfloat16
        page_size, history, topk = 64, 2177, 2048
        total_pages = (history + page_size - 1) // page_size
        pass1 = LayerKVCache()
        pass1.kv_cache_base = torch.zeros(
            (total_pages + 1, page_size, 656), device=device, dtype=torch.uint8
        )
        # Reverse global pages to catch logical IDs used as physical slots.
        table = i32([list(range(total_pages, 0, -1))], device)
        window_table = i32([[-1] * (total_pages - 3) + [3, 2, 1]], device)
        window = LayerKVCache(
            torch.zeros((4, page_size * 656), device=device, dtype=torch.uint8),
            page_size,
            54,
            "loop_swa_kv",
        )
        window_pages = LayerKVCache()
        window_pages.kv_cache_base = view_loop_swa_pages(
            window.kv_cache_base, page_size
        )
        params = SimpleNamespace(
            batch_indice_d=i32([0, 0], device),
            qo_indptr_d=i32([0, 2], device),
            kvlen_d=i32([history], device),
        )
        attn_op = SparseMlaFp8Op(64, 512, 64, 128, page_size, 1.0, topk)
        attn_op.block_table = table
        attn_op.mla_params = params
        write = MlaKVCacheWriteOp(KvCacheDataType.FP8)
        impl = object.__new__(SparseMlaImpl)
        impl.__dict__.update(
            fmha_impl=attn_op,
            fmha_params=params,
            attn_inputs=SimpleNamespace(is_prefill=False),
            rope_impl=SimpleNamespace(forward=lambda *_: None),
            rope_params=params,
            kv_cache_write_op=write,
            _loop_bank_sched_meta={},
            _apply_input_bmm=lambda q, _: q,
            _apply_output_bmm=lambda output, _: output,
            kv_lora_rank=512,
            nope_head_dim=512,
        )

        positions = torch.arange(history, device=device)
        global_slots = (
            table[0, positions // page_size].to(torch.long) * page_size
            + positions % page_size
        )
        selected_value, excluded_value, overlap_value = 0.875, 224.0, 1.75
        old_swa_value, first_swa_value, second_swa_value = 3.5, 7.0, 224.0
        # One accidentally selected history row should exceed the tolerance.
        values = torch.where(positions < topk, selected_value, excluded_value)
        values[-2:] = overlap_value
        write.forward(
            values[:, None].expand(-1, 512).to(dtype).contiguous(),
            torch.zeros((history, 64), device=device, dtype=dtype),
            pass1,
            params,
            slot_mapping_override=global_slots,
        )
        old_window = positions[history - 129 : history - 2]
        old_window_slots = (
            window_table[0, old_window // page_size].to(torch.long) * page_size
            + old_window % page_size
        )
        write.forward(
            torch.full((127, 512), old_swa_value, device=device, dtype=dtype),
            torch.zeros((127, 64), device=device, dtype=dtype),
            window_pages,
            params,
            slot_mapping_override=old_window_slots,
        )

        # Make the second fresh row large enough that future leakage cannot
        # hide within the tolerance for packed FP8 values.
        new_values = torch.tensor(
            [first_swa_value, second_swa_value], device=device, dtype=dtype
        )
        result = impl._forward_loop_swa(
            torch.zeros((2, 64, 576), device=device, dtype=dtype),
            new_values[:, None].expand(-1, 512).contiguous(),
            torch.zeros((2, 64), device=device, dtype=dtype),
            window,
            pass1,
            SimpleNamespace(
                kv_cache_kernel_block_id_device=window_table,
                is_prefill=False,
                cache_store_writer=None,
            ),
            54,
            i32(
                [
                    list(range(topk - 1)) + [history - 2],
                    list(range(1, topk)) + [history - 1],
                ],
                device,
            ),
        )
        # Equal logits give one mean over 2048 selected global rows and 128
        # causal local rows. Query 0 cannot read the second fresh row.
        global_sum = (topk - 1) * selected_value + overlap_value
        expected = torch.tensor(
            [
                (global_sum + 127 * old_swa_value + first_swa_value) / (topk + 128),
                (global_sum + 126 * old_swa_value + first_swa_value + second_swa_value)
                / (topk + 128),
            ],
            device=device,
            dtype=dtype,
        )
        torch.testing.assert_close(
            result, expected[:, None, None].expand_as(result), atol=0.04, rtol=0
        )


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class LoopSwaFusedPlanTest(unittest.TestCase):
    def test_staging_exact_with_padding_missing_pages_and_graph_updates(self):
        table = torch.arange(1, 6001, dtype=torch.int32).reshape(3, 2000)
        table[:, ::7] = -1
        table[:, ::11] = 0
        requests = i32([0, 0, 1, 1, 1, 1, 1, 1, 0, 0])
        offsets = i32([0, 2, 8, 8])
        lengths = i32([100000, 127, 0])
        args = [table, requests, offsets, lengths]
        device_args = []
        for tensor in args:
            shape = list(tensor.shape)
            shape[-1] *= 2
            backing = torch.empty(shape, dtype=torch.int32, device="cuda")
            view = backing[..., ::2]
            view.copy_(tensor)
            device_args.append(view)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                plan_loop_swa(*device_args, 64, stage_prefill=True)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = plan_loop_swa(*device_args, 64, stage_prefill=True)
        for values in ([100000, 127, 0], [0, 0, 0], [128, 129, 256], [120000, 3, 1]):
            lengths.copy_(i32(values))
            device_args[-1].copy_(lengths)
            graph.replay()
            expected = plan_loop_swa(*args, 64, stage_prefill=True)
            for name in (
                "write_slots",
                "attention_indices",
                "active_queries",
                "prefix_slots",
                "fresh_slots",
            ):
                torch.testing.assert_close(
                    getattr(actual, name).cpu(), getattr(expected, name), rtol=0, atol=0
                )



class DecodeInactiveMaskTest(unittest.TestCase):
    def test_mask_exact_strides_empty_and_fallback(self):
        from rtp_llm.models_py.triton_kernels.sparse_mla.loop_swa_decode_plan import mask_inactive_rows
        for device in ("cpu", "cuda"):
            for dtype in (torch.int32, torch.int64):
                for rows in (0, 1, 10, 12, 14, 16, 18, 20, 120):
                    for width in (0, 1, 127, 128, 257, 2048):
                        storage = torch.randint(-1, 100000, (rows * 2, width * 2), device=device, dtype=dtype)
                        indices = storage[::2, ::2]
                        flags = (torch.arange(rows * 2, device=device) % 3 == 0)[::2]
                        original = storage.clone()
                        expected = indices.masked_fill(~flags[:, None], -1)
                        actual = mask_inactive_rows(indices, flags)
                        self.assertTrue(torch.equal(actual, expected))
                        self.assertTrue(torch.equal(storage, original))
        with self.assertRaises(ValueError):
            mask_inactive_rows(torch.zeros(2, 3), torch.ones(3, dtype=torch.bool))

    def test_mask_graph_updated_active_rows(self):
        from rtp_llm.models_py.triton_kernels.sparse_mla.loop_swa_decode_plan import mask_inactive_rows
        indices = torch.arange(20 * 514, device="cuda", dtype=torch.int32).reshape(20, 514)[:, ::2]
        flags = torch.ones(40, device="cuda", dtype=torch.bool)[::2]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            mask_inactive_rows(indices, flags)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = mask_inactive_rows(indices, flags)
        for step in range(5):
            flags.copy_(torch.arange(20, device="cuda") % (step + 1) == 0)
            indices.add_(17)
            graph.replay()
            self.assertTrue(torch.equal(actual, indices.masked_fill(~flags[:, None], -1)))


if __name__ == "__main__":
    unittest.main()
