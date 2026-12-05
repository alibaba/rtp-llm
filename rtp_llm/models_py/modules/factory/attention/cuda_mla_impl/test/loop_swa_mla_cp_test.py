import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.loop_swa_mla_cp import (
    MAX_SELECTED_QUERY_ROWS,
    _read_owned_packed_rows,
    choose_dense_cp_kv,
    cp_kv_lookahead_bytes,
    exchange_selected_cp_kv,
    join_loop_cp_indices,
    prefer_dense_loop_history,
    prepare_cp_kv_exchange,
    prepare_cp_kv_selection,
    prepare_cp_kv_selection_pair,
    selected_cp_tile_fits,
    selected_g_workspace_rows,
    upconvert_contiguous_mla_rows,
)


def _selected_cp_worker(rank, world_size, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        # Two nonempty request regions separated by one zero-length request.
        # Each rank uses a different physical page ordering and compact tail.
        starts = torch.tensor([0, 8, 8], dtype=torch.int32)
        owner_stride = 12
        pages = torch.zeros(8, 4, 656, dtype=torch.uint8)
        first, second, last = [(rank + pos) % 7 + 1 for pos in (0, 2, 4)]
        table = torch.tensor([[first, second], [-1, -1], [last, -1]])

        def expected_row(owner, local_row):
            return ((torch.arange(656) + owner * 31 + local_row * 7) % 251).byte()

        valid = [0, 1, 2, 3, 4, 8, 9]
        for row in valid:
            physical_page = [first, second, last][row // 4]
            pages[physical_page, row % 4] = expected_row(rank, row)

        selections = (
            [[26, -1, 9, 26], [16, 45, 4, -1]],
            [],
            [[45, 45, 38, 9]],
            [[38, -1, 12, 2]],
        )
        topk = torch.tensor(selections[rank], dtype=torch.int32).reshape(-1, 4)
        selection = prepare_cp_kv_selection(topk, owner_stride, dist.group.WORLD)
        exchange = prepare_cp_kv_exchange(selection, owner_stride, dist.group.WORLD)
        gathered = exchange_selected_cp_kv(
            exchange, pages, table, starts, dist.group.WORLD
        )
        unique = sorted({row for row in topk.flatten().tolist() if row >= 0})
        expected_ids = topk.clone()
        for ordinal, row in enumerate(unique):
            expected_ids[topk == row] = ordinal
        torch.testing.assert_close(exchange.indices, expected_ids)
        if unique:
            torch.testing.assert_close(
                gathered,
                torch.stack(
                    [expected_row(*divmod(row, owner_stride)) for row in unique]
                ),
            )
        else:
            assert gathered.shape == (0, 656)
        remote_requests = sum(exchange.ask_sizes) - exchange.ask_sizes[rank]
        assert remote_requests == sum(row // owner_stride != rank for row in unique)
        assert sum(exchange.serve_sizes) - exchange.serve_sizes[rank] == sum(
            len(
                {
                    row
                    for row_list in rows
                    for row in row_list
                    if row >= 0 and row // owner_stride == rank
                }
            )
            for dest, rows in enumerate(selections)
            if dest != rank
        )
        def check_exchange(candidate, reference, reference_exchange, reference_payload):
            torch.testing.assert_close(candidate.indices, reference.indices)
            torch.testing.assert_close(
                candidate.rank_major_rows, reference.rank_major_rows
            )
            for name in (
                "ask_sizes", "serve_sizes", "max_ask", "max_serve", "remote_rows"
            ):
                assert getattr(candidate, name) == getattr(reference, name)
            result = prepare_cp_kv_exchange(candidate, owner_stride, dist.group.WORLD)
            torch.testing.assert_close(result.owned_rows, reference_exchange.owned_rows)
            rows = exchange_selected_cp_kv(
                result, pages, table, starts, dist.group.WORLD
            )
            torch.testing.assert_close(rows, reference_payload)

        # The second tile has different duplicate IDs, responders and an empty
        # query rank, so swapping either the tile or source axes changes bytes.
        second_topk = torch.tensor(
            selections[(rank + 1) % world_size], dtype=torch.int32
        ).reshape(-1, 4)
        second_ref = prepare_cp_kv_selection(
            second_topk, owner_stride, dist.group.WORLD
        )
        second_exchange = prepare_cp_kv_exchange(
            second_ref, owner_stride, dist.group.WORLD
        )
        second_rows = exchange_selected_cp_kv(
            second_exchange, pages, table, starts, dist.group.WORLD
        )
        with (
            patch.object(
                dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor
            ) as counts,
            patch.object(
                dist, "all_to_all_single", wraps=dist.all_to_all_single
            ) as transfers,
        ):
            current, following = prepare_cp_kv_selection_pair(
                topk, second_topk, owner_stride, dist.group.WORLD
            )
            check_exchange(current, selection, exchange, gathered)
            check_exchange(following, second_ref, second_exchange, second_rows)
            assert counts.call_count == 1
            assert transfers.call_count == 4

        # A completely idle tile takes the same collective path on all ranks.
        idle = prepare_cp_kv_selection(topk[:0], owner_stride, dist.group.WORLD)
        idle_exchange = prepare_cp_kv_exchange(idle, owner_stride, dist.group.WORLD)
        idle_packed = exchange_selected_cp_kv(
            idle_exchange, pages, table, starts, dist.group.WORLD
        )
        assert idle_exchange.indices.numel() == idle_packed.numel() == 0
        assert idle.remote_rows == idle.max_ask == idle.max_serve == 0
    finally:
        dist.destroy_process_group()


def _selected_cp_native_worker(
    rank,
    world_size,
    rendezvous,
    all_queries_valid=False,
    unit_fp8_scales=False,
    provider_packed=False,
):
    from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import (
        flashmla_sparse_cp_impl as cp,
    )
    from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_kv_cache_write_op import (
        MlaKVCacheWriteOp,
    )
    from rtp_llm.ops import KvCacheDataType
    from rtp_llm.ops.compute_ops import LayerKVCache

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        device_id=device,
        timeout=timedelta(seconds=120),
    )
    try:
        torch.manual_seed(1729)
        dtype = torch.bfloat16
        page_tokens = 64
        owner_stride = 2 * page_tokens
        global_rows = world_size * owner_stride
        offsets = torch.tensor([0, 2, 6, 64, 65, 68], device=device)
        full_slots = (
            torch.arange(world_size, device=device)[:, None] * owner_stride + offsets
        ).flatten()
        rng = torch.Generator(device=device).manual_seed(314159)
        ckv = torch.randn(
            full_slots.numel(), 512, generator=rng, device=device, dtype=dtype
        )
        rope = torch.randn(
            full_slots.numel(), 64, generator=rng, device=device, dtype=dtype
        )
        writer = MlaKVCacheWriteOp(
            KvCacheDataType.FP8, unit_fp8_scales=unit_fp8_scales
        )

        def pack(num_pages, slots, values, pos):
            cache = LayerKVCache()
            cache.kv_cache_base = torch.zeros(
                (num_pages, page_tokens, 656), device=device, dtype=torch.uint8
            )
            writer.forward(values, pos, cache, None, slot_mapping_override=slots)
            return cache

        # Each rank stores only its own two pages under an arbitrary block
        # table; independently build the dense reference in rank-major order.
        first, second = (3, 1) if rank % 2 == 0 else (1, 3)
        local_slots = offsets + torch.where(
            offsets < page_tokens,
            first * page_tokens,
            (second - 1) * page_tokens,
        )
        local_values = slice(rank * offsets.numel(), (rank + 1) * offsets.numel())
        local_cache = pack(4, local_slots, ckv[local_values], rope[local_values])
        if not unit_fp8_scales:
            dense_cache = pack(2 * world_size, full_slots, ckv, rope)
        swa_slots = torch.arange(6, device=device)
        swa = pack(1, swa_slots, ckv[:6] * 0.125, rope[:6]).kv_cache_base

        width = 576
        padded_queries = 23
        local_queries = (
            padded_queries if all_queries_valid else (23, 0, 7, 19)[rank % 4]
        )
        local_ids = torch.arange(padded_queries, device=device).flip(0)[:local_queries]
        topk = torch.full((local_queries, 2048), -1, device=device, dtype=torch.int32)
        window = torch.full((local_queries, 128), -1, device=device, dtype=torch.int32)
        if local_queries:
            route = torch.arange(local_queries, device=device)
            # The two requests have independent global and SWA rows.
            request = (route % 2) * 3
            token = route % 3
            rows_per_owner = offsets.numel()

            def row(owner_offset):
                owner = (route + rank + owner_offset) % world_size
                return full_slots[owner * rows_per_owner + request + token]

            topk[:, :4] = torch.stack(
                (row(0), row(1), row(0), row(world_size // 2)),
                dim=1,
            )
            window[:, :2] = torch.stack(
                (request + token, request + (token + 1) % 3), dim=1
            )
        q = torch.randn(
            (padded_queries, 64, width), generator=rng, device=device, dtype=dtype
        )

        if unit_fp8_scales:
            q = q.to(torch.float8_e4m3fn).to(dtype)
        impl = object.__new__(cp.SparseMlaCpImpl)
        impl.kv_lora_rank = 512
        impl.rope_head_dim = 64
        impl.fmha_impl = SimpleNamespace(
            scale=width**-0.5,
            prefill_cp_size=world_size,
            prefill_cp_rank=rank,
            sharded_total_local_kv_len=owner_stride,
            sharded_actual_total_local_kv_len=11,
            sharded_workspace_starts=torch.tensor(
                [0, page_tokens], device=device, dtype=torch.int32
            ),
            block_table=torch.tensor(
                [[first], [second]], device=device, dtype=torch.int32
            ),
            kv_cache_sharded=True,
            use_cuda_graph=False,
        )
        if provider_packed:
            from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.glm54_packed_attention import (
                Glm54PackedAttention,
                attend_bf16_banks,
            )

            op = impl.fmha_impl
            op.glm54_packed_attention = Glm54PackedAttention()
            op.precomputed_kv_offsets = torch.zeros(
                local_ids.numel(), device=device, dtype=torch.int32
            )
            # The fixture's indices already encode rank-major logical rows.
            op.sharded_kv_restore_indices = torch.arange(
                global_rows, device=device, dtype=torch.int32
            )
            op.kv_lora_rank = 512
            op.qk_rope_head_dim = 64
            op.top_k = 2048
            with patch.object(cp, "_get_group", return_value=dist.group.WORLD):
                global_out = cp.SparseMlaFp8CPOp._attend_glm54_selected_global(
                    op, q[local_ids], local_cache, topk, padded_queries
                )
        impl._apply_input_bmm = lambda q, _: q
        impl._apply_output_bmm = lambda output, _: output
        args = (
            q,
            local_ids,
            local_cache,
            swa,
            topk,
            window,
            6 if local_queries else 0,
            padded_queries,
            54,
        )
        tile_rows = 16 if provider_packed else 8
        with (
            patch.object(cp, "_get_group", return_value=dist.group.WORLD),
            patch.object(cp, "MAX_SELECTED_QUERY_ROWS", tile_rows),
            patch.object(
                cp, "prepare_cp_kv_selection_pair", wraps=cp.prepare_cp_kv_selection_pair
            ) as pairs,
            patch.object(
                cp,
                "choose_dense_cp_kv",
                side_effect=(
                    AssertionError("provider attention used a dense history gather")
                    if provider_packed else None
                ),
                return_value=False,
            ),
        ):
            selected = impl._attend_loop_cp_selected_bf16(*args, selection_source=topk)
            assert len(impl._loop_cp_selection_plan.tiles) == (
                padded_queries + tile_rows - 1
            ) // tile_rows
            assert pairs.call_count == int(not provider_packed)
            with patch.object(
                cp, "prepare_cp_kv_selection", side_effect=AssertionError
            ):
                cached = impl._attend_loop_cp_selected_bf16(
                    *args, selection_source=topk
                )
        if world_size == 8 and not all_queries_valid:
            from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import (
                loop_swa_mla_cp,
            )

            # Exercise the eager early-dense branch on a real NCCL stream.
            # Empty-Q ranks still supply pages and join before recycling them.
            stream = torch.cuda.Stream()
            completed = torch.cuda.Event()
            impl._glm53_prefill_workspace = object()
            impl.kv_overlap_stream = lambda: stream

            def gather(cache, _, *, received, rank_major):
                assert cache is local_cache and rank_major
                assert torch.cuda.current_stream() == stream
                local_rows = torch.empty(
                    (owner_stride, width), dtype=dtype, device=device
                )
                upconvert_contiguous_mla_rows(
                    cache.kv_cache_base[impl.fmha_impl.block_table.flatten().long()],
                    local_rows,
                )
                dist.all_gather_into_tensor(received, local_rows)
                # Make the read-scope fence observable on the empty-Q ranks.
                torch.cuda._sleep(5_000_000)
                completed.record(stream)

            impl.fmha_impl._gather_sharded_kv_cache = gather
            with (
                patch.object(cp, "_get_group", return_value=dist.group.WORLD),
                patch.object(loop_swa_mla_cp, "MAX_SELECTED_QUERY_ROWS", 4),
                patch.object(
                    cp.SparseMlaCpImpl, "overlap_kv_projections", property(lambda _: True)
                ),
                patch.object(cp, "prepare_cp_kv_selection", side_effect=AssertionError),
            ):
                overlapped = impl._attend_loop_cp_selected_bf16(*args)
            torch.cuda.current_stream().synchronize()
            assert completed.query()
            if local_queries:
                torch.testing.assert_close(overlapped, selected, rtol=0, atol=0)
            else:
                assert overlapped is None
        if not local_queries:
            assert cached is selected is None
            return

        dense = torch.empty((global_rows + 6, width), device=device, dtype=dtype)
        if unit_fp8_scales:
            # Build the reference without the cache writer, row exchange or
            # cache upconverter. Unselected holes in the last page stay zero.
            dense.zero_()
            dense[full_slots, :512] = ckv.to(torch.float8_e4m3fn).to(dtype)
            dense[full_slots, 512:] = rope.to(torch.float8_e4m3fn).to(dtype)
            dense[global_rows:, :512] = (ckv[:6] * 0.125).to(torch.float8_e4m3fn).to(dtype)
            dense[global_rows:, 512:] = rope[:6].to(torch.float8_e4m3fn).to(dtype)
        else:
            upconvert_contiguous_mla_rows(dense_cache.kv_cache_base, dense[:global_rows])
            upconvert_contiguous_mla_rows(swa, dense[global_rows:])
        if provider_packed:
            expected_global = attend_bf16_banks(
                q[local_ids], dense[:global_rows].unsqueeze(1), topk,
                impl.fmha_impl.scale,
            )
            torch.testing.assert_close(global_out, expected_global, rtol=0, atol=0)
        expected = impl._attend_loop_cp_bf16(
            q, local_ids, dense, topk, window, global_rows, 54
        )
        torch.testing.assert_close(selected, expected, rtol=0, atol=0)
        torch.testing.assert_close(cached, expected, rtol=0, atol=0)
        if world_size == 8 and all_queries_valid:
            # Reach the capture guard on a real CUDA stream. Keep one ordinary
            # kernel in the capture so capture_end never has an empty graph.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                with unittest.TestCase().assertRaisesRegex(
                    RuntimeError, "requires eager execution"
                ):
                    impl._forward_loop_swa_cp(q, None, None, None, None, None, 54, topk)
                q.fill_(0)
    finally:
        dist.destroy_process_group()


def _selection(device):
    # Gathered rank-major rows are [11, padding, 3, padding]. A logical
    # query selecting token 0 reads rank-major row 2, not row 0.
    restore = torch.tensor([2, 0], dtype=torch.int32, device=device)
    topk = torch.full((2, 2048), -1, dtype=torch.int32, device=device)
    topk[:, 0] = restore
    local = torch.full((2, 128), -1, dtype=torch.int32, device=device)
    local[:, 0] = 0
    local[1, 1] = 1
    return topk, local


class LoopSwaCpTest(unittest.TestCase):
    def test_sm103_history_wire_dispatch(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_cp_impl import (
            SparseMlaCpImpl,
        )

        impl = object.__new__(SparseMlaCpImpl)
        impl._cp_size = 8
        impl._compact_history = True
        self.assertFalse(impl._compact_history_fits(131_072 - 1))
        self.assertTrue(impl._compact_history_fits(131_072))
        self.assertTrue(impl._compact_history_fits(307200, fresh_local_rows=1920))
        self.assertFalse(impl._compact_history_fits(614400, staged_swa_rows=30784))
        self.assertFalse(impl._compact_history_fits(409600, fresh_local_rows=51200))
        impl._compact_history = False
        self.assertFalse(impl._compact_history_fits(307200))

    def test_joint_bf16_keeps_the_outer_query_tile_and_row_order(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import (
            flashmla_sparse_cp_impl as cp,
        )

        impl = cp.SparseMlaCpImpl.__new__(cp.SparseMlaCpImpl)
        impl.fmha_impl = SimpleNamespace(scale=0.25)
        impl.kv_lora_rank = 2
        impl._apply_input_bmm = lambda query, _: query
        impl._apply_output_bmm = lambda output, _: output
        for rows in (1, 127, 128, 129, 256, 333):
            with self.subTest(rows=rows):
                q = torch.arange(rows * 2).reshape(rows, 1, 2)
                ids = torch.arange(rows).flip(0)
                topk = torch.arange(rows, dtype=torch.int32)[:, None]
                window = torch.cat((topk, torch.full_like(topk, -1)), dim=1)
                fused = torch.zeros(rows * 2, 2)
                calls = []

                def attention(query, bank, indices, scale, *, d_v):
                    calls.append(query.shape[0])
                    torch.testing.assert_close(query, q[ids])
                    torch.testing.assert_close(indices[:, 0, :1], topk)
                    torch.testing.assert_close(indices[:, 0, 1], window[:, 0] + rows)
                    torch.testing.assert_close(indices[:, 0, 2], window[:, 1])
                    self.assertEqual(bank.data_ptr(), fused.data_ptr())
                    self.assertEqual((scale, d_v), (0.25, 2))
                    return query, None, None

                with patch.object(cp, "flash_mla_sparse_fwd", attention, create=True):
                    result = impl._attend_loop_cp_bf16(
                        q, ids, fused, topk, window, rows, 54
                    )
                self.assertEqual(calls, [rows])
                torch.testing.assert_close(result, q[ids])

    def test_sharded_loop_rejects_graph_before_writing_or_gathering(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import (
            flashmla_sparse_cp_impl as cp,
        )

        impl = object.__new__(cp.SparseMlaCpImpl)
        for graph_enabled, capturing in ((True, False), (False, True)):
            with self.subTest(graph_enabled=graph_enabled, capturing=capturing):
                impl.fmha_impl = SimpleNamespace(
                    kv_cache_sharded=True, use_cuda_graph=graph_enabled
                )
                with (
                    patch.object(
                        torch.cuda,
                        "is_current_stream_capturing",
                        return_value=capturing,
                    ),
                    self.assertRaisesRegex(RuntimeError, "requires eager execution"),
                ):
                    # Inputs are intentionally absent. The error precedes accesses
                    # to any tensor, cache bank or communication state.
                    impl._forward_loop_swa_cp(
                        None, None, None, None, None, None, 54, None
                    )

    @unittest.skipUnless(dist.is_gloo_available(), "requires CPU Gloo collectives")
    def test_selected_rows_across_four_ranks_include_an_empty_query_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shared"
            mp.start_processes(
                _selected_cp_worker,
                args=(4, path.as_uri()),
                nprocs=4,
                start_method="fork",
            )

    def test_set_adapts_to_observed_overlap_and_bounds_dense_fallback(self):
        bf16_row_bytes = 1152
        routing_entries = MAX_SELECTED_QUERY_ROWS * 2048
        for history in (128 * 1024, 1024**2):
            capacity = selected_g_workspace_rows(history, bf16_row_bytes)
            self.assertLessEqual(capacity * bf16_row_bytes, 72 * 1024**2)
            for cp_size in (4, 8):
                dense_workspace = (history + history // cp_size) * bf16_row_bytes
                dense_remote = (cp_size - 1) * history * bf16_row_bytes
                overlap = SimpleNamespace(
                    max_ask=2048,
                    max_serve=2048 * cp_size,
                    remote_rows=2048 * cp_size,
                )
                spread = SimpleNamespace(
                    max_ask=routing_entries,
                    max_serve=routing_entries,
                    remote_rows=cp_size * routing_entries,
                )
                self.assertTrue(
                    selected_cp_tile_fits(
                        overlap, routing_entries, capacity, 656, bf16_row_bytes
                    )
                )
                self.assertFalse(
                    selected_cp_tile_fits(
                        spread, routing_entries, capacity, 656, bf16_row_bytes
                    )
                )
                self.assertFalse(
                    choose_dense_cp_kv(
                        overlap,
                        2048 // cp_size,
                        MAX_SELECTED_QUERY_ROWS,
                        656,
                        dense_workspace,
                        dense_remote,
                    )
                )
                self.assertEqual(
                    choose_dense_cp_kv(
                        spread,
                        2048 // cp_size,
                        MAX_SELECTED_QUERY_ROWS,
                        656,
                        dense_workspace,
                        dense_remote,
                    ),
                    history == 128 * 1024,
                )

    def test_lookahead_memory_is_bounded(self):
        self.assertEqual(cp_kv_lookahead_bytes(0, 2048), 0)
        self.assertEqual(cp_kv_lookahead_bytes(256, 2048), (2 * 256 * 2048 + 1) * 4)
        self.assertEqual(cp_kv_lookahead_bytes(257, 2048), 0)
        selection = SimpleNamespace(max_ask=0, max_serve=0)
        capacity = (176 * 1024**2) // 2
        self.assertTrue(selected_cp_tile_fits(selection, 0, capacity, 656, 2))
        self.assertFalse(selected_cp_tile_fits(selection, 0, capacity, 656, 2, 4))

    def test_combined_indices_retain_padding_and_offset_only_swa(self):
        topk, local = _selection("cpu")
        joined = join_loop_cp_indices(topk, local, swa_offset=4)
        self.assertEqual(joined.shape, (2, 1, 2176))
        self.assertEqual(joined.dtype, torch.int32)
        self.assertEqual(joined[:, 0, :2].tolist(), [[2, -1], [0, -1]])
        self.assertEqual(joined[:, 0, 2048:2050].tolist(), [[4, -1], [4, 5]])
        self.assertTrue((joined[:, 0, 2050:] == -1).all())

    def test_rank_major_float32_scale_reference_uses_one_softmax(self):
        topk, local = _selection("cpu")
        joined = join_loop_cp_indices(topk, local, swa_offset=4).squeeze(1)
        # One E4M3 value per row is enough to expose the change in scale.
        original = torch.tensor([11, 0, 3, 0, 5, 59], dtype=torch.float32)
        scale = original / 448
        scales = torch.where(scale > 0, scale, 1)
        encoded = (original / scales).to(torch.float8_e4m3fn).float()
        operands = (encoded * scales).to(torch.bfloat16).float()
        torch.testing.assert_close(operands, original, rtol=0, atol=0)
        valid = joined >= 0
        weights = (
            torch.zeros_like(joined, dtype=torch.float32)
            .masked_fill(~valid, float("-inf"))
            .softmax(1)
        )
        outputs = (weights * operands[joined.clamp_min(0)]).sum(1)
        torch.testing.assert_close(outputs, torch.tensor([4.0, 25.0]))
        paged_scale = 2 ** torch.floor(torch.log2(scales[2]))
        self.assertEqual((encoded[2] * paged_scale).item(), 1.75)
        self.assertEqual(operands[2].item(), 3.0)

    def test_gather_writes_only_the_rank_major_prefix(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl import (
            flashmla_sparse_cp_impl as cp,
        )

        cache = SimpleNamespace(kv_cache_base=torch.zeros(1, 64, 656))
        impl = object.__new__(cp.SparseMlaCpImpl)
        impl.kv_lora_rank = 512
        impl.rope_head_dim = 64
        local = torch.full((2, 576), 3.0, dtype=torch.bfloat16)

        def gather_cache(source, output, *, gather, rank_major):
            self.assertIs(source, cache)
            self.assertIsNone(output)
            self.assertTrue(rank_major)
            gather(local, cp.Group.TP)

        def copy_ranks(target, values, *, group):
            self.assertIs(group, cp.Group.TP)
            self.assertEqual(target.shape, (4, 576))
            self.assertTrue(target.is_contiguous())
            self.assertEqual(target.untyped_storage().nbytes(), 6 * 576 * 2)
            target[:2].copy_(values)
            target[2:].copy_(values + 5)

        impl.fmha_impl = SimpleNamespace(_gather_sharded_kv_cache=gather_cache)
        with patch.object(cp, "all_gather_into_tensor", side_effect=copy_ranks):
            joint = impl._gather_loop_cp_bf16(cache, prefix_rows=4, swa_rows=2)
        joint[4:].fill_(9)
        self.assertEqual(joint[:, 0].tolist(), [3, 3, 8, 8, 9, 9])


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10,
    "requires SM10x for the sharded CP BF16 sparse kernel",
)
class LoopSwaCpNativeTest(unittest.TestCase):
    def test_packed_history_zeros_padding_without_reading_absent_pages(self):
        from rtp_llm.models_py.triton_kernels.sparse_mla.cp_cache_fusion import (
            pack_padded_history,
        )

        # Request 0 has no pages; the second request has a noncontiguous
        # physical page mapping and ends in the middle of its second page.
        backing = torch.randint(0, 256, (5, 64, 672), dtype=torch.uint8, device="cuda")
        pages = backing[:, :, :656]
        table = torch.tensor([[-1, -1], [3, 1]], dtype=torch.int32, device="cuda")
        starts = torch.tensor([0, 64], dtype=torch.int32, device="cuda")
        lengths = torch.tensor([0, 65], dtype=torch.int32, device="cuda")
        actual = pack_padded_history(pages, table, starts, lengths, 192)
        expected = torch.zeros_like(actual)
        expected[64:128].copy_(pages[3])
        expected[128].copy_(pages[1, 0])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_prefer_dense_loop_history_uses_shared_query_and_workspace_bounds(self):
        minimum = 4 * MAX_SELECTED_QUERY_ROWS
        mib = 1024**2
        bounds = (640 * mib - 1, 640 * mib, 640 * mib + 1,
                  896 * mib - 1, 896 * mib, 896 * mib + 1)
        for cp_size in (2, 4, 8, 16):
            for query_bound in (minimum - 1, minimum, minimum + 1):
                for size in bounds:
                    with self.subTest(cp_size=cp_size, q=query_bound, size=size):
                        budget = (896 if cp_size == 8 else 640) * mib
                        self.assertEqual(
                            prefer_dense_loop_history(query_bound, size, cp_size),
                            query_bound >= minimum and size <= budget,
                        )

        # The original traffic probe retains its smaller limit even for
        # long queries with a sparse plan above the retained metadata budget.
        selection = SimpleNamespace(remote_rows=2**26)
        def choose(size):
            return choose_dense_cp_kv(
                selection, 4096, 256, 656, size - mib, 2**29,
                topk=2048, swa_workspace_bytes=mib,
            )

        self.assertTrue(choose(640 * mib))
        self.assertFalse(choose(640 * mib + 1))
        self.assertFalse(choose(896 * mib))

    def test_owner_gather_preserves_all_bytes_and_skips_empty_requests(self):
        from rtp_llm.models_py.triton_kernels.sparse_mla.cp_cache_fusion import (
            try_gather_owned_packed_rows,
        )

        device = torch.device("cuda")
        pages = (
            torch.arange(8 * 4 * 672, device=device).byte().view(8, 4, 672)[:, :, :656]
        )
        starts = torch.tensor([0, 8, 8], dtype=torch.int32, device=device)
        table = torch.tensor([[5, 1, 99], [-1, -1, 99], [7, 6, 99]], device=device)[
            :, :2
        ]
        ids = torch.tensor(
            [9, 0, 7, 8, 4, 3, 11, 7, 2], dtype=torch.int32, device=device
        )
        physical = [
            (7, 1),
            (5, 0),
            (1, 3),
            (7, 0),
            (1, 0),
            (5, 3),
            (7, 3),
            (1, 3),
            (5, 2),
        ]
        expected = torch.stack([pages[i, j] for i, j in physical])
        for owner in (ids, ids.long()):
            actual = try_gather_owned_packed_rows(pages, table, starts, owner)
            self.assertIsNotNone(actual)
            self.assertTrue(torch.equal(actual, expected))
        empty = _read_owned_packed_rows(pages, table, starts, ids[:0])
        self.assertEqual(empty.shape, (0, 656))
        # Byte-strided storage cannot be treated as linear packed row bytes.
        backing = pages.repeat_interleave(2, dim=2)[:, :, ::2]
        self.assertIsNone(try_gather_owned_packed_rows(backing, table, starts, ids))
        self.assertTrue(
            torch.equal(_read_owned_packed_rows(backing, table, starts, ids), expected)
        )

    def test_join_handles_padding_and_strides_without_changing_global_ids(self):
        from rtp_llm.models_py.triton_kernels.sparse_mla.cp_cache_fusion import (
            try_join_loop_indices,
        )

        for k, w in ((7, 3), (2048, 128)):
            g = (
                (torch.arange(3 * (k + 1), device="cuda", dtype=torch.int32) - 2)
                .view(3, k + 1)[:, :k]
            )
            s = (
                (torch.arange(3 * (w + 1), device="cuda", dtype=torch.int32) - 3)
                .view(3, w + 1)[:, :w]
            )
            expected = torch.cat(
                (g, torch.where(s >= 0, s + 65536, -1)), dim=1
            ).unsqueeze(1)
            self.assertTrue(torch.equal(try_join_loop_indices(g, s, 65536), expected))
            self.assertTrue(
                torch.equal(join_loop_cp_indices(g[:0], s[:0], 65536), expected[:0])
            )
            # Existing heterogeneous index callers keep native type promotion.
            self.assertTrue(
                torch.equal(join_loop_cp_indices(g.long(), s, 65536), expected.long())
            )

    def test_contiguous_upconvert_reuses_metadata_for_different_tails_and_streams(self):
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        device = torch.device("cuda")
        current = torch.cuda.current_stream()
        second = torch.cuda.Stream()
        pages = torch.randint(0, 256, (3, 8, 656), dtype=torch.uint8, device=device)
        pages[:, :, 512:528].view(torch.float32).copy_(
            torch.tensor([0.25, 0.5, 1.0, 4.0], device=device)
        )
        second.wait_stream(current)
        for rows, stream in ((1, current), (17, second), (24, current), (2, second)):
            with torch.cuda.stream(stream):
                actual = torch.zeros(
                    (rows + 2, 576), device=device, dtype=torch.bfloat16
                )
                oracle = torch.zeros_like(actual)
                tensors = dict(device=device, dtype=torch.int32)
                rtp_llm_ops.cp_gather_and_upconvert_fp8_kv_cache_v2(
                    pages,
                    oracle[1:-1],
                    torch.arange(3, **tensors).unsqueeze(0),
                    torch.full((1,), rows, **tensors),
                    torch.zeros(1, **tensors),
                    1,
                    rows,
                )
                upconvert_contiguous_mla_rows(pages, actual[1:-1])
                self.assertTrue(
                    torch.equal(oracle.view(torch.int16), actual.view(torch.int16))
                )
        current.wait_stream(second)

    def test_upconverts_float32_scales_and_attends_once_to_both_banks(self):
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.flashmla_sparse_cp_impl import (
            SparseMlaCpImpl,
        )
        from rtp_llm.models_py.modules.factory.attention.cuda_mla_impl.mla_kv_cache_write_op import (
            MlaKVCacheWriteOp,
        )
        from rtp_llm.ops import KvCacheDataType
        from rtp_llm.ops.compute_ops import LayerKVCache

        device = "cuda"
        dtype = torch.bfloat16
        writer = MlaKVCacheWriteOp(KvCacheDataType.FP8)

        def pack(values):
            rows = torch.tensor(values, device=device, dtype=dtype)
            cache = LayerKVCache()
            cache.kv_cache_base = torch.zeros(
                (1, 64, 656), device=device, dtype=torch.uint8
            )
            writer.forward(
                rows[:, None].expand(-1, 512).contiguous(),
                torch.zeros(rows.numel(), 64, device=device, dtype=dtype),
                cache,
                None,
                slot_mapping_override=torch.arange(rows.numel(), device=device),
            )
            return cache.kv_cache_base

        fused = torch.empty((6, 576), device=device, dtype=dtype)
        upconvert_contiguous_mla_rows(pack([11, 0, 3, 0]), fused[:4])
        upconvert_contiguous_mla_rows(pack([5, 59]), fused[4:])
        torch.testing.assert_close(
            fused[:, 0], torch.tensor([11, 0, 3, 0, 5, 59], device=device, dtype=dtype)
        )
        topk, local = _selection(device)
        impl = object.__new__(SparseMlaCpImpl)
        impl.fmha_impl = SimpleNamespace(scale=1.0)
        impl.kv_lora_rank = 512
        impl._apply_input_bmm = lambda q, _: q
        impl._apply_output_bmm = lambda output, _: output
        result = impl._attend_loop_cp_bf16(
            torch.zeros((2, 64, 576), device=device, dtype=dtype),
            torch.arange(2, device=device),
            fused,
            topk,
            local,
            4,
            54,
        )
        expected = torch.tensor([4.0, 25.0], device=device, dtype=dtype)
        torch.testing.assert_close(
            result, expected[:, None, None].expand_as(result), atol=0.04, rtol=0
        )


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.cuda.device_count() >= 4
    and all(torch.cuda.get_device_capability(rank)[0] == 10 for rank in range(4)),
    "requires four SM10x GPUs for true CP sparse KV exchange",
)
class LoopSwaCpDistributedNativeTest(unittest.TestCase):
    def test_selected_fp8_rows_match_dense_joint_attention(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shared"
            mp.spawn(
                _selected_cp_native_worker,
                args=(4, path.as_uri()),
                nprocs=4,
                join=True,
            )


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.cuda.device_count() >= 8
    and all(torch.cuda.get_device_capability(rank)[0] == 10 for rank in range(8)),
    "requires eight SM10x GPUs for CP8 sparse KV exchange",
)
class LoopSwaCpEightRankNativeTest(unittest.TestCase):
    def _check_selected_rows(self, all_queries_valid):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shared"
            mp.spawn(
                _selected_cp_native_worker,
                args=(8, path.as_uri(), all_queries_valid),
                nprocs=8,
                join=True,
            )

    def test_all_query_rows_and_graph_capture_guard(self):
        self._check_selected_rows(all_queries_valid=True)

    def test_idle_ranks_and_padded_query_rows(self):
        self._check_selected_rows(all_queries_valid=False)


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.cuda.device_count() >= 2
    and all(torch.cuda.get_device_capability(rank)[0] == 10 for rank in range(2)),
    "requires two SM10x GPUs for native unit-FP8 CP sparse KV exchange",
)
class LoopSwaCpUnitFp8Test(unittest.TestCase):
    def test_partial_pages_and_empty_query_rank_match_direct_cast(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shared"
            mp.spawn(
                _selected_cp_native_worker,
                args=(2, path.as_uri(), False, True),
                nprocs=2,
                join=True,
            )


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.cuda.device_count() >= 2
    and all(torch.cuda.get_device_capability(rank) == (10, 3) for rank in range(2)),
    "requires two SM103 GPUs for provider packed CP sparse exchange",
)
class Glm54ProviderPackedCpTest(unittest.TestCase):
    def test_global_and_loop_read_selected_partial_pages_with_empty_rank(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shared"
            mp.spawn(
                _selected_cp_native_worker,
                args=(2, path.as_uri(), False, False, True),
                nprocs=2,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
