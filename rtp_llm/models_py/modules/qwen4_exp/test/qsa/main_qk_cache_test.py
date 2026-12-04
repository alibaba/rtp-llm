import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.models_py.modules.qwen4_exp.qsa.main_qk_cache import prepare_main_qk_cache

from rtp_llm.models_py.modules.qwen4_exp.test.support.main_qk_cache import (
    MainQkCacheFixture,
)
from rtp_llm.ops.fused_rope_kvcache_op import _get_fused_rope_kvcache


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class MainQkCacheTest(MainQkCacheFixture, unittest.TestCase):
    def setUp(self):
        if torch.cuda.get_device_capability() not in ((9, 0), (12, 0)):
            self.skipTest("SM90/SM120 required")
        torch.manual_seed(81002)
        self.init_fixture()

    def compare(self, c):
        cfg, norm, source, positions, params, original, table, lens, initial = c
        copies = [
            SimpleNamespace(
                kv_cache_base=initial.kv_cache_base.clone(),
                kv_scale_base=initial.kv_scale_base.clone(),
            )
            for _ in range(2)
        ]
        source_saved = source.clone()
        operation = self.prepared(c, copies[1])
        self.assertIsNotNone(operation)
        torch.testing.assert_close(
            copies[1].kv_cache_base.view(torch.uint8),
            initial.kv_cache_base.view(torch.uint8),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            copies[1].kv_scale_base, initial.kv_scale_base, rtol=0, atol=0
        )
        actual = operation.run()
        expected = original.forward(norm(source.clone()), copies[0], params)
        torch.testing.assert_close(
            actual, expected[:, : cfg.head_num * 256], rtol=0, atol=0
        )
        torch.testing.assert_close(source, source_saved, rtol=0, atol=0)
        torch.testing.assert_close(
            copies[0].kv_cache_base.view(torch.uint8),
            copies[1].kv_cache_base.view(torch.uint8),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            copies[0].kv_scale_base, copies[1].kv_scale_base, rtol=0, atol=0
        )

    def test_physical_page_offset_beyond_signed_int32(self):
        self.compare(self.case(3, 1, 4, [124], pool_pages=32769))

    def test_native_query_cache_scale_bytes_across_pages_and_heads(self):
        for heads in (3, 6, 12):
            for batch, query in (
                (4, 1),
                (1, 4),
                (2, 4),
                (3, 4),
                (4, 4),
                (5, 4),
                (6, 4),
                (7, 4),
                (8, 4),
                (3, 3),
            ):
                for prefix in (0, 127, 4093):
                    c = self.case(
                        heads, batch, query, [prefix + i for i in range(batch)]
                    )
                    c[3][:, ::2] = -1
                    c[3][0] = 0
                    if prefix == 127:
                        c[1].q_weight = c[1].q_weight.bfloat16()
                        c[1].k_weight = c[1].k_weight.bfloat16()
                    self.compare(c)

    def test_native_dense_packed_cache_and_four_dimensional_scales(self):
        c = list(self.case(12, 4, 4, [127, 255, 4093, 19]))
        cache = c[-1]
        cache.kv_cache_base = cache.kv_cache_base.view(cache.kv_cache_base.shape[0], -1)
        cache.kv_scale_base = cache.kv_scale_base.view(-1, 2, 1, 128)
        c[4].padding_offset = torch.zeros(16, device="cuda", dtype=torch.int32)
        self.compare(c)

    def test_dummy_page_zero_matches_native_with_disjoint_positions(self):
        c = list(self.case(12, 4, 4, [1, 11, 21, 31]))
        c[6].zero_()
        c[4].kv_cache_offset.copy_(
            _get_fused_rope_kvcache().convert_offset_to_block_array(c[6])
        )
        self.compare(c)

    def test_inactive_lengths_preserve_cache_and_scale_storage_guards(self):
        for length in (0, -1, -126, torch.iinfo(torch.int32).min):
            with self.subTest(length=length):
                c = self.case(12, 8, 4, [0] * 8)
                c[3].fill_(1)
                c[6].zero_()
                c[7].fill_(length)
                initial = c[-1]
                guard_bytes = 32768
                cache_bytes = initial.kv_cache_base.numel()
                cache_storage = torch.full(
                    (cache_bytes + 2 * guard_bytes,),
                    0x35,
                    device="cuda",
                    dtype=torch.uint8,
                )
                scale_elems = initial.kv_scale_base.numel()
                scale_storage = torch.full(
                    (scale_elems + 256,), 3.0, device="cuda", dtype=torch.float32
                )
                cache = SimpleNamespace(
                    kv_cache_base=cache_storage[guard_bytes : guard_bytes + cache_bytes]
                    .view(torch.float8_e4m3fn)
                    .view_as(initial.kv_cache_base),
                    kv_scale_base=scale_storage[128 : 128 + scale_elems].view_as(
                        initial.kv_scale_base
                    ),
                )
                before_cache = cache_storage.clone()
                before_scales = scale_storage.clone()
                operation = self.prepared(c, cache)
                self.assertIsNotNone(operation)
                output = operation.run()
                self.assertTrue(bool(torch.isfinite(output).all()))
                torch.testing.assert_close(cache_storage, before_cache, rtol=0, atol=0)
                torch.testing.assert_close(scale_storage, before_scales, rtol=0, atol=0)

    def test_single_row_retains_original_complete_consumer(self):
        for query in (1, 2, 3):
            c = self.case(12, 1, query, [127])
            self.assertIsNone(self.prepared(c, c[-1]))

    def test_unsupported_layout_returns_before_any_write(self):
        c = self.case(12, 1, 4, [127])
        initial = c[-1]
        for mode in ("cache_stride", "scale_stride", "bf16_cache"):
            cache = SimpleNamespace(
                kv_cache_base=initial.kv_cache_base, kv_scale_base=initial.kv_scale_base
            )
            if mode == "cache_stride":
                base = torch.zeros(
                    initial.kv_cache_base.shape[0],
                    65664,
                    device="cuda",
                    dtype=torch.float8_e4m3fn,
                )
                cache.kv_cache_base = torch.as_strided(
                    base, initial.kv_cache_base.shape, (65664, 32768, 32768, 256, 1)
                )
            elif mode == "scale_stride":
                base = torch.zeros(initial.kv_scale_base.shape[0], 272, device="cuda")
                cache.kv_scale_base = base[:, :256]
            else:
                cache.kv_cache_base = initial.kv_cache_base.bfloat16()
            before_cache = cache.kv_cache_base.view(torch.uint8).clone()
            before_scales = cache.kv_scale_base.clone()
            self.assertIsNone(self.prepared(c, cache))
            torch.testing.assert_close(
                before_cache, cache.kv_cache_base.view(torch.uint8), rtol=0, atol=0
            )
            torch.testing.assert_close(
                before_scales, cache.kv_scale_base, rtol=0, atol=0
            )

    def test_two_graphs_refresh_positions_pages_gamma_lengths_and_scales(self):
        c = self.case(12, 4, 4, [127, 255, 4093, 19])
        cfg, norm, source, positions, params, original, table, lens, cache = c
        graphs = []
        outputs = []
        for _ in range(3):
            self.prepared(c, cache).run()
        for _ in range(2):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs.append(self.prepared(c, cache).run())
            graphs.append(graph)
        for generation in range(8):
            source.normal_()
            positions.random_(0, 32768)
            norm.q_weight.normal_(0, 0.1)
            norm.k_weight.normal_(0, 0.1)
            lens.add_(1)
            params.prefix_lengths.add_(1)
            table.copy_(table.flip(1))
            params.kv_cache_offset.copy_(
                _get_fused_rope_kvcache().convert_offset_to_block_array(table)
            )
            cache.kv_cache_base.copy_(
                (torch.randn_like(cache.kv_cache_base, dtype=torch.float32) * 0.2).to(
                    torch.float8_e4m3fn
                )
            )
            cache.kv_scale_base.uniform_(0.1, 2.0)
            oracle = SimpleNamespace(
                kv_cache_base=cache.kv_cache_base.clone(),
                kv_scale_base=cache.kv_scale_base.clone(),
            )
            graphs[generation % 2].replay()
            expected = original.forward(norm(source.clone()), oracle, params)
            torch.testing.assert_close(
                outputs[generation % 2], expected[:, :3072], rtol=0, atol=0
            )
            torch.testing.assert_close(
                cache.kv_cache_base.view(torch.uint8),
                oracle.kv_cache_base.view(torch.uint8),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                cache.kv_scale_base, oracle.kv_scale_base, rtol=0, atol=0
            )
        for graph in graphs:
            graph.reset()

    def test_target_owner_routes_raw_norm_and_gate(self):
        from rtp_llm.models_py.modules.qwen4_exp.qsa.sparse_gqa_impl import (
            SparseGqaFmhaImpl,
        )

        c = self.case(12, 1, 4, [127])
        source = c[2]
        gate = torch.zeros(4, 3072, device="cuda", dtype=torch.bfloat16)
        result = torch.empty_like(gate)
        owner = SimpleNamespace(
            is_target_verify=True,
            _is_mtp_draft=False,
            attn_configs=SimpleNamespace(use_logn_attn=False),
            forward=Mock(return_value=result),
        )
        actual = SparseGqaFmhaImpl.forward_with_qk_norm_and_output_gate(
            owner, source, c[-1], 3, gate, c[1]
        )
        self.assertIs(actual, result)
        owner.forward.assert_called_once_with(
            source, c[-1], 3, qk_norm=c[1], output_gate=gate
        )

    def test_fused_launch_failure_marks_mutation_before_run(self):
        from rtp_llm.models_py.modules.qwen4_exp.qsa.sparse_gqa_impl import (
            SparseGqaFmhaImpl,
        )

        c = self.case(12, 1, 4, [127])
        owner = self.mutation_owner(c)

        def fail():
            self.assertTrue(owner._qsa_main_cache_mutation_started)
            raise RuntimeError("injected fused writer launch failure")

        operation = SimpleNamespace(run=Mock(side_effect=fail))
        with patch(
            "rtp_llm.models_py.modules.qwen4_exp.qsa.main_qk_cache.prepare_main_qk_cache",
            return_value=operation,
        ):
            with self.assertRaisesRegex(
                RuntimeError, "injected fused writer launch failure"
            ):
                SparseGqaFmhaImpl.forward(
                    owner,
                    c[2],
                    c[-1],
                    3,
                    selected_indices=torch.empty(
                        4, 2051, device="cuda", dtype=torch.int32
                    ),
                    qk_norm=c[1],
                )
        owner.rope_kvcache_impl.forward.assert_not_called()

    def test_tiny_fallback_normalizes_once_then_uses_original_writer(self):
        from rtp_llm.models_py.modules.qwen4_exp.qsa.sparse_gqa_impl import (
            SparseGqaFmhaImpl,
        )

        c = self.case(12, 1, 1, [127])
        owner = self.mutation_owner(c)
        normalized = c[1](c[2].clone())
        norm = Mock(return_value=normalized)

        def stop(qkv, cache, params):
            self.assertIs(qkv, normalized)
            self.assertTrue(owner._qsa_main_cache_mutation_started)
            raise RuntimeError("original writer reached")

        owner.rope_kvcache_impl.forward.side_effect = stop
        with patch(
            "rtp_llm.models_py.modules.qwen4_exp.qsa.main_qk_cache.prepare_main_qk_cache",
            return_value=None,
        ):
            with self.assertRaisesRegex(RuntimeError, "original writer reached"):
                SparseGqaFmhaImpl.forward(
                    owner,
                    c[2],
                    c[-1],
                    3,
                    selected_indices=torch.empty(
                        1, 2051, device="cuda", dtype=torch.int32
                    ),
                    qk_norm=norm,
                )
        norm.assert_called_once_with(c[2])

    def test_sm90_bf16_cache_page64_and_c32_verify(self):
        if torch.cuda.get_device_capability() != (9, 0):
            self.skipTest("SM90 required")
        for page_size, shape_fn in (
            (128, lambda p: (p, 2, 1, 128, 256)),
            (64, lambda p: (p, 32768)),
        ):
            c = list(self.case(6, 32, 4, [63 + i for i in range(32)]))
            cfg, norm, source, positions, params, original, table, lens, _ = c
            cfg.kernel_tokens_per_block = page_size
            original = type(original)(cfg)
            columns = (max(63 + i for i in range(32)) + 4 + page_size - 1) // page_size
            pages = 1 + 32 * columns
            table = torch.arange(1, pages, device="cuda", dtype=torch.int32).view(
                32, columns
            )
            params.kv_cache_offset = (
                _get_fused_rope_kvcache().convert_offset_to_block_array(table)
            )
            dut_backing = (
                torch.randn(*shape_fn(pages), device="cuda", dtype=torch.bfloat16) * 0.2
            )
            ref_backing = dut_backing.clone()
            ref_cache = SimpleNamespace(kv_cache_base=ref_backing, kv_scale_base=None)
            plan = SimpleNamespace(kv_lens=lens, block_table=table, page_size=page_size)
            op = prepare_main_qk_cache(
                source,
                positions,
                norm,
                cfg.rope_config,
                dut_backing,
                None,
                plan,
                params,
            )
            self.assertIsNotNone(op)
            actual = op.run()
            expected = original.forward(norm(source.clone()), ref_cache, params)
            torch.testing.assert_close(actual, expected[:, :1536], rtol=0, atol=0)
            torch.testing.assert_close(dut_backing, ref_backing, rtol=0, atol=0)

    def test_sm90_pdl_waits_for_adjacent_lens_producer_when_meta_not_pre_ready(self):
        if torch.cuda.get_device_capability() != (9, 0):
            self.skipTest("SM90 PDL test requires Hopper GPU")
        import triton
        import triton.language as tl

        @triton.jit
        def _delayed_lens_producer(DST, SRC, N: tl.constexpr, SPIN: tl.constexpr):
            tl.extra.cuda.gdc_launch_dependents()
            acc = tl.zeros((), dtype=tl.int32)
            for i in range(SPIN):
                acc = acc + (i & 1)
            offs = tl.arange(0, N)
            vals = tl.load(SRC + offs) + (acc - acc)
            tl.store(DST + offs, vals)

        cfg, norm, source, positions, params, original, table, target_lens, _ = (
            self.case(12, 4, 4, [63, 127, 128, 255])
        )
        n = int(target_lens.numel())
        live_lens = torch.zeros_like(target_lens)
        pages = int(table.max().item()) + 2
        dut_backing = (
            torch.randn(pages, 2, 1, 128, 256, device="cuda", dtype=torch.bfloat16)
            * 0.2
        )
        ref_backing = dut_backing.clone()
        ref_cache = SimpleNamespace(kv_cache_base=ref_backing, kv_scale_base=None)
        plan = SimpleNamespace(kv_lens=live_lens, block_table=table, page_size=128)
        op = prepare_main_qk_cache(
            source, positions, norm, cfg.rope_config, dut_backing, None, plan, params
        )
        self.assertIsNotNone(op)
        self.assertFalse(op.pre_ready_meta)

        _delayed_lens_producer[(1,)](live_lens, target_lens, N=n, SPIN=4096, launch_pdl=True)
        actual = op.run()
        expected = original.forward(norm(source.clone()), ref_cache, params)
        torch.testing.assert_close(actual, expected[:, :3072], rtol=0, atol=0)
        torch.testing.assert_close(dut_backing, ref_backing, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
