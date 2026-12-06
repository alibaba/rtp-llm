"""CPU and SM120 GPU ABI compatibility tests for DeepGEMM wrapper and MQA dispatch."""

from __future__ import annotations

import os
import subprocess
import sys
import types
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from rtp_llm.models_py.kernels.cuda import deepgemm_mqa, deepgemm_wrapper
from rtp_llm.models_py.utils.arch import is_sm120


def _fake_deep_gemm_282() -> SimpleNamespace:
    return SimpleNamespace(
        __version__="2.8.2+dcf3b02.cu132",
        fp8_mqa_logits=lambda *a, **kw: None,
        fp8_paged_mqa_logits=lambda *a, **kw: None,
        get_legacy_paged_mqa_logits_metadata=lambda *a, **kw: None,
        get_paged_mqa_logits_metadata=lambda *a, **kw: None,
        get_num_sms=lambda: 132,
    )


class DeepGemmCompatCpuTest(unittest.TestCase):
    def test_cpu_safe_import_without_deep_gemm(self) -> None:
        # Verify CPU-safe import even when deep_gemm is blocked in sys.modules.
        probe = (
            "import sys; sys.modules['deep_gemm'] = None; "
            "import rtp_llm.models_py.kernels.cuda.deepgemm_wrapper"
        )
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        res = subprocess.run(
            [sys.executable, "-c", probe],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"stdout={res.stdout}\nstderr={res.stderr}")

    def test_version_and_mqa_abi_fallbacks_without_wheel_version_assumptions(
        self,
    ) -> None:
        # Accepting optional 'v' prefix avoids silent 2D->1D regression on version strings.
        self.assertEqual(deepgemm_mqa._parse_version_str("v2.8.2"), (2, 8, 2))
        v_backend = SimpleNamespace(
            __version__="v2.8.2",
            fp8_mqa_logits=lambda *a, **kw: None,
        )
        self.assertTrue(deepgemm_mqa.fp8_paged_mqa_uses_2d_context_lens(v_backend))

        # SM100 DSv4 keeps Triton fallback on 2.8.2 unless allow_sm100_legacy_metadata=True.
        sm100_282 = SimpleNamespace(
            __version__="2.8.2+dcf3b02.cu132",
            fp8_mqa_logits=lambda *a, **kw: None,
            fp8_paged_mqa_logits=lambda *a, **kw: None,
            get_legacy_paged_mqa_logits_metadata=lambda *a, **kw: None,
        )
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_capability", return_value=(10, 0)),
        ):
            self.assertFalse(
                deepgemm_mqa.supports_mqa_logits(
                    torch.device("cuda", 0), backend=sm100_282
                )
            )
            self.assertFalse(
                deepgemm_mqa.supports_paged_mqa_logits(
                    torch.device("cuda", 0), 64, backend=sm100_282
                )
            )
            self.assertTrue(
                deepgemm_mqa.supports_mqa_logits(
                    torch.device("cuda", 0),
                    backend=sm100_282,
                    allow_sm100_legacy_metadata=True,
                )
            )
            self.assertTrue(
                deepgemm_mqa.supports_paged_mqa_logits(
                    torch.device("cuda", 0),
                    64,
                    backend=sm100_282,
                    allow_sm100_legacy_metadata=True,
                )
            )

        # 7-arg -> 6-arg TypeError fallback in run_legacy_fp8_mqa_logits.
        calls = []

        def six_arg_mqa(q_in, k_pair, w_in, ks, ke, clean):
            calls.append((q_in.shape, len(calls), clean))
            return torch.full((1, 4), 2.0)

        six_backend = SimpleNamespace(
            __version__="2.8.2",
            fp8_mqa_logits=six_arg_mqa,
        )
        six_backend.fp8_mqa_logits.__doc__ = "max_seqlen_k: int"
        q = torch.empty((1, 1, 8))
        k = torch.empty((4, 8))
        ks_t = torch.tensor([0], dtype=torch.int32)
        ke_t = torch.tensor([2], dtype=torch.int32)
        with patch("torch.cuda.device", lambda *_: nullcontext()):
            out = deepgemm_mqa.run_legacy_fp8_mqa_logits(
                six_backend,
                q,
                k,
                torch.ones(4),
                torch.ones((1, 1)),
                ks_t,
                ke_t,
                clean_logits=True,
                max_seqlen_k=2,
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(tuple(out.shape), (1, 2))

    def test_fp8_fp4_paged_mqa_logits_wrapper_forwarding(self) -> None:
        recorded = []
        sentinel_indices = torch.tensor([0, 1], dtype=torch.int32)
        operands = (
            (torch.empty(0), None),
            torch.empty(0),
            torch.empty(0),
            torch.empty(0),
            torch.empty(0),
            torch.empty(0),
        )

        def fake_impl(
            _q,
            _kv,
            _w,
            _ctx,
            _bt,
            _meta,
            max_context_len,
            indices=None,
            *,
            clean_logits=False,
            logits_dtype=torch.float32,
        ):
            recorded.append((indices, clean_logits, logits_dtype))
            return torch.zeros((2, max_context_len), dtype=logits_dtype)

        with patch.object(
            deepgemm_wrapper, "_fp8_fp4_paged_mqa_logits_impl", fake_impl
        ):
            out_default = deepgemm_wrapper.fp8_fp4_paged_mqa_logits(*operands, 64)
            out_kw = deepgemm_wrapper.fp8_fp4_paged_mqa_logits(
                *operands,
                128,
                indices=sentinel_indices,
                clean_logits=True,
                logits_dtype=torch.float32,
            )

        self.assertEqual(tuple(out_default.shape), (2, 64))
        self.assertEqual(tuple(out_kw.shape), (2, 128))
        self.assertEqual(recorded[0], (None, False, torch.float32))
        self.assertIs(recorded[1][0], sentinel_indices)
        self.assertEqual(recorded[1][1:], (True, torch.float32))

    def test_get_theoretical_mk_alignment_fallback(self) -> None:
        calls = []

        def two_arg(expected_m, num_groups):
            calls.append(("two_arg", expected_m, num_groups))
            return 128

        def one_arg(expected_m):
            calls.append(("one_arg", expected_m))
            return 64

        with patch.dict(
            sys.modules,
            {
                "deep_gemm": SimpleNamespace(
                    get_theoretical_mk_alignment_for_contiguous_layout=two_arg
                )
            },
        ):
            self.assertEqual(
                deepgemm_wrapper.get_theoretical_mk_alignment_for_contiguous_layout(
                    19, 3
                ),
                128,
            )
        with patch.dict(
            sys.modules,
            {
                "deep_gemm": SimpleNamespace(
                    get_theoretical_mk_alignment_for_contiguous_layout=one_arg
                )
            },
        ):
            self.assertEqual(
                deepgemm_wrapper.get_theoretical_mk_alignment_for_contiguous_layout(
                    19, 3
                ),
                64,
            )
        self.assertEqual(calls, [("two_arg", 19, 3), ("one_arg", 7)])

    def test_legacy_paged_mqa_schedule_getter_matrix(self) -> None:
        def legacy_fn(*a, **kw):
            return "legacy"

        def unsuffixed_fn(*a, **kw):
            return "unsuffixed"

        w282 = SimpleNamespace(
            __version__="2.8.2",
            get_legacy_paged_mqa_logits_metadata=legacy_fn,
            get_paged_mqa_logits_metadata=unsuffixed_fn,
        )
        self.assertIs(
            deepgemm_mqa.get_legacy_paged_mqa_schedule_getter(w282),
            legacy_fn,
        )
        w282_unsuffixed_only = SimpleNamespace(
            __version__="2.8.2",
            get_paged_mqa_logits_metadata=unsuffixed_fn,
        )
        self.assertIs(
            deepgemm_mqa.get_legacy_paged_mqa_schedule_getter(w282_unsuffixed_only),
            unsuffixed_fn,
        )
        self.assertIsNone(
            deepgemm_mqa.get_legacy_paged_mqa_schedule_getter(
                SimpleNamespace(__version__="2.8.2")
            )
        )

    def test_mega_csa_schedule_gates_on_cpu(self) -> None:
        from rtp_llm.models_py.modules.dsv4.fp8.decode.mega_support import (
            mega_schedule_getter,
        )

        # Mega CSA prefers get_legacy_paged_mqa_logits_metadata and falls back to
        # get_paged_mqa_logits_metadata when absent.
        w282 = _fake_deep_gemm_282()
        self.assertIs(
            mega_schedule_getter(w282), w282.get_legacy_paged_mqa_logits_metadata
        )
        w282_no_legacy = SimpleNamespace(
            __version__="2.8.2",
            get_paged_mqa_logits_metadata=lambda *a, **kw: None,
        )
        self.assertIs(
            mega_schedule_getter(w282_no_legacy),
            w282_no_legacy.get_paged_mqa_logits_metadata,
        )
        self.assertIsNone(mega_schedule_getter(SimpleNamespace(__version__="2.8.2")))

    def test_estimate_mega_moe_symm_buffer_bytes_uses_mma_type_and_nine_args(
        self,
    ) -> None:
        from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.buffer import (
            estimate_mega_moe_symm_buffer_bytes,
        )

        calls = []

        def fake_symm_size(
            group_size,
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
            mma_type,
            activation,
            num_shared_experts,
        ):
            calls.append(
                (
                    group_size,
                    num_experts,
                    num_max_tokens_per_rank,
                    num_topk,
                    hidden,
                    intermediate_hidden,
                    mma_type,
                    activation,
                    num_shared_experts,
                )
            )
            return (4096, lambda _t: ())

        fake_dg = types.ModuleType("deep_gemm")
        fake_dg._C = SimpleNamespace(get_symm_buffer_size_for_mega_moe=fake_symm_size)
        with patch.dict(sys.modules, {"deep_gemm": fake_dg}):
            fp8_bytes = estimate_mega_moe_symm_buffer_bytes(
                8, 256, 128, 6, 4096, 2048, use_fp8_dispatch=True, activation="swiglu"
            )
            bf16_bytes = estimate_mega_moe_symm_buffer_bytes(
                8, 256, 128, 6, 4096, 2048, use_fp8_dispatch=False, activation="swiglu"
            )

        self.assertEqual(fp8_bytes, 4096)
        self.assertEqual(bf16_bytes, 4096)
        self.assertEqual(calls[0][6:], ("fp8xfp4", "swiglu", 0))
        self.assertEqual(calls[1][6:], ("bf16xbf16", "swiglu", 0))

    def test_mega_moe_prewarms_locality_domains_when_warmup_disabled(self) -> None:
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors import (
            mega_moe,
        )

        getter = Mock()
        fake_dg = types.ModuleType("deep_gemm")
        fake_dg._C = SimpleNamespace(
            locality_domain=SimpleNamespace(get_balanced_sm_locality_domains=getter)
        )
        with patch.dict(sys.modules, {"deep_gemm": fake_dg}):
            # CPU device never imports or calls deep_gemm locality_domain.
            mega_moe._prewarm_deep_gemm_locality_domains(torch.device("cpu"))
            getter.assert_not_called()

            with (
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.device", lambda *_: nullcontext()),
                patch.dict(os.environ, {"MODEL_WARM_UP": "0"}),
            ):
                mega_moe._prewarm_deep_gemm_locality_domains(torch.device("cuda", 0))
                getter.assert_called_once_with()

        # Also check MegaMoeExecutor._setup_buffer_and_warmup calls _prewarm_deep_gemm_locality_domains.
        fake_executor = SimpleNamespace(
            cfg=SimpleNamespace(),
            _defer_buffer_until_shared_weights=False,
            _num_shared_experts=0,
            _defer_jit_until_shared_weights=False,
            _allocate_mega_buffer=lambda: object(),
            _allocate_mega_output=lambda: SimpleNamespace(
                device=torch.device("cuda", 0)
            ),
            _new_input_packer=lambda: object(),
            _maybe_warmup_jit_once=Mock(),
        )
        with (
            patch.object(
                mega_moe, "_get_validated_world_ep_group", return_value=object()
            ),
            patch.object(
                mega_moe, "_prewarm_deep_gemm_locality_domains"
            ) as prewarm_mock,
            patch.dict(os.environ, {"MODEL_WARM_UP": "0"}),
        ):
            mega_moe.MegaMoeExecutor._setup_buffer_and_warmup(fake_executor)
        prewarm_mock.assert_called_once_with(torch.device("cuda", 0))
        fake_executor._maybe_warmup_jit_once.assert_called_once()

    def test_sm90_num_heads_gating_across_callers(self) -> None:
        from rtp_llm.models_py.modules.base.cuda import indexer_op as base_idx_op

        fake_dg = _fake_deep_gemm_282()
        cuda_dev = torch.device("cuda", 0)
        q64 = SimpleNamespace(is_cuda=True, device=cuda_dev, shape=(2, 1, 64, 128))
        q16 = SimpleNamespace(is_cuda=True, device=cuda_dev, shape=(2, 1, 16, 128))

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_capability", return_value=(9, 0)),
            patch.object(base_idx_op, "deep_gemm", fake_dg),
            patch.dict(sys.modules, {"deep_gemm": fake_dg}),
        ):
            self.assertTrue(base_idx_op._can_use_deepgemm_mqa(q64))
            self.assertFalse(base_idx_op._can_use_deepgemm_mqa(q16))
            self.assertTrue(base_idx_op._can_use_deepgemm_paged_mqa(q64, 64))
            self.assertFalse(base_idx_op._can_use_deepgemm_paged_mqa(q16, 64))

    def test_indexer_decode_op_fp8_decode_logits_layout_and_repeat(self) -> None:
        from rtp_llm.models_py.modules.base.cuda import indexer_op as base_idx_op
        from rtp_llm.models_py.modules.dsv4.decode import indexer_decode_op as dsv4_dec

        B, q_len, H, D, block_kv, T = 2, 3, 64, 128, 4, 5
        T_padded = 8  # 2 blocks per req -> 4 blocks total
        recorded = {}

        def fake_quant(x, **kwargs):
            rows = x.shape[0]
            if "scale_tma_aligned" in kwargs and kwargs["scale_tma_aligned"]:
                fp8 = torch.zeros((rows, D), dtype=torch.float8_e4m3fn)
                scale = torch.ones((rows, 1), dtype=torch.float32)
                return fp8, scale
            fp8 = (
                (torch.arange(rows * D, dtype=torch.int64) % 13 + 1)
                .view(rows, D)
                .to(torch.uint8)
                .view(torch.float8_e4m3fn)
            )
            scale = torch.arange(1, rows + 1, dtype=torch.float32).view(rows, 1)
            return fp8, scale

        def fake_paged(
            q, kv_cache, weights, ctx_lens, block_table, blk_sz, max_ctx_len
        ):
            recorded["q_shape"] = tuple(q.shape)
            recorded["kv_shape"] = tuple(kv_cache.shape)
            recorded["kv_cache"] = kv_cache.clone()
            recorded["ctx_lens"] = ctx_lens.clone()
            recorded["block_table"] = block_table.clone()
            recorded["blk_sz"] = blk_sz
            recorded["max_ctx_len"] = max_ctx_len
            return torch.zeros((B * q_len, max_ctx_len), dtype=torch.float32)

        q = torch.randn((B, q_len, H, D), dtype=torch.bfloat16)
        kv = torch.randn((B, T, D), dtype=torch.bfloat16)
        weights = torch.ones((B, q_len, H), dtype=torch.bfloat16)
        cmp_lens = torch.tensor([5, 3], dtype=torch.int32)

        with (
            patch(
                "rtp_llm.models_py.kernels.cuda.fp8_kernel.sgl_per_token_group_quant_fp8",
                side_effect=fake_quant,
            ),
            patch.object(
                base_idx_op, "_fp8_paged_mqa_logits_compat", side_effect=fake_paged
            ),
        ):
            out = dsv4_dec._fp8_decode_logits(
                q, kv, weights, cmp_lens, 128, "fp32", block_kv, 1.0
            )

        self.assertEqual(tuple(out.shape), (B, q_len, T_padded))
        self.assertEqual(recorded["q_shape"], (B * q_len, 1, H, D))
        self.assertEqual(recorded["kv_shape"], (4, block_kv, 1, D + 4))
        self.assertEqual(recorded["blk_sz"], block_kv)
        self.assertEqual(recorded["max_ctx_len"], T_padded)
        torch.testing.assert_close(
            recorded["ctx_lens"],
            torch.tensor([[5], [5], [5], [3], [3], [3]], dtype=torch.int32),
        )
        torch.testing.assert_close(
            recorded["block_table"],
            torch.tensor(
                [[0, 1], [0, 1], [0, 1], [2, 3], [2, 3], [2, 3]], dtype=torch.int32
            ),
        )
        # Check block-planar layout: first block_kv*D bytes are FP8 K, last block_kv*4 bytes are FP32 scales.
        flat_blk0 = recorded["kv_cache"].view(4, block_kv * (D + 4))[0]
        k0_bytes = flat_blk0[: block_kv * D]
        s0_f32 = flat_blk0[block_kv * D :].view(torch.float32)
        expected_k0 = (torch.arange(block_kv * D, dtype=torch.int64) % 13 + 1).to(
            torch.uint8
        )
        torch.testing.assert_close(k0_bytes, expected_k0)
        torch.testing.assert_close(
            s0_f32, torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        )

    def test_cuda12_220_keeps_1d_block64_and_dense_slice_even_with_max_seqlen_k(
        self,
    ) -> None:
        recorded_arg_counts = []

        def fake_220_mqa(q, k, weights, ks, ke, clean_logits=False, max_seqlen_k=0):
            """2.2.0 signature includes max_seqlen_k but writes unguarded."""
            if max_seqlen_k:
                raise AssertionError("2.2.0 wrapper must compute dense then slice")
            recorded_arg_counts.append(len((q, k, weights, ks, ke, clean_logits)))
            return torch.arange(16, dtype=torch.float32).view(2, 8)

        w220 = SimpleNamespace(
            __version__="2.2.0+9b680f4",
            fp8_mqa_logits=fake_220_mqa,
            fp8_paged_mqa_logits=lambda *a, **kw: None,
            get_paged_mqa_logits_metadata=lambda *a, **kw: None,
        )
        cuda_dev = torch.device("cuda", 0)
        self.assertFalse(deepgemm_mqa.fp8_paged_mqa_uses_2d_context_lens(w220))
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_capability", return_value=(10, 0)),
            patch("torch.cuda.device", lambda *_: nullcontext()),
        ):
            self.assertFalse(
                deepgemm_mqa.deepgemm_supports_block_kv(cuda_dev, 32, backend=w220)
            )
            self.assertTrue(
                deepgemm_mqa.deepgemm_supports_block_kv(cuda_dev, 64, backend=w220)
            )
            q_flat, ctx_flat, bt_flat = deepgemm_mqa.prepare_fp8_paged_mqa_inputs(
                torch.zeros((2, 4, 32, 128), dtype=torch.float8_e4m3fn),
                torch.tensor([3, 5], dtype=torch.int32),
                torch.tensor([[0], [1]], dtype=torch.int32),
                device=cuda_dev,
                backend=w220,
            )
            self.assertEqual(tuple(q_flat.shape), (8, 1, 32, 128))
            self.assertEqual(tuple(ctx_flat.shape), (8,))
            self.assertEqual(tuple(bt_flat.shape), (8, 1))

            out = deepgemm_mqa.run_legacy_fp8_mqa_logits(
                w220,
                torch.zeros((2, 32, 128), dtype=torch.float8_e4m3fn),
                torch.zeros((8, 128), dtype=torch.float8_e4m3fn),
                torch.ones((8,), dtype=torch.float32),
                torch.ones((2, 32), dtype=torch.float32),
                torch.tensor([1, 2], dtype=torch.int32),
                torch.tensor([3, 5], dtype=torch.int32),
                clean_logits=True,
                max_seqlen_k=4,
            )
        self.assertEqual(recorded_arg_counts, [6])
        self.assertEqual(tuple(out.shape), (2, 4))

    def test_get_deepgemm_num_sms_cpu_does_not_touch_cuda_device(self) -> None:
        with patch(
            "torch.cuda.device", side_effect=AssertionError("unexpected cuda.device")
        ):
            sms = deepgemm_mqa.get_deepgemm_num_sms(
                torch.device("cpu"), backend=SimpleNamespace(get_num_sms=lambda: 7)
            )
        self.assertEqual(sms, 7)


class DeepGemmCompatGpuTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available() or not is_sm120():
            self.skipTest("Requires an SM120 CUDA device")

    def test_real_wheel_sm120_abi_and_wrapper_calls(self) -> None:
        import deep_gemm

        from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.buffer import (
            estimate_mega_moe_symm_buffer_bytes,
        )

        self.assertGreater(
            deepgemm_wrapper.get_theoretical_mk_alignment_for_contiguous_layout(19, 3),
            0,
        )
        symm_bytes = estimate_mega_moe_symm_buffer_bytes(8, 256, 128, 6, 4096, 2048)
        self.assertIsInstance(symm_bytes, int)
        self.assertGreater(symm_bytes, 0)

        device = torch.device("cuda", torch.cuda.current_device())
        B, next_n, H, D, block_kv, max_blocks = 2, 1, 64, 128, 64, 2
        q_fp8 = torch.full(
            (B, next_n, H, D), 0.5, dtype=torch.bfloat16, device=device
        ).to(torch.float8_e4m3fn)
        num_pages = B * max_blocks
        keys = torch.empty(
            (num_pages, block_kv, D), dtype=torch.float8_e4m3fn, device=device
        )
        for page_idx, val in enumerate((0.25, 0.5, 1.0, 2.0)):
            keys[page_idx].copy_(
                torch.full((block_kv, D), val, dtype=torch.bfloat16, device=device).to(
                    torch.float8_e4m3fn
                )
            )
        scales = torch.ones((num_pages, block_kv), dtype=torch.float32, device=device)
        kv_pool = torch.empty(
            (num_pages, block_kv * (D + 4)), dtype=torch.uint8, device=device
        )
        kv_pool[:, : block_kv * D] = keys.view(torch.uint8).reshape(num_pages, -1)
        kv_pool[:, block_kv * D :] = scales.view(torch.uint8).reshape(num_pages, -1)
        kv_cache = kv_pool.view(num_pages, block_kv, 1, D + 4)
        weights = torch.ones((B * next_n, H), dtype=torch.float32, device=device)
        context_lens = torch.tensor([[32], [96]], dtype=torch.int32, device=device)
        block_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
        with torch.cuda.device(device):
            schedule = deep_gemm.get_paged_mqa_logits_metadata(
                context_lens, block_kv, deep_gemm.get_num_sms()
            )
            out = deepgemm_wrapper.fp8_fp4_paged_mqa_logits(
                (q_fp8, None),
                kv_cache,
                weights,
                context_lens,
                block_table,
                schedule,
                max_blocks * block_kv,
                clean_logits=False,
                logits_dtype=torch.float32,
            )
        self.assertEqual(tuple(out.shape), (B * next_n, max_blocks * block_kv))
        self.assertEqual(out.dtype, torch.float32)
        for row, ctx_len in enumerate((32, 96)):
            live = out[row, :ctx_len]
            self.assertTrue(torch.isfinite(live).all())
            self.assertTrue((live != 0).any())


if __name__ == "__main__":
    unittest.main()
