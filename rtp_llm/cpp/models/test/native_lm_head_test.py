import datetime
import gc
import os
import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.cpp.models.test.pywrapped_model_cache_store_integration_test import (
    ForwardModel,
    _extension,
)


def indexes(rows):
    return torch.arange(rows, dtype=torch.int64).pin_memory()


def reference(hidden, weight, scale=None):
    if weight.dtype != torch.float8_e4m3fn:
        rows = hidden.to(weight.dtype)
        if weight.dtype == torch.bfloat16:
            return rows.float().mm(weight.float().t())
        return rows.mm(weight.t()).float()
    rows = hidden.to(torch.bfloat16).contiguous()
    if not rows.shape[0]:
        return torch.empty((0, weight.shape[0]), device=rows.device)
    if weight.shape[0] % 16 or weight.shape[1] % 16:
        return rows.mm((weight.float() * scale).bfloat16().t()).float()
    # The native dynamic quantizer uses only selected, live BF16 rows.
    activation_scale = (rows.float().abs().amax() / 448).reshape(1)
    quantized = torch.zeros(
        ((rows.shape[0] + 15) // 16 * 16, rows.shape[1]),
        device=rows.device,
        dtype=torch.float8_e4m3fn,
    )
    quantized[: rows.shape[0]].copy_(
        (rows.float() * activation_scale.clamp_min(1e-9).reciprocal())
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    return torch._scaled_mm(
        quantized,
        weight.t(),
        scale_a=activation_scale,
        scale_b=scale,
        out_dtype=torch.bfloat16,
    )[: rows.shape[0]].float()


def make_head(weight, scale=None, **kwargs):
    model = ForwardModel()

    def forbidden(_):
        raise AssertionError("native LM head called a Python output-head hook")

    model.compute_logits = forbidden
    return _extension.make_native_lm_head(model, weight, scale, **kwargs)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class NativeLmHeadTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1543)

    def test_draft_projection_reuses_capture_buffer(self):
        weight = torch.randn(32, 16, device="cuda", dtype=torch.bfloat16)
        buffer = torch.empty(4, 32, device="cuda", dtype=torch.float32)
        runner = make_head(weight, proposal_buffer=buffer)
        for rows, all_logits in ((2, False), (4, False), (5, False), (2, True)):
            with self.subTest(rows=rows, all_logits=all_logits):
                hidden = torch.randn(rows, 16, device="cuda", dtype=torch.bfloat16)
                result = runner(hidden, indexes(rows), need_all_logits=all_logits)
                logits = result["all_logits"] if all_logits else result["logits"]
                self.assertEqual(
                    logits.data_ptr() == buffer.data_ptr(), rows <= 4 and not all_logits
                )
                torch.testing.assert_close(logits, hidden.float() @ weight.float().T)

    def test_converter_preserves_head_format_under_mixed_moe_quantization(self):
        for dtype in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
            torch.float8_e4m3fn,
        ):
            weight = torch.randn(32, 32, device="cuda").to(dtype)
            scale = (
                torch.tensor(0.019713, device="cuda")
                if dtype == torch.float8_e4m3fn
                else None
            )
            for mixed in (False, True):
                with self.subTest(dtype=dtype, mixed=mixed):
                    actual, actual_scale = _extension.convert_native_lm_head(
                        weight, scale, mixed
                    )
                    self.assertEqual(actual.dtype, dtype)
                    self.assertEqual(actual.data_ptr(), weight.data_ptr())
                    if scale is None:
                        self.assertIsNone(actual_scale)
                    else:
                        self.assertEqual(actual_scale.shape, (1,))
                        self.assertEqual(actual_scale.data_ptr(), scale.data_ptr())

    def test_invalid_scale_or_weight_fails_during_conversion(self):
        weight = torch.ones(32, 32, device="cuda").to(torch.float8_e4m3fn)
        for scale in (
            None,
            torch.tensor([0.0], device="cuda"),
            torch.tensor([-1.0], device="cuda"),
            torch.tensor([float("nan")], device="cuda"),
            torch.tensor([float("inf")], device="cuda"),
            torch.ones(2, device="cuda"),
            torch.ones(1, device="cuda", dtype=torch.float64),
            torch.ones(1),
        ):
            with self.subTest(scale=scale):
                with self.assertRaisesRegex(RuntimeError, "FP8 LM head requires"):
                    _extension.convert_native_lm_head(weight, scale)
        for invalid in (weight.t(), weight[:0], weight.reshape(-1), weight.bfloat16()):
            with self.assertRaisesRegex(RuntimeError, "FP8 LM head requires"):
                _extension.convert_native_lm_head(invalid, torch.ones(1, device="cuda"))

    def test_converter_supports_5_quantized_formats_and_preserves_tma_strides(self):
        # 1. W4A8_MXFP4: contiguous int8 [N, K/2] + 2D int32 scales (non-contiguous TMA stride preserved)
        w_w4a8 = torch.randint(-128, 128, (128, 128), device="cuda", dtype=torch.int8)
        s_w4a8_backing = torch.randint(1, 100, (128, 4), device="cuda", dtype=torch.int32)
        s_w4a8 = s_w4a8_backing.t().contiguous().t()[:, :2]  # non-contiguous 2D int32
        self.assertFalse(s_w4a8.is_contiguous())
        actual, actual_scale = _extension.convert_native_lm_head(w_w4a8, s_w4a8, False)
        self.assertEqual(actual.dtype, torch.int8)
        self.assertEqual(actual_scale.dtype, torch.int32)
        self.assertEqual(actual_scale.data_ptr(), s_w4a8.data_ptr())
        self.assertEqual(actual_scale.stride(), s_w4a8.stride())

        # 2. FP8 128x128 UE8M0: fp8 [N, K] + [N, ceil(K/512)] int32 (non-contiguous TMA stride preserved)
        w_128 = torch.randn(128, 1024, device="cuda").to(torch.float8_e4m3fn)
        s_ue8m0_backing = torch.randint(1, 100, (4, 128), device="cuda", dtype=torch.int32)
        s_ue8m0 = s_ue8m0_backing.t()[:, :2]  # shape [128, 2], stride (1, 128) non-contiguous
        self.assertFalse(s_ue8m0.is_contiguous())
        actual, actual_scale = _extension.convert_native_lm_head(w_128, s_ue8m0, True)
        self.assertEqual(actual.dtype, torch.float8_e4m3fn)
        self.assertEqual(actual_scale.dtype, torch.int32)
        self.assertEqual(actual_scale.data_ptr(), s_ue8m0.data_ptr())
        self.assertEqual(actual_scale.stride(), s_ue8m0.stride())

        # 3. FP8 SM90 128x128 FP32: fp8 [128, 128] + float32 [1, 1] (must NOT be reshaped to [1])
        w_blk = torch.randn(128, 128, device="cuda").to(torch.float8_e4m3fn)
        s_blk = torch.full((1, 1), 0.25, device="cuda", dtype=torch.float32)
        actual, actual_scale = _extension.convert_native_lm_head(w_blk, s_blk, True)
        self.assertEqual(tuple(actual_scale.shape), (1, 1))
        self.assertEqual(actual_scale.dtype, torch.float32)

        # 4. FP8 rowwise: fp8 [64, 128] + float32 [1, 64]
        w_row = torch.randn(64, 128, device="cuda").to(torch.float8_e4m3fn)
        s_row = torch.full((1, 64), 0.125, device="cuda", dtype=torch.float32)
        actual, actual_scale = _extension.convert_native_lm_head(w_row, s_row, True)
        self.assertEqual(tuple(actual_scale.shape), (1, 64))

        # 5. FP8 per-tensor: scalar or 1D [1] -> [1]
        for s_pt in (
            torch.tensor(0.05, device="cuda", dtype=torch.float32),
            torch.tensor([0.05], device="cuda", dtype=torch.float32),
        ):
            actual, actual_scale = _extension.convert_native_lm_head(w_row, s_pt, False)
            self.assertEqual(tuple(actual_scale.shape), (1,))

        # Invalid 2D [1, 1] scale when N,K not multiples of 128 must be rejected
        w_small = torch.randn(32, 32, device="cuda").to(torch.float8_e4m3fn)
        with self.assertRaisesRegex(RuntimeError, "FP8 LM head requires"):
            _extension.convert_native_lm_head(
                w_small, torch.ones((1, 1), device="cuda", dtype=torch.float32)
            )
        # Invalid block FP32 scale value (0 / non-finite)
        with self.assertRaisesRegex(RuntimeError, "FP8 LM head requires"):
            _extension.convert_native_lm_head(
                w_blk, torch.zeros((1, 1), device="cuda", dtype=torch.float32)
            )
        # Invalid W4A8 scale dtype and invalid scale shape
        with self.assertRaisesRegex(RuntimeError, "W4A8_MXFP4 LM head requires"):
            _extension.convert_native_lm_head(
                w_w4a8, torch.ones((128, 2), device="cuda", dtype=torch.float32)
            )
        with self.assertRaisesRegex(
            RuntimeError, r"W4A8_MXFP4 LM head requires.*\(128, 2\)"
        ):
            _extension.convert_native_lm_head(
                w_w4a8, torch.ones((128, 1), device="cuda", dtype=torch.int32)
            )

    def test_fp8_projection_handles_live_rows_padding_and_unaligned_weights(self):
        for vocab, width in ((32, 32), (128, 2560), (33, 32), (32, 30)):
            weight = (torch.randn(vocab, width, device="cuda") * 0.1).to(
                torch.float8_e4m3fn
            )
            scale = torch.tensor([0.019713], device="cuda")
            runner = make_head(weight, scale)
            for rows in (0, 1, 3, 4, 7, 16, 17, 31, 32, 64, 257):
                for dtype in (torch.bfloat16, torch.float32):
                    with self.subTest(vocab=vocab, width=width, rows=rows, dtype=dtype):
                        hidden = torch.randn(rows, width, device="cuda", dtype=dtype)
                        actual = runner(hidden, indexes(rows), compact=True)["logits"]
                        self.assertEqual(actual.dtype, torch.float32)
                        self.assertTrue(actual.is_contiguous())
                        torch.testing.assert_close(
                            actual, reference(hidden, weight, scale), rtol=0, atol=0
                        )

    def test_row_selection_precedes_fp8_quantization(self):
        weight = torch.randn(32, 32, device="cuda").to(torch.float8_e4m3fn)
        scale = torch.tensor([0.03], device="cuda")
        runner = make_head(weight, scale)
        hidden = torch.randn(8, 32, device="cuda", dtype=torch.bfloat16)
        hidden[-1].mul_(10000)
        selected = torch.tensor([3, 0, 1], dtype=torch.int64).pin_memory()
        live = hidden[selected.cuda()]
        expected = reference(live, weight, scale)
        full = runner(hidden, selected)["logits"]
        compact = runner(live, indexes(3), compact=True)["logits"]
        torch.testing.assert_close(full, expected, rtol=0, atol=0)
        torch.testing.assert_close(compact, expected, rtol=0, atol=0)
        all_outputs = runner(hidden, selected, need_all_logits=True)
        all_reference = reference(hidden, weight, scale)
        torch.testing.assert_close(
            all_outputs["all_logits"], all_reference, rtol=0, atol=0
        )
        torch.testing.assert_close(
            all_outputs["logits"], all_reference[selected.cuda()], rtol=0, atol=0
        )
        self.assertFalse(torch.equal(expected, all_reference[selected.cuda()]))

    def test_zero_activation_and_noncontiguous_hidden(self):
        weight = torch.randn(32, 32, device="cuda").to(torch.float8_e4m3fn)
        scale = torch.tensor([0.02], device="cuda")
        runner = make_head(weight, scale)
        hidden = torch.randn(32, 7, device="cuda", dtype=torch.bfloat16).t()
        self.assertFalse(hidden.is_contiguous())
        for values in (hidden, hidden * 0):
            actual = runner(values, indexes(7), compact=True)["logits"]
            torch.testing.assert_close(
                actual, reference(values, weight, scale), rtol=0, atol=0
            )

    def test_original_native_weight_dtypes_and_vocabulary_trimming(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            weight = torch.randn(32, 32, device="cuda").to(dtype)
            hidden = torch.randn(5, 32, device="cuda", dtype=torch.bfloat16)
            runner = make_head(weight, vocab_size=29)
            selected = torch.tensor([4, 1], dtype=torch.int64).pin_memory()
            actual = runner(hidden, selected, need_all_logits=True)
            expected = reference(hidden, weight)[:, :29]
            torch.testing.assert_close(
                actual["all_logits"], expected, rtol=1e-5, atol=1e-5
            )
            torch.testing.assert_close(
                actual["logits"], expected[selected.cuda()], rtol=1e-5, atol=1e-5
            )
            if dtype in (torch.bfloat16, torch.float16, torch.float32):
                runner_bf16 = make_head(weight, vocab_size=29, emit_bf16_logits=True)
                actual_bf16 = runner_bf16(hidden, selected, need_all_logits=True)
                self.assertEqual(actual_bf16["all_logits"].dtype, torch.bfloat16)
                self.assertEqual(actual_bf16["logits"].dtype, torch.bfloat16)
                torch.testing.assert_close(
                    actual_bf16["all_logits"].float(),
                    expected,
                    rtol=2e-2,
                    atol=2e-1,
                )
                empty_hidden = torch.empty(0, 32, device="cuda", dtype=torch.bfloat16)
                empty_idx = indexes(0)
                empty_bf16 = runner_bf16(empty_hidden, empty_idx, compact=True)[
                    "logits"
                ]
                self.assertEqual(empty_bf16.dtype, torch.bfloat16)
                self.assertEqual(empty_bf16.shape, (0, 29))
                empty_trimmed = runner_bf16(
                    empty_hidden, empty_idx, need_all_logits=True
                )["all_logits"]
                self.assertEqual(empty_trimmed.dtype, torch.bfloat16)
                self.assertEqual(empty_trimmed.shape, (0, 29))

    def test_fp8_graph_replay_recomputes_scale_from_current_values(self):
        weight = torch.randn(128, 2560, device="cuda").to(torch.float8_e4m3fn)
        scale = torch.tensor([0.02], device="cuda")
        runner = make_head(weight, scale)
        for rows in (1, 3, 17):
            hidden = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
            selected = indexes(rows)
            for _ in range(3):
                runner(hidden, selected, compact=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = runner(hidden, selected, compact=True)["logits"]
            pointer = actual.data_ptr()
            for magnitude in (0.0, 0.01, 1.0, 100.0):
                hidden.normal_().mul_(magnitude)
                graph.replay()
                torch.testing.assert_close(
                    actual, reference(hidden, weight, scale), rtol=0, atol=0
                )
                self.assertEqual(actual.data_ptr(), pointer)
            graph.reset()
        del runner
        gc.collect()

    def test_rowwise_fp8_projection_handles_padded_and_unaligned_rows(self):
        for vocab, width in ((32, 64), (128, 2560), (33, 32), (32, 30)):
            weight = (torch.randn(vocab, width, device="cuda") * 0.1).to(
                torch.float8_e4m3fn
            )
            scale = torch.linspace(0.01, 0.05, vocab, device="cuda").reshape(1, vocab)
            runner = make_head(weight, scale)
            dequant_t = (weight.float() * scale.t()).bfloat16().t()
            for rows in (0, 1, 3, 15, 16, 17, 32):
                hidden = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
                with self.subTest(vocab=vocab, width=width, rows=rows):
                    actual = runner(hidden, indexes(rows), compact=True)["logits"]
                    self.assertEqual(actual.dtype, torch.float32)
                    self.assertEqual(actual.shape, (rows, vocab))
                    self.assertTrue(actual.is_contiguous())
                    expected = hidden.mm(dequant_t).float()
                    if vocab % 16 or width % 16 or rows == 0:
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    else:
                        torch.testing.assert_close(actual, expected, rtol=0.08, atol=0.15)
                        cos = torch.nn.functional.cosine_similarity(
                            actual, expected, dim=-1
                        ).min()
                        self.assertGreater(cos.item(), 0.998)

        # Verify CUDA graph replay updates outputs without stale buffer reuse.
        weight = (torch.randn(128, 2560, device="cuda") * 0.1).to(torch.float8_e4m3fn)
        scale = torch.linspace(0.01, 0.05, 128, device="cuda").reshape(1, 128)
        runner = make_head(weight, scale)
        dequant_t = (weight.float() * scale.t()).bfloat16().t()
        for rows in (1, 3, 17):
            hidden = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
            selected = indexes(rows)
            for _ in range(3):
                runner(hidden, selected, compact=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = runner(hidden, selected, compact=True)["logits"]
            pointer = actual.data_ptr()
            for magnitude in (0.0, 0.05, 2.0, 50.0):
                hidden.normal_().mul_(magnitude)
                graph.replay()
                expected = hidden.mm(dequant_t).float()
                if magnitude == 0.0:
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                else:
                    cos = torch.nn.functional.cosine_similarity(
                        actual, expected, dim=-1
                    ).min()
                    self.assertGreater(cos.item(), 0.998)
                self.assertEqual(actual.data_ptr(), pointer)
            graph.reset()
        del runner
        gc.collect()

    def test_emit_bf16_logits_and_rowwise_scratch_reuse(self):
        weight = (torch.randn(128, 2560, device="cuda") * 0.1).to(torch.float8_e4m3fn)
        scale = torch.linspace(0.01, 0.05, 128, device="cuda").reshape(1, 128)
        runner_fp32 = make_head(weight, scale, emit_bf16_logits=False)
        runner_bf16 = make_head(weight, scale, emit_bf16_logits=True)
        for rows in (17, 3, 1, 32, 0, 5):
            hidden = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
            out_fp32 = runner_fp32(hidden, indexes(rows), compact=True)["logits"]
            out_bf16 = runner_bf16(hidden, indexes(rows), compact=True)["logits"]
            self.assertEqual(out_fp32.dtype, torch.float32)
            self.assertEqual(out_bf16.dtype, torch.bfloat16)
            self.assertEqual(out_bf16.shape, (rows, 128))
            torch.testing.assert_close(out_bf16, out_fp32.bfloat16(), rtol=0, atol=0)

    def test_quantized_rowwise_fp8_target_emits_fp32_logits_eager_and_graph(self):
        torch.manual_seed(2026)
        weight_bf16 = torch.randn(128, 2560, device="cuda", dtype=torch.bfloat16) * 0.1
        row_scale = (
            weight_bf16.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 448.0
        )
        weight_fp8 = (
            (weight_bf16.float() / row_scale)
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )
        scale_t = row_scale.t().contiguous()
        runner = make_head(weight_fp8, scale_t, emit_bf16_logits=False)
        for rows in (1, 5, 17):
            hidden = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
            expected = (hidden.float() @ weight_bf16.float().t()).float()
            eager = runner(hidden, indexes(rows), compact=True)["logits"]
            self.assertEqual(eager.dtype, torch.float32)
            self.assertEqual(eager.shape, (rows, 128))
            cos = torch.nn.functional.cosine_similarity(eager, expected, dim=-1).min()
            self.assertGreater(cos.item(), 0.998)

            selected = indexes(rows)
            for _ in range(3):
                runner(hidden, selected, compact=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graphed = runner(hidden, selected, compact=True)["logits"]
            hidden.normal_().mul_(0.5)
            graph.replay()
            expected_replay = (hidden.float() @ weight_bf16.float().t()).float()
            self.assertEqual(graphed.dtype, torch.float32)
            cos_replay = torch.nn.functional.cosine_similarity(
                graphed, expected_replay, dim=-1
            ).min()
            self.assertGreater(cos_replay.item(), 0.998)
            graph.reset()
        del runner
        gc.collect()

    def test_w4a8_mxfp4_lm_head_when_supported(self):
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("W4A8_MXFP4 DeepGEMM fp8_fp4_gemm_nt requires SM100/SM103")
        try:
            from rtp_llm.models_py.modules.factory.linear.impl.cuda.w4a8_fp4_deepgemm_linear import (
                maybe_quantize_draft_lm_head_w4a8_mxfp4,
            )
        except ImportError:
            self.skipTest(
                "W4A8_MXFP4 modules not packaged in native_lm_head_test target"
            )

        weight_bf16 = torch.randn(256, 1024, device="cuda", dtype=torch.bfloat16) * 0.1
        quantized = maybe_quantize_draft_lm_head_w4a8_mxfp4(weight_bf16)
        if quantized is None:
            self.skipTest("W4A8_MXFP4 LM head requires SM100+ with DeepGEMM UE8M0")
        packed_w, scale_gemm = quantized
        self.assertEqual(tuple(scale_gemm.shape), (256, 8))
        for bad_cols in (2, 7):
            with self.assertRaisesRegex(
                RuntimeError, r"W4A8_MXFP4 LM head requires.*\(256, 8\)"
            ):
                make_head(
                    packed_w,
                    torch.ones((256, bad_cols), device="cuda", dtype=torch.int32),
                )
        runner_bf16 = make_head(packed_w, scale_gemm, emit_bf16_logits=True)
        runner_fp32 = make_head(packed_w, scale_gemm, emit_bf16_logits=False)
        for rows in (0, 1, 5, 16, 26):
            hidden = torch.randn(rows, 1024, device="cuda", dtype=torch.bfloat16)
            out_bf16 = runner_bf16(hidden, indexes(rows), compact=True)["logits"]
            out_fp32 = runner_fp32(hidden, indexes(rows), compact=True)["logits"]
            self.assertEqual(out_bf16.dtype, torch.bfloat16)
            self.assertEqual(out_fp32.dtype, torch.float32)
            torch.testing.assert_close(out_bf16, out_fp32.bfloat16(), rtol=0, atol=0)
            if rows > 0:
                ref = hidden.float() @ weight_bf16.float().t()
                cos = torch.nn.functional.cosine_similarity(
                    out_bf16.float(), ref, dim=-1
                ).min()
                self.assertGreater(cos.item(), 0.99)

    def test_blockwise_fp8_ue8m0_and_fp32_make_head_forward(self):
        from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
            has_deep_gemm,
            is_deep_gemm_e8m0_used,
        )

        # Unaligned (64, 512) UE8M0 must be rejected cleanly
        with self.assertRaisesRegex(RuntimeError, "FP8 LM head requires"):
            _extension.convert_native_lm_head(
                torch.randn((64, 512), device="cuda").to(torch.float8_e4m3fn),
                torch.full((64, 1), 0x7F7F7F7F, device="cuda", dtype=torch.int32),
            )
        with self.assertRaisesRegex(RuntimeError, "FP8 LM head requires"):
            make_head(
                torch.randn((64, 512), device="cuda").to(torch.float8_e4m3fn),
                torch.full((64, 1), 0x7F7F7F7F, device="cuda", dtype=torch.int32),
            )

        # Format 3: 128x128 FP32-scale FP8 make_head + forward (both N != K and N == K)
        for n, k in ((128, 256), (128, 128)):
            w_bf16 = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.1
            blk_n, blk_k = n // 128, k // 128
            w_view = w_bf16.float().reshape(blk_n, 128, blk_k, 128)
            s_blk = (w_view.abs().amax(dim=(1, 3)).clamp_min(1e-6) / 448.0).contiguous()
            w_blk = (
                (w_view / s_blk[:, None, :, None])
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .reshape(n, k)
                .contiguous()
            )
            dequant = (
                w_blk.float()
                * s_blk.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
            )
            runner_fp32 = make_head(w_blk, s_blk, emit_bf16_logits=False)
            runner_bf16 = make_head(w_blk, s_blk, emit_bf16_logits=True)
            for rows in (0, 1, 5, 17):
                hidden = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16)
                out_fp32 = runner_fp32(hidden, indexes(rows), compact=True)["logits"]
                out_bf16 = runner_bf16(hidden, indexes(rows), compact=True)["logits"]
                self.assertEqual(out_fp32.dtype, torch.float32)
                self.assertEqual(out_fp32.shape, (rows, n))
                self.assertEqual(out_bf16.dtype, torch.bfloat16)
                self.assertEqual(out_bf16.shape, (rows, n))
                if rows > 0:
                    ref = hidden.float() @ dequant.t()
                    cos = torch.nn.functional.cosine_similarity(
                        out_fp32, ref, dim=-1
                    ).min()
                    self.assertGreater(cos.item(), 0.99)

        # Format 2: 128x128 UE8M0 FP8 make_head + forward (SM100/SM103/SM120)
        if has_deep_gemm() and is_deep_gemm_e8m0_used():
            from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
                quant_weight_ue8m0_packed,
            )

            for n, k in ((128, 512), (512, 512)):
                w_bf16 = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.1
                w_ue8m0, s_ue8m0 = quant_weight_ue8m0_packed(w_bf16)
                runner_fp32 = make_head(w_ue8m0, s_ue8m0, emit_bf16_logits=False)
                runner_bf16 = make_head(w_ue8m0, s_ue8m0, emit_bf16_logits=True)
                for rows in (0, 1, 5, 17):
                    hidden = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16)
                    out_fp32 = runner_fp32(hidden, indexes(rows), compact=True)["logits"]
                    out_bf16 = runner_bf16(hidden, indexes(rows), compact=True)["logits"]
                    self.assertEqual(out_fp32.dtype, torch.float32)
                    self.assertEqual(out_fp32.shape, (rows, n))
                    self.assertEqual(out_bf16.dtype, torch.bfloat16)
                    self.assertEqual(out_bf16.shape, (rows, n))
                    if rows > 0:
                        ref = hidden.float() @ w_bf16.float().t()
                        cos = torch.nn.functional.cosine_similarity(
                            out_fp32, ref, dim=-1
                        ).min()
                        self.assertGreater(cos.item(), 0.99)


def _tp_worker(rank, rendezvous):
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group(
        "nccl",
        init_method="file://" + rendezvous,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=90),
    )

    def unexpected(*_):
        raise AssertionError("LM head requested an unexpected collective")

    constructing = False
    startup_allreduce_calls = 0

    def startup_allreduce(buffer, op, mode, dest):
        nonlocal startup_allreduce_calls
        if not constructing:
            unexpected()
        assert startup_allreduce_calls == 0, "duplicate startup allreduce"
        assert buffer.device.type == "cpu" and buffer.dtype == torch.int64
        assert buffer.shape == (2,)
        assert op == 2 and mode == 0 and dest is None  # MAX, TP
        # Both fixture ranks disable capture and have no initialization error.
        assert buffer.tolist() == [0, 0]
        startup_allreduce_calls += 1
        return buffer

    def gather(recv, mode, send, inplace):
        assert mode == 0 and len(recv) == 1 and not send
        dest = recv[0].view(-1)
        size = dest.numel() // 2
        local = dest[rank * size : (rank + 1) * size].clone()
        dist.all_gather_into_tensor(dest, local)

    _extension.register_comm_ops(unexpected, startup_allreduce, gather, unexpected, unexpected)
    try:
        for dtype in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
            torch.float8_e4m3fn,
        ):
            torch.manual_seed(1543)
            hidden = torch.randn(7, 32, device="cuda", dtype=torch.bfloat16)
            shards = [torch.randn(32, 32, device="cuda").to(dtype) for _ in range(2)]
            scales = [torch.tensor([value], device="cuda") for value in (0.02, 0.07)]
            scale = scales[rank] if dtype == torch.float8_e4m3fn else None
            startup_allreduce_calls = 0
            constructing = True
            try:
                runner = make_head(
                    shards[rank], scale, tp_size=2, tp_rank=rank, vocab_size=61
                )
            finally:
                constructing = False
            assert startup_allreduce_calls == 1, "missing startup allreduce"
            selected = torch.tensor([5, 0, 2], dtype=torch.int64).pin_memory()
            for need_all in (False, True):
                live = hidden if need_all else hidden[selected.cuda()]
                expected = torch.cat(
                    [
                        reference(
                            live,
                            shards[i],
                            scales[i] if dtype == torch.float8_e4m3fn else None,
                        )
                        for i in range(2)
                    ],
                    dim=1,
                )[:, :61]
                outputs = runner(hidden, selected, need_all_logits=need_all)
                torch.testing.assert_close(
                    outputs["logits"],
                    expected[selected.cuda()] if need_all else expected,
                    rtol=1e-5,
                    atol=1e-5,
                )
                if need_all:
                    torch.testing.assert_close(
                        outputs["all_logits"], expected, rtol=1e-5, atol=1e-5
                    )
            del runner
        dist.barrier()
    finally:
        _extension.clear_comm_ops()
        dist.destroy_process_group()


class NativeLmHeadTpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.cuda.device_count() < 2:
            if int(os.environ.get("GPU_COUNT", "0")) >= 2:
                raise RuntimeError("TP LM head validation requires two CUDA devices")
            raise unittest.SkipTest("requires two CUDA devices")

    def test_real_tp_collective_preserves_rank_order_and_per_rank_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _tp_worker,
                args=(str(Path(directory) / "rendezvous"),),
                nprocs=2,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
