import unittest

import torch
import torch.nn.functional as F

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import has_deep_gemm, is_deep_gemm_e8m0_used
from rtp_llm.models_py.modules.base.common.lm_head import LmHeadModule
from rtp_llm.models_py.modules.factory.linear.lm_head_quant import build_prepacked_lm_head_linear, maybe_quantize_lm_head
from rtp_llm.models_py.utils.arch import is_sm10x


def _fp8_rowwise_reference(hidden, weight, scale_1xn, bias=None, out_dtype=torch.float32):
    w_bf16 = (weight.to(torch.float32) * scale_1xn.t()).to(torch.bfloat16)
    logits = torch.mm(hidden.to(torch.bfloat16), w_bf16.t()).to(out_dtype)
    return logits + bias.to(device=logits.device, dtype=logits.dtype) if bias is not None else logits


class LmHeadModuleTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)

    def test_validation_errors(self):
        with self.assertRaisesRegex(RuntimeError, "non-empty 2D weight matrix"):
            LmHeadModule(torch.empty((0, 16), dtype=torch.bfloat16))
        with self.assertRaisesRegex(RuntimeError, "floating-point weights"):
            LmHeadModule(torch.ones((16, 16), dtype=torch.int32))
        with self.assertRaisesRegex(RuntimeError, "W4A8_MXFP4 LM head requires"):
            LmHeadModule(torch.ones((16, 16), dtype=torch.int8), torch.ones((16, 1), dtype=torch.int32))
        with self.assertRaisesRegex(RuntimeError, "FP8 LM head requires"):
            LmHeadModule(torch.ones((16, 16), dtype=torch.float8_e4m3fn), torch.ones((1,)))

    def test_cpu_float_mm_emit_bf16_and_empty(self):
        weight, bias, hidden = torch.randn(19, 17, dtype=torch.bfloat16), torch.randn(19, dtype=torch.bfloat16), torch.randn(5, 17, dtype=torch.bfloat16)
        mod = LmHeadModule(weight, bias=bias, emit_bf16=False)
        out = torch.empty((5, 19), dtype=torch.float32)
        actual = mod.project_local(hidden, out_logits=out)
        self.assertEqual(actual.data_ptr(), out.data_ptr())
        torch.testing.assert_close(actual, torch.mm(hidden, weight.t()).float() + bias.float(), rtol=1e-4, atol=1e-4)
        out_bf16 = torch.empty((5, 19), dtype=torch.bfloat16)
        self.assertEqual(mod.project_local(hidden, emit_bf16=True, out_logits=out_bf16).data_ptr(), out_bf16.data_ptr())
        empty_out = torch.empty((0, 19), dtype=torch.float32)
        self.assertEqual(tuple(mod.project_local(hidden[:0], out_logits=empty_out).shape), (0, 19))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_prepacked_validation_and_invalid_shapes(self):
        w_fp8 = torch.ones((32, 32), device="cuda", dtype=torch.float8_e4m3fn)
        for bad_s in (None, torch.ones((2,), device="cuda"), torch.ones((1,), dtype=torch.float32)):
            with self.assertRaisesRegex(RuntimeError, "FP8 LM head requires"):
                LmHeadModule(w_fp8, bad_s)
        w_k512 = torch.randint(-128, 128, (128, 256), device="cuda", dtype=torch.int8)
        for bad_s in (torch.ones((128, 2), device="cuda", dtype=torch.int32), torch.ones((64, 4), device="cuda", dtype=torch.int32)):
            with self.assertRaisesRegex(RuntimeError, "W4A8_MXFP4 LM head requires"):
                LmHeadModule(w_k512, bad_s)
        with self.assertRaisesRegex(RuntimeError, "contiguous"):
            LmHeadModule(torch.randint(-128, 128, (256, 128), device="cuda", dtype=torch.int8).t(), torch.ones((128, 4), device="cuda", dtype=torch.int32))
        if not (has_deep_gemm() and is_deep_gemm_e8m0_used()):
            with self.assertRaisesRegex(RuntimeError, "DeepGEMM UE8M0 support"):
                LmHeadModule(w_k512, torch.ones((128, 4), device="cuda", dtype=torch.int32))
        with self.assertRaisesRegex(RuntimeError, "FP8 LM head requires"):
            LmHeadModule(torch.randn((128, 256), device="cuda").to(torch.float8_e4m3fn), torch.full((1, 2), float("nan"), device="cuda", dtype=torch.float32))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_5_formats_unmocked_execution(self):
        for n, k in ((128, 256), (128, 128)):
            w_bf16 = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.1
            bias, hidden = torch.randn((n,), device="cuda", dtype=torch.bfloat16), torch.randn((4, k), device="cuda", dtype=torch.bfloat16)
            # Format 3: 128x128 FP32-scale FP8
            wv = w_bf16.float().reshape(n // 128, 128, k // 128, 128)
            s_blk = (wv.abs().amax(dim=(1, 3)).clamp_min(1e-6) / 448.0).contiguous()
            w_blk = (wv / s_blk[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(n, k).contiguous()
            mod_f3 = LmHeadModule(w_blk, s_blk, bias=bias, emit_bf16=False)
            out_f3 = mod_f3.project_local(hidden)
            ref_f3 = hidden.float() @ (w_blk.float() * s_blk.repeat_interleave(128, 0).repeat_interleave(128, 1)).t() + bias.float()
            self.assertGreater(F.cosine_similarity(out_f3, ref_f3, dim=-1).min().item(), 0.99)
            # Format 4: rowwise FP8
            s_rw = w_bf16.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 448.0
            w_rw = (w_bf16.float() / s_rw).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            mod_f4 = LmHeadModule(w_rw, s_rw.t().contiguous(), bias=bias, emit_bf16=False)
            self.assertEqual(mod_f4._mode, "fp8_rowwise")
            torch.testing.assert_close(mod_f4.project_local(hidden), _fp8_rowwise_reference(hidden, w_rw, s_rw.t(), bias=bias), rtol=0.1, atol=0.25)
            # Format 5: per-tensor FP8
            s_pt = (w_bf16.float().abs().amax().clamp_min(1e-6) / 448.0).reshape(1)
            w_pt = (w_bf16.float() / s_pt).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            mod_f5 = LmHeadModule(w_pt, s_pt, bias=bias, emit_bf16=False)
            self.assertEqual(mod_f5._mode, "fp8_per_tensor")
            torch.testing.assert_close(mod_f5.project_local(hidden), _fp8_rowwise_reference(hidden, w_pt, s_pt.view(1, 1).expand(1, n), bias=bias), rtol=0.1, atol=0.25)

        w_bf16 = torch.randn((128, 512), device="cuda", dtype=torch.bfloat16) * 0.1
        bias, hidden = torch.randn((128,), device="cuda", dtype=torch.bfloat16), torch.randn((4, 512), device="cuda", dtype=torch.bfloat16)
        ref = hidden.float() @ w_bf16.float().t() + bias.float()
        if has_deep_gemm() and is_deep_gemm_e8m0_used():
            from rtp_llm.models_py.kernels.cuda.fp8_kernel import quant_weight_ue8m0_packed

            w_u, s_u = quant_weight_ue8m0_packed(w_bf16)
            mod_f2 = LmHeadModule(w_u, s_u, bias=bias, emit_bf16=False)
            self.assertEqual(mod_f2._mode, "fp8_deepgemm")
            self.assertGreater(F.cosine_similarity(mod_f2.project_local(hidden), ref, dim=-1).min().item(), 0.99)
            if is_sm10x():
                w_m, s_m, fmt = maybe_quantize_lm_head(w_bf16, prefer_w4a8_mxfp4=True, allow_fp8=False)
                self.assertEqual((fmt, tuple(s_m.shape)), ("W4A8_MXFP4", (128, 4)))
                mod_f1 = LmHeadModule(w_m, s_m, bias=bias, emit_bf16=False)
                self.assertEqual(mod_f1._mode, "w4a8")
                self.assertGreater(F.cosine_similarity(mod_f1.project_local(hidden), ref, dim=-1).min().item(), 0.99)
                self.assertEqual(tuple(mod_f1.project_local(hidden[:0], emit_bf16=True).shape), (0, 128))
        else:
            with self.assertRaisesRegex(RuntimeError, "DeepGEMM UE8M0 support"):
                build_prepacked_lm_head_linear(torch.randint(-128, 128, (128, 256), device="cuda", dtype=torch.int8), torch.ones((128, 4), device="cuda", dtype=torch.int32))
        q_w, q_s, _ = maybe_quantize_lm_head(w_bf16, prefer_w4a8_mxfp4=False, allow_fp8=True)
        e2e = LmHeadModule(q_w, q_s, emit_bf16=False).project_local(hidden)
        self.assertEqual((tuple(e2e.shape), e2e.dtype), ((4, 128), torch.float32))
        self.assertTrue(torch.isfinite(e2e).all())


if __name__ == "__main__":
    unittest.main()
