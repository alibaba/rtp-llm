import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import has_deep_gemm, is_deep_gemm_e8m0_used
from rtp_llm.models_py.kernels.cuda.fp8_kernel import quant_weight_ue8m0_packed, sgl_per_token_group_quant_fp8
from rtp_llm.models_py.modules.base.cuda.norm import RMSNorm, RMSResNorm
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import CudaFp8DeepGEMMLinear
from rtp_llm.models_py.triton_kernels.common.layernorm_gated import (
    RmsNormGated,
    dual_rms_norm_cat_bf16,
    fused_gate_ue8m0_quant_project,
    fused_sigmoid_mul,
)


class Qwen3NextRMSNormGatedTorch(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.weight, self.variance_epsilon = weight, eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        x32 = x.to(torch.float32)
        h = self.weight * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)).to(dt)
        return (h * F.silu(gate.to(torch.float32))).to(dt)


class TestLayerNormGated(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)

    def _make_ue8m0_proj(self, n_in: int, n_out: int) -> CudaFp8DeepGEMMLinear:
        if not has_deep_gemm() or not is_deep_gemm_e8m0_used():
            self.skipTest("DeepGEMM UE8M0 is not available on this device")
        w_fp8, ws = quant_weight_ue8m0_packed(torch.randn(n_out, n_in, dtype=torch.bfloat16, device="cuda"))
        return CudaFp8DeepGEMMLinear(weight=w_fp8, weight_scales=ws)

    def test_rms_norm_gated_and_large_strided(self):
        w = torch.randn(1024, dtype=torch.bfloat16, device="cuda")
        ng, ref = RmsNormGated(w, None, eps=1e-6), Qwen3NextRMSNormGatedTorch(w, 1e-6)
        for m in (1, 32, 512):
            x, g = torch.randn(m, 1024, dtype=torch.bfloat16, device="cuda"), torch.randn(m, 1024, dtype=torch.bfloat16, device="cuda")
            torch.testing.assert_close(ng(x, g), ref(x, g), atol=2e-2, rtol=2e-2)
        gate = torch.randn(131200, 16384, dtype=torch.bfloat16, device="cuda")[:, 15872:]
        x = torch.randn(131200, 512, dtype=torch.bfloat16, device="cuda")
        wg = torch.randn(128, dtype=torch.bfloat16, device="cuda")
        out = RmsNormGated(wg, group_size=128, eps=1e-6)(x, gate)
        ref_t = Qwen3NextRMSNormGatedTorch(wg, 1e-6)(x[131070:].view(-1, 4, 128), gate[131070:].contiguous().view(-1, 4, 128)).view(-1, 512)
        torch.testing.assert_close(out[131070:], ref_t, atol=1e-2, rtol=1e-2)

    def test_forward_project_and_fused_gate_ue8m0(self):
        N, K_out = 1024, 512
        proj = self._make_ue8m0_proj(N, K_out)
        for w_shape in ((128,), (1024,)):
            ng = RmsNormGated(torch.randn(*w_shape, dtype=torch.bfloat16, device="cuda"), group_size=128, eps=1e-6)
            for m in (1, 40):
                x, g = torch.randn(m, N, dtype=torch.bfloat16, device="cuda"), torch.randn(m, N, dtype=torch.bfloat16, device="cuda")
                torch.testing.assert_close(ng.forward_project(x, g, proj), proj(ng(x, g)), atol=1e-2, rtol=1e-2)
        for m in (1, 40):
            x = torch.randn(m, N, dtype=torch.bfloat16, device="cuda")
            g = torch.randn(m, 2048, dtype=torch.bfloat16, device="cuda")[:, 1024:]
            torch.testing.assert_close(fused_gate_ue8m0_quant_project(x, g, proj, activation="sigmoid"), proj(x * torch.sigmoid(g)), atol=1e-2, rtol=1e-2)

    def test_rms_res_norm_ue8m0_quant_and_return_bf16(self):
        for n, k_out in ((1024, 512), (5120, 1024)):
            proj = self._make_ue8m0_proj(n, k_out)
            rn = RMSResNorm(torch.randn(n, dtype=torch.bfloat16, device="cuda"), eps=1e-6)
            for m in (1, 40, 2048):
                h, r = torch.randn(m, n, dtype=torch.bfloat16, device="cuda"), torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
                norm_ref, res_ref = rn(h.clone(), r.clone())
                y_fp8, scales, y_bf16, r_out = rn.forward_quantized_ue8m0(h.clone(), r, return_bf16=True)
                self.assertIs(r_out, r)
                self.assertTrue(torch.equal(r.view(torch.uint16), res_ref.view(torch.uint16)))
                ref_fp8, ref_scales = sgl_per_token_group_quant_fp8(norm_ref.contiguous(), 128, eps=1e-4, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True)
                self.assertTrue(torch.equal(scales, ref_scales))
                self.assertGreaterEqual((y_fp8.view(torch.uint8) == ref_fp8.view(torch.uint8)).float().mean().item(), 0.9999)
                af, bf = proj.forward_quantized(y_fp8, scales).float().flatten(), proj(norm_ref).float().flatten()
                self.assertGreater((torch.dot(af, bf) / (af.norm() * bf.norm())).item(), 0.99999)
                torch.testing.assert_close(y_bf16, norm_ref, atol=1e-2, rtol=1e-2)
                # residual=None matches residual=zeros
                yn, sn, rn_out = rn.forward_quantized_ue8m0(h.clone(), None)
                yz, sz, _ = rn.forward_quantized_ue8m0(h.clone(), torch.zeros_like(h))
                self.assertTrue(torch.equal(yn.view(torch.uint8), yz.view(torch.uint8)) and torch.equal(sn, sz))
                self.assertTrue(torch.equal(rn_out.view(torch.uint16), h.view(torch.uint16)) and rn_out.data_ptr() != h.data_ptr())
        self.assertIsNone(rn.forward_quantized_ue8m0(torch.randn(4, 1024, device="cuda", dtype=torch.float16), torch.randn(4, 1024, device="cuda", dtype=torch.float16)))

    def test_dual_rms_norm_cat_bf16_and_sigmoid_mul(self):
        for n in (1024, 5120):
            ew, hw = torch.randn(n, dtype=torch.bfloat16, device="cuda"), torch.randn(n, dtype=torch.bfloat16, device="cuda")
            en, hn = RMSNorm(ew, 1e-6), RMSNorm(hw, 1e-6)
            for m in (1, 16, 2048):
                e, h = torch.randn(m, n, dtype=torch.bfloat16, device="cuda"), torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
                out = dual_rms_norm_cat_bf16(e, h, ew, hw, eps=1e-6)
                ref = torch.cat([en(e), hn(h)], dim=-1)
                torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
        for m in (1, 16, 512):
            x, g = torch.randn(m, 1024, dtype=torch.bfloat16, device="cuda"), torch.randn(m, 1024, dtype=torch.bfloat16, device="cuda")
            torch.testing.assert_close(fused_sigmoid_mul(x, g), (x.float() * torch.sigmoid(g.float())).to(torch.bfloat16), atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
