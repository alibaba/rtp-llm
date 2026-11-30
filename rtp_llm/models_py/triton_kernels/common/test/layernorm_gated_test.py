import sys
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    has_deep_gemm,
    is_deep_gemm_e8m0_used,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
    quant_weight_ue8m0_packed,
    sgl_per_token_group_quant_fp8,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import (
    CudaFp8DeepGEMMLinear,
)
from rtp_llm.models_py.modules.base.cuda.norm import RMSNorm, RMSResNorm
from rtp_llm.models_py.triton_kernels.common.layernorm_gated import (
    RmsNormGated,
    dual_rms_norm_cat_bf16,
    fused_gate_ue8m0_quant_project,
    fused_sigmoid_mul,
    rms_res_norm_ue8m0_quant,
)


class Qwen3NextRMSNormGatedTorch(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.weight = weight
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        # Norm before gate
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * F.silu(gate.to(torch.float32))

        return hidden_states.to(input_dtype)


class TestLayerNormGated(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)

    def test_rms_norm_gated(self):
        weight = torch.randn(1024, dtype=torch.bfloat16, device="cuda")
        bias = None
        eps = 1e-6
        rms_norm_gated = RmsNormGated(weight, bias, eps=eps)
        rms_norm_gated_torch = Qwen3NextRMSNormGatedTorch(weight, eps)
        for batch_size in [1, 2, 32, 128, 512, 1024]:
            x = torch.randn(batch_size, 1024, dtype=torch.bfloat16, device="cuda")
            gate = torch.randn(batch_size, 1024, dtype=torch.bfloat16, device="cuda")
            torch.testing.assert_close(
                rms_norm_gated(x, gate),
                rms_norm_gated_torch(x, gate),
                atol=2e-2,
                rtol=2e-2,
            )

    def test_rms_norm_gated_large_strided_offset(self):
        pad = torch.empty(1, device="cuda")
        packed = torch.randn(131200, 16384, dtype=torch.bfloat16, device="cuda")
        gate = packed[:, 15872:]
        x = torch.randn(131200, 512, dtype=torch.bfloat16, device="cuda")
        weight = torch.randn(128, dtype=torch.bfloat16, device="cuda")

        out = RmsNormGated(weight, group_size=128, eps=1e-6)(x, gate)

        ref = Qwen3NextRMSNormGatedTorch(weight, eps=1e-6)(
            x[131070:].view(-1, 4, 128), gate[131070:].contiguous().view(-1, 4, 128)
        ).view(-1, 512)

        torch.testing.assert_close(out[131070:], ref, atol=1e-2, rtol=1e-2)
        self.assertEqual(pad.numel(), 1)

    def _make_ue8m0_proj(self, n_in: int, n_out: int) -> CudaFp8DeepGEMMLinear:
        if not has_deep_gemm() or not is_deep_gemm_e8m0_used():
            self.skipTest("DeepGEMM UE8M0 is not available on this device")
        w = torch.randn(n_out, n_in, dtype=torch.bfloat16, device="cuda")
        w_fp8, ws = quant_weight_ue8m0_packed(w)
        return CudaFp8DeepGEMMLinear(weight=w_fp8, weight_scales=ws)

    def test_forward_project_ue8m0(self):
        N = 1024
        K_out = 512
        for shared_weight, weight_shape in ((True, (128,)), (False, (1024,))):
            proj = self._make_ue8m0_proj(N, K_out)
            weight = torch.randn(*weight_shape, dtype=torch.bfloat16, device="cuda")
            ng = RmsNormGated(weight, group_size=128, eps=1e-6)
            for m in (1, 5, 40, 2048):
                x = torch.randn(m, N, dtype=torch.bfloat16, device="cuda")
                gate = torch.randn(m, N, dtype=torch.bfloat16, device="cuda")
                out = ng.forward_project(x, gate, proj)
                ref_out = proj(ng(x, gate))
                af = out.float().flatten()
                bf = ref_out.float().flatten()
                cos_sim = torch.dot(af, bf) / (af.norm() * bf.norm())
                rel_l2 = (af - bf).norm() / bf.norm()
                self.assertGreater(cos_sim.item(), 0.9999)
                self.assertLess(rel_l2.item(), 5e-3)
                close_frac = (
                    torch.isclose(out, ref_out, atol=2e-2, rtol=2e-2)
                    .float()
                    .mean()
                    .item()
                )
                self.assertGreaterEqual(close_frac, 0.999)

    def test_forward_project_large_strided_offset(self):
        proj = self._make_ue8m0_proj(512, 512)
        packed = torch.randn(131200, 16384, dtype=torch.bfloat16, device="cuda")
        gate = packed[:, 15872:]
        x = torch.randn(131200, 512, dtype=torch.bfloat16, device="cuda")
        weight = torch.randn(128, dtype=torch.bfloat16, device="cuda")
        ng = RmsNormGated(weight, group_size=128, eps=1e-6)

        out = ng.forward_project(x, gate, proj)[131070:]
        ref = proj(ng(x, gate))[131070:]

        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    def test_fused_gate_ue8m0_quant_project(self):
        N = 1024
        K_out = 512
        proj = self._make_ue8m0_proj(N, K_out)
        for m in (1, 5, 40, 2048):
            x = torch.randn(m, N, dtype=torch.bfloat16, device="cuda")
            mg = torch.randn(m, 2048, dtype=torch.bfloat16, device="cuda")
            gate = mg[:, 1024:]
            # The kernel rounds sigmoid(gate) to bf16 before multiplying x,
            # so the bf16 reference `x * torch.sigmoid(gate)` matches.
            ref = x * torch.sigmoid(gate)
            torch.testing.assert_close(
                fused_gate_ue8m0_quant_project(x, gate, proj, activation="sigmoid"),
                proj(ref),
                atol=1e-2,
                rtol=1e-2,
            )

    def test_rms_res_norm_ue8m0_quant(self):
        for n, k_out in ((1024, 512), (5120, 1024)):
            proj = self._make_ue8m0_proj(n, k_out)
            weight = torch.randn(n, dtype=torch.bfloat16, device="cuda")
            rn = RMSResNorm(weight, eps=1e-6)
            for m in (1, 5, 40, 2048):
                h = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
                r = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
                norm_ref, res_ref = rn(h.clone(), r.clone())
                q_pair = rn.forward_quantized_ue8m0(h.clone(), r)
                self.assertIsNotNone(q_pair)
                y_fp8, scales, r_out = q_pair
                self.assertIs(r_out, r)
                self.assertTrue(torch.equal(r.view(torch.uint16), res_ref.view(torch.uint16)))

                ref_fp8, ref_scales = sgl_per_token_group_quant_fp8(
                    norm_ref.contiguous(),
                    128,
                    eps=1e-4,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=True,
                )
                self.assertTrue(torch.equal(scales, ref_scales))
                match_frac = (
                    (y_fp8.view(torch.uint8) == ref_fp8.view(torch.uint8)).float().mean().item()
                )
                self.assertGreaterEqual(match_frac, 0.9999)

                out = proj.forward_quantized(y_fp8, scales)
                ref_out = proj(norm_ref)
                af = out.float().flatten()
                bf = ref_out.float().flatten()
                cos_sim = torch.dot(af, bf) / (af.norm() * bf.norm())
                rel_l2 = (af - bf).norm() / bf.norm()
                self.assertGreater(cos_sim.item(), 0.99999)
                self.assertLess(rel_l2.item(), 1e-3)
        self.assertIsNone(
            rn.forward_quantized_ue8m0(
                torch.randn(4, 1024, device="cuda", dtype=torch.float16),
                torch.randn(4, 1024, device="cuda", dtype=torch.float16),
            )
        )

    def test_rms_res_norm_ue8m0_quant_large_strided_offset(self):
        M = 131072
        packed = torch.randn(M, 7168, dtype=torch.bfloat16, device="cuda")
        h_view = packed[:, 1024:6144]
        r = torch.randn(M, 5120, dtype=torch.bfloat16, device="cuda")
        weight = torch.randn(5120, dtype=torch.bfloat16, device="cuda")
        proj = self._make_ue8m0_proj(5120, 512)

        rn = RMSResNorm(weight, eps=1e-6)
        norm_ref, res_ref = rn(h_view.clone(), r.clone())
        y_fp8, scales, _ = rn.forward_quantized_ue8m0(h_view, r)

        self.assertTrue(torch.equal(r[131070:].view(torch.uint16), res_ref[131070:].view(torch.uint16)))

        ref_fp8, ref_scales = sgl_per_token_group_quant_fp8(
            norm_ref[131070:].contiguous(),
            128,
            eps=1e-4,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        self.assertTrue(torch.equal(scales[131070:], ref_scales))
        match_frac = (
            (y_fp8[131070:].view(torch.uint8) == ref_fp8.view(torch.uint8)).float().mean().item()
        )
        self.assertGreaterEqual(match_frac, 0.9999)

        out = proj.forward_quantized(y_fp8, scales)[131070:]
        ref_out = proj(norm_ref[131070:])
        af = out.float().flatten()
        bf = ref_out.float().flatten()
        cos_sim = torch.dot(af, bf) / (af.norm() * bf.norm())
        rel_l2 = (af - bf).norm() / bf.norm()
        self.assertGreater(cos_sim.item(), 0.99999)
        self.assertLess(rel_l2.item(), 1e-3)

    def test_rms_res_norm_ue8m0_quant_residual_none(self):
        for n in (1024, 5120):
            weight = torch.randn(n, dtype=torch.bfloat16, device="cuda")
            rn = RMSResNorm(weight, eps=1e-6)
            for m in (1, 5, 40, 2048):
                h = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")

                # Quantized path: residual=None must behave like residual=zeros.
                q_none = rn.forward_quantized_ue8m0(h.clone(), None)
                q_zero = rn.forward_quantized_ue8m0(h.clone(), torch.zeros_like(h))
                self.assertIsNotNone(q_none)
                self.assertIsNotNone(q_zero)
                y_none, s_none, r_none = q_none
                y_zero, s_zero, r_zero = q_zero
                self.assertTrue(
                    torch.equal(y_none.view(torch.uint8), y_zero.view(torch.uint8))
                )
                self.assertTrue(torch.equal(s_none, s_zero))
                self.assertTrue(torch.equal(r_none.view(torch.uint16), h.view(torch.uint16)))
                self.assertNotEqual(r_none.data_ptr(), h.data_ptr())

                # Plain forward: residual=None must match residual=zeros, and
                # the input must be left untouched.
                h_ref = h.clone()
                out_none, res_none = rn(h, None)
                self.assertTrue(torch.equal(h.view(torch.uint16), h_ref.view(torch.uint16)))
                out_ref, res_ref = rn(h_ref.clone(), torch.zeros_like(h_ref))
                torch.testing.assert_close(out_none, out_ref, atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(res_none, res_ref, atol=1e-2, rtol=1e-2)

        # Strided view (like the large strided-offset test): residual=None
        # must return the residual bitwise-equal to the (non-contiguous) view.
        M = 131072
        packed = torch.randn(M, 7168, dtype=torch.bfloat16, device="cuda")
        h_view = packed[:, 1024:6144]
        weight = torch.randn(5120, dtype=torch.bfloat16, device="cuda")
        rn = RMSResNorm(weight, eps=1e-6)

        y_none, s_none, r_none = rn.forward_quantized_ue8m0(h_view, None)
        self.assertIsNotNone(y_none)
        self.assertTrue(
            torch.equal(
                r_none[131070:].view(torch.uint16), h_view[131070:].view(torch.uint16)
            )
        )
        self.assertNotEqual(r_none.data_ptr(), h_view.data_ptr())

        out_none, res_none = rn(h_view, None)
        self.assertTrue(
            torch.equal(
                res_none[131070:].view(torch.uint16), h_view[131070:].view(torch.uint16)
            )
        )
        self.assertEqual(res_none.shape, h_view.shape)

    def test_dual_rms_norm_cat_bf16(self):
        for n in (1024, 5120):
            emb_w = torch.randn(n, dtype=torch.bfloat16, device="cuda")
            hid_w = torch.randn(n, dtype=torch.bfloat16, device="cuda")
            emb_norm = RMSNorm(emb_w, 1e-6)
            hid_norm = RMSNorm(hid_w, 1e-6)
            for m in (1, 5, 16, 40, 2048):
                emb = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
                hid = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
                out = dual_rms_norm_cat_bf16(emb, hid, emb_w, hid_w, eps=1e-6)
                self.assertIsNotNone(out)
                ref = torch.cat([emb_norm(emb), hid_norm(hid)], dim=-1)
                af = out.float().flatten()
                bf = ref.float().flatten()
                cos = (torch.dot(af, bf) / (af.norm() * bf.norm())).item()
                self.assertGreater(cos, 0.999999)
                torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

        # Strided offset: verify the tail rows of a packed view.
        M = 131072
        packed_emb = torch.randn(M, 8192, dtype=torch.bfloat16, device="cuda")
        packed_hid = torch.randn(M, 8192, dtype=torch.bfloat16, device="cuda")
        emb = packed_emb[:, 1024:6144]
        hid = packed_hid[:, 2048:7168]
        n = emb.shape[1]
        emb_w = torch.randn(n, dtype=torch.bfloat16, device="cuda")
        hid_w = torch.randn(n, dtype=torch.bfloat16, device="cuda")
        out = dual_rms_norm_cat_bf16(emb, hid, emb_w, hid_w, eps=1e-6)
        self.assertIsNotNone(out)
        ref = torch.cat(
            [RMSNorm(emb_w, 1e-6)(emb[131070:]), RMSNorm(hid_w, 1e-6)(hid[131070:])],
            dim=-1,
        )
        af = out[131070:].float().flatten()
        bf = ref.float().flatten()
        cos = (torch.dot(af, bf) / (af.norm() * bf.norm())).item()
        self.assertGreater(cos, 0.999999)
        torch.testing.assert_close(out[131070:], ref, atol=1e-2, rtol=1e-2)

        # Invalid inputs must return None.
        n = 1024
        emb_w = torch.randn(n, dtype=torch.bfloat16, device="cuda")
        hid_w = torch.randn(n, dtype=torch.bfloat16, device="cuda")
        emb = torch.randn(4, n, dtype=torch.bfloat16, device="cuda")
        hid = torch.randn(4, n, dtype=torch.bfloat16, device="cuda")
        # float16 dtype
        self.assertIsNone(
            dual_rms_norm_cat_bf16(
                emb.to(torch.float16), hid.to(torch.float16), emb_w, hid_w, eps=1e-6
            )
        )
        # mismatched shapes
        self.assertIsNone(
            dual_rms_norm_cat_bf16(
                emb, torch.randn(4, 512, dtype=torch.bfloat16, device="cuda"), emb_w, hid_w, eps=1e-6
            )
        )
        # 3D tensor
        self.assertIsNone(
            dual_rms_norm_cat_bf16(
                emb.unsqueeze(0), hid.unsqueeze(0), emb_w, hid_w, eps=1e-6
            )
        )


    def test_fused_sigmoid_mul(self):
        # Contiguous 2D tensors.
        for m in (1, 80, 2048):
            x = torch.randn(m, 6144, dtype=torch.bfloat16, device="cuda")
            gate = torch.randn(m, 6144, dtype=torch.bfloat16, device="cuda")
            out = fused_sigmoid_mul(x, gate)
            ref = x * torch.sigmoid(gate)
            af = out.float().flatten()
            bf = ref.float().flatten()
            cos = (torch.dot(af, bf) / (af.norm() * bf.norm())).item()
            self.assertGreater(cos, 0.99999)
            torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

        # Strided 2D slice view.
        qg = torch.randn(80, 14336, dtype=torch.bfloat16, device="cuda")
        gate = qg[:, 8192:]
        self.assertFalse(gate.is_contiguous())
        self.assertEqual(gate.stride(-1), 1)
        x = torch.randn(80, 6144, dtype=torch.bfloat16, device="cuda")
        out = fused_sigmoid_mul(x, gate)
        ref = x * torch.sigmoid(gate)
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

        # 3D tensor fallback.
        x = torch.randn(4, 5, 6144, dtype=torch.bfloat16, device="cuda")
        gate = torch.randn(4, 5, 6144, dtype=torch.bfloat16, device="cuda")
        out = fused_sigmoid_mul(x, gate)
        ref = x * torch.sigmoid(gate)
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    def test_rms_res_norm_ue8m0_quant_return_bf16(self):
        for n in (1024, 5120):
            weight = torch.randn(n, dtype=torch.bfloat16, device="cuda")
            rn = RMSResNorm(weight, eps=1e-6)
            for m in (1, 5, 40, 2048):
                h = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
                for residual_mode in ("none", "randn"):
                    r = (
                        None
                        if residual_mode == "none"
                        else torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
                    )
                    res_4 = rn.forward_quantized_ue8m0(
                        h.clone(), r.clone() if r is not None else None, return_bf16=True
                    )
                    res_3 = rn.forward_quantized_ue8m0(
                        h.clone(), r.clone() if r is not None else None, return_bf16=False
                    )
                    self.assertIsNotNone(res_4)
                    self.assertIsNotNone(res_3)
                    self.assertEqual(len(res_4), 4)
                    self.assertEqual(len(res_3), 3)

                    y_fp8_4, s_4, y_bf16, r_out_4 = res_4
                    y_fp8_3, s_3, r_out_3 = res_3

                    # The fp8/scale/residual outputs must not depend on return_bf16.
                    self.assertTrue(
                        torch.equal(
                            y_fp8_4.view(torch.uint8), y_fp8_3.view(torch.uint8)
                        )
                    )
                    self.assertTrue(torch.equal(s_4, s_3))
                    self.assertTrue(
                        torch.equal(
                            r_out_4.view(torch.uint16), r_out_3.view(torch.uint16)
                        )
                    )

                    y_ref, _ = rn(
                        h.clone(), torch.zeros_like(h) if r is None else r.clone()
                    )
                    self.assertEqual(y_bf16.dtype, torch.bfloat16)
                    af = y_bf16.float().flatten()
                    bf = y_ref.float().flatten()
                    cos = (torch.dot(af, bf) / (af.norm() * bf.norm())).item()
                    self.assertGreater(cos, 0.999999)
                    torch.testing.assert_close(y_bf16, y_ref, atol=1e-2, rtol=1e-2)

        # Strided view: same checks on the tail rows of a packed view.
        M = 131072
        packed = torch.randn(M, 7168, dtype=torch.bfloat16, device="cuda")
        h_view = packed[:, 1024:6144]
        weight = torch.randn(5120, dtype=torch.bfloat16, device="cuda")
        rn = RMSResNorm(weight, eps=1e-6)
        for residual in (
            None,
            torch.randn(M, 5120, dtype=torch.bfloat16, device="cuda"),
        ):
            res_4 = rn.forward_quantized_ue8m0(
                h_view.clone(), residual.clone() if residual is not None else None,
                return_bf16=True,
            )
            res_3 = rn.forward_quantized_ue8m0(
                h_view.clone(), residual.clone() if residual is not None else None,
                return_bf16=False,
            )
            self.assertEqual(len(res_4), 4)
            self.assertEqual(len(res_3), 3)

            y_fp8_4, s_4, y_bf16, r_out_4 = res_4
            y_fp8_3, s_3, r_out_3 = res_3
            self.assertTrue(
                torch.equal(y_fp8_4[131070:].view(torch.uint8), y_fp8_3[131070:].view(torch.uint8))
            )
            self.assertTrue(torch.equal(s_4[131070:], s_3[131070:]))
            self.assertTrue(
                torch.equal(
                    r_out_4[131070:].view(torch.uint16), r_out_3[131070:].view(torch.uint16)
                )
            )

            y_ref, _ = rn(
                h_view[131070:].clone(),
                torch.zeros(M - 131070, 5120, dtype=torch.bfloat16, device="cuda")
                if residual is None
                else residual[131070:].clone(),
            )
            self.assertEqual(y_bf16.dtype, torch.bfloat16)
            af = y_bf16[131070:].float().flatten()
            bf = y_ref.float().flatten()
            cos = (torch.dot(af, bf) / (af.norm() * bf.norm())).item()
            self.assertGreater(cos, 0.999999)
            torch.testing.assert_close(y_bf16[131070:], y_ref, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    unittest.main()
