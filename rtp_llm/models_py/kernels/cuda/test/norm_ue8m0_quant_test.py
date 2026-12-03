from unittest import TestCase, main

import torch

from rtp_llm.models_py.triton_kernels.common import layernorm_gated
from rtp_llm.models_py.utils.quant_interface import QuantizedProjector
from rtp_llm.ops.compute_ops import (
    rms_norm_gated_ue8m0_quant as rms_norm_gated_ue8m0_quant_cuda,
    rms_res_norm_ue8m0_quant as rms_res_norm_ue8m0_quant_cuda,
)


def _fp8_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ua, ub = a.view(torch.uint8).to(torch.int32), b.view(torch.uint8).to(torch.int32)
    ra = torch.where((ua & 0x80) != 0, -(ua & 0x7F), ua & 0x7F)
    rb = torch.where((ub & 0x80) != 0, -(ub & 0x7F), ub & 0x7F)
    return (ra - rb).abs()


def _make_unaligned_triton_view(t: torch.Tensor) -> torch.Tensor:
    padded = torch.empty((t.shape[0], t.shape[1] + 4), device=t.device, dtype=t.dtype)
    view = padded[:, : t.shape[1]]
    view.copy_(t)
    return view


class _DummyProj(QuantizedProjector, torch.nn.Module):
    def __init__(self, k: int) -> None:
        super().__init__()
        self.K, self.scale_ue8m0 = k, True
        self.last_fp8 = self.last_scales = None

    def supports_forward_quantized_ue8m0(self, m: int, k: int) -> bool:
        return m > 0 and k == self.K

    def forward_quantized(self, x_fp8: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        self.last_fp8, self.last_scales = x_fp8, scales
        return x_fp8


class NormUe8m0QuantTest(TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.fail("CUDA is required for norm_ue8m0_quant_test")
        cap = torch.cuda.get_device_capability()
        if cap < (8, 9):
            self.skipTest(f"Triton fp8e4nv reference requires SM89+, got {cap}")
        torch.manual_seed(42)

    def _assert_fp8_ue8m0_close(self, q_cuda, s_cuda, q_ref, s_ref, ngroups: int) -> None:
        self.assertEqual((q_cuda.shape, q_cuda.dtype), (q_ref.shape, torch.float8_e4m3fn))
        self.assertEqual((s_cuda.shape, s_cuda.stride(), s_cuda.dtype), (s_ref.shape, s_ref.stride(), torch.int32))
        shifts = torch.tensor([0, 8, 16, 24], device=s_cuda.device, dtype=torch.int64)
        s_cu = ((s_cuda.to(torch.int64).unsqueeze(-1) >> shifts) & 0xFF).reshape(s_cuda.shape[0], -1)[:, :ngroups].to(torch.uint8)
        s_rf = ((s_ref.to(torch.int64).unsqueeze(-1) >> shifts) & 0xFF).reshape(s_ref.shape[0], -1)[:, :ngroups].to(torch.uint8)
        self.assertTrue(torch.equal(s_cu, s_rf), f"UE8M0 scales mismatch: {(s_cu != s_rf).sum().item()} bytes")
        ulp = _fp8_ulp_diff(q_cuda, q_ref)
        if ulp.numel() > 0:
            self.assertLessEqual(int(ulp.max().item()), 1)
            self.assertGreaterEqual(float((ulp == 0).float().mean().item()), 0.99)

    def test_rms_res_norm_ue8m0_quant_parity(self) -> None:
        for m, k in ((1, 128), (5, 384), (10, 5120), (130, 6144), (512, 3072)):
            for has_res in (True, False):
                for return_bf16 in (False, True):
                    with self.subTest(m=m, k=k, has_res=has_res, return_bf16=return_bf16):
                        x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                        w = torch.randn((k,), device="cuda", dtype=torch.bfloat16)
                        r_src = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) if has_res else None
                        ref = layernorm_gated.rms_res_norm_ue8m0_quant(
                            _make_unaligned_triton_view(x),
                            _make_unaligned_triton_view(r_src) if r_src is not None else None,
                            w, eps=1e-6, return_bf16=return_bf16,
                        )
                        r_cuda_in = r_src.clone() if r_src is not None else None
                        q_c, s_c, yb_c, r_out_c = rms_res_norm_ue8m0_quant_cuda(x, r_cuda_in, w, 1e-6, return_bf16)
                        r_wrap_in = r_src.clone() if r_src is not None else None
                        wrap = layernorm_gated.rms_res_norm_ue8m0_quant(x, r_wrap_in, w, eps=1e-6, return_bf16=return_bf16)
                        if return_bf16:
                            q_ref, s_ref, yb_ref, r_ref = ref
                            q_w, s_w, yb_w, r_w = wrap
                            self.assertTrue(torch.equal(yb_c, yb_w))
                            self.assertLessEqual(float((yb_c.float() - yb_ref.float()).abs().max().item()), 0.0625)
                        else:
                            q_ref, s_ref, r_ref = ref
                            q_w, s_w, r_w = wrap
                            self.assertIsNone(yb_c)
                        if r_wrap_in is not None:
                            self.assertIs(r_w, r_wrap_in)
                        self.assertTrue(torch.equal(r_out_c, r_ref) and torch.equal(r_w, r_ref))
                        self.assertTrue(torch.equal(q_c, q_w) and torch.equal(s_c, s_w))
                        self._assert_fp8_ue8m0_close(q_c, s_c, q_ref, s_ref, k // 128)

    def test_rms_norm_gated_ue8m0_quant_parity_and_edges(self) -> None:
        configs = ((True, False, "silu"), (True, True, "silu"), (True, False, "sigmoid"), (False, False, "silu"), (False, False, "sigmoid"))
        for m, k in ((1, 128), (10, 640), (512, 4096), (256, 10240)):
            for has_norm, shared_weight, activation in configs:
                with self.subTest(m=m, k=k, has_norm=has_norm, shared_weight=shared_weight, activation=activation):
                    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                    gate = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                    w = torch.randn((128 if shared_weight else k,), device="cuda", dtype=torch.bfloat16) if has_norm else None
                    q_ref, s_ref = layernorm_gated.rms_norm_gated_ue8m0_quant(
                        _make_unaligned_triton_view(x), _make_unaligned_triton_view(gate), w,
                        eps=1e-6, has_norm=has_norm, shared_weight=shared_weight, activation=activation,
                    )
                    q_c, s_c = rms_norm_gated_ue8m0_quant_cuda(x, gate, w, 1e-6, has_norm, activation == "sigmoid")
                    proj = _DummyProj(k)
                    if has_norm:
                        layernorm_gated.RmsNormGated(w, group_size=128, eps=1e-6, activation=activation).forward_project(x, gate, proj)
                    else:
                        layernorm_gated.fused_gate_ue8m0_quant_project(x, gate, proj, activation=activation)
                    self.assertTrue(torch.equal(q_c, proj.last_fp8) and torch.equal(s_c, proj.last_scales))
                    self._assert_fp8_ue8m0_close(q_c, s_c, q_ref, s_ref, k // 128)
        for val in (0.0, 1e4):
            q_e, _ = rms_norm_gated_ue8m0_quant_cuda(
                torch.full((64, 4096), val, device="cuda", dtype=torch.bfloat16),
                torch.full((64, 4096), 2.0, device="cuda", dtype=torch.bfloat16),
                torch.ones((4096,), device="cuda", dtype=torch.bfloat16), 1e-6, True, False,
            )
            self.assertFalse(q_e.float().isnan().any().item() or q_e.float().isinf().any().item())

    def test_rms_res_norm_ue8m0_quant_shared_gate_and_cuda_graph(self) -> None:
        from rtp_llm.models_py.modules.base.cuda.moe_gating import SigmoidGateScaleAdd

        sigmoid_add = SigmoidGateScaleAdd()
        shifts = torch.tensor([0, 8, 16, 24], device="cuda", dtype=torch.int64)
        for return_bf16 in (False, True):
            for gate_1d, (m, k) in ((False, (5, 3072)), (True, (320, 3072))):
                with self.subTest(return_bf16=return_bf16, gate_1d=gate_1d, m=m, k=k):
                    experts = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                    shared = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                    gate = torch.randn((m, 1), device="cuda", dtype=torch.bfloat16)
                    r_init = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                    w = torch.randn((k,), device="cuda", dtype=torch.bfloat16)
                    e_ref, r_ref = experts.clone(), r_init.clone()
                    sigmoid_add(gate, shared, e_ref)
                    ref_out = layernorm_gated.rms_res_norm_ue8m0_quant(e_ref, r_ref, w, eps=1e-6, return_bf16=return_bf16)
                    r_fused = r_init.clone()
                    fused_out = layernorm_gated.rms_res_norm_ue8m0_quant(
                        experts, r_fused, w, eps=1e-6, return_bf16=return_bf16,
                        shared_expert=shared, shared_gate=gate.squeeze(1) if gate_1d else gate,
                    )
                    self.assertIsNotNone(fused_out)
                    q_f, s_f, *rest_f = fused_out
                    q_r, s_r, *rest_r = ref_out
                    if return_bf16:
                        self.assertLessEqual((rest_f[0] - rest_r[0]).abs().max().item(), 0.0625)
                    ro_f, ro_r = rest_f[-1], rest_r[-1]
                    self.assertIs(ro_f, r_fused)
                    self.assertLessEqual((ro_f - ro_r).abs().max().item(), 0.0625)
                    ngroups = k // 128
                    def _dq(q, s):
                        u8 = ((s.to(torch.int64).unsqueeze(-1) >> shifts) & 0xFF).reshape(s.shape[0], -1)[:, :ngroups]
                        return (q.float().reshape(q.shape[0], ngroups, 128) * torch.pow(2.0, u8.float() - 127.0).unsqueeze(-1)).flatten()
                    self.assertGreaterEqual(torch.nn.functional.cosine_similarity(_dq(q_f, s_f), _dq(q_r, s_r), dim=0).item(), 0.9995)

        m, k = 32, 3072
        x = torch.randn((m, k + 128), device="cuda", dtype=torch.bfloat16)[:, :k]
        r = torch.randn((m, k + 128), device="cuda", dtype=torch.bfloat16)[:, :k]
        g = torch.randn((m, k + 128), device="cuda", dtype=torch.bfloat16)[:, :k]
        w = torch.randn((k,), device="cuda", dtype=torch.bfloat16)
        q1_ref, s1_ref, yb1_ref, r1_ref = layernorm_gated.rms_res_norm_ue8m0_quant(x, r.clone(), w, eps=1e-6, return_bf16=True)
        q2_ref, s2_ref = layernorm_gated.rms_norm_gated_ue8m0_quant(x, g, w, eps=1e-6, has_norm=True, shared_weight=False, activation="silu")
        stream, r_graph = torch.cuda.Stream(), r.clone()
        with torch.cuda.stream(stream):
            _ = layernorm_gated.rms_res_norm_ue8m0_quant(x, r_graph.clone(), w, eps=1e-6, return_bf16=True)
            _ = layernorm_gated.rms_norm_gated_ue8m0_quant(x, g, w, eps=1e-6, has_norm=True, shared_weight=False, activation="silu")
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            q1_g, s1_g, yb1_g, r1_g = layernorm_gated.rms_res_norm_ue8m0_quant(x, r_graph, w, eps=1e-6, return_bf16=True)
            q2_g, s2_g = layernorm_gated.rms_norm_gated_ue8m0_quant(x, g, w, eps=1e-6, has_norm=True, shared_weight=False, activation="silu")
        r_graph.copy_(r)
        graph.replay()
        torch.cuda.synchronize()
        for a, b in ((q1_g, q1_ref), (s1_g, s1_ref), (yb1_g, yb1_ref), (r1_g, r1_ref), (q2_g, q2_ref), (s2_g, s2_ref)):
            self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    main()
