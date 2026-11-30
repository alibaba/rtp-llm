from unittest import TestCase, main

import torch

from rtp_llm.models_py.triton_kernels.common import layernorm_gated
from rtp_llm.ops.compute_ops import (
    rms_norm_gated_ue8m0_quant as rms_norm_gated_ue8m0_quant_cuda,
    rms_res_norm_ue8m0_quant as rms_res_norm_ue8m0_quant_cuda,
)


def _fp8_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ua = a.view(torch.uint8).to(torch.int32)
    ub = b.view(torch.uint8).to(torch.int32)
    ra = torch.where((ua & 0x80) != 0, -(ua & 0x7F), ua & 0x7F)
    rb = torch.where((ub & 0x80) != 0, -(ub & 0x7F), ub & 0x7F)
    return (ra - rb).abs()


def _make_unaligned_triton_view(t: torch.Tensor) -> torch.Tensor:
    rows, cols = t.shape
    padded = torch.empty((rows, cols + 4), device=t.device, dtype=t.dtype)
    view = padded[:, :cols]
    view.copy_(t)
    return view


class _DummyProj:
    def __init__(self, k: int) -> None:
        self.K = k
        self.scale_ue8m0 = True
        self.last_fp8: torch.Tensor | None = None
        self.last_scales: torch.Tensor | None = None

    def supports_forward_quantized_ue8m0(self, m: int, k: int) -> bool:
        return m > 0 and k == self.K

    def forward_quantized(
        self, x_fp8: torch.Tensor, scales: torch.Tensor
    ) -> torch.Tensor:
        self.last_fp8 = x_fp8
        self.last_scales = scales
        return x_fp8


class NormUe8m0QuantTest(TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.fail("CUDA is required for norm_ue8m0_quant_test")
        cap = torch.cuda.get_device_capability()
        if cap < (8, 9):
            self.skipTest(f"Triton fp8e4nv reference requires SM89+, got {cap}")
        torch.manual_seed(42)

    def _assert_fp8_ue8m0_close(
        self,
        q_cuda: torch.Tensor,
        s_cuda: torch.Tensor,
        q_ref: torch.Tensor,
        s_ref: torch.Tensor,
        ngroups: int,
    ) -> None:
        self.assertEqual(q_cuda.shape, q_ref.shape)
        self.assertEqual(q_cuda.dtype, torch.float8_e4m3fn)
        self.assertEqual(s_cuda.shape, s_ref.shape)
        self.assertEqual(s_cuda.stride(), s_ref.stride())
        self.assertEqual(s_cuda.dtype, torch.int32)

        shifts = torch.tensor([0, 8, 16, 24], device=s_cuda.device, dtype=torch.int64)
        s_cuda_u8 = (
            ((s_cuda.to(torch.int64).unsqueeze(-1) >> shifts) & 0xFF)
            .reshape(s_cuda.shape[0], -1)[:, :ngroups]
            .to(torch.uint8)
        )
        s_ref_u8 = (
            ((s_ref.to(torch.int64).unsqueeze(-1) >> shifts) & 0xFF)
            .reshape(s_ref.shape[0], -1)[:, :ngroups]
            .to(torch.uint8)
        )
        self.assertTrue(
            torch.equal(s_cuda_u8, s_ref_u8),
            f"UE8M0 scales mismatch: {(s_cuda_u8 != s_ref_u8).sum().item()} bytes",
        )

        ulp = _fp8_ulp_diff(q_cuda, q_ref)
        max_ulp = int(ulp.max().item()) if ulp.numel() > 0 else 0
        exact_frac = float((ulp == 0).float().mean().item()) if ulp.numel() > 0 else 1.0
        self.assertLessEqual(max_ulp, 1, f"max_ulp={max_ulp} > 1")
        self.assertGreaterEqual(exact_frac, 0.99, f"exact_frac={exact_frac} < 0.99")

    def test_rms_res_norm_ue8m0_quant_parity(self) -> None:
        shapes = [
            (1, 128),
            (5, 384),
            (5, 5120),
            (6, 5120),
            (10, 640),
            (10, 5120),
            (12, 5120),
            (13, 5120),
            (15, 5120),
            (18, 5120),
            (20, 5120),
            (24, 5120),
            (30, 5120),
            (36, 5120),
            (80, 5120),
            (130, 6144),
            (257, 8192),
        ]
        for m, k in shapes:
            for has_res in (True, False):
                for return_bf16 in (False, True):
                    with self.subTest(
                        m=m, k=k, has_res=has_res, return_bf16=return_bf16
                    ):
                        x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                        w = torch.randn((k,), device="cuda", dtype=torch.bfloat16)
                        r_src = (
                            torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                            if has_res
                            else None
                        )

                        r_triton_in = (
                            _make_unaligned_triton_view(r_src)
                            if r_src is not None
                            else None
                        )
                        ref = layernorm_gated.rms_res_norm_ue8m0_quant(
                            _make_unaligned_triton_view(x),
                            r_triton_in,
                            w,
                            eps=1e-6,
                            return_bf16=return_bf16,
                        )
                        self.assertIsNotNone(ref)

                        r_cuda_in = r_src.clone() if r_src is not None else None
                        q_c, s_c, yb_c, r_out_c = rms_res_norm_ue8m0_quant_cuda(
                            x, r_cuda_in, w, 1e-6, return_bf16
                        )

                        r_wrap_in = r_src.clone() if r_src is not None else None
                        wrap = layernorm_gated.rms_res_norm_ue8m0_quant(
                            x, r_wrap_in, w, eps=1e-6, return_bf16=return_bf16
                        )
                        self.assertIsNotNone(wrap)

                        if return_bf16:
                            q_ref, s_ref, yb_ref, r_ref = ref
                            q_w, s_w, yb_w, r_w = wrap
                            self.assertIsNotNone(yb_c)
                            self.assertIsNotNone(yb_w)
                            self.assertTrue(torch.equal(yb_c, yb_w))
                            self.assertLessEqual(
                                float(
                                    (yb_c.float() - yb_ref.float()).abs().max().item()
                                ),
                                0.0625,
                            )
                        else:
                            q_ref, s_ref, r_ref = ref
                            q_w, s_w, r_w = wrap
                            self.assertIsNone(yb_c)

                        if r_wrap_in is not None:
                            self.assertIs(r_w, r_wrap_in)

                        self.assertTrue(torch.equal(r_out_c, r_ref))
                        self.assertTrue(torch.equal(r_w, r_ref))
                        self.assertTrue(torch.equal(q_c, q_w))
                        self.assertTrue(torch.equal(s_c, s_w))
                        self._assert_fp8_ue8m0_close(q_c, s_c, q_ref, s_ref, k // 128)

    def test_rms_norm_gated_ue8m0_quant_parity(self) -> None:
        shapes = [
            (1, 128),
            (5, 384),
            (10, 640),
            (40, 5120),
            (130, 6144),
            (256, 10240),
        ]
        configs = [
            (True, False, "silu"),
            (True, True, "silu"),
            (True, False, "sigmoid"),
            (False, False, "silu"),
            (False, False, "sigmoid"),
        ]
        for m, k in shapes:
            for has_norm, shared_weight, activation in configs:
                with self.subTest(
                    m=m,
                    k=k,
                    has_norm=has_norm,
                    shared_weight=shared_weight,
                    activation=activation,
                ):
                    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                    gate = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                    w = (
                        torch.randn(
                            (128 if shared_weight else k,),
                            device="cuda",
                            dtype=torch.bfloat16,
                        )
                        if has_norm
                        else None
                    )

                    q_ref, s_ref = layernorm_gated.rms_norm_gated_ue8m0_quant(
                        _make_unaligned_triton_view(x),
                        _make_unaligned_triton_view(gate),
                        w,
                        eps=1e-6,
                        has_norm=has_norm,
                        shared_weight=shared_weight,
                        activation=activation,
                    )

                    q_c, s_c = rms_norm_gated_ue8m0_quant_cuda(
                        x,
                        gate,
                        w,
                        1e-6,
                        has_norm,
                        activation == "sigmoid",
                    )
                    proj = _DummyProj(k)
                    if has_norm:
                        norm_mod = layernorm_gated.RmsNormGated(
                            w, group_size=128, eps=1e-6, activation=activation
                        )
                        norm_mod.forward_project(x, gate, proj)
                    else:
                        layernorm_gated.fused_gate_ue8m0_quant_project(
                            x, gate, proj, activation=activation
                        )

                    self.assertIsNotNone(proj.last_fp8)
                    self.assertIsNotNone(proj.last_scales)
                    self.assertTrue(torch.equal(q_c, proj.last_fp8))
                    self.assertTrue(torch.equal(s_c, proj.last_scales))
                    self._assert_fp8_ue8m0_close(q_c, s_c, q_ref, s_ref, k // 128)

    def test_strided_aligned_and_cuda_graph(self) -> None:
        for m, k in [(10, 5120), (36, 5120)]:
            with self.subTest(m=m, k=k):
                x_buf = torch.randn((m, k + 128), device="cuda", dtype=torch.bfloat16)
                r_buf = torch.randn((m, k + 128), device="cuda", dtype=torch.bfloat16)
                g_buf = torch.randn((m, k + 128), device="cuda", dtype=torch.bfloat16)
                w = torch.randn((k,), device="cuda", dtype=torch.bfloat16)

                x = x_buf[:, :k]
                r = r_buf[:, :k]
                g = g_buf[:, :k]

                # Eager reference before CUDA Graph capture
                r_eager = r.clone()
                q1_ref, s1_ref, yb1_ref, r1_ref = (
                    layernorm_gated.rms_res_norm_ue8m0_quant(
                        x, r_eager, w, eps=1e-6, return_bf16=True
                    )
                )
                q2_ref, s2_ref = layernorm_gated.rms_norm_gated_ue8m0_quant(
                    x,
                    g,
                    w,
                    eps=1e-6,
                    has_norm=True,
                    shared_weight=False,
                    activation="silu",
                )

                # Warmup and capture CUDA Graph
                s = torch.cuda.Stream()
                r_graph = r.clone()
                with torch.cuda.stream(s):
                    _ = layernorm_gated.rms_res_norm_ue8m0_quant(
                        x, r_graph.clone(), w, eps=1e-6, return_bf16=True
                    )
                    _ = layernorm_gated.rms_norm_gated_ue8m0_quant(
                        x,
                        g,
                        w,
                        eps=1e-6,
                        has_norm=True,
                        shared_weight=False,
                        activation="silu",
                    )
                s.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=s):
                    q1_g, s1_g, yb1_g, r1_g = layernorm_gated.rms_res_norm_ue8m0_quant(
                        x, r_graph, w, eps=1e-6, return_bf16=True
                    )
                    q2_g, s2_g = layernorm_gated.rms_norm_gated_ue8m0_quant(
                        x,
                        g,
                        w,
                        eps=1e-6,
                        has_norm=True,
                        shared_weight=False,
                        activation="silu",
                    )

                r_graph.copy_(r)
                graph.replay()
                torch.cuda.synchronize()

                self.assertTrue(torch.equal(q1_g, q1_ref))
                self.assertTrue(torch.equal(s1_g, s1_ref))
                self.assertTrue(torch.equal(yb1_g, yb1_ref))
                self.assertTrue(torch.equal(r1_g, r1_ref))
                self.assertTrue(torch.equal(q2_g, q2_ref))
                self.assertTrue(torch.equal(s2_g, s2_ref))


if __name__ == "__main__":
    main()
