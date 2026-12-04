"""Unit tests for fused Q LoRA RMSNorm + UE8M0 FP8 quantization."""

from __future__ import annotations

import unittest

import flashinfer
import torch

from rtp_llm.models_py.kernels.cuda import deepgemm_wrapper as dg
from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
    requant_weight_ue8m0,
    sgl_per_token_group_quant_fp8,
)
from rtp_llm.models_py.modules.dsv4.fp8._fused_qnorm_quant_triton import (
    can_fuse_qnorm_fp8_ue8m0_quant,
    fused_rmsnorm_fp8_ue8m0_quant,
)
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu


def _torch_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.float()
    return (
        x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps) * w.float()
    ).to(x.dtype)


def _u8_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (
        a.contiguous().view(torch.uint8).to(torch.int16)
        - b.contiguous().view(torch.uint8).to(torch.int16)
    ).abs()


def _sgl_quant(t: torch.Tensor):
    return sgl_per_token_group_quant_fp8(
        t,
        group_size=128,
        eps=1.0e-4,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )


def _rw(width: int) -> torch.Tensor:
    return (torch.rand(width, device="cuda", dtype=torch.bfloat16) + 0.5).contiguous()


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class FusedQNormQuantTest(unittest.TestCase):
    def test_empty_batch_and_shape_parity(self) -> None:
        eps = 1.0e-6
        for width in (1024, 4096):
            x0 = torch.empty((0, width), device="cuda", dtype=torch.bfloat16)
            w0 = torch.ones((width,), device="cuda", dtype=torch.bfloat16)
            self.assertTrue(can_fuse_qnorm_fp8_ue8m0_quant(x0, w0))
            packs = (width // 128 + 3) // 4
            n_none, (qo, so) = fused_rmsnorm_fp8_ue8m0_quant(
                x0, w0, eps=eps, emit_norm=False
            )
            n_out, (qb, sb) = fused_rmsnorm_fp8_ue8m0_quant(
                x0, w0, eps=eps, emit_norm=True
            )
            self.assertIsNone(n_none)
            assert n_out is not None
            self.assertEqual(
                (tuple(qo.shape), qo.dtype, tuple(so.shape), so.dtype),
                ((0, width), torch.float8_e4m3fn, (0, packs), torch.int32),
            )
            self.assertEqual(
                (tuple(n_out.shape), tuple(qb.shape), tuple(sb.shape)),
                ((0, width), (0, width), (0, packs)),
            )

        shapes = (
            (1, 1024),
            (16, 1024),
            (63, 1024),
            (64, 1024),
            (127, 1024),
            (257, 1024),
            (1024, 1024),
            (1, 16, 1024),
            (2, 17, 1536),
            (558, 1536),
            (1, 4096),
            (16, 4096),
            (257, 4096),
            (558, 4096),
            (1024, 4096),
            (2048, 4096),
            (558, 7168),
            (1024, 7168),
        )
        for shape in shapes:
            with self.subTest(shape=shape):
                torch.manual_seed(20261127 + sum(shape))
                width = shape[-1]
                x = (
                    torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.4
                ).contiguous()
                w = (
                    (torch.randn((width,), device="cuda") * 0.15 + 1.0)
                    .abs()
                    .to(torch.bfloat16)
                    .contiguous()
                )
                rows = x.view(-1, width).shape[0]
                ref_norm = flashinfer.norm.rmsnorm(x.view(-1, width), w, eps=eps).view(
                    *shape
                )
                ref_q, ref_s = _sgl_quant(ref_norm.view(-1, width))
                got_none, (q_only, s_only) = fused_rmsnorm_fp8_ue8m0_quant(
                    x, w, eps=eps, emit_norm=False
                )
                got_norm, (q_dual, s_dual) = fused_rmsnorm_fp8_ue8m0_quant(
                    x, w, eps=eps, emit_norm=True
                )
                self.assertIsNone(got_none)
                assert got_norm is not None
                fu.eq(q_only.view(torch.uint8), q_dual.view(torch.uint8))
                fu.eq(s_only, s_dual)
                aligned_rows, exp_packs = ((rows + 3) // 4) * 4, (width // 128 + 3) // 4
                self.assertEqual(
                    (
                        tuple(s_only.shape),
                        tuple(s_only.stride()),
                        s_only.data_ptr() % 16,
                    ),
                    ((rows, exp_packs), (1, aligned_rows), 0),
                )
                for r_n in (ref_norm, _torch_rmsnorm(x, w, eps)):
                    self.assertLessEqual(
                        float((r_n.float() - got_norm.float()).abs().max().item()),
                        0.03125,
                    )
                for diff in (
                    _u8_diff(ref_q.view(*shape), q_only),
                    _u8_diff(ref_s, s_only),
                ):
                    self.assertGreaterEqual(
                        float((diff == 0).float().mean().item()), 0.9999
                    )
                    self.assertLessEqual(int(diff.max().item()), 1)

    def test_zero_clamp_preallocated_and_cuda_graph_replay(self) -> None:
        eps = 1.0e-6
        for width in (1024, 4096):
            with self.subTest(width=width):
                w = _rw(width)
                zeros = torch.zeros((16, width), device="cuda", dtype=torch.bfloat16)
                out_norm = torch.empty_like(zeros)
                got_norm, (q_z, s_z) = fused_rmsnorm_fp8_ue8m0_quant(
                    zeros, w, eps=eps, emit_norm=True, out_norm=out_norm
                )
                assert got_norm is not None
                self.assertEqual(
                    (
                        got_norm.data_ptr(),
                        int((q_z.view(torch.uint8) != 0).sum().item()),
                    ),
                    (out_norm.data_ptr(), 0),
                )
                fu.eq(s_z, _sgl_quant(zeros)[1])
                x, stream = (
                    torch.randn((1, 137, width), device="cuda", dtype=torch.bfloat16),
                    torch.cuda.Stream(),
                )
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        fused_rmsnorm_fp8_ue8m0_quant(x, w, eps=eps, emit_norm=False)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    g_norm, (g_q, g_s) = fused_rmsnorm_fp8_ue8m0_quant(
                        x, w, eps=eps, emit_norm=False
                    )
                self.assertIsNone(g_norm)
                for scale in (0.0, 1.0, 25.0):
                    x.copy_(torch.randn_like(x) * scale)
                    graph.replay()
                    ref_q, ref_s = _sgl_quant(_torch_rmsnorm(x.view(-1, width), w, eps))
                    self.assertLessEqual(
                        int(_u8_diff(ref_q.view_as(g_q), g_q).max().item()), 1
                    )
                    self.assertLessEqual(int(_u8_diff(ref_s, g_s).max().item()), 1)

    def test_deepgemm_fp8_gemm_nt_end_to_end_equivalence(self) -> None:
        if not dg.has_deep_gemm() or not dg.is_deep_gemm_e8m0_used():
            self.skipTest("DeepGEMM UE8M0 unavailable")
        torch.manual_seed(77)
        rows, k_dim, n_dim = 128, 1024, 512
        x = (
            torch.randn(rows, k_dim, device="cuda", dtype=torch.bfloat16) * 0.4
        ).contiguous()
        norm_w = _rw(k_dim)
        w_fp8, w_scale_int = requant_weight_ue8m0(
            (torch.randn(n_dim, k_dim, device="cuda", dtype=torch.bfloat16) * 0.03)
            .contiguous()
            .to(torch.float8_e4m3fn),
            torch.ones(
                (n_dim // 128, k_dim // 128), device="cuda", dtype=torch.float32
            ),
        )
        ref_out = torch.empty((rows, n_dim), device="cuda", dtype=torch.bfloat16)
        dg.fp8_gemm_nt(
            _sgl_quant(flashinfer.norm.rmsnorm(x, norm_w, eps=1.0e-6)),
            (w_fp8, w_scale_int),
            ref_out,
            disable_ue8m0_cast=False,
        )
        got_norm, (got_q, got_s) = fused_rmsnorm_fp8_ue8m0_quant(
            x, norm_w, eps=1.0e-6, emit_norm=True
        )
        assert got_norm is not None
        qn_q, qn_s = _sgl_quant(got_norm)
        got_none, (q_only, s_only) = fused_rmsnorm_fp8_ue8m0_quant(
            x, norm_w, eps=1.0e-6, emit_norm=False
        )
        self.assertIsNone(got_none)
        for q, s in ((got_q, got_s), (q_only, s_only)):
            fu.eq(q.view(torch.uint8), qn_q.view(torch.uint8))
            fu.eq(s, qn_s)
        got_out, from_norm_out = torch.empty_like(ref_out), torch.empty_like(ref_out)
        dg.fp8_gemm_nt(
            (q_only, s_only), (w_fp8, w_scale_int), got_out, disable_ue8m0_cast=False
        )
        dg.fp8_gemm_nt(
            (qn_q, qn_s), (w_fp8, w_scale_int), from_norm_out, disable_ue8m0_cast=False
        )
        fu.eq(got_out, from_norm_out)
        torch.testing.assert_close(got_out, ref_out, atol=4e-2, rtol=2e-2)

    def test_gates_inplace_aliases_and_non_divisible_widths(self) -> None:
        eps, width, rows = 1.0e-6, 4096, 19
        torch.manual_seed(11)
        w = _rw(width)
        x_strided = torch.randn((rows, width + 8), device="cuda", dtype=torch.bfloat16)[
            :, :width
        ]
        for x_in, exp_gate in (
            (x_strided, True),
            (
                torch.randn((rows, width + 2), device="cuda", dtype=torch.bfloat16)[
                    :, :width
                ],
                False,
            ),
        ):
            self.assertEqual(can_fuse_qnorm_fp8_ue8m0_quant(x_in, w), exp_gate)
            got_n, (got_q, got_s) = fused_rmsnorm_fp8_ue8m0_quant(
                x_in, w, eps=eps, emit_norm=True
            )
            ref_n, (ref_q, ref_s) = fused_rmsnorm_fp8_ue8m0_quant(
                x_in.contiguous(), w, eps=eps, emit_norm=True
            )
            assert got_n is not None and ref_n is not None
            self.assertTrue(got_n.is_contiguous() and got_q.is_contiguous())
            fu.eq(got_n, ref_n)
            fu.eq(got_q.view(torch.uint8), ref_q.view(torch.uint8))
            fu.eq(got_s, ref_s)
        self.assertFalse(
            can_fuse_qnorm_fp8_ue8m0_quant(
                torch.randn((rows, width + 1), device="cuda", dtype=torch.bfloat16)[
                    :, 1:
                ],
                w,
            )
        )
        self.assertFalse(
            can_fuse_qnorm_fp8_ue8m0_quant(
                x_strided,
                torch.randn(width + 1, device="cuda", dtype=torch.bfloat16)[1:],
            )
        )
        for empty_shape in ((0, 4, width), (2, 0, width)):
            x0 = torch.empty(empty_shape, device="cuda", dtype=torch.bfloat16)
            self.assertTrue(can_fuse_qnorm_fp8_ue8m0_quant(x0, w))
            n0, (q0, s0) = fused_rmsnorm_fp8_ue8m0_quant(x0, w, eps=eps, emit_norm=True)
            assert n0 is not None
            self.assertEqual(
                (tuple(n0.shape), tuple(q0.shape), tuple(s0.shape)),
                (empty_shape, empty_shape, (0, (width // 128 + 3) // 4)),
            )

        torch.manual_seed(23)
        for r_cnt, w_cnt in ((65, 4096), (129, 7168)):
            x, w_r = torch.randn(
                (r_cnt, w_cnt), device="cuda", dtype=torch.bfloat16
            ), _rw(w_cnt)
            ref_n, (ref_q, ref_s) = fused_rmsnorm_fp8_ue8m0_quant(
                x, w_r, eps=eps, emit_norm=True
            )
            x_in = x.clone()
            got_n, (got_q, got_s) = fused_rmsnorm_fp8_ue8m0_quant(
                x_in, w_r, eps=eps, emit_norm=True, out_norm=x_in
            )
            assert got_n is not None and ref_n is not None
            self.assertEqual(got_n.data_ptr(), x_in.data_ptr())
            fu.eq(got_n, ref_n)
            fu.eq(got_q.view(torch.uint8), ref_q.view(torch.uint8))
            fu.eq(got_s, ref_s)
        w1k = torch.ones(1024, device="cuda", dtype=torch.bfloat16)
        buf = torch.randn((17, 1024), device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "in-place alias"):
            fused_rmsnorm_fp8_ue8m0_quant(
                buf[:16], w1k, eps=eps, emit_norm=True, out_norm=buf[1:]
            )
        with self.assertRaisesRegex(ValueError, "overlap"):
            fused_rmsnorm_fp8_ue8m0_quant(
                buf[:16],
                w1k,
                eps=eps,
                emit_norm=False,
                out_q=buf[:16].view(torch.float8_e4m3fn)[:, :1024],
            )

        torch.manual_seed(37)
        unpack = lambda s, r: torch.stack(
            [(s.to(torch.int64) >> (8 * b)) & 0xFF for b in range(4)], dim=-1
        ).reshape(r, -1)
        for r_cnt in (1, 17, 130):
            for w_cnt in (640, 2688, 7168):
                x, w_r = torch.randn(
                    (r_cnt, w_cnt), device="cuda", dtype=torch.bfloat16
                ), _rw(w_cnt)
                got_n, (got_q, got_s) = fused_rmsnorm_fp8_ue8m0_quant(
                    x, w_r, eps=eps, emit_norm=True
                )
                assert got_n is not None
                ref_q, ref_s = _sgl_quant(got_n)
                fu.eq(got_q.view(torch.uint8), ref_q.view(torch.uint8))
                ag, gb, rb = w_cnt // 128, unpack(got_s, r_cnt), unpack(ref_s, r_cnt)
                fu.eq(gb[:, :ag], rb[:, :ag])
                if gb.shape[1] > ag:
                    self.assertEqual(int(gb[:, ag:].max().item()), 0)
        bad_x = torch.randn((8, 130), device="cuda", dtype=torch.bfloat16)
        bad_w = torch.ones((130,), device="cuda", dtype=torch.bfloat16)
        self.assertFalse(can_fuse_qnorm_fp8_ue8m0_quant(bad_x, bad_w))
        with self.assertRaises(ValueError):
            fused_rmsnorm_fp8_ue8m0_quant(bad_x, bad_w, eps=eps)


if __name__ == "__main__":
    unittest.main()
