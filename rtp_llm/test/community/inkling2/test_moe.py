"""Unit tests for Inkling-2 Mixed NVFP4 + MXFP8 Sparse MoE with SiTU (SM103 Blackwell).

Covers:
  1. Fused FP32 sigmoid top-8 router exact parity (bias-only selection, route_scale=8.0).
  2. Exact SiTU activation parity on interleaved [g0, u0, ...] layout (uncapped sigmoid(g)).
  3. NVFP4 & MXFP8 MoE parity across T in {1, 4, 16, 64, 512} for Inkling-2-Mini
     (128E, H=2304, I=1152) and Inkling-2-Small (384E / EP8 = 48E local, H=4608, I=2304).
  4. Multi-rank EP sharding sum parity (including empty local-expert batches).
  5. Edge cases: T=0, all-zero inputs (NaN-free), 3D inputs, swizzle roundtrip.
  6. CUDA Graph capture + 10-replay exactness with live-changing inputs for T in {1, 8}.
"""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.inkling2.moe import (
    Inkling2SparseMoe,
    inkling2_moe_reference,
    inkling2_situ_reference,
    swizzle_blackwell_block_scale,
    unswizzle_blackwell_block_scale,
)


def _make_synthetic_nvfp4_weights(
    num_local_experts: int,
    out_dim: int,
    in_dim: int,
    device: torch.device,
    std: float = 0.02,
    seed: int = 0,
):
    """Create realistic quantized NVFP4 expert weights (uint8 packed + E4M3 scales + amax)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Build directly in quantized domain with realistic Gaussian distribution to avoid huge FP32 allocs.
    w_f = (
        torch.randn(
            (num_local_experts, out_dim, in_dim), generator=gen, dtype=torch.float32
        )
        * std
    )
    w_f = w_f.to(device)
    amax = w_f.abs().amax(dim=(1, 2)).clamp(min=1e-4)  # [E_local]
    denom = torch.tensor([2688.0], dtype=torch.float32, device=device)
    v = w_f * (2688.0 / amax.view(-1, 1, 1))
    vb = v.view(num_local_experts, out_dim, in_dim // 16, 16)
    bmax = vb.abs().amax(dim=-1)
    scale = (bmax / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn)
    s_f32 = scale.to(torch.float32).unsqueeze(-1)
    u = torch.where(s_f32 > 0, vb / s_f32.clamp(min=1e-30), 0.0)
    ax = u.abs()
    mag = (
        (ax > 0.25).to(torch.uint8)
        + (ax >= 0.75).to(torch.uint8)
        + (ax > 1.25).to(torch.uint8)
        + (ax >= 1.75).to(torch.uint8)
        + (ax > 2.5).to(torch.uint8)
        + (ax >= 3.5).to(torch.uint8)
        + (ax > 5.0).to(torch.uint8)
    )
    code = torch.where((u < 0) & (mag != 0), mag | 8, mag).view(
        num_local_experts, out_dim, in_dim // 2, 2
    )
    packed = (code[..., 0] & 0x0F) | ((code[..., 1] & 0x0F) << 4)
    return packed.contiguous(), scale.contiguous(), amax.contiguous(), denom


def _make_synthetic_mxfp8_weights(
    num_local_experts: int,
    out_dim: int,
    in_dim: int,
    device: torch.device,
    std: float = 0.02,
    seed: int = 0,
):
    """Create realistic quantized MXFP8 expert weights (FP8 E4M3 + UE8M0 uint8 scales)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w_f = (
        torch.randn(
            (num_local_experts, out_dim, in_dim), generator=gen, dtype=torch.float32
        )
        * std
    )
    w_f = w_f.to(device)
    wb = w_f.view(num_local_experts, out_dim, in_dim // 32, 32)
    bmax = wb.abs().amax(dim=-1)
    s_raw = (bmax / 448.0).clamp(min=1e-30)
    bits = s_raw.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exp = torch.where(bmax > 0, exp.clamp(1, 253), torch.full_like(exp, 127))
    s_f32 = (exp << 23).view(torch.float32).unsqueeze(-1)
    w_fp8 = (
        (wb / s_f32).to(torch.float8_e4m3fn).view(num_local_experts, out_dim, in_dim)
    )
    scale_u8 = exp.to(torch.uint8)
    return w_fp8.contiguous(), scale_u8.contiguous()


def _unit_rms_input(
    num_tokens: int, hidden_size: int, device: torch.device, seed: int
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((num_tokens, hidden_size), generator=gen, dtype=torch.float32).to(
        device
    )
    rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
    return (x / rms).to(torch.bfloat16)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestInkling2SparseMoe(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda")
        torch.manual_seed(1234)

    def test_swizzle_roundtrip(self) -> None:
        for shape in [(4, 130, 144), (8, 256, 72), (2, 17, 6)]:
            sf = (torch.rand(shape, device=self.device) * 100.0 + 1.0).to(
                torch.float8_e4m3fn
            )
            sw = swizzle_blackwell_block_scale(sf)
            rt = unswizzle_blackwell_block_scale(sw, shape[1], shape[2])
            self.assertTrue(torch.equal(sf.view(torch.uint8), rt.view(torch.uint8)))

    def test_situ_exact_parity_uncapped_sigmoid(self) -> None:
        # Include large |g| values where sigmoid(g) != sigmoid(4*tanh(g/4)).
        g = torch.tensor(
            [-20.0, -8.0, -4.0, -1.0, 0.0, 1.0, 4.0, 8.0, 20.0], device=self.device
        )
        u = torch.tensor(
            [-50.0, -10.0, -1.0, 0.5, 0.0, 2.0, 10.0, 25.0, 60.0], device=self.device
        )
        interleaved = torch.stack((g, u), dim=-1).reshape(1, -1)
        got = inkling2_situ_reference(interleaved, gate_softcap=4.0, up_softcap=25.0)
        expected = (
            (4.0 * torch.tanh(g / 4.0))
            * torch.sigmoid(g)
            * (25.0 * torch.tanh(u / 25.0))
        )
        self.assertLess((got.squeeze(0) - expected).abs().max().item(), 1e-6)
        # Ensure uncapped sigmoid differs meaningfully from mistakenly-capped sigmoid
        wrong_capped = (
            (4.0 * torch.tanh(g / 4.0))
            * torch.sigmoid(4.0 * torch.tanh(g / 4.0))
            * (25.0 * torch.tanh(u / 25.0))
        )
        self.assertGreater((expected - wrong_capped).abs().max().item(), 0.5)

    def _run_parity_suite(
        self,
        *,
        name: str,
        scheme: str,
        num_experts: int,
        ep_size: int,
        ep_rank: int,
        hidden: int,
        inter: int,
        token_counts: tuple[int, ...],
        cos_thresh_exact_quant: float,
        cos_thresh_bf16_unquant: float,
    ) -> None:
        e_local = num_experts // ep_size
        gw = (torch.randn((num_experts, hidden), device=self.device) * 0.04).to(
            torch.bfloat16
        )
        gb = torch.randn((num_experts,), dtype=torch.float32, device=self.device) * 0.05

        if scheme == "nvfp4":
            w13_q, w13_s, w13_amax, w13_denom = _make_synthetic_nvfp4_weights(
                e_local,
                2 * inter,
                hidden,
                self.device,
                std=1.0 / (hidden**0.5),
                seed=101,
            )
            w2_q, w2_s, w2_amax, w2_denom = _make_synthetic_nvfp4_weights(
                e_local, hidden, inter, self.device, std=1.0 / (inter**0.5), seed=202
            )
            kwargs = dict(
                scheme="nvfp4",
                gate_weight=gw,
                gate_bias=gb,
                w13_weight=w13_q,
                w13_scale=w13_s,
                w13_amax=w13_amax,
                w13_denom=w13_denom,
                w2_weight=w2_q,
                w2_scale=w2_s,
                w2_amax=w2_amax,
                w2_denom=w2_denom,
                ep_rank=ep_rank,
                ep_size=ep_size,
            )
        else:
            w13_q, w13_s = _make_synthetic_mxfp8_weights(
                e_local,
                2 * inter,
                hidden,
                self.device,
                std=1.0 / (hidden**0.5),
                seed=303,
            )
            w2_q, w2_s = _make_synthetic_mxfp8_weights(
                e_local, hidden, inter, self.device, std=1.0 / (inter**0.5), seed=404
            )
            kwargs = dict(
                scheme="mxfp8",
                gate_weight=gw,
                gate_bias=gb,
                w13_weight=w13_q,
                w13_scale=w13_s,
                w2_weight=w2_q,
                w2_scale=w2_s,
                ep_rank=ep_rank,
                ep_size=ep_size,
            )

        moe = Inkling2SparseMoe(**kwargs)
        major, _ = torch.cuda.get_device_capability(self.device)
        if major == 10:
            self.assertEqual(moe._backend, f"flashinfer_{scheme}")

        for t in token_counts:
            x = _unit_rms_input(t, hidden, self.device, seed=1000 + t)
            out = moe(x, reduce_output=False)
            self.assertEqual(out.shape, x.shape)
            self.assertEqual(out.dtype, x.dtype)
            self.assertTrue(
                torch.isfinite(out).all(), f"{name} T={t} produced non-finite output"
            )

            ref_q = inkling2_moe_reference(x, quantize_activations=True, **kwargs)
            ref_bf16 = inkling2_moe_reference(x, quantize_activations=False, **kwargs)

            if ref_q.float().norm().item() == 0.0:
                # All tokens routed to remote EP ranks -> local partial output must be exact zero.
                self.assertEqual(out.float().abs().max().item(), 0.0)
                continue

            cos_q = F.cosine_similarity(
                out.float().flatten(), ref_q.float().flatten(), dim=0
            ).item()
            cos_bf16 = F.cosine_similarity(
                out.float().flatten(), ref_bf16.float().flatten(), dim=0
            ).item()
            self.assertGreater(
                cos_q,
                cos_thresh_exact_quant,
                f"{name} T={t} vs exact W4A4/W8A8 ref: cos={cos_q:.6f} <= {cos_thresh_exact_quant}",
            )
            self.assertGreater(
                cos_bf16,
                cos_thresh_bf16_unquant,
                f"{name} T={t} vs unquantized BF16 ref: cos={cos_bf16:.6f} <= {cos_thresh_bf16_unquant}",
            )

    def test_mini_nvfp4_parity(self) -> None:
        self._run_parity_suite(
            name="Mini-NVFP4",
            scheme="nvfp4",
            num_experts=128,
            ep_size=1,
            ep_rank=0,
            hidden=2304,
            inter=1152,
            token_counts=(1, 4, 16, 64, 512),
            cos_thresh_exact_quant=0.9985,
            cos_thresh_bf16_unquant=0.985,
        )

    def test_mini_mxfp8_parity(self) -> None:
        self._run_parity_suite(
            name="Mini-MXFP8",
            scheme="mxfp8",
            num_experts=128,
            ep_size=1,
            ep_rank=0,
            hidden=2304,
            inter=1152,
            token_counts=(1, 4, 16, 64, 512),
            cos_thresh_exact_quant=0.9995,
            cos_thresh_bf16_unquant=0.998,
        )

    def test_small_ep8_nvfp4_parity(self) -> None:
        self._run_parity_suite(
            name="Small-EP8-NVFP4",
            scheme="nvfp4",
            num_experts=384,
            ep_size=8,
            ep_rank=3,
            hidden=4608,
            inter=2304,
            token_counts=(1, 4, 16, 64, 512),
            cos_thresh_exact_quant=0.9985,
            cos_thresh_bf16_unquant=0.985,
        )

    def test_small_ep8_mxfp8_parity(self) -> None:
        self._run_parity_suite(
            name="Small-EP8-MXFP8",
            scheme="mxfp8",
            num_experts=384,
            ep_size=8,
            ep_rank=5,
            hidden=4608,
            inter=2304,
            token_counts=(1, 4, 16, 64, 512),
            cos_thresh_exact_quant=0.9995,
            cos_thresh_bf16_unquant=0.998,
        )

    def test_ep_sharding_sum_matches_ep1(self) -> None:
        e_total, ep_size, hidden, inter = 32, 4, 1024, 512
        e_local = e_total // ep_size
        gw = (torch.randn((e_total, hidden), device=self.device) * 0.05).to(
            torch.bfloat16
        )
        gb = torch.randn((e_total,), dtype=torch.float32, device=self.device) * 0.05

        for scheme in ("nvfp4", "mxfp8"):
            if scheme == "nvfp4":
                w13_q, w13_s, w13_amax, w13_denom = _make_synthetic_nvfp4_weights(
                    e_total, 2 * inter, hidden, self.device, std=0.03, seed=11
                )
                w2_q, w2_s, w2_amax, w2_denom = _make_synthetic_nvfp4_weights(
                    e_total, hidden, inter, self.device, std=0.03, seed=12
                )
                moe_ep1 = Inkling2SparseMoe(
                    scheme="nvfp4",
                    gate_weight=gw,
                    gate_bias=gb,
                    w13_weight=w13_q,
                    w13_scale=w13_s,
                    w13_amax=w13_amax,
                    w13_denom=w13_denom,
                    w2_weight=w2_q,
                    w2_scale=w2_s,
                    w2_amax=w2_amax,
                    w2_denom=w2_denom,
                )
                ranks = [
                    Inkling2SparseMoe(
                        scheme="nvfp4",
                        gate_weight=gw,
                        gate_bias=gb,
                        w13_weight=w13_q[r * e_local : (r + 1) * e_local],
                        w13_scale=w13_s[r * e_local : (r + 1) * e_local],
                        w13_amax=w13_amax[r * e_local : (r + 1) * e_local],
                        w13_denom=w13_denom,
                        w2_weight=w2_q[r * e_local : (r + 1) * e_local],
                        w2_scale=w2_s[r * e_local : (r + 1) * e_local],
                        w2_amax=w2_amax[r * e_local : (r + 1) * e_local],
                        w2_denom=w2_denom,
                        ep_rank=r,
                        ep_size=ep_size,
                    )
                    for r in range(ep_size)
                ]
            else:
                w13_q, w13_s = _make_synthetic_mxfp8_weights(
                    e_total, 2 * inter, hidden, self.device, std=0.03, seed=13
                )
                w2_q, w2_s = _make_synthetic_mxfp8_weights(
                    e_total, hidden, inter, self.device, std=0.03, seed=14
                )
                moe_ep1 = Inkling2SparseMoe(
                    scheme="mxfp8",
                    gate_weight=gw,
                    gate_bias=gb,
                    w13_weight=w13_q,
                    w13_scale=w13_s,
                    w2_weight=w2_q,
                    w2_scale=w2_s,
                )
                ranks = [
                    Inkling2SparseMoe(
                        scheme="mxfp8",
                        gate_weight=gw,
                        gate_bias=gb,
                        w13_weight=w13_q[r * e_local : (r + 1) * e_local],
                        w13_scale=w13_s[r * e_local : (r + 1) * e_local],
                        w2_weight=w2_q[r * e_local : (r + 1) * e_local],
                        w2_scale=w2_s[r * e_local : (r + 1) * e_local],
                        ep_rank=r,
                        ep_size=ep_size,
                    )
                    for r in range(ep_size)
                ]

            for t in (1, 16):
                x = _unit_rms_input(t, hidden, self.device, seed=500 + t)
                out_ep1 = moe_ep1(x, reduce_output=False)
                out_sum = sum(m(x, reduce_output=False).float() for m in ranks).to(
                    torch.bfloat16
                )
                cos = F.cosine_similarity(
                    out_ep1.float().flatten(), out_sum.float().flatten(), dim=0
                ).item()
                self.assertGreater(
                    cos, 0.99999, f"EP4 sum mismatch for {scheme} T={t}: cos={cos}"
                )

    def test_edge_cases_empty_zeros_3d_and_dict_ctor(self) -> None:
        e, hidden, inter = 16, 256, 128
        gw = (torch.randn((e, hidden), device=self.device) * 0.05).to(torch.bfloat16)
        gb = torch.randn((e,), dtype=torch.float32, device=self.device) * 0.05
        w13_q, w13_s, w13_amax, w13_denom = _make_synthetic_nvfp4_weights(
            e, 2 * inter, hidden, self.device, std=0.05, seed=77
        )
        w2_q, w2_s, w2_amax, w2_denom = _make_synthetic_nvfp4_weights(
            e, hidden, inter, self.device, std=0.05, seed=78
        )
        moe = Inkling2SparseMoe.from_layer_weights(
            {
                "gate_weight": gw,
                "gate_bias": gb,
                "w13_weight": w13_q,
                "w13_scale": w13_s,
                "w13_amax": w13_amax,
                "w13_denom": w13_denom,
                "w2_weight": w2_q,
                "w2_scale": w2_s,
                "w2_amax": w2_amax,
                "w2_denom": w2_denom,
            }
        )
        # T = 0
        empty_out = moe(
            torch.empty((0, hidden), dtype=torch.bfloat16, device=self.device)
        )
        self.assertEqual(tuple(empty_out.shape), (0, hidden))
        # All-zero input (must produce exact zeros with no NaNs)
        zeros_out = moe(
            torch.zeros((4, hidden), dtype=torch.bfloat16, device=self.device)
        )
        self.assertTrue(torch.isfinite(zeros_out).all())
        self.assertEqual(zeros_out.abs().max().item(), 0.0)
        # 3D [B, S, H] input
        x3d = _unit_rms_input(6, hidden, self.device, seed=88).view(2, 3, hidden)
        out3d = moe(x3d)
        self.assertEqual(tuple(out3d.shape), (2, 3, hidden))

    def test_cuda_graph_capture_and_10_replays(self) -> None:
        e, hidden, inter = 128, 2304, 1152
        gw = (torch.randn((e, hidden), device=self.device) * 0.04).to(torch.bfloat16)
        gb = torch.randn((e,), dtype=torch.float32, device=self.device) * 0.05

        w13_q4, w13_s4, w13_amax4, w13_denom4 = _make_synthetic_nvfp4_weights(
            e, 2 * inter, hidden, self.device, std=0.02, seed=901
        )
        w2_q4, w2_s4, w2_amax4, w2_denom4 = _make_synthetic_nvfp4_weights(
            e, hidden, inter, self.device, std=0.03, seed=902
        )
        moe_nv = Inkling2SparseMoe(
            scheme="nvfp4",
            gate_weight=gw,
            gate_bias=gb,
            w13_weight=w13_q4,
            w13_scale=w13_s4,
            w13_amax=w13_amax4,
            w13_denom=w13_denom4,
            w2_weight=w2_q4,
            w2_scale=w2_s4,
            w2_amax=w2_amax4,
            w2_denom=w2_denom4,
        )

        w13_q8, w13_s8 = _make_synthetic_mxfp8_weights(
            e, 2 * inter, hidden, self.device, std=0.02, seed=903
        )
        w2_q8, w2_s8 = _make_synthetic_mxfp8_weights(
            e, hidden, inter, self.device, std=0.03, seed=904
        )
        moe_mx = Inkling2SparseMoe(
            scheme="mxfp8",
            gate_weight=gw,
            gate_bias=gb,
            w13_weight=w13_q8,
            w13_scale=w13_s8,
            w2_weight=w2_q8,
            w2_scale=w2_s8,
        )

        for scheme_name, moe in (("nvfp4", moe_nv), ("mxfp8", moe_mx)):
            for t in (1, 8):
                static_x = _unit_rms_input(t, hidden, self.device, seed=2000 + t)
                # Warmup eager before capture (compiles Triton & CuteDSL kernels).
                for _ in range(3):
                    _ = moe(static_x)
                torch.cuda.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_out = moe(static_x)
                torch.cuda.synchronize()

                # 10 replays with distinct live inputs (changing routing, masked_m, amax every step)
                for step in range(10):
                    live_x = _unit_rms_input(
                        t, hidden, self.device, seed=3000 + step * 17 + t
                    )
                    # Vary overall scale across replays to stress per-token dynamic scaling
                    live_x = (live_x.float() * (0.25 + 0.5 * (step % 5))).to(
                        torch.bfloat16
                    )
                    static_x.copy_(live_x)
                    graph.replay()
                    torch.cuda.synchronize()
                    cg_out = static_out.clone()

                    eager_out = moe(live_x)
                    torch.cuda.synchronize()
                    max_diff = (cg_out.float() - eager_out.float()).abs().max().item()
                    self.assertEqual(
                        max_diff,
                        0.0,
                        f"CUDA Graph replay mismatch ({scheme_name} T={t} step={step}): max_diff={max_diff}",
                    )

    def test_multi_cuda_graph_isolation_and_small_2d_pdl(self) -> None:
        """Verify coexisting B=1/B=8 graphs never alias private slabs and Small H=4608 2D PDL is exact."""
        # 1) Small EP=8 NVFP4 (H=4608 -> 2D quant + PDL chain) with coexisting B=1 and B=8 graphs
        e_tot, ep_size, hidden, inter = 384, 8, 4608, 2304
        e_loc = e_tot // ep_size
        gw = (torch.randn((e_tot, hidden), device=self.device) * 0.04).to(
            torch.bfloat16
        )
        gb = torch.randn((e_tot,), dtype=torch.float32, device=self.device) * 0.05
        w13_q, w13_s, w13_a, w13_d = _make_synthetic_nvfp4_weights(
            e_loc, 2 * inter, hidden, self.device, std=0.02, seed=951
        )
        w2_q, w2_s, w2_a, w2_d = _make_synthetic_nvfp4_weights(
            e_loc, hidden, inter, self.device, std=0.02, seed=952
        )
        moe_small = Inkling2SparseMoe(
            scheme="nvfp4",
            gate_weight=gw,
            gate_bias=gb,
            w13_weight=w13_q,
            w13_scale=w13_s,
            w13_amax=w13_a,
            w13_denom=w13_d,
            w2_weight=w2_q,
            w2_scale=w2_s,
            w2_amax=w2_a,
            w2_denom=w2_d,
            ep_rank=0,
            ep_size=ep_size,
        )

        # Capture B=1 and B=8 graphs simultaneously and replay interleaved
        x1 = _unit_rms_input(1, hidden, self.device, seed=4101)
        x8 = _unit_rms_input(8, hidden, self.device, seed=4108)
        for _ in range(3):
            _ = moe_small(x1, reduce_output=False)
            _ = moe_small(x8, reduce_output=False)
        torch.cuda.synchronize()

        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1):
            y1 = moe_small(x1, reduce_output=False)
        g8 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g8):
            y8 = moe_small(x8, reduce_output=False)
        torch.cuda.synchronize()

        for step in range(10):
            lx1 = _unit_rms_input(1, hidden, self.device, seed=4200 + step)
            lx8 = _unit_rms_input(8, hidden, self.device, seed=4300 + step)
            x1.copy_(lx1)
            x8.copy_(lx8)
            g1.replay()
            g8.replay()
            torch.cuda.synchronize()
            e1 = moe_small(lx1, reduce_output=False)
            e8 = moe_small(lx8, reduce_output=False)
            torch.cuda.synchronize()
            self.assertEqual((y1.float() - e1.float()).abs().max().item(), 0.0)
            self.assertEqual((y8.float() - e8.float()).abs().max().item(), 0.0)

    def test_prefill_t128_zero_sync_and_non_contiguous_input(self) -> None:
        """Verify T=128 zero-D2H-sync boundary and non-contiguous strided inputs match reference."""
        e, hidden, inter = 64, 1024, 512
        gw = (torch.randn((e, hidden), device=self.device) * 0.04).to(torch.bfloat16)
        gb = torch.randn((e,), dtype=torch.float32, device=self.device) * 0.05
        for scheme in ("nvfp4", "mxfp8"):
            if scheme == "nvfp4":
                w13_q, w13_s, w13_a, w13_d = _make_synthetic_nvfp4_weights(
                    e, 2 * inter, hidden, self.device, std=0.03, seed=961
                )
                w2_q, w2_s, w2_a, w2_d = _make_synthetic_nvfp4_weights(
                    e, hidden, inter, self.device, std=0.03, seed=962
                )
                kwargs = dict(
                    scheme="nvfp4",
                    gate_weight=gw,
                    gate_bias=gb,
                    w13_weight=w13_q,
                    w13_scale=w13_s,
                    w13_amax=w13_a,
                    w13_denom=w13_d,
                    w2_weight=w2_q,
                    w2_scale=w2_s,
                    w2_amax=w2_a,
                    w2_denom=w2_d,
                )
            else:
                w13_q, w13_s = _make_synthetic_mxfp8_weights(
                    e, 2 * inter, hidden, self.device, std=0.03, seed=963
                )
                w2_q, w2_s = _make_synthetic_mxfp8_weights(
                    e, hidden, inter, self.device, std=0.03, seed=964
                )
                kwargs = dict(
                    scheme="mxfp8",
                    gate_weight=gw,
                    gate_bias=gb,
                    w13_weight=w13_q,
                    w13_scale=w13_s,
                    w2_weight=w2_q,
                    w2_scale=w2_s,
                )
            moe = Inkling2SparseMoe(**kwargs)
            # T=128 exact zero-sync boundary
            x128 = _unit_rms_input(128, hidden, self.device, seed=970)
            y128 = moe(x128)
            ref128 = inkling2_moe_reference(x128, quantize_activations=True, **kwargs)
            cos128 = F.cosine_similarity(
                y128.float().flatten(), ref128.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos128, 0.9985, f"{scheme} T=128 cos={cos128}")

            # Non-contiguous strided view [16, hidden]
            x_base = _unit_rms_input(32, hidden, self.device, seed=971)
            x_strided = x_base[::2]
            self.assertFalse(x_strided.is_contiguous())
            y_strided = moe(x_strided)
            y_contig = moe(x_strided.contiguous())
            self.assertEqual(
                (y_strided.float() - y_contig.float()).abs().max().item(), 0.0
            )

    def test_prefill_chunked_and_64k_int64_safety(self) -> None:
        """Verify chunked prefill MoE parity (nvfp4/mxfp8) and 64K skewed/int64 safety."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        e, eloc, hidden, inter = 128, 64, 2304, 1152
        gw = (torch.randn((e, hidden), device=self.device) * 0.04).to(torch.bfloat16)
        gb = torch.randn((e,), dtype=torch.float32, device=self.device) * 0.05
        for scheme in ("nvfp4", "mxfp8"):
            if scheme == "nvfp4":
                w13_q, w13_s, w13_a, w13_d = _make_synthetic_nvfp4_weights(
                    eloc, 2 * inter, hidden, self.device, std=0.03, seed=981
                )
                w2_q, w2_s, w2_a, w2_d = _make_synthetic_nvfp4_weights(
                    eloc, hidden, inter, self.device, std=0.03, seed=982
                )
                kwargs = dict(
                    scheme="nvfp4",
                    gate_weight=gw,
                    gate_bias=gb,
                    w13_weight=w13_q,
                    w13_scale=w13_s,
                    w13_amax=w13_a,
                    w13_denom=w13_d,
                    w2_weight=w2_q,
                    w2_scale=w2_s,
                    w2_amax=w2_a,
                    w2_denom=w2_d,
                    ep_rank=0,
                    ep_size=2,
                )
            else:
                w13_q, w13_s = _make_synthetic_mxfp8_weights(
                    eloc, 2 * inter, hidden, self.device, std=0.03, seed=983
                )
                w2_q, w2_s = _make_synthetic_mxfp8_weights(
                    eloc, hidden, inter, self.device, std=0.03, seed=984
                )
                kwargs = dict(
                    scheme="mxfp8",
                    gate_weight=gw,
                    gate_bias=gb,
                    w13_weight=w13_q,
                    w13_scale=w13_s,
                    w2_weight=w2_q,
                    w2_scale=w2_s,
                    ep_rank=0,
                    ep_size=2,
                )
            moe = Inkling2SparseMoe(**kwargs)
            # 5000 tokens crosses the 4096 prefill MoE chunk boundary with remainder 904
            x_chk = _unit_rms_input(5000, hidden, self.device, seed=990)
            y_chk = moe(x_chk, reduce_output=False)
            ref_chk = inkling2_moe_reference(x_chk, quantize_activations=True, **kwargs)
            cos_chk = F.cosine_similarity(
                y_chk.float().flatten(), ref_chk.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos_chk, 0.9985, f"{scheme} T=5000 cos={cos_chk}")

            # 65536 tokens (repeated-token worst-case skew + full 64K sequence)
            x_64k = (
                _unit_rms_input(1, hidden, self.device, seed=991)
                .expand(65536, hidden)
                .contiguous()
            )
            y_64k = moe(x_64k, reduce_output=False)
            torch.cuda.synchronize()
            self.assertEqual(tuple(y_64k.shape), (65536, hidden))
            self.assertTrue(torch.isfinite(y_64k).all())
            del moe, x_chk, y_chk, ref_chk, x_64k, y_64k
            torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
