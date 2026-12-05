# SPDX-License-Identifier: Apache-2.0
"""Unit tests for fused_router_topk_and_pack_k3 parity, guards, and CUDA Graph replay."""

import unittest

import torch

from rtp_llm.models_py.triton_kernels.moe.k3_mega_moe_input_pack import (
    fused_pack_k3_mega_moe_inputs,
    fused_router_topk_and_pack_k3,
    warmup_fused_router_topk_and_pack_k3,
)
from rtp_llm.models_py.triton_kernels.moe.sigmoid_topk import sigmoid_topk


class K3FusedRouterPackTest(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA GPU")
        torch.manual_seed(2026)

    def _check_parity(
        self,
        m: int,
        n_exp: int,
        n_lat: int,
        top_k: int,
        *,
        valid_mask: torch.Tensor | None = None,
        renormalize: bool = True,
        scaling_factor: float = 2.5,
        inject_edge_logits: bool = False,
    ):
        dev = torch.device("cuda")
        logits = torch.randn((m, n_exp), dtype=torch.float32, device=dev)
        if inject_edge_logits:
            logits[:, ::7] = float("nan")
            logits[:, 1::11] = float("inf")
            logits[:, 2:6] = 0.25  # tie-break on smallest expert ID
        routed_fp32 = torch.randn((m, n_lat), dtype=torch.float32, device=dev) * 2.0
        if inject_edge_logits:
            routed_fp32[:, 0] = float("nan")
            routed_fp32[:, 1] = float("inf")
        combined = torch.cat((logits, routed_fp32), dim=1).contiguous()
        bias = torch.randn((n_exp,), dtype=torch.float32, device=dev) * 0.1
        shared_in = torch.randn((m, 2 * n_lat), dtype=torch.bfloat16, device=dev)

        # Reference path: sigmoid_topk + BF16 down output + fused_pack_k3_mega_moe_inputs
        ref_w_in = torch.empty((m, top_k), dtype=torch.float32, device=dev)
        ref_i_in = torch.empty((m, top_k), dtype=torch.int32, device=dev)
        sigmoid_topk(logits, bias, ref_w_in, ref_i_in, renormalize, scaling_factor)

        ref_fp8 = torch.empty((m, n_lat), dtype=torch.float8_e4m3fn, device=dev)
        ref_sf = torch.empty((m, n_lat // 128), dtype=torch.int32, device=dev)
        ref_idx = torch.empty((m, top_k), dtype=torch.int64, device=dev)
        ref_w = torch.empty((m, top_k), dtype=torch.float32, device=dev)
        ref_sh = torch.empty((m, 2 * n_lat), dtype=torch.bfloat16, device=dev)
        fused_pack_k3_mega_moe_inputs(
            routed_fp32.to(torch.bfloat16),
            ref_w_in,
            ref_i_in,
            ref_fp8,
            ref_sf,
            ref_idx,
            ref_w,
            shared_input=shared_in,
            shared_out=ref_sh,
            valid_mask=valid_mask,
        )

        # Fused path
        out_fp8 = torch.empty_like(ref_fp8)
        out_sf = torch.empty_like(ref_sf)
        out_idx = torch.empty_like(ref_idx)
        out_w = torch.empty_like(ref_w)
        out_sh = torch.empty_like(ref_sh)
        fused_router_topk_and_pack_k3(
            combined,
            bias,
            shared_in,
            out_fp8,
            out_sf,
            out_idx,
            out_w,
            out_sh,
            renormalize=renormalize,
            scaling_factor=scaling_factor,
            valid_mask=valid_mask,
        )
        torch.testing.assert_close(out_fp8.view(torch.uint8), ref_fp8.view(torch.uint8), atol=0, rtol=0)
        torch.testing.assert_close(out_sf, ref_sf, atol=0, rtol=0)
        torch.testing.assert_close(out_idx, ref_idx, atol=0, rtol=0)
        torch.testing.assert_close(out_w, ref_w, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(out_sh, ref_sh, atol=0, rtol=0)

    def test_k31_shapes_and_masks_match_reference(self):
        dev = torch.device("cuda")
        for m in (1, 4, 16, 32, 48, 64, 128):
            for mask_kind in ("none", "mixed", "all_false"):
                with self.subTest(m=m, mask=mask_kind):
                    if mask_kind == "none":
                        mask = None
                    elif mask_kind == "all_false":
                        mask = torch.zeros((m,), dtype=torch.bool, device=dev)
                    else:
                        mask = (torch.arange(m, device=dev) % 2) == 0
                    self._check_parity(
                        m,
                        896,
                        3584,
                        16,
                        valid_mask=mask,
                        inject_edge_logits=(m == 16),
                    )

    def test_non_power_of_two_topk(self):
        self._check_parity(8, 128, 256, 6, renormalize=False, scaling_factor=1.5)

    def test_validation_guards(self):
        dev = torch.device("cuda")
        m, n_exp, n_lat, top_k = 4, 64, 256, 4
        combined = torch.zeros((m, n_exp + n_lat), dtype=torch.float32, device=dev)
        bias = torch.zeros((n_exp,), dtype=torch.float32, device=dev)
        bad_shared = torch.zeros((m, n_lat), dtype=torch.bfloat16, device=dev)
        out_fp8 = torch.empty((m, n_lat), dtype=torch.float8_e4m3fn, device=dev)
        out_sf = torch.empty((m, n_lat // 128), dtype=torch.int32, device=dev)
        out_idx = torch.empty((m, top_k), dtype=torch.int64, device=dev)
        out_w = torch.empty((m, top_k), dtype=torch.float32, device=dev)
        shared_out = torch.empty((m, 2 * n_lat), dtype=torch.bfloat16, device=dev)
        with self.assertRaisesRegex(ValueError, "fused shared input/output"):
            fused_router_topk_and_pack_k3(
                combined, bias, bad_shared, out_fp8, out_sf, out_idx, out_w, shared_out
            )
        with self.assertRaisesRegex(ValueError, "combined width"):
            fused_router_topk_and_pack_k3(
                combined[:, :-1].contiguous(),
                bias,
                torch.zeros((m, 2 * n_lat), dtype=torch.bfloat16, device=dev),
                out_fp8,
                out_sf,
                out_idx,
                out_w,
                shared_out,
            )

    def test_warmup_and_cuda_graph_capture_both_masks(self):
        dev = torch.device("cuda")
        m, n_exp, n_lat, top_k = 8, 896, 3584, 16
        warmup_fused_router_topk_and_pack_k3(
            n_exp, n_lat, top_k, dev, renormalize=True, scaling_factor=1.0
        )
        combined = torch.randn((m, n_exp + n_lat), dtype=torch.float32, device=dev)
        bias = torch.randn((n_exp,), dtype=torch.float32, device=dev) * 0.1
        shared_in = torch.randn((m, 2 * n_lat), dtype=torch.bfloat16, device=dev)
        out_fp8 = torch.empty((m, n_lat), dtype=torch.float8_e4m3fn, device=dev)
        out_sf = torch.empty((m, n_lat // 128), dtype=torch.int32, device=dev)
        out_idx = torch.empty((m, top_k), dtype=torch.int64, device=dev)
        out_w = torch.empty((m, top_k), dtype=torch.float32, device=dev)
        shared_out = torch.empty((m, 2 * n_lat), dtype=torch.bfloat16, device=dev)
        mask = torch.tensor([True, False] * (m // 2), dtype=torch.bool, device=dev)

        for cur_mask in (None, mask):
            g = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                fused_router_topk_and_pack_k3(
                    combined,
                    bias,
                    shared_in,
                    out_fp8,
                    out_sf,
                    out_idx,
                    out_w,
                    shared_out,
                    renormalize=True,
                    scaling_factor=1.0,
                    valid_mask=cur_mask,
                )
            g.replay()
            torch.cuda.synchronize()
            if cur_mask is not None:
                self.assertTrue((out_idx[1::2] == -1).all().item())
                self.assertTrue((out_w[1::2] == 0.0).all().item())
                self.assertTrue((shared_out[1::2] == 0).all().item())



    def test_cuda_heavy_ties_and_extreme_logits(self):
        from rtp_llm.models_py.triton_kernels.moe.k3_mega_moe_input_pack import (
            _fused_router_topk_and_pack_k3_kernel,
        )

        dev = torch.device("cuda")
        m, n_exp, n_lat, top_k = 16, 896, 3584, 16
        for name, make_case in (
            (
                "all_zero_heavy_ties",
                lambda: (
                    torch.zeros((m, n_exp + n_lat), dtype=torch.float32, device=dev),
                    torch.zeros((n_exp,), dtype=torch.float32, device=dev),
                ),
            ),
            (
                "extreme_finite_and_signed_zero",
                lambda: (
                    torch.tensor(
                        [
                            [
                                (-1e20 if j % 5 == 0 else (1e20 if j % 7 == 0 else (-0.0 if j % 3 == 0 else 0.0)))
                                if j < n_exp
                                else (float(j % 17) - 8.0)
                                for j in range(n_exp + n_lat)
                            ]
                            for _ in range(m)
                        ],
                        dtype=torch.float32,
                        device=dev,
                    ),
                    torch.zeros((n_exp,), dtype=torch.float32, device=dev),
                ),
            ),
        ):
            combined, bias = make_case()
            shared_in = torch.randn((m, 2 * n_lat), dtype=torch.bfloat16, device=dev)
            out_fp8 = torch.empty((m, n_lat), dtype=torch.float8_e4m3fn, device=dev)
            out_sf = torch.empty((m, n_lat // 128), dtype=torch.int32, device=dev)
            out_idx = torch.empty((m, top_k), dtype=torch.int64, device=dev)
            out_w = torch.empty((m, top_k), dtype=torch.float32, device=dev)
            shared_out = torch.empty((m, 2 * n_lat), dtype=torch.bfloat16, device=dev)

            t_fp8 = torch.empty_like(out_fp8)
            t_sf = torch.empty_like(out_sf)
            t_idx = torch.empty_like(out_idx)
            t_w = torch.empty_like(out_w)
            t_sh = torch.empty_like(shared_out)

            grid = (m + (n_lat // 128),)
            _fused_router_topk_and_pack_k3_kernel[grid](
                combined,
                bias,
                shared_in,
                t_fp8,
                t_sf,
                t_w,
                t_idx,
                t_sh,
                combined,
                m,
                combined.stride(0),
                shared_in.stride(0),
                t_fp8.stride(0),
                t_sf.stride(0),
                t_sh.stride(0),
                t_w.stride(0),
                t_idx.stride(0),
                N_EXP=n_exp,
                N_LAT=n_lat,
                TOP_K=top_k,
                TOP_K_BLOCK=16,
                EXPERT_BLOCK=1024,
                RENORMALIZE=True,
                SCALING_FACTOR=2.5,
                HAS_VALID_MASK=False,
                BLOCK_M=16,
                num_warps=4,
            )
            fused_router_topk_and_pack_k3(
                combined,
                bias,
                shared_in,
                out_fp8,
                out_sf,
                out_idx,
                out_w,
                shared_out,
                renormalize=True,
                scaling_factor=2.5,
                valid_mask=None,
            )
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out_idx, t_idx), f"{name}: idx mismatch")
            torch.testing.assert_close(out_w, t_w, atol=1e-6, rtol=1e-6)
            self.assertTrue(torch.equal(out_sf, t_sf), f"{name}: sf mismatch")
            self.assertTrue(
                torch.equal(out_fp8.view(torch.uint8), t_fp8.view(torch.uint8)),
                f"{name}: fp8 mismatch",
            )
            self.assertTrue(torch.equal(shared_out, t_sh), f"{name}: shared_out mismatch")

    def test_z_cuda_pdl_vs_triton_benchmark(self):
        import statistics

        from rtp_llm.models_py.triton_kernels.moe.k3_mega_moe_input_pack import (
            _fused_router_topk_and_pack_k3_kernel,
        )
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        dev = torch.device("cuda")
        props = torch.cuda.get_device_properties(dev)
        print(
            f"GPU_INFO name={props.name} cc=({props.major}, {props.minor}) sms={props.multi_processor_count}",
            flush=True,
        )
        self.assertTrue(hasattr(rtp_llm_ops, "fused_router_topk_and_pack"))

        for m in (8, 16, 32, 48, 64, 128):
            n_exp, n_lat, top_k = 896, 3584, 16
            combined = torch.randn((m, n_exp + n_lat), dtype=torch.float32, device=dev)
            bias = torch.randn((n_exp,), dtype=torch.float32, device=dev) * 0.1
            shared_in = torch.randn((m, 2 * n_lat), dtype=torch.bfloat16, device=dev)
            out_fp8 = torch.empty((m, n_lat), dtype=torch.float8_e4m3fn, device=dev)
            out_sf = torch.empty((m, n_lat // 128), dtype=torch.int32, device=dev)
            out_idx = torch.empty((m, top_k), dtype=torch.int64, device=dev)
            out_w = torch.empty((m, top_k), dtype=torch.float32, device=dev)
            shared_out = torch.empty((m, 2 * n_lat), dtype=torch.bfloat16, device=dev)

            t_fp8 = torch.empty_like(out_fp8)
            t_sf = torch.empty_like(out_sf)
            t_idx = torch.empty_like(out_idx)
            t_w = torch.empty_like(out_w)
            t_sh = torch.empty_like(shared_out)

            block_m = 2
            m_blks = (m + block_m - 1) // block_m
            grid = (m + m_blks * (n_lat // 128),)

            def run_triton():
                _fused_router_topk_and_pack_k3_kernel[grid](
                    combined,
                    bias,
                    shared_in,
                    t_fp8,
                    t_sf,
                    t_w,
                    t_idx,
                    t_sh,
                    combined,
                    m,
                    combined.stride(0),
                    shared_in.stride(0),
                    t_fp8.stride(0),
                    t_sf.stride(0),
                    t_sh.stride(0),
                    t_w.stride(0),
                    t_idx.stride(0),
                    N_EXP=n_exp,
                    N_LAT=n_lat,
                    TOP_K=top_k,
                    TOP_K_BLOCK=16,
                    EXPERT_BLOCK=1024,
                    RENORMALIZE=True,
                    SCALING_FACTOR=2.5,
                    HAS_VALID_MASK=False,
                    BLOCK_M=block_m,
                    num_warps=4,
                )

            def run_cuda():
                fused_router_topk_and_pack_k3(
                    combined,
                    bias,
                    shared_in,
                    out_fp8,
                    out_sf,
                    out_idx,
                    out_w,
                    shared_out,
                    renormalize=True,
                    scaling_factor=2.5,
                    valid_mask=None,
                )

            run_triton()
            run_cuda()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out_idx, t_idx), f"m={m} idx mismatch")
            torch.testing.assert_close(out_w, t_w, atol=1e-6, rtol=1e-6)
            self.assertTrue(torch.equal(out_sf, t_sf), f"m={m} sf mismatch")
            self.assertTrue(
                torch.equal(out_fp8.view(torch.uint8), t_fp8.view(torch.uint8)),
                f"m={m} fp8 mismatch",
            )
            self.assertTrue(torch.equal(shared_out, t_sh), f"m={m} shared_out mismatch")

            def bench(fn, reps=32, iters=30):
                for _ in range(4):
                    fn()
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for _ in range(reps):
                        fn()
                for _ in range(6):
                    g.replay()
                torch.cuda.synchronize()
                ts = []
                for _ in range(iters):
                    s = torch.cuda.Event(enable_timing=True)
                    e = torch.cuda.Event(enable_timing=True)
                    s.record()
                    g.replay()
                    e.record()
                    e.synchronize()
                    ts.append(s.elapsed_time(e) * 1000.0 / reps)
                return statistics.median(ts)

            def run_cuda_nopdl():
                rtp_llm_ops.fused_router_topk_and_pack(
                    combined,
                    bias,
                    shared_in,
                    out_fp8,
                    out_sf,
                    out_idx,
                    out_w,
                    shared_out,
                    None,
                    True,
                    2.5,
                    False,
                )

            us_t = bench(run_triton)
            us_c = bench(run_cuda)
            us_c_np = bench(run_cuda_nopdl)
            print(
                f"BENCH ROUTER_PACK_M{m} (896,3584,16): triton={us_t:.2f}us | "
                f"cuda_pdl={us_c:.2f}us ({us_t/us_c:.2f}x) | cuda_nopdl={us_c_np:.2f}us ({us_t/us_c_np:.2f}x)",
                flush=True,
            )

if __name__ == "__main__":
    unittest.main()
