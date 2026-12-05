# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM100/SM103 CuTeDSL split-K BF16->FP32 GEMM."""

import unittest

import torch

from rtp_llm.models_py.kernels.cuda.dense_bf16_gemm_sm100_splitk import (
    can_run_splitk_bf16,
    can_run_splitk_fp32,
    prepare_splitk_bf16_mm,
    prepare_splitk_bf16_mm_fp32,
    run_splitk_bf16_mm,
    run_splitk_bf16_mm_fp32,
    warmup_splitk_fp32_for_weight,
)


class DenseBf16GemmSm100SplitKTest(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("Requires SM100/SM103 Blackwell GPU")
        torch.manual_seed(2026)

    def test_row_major_weight_slice_output_and_oob_canary(self):
        # Matches narrow FP32 projections such as DSA head_gate [M, 7168] @ [7168, 96].
        dev = torch.device("cuda")
        k, n = 7168, 96
        weight = (torch.randn((k, n), dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
        runner = prepare_splitk_bf16_mm_fp32(weight, pdl=True)
        self.assertIs(runner, run_splitk_bf16_mm_fp32)
        warmup_splitk_fp32_for_weight(weight, pdl=False)

        for m in (1, 4, 8, 16, 32):
            with self.subTest(m=m):
                x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.1
                ref = torch.mm(x, weight, out_dtype=torch.float32)
                for pdl in (False, True):
                    # 32B-aligned slice inside a larger buffer (like Decode AG packet views).
                    buf = torch.full((m * n + 64,), -123.0, dtype=torch.float32, device=dev)
                    out = buf[8 : 8 + m * n].view(m, n)
                    res = runner(x, weight, out=out, pdl=pdl)
                    self.assertIs(res, out)
                    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
                    self.assertTrue((buf[:8] == -123.0).all().item(), "OOB write before slice")
                    self.assertTrue(
                        (buf[8 + m * n :] == -123.0).all().item(), "OOB write after slice"
                    )

    def test_col_major_wide_weight_and_cuda_graph_replay(self):
        # Matches wide col-major FP32 projections such as fused router+down [M, 7168] @ [7168, 4480].
        dev = torch.device("cuda")
        k, n = 7168, 4480
        weight_row = (torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
        weight = weight_row.t()
        runner = prepare_splitk_bf16_mm_fp32(weight, pdl=True)
        self.assertIs(runner, run_splitk_bf16_mm_fp32)

        for m in (1, 8, 16, 32):
            with self.subTest(m=m):
                x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.1
                ref = torch.mm(x, weight, out_dtype=torch.float32)
                out = runner(x, weight, pdl=True)
                self.assertIsNotNone(out)
                self.assertEqual(out.dtype, torch.float32)
                torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-4)

        # Verify CUDA Graph capture and replay succeed cleanly after prepare_splitk_bf16_mm_fp32.
        m = 16
        x_static = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.1
        out_static = torch.empty((m, n), dtype=torch.float32, device=dev)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            res = runner(x_static, weight, out=out_static, pdl=True)
            self.assertIs(res, out_static)
        x_new = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.1
        x_static.copy_(x_new)
        graph.replay()
        torch.cuda.synchronize()
        ref = torch.mm(x_new, weight, out_dtype=torch.float32)
        torch.testing.assert_close(out_static, ref, atol=2e-4, rtol=2e-4)

    def test_can_run_guards_reject_unsupported_shapes_and_alignment(self):
        dev = torch.device("cuda")
        x = torch.randn((16, 7168), dtype=torch.bfloat16, device=dev)
        w = torch.randn((7168, 96), dtype=torch.bfloat16, device=dev)
        self.assertTrue(can_run_splitk_fp32(x, w))
        # M > _MAX_M (64)
        self.assertFalse(
            can_run_splitk_fp32(
                torch.randn((128, 7168), dtype=torch.bfloat16, device=dev), w
            )
        )
        # Unaligned output slice (offset 4 bytes != 32B)
        bad_out = torch.empty((16 * 96 + 16,), dtype=torch.float32, device=dev)[
            1 : 1 + 16 * 96
        ].view(16, 96)
        self.assertFalse(can_run_splitk_fp32(x, w, out=bad_out))
        # Wrong output dtype
        self.assertFalse(
            can_run_splitk_fp32(
                x, w, out=torch.empty((16, 96), dtype=torch.bfloat16, device=dev)
            )
        )
        # Non-CUDA tensor
        self.assertFalse(can_run_splitk_fp32(x.cpu(), w.cpu()))



    def test_fused_rmsnorm_bf16_gemm_parity_dynamic_range_and_graph(self):
        import torch.nn.functional as F
        from rtp_llm.models_py.modules.base import RMSNorm

        dev = torch.device("cuda")
        eps = 1e-6

        # Test both sk=1 wide shape (N=7168, K=3584) and sk>1 narrow shape (N=512, K=1024).
        for k, n in ((3584, 7168), (1024, 512)):
            w_orig = (torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
            # Wide dynamic range gamma in [1e-2, 20.0]
            gamma = torch.exp(
                torch.empty((k,), dtype=torch.float32, device=dev).uniform_(-4.6, 3.0)
            ).to(torch.bfloat16)
            w_eff = (w_orig.float() * gamma.float().unsqueeze(0)).to(torch.bfloat16).contiguous()
            w_eff_t = w_eff.t()
            norm = RMSNorm(gamma, eps)

            runner = prepare_splitk_bf16_mm(w_eff_t, pdl=True, rms_eps=eps)
            self.assertIs(runner, run_splitk_bf16_mm)

            for m in (1, 4, 8, 12, 16, 24, 32):
                # Deliberately vary per-row magnitude (1e-2 to 100.0) so any wrong row->inv_rms
                # coordinate mapping immediately produces huge error!
                row_scales = torch.pow(
                    10.0, torch.linspace(-2.0, 2.0, m, device=dev, dtype=torch.float32)
                ).unsqueeze(1)
                x = (torch.randn((m, k), dtype=torch.float32, device=dev) * row_scales).to(
                    torch.bfloat16
                )
                # Inject outliers up to 100.0 in row 0
                x[0, :4] = 100.0

                # Exact FP32 reference of (x * inv_rms) @ W_eff.T
                xf = x.float()
                inv_rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
                ref_exact = ((xf @ w_eff.float().t()) * inv_rms).to(torch.bfloat16)
                # Reference of separate RMSNorm(x, gamma) + F.linear(w_orig)
                ref_sep = F.linear(norm(x), w_orig)

                out = runner(x, w_eff_t, pdl=True, rms_eps=eps)
                self.assertIsNotNone(out)
                self.assertEqual(out.dtype, torch.bfloat16)

                diff_exact = (out.float() - ref_exact.float()).abs()
                rel_exact = diff_exact.norm() / ref_exact.float().norm().clamp_min(1e-8)
                cos_exact = F.cosine_similarity(
                    out.float().reshape(-1), ref_exact.float().reshape(-1), dim=0
                ).item()
                rel_sep = (out.float() - ref_sep.float()).norm() / ref_sep.float().norm().clamp_min(1e-8)
                cos_sep = F.cosine_similarity(
                    out.float().reshape(-1), ref_sep.float().reshape(-1), dim=0
                ).item()
                if m in (1, 12, 16, 32):
                    print(
                        f"FUSED_RMSNORM_PARITY ({m}x{n}x{k}): "
                        f"vs_exact rel={rel_exact:.6f} cos={cos_exact:.8f} | "
                        f"vs_sep_norm rel={rel_sep:.6f} cos={cos_sep:.8f}",
                        flush=True,
                    )
                self.assertGreater(cos_exact, 0.9999)
                self.assertLess(rel_exact, 0.01)
                self.assertGreater(cos_sep, 0.9995)
                self.assertLess(rel_sep, 0.015)

            # CUDA Graph capture & replay with in-place input mutation
            m = 16
            x_static = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.5
            out_static = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            g = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                res = runner(x_static, w_eff_t, out=out_static, pdl=True, rms_eps=eps)
                self.assertIs(res, out_static)
            x_new = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 2.0
            x_static.copy_(x_new)
            g.replay()
            torch.cuda.synchronize()
            ref_g = F.linear(norm(x_new), w_orig)
            cos_g = F.cosine_similarity(
                out_static.float().reshape(-1), ref_g.float().reshape(-1), dim=0
            ).item()
            self.assertGreater(cos_g, 0.9995)

        # Prefill M > 64 must cleanly return False / None
        self.assertFalse(
            can_run_splitk_bf16(
                torch.randn((128, 3584), dtype=torch.bfloat16, device=dev),
                torch.randn((7168, 3584), dtype=torch.bfloat16, device=dev).t(),
                rms_eps=eps,
            )
        )

    def test_z_l2_cold_fused_rmsnorm_up_benchmark(self):
        import statistics
        import torch.nn.functional as F
        from rtp_llm.models_py.modules.base import RMSNorm

        dev = torch.device("cuda")
        props = torch.cuda.get_device_properties(dev)
        print(
            f"GPU_INFO name={props.name} cc=({props.major}, {props.minor}) sms={props.multi_processor_count}",
            flush=True,
        )
        m, k, n = 16, 3584, 7168
        eps = 1e-6
        slots = 7
        xs = [torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.1 for _ in range(slots)]
        ws_nk = [torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.02 for _ in range(slots)]
        ws_kn = [w.t() for w in ws_nk]
        norms = [RMSNorm(torch.ones((k,), dtype=torch.bfloat16, device=dev), eps) for _ in range(slots)]
        outs = [torch.empty((m, n), dtype=torch.bfloat16, device=dev) for _ in range(slots)]
        runner = prepare_splitk_bf16_mm(ws_kn[0], pdl=True, rms_eps=eps)
        self.assertIsNotNone(runner)

        def bench_cold(fns, warmup=4, iters=25):
            for fn in fns:
                fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for fn in fns:
                    fn()
            for _ in range(warmup):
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
                ts.append(s.elapsed_time(e) * 1000.0 / len(fns))
            return statistics.median(ts)

        us_sep = bench_cold([lambda x=x, nm=nm, w=w: F.linear(nm(x), w) for x, nm, w in zip(xs, norms, ws_nk)])
        us_fused = bench_cold(
            [lambda x=x, w=w, o=o: runner(x, w, out=o, pdl=True, rms_eps=eps) for x, w, o in zip(xs, ws_kn, outs)]
        )
        mb = (k * n * 2) / 1e6
        print(
            f"BENCH FUSED_RMSNORM_UP (16x7168x3584, {mb:.2f}MB): "
            f"sep_norm+F.linear={us_sep:.2f}us | fused_splitk={us_fused:.2f}us({mb/us_fused:.2f}TB/s, {us_sep/us_fused:.2f}x)",
            flush=True,
        )



    def test_gamma_fold_decode_prefill_fallback_and_idempotence(self):
        """Verify KimiK3LatentMoE gamma-folding matches reference on Decode (M=16),
        Prefill fallback (M=64, zero gamma^2 hazard), and Resident Weights re-init."""
        import torch.nn.functional as F
        from rtp_llm.models_py.modules.base import RMSNorm

        dev = torch.device("cuda")
        k, n, eps = 3584, 7168, 1e-6
        w_orig = (torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
        gamma = torch.exp(
            torch.empty((k,), dtype=torch.float32, device=dev).uniform_(-2.5, 2.5)
        ).to(torch.bfloat16)
        norm_ref = RMSNorm(gamma.clone(), eps)

        # Simulate KimiK3LatentMoE.__init__ in-place fold + weights dict update
        weights = {"up": w_orig.t(), "norm": gamma.clone()}
        for init_round in range(2):  # Round 1 = initial load, Round 2 = Resident Weights reload
            up_w = weights["up"].t()
            norm_w = weights["norm"]
            w_eff = (up_w.float() * norm_w.float().unsqueeze(0)).to(torch.bfloat16).contiguous()
            ones = torch.ones_like(norm_w)
            weights["up"] = w_eff.t()
            weights["norm"] = ones
            norm_folded = RMSNorm(ones, eps)

            runner = prepare_splitk_bf16_mm(weights["up"], pdl=True, rms_eps=eps)
            self.assertIsNotNone(runner)

            # 1. Decode M=16 fused path
            x16 = torch.randn((16, k), dtype=torch.bfloat16, device=dev) * 0.5
            ref16 = F.linear(norm_ref(x16), w_orig)
            out16 = runner(x16, weights["up"], pdl=True, rms_eps=eps)
            self.assertIsNotNone(out16)
            cos16 = F.cosine_similarity(out16.float().reshape(-1), ref16.float().reshape(-1), dim=0).item()
            self.assertGreater(cos16, 0.9995, f"round={init_round} decode M=16 cos={cos16}")

            # 2. Decode TP4 M=64 fused path
            x64 = torch.randn((64, k), dtype=torch.bfloat16, device=dev) * 0.5
            ref64 = F.linear(norm_ref(x64), w_orig)
            out64 = runner(x64, weights["up"], pdl=True, rms_eps=eps)
            self.assertIsNotNone(out64)
            cos64 = F.cosine_similarity(out64.float().reshape(-1), ref64.float().reshape(-1), dim=0).item()
            self.assertGreater(cos64, 0.9995, f"round={init_round} decode M=64 cos={cos64}")

            # 3. Prefill M=128 fallback path: runner returns None -> norm_folded (ones) + F.linear(w_eff)
            x128 = torch.randn((128, k), dtype=torch.bfloat16, device=dev) * 0.5
            self.assertIsNone(runner(x128, weights["up"], pdl=True, rms_eps=eps))
            ref128 = F.linear(norm_ref(x128), w_orig)
            out128 = F.linear(norm_folded(x128), w_eff)
            cos128 = F.cosine_similarity(out128.float().reshape(-1), ref128.float().reshape(-1), dim=0).item()
            self.assertGreater(cos128, 0.9995, f"round={init_round} prefill M=128 fallback cos={cos128}")
        print("GAMMA_FOLD_DECODE_PREFILL_IDEMPOTENCE: PASS", flush=True)


    def test_phase2_tp4_tp8_rmsnorm_splitk_parity_and_sweep(self):
        import statistics
        import torch.nn.functional as F
        from rtp_llm.models_py.kernels.cuda.dense_bf16_gemm_sm100_splitk import (
            SplitKTactic,
            _SMEM_CAPACITY_BYTES,
            _max_ab_stages_for,
            run_splitk_dense,
            prepare_splitk_bf16_mm_fp32,
        )
        from rtp_llm.models_py.modules.base import RMSNorm

        dev = torch.device("cuda")
        torch.manual_seed(2026)
        k_up, n_up, eps = 3584, 7168, 1e-6
        w_up_nk = (torch.randn((n_up, k_up), dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
        w_up_kn = w_up_nk.t()
        norm_ones = RMSNorm(torch.ones((k_up,), dtype=torch.bfloat16, device=dev), eps)

        # 1. Strict parity across TP4 & TP8 M values (incl. odd/unaligned M) for split_k=1 and split_k=2
        for m in (4, 8, 12, 16, 20, 32, 48, 64):
            x = torch.randn((m, k_up), dtype=torch.bfloat16, device=dev) * 0.5
            ref = F.linear(norm_ones(x), w_up_nk)
            mma_n = 8 if m <= 8 else (16 if m <= 16 else (32 if m <= 32 else 64))
            for sk in (1, 2):
                st = _max_ab_stages_for(SplitKTactic(64, mma_n, sk, 2), _SMEM_CAPACITY_BYTES, has_rmsnorm=True)
                tactic = SplitKTactic(64, mma_n, sk, st)
                out = torch.empty((m, n_up), dtype=torch.bfloat16, device=dev)
                run_splitk_dense(x, w_up_kn, None, out, True, tactic, rms_eps=eps)
                cos = F.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0).item()
                max_abs = (out.float() - ref.float()).abs().max().item()
                self.assertGreater(cos, 0.9999, f"M={m} sk={sk} cos={cos} max_abs={max_abs}")
                self.assertLess(max_abs, 0.05, f"M={m} sk={sk} max_abs={max_abs}")
        print("PHASE2_RMSNORM_SPLITK_PARITY (M=4..64, sk=1,2): PASS", flush=True)

        # 2. L2-cold SM103 tactic sweep for self.up (7168x3584) across M=16 (TP8), 32 (TP4 BS32), 48, 64 (TP4 BS64)
        def bench_cold(fns, warmup=4, iters=25):
            for fn in fns:
                fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for fn in fns:
                    fn()
            for _ in range(warmup):
                g.replay()
            torch.cuda.synchronize()
            ts_list = []
            for _ in range(iters):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                g.replay()
                e.record()
                e.synchronize()
                ts_list.append(s.elapsed_time(e) * 1000.0 / len(fns))
            return statistics.median(ts_list)

        slots = 6
        ws_nk = [(torch.randn((n_up, k_up), dtype=torch.bfloat16, device=dev) * 0.02).contiguous() for _ in range(slots)]
        ws_kn = [w.t() for w in ws_nk]
        norms = [RMSNorm(torch.ones((k_up,), dtype=torch.bfloat16, device=dev), eps) for _ in range(slots)]
        mb_up = (k_up * n_up * 2) / 1e6

        for m in (16, 32, 48, 64):
            xs = [torch.randn((m, k_up), dtype=torch.bfloat16, device=dev) * 0.5 for _ in range(slots)]
            outs = [torch.empty((m, n_up), dtype=torch.bfloat16, device=dev) for _ in range(slots)]
            mma_n = 16 if m <= 16 else (32 if m <= 32 else 64)
            us_sep = bench_cold([lambda x=x, nm=nm, w=w: F.linear(nm(x), w) for x, nm, w in zip(xs, norms, ws_nk)])

            st_sk1 = _max_ab_stages_for(SplitKTactic(64, mma_n, 1, 2), _SMEM_CAPACITY_BYTES, has_rmsnorm=True)
            t_sk1 = SplitKTactic(64, mma_n, 1, st_sk1)
            us_sk1 = bench_cold([lambda x=x, w=w, o=o, t=t_sk1: run_splitk_dense(x, w, None, o, True, t, rms_eps=eps) for x, w, o in zip(xs, ws_kn, outs)])
            us_sk1_nor = bench_cold([lambda x=x, w=w, o=o, t=t_sk1: run_splitk_dense(x, w, None, o, True, t, rms_eps=None) for x, w, o in zip(xs, ws_kn, outs)])

            st_sk2 = _max_ab_stages_for(SplitKTactic(64, mma_n, 2, 2), _SMEM_CAPACITY_BYTES, has_rmsnorm=True)
            t_sk2 = SplitKTactic(64, mma_n, 2, st_sk2)
            us_sk2 = bench_cold([lambda x=x, w=w, o=o, t=t_sk2: run_splitk_dense(x, w, None, o, True, t, rms_eps=eps) for x, w, o in zip(xs, ws_kn, outs)])

            st_2cta = _max_ab_stages_for(SplitKTactic(64, mma_n, 2, 2), 112 * 1024, has_rmsnorm=True)
            if st_2cta >= 2:
                t_sk2_2cta = SplitKTactic(64, mma_n, 2, st_2cta)
                us_sk2_2cta = bench_cold([lambda x=x, w=w, o=o, t=t_sk2_2cta: run_splitk_dense(x, w, None, o, True, t, rms_eps=eps) for x, w, o in zip(xs, ws_kn, outs)])
                s_2cta = f"sk2_2cta(st={st_2cta})={us_sk2_2cta:.2f}us({mb_up/us_sk2_2cta:.2f}TB/s)"
            else:
                s_2cta = "sk2_2cta=N/A"

            print(
                f"SWEEP SELF_UP M={m:2d} (mma_n={mma_n}, {mb_up:.1f}MB): "
                f"sep={us_sep:.2f}us | sk1(st={st_sk1})={us_sk1:.2f}us({mb_up/us_sk1:.2f}TB/s, {us_sep/us_sk1:.2f}x) "
                f"[noRms={us_sk1_nor:.2f}us] | sk2(st={st_sk2})={us_sk2:.2f}us({mb_up/us_sk2:.2f}TB/s) | "
                f"{s_2cta}",
                flush=True,
            )

        # 3. L2-cold SM103 sweep for router_down (4480x7168, FP32 out) across M=16, 32, 48, 64
        k_rd, n_rd = 7168, 4480
        mb_rd = (k_rd * n_rd * 2) / 1e6
        w_rds = [(torch.randn((k_rd, n_rd), dtype=torch.bfloat16, device=dev) * 0.02).contiguous() for _ in range(slots)]
        rd_runner = prepare_splitk_bf16_mm_fp32(w_rds[0], pdl=True)
        self.assertIsNotNone(rd_runner)
        for m in (16, 32, 48, 64):
            xs = [torch.randn((m, k_rd), dtype=torch.bfloat16, device=dev) * 0.5 for _ in range(slots)]
            outs = [torch.empty((m, n_rd), dtype=torch.float32, device=dev) for _ in range(slots)]
            us_cublas = bench_cold([lambda x=x, w=w: torch.mm(x, w, out_dtype=torch.float32) for x, w in zip(xs, w_rds)])
            us_splitk = bench_cold([lambda x=x, w=w, o=o: rd_runner(x, w, out=o, pdl=True) for x, w, o in zip(xs, w_rds, outs)])
            ref_rd = torch.mm(xs[0], w_rds[0], out_dtype=torch.float32)
            got_rd = rd_runner(xs[0], w_rds[0], pdl=True)
            cos_rd = F.cosine_similarity(got_rd.reshape(-1), ref_rd.reshape(-1), dim=0).item()
            self.assertGreater(cos_rd, 0.9999, f"router_down M={m} cos={cos_rd}")
            print(
                f"SWEEP ROUTER_DOWN M={m:2d} ({mb_rd:.1f}MB): "
                f"cublas={us_cublas:.2f}us({mb_rd/us_cublas:.2f}TB/s) | "
                f"splitk_fp32={us_splitk:.2f}us({mb_rd/us_splitk:.2f}TB/s, {us_cublas/us_splitk:.2f}x)",
                flush=True,
            )

        # 4. CUDA Graph capture/replay verification at TP4 M=32 and M=64 (self.up+RMSNorm & router_down FP32)
        up_runner = prepare_splitk_bf16_mm(w_up_kn, pdl=True, rms_eps=eps)
        self.assertIsNotNone(up_runner)
        for m in (32, 64):
            x_u = torch.randn((m, k_up), dtype=torch.bfloat16, device=dev) * 0.5
            o_u = torch.empty((m, n_up), dtype=torch.bfloat16, device=dev)
            up_runner(x_u, w_up_kn, out=o_u, pdl=True, rms_eps=eps)
            x_r = torch.randn((m, k_rd), dtype=torch.bfloat16, device=dev) * 0.5
            o_r = torch.empty((m, n_rd), dtype=torch.float32, device=dev)
            rd_runner(x_r, w_rds[0], out=o_r, pdl=True)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                up_runner(x_u, w_up_kn, out=o_u, pdl=True, rms_eps=eps)
                rd_runner(x_r, w_rds[0], out=o_r, pdl=True)
            x_u.copy_(torch.randn_like(x_u) * 0.5)
            x_r.copy_(torch.randn_like(x_r) * 0.5)
            g.replay()
            torch.cuda.synchronize()
            ref_u = F.linear(norm_ones(x_u), w_up_nk)
            ref_r = torch.mm(x_r, w_rds[0], out_dtype=torch.float32)
            self.assertGreater(F.cosine_similarity(o_u.float().reshape(-1), ref_u.float().reshape(-1), dim=0).item(), 0.9999)
            self.assertGreater(F.cosine_similarity(o_r.reshape(-1), ref_r.reshape(-1), dim=0).item(), 0.9999)
        print("PHASE2_TP4_CUDA_GRAPH_REPLAY (M=32,64): PASS", flush=True)

if __name__ == "__main__":
    unittest.main()
