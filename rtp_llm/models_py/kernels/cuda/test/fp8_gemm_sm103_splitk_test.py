"""Parity, dispatch-gate, CUDA-Graph, PDL-chain, and L2-cold benchmark for SM100/SM103 FP8 1D1D UE8M0 Split-K GEMM."""

import unittest

import torch

from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import (
    fp8_gemm_nt,
    has_deep_gemm,
)
from rtp_llm.models_py.kernels.cuda.fp8_gemm_sm103_splitk import (
    Fp8SplitKTactic,
    _COMPILE_CACHE,
    _DEFAULT_AB_STAGES,
    can_run_fp8_splitk,
    run_fp8_splitk_gemm,
    select_fp8_splitk_tactic,
    warmup_fp8_splitk,
)
from rtp_llm.models_py.kernels.cuda.fp8_kernel import (
    quant_weight_ue8m0_packed,
    sgl_per_token_group_quant_fp8,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import (
    CudaFp8DeepGEMMLinear,
)
from rtp_llm.models_py.utils.arch import is_sm10x


def _make_inputs(m: int, n: int, k: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x_bf16 = torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
    w_bf16 = torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
    x_fp8, x_sf = sgl_per_token_group_quant_fp8(
        x_bf16,
        group_size=128,
        eps=1e-4,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    w_fp8, w_sf = quant_weight_ue8m0_packed(w_bf16)
    return x_bf16, x_fp8, x_sf, w_fp8, w_sf


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = af.norm() * bf.norm()
    if denom.item() == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float((af @ bf) / denom)


def _bench_cuda_graph(fn, warmup: int = 10, iters: int = 64) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


class Fp8GemmSm103SplitKTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or not is_sm10x(torch.device("cuda")):
            raise unittest.SkipTest("Requires SM100/SM103 CUDA GPU")
        if not has_deep_gemm():
            raise unittest.SkipTest("Requires deep_gemm")
        dev = torch.device("cuda")
        props = torch.cuda.get_device_properties(dev)
        print(
            f"[HW] device={props.name} cc=({props.major},{props.minor}) "
            f"sms={props.multi_processor_count}"
        )
        warmup_fp8_splitk(dev)

    def _check_parity(
        self,
        m: int,
        n: int,
        k: int,
        tactic: Fp8SplitKTactic = None,
        seed: int = 42,
        expect_can_run: bool = True,
    ):
        _, x_fp8, x_sf, w_fp8, w_sf = _make_inputs(m, n, k, seed=seed)
        out_ref = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        fp8_gemm_nt(
            (x_fp8, x_sf),
            (w_fp8, w_sf),
            out_ref,
            c=None,
            disable_ue8m0_cast=False,
        )
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        if expect_can_run:
            self.assertTrue(can_run_fp8_splitk(x_fp8, x_sf, w_fp8, w_sf, out))
        run_fp8_splitk_gemm(x_fp8, x_sf, w_fp8, w_sf, out, tactic=tactic)
        torch.cuda.synchronize()

        cos = _cosine_sim(out, out_ref)
        diff = (out.float() - out_ref.float()).abs()
        max_abs = float(diff.max().item())
        ref_rms = float(out_ref.float().pow(2).mean().sqrt().item())
        rel_err = float(diff.pow(2).mean().sqrt().item()) / max(ref_rms, 1e-6)
        self.assertFalse(torch.isnan(out).any().item(), f"NaN for ({m},{n},{k}) {tactic}")
        self.assertFalse(torch.isinf(out).any().item(), f"Inf for ({m},{n},{k}) {tactic}")
        self.assertGreater(
            cos,
            0.9999,
            f"Low cos={cos:.6f} max_abs={max_abs:.4f} rel={rel_err:.5f} for ({m},{n},{k}) {tactic}",
        )
        self.assertLess(
            rel_err,
            0.01,
            f"High rel_err={rel_err:.5f} max_abs={max_abs:.4f} for ({m},{n},{k}) {tactic}",
        )
        return cos, max_abs, rel_err

    def test_all_tactics_parity(self):
        """Exhaustively verify every active (cta_n, split_k) tactic."""
        for (cta_n, sk), stages in _DEFAULT_AB_STAGES.items():
            tactic = Fp8SplitKTactic(cta_n=cta_n, split_k=sk, ab_stages=stages)
            m = cta_n - 5 if cta_n > 32 else 19
            n = 256
            k = 1536 if sk <= 4 else 3072
            cos, max_abs, rel_err = self._check_parity(
                m, n, k, tactic=tactic, seed=cta_n * 10 + sk
            )
            print(
                f"[TACTIC] cta_n={cta_n:3d} sk={sk} st={stages} M={m:3d} N={n} K={k} -> "
                f"cos={cos:.7f} max_abs={max_abs:.4f} rel={rel_err:.6f}"
            )

    def test_k31_shapes_and_unaligned_m_n_parity(self):
        """Verify K3.1 TP4 & TP8 o_proj, indexer, MLA kv_a/q_a, and odd/unaligned M & N."""
        cases = [
            # Odd/unaligned M and N (with split_k >= 2)
            (1, 128, 768),
            (3, 136, 1024),
            (7, 136, 1536),
            (13, 256, 1536),
            (16, 7168, 1536),
            (32, 7168, 1536),
            (48, 7168, 3072),
            (64, 7168, 3072),
            (96, 7168, 4096),
            (128, 7168, 1536),
            (128, 7168, 2048),
            (128, 7168, 3072),
            (128, 7168, 4096),
            # DSA indexer wk & wq_b
            (32, 128, 7168),
            (64, 128, 7168),
            (128, 128, 7168),
            (32, 4096, 1536),
            (64, 4096, 1536),
            (128, 4096, 1536),
            (128, 4096, 3072),
            # MLA kv_a (non-128-aligned N=576) & q_a (N=1536)
            (32, 576, 7168),
            (128, 576, 7168),
            (128, 1536, 7168),
        ]
        for idx, (m, n, k) in enumerate(cases):
            cos, max_abs, rel_err = self._check_parity(m, n, k, seed=100 + idx)
            tactic = select_fp8_splitk_tactic(m, n, k)
            print(
                f"[SHAPE] M={m:3d} N={n:4d} K={k:4d} tactic={tactic} -> "
                f"cos={cos:.7f} max_abs={max_abs:.4f} rel={rel_err:.6f}"
            )

    def test_dispatch_guards_and_fallbacks(self):
        """Verify M > 128, wide-N, small-K, and uncompiled-during-capture safely fall back."""
        # M > 128 hands off to DeepGEMM
        self.assertIsNone(select_fp8_splitk_tactic(129, 7168, 3072, sms=148))
        self.assertIsNone(select_fp8_splitk_tactic(256, 7168, 4096, sms=148))
        # Wide-N (n_tiles * 2 > sms) hands off to DeepGEMM
        self.assertIsNone(select_fp8_splitk_tactic(128, 18432, 1536, sms=148))
        self.assertIsNone(select_fp8_splitk_tactic(128, 36864, 1536, sms=148))
        # Small-K (k_tiles < 6 -> cannot split_k >= 2 with >= 3 K-tiles/split) hands off
        self.assertIsNone(select_fp8_splitk_tactic(64, 7168, 512, sms=148))
        # DSA idx_wqb TP8 M=128 selects sk=2 (not sk=4 which has only 3 K-tiles/split)
        tac_wqb_tp8 = select_fp8_splitk_tactic(128, 4096, 1536, sms=148)
        self.assertEqual(tac_wqb_tp8, Fp8SplitKTactic(128, 2, 5))
        # DSA idx_wqb TP4 M=128 selects sk=4 (6 K-tiles/split)
        tac_wqb_tp4 = select_fp8_splitk_tactic(128, 4096, 3072, sms=148)
        self.assertEqual(tac_wqb_tp4, Fp8SplitKTactic(128, 4, 5))
        # DSA idx_wk M=32 bumps to cta_n=64, sk=8
        tac_wk_32 = select_fp8_splitk_tactic(32, 128, 7168, sms=148)
        self.assertEqual(tac_wk_32, Fp8SplitKTactic(64, 8, 7))

        # Uncompiled tactic during CUDA Graph capture must return False in can_run_fp8_splitk
        _, x_fp8, x_sf, w_fp8, w_sf = _make_inputs(32, 7168, 1536, seed=999)
        out = torch.empty((32, 7168), device="cuda", dtype=torch.bfloat16)
        saved = dict(_COMPILE_CACHE)
        try:
            _COMPILE_CACHE.clear()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                allowed = can_run_fp8_splitk(x_fp8, x_sf, w_fp8, w_sf, out)
            self.assertFalse(allowed)
        finally:
            _COMPILE_CACHE.update(saved)

    def test_linear_e2e_and_pdl_cuda_graph(self):
        """Verify CudaFp8DeepGEMMLinear routes low-M UE8M0 through Split-K + PDL inside CUDA Graph."""
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        m, h, d, n = 128, 24, 128, 7168
        k = h * d  # 3072 (TP4 KDA o_proj)
        g = torch.Generator(device="cuda").manual_seed(777)
        x = torch.randn((m, h, d), device="cuda", dtype=torch.bfloat16, generator=g)
        gate = torch.randn((m, h, d), device="cuda", dtype=torch.bfloat16, generator=g)
        gamma = torch.randn((d,), device="cuda", dtype=torch.bfloat16, generator=g)
        w_bf16 = torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
        w_fp8, w_sf = quant_weight_ue8m0_packed(w_bf16)
        linear = CudaFp8DeepGEMMLinear(w_fp8, weight_scales=w_sf)

        y_q = torch.empty((m, k), device="cuda", dtype=torch.float8_e4m3fn)
        aligned_m = ((m + 3) // 4) * 4
        packed_k = (k + 511) // 512
        y_sf_buf = torch.empty((packed_k, aligned_m), device="cuda", dtype=torch.int32)
        y_sf = y_sf_buf.t()[:m, :]

        out_ref = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        out_opt = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

        rtp_llm_ops.rmsnorm_sigmoid_gate_group128_fp8(x, gate, gamma, y_q, y_sf_buf, 1e-6)
        fp8_gemm_nt((y_q, y_sf), (w_fp8, w_sf), out_ref, c=None, disable_ue8m0_cast=False)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            rtp_llm_ops.rmsnorm_sigmoid_gate_group128_fp8(x, gate, gamma, y_q, y_sf_buf, 1e-6)
            linear.forward_quantized(y_q, y_sf, out=out_opt)
        graph.replay()
        torch.cuda.synchronize()

        cos = _cosine_sim(out_opt, out_ref)
        max_abs = float((out_opt.float() - out_ref.float()).abs().max().item())
        print(f"[LINEAR-PDL-CG] M={m} N={n} K={k} -> cos={cos:.7f} max_abs={max_abs:.4f}")
        self.assertGreater(cos, 0.9999)

        # Also test M=192 (> 128) cleanly falls back via CudaFp8DeepGEMMLinear
        x_big = torch.randn((192, k), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
        out_big = linear(x_big)
        self.assertEqual(tuple(out_big.shape), (192, n))
        self.assertFalse(torch.isnan(out_big).any().item())

    def test_l2_cold_benchmark_vs_deepgemm(self):
        """L2-cold rotated-weight (8 copies) CUDA Graph benchmark for all active M <= 128 shapes."""
        shapes = [
            ("TP4_KDA_o_proj", 7168, 3072),
            ("TP4_DSA_o_proj", 7168, 4096),
            ("TP8_KDA_o_proj", 7168, 1536),
            ("TP8_DSA_o_proj", 7168, 2048),
            ("DSA_idx_wk", 128, 7168),
            ("DSA_idx_wqb_TP8", 4096, 1536),
            ("DSA_idx_wqb_TP4", 4096, 3072),
            ("MLA_kv_a", 576, 7168),
            ("MLA_q_a", 1536, 7168),
        ]
        m_list = [32, 64, 128]
        num_copies = 8

        print("\n=== L2-COLD ROTATED-WEIGHT (8x) CUDA-GRAPH BENCHMARK ===")
        for name, n, k in shapes:
            w_list = [
                quant_weight_ue8m0_packed(
                    torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.5
                )
                for _ in range(num_copies)
            ]
            for m in m_list:
                x_bf16 = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.5
                x_fp8, x_sf = sgl_per_token_group_quant_fp8(
                    x_bf16,
                    group_size=128,
                    eps=1e-4,
                    column_major_scales=True,
                    scale_tma_aligned=True,
                    scale_ue8m0=True,
                )
                out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
                tac = select_fp8_splitk_tactic(m, n, k)
                self.assertIsNotNone(tac)

                def run_dg():
                    for w_fp8, w_sf in w_list:
                        fp8_gemm_nt(
                            (x_fp8, x_sf),
                            (w_fp8, w_sf),
                            out,
                            c=None,
                            disable_ue8m0_cast=False,
                        )

                def run_sk():
                    for w_fp8, w_sf in w_list:
                        run_fp8_splitk_gemm(
                            x_fp8, x_sf, w_fp8, w_sf, out, tactic=tac, enable_pdl=True
                        )

                dg_us = _bench_cuda_graph(run_dg, warmup=5, iters=32) / num_copies
                sk_us = _bench_cuda_graph(run_sk, warmup=5, iters=32) / num_copies
                bytes_moved = n * k + m * k + m * n * 2
                dg_bw = bytes_moved / (dg_us * 1e3)
                sk_bw = bytes_moved / (sk_us * 1e3)
                print(
                    f"[BENCH] {name:16s} M={m:3d} ({tac.cta_n:3d}/sk{tac.split_k}/st{tac.ab_stages}) | "
                    f"DG={dg_us:5.2f}us ({dg_bw:6.1f}GB/s) | "
                    f"SK={sk_us:5.2f}us ({sk_bw:6.1f}GB/s) | "
                    f"{dg_us / sk_us:.2f}x ({dg_us - sk_us:+.2f}us)"
                )
            del w_list
            torch.cuda.empty_cache()

        from rtp_llm.ops.compute_ops import rtp_llm_ops
        print("\n=== PDL CHAIN BENCHMARK: rmsnorm_sigmoid_gate_fp8 + o_proj (8x rotated) ===")
        for name, h, d, n in [
            ("TP4_KDA_chain", 24, 128, 7168),
            ("TP8_KDA_chain", 12, 128, 7168),
        ]:
            k = h * d
            w_list = [
                quant_weight_ue8m0_packed(
                    torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.5
                )
                for _ in range(num_copies)
            ]
            gamma = torch.randn((d,), device="cuda", dtype=torch.bfloat16)
            for m in m_list:
                x = torch.randn((m, h, d), device="cuda", dtype=torch.bfloat16)
                gate = torch.randn((m, h, d), device="cuda", dtype=torch.bfloat16)
                y_q = torch.empty((m, k), device="cuda", dtype=torch.float8_e4m3fn)
                aligned_m = ((m + 3) // 4) * 4
                packed_k = (k + 511) // 512
                y_sf_buf = torch.empty((packed_k, aligned_m), device="cuda", dtype=torch.int32)
                y_sf = y_sf_buf.t()[:m, :]
                out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

                def run_chain_dg():
                    for w_fp8, w_sf in w_list:
                        rtp_llm_ops.rmsnorm_sigmoid_gate_group128_fp8(x, gate, gamma, y_q, y_sf_buf, 1e-6)
                        fp8_gemm_nt((y_q, y_sf), (w_fp8, w_sf), out, c=None, disable_ue8m0_cast=False)

                def run_chain_pdl():
                    for w_fp8, w_sf in w_list:
                        rtp_llm_ops.rmsnorm_sigmoid_gate_group128_fp8(x, gate, gamma, y_q, y_sf_buf, 1e-6)
                        run_fp8_splitk_gemm(y_q, y_sf, w_fp8, w_sf, out, enable_pdl=True)

                us_dg = _bench_cuda_graph(run_chain_dg, warmup=5, iters=32) / num_copies
                us_pdl = _bench_cuda_graph(run_chain_pdl, warmup=5, iters=32) / num_copies
                print(
                    f"[CHAIN] {name:14s} M={m:3d} | DG={us_dg:5.2f}us | "
                    f"SplitK+PDL={us_pdl:5.2f}us | {us_dg / us_pdl:.2f}x ({us_dg - us_pdl:+.2f}us)"
                )
            del w_list
            torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
