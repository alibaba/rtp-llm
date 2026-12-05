import unittest
from unittest.mock import patch

import torch
from flashinfer import fp4_quantize
from flashinfer.gemm import gemm_base

from rtp_llm.models_py.kernels.cuda.fp4_kernel.flashinfer_dual_scale import (
    _default_sm103_tactic,
    _runner,
    select_runner,
)


def _make_inputs(m: int, n: int, k: int, row_scale: bool, ws: torch.Tensor):
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.5
    w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.5
    s_w = w.abs().amax().float().clamp_min(1e-8).reshape(1) / (6.0 * 448.0)
    w_q, w_s = fp4_quantize(w, s_w.reciprocal())
    if row_scale:
        s_a = x.abs().amax(dim=-1).float().clamp_min(1e-8) / (6.0 * 448.0)
        a_q, a_s = fp4_quantize(
            x, torch.ones(1, dtype=torch.float32, device="cuda")
        )
    else:
        s_a = x.abs().amax().float().clamp_min(1e-8).reshape(1) / (6.0 * 448.0)
        a_q, a_s = fp4_quantize(x, s_a.reciprocal())
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    return [a_q, w_q, a_s, w_s, s_a, torch.bfloat16, out, 16, True, ws, s_w]


def _bench_us(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


class Nvfp4Sm103TacticTest(unittest.TestCase):
    def setUp(self):
        cap = torch.cuda.get_device_capability()
        if cap != (10, 3):
            self.skipTest("Requires SM103")
        print(
            f"[GPU] {torch.cuda.get_device_name()} sm={cap[0]}.{cap[1]}",
            flush=True,
        )
        torch.manual_seed(0)
        self.ws = torch.empty(
            gemm_base.DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device="cuda"
        )

    def test_heuristic_bounds_and_autotuner_precedence(self):
        # Decode shapes stay on FlashInfer's default (-1 -> tactic 0).
        self.assertEqual(_default_sm103_tactic(32, 6560, 7168, 63), -1)
        self.assertEqual(_default_sm103_tactic(128, 1536, 128, 63), -1)
        self.assertEqual(_default_sm103_tactic(511, 6560, 7168, 63), -1)
        # Unknown wheel tactic count falls back safely to -1.
        self.assertEqual(_default_sm103_tactic(8960, 6560, 7168, 64), -1)
        # Expected SM103 prefill tactics.
        self.assertEqual(_default_sm103_tactic(8960, 6560, 7168, 63), 59)
        self.assertEqual(_default_sm103_tactic(8960, 576, 7168, 63), 53)
        self.assertEqual(_default_sm103_tactic(71680, 1536, 128, 63), 18)
        self.assertEqual(_default_sm103_tactic(1024, 6560, 7168, 63), 25)

        # Cached AutoTuner tactic must never be overridden.
        inputs = _make_inputs(2048, 2048, 1536, True, self.ws)
        fake_runner = _runner((10, 3), True)
        with patch.object(
            gemm_base.AutoTuner, "choose_one", return_value=(fake_runner, 7)
        ):
            runner, tactic = select_runner(inputs, row_scale=True)
            self.assertIs(runner, fake_runner)
            self.assertEqual(tactic, 7)

    def test_parity_edge_and_unaligned_shapes(self):
        # Cover unaligned M, narrow N, small K, and both scale modes.
        edge_shapes = [
            (True, 513, 128, 128),
            (True, 513, 2048, 768),
            (True, 1025, 1024, 1536),
            (True, 1537, 256, 128),
            (True, 1537, 576, 768),
            (True, 1537, 2048, 1536),
            (False, 2049, 512, 128),
            (False, 2049, 576, 1536),
            (False, 2049, 1536, 1536),
            (False, 128, 1536, 128),
            (True, 32, 6560, 7168),
        ]
        for row_scale, m, n, k in edge_shapes:
            with self.subTest(row_scale=row_scale, m=m, n=n, k=k):
                inputs = _make_inputs(m, n, k, row_scale, self.ws)
                runner, tactic = select_runner(inputs, row_scale=row_scale)
                out = inputs[6]
                out.zero_()
                runner(inputs=inputs, tactic=0)
                ref = out.clone()
                out.zero_()
                runner(inputs=inputs, tactic=tactic)
                torch.cuda.synchronize()
                torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
                max_diff = (out.float() - ref.float()).abs().max().item()
                self.assertLessEqual(max_diff, 1e-2)
        print("[PARITY] All 11 edge/unaligned shapes passed!", flush=True)

    def test_k31_prefill_and_decode_benchmark(self):
        shapes = [
            ("KDA_in_proj_row", True, 8960, 6560, 7168),
            ("KDA_in_proj_4032_row", True, 8960, 4032, 7168),
            ("DSA_q_gate_row", True, 8960, 13824, 7168),
            ("KDA_fb_dual", False, 71680, 1536, 128),
            ("DSA_kv_a_dual", False, 8960, 576, 7168),
            ("DSA_q_b_dual", False, 8960, 18432, 1536),
            ("Mid_1024_row", True, 1024, 6560, 7168),
            ("Mid_2048_row", True, 2048, 6560, 7168),
            ("Mid_4096_row", True, 4096, 6560, 7168),
            ("Dec_32_row_6560", True, 32, 6560, 7168),
            ("Dec_128_dual_fb", False, 128, 1536, 128),
        ]
        for label, row_scale, m, n, k in shapes:
            inputs = _make_inputs(m, n, k, row_scale, self.ws)
            runner, tactic = select_runner(inputs, row_scale=row_scale)
            out = inputs[6]
            out.zero_()
            runner(inputs=inputs, tactic=0)
            ref = out.clone()
            out.zero_()
            runner(inputs=inputs, tactic=tactic)
            torch.cuda.synchronize()
            torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
            max_diff = (out.float() - ref.float()).abs().max().item()
            t_base = _bench_us(lambda: runner(inputs=inputs, tactic=0))
            t_opt = _bench_us(lambda: runner(inputs=inputs, tactic=tactic))
            print(
                f"[BENCH {label} M={m} N={n} K={k} row={row_scale}] "
                f"tactic={tactic} base={t_base:.1f}us opt={t_opt:.1f}us "
                f"({t_base/t_opt:.2f}x) diff={max_diff:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
