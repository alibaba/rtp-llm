import statistics
import unittest
from unittest.mock import patch

import torch

import rtp_llm.models_py.triton_kernels.common.activation as act_mod
from rtp_llm.models_py.triton_kernels.common.activation import (
    sigmoid_mul_per_token_group_quant_fp8,
)
from rtp_llm.ops.compute_ops import rtp_llm_ops


def _dequant_group128(fp8_vals: torch.Tensor, scale_t: torch.Tensor) -> torch.Tensor:
    rows, width = fp8_vals.shape
    groups = width // 128
    scale_u8 = scale_t.clone(memory_format=torch.contiguous_format).reshape(-1).view(torch.uint8).view(rows, -1)[:, :groups]
    scale_f32 = torch.bitwise_left_shift(scale_u8.to(torch.int32), 23).view(torch.float32)
    return (
        fp8_vals.to(torch.float32).view(rows, groups, 128) * scale_f32.unsqueeze(-1)
    ).view(rows, width)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class SigmoidMulGroup128Fp8Test(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda")
        props = torch.cuda.get_device_properties(self.device)
        print(
            f"[DEVICE] name={props.name} sm={props.major}.{props.minor} sms={props.multi_processor_count}",
            flush=True,
        )
        self.assertTrue(
            hasattr(rtp_llm_ops, "sigmoid_mul_group128_fp8"),
            "CUDA sigmoid_mul_group128_fp8 op must be registered",
        )

    def _run_triton(self, x, gate, valid_rows=None, out=None):
        with patch.object(act_mod, "_CUDA_SIGMOID_MUL_FP8", None):
            return sigmoid_mul_per_token_group_quant_fp8(
                x, gate, valid_rows=valid_rows, out=out
            )

    def _run_cuda(self, x, gate, valid_rows=None, out=None):
        return sigmoid_mul_per_token_group_quant_fp8(
            x, gate, valid_rows=valid_rows, out=out
        )

    def test_accuracy_decode_prefill_masked_strided_and_out_buffer(self) -> None:
        torch.manual_seed(42)
        cases = [
            (1, 1024, False, 0),
            (3, 1024, True, 0),
            (16, 2048, False, 0),
            (32, 1536, True, 0),
            (65, 384, True, 64),
            (128, 3072, False, 128),
            (129, 1024, True, 0),
            (255, 640, True, 32),
            (512, 2048, False, 0),
            (1027, 1536, True, 16),
            (17, 512, False, 2),
            (260, 512, True, 2),
        ]
        for rows, width, use_mask, extra_stride in cases:
            x_full = torch.randn(
                rows, width + extra_stride, dtype=torch.bfloat16, device=self.device
            ) * 1.5
            g_full = torch.randn(
                rows, width + extra_stride, dtype=torch.bfloat16, device=self.device
            ) * 2.0
            x = x_full[:, :width]
            gate = g_full[:, :width]
            valid_rows = (
                (torch.arange(rows, device=self.device) % 3 != 1) if use_mask else None
            )

            q_tri, s_tri = self._run_triton(x, gate, valid_rows=valid_rows)
            q_cu, s_cu = self._run_cuda(x, gate, valid_rows=valid_rows)

            dq_tri = _dequant_group128(q_tri, s_tri)
            dq_cu = _dequant_group128(q_cu, s_cu)
            ref = x.to(torch.float32) * torch.sigmoid(gate.to(torch.float32)).to(
                torch.bfloat16
            ).to(torch.float32)
            if valid_rows is not None:
                ref = torch.where(valid_rows.unsqueeze(-1), ref, torch.zeros_like(ref))

            scale_mismatch = (s_tri != s_cu).sum().item()
            fp8_mismatch = (q_tri.view(torch.uint8) != q_cu.view(torch.uint8)).sum().item()
            max_diff = (dq_tri - dq_cu).abs().max().item()
            self.assertEqual(
                scale_mismatch,
                0,
                f"scale mismatch for {(rows, width, use_mask, extra_stride)}: {scale_mismatch}",
            )
            self.assertLessEqual(
                max_diff,
                1e-2 * max(1.0, ref.abs().max().item()),
                f"dequant diff too large for {(rows, width, use_mask, extra_stride)}: {max_diff} (fp8_mm={fp8_mismatch})",
            )
            exact_rate = 1.0 - fp8_mismatch / max(1, rows * width)
            self.assertGreater(
                exact_rate,
                0.999,
                f"low bit-exact rate {exact_rate:.6f} for {(rows, width, use_mask, extra_stride)}",
            )

            scale_shape = ((width + 511) // 512, (rows + 3) // 4 * 4)
            out_v = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=self.device)
            out_s = torch.empty(scale_shape, dtype=torch.int32, device=self.device)
            q_cu2, s_cu2 = self._run_cuda(x, gate, valid_rows=valid_rows, out=(out_v, out_s))
            self.assertTrue(torch.equal(q_cu2.view(torch.uint8), q_cu.view(torch.uint8)))
            self.assertTrue(torch.equal(s_cu2, s_cu))

    def test_sm103_prefill_and_decode_benchmark(self) -> None:
        torch.manual_seed(7)

        def bench(fn, warmup=10, iters=40):
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(iters):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                fn()
                e.record()
                torch.cuda.synchronize()
                ts.append(s.elapsed_time(e) * 1000.0)
            return statistics.median(ts)

        shapes = [
            # Real K3.1 DSA CP8 Prefill shapes (TP8 W=12288, TP4 W=24576)
            ("PF_DSA_CP8_8960x12288", 8960, 12288, 24),
            ("PF_DSA_CP4_8960x24576", 8960, 24576, 24),
            ("PF_TP8_L71680_W1024", 71680, 1024, 24),
            ("PF_TP4_L71680_W2048", 71680, 2048, 24),
            ("PF_TP8_L71680_W1536", 71680, 1536, 24),
            ("PF_TP8_L8960_W1024", 8960, 1024, 24),
            ("DC_TP8_M16_W1024", 16, 1024, 24),
            ("DC_TP4_M16_W2048", 16, 2048, 24),
            ("DC_TP8_M64_W1024", 64, 1024, 24),
            ("DC_TP4_M64_W2048", 64, 2048, 24),
            ("DC_TP4_M128_W2048", 128, 2048, 24),
        ]
        for label, rows, width, layers in shapes:
            x = torch.randn(rows, width, dtype=torch.bfloat16, device=self.device)
            gate = torch.randn(rows, width, dtype=torch.bfloat16, device=self.device)
            scale_shape = ((width + 511) // 512, (rows + 3) // 4 * 4)
            out_v = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=self.device)
            out_s = torch.empty(scale_shape, dtype=torch.int32, device=self.device)

            t_tri = bench(lambda: self._run_triton(x, gate, out=(out_v, out_s)))
            t_cu = bench(lambda: self._run_cuda(x, gate, out=(out_v, out_s)))
            bytes_total = rows * width * (2 + 2 + 1) + scale_shape[0] * scale_shape[1] * 4
            bw_tri = bytes_total / t_tri / 1e6
            bw_cu = bytes_total / t_cu / 1e6
            print(
                f"[SIGMOID_MUL {label:20s}] triton={t_tri:6.1f}us ({bw_tri:4.2f}TB/s) "
                f"| cuda={t_cu:6.1f}us ({bw_cu:4.2f}TB/s) "
                f"| speedup={t_tri/t_cu:.2f}x | save_{layers}L={(t_tri-t_cu)*layers/1000:+.3f}ms",
                flush=True,
            )


    def test_cuda_graph_capture_and_replay(self) -> None:
        torch.manual_seed(11)
        for rows, width in ((16, 2048), (256, 1024)):
            x = torch.randn(rows, width, dtype=torch.bfloat16, device=self.device)
            gate = torch.randn(rows, width, dtype=torch.bfloat16, device=self.device)
            scale_shape = ((width + 511) // 512, (rows + 3) // 4 * 4)
            out_v = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=self.device)
            out_s = torch.empty(scale_shape, dtype=torch.int32, device=self.device)
            # Warmup
            self._run_cuda(x, gate, out=(out_v, out_s))
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._run_cuda(x, gate, out=(out_v, out_s))
            x.normal_()
            gate.normal_()
            g.replay()
            torch.cuda.synchronize()
            q_ref, s_ref = self._run_triton(x, gate)
            self.assertTrue(torch.equal(out_s.T[:rows, :], s_ref))
            exact_rate = (out_v.view(torch.uint8) == q_ref.view(torch.uint8)).float().mean().item()
            self.assertGreater(exact_rate, 0.999)
        print("[CUDA_GRAPH] Decode + Prefill capture/replay verified!", flush=True)

if __name__ == "__main__":
    unittest.main()
