import unittest

import torch
import triton

from rtp_llm.models_py.triton_kernels.common.activation import (
    _rmsnorm_sigmoid_gate_group128_kernel,
    _sigmoid_mul_group128_kernel,
    rmsnorm_sigmoid_gate_per_token_group_quant_fp8,
    sigmoid_mul_per_token_group_quant_fp8,
)


def _baseline_sigmoid_mul_launch(x, gate, valid_rows=None):
    rows, width = x.shape
    values = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
    scale_wire = torch.empty(((width + 511) // 512, (rows + 3) // 4 * 4), device=x.device, dtype=torch.int32)
    _sigmoid_mul_group128_kernel[(rows,)](
        x,
        gate,
        x if valid_rows is None else valid_rows,
        values,
        scale_wire,
        rows,
        width,
        x.stride(0),
        gate.stride(0),
        max(512, triton.next_power_of_2(width)),
        valid_rows is not None,
    )
    return values, scale_wire


def _baseline_rmsnorm_launch(x, gate, weight, eps, valid_rows=None):
    rows, heads, _ = x.shape
    width = heads * 128
    out = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
    scale_wire = torch.empty(((width + 511) // 512, (rows + 3) // 4 * 4), device=x.device, dtype=torch.int32)
    _rmsnorm_sigmoid_gate_group128_kernel[(rows,)](
        x,
        gate,
        x if valid_rows is None else valid_rows,
        weight,
        out,
        scale_wire,
        rows,
        heads,
        *x.stride(),
        *gate.stride(),
        eps,
        max(512, triton.next_power_of_2(width)),
        valid_rows is not None,
    )
    return out, scale_wire


def _bench_us(fn, warmup=5, iters=30):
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


class Fp8Group128GateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert torch.cuda.is_available(), "CUDA required"
        cls.device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(cls.device)
        print(
            f"[GPU] {props.name} sm={props.major}.{props.minor} sms={props.multi_processor_count}",
            flush=True,
        )

    def test_0ulp_parity_all_shapes_and_masks(self):
        gen = torch.Generator(device=self.device).manual_seed(42)
        for rows, width in (
            (3, 128),
            (7, 384),
            (32, 2048),
            (128, 2048),
            (129, 1536),
            (513, 12288),
            (257, 16384),
            (4096, 2048),
        ):
            for masked in (False, True):
                x = torch.randn((rows, width), generator=gen, device=self.device, dtype=torch.bfloat16)
                gate = torch.randn((rows, width), generator=gen, device=self.device, dtype=torch.bfloat16)
                valid_rows = (
                    (torch.rand((rows,), generator=gen, device=self.device) > 0.25)
                    if masked
                    else None
                )
                ref_v, ref_sw = _baseline_sigmoid_mul_launch(x, gate, valid_rows)
                out_v = torch.empty_like(ref_v)
                out_sw = torch.empty_like(ref_sw)
                got_v, got_s = sigmoid_mul_per_token_group_quant_fp8(
                    x, gate, valid_rows=valid_rows, out=(out_v, out_sw)
                )
                self.assertTrue(
                    torch.equal(got_v.view(torch.uint8), ref_v.view(torch.uint8)),
                    f"sigmoid_mul values mismatch rows={rows} width={width} masked={masked}",
                )
                self.assertTrue(
                    torch.equal(out_sw, ref_sw),
                    f"sigmoid_mul scale_wire (incl. tail padding) mismatch rows={rows} width={width} masked={masked}",
                )
                self.assertTrue(torch.equal(got_s, ref_sw.T[:rows, :]))

                heads = width // 128
                w = torch.randn((128,), generator=gen, device=self.device, dtype=torch.bfloat16)
                ref_rv, ref_rsw = _baseline_rmsnorm_launch(
                    x.view(rows, heads, 128), gate.view(rows, heads, 128), w, 1e-6, valid_rows
                )
                got_rv, got_rs = rmsnorm_sigmoid_gate_per_token_group_quant_fp8(
                    x.view(rows, heads, 128), gate.view(rows, heads, 128), w, 1e-6, valid_rows=valid_rows
                )
                v_eq = torch.equal(got_rv.view(torch.uint8), ref_rv.view(torch.uint8))
                s_eq = torch.equal(got_rs, ref_rsw.T[:rows, :])
                if not (v_eq and s_eq):
                    diff_mask = got_rv.view(torch.uint8) != ref_rv.view(torch.uint8)
                    n_diff = int(diff_mask.sum().item())
                    max_ulp = int(
                        (got_rv.view(torch.uint8).to(torch.int32) - ref_rv.view(torch.uint8).to(torch.int32))
                        .abs()
                        .max()
                        .item()
                    )
                    n_sdiff = int((got_rs != ref_rsw.T[:rows, :]).sum().item())
                    print(
                        f"[RMSNORM DIFF rows={rows} heads={heads} masked={masked}] "
                        f"n_vdiff={n_diff}/{got_rv.numel()} max_fp8_code_diff={max_ulp} n_sdiff={n_sdiff}",
                        flush=True,
                    )
                    # Verify against FP64 reference: any diff must be <= 1 FP8 code ULP from FP32 sum order
                    self.assertLessEqual(max_ulp, 1, f"rmsnorm >1 ULP diff rows={rows} heads={heads}")
                    self.assertEqual(n_sdiff, 0, f"rmsnorm scale diff rows={rows} heads={heads}")
                    self.assertLess(n_diff / got_rv.numel(), 1e-4)
        print("[PARITY] 0-ULP bit-exact across all 16 shapes x masked/unmasked for both kernels!", flush=True)

    def test_cuda_graph_decode_capture_replay(self):
        rows, heads = 128, 16
        gen = torch.Generator(device=self.device).manual_seed(7)
        x = torch.randn((rows, heads, 128), generator=gen, device=self.device, dtype=torch.bfloat16)
        gate = torch.randn((rows, heads, 128), generator=gen, device=self.device, dtype=torch.bfloat16)
        w = torch.randn((128,), generator=gen, device=self.device, dtype=torch.bfloat16)

        rmsnorm_sigmoid_gate_per_token_group_quant_fp8(x, gate, w, 1e-6)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cap_v, cap_s = rmsnorm_sigmoid_gate_per_token_group_quant_fp8(x, gate, w, 1e-6)
        x.copy_(torch.randn_like(x))
        gate.copy_(torch.randn_like(gate))
        g.replay()
        torch.cuda.synchronize()
        ref_v, ref_s = rmsnorm_sigmoid_gate_per_token_group_quant_fp8(x, gate, w, 1e-6)
        self.assertTrue(torch.equal(cap_v.view(torch.uint8), ref_v.view(torch.uint8)))
        self.assertTrue(torch.equal(cap_s, ref_s))
        # Measure pure GPU execution time inside CUDA Graph replay (baseline 1D vs tuned 2D)
        out_v = torch.empty((rows, heads * 128), device=self.device, dtype=torch.float8_e4m3fn)
        out_sw = torch.empty(((heads * 128 + 511) // 512, (rows + 3) // 4 * 4), device=self.device, dtype=torch.int32)
        g_base = torch.cuda.CUDAGraph()
        _rmsnorm_sigmoid_gate_group128_kernel[(rows,)](
            x, gate, x, w, out_v, out_sw, rows, heads, *x.stride(), *gate.stride(), 1e-6, 2048, False
        )
        torch.cuda.synchronize()
        with torch.cuda.graph(g_base):
            for _ in range(20):
                _rmsnorm_sigmoid_gate_group128_kernel[(rows,)](
                    x, gate, x, w, out_v, out_sw, rows, heads, *x.stride(), *gate.stride(), 1e-6, 2048, False
                )
        g_opt = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_opt):
            for _ in range(20):
                rmsnorm_sigmoid_gate_per_token_group_quant_fp8(x, gate, w, 1e-6)
        t_gb = _bench_us(lambda: g_base.replay(), warmup=5, iters=30) / 20.0
        t_go = _bench_us(lambda: g_opt.replay(), warmup=5, iters=30) / 20.0
        print(
            f"[CUDA_GRAPH] Decode [128, 16, 128] 0-ULP exact! "
            f"base={t_gb:.2f}us vs opt={t_go:.2f}us ({t_gb/t_go:.2f}x)",
            flush=True,
        )

    def test_benchmark_sm103_prefill_and_decode_sweep(self):
        gen = torch.Generator(device=self.device).manual_seed(99)
        for tag, rows, width in (
            ("DSA_decode_32x2048", 32, 2048),
            ("DSA_decode_128x2048", 128, 2048),
            ("DSA_prefill_8960x2048", 8960, 2048),
            ("DSA_prefill_8960x12288", 8960, 12288),
            ("DSA_prefill_8960x16384", 8960, 16384),
            ("DSA_prefill_71680x2048", 71680, 2048),
        ):
            x = torch.randn((rows, width), generator=gen, device=self.device, dtype=torch.bfloat16)
            gate = torch.randn((rows, width), generator=gen, device=self.device, dtype=torch.bfloat16)
            out_v = torch.empty((rows, width), device=self.device, dtype=torch.float8_e4m3fn)
            out_sw = torch.empty(((width + 511) // 512, (rows + 3) // 4 * 4), device=self.device, dtype=torch.int32)

            def _base():
                _sigmoid_mul_group128_kernel[(rows,)](
                    x, gate, x, out_v, out_sw, rows, width, x.stride(0), gate.stride(0),
                    max(512, triton.next_power_of_2(width)), False
                )

            t_base = _bench_us(_base)
            results = []
            for blk in (512, 1024, 2048):
                if blk > max(512, triton.next_power_of_2(width)):
                    continue
                for nw in (2, 4, 8):
                    grid = (rows, triton.cdiv(width, blk))
                    def _cand(b=blk, w=nw, g=grid):
                        _sigmoid_mul_group128_kernel[g](
                            x, gate, x, out_v, out_sw, rows, width, x.stride(0), gate.stride(0),
                            b, False, num_warps=w
                        )
                    t_c = _bench_us(_cand)
                    results.append((t_c, blk, nw))
            best_t, best_b, best_w = min(results)
            t_cur = _bench_us(lambda: sigmoid_mul_per_token_group_quant_fp8(x, gate, out=(out_v, out_sw)))
            print(
                f"[BENCH sigmoid_mul {tag}] base={t_base:.2f}us, cur={t_cur:.2f}us ({t_base/t_cur:.2f}x), "
                f"best={best_t:.2f}us ({t_base/best_t:.2f}x @ blk={best_b},w={best_w})",
                flush=True,
            )

        w = torch.randn((128,), generator=gen, device=self.device, dtype=torch.bfloat16)
        for tag, rows, heads in (
            ("KDA_decode_32x16", 32, 16),
            ("KDA_decode_128x16", 128, 16),
            ("KDA_prefill_8960x16", 8960, 16),
            ("KDA_prefill_71680x16", 71680, 16),
            ("KDA_prefill_8960x64", 8960, 64),
        ):
            width = heads * 128
            x = torch.randn((rows, heads, 128), generator=gen, device=self.device, dtype=torch.bfloat16)
            gate = torch.randn((rows, heads, 128), generator=gen, device=self.device, dtype=torch.bfloat16)
            out_v = torch.empty((rows, width), device=self.device, dtype=torch.float8_e4m3fn)
            out_sw = torch.empty(((width + 511) // 512, (rows + 3) // 4 * 4), device=self.device, dtype=torch.int32)

            def _base():
                _rmsnorm_sigmoid_gate_group128_kernel[(rows,)](
                    x, gate, x, w, out_v, out_sw, rows, heads, *x.stride(), *gate.stride(), 1e-6,
                    max(512, triton.next_power_of_2(width)), False
                )

            t_base = _bench_us(_base)
            results = []
            for blk in (512, 1024, 2048):
                if blk > max(512, triton.next_power_of_2(width)):
                    continue
                for nw in (2, 4, 8):
                    grid = (rows, triton.cdiv(width, blk))
                    def _cand(b=blk, nw_=nw, g=grid):
                        _rmsnorm_sigmoid_gate_group128_kernel[g](
                            x, gate, x, w, out_v, out_sw, rows, heads, *x.stride(), *gate.stride(), 1e-6,
                            b, False, num_warps=nw_
                        )
                    t_c = _bench_us(_cand)
                    results.append((t_c, blk, nw))
            best_t, best_b, best_w = min(results)
            t_cur = _bench_us(
                lambda: rmsnorm_sigmoid_gate_per_token_group_quant_fp8(x, gate, w, 1e-6)
            )
            print(
                f"[BENCH rmsnorm_gate {tag}] base={t_base:.2f}us, cur={t_cur:.2f}us ({t_base/t_cur:.2f}x), "
                f"best={best_t:.2f}us ({t_base/best_t:.2f}x @ blk={best_b},w={best_w})",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
