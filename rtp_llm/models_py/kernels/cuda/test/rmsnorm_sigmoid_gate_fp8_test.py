import unittest

import torch
import triton

from rtp_llm.models_py.triton_kernels.common.activation import (
    _group128_tile_block,
    _rmsnorm_sigmoid_gate_group128_kernel,
    rmsnorm_sigmoid_gate_per_token_group_quant_fp8,
)
from rtp_llm.ops.compute_ops import rtp_llm_ops


def _torch_reference(x, gate, weight, eps, valid_rows=None):
    rows, heads, _ = x.shape
    width = heads * 128
    total_packs = (heads + 3) // 4
    aligned_m = ((rows + 3) // 4) * 4
    if rows == 0:
        return (
            torch.empty((0, width), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty((total_packs, 0), device=x.device, dtype=torch.int32),
        )
    a = x.to(torch.float32)
    b = gate.to(torch.float32)
    if valid_rows is not None:
        m = valid_rows[:, None, None]
        a = torch.where(m, a, torch.zeros_like(a))
        b = torch.where(m, b, torch.zeros_like(b))
    w = weight.to(torch.float32)[None, None, :]
    var = (a * a).sum(dim=-1, keepdim=True) / 128.0
    inv = 1.0 / torch.sqrt(var + eps)
    val = ((a * inv) * w * torch.sigmoid(b)).to(torch.bfloat16).to(torch.float32)
    amax = torch.clamp(val.abs().amax(dim=-1, keepdim=True), min=1.0e-4)
    scale_raw = torch.clamp(amax / 448.0, min=1.0e-10)
    scale = torch.exp2(torch.ceil(torch.log2(scale_raw)))
    q = torch.clamp(val / scale, -448.0, 448.0).to(torch.float8_e4m3fn)
    out = q.reshape(rows, width).contiguous()

    exp = (scale.squeeze(-1).view(torch.int32) >> 23) & 255
    pad_exp = 0 if rows * width >= 4 * 1024 * 1024 else 0x3F
    if heads < total_packs * 4:
        pad = torch.full(
            (rows, total_packs * 4 - heads), pad_exp, device=x.device, dtype=torch.int32
        )
        exp = torch.cat([exp, pad], dim=1)
    exp4 = exp.reshape(rows, total_packs, 4)
    shifts = torch.tensor([0, 8, 16, 24], device=x.device, dtype=torch.int32)
    packed = (exp4 << shifts).sum(dim=-1).to(torch.int32)  # [rows, total_packs]
    scale_wire = torch.full(
        (total_packs, aligned_m), 0x7F7F7F7F, device=x.device, dtype=torch.int32
    )
    scale_wire[:, :rows] = packed.T
    return out, scale_wire


def _triton_reference(x, gate, weight, eps, valid_rows=None):
    rows, heads, _ = x.shape
    width = heads * 128
    out = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
    scale_wire = torch.empty(
        ((width + 511) // 512, (rows + 3) // 4 * 4),
        device=x.device,
        dtype=torch.int32,
    )
    if rows:
        block, num_warps = _group128_tile_block(rows, width)
        grid = (rows, triton.cdiv(width, block))
        _rmsnorm_sigmoid_gate_group128_kernel[grid](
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
            block,
            valid_rows is not None,
            num_warps=num_warps,
        )
    return out, scale_wire


def _bench_graph_us(fn, reps=20, warmup=5, trials=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()

    times = []
    for _ in range(trials):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0 / reps)
    times.sort()
    return times[len(times) // 2]


class RmsnormSigmoidGateFp8CudaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert torch.cuda.is_available(), "CUDA required"
        cls.device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(cls.device)
        print(
            f"[GPU] {props.name} cc=({props.major}, {props.minor}) sms={props.multi_processor_count}",
            flush=True,
        )
        assert hasattr(
            rtp_llm_ops, "rmsnorm_sigmoid_gate_group128_fp8"
        ), "rmsnorm_sigmoid_gate_group128_fp8 binding missing"

    def _assert_matches(self, x, gate, weight, eps, valid_rows, tag, use_triton=False):
        ref_fn = _triton_reference if use_triton else _torch_reference
        ref_v, ref_sw = ref_fn(x, gate, weight, eps, valid_rows=valid_rows)
        rows, heads, _ = x.shape
        got_v = torch.empty_like(ref_v)
        got_sw = torch.full_like(ref_sw, -1)
        rtp_llm_ops.rmsnorm_sigmoid_gate_group128_fp8(
            x, gate, weight, got_v, got_sw, float(eps), valid_rows
        )
        if rows == 0:
            return

        s_diff = int((got_sw != ref_sw).sum().item())
        self.assertEqual(
            s_diff,
            0,
            f"[{tag}] scale_wire mismatch ({s_diff} elems): got={got_sw[:, -4:]} ref={ref_sw[:, -4:]}",
        )

        pub_v, pub_s = rmsnorm_sigmoid_gate_per_token_group_quant_fp8(
            x, gate, weight, eps, valid_rows=valid_rows
        )
        self.assertTrue(
            torch.equal(pub_v.view(torch.uint8), got_v.view(torch.uint8)),
            f"[{tag}] public API value mismatch vs direct CUDA op",
        )
        self.assertTrue(
            torch.equal(pub_s, got_sw.T[:rows, :]),
            f"[{tag}] public API scale view mismatch vs direct CUDA op",
        )

        got_u8 = got_v.view(torch.uint8)
        ref_u8 = ref_v.view(torch.uint8)
        if not torch.equal(got_u8, ref_u8):
            diff_mask = got_u8 != ref_u8
            n_diff = int(diff_mask.sum().item())
            max_ulp = int(
                (got_u8.to(torch.int32) - ref_u8.to(torch.int32)).abs().max().item()
            )
            print(
                f"[PARITY-NOTE {tag}] n_diff={n_diff}/{got_u8.numel()} ({n_diff/got_u8.numel():.2e}) max_ulp={max_ulp}",
                flush=True,
            )
            self.assertLessEqual(max_ulp, 1, f"[{tag}] >1 FP8 code ULP diff")
            self.assertLess(n_diff / got_u8.numel(), 1e-4, f"[{tag}] diff rate too high")

    def test_parity_all_tiers_masks_and_4m_boundary(self):
        gen = torch.Generator(device=self.device).manual_seed(42)
        shapes = (
            (1, 1),
            (3, 3),
            (7, 5),
            (17, 12),
            (32, 12),
            (128, 12),
            (128, 16),
            (256, 13),
            (257, 3),
            (513, 12),
            (2048, 16),
            (2049, 5),
            (4096, 12),
            (8193, 5),  # >= 4M elements with non-4 heads -> pad_exp=0x00
            (8960, 12),
        )
        for rows, heads in shapes:
            x = torch.randn((rows, heads, 128), generator=gen, device=self.device, dtype=torch.bfloat16)
            gate = torch.randn((rows, heads, 128), generator=gen, device=self.device, dtype=torch.bfloat16)
            w = torch.randn((128,), generator=gen, device=self.device, dtype=torch.bfloat16)
            for mask_mode in ("none", "random", "all_false"):
                if mask_mode == "none":
                    vr = None
                elif mask_mode == "random":
                    vr = torch.rand((rows,), generator=gen, device=self.device) > 0.3
                else:
                    vr = torch.zeros((rows,), device=self.device, dtype=torch.bool)
                self._assert_matches(
                    x, gate, w, 1e-6, vr, f"torch_r{rows}_h{heads}_{mask_mode}", use_triton=False
                )
        # Direct Triton kernel parity on key Decode + Prefill + non-4 shapes
        for rows, heads, masked in ((17, 5, True), (128, 12, True), (128, 12, False), (8960, 12, False)):
            x = torch.randn((rows, heads, 128), generator=gen, device=self.device, dtype=torch.bfloat16)
            gate = torch.randn((rows, heads, 128), generator=gen, device=self.device, dtype=torch.bfloat16)
            w = torch.randn((128,), generator=gen, device=self.device, dtype=torch.bfloat16)
            vr = (torch.rand((rows,), generator=gen, device=self.device) > 0.25) if masked else None
            self._assert_matches(
                x, gate, w, 1e-6, vr, f"triton_r{rows}_h{heads}_m{int(masked)}", use_triton=True
            )
        print("[PARITY] All 15 shapes x 3 mask modes (Torch) + 4 Triton direct shapes passed!", flush=True)

    def test_strided_unaligned_and_edge_inputs(self):
        gen = torch.Generator(device=self.device).manual_seed(123)
        w = torch.randn((128,), generator=gen, device=self.device, dtype=torch.bfloat16)

        for rows, heads in ((19, 5), (301, 7), (2053, 5)):
            buf_x = torch.randn((rows, heads, 131), generator=gen, device=self.device, dtype=torch.bfloat16)
            buf_g = torch.randn((rows, heads, 133), generator=gen, device=self.device, dtype=torch.bfloat16)
            x = buf_x[:, :, 1:129]
            gate = buf_g[:, :, 3:131]
            self._assert_matches(x, gate, w, 1e-6, None, f"unaligned_r{rows}_h{heads}", use_triton=False)

        # Non-unit inner stride -> seamless Triton fallback via public API
        buf_nu = torch.randn((16, 4, 256), generator=gen, device=self.device, dtype=torch.bfloat16)
        x_nu = buf_nu[:, :, ::2]
        g_nu = buf_nu[:, :, 1::2]
        ref_v, ref_sw = _torch_reference(x_nu, g_nu, w, 1e-6)
        got_v, got_s = rmsnorm_sigmoid_gate_per_token_group_quant_fp8(x_nu, g_nu, w, 1e-6)
        self.assertTrue(torch.equal(got_s, ref_sw.T[:16, :]))
        self.assertLessEqual(
            int((got_v.view(torch.uint8).to(torch.int32) - ref_v.view(torch.uint8).to(torch.int32)).abs().max().item()),
            1,
        )

        # All-zero, power-of-2 boundary (amax = 1.75), large values, empty rows=0
        for rows in (16, 300):
            x_zero = torch.zeros((rows, 12, 128), device=self.device, dtype=torch.bfloat16)
            g_zero = torch.zeros((rows, 12, 128), device=self.device, dtype=torch.bfloat16)
            self._assert_matches(x_zero, g_zero, w, 1e-6, None, f"zeros_r{rows}", use_triton=False)

            x_big = torch.full((rows, 12, 128), 1e4, device=self.device, dtype=torch.bfloat16)
            g_big = torch.full((rows, 12, 128), 10.0, device=self.device, dtype=torch.bfloat16)
            self._assert_matches(x_big, g_big, w, 1e-6, None, f"large_r{rows}", use_triton=False)

            # Exact 1.75 boundary: x=1, w=3.5, gate=0 -> sigmoid(0)=0.5 -> val=1.75 -> 1.75/448 = 2^-8 exact!
            x_b = torch.ones((rows, 4, 128), device=self.device, dtype=torch.bfloat16)
            g_b = torch.zeros((rows, 4, 128), device=self.device, dtype=torch.bfloat16)
            w_b = torch.full((128,), 3.5, device=self.device, dtype=torch.bfloat16)
            self._assert_matches(x_b, g_b, w_b, 0.0, None, f"pow2_boundary_r{rows}", use_triton=False)

        x_empty = torch.empty((0, 12, 128), device=self.device, dtype=torch.bfloat16)
        g_empty = torch.empty((0, 12, 128), device=self.device, dtype=torch.bfloat16)
        v_empty, s_empty = rmsnorm_sigmoid_gate_per_token_group_quant_fp8(x_empty, g_empty, w, 1e-6)
        self.assertEqual(v_empty.shape, (0, 1536))
        self.assertEqual(s_empty.shape, (0, 3))
        print("[EDGE] Unaligned, non-unit stride fallback, zeros, large, 1.75-pow2 boundary, empty passed!", flush=True)

    def test_cuda_graph_capture_and_replay(self):
        gen = torch.Generator(device=self.device).manual_seed(77)
        w = torch.randn((128,), generator=gen, device=self.device, dtype=torch.bfloat16)
        for rows, heads in ((128, 12), (2053, 12)):
            x = torch.randn((rows, heads, 128), generator=gen, device=self.device, dtype=torch.bfloat16)
            gate = torch.randn((rows, heads, 128), generator=gen, device=self.device, dtype=torch.bfloat16)
            vr = torch.rand((rows,), generator=gen, device=self.device) > 0.25

            rmsnorm_sigmoid_gate_per_token_group_quant_fp8(x, gate, w, 1e-6, valid_rows=vr)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cap_v, cap_s = rmsnorm_sigmoid_gate_per_token_group_quant_fp8(
                    x, gate, w, 1e-6, valid_rows=vr
                )
            x.copy_(torch.randn_like(x))
            gate.copy_(torch.randn_like(gate))
            vr.copy_(torch.rand((rows,), device=self.device) > 0.5)
            g.replay()
            torch.cuda.synchronize()

            ref_v, ref_s = rmsnorm_sigmoid_gate_per_token_group_quant_fp8(
                x, gate, w, 1e-6, valid_rows=vr
            )
            self.assertTrue(torch.equal(cap_v.view(torch.uint8), ref_v.view(torch.uint8)))
            self.assertTrue(torch.equal(cap_s, ref_s))
        print("[CUDA_GRAPH] Decode + Prefill capture/replay verified!", flush=True)

    def test_sm103_decode_and_prefill_benchmark(self):
        gen = torch.Generator(device=self.device).manual_seed(99)
        w = torch.randn((128,), generator=gen, device=self.device, dtype=torch.bfloat16)
        cases = (
            ("K31_decode_32x12", 32, 12, False, 50),
            ("K31_decode_128x12", 128, 12, False, 50),
            ("K31_decode_128x16", 128, 16, False, 50),
            ("K31_decode_128x12_masked", 128, 12, True, 50),
            ("K31_prefill_8960x12", 8960, 12, False, 10),
            ("K31_prefill_71680x12", 71680, 12, False, 5),
            ("K31_prefill_71680x16", 71680, 16, False, 5),
        )
        for tag, rows, heads, masked, reps in cases:
            width = heads * 128
            x = torch.randn((rows, heads, 128), generator=gen, device=self.device, dtype=torch.bfloat16)
            gate = torch.randn((rows, heads, 128), generator=gen, device=self.device, dtype=torch.bfloat16)
            vr = (torch.rand((rows,), generator=gen, device=self.device) > 0.1) if masked else None
            out = torch.empty((rows, width), device=self.device, dtype=torch.float8_e4m3fn)
            sw = torch.empty(((width + 511) // 512, (rows + 3) // 4 * 4), device=self.device, dtype=torch.int32)
            block, num_warps = _group128_tile_block(rows, width)
            grid = (rows, triton.cdiv(width, block))

            def _run_triton():
                _rmsnorm_sigmoid_gate_group128_kernel[grid](
                    x,
                    gate,
                    x if vr is None else vr,
                    w,
                    out,
                    sw,
                    rows,
                    heads,
                    *x.stride(),
                    *gate.stride(),
                    1e-6,
                    block,
                    vr is not None,
                    num_warps=num_warps,
                )

            def _run_cuda():
                rtp_llm_ops.rmsnorm_sigmoid_gate_group128_fp8(
                    x, gate, w, out, sw, 1e-6, vr
                )

            t_tri = _bench_graph_us(_run_triton, reps=reps)
            t_cuda = _bench_graph_us(_run_cuda, reps=reps)
            total_bytes = rows * width * 5 + ((width + 511) // 512) * rows * 4
            bw_tri = total_bytes / (t_tri * 1e-6) / 1e12
            bw_cuda = total_bytes / (t_cuda * 1e-6) / 1e12
            print(
                f"[BENCH {tag}] triton={t_tri:.2f}us ({bw_tri:.2f} TB/s) "
                f"cuda_pdl={t_cuda:.2f}us ({bw_cuda:.2f} TB/s) "
                f"speedup={t_tri/t_cuda:.2f}x (69L={t_tri*0.069:.3f}->{t_cuda*0.069:.3f}ms)",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
