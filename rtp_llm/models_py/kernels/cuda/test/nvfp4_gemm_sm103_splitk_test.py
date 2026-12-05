"""Unit tests and L2-cold CUDA-Graph microbenchmark for SM100/SM103 low-M NVFP4 Split-K GEMM."""

import math
import statistics
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from flashinfer import fp4_quantize

from rtp_llm.config.quant_config import ModelOptFp4Config
from rtp_llm.models_py.kernels.cuda.fp4_kernel.flashinfer_dual_scale import _runner
from rtp_llm.models_py.kernels.cuda.nvfp4_gemm_sm103_splitk import (
    Nvfp4SplitKTactic,
    can_run_nvfp4_splitk,
    run_nvfp4_splitk_gemm,
    select_nvfp4_splitk_tactic,
    warmup_nvfp4_splitk,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp4_comm_fusion import (
    PackedNvfp4Activation,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp4_linear import (
    CudaFp4GEMMLinear,
    Fp4Activation,
)


def _make_nvfp4_inputs(
    m: int, n: int, k: int, row_scale: bool, device: torch.device, seed: int = 42
):
    torch.manual_seed(seed)
    x = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.5
    s_a_scalar = x.abs().amax().float().clamp_min(1e-8).reshape(1) / (6.0 * 448.0)
    a_codes, a_scales = fp4_quantize(x, s_a_scalar.reciprocal())
    if row_scale:
        s_a = (
            torch.linspace(0.5, 2.0, m, device=device, dtype=torch.float32)
            * s_a_scalar.item()
        ).contiguous()
    else:
        s_a = s_a_scalar.contiguous()

    w = torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.05
    s_w = w.abs().amax().float().clamp_min(1e-8).reshape(1) / (6.0 * 448.0)
    b_codes, b_scales = fp4_quantize(w, s_w.reciprocal())
    return a_codes, a_scales, s_a, b_codes, b_scales, s_w


def _run_cutlass_ref(a_codes, a_scales, s_a, b_codes, b_scales, s_w, row_scale: bool):
    from flashinfer.gemm import gemm_base

    m = a_codes.shape[0]
    n = b_codes.shape[0]
    out = torch.empty(m, n, device=a_codes.device, dtype=torch.bfloat16)
    cc = torch.cuda.get_device_capability(a_codes.device)
    ws = torch.empty(
        gemm_base.DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device=a_codes.device
    )
    runner = _runner(cc, row_scale)
    runner(
        inputs=[
            a_codes,
            b_codes,
            a_scales,
            b_scales,
            s_a,
            torch.bfloat16,
            out,
            16,
            True,
            ws,
            s_w,
        ],
        tactic=0,
    )
    return out


def _err_metrics(out: torch.Tensor, ref: torch.Tensor):
    o = out.float()
    r = ref.float()
    diff = (o - r).abs()
    max_abs = diff.max().item()
    rel = (diff.norm() / r.norm().clamp_min(1e-8)).item()
    cos = F.cosine_similarity(o.reshape(1, -1), r.reshape(1, -1)).item()
    return max_abs, rel, cos


def _make_cold_pool(
    m: int,
    n: int,
    k: int,
    row_scale: bool,
    device: torch.device,
    target_bytes: int = 160 * 1024 * 1024,
):
    w_bytes = n * (k // 2) + n * (k // 16)
    num_copies = max(6, min(24, math.ceil(target_bytes / max(w_bytes, 1))))
    torch.manual_seed(123)
    x = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.5
    s_a_scalar = x.abs().amax().float().clamp_min(1e-8).reshape(1) / (6.0 * 448.0)
    a_codes, a_scales = fp4_quantize(x, s_a_scalar.reciprocal())
    if row_scale:
        s_a = (
            x.abs().amax(dim=-1).float().clamp_min(1e-8) / (6.0 * 448.0)
        ).contiguous()
    else:
        s_a = s_a_scalar.contiguous()

    weights = []
    for _ in range(num_copies):
        w = torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.05
        s_w = w.abs().amax().float().clamp_min(1e-8).reshape(1) / (6.0 * 448.0)
        b_codes, b_scales = fp4_quantize(w, s_w.reciprocal())
        weights.append((b_codes, b_scales, s_w))
    return a_codes, a_scales, s_a, weights


def _bench_cuda_graph(call_with_idx, num_copies: int, iters: int = 30, warmup: int = 5):
    call_with_idx(0)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for c in range(num_copies):
            call_with_idx(c)
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()

    times_us = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        times_us.append(s.elapsed_time(e) * 1000.0 / num_copies)
    return statistics.median(times_us)


class Nvfp4GemmSm103SplitKTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(cls.device)
        cls.cc = (props.major, props.minor)
        cls.sms = props.multi_processor_count
        print(
            f"GPU_INFO name={props.name} cc={cls.cc} sms={cls.sms}",
            flush=True,
        )

    def test_01_fallback_guards_and_tactic_selection(self):
        # Prefill / large M must cleanly fall back to CUTLASS.
        self.assertIsNone(select_nvfp4_splitk_tactic(512, 6656, 7168, sms=self.sms))
        self.assertIsNone(select_nvfp4_splitk_tactic(8960, 6656, 7168, sms=self.sms))
        # Unaligned or tiny K (< 128) must cleanly fall back; K=128 uses cta_k=128.
        self.assertIsNone(select_nvfp4_splitk_tactic(128, 1536, 64, sms=self.sms))
        self.assertIsNone(select_nvfp4_splitk_tactic(128, 1536, 192, sms=self.sms))
        self.assertEqual(
            select_nvfp4_splitk_tactic(128, 1536, 128, sms=148),
            Nvfp4SplitKTactic(cta_n=64, split_k=1, ab_stages=2, cta_k=128),
        )
        # Wave-occupancy selection on 148-SM SM103.
        self.assertEqual(
            select_nvfp4_splitk_tactic(128, 6656, 7168, sms=148),
            Nvfp4SplitKTactic(cta_n=64, split_k=1, ab_stages=7),
        )
        self.assertEqual(
            select_nvfp4_splitk_tactic(128, 4096, 7168, sms=148),
            Nvfp4SplitKTactic(cta_n=64, split_k=2, ab_stages=6),
        )
        self.assertEqual(
            select_nvfp4_splitk_tactic(128, 18432, 1536, sms=148),
            Nvfp4SplitKTactic(cta_n=128, split_k=1, ab_stages=5),
        )
        self.assertEqual(
            select_nvfp4_splitk_tactic(64, 6656, 7168, sms=148),
            Nvfp4SplitKTactic(cta_n=64, split_k=2, ab_stages=6),
        )
        self.assertEqual(
            select_nvfp4_splitk_tactic(32, 4096, 7168, sms=148),
            Nvfp4SplitKTactic(cta_n=64, split_k=4, ab_stages=5),
        )
        # Non-128-multiple N (e.g. 32-padded RowScale projections) must dispatch cleanly.
        self.assertEqual(
            select_nvfp4_splitk_tactic(128, 6560, 7168, sms=148),
            Nvfp4SplitKTactic(cta_n=64, split_k=1, ab_stages=7),
        )
        self.assertEqual(
            select_nvfp4_splitk_tactic(128, 4032, 7168, sms=148),
            Nvfp4SplitKTactic(cta_n=64, split_k=2, ab_stages=6),
        )
        self.assertEqual(
            select_nvfp4_splitk_tactic(128, 3648, 7168, sms=148),
            Nvfp4SplitKTactic(cta_n=64, split_k=2, ab_stages=6),
        )
        self.assertIsNone(select_nvfp4_splitk_tactic(128, 100, 7168, sms=148))
        # Contract guards: short scale buffers, non-1B scale dtype, and host tensors must fail closed.
        a_c, a_s, s_a, b_c, b_s, s_w = _make_nvfp4_inputs(
            32, 4096, 1024, True, self.device
        )
        out = torch.empty(32, 4096, device=self.device, dtype=torch.bfloat16)
        self.assertTrue(can_run_nvfp4_splitk(a_c, b_c, a_s, b_s, s_a, s_w, out))
        self.assertFalse(can_run_nvfp4_splitk(a_c, b_c, a_s[:-1].contiguous(), b_s, s_a, s_w, out))
        self.assertFalse(can_run_nvfp4_splitk(a_c, b_c, a_s, b_s[:-1].contiguous(), s_a, s_w, out))
        self.assertFalse(can_run_nvfp4_splitk(a_c, b_c, a_s.to(torch.int16), b_s, s_a, s_w, out))
        self.assertFalse(can_run_nvfp4_splitk(a_c, b_c, a_s, b_s, s_a.cpu(), s_w, out))

    def test_02_parity_target_shapes_and_splitk(self):
        if self.cc[0] != 10:
            self.skipTest(f"Requires SM10x, got {self.cc}")
        cases = [
            ("RowScale_128x6656x7168", 128, 6656, 7168, True, [(64, 1, 7), (128, 2, 5)]),
            ("RowScale_128x4096x7168", 128, 4096, 7168, True, [(64, 2, 6), (128, 2, 5), (128, 4, 4)]),
            ("DualScale_128x18432x1536", 128, 18432, 1536, False, [(128, 1, 5), (128, 2, 5)]),
        ]
        for label, m, n, k, row_scale, tactics in cases:
            a_codes, a_scales, s_a, b_codes, b_scales, s_w = _make_nvfp4_inputs(
                m, n, k, row_scale, self.device
            )
            ref = _run_cutlass_ref(
                a_codes, a_scales, s_a, b_codes, b_scales, s_w, row_scale
            )
            for cta_n, sk, stg in tactics:
                out = torch.empty(m, n, device=self.device, dtype=torch.bfloat16)
                tactic = Nvfp4SplitKTactic(cta_n=cta_n, split_k=sk, ab_stages=stg)
                res = run_nvfp4_splitk_gemm(
                    a_codes, b_codes, a_scales, b_scales, s_a, s_w, out, tactic=tactic
                )
                self.assertIsNotNone(res)
                max_abs, rel, cos = _err_metrics(out, ref)
                print(
                    f"PARITY {label} n{cta_n}_sk{sk}_s{stg}: max_abs={max_abs:.6f} rel={rel:.6f} cos={cos:.8f}",
                    flush=True,
                )
                self.assertGreater(cos, 0.9999)
                self.assertLess(rel, 5e-3)

    def test_03_parity_small_and_unaligned_m_plus_oob_canary(self):
        if self.cc[0] != 10:
            self.skipTest(f"Requires SM10x, got {self.cc}")
        for row_scale in (True, False):
            for m in (1, 4, 16, 17, 32, 48, 63, 64, 80, 81, 128):
                n, k = 4096, 2048
                a_codes, a_scales, s_a, b_codes, b_scales, s_w = _make_nvfp4_inputs(
                    m, n, k, row_scale, self.device, seed=100 + m
                )
                ref = _run_cutlass_ref(
                    a_codes, a_scales, s_a, b_codes, b_scales, s_w, row_scale
                )
                pad_rows = 16
                sentinel = -1234.0
                buf = torch.full(
                    (m + pad_rows, n),
                    sentinel,
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                out_view = buf[:m]
                self.assertTrue(
                    can_run_nvfp4_splitk(
                        a_codes, b_codes, a_scales, b_scales, s_a, s_w, out_view
                    )
                )
                res = run_nvfp4_splitk_gemm(
                    a_codes, b_codes, a_scales, b_scales, s_a, s_w, out_view
                )
                self.assertIsNotNone(res)
                self.assertTrue(
                    torch.equal(buf[m:], torch.full_like(buf[m:], sentinel)),
                    f"OOB write detected for row_scale={row_scale} m={m}",
                )
                max_abs, rel, cos = _err_metrics(out_view, ref)
                if m in (1, 17, 63, 81, 128):
                    print(
                        f"EDGE_M row_scale={row_scale} m={m}: max_abs={max_abs:.6f} rel={rel:.6f} cos={cos:.8f}",
                        flush=True,
                    )
                self.assertGreater(cos, 0.9999)
                self.assertLess(rel, 5e-3)

    def test_04_cuda_graph_capture_and_replay_parity(self):
        if self.cc[0] != 10:
            self.skipTest(f"Requires SM10x, got {self.cc}")
        warmup_nvfp4_splitk(self.device)
        for row_scale, (m, n, k) in (
            (True, (128, 6656, 7168)),
            (True, (128, 4096, 7168)),
            (False, (128, 18432, 1536)),
        ):
            a_codes, a_scales, s_a, b_codes, b_scales, s_w = _make_nvfp4_inputs(
                m, n, k, row_scale, self.device, seed=7
            )
            out = torch.empty(m, n, device=self.device, dtype=torch.bfloat16)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                res = run_nvfp4_splitk_gemm(
                    a_codes, b_codes, a_scales, b_scales, s_a, s_w, out
                )
                self.assertIsNotNone(res)
            torch.cuda.synchronize()

            a2, as2, sa2, _, _, _ = _make_nvfp4_inputs(
                m, n, k, row_scale, self.device, seed=99
            )
            a_codes.copy_(a2)
            a_scales.copy_(as2)
            s_a.copy_(sa2)
            g.replay()
            torch.cuda.synchronize()

            ref = _run_cutlass_ref(
                a_codes, a_scales, s_a, b_codes, b_scales, s_w, row_scale
            )
            max_abs, rel, cos = _err_metrics(out, ref)
            print(
                f"CUDAGRAPH row_scale={row_scale} shape=({m},{n},{k}): max_abs={max_abs:.6f} rel={rel:.6f} cos={cos:.8f}",
                flush=True,
            )
            self.assertGreater(cos, 0.9999)
            self.assertLess(rel, 5e-3)

    def test_05_fp4_linear_end_to_end_dispatch(self):
        if self.cc[0] != 10:
            self.skipTest(f"Requires SM10x, got {self.cc}")
        qcfg = ModelOptFp4Config(
            bits=4, group_size=16, is_quanted=False, activation_scheme="dynamic"
        )
        # Eligible low-M shape must hit run_nvfp4_splitk_gemm without touching select_runner.
        a_codes, a_scales, s_a, b_codes, b_scales, s_w = _make_nvfp4_inputs(
            128, 4096, 7168, True, self.device, seed=31
        )
        ref = _run_cutlass_ref(a_codes, a_scales, s_a, b_codes, b_scales, s_w, True)
        linear = CudaFp4GEMMLinear(
            b_codes, b_scales, quant_config=qcfg, weight_scale_2=s_w
        )
        with patch(
            "rtp_llm.models_py.kernels.cuda.fp4_kernel.flashinfer_dual_scale.select_runner",
            side_effect=AssertionError("CUTLASS fallback should not run for low-M shape"),
        ):
            out = linear.forward_quantized(Fp4Activation(a_codes, a_scales, s_a))
        max_abs, rel, cos = _err_metrics(out, ref)
        print(
            f"LINEAR_E2E low_m (128x4096x7168): max_abs={max_abs:.6f} rel={rel:.6f} cos={cos:.8f}",
            flush=True,
        )
        self.assertGreater(cos, 0.9999)
        self.assertLess(rel, 5e-3)

        # Prefill shape (M=256 > 128) must cleanly fall back to CUTLASS.
        pa, pas, psa, pb, pbs, psw = _make_nvfp4_inputs(
            256, 4096, 1024, False, self.device, seed=32
        )
        pref_ref = _run_cutlass_ref(pa, pas, psa, pb, pbs, psw, False)
        pref_linear = CudaFp4GEMMLinear(
            pb, pbs, quant_config=qcfg, weight_scale_2=psw
        )
        pref_out = pref_linear.forward_quantized(Fp4Activation(pa, pas, psa))
        max_abs_p, rel_p, cos_p = _err_metrics(pref_out, pref_ref)
        print(
            f"LINEAR_E2E prefill_fallback (256x4096x1024): max_abs={max_abs_p:.6f} rel={rel_p:.6f} cos={cos_p:.8f}",
            flush=True,
        )
        self.assertGreater(cos_p, 0.9999)

        # Partial-N (N % 128 != 0, N % 32 == 0) via real PackedNvfp4Activation.unpack()
        # + flat tail OOB canary + assert CUTLASS select_runner is NEVER called.
        for label, m, n, k in (
            ("packed_N6560", 128, 6560, 7168),
            ("packed_N6432", 128, 6432, 7168),
            ("packed_N4032", 128, 4032, 7168),
            ("packed_N3648", 128, 3648, 7168),
            ("packed_M63_N160", 63, 160, 1024),
            ("packed_M17_N96", 17, 96, 1024),
        ):
            ac, asc, sa, bc, bsc, sw = _make_nvfp4_inputs(
                m, n, k, True, self.device, seed=200 + n
            )
            pkt = PackedNvfp4Activation.empty(m, k, self.device, rowwise=True)
            unpacked = pkt.unpack(pkt.wire)
            unpacked.values.copy_(ac)
            unpacked.block_scales.copy_(asc.view(torch.uint8).reshape(-1))
            unpacked.scale.copy_(sa)
            act = pkt.unpack(pkt.wire)

            ref_n = _run_cutlass_ref(
                act.values, act.block_scales, act.scale, bc, bsc, sw, True
            )
            sentinel = -1234.0
            flat_buf = torch.full(
                (m * n + 256,), sentinel, device=self.device, dtype=torch.bfloat16
            )
            out_view = flat_buf[: m * n].view(m, n)
            lin = CudaFp4GEMMLinear(
                bc, bsc, quant_config=qcfg, weight_scale_2=sw
            )
            with patch(
                "rtp_llm.models_py.kernels.cuda.fp4_kernel.flashinfer_dual_scale.select_runner",
                side_effect=AssertionError(f"CUTLASS fallback hit for {label}"),
            ):
                lin.forward_quantized(act, out=out_view)
            self.assertTrue(
                torch.equal(
                    flat_buf[m * n :], torch.full_like(flat_buf[m * n :], sentinel)
                ),
                f"OOB write detected for partial-N {label}",
            )
            max_abs_n, rel_n, cos_n = _err_metrics(out_view, ref_n)
            print(
                f"PACKED_PARTIAL_N {label} ({m}x{n}x{k}): "
                f"max_abs={max_abs_n:.6f} rel={rel_n:.6f} cos={cos_n:.8f}",
                flush=True,
            )
            self.assertGreater(cos_n, 0.9999)
            self.assertLess(rel_n, 5e-3)

    def test_06_l2_cold_cuda_graph_benchmark(self):
        if self.cc[0] != 10:
            self.skipTest(f"Requires SM10x, got {self.cc}")
        from flashinfer.gemm import gemm_base

        shapes = [
            ("RowScale_128x6560x7168", 128, 6560, 7168, True),
            ("RowScale_128x4032x7168", 128, 4032, 7168, True),
            ("DualScale_128x18432x1536", 128, 18432, 1536, False),
            ("RowScale_64x6656x7168", 64, 6656, 7168, True),
            ("RowScale_32x4096x7168", 32, 4096, 7168, True),
        ]
        ws = torch.empty(
            gemm_base.DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device=self.device
        )
        for name, m, n, k, row_scale in shapes:
            a_codes, a_scales, s_a, weights = _make_cold_pool(
                m, n, k, row_scale, self.device
            )
            num_copies = len(weights)
            w_mb = (n * (k // 2) + n * (k // 16)) / 1e6
            out = torch.empty(m, n, device=self.device, dtype=torch.bfloat16)

            runner = _runner(self.cc, row_scale)

            def call_cutlass(idx, _r=runner, _w=weights):
                bc, bs, sw = _w[idx]
                _r(
                    inputs=[
                        a_codes,
                        bc,
                        a_scales,
                        bs,
                        s_a,
                        torch.bfloat16,
                        out,
                        16,
                        True,
                        ws,
                        sw,
                    ],
                    tactic=0,
                )

            cutlass_us = _bench_cuda_graph(call_cutlass, num_copies)
            cutlass_tb = w_mb / (cutlass_us * 1e-3) / 1000.0

            tactic = select_nvfp4_splitk_tactic(m, n, k, sms=self.sms)

            def call_splitk(idx, _w=weights):
                bc, bs, sw = _w[idx]
                run_nvfp4_splitk_gemm(a_codes, bc, a_scales, bs, s_a, sw, out)

            splitk_us = _bench_cuda_graph(call_splitk, num_copies)
            splitk_tb = w_mb / (splitk_us * 1e-3) / 1000.0
            print(
                f"BENCH {name} ({w_mb:.2f}MB): "
                f"cutlass_t0={cutlass_us:.2f}us({cutlass_tb:.2f}TB/s) | "
                f"auto(n{tactic.cta_n}_sk{tactic.split_k}_s{tactic.ab_stages})="
                f"{splitk_us:.2f}us({splitk_tb:.2f}TB/s, {cutlass_us/splitk_us:.2f}x)",
                flush=True,
            )


    def test_07_k128_kda_fb_correctness_and_pdl_benchmark(self):
        if self.cc[0] != 10:
            self.skipTest(f"Requires SM10x, got {self.cc}")
        from flashinfer.gemm import gemm_base
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        # Verify Prefill M > 128 still returns None (stays on CUTLASS SM103 tactic=18)
        self.assertIsNone(select_nvfp4_splitk_tactic(512, 1536, 128, sms=self.sms))
        self.assertIsNone(select_nvfp4_splitk_tactic(71680, 1536, 128, sms=self.sms))

        ws = torch.empty(
            gemm_base.DEFAULT_WORKSPACE_SIZE, dtype=torch.uint8, device=self.device
        )

        # Correctness across K=128 / K=256 / partial-M / partial-N / DualScale + RowScale
        for label, m, n, k, row_scale in (
            ("DualScale_KDA_fb_128x1536x128", 128, 1536, 128, False),
            ("DualScale_KDA_fb_16x1536x128", 16, 1536, 128, False),
            ("DualScale_KDA_fb_64x1536x128", 64, 1536, 128, False),
            ("DualScale_KDA_fb_96x1536x128", 96, 1536, 128, False),
            ("RowScale_128x1536x128", 128, 1536, 128, True),
            ("DualScale_128x1536x256", 128, 1536, 256, False),
            ("DualScale_PartialN_128x1504x128", 128, 1504, 128, False),
        ):
            tactic = select_nvfp4_splitk_tactic(m, n, k, sms=self.sms)
            self.assertIsNotNone(tactic, f"Expected tactic for {label}")
            self.assertEqual(tactic.cta_k, 128)
            a_codes, a_scales, s_a, weights = _make_cold_pool(
                m, n, k, row_scale, self.device, target_bytes=2 * 1024 * 1024
            )
            bc, bs, sw = weights[0]
            ref = torch.empty(m, n, device=self.device, dtype=torch.bfloat16)
            runner = _runner(self.cc, row_scale)
            runner(
                inputs=[
                    a_codes, bc, a_scales, bs, s_a, torch.bfloat16, ref, 16, True, ws, sw,
                ],
                tactic=0,
            )
            sentinel = 13.5
            flat_buf = torch.full(
                (m * n + 256,), sentinel, dtype=torch.bfloat16, device=self.device
            )
            out = flat_buf[: m * n].view(m, n)
            res = run_nvfp4_splitk_gemm(a_codes, bc, a_scales, bs, s_a, sw, out)
            self.assertIsNotNone(res)
            torch.cuda.synchronize()
            self.assertTrue(
                torch.equal(
                    flat_buf[m * n :], torch.full_like(flat_buf[m * n :], sentinel)
                ),
                f"OOB write detected for {label}",
            )
            max_abs, rel, cos = _err_metrics(out, ref)
            print(
                f"K128_PARITY {label} (n{tactic.cta_n}_k{tactic.cta_k}_sk{tactic.split_k}_s{tactic.ab_stages}): "
                f"max_abs={max_abs:.6f} rel={rel:.6f} cos={cos:.8f}",
                flush=True,
            )
            self.assertGreater(cos, 0.9999)
            self.assertLess(rel, 5e-3)

        # Standalone + Chained (nvfp4_quantize_strided_from_amax + f_b) L2-cold benchmark
        m, n, k = 128, 1536, 128
        a_codes, a_scales, s_a, weights = _make_cold_pool(
            m, n, k, False, self.device, target_bytes=128 * 1024 * 1024
        )
        num_copies = len(weights)
        w_mb = (n * (k // 2) + n * (k // 16)) / 1e6
        out = torch.empty(m, n, device=self.device, dtype=torch.bfloat16)
        runner = _runner(self.cc, False)
        tactic = select_nvfp4_splitk_tactic(m, n, k, sms=self.sms)

        def call_cutlass(idx, _r=runner, _w=weights):
            bc, bs, sw = _w[idx]
            _r(
                inputs=[
                    a_codes, bc, a_scales, bs, s_a, torch.bfloat16, out, 16, True, ws, sw,
                ],
                tactic=0,
            )

        def call_splitk_pdl(idx, _w=weights):
            bc, bs, sw = _w[idx]
            run_nvfp4_splitk_gemm(a_codes, bc, a_scales, bs, s_a, sw, out, enable_pdl=True)

        def call_splitk_nopdl(idx, _w=weights):
            bc, bs, sw = _w[idx]
            run_nvfp4_splitk_gemm(a_codes, bc, a_scales, bs, s_a, sw, out, enable_pdl=False)

        cutlass_us = _bench_cuda_graph(call_cutlass, num_copies)
        splitk_pdl_us = _bench_cuda_graph(call_splitk_pdl, num_copies)
        splitk_nopdl_us = _bench_cuda_graph(call_splitk_nopdl, num_copies)
        print(
            f"BENCH KDA_fb_128x1536x128_STANDALONE ({w_mb:.3f}MB, {num_copies} copies): "
            f"cutlass_t0={cutlass_us:.2f}us | splitk_pdl={splitk_pdl_us:.2f}us ({cutlass_us/splitk_pdl_us:.2f}x) | "
            f"splitk_nopdl={splitk_nopdl_us:.2f}us ({cutlass_us/splitk_nopdl_us:.2f}x)",
            flush=True,
        )

        # Chained strided quantize (from KDA fused [128, 6288] stride) + f_b GEMM
        fused_kda = torch.randn((m, 6288), dtype=torch.bfloat16, device=self.device)
        fa_strided = fused_kda[:, 6144 : 6144 + 128]
        partials = torch.empty(self.sms * 4, dtype=torch.float32, device=self.device)
        q_vals = torch.empty((m, k // 2), dtype=torch.uint8, device=self.device)
        q_sf = torch.empty((128, k // 16), dtype=torch.uint8, device=self.device)
        q_gs = torch.empty((1,), dtype=torch.float32, device=self.device)

        def call_quant_only(idx):
            rtp_llm_ops.nvfp4_quantize_strided_from_amax(
                fa_strided, partials, q_vals, q_sf, q_gs, True
            )

        def call_chain_cutlass(idx, _r=runner, _w=weights):
            rtp_llm_ops.nvfp4_quantize_strided_from_amax(
                fa_strided, partials, q_vals, q_sf, q_gs, True
            )
            bc, bs, sw = _w[idx]
            _r(
                inputs=[
                    q_vals, bc, q_sf, bs, q_gs, torch.bfloat16, out, 16, True, ws, sw,
                ],
                tactic=0,
            )

        def call_chain_splitk_pdl(idx, _w=weights):
            rtp_llm_ops.nvfp4_quantize_strided_from_amax(
                fa_strided, partials, q_vals, q_sf, q_gs, True
            )
            bc, bs, sw = _w[idx]
            run_nvfp4_splitk_gemm(q_vals, bc, q_sf, bs, q_gs, sw, out, enable_pdl=True)

        def call_chain_splitk_nopdl(idx, _w=weights):
            rtp_llm_ops.nvfp4_quantize_strided_from_amax(
                fa_strided, partials, q_vals, q_sf, q_gs, True
            )
            bc, bs, sw = _w[idx]
            run_nvfp4_splitk_gemm(q_vals, bc, q_sf, bs, q_gs, sw, out, enable_pdl=False)

        q_us = _bench_cuda_graph(call_quant_only, min(num_copies, 64))
        ch_cut_us = _bench_cuda_graph(call_chain_cutlass, num_copies)
        ch_sk_pdl_us = _bench_cuda_graph(call_chain_splitk_pdl, num_copies)
        ch_sk_np_us = _bench_cuda_graph(call_chain_splitk_nopdl, num_copies)
        t_n128 = Nvfp4SplitKTactic(cta_n=128, split_k=1, ab_stages=2, cta_k=128)
        def call_chain_n128_pdl(idx, _w=weights):
            rtp_llm_ops.nvfp4_quantize_strided_from_amax(
                fa_strided, partials, q_vals, q_sf, q_gs, True
            )
            bc, bs, sw = _w[idx]
            run_nvfp4_splitk_gemm(
                q_vals, bc, q_sf, bs, q_gs, sw, out, tactic=t_n128, enable_pdl=True
            )
        ch_n128_us = _bench_cuda_graph(call_chain_n128_pdl, num_copies)
        print(
            f"BENCH KDA_fb_CHAIN_128x1536x128: quant_only={q_us:.2f}us | "
            f"quant+cutlass={ch_cut_us:.2f}us | quant+splitk_n64_pdl={ch_sk_pdl_us:.2f}us "
            f"({ch_cut_us/ch_sk_pdl_us:.2f}x, saved={ch_cut_us - ch_sk_pdl_us:.2f}us/layer, "
            f"69L={69*(ch_cut_us - ch_sk_pdl_us)/1000.0:.3f}ms/step) | "
            f"quant+splitk_n128_pdl={ch_n128_us:.2f}us | "
            f"quant+splitk_nopdl={ch_sk_np_us:.2f}us",
            flush=True,
        )


    def test_phase2_tp4_tp8_m32_to_256_parity_and_sweep(self):
        from rtp_llm.models_py.kernels.cuda.fp4_kernel.flashinfer_dual_scale import (
            _runner,
            _tactic_count,
        )

        cap = torch.cuda.get_device_capability(self.device)
        num_tactics = _tactic_count(cap, True)
        ws = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=self.device)

        # 1. Verify M=192, 256 parity on 1-wave shapes (TP4_DSA_in, TP8_KDA_in, TP8_DSA_in)
        for m, n, k, row_scale in (
            (192, 6144, 7168, True),
            (256, 6144, 7168, True),
            (192, 6656, 7168, True),
            (256, 4096, 7168, True),
            (200, 4032, 7168, True),
        ):
            a_codes, a_scales, s_a, b_codes, b_scales, s_w = _make_nvfp4_inputs(
                m, n, k, row_scale, self.device
            )
            ref = torch.empty((m, n), dtype=torch.bfloat16, device=self.device)
            _runner(cap, row_scale)(
                inputs=[a_codes, b_codes, a_scales, b_scales, s_a, torch.bfloat16, ref, 16, True, ws, s_w],
                tactic=0,
            )
            out = torch.empty_like(ref)
            res = run_nvfp4_splitk_gemm(a_codes, b_codes, a_scales, b_scales, s_a, s_w, out)
            self.assertIsNotNone(res)
            max_abs, rel, cos = _err_metrics(out, ref)
            self.assertGreater(cos, 0.9999, f"parity M={m} N={n} K={k} cos={cos} max_abs={max_abs}")
        # Verify >1-wave shapes cleanly return None to hand off to SM103 CUTLASS
        self.assertIsNone(select_nvfp4_splitk_tactic(128, 36864, 1536, sms=self.sms))
        self.assertIsNone(select_nvfp4_splitk_tactic(192, 13312, 7168, sms=self.sms))
        self.assertIsNone(select_nvfp4_splitk_tactic(256, 13312, 7168, sms=self.sms))
        from rtp_llm.models_py.kernels.cuda.fp4_kernel.flashinfer_dual_scale import (
            _default_sm103_tactic,
        )
        self.assertEqual(_default_sm103_tactic(256, 13312, 7168, 63), 2)
        self.assertEqual(_default_sm103_tactic(192, 36864, 1536, 63), 25)
        self.assertEqual(_default_sm103_tactic(256, 3072, 128, 63), -1)
        self.assertEqual(_default_sm103_tactic(128, 36864, 1536, 63), -1)
        self.assertEqual(_default_sm103_tactic(71680, 1536, 128, 63), 18)
        print("PHASE2_NVFP4_TP4_PARITY_AND_GUARDS: PASS", flush=True)

        # 2. Sweep CUTLASS SM103 tactics (for _default_sm103_tactic 128 < M < 512!) + SplitK vs CUTLASS
        probe_tactics = [t for t in (0, 2, 25) if t < num_tactics]
        shapes = (
            ("TP4_KDA_in", 13312, 7168, True, (128, 192, 256, 384)),
            ("TP4_DSA_in", 6144, 7168, True, (128, 192, 256, 384)),
            ("TP4_DSA_qb", 36864, 1536, True, (64, 128, 192, 256, 384)),
            ("TP4_KDA_fb", 3072, 128, False, (128, 192, 256, 384)),
            ("TP8_DSA_in", 4096, 7168, True, (192, 256)),
            ("TP8_DSA_qb", 18432, 1536, True, (192, 256, 384)),
        )
        for tag, n, k, row_scale, ms in shapes:
            r_cur = _runner(cap, row_scale)
            w_bytes = n * (k // 2) + n * (k // 16)
            _, _, _, weights = _make_cold_pool(32, n, k, row_scale, self.device)
            num_copies = len(weights)
            for m in ms:
                a_codes, a_scales, s_a, _, _, _ = _make_nvfp4_inputs(
                    m, 128, k, row_scale, self.device
                )
                out = torch.empty((m, n), dtype=torch.bfloat16, device=self.device)
                best_us, best_t, cut0_us, cut2_us, cut25_us = 1e9, 0, 1e9, 1e9, 1e9
                for tac in probe_tactics:
                    def _run_cut(idx, _t=tac, _w=weights, _r=r_cur):
                        bc, bs, sw = _w[idx]
                        _r(inputs=[a_codes, bc, a_scales, bs, s_a, torch.bfloat16, out, 16, True, ws, sw], tactic=_t)
                    try:
                        us = _bench_cuda_graph(_run_cut, num_copies, iters=10, warmup=2)
                    except Exception:
                        continue
                    if tac == 0:
                        cut0_us = us
                    if tac == 2:
                        cut2_us = us
                    if tac == 25:
                        cut25_us = us
                    if us < best_us:
                        best_us, best_t = us, tac
                sel_t = select_nvfp4_splitk_tactic(m, n, k, sms=self.sms)
                sk_str = "fallback_cutlass"
                if sel_t is not None:
                    def _run_sk(idx, _ct=sel_t, _w=weights):
                        bc, bs, sw = _w[idx]
                        run_nvfp4_splitk_gemm(a_codes, bc, a_scales, bs, s_a, sw, out, tactic=_ct, enable_pdl=True)
                    us_sk = _bench_cuda_graph(_run_sk, num_copies, iters=10, warmup=2)
                    sk_str = f"sk(n={sel_t.cta_n},sk={sel_t.split_k},k={sel_t.cta_k})={us_sk:.2f}us"

                print(
                    f"SWEEP2 {tag:10s} M={m:3d} ({w_bytes/1e6:5.1f}MB): "
                    f"t0={cut0_us:6.2f} t2={cut2_us:6.2f} t25={cut25_us:6.2f} best(t={best_t:2d})={best_us:6.2f}us | {sk_str}",
                    flush=True,
                )


if __name__ == "__main__":
    unittest.main()
