"""Accuracy and 1xSM103 microbenchmark for native AttnRes (K3.1 Prefill + Decode)."""

import unittest

import torch

from rtp_llm.ops.compute_ops import rtp_llm_ops


def _packet_bytes(num_tokens: int, hidden: int = 7168, rowwise: bool = True) -> int:
    padded = (num_tokens + 127) // 128 * 128
    scale_bytes = ((num_tokens + 3) // 4 * 16) if rowwise else 16
    return num_tokens * (hidden // 2) + padded * (hidden // 16) + scale_bytes


def _bench_us(fn, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    times.sort()
    return times[len(times) // 2]


class AttnResPerfTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required")
        torch.cuda.set_device(0)
        props = torch.cuda.get_device_properties(0)
        print(
            f"[DEVICE] name={props.name} sm={props.major}.{props.minor} "
            f"sms={props.multi_processor_count}",
            flush=True,
        )

    def _make_inputs(self, tokens: int, seed: int = 123):
        g = torch.Generator(device="cuda").manual_seed(seed)
        H = 7168
        prefix = torch.randn(tokens, H, device="cuda", dtype=torch.bfloat16, generator=g)
        delta = (
            torch.randn(tokens, H, device="cuda", dtype=torch.bfloat16, generator=g)
            * 0.2
        )
        shared = (
            torch.randn(tokens, H, device="cuda", dtype=torch.bfloat16, generator=g)
            * 0.15
        )
        blocks = torch.randn(tokens, 9, H, device="cuda", dtype=torch.bfloat16, generator=g)
        norm_w = (
            torch.randn(H, device="cuda", dtype=torch.bfloat16, generator=g) * 0.7
        )
        qk_w = (
            torch.randn(H, device="cuda", dtype=torch.bfloat16, generator=g) * 0.01
        )
        out_norm_w = (
            1.0
            + torch.randn(H, device="cuda", dtype=torch.bfloat16, generator=g) * 0.1
        ).bfloat16()
        return prefix, delta, shared, blocks, norm_w, qk_w, out_norm_w

    def test_shared_delta_rowwise_nvfp4_exact_parity(self):
        """Verify shared_delta + rowwise NVFP4 matches pre-summed (delta + shared) bit-exactly."""
        # First invoke shared_delta=None then shared_delta!=None for every active=0..8
        # to verify max dynamic SMEM attribute configuration across transitions.
        for active in range(9):
            for tokens, write in ((1, -1), (16, active), (128, -1), (1024, -1)):
                if tokens == 1024 and active not in (0, 2, 7, 8):
                    continue
                prefix, delta, shared, blocks, norm_w, qk_w, out_norm_w = (
                    self._make_inputs(tokens, seed=42 + tokens + active)
                )
                # Ensure BF16 two-step rounding edge case is exercised
                prefix[:, 0] = -1.0
                delta[:, 0] = 1.0
                shared[:, 0] = 1.0 / 256.0

                ref_prefix = prefix.clone()
                ref_blocks = blocks.clone()
                ref_out = torch.empty_like(prefix)
                ref_pkt = torch.zeros(
                    _packet_bytes(tokens), device="cuda", dtype=torch.uint8
                )
                rtp_llm_ops.attn_res(
                    ref_prefix,
                    (delta + shared).contiguous(),
                    ref_blocks,
                    norm_w,
                    qk_w,
                    out_norm_w,
                    ref_out,
                    active,
                    write,
                    1e-6,
                    1e-5,
                    nvfp4_packet=ref_pkt,
                    nvfp4_rowwise=True,
                )

                got_prefix = prefix.clone()
                got_blocks = blocks.clone()
                got_out = torch.empty_like(prefix)
                got_pkt = torch.zeros(
                    _packet_bytes(tokens), device="cuda", dtype=torch.uint8
                )
                rtp_llm_ops.attn_res(
                    got_prefix,
                    delta,
                    got_blocks,
                    norm_w,
                    qk_w,
                    out_norm_w,
                    got_out,
                    active,
                    write,
                    1e-6,
                    1e-5,
                    shared_delta=shared,
                    nvfp4_packet=got_pkt,
                    nvfp4_rowwise=True,
                )
                torch.cuda.synchronize()
                torch.testing.assert_close(got_prefix, ref_prefix, rtol=0, atol=0)
                torch.testing.assert_close(got_blocks, ref_blocks, rtol=0, atol=0)
                torch.testing.assert_close(got_pkt, ref_pkt, rtol=0, atol=0)
        print("[PASS] shared_delta + rowwise NVFP4 0-ULP bit-exact across all shapes!", flush=True)

    def test_shared_delta_rowwise_nvfp4_cuda_graph(self):
        """Verify CUDA Graph capture/replay with TMA shared_delta + rowwise NVFP4."""
        tokens = 128
        prefix, delta, shared, blocks, norm_w, qk_w, out_norm_w = self._make_inputs(
            tokens, seed=777
        )
        orig_prefix, orig_blocks = prefix.clone(), blocks.clone()
        out = torch.empty_like(prefix)
        pkt = torch.zeros(_packet_bytes(tokens), device="cuda", dtype=torch.uint8)

        def run():
            rtp_llm_ops.attn_res(
                prefix,
                delta,
                blocks,
                norm_w,
                qk_w,
                out_norm_w,
                out,
                7,
                -1,
                1e-6,
                1e-5,
                shared_delta=shared,
                nvfp4_packet=pkt,
                nvfp4_rowwise=True,
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()

        for step in range(2):
            shared.add_(0.0625 * (step + 1))
            ref_prefix = orig_prefix.clone()
            ref_blocks = orig_blocks.clone()
            ref_out = torch.empty_like(prefix)
            ref_pkt = torch.zeros_like(pkt)
            rtp_llm_ops.attn_res(
                ref_prefix,
                (delta + shared).contiguous(),
                ref_blocks,
                norm_w,
                qk_w,
                out_norm_w,
                ref_out,
                7,
                -1,
                1e-6,
                1e-5,
                nvfp4_packet=ref_pkt,
                nvfp4_rowwise=True,
            )
            prefix.copy_(orig_prefix)
            blocks.copy_(orig_blocks)
            pkt.zero_()
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            torch.testing.assert_close(prefix, ref_prefix, rtol=0, atol=0)
            torch.testing.assert_close(pkt, ref_pkt, rtol=0, atol=0)
        print("[PASS] CUDA Graph replay with TMA shared_delta + rowwise NVFP4 0-ULP bit-exact!", flush=True)

    def test_prefill_and_decode_perf(self):
        H = 7168
        # 1) Decomposition at T=8960 (K3.1 Prefill CP8 local tokens)
        T = 8960
        prefix, delta, shared, blocks, norm_w, qk_w, out_norm_w = self._make_inputs(T)
        out = torch.empty_like(prefix)
        pkt = torch.empty(_packet_bytes(T), device="cuda", dtype=torch.uint8)
        fp8_out = torch.empty(T, H, device="cuda", dtype=torch.float8_e4m3fn)
        fp8_scales = torch.empty(H // 512, (T + 3) // 4 * 4, device="cuda", dtype=torch.int32)

        configs = [
            # (label, active, write, use_shared, use_nvfp4, use_fp8)
            ("N8_bf16_noshared", 7, -1, False, False, False),
            ("N8_bf16_shared", 7, -1, True, False, False),
            ("N8_fp8_noshared", 7, -1, False, False, True),
            ("N8_nvfp4_noshared", 7, -1, False, True, False),
            ("N8_nvfp4_shared", 7, -1, True, True, False),
            ("N8_nvfp4_shared_wr", 7, 7, True, True, False),
            ("N2_bf16_noshared", 1, -1, False, False, False),
            ("N2_nvfp4_shared", 1, -1, True, True, False),
            ("N3_bf16_noshared", 2, -1, False, False, False),
            ("N3_nvfp4_shared", 2, -1, True, True, False),
            ("N5_nvfp4_shared", 4, -1, True, True, False),
            ("N7_bf16_noshared", 6, -1, False, False, False),
            ("N7_nvfp4_shared", 6, -1, True, True, False),
            ("N9_bf16_noshared", 8, -1, False, False, False),
            ("N9_nvfp4_shared", 8, -1, True, True, False),
        ]
        print(f"=== PREFILL T={T} H={H} ===", flush=True)
        for label, active, write, use_shared, use_nvfp4, use_fp8 in configs:
            kwargs = {}
            if use_shared:
                kwargs["shared_delta"] = shared
            if use_nvfp4:
                kwargs["nvfp4_packet"] = pkt
                kwargs["nvfp4_rowwise"] = True
            if use_fp8:
                kwargs["fp8_output"] = fp8_out
                kwargs["fp8_scales"] = fp8_scales

            def run():
                rtp_llm_ops.attn_res(
                    prefix,
                    delta,
                    blocks,
                    norm_w,
                    qk_w,
                    out_norm_w,
                    out,
                    active,
                    write,
                    1e-6,
                    1e-5,
                    **kwargs,
                )

            us = _bench_us(run, warmup=6, iters=25)
            print(f"[PREFILL {label:22s}] {us:7.1f} us", flush=True)

        # 2) Decode shapes (T=16, 32, 128)
        print("=== DECODE T=16, 32, 128 ===", flush=True)
        for Td in (16, 32, 128):
            dp, dd, ds, db, dnw, dqw, donw = self._make_inputs(Td, seed=99 + Td)
            dout = torch.empty_like(dp)
            dpkt = torch.empty(_packet_bytes(Td), device="cuda", dtype=torch.uint8)
            for label, active, use_shared, use_nvfp4 in (
                ("N8_bf16_noshared", 7, False, False),
                ("N8_nvfp4_noshared", 7, False, True),
                ("N8_nvfp4_shared", 7, True, True),
                ("N3_nvfp4_shared", 2, True, True),
            ):
                kwargs = {}
                if use_shared:
                    kwargs["shared_delta"] = ds
                if use_nvfp4:
                    kwargs["nvfp4_packet"] = dpkt
                    kwargs["nvfp4_rowwise"] = True

                def run_d():
                    rtp_llm_ops.attn_res(
                        dp, dd, db, dnw, dqw, donw, dout, active, -1, 1e-6, 1e-5, **kwargs
                    )

                us = _bench_us(run_d, warmup=10, iters=40)
                print(f"[DECODE T={Td:3d} {label:18s}] {us:6.1f} us", flush=True)


if __name__ == "__main__":
    unittest.main()
