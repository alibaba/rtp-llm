import statistics
import unittest
from unittest.mock import patch

import torch

from rtp_llm.models_py.utils.cutlass import setup_cutlass_import_path

setup_cutlass_import_path()

from cula.kda import chunk_kda
from cula.ops.kda.beta_sigmoid import beta_sigmoid
from fla.ops.kda.gate import kda_gate_chunk_cumsum as fla_kda_gate_chunk_cumsum
from fla.ops.utils.constant import RCP_LN2

from rtp_llm.models_py.modules.factory.attention.cuda_kda_impl import (
    cula_kda_paged_prefill,
    prepare_cula_kda_prefill_metadata,
)
from rtp_llm.models_py.triton_kernels.kda.gate import kda_gate_chunk_cumsum_fast


class TestCulaKdaPrefillPerf(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        torch.manual_seed(42)
        self.device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        print(
            f"[DEVICE] name={props.name} sm={props.major}.{props.minor} "
            f"sms={props.multi_processor_count}"
        )

    def _make_inputs(self, tokens: int, heads: int = 12):
        q = torch.randn((tokens, heads, 128), dtype=torch.bfloat16, device=self.device)
        k = torch.randn((tokens, heads, 128), dtype=torch.bfloat16, device=self.device)
        v = torch.randn((tokens, heads, 128), dtype=torch.bfloat16, device=self.device)
        g = torch.randn((tokens, heads, 128), dtype=torch.bfloat16, device=self.device)
        beta = torch.randn((tokens, heads), dtype=torch.bfloat16, device=self.device)
        a_log = torch.randn((heads,), dtype=torch.float32, device=self.device) * 0.5
        dt_bias = torch.randn((heads, 128), dtype=torch.float32, device=self.device) * 0.5
        # Pre-normalize q, k for qk_normalized=True tests
        q_norm = (
            q.float() * torch.rsqrt(q.float().square().sum(-1, keepdim=True) + 1e-6)
        ).to(torch.bfloat16)
        k_norm = (
            k.float() * torch.rsqrt(k.float().square().sum(-1, keepdim=True) + 1e-6)
        ).to(torch.bfloat16)
        return q, k, q_norm, k_norm, v, g, beta, a_log, dt_bias

    def test_gate_cumsum_and_beta_sigmoid_parity_and_perf(self):
        T, H, S = 71680, 12, 128
        g = torch.randn((1, T, H, S), dtype=torch.bfloat16, device=self.device)
        beta = torch.randn((1, T, H), dtype=torch.bfloat16, device=self.device)
        a_log = torch.randn((H,), dtype=torch.float32, device=self.device) * 0.5
        dt_bias = torch.randn((H, S), dtype=torch.float32, device=self.device) * 0.5

        for lower_bound in (-5.0, None):
            for use_bias in (True, False):
                bias_arg = dt_bias if use_bias else None
                g_ref = fla_kda_gate_chunk_cumsum(
                    g=g,
                    A_log=a_log,
                    dt_bias=bias_arg,
                    scale=RCP_LN2,
                    chunk_size=64,
                    lower_bound=lower_bound,
                )
                b_ref = beta_sigmoid(beta)
                g_fast, b_fast = kda_gate_chunk_cumsum_fast(
                    g=g,
                    A_log=a_log,
                    chunk_size=64,
                    scale=RCP_LN2,
                    dt_bias=bias_arg,
                    lower_bound=lower_bound,
                    beta=beta,
                )
                self.assertEqual(b_fast.dtype, torch.float32)
                db = (b_ref - b_fast).abs().max().item()
                dg = (g_ref - g_fast).abs().max().item()
                self.assertEqual(
                    db, 0.0, f"beta_sigmoid mismatch lb={lower_bound} bias={use_bias}: {db}"
                )
                torch.testing.assert_close(
                    g_fast,
                    g_ref,
                    rtol=1e-5,
                    atol=5e-4,
                    msg=f"gate_cumsum mismatch lb={lower_bound} bias={use_bias}: max_abs={dg}",
                )

        # Benchmark gate+beta on exact K3.1 shape (lower_bound=-5.0)
        def bench(fn):
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
            times = []
            for _ in range(30):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                fn()
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e) * 1000.0)
            return statistics.median(times)

        base_us = bench(
            lambda: (
                beta_sigmoid(beta),
                fla_kda_gate_chunk_cumsum(
                    g=g,
                    A_log=a_log,
                    dt_bias=dt_bias,
                    scale=RCP_LN2,
                    chunk_size=64,
                    lower_bound=-5.0,
                ),
            )
        )
        fast_us = bench(
            lambda: kda_gate_chunk_cumsum_fast(
                g=g,
                A_log=a_log,
                chunk_size=64,
                scale=RCP_LN2,
                dt_bias=dt_bias,
                lower_bound=-5.0,
                beta=beta,
            )
        )
        saved_69l = (base_us - fast_us) * 69.0 / 1000.0
        print(
            f"[GATE+BETA T={T} H={H} S={S}] base={base_us:.1f} us  fast={fast_us:.1f} us  "
            f"speedup={base_us / fast_us:.2f}x  saved_69L={saved_69l:.2f} ms"
        )

    def test_nan_poisoned_ragged_padded_and_mock_fallback(self):
        real_empty_like = torch.empty_like

        def poisoned_empty_like(tensor, *args, **kwargs):
            out = real_empty_like(tensor, *args, **kwargs)
            if out.is_floating_point():
                out.fill_(float("nan"))
            return out

        # Case 1: ragged multi-request + virtual padding request (block=0 -> padding_ranges!)
        lengths = [1, 63, 64, 65, 129, 37]  # last request has block_table=[0] -> padding_ranges
        cu = [0]
        for ln in lengths:
            cu.append(cu[-1] + ln)
        T = cu[-1]
        H = 12
        q, k, q_norm, k_norm, v, g, beta, a_log, dt_bias = self._make_inputs(T, H)
        prefixes = [0, 0, 0, 64, 0, 0]
        max_pages = 4
        tables = []
        nxt = 1
        for i, (ln, pfx) in enumerate(zip(lengths, prefixes)):
            row = [0] * max_pages
            if i < len(lengths) - 1:
                start_p = pfx // 64
                if pfx > 0:
                    row[start_p - 1] = nxt
                    nxt += 1
                n_pages = (ln + 63) // 64
                for p in range(n_pages):
                    row[start_p + p] = nxt
                    nxt += 1
            tables.append(row)

        num_blocks = nxt + 2
        pool_ref = torch.randn((num_blocks, H, 128, 128), dtype=torch.float32, device=self.device) * 0.1
        pool_fast = pool_ref.clone()
        meta_ref = prepare_cula_kda_prefill_metadata(cu, prefixes, tables, 64, pool_ref)
        meta_fast = prepare_cula_kda_prefill_metadata(cu, prefixes, tables, 64, pool_fast)
        self.assertIsNotNone(meta_fast.packed)
        self.assertTrue(len(meta_fast.packed.padding_ranges) > 0)

        for qk_norm in (True, False):
            q_in, k_in = (q_norm, k_norm) if qk_norm else (q, k)
            for lb in (-5.0, -3.0):
                pool_r = pool_ref.clone()
                pool_f = pool_ref.clone()
                # Reference via wrapped chunk_kda (forces original chunk_kda path!)
                with patch("cula.kda.chunk_kda", wraps=chunk_kda) as mock_call:
                    out_ref = cula_kda_paged_prefill(
                        q_in,
                        k_in,
                        v,
                        g,
                        beta,
                        a_log,
                        dt_bias,
                        lb,
                        pool_r,
                        cu,
                        prefixes,
                        tables,
                        64,
                        metadata=meta_ref,
                        qk_normalized=qk_norm,
                    )
                    mock_call.assert_called_once()

                # Fast SM100 path with NaN-poisoned torch.empty_like!
                with patch("torch.empty_like", side_effect=poisoned_empty_like):
                    out_fast = cula_kda_paged_prefill(
                        q_in,
                        k_in,
                        v,
                        g,
                        beta,
                        a_log,
                        dt_bias,
                        lb,
                        pool_f,
                        cu,
                        prefixes,
                        tables,
                        64,
                        metadata=meta_fast,
                        qk_normalized=qk_norm,
                    )

                self.assertFalse(torch.isnan(out_fast).any().item(), "NaN leaked in output!")
                self.assertFalse(torch.isnan(pool_f).any().item(), "NaN leaked in cache!")
                # Check padding_ranges are zeroed
                for s, e in meta_fast.packed.padding_ranges:
                    self.assertEqual(torch.count_nonzero(out_fast[s:e]).item(), 0)
                max_o = (out_ref - out_fast).abs().max().item()
                max_s = (pool_r - pool_f).abs().max().item()
                self.assertLessEqual(
                    max_o,
                    1e-2,
                    f"output diff qk_norm={qk_norm} lb={lb}: {max_o}",
                )
                self.assertLessEqual(
                    max_s,
                    1e-3,
                    f"state diff qk_norm={qk_norm} lb={lb}: {max_s}",
                )
        print("[PASS] NaN-poisoned ragged/padded/mock-fallback tests verified.")

    def test_exact_k31_e2e_cula_prefill_perf(self):
        T, H = 71680, 12
        _, _, q, k, v, g, beta, a_log, dt_bias = self._make_inputs(T, H)
        n_pages = T // 64
        cu = [0, T]
        prefixes = [0]
        tables = [list(range(1, n_pages + 1))]
        pool_ref = torch.zeros((n_pages + 2, H, 128, 128), dtype=torch.bfloat16, device=self.device)
        pool_fast = torch.zeros_like(pool_ref)
        meta_ref = prepare_cula_kda_prefill_metadata(cu, prefixes, tables, 64, pool_ref)
        meta_fast = prepare_cula_kda_prefill_metadata(cu, prefixes, tables, 64, pool_fast)

        real_empty_like = torch.empty_like

        def poisoned_empty_like(tensor, *args, **kwargs):
            out = real_empty_like(tensor, *args, **kwargs)
            if out.is_floating_point():
                out.fill_(float("nan"))
            return out

        with patch("cula.kda.chunk_kda", wraps=chunk_kda):
            out_ref = cula_kda_paged_prefill(
                q, k, v, g, beta, a_log, dt_bias, -5.0, pool_ref, cu, prefixes, tables, 64,
                metadata=meta_ref, qk_normalized=True,
            )
        with patch("torch.empty_like", side_effect=poisoned_empty_like):
            out_fast = cula_kda_paged_prefill(
                q, k, v, g, beta, a_log, dt_bias, -5.0, pool_fast, cu, prefixes, tables, 64,
                metadata=meta_fast, qk_normalized=True,
            )
        self.assertFalse(torch.isnan(out_fast).any().item())
        max_o = (out_ref - out_fast).abs().max().item()
        max_s = (pool_ref - pool_fast).abs().max().item()
        self.assertLessEqual(max_o, 1e-2)
        self.assertLessEqual(max_s, 1e-2)

        def bench(use_wrapped_base: bool) -> float:
            # Keep patch outside timing loop so we measure pure kernel/runtime delta!
            ctx = (
                patch("cula.kda.chunk_kda", side_effect=chunk_kda)
                if use_wrapped_base
                else patch.dict({}, {})
            )
            with ctx:
                for _ in range(5):
                    cula_kda_paged_prefill(
                        q, k, v, g, beta, a_log, dt_bias, -5.0, pool_fast, cu, prefixes, tables, 64,
                        metadata=meta_fast, qk_normalized=True,
                    )
                torch.cuda.synchronize()
                times = []
                for _ in range(15):
                    s = torch.cuda.Event(enable_timing=True)
                    e = torch.cuda.Event(enable_timing=True)
                    s.record()
                    cula_kda_paged_prefill(
                        q, k, v, g, beta, a_log, dt_bias, -5.0, pool_fast, cu, prefixes, tables, 64,
                        metadata=meta_fast, qk_normalized=True,
                    )
                    e.record()
                    torch.cuda.synchronize()
                    times.append(s.elapsed_time(e) * 1000.0)
            return statistics.median(times)

        base_us = bench(True)
        fast_us = bench(False)
        saved_69l = (base_us - fast_us) * 69.0 / 1000.0
        print(
            f"[K3.1 E2E CULA T={T} H={H}] base={base_us:.1f} us  fast={fast_us:.1f} us  "
            f"delta={base_us - fast_us:.1f} us  saved_69L={saved_69l:.2f} ms  "
            f"(max_o={max_o:.6f}, max_s={max_s:.6f})"
        )


if __name__ == "__main__":
    unittest.main()
