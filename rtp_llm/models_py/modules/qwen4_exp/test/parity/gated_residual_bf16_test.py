import os
import unittest
from unittest import mock

import torch

from rtp_llm.models_py.modules.hybrid.gated_residual import GatedResidual
from rtp_llm.models_py.modules.qwen4_exp.gated_residual import Qwen4GatedResidual


class GatedResidualBf16Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is required")
        cls.capability = torch.cuda.get_device_capability()
        if cls.capability not in ((10, 3), (12, 0)):
            raise unittest.SkipTest("SM103 or SM120 is required")

    def test_bf16_consumer_preserves_residual_norm_and_projection_boundaries(self):
        torch.manual_seed(1779)

        def random(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.02

        sm103 = self.capability == (10, 3)
        hidden, rank = (8192, 1024) if sm103 else (2560, 320)
        width = 4 * hidden
        weights = (
            random(width),
            random(rank, width),
            random(width, rank),
            random(4, width),
        )
        kwargs = dict(hc_mult=4, norm_eps=1e-6, role="PREFILL")
        baseline = GatedResidual(*weights, **kwargs)
        candidate = Qwen4GatedResidual(*weights, **kwargs)
        for rows in (4, 64, 2048) if sm103 else (7, 4093, 8192, 16384):
            x = random(rows, width)
            s = random(rows, hidden)
            g = random(rows, 4)
            expected = baseline.forward_with_injection(x, s, g)
            actual = candidate.forward_with_injection(x, s, g)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            if sm103 and rows == 4:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = candidate.forward_with_injection(x, s, g)
                x.copy_(random(*x.shape))
                s.copy_(random(*s.shape))
                g.copy_(random(*g.shape))
                graph.replay()
                expected = baseline.forward_with_injection(x, s, g)
                for a, b in zip(captured, expected):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_sm103_wide_prefill_chunked_inplace_parity_and_memory(self):
        if self.capability != (10, 3):
            self.skipTest("SM103 wide prefill path only")
        torch.manual_seed(2026)

        def random(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.02

        hidden, rank = 8192, 1024
        width = 4 * hidden
        rows = 20000  # > _WIDE_PREFILL_CHUNK_ROWS (16384)
        weights = (
            random(width),
            random(rank, width),
            random(width, rank),
            random(4, width),
        )
        kwargs = dict(hc_mult=4, norm_eps=1e-6, role="PREFILL")
        candidate = Qwen4GatedResidual(*weights, **kwargs)
        mixer = GatedResidual(*weights[:3], None, **kwargs)

        x_ref = random(rows, width)
        s = random(rows, hidden)
        g = random(rows, 4)

        # Reference on a small slice to verify exact chunk boundary equivalence.
        check_slices = ((0, 128), (16384 - 64, 16384 + 64), (rows - 128, rows))
        expected_slices = [
            GatedResidual(*weights, **kwargs).forward_with_injection(
                x_ref[a:b].contiguous(), s[a:b].contiguous(), g[a:b].contiguous()
            )
            for a, b in check_slices
        ]

        x_inplace = x_ref.clone()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_alloc = torch.cuda.memory_allocated()
        mixed, residual, gates = candidate.forward_with_injection(
            x_inplace, s, g, inplace=True
        )
        torch.cuda.synchronize()
        peak_extra = torch.cuda.max_memory_allocated() - base_alloc

        self.assertIs(residual, x_inplace)
        for (a, b), (exp_m, exp_r, exp_g) in zip(check_slices, expected_slices):
            torch.testing.assert_close(mixed[a:b], exp_m, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(residual[a:b], exp_r, rtol=0, atol=0)
            torch.testing.assert_close(gates[a:b], exp_g, rtol=1e-2, atol=1e-2)

        # Peak extra allocation must stay well below 3 full [rows, width] buffers:
        # 1 chunk normed + 1 chunk mix_logits (~2 GiB) + mixed output (~0.3 GiB).
        full_wide_bytes = rows * width * 2
        self.assertLess(peak_extra, int(2.5 * full_wide_bytes))

        # Verify chunked standalone forward (no inject, e.g. global mixer).
        mix_out, mix_res, mix_gates = mixer(x_ref)
        self.assertIs(mix_res, x_ref)
        self.assertIsNone(mix_gates)
        for a, b in check_slices:
            ref_m, _, _ = mixer(x_ref[a:b].contiguous())
            torch.testing.assert_close(mix_out[a:b], ref_m, rtol=1e-2, atol=1e-2)

    def test_sm103_chunk_tokens_env_override(self):
        if self.capability != (10, 3):
            self.skipTest("SM103 wide prefill path only")
        torch.manual_seed(2027)

        def random(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.02

        hidden, rank = 8192, 1024
        width = 4 * hidden
        rows = 2048
        weights = (
            random(width),
            random(rank, width),
            random(width, rank),
            random(4, width),
        )
        kwargs = dict(hc_mult=4, norm_eps=1e-6, role="PREFILL")
        candidate = Qwen4GatedResidual(*weights, **kwargs)
        x = random(rows, width)
        s = random(rows, hidden)
        g = random(rows, 4)

        with mock.patch.dict(os.environ, {"RTP_GATED_RESIDUAL_CHUNK_TOKENS": "0"}):
            self.assertEqual(candidate._wide_prefill_chunk_rows(x), 0)
            exp_m, exp_r, exp_g = candidate.forward_with_injection(x, s, g)

        with mock.patch.dict(os.environ, {"RTP_GATED_RESIDUAL_CHUNK_TOKENS": "512"}):
            self.assertEqual(candidate._wide_prefill_chunk_rows(x), 512)
            x_in = x.clone()
            act_m, act_r, act_g = candidate.forward_with_injection(
                x_in, s, g, inplace=True
            )
            self.assertIs(act_r, x_in)
            torch.testing.assert_close(act_m, exp_m, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(act_r, exp_r, rtol=0, atol=0)
            torch.testing.assert_close(act_g, exp_g, rtol=1e-2, atol=1e-2)

        with mock.patch.dict(os.environ, {"RTP_GATED_RESIDUAL_CHUNK_TOKENS": "-1"}):
            with self.assertRaises(ValueError):
                candidate._wide_prefill_chunk_rows(x)


if __name__ == "__main__":
    unittest.main()
