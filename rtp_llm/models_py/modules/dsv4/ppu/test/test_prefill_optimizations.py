"""Native Prefill HC numerical acceptance on PPU 1.0 and PPU 1.5."""

import unittest
from types import SimpleNamespace as NS

import torch

from rtp_llm.models_py.modules.dsv4.ppu.hc.ppu_hc import PpuHCUnit
from rtp_llm.models_py.modules.factory.linear.ppu_impl.fp8_linear import (
    quantize_ppu_fp8_activation,
)


def _rand(*shape, dt=torch.bfloat16, dev="cuda"):
    return torch.randn(shape, device=dev, dtype=dt)


def _close(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=0)


class PrefillOperatorsTest(unittest.TestCase):
    @torch.inference_mode()
    def test_hc_prenorm_against_fp32(self):
        from rtp_llm.models_py.modules.dsv4.ppu.hc.ppu_hc_prenorm import (
            tf32_hc_prenorm_gemm,
        )

        torch.manual_seed(890431)
        old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            w = _rand(24, 16384, dt=torch.float32) / 128
            for rows in (1, 65, 257, 512, 513, 1024, 2049, 8192):
                with self.subTest(rows=rows):
                    x = _rand(rows, 16384)
                    out = torch.empty((1, rows, 24), device="cuda")
                    sq = torch.empty((1, rows), device="cuda")
                    tf32_hc_prenorm_gemm(x, w, out, sq)
                    torch.cuda.synchronize()
                    ref, sq_ref = x.float() @ w.t(), x.float().square().sum(dim=1)
                    self.assertTrue(bool(out.isfinite().all()))
                    self.assertLess(float((out[0] - ref).norm() / ref.norm()), 0.002)
                    rel = float((sq[0] - sq_ref).norm() / sq_ref.norm())
                    self.assertLess(rel, 1e-5)
                    p0, p1 = out.clone(), sq.clone()
                    tf32_hc_prenorm_gemm(x, w, out, sq)
                    _close(out, p0)
                    _close(sq, p1)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old

    @torch.inference_mode()
    def test_hc_quantization_and_post_match_fallback(self):
        torch.manual_seed(890429)
        w = _rand(24, 16384, dt=torch.float32) / 128
        args = (w, torch.zeros(24, device="cuda"), torch.ones(3, device="cuda"))
        kw = dict(dim=4096, hc_mult=4, hc_sinkhorn_iters=20, norm_eps=1e-6)
        kw.update(hc_eps=1e-6, tp_size=4, tp_rank=0, fuse_norm=True)
        opt = PpuHCUnit(*args, options={}, **kw)
        off = {"DSV4_PPU_PREFILL_HC_QUANT": "0", "DSV4_PPU_PREFILL_HC_POST": "0"}
        fb = PpuHCUnit(*args, options=off, **kw)
        nw = torch.linspace(0.25, 1.25, 4096, device="cuda", dtype=torch.bfloat16)
        norm = NS(weight=nw, variance_epsilon=1e-6)
        for rows in (1024, 2049):
            with self.subTest(rows=rows):
                x = _rand(rows, 4, 4096)
                y, post, comb = fb.pre_norm(x, norm, tp_size=4, tp_rank=0)
                act = opt.prefill_fast_pre_norm_quantized(x, norm, tp_size=4, tp_rank=0)
                for val, ref in zip(act[:3], (y, post, comb)):
                    _close(val, ref)
                q, scale = quantize_ppu_fp8_activation(y, quantization="v2_row")
                got_q = act[3][0].view(torch.uint8)
                self.assertTrue(torch.equal(got_q, q.view(torch.uint8)))
                _close(act[3][1], scale)
                self.assertTrue(act[3][1].is_contiguous())
                got_fb = fb.prefill_fast_pre_norm_quantized(
                    x, norm, tp_size=4, tp_rank=0
                )
                self.assertIsNone(got_fb)
                ins = (y[None], x[None], post[None], comb[None])
                _close(
                    opt._post_operator(*ins, hc_mult=4),
                    fb._post_operator(*ins, hc_mult=4),
                )

    @torch.inference_mode()
    def test_hc_post_against_ordered_cpu_fma_reference(self):
        from rtp_llm.models_py.kernels.ppu.hc.post_kernel import mhc_post_fwd

        torch.manual_seed(890433)
        for rows in (1, 17):
            x, res = _rand(1, rows, 4096, dev="cpu"), _rand(1, rows, 4, 4096, dev="cpu")
            post = _rand(1, rows, 4, 1, dt=torch.float32, dev="cpu")
            comb = _rand(1, rows, 4, 4, dt=torch.float32, dev="cpu")
            first = comb[..., 0, :, None] * res[..., 0, None, :].float()
            ref = (post.double() * x.double().unsqueeze(-2) + first.double()).float()
            for lane in range(1, 4):
                c = comb[..., lane, :, None].double()
                ref = (c * res[..., lane, None, :].double() + ref.double()).float()
            act = mhc_post_fwd(
                x.cuda(), res.cuda(), post.cuda(), comb.cuda(), enable_pdl=False
            )
            _close(act.cpu(), ref.bfloat16())


if __name__ == "__main__":
    unittest.main()
