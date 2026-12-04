"""Exercise the selected HC model interface and its in-place Graph lifecycle."""

import unittest

import torch

from rtp_llm.device.device_type import is_ppu
from rtp_llm.models_py.modules.dsv4.ppu.manifest import DECODE_EXECUTION_OPTIONS


@unittest.skipUnless(is_ppu(), "requires a PPU")
class DecodeHCTest(unittest.TestCase):
    def test_prenorm_against_fp32_reference(self):
        from rtp_llm.models_py.modules.dsv4.ppu.hc import ppu_hc_prenorm as _pre

        torch.manual_seed(921)
        mm = torch.backends.cuda.matmul
        old, mm.allow_tf32 = mm.allow_tf32, False
        try:
            for rows in (1, 65, 257, 4096, 8192):
                with self.subTest(rows=rows):
                    x = torch.randn(rows, 16384, device="cuda", dtype=torch.bfloat16)
                    w = torch.randn(24, 16384, device="cuda") * 0.01
                    out = torch.empty(1, rows, 24, device="cuda")
                    sq = torch.empty(1, rows, device="cuda")
                    _pre.tf32_hc_prenorm_gemm(x, w, out, sq)
                    ref, sq_r = x.float() @ w.t(), x.float().square().sum(dim=1)
                    self.assertTrue(bool(out.isfinite().all()))
                    self.assertLess(float((out[0] - ref).norm() / ref.norm()), 0.002)
                    self.assertLess(float((sq[0] - sq_r).norm() / sq_r.norm()), 1e-5)
        finally:
            mm.allow_tf32 = old

    def unit(self, *, zero=False, reduction="torch"):
        from rtp_llm.models_py.modules.dsv4.ppu.hc.ppu_hc import PpuHCUnit

        torch.manual_seed(890409)
        fn = torch.randn((24, 16384), device="cuda", dtype=torch.float32) / 128
        if zero:
            fn.zero_()
        kw = dict(options=DECODE_EXECUTION_OPTIONS, allow_graph=True, dim=4096)
        kw.update(fuse_prenorm=reduction == "fused", hc_mult=4, hc_sinkhorn_iters=20)
        kw.update(norm_eps=1e-6, hc_eps=1e-6, tp_size=1, tp_rank=0)
        z, o = torch.zeros(24, device="cuda"), torch.ones(3, device="cuda")
        return PpuHCUnit(fn, z, o, **kw)

    @torch.inference_mode()
    def test_graph_replay_matches_eager_for_changing_inputs(self):
        for red in ("torch", "fused"):
            u = self.unit(reduction=red)
            for b in (1, 3, 8, 32, 64, 128):
                with self.subTest(batch=b, reduction=red):
                    shp = (b, 1, 4, 4096)
                    inp = torch.randn(shp, device="cuda", dtype=torch.bfloat16)
                    res = torch.empty_like(inp)

                    def run():
                        res.copy_(inp)
                        y, post, comb = u.pre(res)
                        return y, post, comb, u.post(y, res, post, comb)

                    s, cur = torch.cuda.Stream(), torch.cuda.current_stream()
                    s.wait_stream(cur)
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            run()
                    cur.wait_stream(s)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=s):
                        outs = run()
                    cur.wait_stream(s)
                    for _ in range(5):
                        inp.normal_()
                        exp = tuple(t.clone() for t in run())
                        for t in outs:
                            t.fill_(float("nan"))
                        g.replay()
                        for a, r in zip(outs, exp):
                            self.assertTrue(bool(torch.isfinite(a).all()))
                            torch.testing.assert_close(a, r, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
