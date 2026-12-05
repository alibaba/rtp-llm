"""HC-normalization boundary, rounding semantics and dynamic Graph storage."""

import unittest

import torch

from rtp_llm.device.device_type import is_ppu
from rtp_llm.models_py.modules.dsv4.ppu.hc.ppu_hc import PpuHCUnit
from rtp_llm.models_py.modules.dsv4.ppu.manifest import DECODE_EXECUTION_OPTIONS
from rtp_llm.models_py.modules.dsv4.ppu.ppu_decode_provider import PpuDecodeProvider


@unittest.skipUnless(is_ppu(), "requires a PPU")
class HCNormGraphTest(unittest.TestCase):
    def unit(self, *, red="fused", norm="fused", zero=False, ts=1, tr=0):
        torch.manual_seed(890409)
        fn = torch.randn((24, 16384), device="cuda", dtype=torch.float32) / 128
        if zero:
            fn.zero_()
        opts = DECODE_EXECUTION_OPTIONS
        kw = dict(dim=4096, hc_mult=4, hc_sinkhorn_iters=20, norm_eps=1e-6)
        kw.update(hc_eps=0.0 if zero else 1e-6, tp_size=ts, tp_rank=tr)
        z, o = torch.zeros(24, device="cuda"), torch.ones(3, device="cuda")
        if red == "fused" and norm == "fused":
            return PpuDecodeProvider(opts).build_hc_unit(fn, z, o, **kw)
        kw.update(options=opts, allow_graph=True)
        kw.update(fuse_prenorm=red == "fused", fuse_norm=norm == "fused")
        return PpuHCUnit(fn, z, o, **kw)

    def norm(self):
        from rtp_llm.models_py.modules.base.cuda.norm import RMSNorm

        w = torch.linspace(0.25, 1.25, 4096, device="cuda", dtype=torch.bfloat16)
        return RMSNorm(w, 1e-6)

    def _eq(self, a, b):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def _replay_check(self, inp, run, n, check=None):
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
        for _ in range(n):
            inp.normal_()
            exp = tuple(t.clone() for t in run())
            if check is not None:
                check(exp)
            for t in outs:
                t.fill_(float("nan"))
            g.replay()
            for a, r in zip(outs, exp):
                self.assertTrue(bool(torch.isfinite(a).all()))
                self._eq(a, r)

    @torch.inference_mode()
    def test_analytic_rounding_and_empty(self):
        u, norm, bf = self.unit(zero=True), self.norm(), torch.bfloat16
        x = torch.randint(-31, 32, (3, 4, 4096), device="cuda").to(bf) / 8
        ro = x.double().sum(-2) * 0.5
        rsq = torch.rsqrt(ro.square().mean(-1, keepdim=True) + 1e-6)
        exp = (ro.to(bf).double() * rsq * norm.weight.double()).to(bf)
        y, post, comb = ref = u.pre_norm(x, norm, tp_size=1, tp_rank=0)
        torch.testing.assert_close(y, exp, rtol=1 / 128, atol=0)
        self.assertTrue(torch.equal(post, torch.ones_like(post)))
        self.assertTrue(torch.equal(comb, torch.full_like(comb, 0.25)))
        for shp in ((0, 4, 4096), (0, 1, 4, 4096)):
            emp = torch.empty(shp, device="cuda", dtype=bf)
            out = u.pre_norm(emp, norm, tp_size=1, tp_rank=0)[0]
            self.assertEqual(out.shape, (*shp[:-2], 4096))
        err_re = "replicated contiguous BF16"
        nc = x.transpose(0, 1).contiguous().transpose(0, 1)
        with self.assertRaisesRegex(ValueError, err_re):
            u.pre_norm(nc, norm, tp_size=1, tp_rank=0)
        for cons, sizes in ((False, (2, 4)), (True, (2, 8))):
            for ts in sizes:
                for tr in range(ts):
                    with self.subTest(constructed=cons, ts=ts, tr=tr):
                        unit = self.unit(zero=True, ts=ts, tr=tr) if cons else u
                        got = unit.pre_norm(x, norm, tp_size=ts, tp_rank=tr)
                        for a, b in zip(got, ref):
                            self._eq(a, b)
        for ts, tr in ((0, 0), (4, -1), (4, 4)):
            with self.assertRaisesRegex(ValueError, err_re):
                u.pre_norm(x, norm, tp_size=ts, tp_rank=tr)

    @torch.inference_mode()
    def test_dynamic_graph_preserves_mixers_and_inplace_post(self):
        for red in ("torch", "fused"):
            u, norm = self.unit(red=red), self.norm()
            for b in (1, 3, 8, 32, 128):
                with self.subTest(reduction=red, batch=b):
                    shp = (b, 1, 4, 4096)
                    inp = torch.randn(shp, device="cuda", dtype=torch.bfloat16)
                    res = torch.empty_like(inp)

                    def run():
                        res.copy_(inp)
                        y, post, comb = u.pre_norm(res, norm, tp_size=1, tp_rank=0)
                        out = u.post(y, res, post, comb)
                        self.assertEqual(out.data_ptr(), res.data_ptr())
                        return y, post, comb, out

                    def chk(exp):
                        _, pp, pc = u.pre(inp)
                        self._eq(exp[1], pp)
                        self._eq(exp[2], pc)

                    self._replay_check(inp, run, 3, check=chk)


if __name__ == "__main__":
    unittest.main()
