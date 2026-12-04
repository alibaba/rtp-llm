"""Correctness, determinism, and overlap checks for dsv4_mhc_post_fwd."""

from __future__ import annotations

import unittest

import torch
from dsv4_test_utils import close, eq, ref_mhc_post

from rtp_llm.models_py.modules.dsv4.hc.mhc_tilelang import tk_mhc_post


class Dsv4MhcPostTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not torch.cuda.is_available():
            raise AssertionError("CUDA is required for Dsv4MhcPostTest")
        cls.device = torch.device("cuda", torch.cuda.current_device())
        from rtp_llm.ops import rtp_llm_ops

        try:
            op = rtp_llm_ops.dsv4_mhc_post_fwd
        except AttributeError:
            op = None
        if op is None:
            raise AssertionError("CUDA op dsv4_mhc_post_fwd missing")
        cls.op = op

    @torch.inference_mode()
    def test_parity_edge_cases_and_determinism(self) -> None:
        torch.manual_seed(2026)
        dev, bf16, f32 = self.device, torch.bfloat16, torch.float32
        cases = (
            (0, 4, 4096, f32, False),
            (1, 4, 4096, f32, False),
            (17, 4, 4096, f32, False),
            (512, 4, 4096, f32, False),
            (2048, 4, 7168, f32, False),
            (64, 4, 515, f32, False),
            (33, 2, 123, bf16, False),
            (19, 8, 256, f32, False),
            (32, 1, 128, bf16, False),
            (4, 12, 64, f32, False),
            (16, 4, 128, f32, True),
        )
        for m, h, d, cdt, unaligned in cases:
            with self.subTest(M=m, H=h, D=d, cdt=cdt, unaligned=unaligned):
                if unaligned:
                    x = torch.randn(m * d + 3, dtype=bf16, device=dev)[
                        1 : 1 + m * d
                    ].view(m, d)
                    res = torch.randn(m * h * d + 3, dtype=bf16, device=dev)[
                        1 : 1 + m * h * d
                    ].view(m, h, d)
                    self.assertTrue(x.data_ptr() % 16 != 0 and res.data_ptr() % 16 != 0)
                else:
                    x, res = torch.randn(m, d, dtype=bf16, device=dev), torch.randn(
                        m, h, d, dtype=bf16, device=dev
                    )
                post, comb = torch.randn(m, h, 1, dtype=cdt, device=dev), torch.randn(
                    m, h, h, dtype=cdt, device=dev
                )
                of, ri = torch.empty_like(res), res.clone()
                self.op(x, res, post, comb, of)
                self.op(x, ri, post, comb, ri)
                if m > 0:
                    close(of, ref_mhc_post(x, res, post, comb), atol=2e-2, rtol=2e-2)
                    self.assertTrue(eq(of, ri))
                else:
                    self.assertEqual(of.shape, (0, h, d))
                if m >= 16 and h == 4 and d % 8 == 0 and not unaligned and cdt == f32:
                    tkr = tk_mhc_post(
                        x.unsqueeze(1),
                        res.clone().unsqueeze(1),
                        post.reshape(m, 1, h, 1),
                        comb.unsqueeze(1),
                        hc_mult=h,
                    )
                    close(of, tkr.squeeze(1), atol=2e-2, rtol=2e-2)

        b, s, h, d = 2, 1024, 4, 4096
        x3, r3, p3, c3 = (
            torch.randn(b, s, d, dtype=bf16, device=dev),
            torch.randn(b, s, h, d, dtype=bf16, device=dev),
            torch.randn(b, s, h, device=dev),
            torch.randn(b, s, h, h, device=dev),
        )
        oa, ob = r3.clone(), r3.clone()
        self.op(x3, oa, p3, c3, oa)
        self.op(x3, ob, p3, c3, ob)
        p1, p2 = r3.view(b * s, h, d)[:512].clone(), r3.view(b * s, h, d)[512:].clone()
        self.op(
            x3.view(b * s, d)[:512],
            p1,
            p3.view(b * s, h)[:512],
            c3.view(b * s, h, h)[:512],
            p1,
        )
        self.op(
            x3.view(b * s, d)[512:],
            p2,
            p3.view(b * s, h)[512:],
            c3.view(b * s, h, h)[512:],
            p2,
        )
        self.assertTrue(
            eq(oa, ob) and eq(oa.view(b * s, h, d), torch.cat([p1, p2], dim=0))
        )

    def test_overlap_rejected(self) -> None:
        m, h, d = 8, 4, 64
        buf = torch.randn(m * h * d + 16, dtype=torch.bfloat16, device=self.device)
        with self.assertRaises(RuntimeError):
            self.op(
                torch.randn(m, d, dtype=torch.bfloat16, device=self.device),
                buf[: m * h * d].view(m, h, d),
                torch.randn(m, h, device=self.device),
                torch.randn(m, h, h, device=self.device),
                buf[16 : 16 + m * h * d].view(m, h, d),
            )


if __name__ == "__main__":
    unittest.main()
