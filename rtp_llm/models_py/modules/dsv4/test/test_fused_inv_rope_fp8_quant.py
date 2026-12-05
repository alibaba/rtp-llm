"""UT for fused inverse-RoPE + per-token-group FP8 quant."""

from __future__ import annotations

import unittest

import torch
from dsv4_test_utils import assert_fp8_scale_parity, eq, make_freqs_cis, raw_byte_diff

from rtp_llm.models_py.modules.dsv4._fused_inv_rope_fp8_quant_triton import (
    _get_cuda_inv_rope_fp8_quant_op,
    fused_inv_rope_fp8_quant,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class FusedInvRopeFp8QuantTest(unittest.TestCase):
    H, D, RD, G, HPG = 64, 512, 64, 8, 8
    NOPE = D - RD
    KW = dict(n_groups=G, heads_per_group=HPG, nope_dim=NOPE, rope_head_dim=RD)

    def test_group_heads_tma_padding_and_variants(self):
        torch.manual_seed(99)
        for shape, frows, label in (
            ((1, 17, self.H, self.D), 17, "M17"),
            ((3, 5, self.H, self.D), 3, "S5"),
            ((1, 257, self.H, self.D), 257, "M257"),
        ):
            o, fq = torch.randn(
                *shape, dtype=torch.bfloat16, device="cuda"
            ) * 0.3, make_freqs_cis(frows, self.RD)
            fref, sref = fused_inv_rope_fp8_quant(
                o, fq, impl="optimized", heads_per_cta=1, **self.KW
            )
            fleg, sleg = fused_inv_rope_fp8_quant(o, fq, impl="legacy", **self.KW)
            for hpc in (1, 2, 4, 8):
                with self.subTest(case=label, hpc=hpc):
                    fopt, sopt = fused_inv_rope_fp8_quant(
                        o, fq, impl="optimized", heads_per_cta=hpc, **self.KW
                    )
                    self.assertTrue(
                        eq(
                            fopt.contiguous().view(torch.uint8),
                            fref.contiguous().view(torch.uint8),
                        )
                        and eq(
                            sopt.contiguous().view(torch.int32),
                            sref.contiguous().view(torch.int32),
                        )
                    )
                    assert_fp8_scale_parity(
                        self, fopt, fleg, sopt, sleg, label=f"{label}_hpc{hpc}"
                    )
        m, cap_m = 5, 32
        fbuf = torch.empty(
            (self.G, cap_m, self.HPG * self.D), dtype=torch.float8_e4m3fn, device="cuda"
        )
        sbuf = torch.full(
            (self.G * self.HPG * cap_m,), -1, dtype=torch.int32, device="cuda"
        ).as_strided((self.G, cap_m, self.HPG), (self.HPG * cap_m, 1, cap_m))
        fused_inv_rope_fp8_quant(
            torch.randn(1, m, self.H, self.D, dtype=torch.bfloat16, device="cuda")
            * 0.3,
            make_freqs_cis(m, self.RD),
            **self.KW,
            fp8_buf=fbuf,
            scale_buf=sbuf,
        )
        self.assertTrue((sbuf[:, m:, :] == 0).all())

    def test_cuda_vs_triton_and_non_aligned_m_parity(self):
        self.assertIsNotNone(_get_cuda_inv_rope_fp8_quant_op())
        torch.manual_seed(77)
        for m in (1, 17, 129, 257, 11548):
            o = (
                torch.randn(m, self.H, self.D, dtype=torch.bfloat16, device="cuda")
                * 0.3
            )
            for use_pos, pdt in (
                (False, None),
                (True, torch.int32),
                (True, torch.int64),
            ):
                with self.subTest(M=m, use_pos=use_pos, pdt=pdt):
                    fq = make_freqs_cis(4096 if use_pos else m, self.RD)
                    pos = (
                        torch.randint(0, 4096, (m,), dtype=pdt, device="cuda")
                        if use_pos
                        else None
                    )
                    buf_m = ((m + 3) // 4) * 4 + 4
                    sbuf = torch.full(
                        (self.G * self.HPG * buf_m,),
                        0x5A5A5A5A,
                        dtype=torch.int32,
                        device="cuda",
                    ).as_strided(
                        (self.G, buf_m, self.HPG), (self.HPG * buf_m, 1, buf_m)
                    )
                    fbuf = torch.empty(
                        (self.G, m, self.HPG * self.D),
                        dtype=torch.float8_e4m3fn,
                        device="cuda",
                    )
                    ft, st = fused_inv_rope_fp8_quant(
                        o, fq, impl="optimized", position_ids=pos, **self.KW
                    )
                    fc, sc = fused_inv_rope_fp8_quant(
                        o,
                        fq,
                        fp8_buf=fbuf,
                        scale_buf=sbuf,
                        impl="cuda",
                        position_ids=pos,
                        **self.KW,
                    )
                    self.assertLessEqual(int(raw_byte_diff(fc, ft).max().item()), 1)
                    self.assertTrue(eq(sc, st) and torch.all(sbuf[:, m:buf_m, :] == 0))


if __name__ == "__main__":
    unittest.main()
