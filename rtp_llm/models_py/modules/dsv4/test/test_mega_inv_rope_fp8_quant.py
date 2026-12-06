"""Compare the SM100/SM103 native inverse-RoPE quant op with Triton."""

from __future__ import annotations

import unittest

import torch
from dsv4_test_utils import assert_fp8_scale_parity, make_freqs_cis
from rtp_kernel.dsv4_mega import mla_o_inv_rope_quant

from rtp_llm.models_py.modules.dsv4._fused_inv_rope_fp8_quant_triton import (
    fused_inv_rope_fp8_quant,
)


def _dequant_grouped(fp8: torch.Tensor, packed_scale: torch.Tensor) -> torch.Tensor:
    m, groups, gdim = fp8.shape
    hpg = packed_scale.shape[-1]
    chunks = (gdim // hpg) // 128
    exp = (
        packed_scale.contiguous()
        .view(torch.uint8)
        .view(m, groups, hpg, 4)[..., :chunks]
        .float()
    )
    return fp8.float().view(m, groups, hpg, chunks, 128) * torch.exp2(
        exp - 127.0
    ).unsqueeze(-1)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class MegaInvRopeFp8QuantTest(unittest.TestCase):
    def test_cuda_matches_triton_at_flash_geometry(self):
        torch.manual_seed(20260822)
        nh, hd, rd, ng, tsz = 64, 512, 64, 8, 257
        hpg = nh // ng
        tfq = make_freqs_cis(tsz, rd)
        rcos, rsin = tfq.real.contiguous(), tfq.imag.contiguous()
        for batch in (1, 3, 8, 17, 32, 64, 96, 128):
            with self.subTest(batch=batch):
                val = (
                    torch.randn(batch, 1, nh, hd, dtype=torch.bfloat16, device="cuda")
                    * 0.3
                )
                pos = torch.randint(0, tsz, (batch,), device="cuda", dtype=torch.int64)
                tfp8, tsc = fused_inv_rope_fp8_quant(
                    val,
                    tfq.index_select(0, pos).contiguous(),
                    n_groups=ng,
                    heads_per_group=hpg,
                    nope_dim=hd - rd,
                    rope_head_dim=rd,
                )
                am = ((batch + 3) // 4) * 4
                cfp8 = torch.empty(
                    ng, batch, hpg * hd, dtype=torch.float8_e4m3fn, device="cuda"
                ).transpose(0, 1)
                csc = (
                    torch.empty(ng * hpg * am, dtype=torch.int32, device="cuda")
                    .as_strided((ng, batch, hpg), (hpg * am, 1, am))
                    .transpose(0, 1)
                )
                mla_o_inv_rope_quant(
                    val.view(batch, nh, hd), pos, rcos, rsin, cfp8, csc
                )
                torch.cuda.synchronize()
                assert_fp8_scale_parity(self, tfp8, cfp8, tsc, csc, label=f"B={batch}")
                tdeq, cdeq = _dequant_grouped(tfp8, tsc), _dequant_grouped(cfp8, csc)
                self.assertLessEqual(
                    float((tdeq - cdeq).square().sum() / (tdeq.square().sum() + 1e-12)),
                    1e-4,
                )


if __name__ == "__main__":
    unittest.main()
