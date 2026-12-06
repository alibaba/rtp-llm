import unittest

import torch

from rtp_llm.device.device_type import is_ppu
from rtp_llm.models_py.kernels.ppu.jit.ppu_sglang_permute import fused_permute


@unittest.skipUnless(is_ppu(), "requires a PPU")
class FusedPermuteTest(unittest.TestCase):
    def test_non_fast_path_copies_short_scale_rows_completely(self):
        torch.manual_seed(890619)
        p = torch.randn((65, 64, 128), device="cuda").to(torch.float8_e4m3fn)
        for sw in (2, 3):
            with self.subTest(scale_width=sw):
                s = torch.randn((65, 64, sw), device="cuda", dtype=torch.float32)
                ap, ac = fused_permute(p, s)
                self.assertTrue(torch.equal(ap, p.permute(1, 0, 2).contiguous()))
                self.assertTrue(torch.equal(ac, s.permute(1, 0, 2).contiguous()))


if __name__ == "__main__":
    unittest.main()
