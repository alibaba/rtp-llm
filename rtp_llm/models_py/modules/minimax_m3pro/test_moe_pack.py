import unittest
from types import SimpleNamespace

import torch

from rtp_llm.models_py.modules.minimax_m3pro.moe_pack import pack_m3pro_nvfp4_inputs


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class M3ProMoePackTest(unittest.TestCase):
    def test_pack_matches_group16_quantization_contract(self):
        torch.manual_seed(53)
        rows, hidden, topk = 3, 7168, 4
        x = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        weights = torch.rand(rows, topk, dtype=torch.float32, device="cuda")
        indices = torch.randint(0, 384, (rows, topk), dtype=torch.int64, device="cuda")
        buffer = SimpleNamespace(
            num_topk=topk,
            num_max_tokens_per_rank=rows,
            x=torch.empty(rows, hidden // 2, dtype=torch.int8, device="cuda"),
            x_sf=torch.empty(rows, hidden // 64, dtype=torch.int32, device="cuda"),
            x_gsf=torch.empty(rows, dtype=torch.float32, device="cuda"),
            topk_idx=torch.empty(rows, topk, dtype=torch.int64, device="cuda"),
            topk_weights=torch.empty(rows, topk, dtype=torch.float32, device="cuda"),
        )
        pack_m3pro_nvfp4_inputs(x, weights, indices, buffer)
        torch.testing.assert_close(buffer.topk_weights, weights, rtol=0, atol=0)
        self.assertTrue(torch.equal(buffer.topk_idx, indices))
        expected_global = x.float().abs().amax(-1) / (6.0 * 448.0)
        torch.testing.assert_close(buffer.x_gsf, expected_global, rtol=2e-6, atol=1e-12)

        packed = buffer.x.view(torch.uint8)
        codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2).long()
        levels = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
            device="cuda",
        )
        scale_code = buffer.x_sf.view(torch.uint8).reshape(rows, hidden // 16)
        scale = scale_code.view(torch.float8_e4m3fn).float() * buffer.x_gsf[:, None]
        dequantized = levels[codes] * scale.repeat_interleave(16, -1)
        error = (dequantized - x.float()).abs().reshape(rows, -1, 16)
        bound = scale.reshape(rows, -1, 1) * 1.01 + 2e-3
        self.assertTrue(bool((error <= bound).all()))

        buffer.topk_weights = torch.empty(rows, topk, dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "share one device"):
            pack_m3pro_nvfp4_inputs(x, weights, indices, buffer)


if __name__ == "__main__":
    unittest.main()
