import unittest

import torch

from rtp_llm.models_py.modules.minimax_m3pro.dense_mlp import M3ProDenseMLP
from rtp_llm.models_py.modules.minimax_m3pro.mxfp8_linear import M3ProMXFP8Linear


class M3ProMXFP8LinearTest(unittest.TestCase):
    def test_checkpoint_scale_and_shape(self):
        weight = torch.tensor([[1.0] * 128, [0.5] * 128]).to(torch.float8_e4m3fn)
        scales = torch.tensor(
            [[127, 128, 126, 127], [128, 127, 127, 126]], dtype=torch.uint8
        )
        linear = M3ProMXFP8Linear(weight, scales)
        self.assertIn("_packed_weight_scale", linear._buffers)
        self.assertNotIn("_packed_weight_scale", linear.state_dict())
        x = torch.ones(2, 128, dtype=torch.bfloat16)
        expected = torch.tensor([[144.0, 72.0]] * 2, dtype=torch.bfloat16)
        torch.testing.assert_close(linear(x), expected)
        with self.assertRaisesRegex(ValueError, "scale must be U8"):
            M3ProMXFP8Linear(weight, scales.float())

    def test_dense_and_shared_width_contract(self):
        weight = torch.eye(128).to(torch.float8_e4m3fn)
        scale = torch.full((128, 4), 127, dtype=torch.uint8)
        weights = {
            f"minimax_m3pro.dense_{name}_{kind}": tensor
            for name in ("gate", "up", "down")
            for kind, tensor in (("weight", weight), ("scale", scale))
        }
        mlp = M3ProDenseMLP(weights, intermediate_size=128, alpha=1.0, limit=1.0)
        expected = (2 * torch.sigmoid(torch.tensor(1.0))).to(torch.bfloat16)
        torch.testing.assert_close(
            mlp(torch.ones(1, 128, dtype=torch.bfloat16)),
            torch.full((1, 128), expected.item(), dtype=torch.bfloat16),
        )
        with self.assertRaisesRegex(ValueError, "projection dimensions"):
            M3ProDenseMLP(weights, intermediate_size=256, alpha=1.0, limit=1.0)


if __name__ == "__main__":
    unittest.main()
