import sys
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from rtp_llm.models_py.triton_kernels.common.layernorm_gated import RmsNormGated


class Qwen3NextRMSNormGatedTorch(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.weight = weight
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        # Norm before gate
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * F.silu(gate.to(torch.float32))

        return hidden_states.to(input_dtype)


class TestLayerNormGated(unittest.TestCase):
    def test_rms_norm_gated(self):
        weight = torch.randn(1024, dtype=torch.bfloat16, device="cuda")
        bias = None
        eps = 1e-6
        rms_norm_gated = RmsNormGated(weight, bias, eps=eps)
        rms_norm_gated_torch = Qwen3NextRMSNormGatedTorch(weight, eps)
        for batch_size in [1, 2, 32, 128, 512, 1024]:
            x = torch.randn(batch_size, 1024, dtype=torch.bfloat16, device="cuda")
            gate = torch.randn(batch_size, 1024, dtype=torch.bfloat16, device="cuda")
            torch.testing.assert_close(
                rms_norm_gated(x, gate),
                rms_norm_gated_torch(x, gate),
                atol=1e-2,
                rtol=1e-2,
            )

    def test_rms_norm_gated_strided_gate_int64_offset(self):
        """Regression test for int32 overflow on row * stride_z_row > INT32_MAX."""
        rows = 58260
        stride = 36864
        group_size = 128
        self.assertGreater((rows - 1) * stride, torch.iinfo(torch.int32).max)

        storage = torch.zeros((rows, stride), dtype=torch.bfloat16, device="cuda")
        gate = storage[:, 20480 : 20480 + group_size]
        self.assertEqual(gate.stride(), (stride, 1))

        check_rows = [0, 1, 58254, 58255, rows - 1]
        torch.manual_seed(42)
        for idx, r in enumerate(check_rows):
            gate[r] = float(idx - 2) * 0.75 + 0.5
        x = torch.randn((rows, group_size), dtype=torch.bfloat16, device="cuda")
        weight = torch.randn(group_size, dtype=torch.bfloat16, device="cuda")

        norm = RmsNormGated(
            weight, eps=1e-6, group_size=group_size, activation="sigmoid"
        )
        out = norm(x, gate)
        torch.cuda.synchronize()

        for r in check_rows:
            xr = x[r : r + 1].float()
            var = xr.pow(2).mean(-1, keepdim=True)
            ref = (
                xr
                * torch.rsqrt(var + 1e-6)
                * weight.float()
                * torch.sigmoid(gate[r : r + 1].float())
            ).to(torch.bfloat16)
            torch.testing.assert_close(out[r : r + 1], ref, atol=1e-2, rtol=1e-2)

    def test_rms_norm_gated_inplace_parity(self):
        torch.manual_seed(7)
        weight = torch.randn(128, dtype=torch.bfloat16, device="cuda")
        norm = RmsNormGated(weight, eps=1e-6, group_size=128, activation="sigmoid")
        x = torch.randn(512, 1024, dtype=torch.bfloat16, device="cuda")
        gate = torch.randn(512, 1024, dtype=torch.bfloat16, device="cuda")

        expected = norm(x, gate)
        x_inplace = x.clone()
        actual = norm(x_inplace, gate, out=x_inplace)
        self.assertEqual(actual.data_ptr(), x_inplace.data_ptr())
        torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
