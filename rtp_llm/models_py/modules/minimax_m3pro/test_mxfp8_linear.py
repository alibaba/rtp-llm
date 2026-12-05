import unittest

import torch

from rtp_llm.models_py.modules.minimax_m3pro.dense_mlp import M3ProDenseMLP
from rtp_llm.models_py.modules.minimax_m3pro.mxfp8_linear import (
    M3ProMXFP8Linear,
    _pack_activation_scales,
    quantize_activation,
)


class M3ProMXFP8LinearTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_activation_scale_packing_matches_deepgemm_on_replay(self):
        if torch.cuda.get_device_capability() != (10, 3):
            self.skipTest("requires SM103")
        import deep_gemm

        for rows, width in ((1, 128), (30, 7168), (48, 32768), (11904, 7168)):
            with self.subTest(rows=rows, width=width):
                raw = torch.randint(
                    0, 256, (rows, width // 32), device="cuda", dtype=torch.uint8
                )
                raw[:, 0] = 0
                _pack_activation_scales(raw.view(-1), rows, width // 128)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    actual = _pack_activation_scales(raw.view(-1), rows, width // 128)
                raw[:, -1] = 255
                graph.replay()
                fp32 = (raw.to(torch.int32).clamp_min(1) << 23).view(torch.float32)
                expected = deep_gemm.transform_sf_into_required_layout(
                    fp32, mn=rows, k=width, recipe=(1, 32)
                )
                self.assertEqual(actual.stride(), expected.stride())
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        import flashinfer

        rows, width = 30, 7168
        values = torch.randn((rows, width), dtype=torch.bfloat16, device="cuda")
        values[0, :32] = 0
        ref_payload, scale = flashinfer.mxfp8_quantize(
            values, is_sf_swizzled_layout=False, alignment=32, backend="cute-dsl"
        )
        fp32 = (scale.reshape(rows, -1).to(torch.int32).clamp_min(1) << 23).view(
            torch.float32
        )
        ref_packed = deep_gemm.transform_sf_into_required_layout(
            fp32, mn=rows, k=width, recipe=(1, 32)
        )
        actual_payload, actual_packed = quantize_activation(values)
        torch.testing.assert_close(
            actual_payload.view(torch.uint8), ref_payload.view(torch.uint8)
        )
        torch.testing.assert_close(actual_packed, ref_packed, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_activation_matches_flashinfer_on_replay(self):
        if torch.cuda.get_device_capability() != (10, 3):
            self.skipTest("requires SM103")
        import deep_gemm
        import flashinfer

        for rows, width in ((1, 128), (30, 7168), (48, 32768), (128, 7168)):
            with self.subTest(rows=rows, width=width):
                values = torch.randn((rows, width), dtype=torch.bfloat16, device="cuda")
                quantize_activation(values)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    actual_payload, actual_packed = quantize_activation(values)
                values[:, :32] = 0
                values[:, -32:] = -448
                graph.replay()

                ref_payload, scale = flashinfer.mxfp8_quantize(
                    values, is_sf_swizzled_layout=False, alignment=32, backend="cute-dsl"
                )
                fp32 = (scale.reshape(rows, -1).to(torch.int32).clamp_min(1) << 23).view(
                    torch.float32
                )
                ref_packed = deep_gemm.transform_sf_into_required_layout(
                    fp32, mn=rows, k=width, recipe=(1, 32)
                )
                self.assertEqual(actual_packed.stride(), ref_packed.stride())
                torch.testing.assert_close(
                    actual_payload.view(torch.uint8), ref_payload.view(torch.uint8), rtol=0, atol=0
                )
                torch.testing.assert_close(actual_packed, ref_packed, rtol=0, atol=0)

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
