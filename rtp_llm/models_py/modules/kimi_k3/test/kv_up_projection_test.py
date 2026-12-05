"""BF16 prefill KV-up with native BF16 and ordinary FP8 projections."""

import unittest

import torch

from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import CudaF16Linear
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
    CudaFp8GEMMLinear,
)
from rtp_llm.models_py.modules.kimi_k3.mla import KimiK3MlaImpl


class KvUpProjectionTest(unittest.TestCase):
    def test_bf16_prefill_layouts_for_bf16_and_fp8_projection(self):
        torch.manual_seed(713)
        heads, latent, splits = 12, 512, (128, 64, 128)
        left, middle, right = splits
        output_head = left + middle + right
        columns = heads * (left + right)
        args = dict(device="cuda", dtype=torch.bfloat16)
        hidden = torch.empty((17, latent), **args).random_(-1, 2)
        weight = torch.empty((columns, latent), **args).random_(-1, 2)
        scales = torch.empty_strided(
            (columns, 1), (1, columns), device=weight.device, dtype=torch.int32
        ).fill_(0x7F7F7F7F)

        expected = (hidden.float() @ weight.float().T).to(torch.bfloat16)
        expected = expected.view(-1, heads, left + right)
        bf16 = CudaF16Linear(weight.T.contiguous())
        output = torch.full((len(hidden), heads * output_head), float("nan"), **args)
        actual = bf16.forward_skip_head_mid(hidden, splits, output=output)
        self.assertIs(actual, output)
        actual = actual.view(-1, heads, output_head)
        torch.testing.assert_close(actual[..., :left], expected[..., :left])
        torch.testing.assert_close(actual[..., -right:], expected[..., -right:])
        self.assertTrue(torch.isnan(actual[..., left : left + middle]).all())

        fp8 = CudaFp8GEMMLinear(
            weight=weight.to(torch.float8_e4m3fn), weight_scales=scales
        )
        impl = object.__new__(KimiK3MlaImpl)
        impl.num_heads = heads
        impl.qk_nope_head_dim = left
        impl.qk_rope_head_dim = middle
        impl.v_head_dim = right
        rope = torch.randn((len(hidden), 1, middle), **args)
        key, value = impl._project_kv(fp8, hidden, rope)
        torch.testing.assert_close(key[..., :left], expected[..., :left])
        torch.testing.assert_close(key[..., left:], rope.expand(-1, heads, -1))
        torch.testing.assert_close(value, expected[..., -right:])


if __name__ == "__main__":
    unittest.main()
