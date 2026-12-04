import unittest

import torch

from rtp_llm.config.quant_config import ModelOptFp4Config
from rtp_llm.models_py.modules.factory.linear.factory import LinearFactory
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear import (
    CudaFp8DeepGEMMLinear,
)
from rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear import (
    CudaFp8GEMMLinear,
)


class HybridFp8LinearDispatchTest(unittest.TestCase):
    def test_linear_factory_and_cuda_fp8_can_handle_for_hybrid_modelopt_fp4(
        self,
    ) -> None:
        hybrid_qcfg = ModelOptFp4Config(
            bits=4,
            group_size=16,
            is_quanted=True,
            hybrid_attn_quant_method="FP8_PER_BLOCK",
            scale_fmt="ue8m0",
        )
        pure_qcfg = ModelOptFp4Config(bits=4, group_size=16, is_quanted=True)
        fp8_w = torch.ones((128, 128), dtype=torch.float8_e4m3fn)
        fp8_s = torch.ones((1, 1), dtype=torch.float32)
        bf16_w = torch.ones((128, 128), dtype=torch.bfloat16)
        scalar = torch.tensor(1.0, dtype=torch.float32)

        self.assertTrue(
            LinearFactory.should_use_fp8_linear(hybrid_qcfg, {"w": fp8_w}, "w")
        )
        self.assertFalse(
            LinearFactory.should_use_fp8_linear(hybrid_qcfg, {"w": bf16_w}, "w")
        )
        self.assertFalse(
            LinearFactory.should_use_fp8_linear(pure_qcfg, {"w": fp8_w}, "w")
        )

        for linear_cls in (CudaFp8DeepGEMMLinear, CudaFp8GEMMLinear):
            with self.subTest(linear_cls=linear_cls.__name__):
                self.assertTrue(linear_cls.can_handle(hybrid_qcfg, fp8_w, fp8_s))
                self.assertFalse(
                    linear_cls.can_handle(
                        hybrid_qcfg, fp8_w, fp8_s, weight_scale_2=scalar
                    )
                )
                self.assertFalse(
                    linear_cls.can_handle(
                        hybrid_qcfg, fp8_w, fp8_s, input_scale=scalar
                    )
                )
                self.assertFalse(linear_cls.can_handle(pure_qcfg, fp8_w, fp8_s))


if __name__ == "__main__":
    unittest.main()
