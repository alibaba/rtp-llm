import itertools
from unittest import SkipTest, TestCase, main

import torch
from torch import dtype as _dtype

from rtp_llm.models_py.layers.norm import RMSNorm as OwnedRMSNorm
from rtp_llm.models_py.layers.norm import RMSResNorm as OwnedRMSResNorm
from rtp_llm.models_py.modules import RMSNorm, RMSNormTorch, RMSResNorm, RMSResNormTorch


class NormTest(TestCase):
    DTYPES = [torch.half, torch.bfloat16]
    NUM_TOKENS = [7, 83, 4096]
    HIDDEN_SIZES = [768, 769, 770, 771, 5120, 5124, 5125, 5126, 8192, 8199]

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            raise SkipTest("CUDA is not available")
        torch.set_default_device("cuda")

    def _run_rms_norm_test(self, num_tokens: int, hidden_size: int, dtype: _dtype):
        torch.manual_seed(0)
        w = torch.randn(hidden_size, dtype=dtype)
        rms_norm = RMSNorm(w)
        rms_norm_torch = RMSNormTorch(w)
        x = torch.randn(num_tokens, hidden_size, dtype=dtype)
        self.assertTrue(
            torch.allclose(rms_norm_torch(x), rms_norm(x), atol=5e-2, rtol=5e-2)
        )

    def test_rms_norm(self):
        for params in itertools.product(
            self.NUM_TOKENS,
            self.HIDDEN_SIZES,
            self.DTYPES,
        ):
            with self.subTest(
                num_tokens=params[0], hidden_size=params[1], dtype=params[2]
            ):
                self._run_rms_norm_test(*params)

    def test_rms_res_norm_odd_hidden_size(self):
        for dtype in self.DTYPES:
            with self.subTest(dtype=dtype):
                torch.manual_seed(0)
                weight = torch.randn(769, dtype=dtype)
                hidden_states = torch.randn(7, 769, dtype=dtype)
                residual = torch.randn_like(hidden_states)

                expected = RMSResNormTorch(weight)(hidden_states, residual)
                owned = OwnedRMSNorm(769, params_dtype=dtype)
                owned.load_weights({"weight": weight})
                torch.testing.assert_close(
                    owned(hidden_states), RMSNormTorch(weight)(hidden_states), atol=5e-2, rtol=5e-2
                )
                fused = OwnedRMSResNorm(769, params_dtype=dtype)
                fused.load_weights({"weight": weight})
                torch.testing.assert_close(fused(hidden_states, residual), expected, atol=5e-2, rtol=5e-2)
                actual = RMSResNorm(weight)(hidden_states, residual)
                torch.testing.assert_close(
                    actual,
                    expected,
                    atol=5e-2,
                    rtol=5e-2,
                )


if __name__ == "__main__":
    main()
