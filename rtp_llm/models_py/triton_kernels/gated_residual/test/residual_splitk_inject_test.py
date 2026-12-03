import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.hybrid.test.residual_fixtures import ResidualFp8Fixture
from rtp_llm.models_py.triton_kernels.gated_residual.splitk_inject import (
    try_splitk_down_inject,
    try_splitk_up_mix,
)

MODULE = "rtp_llm.models_py.triton_kernels.gated_residual.splitk_inject"


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class ResidualSplitKInjectTest(unittest.TestCase):
    def setUp(self):
        device = torch.cuda.get_device_properties(0)
        if (device.major, device.minor, device.multi_processor_count) != (12, 0, 110):
            self.skipTest("SM120 native numerical contract")
        torch.manual_seed(83001)

    def test_all_small_row_counts_and_bf16_boundaries(self):
        for seed in range(3):
            torch.manual_seed(83001 + seed)
            model = ResidualFp8Fixture().module(True)
            weight = model.inject_projection.compute_weight
            for rows in range(4, 33):
                with self.subTest(seed=seed, rows=rows):
                    x = model._norm(
                        torch.randn(rows, 10240, device="cuda", dtype=torch.bfloat16)
                    )
                    down = torch.randn(rows, 320, device="cuda", dtype=torch.bfloat16)
                    actual = try_splitk_down_inject(x, weight, down)
                    self.assertIsNotNone(actual)
                    expected = (
                        F.silu(down / 4),
                        2 * torch.sigmoid(F.linear(x, weight) / 4),
                    )
                    for a, b in zip(actual, expected):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_direct_bf16_injection_with_fp8_down_and_up(self):
        fixture = ResidualFp8Fixture()
        model = fixture.module(False)
        model.inject = torch.randn(4, 10240, device="cuda", dtype=torch.bfloat16)
        for rows in (8, 16, 32):
            x = torch.randn(rows, 10240, device="cuda", dtype=torch.bfloat16)
            with patch(MODULE + ".try_splitk_down_inject", return_value=None):
                expected = model(x)
            with patch(
                MODULE + ".try_splitk_down_inject", wraps=try_splitk_down_inject
            ) as fused:
                actual = model(x)
            self.assertIs(fused.call_args.args[1], model.inject)
            fixture.assert_outputs(actual, expected)

    def test_unsupported_layouts_do_not_dispatch(self):
        weight = torch.randn(4, 10240, device="cuda", dtype=torch.bfloat16)
        for rows in (0, 1, 3, 33, 4092, 4097, 12288):
            x = torch.empty(rows, 10240, device="cuda", dtype=torch.bfloat16)
            down = torch.empty(rows, 320, device="cuda", dtype=torch.bfloat16)
            self.assertIsNone(try_splitk_down_inject(x, weight, down))
        x = torch.empty(4, 10240, device="cuda", dtype=torch.bfloat16)
        down = torch.empty(4, 320, device="cuda", dtype=torch.bfloat16)
        self.assertIsNone(try_splitk_down_inject(x[:, ::2], weight, down))
        self.assertIsNone(try_splitk_down_inject(x, weight.float(), down))
        self.assertIsNone(try_splitk_down_inject(x.requires_grad_(), weight, down))

    def test_other_sm_counts_use_native_injection(self):
        model = ResidualFp8Fixture().module(True)
        x = torch.zeros(16, 10240, device="cuda", dtype=torch.bfloat16)
        down = torch.zeros(16, 320, device="cuda", dtype=torch.bfloat16)
        weight = model.inject_projection.compute_weight
        with patch(
            "torch.cuda.get_device_properties",
            return_value=SimpleNamespace(major=12, minor=0, multi_processor_count=96),
        ):
            self.assertIsNone(try_splitk_down_inject(x, weight, down))
            self.assertIsNone(
                try_splitk_up_mix(
                    x,
                    weight,
                    down,
                    model.up_projection.weight,
                    model.up_projection.scale,
                )
            )

    def test_fp8_up_consumes_the_injection_epilogue(self):
        fixture = ResidualFp8Fixture()
        model = fixture.module(True)
        model.up_projection.role = "DECODE"
        for rows in (8, 16, 24, 32, 64):
            x = torch.randn(rows, 10240, device="cuda", dtype=torch.bfloat16)
            with patch(MODULE + ".try_splitk_up_mix", return_value=None):
                expected = model(x)
            with patch(MODULE + ".try_splitk_up_mix", wraps=try_splitk_up_mix) as fused:
                actual = model(x)
            fused.assert_called_once()
            fixture.assert_outputs(actual, expected)
        model.inject_projection = None
        model.inject = torch.randn(4, 10240, device="cuda", dtype=torch.bfloat16)
        with patch(MODULE + ".try_splitk_up_mix", return_value=None):
            expected = model(x)
        linear = F.linear
        with (
            patch(MODULE + ".try_splitk_up_mix", wraps=try_splitk_up_mix) as fused,
            patch("torch.nn.functional.linear", wraps=linear) as native,
        ):
            actual = model(x)
        self.assertIs(fused.call_args.args[1], model.inject)
        self.assertTrue(
            any(call.args[1] is model.inject for call in native.call_args_list)
        )
        fixture.assert_outputs(actual, expected)

        x = torch.zeros(48, 10240, device="cuda", dtype=torch.bfloat16)
        self.assertIsNone(
            try_splitk_up_mix(
                x,
                model.inject,
                x[:, :320].contiguous(),
                model.up_projection.weight,
                model.up_projection.scale,
            )
        )


if __name__ == "__main__":
    unittest.main()
