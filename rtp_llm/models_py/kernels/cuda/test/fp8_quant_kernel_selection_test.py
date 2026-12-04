"""CPU tests for sgl_per_token_group_quant_fp8 kernel selection.

Records which quantization kernel the wrapper dispatches to for each
combination of threshold, dtype, size, group size, masking and fusion.
The kernel symbols are replaced with mocks, so no CUDA device is needed.
"""

import importlib
import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

import torch

fp8_kernel = importlib.import_module(
    "rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel"
)

LEGACY = "per_token_group_quant_fp8"
V2 = "per_token_group_quant_fp8_v2"


class Fp8QuantKernelSelectionTest(unittest.TestCase):
    def dispatch(self, x, expected, *, min_elements=None, **kwargs):
        legacy = Mock()
        v2 = Mock()
        threshold_ctx = (
            patch.object(fp8_kernel, "_FP8_QUANT_V2_MIN_ELEMENTS", min_elements)
            if min_elements is not None
            else nullcontext()
        )
        with (
            patch.object(fp8_kernel, LEGACY, legacy, create=True),
            patch.object(fp8_kernel, V2, v2, create=True),
            threshold_ctx,
        ):
            fp8_kernel.sgl_per_token_group_quant_fp8(x, 128, **kwargs)
        called = {LEGACY: legacy, V2: v2}
        for name, recorder in called.items():
            if name == expected:
                recorder.assert_called_once()
            else:
                recorder.assert_not_called()

    def test_default_dispatch_matches_main(self):
        bf16_under_4m = torch.zeros(4095, 1024, dtype=torch.bfloat16)
        bf16_4m = torch.zeros(4096, 1024, dtype=torch.bfloat16)
        fp32_4m = torch.zeros(4096, 1024, dtype=torch.float32)
        small_bf16 = torch.zeros(4, 1024, dtype=torch.bfloat16)
        small_fp32 = torch.zeros(4, 1024, dtype=torch.float32)
        for label, x, min_elements, expected in (
            ("none_bf16_under_4m", bf16_under_4m, None, LEGACY),
            ("none_bf16_4m", bf16_4m, None, V2),
            ("none_fp32_4m", fp32_4m, None, LEGACY),
            ("true_bf16_small", small_bf16, 0, V2),
            ("true_fp32_small", small_fp32, 0, LEGACY),
            ("true_fp32_4m", fp32_4m, 0, LEGACY),
            ("false_bf16_4m", bf16_4m, 10**18, LEGACY),
        ):
            with self.subTest(case=label):
                self.dispatch(x, expected, min_elements=min_elements)

    def test_masked_and_fused_always_pick_v2(self):
        x_2d = torch.zeros(4, 1024, dtype=torch.bfloat16)
        x_3d = torch.zeros(4, 2, 4096, dtype=torch.bfloat16)
        masked_m = torch.ones(4, dtype=torch.int32)
        ue8m0_opts = dict(
            column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True
        )
        for min_elements in (None, 0, 10**18):
            for label, inp, kwargs in (
                ("fuse_only", x_2d, dict(fuse_silu_and_mul=True, **ue8m0_opts)),
                (
                    "mask_and_fuse",
                    x_3d,
                    dict(masked_m=masked_m, fuse_silu_and_mul=True, **ue8m0_opts),
                ),
            ):
                with self.subTest(min_elements=min_elements, case=label):
                    self.dispatch(inp, V2, min_elements=min_elements, **kwargs)

    def test_invalid_fused_or_masked_combinations_raise(self):
        x_2d = torch.zeros(4, 1024, dtype=torch.bfloat16)
        x_3d = torch.zeros(4, 2, 1024, dtype=torch.bfloat16)
        masked_m = torch.ones(4, dtype=torch.int32)
        for inp, kwargs in (
            (x_2d, dict(fuse_silu_and_mul=True)),
            (x_2d, dict(masked_m=masked_m)),
            (x_2d, dict(masked_m=masked_m, fuse_silu_and_mul=True)),
            (
                x_3d,
                dict(
                    column_major_scales=True,
                    scale_ue8m0=True,
                    masked_m=masked_m,
                ),
            ),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                fp8_kernel.sgl_per_token_group_quant_fp8(inp, 128, **kwargs)

    def test_empty_batch_rejects_invalid_fused_or_masked_metadata(self):
        ue8m0_opts = dict(
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
            fuse_silu_and_mul=True,
        )
        valid_empty_3d = torch.zeros(0, 2, 4096, dtype=torch.bfloat16)
        invalid_cases = (
            (
                "empty_masked_int64",
                valid_empty_3d,
                128,
                torch.ones(2, dtype=torch.int64),
            ),
            (
                "empty_masked_2d_input",
                torch.zeros(0, 4096, dtype=torch.bfloat16),
                128,
                torch.empty(0, dtype=torch.int32),
            ),
            (
                "empty_masked_bad_groups",
                torch.zeros(0, 2, 512, dtype=torch.bfloat16),
                128,
                torch.empty(0, dtype=torch.int32),
            ),
            ("empty_fused_fp32", valid_empty_3d, 128, None),
            ("empty_fused_bad_group", valid_empty_3d, 8, None),
            (
                "empty_fused_unaligned_half",
                torch.zeros(0, 2, 384, dtype=torch.bfloat16),
                128,
                None,
            ),
        )
        for label, inp, group_size, masked_m in invalid_cases:
            tensor = inp.float() if label == "empty_fused_fp32" else inp
            with self.subTest(case=label), self.assertRaises(ValueError):
                fp8_kernel.sgl_per_token_group_quant_fp8(
                    tensor,
                    group_size,
                    masked_m=masked_m,
                    **ue8m0_opts,
                )

    def test_unsupported_group_size_stays_on_legacy(self):
        x = torch.zeros(4096, 1024, dtype=torch.bfloat16)
        for min_elements in (None, 0, 10**18):
            with self.subTest(min_elements=min_elements):
                legacy = Mock()
                v2 = Mock()
                threshold_ctx = (
                    patch.object(fp8_kernel, "_FP8_QUANT_V2_MIN_ELEMENTS", min_elements)
                    if min_elements is not None
                    else nullcontext()
                )
                with (
                    patch.object(fp8_kernel, LEGACY, legacy, create=True),
                    patch.object(fp8_kernel, V2, v2, create=True),
                    threshold_ctx,
                ):
                    fp8_kernel.sgl_per_token_group_quant_fp8(x, 8)
                legacy.assert_called_once()
                v2.assert_not_called()


if __name__ == "__main__":
    unittest.main()
