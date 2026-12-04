"""Block and saved-kernel contracts for the draft's dynamic convolution."""

import unittest

import torch
import torch.nn.functional as F

from rtp_llm.models_py.model_desc.glm_53_dspark.convolution import DraftBlockConvolution


class DraftBlockConvolutionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.base = torch.randn(2, 2, 12)
        self.projection = torch.randn(12, 12) / 10
        self.conv = DraftBlockConvolution(self.base, self.projection, 4, 4)

    def oracle(self, hidden, dynamic, side):
        # Scalar position/tap indexing is independent of the vectorized padding.
        result = torch.zeros_like(hidden)
        for row in range(hidden.shape[0]):
            for tap in range(min(row % 4 + 1, 2)):
                gain = self.base[side, tap] + dynamic[row, tap].repeat_interleave(4)
                result[row] += hidden[row - tap] * gain
        return result

    def test_saved_output_kernel_and_block_boundaries(self):
        hidden = torch.randn(12, 12)
        actual_input, saved = self.conv.prepare(hidden)
        dynamic = F.linear(hidden, self.projection).reshape(12, 2, 2, 3)
        torch.testing.assert_close(actual_input, self.oracle(hidden, dynamic[:, 0], 0))
        output = hidden.square() + 2
        torch.testing.assert_close(
            self.conv.finish(output, saved), self.oracle(output, dynamic[:, 1], 1)
        )
        # The second block must be identical whether batched or served alone.
        isolated, isolated_saved = self.conv.prepare(hidden[4:8])
        torch.testing.assert_close(actual_input[4:8], isolated)
        torch.testing.assert_close(saved[4:8], isolated_saved)

    def test_no_previous_block_leak(self):
        hidden = torch.randn(8, 12)
        before, _ = self.conv.prepare(hidden)
        hidden[:4] += 1000
        after, _ = self.conv.prepare(hidden)
        torch.testing.assert_close(before[4:], after[4:], rtol=0, atol=0)

    def test_empty_and_invalid_geometry(self):
        actual, saved = self.conv.prepare(torch.empty(0, 12))
        self.assertEqual(actual.shape, (0, 12))
        self.assertEqual(self.conv.finish(actual, saved).shape, (0, 12))
        with self.assertRaisesRegex(ValueError, "complete proposal"):
            self.conv.prepare(torch.randn(5, 12))
        with self.assertRaisesRegex(ValueError, "projection shape"):
            DraftBlockConvolution(self.base, torch.randn(8, 12), 4, 4)

    def test_module_dtype_conversion(self):
        self.conv.to(dtype=torch.float64)
        result, _ = self.conv.prepare(torch.randn(4, 12, dtype=torch.float64))
        self.assertEqual(result.dtype, torch.float64)


if __name__ == "__main__":
    unittest.main()
