import importlib.util
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F


def load(name):
    path = Path(__file__).resolve().parents[1] / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Router = load("glm54_router_linear").Glm54RouterLinear
fixed_m_linear = load("fixed_m_linear").fixed_m_linear


class Glm54RouterLinearTest(unittest.TestCase):
    def test_preserves_expert_boundary_lost_by_bf16_output(self):
        inputs = torch.ones((1, 2), dtype=torch.bfloat16)
        weight = torch.tensor([[1, 0.002], [1, 0.003]], dtype=torch.bfloat16)
        old = F.linear(inputs, weight).float()
        logits = Router(weight)(inputs)
        self.assertEqual(old[0, 0], old[0, 1])
        self.assertGreater(logits[0, 1], logits[0, 0])
        self.assertEqual(logits.dtype, torch.float32)
        torch.testing.assert_close(
            logits, F.linear(inputs.float(), weight.float()), rtol=0, atol=0
        )

    def test_noncontiguous_input_bias_and_empty_batch(self):
        inputs = torch.arange(24, dtype=torch.bfloat16).reshape(4, 6)[:, ::2]
        weight = torch.arange(15, dtype=torch.bfloat16).reshape(5, 3)
        bias = torch.linspace(0, 0.03, 5)
        layer = Router(weight, bias)
        for batch in (inputs, inputs[:0]):
            torch.testing.assert_close(
                layer(batch),
                F.linear(batch.float(), weight.float(), bias),
                rtol=0,
                atol=0,
            )
        self.assertEqual(layer.weight.data_ptr(), weight.data_ptr())

    def test_fixed_rows_preserve_fp32_and_valid_tail(self):
        weight = torch.tensor([[1, 0.002], [1, 0.003]], dtype=torch.bfloat16)
        inputs = torch.ones((11, 2), dtype=torch.bfloat16)
        layer = Router(weight)
        actual = fixed_m_linear(layer, inputs, 8, fuse_pad=False)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, layer(inputs), rtol=0, atol=0)

    def test_fp32_weights_are_not_downcast(self):
        weight = torch.tensor([[1.001, 1.002]], dtype=torch.float32)
        inputs = torch.ones((1, 2), dtype=torch.bfloat16)
        actual = Router(weight)(inputs)
        torch.testing.assert_close(
            actual, F.linear(inputs.float(), weight), rtol=0, atol=0
        )
        self.assertFalse(
            torch.equal(actual, F.linear(inputs, weight.bfloat16()).float())
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_fp32_output_and_graph_replay(self):
        weight = torch.tensor(
            [[1, 0.002], [1, 0.003]], device="cuda", dtype=torch.bfloat16
        )
        inputs = torch.ones((8, 2), device="cuda", dtype=torch.bfloat16)
        layer = Router(weight)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                layer(inputs)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = layer(inputs)
        for value in (1.0, 2.0):
            inputs.fill_(value)
            graph.replay()
            torch.testing.assert_close(
                output, F.linear(inputs.float(), weight.float()), rtol=0, atol=0
            )
            self.assertEqual(output.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
