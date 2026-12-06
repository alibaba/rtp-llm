"""Inactive DeepEP routes must retain order and weight bits through replay."""

import unittest

import torch

from rtp_llm.device.device_type import is_ppu
from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_deepep_fp4 import pad_topk


def _capture_graph(fn):
    stream, graph = torch.cuda.Stream(), torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph, stream=stream):
        output = fn()
    torch.cuda.current_stream().wait_stream(stream)
    return graph, output


@unittest.skipUnless(is_ppu(), "requires a PPU")
class TopkPaddingTest(unittest.TestCase):
    def test_hash_nonfinite_weights_preserve_table_routes(self):
        from rtp_llm.models_py.kernels.ppu.moe.ppu_hash_gate import (
            hash_gate_with_padding,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.gate import (
            _select_routes_with_nonfinite_fallback,
        )

        scores = torch.tensor(
            [
                [-float("inf"), 1, 2, 3],
                [float("inf"), 1, 2, 3],
                [float("nan"), 1, 2, 3],
                [0, 1, 2, 3],
            ],
            device="cuda",
        )
        table, ids = torch.tensor([[3, 0]], device="cuda"), torch.zeros(
            4, dtype=torch.int64, device="cuda"
        )
        for mask in (
            torch.ones(4, dtype=torch.bool, device="cuda"),
            torch.tensor([True, False, True, False], device="cuda"),
        ):
            act = torch.nn.functional.softplus(scores).sqrt()
            w, idx = _select_routes_with_nonfinite_fallback(
                act, act, 2, 2.5, True, table[ids]
            )
            idx, w = pad_topk(idx, w, mask)
            aw, ai = hash_gate_with_padding(
                scores, ids, table, 2.5, active_token_mask=mask
            )
            self.assertTrue(torch.equal(ai, idx))
            torch.testing.assert_close(aw, w, rtol=0, atol=0)

    def assert_routes(self, idx, w, output):
        oi, ow = output
        k = idx.shape[1]
        self.assertTrue(
            oi.is_contiguous() and ow.is_contiguous() and torch.equal(oi[:, :k], idx)
        )
        self.assertTrue(torch.equal(ow[:, :k].view(torch.int32), w.view(torch.int32)))
        self.assertTrue(
            bool((oi[:, k:] == -1).all())
            and bool((ow[:, k:].view(torch.int32) == 0).all())
        )

    def test_mask_changes_in_graph_preserve_active_route_bits(self):
        for k in (1, 2, 4, 6, 8, 16):
            rows = 17
            idx = torch.randint(-1, 256, (rows, k), device="cuda")
            w = torch.randn((rows, k), device="cuda")
            w[:, 0] = -0.0
            if k > 1:
                w[:, 1] = 2**-140
            mask = torch.ones(rows, dtype=torch.bool, device="cuda")
            graph, out = _capture_graph(lambda: pad_topk(idx, w, mask))
            for active in (17, 3, 0, 9, 17):
                mask.copy_(torch.arange(rows, device="cuda") < active)
                out[0].fill_(999)
                out[1].fill_(123)
                graph.replay()
                ei, ew = idx.clone(), w.clone()
                ei[active:], ew[active:] = -1, 0
                self.assert_routes(ei, ew, out)
            for bad in (mask.to(torch.int32), mask[:-1]):
                with self.assertRaisesRegex(ValueError, "device bool"):
                    pad_topk(idx, w, bad)


if __name__ == "__main__":
    unittest.main()
