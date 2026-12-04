import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.base.cuda.indexer_launch_fusion import (
    try_canonicalize_topk_,
)
from rtp_llm.models_py.modules.base.cuda.indexer_op import _canonicalize_topk_indices


class DecodeTopkPostprocessTest(unittest.TestCase):
    def test_exact_integer_order_padding_and_row_guards(self):
        torch.manual_seed(731)
        for dtype in (torch.int32, torch.int64):
            for rows in (0, 1, 14, 84, 120):
                for width in (0, 1, 31, 1024, 2047, 2048):
                    with self.subTest(dtype=dtype, rows=rows, width=width):
                        backing = torch.full((rows, width + 8), -73, dtype=dtype, device='cuda')
                        x = backing[:, 3:3 + width]
                        x.copy_(torch.randint(-8, 100000, x.shape, dtype=dtype, device='cuda'))
                        if rows and width:
                            x[0].fill_(-1)
                            if rows > 1:
                                x[1, 0] = torch.iinfo(dtype).max
                                if width > 1:
                                    x[1, 1] = torch.iinfo(dtype).min
                        expected = _canonicalize_topk_indices(x)
                        self.assertTrue(try_canonicalize_topk_(x))
                        torch.testing.assert_close(x, expected, rtol=0, atol=0)
                        self.assertTrue(torch.all(backing[:, :3] == -73).item())
                        self.assertTrue(torch.all(backing[:, 3 + width:] == -73).item())

    def test_graph_replay_replaces_previous_rows(self):
        x = torch.empty(84, 2048, dtype=torch.int32, device='cuda')
        original = torch.randint(-4, 100000, x.shape, dtype=x.dtype, device=x.device)
        x.copy_(original)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.assertTrue(try_canonicalize_topk_(x))
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            try_canonicalize_topk_(x)
        for source in (original, torch.full_like(x, -1), original.flip(0), torch.zeros_like(x)):
            expected = _canonicalize_topk_indices(source)
            x.copy_(source)
            graph.replay()
            torch.testing.assert_close(x, expected, rtol=0, atol=0)

    def test_dispatch_flag_and_fallback_keep_exact_output(self):
        from rtp_llm.models_py.modules.base.cuda import indexer_op

        for enabled, width in ((False, 2048), (True, 2048), (True, 4096)):
            with self.subTest(enabled=enabled, width=width):
                x = torch.randint(-3, 100000, (2, width), device="cuda", dtype=torch.int32)
                expected = _canonicalize_topk_indices(x)
                op = SimpleNamespace(index_topk=width, indexer_fused_topk=enabled)
                bounds = torch.tensor([width, width], device="cuda", dtype=torch.int32)
                with patch.object(indexer_op.rtp_llm_ops, "topk_v3_tie_break"), patch(
                    "rtp_llm.models_py.modules.base.cuda.indexer_launch_fusion.try_canonicalize_topk_",
                    wraps=try_canonicalize_topk_,
                ) as fused, patch.object(
                    indexer_op, "_canonicalize_topk_indices",
                    wraps=_canonicalize_topk_indices,
                ) as fallback:
                    indexer_op.IndexerOp._run_stable_topk(
                        op, torch.empty(2, width, device="cuda"), bounds, bounds, x, width
                    )
                self.assertEqual(fused.call_count, int(enabled))
                self.assertEqual(fallback.call_count, int(not enabled or width > 2048))
                torch.testing.assert_close(x, expected, rtol=0, atol=0)

    def test_unsupported_layout_preserves_input(self):
        cases = [
            torch.ones(2, 8, dtype=torch.int32),
            torch.ones(2, 8, device='cuda'),
            torch.ones(2, 4096, device='cuda', dtype=torch.int32),
            torch.ones(2, 16, device='cuda', dtype=torch.int32)[:, ::2],
            torch.ones(1, 8, device='cuda', dtype=torch.int32).expand(2, -1),
            torch.ones(2, 8, device='cuda', dtype=torch.int32).as_strided((2, 8), (1, 1)),
        ]
        for x in cases:
            original = x.clone()
            self.assertFalse(try_canonicalize_topk_(x))
            torch.testing.assert_close(x, original, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
