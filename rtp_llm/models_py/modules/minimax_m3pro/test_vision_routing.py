import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.minimax_m3pro.vision_routing import (
    build_visual_routing_plan,
    pack_visual_routes,
    route_visual_block,
)


class VisionRoutingTest(unittest.TestCase):
    def test_short_span_preserves_all_384_routes_and_zero_route_rows(self):
        logits = torch.tensor([[1.0], [0.0]]).expand(2, 384)
        gates = route_visual_block(logits, 4, 2.0)
        ids, weights, rows, excess_ids, excess_weights = pack_visual_routes(gates, 4)
        torch.testing.assert_close(ids[0], torch.arange(4))
        torch.testing.assert_close(ids[1], torch.full((4,), -1))
        torch.testing.assert_close(weights[1], torch.zeros(4))
        torch.testing.assert_close(rows, torch.zeros(95, dtype=torch.int64))
        torch.testing.assert_close(excess_ids.flatten(), torch.arange(4, 384))
        torch.testing.assert_close(
            torch.cat((weights[0], excess_weights.flatten())),
            torch.full((384,), 2.0 / 384),
        )
        _, _, empty_rows, empty_ids, empty_weights = pack_visual_routes(gates[:0], 4)
        self.assertEqual(empty_rows.shape, (0,))
        self.assertEqual(empty_ids.shape, (0, 4))
        self.assertEqual(empty_weights.shape, (0, 4))

    def test_cp8_restores_position_order_with_padding_and_multiple_requests(self):
        # CP ranks have eight rows each, including padding. The map is deliberately
        # shuffled, with adjacent features of request 0 spread across CP ranks.
        restored = torch.tensor([0, 17, 56, 25, 49, 8, 32, 39, 54, 19])
        spans = torch.tensor([[1, 7, 9], [0, 3, 5], [0, 5, 7]])
        lengths = [7, 3]
        prefixes = [2, 6]
        global_logits = (torch.arange(10 * 384).reshape(10, 384) % 791).float() / 149
        visual_global_rows = torch.tensor([1, 2, 3, 4, 8, 9])
        visual_logits = global_logits[visual_global_rows]
        expected = torch.cat(
            [route_visual_block(block, 4, 2.0) for block in visual_logits.split((4, 2))]
        )

        for rank in range(8):
            cp = SimpleNamespace(cp_rank=rank, cp_size=8, unpad_restore=restored)
            plan = build_visual_routing_plan(spans, lengths, prefixes, 8, "cpu", cp)
            local_logits = torch.full((8, 384), float("nan"))
            rank_rows = torch.nonzero(restored // 8 == rank, as_tuple=True)[0]
            local_logits[restored[rank_rows] % 8] = global_logits[rank_rows]
            expected_visual_rows = torch.nonzero(
                restored[visual_global_rows] // 8 == rank, as_tuple=True
            )[0]
            torch.testing.assert_close(plan.visual_rows, expected_visual_rows)

            def reduce(local, _):
                local_expected = torch.zeros_like(visual_logits)
                local_expected[expected_visual_rows] = visual_logits[expected_visual_rows]
                torch.testing.assert_close(local, local_expected)
                return visual_logits

            collective = SimpleNamespace(Group=SimpleNamespace(TP=object()), all_reduce=reduce)
            path = "rtp_llm.models_py.distributed.collective_torch"
            with patch.dict(sys.modules, {path: collective}):
                torch.testing.assert_close(
                    plan.gates(local_logits, 4, 2.0), expected[expected_visual_rows]
                )

    def test_prefix_cut_is_rejected_and_text_remains_outside_the_plan(self):
        with self.assertRaisesRegex(ValueError, "entire maximal visual span"):
            build_visual_routing_plan(torch.tensor([[0, 2, 5]]), [4], [3], 4, "cpu")
        plan = build_visual_routing_plan(
            torch.tensor([[1, 9, 10], [0, 3, 4], [0, 4, 5]]),
            [5, 4], [2, 7], 9, "cpu",
        )
        self.assertEqual(plan.span_lengths, (2, 1))
        torch.testing.assert_close(plan.local_rows, torch.tensor([1, 2, 7]))


if __name__ == "__main__":
    unittest.main()
