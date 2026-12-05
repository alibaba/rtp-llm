import unittest
from unittest import mock

import torch

from rtp_llm.models_py.modules.base.cuda import select_topk
from rtp_llm.models_py.modules.kimi_k3.router import KimiK3Router
from rtp_llm.models_py.triton_kernels.moe import sigmoid_topk


class K31DecodeTopKTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9183)
        self.assertEqual(torch.cuda.get_device_capability(), (10, 3))

    def assert_routes_close(self, actual, expected):
        torch.testing.assert_close(actual[0], expected[0], atol=1e-8, rtol=1e-6)
        torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)

    def test_score_boundary(self):
        bias = torch.zeros(896, device="cuda")
        near = torch.linspace(-1e-7, 1e-7, 896, device="cuda").repeat(16, 1)
        mixed = near.clone()
        mixed[:, ::4] = float("nan")
        mixed[:, 1::4] = float("inf")
        invalid = torch.full_like(near, float("nan"))
        partial = invalid.clone()
        partial[:, 100:108] = 0.0
        with_expert_zero = partial.clone()
        with_expert_zero[:, 0] = 0.0
        random = torch.randn((64, 896), device="cuda")
        cases = (near, mixed, invalid, partial, with_expert_zero, random[:16])
        for logits in cases:
            self.check_kernel(logits, bias, True, 1.0)

        for rows in (1, 8, 15, 16, 32, 64):
            for renormalize, scale in ((True, 2.5), (False, 2.5)):
                self.check_kernel(random[:rows], bias, renormalize, scale)

    def check_kernel(self, logits, bias, renormalize, scale):
        with self.subTest(rows=logits.shape[0], renormalize=renormalize, scale=scale):
            expected_weights, expected_ids = self.cuda_routes(
                logits, bias, renormalize, scale
            )
            actual_weights = torch.empty_like(expected_weights)
            actual_ids = torch.empty_like(expected_ids)
            sigmoid_topk.sigmoid_topk(
                logits, bias, actual_weights, actual_ids, renormalize, scale
            )
            self.assert_routes_close(
                (actual_weights, actual_ids), (expected_weights, expected_ids)
            )

    def cuda_routes(self, logits, bias, renormalize=True, scale=1.0):
        weights = torch.empty((logits.shape[0], 16), device=logits.device)
        ids = torch.empty_like(weights, dtype=torch.int32)
        select_topk.GroupTopK().forward_fused_sigmoid(
            weights, ids, logits, bias, 16, renormalize, scale
        )
        return weights, ids

    def test_other_expert_counts_and_top_k(self):
        for experts, top_k in ((1, 1), (256, 8), (257, 1), (257, 5), (513, 17)):
            with self.subTest(experts=experts, top_k=top_k):
                logits = torch.zeros((2, experts), device="cuda")
                logits[1] = torch.linspace(-10, 10, experts, device="cuda")
                bias = torch.arange(experts, device="cuda", dtype=torch.float32) % 5 / 8
                scores = logits.sigmoid()
                expected_ids = (scores + bias).argsort(descending=True, stable=True)[
                    :, :top_k
                ]
                expected_weights = scores.gather(1, expected_ids)
                expected_weights *= 2.5 / expected_weights.sum(1, keepdim=True)

                weights = torch.empty_like(expected_weights)
                ids = torch.empty_like(expected_ids, dtype=torch.int32).contiguous()
                sigmoid_topk.sigmoid_topk(logits, bias, weights, ids, True, 2.5)
                self.assert_routes_close(
                    (weights, ids), (expected_weights, expected_ids.int())
                )

    def test_small_batch_dispatch(self):
        weight = torch.zeros((16, 896), device="cuda", dtype=torch.bfloat16)
        bias = torch.zeros(896, device="cuda")
        logits = torch.zeros((65, 896), device=bias.device)
        router = KimiK3Router(
            weight, bias, top_k=16, groups=1, top_groups=1, renormalize=True, scale=1.0
        )
        with (
            mock.patch.object(
                sigmoid_topk, "sigmoid_topk", wraps=sigmoid_topk.sigmoid_topk
            ) as triton_topk,
            mock.patch.object(
                router.group_topk,
                "forward_fused_sigmoid",
                wraps=router.group_topk.forward_fused_sigmoid,
            ) as cuda_topk,
        ):
            router._select_routes(logits[:4])
            router._select_routes(logits[:32])
            router._select_routes(logits[:64])
            router._select_routes(logits)
            triton_topk.assert_not_called()
            self.assertEqual(cuda_topk.call_count, 4)

    def test_router_eager_and_graph(self):
        weight = torch.randn((7168, 896), device="cuda", dtype=torch.bfloat16) * 0.02
        bias = torch.randn(896, device="cuda") * 0.05
        kwargs = dict(top_k=16, groups=1, top_groups=1, renormalize=True, scale=1.0)
        router = KimiK3Router(weight, bias, **kwargs)

        def baseline(hidden):
            return self.cuda_routes(router._project_logits(hidden), bias)

        hidden = torch.randn((16, 7168), device="cuda", dtype=torch.bfloat16)
        self.assert_routes_close(router(hidden), baseline(hidden))
        self.assert_routes_close(router(hidden[:8]), baseline(hidden[:8]))
        for repeats in (4, 8):
            larger = hidden.repeat(repeats, 1)
            self.assert_routes_close(router(larger), baseline(larger))

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = router(hidden)
        for _ in range(3):
            hidden.normal_()
            expected = baseline(hidden)
            graph.replay()
            self.assert_routes_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
