"""UT for the generic fused router-gate epilogue (MOE_GATE_FUSED).

Verifies exact top-k index parity and tight FP32 weight tolerance against
the eager router epilogue across scoring modes, biases, grouped top-k, and
non-finite fallback.
"""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.gate import (
    _select_routes_with_nonfinite_fallback,
)
from rtp_llm.models_py.triton_kernels.moe.gate_fused import (
    _gate_moe_topk_kernel,
    fused_moe_gate,
    fused_sqrtsoftplus_gate,
    fused_sqrtsoftplus_hash_gate,
)


def _eager_general_gate(
    scores,
    bias,
    topk,
    *,
    score_func="sqrtsoftplus",
    route_scale=1.0,
    normalize=True,
    norm_eps=1e-12,
    n_group=0,
    topk_group=0,
    bias_vl=None,
    image_token_mask=None,
):
    s = scores.float()
    s_active = {
        "softmax": lambda t: t.softmax(dim=-1),
        "sigmoid": torch.sigmoid,
        "sqrtsoftplus": lambda t: F.softplus(t).sqrt(),
        "identity": lambda t: t,
    }[score_func](s)
    if bias is not None:
        b = (
            torch.where(image_token_mask.unsqueeze(-1), bias_vl.float(), bias.float())
            if bias_vl is not None and image_token_mask is not None
            else bias.float()
        )
        s_biased = s_active + b
    else:
        s_biased = s_active

    if n_group > 1 and topk_group < n_group:
        n_tokens, experts = s_biased.shape
        g_scores = (
            s_biased.view(n_tokens, n_group, experts // n_group)
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        g_idx = torch.topk(g_scores, k=topk_group, dim=-1, sorted=False)[1]
        g_mask = torch.zeros_like(g_scores).scatter_(1, g_idx, 1.0)
        s_mask = (
            g_mask.unsqueeze(-1)
            .expand(n_tokens, n_group, experts // n_group)
            .reshape(n_tokens, experts)
        )
        s_biased = s_biased.masked_fill(~s_mask.bool(), float("-inf"))

    indices = s_biased.topk(topk, dim=-1)[1]
    weights = s_active.gather(1, indices)
    if normalize:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + norm_eps)
    return weights * route_scale, indices


class _Sm100TestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
            raise AssertionError("CUDA SM100 is required by this dedicated target")


class GateFusedEquivTest(_Sm100TestCase):
    def test_sqrtsoftplus_shapes(self):
        cases = (
            (128, 256, 6, 2.5),
            (1, 256, 6, 2.5),
            (16, 256, 6, 2.5),
            (1024, 256, 6, 2.5),
            (64, 128, 4, 2.5),
            (64, 256, 8, 2.5),
        )
        for n, e, k, route_scale in cases:
            with self.subTest(N=n, E=e, K=k):
                torch.manual_seed(0)
                scores = torch.randn(n, e, device="cuda:0", dtype=torch.float32)
                bias = torch.randn(e, device="cuda:0", dtype=torch.float32) * 0.1
                w_ref, i_ref = _eager_general_gate(
                    scores, bias, k, route_scale=route_scale
                )
                w_fused, i_fused = fused_sqrtsoftplus_gate(
                    scores.contiguous(),
                    bias.contiguous(),
                    topk=k,
                    route_scale=route_scale,
                    norm_eps=1e-12,
                )
                self.assertEqual(i_ref.tolist(), i_fused.tolist())
                rel_max = (w_ref - w_fused).abs().max().item() / (
                    w_ref.abs().mean().item() + 1e-9
                )
                self.assertLess(rel_max, 1e-4)

    def test_indices_unique_per_row(self):
        torch.manual_seed(1)
        n, e, k = 32, 256, 6
        scores = torch.randn(n, e, device="cuda:0", dtype=torch.float32)
        bias = torch.randn(e, device="cuda:0", dtype=torch.float32) * 0.1
        _, i_fused = fused_sqrtsoftplus_gate(
            scores.contiguous(),
            bias.contiguous(),
            topk=k,
            route_scale=1.0,
            norm_eps=1e-12,
        )
        for row in range(n):
            self.assertEqual(len(set(i_fused[row].tolist())), k)

    def test_weights_normalized(self):
        torch.manual_seed(2)
        route_scale = 2.5
        scores = torch.randn(32, 256, device="cuda:0", dtype=torch.float32)
        bias = torch.randn(256, device="cuda:0", dtype=torch.float32) * 0.1
        w, _ = fused_sqrtsoftplus_gate(
            scores.contiguous(),
            bias.contiguous(),
            topk=6,
            route_scale=route_scale,
            norm_eps=1e-12,
        )
        rel = (w.sum(dim=-1) - route_scale).abs() / route_scale
        self.assertLess(rel.max().item(), 1e-5)

    def test_nonfinite_rows_use_safe_fallback(self):
        device, n, e, k, route_scale = "cuda:0", 4, 256, 6, 2.5
        scores = torch.randn(n, e, device=device, dtype=torch.float32)
        bias = torch.randn(e, device=device, dtype=torch.float32) * 0.1
        scores[0, 3], scores[1, 7], scores[2, 11] = (
            float("nan"),
            float("inf"),
            -float("inf"),
        )

        weights, indices = fused_sqrtsoftplus_gate(
            scores.contiguous(),
            bias.contiguous(),
            topk=k,
            route_scale=route_scale,
            norm_eps=1e-12,
        )
        torch.cuda.synchronize()
        expected_indices = torch.arange(k, device=device, dtype=torch.int64)
        expected_weights = torch.full(
            (k,), route_scale / k, device=device, dtype=torch.float32
        )
        for row in range(3):
            self.assertTrue(torch.equal(indices[row], expected_indices))
            self.assertTrue(torch.allclose(weights[row], expected_weights))
        self.assertTrue(torch.isfinite(weights).all().item())
        self.assertTrue(((indices >= 0) & (indices < e)).all().item())

    def test_hash_gate_matches_selected_score_reference(self):
        torch.manual_seed(3)
        device, n, e, k, vocab = "cuda:0", 64, 256, 6, 512
        scores = torch.randn(n, e, device=device, dtype=torch.bfloat16)
        input_ids = torch.randint(vocab, (n,), device=device, dtype=torch.long)
        tid2eid = torch.stack(
            [torch.randperm(e, device=device)[:k] for _ in range(vocab)]
        ).contiguous()
        expected = F.softplus(scores.float().gather(1, tid2eid[input_ids])).sqrt()
        expected = expected / (expected.sum(dim=-1, keepdim=True) + 1e-12) * 2.5

        weights, indices = fused_sqrtsoftplus_hash_gate(
            scores.contiguous(), input_ids, tid2eid, route_scale=2.5
        )
        self.assertTrue(torch.equal(indices, tid2eid[input_ids]))
        self.assertTrue(torch.allclose(weights, expected, rtol=1e-4, atol=1e-6))


class GateEagerNonfiniteTest(unittest.TestCase):
    def test_nonfinite_rows_use_safe_fallback(self):
        n, e, k, route_scale = 4, 16, 6, 2.5
        orig = torch.rand(n, e, dtype=torch.float32)
        rank = orig + torch.randn(e) * 0.1
        for r, c, val in (
            (0, 3, float("nan")),
            (1, 7, float("inf")),
            (2, 11, -float("inf")),
        ):
            orig[r, c] = rank[r, c] = val

        weights, indices = _select_routes_with_nonfinite_fallback(
            orig, rank, k, route_scale, True
        )
        expected_w = torch.full((k,), route_scale / k, dtype=torch.float32)
        for row in range(3):
            self.assertTrue(torch.allclose(weights[row], expected_w))
        self.assertTrue(torch.isfinite(weights).all().item())
        self.assertTrue(((indices >= 0) & (indices < e)).all().item())


class GeneralizedGateFusedTest(_Sm100TestCase):
    def _assert_matches_eager(self, **kwargs):
        w_ref, i_ref = _eager_general_gate(**kwargs)
        w_got, i_got = fused_moe_gate(**kwargs)
        self.assertEqual((i_got.dtype, w_got.dtype), (torch.int64, torch.float32))
        self.assertEqual(i_ref.tolist(), i_got.tolist())
        torch.testing.assert_close(w_got, w_ref, rtol=1e-4, atol=1e-5)

    def test_softmax_sigmoid_identity_with_and_without_bias(self):
        torch.manual_seed(11)
        device = "cuda:0"
        modes = (
            ("softmax", False),
            ("sigmoid", True),
            ("sigmoid", False),
            ("identity", True),
            ("sqrtsoftplus", True),
        )
        for dtype in (torch.float32, torch.bfloat16):
            for score_func, normalize in modes:
                for use_bias in (False, True):
                    with self.subTest(
                        dtype=dtype,
                        score_func=score_func,
                        normalize=normalize,
                        use_bias=use_bias,
                    ):
                        if dtype == torch.bfloat16 and not use_bias:
                            # Distinct per-row bf16 scores avoid tie collisions without bias.
                            perm = torch.stack(
                                [torch.randperm(130, device=device) for _ in range(29)]
                            )
                            scores = ((perm.float() - 65.0) * 0.05).to(torch.bfloat16)
                        else:
                            scores = torch.randn(29, 130, device=device, dtype=dtype)
                        bias = (
                            torch.randn(130, device=device, dtype=torch.float32) * 0.1
                            if use_bias
                            else None
                        )
                        self._assert_matches_eager(
                            scores=scores,
                            bias=bias,
                            topk=6,
                            score_func=score_func,
                            route_scale=2.5,
                            normalize=normalize,
                        )

    def test_visual_bias_and_non_multiple_of_4_experts(self):
        torch.manual_seed(12)
        device, n, e, k = "cuda:0", 17, 37, 5
        self._assert_matches_eager(
            scores=torch.randn(n, e + 8, device=device, dtype=torch.bfloat16)[:, :e],
            bias=torch.randn(e, device=device, dtype=torch.float32) * 0.2,
            topk=k,
            score_func="sigmoid",
            route_scale=1.5,
            normalize=True,
            bias_vl=torch.randn(e, device=device, dtype=torch.float32) * 0.2,
            image_token_mask=(torch.arange(n, device=device) % 3) == 0,
        )

    def test_grouped_topk_parity_and_nonfinite_fallback(self):
        torch.manual_seed(13)
        device, n, e, k = "cuda:0", 24, 256, 8
        scores = torch.randn(n, e, device=device, dtype=torch.float32)
        bias = torch.randn(e, device=device, dtype=torch.float32) * 0.2
        self._assert_matches_eager(
            scores=scores,
            bias=bias,
            topk=k,
            score_func="sigmoid",
            route_scale=2.5,
            normalize=True,
            n_group=8,
            topk_group=4,
        )
        scores_bad = scores[:4].clone()
        scores_bad[0, 5], scores_bad[2, 9] = float("nan"), float("inf")
        w_bad, i_bad = fused_moe_gate(
            scores_bad,
            bias,
            topk=k,
            score_func="softmax",
            route_scale=2.0,
            normalize=False,
            n_group=8,
            topk_group=4,
        )
        expected_i = torch.arange(k, device=device, dtype=torch.int64)
        expected_w = torch.full((k,), 2.0 / k, device=device, dtype=torch.float32)
        for row in (0, 2):
            self.assertTrue(torch.equal(i_bad[row], expected_i))
            self.assertTrue(torch.allclose(w_bad[row], expected_w))

    def test_token_count_not_specialized_in_triton_cache(self):
        self.assertIn("N", _gate_moe_topk_kernel.do_not_specialize)
        bias = torch.zeros(64, device="cuda:0", dtype=torch.float32)
        cache = _gate_moe_topk_kernel.device_caches[torch.cuda.current_device()][0]
        before = len(cache)
        fused_moe_gate(
            torch.randn(1, 64, device="cuda:0"), bias, topk=4, score_func="softmax"
        )
        mid = len(cache)
        for n in (7, 19, 65):
            fused_moe_gate(
                torch.randn(n, 64, device="cuda:0"), bias, topk=4, score_func="softmax"
            )
        self.assertGreaterEqual(mid, before)
        self.assertEqual(len(cache), mid)


if __name__ == "__main__":
    unittest.main()
