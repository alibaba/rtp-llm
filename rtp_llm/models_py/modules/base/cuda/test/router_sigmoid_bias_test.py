"""Bit-exactness of the fused router sigmoid + correction bias (GroupTopK input).

The fused path must be indistinguishable from the two PyTorch ops it replaces:
same FP32 logits, same index order for equal scores, same native GroupTopK ids
and weights, unchanged inputs, and no RNG dependence (all inputs are fixed).

Runs with the real checkpoint gate/correction tensors when the model directory is
mounted, and with synthetic FP32 tensors otherwise.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import SkipTest, TestCase, main, mock

import torch

from rtp_llm.models_py.modules import GroupTopK
from rtp_llm.models_py.triton_kernels.common import router_sigmoid_bias as fusion

CHECKPOINT = "/mnt/hf3fs/3fs/liukan.lk/models/MiniMax-M3-Pro-NVFP4-private"
IMPORT_ENABLED = fusion._ENABLED
EXPERTS, HIDDEN = 384, 7168
LAYERS = (4, 67)
ROWS = (80, 120, 12000, 16128)
TOPK = 8
SCALING = 2.5


def checkpoint_layer(layer):
    index = Path(CHECKPOINT) / "model.safetensors.index.json"
    if not index.exists():
        return None
    from safetensors import safe_open

    weight_map = json.loads(index.read_bytes())["weight_map"]

    def tensor(suffix):
        key = f"language_model.model.layers.{layer}.block_sparse_moe.{suffix}"
        with safe_open(Path(CHECKPOINT) / weight_map[key], framework="pt", device="cpu") as shard:
            value = shard.get_tensor(key)
        assert value.dtype == torch.float32, value.dtype
        return value.cuda()

    return tensor("gate.weight"), tensor("e_score_correction_bias")


def router_logits(weight, rows, seed, scale=1.0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    hidden = torch.randn(
        (rows, HIDDEN), generator=generator, dtype=torch.bfloat16, device="cuda"
    ).float()
    return torch.nn.functional.linear(hidden * scale, weight)


def route(gating, correction, topk=TOPK, scaling=SCALING):
    rows = gating.shape[0]
    weights = torch.empty((rows, topk), dtype=torch.float32, device="cuda")
    ids = torch.empty((rows, topk), dtype=torch.int64, device="cuda")
    GroupTopK()(
        topk_weights=weights,
        topk_ids=ids,
        scores=gating,
        correction_bias=correction,
        n_group=1,
        topk_group=1,
        topk=topk,
        renormalize=True,
        routed_scaling_factor=scaling,
    )
    return ids, weights


def fusion_kernel_launches(call):
    """Number of _router_sigmoid_bias_kernel launches performed by `call`."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        call()
    torch.cuda.synchronize()
    return sum(1 for event in prof.events() if "_router_sigmoid_bias_kernel" in event.name)


def route_without_fusion(gating, correction, **kwargs):
    with mock.patch(
        "rtp_llm.models_py.modules.base.cuda.select_topk.fuse_router_sigmoid_bias",
        lambda *args, **kw: None,
    ):
        return route(gating, correction, **kwargs)


class RouterSigmoidBiasTest(TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            raise SkipTest("CUDA required")
        self._saved_enabled = fusion._ENABLED
        fusion._ENABLED = True
        layer = checkpoint_layer(LAYERS[0]) if os.path.isdir(CHECKPOINT) else None
        if layer is None:
            generator = torch.Generator(device="cuda").manual_seed(20261127)
            self.weight = (
                torch.randn((EXPERTS, HIDDEN), generator=generator, device="cuda") * 0.02
            )
            self.correction = (
                torch.randn((EXPERTS,), generator=generator, device="cuda") * 0.5
            )
            self.real_checkpoint = False
        else:
            self.weight, self.correction = layer
            self.real_checkpoint = True

    def tearDown(self):
        fusion._ENABLED = self._saved_enabled

    # ---- the fused op itself ------------------------------------------------
    def test_matches_pytorch_bitwise(self):
        for rows in ROWS:
            gating = router_logits(self.weight, rows, seed=rows + LAYERS[0])
            gating_snapshot = gating.clone()
            reference_scores = gating.float().sigmoid()
            reference_adjusted = reference_scores + self.correction.unsqueeze(0)
            fused = fusion.fuse_router_sigmoid_bias(gating, self.correction)
            self.assertIsNotNone(fused)
            scores, adjusted = fused
            self.assertTrue(
                torch.equal(scores.view(torch.int32), reference_scores.view(torch.int32)),
                f"score bits differ at rows={rows}",
            )
            self.assertTrue(
                torch.equal(adjusted.view(torch.int32), reference_adjusted.view(torch.int32)),
                f"adjusted bits differ at rows={rows}",
            )
            # Inputs are read-only.
            self.assertTrue(torch.equal(gating, gating_snapshot))

    def test_checkpoint_layers_match(self):
        if not os.path.isdir(CHECKPOINT):
            raise SkipTest("checkpoint not mounted")
        for layer in LAYERS:
            weight, correction = checkpoint_layer(layer)
            for rows in (80, 12000):
                gating = router_logits(weight, rows, seed=rows + layer)
                fused = fusion.fuse_router_sigmoid_bias(gating, correction)
                self.assertIsNotNone(fused)
                scores, adjusted = fused
                reference = gating.sigmoid()
                self.assertTrue(torch.equal(scores.view(torch.int32), reference.view(torch.int32)))
                self.assertTrue(
                    torch.equal(adjusted.view(torch.int32),
                                (reference + correction.unsqueeze(0)).view(torch.int32))
                )

    def test_rejects_unsupported_inputs(self):
        gating = router_logits(self.weight, 120, seed=7)
        self.assertIsNone(fusion.fuse_router_sigmoid_bias(gating.bfloat16(), self.correction))
        self.assertIsNone(fusion.fuse_router_sigmoid_bias(gating.t().contiguous().t(), self.correction))
        wide = torch.empty((120, EXPERTS * 2), dtype=torch.float32, device="cuda")
        self.assertFalse(wide[:, ::2].is_contiguous())
        self.assertIsNone(fusion.fuse_router_sigmoid_bias(wide[:, ::2], self.correction))
        self.assertIsNone(fusion.fuse_router_sigmoid_bias(gating, self.correction.half()))
        self.assertIsNone(fusion.fuse_router_sigmoid_bias(gating, self.correction[:-1]))
        self.assertIsNone(fusion.fuse_router_sigmoid_bias(gating.cpu(), self.correction.cpu()))
        self.assertIsNone(
            fusion.fuse_router_sigmoid_bias(gating.reshape(1, 120, EXPERTS), self.correction)
        )
        self.assertIsNone(
            fusion.fuse_router_sigmoid_bias(gating, self.correction, enabled=False)
        )

    # ---- the production entry ---------------------------------------------
    def test_group_topk_output_identical(self):
        for rows in (80, 120, 12000, 16128):
            gating = router_logits(self.weight, rows, seed=rows + 11)
            expected_ids, expected_weights = route_without_fusion(gating.clone(), self.correction)
            ids, weights = route(gating.clone(), self.correction)
            self.assertTrue(torch.equal(ids, expected_ids), f"ids differ at rows={rows}")
            self.assertTrue(
                torch.equal(weights.view(torch.int32), expected_weights.view(torch.int32)),
                f"weights differ at rows={rows}",
            )

    def test_fusion_does_not_touch_inputs(self):
        gating = router_logits(self.weight, 120, seed=13)
        gating_copy = gating.clone()
        correction_copy = self.correction.clone()
        fused = fusion.fuse_router_sigmoid_bias(gating, self.correction)
        self.assertIsNotNone(fused)
        self.assertTrue(torch.equal(gating, gating_copy))
        self.assertTrue(torch.equal(self.correction, correction_copy))
        self.assertFalse(fused[0].data_ptr() == gating.data_ptr())

    def test_ties_preserve_order(self):
        gating = router_logits(self.weight, 64, seed=17)
        # Force exact ties on the adjusted scores: identical rows and duplicated
        # experts (same logit and same correction bias) must resolve identically
        # in both arms.
        gating[1::2] = gating[0::2]
        gating[:, 1] = gating[:, 0]
        corrected = self.correction.clone()
        corrected[1] = corrected[0]
        expected_ids, expected_weights = route_without_fusion(gating.clone(), corrected)
        ids, weights = route(gating.clone(), corrected)
        self.assertTrue(torch.equal(ids, expected_ids))
        self.assertTrue(torch.equal(weights.view(torch.int32), expected_weights.view(torch.int32)))

    def test_non_finite_and_extreme_logits(self):
        gating = router_logits(self.weight, 96, seed=19)
        specials = [
            float("inf"),
            float("-inf"),
            float("nan"),
            1e38,
            -1e38,
            88.0,
            -88.0,
            0.0,
            -0.0,
            1e-38,
        ]
        for offset, value in enumerate(specials):
            gating[:, offset] = value
        reference_scores = gating.float().sigmoid()
        reference_adjusted = reference_scores + self.correction.unsqueeze(0)
        fused = fusion.fuse_router_sigmoid_bias(gating, self.correction)
        self.assertIsNotNone(fused)
        scores, adjusted = fused
        self.assertTrue(torch.equal(scores.view(torch.int32), reference_scores.view(torch.int32)))
        self.assertTrue(torch.equal(adjusted.view(torch.int32), reference_adjusted.view(torch.int32)))
        # The native op must still agree on ids/weights for these rows.
        expected_ids, expected_weights = route_without_fusion(gating.clone(), self.correction)
        ids, weights = route(gating.clone(), self.correction)
        self.assertTrue(torch.equal(ids, expected_ids))
        self.assertTrue(torch.equal(weights.view(torch.int32), expected_weights.view(torch.int32)))

    def test_wide_bit_pattern_matches_torch(self):
        # Bit-pattern sweep (including subnormals, NaN and Inf) bounds the risk of
        # a sigmoid implementation mismatch beyond the router's own range.
        bits = torch.arange(0, 1 << 24, dtype=torch.int64, device="cuda") * 251
        values = (bits & 0xFFFFFFFF).to(torch.uint32).view(torch.float32)
        values = values.reshape(4096, -1)
        correction = torch.zeros(values.shape[1], dtype=torch.float32, device="cuda")
        fused = fusion.fuse_router_sigmoid_bias(values, correction)
        self.assertIsNotNone(fused)
        scores, _ = fused
        self.assertTrue(torch.equal(scores.view(torch.int32), values.sigmoid().view(torch.int32)))

    def test_cuda_graph_reuses_buffers(self):
        gating = router_logits(self.weight, 12000, seed=23)
        correction = self.correction.clone()
        captured = {}

        def call():
            captured["out"] = fusion.fuse_router_sigmoid_bias(gating, correction)

        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        first = captured["out"]
        self.assertIsNotNone(first)
        graph.replay()
        torch.cuda.synchronize()
        second = captured["out"]
        self.assertEqual(first[0].data_ptr(), second[0].data_ptr())
        self.assertEqual(first[1].data_ptr(), second[1].data_ptr())

        gating.mul_(-0.75)
        correction.add_(0.25)
        graph.replay()
        torch.cuda.synchronize()
        scores, adjusted = captured["out"]
        self.assertTrue(torch.equal(scores, gating.sigmoid()))
        self.assertTrue(torch.equal(adjusted, gating.sigmoid() + correction.unsqueeze(0)))

    def test_plain_group_topk_never_launches_fused_kernel(self):
        # The process switch is on in this test (setUp forces _ENABLED=True and
        # the bazel/env default here is "1"), yet a plain GroupTopK must keep the
        # eager path: only an explicit opt-in may use the fused launch.
        rows = 128
        gating = router_logits(self.weight, rows, seed=29)
        ids = torch.empty((rows, TOPK), dtype=torch.int64, device="cuda")
        weights = torch.empty((rows, TOPK), dtype=torch.float32, device="cuda")

        def call():
            GroupTopK()(
                topk_weights=weights,
                topk_ids=ids,
                scores=gating.clone(),
                correction_bias=self.correction,
                n_group=1,
                topk_group=1,
                topk=TOPK,
                renormalize=True,
                routed_scaling_factor=SCALING,
            )

        self.assertEqual(fusion_kernel_launches(call), 0)
        expected_ids, expected_weights = route_without_fusion(gating.clone(), self.correction)
        self.assertTrue(torch.equal(ids, expected_ids))
        self.assertTrue(torch.equal(weights.view(torch.int32), expected_weights.view(torch.int32)))

    def test_opt_in_group_topk_launches_fused_kernel(self):
        rows = 128
        gating = router_logits(self.weight, rows, seed=31)
        ids = torch.empty((rows, TOPK), dtype=torch.int64, device="cuda")
        weights = torch.empty((rows, TOPK), dtype=torch.float32, device="cuda")

        def call():
            GroupTopK(fuse_sigmoid_bias=True)(
                topk_weights=weights,
                topk_ids=ids,
                scores=gating.clone(),
                correction_bias=self.correction,
                n_group=1,
                topk_group=1,
                topk=TOPK,
                renormalize=True,
                routed_scaling_factor=SCALING,
            )

        self.assertEqual(fusion_kernel_launches(call), 1)
        expected_ids, expected_weights = route_without_fusion(gating.clone(), self.correction)
        self.assertTrue(torch.equal(ids, expected_ids))
        self.assertTrue(torch.equal(weights.view(torch.int32), expected_weights.view(torch.int32)))

    def test_layer_opt_in_wiring(self):
        import inspect

        from rtp_llm.models_py.model_desc.generic_moe import GenericMoeLayer

        # Non-M3-Pro layers never opt in, whatever the process switch says.
        self.assertIs(GenericMoeLayer.group_topk_fuse_sigmoid_bias, False)
        # The construction site forwards the layer attribute to GroupTopK.
        source = inspect.getsource(GenericMoeLayer._forward_with_router_logits)
        self.assertIn("fuse_sigmoid_bias=self.group_topk_fuse_sigmoid_bias", source)
        self.assertFalse(
            GroupTopK(
                fuse_sigmoid_bias=GenericMoeLayer.group_topk_fuse_sigmoid_bias
            ).fuse_sigmoid_bias
        )
        try:
            from rtp_llm.models_py.modules.minimax_m3pro.moe import M3ProMoeLayer
        except Exception as error:  # pragma: no cover - runtime deps missing
            raise SkipTest(f"M3ProMoeLayer unavailable: {error}")
        # M3 Pro follows the single process switch, captured at import.
        self.assertEqual(M3ProMoeLayer.group_topk_fuse_sigmoid_bias, IMPORT_ENABLED)

    def test_disabled_by_default(self):
        code = (
            "import os,sys,torch;"
            "from rtp_llm.models_py.triton_kernels.common import router_sigmoid_bias as f;"
            "g=torch.zeros(2,8,device='cuda');b=torch.zeros(8,device='cuda');"
            "print(f._ENABLED, f.fuse_router_sigmoid_bias(g,b) is None)"
        )
        env = dict(os.environ)
        env.pop("RTP_LLM_M3PRO_ROUTER_SIGMOID_BIAS_FUSION", None)
        for name in ("PYTHONPATH", "LD_LIBRARY_PATH"):
            if name in os.environ:
                env[name] = os.environ[name]
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr[-400:])
        self.assertEqual(result.stdout.split()[-2:], ["False", "True"])


if __name__ == "__main__":
    main()