"""CPU unit tests for DSV4.1 norm-predictor top-p pruning.

No CUDA or DeepGEMM needed: mask logic, fallback rows, FP8 -> BF16 loading,
config validation, and manager guards run on host tensors. The optional
``RealPredictorConsistencyTest`` activates only when
``DSV4_NORM_REAL_PREDICTOR_DIR`` points at a real predictor set.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from rtp_llm.models_py.modules.dsv41.moe import norm_pruning
from rtp_llm.models_py.modules.dsv41.moe.norm_pruning import (
    INVALID_EXPERT_ID,
    NormPruningManager,
    prune_topk_inplace,
    prune_topk_supported,
)
from rtp_llm.models_py.modules.dsv41.moe.norm_pruning.config import (
    CONFIG_FILENAME,
    PREDICTOR_FILENAME,
    NormPredictorConfig,
)
from rtp_llm.models_py.modules.dsv41.moe.norm_pruning.predictor import (
    NormPredictorLayer,
)
from rtp_llm.models_py.modules.dsv41.moe.norm_pruning.top_p import (
    prune_routes,
    select_top_p_mask,
)

_REAL_PREDICTOR_DIR = os.environ.get("DSV4_NORM_REAL_PREDICTOR_DIR")


def _write_predictor_set(
    directory: Path,
    *,
    layers=(0, 1),
    hidden=8,
    bottleneck=4,
    experts=6,
    overrides=None,
) -> Path:
    config = {
        "format": "dsv41-positive-norm-predictor-v3",
        "input": "post_ffn_norm_pre_router_hidden_states",
        "output_transform": "softplus",
        "output_epsilon": 1e-6,
        "hidden_size": hidden,
        "bottleneck": bottleneck,
        "num_experts": experts,
        "layers": list(layers),
    }
    if overrides:
        config.update(overrides)
    (directory / CONFIG_FILENAME).write_text(json.dumps(config), encoding="utf-8")
    for layer_id in layers:
        state = {
            "fc1.weight": torch.randn(bottleneck, hidden).to(torch.float8_e4m3fn),
            "fc1.bias": torch.randn(bottleneck).to(torch.float8_e4m3fn),
            "fc2.weight": torch.randn(experts, bottleneck).to(torch.float8_e4m3fn),
            "fc2.bias": torch.randn(experts).to(torch.float8_e4m3fn),
        }
        torch.save(state, directory / PREDICTOR_FILENAME.format(layer_id=layer_id))
    return directory


class _FixedPredictor(torch.nn.Module):
    """Deterministic predictor stub: expert i contributes i."""

    def __init__(self, num_experts=6):
        super().__init__()
        self.num_experts = num_experts
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        row = torch.arange(self.num_experts, dtype=torch.float32)
        return row.unsqueeze(0).expand(x.size(0), -1)


class _TempDirTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def load_config(self, **kwargs) -> NormPredictorConfig:
        _write_predictor_set(self.dir, **kwargs)
        return NormPredictorConfig.load(self.dir)


class TopPMaskTest(unittest.TestCase):
    def test_reference_six_expert_example_keeps_three(self):
        mass = torch.tensor([[0.38, 0.25, 0.17, 0.10, 0.06, 0.04]])
        self.assertEqual(
            select_top_p_mask(mass, 0.75).tolist(),
            [[True, True, True, False, False, False]],
        )

    def test_top_p_one_keeps_every_route(self):
        mass = torch.tensor([[0.38, 0.25, 0.17, 0.10, 0.06, 0.04]])
        self.assertTrue(select_top_p_mask(mass, 1.0).all())

    def test_tiny_top_p_keeps_only_the_first_ranked_route(self):
        mass = torch.tensor([[0.1, 0.5, 0.2, 0.2]])
        self.assertEqual(
            select_top_p_mask(mass, 1e-6).tolist(),
            [[False, True, False, False]],
        )

    def test_empty_batch(self):
        mask = select_top_p_mask(torch.zeros(0, 6), 0.75)
        self.assertEqual(tuple(mask.shape), (0, 6))
        self.assertEqual(mask.dtype, torch.bool)

    def test_invalid_top_p(self):
        mass = torch.rand(2, 6)
        for value in (0.0, -0.1, 1.0001):
            with self.assertRaises(ValueError):
                select_top_p_mask(mass, value)


class PruneRoutesTest(unittest.TestCase):
    def test_prunes_outside_top_p_without_renormalizing(self):
        weights = torch.ones(1, 6)
        indices = torch.arange(6).unsqueeze(0)
        predicted = torch.tensor([[10.0, 5.0, 3.0, 2.0, 1.0, 0.5]])
        pruned_weights, pruned_indices = prune_routes(weights, indices, predicted, 0.75)
        self.assertEqual(pruned_indices.tolist(), [[0, 1, 2, -1, -1, -1]])
        self.assertEqual(pruned_weights.tolist(), [[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])

    def test_zero_contribution_falls_back_to_router_weights(self):
        weights = torch.tensor([[0.40, 0.30, 0.12, 0.09, 0.05, 0.04]])
        indices = torch.arange(6).unsqueeze(0)
        predicted = torch.zeros(1, 6)
        pruned_weights, pruned_indices = prune_routes(weights, indices, predicted, 0.75)
        self.assertEqual(pruned_indices.tolist(), [[0, 1, 2, -1, -1, -1]])
        torch.testing.assert_close(
            pruned_weights, torch.tensor([[0.40, 0.30, 0.12, 0.0, 0.0, 0.0]])
        )

    def test_pre_pruned_slots_stay_pruned(self):
        weights = torch.zeros(1, 6)
        indices = torch.tensor([[0, -1, 2, 3, -1, 5]])
        predicted = torch.ones(1, 6)
        pruned_weights, pruned_indices = prune_routes(weights, indices, predicted, 0.75)
        self.assertEqual(pruned_indices.tolist(), [[0, -1, 2, 3, -1, 5]])
        self.assertEqual(pruned_weights.tolist(), [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

    def test_single_token_keeps_first_rank(self):
        weights = torch.ones(1, 6)
        indices = torch.arange(6).unsqueeze(0)
        predicted = torch.arange(6, dtype=torch.float32).unsqueeze(0)
        pruned_weights, pruned_indices = prune_routes(weights, indices, predicted, 0.3)
        self.assertEqual(pruned_indices.tolist(), [[-1, -1, -1, -1, -1, 5]])
        self.assertEqual(pruned_weights.tolist(), [[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])

    def test_empty_batch(self):
        weights = torch.ones(0, 6)
        indices = torch.arange(6).unsqueeze(0).expand(0, 6)
        predicted = torch.ones(0, 6)
        pruned_weights, pruned_indices = prune_routes(weights, indices, predicted, 0.75)
        self.assertEqual(tuple(pruned_weights.shape), (0, 6))
        self.assertEqual(tuple(pruned_indices.shape), (0, 6))

    def test_invalid_expert_id_is_minus_one(self):
        self.assertEqual(INVALID_EXPERT_ID, -1)

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            prune_routes(
                torch.ones(2, 6),
                torch.zeros(2, 5, dtype=torch.long),
                torch.ones(2, 6),
                0.75,
            )


class PredictorConfigTest(_TempDirTestCase):
    def test_loads_valid_config(self):
        config = self.load_config(layers=(0, 1))
        self.assertEqual(config.layers, (0, 1))
        self.assertEqual(config.hidden_size, 8)
        self.assertEqual(config.predictor_path(1).name, "norm_predictor_layer_1.pt")
        with self.assertRaises(ValueError):
            config.predictor_path(2)

    def test_rejects_wrong_format(self):
        with self.assertRaises(ValueError):
            self.load_config(layers=(0,), overrides={"format": "v2"})

    def test_rejects_wrong_output_transform(self):
        with self.assertRaises(ValueError):
            self.load_config(layers=(0,), overrides={"output_transform": "relu"})

    def test_rejects_wrong_epsilon(self):
        with self.assertRaises(ValueError):
            self.load_config(layers=(0,), overrides={"output_epsilon": 1e-5})

    def test_rejects_non_contiguous_layers(self):
        with self.assertRaises(ValueError):
            self.load_config(layers=(0, 1, 2), overrides={"layers": [0, 2, 3]})

    def test_rejects_missing_layer_file(self):
        self.load_config(layers=(0, 1))
        (self.dir / PREDICTOR_FILENAME.format(layer_id=1)).unlink()
        with self.assertRaises(FileNotFoundError):
            NormPredictorConfig.load(self.dir)

    def test_rejects_missing_config_file(self):
        with self.assertRaises(FileNotFoundError):
            NormPredictorConfig.load(self.dir)

    def test_require_checks_model_match(self):
        config = self.load_config(layers=(0, 1))
        config.require(hidden_size=8, bottleneck=4, num_experts=6, num_layers=2)
        with self.assertRaises(ValueError):
            config.require(hidden_size=5120, bottleneck=4, num_experts=6, num_layers=2)
        with self.assertRaises(ValueError):
            config.require(hidden_size=8, bottleneck=4, num_experts=384, num_layers=2)
        with self.assertRaises(ValueError):
            config.require(hidden_size=8, bottleneck=4, num_experts=6, num_layers=40)


class PredictorLayerTest(_TempDirTestCase):
    def test_fp8_checkpoint_casts_to_bf16(self):
        config = self.load_config(layers=(0,))
        layer = NormPredictorLayer.from_file(config, 0, torch.bfloat16)
        for name, param in layer.named_parameters():
            self.assertEqual(param.dtype, torch.bfloat16, name)
        out = layer(torch.randn(5, 8, dtype=torch.bfloat16))
        self.assertEqual(tuple(out.shape), (5, 6))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all())

    def test_zero_weights_produce_softplus_epsilon_floor(self):
        config = self.load_config(layers=(0,))
        state_path = self.dir / PREDICTOR_FILENAME.format(layer_id=0)
        zeros = {
            "fc1.weight": torch.zeros(4, 8, dtype=torch.float8_e4m3fn),
            "fc1.bias": torch.zeros(4, dtype=torch.float8_e4m3fn),
            "fc2.weight": torch.zeros(6, 4, dtype=torch.float8_e4m3fn),
            "fc2.bias": torch.zeros(6, dtype=torch.float8_e4m3fn),
        }
        torch.save(zeros, state_path)
        layer = NormPredictorLayer.from_file(config, 0, torch.bfloat16)
        out = layer(torch.randn(3, 8, dtype=torch.bfloat16))
        self.assertTrue(torch.allclose(out, torch.full_like(out, math.log(2.0) + 1e-6)))

    def test_fp32_mode_preserves_dtype(self):
        config = self.load_config(layers=(0,))
        layer = NormPredictorLayer.from_file(config, 0, torch.float32)
        out = layer(torch.randn(2, 8, dtype=torch.bfloat16))
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(layer.fc1.weight.dtype, torch.float32)

    def test_rejects_wrong_tensor_shape(self):
        config = self.load_config(layers=(0,))
        state = {
            "fc1.weight": torch.zeros(3, 8, dtype=torch.float8_e4m3fn),
            "fc1.bias": torch.zeros(4, dtype=torch.float8_e4m3fn),
            "fc2.weight": torch.zeros(6, 4, dtype=torch.float8_e4m3fn),
            "fc2.bias": torch.zeros(6, dtype=torch.float8_e4m3fn),
        }
        torch.save(state, self.dir / PREDICTOR_FILENAME.format(layer_id=0))
        with self.assertRaises(ValueError):
            NormPredictorLayer.from_file(config, 0, torch.bfloat16)

    def test_rejects_missing_tensor(self):
        config = self.load_config(layers=(0,))
        torch.save(
            {"fc1.weight": torch.zeros(4, 8, dtype=torch.float8_e4m3fn)},
            self.dir / PREDICTOR_FILENAME.format(layer_id=0),
        )
        with self.assertRaises(ValueError):
            NormPredictorLayer.from_file(config, 0, torch.bfloat16)


class ManagerTest(_TempDirTestCase):
    def make_manager(self, **kwargs) -> NormPruningManager:
        config = self.load_config(layers=(0, 1))
        return NormPruningManager(config, 0.75, torch.bfloat16, **kwargs)

    def test_applies_matches_layer_and_model_dims(self):
        manager = self.make_manager()
        self.assertTrue(manager.applies(0, 8, 6))
        self.assertFalse(manager.applies(0, 8, 128))  # DSpARK draft width
        self.assertFalse(manager.applies(0, 512, 6))  # draft hidden size
        self.assertFalse(manager.applies(7, 8, 6))  # layer not covered

    def test_validate_runtime_guards(self):
        manager = self.make_manager()
        for strategy in ("mega", "mega_se", "local_loop"):
            manager.validate_runtime(strategy, False)
        for strategy in ("deepep", "grouped_fp4"):
            with self.assertRaises(ValueError):
                manager.validate_runtime(strategy, False)
        with self.assertRaises(ValueError):
            manager.validate_runtime("mega", True)
        # Speculative decoding is allowed: draft MoE blocks opt out via
        # ``norm_pruning_enabled=False`` instead of a global env guard.
        with mock.patch.dict(os.environ, {"SP_TYPE": "eagle"}):
            manager.validate_runtime("mega", False)

    def test_apply_prunes_and_caches_layer(self):
        manager = self.make_manager()
        manager._layers[0] = _FixedPredictor()
        weights = torch.full((4, 6), 1.0)
        indices = torch.arange(6).unsqueeze(0).expand(4, 6).contiguous()
        pruned_weights, pruned_indices = manager.apply(
            0, torch.randn(4, 8), weights, indices
        )
        self.assertEqual(pruned_indices.dtype, torch.int64)
        keep = pruned_indices >= 0
        self.assertTrue(keep.any(dim=-1).all())
        self.assertTrue((pruned_weights[~keep] == 0).all())
        self.assertEqual(keep.sum(dim=-1).tolist(), [3, 3, 3, 3])
        self.assertEqual(pruned_indices[0].tolist(), [-1, -1, -1, 3, 4, 5])
        self.assertIs(manager._layers[0], manager._get_layer(0, torch.device("cpu")))

    def test_preload_inside_meta_scope_builds_real_layers(self):
        manager = self.make_manager()
        with torch.device("meta"):
            manager.preload(torch.device("cpu"))
        for layer_id in (0, 1):
            layer = manager._layers[layer_id]
            for name, parameter in layer.named_parameters():
                self.assertFalse(parameter.is_meta, f"L{layer_id} {name}")
            out = layer(torch.randn(3, 8))
            self.assertTrue(torch.isfinite(out).all())

    def test_audit_emits_cumulative_keep(self):
        manager = self.make_manager(audit=True, audit_interval=1)
        manager._layers[0] = _FixedPredictor()
        weights = torch.full((4, 6), 1.0)
        indices = torch.arange(6).unsqueeze(0).expand(4, 6).contiguous()
        with self.assertLogs(level="INFO") as captured:
            manager.apply(0, torch.randn(4, 8), weights, indices)
        self.assertTrue(
            any("cumulative_avg_keep" in line for line in captured.output),
            captured.output,
        )


class BuildFromEnvTest(_TempDirTestCase):
    def _clean_env(self, **overrides):
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("DSV4_NORM_")
        }
        env.update(overrides)
        return mock.patch.dict(os.environ, env, clear=True)

    def test_disabled_by_default(self):
        with self._clean_env():
            self.assertIsNone(norm_pruning._build_manager())

    def test_disabled_when_zero(self):
        with self._clean_env(DSV4_NORM_TOPP="0"):
            self.assertIsNone(norm_pruning._build_manager())

    def test_requires_predictor_dir(self):
        with self._clean_env(DSV4_NORM_TOPP="0.75", DSV4_NORM_PREDICTOR_DIR=""):
            with self.assertRaises(ValueError):
                norm_pruning._build_manager()

    def test_rejects_invalid_top_p(self):
        for value in ("abc", "1.5", "-0.1"):
            with self._clean_env(
                DSV4_NORM_TOPP=value, DSV4_NORM_PREDICTOR_DIR=str(self.dir)
            ):
                with self.assertRaises(ValueError):
                    norm_pruning._build_manager()

    def test_rejects_non_flash_predictor_set(self):
        _write_predictor_set(self.dir, layers=(0, 1))
        with self._clean_env(
            DSV4_NORM_TOPP="0.75", DSV4_NORM_PREDICTOR_DIR=str(self.dir)
        ):
            with self.assertRaises(ValueError):
                norm_pruning._build_manager()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class FusedPruneKernelTest(unittest.TestCase):
    """The fused prune(+map) kernel must match the torch reference."""

    TOKENS = 64
    EXPERTS = 6
    TOPK = 6
    TOP_P = 0.75

    def setUp(self):
        torch.manual_seed(0)
        self.indices = torch.stack(
            [torch.randperm(self.EXPERTS, device="cuda") for _ in range(self.TOKENS)]
        ).to(torch.int64)
        self.weights = torch.rand(self.TOKENS, self.TOPK, device="cuda") * 1.5
        self.norms = torch.rand(self.TOKENS, self.EXPERTS, device="cuda") + 0.05

    def _run_fused(self, eplb_layer=None):
        weights = self.weights.clone()
        indices = self.indices.clone()
        self.assertTrue(prune_topk_supported(indices, weights, self.norms))
        prune_topk_inplace(indices, weights, self.norms, self.TOP_P, eplb_layer)
        return weights, indices

    def test_matches_torch_reference(self):
        ref_w, ref_i = prune_routes(
            self.weights.clone(), self.indices.clone(), self.norms, self.TOP_P
        )
        weights, indices = self._run_fused()
        self.assertTrue(torch.equal(indices, ref_i), indices[0].tolist())
        self.assertTrue(torch.equal(weights, ref_w))

    def test_ties_follow_slot_order(self):
        norms = torch.ones(2, self.EXPERTS, device="cuda")
        weights = torch.ones(2, self.TOPK, device="cuda")
        indices = torch.arange(self.EXPERTS, device="cuda").repeat(2, 1)
        ref_w, ref_i = prune_routes(weights.clone(), indices.clone(), norms, 0.5)
        pruned_w = weights.clone()
        pruned_i = indices.clone()
        prune_topk_inplace(pruned_i, pruned_w, norms, 0.5)
        self.assertTrue(torch.equal(pruned_i, ref_i))
        self.assertEqual(pruned_i[0].tolist(), [0, 1, 2, -1, -1, -1])

    def test_invalid_ids_stay_pruned(self):
        indices = self.indices.clone()
        weights = self.weights.clone()
        indices[:, 0] = INVALID_EXPERT_ID
        prune_topk_inplace(indices, weights, self.norms, 1.0)
        self.assertTrue((indices[:, 0] == INVALID_EXPERT_ID).all())
        self.assertTrue((weights[:, 0] == 0).all())
        self.assertTrue(torch.equal(indices[:, 1:], self.indices[:, 1:]))

    def _eplb_layer(self, replica_offset=0):
        from rtp_llm.eplb.runtime import EplbLayer

        logical, physical, num_local = self.EXPERTS, 8, 2
        num_dup = physical - logical + 1
        counts = torch.tensor([3, 1, 1, 1, 1, 1], device="cuda")
        mapping = torch.full((logical, num_dup), -1, device="cuda", dtype=torch.int32)
        mapping[0, 0:3] = torch.tensor([0, 1, 2], device="cuda")
        for expert in range(1, logical):
            mapping[expert, 0] = 2 + expert
        return EplbLayer(
            0,
            mapping,
            counts,
            [torch.zeros(num_local, 4, device="cuda")],
            ep_rank=0,
            replica_offset=replica_offset,
        )

    def test_map_matches_map_ids(self):
        layer = self._eplb_layer()
        ref_w, ref_i = prune_routes(
            self.weights.clone(), self.indices.clone(), self.norms, self.TOP_P
        )
        weights, indices = self._run_fused(layer)
        self.assertTrue(torch.equal(indices, layer.map_ids(ref_i)))
        self.assertTrue(torch.equal(weights, ref_w))

    def test_map_rotation_matches_map_ids(self):
        layer = self._eplb_layer(replica_offset=1)
        ref_w, ref_i = prune_routes(
            self.weights.clone(), self.indices.clone(), self.norms, self.TOP_P
        )
        weights, indices = self._run_fused(layer)
        self.assertTrue(torch.equal(indices, layer.map_ids(ref_i)))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class PredictorPruneGraphCaptureTest(_TempDirTestCase):
    """Predictor + prune must be capturable, with and without the side stream."""

    def _manager(self) -> NormPruningManager:
        config = self.load_config(layers=(0,), hidden=8, bottleneck=4, experts=6)
        manager = NormPruningManager(config, 0.75, torch.bfloat16)
        manager.preload(torch.device("cuda"))
        return manager

    def _capture_and_replay(self, overlap: str) -> None:
        torch.manual_seed(0)
        manager = self._manager()
        tokens = 16
        x = torch.randn(tokens, 8, device="cuda", dtype=torch.bfloat16)
        weights0 = torch.rand(tokens, 6, device="cuda")
        indices0 = torch.stack(
            [torch.randperm(6, device="cuda") for _ in range(tokens)]
        ).to(torch.int64)
        weights = weights0.clone()
        indices = indices0.clone()
        with mock.patch.dict(os.environ, {"DSV4_NORM_PREDICTOR_OVERLAP": overlap}):
            manager.start(0, x)
            manager.finish_and_prune(0, weights, indices)
            torch.cuda.synchronize()
            eager_weights = weights.clone()
            eager_indices = indices.clone()

            weights.copy_(weights0)
            indices.copy_(indices0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                manager.start(0, x)
                manager.finish_and_prune(0, weights, indices)
            weights.copy_(weights0)
            indices.copy_(indices0)
            graph.replay()
            torch.cuda.synchronize()
        self.assertTrue(torch.equal(indices, eager_indices))
        self.assertTrue(torch.equal(weights, eager_weights))
        self.assertTrue((indices >= 0).any(dim=-1).all())

    def test_capture_replay_with_side_stream(self):
        self._capture_and_replay("1")

    def test_capture_replay_single_stream(self):
        self._capture_and_replay("0")


@unittest.skipUnless(
    _REAL_PREDICTOR_DIR,
    "set DSV4_NORM_REAL_PREDICTOR_DIR to run real-predictor checks",
)
class RealPredictorConsistencyTest(unittest.TestCase):
    """P0.3: bf16 vs fp32 keep agreement on the released FP8 predictors."""

    LAYERS = (0, 20, 39)
    TOKENS = 256

    def setUp(self):
        torch.manual_seed(0)
        self.config = NormPredictorConfig.load(_REAL_PREDICTOR_DIR)

    def test_bf16_vs_fp32_keep_agreement(self):
        hidden = self.config.hidden_size
        x = torch.randn(self.TOKENS, hidden, dtype=torch.bfloat16)
        scores = torch.rand(self.TOKENS, self.config.num_experts)
        top_scores, indices = scores.topk(6, dim=-1)
        weights = top_scores * 1.5

        same_masks = 0
        total = 0
        for layer_id in self.LAYERS:
            bf16 = NormPredictorLayer.from_file(self.config, layer_id, torch.bfloat16)
            fp32 = NormPredictorLayer.from_file(self.config, layer_id, torch.float32)
            keep_bf16 = prune_routes(weights, indices, bf16(x), 0.75)[1] >= 0
            keep_fp32 = prune_routes(weights, indices, fp32(x), 0.75)[1] >= 0
            same_masks += int((keep_bf16 == keep_fp32).all(dim=-1).sum())
            total += self.TOKENS
            avg_keep_bf16 = float(keep_bf16.sum()) / self.TOKENS
            avg_keep_fp32 = float(keep_fp32.sum()) / self.TOKENS
            self.assertLess(abs(avg_keep_bf16 - avg_keep_fp32), 0.02, layer_id)
        self.assertGreater(same_masks / total, 0.95)


if __name__ == "__main__":
    unittest.main()
