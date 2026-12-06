"""Focused unit tests for the FP8xFP4 MegaMoE shared-expert strategy."""

from __future__ import annotations

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

# The source-tree-only unit test does not load the compiled compute_ops
# extension.  Stub only the pure token-budget helper imported by the wrapper;
# Bazel/service execution uses the real module.
_fake_moe_package = types.ModuleType("rtp_llm.models_py.modules.dsv4.moe")
_fake_moe_package.__path__ = []
_fake_moe_layer = types.ModuleType("rtp_llm.models_py.modules.dsv4.moe.moe_layer")
_fake_moe_layer.resolve_moe_max_tokens_per_rank = (
    lambda *, current_max_tokens_per_rank, **_: current_max_tokens_per_rank
)
sys.modules.setdefault("rtp_llm.models_py.modules.dsv4.moe", _fake_moe_package)
sys.modules.setdefault("rtp_llm.models_py.modules.dsv4.moe.moe_layer", _fake_moe_layer)

from rtp_llm.models_py.modules.glm5_mega_moe import mega_moe_se, mega_moe_se_wrapper
from rtp_llm.utils.model_weight import W


class _FakeMegaMoESE:
    instance = None

    @classmethod
    def from_params(cls, **kwargs):
        cls.instance = cls()
        cls.instance.params = kwargs
        return cls.instance

    def setup_weights_from_fp4(self, **kwargs):
        self.routed = kwargs

    def setup_weights_from_fp8(self, **kwargs):
        raise AssertionError("offline FP4 test must not use routed FP8 setup")

    def setup_shared_expert_from_fp8(self, **kwargs):
        self.shared = kwargs

    def maybe_warmup_fused_shared_jit_once(self):
        self.warmed = True


def _config():
    return SimpleNamespace(
        hidden_size=8,
        expert_num=2,
        moe_k=1,
        moe_inter_size=4,
        max_seq_len=16,
        gen_num_per_cycle=0,
        swiglu_limit=10.0,
    )


def _parallelism():
    return SimpleNamespace(
        ep_size=1,
        ep_rank=0,
        role_type=None,
        get_ffn_tp_size=lambda: 1,
    )


class MegaMoeSEWrapperTest(unittest.TestCase):
    def test_fp4_routed_and_fp8_shared_weights_are_consumed(self):
        routed_up = torch.full((2, 4, 4), 3, dtype=torch.int8)
        routed_gate = torch.full((2, 4, 4), 7, dtype=torch.int8)
        routed_up_sf = torch.full((2, 4, 2), 5, dtype=torch.float32)
        routed_gate_sf = torch.full((2, 4, 2), 11, dtype=torch.float32)
        shared_w13 = torch.full((8, 8), 2.0).to(torch.float8_e4m3fn)
        shared_w2 = torch.full((8, 4), 4.0).to(torch.float8_e4m3fn)
        weights = {
            W.moe_w1: torch.cat([routed_up, routed_gate], dim=1),
            W.moe_s1: torch.cat([routed_up_sf, routed_gate_sf], dim=1),
            W.moe_w2: torch.ones((2, 8, 2), dtype=torch.int8),
            W.moe_s2: torch.ones((2, 8, 1), dtype=torch.float32),
            W.ffn_w13: shared_w13,
            W.ffn_s13: torch.ones((1, 1), dtype=torch.int32),
            W.ffn_w2: shared_w2,
            W.ffn_s2: torch.ones((1, 1), dtype=torch.int32),
        }

        with patch.object(mega_moe_se_wrapper, "GLM5MegaMoESE", _FakeMegaMoESE):
            mega_moe_se_wrapper.MegaMoeSEWrapper(
                _config(), _parallelism(), weights, layer_idx=3
            )

        captured = _FakeMegaMoESE.instance
        # Routed FP4 stays in checkpoint order until setup_weights_from_fp4
        # interleaves it; the layout flag must accompany both weights and scales.
        self.assertEqual(captured.routed["w1_layout"], "up_gate")
        torch.testing.assert_close(captured.routed["w1_w"][:, :4], routed_up)
        torch.testing.assert_close(captured.routed["w1_w"][:, 4:], routed_gate)
        torch.testing.assert_close(captured.routed["w1_s"][:, :4], routed_up_sf)
        torch.testing.assert_close(captured.routed["w1_s"][:, 4:], routed_gate_sf)
        torch.testing.assert_close(captured.shared["w1_w"], shared_w13)
        torch.testing.assert_close(captured.shared["w2_w"], shared_w2)
        self.assertTrue(captured.warmed)
        self.assertEqual(captured.params["layer_id"], 3)
        for key in (
            W.moe_w1,
            W.moe_s1,
            W.moe_w2,
            W.moe_s2,
            W.ffn_w13,
            W.ffn_s13,
            W.ffn_w2,
            W.ffn_s2,
        ):
            self.assertNotIn(key, weights)

    def test_shared_ffn_tp_is_rejected(self):
        parallelism = _parallelism()
        parallelism.get_ffn_tp_size = lambda: 2
        with self.assertRaisesRegex(ValueError, "ffn_tp_size == 1"):
            mega_moe_se_wrapper.MegaMoeSEWrapper(
                _config(), parallelism, {}, layer_idx=0
            )

    def test_nvfp4_wrappers_and_fp8_prepack_contract(self):
        from rtp_llm.models_py.modules.glm5_mega_moe import (
            mega_moe_nvfp4,
            mega_moe_nvfp4_wrapper,
            mega_moe_wrapper,
        )

        def _nvfp4_routed_weights():
            return {
                W.moe_w1: torch.ones((2, 8, 4), dtype=torch.uint8),
                W.moe_s1: torch.ones((2, 8, 1), dtype=torch.float8_e4m3fn),
                W.moe_w1_s2: torch.tensor(
                    [[0.1, 0.2], [0.3, 0.4]], dtype=torch.float32
                ),
                W.moe_w2: torch.ones((2, 8, 2), dtype=torch.uint8),
                W.moe_s2: torch.ones((2, 8, 1), dtype=torch.float8_e4m3fn),
                W.moe_w2_s2: torch.tensor([0.5, 0.6], dtype=torch.float32),
            }

        def _fp8_shared_weights():
            return {
                W.ffn_w13: torch.full((8, 8), 2.0).to(torch.float8_e4m3fn),
                W.ffn_s13: torch.ones((1, 1), dtype=torch.int32),
                W.ffn_w2: torch.full((8, 4), 4.0).to(torch.float8_e4m3fn),
                W.ffn_s2: torch.ones((1, 1), dtype=torch.int32),
            }

        self.assertTrue(mega_moe_wrapper.MegaMoeWrapper.supports_fp8_prepack)
        self.assertTrue(mega_moe_se_wrapper.MegaMoeSEWrapper.supports_fp8_prepack)

        # Routed-only MegaMoeNvfp4Wrapper binds real GLM5MegaMoENVFP4.
        routed_weights = _nvfp4_routed_weights()
        expected_routed = (
            routed_weights[W.moe_w1],
            routed_weights[W.moe_s1],
            routed_weights[W.moe_w1_s2],
            routed_weights[W.moe_w2],
            routed_weights[W.moe_s2],
            routed_weights[W.moe_w2_s2],
        )
        routed_calls = []
        with patch.object(
            mega_moe_nvfp4.GLM5MegaMoENVFP4,
            "setup_weights_from_nvfp4",
            lambda self, *args: routed_calls.append((self, args)),
        ):
            routed_wrapper = mega_moe_nvfp4_wrapper.MegaMoeNvfp4Wrapper(
                _config(), _parallelism(), routed_weights, layer_idx=4
            )
        self.assertIs(type(routed_wrapper.mega_moe), mega_moe_nvfp4.GLM5MegaMoENVFP4)
        self.assertEqual(len(routed_calls), 1)
        for actual, expected in zip(routed_calls[0][1], expected_routed, strict=True):
            self.assertIs(actual, expected)
        self.assertEqual(len(routed_weights), 0)
        self.assertFalse(routed_wrapper.supports_fp8_prepack)
        with self.assertRaisesRegex(RuntimeError, "must be initialized"):
            routed_wrapper.clone_for_cuda_graph(share_mega_buf=True)
        routed_wrapper.mega_moe._mega_buf = object()
        routed_wrapper.mega_moe._mega_group = object()
        routed_wrapper.mega_moe._mega_y = torch.zeros((16, 8), dtype=torch.bfloat16)
        routed_clone = routed_wrapper.clone_for_cuda_graph(share_mega_buf=True)
        self.assertIs(type(routed_clone.mega_moe), mega_moe_nvfp4.GLM5MegaMoENVFP4)
        self.assertFalse(routed_clone.supports_fp8_prepack)

        # MegaMoeNvfp4SEWrapper binds real GLM5MegaMoENVFP4SE + FP8 shared expert.
        se_weights = {**_nvfp4_routed_weights(), **_fp8_shared_weights()}
        expected_se_routed = (
            se_weights[W.moe_w1],
            se_weights[W.moe_s1],
            se_weights[W.moe_w1_s2],
            se_weights[W.moe_w2],
            se_weights[W.moe_s2],
            se_weights[W.moe_w2_s2],
        )
        se_calls = {"routed": [], "shared": [], "warmed": 0}
        with (
            patch.object(
                mega_moe_nvfp4.GLM5MegaMoENVFP4SE,
                "setup_weights_from_nvfp4",
                lambda self, *args: se_calls["routed"].append((self, args)),
            ),
            patch.object(
                mega_moe_nvfp4.GLM5MegaMoENVFP4SE,
                "setup_shared_expert_from_fp8",
                lambda self, **kwargs: se_calls["shared"].append((self, kwargs)),
            ),
            patch.object(
                mega_moe_nvfp4.GLM5MegaMoENVFP4SE,
                "maybe_warmup_fused_shared_jit_once",
                lambda self: se_calls.__setitem__("warmed", se_calls["warmed"] + 1),
            ),
        ):
            se_wrapper = mega_moe_nvfp4_wrapper.MegaMoeNvfp4SEWrapper(
                _config(), _parallelism(), se_weights, layer_idx=5
            )
        self.assertIs(type(se_wrapper.mega_moe), mega_moe_nvfp4.GLM5MegaMoENVFP4SE)
        self.assertEqual(len(se_calls["routed"]), 1)
        for actual, expected in zip(
            se_calls["routed"][0][1], expected_se_routed, strict=True
        ):
            self.assertIs(actual, expected)
        self.assertEqual(len(se_calls["shared"]), 1)
        self.assertEqual(se_calls["warmed"], 1)
        self.assertEqual(len(se_weights), 0)
        self.assertFalse(se_wrapper.supports_fp8_prepack)
        with self.assertRaisesRegex(RuntimeError, "must be initialized"):
            se_wrapper.clone_for_cuda_graph(share_mega_buf=True)
        se_wrapper.mega_moe._mega_buf = object()
        se_wrapper.mega_moe._mega_group = object()
        se_wrapper.mega_moe._mega_y = torch.zeros((16, 8), dtype=torch.bfloat16)
        se_clone = se_wrapper.clone_for_cuda_graph(share_mega_buf=True)
        self.assertIs(type(se_clone.mega_moe), mega_moe_nvfp4.GLM5MegaMoENVFP4SE)
        self.assertFalse(se_clone.supports_fp8_prepack)


class MegaMoeSEBufferCompatibilityTest(unittest.TestCase):
    def test_prepacked_dispatch_accepts_activation_clamp(self):
        module = object.__new__(mega_moe_se.GLM5MegaMoESE)
        module._check_shared_expert_ready = Mock(
            side_effect=RuntimeError("shared expert check reached")
        )
        hidden = torch.empty((1, 8), dtype=torch.bfloat16)

        with (
            patch.dict(sys.modules, {"deep_gemm": types.ModuleType("deep_gemm")}),
            self.assertRaisesRegex(RuntimeError, "shared expert check reached"),
        ):
            module.forward_prepacked(hidden, activation_clamp=10.0)

    def test_deep_gemm_261_buffer_need_not_expose_shared_count(self):
        cfg = SimpleNamespace(
            layer_id=3,
            n_activated_experts=1,
            n_routed_experts=2,
            max_tokens_per_rank=16,
            dim=8,
            moe_inter_dim=4,
        )
        module = mega_moe_se.GLM5MegaMoESE(cfg)
        module._num_shared_experts = 1
        module._mega_l1_w = torch.empty(1)
        fake_buffer = SimpleNamespace(num_max_tokens_per_rank=16)
        fake_output = torch.empty((16, 8), dtype=torch.bfloat16)

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch.object(
                mega_moe_se,
                "get_or_create_mega_moe_se_buf",
                return_value=fake_buffer,
            ),
            patch.object(
                mega_moe_se,
                "get_or_create_mega_moe_se_output",
                return_value=fake_output,
            ),
            patch.object(
                mega_moe_se,
                "get_mega_moe_se_input_packer",
                return_value=object(),
            ),
        ):
            module._setup_buffer_and_warmup()

        self.assertIs(module._mega_buf, fake_buffer)
        self.assertIs(module._mega_y, fake_output)


if __name__ == "__main__":
    unittest.main()
