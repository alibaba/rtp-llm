"""Activation selection and execution validation without loading GPU weights."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
    ExpertForwardPayload,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_base import (
    Fp8Fp4ExecutorBase,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe import (
    MegaMoeExecutor,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe_k3 import (
    MegaMoeK3Executor,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe_se import (
    MegaMoeSEExecutor,
)
from rtp_llm.ops import ActivationType


class MegaMoeActivationTest(unittest.TestCase):
    def _make_executor(self, executor_type, activation):
        config = SimpleNamespace(activation_type=activation)
        with mock.patch.object(executor_type, "setup_weights") as setup:
            executor = executor_type(config, None, {})
        setup.assert_called_once_with({})
        return executor

    def test_silu_aliases_initialize_the_same_activation(self):
        for executor_type in (Fp8Fp4ExecutorBase, MegaMoeExecutor, MegaMoeSEExecutor):
            for activation in (
                "silu",
                "SiGLU",
                "SwiGLU",
                ActivationType.Silu,
                ActivationType.Swiglu,
            ):
                with self.subTest(executor=executor_type, activation=activation):
                    executor = self._make_executor(executor_type, activation)
                    self.assertEqual(executor.activation, "swiglu")

    def test_unsupported_activation_is_rejected_before_loading_weights(self):
        for executor_type, activation in (
            (Fp8Fp4ExecutorBase, "situ"),
            (MegaMoeExecutor, "situ"),
            (MegaMoeSEExecutor, "situ"),
            (MegaMoeExecutor, "gelu"),
            (MegaMoeExecutor, ActivationType.Gelu),
            (MegaMoeK3Executor, "swiglu"),
            (MegaMoeK3Executor, "silu"),
            (MegaMoeK3Executor, "gelu"),
        ):
            with self.subTest(executor=executor_type, activation=activation):
                with mock.patch.object(executor_type, "setup_weights") as setup:
                    with self.assertRaisesRegex(ValueError, "supports activations"):
                        executor_type(
                            SimpleNamespace(activation_type=activation), None, {}
                        )
                setup.assert_not_called()

    def test_call_must_match_the_initialized_kernel_activation(self):
        for executor_type, configured, requested in (
            (MegaMoeK3Executor, "situ", "silu"),
            (MegaMoeExecutor, "swiglu", "situ"),
        ):
            with self.subTest(
                executor=executor_type, configured=configured, requested=requested
            ):
                executor = self._make_executor(executor_type, configured)
                with mock.patch.object(executor, "forward") as forward:
                    with self.assertRaisesRegex(
                        ValueError, "was initialized with activation"
                    ):
                        executor.execute(None, requested, None, None, False, None)
                forward.assert_not_called()

    def test_matching_activation_preserves_executor_output(self):
        payload = ExpertForwardPayload(
            expert_x=torch.ones((2, 4), dtype=torch.bfloat16),
            expert_topk_weights=torch.ones((2, 1)),
            expert_topk_ids=torch.zeros((2, 1), dtype=torch.long),
        )
        output = torch.full_like(payload.expert_x, 3)
        for executor_type, configured, requested in (
            (MegaMoeK3Executor, "situ", "SiTU"),
            (MegaMoeExecutor, "swiglu", "silu"),
            (MegaMoeExecutor, "swiglu", "SiGLU"),
            (MegaMoeExecutor, "swiglu", "SwiGLU"),
        ):
            with self.subTest(
                executor=executor_type, configured=configured, requested=requested
            ):
                executor = self._make_executor(executor_type, configured)
                with mock.patch.object(
                    executor, "forward", return_value=output
                ) as forward:
                    result = executor.execute(
                        payload, requested, None, None, False, None
                    )
                forward.assert_called_once_with(
                    payload.expert_x,
                    payload.expert_topk_weights,
                    payload.expert_topk_ids,
                    expert_load=None,
                )
                self.assertIs(result.fused_expert_output, output)

    def test_k3_executor_disables_gate_pack_and_binds_situ_kwargs(self):
        executor = self._make_executor(MegaMoeK3Executor, "situ")
        self.assertFalse(executor.supports_gate_pack)
        executor.cfg = SimpleNamespace(
            activation_type="situ",
            activation_beta=4.0,
            activation_linear_beta=25.0,
            moe_inter_dim=2048,
            moe_strategy="mega_moe",
        )

        def fake_kernel(*, activation_beta, activation_linear_beta):
            return activation_beta, activation_linear_beta

        fake_dg = types.SimpleNamespace(
            fp8_fp4_mega_moe_k3=fake_kernel,
            transform_weights_for_mega_moe_k3=lambda *a, **kw: (a, kw),
        )
        with mock.patch.dict(sys.modules, {"deep_gemm": fake_dg}), mock.patch.object(
            executor, "_transform_routed_weights"
        ) as transform, mock.patch.object(executor, "_setup_buffer_and_warmup"):
            executor._setup_fp4_weights({}, "gate_up")
        transform.assert_called_once()
        self.assertEqual(
            executor._extra_kernel_kwargs(),
            {"activation_beta": 4.0, "activation_linear_beta": 25.0},
        )


if __name__ == "__main__":
    unittest.main()
