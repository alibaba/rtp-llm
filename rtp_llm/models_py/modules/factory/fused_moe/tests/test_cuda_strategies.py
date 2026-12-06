"""CUDA strategy tests"""

import unittest
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import MagicMock, patch

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.quant_config import (
    CompressedW8A8Int8PerChannelQuantConfig,
    Fp8BlockWiseQuantConfig,
    Fp8DynamicPerTensorQuantConfig,
    Int8PerTensorQuantConfig,
    MXFp4QuarkQuantConfig,
    W4a8Int4PerChannelQuantConfig,
)
from rtp_llm.device.device_type import DeviceType
from rtp_llm.models_py.layers.moe_experts import BaseMoEExperts
from rtp_llm.models_py.modules.factory.fused_moe.defs.config_adapter import (
    MoEConfigAdapter,
)
from rtp_llm.models_py.modules.factory.fused_moe.defs.type import (
    ExecutorType,
    RouterType,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.common.strategy.batched_triton_strategy import (
    BatchedTritonStrategy,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.strategy import (
    CudaFp8PerBlockEpNormalStrategy,
    CudaFp8PerBlockNoDPMaskedStrategy,
    CudaFp8PerBlockNoDPStrategy,
    CudaFp8PerBlockPureCPStrategy,
    CudaFp8PerBlockPureDPStrategy,
    CudaFp8PerTensorNoDPStrategy,
    CudaNoQuantCppStrategy,
    CudaNoQuantDpNormalStrategy,
    CudaW4a8Int4PerChannelNoDPStrategy,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.rocm.strategy.ep import (
    RocmEpNormalStrategy,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.condition_checker import (
    ConditionChecker,
)
from rtp_llm.models_py.quant_methods.base import QuantizationConfig
from rtp_llm.ops import CPRotateMethod, MoeConfig, ParallelismConfig


# Helper functions for creating configuration objects
def create_model_config_without_quant() -> ModelConfig:
    """Create ModelConfig without quantization"""
    model_config = ModelConfig()
    model_config.quant_config = None
    return model_config


def create_model_config_with_fp8_block_quant(
    dtype: Optional[str] = None,
) -> ModelConfig:
    """Create ModelConfig with FP8 block-wise quantization"""
    model_config = ModelConfig()
    model_config.quant_config = Fp8BlockWiseQuantConfig()
    model_config.data_type = dtype if dtype is not None else "bf16"
    return model_config


def create_model_config_with_fp8_per_tensor_quant() -> ModelConfig:
    """Create ModelConfig with FP8 per-tensor quantization"""
    model_config = ModelConfig()
    model_config.quant_config = Fp8DynamicPerTensorQuantConfig()
    return model_config


def create_model_config_with_w4a8_int4_per_channel_quant() -> ModelConfig:
    """Create ModelConfig with W4A8 INT4 per-channel quantization"""
    model_config = ModelConfig()
    model_config.quant_config = W4a8Int4PerChannelQuantConfig()
    return model_config


def create_model_config_with_w8a8_int8_per_channel_quant() -> ModelConfig:
    """Create ModelConfig with compressed-tensors W8A8 INT8 quantization."""
    model_config = ModelConfig()
    model_config.quant_config = CompressedW8A8Int8PerChannelQuantConfig()
    return model_config


def create_parallelism_config(
    ep_size: int = 1,
    tp_size: int = 1,
    dp_size: int = 1,
    enable_cp: bool = False,
) -> ParallelismConfig:
    """Create ParallelismConfig with specified parallelism settings

    Args:
        ep_size: Expert parallelism size
        tp_size: Physical tensor parallelism size (raw parallelism_config.tp_size).
            When enable_cp=True this is the CP size; the adapter's tp_size view
            (get_attn_tp_size()) will be 1.
        dp_size: Data parallelism size
        enable_cp: If True, enable prefill CP (ALL_GATHER). This makes
            get_attn_tp_size() return 1 while parallelism_config.tp_size keeps
            the physical value — which is the configuration that PureCP
            strategies expect.
    """
    parallelism_config = ParallelismConfig()
    parallelism_config.ep_size = ep_size
    parallelism_config.tp_size = tp_size
    parallelism_config.dp_size = dp_size
    if enable_cp:
        parallelism_config.prefill_cp_config.method = CPRotateMethod.ALL_GATHER
    return parallelism_config


def create_moe_config(
    use_deepep_low_latency: bool = False,
    use_all_gather: Optional[bool] = None,
    moe_strategy: Optional[str] = None,
) -> MoeConfig:
    """Create MoeConfig with specified settings

    Args:
        use_deepep_low_latency: Whether to use DeepEP low latency mode
        use_all_gather: Whether to use all_gather (None means not set)
    """
    moe_config = MoeConfig()
    if use_deepep_low_latency is not None:
        moe_config.use_deepep_low_latency = use_deepep_low_latency
    if use_all_gather is not None:
        moe_config.use_all_gather = use_all_gather
    if moe_strategy is not None:
        moe_config.moe_strategy = moe_strategy
    return moe_config


def create_moe_config_adapter(
    model_config: ModelConfig,
    parallelism_config: ParallelismConfig,
    moe_config: MoeConfig,
    max_generate_batch_size: int = 128,
    enable_cuda_graph: bool = False,
) -> MoEConfigAdapter:
    """Create MoEConfigAdapter with specified configurations

    Args:
        model_config: Model configuration
        parallelism_config: Parallelism configuration
        moe_config: MoE configuration
        max_generate_batch_size: Maximum generate batch size
        enable_cuda_graph: Whether to enable CUDA graph
    """
    moe_config.ll_num_max_token = max_generate_batch_size
    return MoEConfigAdapter(
        model_config=model_config,
        parallelism_config=parallelism_config,
        moe_config=moe_config,
        enable_cuda_graph=enable_cuda_graph,
    )


class TestExcludedExpertExecution(unittest.TestCase):
    def test_low_latency_layers_share_engine_capacity_not_layer_quantizer(self):
        from rtp_llm.models_py.distributed.deepep_wrapper import (
            DeepEPMode,
            DeepEPWrapper,
            init_deepep_wrapper,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.defs.quant_config import (
            FusedMoEQuantConfig,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.routers.deepep_low_latency_router import (
            DeepEpLowLatencyRouter,
        )
        from rtp_llm.ops import SpeculativeType

        model = create_model_config_without_quant()
        model.hidden_size, model.expert_num, model.moe_k = 2048, 8, 2
        pc = create_parallelism_config(ep_size=8, dp_size=8)
        pc.world_size = 8
        moe = create_moe_config(use_deepep_low_latency=True)
        moe.ll_num_max_token = 32
        engine = SimpleNamespace(
            hw_kernel_config=None,
            parallelism_config=pc,
            moe_config=moe,
            runtime_config=SimpleNamespace(max_generate_batch_size=32),
            sp_config=SimpleNamespace(type=SpeculativeType.NONE),
        )
        for patterns, expected in (([], 32), (["experts"], 64)):
            with self.subTest(patterns=patterns):
                source = CompressedW8A8Int8PerChannelQuantConfig(
                    ignore_patterns=patterns
                )
                model.quant_config = source
                with patch.object(
                    DeepEPWrapper, "supported", return_value=True
                ), patch.object(DeepEPWrapper, "create") as create:
                    init_deepep_wrapper(engine, model)
                allocation = create.call_args.args[0]
                self.assertEqual(allocation.ll_num_max_token_per_rank, expected)
                with patch.object(
                    DeepEPWrapper,
                    "_init_deepep_buffer",
                    return_value=(DeepEPMode.LOW_LATENCY, object()),
                ):
                    wrapper = DeepEPWrapper(None, allocation)
                with patch.object(DeepEPWrapper, "_initialized", True), patch.object(
                    DeepEPWrapper, "_instance", wrapper
                ):
                    for layer_quant in ((source, None) if patterns else (source,)):
                        model.quant_config = layer_quant
                        adapter = MoEConfigAdapter(model, pc, moe, layer_quant)
                        router = DeepEpLowLatencyRouter(adapter, FusedMoEQuantConfig())
                        self.assertEqual(
                            router._num_max_dispatch_tokens_per_rank, expected
                        )
                        self.assertIs(adapter.quant_config, layer_quant)
                    moe.ll_num_max_token = 31
                    with self.assertRaisesRegex(RuntimeError, "different config"):
                        DeepEPWrapper.get_instance(MoEConfigAdapter(model, pc, moe))
                    moe.ll_num_max_token = 32

    def test_floating_experts_in_quantized_models_match_unquantized_forward(self):
        model = create_model_config_without_quant()
        model.num_layers = 1
        model.hidden_size = model.moe_inter_size = 128
        model.expert_num, model.moe_k = 2, 1
        model.data_type, model.activation_type = "bf16", "SiGLU"
        x = torch.ones(2, 128, dtype=torch.bfloat16, device="cuda")
        weights = {
            f"{i}.{projection}.weight": (i + 1) * torch.eye(128, dtype=x.dtype)
            for i in range(2)
            for projection in ("gate_proj", "up_proj", "down_proj")
        }
        reference = None
        for source, ignored in (
            (None, []),
            (Int8PerTensorQuantConfig(), []),
            (Fp8BlockWiseQuantConfig(), ["experts"]),
            (CompressedW8A8Int8PerChannelQuantConfig(), ["experts"]),
        ):
            with self.subTest(source=type(source).__name__):
                model.quant_config = source
                quant = (
                    QuantizationConfig(
                        source.get_method(), source, ignored_layers=ignored
                    )
                    if source is not None
                    else None
                )
                experts = BaseMoEExperts(
                    num_experts=2,
                    top_k=1,
                    hidden_size=128,
                    moe_intermediate_size=128,
                    tp_size=1,
                    tp_rank=0,
                    ep_size=1,
                    ep_rank=0,
                    params_dtype=x.dtype,
                    model_config=model,
                    parallelism_config=create_parallelism_config(),
                    moe_config=create_moe_config(),
                    quant_config=quant,
                    layer_idx=0,
                )
                experts.load_weights(weights)
                experts.cuda().process_weights_after_loading()
                result = experts(
                    x,
                    torch.ones(2, 1, device=x.device),
                    torch.arange(2, dtype=experts.topk_ids_dtype, device=x.device)
                    .unsqueeze(1),
                )
                self.assertIs(model.quant_config, source)
                if source is None:
                    self.assertTrue(torch.isfinite(result).all())
                    self.assertTrue((result[1] > result[0]).all())
                    reference = result
                else:
                    torch.testing.assert_close(result, reference, rtol=0, atol=0)


class TestCudaNoQuantFallbackStrategies(unittest.TestCase):
    """No-quant strategy conditions must reject quantized checkpoints."""

    def _conditions_pass(
        self, strategy: type, model_config: ModelConfig, moe_strategy: str
    ) -> bool:
        config = create_moe_config_adapter(
            model_config=model_config,
            parallelism_config=create_parallelism_config(),
            moe_config=create_moe_config(moe_strategy=moe_strategy),
        )
        checker = ConditionChecker(f"{strategy.__name__}.check_conditions()")
        strategy.check_conditions(checker, config)
        return checker.all_passed()

    def test_cpp_accepts_unquantized_checkpoint(self) -> None:
        self.assertTrue(
            self._conditions_pass(
                CudaNoQuantCppStrategy,
                create_model_config_without_quant(),
                "no_quant_cpp",
            )
        )

    def test_cpp_rejects_quantized_checkpoint(self) -> None:
        self.assertFalse(
            self._conditions_pass(
                CudaNoQuantCppStrategy,
                create_model_config_with_w8a8_int8_per_channel_quant(),
                "no_quant_cpp",
            )
        )

    def test_dp_normal_accepts_unquantized_checkpoint(self) -> None:
        self.assertTrue(
            self._conditions_pass(
                CudaNoQuantDpNormalStrategy,
                create_model_config_without_quant(),
                "no_auant_dp_normal",
            )
        )

    def test_dp_normal_rejects_quantized_checkpoint(self) -> None:
        self.assertFalse(
            self._conditions_pass(
                CudaNoQuantDpNormalStrategy,
                create_model_config_with_w8a8_int8_per_channel_quant(),
                "no_auant_dp_normal",
            )
        )


class TestRocmEpStrategyQuantFiltering(unittest.TestCase):
    """Unsupported quant methods must leave ROCm EP candidate probing cleanly."""

    def test_unsupported_quant_methods_return_false(self) -> None:
        for quant_config in (
            CompressedW8A8Int8PerChannelQuantConfig(),
            MXFp4QuarkQuantConfig(),
        ):
            with self.subTest(quant_method=quant_config.get_method()):
                model_config = ModelConfig()
                model_config.quant_config = quant_config
                config = create_moe_config_adapter(
                    model_config=model_config,
                    parallelism_config=create_parallelism_config(),
                    moe_config=create_moe_config(),
                )
                self.assertFalse(RocmEpNormalStrategy().can_handle(config))


class TestCudaNoQuantSingleGpuStrategy(unittest.TestCase):
    """Test CUDA single GPU without quantization strategy"""

    def test_can_handle_true(self) -> None:
        """Test case that can be handled"""
        config = create_moe_config_adapter(
            model_config=create_model_config_without_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=1, tp_size=1, dp_size=1
            ),
            moe_config=create_moe_config(),
        )

        strategy = BatchedTritonStrategy()
        self.assertTrue(strategy.can_handle(config))

    def test_can_handle_false_has_quant(self) -> None:
        """Test case with quantization"""
        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_per_tensor_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=1, tp_size=1, dp_size=1
            ),
            moe_config=create_moe_config(),
        )

        strategy = BatchedTritonStrategy()
        self.assertFalse(strategy.can_handle(config))

    def test_can_handle_true_not_single_gpu(self) -> None:
        """Test multi-GPU case with TP==EP"""
        config = create_moe_config_adapter(
            model_config=create_model_config_without_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=2, tp_size=2, dp_size=1
            ),
            moe_config=create_moe_config(),
        )

        strategy = BatchedTritonStrategy()
        self.assertTrue(strategy.can_handle(config))


class TestCudaFp8PerBlockNoDPStrategy(unittest.TestCase):
    """Test CUDA FP8 PerBlock single GPU strategy"""

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_single_gpu(self, mock_has_deep_gemm: Any) -> None:
        """Test single GPU case"""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=1, tp_size=1, dp_size=1
            ),
            moe_config=create_moe_config(use_all_gather=True),
            enable_cuda_graph=False,
        )

        strategy = CudaFp8PerBlockNoDPStrategy()
        self.assertTrue(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_tp_equal_ep(self, mock_has_deep_gemm: Any) -> None:
        """Test TP equals EP case"""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=2, tp_size=2, dp_size=1
            ),
            moe_config=create_moe_config(use_all_gather=True),
            enable_cuda_graph=False,
        )

        strategy = CudaFp8PerBlockNoDPStrategy()
        self.assertTrue(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    @patch(
        "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.deepgemm_hybrid_executor.get_sm"
    )
    def test_can_handle_cuda_graph(
        self, mock_get_sm: Any, mock_has_deep_gemm: Any
    ) -> None:
        """Only SM120 enables the continuous DeepGEMM CUDA Graph path."""
        mock_has_deep_gemm.return_value = True
        mock_get_sm.return_value = (9, 0)

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=1, tp_size=1, dp_size=1
            ),
            moe_config=create_moe_config(use_all_gather=True),
            enable_cuda_graph=False,
        )

        strategy = CudaFp8PerBlockNoDPStrategy()
        self.assertTrue(strategy.can_handle(config))
        config.enable_cuda_graph = True

        mock_get_sm.return_value = (9, 0)
        self.assertFalse(strategy.can_handle(config))
        mock_get_sm.return_value = (10, 0)
        self.assertFalse(strategy.can_handle(config))
        mock_get_sm.return_value = (12, 0)
        self.assertTrue(strategy.can_handle(config))

    def test_priority(self) -> None:
        """Test priority"""
        strategy = CudaFp8PerBlockNoDPStrategy()
        router_type = RouterType.PURE_TP
        executor_type = ExecutorType.DEEPGEMM_CONTINUOUS
        expected_priority = router_type.value * 10 + executor_type.value

        attributes = strategy.get_attributes()
        self.assertEqual(attributes.router_class.router_type(), router_type)
        self.assertEqual(attributes.executor_class.executor_type(), executor_type)
        self.assertEqual(strategy.priority, expected_priority)


class TestCudaFp8PerBlockNoDPMaskedStrategy(unittest.TestCase):
    """Test CUDA FP8 PerBlock No DP Masked strategy"""

    @patch(
        "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.deepgemm_masked_executor_v2.get_sm"
    )
    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_cuda_graph_on_sm90(
        self, mock_has_deep_gemm: Any, mock_get_sm: Any
    ) -> None:
        """The generation-prefill CUDA Graph allowlist relies on this graph-safe strategy."""
        mock_has_deep_gemm.return_value = True
        mock_get_sm.return_value = (9, 0)

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=1, tp_size=1, dp_size=1
            ),
            moe_config=create_moe_config(
                use_all_gather=True, moe_strategy="fp8_per_block_no_dp_masked"
            ),
            enable_cuda_graph=True,
        )

        strategy = CudaFp8PerBlockNoDPMaskedStrategy()
        self.assertTrue(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_single_gpu(self, mock_has_deep_gemm: Any) -> None:
        """Test single GPU case"""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=1, tp_size=1, dp_size=1
            ),
            moe_config=create_moe_config(
                use_all_gather=True, moe_strategy="fp8_per_block_no_dp_masked"
            ),
        )

        strategy = CudaFp8PerBlockNoDPMaskedStrategy()
        self.assertTrue(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_tp_equal_ep(self, mock_has_deep_gemm: Any) -> None:
        """Test TP equals EP case"""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=2, tp_size=2, dp_size=1
            ),
            moe_config=create_moe_config(
                use_all_gather=True, moe_strategy="fp8_per_block_no_dp_masked"
            ),
        )

        strategy = CudaFp8PerBlockNoDPMaskedStrategy()
        self.assertTrue(strategy.can_handle(config))

    def test_priority(self) -> None:
        """Test priority"""
        strategy = CudaFp8PerBlockNoDPMaskedStrategy()
        router_type = RouterType.PURE_TP
        executor_type = ExecutorType.DEEPGEMM_MASKED
        expected_priority = router_type.value * 10 + executor_type.value

        attributes = strategy.get_attributes()
        self.assertEqual(attributes.router_class.router_type(), router_type)
        self.assertEqual(attributes.executor_class.executor_type(), executor_type)
        self.assertEqual(strategy.priority, expected_priority)


class TestCudaFp8PerBlockEpNormalStrategy(unittest.TestCase):
    """Test CUDA FP8 PerBlock EP Normal strategy"""

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    @patch("rtp_llm.models_py.utils.arch.get_sm")
    @patch("rtp_llm.models_py.distributed.deepep_wrapper.DeepEPWrapper.supported")
    def test_can_handle_ep_enabled(
        self, mock_supported: Any, mock_get_sm: Any, mock_has_deep_gemm: Any
    ) -> None:
        """Test EP enabled case"""
        mock_has_deep_gemm.return_value = True
        mock_get_sm.return_value = (9, 0)  # SM 9.0 (Hopper)
        mock_supported.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=2, tp_size=1, dp_size=1
            ),
            moe_config=create_moe_config(use_deepep_low_latency=False),
            enable_cuda_graph=False,
        )

        strategy = CudaFp8PerBlockEpNormalStrategy()
        self.assertTrue(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    @patch("rtp_llm.models_py.utils.arch.get_sm")
    @patch("rtp_llm.models_py.distributed.deepep_wrapper.DeepEPWrapper.supported")
    def test_can_handle_tp_dp_ep(
        self, mock_supported: Any, mock_get_sm: Any, mock_has_deep_gemm: Any
    ) -> None:
        """Test case with TP, DP, and EP"""
        mock_has_deep_gemm.return_value = True
        mock_get_sm.return_value = (9, 0)
        mock_supported.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=4, tp_size=2, dp_size=2
            ),
            moe_config=create_moe_config(use_deepep_low_latency=False),
            enable_cuda_graph=False,
        )

        strategy = CudaFp8PerBlockEpNormalStrategy()
        self.assertTrue(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    @patch(
        "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.deepgemm_hybrid_executor.get_sm"
    )
    @patch(
        "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.routers.deepep_normal_router.get_sm"
    )
    @patch("rtp_llm.models_py.distributed.deepep_wrapper.DeepEPWrapper.supported")
    def test_can_handle_cuda_graph(
        self,
        mock_supported: Any,
        mock_router_get_sm: Any,
        mock_executor_get_sm: Any,
        mock_has_deep_gemm: Any,
    ) -> None:
        """Only SM120 enables the continuous DeepGEMM CUDA Graph path."""
        mock_has_deep_gemm.return_value = True
        mock_supported.return_value = True
        mock_router_get_sm.return_value = (9, 0)
        mock_executor_get_sm.return_value = (9, 0)

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=2, tp_size=1, dp_size=1
            ),
            moe_config=create_moe_config(use_deepep_low_latency=False),
            enable_cuda_graph=False,
        )

        strategy = CudaFp8PerBlockEpNormalStrategy()
        self.assertTrue(strategy.can_handle(config))

        # Preserve the pre-upgrade SM9x behavior.
        config.enable_cuda_graph = True
        self.assertFalse(strategy.can_handle(config))

        # Preserve the SM100 behavior as well as SM9x.
        mock_router_get_sm.return_value = (10, 0)
        mock_executor_get_sm.return_value = (10, 0)
        self.assertFalse(strategy.can_handle(config))

        # SM120 selects the graph-safe continuous executor path.
        mock_router_get_sm.return_value = (12, 0)
        mock_executor_get_sm.return_value = (12, 0)
        self.assertTrue(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    @patch("rtp_llm.models_py.utils.arch.get_sm")
    @patch("rtp_llm.models_py.distributed.deepep_wrapper.DeepEPWrapper.supported")
    def test_can_handle_false_low_latency(
        self, mock_supported: Any, mock_get_sm: Any, mock_has_deep_gemm: Any
    ) -> None:
        """Test case when low latency is enabled (should fail for normal mode)"""
        mock_has_deep_gemm.return_value = True
        mock_get_sm.return_value = (9, 0)
        mock_supported.return_value = True

        moe_config = create_moe_config(use_deepep_low_latency=True)
        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=2, tp_size=1, dp_size=1
            ),
            moe_config=moe_config,
            enable_cuda_graph=False,
        )

        strategy = CudaFp8PerBlockEpNormalStrategy()
        self.assertFalse(strategy.can_handle(config))
        moe_config.use_deepep_low_latency = False
        self.assertTrue(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    @patch("rtp_llm.models_py.utils.arch.get_sm")
    def test_can_handle_false_ep_not_enabled(
        self, mock_get_sm: Any, mock_has_deep_gemm: Any
    ) -> None:
        """Test case when EP is not enabled (should fail)"""
        mock_has_deep_gemm.return_value = True
        mock_get_sm.return_value = (9, 0)

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=1, tp_size=1, dp_size=1
            ),
            moe_config=create_moe_config(use_deepep_low_latency=False),
            enable_cuda_graph=False,
        )

        strategy = CudaFp8PerBlockEpNormalStrategy()
        self.assertFalse(strategy.can_handle(config))

    @patch("rtp_llm.models_py.distributed.deepep_wrapper.DeepEPWrapper.supported")
    @patch(
        "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.routers.deepep_normal_router.get_sm"
    )
    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_false_sm_below_90(
        self, mock_has_deep_gemm: Any, mock_get_sm: Any, mock_supported: Any
    ) -> None:
        """Test case when SM < 9.0 (should fail, requires Hopper or newer)"""
        mock_has_deep_gemm.return_value = True
        mock_supported.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=2, tp_size=1, dp_size=1
            ),
            moe_config=create_moe_config(use_deepep_low_latency=False),
            enable_cuda_graph=False,
        )

        strategy = CudaFp8PerBlockEpNormalStrategy()
        mock_get_sm.return_value = (8, 9)  # SM 8.9 (Ampere/Ada)
        self.assertFalse(strategy.can_handle(config))

        # Verify it works with SM 9.0+
        mock_get_sm.return_value = (9, 0)
        self.assertTrue(strategy.can_handle(config))

    def test_priority(self) -> None:
        """Test priority"""
        strategy = CudaFp8PerBlockEpNormalStrategy()
        router_type = RouterType.DEEPEP_NORMAL
        executor_type = ExecutorType.DEEPGEMM_CONTINUOUS
        expected_priority = router_type.value * 10 + executor_type.value

        attributes = strategy.get_attributes()
        self.assertEqual(attributes.router_class.router_type(), router_type)
        self.assertEqual(attributes.executor_class.executor_type(), executor_type)
        self.assertEqual(strategy.priority, expected_priority)


class TestCudaFp8PerTensorNoDPStrategy(unittest.TestCase):
    """Test CUDA FP8 PerTensor single GPU strategy"""

    def test_can_handle_fp8_per_tensor_compressed(self) -> None:
        """Test FP8_PER_TENSOR_COMPRESSED case"""
        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_per_tensor_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=1, tp_size=1, dp_size=1
            ),
            moe_config=create_moe_config(use_all_gather=True),
        )

        strategy = CudaFp8PerTensorNoDPStrategy()
        self.assertTrue(strategy.can_handle(config))

    def test_can_handle_fp8_dynamic_per_tensor(self) -> None:
        """Test FP8_DYNAMIC_PER_TENSOR case"""
        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_per_tensor_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=1, tp_size=1, dp_size=1
            ),
            moe_config=create_moe_config(use_all_gather=True),
        )

        strategy = CudaFp8PerTensorNoDPStrategy()
        self.assertTrue(strategy.can_handle(config))

    def test_priority(self) -> None:
        """Test priority"""
        strategy = CudaFp8PerTensorNoDPStrategy()
        router_type = RouterType.PURE_TP
        executor_type = ExecutorType.CUTLASS_FP8
        expected_priority = router_type.value * 10 + executor_type.value

        attributes = strategy.get_attributes()
        self.assertEqual(attributes.router_class.router_type(), router_type)
        self.assertEqual(attributes.executor_class.executor_type(), executor_type)
        self.assertEqual(strategy.priority, expected_priority)


class TestCudaW4a8Int4PerChannelNoDPStrategy(unittest.TestCase):
    """Test CUDA W4A8 INT4 PerChannel single GPU strategy"""

    def test_can_handle_w4a8_int4_per_channel(self) -> None:
        """Test FP8_DYNAMIC_PER_TENSOR case"""
        config = create_moe_config_adapter(
            model_config=create_model_config_with_w4a8_int4_per_channel_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=1, tp_size=1, dp_size=1
            ),
            moe_config=create_moe_config(use_all_gather=True),
        )

        strategy = CudaW4a8Int4PerChannelNoDPStrategy()
        self.assertTrue(strategy.can_handle(config))

    def test_priority(self) -> None:
        """Test priority"""
        strategy = CudaW4a8Int4PerChannelNoDPStrategy()
        router_type = RouterType.PURE_TP
        executor_type = ExecutorType.CUTLASS_W4A8_INT4_PER_CHANNEL
        expected_priority = router_type.value * 10 + executor_type.value

        attributes = strategy.get_attributes()
        self.assertEqual(attributes.router_class.router_type(), router_type)
        self.assertEqual(attributes.executor_class.executor_type(), executor_type)
        self.assertEqual(strategy.priority, expected_priority)


class TestCudaFp8PerBlockPureCPStrategy(unittest.TestCase):
    """Test CUDA FP8 PerBlock pure CP+EP strategy.

    Pure CP requires: dp_size == 1, physical tp == ep > 1, prefill CP enabled,
    use_all_gather. The strategy also gates on moe_strategy being either
    "fp8_per_block_pure_cp" (explicit) or "auto" with matching topology.
    """

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_pure_cp_ep_explicit(self, mock_has_deep_gemm: Any) -> None:
        """Explicit moe_strategy=fp8_per_block_pure_cp on a pure CP+EP topology."""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=4, tp_size=4, dp_size=1, enable_cp=True
            ),
            moe_config=create_moe_config(
                use_all_gather=True, moe_strategy="fp8_per_block_pure_cp"
            ),
        )

        strategy = CudaFp8PerBlockPureCPStrategy()
        self.assertTrue(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_false_auto_falls_back_to_deepep(
        self, mock_has_deep_gemm: Any
    ) -> None:
        """moe_strategy=auto + pure CP+EP topology should NOT auto-select PureCP (falls back to DeepEP)."""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=4, tp_size=4, dp_size=1, enable_cp=True
            ),
            moe_config=create_moe_config(use_all_gather=True),
        )

        strategy = CudaFp8PerBlockPureCPStrategy()
        self.assertFalse(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_false_dp_gt_1(self, mock_has_deep_gemm: Any) -> None:
        """dp_size > 1 disqualifies pure CP."""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=4, tp_size=4, dp_size=2, enable_cp=True
            ),
            moe_config=create_moe_config(use_all_gather=True),
        )

        strategy = CudaFp8PerBlockPureCPStrategy()
        self.assertFalse(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_false_tp_ne_ep(self, mock_has_deep_gemm: Any) -> None:
        """Physical tp != ep disqualifies pure CP."""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=4, tp_size=2, dp_size=1, enable_cp=True
            ),
            moe_config=create_moe_config(use_all_gather=True),
        )

        strategy = CudaFp8PerBlockPureCPStrategy()
        self.assertFalse(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_false_cp_disabled(self, mock_has_deep_gemm: Any) -> None:
        """tp==ep but CP not enabled — must not auto-select pure CP."""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=4, tp_size=4, dp_size=1, enable_cp=False
            ),
            moe_config=create_moe_config(use_all_gather=True),
        )

        strategy = CudaFp8PerBlockPureCPStrategy()
        self.assertFalse(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_false_no_all_gather(self, mock_has_deep_gemm: Any) -> None:
        """use_all_gather=False routes back to DeepEP, not pure CP."""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=4, tp_size=4, dp_size=1, enable_cp=True
            ),
            moe_config=create_moe_config(use_all_gather=False),
        )

        strategy = CudaFp8PerBlockPureCPStrategy()
        self.assertFalse(strategy.can_handle(config))

    def test_priority(self) -> None:
        """Test priority"""
        strategy = CudaFp8PerBlockPureCPStrategy()
        router_type = RouterType.PURE_TP
        executor_type = ExecutorType.DEEPGEMM_CONTINUOUS
        expected_priority = router_type.value * 10 + executor_type.value

        attributes = strategy.get_attributes()
        self.assertEqual(attributes.router_class.router_type(), router_type)
        self.assertEqual(attributes.executor_class.executor_type(), executor_type)
        self.assertEqual(strategy.priority, expected_priority)


class TestCudaFp8PerBlockPureDPStrategy(unittest.TestCase):
    """Test CUDA FP8 PerBlock pure DP+EP strategy.

    Pure DP requires: physical tp == 1, dp > 1, ep == dp, use_all_gather.
    The strategy also gates on moe_strategy being either
    "fp8_per_block_pure_dp" (explicit) or "auto" with matching topology.
    """

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_pure_dp_ep_explicit(self, mock_has_deep_gemm: Any) -> None:
        """Explicit moe_strategy=fp8_per_block_pure_dp on a pure DP+EP topology."""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=2, tp_size=1, dp_size=2
            ),
            moe_config=create_moe_config(
                use_all_gather=True, moe_strategy="fp8_per_block_pure_dp"
            ),
        )

        strategy = CudaFp8PerBlockPureDPStrategy()
        self.assertTrue(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_false_auto_falls_back_to_deepep(
        self, mock_has_deep_gemm: Any
    ) -> None:
        """moe_strategy=auto + pure DP+EP topology should NOT auto-select PureDP (falls back to DeepEP)."""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=2, tp_size=1, dp_size=2
            ),
            moe_config=create_moe_config(use_all_gather=True),
        )

        strategy = CudaFp8PerBlockPureDPStrategy()
        self.assertFalse(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_false_tp_gt_1(self, mock_has_deep_gemm: Any) -> None:
        """Physical tp > 1 (mixed tp+dp+ep) falls back to DeepEP, not pure DP."""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=4, tp_size=2, dp_size=2
            ),
            moe_config=create_moe_config(use_all_gather=True),
        )

        strategy = CudaFp8PerBlockPureDPStrategy()
        self.assertFalse(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_false_dp_eq_1(self, mock_has_deep_gemm: Any) -> None:
        """dp_size == 1 disqualifies pure DP."""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=2, tp_size=1, dp_size=1
            ),
            moe_config=create_moe_config(use_all_gather=True),
        )

        strategy = CudaFp8PerBlockPureDPStrategy()
        self.assertFalse(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_false_ep_ne_dp(self, mock_has_deep_gemm: Any) -> None:
        """ep_size != dp_size disqualifies pure DP."""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=4, tp_size=1, dp_size=2
            ),
            moe_config=create_moe_config(use_all_gather=True),
        )

        strategy = CudaFp8PerBlockPureDPStrategy()
        self.assertFalse(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_false_no_all_gather(self, mock_has_deep_gemm: Any) -> None:
        """use_all_gather=False routes back to DeepEP, not pure DP."""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=2, tp_size=1, dp_size=2
            ),
            moe_config=create_moe_config(use_all_gather=False),
        )

        strategy = CudaFp8PerBlockPureDPStrategy()
        self.assertFalse(strategy.can_handle(config))

    @patch("rtp_llm.models_py.kernels.cuda.deepgemm_wrapper.has_deep_gemm")
    def test_can_handle_false_cuda_graph(self, mock_has_deep_gemm: Any) -> None:
        """enable_cuda_graph=True must reject PureDP (graph-unsafe .item() in _pad_to_max)."""
        mock_has_deep_gemm.return_value = True

        config = create_moe_config_adapter(
            model_config=create_model_config_with_fp8_block_quant(),
            parallelism_config=create_parallelism_config(
                ep_size=2, tp_size=1, dp_size=2
            ),
            moe_config=create_moe_config(
                use_all_gather=True, moe_strategy="fp8_per_block_pure_dp"
            ),
            enable_cuda_graph=False,
        )

        strategy = CudaFp8PerBlockPureDPStrategy()
        self.assertTrue(strategy.can_handle(config))
        config.enable_cuda_graph = True
        self.assertFalse(strategy.can_handle(config))

    def test_priority(self) -> None:
        """Test priority"""
        strategy = CudaFp8PerBlockPureDPStrategy()
        router_type = RouterType.PURE_TP
        executor_type = ExecutorType.DEEPGEMM_MASKED
        expected_priority = router_type.value * 10 + executor_type.value

        attributes = strategy.get_attributes()
        self.assertEqual(attributes.router_class.router_type(), router_type)
        self.assertEqual(attributes.executor_class.executor_type(), executor_type)
        self.assertEqual(strategy.priority, expected_priority)


if __name__ == "__main__":
    unittest.main()
