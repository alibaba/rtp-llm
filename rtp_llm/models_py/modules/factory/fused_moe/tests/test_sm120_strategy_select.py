import os
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import torch
import torch.nn as nn

from rtp_llm.models_py.distributed.collective_torch import Group
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_ep_gather_reduce import (
    Fp8Fp4EpGatherReduceExecutor,
    is_pure_cp,
    local_expert_config,
    mask_to_local_experts,
    physical_dp_size,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.strategy.fp8_fp4 import (
    CudaFlashInferGroupedFp4Strategy,
    CudaFp8Fp4A2aDecodeStrategy,
    CudaFp8Fp4EpGatherReduceStrategy,
    CudaGroupedFp4Strategy,
    CudaLocalLoopStrategy,
    CudaMegaMoeSEStrategy,
    CudaMegaMoeStrategy,
)
from rtp_llm.models_py.modules.factory.fused_moe.strategy_registry import (
    StrategyRegistry,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.chunked_layer import (
    ChunkedFp8Fp4MoeLayer,
    _requires_synchronized_chunks,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.layer import (
    Fp8Fp4MoeRuntimeConfig,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.buffer import (
    _mega_moe_unavailable_reason,
)

_EXECUTORS = "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors"


def _config(
    ep_size=1,
    ep_rank=0,
    strategy="auto",
    expert_num=16,
    moe_inter_dim=2048,
    model_type="deepseek_v4",
    allow_collective_fp8_fp4=True,
    **topology,
):
    return Fp8Fp4MoeRuntimeConfig(
        layer_id=0,
        hidden_size=512,
        moe_inter_dim=moe_inter_dim,
        expert_num=expert_num,
        moe_k=4,
        n_shared_experts=1,
        swiglu_limit=10.0,
        ep_size=ep_size,
        ep_rank=ep_rank,
        max_tokens_per_rank=128,
        moe_strategy=strategy,
        moe_w1_layout="gate_up",
        model_type=model_type,
        allow_collective_fp8_fp4=allow_collective_fp8_fp4,
        **topology,
    )


def _registry():
    registry = StrategyRegistry()
    for strategy in (
        CudaMegaMoeSEStrategy(),
        CudaMegaMoeStrategy(),
        CudaGroupedFp4Strategy(),
        CudaLocalLoopStrategy(),
        CudaFp8Fp4EpGatherReduceStrategy(),
        CudaFp8Fp4A2aDecodeStrategy(),
        CudaFlashInferGroupedFp4Strategy(),
    ):
        registry.register(strategy)
    return registry


class _Sm120Runtime:
    """Patch the runtime probes as seen on an SM120 host with FlashInfer."""

    def __enter__(self):
        self._patches = [
            patch(f"{_EXECUTORS}.mega_moe._mega_moe_available", return_value=False),
            patch(
                f"{_EXECUTORS}.mega_moe_se._mega_moe_se_available", return_value=False
            ),
            patch(
                f"{_EXECUTORS}.grouped_fp4._has_fp8_fp4_grouped_kernel",
                return_value=False,
            ),
            patch(
                f"{_EXECUTORS}.local_loop._has_local_loop_kernel", return_value=False
            ),
            patch(
                f"{_EXECUTORS}.flashinfer_grouped_fp4.flashinfer_grouped_fp4_available",
                return_value=True,
            ),
            patch(
                f"{_EXECUTORS}.fp8_fp4_ep_gather_reduce.flashinfer_grouped_fp4_available",
                return_value=True,
            ),
            patch(f"{_EXECUTORS}.fp8_fp4_a2a_decode.is_sm120", return_value=True),
            patch(
                f"{_EXECUTORS}.fp8_fp4_a2a_decode.has_deepgemm_grouped_fp8_fp4_kernel",
                return_value=True,
            ),
            patch.object(torch.cuda, "is_available", return_value=True),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._patches):
            p.stop()
        return False


class Sm120StrategySelectionTest(unittest.TestCase):
    def test_non_dsv4_rejects_sm120_strategies_before_importing_executors(self):
        for strategy, config in (
            (CudaFlashInferGroupedFp4Strategy(), _config(strategy="grouped_fp4")),
            (
                CudaFp8Fp4EpGatherReduceStrategy(),
                _config(ep_size=4, strategy="fp8_fp4_ep_gather_reduce"),
            ),
            (
                CudaFp8Fp4A2aDecodeStrategy(),
                _config(ep_size=4, strategy="fp8_fp4_a2a_decode"),
            ),
        ):
            with self.subTest(strategy=type(strategy).__name__):
                with patch.object(strategy, "get_attributes") as attributes:
                    config.allow_collective_fp8_fp4 = False
                    self.assertFalse(strategy.can_handle(config))
                    del config.allow_collective_fp8_fp4
                    self.assertFalse(strategy.can_handle(config))
                    attributes.assert_not_called()

    def test_unrelated_fp8_fp4_config_keeps_baseline_selection(self):
        config = _config(
            model_type="generic_fp8_fp4_moe", allow_collective_fp8_fp4=False
        )
        with _Sm120Runtime():
            # No baseline provider accepts this recipe on SM120 (compute capability 12.0).
            with self.assertRaisesRegex(ValueError, "No suitable MOE strategy"):
                _registry().get_strategy(config)
            # If a normal provider supports it, it remains selectable.
            with patch(
                f"{_EXECUTORS}.local_loop._has_local_loop_kernel", return_value=True
            ):
                strategy = _registry().get_strategy(config)
        self.assertIsInstance(strategy, CudaLocalLoopStrategy)

    def test_single_rank_auto_selects_flashinfer_grouped_fp4(self):
        with _Sm120Runtime():
            strategy = _registry().get_strategy(_config())
        self.assertIsInstance(strategy, CudaFlashInferGroupedFp4Strategy)
        self.assertEqual(strategy.strategy_name, "grouped_fp4")

    def test_explicit_grouped_fp4_resolves_to_sm120_variant(self):
        with _Sm120Runtime():
            strategy = _registry().get_strategy(_config(strategy="grouped_fp4"))
        self.assertIsInstance(strategy, CudaFlashInferGroupedFp4Strategy)

    def test_ep_auto_selects_fp8_fp4_ep_gather_reduce(self):
        with _Sm120Runtime():
            # TP4/DP1/EP4: every rank sees the same tokens. Do not override
            # dp_size; runtime configs alias it to ep_size.
            strategy = _registry().get_strategy(_config(ep_size=4, attn_tp_size=4))
        self.assertIsInstance(strategy, CudaFp8Fp4EpGatherReduceStrategy)

    def test_auto_ep1_tp2_does_not_select_fp8_fp4_ep_gather_reduce(self):
        with _Sm120Runtime():
            config = _config(attn_tp_size=2)
            self.assertFalse(CudaFp8Fp4EpGatherReduceStrategy().can_handle(config))
            strategy = _registry().get_strategy(config)
        self.assertIsInstance(strategy, CudaFlashInferGroupedFp4Strategy)

    def test_auto_dp_gt1_does_not_select_fp8_fp4_ep_gather_reduce(self):
        with _Sm120Runtime():
            # TP1/DP4 (default attn_tp_size=1): physical DP follows ep_size.
            config = _config(ep_size=4)
            self.assertGreater(config.dp_size, 1)
            self.assertFalse(CudaFp8Fp4EpGatherReduceStrategy().can_handle(config))
            with self.assertRaises(ValueError):
                _registry().get_strategy(config)

    def test_explicit_fp8_fp4_ep_gather_reduce_rejects_dp_gt1_without_cp(self):
        with _Sm120Runtime():
            with self.assertRaises(ValueError):
                _registry().get_strategy(
                    _config(ep_size=4, strategy="fp8_fp4_ep_gather_reduce")
                )
            strategy = _registry().get_strategy(
                _config(
                    ep_size=4,
                    attn_tp_size=4,
                    strategy="fp8_fp4_ep_gather_reduce",
                )
            )
        self.assertIsInstance(strategy, CudaFp8Fp4EpGatherReduceStrategy)

    def test_auto_never_selects_fp8_fp4_a2a_decode(self):
        with _Sm120Runtime():
            self.assertFalse(
                CudaFp8Fp4A2aDecodeStrategy().can_handle(_config(ep_size=4))
            )

    def test_explicit_sm120_decode_on_dp_ep(self):
        # Decode-only and fused MTP (PDFUSION) share the aligned DP4/EP4
        # strategy. Server admission handles the separate role/spec checks.
        for is_decode_role in (True, False):
            with self.subTest(is_decode_role=is_decode_role), _Sm120Runtime():
                strategy = _registry().get_strategy(
                    _config(
                        ep_size=4,
                        strategy="fp8_fp4_a2a_decode",
                        is_decode_role=is_decode_role,
                    )
                )
            self.assertIsInstance(strategy, CudaFp8Fp4A2aDecodeStrategy)

    def test_sm120_decode_rejects_context_parallel(self):
        config = _config(
            ep_size=4,
            strategy="fp8_fp4_a2a_decode",
            moe_cp_enabled=True,
            moe_cp_size=4,
            moe_tp_size=4,
        )
        with (
            _Sm120Runtime(),
            self.assertRaisesRegex(ValueError, "MOE_STRATEGY='fp8_fp4_a2a_decode'"),
        ):
            _registry().get_strategy(config)

    def test_sm120_decode_requires_512_aligned_moe_inter_dim(self):
        with _Sm120Runtime():
            self.assertTrue(
                CudaFp8Fp4A2aDecodeStrategy().can_handle(
                    _config(ep_size=4, strategy="fp8_fp4_a2a_decode")
                )
            )
            self.assertFalse(
                CudaFp8Fp4A2aDecodeStrategy().can_handle(
                    _config(ep_size=4, strategy="fp8_fp4_a2a_decode", moe_inter_dim=256)
                )
            )

    def test_sm120_decode_requires_grouped_fp8_fp4_deepgemm_kernels(self):
        with (
            _Sm120Runtime(),
            patch(
                f"{_EXECUTORS}.fp8_fp4_a2a_decode.has_deepgemm_grouped_fp8_fp4_kernel",
                return_value=False,
            ),
        ):
            self.assertFalse(
                CudaFp8Fp4A2aDecodeStrategy().can_handle(
                    _config(ep_size=4, strategy="fp8_fp4_a2a_decode")
                )
            )

    def test_sm120_strategies_do_not_use_mega_gate_pack(self):
        for strategy in (
            CudaFlashInferGroupedFp4Strategy(),
            CudaFp8Fp4EpGatherReduceStrategy(),
            CudaFp8Fp4A2aDecodeStrategy(),
        ):
            router = strategy.get_attributes().get_router_class()
            self.assertEqual(router.__name__, "Fp8Fp4Router")

    def test_mega_preserves_main_off_sm120_capabilities(self):
        # With the provider/distributed prerequisites satisfied, main's
        # major>=10 acceptance is preserved for non-(12, 0) capabilities; only
        # major<10 and (12, 0) are rejected.
        fake_deep_gemm = SimpleNamespace(fp8_fp4_mega_moe=object())

        def reason_for(capability):
            with (
                mock.patch.dict("sys.modules", {"deep_gemm": fake_deep_gemm}),
                mock.patch.object(
                    torch.distributed, "is_initialized", return_value=True
                ),
                mock.patch.object(torch.distributed, "get_world_size", return_value=4),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=capability
                ),
            ):
                return _mega_moe_unavailable_reason()

        rejected = reason_for((9, 0))
        self.assertIsNotNone(rejected)
        self.assertIn("below SM100", rejected)
        rejected = reason_for((12, 0))
        self.assertIsNotNone(rejected)
        self.assertIn("SM120 (compute capability 12.0)", rejected)
        for capability in [(10, 0), (10, 3), (11, 0), (12, 1), (13, 0)]:
            with self.subTest(capability=capability):
                self.assertIsNone(reason_for(capability))

        # Prerequisite failures keep their order ahead of the capability
        # checks: an uninitialized process group reports that reason even on
        # an accepted capability.
        with (
            mock.patch.dict("sys.modules", {"deep_gemm": fake_deep_gemm}),
            mock.patch.object(torch.distributed, "is_initialized", return_value=False),
        ):
            self.assertIn(
                "torch.distributed is not initialized",
                _mega_moe_unavailable_reason(),
            )


class Sm120ExecutorContractTest(unittest.TestCase):
    def test_local_expert_config_describes_only_local_experts(self):
        config = _config(ep_size=4, ep_rank=2)
        local = local_expert_config(config)
        self.assertEqual(local.n_routed_experts, 4)
        self.assertEqual(local.expert_num, 4)
        self.assertEqual(local.ep_size, 1)
        self.assertEqual(local.local_expert_start, 0)
        self.assertEqual(config.local_expert_start, 8)
        self.assertEqual(config.ep_size, 4)

    def test_mask_to_local_experts_zeroes_remote_slots(self):
        config = _config(ep_size=4, ep_rank=1)
        weights = torch.tensor([[0.5, 0.25, 0.25]])
        indices = torch.tensor([[4, 9, 7]])
        local_weights, local_ids = mask_to_local_experts(config, weights, indices)
        torch.testing.assert_close(local_weights, torch.tensor([[0.5, 0.0, 0.25]]))
        self.assertEqual(local_ids.tolist(), [[0, 3, 3]])

    def test_pure_cp_requires_matching_cp_tp_and_ep(self):
        self.assertTrue(
            is_pure_cp(
                _config(ep_size=8, moe_cp_enabled=True, moe_cp_size=8, moe_tp_size=8)
            )
        )
        self.assertFalse(is_pure_cp(_config(ep_size=8)))
        self.assertFalse(
            is_pure_cp(
                _config(ep_size=8, moe_cp_enabled=True, moe_cp_size=4, moe_tp_size=4)
            )
        )

    def test_world_collective_executor_requests_synchronized_chunks(self):
        executor = SimpleNamespace(requires_synchronized_chunk_schedule=True)
        fused_moe = SimpleNamespace(fused_experts=executor)
        layer = nn.Module()
        layer.strategy_name = "fp8_fp4_ep_gather_reduce"
        layer._moe = SimpleNamespace(fused_moe=fused_moe)
        self.assertTrue(_requires_synchronized_chunks(layer))
        executor.requires_synchronized_chunk_schedule = False
        self.assertFalse(_requires_synchronized_chunks(layer))
        layer.strategy_name = "mega_moe"
        self.assertTrue(_requires_synchronized_chunks(layer))

    def test_cp_reduction_uses_matching_producer_layout(self):
        module = f"{_EXECUTORS}.fp8_fp4_ep_gather_reduce"
        for world in (2, 3, 4, 6, 8):
            with self.subTest(world=world):
                config = _config(
                    ep_size=world,
                    expert_num=48,
                    moe_cp_enabled=True,
                    moe_cp_size=world,
                    moe_tp_size=world,
                )
                self.assertTrue(is_pure_cp(config))
                with _Sm120Runtime():
                    self.assertIsInstance(
                        _registry().get_strategy(config),
                        CudaFp8Fp4EpGatherReduceStrategy,
                    )
                x = torch.ones((2, 128))
                weights = torch.ones((2, 1))
                indices = torch.zeros((2, 1), dtype=torch.int64)
                partial = torch.arange(world * 2 * 128).reshape(world * 2, 128)
                local = mock.Mock()
                local.forward_eager.return_value = partial
                executor = SimpleNamespace(cfg=config, _local=local)
                group = object()
                with (
                    patch(
                        f"{module}.all_gather",
                        side_effect=lambda t, **kw: t.repeat(world, 1),
                    ),
                    patch(f"{module}._get_group", return_value=group),
                    patch.object(
                        torch.distributed, "get_world_size", return_value=world
                    ),
                    patch(
                        f"{module}.ordered_reduce_scatter", return_value=x
                    ) as ordered,
                    patch(f"{module}.reduce_scatter", return_value=x) as standard,
                ):
                    result = Fp8Fp4EpGatherReduceExecutor._forward_cp_reduce_scatter(
                        executor, x, weights, indices
                    )
                self.assertIs(result, x)
                if world in (2, 4, 8):
                    self.assertEqual(
                        local.forward_eager.call_args.kwargs,
                        {"output_rank_count": world},
                    )
                    ordered.assert_called_once_with(partial, group)
                    standard.assert_not_called()
                else:
                    self.assertEqual(
                        local.forward_eager.call_args.kwargs.get(
                            "output_rank_count", 1
                        ),
                        1,
                    )
                    standard.assert_called_once_with(partial, group=Group.TP)
                    ordered.assert_not_called()

    def test_cp_graph_warmup_rejects_before_collectives(self):
        module = f"{_EXECUTORS}.fp8_fp4_ep_gather_reduce"
        config = _config(ep_size=8, moe_cp_enabled=True, moe_cp_size=8, moe_tp_size=8)
        executor = SimpleNamespace(
            cfg=config,
            _forward_cp_reduce_scatter=mock.Mock(),
            _forward_world_collective=mock.Mock(),
        )
        for capturing, warmup in ((False, True), (True, False)):
            with (
                self.subTest(capturing=capturing, warmup=warmup),
                patch(f"{module}.is_sm120", return_value=True),
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=capturing
                ),
                patch(
                    f"{module}.cuda_graph_warmup_forward_enabled", return_value=warmup
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "CP prefill requires eager"):
                    Fp8Fp4EpGatherReduceExecutor.forward(
                        executor,
                        SimpleNamespace(is_cuda=True, device="cuda"),
                        None,
                        None,
                    )
        executor._forward_cp_reduce_scatter.assert_not_called()
        executor._forward_world_collective.assert_not_called()

    def test_cp_eager_forward_keeps_ordered_path(self):
        module = f"{_EXECUTORS}.fp8_fp4_ep_gather_reduce"
        executor = SimpleNamespace(
            cfg=_config(ep_size=8, moe_cp_enabled=True, moe_cp_size=8, moe_tp_size=8),
            _forward_cp_reduce_scatter=mock.Mock(),
            _forward_world_collective=mock.Mock(),
        )
        x = SimpleNamespace(is_cuda=True, device="cuda")
        with (
            patch(f"{module}.is_sm120", return_value=True),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch(f"{module}.cuda_graph_warmup_forward_enabled", return_value=False),
        ):
            result = Fp8Fp4EpGatherReduceExecutor.forward(executor, x, None, None)
        self.assertIs(result, executor._forward_cp_reduce_scatter.return_value)
        executor._forward_cp_reduce_scatter.assert_called_once_with(x, None, None)
        executor._forward_world_collective.assert_not_called()

    def test_grouped_fp4_forward_checks_capture_on_input_device(self):
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.flashinfer_grouped_fp4 import (
            FlashInferGroupedFp4Executor,
        )

        current_dev = 0
        capturing_by_device = {0: False, 1: True}

        class _FakeCudaDevice:
            def __init__(self, target):
                self._target = int(torch.device(target).index)
                self._prev = None

            def __enter__(self):
                nonlocal current_dev
                self._prev = current_dev
                current_dev = self._target
                return self

            def __exit__(self, *_args):
                nonlocal current_dev
                current_dev = self._prev
                return False

        executor = SimpleNamespace(
            _forward_capture=mock.Mock(return_value="captured"),
            forward_eager=mock.Mock(return_value="eager"),
        )
        x = SimpleNamespace(device=torch.device("cuda", 1), size=lambda _dim: 2)
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(torch.cuda, "is_available", return_value=True)
            )
            stack.enter_context(
                patch.object(torch.cuda, "device", side_effect=_FakeCudaDevice)
            )
            stack.enter_context(
                patch.object(
                    torch.cuda,
                    "is_current_stream_capturing",
                    side_effect=lambda: capturing_by_device[current_dev],
                )
            )
            stack.enter_context(
                patch(
                    f"{_EXECUTORS}.flashinfer_grouped_fp4.cuda_graph_warmup_forward_enabled",
                    return_value=False,
                )
            )
            result = FlashInferGroupedFp4Executor.forward(executor, x, None, None)
        self.assertEqual(result, "captured")
        self.assertEqual(current_dev, 0)
        executor._forward_capture.assert_called_once_with(x, None, None)
        executor.forward_eager.assert_not_called()

    def test_decode_executor_is_single_round(self):
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_a2a_decode import (
            Fp8Fp4A2aDecodeExecutor,
        )

        self.assertIs(Fp8Fp4A2aDecodeExecutor.single_round_dispatch, True)
        layer = ChunkedFp8Fp4MoeLayer.__new__(ChunkedFp8Fp4MoeLayer)
        nn.Module.__init__(layer)
        layer.max_tokens_per_rank = 4
        layer.chunking_enabled = True
        layer._is_decode_role = False
        executor = SimpleNamespace(single_round_dispatch=False)
        layer._moe = SimpleNamespace(fused_moe=SimpleNamespace(fused_experts=executor))
        self.assertTrue(layer._should_chunk(9))
        # Per-rank chunk counts would differ across DP ranks and mispair the
        # executor's WORLD collectives; single-round executors never chunk.
        executor.single_round_dispatch = True
        self.assertFalse(layer._should_chunk(9))

    def test_dp_fused_capture_requires_synchronized_decode_strategy(self):
        executor = SimpleNamespace(cfg=SimpleNamespace(dp_size=4))
        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch(
                f"{_EXECUTORS}.fp8_fp4_ep_gather_reduce.validate_world_ep_topology",
                return_value=(4, 0),
            ),
            patch(
                f"{_EXECUTORS}.fp8_fp4_ep_gather_reduce._stream_is_capturing",
                return_value=True,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "requires eager execution"):
                Fp8Fp4EpGatherReduceExecutor._forward_world_collective(
                    executor, None, None, None
                )

    def test_physical_dp_size_resolves_attention_parallelism(self):
        # Fp8Fp4MoeRuntimeConfig.dp_size mirrors ep_size; the physical DP
        # degree comes from ep_size // attn_tp_size.
        self.assertEqual(physical_dp_size(_config(ep_size=4, attn_tp_size=4)), 1)
        self.assertEqual(physical_dp_size(_config(ep_size=4, attn_tp_size=1)), 4)
        self.assertEqual(physical_dp_size(_config(ep_size=8, attn_tp_size=2)), 4)
        # Adapter-style configs without attn_tp_size carry a physical dp_size.
        self.assertEqual(physical_dp_size(SimpleNamespace(ep_size=4, dp_size=1)), 1)
        self.assertEqual(physical_dp_size(SimpleNamespace(ep_size=4, dp_size=4)), 4)
        # Fail closed: non-dividing attention TP and configs with neither field.
        with self.assertRaises(ValueError):
            physical_dp_size(SimpleNamespace(ep_size=6, attn_tp_size=4))
        with self.assertRaises(AttributeError):
            physical_dp_size(SimpleNamespace(ep_size=4))

    def test_runtime_config_dp_capture_is_rejected(self):
        module = f"{_EXECUTORS}.fp8_fp4_ep_gather_reduce"
        # TP1/DP4/EP4: dp_size mirrors ep_size and attn_tp_size defaults to 1,
        # so the physical DP degree is 4.
        executor = SimpleNamespace(cfg=_config(ep_size=4))
        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch(f"{module}.validate_world_ep_topology", return_value=(4, 0)),
            patch(f"{module}._stream_is_capturing", return_value=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "requires eager execution"):
                Fp8Fp4EpGatherReduceExecutor._forward_world_collective(
                    executor, None, None, None
                )

    def test_replicated_tp_world_collective_capture_is_allowed(self):
        module = f"{_EXECUTORS}.fp8_fp4_ep_gather_reduce"
        # TP4/DP1/EP4: dp_size mirrors ep_size, but attention TP replicates the
        # tokens on every rank, so capture keeps equal collective shapes.
        config = _config(ep_size=4, attn_tp_size=4)
        x = torch.ones((2, 128))
        weights = torch.ones((2, 1))
        indices = torch.zeros((2, 1), dtype=torch.int64)
        partial = torch.arange(8 * 128, dtype=torch.float32).reshape(8, 128)
        executor = SimpleNamespace(
            cfg=config, _local_partial=mock.Mock(return_value=partial)
        )

        def gather(tensor_list, tensor, **kwargs):
            for target in tensor_list:
                target.copy_(tensor)

        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch(f"{module}.validate_world_ep_topology", return_value=(4, 0)),
            patch(f"{module}._stream_is_capturing", return_value=True),
            patch.object(torch.distributed, "all_gather", side_effect=gather) as ag,
            patch.object(torch.distributed, "all_reduce"),
        ):
            result = Fp8Fp4EpGatherReduceExecutor._forward_world_collective(
                executor, x, weights, indices
            )
        torch.testing.assert_close(result, partial[:2], rtol=0, atol=0)
        # Capture skips count all_gather and issues only x, weights, indices gathers.
        self.assertEqual(ag.call_count, 3)
        executor._local_partial.assert_called_once()

    def test_sm120_moe_workspace_cache_checks_target_device_and_index(self):
        from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
            MoeWorkspace,
        )

        capturing_by_device = {0: False, 1: True}
        current_dev = 0

        class _FakeCudaDevice:
            def __init__(self, target):
                self._target = int(torch.device(target).index)
                self._prev = None

            def __enter__(self):
                nonlocal current_dev
                self._prev = current_dev
                current_dev = self._target
                return self

            def __exit__(self, *_args):
                nonlocal current_dev
                current_dev = self._prev
                return False

        ws = MoeWorkspace()
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(torch.cuda, "is_available", return_value=True)
            )
            stack.enter_context(
                patch.object(torch.cuda, "device", side_effect=_FakeCudaDevice)
            )
            stack.enter_context(
                patch.object(torch.cuda, "current_device", return_value=1)
            )
            stack.enter_context(
                patch.object(
                    torch.cuda,
                    "is_current_stream_capturing",
                    side_effect=lambda: capturing_by_device[current_dev],
                )
            )
            stack.enter_context(
                patch.object(
                    torch.cuda,
                    "current_stream",
                    return_value=SimpleNamespace(cuda_stream=12345),
                )
            )
            bucket_idx, cap_idx, graph_idx = ws.cache_with_context(
                "fused", torch.device("cuda", 1)
            )
            bucket_unidx, cap_unidx, graph_unidx = ws.cache_with_context(
                "fused", torch.device("cuda")
            )
        self.assertTrue(cap_idx)
        self.assertTrue(graph_idx)
        self.assertFalse(cap_unidx)
        self.assertFalse(graph_unidx)
        self.assertIsNot(bucket_idx, bucket_unidx)

    def test_sm120_decode_rejects_unaligned_dim(self):
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_a2a_decode import (
            Fp8Fp4A2aDecodeExecutor,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.utils.condition_checker import (
            ConditionChecker,
        )

        with _Sm120Runtime():
            cfg = _config(ep_size=4, strategy="fp8_fp4_a2a_decode")
            cfg.dim = 160
            checker = ConditionChecker("test")
            Fp8Fp4A2aDecodeExecutor.check_conditions(checker, cfg)
            self.assertFalse(checker.all_passed())

    def test_production_factory_registry_includes_sm120_strategies_in_order(self):
        import importlib

        import rtp_llm.models_py.modules.factory.fused_moe as fused_moe_pkg
        from rtp_llm.models_py.modules.factory.fused_moe.factory import FusedMoeFactory

        saved = FusedMoeFactory._registry
        try:
            with (
                patch("rtp_llm.models_py.utils.arch.is_cuda", return_value=True),
                patch("rtp_llm.models_py.utils.arch.get_sm", return_value=(12, 0)),
                patch("torch.cuda.is_available", return_value=True),
                patch(
                    "rtp_llm.models_py.modules.factory.fused_moe.is_cuda",
                    return_value=True,
                ),
                patch(
                    "rtp_llm.models_py.modules.factory.fused_moe.get_sm",
                    return_value=(12, 0),
                ),
            ):
                importlib.reload(fused_moe_pkg)
                reg = FusedMoeFactory._registry
            assert reg is not None
            with _Sm120Runtime():
                self.assertIsInstance(
                    reg.get_strategy(
                        _config(ep_size=4, attn_tp_size=4, is_decode_role=False)
                    ),
                    CudaFp8Fp4EpGatherReduceStrategy,
                )
                self.assertIsInstance(
                    reg.get_strategy(
                        _config(
                            ep_size=4,
                            strategy="fp8_fp4_a2a_decode",
                            is_decode_role=True,
                        )
                    ),
                    CudaFp8Fp4A2aDecodeStrategy,
                )
                self.assertIsInstance(
                    reg.get_strategy(_config(ep_size=1)),
                    CudaFlashInferGroupedFp4Strategy,
                )
        finally:
            FusedMoeFactory.set_registry(saved)

    def test_return_precision_preserves_fp32_partials_before_transport(self):
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_a2a_decode import (
            Fp8Fp4A2aDecodeExecutor,
        )

        rows, hidden, topk = 2, 128, 1
        x_end, scale_end, weight_end = (
            hidden,
            hidden + hidden // 32,
            hidden + hidden // 32 + 4 * topk,
        )
        payload = torch.zeros((rows, weight_end + 4 * topk), dtype=torch.uint8)
        x = torch.zeros((rows, hidden), dtype=torch.bfloat16)
        partial = torch.full((rows, hidden), 1.001, dtype=torch.float32)
        executor = SimpleNamespace(
            cfg=SimpleNamespace(local_expert_start=0, n_local_experts=1),
            _experts=lambda *args, **kwargs: partial,
            _chunk_tokens=4096,
        )
        returned = Fp8Fp4A2aDecodeExecutor._compute_received(
            executor, payload, rows, x, x_end, scale_end, weight_end
        )
        self.assertEqual(returned.dtype, torch.float32)
        self.assertTrue(returned.is_contiguous())
        torch.testing.assert_close(returned, partial, rtol=0, atol=0)
        self.assertFalse(torch.equal(returned, partial.to(torch.bfloat16).float()))

    def test_decode_chunk_tokens_fixed_4096_ignores_env(self):
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_a2a_decode import (
            Fp8Fp4A2aDecodeExecutor,
        )

        def setup_chunk_tokens(env):
            executor = SimpleNamespace(cfg=SimpleNamespace(n_local_experts=1))
            with (
                patch.dict(os.environ, env, clear=True),
                patch(f"{_EXECUTORS}.fp8_fp4_a2a_decode.Fp8Fp4A2aDecodeExperts"),
            ):
                Fp8Fp4A2aDecodeExecutor.setup_weights(executor, {})
            return executor._chunk_tokens

        # The decode chunk bound is a fixed constant; the shared chunk env
        # knobs (DSV4_MOE_CHUNK_TOKENS / DSV4_CHUNK_TOKENS) have no effect on
        # this executor.
        self.assertEqual(setup_chunk_tokens({}), 4096)
        for env in (
            {"DSV4_MOE_CHUNK_TOKENS": "2"},
            {"DSV4_MOE_CHUNK_TOKENS": "invalid"},
            {"DSV4_MOE_CHUNK_TOKENS": "0"},
            {"DSV4_MOE_CHUNK_TOKENS": "2", "DSV4_CHUNK_TOKENS": "8"},
            {"DSV4_CHUNK_TOKENS": "0"},
            {"DSV4_CHUNK_TOKENS": "invalid"},
        ):
            with self.subTest(env=env):
                self.assertEqual(setup_chunk_tokens(env), 4096)

    def test_decode_chunk_step_covers_compute_path(self):
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_a2a_decode import (
            _DECODE_CHUNK_TOKENS,
            Fp8Fp4A2aDecodeExecutor,
        )

        # _compute_received: a step wider than the row count produces a single
        # expert call.
        rows, hidden = 3, 128
        scale_end, weight_end = hidden + hidden // 32, hidden + hidden // 32 + 4
        payload = torch.zeros((rows, weight_end + 4), dtype=torch.uint8)
        x = torch.zeros((rows, hidden), dtype=torch.bfloat16)
        calls = []

        def experts(inputs, *args, **kwargs):
            calls.append(inputs.shape[0])
            return inputs.float()

        executor = SimpleNamespace(
            cfg=SimpleNamespace(local_expert_start=0, n_local_experts=1),
            _experts=experts,
            _chunk_tokens=_DECODE_CHUNK_TOKENS,
        )
        Fp8Fp4A2aDecodeExecutor._compute_received(
            executor, payload, rows, x, hidden, scale_end, weight_end
        )
        self.assertEqual(calls, [rows])

    def test_decode_executor_rejects_graph_and_symbolic_rows_before_a2a(self):
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_a2a_decode import (
            Fp8Fp4A2aDecodeExecutor,
        )

        module = f"{_EXECUTORS}.fp8_fp4_a2a_decode"

        def executor():
            return SimpleNamespace(
                cfg=SimpleNamespace(attn_tp_size=1, ep_size=4),
                _validate_group=mock.Mock(),
                _forward_all_to_all=mock.Mock(),
            )

        x = torch.ones((2, 128))
        base = [
            patch(f"{module}.is_sm120", return_value=True),
            patch.object(torch.distributed, "get_world_size", return_value=4),
        ]
        # Graph capture and graph warmup reject before any communication.
        for capturing, warmup in ((True, False), (False, True)):
            with (
                self.subTest(capturing=capturing, warmup=warmup),
                base[0],
                base[1],
                patch(f"{module}._stream_is_capturing", return_value=capturing),
                patch(
                    f"{module}.cuda_graph_warmup_forward_enabled", return_value=warmup
                ),
            ):
                fake = executor()
                with self.assertRaisesRegex(RuntimeError, "eager execution"):
                    Fp8Fp4A2aDecodeExecutor.forward(fake, x, None, None)
                fake._forward_all_to_all.assert_not_called()

        # Symbolic row shapes (torch.compile dynamic shapes) reject the same
        # way, before the executor issues any collective.
        symbolic_rows = ShapeEnv().create_unbacked_symint()
        x_sym = mock.Mock()
        x_sym.size = lambda dim=0: symbolic_rows if dim == 0 else (symbolic_rows, 128)
        with (
            base[0],
            base[1],
            patch(f"{module}._stream_is_capturing", return_value=False),
            patch(f"{module}.cuda_graph_warmup_forward_enabled", return_value=False),
        ):
            fake = executor()
            with self.assertRaisesRegex(RuntimeError, "eager execution"):
                Fp8Fp4A2aDecodeExecutor.forward(fake, x_sym, None, None)
            fake._forward_all_to_all.assert_not_called()

        # Mixed and replicated attention-TP are rejected at both condition and forward boundaries.
        from rtp_llm.models_py.modules.factory.fused_moe.utils.condition_checker import (
            ConditionChecker,
        )

        for bad_tp in (2, 4):
            with self.subTest(attn_tp_size=bad_tp), _Sm120Runtime():
                checker = ConditionChecker("test")
                Fp8Fp4A2aDecodeExecutor.check_conditions(
                    checker,
                    _config(
                        ep_size=4, strategy="fp8_fp4_a2a_decode", attn_tp_size=bad_tp
                    ),
                )
                self.assertFalse(checker.all_passed())

            with self.subTest(forward_attn_tp_size=bad_tp), base[0], base[1]:
                fake = executor()
                fake.cfg.attn_tp_size = bad_tp
                with self.assertRaisesRegex(RuntimeError, "replicated attention-TP"):
                    Fp8Fp4A2aDecodeExecutor.forward(fake, x, None, None)
                fake._forward_all_to_all.assert_not_called()

        # Ordinary eager dispatch reaches the all-to-all path.
        weights = torch.ones((2, 2))
        indices = torch.zeros((2, 2), dtype=torch.int64)
        with (
            base[0],
            base[1],
            patch(f"{module}._stream_is_capturing", return_value=False),
            patch(f"{module}.cuda_graph_warmup_forward_enabled", return_value=False),
        ):
            fake = executor()
            with self.assertRaisesRegex(ValueError, "one row per token"):
                Fp8Fp4A2aDecodeExecutor.forward(fake, x, weights, indices[:, :1])
            fake._forward_all_to_all.assert_not_called()

            fake = executor()
            result = Fp8Fp4A2aDecodeExecutor.forward(fake, x, weights, indices)
            self.assertIs(result, fake._forward_all_to_all.return_value)
            fake._forward_all_to_all.assert_called_once_with(x, weights, indices)

    def test_decode_chunking_computes_final_partial_chunk(self):
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_a2a_decode import (
            Fp8Fp4A2aDecodeExecutor,
        )

        rows, hidden = 3, 128
        scale_end, weight_end = hidden + hidden // 32, hidden + hidden // 32 + 4
        payload = torch.zeros((rows, weight_end + 4), dtype=torch.uint8)
        x = torch.zeros((rows, hidden), dtype=torch.bfloat16)
        calls = []

        def experts(inputs, *args, **kwargs):
            begin = sum(calls)
            calls.append(inputs.shape[0])
            return (
                torch.arange(begin + 1, begin + inputs.shape[0] + 1)
                .view(-1, 1)
                .expand(-1, hidden)
            )

        executor = SimpleNamespace(
            cfg=SimpleNamespace(local_expert_start=0, n_local_experts=1),
            _experts=experts,
            _chunk_tokens=2,
        )
        actual = Fp8Fp4A2aDecodeExecutor._compute_received(
            executor, payload, rows, x, hidden, scale_end, weight_end
        )
        self.assertEqual(calls, [2, 1])
        self.assertEqual(actual.dtype, torch.float32)
        expected = (
            torch.arange(1, rows + 1, dtype=torch.float32)
            .view(-1, 1)
            .expand(rows, hidden)
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
