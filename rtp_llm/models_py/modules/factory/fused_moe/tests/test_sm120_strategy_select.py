import unittest
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import torch
import torch.nn as nn

from rtp_llm.models_py.distributed.rank_layout import RankLayout
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_a2a_decode import (
    validate_world_ep_topology,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_base import (
    local_expert_config,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_ep_gather_reduce import (
    is_pure_cp,
    mask_to_local_experts,
    pure_cp_group_ranks,
    validate_cp_ep_topology,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.strategy.fp8_fp4 import (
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
    hidden_size=512,
    moe_inter_dim=2048,
    model_type="deepseek_v4",
    allow_collective_fp8_fp4=True,
    **topology,
):
    return Fp8Fp4MoeRuntimeConfig(
        layer_id=0,
        hidden_size=hidden_size,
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
    ):
        registry.register(strategy)
    return registry


class _Sm120Runtime:
    """Patch the runtime probes as seen on an SM120 host with DeepGEMM + FlashInfer."""

    def __enter__(self):
        self._patches = [
            patch(f"{_EXECUTORS}.mega_moe._mega_moe_available", return_value=False),
            patch(
                f"{_EXECUTORS}.mega_moe_se._mega_moe_se_available", return_value=False
            ),
            patch(
                f"{_EXECUTORS}.grouped_fp4._has_fp8_fp4_grouped_kernel",
                return_value=True,
            ),
            patch(f"{_EXECUTORS}.grouped_fp4.is_sm120", return_value=True),
            patch(
                f"{_EXECUTORS}.local_loop._has_local_loop_kernel", return_value=False
            ),
            patch(f"{_EXECUTORS}.fp8_fp4_ep_gather_reduce.is_sm120", return_value=True),
            patch(
                f"{_EXECUTORS}.fp8_fp4_ep_gather_reduce._has_fp8_fp4_grouped_kernel",
                return_value=True,
            ),
            patch(f"{_EXECUTORS}.fp8_fp4_a2a_decode.is_sm120", return_value=True),
            patch(
                f"{_EXECUTORS}.fp8_fp4_a2a_decode.flashinfer_decode_available",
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

    def test_auto_strategy_dispatch_boundaries(self):
        with _Sm120Runtime():
            self.assertIsInstance(
                _registry().get_strategy(_config()), CudaGroupedFp4Strategy
            )
            self.assertIsInstance(
                _registry().get_strategy(_config(strategy="grouped_fp4")),
                CudaGroupedFp4Strategy,
            )
            self.assertIsInstance(
                _registry().get_strategy(
                    _config(
                        ep_size=4, moe_cp_enabled=True, moe_cp_size=4, moe_tp_size=4
                    )
                ),
                CudaFp8Fp4EpGatherReduceStrategy,
            )
            tp2_cfg = _config(attn_tp_size=2)
            self.assertFalse(CudaFp8Fp4EpGatherReduceStrategy().can_handle(tp2_cfg))
            self.assertIsInstance(
                _registry().get_strategy(tp2_cfg), CudaGroupedFp4Strategy
            )
            self.assertFalse(
                CudaFp8Fp4A2aDecodeStrategy().can_handle(_config(ep_size=4))
            )

            for config in (_config(ep_size=4), _config(ep_size=4, attn_tp_size=4)):
                self.assertFalse(CudaFp8Fp4EpGatherReduceStrategy().can_handle(config))
                with self.assertRaises(ValueError):
                    _registry().get_strategy(config)

            for bad in (
                _config(ep_size=4, strategy="fp8_fp4_pure_cp"),
                _config(ep_size=4, attn_tp_size=4, strategy="fp8_fp4_pure_cp"),
            ):
                with self.assertRaises(ValueError):
                    _registry().get_strategy(bad)
            self.assertIsInstance(
                _registry().get_strategy(
                    _config(
                        ep_size=4,
                        moe_cp_enabled=True,
                        moe_cp_size=4,
                        moe_tp_size=4,
                        strategy="fp8_fp4_pure_cp",
                    )
                ),
                CudaFp8Fp4EpGatherReduceStrategy,
            )

    def test_explicit_sm120_decode_and_router_policy(self):
        for is_decode_role in (True, False):
            with self.subTest(is_decode_role=is_decode_role), _Sm120Runtime():
                self.assertIsInstance(
                    _registry().get_strategy(
                        _config(
                            ep_size=4,
                            strategy="fp8_fp4_pure_dp",
                            is_decode_role=is_decode_role,
                        )
                    ),
                    CudaFp8Fp4A2aDecodeStrategy,
                )
        with _Sm120Runtime(), self.assertRaisesRegex(
            ValueError, "MOE_STRATEGY='fp8_fp4_pure_dp'"
        ):
            _registry().get_strategy(
                _config(
                    ep_size=4,
                    strategy="fp8_fp4_pure_dp",
                    moe_cp_enabled=True,
                    moe_cp_size=4,
                    moe_tp_size=4,
                )
            )
        with _Sm120Runtime():
            for inter_dim, ok in ((128, True), (256, True), (192, False)):
                self.assertEqual(
                    CudaFp8Fp4A2aDecodeStrategy().can_handle(
                        _config(
                            ep_size=4,
                            strategy="fp8_fp4_pure_dp",
                            moe_inter_dim=inter_dim,
                        )
                    ),
                    ok,
                )
        with (
            _Sm120Runtime(),
            patch(
                f"{_EXECUTORS}.fp8_fp4_a2a_decode.flashinfer_decode_available",
                return_value=False,
            ),
        ):
            self.assertFalse(
                CudaFp8Fp4A2aDecodeStrategy().can_handle(
                    _config(ep_size=4, strategy="fp8_fp4_pure_dp")
                )
            )
        for strategy in (
            CudaGroupedFp4Strategy(),
            CudaFp8Fp4EpGatherReduceStrategy(),
            CudaFp8Fp4A2aDecodeStrategy(),
        ):
            self.assertEqual(
                strategy.get_attributes().get_router_class().__name__, "Fp8Fp4Router"
            )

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

        for capability in ((9, 0), (12, 0)):
            with self.subTest(capability=capability):
                self.assertIsNotNone(reason_for(capability))
        for capability in [(10, 0), (10, 3), (11, 0), (12, 1), (13, 0)]:
            with self.subTest(capability=capability):
                self.assertIsNone(reason_for(capability))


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
        self.assertEqual(local_ids.tolist(), [[0, -1, 3]])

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

    def test_pure_cp_uses_both_stage_local_tp_groups(self):
        for tp_size in (2, 4):
            world_size = 2 * tp_size
            layout = RankLayout(
                world_size=world_size, pp_size=2, dp_size=1, tp_size=tp_size
            )
            with _Sm120Runtime():
                for rank in range(world_size):
                    with self.subTest(tp_size=tp_size, rank=rank):
                        lane = rank % tp_size
                        config = _config(
                            ep_size=tp_size,
                            ep_rank=lane,
                            world_size=world_size,
                            world_rank=rank,
                            moe_cp_enabled=True,
                            moe_cp_size=tp_size,
                            moe_tp_size=tp_size,
                            moe_tp_rank=lane,
                            moe_rank_layout=layout,
                        )
                        stage_start = (rank // tp_size) * tp_size
                        stage_members = list(range(stage_start, stage_start + tp_size))
                        self.assertEqual(pure_cp_group_ranks(config), stage_members)
                        self.assertEqual(
                            config.local_expert_start, lane * (16 // tp_size)
                        )
                        self.assertIsInstance(
                            _registry().get_strategy(config),
                            CudaFp8Fp4EpGatherReduceStrategy,
                        )
                        group = object()
                        dist = mock.Mock()
                        dist.get_world_size.return_value = world_size
                        dist.get_rank.return_value = rank
                        dist.get_process_group_ranks.return_value = stage_members
                        self.assertEqual(
                            validate_cp_ep_topology(config, dist, group), tp_size
                        )
                        dist.get_process_group_ranks.assert_called_once_with(group)
                        with self.assertRaisesRegex(RuntimeError, "WORLD collective"):
                            validate_world_ep_topology(config, dist, group)

    def test_pure_cp_rejects_mismatched_stage_topology(self):
        pp2_bad = _config(
            ep_size=4,
            ep_rank=2,
            world_size=8,
            world_rank=5,
            moe_cp_enabled=True,
            moe_cp_size=4,
            moe_tp_size=4,
            moe_tp_rank=1,
            moe_rank_layout=RankLayout(world_size=8, pp_size=2, tp_size=4),
        )
        with self.assertRaises(ValueError):
            pure_cp_group_ranks(pp2_bad)
        with _Sm120Runtime():
            self.assertFalse(CudaFp8Fp4EpGatherReduceStrategy().can_handle(pp2_bad))

        dist = mock.Mock()
        dist.get_world_size.return_value = 8
        dist.get_rank.return_value = 5
        dist.get_process_group_ranks.return_value = [0, 1, 2, 3]
        with self.assertRaises(RuntimeError):
            validate_cp_ep_topology(
                _config(
                    ep_size=4,
                    ep_rank=1,
                    world_size=8,
                    world_rank=5,
                    moe_cp_enabled=True,
                    moe_cp_size=4,
                    moe_tp_size=4,
                    moe_tp_rank=1,
                    moe_rank_layout=RankLayout(world_size=8, pp_size=2, tp_size=4),
                ),
                dist,
                object(),
            )

    def test_decode_chunking_respects_single_round_dispatch(self):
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
        executor.single_round_dispatch = True
        self.assertFalse(layer._should_chunk(9))

    def test_sm120_decode_condition_matrix(self):
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_a2a_decode import (
            Fp8Fp4A2aDecodeExecutor,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.utils.condition_checker import (
            ConditionChecker,
        )

        with _Sm120Runtime():
            for label, cfg, expected in (
                (
                    "unaligned_dim",
                    _config(ep_size=4, strategy="fp8_fp4_pure_dp", hidden_size=160),
                    False,
                ),
                (
                    "ep1",
                    _config(ep_size=1, expert_num=4, strategy="fp8_fp4_pure_dp"),
                    False,
                ),
                (
                    "ep2",
                    _config(ep_size=2, expert_num=8, strategy="fp8_fp4_pure_dp"),
                    True,
                ),
                (
                    "ep3",
                    _config(ep_size=3, expert_num=12, strategy="fp8_fp4_pure_dp"),
                    False,
                ),
                (
                    "ep4",
                    _config(ep_size=4, expert_num=16, strategy="fp8_fp4_pure_dp"),
                    True,
                ),
                (
                    "ep8",
                    _config(ep_size=8, expert_num=32, strategy="fp8_fp4_pure_dp"),
                    True,
                ),
                (
                    "ep16",
                    _config(ep_size=16, expert_num=64, strategy="fp8_fp4_pure_dp"),
                    False,
                ),
            ):
                with self.subTest(case=label):
                    checker = ConditionChecker("test")
                    Fp8Fp4A2aDecodeExecutor.check_conditions(checker, cfg)
                    self.assertEqual(checker.all_passed(), expected)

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
                        _config(
                            ep_size=4,
                            moe_cp_enabled=True,
                            moe_cp_size=4,
                            moe_tp_size=4,
                            is_decode_role=False,
                        )
                    ),
                    CudaFp8Fp4EpGatherReduceStrategy,
                )
                self.assertIsInstance(
                    reg.get_strategy(
                        _config(
                            ep_size=4,
                            strategy="fp8_fp4_pure_dp",
                            is_decode_role=True,
                        )
                    ),
                    CudaFp8Fp4A2aDecodeStrategy,
                )
                self.assertIsInstance(
                    reg.get_strategy(_config(ep_size=1)),
                    CudaGroupedFp4Strategy,
                )
        finally:
            FusedMoeFactory.set_registry(saved)

    def test_decode_executor_plan_and_eager_guards(self):
        from rtp_llm.models_py.modules.factory.fused_moe.defs.decode_plan import (
            DecodeMoePlan,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.fp8_fp4_a2a_decode import (
            Fp8Fp4A2aDecodeExecutor,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.utils.condition_checker import (
            ConditionChecker,
        )
        from rtp_llm.ops.compute_ops import DecodeExecutionMode, DecodeExecutionPhase

        module = f"{_EXECUTORS}.fp8_fp4_a2a_decode"

        def make_executor(attn_tp_size=1):
            ex = Fp8Fp4A2aDecodeExecutor.__new__(Fp8Fp4A2aDecodeExecutor)
            torch.nn.Module.__init__(ex)
            ex.cfg = SimpleNamespace(
                attn_tp_size=attn_tp_size, ep_size=4, dim=128, moe_k=2
            )
            ex._validate_group = mock.Mock()
            ex._forward_fixed = mock.Mock(return_value="fixed_out")
            ex._forward_all_to_all = mock.Mock(return_value="eager_out")
            return ex

        x = torch.ones((2, 128), dtype=torch.bfloat16)
        weights = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)
        indices = torch.tensor([[1, 2], [3, 0]], dtype=torch.int64)
        valid_rows = torch.tensor([True, False], dtype=torch.bool)
        graph_plan = DecodeMoePlan(
            DecodeExecutionMode.GRAPH,
            DecodeExecutionPhase.TARGET,
            bucket=2,
            token_width=1,
            valid_rows=valid_rows,
        )
        eager_plan = DecodeMoePlan(
            DecodeExecutionMode.EAGER,
            DecodeExecutionPhase.TARGET,
            bucket=2,
            token_width=1,
            valid_rows=valid_rows,
        )

        # Graph capture / warmup must fail in eager mode before collectives.
        for capturing, warmup in ((True, False), (False, True)):
            with (
                self.subTest(capturing=capturing, warmup=warmup),
                patch(f"{module}.is_sm120", return_value=True),
                patch(f"{module}._stream_is_capturing", return_value=capturing),
                patch(
                    f"{module}.cuda_graph_warmup_forward_enabled", return_value=warmup
                ),
            ):
                ex = make_executor()
                with self.assertRaisesRegex(RuntimeError, "eager execution"):
                    ex.forward(x, weights, indices, plan=eager_plan)
                ex._forward_all_to_all.assert_not_called()

        # Replicated attn_tp_size > 1 is rejected at condition and setup_weights boundaries.
        for bad_tp in (2, 4):
            with self.subTest(attn_tp_size=bad_tp), _Sm120Runtime():
                checker = ConditionChecker("test")
                Fp8Fp4A2aDecodeExecutor.check_conditions(
                    checker,
                    _config(ep_size=4, strategy="fp8_fp4_pure_dp", attn_tp_size=bad_tp),
                )
                self.assertFalse(checker.all_passed())
            with self.subTest(setup_attn_tp_size=bad_tp):
                ex = make_executor(attn_tp_size=bad_tp)
                with self.assertRaisesRegex(RuntimeError, "replicated attention-TP"):
                    ex.setup_weights({})

        # GRAPH dispatches _forward_fixed; EAGER masks invalid rows and calls _forward_all_to_all.
        with patch(f"{module}._stream_is_capturing", return_value=True):
            ex = make_executor()
            self.assertEqual(
                ex.forward(x, weights, indices, plan=graph_plan), "fixed_out"
            )
            ex._forward_fixed.assert_called_once_with(
                x, weights, indices, graph_plan, expert_load=None
            )
            ex._forward_all_to_all.assert_not_called()

        with (
            patch(f"{module}._stream_is_capturing", return_value=False),
            patch(f"{module}.cuda_graph_warmup_forward_enabled", return_value=False),
        ):
            ex = make_executor()
            self.assertEqual(
                ex.forward(x, weights, indices, plan=eager_plan), "eager_out"
            )
            call_x, call_w, call_i = ex._forward_all_to_all.call_args.args
            self.assertIs(call_x, x)
            self.assertEqual(call_w[1].tolist(), [0.0, 0.0])
            self.assertEqual(call_i[1].tolist(), [-1, -1])


if __name__ == "__main__":
    unittest.main()
