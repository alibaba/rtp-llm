"""EP wrapper initialization contracts with native communication mocked."""

from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

import torch.distributed as dist

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models_py.distributed import collective_torch as ct
from rtp_llm.models_py.distributed.deepep_wrapper import (
    DeepEPMode,
    DeepEPWrapper,
    init_deepep_wrapper,
)
from rtp_llm.models_py.distributed.moriep_wrapper import (
    MoriEPWrapper,
    init_moriep_wrapper,
)
from rtp_llm.ops import MoeConfig, ParallelismConfig


class DeepEPGroupTest(TestCase):
    def setUp(self):
        DeepEPWrapper.reset()
        self.addCleanup(DeepEPWrapper.reset)
        self.model = ModelConfig()
        self.model.hidden_size = 1024
        self.model.expert_num = 16
        self.model.moe_k = 2
        self.parallel = ParallelismConfig()
        self.parallel.pp_size = 1
        self.parallel.tp_size = 1
        self.parallel.dp_size = 2
        self.parallel.ep_size = 2
        self.parallel.world_size = 2
        self.parallel.local_world_size = 2
        self.moe = MoeConfig()
        self.moe.use_deepep_low_latency = False
        self.engine = SimpleNamespace(
            hw_kernel_config=None,
            parallelism_config=self.parallel,
            moe_config=self.moe,
        )

    def test_non_pp_init_uses_world_without_rtp_registry(self):
        world = object()
        with (
            patch.object(dist, "is_initialized", return_value=True),
            patch.object(dist, "group", SimpleNamespace(WORLD=world)),
            patch.object(DeepEPWrapper, "supported", return_value=True),
            patch.object(
                ct, "_get_group", side_effect=RuntimeError("no registry")
            ) as lookup,
            patch.object(
                DeepEPWrapper,
                "_init_deepep_buffer",
                return_value=(DeepEPMode.NORMAL, object()),
            ) as init_buffer,
        ):
            init_deepep_wrapper(self.engine, self.model)
            init_buffer.assert_called_once_with(world)
            lookup.assert_not_called()

    def test_ep_wrappers_size_buffers_before_weight_loading(self):
        self.model.expert_num = 384
        self.parallel.world_size = 28
        self.parallel.dp_size = 28
        self.parallel.ep_size = 28
        self.parallel.local_world_size = 4
        for replicas, total, per_rank in ((0, 392, 14), (64, 448, 16)):
            with self.subTest(replicas=replicas):
                self.model.eplb_config.redundant_expert = replicas
                with (
                    patch.object(DeepEPWrapper, "supported", return_value=True),
                    patch.object(DeepEPWrapper, "create") as create_deepep,
                    patch.object(dist, "is_initialized", return_value=True),
                    patch.object(dist, "group", SimpleNamespace(WORLD=object())),
                    patch("torch._C._distributed_c10d._register_process_group"),
                    patch.dict("sys.modules", {"mori": Mock()}),
                    patch.object(MoriEPWrapper, "_create") as create_moriep,
                ):
                    init_deepep_wrapper(self.engine, self.model)
                    init_moriep_wrapper(self.engine, self.model)
                self.assertEqual(create_deepep.call_args.args[0].expert_num, total)
                self.assertEqual(
                    create_moriep.call_args.args[0].num_experts_per_rank, per_rank
                )

    def test_pp_init_uses_stage_group(self):
        self.parallel.pp_size = 2
        self.parallel.world_size = 4
        stage = object()
        with (
            patch.object(dist, "is_initialized", return_value=True),
            patch.object(DeepEPWrapper, "supported", return_value=True),
            patch.object(ct, "_get_group", return_value=stage) as lookup,
            patch.object(
                DeepEPWrapper,
                "_init_deepep_buffer",
                return_value=(DeepEPMode.NORMAL, object()),
            ) as init_buffer,
        ):
            init_deepep_wrapper(self.engine, self.model)
            lookup.assert_called_once_with(ct.Group.STAGE)
            init_buffer.assert_called_once_with(stage)


if __name__ == "__main__":
    main()
