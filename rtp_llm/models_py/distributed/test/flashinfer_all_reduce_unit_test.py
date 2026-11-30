# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from rtp_llm.config.collective_config import CollectiveConfig
from rtp_llm.config.server_config_setup import set_parallelism_config
from rtp_llm.models_py.distributed import all_reduce as all_reduce_mod
from rtp_llm.models_py.distributed import collective_torch as collective
from rtp_llm.models_py.distributed import flashinfer_all_reduce as flashinfer_ar
from rtp_llm.ops import ParallelismConfig


class _FakeTensor:
    is_cuda = True
    dtype = torch.bfloat16
    shape = (8, 5120)

    def dim(self):
        return 2

    def is_contiguous(self):
        return True

    def element_size(self):
        return 2


def _make_communicator(workspace=None):
    communicator = flashinfer_ar.FlashInferAllReduce.__new__(
        flashinfer_ar.FlashInferAllReduce
    )
    communicator.group = object()
    communicator.device = torch.device("cuda", 0)
    communicator.world_size = 2
    communicator.rank = 0
    communicator.disabled = False
    communicator.allow_ipc_capture = False
    communicator._workspace = workspace
    communicator._hidden_dim = 5120
    communicator._dtype = torch.bfloat16
    communicator._max_num_tokens = 6553
    communicator._flashinfer_comm = MagicMock()
    return communicator


class FlashInferAllReduceUnitTest(unittest.TestCase):
    def tearDown(self):
        flashinfer_ar.destroy_flashinfer_allreduce()

    def test_custom_ar_is_pinned_disabled(self):
        self.assertFalse(flashinfer_ar.enabled_by_config())

    def test_collective_init_keeps_generic_flashinfer_disabled(self):
        communicator_module = MagicMock()
        communicator_module.get_canonical_p2p.return_value = None
        group = object()
        config = SimpleNamespace(
            tp_size=2,
            tp_rank=0,
            dp_size=1,
            pp_size=1,
            world_size=2,
            world_rank=0,
            local_rank=0,
            local_world_size=2,
        )

        with (
            patch.object(
                collective, "_get_all_reduce_module", return_value=communicator_module
            ),
            patch.object(collective, "_get_group", return_value=group),
        ):
            collective._init_all_reduce(config, CollectiveConfig())

        communicator_module.init_all_reduce.assert_called_once_with(
            group,
            torch.device("cuda", 0),
            config,
            CollectiveConfig(),
        )

    def test_shape_and_dtype_eligibility(self):
        workspace = MagicMock()
        workspace.is_buffer_size_sufficient.return_value = True
        communicator = _make_communicator(workspace)
        tensor = _FakeTensor()

        self.assertTrue(communicator.should_use(tensor))
        workspace.is_buffer_size_sufficient.assert_called_once_with(
            2, 8, 5120, torch.bfloat16
        )

        tensor.dtype = torch.float32
        self.assertFalse(communicator.should_use(tensor))

    def test_oversized_prefill_falls_back_before_flashinfer_validation(self):
        workspace = MagicMock()
        communicator = _make_communicator(workspace)
        tensor = _FakeTensor()
        tensor.shape = (communicator._max_num_tokens + 1, 5120)

        self.assertFalse(communicator.should_use(tensor))
        workspace.is_buffer_size_sufficient.assert_not_called()

    def test_capture_never_silently_selects_nccl_before_warmup(self):
        communicator = _make_communicator()
        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "before CUDA graph capture"):
                communicator.should_use(_FakeTensor())

    def test_all_reduce_uses_safe_flashinfer_replay_contract(self):
        workspace = object()
        communicator = _make_communicator(workspace)
        communicator._flashinfer_comm.AllReduceFusionPattern.kAllReduce = 17
        output = object()
        communicator._flashinfer_comm.allreduce_fusion.return_value = output
        tensor = object()

        self.assertIs(communicator.all_reduce(tensor), output)
        communicator._flashinfer_comm.allreduce_fusion.assert_called_once_with(
            input=tensor,
            workspace=workspace,
            pattern=17,
            launch_with_pdl=True,
            trigger_completion_at_end=True,
        )

    def test_collective_default_preserves_inplace_contract(self):
        tensor = torch.ones((2, 4))
        fast_path = MagicMock()
        fast_path.should_use.return_value = True
        reduced = torch.full_like(tensor, 2)
        fast_path.all_reduce_into.side_effect = lambda source, target: target.copy_(
            reduced
        )
        module = SimpleNamespace(get_all_reduce=lambda: fast_path)

        with patch.object(collective, "_get_all_reduce_module", return_value=module):
            result = collective.all_reduce(tensor, collective.Group.TP)
        self.assertIs(result, tensor)
        torch.testing.assert_close(tensor, reduced)
        fast_path.should_use.assert_called_once_with(tensor)
        fast_path.all_reduce_into.assert_called_once_with(tensor, tensor)

    def test_collective_supports_explicit_out_of_place(self):
        tensor = torch.ones((2, 4))
        original = tensor.clone()
        fast_path = MagicMock()
        fast_path.should_use.return_value = True
        reduced = torch.full_like(tensor, 2)
        fast_path.all_reduce.return_value = reduced
        module = SimpleNamespace(get_all_reduce=lambda: fast_path)

        with patch.object(collective, "_get_all_reduce_module", return_value=module):
            result = collective.all_reduce(tensor, collective.Group.TP, inplace=False)
        self.assertIs(result, reduced)
        torch.testing.assert_close(tensor, original)

    def test_collective_preserves_inplace_contract(self):
        tensor = torch.ones((2, 4))
        fast_path = MagicMock()
        fast_path.should_use.return_value = True
        fast_path.all_reduce_into.side_effect = lambda source, target: target.fill_(2)
        module = SimpleNamespace(get_all_reduce=lambda: fast_path)

        with patch.object(collective, "_get_all_reduce_module", return_value=module):
            result = collective.all_reduce(tensor, collective.Group.TP, inplace=True)
        self.assertIs(result, tensor)
        torch.testing.assert_close(tensor, torch.full_like(tensor, 2))

    def test_destroy_is_idempotent(self):
        workspace = MagicMock()
        communicator = _make_communicator(workspace)
        communicator.destroy()
        communicator.destroy()
        workspace.destroy.assert_called_once_with()

    def test_enabled_by_config_detects_sm103_device(self):
        dev = torch.device("cuda", 0)
        with (
            patch.object(flashinfer_ar.torch.cuda, "is_available", return_value=True),
            patch.object(flashinfer_ar.torch.version, "hip", None),
        ):
            with patch.object(
                flashinfer_ar.torch.cuda,
                "get_device_capability",
                return_value=(10, 3),
            ):
                self.assertTrue(flashinfer_ar.enabled_by_config(dev))
            for cc in ((12, 0), (9, 0), (8, 9)):
                with patch.object(
                    flashinfer_ar.torch.cuda,
                    "get_device_capability",
                    return_value=cc,
                ):
                    self.assertFalse(flashinfer_ar.enabled_by_config(dev))

    def test_all_reduce_into_passes_explicit_output_for_inplace(self):
        workspace = object()
        communicator = _make_communicator(workspace)
        communicator._flashinfer_comm.AllReduceFusionPattern.kAllReduce = 0
        tensor = torch.empty((4, 5120), dtype=torch.bfloat16)
        communicator._flashinfer_comm.allreduce_fusion.return_value = tensor

        self.assertIs(communicator.all_reduce_into(tensor, tensor), tensor)
        communicator._flashinfer_comm.allreduce_fusion.assert_called_once_with(
            input=tensor,
            output=tensor,
            workspace=workspace,
            pattern=0,
            launch_with_pdl=True,
            trigger_completion_at_end=True,
        )

    def test_all_reduce_residual_rmsnorm_uses_fused_pattern(self):
        workspace = object()
        communicator = _make_communicator(workspace)
        communicator._flashinfer_comm.AllReduceFusionPattern.kARResidualRMSNorm = 1
        x = torch.empty((4, 5120), dtype=torch.bfloat16)
        res = torch.empty_like(x)
        gamma = torch.empty((5120,), dtype=torch.bfloat16)
        norm_out = torch.empty_like(x)
        res_out = torch.empty_like(x)
        communicator._flashinfer_comm.allreduce_fusion.return_value = norm_out

        got_norm, got_res = communicator.all_reduce_residual_rmsnorm(
            x,
            res,
            gamma,
            1e-6,
            norm_out=norm_out,
            residual_out=res_out,
        )
        self.assertIs(got_norm, norm_out)
        self.assertIs(got_res, res_out)
        communicator._flashinfer_comm.allreduce_fusion.assert_called_once_with(
            input=x,
            workspace=workspace,
            pattern=1,
            launch_with_pdl=True,
            trigger_completion_at_end=True,
            output=norm_out,
            residual_in=res,
            residual_out=res_out,
            norm_out=norm_out,
            rms_gamma=gamma,
            rms_eps=1e-6,
        )

    def test_collective_config_validates_flashinfer_topology(self):
        for tp in (2, 4, 8):
            pc = ParallelismConfig()
            pc.tp_size = pc.ep_size = pc.world_size = pc.local_world_size = tp
            set_parallelism_config(pc)
            CollectiveConfig("flashinfer").validate_topology(pc)

        pc_dp = ParallelismConfig()
        pc_dp.tp_size = 4
        pc_dp.dp_size = 2
        pc_dp.ep_size = pc_dp.world_size = pc_dp.local_world_size = 8
        set_parallelism_config(pc_dp)
        CollectiveConfig("flashinfer").validate_topology(pc_dp)

        for bad_tp in (1, 3):
            pc = ParallelismConfig()
            pc.tp_size = pc.world_size = pc.local_world_size = bad_tp
            set_parallelism_config(pc)
            with self.assertRaisesRegex(ValueError, "TP2/TP4/TP8"):
                CollectiveConfig("flashinfer").validate_topology(pc)

        pc_straddle = ParallelismConfig()
        pc_straddle.tp_size = 4
        pc_straddle.dp_size = 2
        pc_straddle.ep_size = pc_straddle.world_size = 8
        pc_straddle.local_world_size = 6
        set_parallelism_config(pc_straddle)
        with self.assertRaisesRegex(ValueError, "TP2/TP4/TP8"):
            CollectiveConfig("flashinfer").validate_topology(pc_straddle)

    def test_auto_selects_flashinfer_on_sm103_and_prepares_workspace(self):
        for tp_size in (2, 4):
            with self.subTest(tp_size=tp_size):
                pc = ParallelismConfig()
                pc.tp_size = pc.ep_size = pc.world_size = pc.local_world_size = tp_size
                set_parallelism_config(pc)
                group = object()
                dev = torch.device("cuda", 0)
                fake_comm = MagicMock()
                fake_comm.disabled = False

                fake_fi_comm = SimpleNamespace(
                    allreduce_fusion=lambda: None,
                    create_allreduce_fusion_workspace=lambda: None,
                )
                fake_fi = SimpleNamespace(comm=fake_fi_comm)
                with (
                    patch.object(
                        all_reduce_mod.torch.cuda, "is_available", return_value=True
                    ),
                    patch.object(all_reduce_mod.torch.version, "hip", None),
                    patch.object(
                        all_reduce_mod.torch.cuda,
                        "get_device_capability",
                        return_value=(10, 3),
                    ),
                    patch.object(
                        all_reduce_mod.torch.cuda,
                        "device_count",
                        return_value=tp_size,
                    ),
                    patch.object(
                        all_reduce_mod,
                        "exchange_group_state",
                        side_effect=lambda _g, state, _t: [state] * tp_size,
                    ),
                    patch.object(
                        flashinfer_ar, "FlashInferAllReduce", return_value=fake_comm
                    ) as factory,
                    patch.dict(
                        "sys.modules",
                        {"flashinfer": fake_fi, "flashinfer.comm": fake_fi_comm},
                    ),
                ):
                    try:
                        comm = all_reduce_mod.init_all_reduce(
                            group, dev, pc, CollectiveConfig("auto")
                        )
                        self.assertIs(comm, fake_comm)
                        factory.assert_called_once_with(
                            group, dev, single_node=True, force_enable=True
                        )
                        all_reduce_mod.prepare_collective_workspaces(
                            [
                                SimpleNamespace(
                                    hidden_size=5120, compute_dtype=torch.bfloat16
                                )
                            ],
                            None,
                        )
                        fake_comm.prepare_large_prefill.assert_called_once()
                    finally:
                        all_reduce_mod.destroy_all_reduce()

    def test_resolve_max_workspace_bytes_sm90_and_sm103_defaults(self):
        dev = torch.device("cuda", 0)
        with (
            patch.object(flashinfer_ar.torch.cuda, "is_available", return_value=True),
            patch.object(flashinfer_ar.torch.version, "hip", None),
        ):
            with patch.object(
                flashinfer_ar.torch.cuda,
                "get_device_capability",
                return_value=(9, 0),
            ):
                self.assertEqual(
                    flashinfer_ar._resolve_max_workspace_bytes(4, dev),
                    2 * flashinfer_ar._MIB,
                )
                self.assertEqual(
                    flashinfer_ar._resolve_max_workspace_bytes(2, dev),
                    8 * flashinfer_ar._MIB,
                )
            with patch.object(
                flashinfer_ar.torch.cuda,
                "get_device_capability",
                return_value=(10, 3),
            ):
                self.assertEqual(
                    flashinfer_ar._resolve_max_workspace_bytes(4, dev),
                    8 * flashinfer_ar._MIB,
                )


if __name__ == "__main__":
    unittest.main()
