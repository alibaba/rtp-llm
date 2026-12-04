# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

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

    def numel(self):
        return self.shape[0] * self.shape[1]


class _FakeP2pTensor(_FakeTensor):
    def __init__(self, shape=(8, 5120), ptr=0x1000, dtype=torch.bfloat16):
        self.shape = shape
        self._ptr = ptr
        self.dtype = dtype

    def data_ptr(self):
        return self._ptr


def _make_communicator(workspace=None, p2p_workspace=None, world_size=2):
    communicator = flashinfer_ar.FlashInferAllReduce.__new__(
        flashinfer_ar.FlashInferAllReduce
    )
    communicator.group = object()
    communicator.device = torch.device("cuda", 0)
    communicator.world_size = world_size
    communicator.rank = 0
    communicator.disabled = False
    communicator.allow_ipc_capture = False
    communicator._workspace = workspace
    communicator._p2p_workspace = p2p_workspace
    communicator._p2p_init_attempted = p2p_workspace is not None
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

    def test_enabled_by_config_and_ar_patterns(self):
        dev = torch.device("cuda", 0)
        with patch.object(flashinfer_ar.torch.cuda, "is_available", return_value=True), patch.object(
            flashinfer_ar.torch.version, "hip", None
        ):
            with patch.object(flashinfer_ar.torch.cuda, "get_device_capability", return_value=(10, 3)):
                self.assertTrue(flashinfer_ar.enabled_by_config(dev))
            with patch.object(flashinfer_ar.torch.cuda, "get_device_capability", return_value=(9, 0)):
                self.assertFalse(flashinfer_ar.enabled_by_config(dev))
            with patch.object(flashinfer_ar.torch.cuda, "get_device_capability", return_value=(9, 0)):
                self.assertEqual(flashinfer_ar._resolve_max_workspace_bytes(4, dev), 2 * flashinfer_ar._MIB)
            with patch.object(flashinfer_ar.torch.cuda, "get_device_capability", return_value=(10, 3)):
                self.assertEqual(flashinfer_ar._resolve_max_workspace_bytes(2, dev), 12 * flashinfer_ar._MIB)

        ws = object()
        comm = _make_communicator(ws)
        comm._flashinfer_comm.AllReduceFusionPattern.kAllReduce = 0
        comm._flashinfer_comm.AllReduceFusionPattern.kARResidualRMSNorm = 1
        x = torch.empty((4, 5120), dtype=torch.bfloat16)
        comm._flashinfer_comm.allreduce_fusion.return_value = x
        self.assertIs(comm.all_reduce_into(x, x), x)
        res, gamma, n_out, r_out = torch.empty_like(x), torch.empty((5120,), dtype=torch.bfloat16), torch.empty_like(x), torch.empty_like(x)
        comm._flashinfer_comm.allreduce_fusion.return_value = n_out
        self.assertEqual(comm.all_reduce_residual_rmsnorm(x, res, gamma, 1e-6, norm_out=n_out, residual_out=r_out), (n_out, r_out))

    def test_collective_topology_and_auto_sm103_prepare(self):
        for tp in (2, 4):
            pc = ParallelismConfig()
            pc.tp_size = pc.ep_size = pc.world_size = pc.local_world_size = tp
            set_parallelism_config(pc)
            CollectiveConfig("flashinfer").validate_topology(pc)
        for bad in (1, 3):
            pc = ParallelismConfig()
            pc.tp_size = pc.world_size = pc.local_world_size = bad
            set_parallelism_config(pc)
            with self.assertRaisesRegex(ValueError, "TP2/TP4/TP8"):
                CollectiveConfig("flashinfer").validate_topology(pc)

        pc = ParallelismConfig()
        pc.tp_size = pc.ep_size = pc.world_size = pc.local_world_size = 2
        set_parallelism_config(pc)
        fake_comm = MagicMock(disabled=False)
        fake_fi_comm = SimpleNamespace(allreduce_fusion=lambda: None, create_allreduce_fusion_workspace=lambda: None)
        with (
            patch.object(all_reduce_mod.torch.cuda, "is_available", return_value=True),
            patch.object(all_reduce_mod.torch.version, "hip", None),
            patch.object(all_reduce_mod.torch.cuda, "get_device_capability", return_value=(10, 3)),
            patch.object(all_reduce_mod.torch.cuda, "device_count", return_value=2),
            patch.object(all_reduce_mod, "exchange_group_state", side_effect=lambda _g, s, _t: [s, s]),
            patch.object(flashinfer_ar, "FlashInferAllReduce", return_value=fake_comm) as factory,
            patch.dict("sys.modules", {"flashinfer": SimpleNamespace(comm=fake_fi_comm), "flashinfer.comm": fake_fi_comm}),
        ):
            try:
                self.assertIs(all_reduce_mod.init_all_reduce(object(), torch.device("cuda", 0), pc, CollectiveConfig("auto")), fake_comm)
                factory.assert_called_once_with(ANY, torch.device("cuda", 0), single_node=True, force_enable=True)
                all_reduce_mod.prepare_collective_workspaces([SimpleNamespace(hidden_size=5120, compute_dtype=torch.bfloat16)], None)
                fake_comm.prepare_large_prefill.assert_called_once()
            finally:
                all_reduce_mod.destroy_all_reduce()

    def test_cuda_ipc_fallback_and_p2p_routing(self):
        fake_fi_comm = MagicMock()
        fake_fi_comm.create_allreduce_fusion_workspace.side_effect = RuntimeError("SymmDevMem unavailable")
        fake_ws = MagicMock()
        fake_dist = MagicMock()
        fake_dist.get_world_size.return_value, fake_dist.get_rank.return_value = 2, 0
        with (
            patch.object(flashinfer_ar, "dist", fake_dist),
            patch.object(flashinfer_ar, "_is_sm90_device", return_value=False),
            patch.object(flashinfer_ar.FlashInferAllReduce, "_peers_support_p2p", return_value=True),
            patch.object(flashinfer_ar.torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(flashinfer_ar.torch, "tensor", side_effect=lambda v, **_kw: SimpleNamespace(item=lambda: bool(v))),
            patch.object(flashinfer_ar._CudaIpcTRTLLMWorkspace, "create", return_value=fake_ws) as create_ipc,
            patch.dict("sys.modules", {"flashinfer": SimpleNamespace(comm=fake_fi_comm), "flashinfer.comm": fake_fi_comm, "flashinfer.comm.mnnvl": SimpleNamespace(TorchDistBackend=lambda g: g)}),
        ):
            comm = flashinfer_ar.FlashInferAllReduce(object(), torch.device("cuda", 0), single_node=True, force_enable=True)
            self.assertTrue(comm.prepare(3072, torch.bfloat16))
            self.assertEqual(create_ipc.call_args.kwargs["max_num_tokens"], 2048)

        fi_ws = MagicMock()
        fi_ws.is_buffer_size_sufficient.return_value = True
        p2p_ws = MagicMock()
        p2p_ws.all_reduce_into.side_effect = lambda _t, o: o
        comm2 = _make_communicator(fi_ws, p2p_ws, world_size=2)
        comm2._hidden_dim, comm2._max_num_tokens = 3072, 2048
        big = _FakeP2pTensor(shape=(49152, 3072), ptr=0x2000)
        self.assertTrue(comm2.should_use(big))
        self.assertFalse(comm2.should_use(_FakeP2pTensor(shape=(49152, 3072), ptr=0x2004)))
        out = _FakeP2pTensor(shape=(49152, 3072), ptr=0x4000)
        self.assertIs(comm2.all_reduce_into(big, out), out)
        p2p_ws.all_reduce_into.assert_called_once_with(big, out)
        comm4 = _make_communicator(fi_ws, p2p_ws, world_size=4)
        comm4._hidden_dim, comm4._max_num_tokens = 3072, 682
        self.assertFalse(comm4.should_use(_FakeP2pTensor(shape=(8192, 3072), ptr=0x2000)))

    def test_flashinfer_exposes_qwen4_target_reduce_interface(self):
        from rtp_llm.models_py.modules.qwen4_exp import tp_reduce

        communicator = _make_communicator()
        tensor = _FakeTensor()
        self.assertIs(communicator.cpp_small_enabled, False)
        self.assertIs(communicator.should_use_registered_graph_input(tensor), False)

        parallelism = SimpleNamespace(
            role_type="DECODE", tp_size=2, dp_size=1, local_world_size=2
        )
        config = SimpleNamespace(is_mtp=False, hidden_size=2560)
        with patch.object(tp_reduce, "get_all_reduce", return_value=communicator):
            self.assertIsNone(tp_reduce.prepare_target_reduce(config, parallelism))
            with patch.object(
                tp_reduce.collective_torch, "all_reduce", return_value="reduced"
            ) as all_reduce:
                self.assertEqual(
                    tp_reduce.all_reduce_target_graph(tensor, collective.Group.TP),
                    "reduced",
                )
                all_reduce.assert_called_once_with(tensor, collective.Group.TP)

    def test_p2p_workspace_lifecycle_and_failure_cleanup(self):
        fake_ops = MagicMock()
        fake_ops.barrier_buffer_bytes.return_value = 32768
        fake_ops.alloc_ipc_buffer.side_effect = [(1001, torch.arange(64, dtype=torch.uint8)), (1002, torch.arange(64, 128, dtype=torch.uint8))]
        fake_ops.query_max_resident_ctas.return_value = 512
        fake_ops.open_ipc_handle.side_effect = [2001, 2002]
        fake_ops.create_workspace.return_value = 77
        fake_dist = MagicMock()
        fake_dist.is_initialized.return_value = True
        exchanges = iter([[[True, list(range(64)), list(range(64, 128)), 512], [True, list(range(128, 192)), list(range(192, 256)), 256]], [True, True], [True, True]])
        with (
            patch("rtp_llm.ops.ensure_compute_ops_loaded", create=True),
            patch.object(flashinfer_ar.torch.ops, "rtp_p2p_ar", fake_ops, create=True),
            patch.object(flashinfer_ar.torch.cuda, "mem_get_info", return_value=(flashinfer_ar._P2P_MIN_FREE_BYTES + 1024, 10**11)),
            patch.object(flashinfer_ar.torch.cuda, "device", return_value=MagicMock()),
            patch.object(flashinfer_ar.torch.cuda, "synchronize"),
            patch.object(flashinfer_ar.torch.cuda, "is_available", return_value=True),
            patch.object(flashinfer_ar, "dist", fake_dist),
            patch.object(flashinfer_ar, "exchange_group_state", side_effect=lambda *_a, **_kw: next(exchanges)),
        ):
            ws = flashinfer_ar._P2pAllReduceWorkspace.create(group=object(), device=torch.device("cuda", 0), world_size=2, rank=0)
            self.assertEqual(fake_ops.create_workspace.call_args.args[6], 256)
            ws.destroy()
            ws.destroy()
        fake_ops.destroy_workspace.assert_called_once_with(77)
        self.assertEqual(fake_ops.close_ipc_handle.call_count, 2)
        self.assertEqual(fake_ops.free_buffer.call_count, 2)


if __name__ == "__main__":
    unittest.main()
