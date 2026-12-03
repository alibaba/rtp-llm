# SPDX-License-Identifier: Apache-2.0

import gc
import multiprocessing as mp
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist

from rtp_llm.config.collective_config import CollectiveConfig
from rtp_llm.config.server_config_setup import set_parallelism_config
from rtp_llm.models_py.distributed import all_reduce as all_reduce_module
from rtp_llm.models_py.distributed import collective_torch as collective
from rtp_llm.models_py.distributed import flashinfer_all_reduce as flashinfer_ar_module
from rtp_llm.models_py.distributed.flashinfer_all_reduce import FlashInferAllReduce
from rtp_llm.ops import ParallelismConfig
from rtp_llm.test.utils.port_util import PortManager


def _make_ref(m: int, h: int, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = ((torch.arange(m * h, device="cuda", dtype=torch.float32).reshape(m, h).remainder(251) - 125) / 64).to(torch.bfloat16) * (rank + 1)
    ref = x.clone()
    dist.all_reduce(ref)
    torch.cuda.synchronize()
    return x, ref


def _worker(rank: int, port: int, world_size: int = 2) -> None:
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=torch.device("cuda", rank))
    with mock.patch.object(flashinfer_ar_module, "enabled_by_config", return_value=True):
        comm = FlashInferAllReduce(dist.group.WORLD, torch.device("cuda", rank), single_node=True)
    assert not comm.disabled
    g = None
    try:
        rtol, atol = (0.0, 0.0) if world_size == 2 else (1.6e-2, 1e-2)
        for tokens in (1, 128):
            x, ref = _make_ref(tokens, 5120, rank)
            assert comm.should_use(x)
            torch.testing.assert_close(comm.all_reduce(x), ref, rtol=rtol, atol=atol)
            inp = x.clone()
            assert comm.all_reduce_into(inp, inp).data_ptr() == inp.data_ptr()
            torch.testing.assert_close(inp, ref, rtol=rtol, atol=atol)
        torch.manual_seed(42)
        res, gamma = torch.randn((4, 5120), device="cuda", dtype=torch.bfloat16) * 0.25, torch.randn((5120,), device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
        x_in, ref_sum = _make_ref(4, 5120, rank)
        ref_res = ref_sum.float() + res.float()
        ref_norm = (ref_res * torch.rsqrt(ref_res.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * gamma.float()).to(torch.bfloat16)
        got_norm, got_res = comm.all_reduce_residual_rmsnorm(x_in, res, gamma, 1e-6, norm_out=torch.empty_like(x_in), residual_out=torch.empty_like(x_in))
        torch.cuda.synchronize()
        torch.testing.assert_close(got_res, ref_res.to(torch.bfloat16), rtol=1.6e-2, atol=1.6e-2)
        torch.testing.assert_close(got_norm, ref_norm, rtol=3e-2, atol=3e-2)

        s_in = torch.full((16, 5120), rank + 1, device="cuda", dtype=torch.bfloat16)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            comm.all_reduce_into(s_in, s_in)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            comm.all_reduce_into(s_in, s_in)
        s_in.fill_(2 * (rank + 1))
        dist.barrier()
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(s_in, torch.full_like(s_in, 2 * world_size * (world_size + 1) // 2), rtol=0, atol=0)
        dist.barrier()
    finally:
        g = None
        gc.collect()
        torch.cuda.synchronize()
        comm.destroy()
        dist.barrier()
        dist.destroy_process_group()


def _auto_sm103_worker(rank: int, port: int, world_size: int, dp_size: int = 1) -> None:
    torch.cuda.set_device(rank)
    tp_size = world_size // dp_size
    pc = ParallelismConfig()
    pc.tp_size, pc.tp_rank, pc.dp_size, pc.dp_rank = tp_size, rank % tp_size, dp_size, rank // tp_size
    pc.ep_size, pc.ep_rank, pc.world_size, pc.world_rank, pc.local_rank, pc.local_world_size = world_size, rank, world_size, rank, rank, world_size
    set_parallelism_config(pc)
    collective.init_distributed_environment(pc, SimpleNamespace(nccl_ip="127.0.0.1"), port, collective_config=CollectiveConfig("auto"))
    try:
        assert type(all_reduce_module.get_all_reduce()) is FlashInferAllReduce
        all_reduce_module.prepare_collective_workspaces([SimpleNamespace(hidden_size=5120, compute_dtype=torch.bfloat16)], None)
        eager = torch.full((4, 5120), rank + 1, device="cuda", dtype=torch.bfloat16)
        collective.all_reduce(eager, collective.Group.TP, inplace=True)
        torch.cuda.synchronize()
        rank_sum = sum((rank // tp_size) * tp_size + i + 1 for i in range(tp_size))
        torch.testing.assert_close(eager, torch.full_like(eager, rank_sum), rtol=0, atol=0)
        dist.barrier()
    finally:
        collective.destroy_distributed_environment()


def _p2p_large_prefill_worker(rank: int, port: int, world_size: int = 2) -> None:
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=torch.device("cuda", rank))
    comm = None
    try:
        with mock.patch.object(flashinfer_ar_module, "enabled_by_config", return_value=True):
            comm = FlashInferAllReduce(dist.group.WORLD, torch.device("cuda", rank), single_node=True)
        assert comm.prepare(3072, torch.bfloat16) and comm._p2p_workspace is not None
        assert comm.should_use(torch.empty((8192, 3072), device="cuda", dtype=torch.bfloat16)) is (world_size == 2)
        rtol, atol = (0.0, 0.0) if world_size == 2 else (1.6e-2, 1e-2)
        for m, algo in ((1, 1), (4096, 2), (49152, 0)):
            x, ref = _make_ref(m, 3072, rank)
            out = torch.empty_like(x)
            comm._p2p_workspace.all_reduce_into(x, out, algo=algo)
            torch.cuda.synchronize()
            torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)
        dist.barrier()
    finally:
        if comm is not None:
            comm.destroy()
        torch.cuda.synchronize()
        dist.barrier()
        dist.destroy_process_group()


class FlashInferAllReduceIntegrationTest(unittest.TestCase):
    def _run_mp(self, target_fn, world_size: int, *extra_args) -> None:
        ports, locks = PortManager().get_consecutive_ports(1)
        procs = [mp.get_context("spawn").Process(target=target_fn, args=(r, ports[0], world_size, *extra_args)) for r in range(world_size)]
        try:
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=480)
            self.assertEqual([p.exitcode for p in procs], [0] * world_size)
        finally:
            for lk in locks:
                lk.__exit__(None, None, None)

    def test_tp2_eager_and_graph_replay_match_nccl(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("requires two CUDA GPUs")
        self._run_mp(_worker, 2)

    def test_tp4_eager_and_graph_replay_match_nccl(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
            self.skipTest("requires four CUDA GPUs")
        self._run_mp(_worker, 4)

    def test_sm103_auto_collective_torch_end_to_end(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 3) or torch.cuda.device_count() < 2:
            self.skipTest("requires >=2 NVIDIA SM103 GPUs")
        gpu_count_env = int(os.environ["GPU_COUNT"]) if "GPU_COUNT" in os.environ else 2
        self._run_mp(_auto_sm103_worker, 4 if gpu_count_env >= 4 else 2)

    def test_sm103_auto_tp2_dp2_end_to_end(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 3) or torch.cuda.device_count() < 4:
            self.skipTest("requires 4 NVIDIA SM103 GPUs")
        self._run_mp(_auto_sm103_worker, 4, 2)

    def test_p2p_large_prefill_correctness_and_cuda_graph(self):
        if torch.version.hip is not None or not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 3) or torch.cuda.device_count() < 2:
            self.skipTest("requires >=2 NVIDIA SM103 GPUs")
        gpu_count_env = int(os.environ["GPU_COUNT"]) if "GPU_COUNT" in os.environ else 2
        self._run_mp(_p2p_large_prefill_worker, 4 if gpu_count_env >= 4 else 2)


if __name__ == "__main__":
    unittest.main()
