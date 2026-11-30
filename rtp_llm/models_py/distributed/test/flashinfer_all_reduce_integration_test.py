# SPDX-License-Identifier: Apache-2.0

import gc
import multiprocessing as mp
import os
import time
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


def _measure_graph_us(
    graph: torch.cuda.CUDAGraph, warmup: int = 20, iters: int = 200
) -> float:
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


def _worker(rank: int, port: int, world_size: int = 2) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    # Construct directly (or via enabled_by_config patch) so this worker tests
    # FlashInfer across both H20 (SM90) and B300 (SM103).
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world_size,
        device_id=torch.device("cuda", rank),
    )
    with mock.patch.object(
        flashinfer_ar_module, "enabled_by_config", return_value=True
    ):
        communicator = FlashInferAllReduce(
            dist.group.WORLD, torch.device("cuda", rank), single_node=True
        )
    assert not communicator.disabled

    nccl_graphs: list[torch.cuda.CUDAGraph] = []
    fi_graphs: list[torch.cuda.CUDAGraph] = []
    graph = inplace_graph = g_fi = g_nccl = None
    try:
        # BF16 partial sums across >=4 ranks can differ by 1 ULP from NCCL's
        # reduction tree; TP=2 preserves bitwise BF16 commutativity.
        ar_rtol = 0.0 if world_size == 2 else 1.6e-2
        ar_atol = 0.0 if world_size == 2 else 1e-2
        for tokens in (1, 4, 8, 16, 128):
            base = torch.arange(
                tokens * 5120, device="cuda", dtype=torch.float32
            ).reshape(tokens, 5120)
            input_tensor = ((base.remainder(251) - 125) / 64).to(torch.bfloat16) * (
                rank + 1
            )
            reference = input_tensor.clone()
            dist.all_reduce(reference)
            assert communicator.should_use(input_tensor)

            # 1) Out-of-place all_reduce
            output = communicator.all_reduce(input_tensor)
            torch.cuda.synchronize()
            torch.testing.assert_close(output, reference, rtol=ar_rtol, atol=ar_atol)

            # 2) Zero-staging in-place all_reduce_into(x, x)
            inplace_tensor = input_tensor.clone()
            inplace_ret = communicator.all_reduce_into(inplace_tensor, inplace_tensor)
            torch.cuda.synchronize()
            assert inplace_ret.data_ptr() == inplace_tensor.data_ptr()
            torch.testing.assert_close(
                inplace_tensor, reference, rtol=ar_rtol, atol=ar_atol
            )

        # 3) Fused AllReduce + Residual + RMSNorm parity (M=4, N=5120)
        torch.manual_seed(42)
        residual = torch.randn((4, 5120), device="cuda", dtype=torch.bfloat16) * 0.25
        gamma = torch.randn((5120,), device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
        x_base = torch.arange(4 * 5120, device="cuda", dtype=torch.float32).reshape(
            4, 5120
        )
        x_in = ((x_base.remainder(197) - 98) / 128).to(torch.bfloat16) * (rank + 1)
        ref_sum = x_in.clone()
        dist.all_reduce(ref_sum)
        ref_res_f32 = ref_sum.float() + residual.float()
        ref_rms_f32 = ref_res_f32 * torch.rsqrt(
            ref_res_f32.pow(2).mean(dim=-1, keepdim=True) + 1e-6
        )
        ref_norm = (ref_rms_f32 * gamma.float()).to(torch.bfloat16)

        norm_out = torch.empty_like(x_in)
        res_out = torch.empty_like(x_in)
        got_norm, got_res = communicator.all_reduce_residual_rmsnorm(
            x_in,
            residual,
            gamma,
            1e-6,
            norm_out=norm_out,
            residual_out=res_out,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(
            got_res, ref_res_f32.to(torch.bfloat16), rtol=1.6e-2, atol=1.6e-2
        )
        torch.testing.assert_close(got_norm, ref_norm, rtol=3e-2, atol=3e-2)

        # 4) CUDA Graph capture & replay (both out-of-place and zero-staging in-place)
        rank_sum = world_size * (world_size + 1) // 2
        static_input = torch.full(
            (16, 5120), rank + 1, device="cuda", dtype=torch.bfloat16
        )
        static_inplace = static_input.clone()
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                communicator.all_reduce(static_input)
                communicator.all_reduce_into(static_inplace, static_inplace)
        torch.cuda.current_stream().wait_stream(capture_stream)
        torch.cuda.synchronize()
        dist.barrier()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            graph_output = communicator.all_reduce(static_input)
        fi_graphs.append(graph)

        inplace_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(inplace_graph, stream=capture_stream):
            communicator.all_reduce_into(static_inplace, static_inplace)
        fi_graphs.append(inplace_graph)

        for value in (2, 5, -3, 7, 11):
            static_input.fill_(value * (rank + 1))
            static_inplace.fill_(value * (rank + 1))
            dist.barrier()
            graph.replay()
            inplace_graph.replay()
            torch.cuda.synchronize()
            expected = torch.full_like(graph_output, value * rank_sum)
            torch.testing.assert_close(graph_output, expected, rtol=0, atol=0)
            torch.testing.assert_close(static_inplace, expected, rtol=0, atol=0)

        # 5) Latency comparison (CUDA Graph replay vs NCCL graph replay) for M=1..16, N=5120
        for m in (1, 4, 8, 16):
            buf_fi = torch.ones((m, 5120), device="cuda", dtype=torch.bfloat16)
            buf_nccl = torch.ones((m, 5120), device="cuda", dtype=torch.bfloat16)
            with torch.cuda.stream(capture_stream):
                for _ in range(3):
                    communicator.all_reduce_into(buf_fi, buf_fi)
                    dist.all_reduce(buf_nccl)
            torch.cuda.synchronize()
            dist.barrier()

            g_fi = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_fi, stream=capture_stream):
                communicator.all_reduce_into(buf_fi, buf_fi)
            fi_graphs.append(g_fi)

            g_nccl = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_nccl, stream=capture_stream):
                dist.all_reduce(buf_nccl)
            nccl_graphs.append(g_nccl)

            dist.barrier()
            fi_us = _measure_graph_us(g_fi)
            dist.barrier()
            nccl_us = _measure_graph_us(g_nccl)
            if rank == 0:
                print(
                    f"[FlashInferAR TP={world_size} M={m} N=5120] "
                    f"flashinfer_inplace_us={fi_us:.2f} nccl_us={nccl_us:.2f}",
                    flush=True,
                )
        dist.barrier()
    finally:
        # Release captured CUDA graphs referencing the NCCL communicator before
        # dist.destroy_process_group(); otherwise ncclCommDestroy blocks on
        # live graph handles in PyTorch 2.11 / CUDA 13.
        graph = inplace_graph = g_fi = g_nccl = None
        fi_graphs.clear()
        nccl_graphs.clear()
        gc.collect()
        torch.cuda.synchronize()
        communicator.destroy()
        dist.barrier()
        dist.destroy_process_group()


def _auto_sm103_worker(rank: int, port: int, world_size: int) -> None:
    torch.cuda.set_device(rank)
    pc = ParallelismConfig()
    pc.tp_size = world_size
    pc.tp_rank = rank
    pc.world_size = world_size
    pc.world_rank = rank
    pc.local_rank = rank
    pc.local_world_size = world_size
    set_parallelism_config(pc)

    collective.init_distributed_environment(
        pc,
        SimpleNamespace(nccl_ip="127.0.0.1"),
        port,
        collective_config=CollectiveConfig("auto"),
    )
    try:
        comm = all_reduce_module.get_all_reduce()
        assert isinstance(comm, FlashInferAllReduce)
        assert not comm.disabled
        all_reduce_module.prepare_collective_workspaces(
            [SimpleNamespace(hidden_size=5120, compute_dtype=torch.bfloat16)], None
        )
        assert comm._workspace is not None

        capture_stream = torch.cuda.Stream()
        static_x = torch.full((4, 5120), rank + 1, device="cuda", dtype=torch.bfloat16)
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                collective.all_reduce(static_x, collective.Group.TP, inplace=True)
        torch.cuda.synchronize()
        dist.barrier()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            collective.all_reduce(static_x, collective.Group.TP, inplace=True)

        rank_sum = world_size * (world_size + 1) // 2
        for value in (3, -2, 9):
            static_x.fill_(value * (rank + 1))
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(
                static_x,
                torch.full_like(static_x, value * rank_sum),
                rtol=0,
                atol=0,
            )
        dist.barrier()
    finally:
        collective.destroy_distributed_environment()


class FlashInferAllReduceIntegrationTest(unittest.TestCase):
    def _run_mp(self, target_fn, world_size: int) -> None:
        port_manager = PortManager()
        ports, locks = port_manager.get_consecutive_ports(1)
        processes: list[mp.Process] = []
        exitcodes: list[int | None] = []
        try:
            context = mp.get_context("spawn")
            processes = [
                context.Process(target=target_fn, args=(rank, ports[0], world_size))
                for rank in range(world_size)
            ]
            for process in processes:
                process.start()
            for process in processes:
                # A cold flashinfer trtllm_comm JIT cache costs ~200s (three
                # .cu files compiled under a cross-process FileLock) versus
                # ~20s warm; budget for the cold case.
                process.join(timeout=480)
            grace_deadline = time.monotonic() + 90
            for process in processes:
                if process.is_alive():
                    process.join(timeout=max(0.0, grace_deadline - time.monotonic()))
            exitcodes = [process.exitcode for process in processes]
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
            for process in processes:
                process.join(timeout=5)
            for process in processes:
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)
            for lock in locks:
                lock.__exit__(None, None, None)
        self.assertEqual(exitcodes, [0] * world_size)

    def test_tp2_eager_and_graph_replay_match_nccl(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("requires two CUDA GPUs")
        self._run_mp(_worker, world_size=2)

    def test_tp4_eager_and_graph_replay_match_nccl(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
            self.skipTest("requires four CUDA GPUs")
        self._run_mp(_worker, world_size=4)

    def test_sm103_auto_collective_torch_end_to_end(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (
            10,
            3,
        ):
            self.skipTest("requires NVIDIA SM103 GPU")
        world_size = 4 if torch.cuda.device_count() >= 4 else 2
        if torch.cuda.device_count() < world_size:
            self.skipTest(f"requires {world_size} CUDA GPUs")
        self._run_mp(_auto_sm103_worker, world_size=world_size)


if __name__ == "__main__":
    unittest.main()
