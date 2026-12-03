# SPDX-License-Identifier: Apache-2.0

import gc
import multiprocessing as mp
import os
import time
import unittest
from unittest import mock

import torch
import torch.distributed as dist

from rtp_llm.models_py.distributed import nvlink_fused_ar
from rtp_llm.models_py.modules.hybrid import gdn_prefill_sp
from rtp_llm.test.utils.port_util import PortManager


def _triton_helper_single_gpu_worker() -> None:
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    m, h = 65, 5120
    m_pad = gdn_prefill_sp._sp_padded_rows(m, 4)
    src = torch.randn((m, h), device=dev, dtype=torch.bfloat16)
    dst = torch.full((m_pad, h), -1.0, device=dev, dtype=torch.bfloat16)
    gdn_prefill_sp._fast_pad_bf16(src, dst, m, m_pad, h)
    torch.cuda.synchronize()
    assert torch.equal(dst[:m], src) and torch.all(dst[m:] == 0)

    ng, m_aligned = h // 128, ((m + 3) // 4) * 4
    s_view = torch.randn((ng, m_aligned), device=dev, dtype=torch.float32)[:, :m].t()
    s_row = gdn_prefill_sp._fast_col2row_scales(s_view, torch.empty((m, ng), device=dev, dtype=torch.float32))
    s_col = gdn_prefill_sp._finalize_sp_scales(s_row, m, m_aligned, ng, dev)
    torch.cuda.synchronize()
    assert s_col.stride() == (1, m_aligned) and torch.equal(s_col, s_row)

    ba_full = torch.randn((305, 4 * 24), device=dev, dtype=torch.bfloat16)
    assert torch.equal(gdn_prefill_sp._extract_sp_ba_local(ba_full, 199, 1, 24, dev), ba_full[:199, 24:48].contiguous())


def _nvlink_worker(rank: int, port: int, world_size: int) -> None:
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=dev)
    g = None
    try:
        assert nvlink_fused_ar.init_nvlink_fused_ar(dist.group.WORLD, dev, rank, world_size, force=True)
        assert nvlink_fused_ar.nvlink_ar_is_ready()
        for b in (1, 64):
            local = torch.empty((2, b), device=dev, dtype=torch.int32)
            local[0].copy_(torch.arange(b, device=dev, dtype=torch.int32) * 10 + rank)
            local[1].copy_(torch.arange(b, device=dev, dtype=torch.int32) + rank * 100000)
            ref = torch.empty((world_size, 2, b), device=dev, dtype=torch.int32)
            dist.all_gather_into_tensor(ref, local)
            got = nvlink_fused_ar.try_nvlink_argmax_allgather(local, None, world_size)
            torch.cuda.synchronize()
            torch.testing.assert_close(got, ref.view(world_size * 2, b), rtol=0, atol=0)

        g_in = torch.empty((2, 32), device=dev, dtype=torch.int32)
        g_out = torch.empty((world_size * 2, 32), device=dev, dtype=torch.int32)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            nvlink_fused_ar.try_nvlink_argmax_allgather(g_in, g_out, world_size)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            nvlink_fused_ar.try_nvlink_argmax_allgather(g_in, g_out, world_size)
        g_in[0].fill_(7 + rank * 10)
        g_in[1].fill_(100 + rank)
        g.replay()
        torch.cuda.synchronize()
        for p in range(world_size):
            assert torch.all(g_out[p * 2] == 7 + p * 10) and torch.all(g_out[p * 2 + 1] == 100 + p)
    finally:
        g = None
        gc.collect()
        torch.cuda.synchronize()
        nvlink_fused_ar.destroy_nvlink_fused_ar()
        dist.barrier()
        dist.destroy_process_group()


class NvlinkFusedArUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self._prev_active_tp = nvlink_fused_ar._ACTIVE_TP_SIZE

    def tearDown(self) -> None:
        nvlink_fused_ar._ACTIVE_TP_SIZE = self._prev_active_tp

    def test_init_consensus_failure_and_gates(self) -> None:
        nvlink_fused_ar._ACTIVE_TP_SIZE = 4
        fake_ops = mock.MagicMock()
        fake_ops.nvlink_ar_create_handle.return_value = torch.zeros(16, dtype=torch.uint8)
        fake_ops.nvlink_ar_connect_peers.return_value = True
        with (
            mock.patch.object(nvlink_fused_ar.torch.cuda, "is_available", return_value=True),
            mock.patch.object(nvlink_fused_ar.torch.cuda, "current_device", return_value=0),
            mock.patch.object(nvlink_fused_ar.dist, "is_initialized", return_value=True),
            mock.patch.object(nvlink_fused_ar, "_is_sm90_plus_device", return_value=True),
            mock.patch.object(nvlink_fused_ar, "_get_compute_ops", return_value=fake_ops),
            mock.patch.object(nvlink_fused_ar.dist, "all_gather_into_tensor"),
            mock.patch.object(nvlink_fused_ar.dist, "all_reduce", side_effect=lambda f, op=None, group=None: f.zero_()),
        ):
            self.assertFalse(nvlink_fused_ar.init_nvlink_fused_ar(object(), torch.device("cpu"), 0, 4, force=True))
        self.assertEqual(nvlink_fused_ar._ACTIVE_TP_SIZE, 0)
        fake_ops.nvlink_ar_destroy.assert_called_once()
        with mock.patch.object(nvlink_fused_ar, "_is_sm90_plus_device", return_value=False):
            self.assertFalse(nvlink_fused_ar.init_nvlink_fused_ar(object(), torch.device("cpu"), 0, 4, force=False))
        fake_fail_ops = mock.MagicMock()
        fake_fail_ops.nvlink_ar_create_handle.side_effect = RuntimeError("ipc unavailable")
        with (
            mock.patch.object(nvlink_fused_ar.torch.cuda, "is_available", return_value=True),
            mock.patch.object(nvlink_fused_ar.torch.cuda, "current_device", return_value=0),
            mock.patch.object(nvlink_fused_ar.dist, "is_initialized", return_value=True),
            mock.patch.object(nvlink_fused_ar, "_is_sm90_plus_device", return_value=True),
            mock.patch.object(nvlink_fused_ar, "_get_compute_ops", return_value=fake_fail_ops),
            mock.patch.object(nvlink_fused_ar.dist, "all_gather_into_tensor") as mock_gather,
            mock.patch.object(nvlink_fused_ar.dist, "all_reduce"),
        ):
            self.assertFalse(nvlink_fused_ar.init_nvlink_fused_ar(object(), torch.device("cpu"), 0, 4, force=True))
            mock_gather.assert_not_called()
        fake_fail_ops.nvlink_ar_destroy.assert_called_once()
        self.assertFalse(nvlink_fused_ar.init_nvlink_fused_ar(object(), torch.device("cpu"), 0, 3, force=True))
        self.assertFalse(nvlink_fused_ar.init_nvlink_fused_ar(None, torch.device("cpu"), 0, 4, force=True))


class NvlinkFusedArIntegrationTest(unittest.TestCase):
    def _run_mp(self, target_fn, world_size: int) -> None:
        ports, locks = PortManager().get_consecutive_ports(1)
        procs: list[mp.Process] = []
        try:
            procs = [mp.get_context("spawn").Process(target=target_fn, args=(r, ports[0], world_size)) for r in range(world_size)]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=300)
            exitcodes = [p.exitcode for p in procs]
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5)
            for lk in locks:
                lk.__exit__(None, None, None)
        self.assertEqual(exitcodes, [0] * world_size)

    def test_sp_triton_helpers_single_gpu(self):
        if not torch.cuda.is_available():
            self.skipTest("requires a CUDA GPU")
        p = mp.get_context("spawn").Process(target=_triton_helper_single_gpu_worker)
        p.start()
        p.join(timeout=120)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
        self.assertEqual(p.exitcode, 0)

    def test_tp2_nvlink_fused_ar_and_argmax(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("requires two CUDA GPUs")
        self._run_mp(_nvlink_worker, 2)

    def test_tp4_nvlink_fused_ar_and_argmax(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
            self.skipTest("requires four CUDA GPUs")
        self._run_mp(_nvlink_worker, 4)


if __name__ == "__main__":
    unittest.main()
