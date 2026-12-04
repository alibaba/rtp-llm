# SPDX-License-Identifier: Apache-2.0

import gc
import multiprocessing as mp
import os
import unittest
from unittest import mock

import torch
import torch.distributed as dist

from rtp_llm.models_py.distributed import lamport_fused_ar_quant as lamport_mod
from rtp_llm.test.utils.port_util import PortManager


def _ref_rms_norm(x_sum: torch.Tensor, res: torch.Tensor | None, w: torch.Tensor, eps: float, plus_one: bool):
    r = x_sum + res if res is not None else x_sum.clone()
    return (r * torch.rsqrt(r.pow(2).mean(dim=-1, keepdim=True) + eps) * (w.float() + (1.0 if plus_one else 0.0))).to(torch.bfloat16), r.to(torch.bfloat16)


def _dequant_fp8(y_fp8: torch.Tensor, scales: torch.Tensor, ue8m0: bool) -> torch.Tensor:
    m, k = y_fp8.shape
    ng = k // 128
    if ue8m0:
        g_idx = torch.arange(ng, device=scales.device, dtype=torch.int64)
        s_inv = torch.pow(2.0, ((scales.contiguous().to(torch.int64)[:, g_idx // 4] >> ((g_idx % 4) * 8).unsqueeze(0)) & 0xFF).float() - 127.0)
    else:
        s_inv = scales.float()
    return (y_fp8.float().view(m, ng, 128) * s_inv.unsqueeze(-1)).reshape(m, k)


def _run_common_matrix(rank: int, world_size: int, device: torch.device) -> None:
    eps, h = 1e-6, 5120
    for m, has_res, plus_one, ue8m0 in ((1, True, False, False), (16, False, True, True), (65, True, False, True), (0, True, False, False)):
        torch.manual_seed(1100 + m * 17 + rank)
        x = torch.randn((m, h), device=device, dtype=torch.bfloat16) * 0.25
        torch.manual_seed(9100 + m)
        w = torch.randn((h,), device=device, dtype=torch.bfloat16) * 0.3 + 1.0
        res_init = torch.randn((m, h), device=device, dtype=torch.bfloat16) * 0.4 if has_res else None
        y_q, scales, y_bf16, r_out = lamport_mod.lamport_fused_ar_res_norm_quant(x, res_init.clone() if res_init is not None else None, w, eps, True, ue8m0, plus_one)
        torch.cuda.synchronize()
        if m == 0:
            assert y_q.shape == (0, h) and r_out.shape == (0, h) and y_bf16 is not None
            continue
        ref_sum = x.float().clone()
        if world_size > 1:
            dist.all_reduce(ref_sum, op=dist.ReduceOp.SUM)
        ref_y, ref_r = _ref_rms_norm(ref_sum, res_init.float() if res_init is not None else None, w, eps, plus_one)
        torch.testing.assert_close(r_out, ref_r, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(y_bf16, ref_y, rtol=3e-2, atol=3e-2)
        assert torch.nn.functional.cosine_similarity(_dequant_fp8(y_q, scales, ue8m0).reshape(1, -1), ref_y.float().reshape(1, -1)).item() > 0.999

    g_x, g_res, g_w = torch.empty((16, h), device=device, dtype=torch.bfloat16), torch.empty((16, h), device=device, dtype=torch.bfloat16), torch.ones((h,), device=device, dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        lamport_mod.lamport_fused_ar_res_norm_quant(g_x, g_res, g_w, eps, True, False, False)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        lamport_mod.lamport_fused_ar_res_norm_quant(g_x, g_res, g_w, eps, True, False, False)
    g_x.fill_(float(rank + 1))
    g_res.fill_(0.5)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(g_res, torch.full_like(g_res, 0.5 + world_size * (world_size + 1) // 2), rtol=2e-2, atol=2e-2)
    del g
    gc.collect()


def _single_gpu_worker() -> None:
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    try:
        with mock.patch("torch.cuda.get_device_capability", return_value=(8, 9)):
            assert not lamport_mod.lamport_fused_ar_norm_quant_enabled(dev)
            assert not lamport_mod.init_lamport_fused_ar(None, dev, 0, 1, force=False)
        assert lamport_mod.init_lamport_fused_ar(None, dev, 0, 1, max_tokens=128, hidden_dim=8192, force=True)
        _run_common_matrix(0, 1, dev)
    finally:
        lamport_mod.destroy_lamport_fused_ar()
        assert not lamport_mod.lamport_fused_ar_is_ready()


def _tp_worker(rank: int, port: int, world_size: int) -> None:
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=dev)
    try:
        assert lamport_mod.init_lamport_fused_ar(dist.group.WORLD, dev, rank, world_size)
        _run_common_matrix(rank, world_size, dev)
    finally:
        torch.cuda.synchronize()
        lamport_mod.destroy_lamport_fused_ar()
        dist.barrier()
        dist.destroy_process_group()


class LamportFusedArQuantTest(unittest.TestCase):
    def test_single_gpu_logic_and_routing(self):
        if not torch.cuda.is_available():
            self.skipTest("requires a CUDA GPU")
        p = mp.get_context("spawn").Process(target=_single_gpu_worker)
        p.start()
        p.join(timeout=300)
        self.assertEqual(p.exitcode, 0)

    def test_tp4_lamport_fused_ar_quant(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
            self.skipTest("requires four CUDA GPUs")
        ports, locks = PortManager().get_consecutive_ports(1)
        procs = [mp.get_context("spawn").Process(target=_tp_worker, args=(r, ports[0], 4)) for r in range(4)]
        try:
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=300)
            self.assertEqual([p.exitcode for p in procs], [0] * 4)
        finally:
            for lk in locks:
                lk.__exit__(None, None, None)


if __name__ == "__main__":
    unittest.main()
