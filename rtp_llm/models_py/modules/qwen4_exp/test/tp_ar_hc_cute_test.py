# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU correctness, bit-exact parity, CUDA Graph, and perf suite for TpArHcCuteWorkspace."""

from __future__ import annotations

import os
import socket
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ref_inject_norm(
    hyper_x: torch.Tensor,
    reduced_sub: torch.Tensor,
    gates: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    hidden_size: int,
    hc_mult: int,
):
    injection = (reduced_sub.unsqueeze(-2) * gates.unsqueeze(-1)).flatten(-2)
    residual = hyper_x + injection
    out = residual.float().unflatten(-1, (hc_mult, hidden_size))
    out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps)
    normed = (out.flatten(-2) * (1.0 + gamma.float())).to(torch.bfloat16)
    scale = normed.abs().amax().float().view(1) / 448.0
    return residual, normed, scale


def _assert_bit_exact_across_ranks(tensor: torch.Tensor, group, label: str) -> None:
    world = dist.get_world_size(group)
    gathered = [torch.empty_like(tensor) for _ in range(world)]
    dist.all_gather(gathered, tensor, group=group)
    for r in range(1, world):
        if not torch.equal(gathered[0].view(torch.uint8), gathered[r].view(torch.uint8)):
            diff = (gathered[0].float() - gathered[r].float()).abs().max().item()
            raise AssertionError(f"{label}: rank 0 vs rank {r} NOT bit-exact! max_abs_diff={diff}")


def _verify_worker(rank: int, world: int, port: int, hidden: int, hc_mult: int, gpu_ids: list[int]) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dev_idx = gpu_ids[rank]
    torch.cuda.set_device(dev_idx)
    device = torch.device("cuda", dev_idx)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=device)
    group = dist.group.WORLD
    try:
        from rtp_llm.models_py.modules.qwen4_exp.tp_ar_hc_cute import TpArHcCuteWorkspace

        max_rows = 4096 if hidden == 2560 else 512
        max_lamp = 512 if world <= 4 else 256
        ws = TpArHcCuteWorkspace(
            group,
            device,
            hidden_size=hidden,
            hc_mult=hc_mult,
            max_rows=max_rows,
            max_lamport_rows=max_lamp,
            prefer_multicast=True,
            enable_pdl=True,
        )
        try:
            if rank == 0:
                print(
                    f"[INIT] world={world} hidden={hidden} hc_mult={hc_mult} "
                    f"multicast={hex(ws.multicast_ptr)} max_rows={ws.max_rows} "
                    f"max_lamport_rows={ws.max_lamport_rows}",
                    flush=True,
                )
            hc_hidden = hidden * hc_mult
            g_gen = torch.Generator(device=device).manual_seed(20261201)
            gamma = (torch.randn(hc_hidden, generator=g_gen, device=device) * 0.1).bfloat16()
            eps = 1e-6

            modes = ["lamport", "tma_pull", "tma_twoshot"]
            if ws.multicast_ptr != 0:
                modes.append("nvls_twoshot")
            modes.append(None)  # auto-dispatch

            test_rows = (1, 4, 17, 64, 128, 256, 512, 1, 1024, 2048) if hidden == 2560 else (1, 7, 32, 128)
            for mode in modes:
                for rows in test_rows:
                    if mode == "lamport" and rows > ws.max_lamport_rows:
                        continue
                    if rows > ws.max_rows:
                        continue
                    x_gen = torch.Generator(device=device).manual_seed(1000 + rows)
                    hyper_x = torch.randn((rows, hc_hidden), generator=x_gen, device=device, dtype=torch.bfloat16)
                    gates = torch.randn((rows, hc_mult), generator=x_gen, device=device, dtype=torch.bfloat16)

                    r_gen = torch.Generator(device=device).manual_seed(5000 + rows * 10 + rank)
                    local_single = torch.randn((rows, hidden), generator=r_gen, device=device, dtype=torch.bfloat16)
                    local_packed = torch.randn((2 * rows, hidden), generator=r_gen, device=device, dtype=torch.bfloat16)
                    # Inject -0.0 sentinels to verify Lamport sanitization
                    local_single[0, :16] = torch.tensor(-0.0, device=device, dtype=torch.bfloat16)
                    local_packed[0, :16] = torch.tensor(-0.0, device=device, dtype=torch.bfloat16)
                    local_packed[rows, :16] = torch.tensor(-0.0, device=device, dtype=torch.bfloat16)

                    # Canonical FP32 reference sum
                    single_list = [torch.empty_like(local_single) for _ in range(world)]
                    dist.all_gather(single_list, local_single, group=group)
                    if world == 2:
                        ref_single_sub = single_list[0] + single_list[1]
                    else:
                        ref_single_sub = sum(t.float() for t in single_list).to(torch.bfloat16)

                    dual_local = local_packed[:rows] + local_packed[rows:]
                    dual_list = [torch.empty_like(dual_local) for _ in range(world)]
                    dist.all_gather(dual_list, dual_local, group=group)
                    if world == 2:
                        ref_dual_sub = dual_list[0] + dual_list[1]
                    else:
                        ref_dual_sub = sum(t.float() for t in dual_list).to(torch.bfloat16)

                    for packed_dual, local_t, ref_sub in (
                        (False, local_single, ref_single_sub),
                        (True, local_packed, ref_dual_sub),
                    ):
                        ref_res, ref_norm, ref_scale = _ref_inject_norm(
                            hyper_x, ref_sub, gates, gamma, eps, hidden, hc_mult
                        )
                        # Test InjectNorm with collect_amax=True
                        res, norm, scale = ws.inject_norm(
                            hyper_x,
                            local_t,
                            gates,
                            gamma,
                            eps,
                            packed_dual=packed_dual,
                            collect_amax=True,
                            force_mode=mode,
                        )
                        # NVLS uses hardware BF16 reduction in NVSwitch (1-2 BF16 ULP vs FP32 ref);
                        # Lamport and TMA PeerPull reduce in canonical FP32 order.
                        uses_nvls = ws._select_transport(rows, force_mode=mode) == "nvls_twoshot"
                        atol = 0.125 if uses_nvls else 2e-2
                        rtol = 3e-2 if uses_nvls else 2e-2
                        torch.testing.assert_close(res, ref_res, rtol=rtol, atol=atol)
                        torch.testing.assert_close(norm, ref_norm, rtol=rtol, atol=atol)
                        torch.testing.assert_close(scale, ref_scale, rtol=rtol, atol=atol)
                        # Strict cross-rank bit-exactness check
                        _assert_bit_exact_across_ranks(res, group, f"res mode={mode} rows={rows} dual={packed_dual}")
                        _assert_bit_exact_across_ranks(norm, group, f"norm mode={mode} rows={rows} dual={packed_dual}")
                        _assert_bit_exact_across_ranks(scale, group, f"scale mode={mode} rows={rows} dual={packed_dual}")

                        # Test InjectOnly
                        res_only = ws.inject_only(
                            hyper_x, local_t, gates, packed_dual=packed_dual, force_mode=mode
                        )
                        torch.testing.assert_close(res_only, ref_res, rtol=rtol, atol=atol)
                        _assert_bit_exact_across_ranks(
                            res_only, group, f"only mode={mode} rows={rows} dual={packed_dual}"
                        )
                if rank == 0:
                    print(f"  [OK] world={world} hidden={hidden} mode={mode}", flush=True)

            # Test Fused EP-Gather on multi-TP (both int32 and int64 topk_ids)
            if hidden == 2560 and hc_mult == 4:
                num_experts = 64
                num_local = num_experts // world
                global_start = rank * num_local
                top_k = 8
                for ids_dtype in (torch.int32, torch.int64):
                    for rows in (1, 4, 16, 64, 128):
                        x_gen = torch.Generator(device=device).manual_seed(9000 + rows)
                        hyper_x = torch.randn((rows, hc_hidden), generator=x_gen, device=device, dtype=torch.bfloat16)
                        gates = torch.randn((rows, hc_mult), generator=x_gen, device=device, dtype=torch.bfloat16)
                        topk_ids = torch.randint(
                            0, num_experts, (rows, top_k), generator=x_gen, device=device, dtype=ids_dtype
                        )
                        topk_wts = torch.rand((rows, top_k), generator=x_gen, device=device, dtype=torch.float32)

                        r_gen = torch.Generator(device=device).manual_seed(7000 + rows * 10 + rank)
                        down_out = torch.randn((rows * top_k, hidden), generator=r_gen, device=device, dtype=torch.bfloat16)
                        shared_out = torch.randn((rows, hidden), generator=r_gen, device=device, dtype=torch.bfloat16)

                        # Compute local reference EP-gather + shared
                        routed_ref = torch.zeros((rows, hidden), device=device, dtype=torch.float32)
                        mask = (topk_ids >= global_start) & (topk_ids < global_start + num_local)
                        down_3d = down_out.view(rows, top_k, hidden).float()
                        routed_ref = (down_3d * (topk_wts * mask.float()).unsqueeze(-1)).sum(dim=1)
                        local_ref = routed_ref.to(torch.bfloat16) + shared_out

                        ep_list = [torch.empty_like(local_ref) for _ in range(world)]
                        dist.all_gather(ep_list, local_ref, group=group)
                        ref_sub = (
                            (ep_list[0] + ep_list[1])
                            if world == 2
                            else sum(t.float() for t in ep_list).to(torch.bfloat16)
                        )
                        ref_res, ref_norm, ref_scale = _ref_inject_norm(
                            hyper_x, ref_sub, gates, gamma, eps, hidden, hc_mult
                        )

                        res, norm, scale = ws.inject_norm_ep_gather(
                            hyper_x, down_out, shared_out, topk_ids, topk_wts, gates, gamma,
                            global_start, num_local, eps, collect_amax=True,
                        )
                        torch.testing.assert_close(res, ref_res, rtol=2e-2, atol=2e-2)
                        torch.testing.assert_close(norm, ref_norm, rtol=2e-2, atol=2e-2)
                        torch.testing.assert_close(scale, ref_scale, rtol=2e-2, atol=2e-2)
                        _assert_bit_exact_across_ranks(res, group, f"ep_res rows={rows} ids={ids_dtype}")
                        _assert_bit_exact_across_ranks(norm, group, f"ep_norm rows={rows} ids={ids_dtype}")

                        res_only = ws.inject_only_ep_gather(
                            hyper_x, down_out, shared_out, topk_ids, topk_wts, gates, global_start, num_local
                        )
                        torch.testing.assert_close(res_only, ref_res, rtol=2e-2, atol=2e-2)
                        _assert_bit_exact_across_ranks(res_only, group, f"ep_only rows={rows} ids={ids_dtype}")

            # Test CUDA Graph Capture & 20x Consecutive Replay (Lamport, TMA Two-Shot, NVLS)
            cg_cases = [(16, "lamport"), (512, "tma_twoshot" if world > 2 else "tma_pull")]
            if ws.multicast_ptr != 0:
                cg_cases.append((256, "nvls_twoshot"))
            for cg_rows, cg_mode in cg_cases:
                if cg_rows > ws.max_rows or (cg_mode == "lamport" and cg_rows > ws.max_lamport_rows):
                    continue
                gx = torch.randn((cg_rows, hc_hidden), device=device, dtype=torch.bfloat16)
                gs = torch.randn((cg_rows, hidden), device=device, dtype=torch.bfloat16)
                gg = torch.randn((cg_rows, hc_mult), device=device, dtype=torch.bfloat16)
                # Warmup before capture
                _ = ws.inject_norm(gx, gs, gg, gamma, eps, force_mode=cg_mode)
                torch.cuda.synchronize(device)
                dist.barrier(group=group)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out_res, out_norm, out_scale = ws.inject_norm(
                        gx, gs, gg, gamma, eps, collect_amax=True, force_mode=cg_mode
                    )
                for step in range(20):
                    s_gen = torch.Generator(device=device).manual_seed(30000 + step * 100 + rank)
                    gx.copy_(torch.randn((cg_rows, hc_hidden), generator=torch.Generator(device=device).manual_seed(40000 + step), device=device, dtype=torch.bfloat16))
                    gs.copy_(torch.randn((cg_rows, hidden), generator=s_gen, device=device, dtype=torch.bfloat16))
                    gg.copy_(torch.randn((cg_rows, hc_mult), generator=torch.Generator(device=device).manual_seed(41000 + step), device=device, dtype=torch.bfloat16))
                    graph.replay()
                    torch.cuda.synchronize(device)
                    s_list = [torch.empty_like(gs) for _ in range(world)]
                    dist.all_gather(s_list, gs, group=group)
                    ref_sub = (s_list[0] + s_list[1]) if world == 2 else sum(t.float() for t in s_list).to(torch.bfloat16)
                    ref_r, ref_n, ref_sc = _ref_inject_norm(gx, ref_sub, gg, gamma, eps, hidden, hc_mult)
                    cg_atol = 0.125 if cg_mode == "nvls_twoshot" else 2e-2
                    cg_rtol = 3e-2 if cg_mode == "nvls_twoshot" else 2e-2
                    torch.testing.assert_close(out_res, ref_r, rtol=cg_rtol, atol=cg_atol)
                    torch.testing.assert_close(out_norm, ref_n, rtol=cg_rtol, atol=cg_atol)
                    torch.testing.assert_close(out_scale, ref_sc, rtol=cg_rtol, atol=cg_atol)
                    _assert_bit_exact_across_ranks(out_norm, group, f"cg norm mode={cg_mode} step={step}")
                graph.reset()

            # End-to-end Qwen4ExpModel wiring test: prepare_tp2_ar_hc_workspace + defer slots
            # + GatedResidual inject_into_residual + try_inject_grouped_norm (single, packed, ep_gather).
            if hidden == 2560 and hc_mult == 4:
                from types import SimpleNamespace
                from unittest.mock import patch

                from rtp_llm.models_py.distributed import collective_torch
                from rtp_llm.models_py.modules.hybrid.gated_residual import (
                    inject_into_residual,
                )
                from rtp_llm.models_py.modules.qwen4_exp import tp2_ar_hc_fused
                from rtp_llm.models_py.modules.qwen4_exp.moe.compact_fp8_decode import (
                    DeferredEpGather,
                )
                from rtp_llm.models_py.modules.qwen4_exp.tp2_ar_hc_fused import (
                    DeferredTp2Sublayer,
                    _DeferSlot,
                    _attn_tp2_defer_slot,
                    _moe_tp2_defer_slot,
                    prepare_tp2_ar_hc_workspace,
                    try_defer_attn_tp2,
                    try_defer_moe_ep_gather_tp2,
                    try_defer_moe_packed_tp2,
                )

                tp2_ar_hc_fused._WORKSPACES.clear()
                cfg = SimpleNamespace(hc_mult=hc_mult, hidden_size=hidden)
                pc = SimpleNamespace(tp_size=world, dp_size=1, local_world_size=world)
                with (
                    patch.object(collective_torch, "_initialized", True),
                    patch.object(collective_torch, "_get_group", return_value=group),
                ):
                    wired_ws = prepare_tp2_ar_hc_workspace(cfg, pc, device=device)
                try:
                    assert isinstance(wired_ws, TpArHcCuteWorkspace), type(wired_ws)
                    assert wired_ws.backend_name == "cute"
                    assert wired_ws.world_size == world

                    w_rows = 16
                    wx = torch.randn(
                        (w_rows, hc_hidden),
                        generator=torch.Generator(device=device).manual_seed(77001),
                        device=device,
                        dtype=torch.bfloat16,
                    )
                    wg = torch.randn(
                        (w_rows, hc_mult),
                        generator=torch.Generator(device=device).manual_seed(77002),
                        device=device,
                        dtype=torch.bfloat16,
                    )
                    ws_single = torch.randn(
                        (w_rows, hidden),
                        generator=torch.Generator(device=device).manual_seed(77100 + rank),
                        device=device,
                        dtype=torch.bfloat16,
                    )
                    ws_packed = torch.randn(
                        (2 * w_rows, hidden),
                        generator=torch.Generator(device=device).manual_seed(77200 + rank),
                        device=device,
                        dtype=torch.bfloat16,
                    )

                    # Single attention defer -> try_inject_grouped_norm & inject_into_residual
                    tok = _attn_tp2_defer_slot.set(_DeferSlot(wired_ws))
                    try:
                        def_single = try_defer_attn_tp2(ws_single, collective_torch.Group.TP)
                    finally:
                        _attn_tp2_defer_slot.reset(tok)
                    assert isinstance(def_single, DeferredTp2Sublayer)
                    w_res, w_norm, w_sc = wired_ws.try_inject_grouped_norm(
                        wx, def_single, wg, gamma, eps, collect_scale=True
                    )
                    w_only = inject_into_residual(wx, def_single, wg)
                    s_list = [torch.empty_like(ws_single) for _ in range(world)]
                    dist.all_gather(s_list, ws_single, group=group)
                    ref_s = (
                        (s_list[0] + s_list[1])
                        if world == 2
                        else sum(t.float() for t in s_list).to(torch.bfloat16)
                    )
                    ref_r, ref_n, ref_sc = _ref_inject_norm(wx, ref_s, wg, gamma, eps, hidden, hc_mult)
                    torch.testing.assert_close(w_res, ref_r, rtol=2e-2, atol=2e-2)
                    torch.testing.assert_close(w_norm, ref_n, rtol=2e-2, atol=2e-2)
                    torch.testing.assert_close(w_sc, ref_sc, rtol=2e-2, atol=2e-2)
                    torch.testing.assert_close(w_only, ref_r, rtol=2e-2, atol=2e-2)
                    _assert_bit_exact_across_ranks(w_norm, group, "wired single norm")

                    # Packed MoE defer -> try_inject_grouped_norm (collect_scale=False)
                    mtok = _moe_tp2_defer_slot.set(_DeferSlot(wired_ws))
                    try:
                        def_packed = try_defer_moe_packed_tp2(ws_packed)
                    finally:
                        _moe_tp2_defer_slot.reset(mtok)
                    assert isinstance(def_packed, DeferredTp2Sublayer) and def_packed.packed_dual
                    p_res, p_norm, p_sc = wired_ws.try_inject_grouped_norm(
                        wx, def_packed, wg, gamma, eps, collect_scale=False
                    )
                    assert p_sc is None
                    p_loc = ws_packed[:w_rows] + ws_packed[w_rows:]
                    p_list = [torch.empty_like(p_loc) for _ in range(world)]
                    dist.all_gather(p_list, p_loc, group=group)
                    ref_p = (
                        (p_list[0] + p_list[1])
                        if world == 2
                        else sum(t.float() for t in p_list).to(torch.bfloat16)
                    )
                    ref_pr, ref_pn, _ = _ref_inject_norm(wx, ref_p, wg, gamma, eps, hidden, hc_mult)
                    torch.testing.assert_close(p_res, ref_pr, rtol=2e-2, atol=2e-2)
                    torch.testing.assert_close(p_norm, ref_pn, rtol=2e-2, atol=2e-2)
                    _assert_bit_exact_across_ranks(p_norm, group, "wired packed norm")

                    # EP-gather MoE defer -> try_inject_grouped_norm
                    ep_down = torch.randn(
                        (w_rows * 4, hidden),
                        generator=torch.Generator(device=device).manual_seed(77300 + rank),
                        device=device,
                        dtype=torch.bfloat16,
                    )
                    ep_ids = torch.randint(
                        -1,
                        world * 64,
                        (w_rows, 4),
                        generator=torch.Generator(device=device).manual_seed(77350),
                        device=device,
                        dtype=torch.int32,
                    )
                    ep_wts = torch.softmax(
                        torch.randn(
                            (w_rows, 4),
                            generator=torch.Generator(device=device).manual_seed(77360),
                            device=device,
                            dtype=torch.float32,
                        ),
                        dim=-1,
                    )
                    eg = DeferredEpGather(
                        down_out=ep_down,
                        topk_ids=ep_ids,
                        topk_weights=ep_wts,
                        global_start=rank * 64,
                        num_local=64,
                    )
                    etok = _moe_tp2_defer_slot.set(_DeferSlot(wired_ws, allow_single=False))
                    try:
                        def_ep = try_defer_moe_ep_gather_tp2(eg, ws_single)
                    finally:
                        _moe_tp2_defer_slot.reset(etok)
                    assert isinstance(def_ep, DeferredTp2Sublayer) and def_ep.ep_gather is eg
                    ep_res, ep_norm, ep_sc = wired_ws.try_inject_grouped_norm(
                        wx, def_ep, wg, gamma, eps, collect_scale=True
                    )
                    assert ep_sc is not None
                    _assert_bit_exact_across_ranks(ep_norm, group, "wired ep_gather norm")
                finally:
                    tp2_ar_hc_fused._WORKSPACES.clear()
                    if wired_ws is not None:
                        wired_ws.close()

            if rank == 0:
                print(
                    f"[PASS] world={world} hidden={hidden} hc_mult={hc_mult} ALL correctness + bit-exact + CUDA Graph passed!",
                    flush=True,
                )
        finally:
            ws.close()
    except BaseException:
        import traceback

        traceback.print_exc()
        os._exit(1)
    finally:
        dist.destroy_process_group()


class TpArHcCuteTest(unittest.TestCase):
    def _run_world(self, world: int, hidden: int = 2560, hc_mult: int = 4):
        gpu_ids = [int(x) for x in os.environ.get("TP_AR_HC_GPU_IDS", "").split(",") if x.strip()]
        if not gpu_ids:
            gpu_ids = list(range(torch.cuda.device_count()))
        if len(gpu_ids) < world or torch.cuda.get_device_capability(gpu_ids[0]) != (9, 0):
            self.skipTest(f"Requires {world} SM90 GPUs (available: {gpu_ids})")
        port = _free_port()
        mp.spawn(_verify_worker, args=(world, port, hidden, hc_mult, gpu_ids[:world]), nprocs=world, join=True)

    def test_tp2_qwen4_geometry(self):
        self._run_world(2, hidden=2560, hc_mult=4)

    def test_tp4_qwen4_geometry(self):
        self._run_world(4, hidden=2560, hc_mult=4)

    def test_tp4_generic_geometry(self):
        self._run_world(4, hidden=1024, hc_mult=2)


if __name__ == "__main__":
    unittest.main()
