# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU correctness, CUDA Graph replay, and benchmark suite for NvlinkCommunicator."""

from __future__ import annotations

import argparse
import os
import socket
import sys
import unittest
from typing import Tuple

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.models_py.distributed.nvlink_comm import NvlinkCommunicator


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _init_pg(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=world_size,
        device_id=torch.device("cuda", rank),
    )


def _ref_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, weight_offset: float = 0.0
) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    wf = weight.float() + weight_offset
    return (xf * inv_rms * wf).to(x.dtype)


def _check_close_metrics(
    actual: torch.Tensor, ref: torch.Tensor, rtol: float, atol: float, label: str
) -> Tuple[float, float]:
    diff = (actual.float() - ref.float()).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    a_flat = actual.float().reshape(-1)
    r_flat = ref.float().reshape(-1)
    if float(r_flat.norm().item()) == 0.0 and float(a_flat.norm().item()) == 0.0:
        cos_sim = 1.0
    else:
        cos_sim = float(
            torch.nn.functional.cosine_similarity(
                a_flat.unsqueeze(0), r_flat.unsqueeze(0), eps=1e-12
            ).item()
        )
    torch.testing.assert_close(
        actual,
        ref,
        rtol=rtol,
        atol=atol,
        msg=f"{label} mismatch (max_abs={max_abs:.6g}, cos_sim={cos_sim:.8f})",
    )
    return max_abs, cos_sim


def _check_bit_exact(actual: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    assert actual.shape == ref.shape, f"{label}: shape {actual.shape} != {ref.shape}"
    assert actual.dtype == ref.dtype, f"{label}: dtype {actual.dtype} != {ref.dtype}"
    a_u8 = actual.contiguous().view(torch.uint8)
    r_u8 = ref.contiguous().view(torch.uint8)
    if not torch.equal(a_u8, r_u8):
        mismatches = int((a_u8 != r_u8).sum().item())
        raise AssertionError(
            f"{label}: bit-exact check failed with {mismatches}/{a_u8.numel()} mismatched bytes"
        )


def _nccl_all_gather_raw(tensor: torch.Tensor, world_size: int) -> torch.Tensor:
    """NCCL all_gather supporting fp8 via uint8 view."""
    orig_dtype = tensor.dtype
    src_u8 = tensor.contiguous().view(torch.uint8)
    out_u8 = torch.empty(
        (world_size * src_u8.shape[0], *src_u8.shape[1:]),
        dtype=torch.uint8,
        device=tensor.device,
    )
    dist.all_gather_into_tensor(out_u8, src_u8)
    return out_u8.view(orig_dtype)


def _verify_all_reduce(comm: NvlinkCommunicator, rank: int, world_size: int) -> None:
    device = torch.device("cuda", rank)

    # 1. Standard shapes across bf16, fp16, fp32 and both 1-shot & 2-shot.
    cases = [
        ((1, 8), torch.bfloat16, "1shot"),  # 16 B (1 vec)
        ((1, 32), torch.bfloat16, "1shot"),  # 64 B
        ((1, 136), torch.bfloat16, "1shot"),  # 272 B (17 vecs, not div by W)
        ((2, 3072), torch.bfloat16, "1shot"),  # 12 KB (HY4-Flash B=2)
        ((4, 3072), torch.bfloat16, "1shot"),  # 24 KB (HY4-Flash B=4)
        ((32, 1024), torch.bfloat16, "1shot"),  # 64 KB
        ((128, 1024), torch.bfloat16, "1shot"),  # 256 KB
        ((128, 1024), torch.bfloat16, "2shot"),  # 256 KB 2-shot
        ((256, 1024), torch.bfloat16, "2shot"),  # 512 KB 2-shot
        ((512, 1024), torch.bfloat16, "2shot"),  # 1 MB 2-shot
        ((2048, 1024), torch.bfloat16, "2shot"),  # 4 MB 2-shot
        ((4096, 1024), torch.bfloat16, "auto"),  # 8 MB auto
        ((1, 136), torch.bfloat16, "2shot"),  # 17 vecs (non-divisible 2-shot)
        ((4, 3072), torch.float16, "1shot"),  # fp16 1-shot
        ((256, 1024), torch.float16, "2shot"),  # fp16 2-shot
        ((4, 3072), torch.float32, "1shot"),  # fp32 1-shot
        ((128, 1024), torch.float32, "2shot"),  # fp32 2-shot
    ]

    worst_exact_err = {
        torch.bfloat16: (0.0, 1.0),
        torch.float16: (0.0, 1.0),
        torch.float32: (0.0, 1.0),
    }
    worst_nccl_err = {
        torch.bfloat16: (0.0, 1.0),
        torch.float16: (0.0, 1.0),
        torch.float32: (0.0, 1.0),
    }

    for idx, (shape, dtype, algo) in enumerate(cases):
        if (
            algo == "2shot"
            and world_size == 2
            and shape[0] * shape[1] * torch.tensor([], dtype=dtype).element_size()
            > comm.ar_slot_bytes
        ):
            continue
        gen = torch.Generator(device=device).manual_seed(1000 + idx * 17 + rank)
        x = torch.randn(shape, device=device, dtype=dtype, generator=gen) * 0.5

        # Exact FP32-accumulated reference (matches our FP32-accumulating kernels to <= 1 ULP)
        ref_fp32 = x.float().clone()
        dist.all_reduce(ref_fp32, op=dist.ReduceOp.SUM)
        ref_exact = ref_fp32.to(dtype)

        # Stock NCCL reference (for bf16/fp16, NCCL accumulates pairwise in low precision so
        # at world_size=8 it drifts by up to a few ULPs from exact FP32).
        ref_nccl = x.clone()
        dist.all_reduce(ref_nccl, op=dist.ReduceOp.SUM)

        # Out-of-place
        out = comm.all_reduce(x, algo=algo)
        if dtype == torch.bfloat16:
            exact_rtol, exact_atol = 1e-2, 1e-3
            nccl_rtol, nccl_atol = 3e-2, 4e-2
        elif dtype == torch.float16:
            exact_rtol, exact_atol = 2e-3, 1e-3
            nccl_rtol, nccl_atol = 1e-2, 1e-2
        else:
            exact_rtol, exact_atol = 1e-5, 1e-5
            nccl_rtol, nccl_atol = 1e-5, 1e-5

        e_max, e_cos = _check_close_metrics(
            out,
            ref_exact,
            exact_rtol,
            exact_atol,
            f"AR-vs-FP32[{algo}] {shape} {dtype}",
        )
        n_max, n_cos = _check_close_metrics(
            out, ref_nccl, nccl_rtol, nccl_atol, f"AR-vs-NCCL[{algo}] {shape} {dtype}"
        )
        prev_e = worst_exact_err[dtype]
        worst_exact_err[dtype] = (max(prev_e[0], e_max), min(prev_e[1], e_cos))
        prev_n = worst_nccl_err[dtype]
        worst_nccl_err[dtype] = (max(prev_n[0], n_max), min(prev_n[1], n_cos))

        # Verify bit-identity across all ranks
        gathered_out = _nccl_all_gather_raw(out.reshape(1, -1), world_size)
        for peer in range(1, world_size):
            _check_bit_exact(
                gathered_out[peer],
                gathered_out[0],
                f"AR rank-determinism {shape} {dtype} {algo}",
            )

        # In-place (out aliases input)
        x_inplace = x.clone()
        comm.all_reduce(x_inplace, out=x_inplace, algo=algo)
        _check_bit_exact(x_inplace, out, f"AR inplace {shape} {dtype} {algo}")

    if rank == 0:
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            em, ec = worst_exact_err[dt]
            nm, nc = worst_nccl_err[dt]
            print(
                f"  [AR W={world_size} {str(dt).replace('torch.', '')}] "
                f"vs FP32-oracle: max_abs={em:.6g}, min_cos={ec:.8f} | "
                f"vs NCCL: max_abs={nm:.6g}, min_cos={nc:.8f}"
            )

    # 2. Lamport +0.0 / -0.0 edge cases across bf16, fp16, fp32 (both 1-shot and 2-shot).
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for algo in ("1shot", "2shot"):
            # All +0.0 on all ranks
            z_pos = torch.zeros((4, 256), device=device, dtype=dtype)
            out_pos = comm.all_reduce(z_pos, algo=algo)
            assert (
                float(out_pos.abs().max().item()) == 0.0
            ), f"all +0.0 failed for {dtype} {algo}"

            # All -0.0 on all ranks
            z_neg = -torch.zeros((4, 256), device=device, dtype=dtype)
            out_neg = comm.all_reduce(z_neg, algo=algo)
            assert (
                float(out_neg.abs().max().item()) == 0.0
            ), f"all -0.0 failed for {dtype} {algo}"

            # Alternating +0.0, -0.0, and rank-varying non-zero values (tests half-zero 32-bit words!)
            mixed = torch.zeros((4, 256), device=device, dtype=dtype)
            mixed[:, 1::4] = -0.0
            mixed[:, 2::4] = float(rank + 1) * 0.25
            mixed[:, 3::4] = -float(rank + 1) * 0.125
            ref_m = mixed.clone()
            dist.all_reduce(ref_m, op=dist.ReduceOp.SUM)
            out_m = comm.all_reduce(mixed, algo=algo)
            rtol, atol = (
                (2e-2, 2e-2)
                if dtype == torch.bfloat16
                else ((5e-3, 5e-3) if dtype == torch.float16 else (1e-5, 1e-5))
            )
            _check_close_metrics(
                out_m, ref_m, rtol, atol, f"AR mixed-zero {dtype} {algo}"
            )

    # 3. Back-to-back mixed-dtype & wildly varying sizes (tests triple-buffer zero cleanup!).
    torch.cuda.synchronize(device)
    for step in range(24):
        if step % 3 == 0:
            t = torch.randn((128, 1024), device=device, dtype=torch.bfloat16) * 0.1
            algo = "1shot"
        elif step % 3 == 1:
            t = torch.randn((1, 64), device=device, dtype=torch.float32) * 0.1
            algo = "1shot"
        else:
            t = torch.randn((256, 1024), device=device, dtype=torch.float16) * 0.1
            algo = "2shot"
        ref = t.float().clone()
        dist.all_reduce(ref, op=dist.ReduceOp.SUM)
        ref = ref.to(t.dtype)
        out = comm.all_reduce(t, algo=algo)
        rtol, atol = (
            (1e-2, 1e-3)
            if t.dtype == torch.bfloat16
            else ((2e-3, 1e-3) if t.dtype == torch.float16 else (1e-5, 1e-5))
        )
        _check_close_metrics(out, ref, rtol, atol, f"AR mixed-seq step={step}")


def _verify_all_reduce_rmsnorm(
    comm: NvlinkCommunicator, rank: int, world_size: int
) -> None:
    device = torch.device("cuda", rank)
    eps = 1e-6

    configs = [
        (2, 3072, torch.bfloat16, True, 0.0),  # HY4-Flash B=2
        (4, 3072, torch.bfloat16, True, 0.0),  # HY4-Flash B=4
        (8, 4096, torch.bfloat16, True, 0.0),  # Single-vec 4096
        (4, 7168, torch.bfloat16, True, 0.0),  # DeepSeek 7168
        (4, 8192, torch.bfloat16, False, 0.0),  # Exact 1024 vecs, no residual
        (2, 12288, torch.bfloat16, True, 0.0),  # Multi-vec path (> 8192)
        (
            4,
            72,
            torch.bfloat16,
            True,
            1.0,
        ),  # Non-warp-multiple row_vecs=9, weight_offset=1.0
        (4, 3072, torch.float16, True, 0.0),  # fp16
        (4, 2048, torch.float32, True, 0.0),  # fp32
    ]

    for idx, (rows, hidden, dtype, has_res, w_off) in enumerate(configs):
        gen_x = torch.Generator(device=device).manual_seed(5000 + idx * 31 + rank)
        gen_shared = torch.Generator(device=device).manual_seed(9000 + idx)
        x = (
            torch.randn((rows, hidden), device=device, dtype=dtype, generator=gen_x)
            * 0.25
        )
        weight = (
            torch.randn((hidden,), device=device, dtype=dtype, generator=gen_shared)
            * 0.5
            + 1.0
        )
        residual = (
            torch.randn(
                (rows, hidden), device=device, dtype=dtype, generator=gen_shared
            )
            * 0.5
            if has_res
            else None
        )

        # Reference: exact FP32-accumulated AR -> (+ residual) -> RMSNorm
        ref_ar_fp32 = x.float().clone()
        dist.all_reduce(ref_ar_fp32, op=dist.ReduceOp.SUM)
        ref_ar = ref_ar_fp32.to(dtype)
        if has_res:
            assert residual is not None
            ref_res_out = (ref_ar.float() + residual.float()).to(dtype)
            ref_norm = _ref_rmsnorm(ref_res_out, weight, eps, w_off)
            norm_out, res_out = comm.all_reduce_residual_rmsnorm(
                x, residual, weight, eps, weight_offset=w_off
            )
            rtol, atol = (
                (2e-2, 2e-2)
                if dtype == torch.bfloat16
                else ((5e-3, 5e-3) if dtype == torch.float16 else (1e-4, 1e-4))
            )
            _check_close_metrics(
                res_out,
                ref_res_out,
                rtol,
                atol,
                f"AR+RMSNorm res ({rows},{hidden}) {dtype}",
            )
            _check_close_metrics(
                norm_out,
                ref_norm,
                rtol,
                atol,
                f"AR+RMSNorm norm ({rows},{hidden}) {dtype}",
            )

            # Also verify in-place residual update (residual_out aliases residual)
            res_inplace = residual.clone()
            norm_out2, res_out2 = comm.all_reduce_residual_rmsnorm(
                x,
                res_inplace,
                weight,
                eps,
                residual_out=res_inplace,
                weight_offset=w_off,
            )
            _check_bit_exact(
                res_out2, res_out, f"AR+RMSNorm inplace res ({rows},{hidden})"
            )
            _check_bit_exact(
                norm_out2, norm_out, f"AR+RMSNorm inplace norm ({rows},{hidden})"
            )
        else:
            ref_norm = _ref_rmsnorm(ref_ar, weight, eps, w_off)
            norm_out = comm.all_reduce_residual_rmsnorm(
                x, None, weight, eps, weight_offset=w_off
            )
            rtol, atol = (
                (2e-2, 2e-2)
                if dtype == torch.bfloat16
                else ((5e-3, 5e-3) if dtype == torch.float16 else (1e-4, 1e-4))
            )
            _check_close_metrics(
                norm_out,
                ref_norm,
                rtol,
                atol,
                f"AR+RMSNorm(no-res) ({rows},{hidden}) {dtype}",
            )


def _verify_all_gather(comm: NvlinkCommunicator, rank: int, world_size: int) -> None:
    device = torch.device("cuda", rank)

    # 1. Bit-exact uniform AG across ALL dtypes including fp8, uint8, int32, int64, bf16, fp16, fp32
    #    and non-16B-aligned small byte counts!
    ag_cases = [
        ((3,), torch.uint8),  # 3 B (unaligned tail!)
        ((7,), torch.uint8),  # 7 B
        ((19,), torch.uint8),  # 19 B (1 vec + 3B tail)
        ((1, 5), torch.int32),  # 20 B (1 vec + 4B tail)
        ((8, 1024), torch.float8_e4m3fn),  # 8 KB fp8
        ((8, 8), torch.float32),  # 256 B fp32
        ((8, 8), torch.bfloat16),  # 128 B bf16
        ((8, 8), torch.int32),  # 256 B int32 (with zeros/negatives!)
        ((16, 16), torch.int64),  # 2 KB int64
        ((32, 1024), torch.float16),  # 64 KB fp16
        ((256, 1024), torch.bfloat16),  # 512 KB per rank -> up to 4 MB gathered
    ]

    for idx, (shape, dtype) in enumerate(ag_cases):
        if dtype == torch.float8_e4m3fn:
            raw_u8 = torch.randint(0, 256, shape, device=device, dtype=torch.uint8)
            x = raw_u8.view(torch.float8_e4m3fn)
        elif dtype in (torch.uint8, torch.int32, torch.int64):
            x = torch.randint(0, 200, shape, device=device, dtype=dtype)
            if dtype in (torch.int32, torch.int64):
                x.reshape(-1)[0] = 0
                if x.numel() > 1:
                    x.reshape(-1)[1] = -rank - 1
        else:
            x = torch.randn(shape, device=device, dtype=dtype)
            x.reshape(-1)[0] = 0.0
            if x.numel() > 1:
                x.reshape(-1)[1] = -0.0

        ref = _nccl_all_gather_raw(x, world_size)
        out = comm.all_gather(x)
        _check_bit_exact(out, ref, f"AG uniform {shape} {dtype}")

    # 2. Variable-size / ragged byte offsets (including a 0-byte rank and odd byte sizes).
    rank_sizes = [0 if r == 0 else (r * 37 + 13) for r in range(world_size)]
    offsets = [0]
    for sz in rank_sizes:
        offsets.append(offsets[-1] + sz)
    local_bytes = torch.arange(
        rank * 17, rank * 17 + rank_sizes[rank], device=device, dtype=torch.uint8
    )
    out_var = comm.all_gather(local_bytes, dst_byte_offsets=offsets)
    for src in range(world_size):
        expected = torch.arange(
            src * 17, src * 17 + rank_sizes[src], device=device, dtype=torch.uint8
        )
        _check_bit_exact(
            out_var[offsets[src] : offsets[src + 1]],
            expected,
            f"AG variable src={src}",
        )

    # 3. Fused packed 4-tensor ERNIE-5.5 EP shapes across multiple batch sizes
    #    (covers both zero-barrier self-tagged fast path and barrier path).
    for batch in (1, 2, 8, 32, 64):
        recv_z_fp8 = torch.randint(
            0, 256, (batch, 1024), device=device, dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        z_scale = torch.randn((batch, 8), device=device, dtype=torch.float32)
        probs = torch.randn((batch, 8), device=device, dtype=torch.bfloat16)
        indices = torch.randint(-1, 128, (batch, 8), device=device, dtype=torch.int32)
        indices[0, 0] = 0  # Ensure exact zero bits are preserved

        inputs = [recv_z_fp8, z_scale, probs, indices]
        refs = [_nccl_all_gather_raw(t, world_size) for t in inputs]
        outs = comm.all_gather_packed(inputs)
        for k, (o, r) in enumerate(zip(outs, refs)):
            _check_bit_exact(o, r, f"AG packed ERNIE-5.5 B={batch} tensor[{k}]")

    # 4. Interleaved Tagged-AG + Barrier-AG stress test (verifies disjoint tag reserve
    #    and epoch progression with zero tag aliasing across small/large/odd-tail AG).
    for step in range(18):
        if step % 3 == 0:
            # Large Barrier-AG filled with small ints matching future epoch tags!
            big = torch.full((128, 1024), step + 3, device=device, dtype=torch.int32)
            _check_bit_exact(
                comm.all_gather(big),
                _nccl_all_gather_raw(big, world_size),
                f"AG mix big {step}",
            )
        elif step % 3 == 1:
            # Small Tagged-AG (16B aligned)
            small = torch.randint(
                0, 256, (8, 1024), device=device, dtype=torch.uint8
            ).view(torch.float8_e4m3fn)
            _check_bit_exact(
                comm.all_gather(small),
                _nccl_all_gather_raw(small, world_size),
                f"AG mix small {step}",
            )
        else:
            # Odd-tail Barrier-AG
            odd = torch.randint(0, 256, (19,), device=device, dtype=torch.uint8)
            _check_bit_exact(
                comm.all_gather(odd),
                _nccl_all_gather_raw(odd, world_size),
                f"AG mix odd {step}",
            )


def _verify_cuda_graph_100x(
    comm: NvlinkCommunicator, rank: int, world_size: int
) -> None:
    """Capture ALL collectives in one CUDA Graph and replay 100x with mutated live inputs."""
    device = torch.device("cuda", rank)
    eps = 1e-6

    # Static buffers for graph capture
    ar1_in = torch.zeros((2, 3072), device=device, dtype=torch.bfloat16)
    ar1_out = torch.empty_like(ar1_in)

    ar2_in = torch.zeros((256, 1024), device=device, dtype=torch.bfloat16)
    ar2_out = torch.empty_like(ar2_in)

    rms_in = torch.zeros((4, 3072), device=device, dtype=torch.bfloat16)
    rms_res = torch.zeros((4, 3072), device=device, dtype=torch.bfloat16)
    rms_w = torch.ones((3072,), device=device, dtype=torch.bfloat16)
    rms_norm_out = torch.empty_like(rms_in)
    rms_res_out = torch.empty_like(rms_res)

    ag_fp8 = torch.zeros((8, 1024), device=device, dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    ag_scale = torch.zeros((8, 8), device=device, dtype=torch.float32)
    ag_probs = torch.zeros((8, 8), device=device, dtype=torch.bfloat16)
    ag_idx = torch.zeros((8, 8), device=device, dtype=torch.int32)
    ag_outs = [
        torch.empty((world_size * 8, 1024), device=device, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        ),
        torch.empty((world_size * 8, 8), device=device, dtype=torch.float32),
        torch.empty((world_size * 8, 8), device=device, dtype=torch.bfloat16),
        torch.empty((world_size * 8, 8), device=device, dtype=torch.int32),
    ]

    # Warmup on capture stream before capturing
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        comm.all_reduce(ar1_in, out=ar1_out, algo="1shot")
        comm.all_reduce(ar2_in, out=ar2_out, algo="2shot")
        comm.all_reduce_residual_rmsnorm(
            rms_in, rms_res, rms_w, eps, out=rms_norm_out, residual_out=rms_res_out
        )
        comm.all_gather_packed([ag_fp8, ag_scale, ag_probs, ag_idx], outs=ag_outs)
    torch.cuda.current_stream(device).wait_stream(s)
    torch.cuda.synchronize(device)
    dist.barrier()

    ar_epoch_before = int(comm._ar_epoch.item()) >> 32
    ag_epoch_before = int(comm._ag_epoch.item()) >> 32

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        comm.all_reduce(ar1_in, out=ar1_out, algo="1shot")
        comm.all_reduce(ar2_in, out=ar2_out, algo="2shot")
        comm.all_reduce_residual_rmsnorm(
            rms_in, rms_res, rms_w, eps, out=rms_norm_out, residual_out=rms_res_out
        )
        comm.all_gather_packed([ag_fp8, ag_scale, ag_probs, ag_idx], outs=ag_outs)
    torch.cuda.synchronize(device)
    dist.barrier()

    # 100 consecutive replays with mutated live inputs EVERY replay!
    num_replays = 100
    for step in range(num_replays):
        # Alternate between all-zero steps and distinct rank/step-dependent values
        if step % 10 == 0:
            ar1_in.zero_()
            ar2_in.zero_()
            rms_in.zero_()
            rms_res.fill_(float(step % 7 + 1) * 0.25)
        else:
            val = float(((step + 1) * 3 + rank) % 19 - 9) * 0.125
            ar1_in.fill_(val)
            ar2_in.fill_(val * 0.5)
            rms_in.fill_(val * 0.25)
            rms_res.fill_(float(step % 5 + 1) * 0.5)

        ag_fp8.view(torch.uint8).fill_((step * 7 + rank * 13) & 0xFF)
        ag_scale.fill_(float(step * 100 + rank))
        ag_probs.fill_(float((step + rank) % 11) * 0.5)
        ag_idx.fill_(0 if (step % 5 == 0) else (step * 10 + rank))

        graph.replay()
        torch.cuda.synchronize(device)

        # Compute closed-form expected ground truth without calling collectives inside loop
        if step % 10 == 0:
            exp_ar1 = 0.0
            exp_ar2 = 0.0
            exp_rms_ar = 0.0
        else:
            exp_ar1 = sum(
                float(((step + 1) * 3 + r) % 19 - 9) * 0.125 for r in range(world_size)
            )
            exp_ar2 = sum(
                float(((step + 1) * 3 + r) % 19 - 9) * 0.125 * 0.5
                for r in range(world_size)
            )
            exp_rms_ar = sum(
                float(((step + 1) * 3 + r) % 19 - 9) * 0.125 * 0.25
                for r in range(world_size)
            )

        ref_ar1 = torch.full_like(ar1_out, exp_ar1)
        ref_ar2 = torch.full_like(ar2_out, exp_ar2)
        ref_res = (torch.full_like(rms_res, exp_rms_ar).float() + rms_res.float()).to(
            torch.bfloat16
        )
        ref_norm = _ref_rmsnorm(ref_res, rms_w, eps)

        _check_close_metrics(ar1_out, ref_ar1, 2e-2, 2e-2, f"Graph replay={step} AR1")
        _check_close_metrics(ar2_out, ref_ar2, 2e-2, 2e-2, f"Graph replay={step} AR2")
        _check_close_metrics(
            rms_res_out, ref_res, 2e-2, 2e-2, f"Graph replay={step} RMS res"
        )
        _check_close_metrics(
            rms_norm_out, ref_norm, 2e-2, 2e-2, f"Graph replay={step} RMS norm"
        )

        for peer in range(world_size):
            sl = slice(peer * 8, (peer + 1) * 8)
            exp_u8 = (step * 7 + peer * 13) & 0xFF
            assert bool(
                (ag_outs[0].view(torch.uint8)[sl] == exp_u8).all().item()
            ), f"Graph replay={step} AG fp8 mismatch for peer {peer}"
            assert bool(
                (ag_outs[1][sl] == float(step * 100 + peer)).all().item()
            ), f"Graph replay={step} AG scale mismatch for peer {peer}"
            assert bool(
                (ag_outs[2][sl] == float((step + peer) % 11) * 0.5).all().item()
            ), f"Graph replay={step} AG probs mismatch for peer {peer}"
            exp_idx = 0 if (step % 5 == 0) else (step * 10 + peer)
            assert bool(
                (ag_outs[3][sl] == exp_idx).all().item()
            ), f"Graph replay={step} AG idx mismatch for peer {peer}"

    ar_epoch_after = int(comm._ar_epoch.item()) >> 32
    ag_epoch_after = int(comm._ag_epoch.item()) >> 32
    assert (
        ar_epoch_after - ar_epoch_before == 3 * num_replays
    ), f"Expected ar_epoch +{3 * num_replays}, got {ar_epoch_after - ar_epoch_before}"
    assert (
        ag_epoch_after - ag_epoch_before == num_replays
    ), f"Expected ag_epoch +{num_replays}, got {ag_epoch_after - ag_epoch_before}"


def _time_graph_us(
    fn, device: torch.device, *, warmup: int = 20, iters: int = 80
) -> float:
    """Capture `fn` into a CUDA Graph and return median (p50) replay latency in microseconds."""
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream(device).wait_stream(s)
    torch.cuda.synchronize(device)
    dist.barrier()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        fn()
    torch.cuda.synchronize(device)
    dist.barrier()

    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize(device)
    dist.barrier()

    # Record per-replay CUDA events inside a tight back-to-back stream submission so
    # single-iteration OS scheduling spikes do not pollute the steady-state median.
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        g.replay()
        ends[i].record()
    torch.cuda.synchronize(device)
    dist.barrier()

    samples_us = sorted(starts[i].elapsed_time(ends[i]) * 1000.0 for i in range(iters))
    return samples_us[len(samples_us) // 2]


def _run_benchmarks(comm: NvlinkCommunicator, rank: int, world_size: int) -> None:
    device = torch.device("cuda", rank)
    if rank == 0:
        prop = torch.cuda.get_device_properties(device)
        print(
            f"\n=== {world_size}x GPU NVLink Benchmark "
            f"(SM {prop.major}.{prop.minor}, {prop.multi_processor_count} SMs, CUDA Graph Replay) ==="
        )

    # 1. HY4-Flash AR shapes x 87 calls
    for batch, hidden in ((2, 3072), (4, 3072)):
        nbytes = batch * hidden * 2
        x = torch.randn((batch, hidden), device=device, dtype=torch.bfloat16)
        out = torch.empty_like(x)
        res = torch.randn_like(x)
        res_out = torch.empty_like(x)
        w = torch.ones((hidden,), device=device, dtype=torch.bfloat16)

        def nccl_ar_87():
            for _ in range(87):
                dist.all_reduce(x, op=dist.ReduceOp.SUM)

        def nvlink_ar_87():
            for _ in range(87):
                comm.all_reduce(x, out=out, algo="1shot")

        def nvlink_fused_rms_87():
            for _ in range(87):
                comm.all_reduce_residual_rmsnorm(
                    x, res, w, 1e-6, out=out, residual_out=res_out
                )

        def nccl_ar_plus_rms_87():
            for _ in range(87):
                dist.all_reduce(x, op=dist.ReduceOp.SUM)
                r = x + res
                xf = r.float()
                inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                out.copy_((xf * inv * w.float()).to(torch.bfloat16))

        t_nccl = _time_graph_us(nccl_ar_87, device, iters=100)
        t_nv = _time_graph_us(nvlink_ar_87, device, iters=100)
        t_nccl_rms = _time_graph_us(nccl_ar_plus_rms_87, device, iters=100)
        t_nv_rms = _time_graph_us(nvlink_fused_rms_87, device, iters=100)
        if rank == 0:
            print(
                f"[HY4-Flash AR [{batch},{hidden}] bf16 ({nbytes // 1024} KB) x87] "
                f"NCCL: {t_nccl / 87:.2f} us/call ({t_nccl / 1000:.3f} ms) | "
                f"NVLink-1shot: {t_nv / 87:.2f} us/call ({t_nv / 1000:.3f} ms) | "
                f"Speedup: {t_nccl / t_nv:.2f}x"
            )
            print(
                f"[HY4-Flash AR+Res+RMS [{batch},{hidden}] bf16 x87] "
                f"NCCL+Torch: {t_nccl_rms / 87:.2f} us/call ({t_nccl_rms / 1000:.3f} ms) | "
                f"NVLink-Fused: {t_nv_rms / 87:.2f} us/call ({t_nv_rms / 1000:.3f} ms) | "
                f"Speedup: {t_nccl_rms / t_nv_rms:.2f}x"
            )

    # 2. ERNIE-5.5 EP AG shape: 4 separate NCCL AGs vs 1 packed NVLink Push-AG x 43 calls
    t0 = torch.randint(0, 256, (8, 1024), device=device, dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    t1 = torch.randn((8, 8), device=device, dtype=torch.float32)
    t2 = torch.randn((8, 8), device=device, dtype=torch.bfloat16)
    t3 = torch.randint(0, 128, (8, 8), device=device, dtype=torch.int32)
    packed_in = [t0, t1, t2, t3]
    packed_out = [
        torch.empty((world_size * 8, 1024), device=device, dtype=torch.uint8).view(
            torch.float8_e4m3fn
        ),
        torch.empty((world_size * 8, 8), device=device, dtype=torch.float32),
        torch.empty((world_size * 8, 8), device=device, dtype=torch.bfloat16),
        torch.empty((world_size * 8, 8), device=device, dtype=torch.int32),
    ]
    t0_u8 = t0.view(torch.uint8)
    o0_u8 = packed_out[0].view(torch.uint8)

    def nccl_ag_4x43():
        for _ in range(43):
            dist.all_gather_into_tensor(o0_u8, t0_u8)
            dist.all_gather_into_tensor(packed_out[1], t1)
            dist.all_gather_into_tensor(packed_out[2], t2)
            dist.all_gather_into_tensor(packed_out[3], t3)

    def nvlink_packed_ag_43():
        for _ in range(43):
            comm.all_gather_packed(packed_in, outs=packed_out)

    t_nccl_ag = _time_graph_us(nccl_ag_4x43, device, iters=100)
    t_nv_ag = _time_graph_us(nvlink_packed_ag_43, device, iters=100)
    if rank == 0:
        print(
            f"[ERNIE-5.5 EP AG 4-tensor ([8,1024]fp8+[8,8]fp32+[8,8]bf16+[8,8]i32) x43] "
            f"4x NCCL: {t_nccl_ag / 43:.2f} us/step ({t_nccl_ag / 1000:.3f} ms) | "
            f"1x NVLink-Packed: {t_nv_ag / 43:.2f} us/step ({t_nv_ag / 1000:.3f} ms) | "
            f"Speedup: {t_nccl_ag / t_nv_ag:.2f}x"
        )

    # 3. AR size sweep (16 calls per graph to amortize launch overhead accurately)
    if rank == 0:
        print("\n--- AllReduce Size Sweep (bf16, CUDA Graph Replay, us/call) ---")
    for nbytes in (
        12 * 1024,
        24 * 1024,
        64 * 1024,
        256 * 1024,
        512 * 1024,
        1024 * 1024,
        4 * 1024 * 1024,
    ):
        numel = nbytes // 2
        x = torch.randn((numel,), device=device, dtype=torch.bfloat16)
        out = torch.empty_like(x)
        reps = 16

        t_nccl = (
            _time_graph_us(
                lambda: [dist.all_reduce(x, op=dist.ReduceOp.SUM) for _ in range(reps)],
                device,
                iters=100,
            )
            / reps
        )
        t_auto = (
            _time_graph_us(
                lambda: [comm.all_reduce(x, out=out, algo="auto") for _ in range(reps)],
                device,
                iters=100,
            )
            / reps
        )
        t_1s = None
        if nbytes <= comm.ar_slot_bytes:
            t_1s = (
                _time_graph_us(
                    lambda: [
                        comm.all_reduce(x, out=out, algo="1shot") for _ in range(reps)
                    ],
                    device,
                    iters=100,
                )
                / reps
            )
        t_2s = None
        if world_size > 2 and nbytes <= comm.ar_max_bytes:
            t_2s = (
                _time_graph_us(
                    lambda: [
                        comm.all_reduce(x, out=out, algo="2shot") for _ in range(reps)
                    ],
                    device,
                    iters=100,
                )
                / reps
            )
        if rank == 0:
            s_1s = f"{t_1s:.2f}" if t_1s is not None else "N/A"
            s_2s = f"{t_2s:.2f}" if t_2s is not None else "N/A"
            print(
                f"  AR {nbytes // 1024:4d} KB | NCCL: {t_nccl:6.2f} us | "
                f"1-shot: {s_1s:>6s} us | 2-shot: {s_2s:>6s} us | "
                f"auto: {t_auto:6.2f} us | Speedup: {t_nccl / t_auto:.2f}x"
            )

    # 4. AG size sweep (total gathered bytes)
    if rank == 0:
        print("\n--- AllGather Size Sweep (bf16, CUDA Graph Replay, us/call) ---")
    for total_bytes in (64 * 1024, 256 * 1024, 1024 * 1024, 4 * 1024 * 1024):
        local_bytes = total_bytes // world_size
        x = torch.randn((local_bytes // 2,), device=device, dtype=torch.bfloat16)
        out = torch.empty((total_bytes // 2,), device=device, dtype=torch.bfloat16)
        reps = 16

        t_nccl = (
            _time_graph_us(
                lambda: [dist.all_gather_into_tensor(out, x) for _ in range(reps)],
                device,
                iters=100,
            )
            / reps
        )
        t_nv = (
            _time_graph_us(
                lambda: [comm.all_gather(x, out=out) for _ in range(reps)],
                device,
                iters=100,
            )
            / reps
        )
        if rank == 0:
            print(
                f"  AG {total_bytes // 1024:4d} KB total ({local_bytes // 1024:4d} KB/rank) | "
                f"NCCL: {t_nccl:6.2f} us | NVLink-Push: {t_nv:6.2f} us | Speedup: {t_nccl / t_nv:.2f}x"
            )


def _worker_main(rank: int, world_size: int, port: int, run_bench: bool) -> None:
    _init_pg(rank, world_size, port)
    comm = None
    try:
        comm = NvlinkCommunicator(dist.group.WORLD, torch.device("cuda", rank))
        _verify_all_reduce(comm, rank, world_size)
        _verify_all_reduce_rmsnorm(comm, rank, world_size)
        _verify_all_gather(comm, rank, world_size)
        _verify_cuda_graph_100x(comm, rank, world_size)
        dist.barrier()
        if rank == 0:
            print(
                f"[PASS] world_size={world_size}: AR (1shot/2shot/+0/-0/inplace), "
                f"AR+Res+RMSNorm, AG (multi-dtype/variable/packed-ERNIE55), "
                f"CUDA Graph 100x mutated replay ALL PASSED."
            )

        if run_bench:
            _run_benchmarks(comm, rank, world_size)

        # Verify clean 2-phase teardown and re-creation
        comm.destroy()
        comm = None
        comm2 = NvlinkCommunicator(dist.group.WORLD, torch.device("cuda", rank))
        t = torch.full(
            (2, 256),
            float(rank + 1),
            device=torch.device("cuda", rank),
            dtype=torch.bfloat16,
        )
        out = comm2.all_reduce(t)
        expected = float(world_size * (world_size + 1) // 2)
        assert float((out.float() - expected).abs().max().item()) == 0.0
        comm2.destroy()
        dist.barrier()
    finally:
        if comm is not None:
            comm.destroy()
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_world_size(world_size: int, run_bench: bool = False) -> None:
    port = _find_free_port()
    mp.spawn(
        _worker_main,
        args=(world_size, port, run_bench),
        nprocs=world_size,
        join=True,
    )


class NvlinkCommTest(unittest.TestCase):
    def test_world_size_2(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("Requires >= 2 CUDA GPUs")
        _run_world_size(2, run_bench=False)

    def test_world_size_4(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
            self.skipTest("Requires >= 4 CUDA GPUs")
        _run_world_size(4, run_bench=False)

    def test_world_size_8(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 8:
            self.skipTest("Requires >= 8 CUDA GPUs")
        _run_world_size(8, run_bench=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NVLink Pure-IPC Comm Test & Benchmark"
    )
    parser.add_argument(
        "--world-sizes",
        type=int,
        nargs="+",
        default=[2, 4, 8],
        help="World sizes to test (subset of 2, 4, 8)",
    )
    parser.add_argument(
        "--bench",
        action="store_true",
        help="Run CUDA Graph replay benchmark vs NCCL on the largest requested world_size",
    )
    args, remaining = parser.parse_known_args()
    if remaining and any(arg.startswith("test_") or arg == "-v" for arg in remaining):
        unittest.main(argv=[sys.argv[0], *remaining])
        return

    max_ws = max(args.world_sizes)
    for ws in args.world_sizes:
        _run_world_size(ws, run_bench=(args.bench and ws == max_ws))


if __name__ == "__main__":
    main()
