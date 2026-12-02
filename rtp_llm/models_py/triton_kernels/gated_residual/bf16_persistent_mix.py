"""Fused persistent BF16 HC down/inject/up/mix kernel for small-batch SM120.

Replaces the five-kernel BF16 GatedResidual mix chain (down GEMM, split-K
reduce, down/inject epilogue, up GEMM, branch mix reduce) with one persistent
kernel using a software grid barrier.  One CTA per SM keeps every CTA resident
so the barrier cannot deadlock; the last CTA resets the scratch and counters
before exiting so captured CUDA Graphs replay identically.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _grid_barrier(counter_ptr, num_ctas):
    tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu")
    while tl.atomic_add(counter_ptr, 0, sem="acq_rel", scope="gpu") < num_ctas:
        pass


@triton.jit
def _bf16_hc_mix_persistent_kernel(
    x_ptr,  # [M, 10240] bf16 (grouped-RMSNorm output)
    w_down_ptr,  # [OUT_DOWN, 10240] bf16 (merged mix_down + optional inject)
    w_up_ptr,  # [10240, 320] bf16 (mix_up)
    t_raw_ptr,  # [ROWS, OUT_DOWN] fp32 scratch (zero on entry, reset on exit)
    out_ptr,  # [M, 2560] bf16
    inject_ptr,  # [M, 4] bf16 (unused when not HAS_INJECT)
    counters_ptr,  # [2] int32 (zero on entry, reset on exit)
    num_rows,
    num_ctas,
    ROWS: tl.constexpr,
    HAS_INJECT: tl.constexpr,
    OUT_DOWN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows

    # Phase 1: split-K down (+ inject) GEMM with local K accumulation.
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    n_blocks = tl.cdiv(OUT_DOWN, BLOCK_N)
    k_per_split = 10240 // SPLIT_K
    total_tiles = n_blocks * SPLIT_K
    for tile in range(pid, total_tiles, num_ctas):
        nb = tile % n_blocks
        ks = tile // n_blocks
        n = nb * BLOCK_N + offs_n
        mask_n = n < OUT_DOWN
        acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
        k_start = ks * k_per_split
        for k0 in range(0, k_per_split, BLOCK_K):
            k = k_start + k0 + offs_k
            xt = tl.load(
                x_ptr + offs_m[:, None] * 10240 + k[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            w = tl.load(
                w_down_ptr + n[:, None] * 10240 + k[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            acc = tl.dot(xt, tl.trans(w), acc)
        tl.atomic_add(
            t_raw_ptr + offs_m[:, None] * OUT_DOWN + n[None, :],
            acc,
            mask=mask_n[None, :],
            sem="relaxed",
            scope="gpu",
        )
    _grid_barrier(counters_ptr + 0, num_ctas)

    if HAS_INJECT and pid == 0:
        offs_h = tl.arange(0, 4)
        inj = tl.load(
            t_raw_ptr + offs_m[:, None] * OUT_DOWN + (320 + offs_h)[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        scaled_inj = (
            (inj.to(tl.bfloat16).to(tl.float32) * 0.25).to(tl.bfloat16).to(tl.float32)
        )
        gates = tl.sigmoid(scaled_inj).to(tl.bfloat16).to(tl.float32) * 2.0
        tl.store(
            inject_ptr + offs_m[:, None] * 4 + offs_h[None, :],
            gates.to(tl.bfloat16),
            mask=mask_m[:, None],
        )

    # Phase 2: up GEMM + sigmoid + BF16 branch product mean.
    offs_j = tl.arange(0, BLOCK_J)
    offs_r = tl.arange(0, BLOCK_R)
    offs_g = tl.arange(0, 4)
    j_blocks = tl.cdiv(2560, BLOCK_J)
    for jb in range(pid, j_blocks, num_ctas):
        j = jb * BLOCK_J + offs_j
        mask_j = j < 2560
        gj = offs_g[:, None] * 2560 + j[None, :]
        gj_flat = tl.reshape(gj, (4 * BLOCK_J,))
        mask_gj = tl.reshape(
            tl.broadcast_to(mask_j[None, :], (4, BLOCK_J)), (4 * BLOCK_J,)
        )
        acc = tl.zeros((ROWS, 4 * BLOCK_J), dtype=tl.float32)
        for r0 in range(0, 320, BLOCK_R):
            r = r0 + offs_r
            a = tl.load(
                t_raw_ptr + offs_m[:, None] * OUT_DOWN + r[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            a_scaled = (
                (a.to(tl.bfloat16).to(tl.float32) * 0.25).to(tl.bfloat16).to(tl.float32)
            )
            t = (a_scaled * tl.sigmoid(a_scaled)).to(tl.bfloat16)
            w = tl.load(
                w_up_ptr + gj_flat[:, None] * 320 + r[None, :],
                mask=mask_gj[:, None],
                other=0.0,
            )
            acc = tl.dot(t, tl.trans(w), acc)
        logits_bf16 = acc.to(tl.bfloat16).to(tl.float32)
        gate = (
            tl.sigmoid(tl.reshape(logits_bf16, (ROWS, 4, BLOCK_J)))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        xg = tl.load(
            x_ptr
            + offs_m[:, None, None] * 10240
            + offs_g[None, :, None] * 2560
            + j[None, None, :],
            mask=mask_m[:, None, None] & mask_j[None, None, :],
            other=0.0,
        ).to(tl.float32)
        prod = (gate * xg).to(tl.bfloat16).to(tl.float32)
        res = tl.sum(prod, axis=1) * 0.25
        tl.store(
            out_ptr + offs_m[:, None] * 2560 + j[None, :],
            res.to(tl.bfloat16),
            mask=mask_m[:, None] & mask_j[None, :],
        )

    # Last CTA resets scratch & barrier counters before kernel exit.
    prev = tl.atomic_add(counters_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if prev == num_ctas - 1:
        zero_span = ROWS * OUT_DOWN
        offs_z = tl.arange(0, 256)
        for z0 in range(0, zero_span, 256):
            idx = z0 + offs_z
            tl.store(t_raw_ptr + idx, 0.0, mask=idx < zero_span)
        tl.store(counters_ptr + 0, 0)
        tl.store(counters_ptr + 1, 0)


def supports_bf16_persistent_hc_mix(
    normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    *,
    has_inject: bool,
    branches: int,
    t_raw: torch.Tensor | None,
    counters: torch.Tensor | None,
) -> bool:
    expected_down = 324 if has_inject else 320
    if not (
        branches == 4
        and normed.is_cuda
        and torch.version.hip is None
        and normed.dtype == torch.bfloat16
        and normed.ndim >= 2
        and normed.shape[-1] == 10240
        and normed.is_contiguous()
        and not normed.requires_grad
        and t_raw is not None
        and counters is not None
        and t_raw.device == counters.device == normed.device
        and t_raw.dtype == torch.float32
        and counters.dtype == torch.int32
        and t_raw.is_contiguous()
        and counters.is_contiguous()
        and t_raw.numel() >= 16 * expected_down
        and counters.numel() >= 2
        and w_down.device == w_up.device == normed.device
        and w_down.dtype == w_up.dtype == torch.bfloat16
        and w_down.shape == (expected_down, 10240)
        and w_up.shape == (10240, 320)
        and w_down.is_contiguous()
        and w_up.is_contiguous()
        and not (w_down.requires_grad or w_up.requires_grad)
        and torch.cuda.get_device_capability(normed.device) == (12, 0)
    ):
        return False
    rows = normed.numel() // 10240
    return 1 <= rows <= 16


def try_bf16_persistent_hc_mix(
    normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    *,
    has_inject: bool,
    branches: int,
    t_raw: torch.Tensor | None,
    counters: torch.Tensor | None,
):
    if not supports_bf16_persistent_hc_mix(
        normed,
        w_down,
        w_up,
        has_inject=has_inject,
        branches=branches,
        t_raw=t_raw,
        counters=counters,
    ):
        return None
    out_down = 324 if has_inject else 320
    rows = normed.numel() // 10240
    sm_count = torch.cuda.get_device_properties(normed.device).multi_processor_count
    n_blocks = triton.cdiv(out_down, 32)
    split_k = 10
    j_blocks = triton.cdiv(2560, 32)
    num_ctas = min(sm_count, max(n_blocks * split_k, j_blocks))

    out = normed.new_empty((*normed.shape[:-1], 2560))
    inject = normed.new_empty((*normed.shape[:-1], 4)) if has_inject else None
    _bf16_hc_mix_persistent_kernel[(num_ctas,)](
        normed,
        w_down,
        w_up,
        t_raw,
        out,
        inject if inject is not None else out,
        counters,
        rows,
        num_ctas,
        ROWS=16,
        HAS_INJECT=has_inject,
        OUT_DOWN=out_down,
        BLOCK_N=32,
        BLOCK_K=128,
        SPLIT_K=split_k,
        BLOCK_J=32,
        BLOCK_R=64,
        num_warps=4,
        num_stages=3,
    )
    return out, inject
