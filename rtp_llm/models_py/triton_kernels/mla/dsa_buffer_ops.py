# SPDX-License-Identifier: Apache-2.0
"""Build the final sparse-MLA query layout without a real-head copy."""
import torch
import triton
import triton.language as tl

from rtp_llm.models_py.utils.arch import supports_pdl


@triton.jit(do_not_specialize=["ROWS"])
def _suffix_and_head_padding(
    Q,
    O,
    ROWS,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    QS2: tl.constexpr,
    HEADS: tl.constexpr,
    KHEADS: tl.constexpr,
    NOPE: tl.constexpr,
    LATENT: tl.constexpr,
    SUFFIX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    SUFFIX_BLOCK: tl.constexpr,
    PAD_BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr = False,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    pid_m = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < ROWS
    h_start = pid_h * HEAD_BLOCK
    heads = h_start + tl.arange(0, HEAD_BLOCK)
    width = LATENT + SUFFIX
    if h_start < HEADS:
        sc = tl.arange(0, SUFFIX_BLOCK)
        m = (
            r_mask[:, None, None]
            & (heads[None, :, None] < HEADS)
            & (sc[None, None, :] < SUFFIX)
        )
        val = tl.load(
            Q
            + rows[:, None, None] * QS0
            + heads[None, :, None] * QS1
            + (NOPE + sc[None, None, :]) * QS2,
            mask=m,
            other=0,
        )
        tl.store(
            O
            + (rows[:, None, None] * KHEADS + heads[None, :, None]) * width
            + LATENT
            + sc[None, None, :],
            val,
            mask=m,
        )
    if h_start + HEAD_BLOCK > HEADS:
        pc = tl.arange(0, PAD_BLOCK)
        pm = (
            r_mask[:, None, None]
            & (heads[None, :, None] >= HEADS)
            & (heads[None, :, None] < KHEADS)
            & (pc[None, None, :] < width)
        )
        tl.store(
            O
            + (rows[:, None, None] * KHEADS + heads[None, :, None]) * width
            + pc[None, None, :],
            0,
            mask=pm,
        )


@triton.jit(do_not_specialize=["ROWS"])
def _absorb_query_with_suffix(
    Q,
    W,
    O,
    ROWS,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    WS0: tl.constexpr,
    WS1: tl.constexpr,
    WS2: tl.constexpr,
    HEADS: tl.constexpr,
    KHEADS: tl.constexpr,
    NOPE: tl.constexpr,
    LATENT: tl.constexpr,
    SUFFIX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    launch_pdl: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    tile = tl.program_id(1)
    head = tl.program_id(2)
    col = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_row = row[:, None] < ROWS
    query = Q + row[:, None] * QS0 + head * QS1
    output = O + (row[:, None] * KHEADS + head) * (LATENT + SUFFIX)

    if head < HEADS:
        # Static weight W does not depend on upstream q_b GEMM: pre-load tile 0
        # before gdc_wait() so HBM weight fetch overlaps with q_b epilogue.
        k0 = tl.arange(0, BLOCK_K)
        w0 = tl.load(W + head * WS0 + k0[:, None] * WS1 + col[None, :] * WS2)
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        q0 = tl.load(query + k0[None, :], valid_row, other=0)
        acc = tl.dot(q0, w0, acc)
        for start in tl.static_range(BLOCK_K, NOPE, BLOCK_K):
            k = start + tl.arange(0, BLOCK_K)
            q = tl.load(query + k[None, :], valid_row, other=0)
            w = tl.load(W + head * WS0 + k[:, None] * WS1 + col[None, :] * WS2)
            acc = tl.dot(q, w, acc)
        tl.store(output + col[None, :], acc, valid_row)
    else:
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(output + col[None, :], 0, valid_row)

    # Only one tile per head owns the suffix columns.
    if tile == 0:
        suffix = tl.arange(0, SUFFIX)[None, :]
        value = tl.load(query + NOPE + suffix, valid_row & (head < HEADS), other=0)
        tl.store(output + LATENT + suffix, value, valid_row)


def absorbed_query(q, weight, latent_dim, kernel_heads, *, fuse_suffix=False):
    """Build the BF16 K-absorbed query, its suffix and any extra kernel heads."""
    rows, heads, qdim = q.shape
    if (
        q.dtype != torch.bfloat16
        or weight.dtype != q.dtype
        or q.device != weight.device
        or not q.is_cuda
        or q.stride(-1) != 1
        or weight.ndim != 3
        or weight.shape[0] != heads
        or weight.shape[2] != latent_dim
        or kernel_heads < heads
    ):
        raise ValueError("Incompatible BF16 sparse absorbed-query layout")
    nope = weight.shape[1]
    suffix = qdim - nope
    if suffix < 0:
        raise ValueError("Sparse suffix dimension must be nonnegative")
    output = torch.empty(
        (rows, kernel_heads, latent_dim + suffix), device=q.device, dtype=q.dtype
    )
    if not rows:
        return output
    # Single-launch Triton absorption wins for small batches (rows <= 512) by
    # avoiding a second kernel launch, while cuBLAS torch.bmm + suffix/pad is
    # 2.2x-2.3x faster on SM103 for large prefill batches (e.g. rows=8960).
    if fuse_suffix and rows <= 512 and (nope, latent_dim, suffix) == (128, 512, 64):
        block_m, block_n, block_k = 64, 128, 64
        grid = (triton.cdiv(rows, block_m), latent_dim // block_n, kernel_heads)
        _absorb_query_with_suffix[grid](
            q,
            weight,
            output,
            rows,
            q.stride(0),
            q.stride(1),
            *weight.stride(),
            heads,
            kernel_heads,
            nope,
            latent_dim,
            suffix,
            block_m,
            block_n,
            block_k,
            launch_pdl=supports_pdl(q.device.index),
            num_warps=4,
        )
    else:
        torch.bmm(
            q[..., :nope].transpose(0, 1),
            weight,
            out=output[:, :heads, :latent_dim].transpose(0, 1),
        )
        block_m = 8
        head_block = 16
        _suffix_and_head_padding[
            (triton.cdiv(rows, block_m), triton.cdiv(kernel_heads, head_block))
        ](
            q,
            output,
            rows,
            *q.stride(),
            heads,
            kernel_heads,
            nope,
            latent_dim,
            suffix,
            block_m,
            head_block,
            max(16, triton.next_power_of_2(max(suffix, 1))),
            triton.next_power_of_2(latent_dim + suffix),
            launch_pdl=supports_pdl(q.device.index),
            num_warps=4,
        )
    return output
