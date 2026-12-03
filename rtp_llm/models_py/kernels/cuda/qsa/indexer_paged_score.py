"""Paged (decode) 4-head KSA indexer scoring kernel.

Contract mirrors ``fp8_paged_indexer_score``: scores a decode-time query
against the paged indexer KV pool using a ``block_table`` for logical →
physical indirection.  One program per ``(batch, token)`` row tiles over
``max_ctx_len`` output columns in chunks so large pool sizes do not blow
up register usage.

Pool rows are BF16 or unit-scale E4M3. E4M3 rows use the Tensor Core path
with matched FP8 query operands and FP32 scores.

Per row::

    logits[row, t] = sum_h weight[row, h] * relu(dot(q[row, h, :],
        pool[slot(row, t), :]))

    batch(row) = row // next_n
    slot(row, t) = block_table[batch(row), t // block_size] * block_size + t % block_size
"""

from typing import Optional

import torch
import triton
import triton.language as tl

_BLOCK_N = 64


@triton.jit(do_not_specialize=["max_ctx_len", "max_blocks", "pool_blocks", "next_n"])
def _qsa_paged_score_kernel(
    q_ptr,
    w_ptr,
    pool_ptr,
    bt_ptr,
    ctx_ptr,
    out_ptr,
    stride_q_row,
    max_ctx_len,
    max_blocks,
    pool_blocks,
    next_n,
    H: tl.constexpr,
    D: tl.constexpr,
    block_size: tl.constexpr,
    BN: tl.constexpr,
):
    rd = tl.arange(0, D)
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    batch_idx = row // next_n

    rn = blk * BN + tl.arange(0, BN)
    n_mask = rn < max_ctx_len

    T = tl.load(ctx_ptr + row)
    in_context = n_mask & (rn < T)

    bi = rn // block_size
    ei = rn % block_size
    in_block_table = bi < max_blocks
    physical_bt = tl.load(
        bt_ptr + batch_idx * max_blocks + bi,
        mask=in_context & in_block_table,
        other=0,
    )
    # Block zero (and negative IDs) are allocation sentinels.  The upper bound
    # is checked again in the kernel even though the wrapper validates it, so a
    # bad table can never turn into an out-of-bounds pool read.
    has_block = (
        in_context & in_block_table & (physical_bt > 0) & (physical_bt < pool_blocks)
    )
    slot = physical_bt.to(tl.int64) * block_size + ei

    acc = tl.zeros((BN,), dtype=tl.float32)
    for h in tl.static_range(H):
        qh = (
            tl.load(q_ptr + row * stride_q_row + h * D + rd)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        w_h = tl.load(w_ptr + row * H + h)

        k = (
            tl.load(
                pool_ptr + slot[:, None] * D + rd[None, :],
                mask=has_block[:, None],
                other=0.0,
            )
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        dot = tl.sum(qh[None, :] * k, axis=1)
        # The model contract is ``weight * relu(dot)``.  Applying ReLU after
        # the multiply happens to agree for the released positive dequant
        # weights, but changes the public helper's semantics for negative
        # weights and can turn a negative contribution into zero.
        acc += tl.where(has_block, tl.maximum(dot, 0.0) * w_h, 0.0)

    tl.store(
        out_ptr + row * max_ctx_len + rn,
        tl.where(has_block, acc, float("-inf")),
        mask=n_mask,
    )


def qsa_paged_indexer_score(
    q_bf16: torch.Tensor,
    weight: Optional[torch.Tensor],
    kv_pool: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    *,
    block_size: int,
    max_ctx_len: Optional[int] = None,
    block_n: int = _BLOCK_N,
    validate_block_table: bool = True,
    token_lengths: bool = False,
    counts_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Score one decode step against the paged indexer KV pool.

    Args:
        q_bf16: ``[B, next_n, H, D]`` BF16, or E4M3 for an E4M3 pool.
        weight: ``[B * next_n, H]`` fp32 -- per-(row, head) weight.
            Qwen4 folds the q dequant scale into it. For FP8, None uses
            the indexer's constant D**-0.5.
        kv_pool: ``[total_slots, D]`` BF16 or unit-scale E4M3.
        block_table: ``[B, max_blocks]`` int32 -- logical -> physical block map.
        context_lens: ``[B, next_n]`` int32 -- valid compressed entries / row.
        block_size: compressed entries per physical pool block
            (``kernel_seq_size_per_block / ratio``).  For the qwen4 production
            shape with ratio=4 and kernel_block=256, block_size=64.
        max_ctx_len: output column count.  Defaults to ``context_lens.max()``
            (requires synchronisation).
        validate_block_table: Check every physical block ID on the host.  The
            QSA runtime already validates its required blocks before scoring
            and can disable this redundant device-to-host synchronization.
            The kernel still masks out-of-range IDs to prevent invalid reads.
        token_lengths: In the FP8 path, derive the visible compressed block
            count from the main KV token lengths inside the scorer.
        counts_out: Optional FP8 scorer output of compressed lengths for TopK.

    Returns:
        ``[B * next_n, max_ctx_len]`` fp32 logits; -inf past the per-row
        ``context_lens`` boundary or for an unallocated / missing logical block.
    """
    if not q_bf16.is_cuda:
        raise ValueError("qsa_paged_indexer_score requires CUDA tensors")
    fp8 = kv_pool.dtype == torch.float8_e4m3fn
    if q_bf16.dim() != 4 or not (
        q_bf16.dtype == torch.bfloat16 or (fp8 and q_bf16.dtype == torch.float8_e4m3fn)
    ):
        raise ValueError("indexer q must be a rank-4 BF16 or matching E4M3 CUDA tensor")
    B, next_n, H, D = q_bf16.shape
    M = B * next_n

    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if block_n <= 0 or block_n & (block_n - 1):
        raise ValueError(f"block_n must be a positive power of two, got {block_n}")

    if weight is None:
        if not fp8:
            raise ValueError("BF16 paged scoring requires head weights")
    elif weight.shape != (M, H) or weight.dtype != torch.float32:
        raise ValueError(f"weight must be fp32 [{M}, {H}]")
    if (
        kv_pool.dim() != 2
        or kv_pool.shape[1] != D
        or kv_pool.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
    ):
        raise ValueError(f"kv_pool must be BF16 or E4M3 [total_slots, {D}]")
    if token_lengths and not fp8:
        raise ValueError("token_lengths requires the FP8 scorer")
    if counts_out is not None and not (
        fp8
        and counts_out.shape == (M,)
        and counts_out.dtype == torch.int32
        and counts_out.device == q_bf16.device
        and counts_out.is_contiguous()
    ):
        raise ValueError("counts_out requires contiguous FP8 scorer int32 output")
    if (
        block_table.dim() != 2
        or block_table.shape[0] != B
        or block_table.dtype != torch.int32
    ):
        raise ValueError(f"block_table must be int32 [{B}, max_blocks]")
    if context_lens.shape != (B, next_n) or context_lens.dtype != torch.int32:
        raise ValueError(f"context_lens must be int32 [{B}, {next_n}]")
    tensors = (kv_pool, block_table, context_lens)
    if weight is not None:
        tensors = (weight, *tensors)
    if any(not tensor.is_cuda or tensor.device != q_bf16.device for tensor in tensors):
        raise ValueError(
            "all qsa_paged_indexer_score tensors must share one CUDA device"
        )
    if kv_pool.shape[0] % block_size:
        raise ValueError(
            f"kv_pool slots ({kv_pool.shape[0]}) must be divisible by block_size "
            f"({block_size})"
        )

    pool_blocks = kv_pool.shape[0] // block_size
    if validate_block_table:
        max_physical_block = int(block_table.max().item()) if block_table.numel() else 0
        if max_physical_block >= pool_blocks:
            raise ValueError(
                f"block_table physical block id {max_physical_block} is outside "
                f"kv_pool capacity [0, {pool_blocks})"
            )

    q_bf16 = q_bf16.contiguous()
    if weight is not None:
        weight = weight.contiguous()
    kv_pool = kv_pool.contiguous()
    block_table = block_table.contiguous()
    context_lens = context_lens.contiguous()

    max_blocks = block_table.shape[1]
    if max_ctx_len is None:
        max_ctx_len = int(context_lens.max())
        if token_lengths:
            max_ctx_len //= 4
    if M == 0 or max_ctx_len == 0:
        return torch.empty((M, max_ctx_len), device=q_bf16.device, dtype=torch.float32)
    if fp8:
        capability = torch.cuda.get_device_capability(q_bf16.device)
        if (
            H not in (4, 8, 16, 32, 64)
            or D != 128
            or torch.version.hip is not None
            or capability < (8, 9)
        ):
            raise ValueError(
                "FP8 indexer needs SM89+, head dim 128 and 4–64 power-of-two heads"
            )
        from rtp_llm.models_py.kernels.cuda.qsa.indexer_tensorcore import (
            paged_indexer_mma,
        )

        block_m = min(64 // H, max(1, 16 // H, triton.next_power_of_2(next_n)))
        if capability[0] == 10 and H == 8 and next_n >= 128:
            block_m = 16
        return paged_indexer_mma(
            q_bf16,
            weight,
            kv_pool,
            block_table,
            context_lens,
            block_size=block_size,
            max_ctx_len=max_ctx_len,
            block_m=block_m,
            block_n=64 if next_n <= 4 else 128,
            token_lengths=token_lengths,
            counts_out=counts_out,
        )
    if (
        next_n >= 16
        and H == 4
        and D == 128
        and block_n == _BLOCK_N
        and torch.version.hip is None
        and torch.cuda.get_device_capability(q_bf16.device) == (12, 0)
    ):
        from rtp_llm.models_py.kernels.cuda.qsa.indexer_tensorcore import (
            paged_indexer_mma,
        )

        return paged_indexer_mma(
            q_bf16,
            weight,
            kv_pool,
            block_table,
            context_lens,
            block_size=block_size,
            max_ctx_len=max_ctx_len,
        )

    logits = torch.empty((M, max_ctx_len), device=q_bf16.device, dtype=torch.float32)
    # The flattened (batch, token) rows are contiguous, each with H * D values.
    grid = (M, triton.cdiv(max_ctx_len, block_n))
    _qsa_paged_score_kernel[grid](
        q_bf16,
        weight,
        kv_pool,
        block_table,
        context_lens.view(-1),
        logits,
        stride_q_row=H * D,
        max_ctx_len=max_ctx_len,
        max_blocks=max_blocks,
        pool_blocks=pool_blocks,
        next_n=next_n,
        H=H,
        D=D,
        block_size=block_size,
        BN=block_n,
    )
    return logits
