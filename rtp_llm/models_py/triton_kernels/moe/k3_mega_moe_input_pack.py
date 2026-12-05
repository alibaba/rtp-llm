"""K3-specific MegaMoE input packer with optional BF16 shared-expert staging.

K3's routed experts operate on a latent width ``D`` while the BF16 shared expert
consumes full hidden activations of width ``2 * D``. Keeping this vectorized
packer separate from ``mega_moe_input_pack.py`` isolates K3's ``[T, 2*D]``
shared-input staging, ``valid_mask`` padding, and ``int32`` routing IDs from
other MegaMoE models.
"""

from __future__ import annotations

import torch

from .mega_moe_input_pack import _validate_inputs

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only import fallback
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _pack_k3_mega_moe_inputs_kernel(
        x_ptr,
        weights_ptr,
        indices_ptr,
        out_fp8_ptr,
        out_sf_ptr,
        out_weights_ptr,
        out_indices_ptr,
        shared_input_ptr,
        shared_output_ptr,
        valid_mask_ptr,
        M,
        N: tl.constexpr,
        K: tl.constexpr,
        x_stride_m: tl.constexpr,
        weights_stride_m: tl.constexpr,
        indices_stride_m: tl.constexpr,
        out_stride_m: tl.constexpr,
        sf_stride_m: tl.constexpr,
        out_weights_stride_m: tl.constexpr,
        out_indices_stride_m: tl.constexpr,
        shared_input_stride_m: tl.constexpr,
        shared_output_stride_m: tl.constexpr,
        eps: tl.constexpr,
        fp8_max: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        HAS_VALID_MASK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        INDEX_64: tl.constexpr,
        SANITIZE_NON_FINITE: tl.constexpr = True,
    ):
        pid_m_blk = tl.program_id(0)
        pid_blk = tl.program_id(1)

        if INDEX_64:
            pid_m_blk = pid_m_blk.to(tl.int64)
        offs_m = pid_m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_128 = tl.arange(0, 128)
        row_mask = offs_m < M
        cols = pid_blk * 128 + offs_128
        mask = row_mask[:, None] & (cols[None, :] < N)
        x = tl.load(
            x_ptr + offs_m[:, None] * x_stride_m + cols[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        if SANITIZE_NON_FINITE:
            x = tl.where(tl.abs(x) < float("inf"), x, 0.0)

        # Quantize four E8M0 groups together so FP8 and scale stores remain
        # vectorized across the 128-column dispatch tile.
        groups = tl.reshape(x, (BLOCK_M, 4, 32))
        block_absmax = tl.maximum(tl.max(tl.abs(groups), axis=2), eps)
        scale_raw = block_absmax / fp8_max
        scale_raw_bits = scale_raw.to(tl.uint32, bitcast=True)
        exp = ((scale_raw_bits >> 23) & 0xFF) + ((scale_raw_bits & 0x7FFFFF) != 0)
        exp = tl.minimum(tl.maximum(exp, 1), 254)
        scale = (exp << 23).to(tl.float32, bitcast=True)
        q = tl.reshape(groups * (1.0 / scale)[:, :, None], (BLOCK_M, 128))
        tl.store(
            out_fp8_ptr + offs_m[:, None] * out_stride_m + cols[None, :],
            q.to(tl.float8e4nv),
            mask=mask,
        )
        scale_offsets = tl.arange(0, 4)
        packed = tl.sum(exp << (scale_offsets[None, :] * 8), axis=1).to(tl.int32)

        tl.store(
            out_sf_ptr + offs_m * sf_stride_m + pid_blk,
            packed,
            mask=row_mask,
        )

        if HAS_SHARED:
            shared_cols = pid_blk * 256 + tl.arange(0, 256)
            shared_mask = row_mask[:, None] & (shared_cols[None, :] < 2 * N)
            shared = tl.load(
                shared_input_ptr
                + offs_m[:, None] * shared_input_stride_m
                + shared_cols[None, :],
                mask=shared_mask,
                other=0,
            )
            if HAS_VALID_MASK:
                valid = tl.load(valid_mask_ptr + offs_m, mask=row_mask, other=0)
                shared = tl.where(valid[:, None], shared, 0)
            tl.store(
                shared_output_ptr
                + offs_m[:, None] * shared_output_stride_m
                + shared_cols[None, :],
                shared,
                mask=shared_mask,
            )

        if pid_blk == 0:
            router_offs = tl.arange(0, BLOCK_K)
            router_mask = row_mask[:, None] & (router_offs[None, :] < K)
            w = tl.load(
                weights_ptr + offs_m[:, None] * weights_stride_m + router_offs[None, :],
                mask=router_mask,
                other=0.0,
            )
            idx = tl.load(
                indices_ptr + offs_m[:, None] * indices_stride_m + router_offs[None, :],
                mask=router_mask,
                other=0,
            ).to(tl.int64)
            if HAS_VALID_MASK:
                valid = tl.load(valid_mask_ptr + offs_m, mask=row_mask, other=0)
                w = tl.where(valid[:, None], w, 0)
                # MegaMoE dispatch skips negative IDs, not zero-weight routes.
                idx = tl.where(valid[:, None], idx, -1)
            tl.store(
                out_weights_ptr
                + offs_m[:, None] * out_weights_stride_m
                + router_offs[None, :],
                w,
                mask=router_mask,
            )
            tl.store(
                out_indices_ptr
                + offs_m[:, None] * out_indices_stride_m
                + router_offs[None, :],
                idx,
                mask=router_mask,
            )


def fused_pack_k3_mega_moe_inputs(
    x: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    out_fp8: torch.Tensor,
    out_sf: torch.Tensor,
    out_indices: torch.Tensor,
    out_weights: torch.Tensor,
    *,
    sanitize_non_finite: bool = True,
    shared_input: torch.Tensor | None = None,
    shared_out: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> None:
    """Stage FP8 K3 MegaMoE inputs and optional BF16 shared-expert activations."""
    T, D, topk = _validate_inputs(
        x,
        weights,
        indices,
        out_fp8,
        out_sf,
        out_indices,
        out_weights,
        allow_int32_indices=True,
    )
    if (shared_input is None) != (shared_out is None):
        raise ValueError("shared_input and shared_out must be supplied together")
    if shared_input is not None:
        expected = (T, 2 * D)
        if (
            tuple(shared_input.shape) != expected
            or tuple(shared_out.shape) != expected
            or shared_input.dtype != torch.bfloat16
            or shared_out.dtype != torch.bfloat16
            or shared_input.device != x.device
            or shared_out.device != x.device
            or shared_input.stride(-1) != 1
            or shared_out.stride(-1) != 1
        ):
            raise ValueError(
                "fused shared input/output must be contiguous CUDA BF16 [T, 2*latent]"
            )
    if valid_mask is not None and (
        shared_input is None
        or tuple(valid_mask.shape) != (T,)
        or valid_mask.device != x.device
        or valid_mask.stride(-1) != 1
    ):
        raise ValueError(
            "valid_mask requires fused shared input and contiguous CUDA shape [T]"
        )
    if T == 0:
        return
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    block_k = triton.next_power_of_2(topk)
    block_m = 8 if T >= 2048 else 2
    grid = (triton.cdiv(T, block_m), triton.cdiv(D, 128))
    _pack_k3_mega_moe_inputs_kernel[grid](
        x,
        weights,
        indices,
        out_fp8,
        out_sf,
        out_weights,
        out_indices,
        shared_input if shared_input is not None else x,
        shared_out if shared_out is not None else x,
        valid_mask if valid_mask is not None else x,
        T,
        D,
        topk,
        x.stride(0),
        weights.stride(0),
        indices.stride(0),
        out_fp8.stride(0),
        out_sf.stride(0),
        out_weights.stride(0),
        out_indices.stride(0),
        shared_input.stride(0) if shared_input is not None else 0,
        shared_out.stride(0) if shared_out is not None else 0,
        1.0e-4,
        fp8_max,
        HAS_SHARED=shared_input is not None,
        HAS_VALID_MASK=valid_mask is not None,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        SANITIZE_NON_FINITE=sanitize_non_finite,
        # Shared gate/up buffers span 2*D columns and may have a padded row
        # stride; routing/output tensors also participate in row addressing.
        INDEX_64=T
        * max(
            x.stride(0),
            weights.stride(0),
            indices.stride(0),
            out_fp8.stride(0),
            out_sf.stride(0),
            out_weights.stride(0),
            out_indices.stride(0),
            shared_input.stride(0) if shared_input is not None else 0,
            shared_out.stride(0) if shared_out is not None else 0,
        )
        >= (1 << 31),
        num_warps=4,
    )
