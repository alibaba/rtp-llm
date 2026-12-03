"""Triton helpers for packing DeepGEMM MegaMoE-SE inputs.

Routed input packing is mathematically identical to ordinary Mega MoE.  The SE
path additionally stages packed activation scales into the token-UTCCP layout
used by the in-kernel shared L1 GEMM.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only import
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def quantize_shared_mxfp8_groups(values, maximum):
        # Match FlashInfer's UE8M0 ceiling and clamp the stored zero-group scale to one.
        bits = (maximum * (1.0 / 448.0)).to(tl.uint32, bitcast=True)
        exponent = tl.minimum(
            ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.uint32), 254
        ).to(tl.int32)
        inverse_bits = tl.where(exponent == 0, 0, (254 - exponent) << 23)
        inverse = inverse_bits.to(tl.float32, bitcast=True)
        quantized = (
            tl.clamp(
                values * tl.expand_dims(inverse, -1),
                -448.0,
                448.0,
                propagate_nan=tl.PropagateNan.ALL,
            )
            .to(tl.float8e4nv)
            .to(tl.uint8, bitcast=True)
        )
        return quantized, tl.maximum(exponent, 1)

    @triton.jit(do_not_specialize=["tokens", "block_m", "aligned_block_m"])
    def _stage_shared_l1_scales_kernel(
        source_ptr,
        destination_ptr,
        tokens,
        block_m,
        aligned_block_m,
        source_stride_m,
        source_stride_k,
        destination_stride_m,
        destination_stride_k,
        BLOCK_ROWS: tl.constexpr,
    ):
        rows = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(
            tl.int64
        )
        packed_k = tl.program_id(1).to(tl.int64)
        mask = rows < tokens
        within = rows % block_m
        transformed = (
            rows // block_m * aligned_block_m
            + within // 128 * 128
            + (within % 32) * 4
            + (within % 128) // 32
        )
        values = tl.load(
            source_ptr + rows * source_stride_m + packed_k * source_stride_k,
            mask=mask,
            other=0,
        )
        tl.store(
            destination_ptr
            + transformed * destination_stride_m
            + packed_k * destination_stride_k,
            values,
            mask=mask,
        )

    @triton.jit(do_not_specialize=["rows"])
    def _pack_shared_l1_input_kernel(
        source,
        out_payload,
        out_scales,
        rows,
        hidden: tl.constexpr,
        block_m: tl.constexpr,
        aligned_m: tl.constexpr,
        scale_stride_m: tl.constexpr,
        scale_stride_k: tl.constexpr,
        tile_rows: tl.constexpr,
        tile_groups: tl.constexpr,
    ):
        tile = tl.program_id(0)
        within = tile % (aligned_m // tile_rows) * tile_rows + tl.arange(0, tile_rows)
        block = tile // (aligned_m // tile_rows)
        row = block.to(tl.int64) * block_m + within
        valid_row = (within < block_m) & (row < rows)

        groups = tl.program_id(1) * tile_groups + tl.arange(0, tile_groups)
        column = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
        valid_column = column < hidden
        values = tl.load(
            source + row[:, None, None] * hidden + column[None, :, :],
            mask=valid_row[:, None, None] & valid_column[None, :, :],
            other=0,
        ).to(tl.float32)
        maximum = tl.max(tl.abs(values), axis=2)
        quantized, e8m0 = quantize_shared_mxfp8_groups(values, maximum)
        tl.store(
            out_payload + row[:, None, None] * hidden + column[None, :, :],
            quantized,
            mask=valid_row[:, None, None] & valid_column[None, :, :],
        )

        packed = tl.sum(
            tl.reshape(
                e8m0 << ((groups % 4) * 8)[None, :], (tile_rows, tile_groups // 4, 4)
            ),
            axis=2,
        )
        storage_row = (
            block.to(tl.int64) * aligned_m
            + within // 128 * 128
            + (within % 32) * 4
            + (within % 128) // 32
        )
        packed_col = tl.program_id(1) * (tile_groups // 4) + tl.arange(
            0, tile_groups // 4
        )
        tl.store(
            out_scales
            + storage_row[:, None] * scale_stride_m
            + packed_col[None, :] * scale_stride_k,
            tl.where(valid_row[:, None], packed, 0),
            mask=packed_col[None, :] < hidden // 128,
        )


def try_pack_mega_moe_se_shared_l1_input(
    x: torch.Tensor, payload: torch.Tensor, scales: torch.Tensor, block_m: int
) -> bool:
    """Quantize the validated Prefill layout directly into the SE buffer."""
    rows, hidden = x.shape
    if (
        triton is None
        or rows < 4096
        or hidden != 7168
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous()
        or x.device != payload.device
        or x.device != scales.device
        or payload.dtype != torch.uint8
        or not payload.is_contiguous()
        or payload.ndim != 2
        or payload.shape[1] != hidden
        or payload.shape[0] < rows
        or scales.dtype != torch.int32
        or scales.ndim != 2
        or scales.shape[1] != hidden // 128
        or block_m not in (32, 64, 128, 192)
    ):
        return False
    aligned_m = triton.cdiv(block_m, 128) * 128
    blocks = triton.cdiv(rows, block_m)
    if scales.shape[0] < blocks * aligned_m:
        return False
    tile_rows = 8
    tile_groups = 16
    _pack_shared_l1_input_kernel[
        (blocks * (aligned_m // tile_rows), triton.cdiv(hidden, tile_groups * 32))
    ](
        x,
        payload,
        scales,
        rows,
        hidden,
        block_m,
        aligned_m,
        *scales.stride(),
        tile_rows,
        tile_groups,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return True


def stage_mega_moe_se_shared_l1_scales(
    source: torch.Tensor,
    destination: torch.Tensor,
    tokens: int,
    block_m: int,
) -> None:
    """Stage row-major packed K32 scales into DeepGEMM's shared-L1 layout.

    Active padding is zeroed first so reuse after a different token count or
    ``BLOCK_M`` cannot expose stale scale bytes to TMA loads.  Both operations
    run on the current PyTorch stream and are CUDA-graph safe.
    """

    if triton is None:
        raise RuntimeError("triton is unavailable")
    tokens = int(tokens)
    block_m = int(block_m)
    if source.dtype != torch.int32 or destination.dtype != torch.int32:
        raise TypeError(
            "MegaMoESE activation scales must be int32; "
            f"got source={source.dtype}, destination={destination.dtype}"
        )
    if not source.is_cuda or not destination.is_cuda:
        raise RuntimeError("MegaMoESE scale staging requires CUDA tensors")
    if source.dim() != 2 or destination.dim() != 2:
        raise ValueError("MegaMoESE scale tensors must both be rank 2")
    if tokens < 0 or tokens > source.size(0):
        raise ValueError(f"invalid tokens={tokens} for source rows={source.size(0)}")
    if source.size(1) != destination.size(1):
        raise ValueError(
            "MegaMoESE packed scale width mismatch: "
            f"source={source.size(1)}, destination={destination.size(1)}"
        )
    if block_m <= 0:
        raise ValueError(f"MegaMoESE BLOCK_M must be positive, got {block_m}")
    if tokens == 0:
        return

    aligned_block_m = ((block_m + 127) // 128) * 128
    active_rows = ((tokens + block_m - 1) // block_m) * aligned_block_m
    if active_rows > destination.size(0):
        raise RuntimeError(
            "MegaMoESE shared scale buffer is too small: "
            f"need rows={active_rows}, have rows={destination.size(0)}, "
            f"tokens={tokens}, block_m={block_m}"
        )
    destination[:active_rows].zero_()
    block_rows = 128
    grid = (triton.cdiv(tokens, block_rows), source.size(1))
    _stage_shared_l1_scales_kernel[grid](
        source,
        destination,
        tokens,
        block_m,
        aligned_block_m,
        source.stride(0),
        source.stride(1),
        destination.stride(0),
        destination.stride(1),
        BLOCK_ROWS=block_rows,
        num_warps=4,
    )


def fused_pack_mega_moe_se_inputs(
    x: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    out_fp8: torch.Tensor,
    out_sf: torch.Tensor,
    out_shared_l1_sf: torch.Tensor,
    out_indices: torch.Tensor,
    out_weights: torch.Tensor,
    block_m: int,
) -> None:
    """Pack routed fields, then stage the additional shared-L1 scale view."""

    from .mega_moe_input_pack import fused_pack_mega_moe_inputs

    fused_pack_mega_moe_inputs(
        x,
        weights,
        indices,
        out_fp8,
        out_sf,
        out_indices,
        out_weights,
    )
    stage_mega_moe_se_shared_l1_scales(
        out_sf,
        out_shared_l1_sf,
        x.size(0),
        block_m,
    )


__all__ = [
    "fused_pack_mega_moe_se_inputs",
    "stage_mega_moe_se_shared_l1_scales",
]
