"""Fused BF16-to-NVFP4 input packer for M3Pro MegaMoE."""

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _cast_e4m3_nearest(value):
    value = tl.minimum(tl.maximum(value, 1.0 / 512.0), 448.0)
    fp8 = value.to(tl.float8e4nv, fp_downcast_rounding="rtne")
    return fp8.to(tl.uint8, bitcast=True).to(tl.int32), fp8.to(tl.float32)


@triton.jit
def _e2m1_code(value):
    absolute = tl.minimum(tl.abs(value), 6.0)
    code = (absolute > 0.25).to(tl.int32)
    code += (absolute >= 0.75).to(tl.int32)
    code += (absolute > 1.25).to(tl.int32)
    code += (absolute >= 1.75).to(tl.int32)
    code += (absolute > 2.5).to(tl.int32)
    code += (absolute >= 3.5).to(tl.int32)
    code += (absolute > 5.0).to(tl.int32)
    sign = (value.to(tl.int32, bitcast=True) >> 31) & 1
    return code | (sign << 3)


@triton.jit(do_not_specialize=["rows"])
def _row_global_scale_kernel(
    x,
    output,
    rows,
    hidden: tl.constexpr,
    stride_row: tl.constexpr,
    block_hidden: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, block_hidden)
    mask = (row < rows) & (columns < hidden)
    values = tl.load(x + row * stride_row + columns, mask=mask, other=0.0).to(
        tl.float32
    )
    maximum = tl.maximum(tl.max(tl.abs(values), axis=0), 1.0e-30)
    tl.store(output + row, maximum / (6.0 * 448.0), mask=row < rows)


@triton.jit(do_not_specialize=["rows"])
def _pack_kernel(
    x,
    weights,
    indices,
    out_fp4,
    out_scale,
    out_global_scale,
    out_indices,
    out_weights,
    rows,
    hidden: tl.constexpr,
    topk: tl.constexpr,
    x_stride_row: tl.constexpr,
    weights_stride_row: tl.constexpr,
    indices_stride_row: tl.constexpr,
    fp4_stride_row: tl.constexpr,
    scale_stride_row: tl.constexpr,
    out_indices_stride_row: tl.constexpr,
    out_weights_stride_row: tl.constexpr,
    block_rows: tl.constexpr,
    block_topk: tl.constexpr,
):
    row_block = tl.program_id(0).to(tl.int64)
    dim_block = tl.program_id(1)
    row = row_block * block_rows + tl.arange(0, block_rows).to(tl.int64)
    valid_row = row < rows
    global_scale = tl.load(out_global_scale + row, mask=valid_row, other=1.0)
    packed_scale = tl.zeros((block_rows,), dtype=tl.int32)

    for scale_group in tl.static_range(4):
        columns = dim_block * 64 + scale_group * 16 + tl.arange(0, 16)
        mask = valid_row[:, None] & (columns[None, :] < hidden)
        values = tl.load(
            x + row[:, None] * x_stride_row + columns[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        maximum = tl.max(tl.abs(values), axis=1)
        scale_code, scale_value = _cast_e4m3_nearest(
            tl.div_rn(maximum / 6.0, global_scale)
        )
        packed_scale |= scale_code << (scale_group * 8)
        scale_inverse = tl.div_rn(tl.div_rn(1.0, global_scale), scale_value)
        codes = _e2m1_code(
            tl.maximum(tl.minimum(values * scale_inverse[:, None], 6.0), -6.0)
        )
        even, odd = tl.split(tl.reshape(codes, (block_rows, 8, 2)))
        output_columns = dim_block * 32 + scale_group * 8 + tl.arange(0, 8)
        tl.store(
            out_fp4 + row[:, None] * fp4_stride_row + output_columns[None, :],
            even | (odd << 4),
            mask=valid_row[:, None],
        )

    tl.store(
        out_scale + row * scale_stride_row + dim_block,
        packed_scale,
        mask=valid_row,
    )
    if dim_block == 0:
        router_column = tl.arange(0, block_topk)
        router_mask = valid_row[:, None] & (router_column[None, :] < topk)
        tl.store(
            out_weights
            + row[:, None] * out_weights_stride_row
            + router_column[None, :],
            tl.load(
                weights + row[:, None] * weights_stride_row + router_column[None, :],
                mask=router_mask,
                other=0.0,
            ),
            mask=router_mask,
        )
        tl.store(
            out_indices
            + row[:, None] * out_indices_stride_row
            + router_column[None, :],
            tl.load(
                indices + row[:, None] * indices_stride_row + router_column[None, :],
                mask=router_mask,
                other=-1,
            ),
            mask=router_mask,
        )


# Read once per process: A/B is a process restart with the same wheel, so the
# per-layer path never pays a `getenv`.
_MOE_PACK_FUSED_ENABLED = os.environ.get("RTP_LLM_M3PRO_MOE_PACK_FUSED", "0") == "1"

# Padded row width used for the group grid (hidden is 7168, 8192 is the next
# power of two covered by the masked loads).
FUSED_PACK_GROUPS = 8192 // 16


@triton.jit(do_not_specialize=["rows"])
def _fused_pack_kernel(
    x,
    weights,
    indices,
    out_fp4,
    out_scale,
    out_global_scale,
    out_indices,
    out_weights,
    rows,
    hidden: tl.constexpr,
    topk: tl.constexpr,
    x_stride_row: tl.constexpr,
    weights_stride_row: tl.constexpr,
    indices_stride_row: tl.constexpr,
    fp4_stride_row: tl.constexpr,
    scale_stride_row: tl.constexpr,
    out_indices_stride_row: tl.constexpr,
    out_weights_stride_row: tl.constexpr,
    groups: tl.constexpr,
    block_topk: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row < rows:
        group = tl.arange(0, groups)
        columns = group[:, None] * 16 + tl.arange(0, 16)[None, :]
        mask = columns < hidden
        values = tl.load(
            x + row * x_stride_row + columns, mask=mask, other=0.0
        ).to(tl.float32)
        absolute = tl.abs(values)
        maximum = tl.maximum(tl.max(absolute), 1.0e-30)
        global_scale = maximum / (6.0 * 448.0)
        tl.store(out_global_scale + row, global_scale)

        group_maximum = tl.max(absolute, axis=1)
        scale_code, scale_value = _cast_e4m3_nearest(
            tl.div_rn(group_maximum / 6.0, global_scale)
        )
        scale_inverse = tl.div_rn(tl.div_rn(1.0, global_scale), scale_value)
        codes = _e2m1_code(
            tl.maximum(tl.minimum(values * scale_inverse[:, None], 6.0), -6.0)
        )
        even, odd = tl.split(tl.reshape(codes, (groups, 8, 2)))
        fp4_columns = group[:, None] * 8 + tl.arange(0, 8)[None, :]
        tl.store(
            out_fp4 + row * fp4_stride_row + fp4_columns,
            even | (odd << 4),
            mask=fp4_columns < hidden // 2,
        )

        words = tl.reshape(scale_code, (groups // 4, 4))
        packed_scale = tl.sum(words << (tl.arange(0, 4)[None, :] * 8), axis=1)
        word_columns = tl.arange(0, groups // 4)
        tl.store(
            out_scale + row * scale_stride_row + word_columns,
            packed_scale,
            mask=word_columns < hidden // 64,
        )

        router_column = tl.arange(0, block_topk)
        router_mask = router_column < topk
        tl.store(
            out_weights
            + row * out_weights_stride_row
            + router_column,
            tl.load(
                weights + row * weights_stride_row + router_column,
                mask=router_mask,
                other=0.0,
            ),
            mask=router_mask,
        )
        tl.store(
            out_indices
            + row * out_indices_stride_row
            + router_column,
            tl.load(
                indices + row * indices_stride_row + router_column,
                mask=router_mask,
                other=-1,
            ),
            mask=router_mask,
        )


def _launch_fused_pack(x, weights, indices, buffer, out_fp4, out_scale,
                       out_global_scale, out_indices, out_weights) -> None:
    rows, hidden = x.shape
    topk = buffer.num_topk
    _fused_pack_kernel[(rows,)](
        x,
        weights,
        indices,
        out_fp4,
        out_scale,
        out_global_scale,
        out_indices,
        out_weights,
        rows,
        hidden,
        topk,
        x.stride(0),
        weights.stride(0),
        indices.stride(0),
        out_fp4.stride(0),
        out_scale.stride(0),
        out_indices.stride(0),
        out_weights.stride(0),
        groups=FUSED_PACK_GROUPS,
        block_topk=triton.next_power_of_2(topk),
        # Small batches are latency bound (few CTAs), so prefer more warps per
        # row; prefill is throughput bound and prefers fewer warps per CTA.
        num_warps=4 if rows >= 1024 else 8,
    )


def pack_m3pro_nvfp4_inputs(
    x: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    buffer,
) -> None:
    """Pack BF16 activations and routed Top4 into DeepGEMM's stable buffer."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError("M3Pro MegaMoE input must be CUDA BF16 [rows,7168]")
    rows, hidden = x.shape
    topk = buffer.num_topk
    if (
        hidden != 7168
        or topk != 4
        or weights.shape != (rows, topk)
        or indices.shape != (rows, topk)
    ):
        raise ValueError("M3Pro MegaMoE requires hidden=7168 and TopK=4")
    if weights.dtype != torch.float32 or indices.dtype != torch.int64:
        raise ValueError("M3Pro router requires FP32 weights and INT64 indices")
    if rows > buffer.num_max_tokens_per_rank:
        raise ValueError("M3Pro MegaMoE input exceeds buffer capacity")
    if rows == 0:
        return
    if (
        not x.is_contiguous()
        or not weights.is_contiguous()
        or not indices.is_contiguous()
    ):
        raise ValueError("M3Pro MegaMoE inputs must be contiguous")
    out_fp4 = buffer.x[:rows]
    out_scale = buffer.x_sf[:rows]
    out_global_scale = buffer.x_gsf[:rows]
    out_indices = buffer.topk_idx[:rows]
    out_weights = buffer.topk_weights[:rows]
    if any(
        tensor.device != x.device
        for tensor in (
            weights,
            indices,
            out_fp4,
            out_scale,
            out_global_scale,
            out_indices,
            out_weights,
        )
    ):
        raise ValueError("M3Pro MegaMoE inputs and buffer must share one device")
    expected = (
        out_fp4.shape == (rows, hidden // 2)
        and out_fp4.dtype == torch.int8
        and out_scale.shape == (rows, hidden // 64)
        and out_scale.dtype == torch.int32
        and out_global_scale.shape == (rows,)
        and out_global_scale.dtype == torch.float32
        and out_indices.shape == (rows, topk)
        and out_indices.dtype == torch.int64
        and out_weights.shape == (rows, topk)
        and out_weights.dtype == torch.float32
    )
    if not expected or any(
        not tensor.is_contiguous()
        for tensor in (out_fp4, out_scale, out_global_scale, out_indices, out_weights)
    ):
        raise ValueError("M3Pro MegaMoE buffer has incompatible geometry")
    if _MOE_PACK_FUSED_ENABLED:
        _launch_fused_pack(
            x,
            weights,
            indices,
            buffer,
            out_fp4,
            out_scale,
            out_global_scale,
            out_indices,
            out_weights,
        )
        return
    _row_global_scale_kernel[(rows,)](
        x,
        out_global_scale,
        rows,
        hidden,
        x.stride(0),
        block_hidden=triton.next_power_of_2(hidden),
        num_warps=8,
    )
    block_rows = 16 if rows >= 1024 else 4
    _pack_kernel[(triton.cdiv(rows, block_rows), hidden // 64)](
        x,
        weights,
        indices,
        out_fp4,
        out_scale,
        out_global_scale,
        out_indices,
        out_weights,
        rows,
        hidden,
        topk,
        x.stride(0),
        weights.stride(0),
        indices.stride(0),
        out_fp4.stride(0),
        out_scale.stride(0),
        out_indices.stride(0),
        out_weights.stride(0),
        block_rows=block_rows,
        block_topk=triton.next_power_of_2(topk),
        num_warps=4,
    )
