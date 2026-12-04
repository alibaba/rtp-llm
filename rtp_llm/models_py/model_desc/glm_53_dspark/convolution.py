"""Dynamic convolutions confined to individual DSpark proposal blocks."""

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _draft_block_conv_kernel(
        hidden_ptr,
        base_ptr,
        dyn_ptr,
        out_ptr,
        hidden_row_stride,
        dyn_row_stride,
        dyn_tap_stride,
        dyn_group_stride,
        out_row_stride,
        WIDTH: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        TAPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col_block = tl.program_id(1).to(tl.int64)
        cols = col_block * BLOCK_D + tl.arange(0, BLOCK_D)
        valid = cols < WIDTH
        pos_in_block = row % BLOCK_SIZE
        groups = cols // GROUP_SIZE

        out_dtype = hidden_ptr.dtype.element_ty
        x0 = tl.load(hidden_ptr + row * hidden_row_stride + cols, mask=valid, other=0)
        b0 = tl.load(base_ptr + cols, mask=valid, other=0)
        d0 = tl.load(
            dyn_ptr + row * dyn_row_stride + groups * dyn_group_stride,
            mask=valid,
            other=0,
        )
        c0 = (b0 + d0).to(out_dtype)
        acc = (c0 * x0).to(out_dtype)

        for tap in tl.static_range(1, TAPS):
            if pos_in_block >= tap:
                x_prev = tl.load(
                    hidden_ptr + (row - tap) * hidden_row_stride + cols,
                    mask=valid,
                    other=0,
                )
                b_tap = tl.load(base_ptr + tap * WIDTH + cols, mask=valid, other=0)
                d_tap = tl.load(
                    dyn_ptr
                    + row * dyn_row_stride
                    + tap * dyn_tap_stride
                    + groups * dyn_group_stride,
                    mask=valid,
                    other=0,
                )
                c_tap = (b_tap + d_tap).to(out_dtype)
                acc = (acc + (c_tap * x_prev).to(out_dtype)).to(out_dtype)

        tl.store(out_ptr + row * out_row_stride + cols, acc, mask=valid)


def _try_triton_convolve(
    hidden: torch.Tensor,
    base_side: torch.Tensor,
    dynamic: torch.Tensor,
    block_size: int,
    group_size: int,
    taps: int,
) -> torch.Tensor | None:
    if (
        triton is None
        or not hidden.is_cuda
        or torch.version.hip is not None
        or hidden.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or base_side.dtype != hidden.dtype
        or dynamic.dtype != hidden.dtype
        or base_side.device != hidden.device
        or dynamic.device != hidden.device
        or not base_side.is_contiguous()
        or hidden.stride(-1) != 1
        or taps > 8
    ):
        return None
    rows, width = hidden.shape
    out = torch.empty_like(hidden)
    if rows == 0:
        return out
    block_d = 256 if width >= 256 else max(16, triton.next_power_of_2(width))
    grid = (rows, triton.cdiv(width, block_d))
    _draft_block_conv_kernel[grid](
        hidden,
        base_side,
        dynamic,
        out,
        hidden.stride(0),
        dynamic.stride(0),
        dynamic.stride(1),
        dynamic.stride(2),
        out.stride(0),
        WIDTH=width,
        BLOCK_SIZE=block_size,
        GROUP_SIZE=group_size,
        TAPS=taps,
        BLOCK_D=block_d,
        num_warps=4,
        # Preserve the BF16 product rounding before each tap is accumulated.
        enable_fp_fusion=False,
    )
    return out


class DraftBlockConvolution(nn.Module):
    def __init__(self, base_kernel, projection, block_size, group_size):
        super().__init__()
        if base_kernel.ndim != 3 or base_kernel.shape[0] != 2:
            raise ValueError("draft convolution expects [2, taps, hidden] base kernel")
        _, taps, hidden = base_kernel.shape
        if block_size <= 0 or not 0 < taps <= block_size:
            raise ValueError("draft convolution taps must fit in a proposal block")
        if group_size <= 0 or hidden % group_size:
            raise ValueError("draft convolution groups must divide hidden size")
        self.groups = hidden // group_size
        if tuple(projection.shape) != (2 * taps * self.groups, hidden):
            raise ValueError("draft convolution projection shape does not match kernel")
        self.register_buffer("base_kernel", base_kernel.contiguous())
        self.register_buffer("projection", projection)
        self.block_size = block_size
        self.group_size = group_size
        self.taps = taps

    def _convolve(self, hidden, dynamic, side):
        # Each contiguous group of block_size rows belongs to one request.
        # Padding occurs inside this dimension, never across request boundaries.
        rows, width = hidden.shape
        if rows % self.block_size:
            raise ValueError("draft convolution requires complete proposal blocks")
        fused = _try_triton_convolve(
            hidden,
            self.base_kernel[side],
            dynamic,
            self.block_size,
            self.group_size,
            self.taps,
        )
        if fused is not None:
            return fused
        count = rows // self.block_size
        blocks = hidden.reshape(count, self.block_size, self.groups, self.group_size)
        delta = dynamic.reshape(count, self.block_size, self.taps, self.groups)
        base = self.base_kernel[side].reshape(
            1, 1, self.taps, self.groups, self.group_size
        )
        coeff = base + delta.unsqueeze(-1)
        result = coeff[:, :, 0] * blocks
        for tap in range(1, self.taps):
            shifted = F.pad(blocks[:, : self.block_size - tap], (0, 0, 0, 0, tap, 0))
            result = result + coeff[:, :, tap] * shifted
        return result.reshape(rows, width)

    def prepare(self, hidden):
        dynamic = F.linear(hidden, self.projection).reshape(
            hidden.shape[0], 2, self.taps, self.groups
        )
        return self._convolve(hidden, dynamic[:, 0], 0), dynamic[:, 1]

    def finish(self, hidden, output_kernel):
        # Reuse the kernel computed from the sublayer input.
        return self._convolve(hidden, output_kernel, 1)
