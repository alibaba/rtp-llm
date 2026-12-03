"""Exact native dynamic FP8 quantization for measured small SM120 projections."""

import torch
import triton as tr
import triton.language as tl


@tr.jit
def _small_fp8_quant(
    x, q, scale, N: tl.constexpr, OUT: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(x + offsets, offsets < N, other=0).to(tl.float32)
    absolute = tl.abs(values)
    # CUDA fmaxf ignores NaNs during the native amax reduction.
    maximum = tl.max(tl.where(absolute == absolute, absolute, 0), 0)
    output_scale = maximum * (1.0 / 448.0)
    # The native CUDA build flushes subnormal FP32 scales to zero. Preserve
    # the stored scale itself, even when both paths quantize the values to zero.
    output_scale = tl.where(output_scale < 1.1754943508222875e-38, 0, output_scale)
    if tl.program_id(0) == 0:
        tl.store(scale, output_scale)
    inverse = tl.div_rn(1.0, tl.maximum(output_scale, 1.0e-9))

    # Replicate the small reduction across output tiles. This parallelizes the
    # padded GEMM rows without a second launch or an inter-CTA dependency.
    rows = tl.program_id(0) * 4096 + tl.arange(0, 4096)
    values = tl.load(x + rows, rows < N, other=0).to(tl.float32) * inverse
    # Native fmin(value, 448) maps NaNs, including Inf * 0, to positive 448.
    values = tl.where(values == values, values, 448.0)
    values = tl.maximum(-448.0, tl.minimum(448.0, values))
    tl.store(q + rows, tl.where(rows < N, values, 0).to(tl.float8e4nv), rows < OUT)


@tr.jit
def _tile_absmax(X, PARTS, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    val = tl.abs(tl.load(X + i, i < N, other=0).to(tl.float32))
    tl.store(PARTS + tl.program_id(0), tl.max(tl.where(val == val, val, 0.0), 0))


def try_tiled_fp8_quant(x, output=None):
    """Two launches for verification rows above the single-CTA reduction range."""
    if not (
        x.is_cuda
        and torch.version.hip is None
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.is_contiguous()
        and not x.requires_grad
        and 1 <= x.shape[0] <= 64
        and x.shape[1] in (320, 640, 2560, 10240)
        and not (x.numel() <= 65536 and x.shape[0] <= 32 and x.shape[1] != 640)
        and torch.cuda.get_device_capability(x.device) == (12, 0)
    ):
        return None
    from rtp_llm.models_py.triton_kernels.common.silu_fp8_quant import _partial_quant

    if output is None:
        output = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    elif not (
        output.device == x.device
        and output.dtype == torch.float8_e4m3fn
        and output.is_contiguous()
        and output.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
        and output.shape in (x.shape, (tr.cdiv(x.shape[0], 16) * 16, x.shape[1]))
    ):
        return None
    parts = tr.cdiv(x.numel(), 1024)
    amax = torch.empty(parts, device=x.device, dtype=torch.float32)
    scale = torch.empty(1, device=x.device, dtype=torch.float32)
    _tile_absmax[(parts,)](x, amax, x.numel(), 1024, num_warps=4)
    _partial_quant[(tr.cdiv(output.numel(), 1024),)](
        x,
        amax,
        output,
        scale,
        N=x.numel(),
        OUT=output.numel(),
        PARTS=parts,
        PTILE=tr.next_power_of_2(parts),
        BLOCK=1024,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output, scale


@tr.jit
def _silu_mul_fp8_quant(
    gate_up,
    q,
    scale,
    N: tl.constexpr,
    D: tl.constexpr,
    OUT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    row = offsets // D
    col = offsets % D
    gate = tl.load(gate_up + row * (2 * D) + col, offsets < N, other=0).to(tl.float32)
    up = tl.load(gate_up + row * (2 * D) + D + col, offsets < N, other=0).to(tl.float32)
    activated = ((gate * tl.sigmoid(gate)) * up).to(tl.bfloat16).to(tl.float32)
    absolute = tl.abs(activated)
    maximum = tl.max(tl.where(absolute == absolute, absolute, 0), 0)
    output_scale = maximum * (1.0 / 448.0)
    output_scale = tl.where(output_scale < 1.1754943508222875e-38, 0, output_scale)
    if tl.program_id(0) == 0:
        tl.store(scale, output_scale)
    inverse = tl.div_rn(1.0, tl.maximum(output_scale, 1.0e-9))

    positions = tl.program_id(0) * 4096 + tl.arange(0, 4096)
    row = positions // D
    col = positions % D
    gate = tl.load(gate_up + row * (2 * D) + col, positions < N, other=0).to(tl.float32)
    up = tl.load(gate_up + row * (2 * D) + D + col, positions < N, other=0).to(
        tl.float32
    )
    activated = ((gate * tl.sigmoid(gate)) * up).to(tl.bfloat16).to(tl.float32)
    values = activated * inverse
    values = tl.where(values == values, values, 448.0)
    values = tl.maximum(-448.0, tl.minimum(448.0, values))
    tl.store(
        q + positions,
        tl.where(positions < N, values, 0).to(tl.float8e4nv),
        positions < OUT,
    )


def try_silu_mul_fp8_quant(gate_up, *, output=None, pad_rows=False):
    """Fuse BF16 SiLU×Mul and dynamic FP8 quant for the small shared FFN."""
    if not (
        isinstance(gate_up, torch.Tensor)
        and gate_up.is_cuda
        and torch.version.hip is None
        and gate_up.dtype == torch.bfloat16
        and gate_up.ndim == 2
        and gate_up.is_contiguous()
        and (
            (gate_up.shape[1] in (160, 320, 640) and 1 <= gate_up.shape[0] <= 64)
            or (gate_up.shape[1] == 1280 and gate_up.shape[0] in (2, 4, 8, 12, 16))
        )
        and torch.cuda.get_device_capability(gate_up.device) == (12, 0)
    ):
        return None
    rows, width = gate_up.shape[0], gate_up.shape[1] // 2
    if output is not None and not (
        isinstance(output, torch.Tensor)
        and output.device == gate_up.device
        and output.dtype == torch.float8_e4m3fn
        and output.is_contiguous()
        and output.untyped_storage().data_ptr() != gate_up.untyped_storage().data_ptr()
        and tuple(output.shape) in ((rows, width), (tr.cdiv(rows, 16) * 16, width))
    ):
        return None
    if output is None:
        output_rows = tr.cdiv(rows, 16) * 16 if pad_rows else rows
        output = torch.empty(
            (output_rows, width), device=gate_up.device, dtype=torch.float8_e4m3fn
        )
    scale = torch.empty((1,), device=gate_up.device, dtype=torch.float32)
    block = tr.next_power_of_2(rows * width)
    _silu_mul_fp8_quant[(tr.cdiv(output.numel(), 4096),)](
        gate_up,
        output,
        scale,
        rows * width,
        width,
        output.numel(),
        block,
        num_warps=4 if block <= 4096 else 16,
        enable_fp_fusion=False,
    )
    return output, scale


def is_supported(x, output=None):
    if not (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and torch.version.hip is None
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.is_contiguous()
        and (1 <= x.shape[0] <= 32 or x.shape == (64, 320))
        and (
            x.shape[1] in (320, 2560, 10240)
            or (x.shape[1] == 640 and x.shape[0] in (4, 8, 12, 16))
        )
        and x.numel() <= 65536
        and torch.cuda.get_device_capability(x.device) == (12, 0)
    ):
        return False
    return output is None or (
        isinstance(output, torch.Tensor)
        and output.device == x.device
        and output.dtype == torch.float8_e4m3fn
        and output.is_contiguous()
        and output.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
        and tuple(output.shape)
        in (tuple(x.shape), (tr.cdiv(x.shape[0], 16) * 16, x.shape[1]))
    )


def try_small_fp8_quant(x, *, output=None):
    if not is_supported(x, output):
        return None
    if output is None:
        output = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty((1,), device=x.device, dtype=torch.float32)
    block = tr.next_power_of_2(x.numel())
    _small_fp8_quant[(tr.cdiv(output.numel(), 4096),)](
        x,
        output,
        scale,
        x.numel(),
        output.numel(),
        block,
        num_warps=4 if block <= 8192 else 16,
        enable_fp_fusion=False,
    )
    return output, scale
