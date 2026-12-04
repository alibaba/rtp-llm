# Copyright 2024 SGLang Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""GLM5.4 block FP8 linear with the source checkpoint's FP32 scales."""

import torch
import triton
import triton.language as tl


# Port of the row-major, non-UE8M0 path in SGLang
# kernels/jit/csrc/gemm/per_token_group_quant.cuh
# (SHA-256 efc657734c15f11245db7fb20d061aab9db5159e5e2d6755f78f1d7057450758).
@triton.jit
def _quantize_source_fp32_groups(
    X,
    Q,
    Scales,
    group_count,
    GROUP_SIZE: tl.constexpr,
    GROUPS_PER_BLOCK: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    block = tl.program_id(0)
    if USE_INT64_OFFSETS:
        block = block.to(tl.int64)
    groups = block * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)
    columns = tl.arange(0, GROUP_SIZE)
    offsets = groups[:, None] * GROUP_SIZE + columns[None, :]
    valid = groups < group_count
    values = tl.load(X + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(values), axis=1), 1e-10)
    scales = amax * (1.0 / 448.0)
    # The original CUDA JIT is compiled with --use_fast_math. Its quantization
    # multiplier is a direct division, independent of the stored FP32 scale.
    multipliers = tl.inline_asm_elementwise(
        "div.approx.ftz.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[tl.full((GROUPS_PER_BLOCK,), 448.0, tl.float32), amax],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    scaled = values * multipliers[:, None]
    if X.dtype.element_ty == tl.bfloat16:
        quantized = tl.clamp(scaled, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL)
    else:
        # The source FP16/FP32 path uses fminf(scaled, 448) before saturation.
        quantized = tl.maximum(tl.minimum(scaled, 448.0), -448.0)
    tl.store(Q + offsets, quantized.to(tl.float8e4nv), mask=valid[:, None])
    tl.store(Scales + groups, scales, mask=valid)


# The default Triton GEMM is copied from SGLang kernels/ops/gemm/fp8_kernel.py
# (SHA-256 bae5452f3efc70b7b82ce6ba4beff84c85c30057da047f127dc7560695ebc3b7).
@triton.jit
def _w8a8_block_fp8_matmul(
    # Pointers to inputs and output
    A,
    B,
    C,
    As,
    Bs,
    # Shape for matmul
    M,
    N,
    K,
    # Block size for block-wise quantization
    group_n,
    group_k,
    # Stride for inputs and output
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_As_m,
    stride_As_k,
    stride_Bs_k,
    stride_Bs_n,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    needs_masking: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr = False,
):
    """Triton-accelerated function used to perform linear operations (dot
    product) on input tensors `A` and `B` with block-wise quantization, and store the result in output
    tensor `C`.
    """

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    if USE_INT64_OFFSETS:
        pid_m = pid_m.to(tl.int64)
        pid_n = pid_n.to(tl.int64)
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    As_ptrs = As + offs_am * stride_As_m
    offs_bsn = offs_bn // group_n
    Bs_ptrs = Bs + offs_bsn * stride_Bs_n
    n_tiles_k_per_group_k = group_k // BLOCK_SIZE_K

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        if needs_masking:
            a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        else:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)

        a_s = tl.load(As_ptrs)
        b_s = tl.load(Bs_ptrs)

        scale_step_k = tl.where((k + 1) % n_tiles_k_per_group_k == 0, 1, 0)
        if USE_INT64_OFFSETS:
            scale_step_k = scale_step_k.to(tl.int64)
        accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
        As_ptrs += scale_step_k * stride_As_k
        Bs_ptrs += scale_step_k * stride_Bs_k

    if C.dtype.element_ty == tl.bfloat16:
        c = accumulator.to(tl.bfloat16)
    elif C.dtype.element_ty == tl.float16:
        c = accumulator.to(tl.float16)
    else:
        c = accumulator.to(tl.float32)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


def _needs_int64_gemm_offsets(x, weight, out, weight_scale):
    # Activations, weights and output are contiguous. The scale grid may be strided.
    last_scale_offset = (weight_scale.size(0) - 1) * weight_scale.stride(0) + (
        weight_scale.size(1) - 1
    ) * weight_scale.stride(1)
    return max(x.numel(), weight.numel(), out.numel()) >= 2**31 or (
        last_scale_offset >= 2**31
    )


def quantize_glm54_source_fp32(x: torch.Tensor):
    """Quantize one activation once for source-scale projections in one forward."""
    if x.ndim < 1 or not x.is_cuda or x.dtype not in (
        torch.bfloat16, torch.float16, torch.float32
    ):
        raise ValueError("Expected a floating CUDA activation")
    group_size = 128
    k = x.shape[-1]
    if k < 256 or k % group_size:
        raise ValueError("Expected at least two full 128-value groups")
    rows = x.numel() // k
    k_groups = k // group_size
    x_2d = x.reshape(rows, k).contiguous()
    x_fp8 = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=x.device)
    x_scale = torch.empty((rows, k_groups), dtype=torch.float32, device=x.device)
    groups_per_block = 4
    group_count = rows * k_groups
    if rows:
        _quantize_source_fp32_groups[(triton.cdiv(group_count, groups_per_block),)](
            x_2d,
            x_fp8,
            x_scale,
            group_count,
            GROUP_SIZE=group_size,
            GROUPS_PER_BLOCK=groups_per_block,
            USE_INT64_OFFSETS=x_fp8.numel() >= 2**31,
            num_warps=4,
        )

    return x_fp8, x_scale


def glm54_source_fp32_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    prepared: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Apply the source-scaled W8A8 projection to an unquantized activation."""
    if (
        x.ndim < 1
        or not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        raise ValueError("Expected a BF16, FP16 or FP32 CUDA activation")
    group_size = 128
    k = x.shape[-1]
    # The source uses a different whole-row quantizer at K == 128.
    if k < 2 * group_size or k % group_size:
        raise ValueError(
            "The activation width must contain at least two full 128-value groups"
        )
    if (
        weight.ndim != 2
        or weight.shape[0] <= 0
        or weight.shape[1] != k
        or weight.dtype != torch.float8_e4m3fn
        or weight.device != x.device
        or not weight.is_contiguous()
    ):
        raise ValueError("Expected contiguous E4M3FN weight [output_width, input_width]")
    n = weight.shape[0]
    k_groups = k // group_size
    if (
        weight_scale.shape != (triton.cdiv(n, group_size), k_groups)
        or weight_scale.dtype != torch.float32
        or weight_scale.device != x.device
    ):
        raise ValueError("Expected FP32 weight scales for 128x128 blocks")

    output_shape = (*x.shape[:-1], n)
    if out is None:
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
    elif (
        out.shape != output_shape
        or out.dtype != x.dtype
        or out.device != x.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "Expected a contiguous output with the projection shape and activation dtype"
        )
    rows = x.numel() // k
    if not rows:
        return out

    output = out.view(rows, n)
    if prepared is None:
        x_fp8, x_scale = quantize_glm54_source_fp32(x)
    else:
        x_fp8, x_scale = prepared
        if (
            x_fp8.shape != (rows, k) or x_fp8.dtype != torch.float8_e4m3fn
            or x_fp8.device != x.device or not x_fp8.is_contiguous()
            or x_scale.shape != (rows, k_groups) or x_scale.dtype != torch.float32
            or x_scale.device != x.device or not x_scale.is_contiguous()
        ):
            raise ValueError("Invalid source-FP32 quantized input")

    # Default source GEMM schedule for block size 128x128.
    block_m = 64
    grid = (triton.cdiv(rows, block_m) * triton.cdiv(n, group_size),)
    _w8a8_block_fp8_matmul[grid](
        x_fp8,
        weight,
        output,
        x_scale,
        weight_scale,
        rows,
        n,
        k,
        group_size,
        group_size,
        x_fp8.stride(0),
        x_fp8.stride(1),
        weight.stride(1),
        weight.stride(0),
        output.stride(0),
        output.stride(1),
        x_scale.stride(0),
        x_scale.stride(1),
        weight_scale.stride(1),
        weight_scale.stride(0),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=group_size,
        BLOCK_SIZE_K=group_size,
        GROUP_SIZE_M=32,
        needs_masking=False,
        USE_INT64_OFFSETS=_needs_int64_gemm_offsets(
            x_fp8, weight, output, weight_scale
        ),
        num_warps=4,
        num_stages=3,
    )
    if bias is not None:
        output.add_(bias)
    return out
