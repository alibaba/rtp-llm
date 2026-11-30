# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/modules/l2norm.py
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang


import torch
import triton
import triton.language as tl
from torch import nn

from rtp_llm.models_py.triton_kernels.fla.index import fast_launch_triton_kernel
from rtp_llm.models_py.triton_kernels.fla.utils import input_guard

BT_LIST = [8, 16, 32, 64, 128]


# @triton.autotune(
#     configs=[
#         triton.Config({}, num_warps=num_warps) for num_warps in [1, 2, 4, 8, 16, 32]
#     ],
#     key=["D"],
# )
@triton.jit
def l2norm_fwd_kernel1(
    x,
    y,
    D,
    BD: tl.constexpr,
    eps,
):
    i_t = tl.program_id(0).to(tl.int64)
    x += i_t * D
    y += i_t * D
    # Compute mean and variance
    cols = tl.arange(0, BD).to(tl.int64)
    mask = cols < D
    b_x = tl.load(x + cols, mask=mask, other=0.0).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=0)
    b_rstd = 1 / tl.sqrt(b_var + eps)
    # tl.store(Rstd + i_t, rstd)
    # Normalize and apply linear transformation
    b_y = b_x * b_rstd
    tl.store(y + cols, b_y, mask=mask)


@triton.jit(do_not_specialize=["T"])
def fused_l2norm_qk_kernel_small(
    q,
    k,
    q_out,
    k_out,
    eps,
    T,
    D,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)

    rows = i_t * BT + tl.arange(0, BT).to(tl.int64)
    cols = tl.arange(0, BD).to(tl.int64)
    row_mask = rows < T
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]
    offs = rows[:, None] * D + cols[None, :]

    b_q = tl.load(q + offs, mask=mask, other=0.0).to(tl.float32)
    b_q_var = tl.sum(b_q * b_q, axis=1)
    b_q_rstd = tl.math.rsqrt(b_q_var + eps)
    b_q_out = b_q * b_q_rstd[:, None]
    tl.store(q_out + offs, b_q_out.to(q_out.dtype.element_ty), mask=mask)

    b_k = tl.load(k + offs, mask=mask, other=0.0).to(tl.float32)
    b_k_var = tl.sum(b_k * b_k, axis=1)
    b_k_rstd = tl.math.rsqrt(b_k_var + eps)
    b_k_out = b_k * b_k_rstd[:, None]
    tl.store(k_out + offs, b_k_out.to(k_out.dtype.element_ty), mask=mask)


@triton.jit
def fused_l2norm_qk_kernel(
    q,
    k,
    q_out,
    k_out,
    D,
    BD: tl.constexpr,
    eps,
):
    i_t = tl.program_id(0).to(tl.int64)

    cols = tl.arange(0, BD).to(tl.int64)
    mask = cols < D
    offs = i_t * D + cols

    b_q = tl.load(q + offs, mask=mask, other=0.0).to(tl.float32)
    b_q_var = tl.sum(b_q * b_q, axis=0)
    b_q_rstd = tl.math.rsqrt(b_q_var + eps)
    b_q_out = b_q * b_q_rstd
    tl.store(q_out + offs, b_q_out.to(q_out.dtype.element_ty), mask=mask)

    b_k = tl.load(k + offs, mask=mask, other=0.0).to(tl.float32)
    b_k_var = tl.sum(b_k * b_k, axis=0)
    b_k_rstd = tl.math.rsqrt(b_k_var + eps)
    b_k_out = b_k * b_k_rstd
    tl.store(k_out + offs, b_k_out.to(k_out.dtype.element_ty), mask=mask)


# @triton.autotune(
#     configs=[
#         triton.Config({"BT": BT}, num_warps=num_warps)
#         for num_warps in [1, 2, 4, 8, 16]
#         for BT in BT_LIST
#     ],
#     key=["D", "NB"],
# )
@triton.jit
def l2norm_fwd_kernel(
    x,
    y,
    eps,
    NB: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    p_x_i0 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
    p_x_m0 = (p_x_i0 >= 0) & (p_x_i0 < (T))
    p_x_i1 = tl.arange(0, BD).to(tl.int64) + (0)
    p_x_m1 = (p_x_i1 >= 0) & (p_x_i1 < (D))
    p_x = (x) + p_x_i0[:, None] * (D) + p_x_i1[None, :] * (1)
    b_x = tl.load(p_x, mask=p_x_m0[:, None] & p_x_m1[None, :], other=0).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1)
    b_y = b_x / tl.sqrt(b_var + eps)[:, None]
    p_y_i0 = tl.arange(0, BT).to(tl.int64) + (i_t * BT)
    p_y_m0 = (p_y_i0 >= 0) & (p_y_i0 < (T))
    p_y_i1 = tl.arange(0, BD).to(tl.int64) + (0)
    p_y_m1 = (p_y_i1 >= 0) & (p_y_i1 < (D))
    p_y = (y) + p_y_i0[:, None] * (D) + p_y_i1[None, :] * (1)
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), mask=p_y_m0[:, None] & p_y_m1[None, :])


def l2norm_fwd(
    x: torch.Tensor, eps: float = 1e-6, output_dtype: torch.dtype | None = None
):
    x_shape_og = x.shape
    x = x.view(-1, x.shape[-1])
    # allocate output
    if output_dtype is None:
        y = torch.empty_like(x)
    else:
        y = torch.empty_like(x, dtype=output_dtype)
    assert y.stride(-1) == 1
    T, D = x.shape[0], x.shape[-1]
    # rstd = torch.empty((T,), dtype=torch.float32, device=x.device)
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer doesn't support feature dim >= 64KB.")

    # Not use this path since different batch will always go into compile， since T is different,
    # and compile time is too long (70ms) compared to kernel execution time (under 1ms)
    if D <= 512 and T <= 128:
        NB = triton.cdiv(T, 2048)

        def grid(meta):
            return (triton.cdiv(T, meta["BT"]),)

        l2norm_fwd_kernel[grid](
            x,
            y,
            eps,
            NB=NB,
            T=T,
            D=D,
            BD=BD,
            BT=16,
            num_warps=8,
            num_stages=3,
        )
    else:
        l2norm_fwd_kernel1[(T,)](
            x,
            y,
            eps=eps,
            D=D,
            BD=BD,
            num_warps=8,
            num_stages=3,
        )

    return y.view(x_shape_og)


@triton.jit(do_not_specialize=["M", "stride_row"])
def fused_scatter_qkv_l2norm_kernel(
    src_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    M,
    stride_row: tl.int64,
    eps,
    HG: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BT: tl.constexpr,
    G: tl.constexpr,
):
    i_m = tl.program_id(0).to(tl.int64)
    i_g = tl.program_id(1).to(tl.int64)

    rows = i_m * BT + tl.arange(0, BT).to(tl.int64)
    row_mask = rows < M
    src_row_base = src_ptr + rows[:, None] * stride_row

    cols_k = tl.arange(0, BK).to(tl.int64)
    k_mask = cols_k < K
    mask_qk = row_mask[:, None] & k_mask[None, :]

    q_dst_offs = (rows[:, None] * HG + i_g) * K + cols_k[None, :]
    b_q = tl.load(
        src_row_base + (i_g * K + cols_k[None, :]), mask=mask_qk, other=0.0
    ).to(tl.float32)
    b_q_rstd = tl.math.rsqrt(tl.sum(b_q * b_q, axis=1) + eps)
    b_q_out = (b_q * b_q_rstd[:, None]).to(q_ptr.dtype.element_ty)
    tl.store(q_ptr + q_dst_offs, b_q_out, mask=mask_qk)

    b_k = tl.load(
        src_row_base + ((HG + i_g) * K + cols_k[None, :]), mask=mask_qk, other=0.0
    ).to(tl.float32)
    b_k_rstd = tl.math.rsqrt(tl.sum(b_k * b_k, axis=1) + eps)
    b_k_out = (b_k * b_k_rstd[:, None]).to(k_ptr.dtype.element_ty)
    tl.store(k_ptr + q_dst_offs, b_k_out, mask=mask_qk)

    cols_v = tl.arange(0, BV).to(tl.int64)
    v_mask = cols_v < V
    mask_v = row_mask[:, None] & v_mask[None, :]
    v_src_base = 2 * HG * K
    for part in tl.static_range(G):
        i_hv = i_g * G + part
        b_v = tl.load(
            src_row_base + (v_src_base + i_hv * V + cols_v[None, :]),
            mask=mask_v,
            other=0.0,
        )
        v_dst_offs = (rows[:, None] * H + i_hv) * V + cols_v[None, :]
        tl.store(v_ptr + v_dst_offs, b_v, mask=mask_v)


def fused_scatter_qkv_l2norm(
    mixed_qkv: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float = 1e-6,
    block_t: int | None = None,
    num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split packed [Q|K|V] (M, 2*Hg*K + H*V) and L2-normalize Q and K in one pass."""
    assert mixed_qkv.dim() == 2 and mixed_qkv.stride(1) == 1, (
        f"mixed_qkv must be 2D with unit inner stride, got shape={tuple(mixed_qkv.shape)} "
        f"stride={mixed_qkv.stride()}"
    )
    assert num_k_heads > 0 and num_v_heads % num_k_heads == 0, (
        f"num_v_heads ({num_v_heads}) must be divisible by num_k_heads ({num_k_heads})"
    )
    M = mixed_qkv.shape[0]
    k_dim = num_k_heads * head_k_dim
    v_dim = num_v_heads * head_v_dim
    assert mixed_qkv.shape[1] == 2 * k_dim + v_dim, (
        f"expected last dim {2 * k_dim + v_dim}, got {mixed_qkv.shape[1]}"
    )

    dtype, device = mixed_qkv.dtype, mixed_qkv.device
    q = torch.empty((1, M, num_k_heads, head_k_dim), dtype=dtype, device=device)
    k = torch.empty((1, M, num_k_heads, head_k_dim), dtype=dtype, device=device)
    v = torch.empty((1, M, num_v_heads, head_v_dim), dtype=dtype, device=device)
    if M == 0:
        return q, k, v

    BK = triton.next_power_of_2(head_k_dim)
    BV = triton.next_power_of_2(head_v_dim)
    BT = block_t if block_t is not None else 4
    G = num_v_heads // num_k_heads
    gx = (M + BT - 1) // BT
    dev_idx = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    stream = torch.cuda.current_stream(dev_idx).cuda_stream
    align_mask = (
        int((mixed_qkv.data_ptr() & 15) == 0)
        | (int((q.data_ptr() & 15) == 0) << 1)
        | (int((k.data_ptr() & 15) == 0) << 2)
        | (int((v.data_ptr() & 15) == 0) << 3)
    )
    cache_key = (
        "fused_scatter_qkv_l2norm",
        dev_idx,
        dtype,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        eps,
        BT,
        num_warps,
        align_mask,
    )
    fast_launch_triton_kernel(
        fused_scatter_qkv_l2norm_kernel,
        cache_key,
        gx,
        num_k_heads,
        1,
        stream,
        (
            mixed_qkv,
            q,
            k,
            v,
            M,
            mixed_qkv.stride(0),
            eps,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            BK,
            BV,
            BT,
            G,
        ),
        num_warps=num_warps,
        num_stages=1,
    )
    return q, k, v


def fused_l2norm_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    eps: float = 1e-6,
    output_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert (
        q.shape == k.shape
    ), f"fused_l2norm_qk expects q and k to share shape, got {q.shape} vs {k.shape}"
    assert (
        q.dtype == k.dtype
    ), f"fused_l2norm_qk expects q and k to share dtype, got {q.dtype} vs {k.dtype}"
    shape_og = q.shape
    # Ensure contiguous storage before flattening: when Hg == 1 (local_num_k_heads == 1),
    # reshape(-1, K) on a split/strided [1, T, 1, K] view stays non-contiguous and breaks
    # row-offset assumptions in the fused Triton kernels.
    q_flat = q.contiguous().reshape(-1, q.shape[-1])
    k_flat = k.contiguous().reshape(-1, k.shape[-1])
    tokens, hidden_dim = q_flat.shape

    if output_dtype is None:
        q_out = torch.empty_like(q_flat)
        k_out = torch.empty_like(k_flat)
    else:
        q_out = torch.empty_like(q_flat, dtype=output_dtype)
        k_out = torch.empty_like(k_flat, dtype=output_dtype)
    assert q_out.stride(-1) == 1 and k_out.stride(-1) == 1

    MAX_FUSED_SIZE = 65536 // q.element_size()
    BLOCK_D = min(MAX_FUSED_SIZE, triton.next_power_of_2(hidden_dim))
    if hidden_dim > BLOCK_D:
        raise RuntimeError("This layer doesn't support feature dim >= 64KB.")

    # tokens, hidden_dim are runtime args of the BT-tiled kernel, so no recompile across batches.
    # BT-tiled is ~8x faster than the per-row kernel for prefill (tokens>>1) since the
    # per-row path uses 512 threads to process hidden_dim<=512 elements (under-utilized).
    if hidden_dim <= 512:
        BT = 8
        dev = q_flat.device
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        stream = torch.cuda.current_stream(dev_idx).cuda_stream
        align_mask = (
            int((q_flat.data_ptr() & 15) == 0)
            | (int((k_flat.data_ptr() & 15) == 0) << 1)
            | (int((q_out.data_ptr() & 15) == 0) << 2)
            | (int((k_out.data_ptr() & 15) == 0) << 3)
        )
        cache_key = (
            "fused_l2norm_qk_small",
            dev_idx,
            q_flat.dtype,
            q_out.dtype,
            hidden_dim,
            BLOCK_D,
            eps,
            BT,
            align_mask,
        )
        fast_launch_triton_kernel(
            fused_l2norm_qk_kernel_small,
            cache_key,
            triton.cdiv(tokens, BT),
            1,
            1,
            stream,
            (
                q_flat,
                k_flat,
                q_out,
                k_out,
                eps,
                tokens,
                hidden_dim,
                BT,
                BLOCK_D,
            ),
            num_warps=2,
            num_stages=1,
        )
    else:
        fused_l2norm_qk_kernel[(tokens,)](
            q_flat,
            k_flat,
            q_out,
            k_out,
            eps=eps,
            D=hidden_dim,
            BD=BLOCK_D,
            num_warps=8,
            num_stages=3,
        )

    return q_out.reshape(shape_og), k_out.reshape(shape_og)


class L2NormFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(ctx, x, eps=1e-6, output_dtype=None):
        return l2norm_fwd(x, eps, output_dtype)


def l2norm(
    x: torch.Tensor, eps: float = 1e-6, output_dtype: torch.dtype | None = None
) -> torch.Tensor:
    return L2NormFunction.apply(x, eps, output_dtype)


l2_norm = l2norm


class L2Norm(nn.Module):

    def __init__(self, eps: float = 1e-6, output_dtype: torch.dtype | None = None):
        super().__init__()
        self.eps = eps
        self.output_dtype = output_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l2norm(x, self.eps, self.output_dtype)
