"""Triton fused router, router GEMM, zero-expert residual, and ScMoE epilogue kernels."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Zero-copy BF16/FP16-load / FP32-accum router linear projection
# ---------------------------------------------------------------------------


@triton.jit
def _router_linear_small_m_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + offs_k
        k_mask = k_idx < K
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + k_idx[None, :] * stride_wk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)

    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _router_linear_bf16_split_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    IS_X_BF16: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + offs_k
        k_mask = k_idx < K
        x_val = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w_f32 = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + k_idx[None, :] * stride_wk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        # Split FP32 weight on the fly into hi+lo BF16 terms so Tensor Core
        # accumulation reaches ~1e-4 precision without materializing x.float().
        w0 = w_f32.to(tl.bfloat16)
        w1 = (w_f32 - w0.to(tl.float32)).to(tl.bfloat16)
        if IS_X_BF16:
            x0 = x_val.to(tl.bfloat16)
            acc = tl.dot(x0, tl.trans(w0), acc=acc)
            acc = tl.dot(x0, tl.trans(w1), acc=acc)
        else:
            x_f32 = x_val.to(tl.float32)
            x0 = x_f32.to(tl.bfloat16)
            x1 = (x_f32 - x0.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(x0, tl.trans(w0), acc=acc)
            acc = tl.dot(x0, tl.trans(w1), acc=acc)
            acc = tl.dot(x1, tl.trans(w0), acc=acc)

    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _router_linear_bf16_split_splitk_kernel(
    x_ptr,
    w_ptr,
    partial_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    IS_X_BF16: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    k_chunk = tl.cdiv(tl.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K
    k_start = pid_k * k_chunk
    k_end = tl.minimum(k_start + k_chunk, K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k0 = k_start
    while k0 < k_end:
        k_idx = k0 + offs_k
        k_mask = k_idx < k_end
        x_val = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w_f32 = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + k_idx[None, :] * stride_wk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        w0 = w_f32.to(tl.bfloat16)
        w1 = (w_f32 - w0.to(tl.float32)).to(tl.bfloat16)
        if IS_X_BF16:
            x0 = x_val.to(tl.bfloat16)
            acc = tl.dot(x0, tl.trans(w0), acc=acc)
            acc = tl.dot(x0, tl.trans(w1), acc=acc)
        else:
            x_f32 = x_val.to(tl.float32)
            x0 = x_f32.to(tl.bfloat16)
            x1 = (x_f32 - x0.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(x0, tl.trans(w0), acc=acc)
            acc = tl.dot(x0, tl.trans(w1), acc=acc)
            acc = tl.dot(x1, tl.trans(w0), acc=acc)
        k0 += BLOCK_K

    base = partial_ptr + pid_k.to(tl.int64) * (M * N)
    tl.store(
        base + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit(do_not_specialize=["MN"])
def _router_linear_reduce_splitk_kernel(
    partial_ptr,
    out_ptr,
    MN,
    SPLIT_K: tl.constexpr,
    BLOCK_MN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_MN + tl.arange(0, BLOCK_MN)
    mask = offs < MN
    acc = tl.zeros((BLOCK_MN,), dtype=tl.float32)
    mn64 = tl.full((), MN, tl.int64)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(partial_ptr + k * mn64 + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc, mask=mask)


@triton.jit
def _split_fp32_to_bf16_pair_t_kernel(
    w_ptr,  # [E, K] fp32
    w01_t_ptr,  # [K, 2*E] bf16
    E: tl.constexpr,
    K: tl.constexpr,
    stride_we: tl.constexpr,
    stride_ok: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_e = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    offs_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (offs_e[:, None] < E) & (offs_k[None, :] < K)
    w_f32 = tl.load(
        w_ptr + offs_e[:, None] * stride_we + offs_k[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    w0 = w_f32.to(tl.bfloat16)
    w1 = (w_f32 - w0.to(tl.float32)).to(tl.bfloat16)
    mask_t = (offs_k[:, None] < K) & (offs_e[None, :] < E)
    tl.store(
        w01_t_ptr + offs_k[:, None] * stride_ok + offs_e[None, :],
        tl.trans(w0),
        mask=mask_t,
    )
    tl.store(
        w01_t_ptr + offs_k[:, None] * stride_ok + (E + offs_e[None, :]),
        tl.trans(w1),
        mask=mask_t,
    )


@triton.jit
def _router_pair_add_kernel(
    y_ptr,
    out_ptr,
    N: tl.constexpr,
    stride_ym: tl.constexpr,
    stride_om: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    offs = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    base_y = y_ptr + row * stride_ym
    y0 = tl.load(base_y + offs, mask=mask, other=0.0)
    y1 = tl.load(base_y + N + offs, mask=mask, other=0.0)
    tl.store(out_ptr + row * stride_om + offs, y0 + y1, mask=mask)


_MM_OUT_FP32_OK: Optional[bool] = None


def _reduce_router_splitk(
    partial: torch.Tensor, m_tokens: int, n_experts: int, split_k: int
) -> torch.Tensor:
    out = torch.empty((m_tokens, n_experts), device=partial.device, dtype=torch.float32)
    mn = m_tokens * n_experts
    bmn = min(1024, max(32, triton.next_power_of_2(mn)))
    _router_linear_reduce_splitk_kernel[(triton.cdiv(mn, bmn),)](
        partial,
        out,
        mn,
        SPLIT_K=split_k,
        BLOCK_MN=bmn,
        num_warps=4,
    )
    return out


def _pair_add_fp32(y_pair: torch.Tensor, n_experts: int) -> torch.Tensor:
    m_tokens = y_pair.shape[0]
    out = torch.empty((m_tokens, n_experts), device=y_pair.device, dtype=torch.float32)
    block_n = 1024
    grid = (m_tokens, triton.cdiv(n_experts, block_n))
    _router_pair_add_kernel[grid](
        y_pair,
        out,
        N=n_experts,
        stride_ym=y_pair.stride(0),
        stride_om=out.stride(0),
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out


def fused_router_linear_fp32(
    hidden_states: torch.Tensor,
    gate_weight_t: torch.Tensor,
) -> torch.Tensor:
    """Compute ``F.linear(hidden_states.float(), gate_weight_t)`` without allocating ``hidden_states.float()``.

    Args:
        hidden_states: Input activations of shape ``[T, H]`` (BF16/FP16/FP32).
        gate_weight_t: Router weights of shape ``[E, H]`` (FP32, matching ``F.linear``).

    Returns:
        FP32 logits tensor of shape ``[T, E]``.
    """
    global _MM_OUT_FP32_OK

    if (
        hidden_states.dim() != 2
        or gate_weight_t.dim() != 2
        or hidden_states.shape[1] != gate_weight_t.shape[1]
    ):
        return F.linear(hidden_states.float(), gate_weight_t)

    m_tokens, k_dim = hidden_states.shape
    n_experts = gate_weight_t.shape[0]
    if m_tokens == 0:
        return torch.empty(
            (0, n_experts), device=hidden_states.device, dtype=torch.float32
        )

    supported_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    if (
        not hidden_states.is_cuda
        or not gate_weight_t.is_cuda
        or hidden_states.device != gate_weight_t.device
        or hidden_states.dtype not in supported_dtypes
        or gate_weight_t.dtype not in supported_dtypes
        or k_dim <= 0
        or n_experts <= 0
    ):
        return F.linear(hidden_states.float(), gate_weight_t)

    if (
        hidden_states.dtype == torch.float32
        and gate_weight_t.dtype == torch.float32
        and m_tokens > 8
    ):
        return F.linear(hidden_states, gate_weight_t)

    # M=1 single-token GEMV: cuBLAS SGEMV achieves peak HBM bandwidth at ~12 us.
    if m_tokens == 1:
        return F.linear(hidden_states.float(), gate_weight_t)

    if hidden_states.dtype == torch.float32:
        if m_tokens <= 8:
            out = torch.empty(
                (m_tokens, n_experts), device=hidden_states.device, dtype=torch.float32
            )
            block_m = triton.next_power_of_2(m_tokens)
            block_n = 4 if m_tokens <= 4 else 2
            block_k = min(512, max(16, triton.next_power_of_2(k_dim)))
            grid = (triton.cdiv(m_tokens, block_m), triton.cdiv(n_experts, block_n))
            _router_linear_small_m_kernel[grid](
                hidden_states,
                gate_weight_t,
                out,
                m_tokens,
                n_experts,
                k_dim,
                hidden_states.stride(0),
                hidden_states.stride(1),
                gate_weight_t.stride(0),
                gate_weight_t.stride(1),
                out.stride(0),
                out.stride(1),
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
            )
            return out
        return F.linear(hidden_states, gate_weight_t)

    is_x_bf16 = hidden_states.dtype == torch.bfloat16

    # Large prefill (M >= 256): split FP32 weights on the fly to [K, 2*E] BF16
    # and run a single SM103 UMMA torch.mm(..., out_dtype=fp32) + pair add.
    if (
        m_tokens >= 256
        and is_x_bf16
        and gate_weight_t.dtype == torch.float32
        and gate_weight_t.stride(1) == 1
        and k_dim >= 512
        and n_experts >= 64
        and _MM_OUT_FP32_OK is not False
    ):
        try:
            wt = torch.empty(
                (k_dim, 2 * n_experts),
                device=hidden_states.device,
                dtype=torch.bfloat16,
            )
            _split_fp32_to_bf16_pair_t_kernel[
                (triton.cdiv(n_experts, 32), triton.cdiv(k_dim, 64))
            ](
                gate_weight_t,
                wt,
                E=n_experts,
                K=k_dim,
                stride_we=gate_weight_t.stride(0),
                stride_ok=wt.stride(0),
                BLOCK_E=32,
                BLOCK_K=64,
                num_warps=4,
            )
            y_pair = torch.mm(hidden_states, wt, out_dtype=torch.float32)
            _MM_OUT_FP32_OK = True
            return _pair_add_fp32(y_pair, n_experts)
        except (TypeError, RuntimeError):
            _MM_OUT_FP32_OK = False

    # Small/medium batch (2 <= M <= 512): deterministic split-K BF16 hi+lo
    # Tensor Core GEMM + fused Triton reduction saturates all 148 SMs on SM103.
    if m_tokens <= 512 and k_dim >= 512:
        if m_tokens <= 16:
            block_m, block_n, block_k, split_k = 16, 32, 128, 8
        elif m_tokens <= 32:
            block_m, block_n, block_k, split_k = 32, 32, 128, 8
        elif m_tokens <= 128:
            block_m, block_n, block_k, split_k = 64, 32, 64, 4
        else:
            block_m, block_n, block_k, split_k = 128, 64, 64, 2
        max_splits = max(1, k_dim // block_k)
        split_k = min(split_k, max_splits)
        if split_k > 1:
            partial = torch.empty(
                (split_k, m_tokens, n_experts),
                device=hidden_states.device,
                dtype=torch.float32,
            )
            grid_sk = (
                triton.cdiv(m_tokens, block_m),
                triton.cdiv(n_experts, block_n),
                split_k,
            )
            _router_linear_bf16_split_splitk_kernel[grid_sk](
                hidden_states,
                gate_weight_t,
                partial,
                m_tokens,
                n_experts,
                k_dim,
                hidden_states.stride(0),
                hidden_states.stride(1),
                gate_weight_t.stride(0),
                gate_weight_t.stride(1),
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                SPLIT_K=split_k,
                IS_X_BF16=is_x_bf16,
                num_warps=4,
                num_stages=3,
            )
            return _reduce_router_splitk(partial, m_tokens, n_experts, split_k)

    if m_tokens <= 8:
        out = torch.empty(
            (m_tokens, n_experts), device=hidden_states.device, dtype=torch.float32
        )
        block_m = triton.next_power_of_2(m_tokens)
        block_n = 4 if m_tokens <= 4 else 2
        block_k = min(512, max(16, triton.next_power_of_2(k_dim)))
        grid = (triton.cdiv(m_tokens, block_m), triton.cdiv(n_experts, block_n))
        _router_linear_small_m_kernel[grid](
            hidden_states,
            gate_weight_t,
            out,
            m_tokens,
            n_experts,
            k_dim,
            hidden_states.stride(0),
            hidden_states.stride(1),
            gate_weight_t.stride(0),
            gate_weight_t.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
        )
        return out

    out = torch.empty(
        (m_tokens, n_experts), device=hidden_states.device, dtype=torch.float32
    )
    if m_tokens >= 128:
        block_m, block_n, num_warps = 128, 64, 8
    elif m_tokens <= 16:
        block_m, block_n, num_warps = 16, 64, 4
    elif m_tokens <= 64:
        block_m, block_n, num_warps = 32, 64, 4
    else:
        block_m, block_n, num_warps = 64, 64, 4
    block_k = 64
    grid_1d = (triton.cdiv(m_tokens, block_m) * triton.cdiv(n_experts, block_n),)
    _router_linear_bf16_split_kernel[grid_1d](
        hidden_states,
        gate_weight_t,
        out,
        m_tokens,
        n_experts,
        k_dim,
        hidden_states.stride(0),
        hidden_states.stride(1),
        gate_weight_t.stride(0),
        gate_weight_t.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=8,
        IS_X_BF16=is_x_bf16,
        num_warps=num_warps,
        num_stages=3,
    )
    return out


# ---------------------------------------------------------------------------
# Fused LongCat softmax top-k router + direct out_ids_dtype output
# ---------------------------------------------------------------------------


def is_supported(
    logits: torch.Tensor,
    e_score_correction_bias: Optional[torch.Tensor] = None,
    top_k: int = 12,
    zero_expert_type: str = "identity",
    out_ids_dtype: torch.dtype = torch.int32,
    pad_topk_to: int = 0,
) -> bool:
    """Return True when the Triton fused router supports the given inputs."""
    if out_ids_dtype not in (torch.int32, torch.int64):
        return False
    if not logits.is_cuda or logits.dim() != 2:
        return False
    if logits.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    num_experts = logits.shape[1]
    if top_k <= 0 or num_experts < top_k or num_experts > 2048:
        return False
    if pad_topk_to != 0 and (pad_topk_to < top_k or pad_topk_to > 64):
        return False
    if zero_expert_type not in ("identity", "drop"):
        return False
    if e_score_correction_bias is not None:
        if (
            not e_score_correction_bias.is_cuda
            or e_score_correction_bias.dim() != 1
            or e_score_correction_bias.shape[0] != num_experts
        ):
            return False
    return True


@triton.jit
def _longcat_router_kernel(
    logits_ptr,
    bias_ptr,
    out_weights_ptr,
    out_ids_ptr,
    out_zero_scale_ptr,
    stride_lm: tl.constexpr,
    stride_ln: tl.constexpr,
    stride_wm: tl.constexpr,
    stride_im: tl.constexpr,
    stride_zm: tl.constexpr,
    num_experts: tl.constexpr,
    n_routed_experts: tl.constexpr,
    zero_expert_num: tl.constexpr,
    routed_scaling_factor,
    zero_id_sentinel: tl.constexpr,
    TOP_K: tl.constexpr,
    OUT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IS_IDENTITY: tl.constexpr,
    OUT_INT64: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    valid = offs < num_experts

    x = tl.load(
        logits_ptr + row * stride_lm + offs * stride_ln,
        mask=valid,
        other=0.0,
    ).to(tl.float32)
    row_max = tl.max(tl.where(valid, x, float("-inf")), axis=0)
    exp_x = tl.where(valid, tl.exp(x - row_max), 0.0)
    denom = tl.sum(exp_x, axis=0)
    sig = exp_x / denom

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        choice = tl.where(valid, sig + bias, float("-inf"))
    else:
        choice = tl.where(valid, sig, float("-inf"))

    zero_acc = 0.0
    zero_end = n_routed_experts + zero_expert_num
    for k in tl.static_range(TOP_K):
        best_idx = tl.argmax(choice, axis=0)
        pick_mask = offs == best_idx
        sel_sig = tl.sum(tl.where(pick_mask, sig, 0.0), axis=0)
        w = sel_sig * routed_scaling_factor
        is_zero = (best_idx >= n_routed_experts) & (best_idx < zero_end)
        if IS_IDENTITY:
            zero_acc += tl.where(is_zero, w.to(tl.bfloat16).to(tl.float32), 0.0)
        out_w = tl.where(is_zero, 0.0, w).to(tl.float32)
        out_id = tl.where(is_zero, zero_id_sentinel, best_idx).to(
            tl.int64 if OUT_INT64 else tl.int32
        )
        tl.store(out_weights_ptr + row * stride_wm + k, out_w)
        tl.store(out_ids_ptr + row * stride_im + k, out_id)
        choice = tl.where(pick_mask, float("-inf"), choice)

    if OUT_K > TOP_K:
        pad_w = tl.full((), 0.0, tl.float32)
        pad_id = tl.full((), -1, tl.int64 if OUT_INT64 else tl.int32)
        for k in tl.static_range(TOP_K, OUT_K):
            tl.store(out_weights_ptr + row * stride_wm + k, pad_w)
            tl.store(out_ids_ptr + row * stride_im + k, pad_id)

    tl.store(out_zero_scale_ptr + row * stride_zm, zero_acc.to(tl.bfloat16))


def _eager_longcat_router(
    logits: torch.Tensor,
    e_score_correction_bias: Optional[torch.Tensor],
    top_k: int,
    n_routed_experts: int,
    zero_expert_num: int,
    routed_scaling_factor: float,
    zero_id_sentinel: int,
    zero_expert_type: str,
    out_ids_dtype: torch.dtype = torch.int32,
    pad_topk_to: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t_tokens = logits.shape[0]
    scores = torch.softmax(logits.float(), dim=-1)
    if e_score_correction_bias is not None:
        scores_for_choice = scores + e_score_correction_bias.float().unsqueeze(0)
    else:
        scores_for_choice = scores
    _, topk_idx = torch.topk(scores_for_choice, k=top_k, dim=-1, sorted=True)
    weights = torch.gather(scores, dim=1, index=topk_idx) * routed_scaling_factor
    zero_mask = (topk_idx >= n_routed_experts) & (
        topk_idx < n_routed_experts + zero_expert_num
    )
    if zero_expert_type == "identity":
        zero_scale = (
            (weights.to(torch.bfloat16) * zero_mask)
            .sum(dim=-1, keepdim=True)
            .to(torch.bfloat16)
        )
    else:
        zero_scale = torch.zeros(
            (t_tokens, 1), device=logits.device, dtype=torch.bfloat16
        )
    topk_weights = torch.where(zero_mask, torch.zeros_like(weights), weights).to(
        torch.float32
    )
    sentinel_tensor = torch.full_like(topk_idx, zero_id_sentinel)
    topk_ids = torch.where(zero_mask, sentinel_tensor, topk_idx).to(out_ids_dtype)
    out_k = max(top_k, int(pad_topk_to))
    if out_k > top_k:
        pad_cols = out_k - top_k
        topk_weights = F.pad(topk_weights, (0, pad_cols), value=0.0)
        topk_ids = F.pad(topk_ids, (0, pad_cols), value=-1)
    return topk_weights, topk_ids, zero_scale


def fused_longcat_router(
    logits: torch.Tensor,
    e_score_correction_bias: Optional[torch.Tensor] = None,
    top_k: int = 12,
    n_routed_experts: int = 768,
    zero_expert_num: int = 128,
    routed_scaling_factor: float = 9.0,
    zero_id_sentinel: int = -1,
    zero_expert_type: str = "identity",
    out_ids_dtype: torch.dtype = torch.int32,
    pad_topk_to: int = 0,
    use_routing_flash: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute LongCat softmax top-k routing and identity zero-expert residual scale.

    Args:
        logits: Router logits of shape ``[T, num_experts]``.
        e_score_correction_bias: Optional bias of shape ``[num_experts]``.
        top_k: Number of experts selected per token.
        n_routed_experts: Count of routed experts ``[0, n_routed_experts)``.
        zero_expert_num: Count of zero/identity experts ``[n_routed_experts, ...)``.
        routed_scaling_factor: Multiplier applied to unbiased softmax scores.
        zero_id_sentinel: Replacement expert id written for selected zero experts
            (pass ``0`` for ``ep_size == 1`` and ``-1`` for ``ep_size > 1``).
        zero_expert_type: ``"identity"`` or ``"drop"``.
        out_ids_dtype: Output dtype for ``topk_ids`` (``torch.int32`` or ``torch.int64``).
        pad_topk_to: Optional target width ``>= top_k`` to pad outputs in-kernel with
            ``0.0`` weights and ``-1`` expert IDs (``0`` disables padding).
        use_routing_flash: Use the specialized E=896 CUDA ``routing_flash`` kernel
            when eligible (default ``True``).

    Returns:
        ``(topk_weights [T, out_k] fp32, topk_ids [T, out_k] out_ids_dtype, zero_scale [T, 1] bf16)``.
    """
    t_tokens, num_experts = logits.shape
    out_k = max(top_k, int(pad_topk_to))
    if t_tokens == 0:
        return (
            torch.empty((0, out_k), device=logits.device, dtype=torch.float32),
            torch.empty((0, out_k), device=logits.device, dtype=out_ids_dtype),
            torch.empty((0, 1), device=logits.device, dtype=torch.bfloat16),
        )
    if not is_supported(
        logits,
        e_score_correction_bias=e_score_correction_bias,
        top_k=top_k,
        zero_expert_type=zero_expert_type,
        out_ids_dtype=out_ids_dtype,
        pad_topk_to=pad_topk_to,
    ):
        return _eager_longcat_router(
            logits,
            e_score_correction_bias,
            top_k,
            n_routed_experts,
            zero_expert_num,
            routed_scaling_factor,
            zero_id_sentinel,
            zero_expert_type,
            out_ids_dtype=out_ids_dtype,
            pad_topk_to=pad_topk_to,
        )

    out_weights = torch.empty(
        (t_tokens, out_k), device=logits.device, dtype=torch.float32
    )
    out_ids = torch.empty((t_tokens, out_k), device=logits.device, dtype=out_ids_dtype)
    out_zero_scale = torch.empty(
        (t_tokens, 1), device=logits.device, dtype=torch.bfloat16
    )

    if (
        use_routing_flash
        and pad_topk_to in (0, top_k)
        and zero_id_sentinel == -1
        and zero_expert_type == "identity"
        and e_score_correction_bias is not None
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and num_experts == 896
    ):
        try:
            from rtp_llm.ops import rtp_llm_ops

            handled = rtp_llm_ops.longcat_routing_flash(
                logits,
                e_score_correction_bias,
                out_ids[:, :top_k],
                out_weights[:, :top_k],
                out_zero_scale,
                n_routed_experts,
                routed_scaling_factor,
            )
        except (ImportError, AttributeError, RuntimeError):
            handled = False
        if handled:
            if out_k > top_k:
                out_weights[:, top_k:] = 0.0
                out_ids[:, top_k:] = -1
            return out_weights, out_ids, out_zero_scale

    block_n = triton.next_power_of_2(num_experts)
    has_bias = e_score_correction_bias is not None
    bias_ptr = (
        e_score_correction_bias.contiguous()
        if has_bias
        else logits  # unused when HAS_BIAS is False
    )

    _longcat_router_kernel[(t_tokens,)](
        logits,
        bias_ptr,
        out_weights,
        out_ids,
        out_zero_scale,
        logits.stride(0),
        logits.stride(1),
        out_weights.stride(0),
        out_ids.stride(0),
        out_zero_scale.stride(0),
        num_experts=num_experts,
        n_routed_experts=n_routed_experts,
        zero_expert_num=zero_expert_num,
        routed_scaling_factor=float(routed_scaling_factor),
        zero_id_sentinel=int(zero_id_sentinel),
        TOP_K=top_k,
        OUT_K=out_k,
        BLOCK_N=block_n,
        HAS_BIAS=has_bias,
        IS_IDENTITY=(zero_expert_type == "identity"),
        OUT_INT64=(out_ids_dtype == torch.int64),
    )
    return out_weights, out_ids, out_zero_scale


@triton.jit
def _longcat_router_pair_kernel(
    logits_pair_ptr,
    bias_ptr,
    out_weights_ptr,
    out_ids_ptr,
    out_zero_scale_ptr,
    stride_lm: tl.constexpr,
    stride_wm: tl.constexpr,
    stride_im: tl.constexpr,
    stride_zm: tl.constexpr,
    num_experts: tl.constexpr,
    n_routed_experts: tl.constexpr,
    zero_expert_num: tl.constexpr,
    routed_scaling_factor,
    zero_id_sentinel: tl.constexpr,
    TOP_K: tl.constexpr,
    OUT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IS_IDENTITY: tl.constexpr,
    OUT_INT64: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    valid = offs < num_experts

    base = logits_pair_ptr + row * stride_lm
    x0 = tl.load(base + offs, mask=valid, other=0.0).to(tl.float32)
    x1 = tl.load(base + num_experts + offs, mask=valid, other=0.0).to(tl.float32)
    x = x0 + x1
    row_max = tl.max(tl.where(valid, x, float("-inf")), axis=0)
    exp_x = tl.where(valid, tl.exp(x - row_max), 0.0)
    denom = tl.sum(exp_x, axis=0)
    sig = exp_x / denom

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        choice = tl.where(valid, sig + bias, float("-inf"))
    else:
        choice = tl.where(valid, sig, float("-inf"))

    zero_acc = 0.0
    zero_end = n_routed_experts + zero_expert_num
    for k in tl.static_range(TOP_K):
        best_idx = tl.argmax(choice, axis=0)
        pick_mask = offs == best_idx
        sel_sig = tl.sum(tl.where(pick_mask, sig, 0.0), axis=0)
        w = sel_sig * routed_scaling_factor
        is_zero = (best_idx >= n_routed_experts) & (best_idx < zero_end)
        if IS_IDENTITY:
            zero_acc += tl.where(is_zero, w.to(tl.bfloat16).to(tl.float32), 0.0)
        out_w = tl.where(is_zero, 0.0, w).to(tl.float32)
        out_id = tl.where(is_zero, zero_id_sentinel, best_idx).to(
            tl.int64 if OUT_INT64 else tl.int32
        )
        tl.store(out_weights_ptr + row * stride_wm + k, out_w)
        tl.store(out_ids_ptr + row * stride_im + k, out_id)
        choice = tl.where(pick_mask, float("-inf"), choice)

    if OUT_K > TOP_K:
        pad_w = tl.full((), 0.0, tl.float32)
        pad_id = tl.full((), -1, tl.int64 if OUT_INT64 else tl.int32)
        for k in tl.static_range(TOP_K, OUT_K):
            tl.store(out_weights_ptr + row * stride_wm + k, pad_w)
            tl.store(out_ids_ptr + row * stride_im + k, pad_id)

    tl.store(out_zero_scale_ptr + row * stride_zm, zero_acc.to(tl.bfloat16))


def fused_longcat_router_from_pair(
    logits_pair: torch.Tensor,
    e_score_correction_bias: Optional[torch.Tensor] = None,
    top_k: int = 12,
    n_routed_experts: int = 768,
    zero_expert_num: int = 128,
    routed_scaling_factor: float = 9.0,
    zero_id_sentinel: int = -1,
    zero_expert_type: str = "identity",
    out_ids_dtype: torch.dtype = torch.int32,
    pad_topk_to: int = 0,
    use_routing_flash: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused hi+lo pair-add + LongCat softmax top-k router directly from ``[T, 2*E]``."""
    t_tokens, double_experts = logits_pair.shape
    num_experts = double_experts // 2
    out_k = max(top_k, int(pad_topk_to))
    if t_tokens == 0:
        return (
            torch.empty((0, out_k), device=logits_pair.device, dtype=torch.float32),
            torch.empty((0, out_k), device=logits_pair.device, dtype=out_ids_dtype),
            torch.empty((0, 1), device=logits_pair.device, dtype=torch.bfloat16),
        )

    bias_ok = e_score_correction_bias is None or (
        e_score_correction_bias.is_cuda
        and e_score_correction_bias.dim() == 1
        and e_score_correction_bias.shape[0] == num_experts
    )
    can_pair_triton = (
        logits_pair.is_cuda
        and logits_pair.dim() == 2
        and logits_pair.stride(1) == 1
        and double_experts == 2 * num_experts
        and out_ids_dtype in (torch.int32, torch.int64)
        and 0 < top_k <= num_experts <= 2048
        and (pad_topk_to == 0 or top_k <= pad_topk_to <= 64)
        and zero_expert_type in ("identity", "drop")
        and bias_ok
    )

    if not can_pair_triton:
        logits = logits_pair[:, :num_experts] + logits_pair[:, num_experts:]
        return fused_longcat_router(
            logits,
            e_score_correction_bias=e_score_correction_bias,
            top_k=top_k,
            n_routed_experts=n_routed_experts,
            zero_expert_num=zero_expert_num,
            routed_scaling_factor=routed_scaling_factor,
            zero_id_sentinel=zero_id_sentinel,
            zero_expert_type=zero_expert_type,
            out_ids_dtype=out_ids_dtype,
            pad_topk_to=pad_topk_to,
            use_routing_flash=use_routing_flash,
        )

    # For very large prefills (T >= 2048) with E=896 flash-routing eligibility,
    # pair-add + C++ routing_flash beats single-warp Triton top-k loop.
    if (
        t_tokens >= 2048
        and use_routing_flash
        and pad_topk_to in (0, top_k)
        and zero_id_sentinel == -1
        and zero_expert_type == "identity"
        and e_score_correction_bias is not None
        and logits_pair.dtype == torch.float32
        and num_experts == 896
    ):
        logits = _pair_add_fp32(logits_pair, num_experts)
        return fused_longcat_router(
            logits,
            e_score_correction_bias=e_score_correction_bias,
            top_k=top_k,
            n_routed_experts=n_routed_experts,
            zero_expert_num=zero_expert_num,
            routed_scaling_factor=routed_scaling_factor,
            zero_id_sentinel=zero_id_sentinel,
            zero_expert_type=zero_expert_type,
            out_ids_dtype=out_ids_dtype,
            pad_topk_to=pad_topk_to,
            use_routing_flash=True,
        )

    out_weights = torch.empty(
        (t_tokens, out_k), device=logits_pair.device, dtype=torch.float32
    )
    out_ids = torch.empty(
        (t_tokens, out_k), device=logits_pair.device, dtype=out_ids_dtype
    )
    out_zero_scale = torch.empty(
        (t_tokens, 1), device=logits_pair.device, dtype=torch.bfloat16
    )
    block_n = triton.next_power_of_2(num_experts)
    has_bias = e_score_correction_bias is not None
    bias_ptr = e_score_correction_bias.contiguous() if has_bias else logits_pair

    _longcat_router_pair_kernel[(t_tokens,)](
        logits_pair,
        bias_ptr,
        out_weights,
        out_ids,
        out_zero_scale,
        logits_pair.stride(0),
        out_weights.stride(0),
        out_ids.stride(0),
        out_zero_scale.stride(0),
        num_experts=num_experts,
        n_routed_experts=n_routed_experts,
        zero_expert_num=zero_expert_num,
        routed_scaling_factor=float(routed_scaling_factor),
        zero_id_sentinel=int(zero_id_sentinel),
        TOP_K=top_k,
        OUT_K=out_k,
        BLOCK_N=block_n,
        HAS_BIAS=has_bias,
        IS_IDENTITY=(zero_expert_type == "identity"),
        OUT_INT64=(out_ids_dtype == torch.int64),
        num_warps=4,
    )
    return out_weights, out_ids, out_zero_scale


# ---------------------------------------------------------------------------
# Stream-safe non-aliasing Add+RMSNorm, zero-expert residual, 3-way add
# ---------------------------------------------------------------------------


@triton.jit
def _add_rmsnorm_kernel(
    a_ptr,
    b_ptr,
    w_ptr,
    added_ptr,
    normed_ptr,
    stride_am,
    stride_ak,
    stride_bm,
    stride_bk,
    stride_w,
    stride_add_m,
    stride_add_k,
    stride_norm_m,
    stride_norm_k,
    hidden_size: tl.constexpr,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    valid = offs < hidden_size

    a_val = tl.load(
        a_ptr + row * stride_am + offs * stride_ak, mask=valid, other=0.0
    ).to(tl.float32)
    b_val = tl.load(
        b_ptr + row * stride_bm + offs * stride_bk, mask=valid, other=0.0
    ).to(tl.float32)
    w_val = tl.load(w_ptr + offs * stride_w, mask=valid, other=0.0).to(tl.float32)

    s = a_val + b_val
    tl.store(
        added_ptr + row * stride_add_m + offs * stride_add_k,
        s.to(added_ptr.dtype.element_ty),
        mask=valid,
    )

    mean_sq = tl.sum(s * s, axis=0) / hidden_size
    rstd = tl.rsqrt(mean_sq + eps)
    normed = (s * rstd) * w_val
    tl.store(
        normed_ptr + row * stride_norm_m + offs * stride_norm_k,
        normed.to(normed_ptr.dtype.element_ty),
        mask=valid,
    )


def _eager_add_rmsnorm(
    a: torch.Tensor, b: torch.Tensor, weight: torch.Tensor, eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    s = a.float() + b.float()
    added = s.to(a.dtype)
    rstd = torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = (s * rstd * weight.float()).to(a.dtype)
    return added, normed


def fused_add_rmsnorm(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stream-safe non-aliasing ``(added = a + b, normed = RMSNorm(added, weight, eps))``."""
    if (
        a.shape != b.shape
        or a.dim() < 1
        or weight.dim() != 1
        or weight.shape[0] != a.shape[-1]
    ):
        return _eager_add_rmsnorm(a, b, weight, eps)

    hidden_size = a.shape[-1]
    if a.numel() == 0 or hidden_size == 0:
        return torch.empty_like(a), torch.empty_like(a)

    supported_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    can_triton = (
        a.is_cuda
        and b.is_cuda
        and weight.is_cuda
        and a.device == b.device == weight.device
        and a.dtype == b.dtype
        and a.dtype in supported_dtypes
        and weight.dtype in supported_dtypes
        and hidden_size <= 16384
    )
    if can_triton:
        if a.dim() == 2:
            a_2d, b_2d = a, b
        elif a.is_contiguous() and b.is_contiguous():
            a_2d = a.view(-1, hidden_size)
            b_2d = b.view(-1, hidden_size)
        else:
            can_triton = False

    if not can_triton:
        return _eager_add_rmsnorm(a, b, weight, eps)

    added = torch.empty_like(a)
    normed = torch.empty_like(a)
    added_2d = added if a.dim() == 2 else added.view(-1, hidden_size)
    normed_2d = normed if a.dim() == 2 else normed.view(-1, hidden_size)
    n_rows = a_2d.shape[0]
    block_n = triton.next_power_of_2(hidden_size)
    num_warps = 4 if block_n <= 2048 else (8 if block_n <= 8192 else 16)

    _add_rmsnorm_kernel[(n_rows,)](
        a_2d,
        b_2d,
        weight,
        added_2d,
        normed_2d,
        a_2d.stride(0),
        a_2d.stride(1),
        b_2d.stride(0),
        b_2d.stride(1),
        weight.stride(0),
        added_2d.stride(0),
        added_2d.stride(1),
        normed_2d.stride(0),
        normed_2d.stride(1),
        hidden_size=hidden_size,
        eps=float(eps),
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return added, normed


@triton.jit
def _zero_expert_residual_kernel(
    routed_ptr,
    x_ptr,
    scale_ptr,
    out_ptr,
    hidden_size,
    stride_rm,
    stride_rk,
    stride_xm,
    stride_xk,
    stride_zm,
    stride_om,
    stride_ok,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1)
    offs_k = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_k < hidden_size

    scale = tl.load(scale_ptr + row * stride_zm).to(tl.float32)
    r_val = tl.load(
        routed_ptr + row * stride_rm + offs_k * stride_rk, mask=mask, other=0.0
    ).to(tl.float32)
    x_val = tl.load(
        x_ptr + row * stride_xm + offs_k * stride_xk, mask=mask, other=0.0
    ).to(tl.float32)

    out = r_val + scale * x_val
    tl.store(
        out_ptr + row * stride_om + offs_k * stride_ok,
        out.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def _eager_zero_expert_residual(
    routed_out: torch.Tensor,
    hidden_states: torch.Tensor,
    zero_scale: torch.Tensor,
) -> torch.Tensor:
    scale = zero_scale.unsqueeze(-1) if zero_scale.dim() == 1 else zero_scale
    return (routed_out.float() + scale.float() * hidden_states.float()).to(
        routed_out.dtype
    )


def fused_zero_expert_residual(
    routed_out: torch.Tensor,
    hidden_states: torch.Tensor,
    zero_scale: torch.Tensor,
) -> torch.Tensor:
    """Compute ``routed_out + zero_scale * hidden_states`` in one fused kernel."""
    if routed_out.shape != hidden_states.shape or routed_out.dim() != 2:
        return _eager_zero_expert_residual(routed_out, hidden_states, zero_scale)

    t_tokens, hidden_size = routed_out.shape
    if t_tokens == 0 or hidden_size == 0:
        return torch.empty_like(routed_out)

    scale_ok = (zero_scale.dim() == 2 and zero_scale.shape == (t_tokens, 1)) or (
        zero_scale.dim() == 1 and zero_scale.shape[0] == t_tokens
    )
    supported_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    if (
        not scale_ok
        or not routed_out.is_cuda
        or not hidden_states.is_cuda
        or not zero_scale.is_cuda
        or not (routed_out.device == hidden_states.device == zero_scale.device)
        or routed_out.dtype != hidden_states.dtype
        or routed_out.dtype not in supported_dtypes
        or zero_scale.dtype not in supported_dtypes
    ):
        return _eager_zero_expert_residual(routed_out, hidden_states, zero_scale)

    out = torch.empty_like(routed_out)
    block_n = 256 if t_tokens <= 16 else 1024
    num_warps = 4 if block_n <= 256 else 8
    grid = (t_tokens, triton.cdiv(hidden_size, block_n))
    _zero_expert_residual_kernel[grid](
        routed_out,
        hidden_states,
        zero_scale,
        out,
        hidden_size,
        routed_out.stride(0),
        routed_out.stride(1),
        hidden_states.stride(0),
        hidden_states.stride(1),
        zero_scale.stride(0),
        out.stride(0),
        out.stride(1),
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return out


@triton.jit
def _scmoe_3way_add_1d_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    out_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    a_val = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b_val = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    c_val = tl.load(c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = a_val + b_val + c_val
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _scmoe_3way_add_2d_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    out_ptr,
    n_cols,
    stride_am,
    stride_ak,
    stride_bm,
    stride_bk,
    stride_cm,
    stride_ck,
    stride_om,
    stride_ok,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1)
    offs_k = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_k < n_cols
    a_val = tl.load(
        a_ptr + row * stride_am + offs_k * stride_ak, mask=mask, other=0.0
    ).to(tl.float32)
    b_val = tl.load(
        b_ptr + row * stride_bm + offs_k * stride_bk, mask=mask, other=0.0
    ).to(tl.float32)
    c_val = tl.load(
        c_ptr + row * stride_cm + offs_k * stride_ck, mask=mask, other=0.0
    ).to(tl.float32)
    out = a_val + b_val + c_val
    tl.store(
        out_ptr + row * stride_om + offs_k * stride_ok,
        out.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _scmoe_3way_add_zero_contig_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    x_ptr,
    scale_ptr,
    out_ptr,
    n_cols,
    stride_am,
    stride_bm,
    stride_cm,
    stride_xm,
    stride_zm,
    stride_om,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1)
    offs_k = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_k < n_cols
    scale = tl.load(scale_ptr + row * stride_zm).to(tl.float32)
    a_val = tl.load(a_ptr + row * stride_am + offs_k, mask=mask, other=0.0).to(
        tl.float32
    )
    b_val = tl.load(b_ptr + row * stride_bm + offs_k, mask=mask, other=0.0).to(
        tl.float32
    )
    c_val = tl.load(c_ptr + row * stride_cm + offs_k, mask=mask, other=0.0).to(
        tl.float32
    )
    x_val = tl.load(x_ptr + row * stride_xm + offs_k, mask=mask, other=0.0).to(
        tl.float32
    )
    out = a_val + b_val + c_val + scale * x_val
    tl.store(
        out_ptr + row * stride_om + offs_k,
        out.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _scmoe_3way_add_zero_2d_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    x_ptr,
    scale_ptr,
    out_ptr,
    n_cols,
    stride_am,
    stride_ak,
    stride_bm,
    stride_bk,
    stride_cm,
    stride_ck,
    stride_xm,
    stride_xk,
    stride_zm,
    stride_om,
    stride_ok,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1)
    offs_k = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_k < n_cols
    scale = tl.load(scale_ptr + row * stride_zm).to(tl.float32)
    a_val = tl.load(
        a_ptr + row * stride_am + offs_k * stride_ak, mask=mask, other=0.0
    ).to(tl.float32)
    b_val = tl.load(
        b_ptr + row * stride_bm + offs_k * stride_bk, mask=mask, other=0.0
    ).to(tl.float32)
    c_val = tl.load(
        c_ptr + row * stride_cm + offs_k * stride_ck, mask=mask, other=0.0
    ).to(tl.float32)
    x_val = tl.load(
        x_ptr + row * stride_xm + offs_k * stride_xk, mask=mask, other=0.0
    ).to(tl.float32)
    out = a_val + b_val + c_val + scale * x_val
    tl.store(
        out_ptr + row * stride_om + offs_k * stride_ok,
        out.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def _eager_scmoe_3way_add(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    zero_x: Optional[torch.Tensor] = None,
    zero_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    out = a.float() + b.float() + c.float()
    if zero_x is not None and zero_scale is not None:
        scale = zero_scale.unsqueeze(-1) if zero_scale.dim() == 1 else zero_scale
        out = out + scale.float() * zero_x.float()
    return out.to(a.dtype)


def fused_scmoe_3way_add(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    zero_x: Optional[torch.Tensor] = None,
    zero_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute ``a + b + c [+ zero_scale * zero_x]`` in one fused kernel."""
    has_zero = zero_x is not None and zero_scale is not None
    if not (a.shape == b.shape == c.shape):
        return _eager_scmoe_3way_add(a, b, c, zero_x=zero_x, zero_scale=zero_scale)
    if has_zero and zero_x.shape != a.shape:
        return _eager_scmoe_3way_add(a, b, c, zero_x=zero_x, zero_scale=zero_scale)
    numel = a.numel()
    if numel == 0:
        return torch.empty_like(a)

    supported_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    if (
        not (a.is_cuda and b.is_cuda and c.is_cuda)
        or not (a.device == b.device == c.device)
        or not (a.dtype == b.dtype == c.dtype)
        or a.dtype not in supported_dtypes
    ):
        return _eager_scmoe_3way_add(a, b, c, zero_x=zero_x, zero_scale=zero_scale)

    if has_zero:
        assert zero_x is not None and zero_scale is not None
        if a.dim() != 2:
            return _eager_scmoe_3way_add(a, b, c, zero_x=zero_x, zero_scale=zero_scale)
        n_rows, n_cols = a.shape
        scale_ok = (zero_scale.dim() == 2 and zero_scale.shape == (n_rows, 1)) or (
            zero_scale.dim() == 1 and zero_scale.shape[0] == n_rows
        )
        if (
            not scale_ok
            or not zero_x.is_cuda
            or not zero_scale.is_cuda
            or not (a.device == zero_x.device == zero_scale.device)
            or zero_x.dtype != a.dtype
            or zero_scale.dtype not in supported_dtypes
        ):
            return _eager_scmoe_3way_add(a, b, c, zero_x=zero_x, zero_scale=zero_scale)

        out = torch.empty_like(a)
        block_n = 256 if n_rows <= 16 else 1024
        num_warps = 4 if block_n <= 256 else 8
        grid = (n_rows, triton.cdiv(n_cols, block_n))
        if (
            a.stride(1) == 1
            and b.stride(1) == 1
            and c.stride(1) == 1
            and zero_x.stride(1) == 1
            and out.stride(1) == 1
        ):
            _scmoe_3way_add_zero_contig_kernel[grid](
                a,
                b,
                c,
                zero_x,
                zero_scale,
                out,
                n_cols,
                a.stride(0),
                b.stride(0),
                c.stride(0),
                zero_x.stride(0),
                zero_scale.stride(0),
                out.stride(0),
                BLOCK_N=block_n,
                num_warps=num_warps,
            )
            return out
        _scmoe_3way_add_zero_2d_kernel[grid](
            a,
            b,
            c,
            zero_x,
            zero_scale,
            out,
            n_cols,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            zero_x.stride(0),
            zero_x.stride(1),
            zero_scale.stride(0),
            out.stride(0),
            out.stride(1),
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
        return out

    out = torch.empty_like(a)
    if a.is_contiguous() and b.is_contiguous() and c.is_contiguous():
        block_size = 256 if numel <= 16384 else 1024
        num_warps = 4 if block_size <= 256 else 8
        grid = (triton.cdiv(numel, block_size),)
        _scmoe_3way_add_1d_kernel[grid](
            a, b, c, out, numel, BLOCK_SIZE=block_size, num_warps=num_warps
        )
        return out

    if a.dim() == 2:
        n_rows, n_cols = a.shape
        block_n = 256 if n_rows <= 16 else 1024
        num_warps = 4 if block_n <= 256 else 8
        grid = (n_rows, triton.cdiv(n_cols, block_n))
        _scmoe_3way_add_2d_kernel[grid](
            a,
            b,
            c,
            out,
            n_cols,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
        return out

    return _eager_scmoe_3way_add(a, b, c)


@triton.jit
def _scmoe_3way_add_rmsnorm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    x_ptr,
    scale_ptr,
    w_ptr,
    sum_ptr,
    norm_ptr,
    stride_am,
    stride_bm,
    stride_cm,
    stride_xm,
    stride_zm,
    stride_sm,
    stride_nm,
    hidden_size: tl.constexpr,
    eps,
    BLOCK_N: tl.constexpr,
    HAS_ZERO: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    valid = offs < hidden_size

    a_val = tl.load(a_ptr + row * stride_am + offs, mask=valid, other=0.0).to(
        tl.float32
    )
    b_val = tl.load(b_ptr + row * stride_bm + offs, mask=valid, other=0.0).to(
        tl.float32
    )
    c_val = tl.load(c_ptr + row * stride_cm + offs, mask=valid, other=0.0).to(
        tl.float32
    )
    s = a_val + b_val + c_val
    if HAS_ZERO:
        z_scale = tl.load(scale_ptr + row * stride_zm).to(tl.float32)
        x_val = tl.load(x_ptr + row * stride_xm + offs, mask=valid, other=0.0).to(
            tl.float32
        )
        s = s + z_scale * x_val

    s_out = s.to(sum_ptr.dtype.element_ty)
    tl.store(sum_ptr + row * stride_sm + offs, s_out, mask=valid)

    # Preserve exact BF16/FP16 boundary rounding matching standalone RMSNorm(summed).
    s_norm = s_out.to(tl.float32)
    w_val = tl.load(w_ptr + offs, mask=valid, other=0.0).to(tl.float32)
    mean_sq = tl.sum(s_norm * s_norm, axis=0) / hidden_size
    rstd = tl.rsqrt(mean_sq + eps)
    normed = (s_norm * rstd) * w_val
    tl.store(
        norm_ptr + row * stride_nm + offs,
        normed.to(norm_ptr.dtype.element_ty),
        mask=valid,
    )


def _eager_scmoe_3way_add_rmsnorm(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    zero_x: Optional[torch.Tensor] = None,
    zero_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    summed = _eager_scmoe_3way_add(a, b, c, zero_x=zero_x, zero_scale=zero_scale)
    s_f = summed.float()
    rstd = torch.rsqrt(s_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = (s_f * rstd * weight.float()).to(summed.dtype)
    return summed, normed


def fused_scmoe_3way_add_rmsnorm(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    zero_x: Optional[torch.Tensor] = None,
    zero_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused cross-layer epilogue: ``(summed = a + b + c [+ zero_scale*zero_x], RMSNorm(summed, weight, eps))``.

    Eliminates the next layer's ``input_layernorm_0`` (or final ``self.norm``)
    HBM read pass and kernel launch while still materializing the exact unnormed
    residual stream for auxiliary hidden-state capture.
    """
    has_zero = zero_x is not None and zero_scale is not None
    if (
        not (a.shape == b.shape == c.shape)
        or a.dim() != 2
        or weight.dim() != 1
        or weight.shape[0] != a.shape[-1]
    ):
        return _eager_scmoe_3way_add_rmsnorm(
            a, b, c, weight, eps, zero_x=zero_x, zero_scale=zero_scale
        )
    if has_zero:
        assert zero_x is not None and zero_scale is not None
        if zero_x.shape != a.shape:
            return _eager_scmoe_3way_add_rmsnorm(
                a, b, c, weight, eps, zero_x=zero_x, zero_scale=zero_scale
            )

    n_rows, hidden_size = a.shape
    if n_rows == 0 or hidden_size == 0:
        return torch.empty_like(a), torch.empty_like(a)

    supported_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    can_triton = (
        a.is_cuda
        and b.is_cuda
        and c.is_cuda
        and weight.is_cuda
        and (a.device == b.device == c.device == weight.device)
        and (a.dtype == b.dtype == c.dtype)
        and a.dtype in supported_dtypes
        and weight.dtype in supported_dtypes
        and a.stride(1) == 1
        and b.stride(1) == 1
        and c.stride(1) == 1
        and weight.stride(0) == 1
        and hidden_size <= 16384
    )
    if can_triton and has_zero:
        assert zero_x is not None and zero_scale is not None
        scale_ok = (zero_scale.dim() == 2 and zero_scale.shape == (n_rows, 1)) or (
            zero_scale.dim() == 1 and zero_scale.shape[0] == n_rows
        )
        can_triton = (
            scale_ok
            and zero_x.is_cuda
            and zero_scale.is_cuda
            and (a.device == zero_x.device == zero_scale.device)
            and zero_x.dtype == a.dtype
            and zero_scale.dtype in supported_dtypes
            and zero_x.stride(1) == 1
        )

    if not can_triton:
        return _eager_scmoe_3way_add_rmsnorm(
            a, b, c, weight, eps, zero_x=zero_x, zero_scale=zero_scale
        )

    summed = torch.empty_like(a)
    normed = torch.empty_like(a)
    block_n = triton.next_power_of_2(hidden_size)
    num_warps = 4 if block_n <= 2048 else (8 if block_n <= 8192 else 16)
    x_arg = zero_x if has_zero and zero_x is not None else a
    s_arg = zero_scale if has_zero and zero_scale is not None else weight
    stride_xm = x_arg.stride(0) if has_zero else 0
    stride_zm = s_arg.stride(0) if has_zero else 0

    _scmoe_3way_add_rmsnorm_kernel[(n_rows,)](
        a,
        b,
        c,
        x_arg,
        s_arg,
        weight,
        summed,
        normed,
        a.stride(0),
        b.stride(0),
        c.stride(0),
        stride_xm,
        stride_zm,
        summed.stride(0),
        normed.stride(0),
        hidden_size=hidden_size,
        eps=float(eps),
        BLOCK_N=block_n,
        HAS_ZERO=has_zero,
        num_warps=num_warps,
    )
    return summed, normed
