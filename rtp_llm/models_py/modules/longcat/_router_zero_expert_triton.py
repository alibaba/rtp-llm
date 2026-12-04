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
def _router_linear_bf16_split_kernel(
    x_ptr, w_ptr, out_ptr, M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk, stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr, IS_X_BF16: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m, num_pid_n = tl.cdiv(M, BLOCK_M), tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    offs_m, offs_n, offs_k = pid_m * BLOCK_M + tl.arange(0, BLOCK_M), pid_n * BLOCK_N + tl.arange(0, BLOCK_N), tl.arange(0, BLOCK_K)
    m_mask, n_mask = offs_m < M, offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + offs_k
        k_mask = k_idx < K
        x_val = tl.load(x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :] * stride_xk, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w_f32 = tl.load(w_ptr + offs_n[:, None] * stride_wn + k_idx[None, :] * stride_wk, mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        w0 = w_f32.to(tl.bfloat16)
        w1 = (w_f32 - w0.to(tl.float32)).to(tl.bfloat16)
        if IS_X_BF16:
            x0 = x_val.to(tl.bfloat16)
            acc = tl.dot(x0, tl.trans(w1), acc=tl.dot(x0, tl.trans(w0), acc=acc))
        else:
            x_f32 = x_val.to(tl.float32)
            x0 = x_f32.to(tl.bfloat16)
            x1 = (x_f32 - x0.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(x1, tl.trans(w0), acc=tl.dot(x0, tl.trans(w1), acc=tl.dot(x0, tl.trans(w0), acc=acc)))
    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, acc, mask=m_mask[:, None] & n_mask[None, :])


def fused_router_linear_fp32(hidden_states: torch.Tensor, gate_weight_t: torch.Tensor) -> torch.Tensor:
    """Compute ``F.linear(hidden_states.float(), gate_weight_t)`` without allocating ``hidden_states.float()``."""
    if hidden_states.dim() != 2 or gate_weight_t.dim() != 2 or hidden_states.shape[1] != gate_weight_t.shape[1]:
        return F.linear(hidden_states.float(), gate_weight_t)
    m_tokens, k_dim = hidden_states.shape
    n_experts = gate_weight_t.shape[0]
    if m_tokens == 0:
        return torch.empty((0, n_experts), device=hidden_states.device, dtype=torch.float32)
    supported = (torch.bfloat16, torch.float16, torch.float32)
    if (not hidden_states.is_cuda or not gate_weight_t.is_cuda or hidden_states.device != gate_weight_t.device
        or hidden_states.dtype not in supported or gate_weight_t.dtype not in supported
        or k_dim <= 0 or n_experts <= 0 or m_tokens == 1 or hidden_states.dtype == torch.float32):
        return F.linear(hidden_states.float(), gate_weight_t)
    out = torch.empty((m_tokens, n_experts), device=hidden_states.device, dtype=torch.float32)
    block_m, block_n, num_warps = (128, 64, 8) if m_tokens >= 128 else ((16, 64, 4) if m_tokens <= 16 else ((32, 64, 4) if m_tokens <= 64 else (64, 64, 4)))
    _router_linear_bf16_split_kernel[(triton.cdiv(m_tokens, block_m) * triton.cdiv(n_experts, block_n),)](
        hidden_states, gate_weight_t, out, m_tokens, n_experts, k_dim,
        hidden_states.stride(0), hidden_states.stride(1), gate_weight_t.stride(0), gate_weight_t.stride(1), out.stride(0), out.stride(1),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=64, GROUP_M=8, IS_X_BF16=(hidden_states.dtype == torch.bfloat16), num_warps=num_warps, num_stages=3,
    )
    return out


def is_supported(
    logits: torch.Tensor, e_score_correction_bias: Optional[torch.Tensor] = None,
    top_k: int = 12, zero_expert_type: str = "identity",
    out_ids_dtype: torch.dtype = torch.int32, pad_topk_to: int = 0,
) -> bool:
    """Return True when the Triton fused router supports the given inputs."""
    if (out_ids_dtype not in (torch.int32, torch.int64) or not logits.is_cuda or logits.dim() != 2
        or logits.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or top_k <= 0 or logits.shape[1] < top_k or logits.shape[1] > 2048
        or (pad_topk_to != 0 and (pad_topk_to < top_k or pad_topk_to > 64))
        or zero_expert_type not in ("identity", "drop")):
        return False
    if e_score_correction_bias is not None:
        return (e_score_correction_bias.is_cuda and e_score_correction_bias.dim() == 1
                and e_score_correction_bias.shape[0] == logits.shape[1])
    return True


@triton.jit
def _longcat_router_kernel(
    logits_ptr, bias_ptr, out_weights_ptr, out_ids_ptr, out_zero_scale_ptr,
    stride_lm: tl.constexpr, stride_ln: tl.constexpr, stride_wm: tl.constexpr, stride_im: tl.constexpr, stride_zm: tl.constexpr,
    num_experts: tl.constexpr, n_routed_experts: tl.constexpr, zero_expert_num: tl.constexpr,
    routed_scaling_factor, zero_id_sentinel: tl.constexpr,
    TOP_K: tl.constexpr, OUT_K: tl.constexpr, BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr, IS_IDENTITY: tl.constexpr, OUT_INT64: tl.constexpr, IS_PAIR: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    valid = offs < num_experts
    if IS_PAIR:
        base = logits_ptr + row * stride_lm
        x = tl.load(base + offs, mask=valid, other=0.0).to(tl.float32) + tl.load(base + num_experts + offs, mask=valid, other=0.0).to(tl.float32)
    else:
        x = tl.load(logits_ptr + row * stride_lm + offs * stride_ln, mask=valid, other=0.0).to(tl.float32)
    row_max = tl.max(tl.where(valid, x, float("-inf")), axis=0)
    exp_x = tl.where(valid, tl.exp(x - row_max), 0.0)
    sig = exp_x / tl.sum(exp_x, axis=0)
    choice = tl.where(valid, sig + tl.load(bias_ptr + offs, mask=valid, other=0.0).to(tl.float32), float("-inf")) if HAS_BIAS else tl.where(valid, sig, float("-inf"))
    zero_acc, zero_end = 0.0, n_routed_experts + zero_expert_num
    for k in tl.static_range(TOP_K):
        best_idx = tl.argmax(choice, axis=0)
        pick_mask = offs == best_idx
        w = tl.sum(tl.where(pick_mask, sig, 0.0), axis=0) * routed_scaling_factor
        is_zero = (best_idx >= n_routed_experts) & (best_idx < zero_end)
        if IS_IDENTITY:
            zero_acc += tl.where(is_zero, w.to(tl.bfloat16).to(tl.float32), 0.0)
        tl.store(out_weights_ptr + row * stride_wm + k, tl.where(is_zero, 0.0, w).to(tl.float32))
        tl.store(out_ids_ptr + row * stride_im + k, tl.where(is_zero, zero_id_sentinel, best_idx).to(tl.int64 if OUT_INT64 else tl.int32))
        choice = tl.where(pick_mask, float("-inf"), choice)
    if OUT_K > TOP_K:
        for k in tl.static_range(TOP_K, OUT_K):
            tl.store(out_weights_ptr + row * stride_wm + k, tl.full((), 0.0, tl.float32))
            tl.store(out_ids_ptr + row * stride_im + k, tl.full((), -1, tl.int64 if OUT_INT64 else tl.int32))
    tl.store(out_zero_scale_ptr + row * stride_zm, zero_acc.to(tl.bfloat16))


def _launch_router_kernel(
    tensor_in: torch.Tensor, num_experts: int, e_score_correction_bias: Optional[torch.Tensor],
    top_k: int, n_routed_experts: int, zero_expert_num: int, routed_scaling_factor: float,
    zero_id_sentinel: int, zero_expert_type: str, out_ids_dtype: torch.dtype, out_k: int, is_pair: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t_tokens = tensor_in.shape[0]
    out_weights = torch.empty((t_tokens, out_k), device=tensor_in.device, dtype=torch.float32)
    out_ids = torch.empty((t_tokens, out_k), device=tensor_in.device, dtype=out_ids_dtype)
    out_zero_scale = torch.empty((t_tokens, 1), device=tensor_in.device, dtype=torch.bfloat16)
    has_bias = e_score_correction_bias is not None
    _longcat_router_kernel[(t_tokens,)](
        tensor_in, e_score_correction_bias.contiguous() if has_bias else tensor_in,
        out_weights, out_ids, out_zero_scale,
        tensor_in.stride(0), tensor_in.stride(1), out_weights.stride(0), out_ids.stride(0), out_zero_scale.stride(0),
        num_experts=num_experts, n_routed_experts=n_routed_experts, zero_expert_num=zero_expert_num,
        routed_scaling_factor=float(routed_scaling_factor), zero_id_sentinel=int(zero_id_sentinel),
        TOP_K=top_k, OUT_K=out_k, BLOCK_N=triton.next_power_of_2(num_experts),
        HAS_BIAS=has_bias, IS_IDENTITY=(zero_expert_type == "identity"),
        OUT_INT64=(out_ids_dtype == torch.int64), IS_PAIR=is_pair,
        **({"num_warps": 4} if is_pair else {}),
    )
    return out_weights, out_ids, out_zero_scale


def fused_longcat_router(
    logits: torch.Tensor, e_score_correction_bias: Optional[torch.Tensor] = None,
    top_k: int = 12, n_routed_experts: int = 768, zero_expert_num: int = 128,
    routed_scaling_factor: float = 9.0, zero_id_sentinel: int = -1, zero_expert_type: str = "identity",
    out_ids_dtype: torch.dtype = torch.int32, pad_topk_to: int = 0, use_routing_flash: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute LongCat softmax top-k routing and identity zero-expert residual scale."""
    t_tokens, num_experts = logits.shape
    out_k = max(top_k, int(pad_topk_to))
    if t_tokens == 0:
        return (torch.empty((0, out_k), device=logits.device, dtype=torch.float32),
                torch.empty((0, out_k), device=logits.device, dtype=out_ids_dtype),
                torch.empty((0, 1), device=logits.device, dtype=torch.bfloat16))
    if not is_supported(logits, e_score_correction_bias=e_score_correction_bias, top_k=top_k,
                        zero_expert_type=zero_expert_type, out_ids_dtype=out_ids_dtype, pad_topk_to=pad_topk_to):
        raise ValueError("fused_longcat_router requires supported CUDA logits")
    if (use_routing_flash and pad_topk_to in (0, top_k) and zero_id_sentinel == -1
        and zero_expert_type == "identity" and e_score_correction_bias is not None
        and logits.dtype == torch.float32 and logits.stride(1) == 1 and num_experts == 896):
        out_weights = torch.empty((t_tokens, out_k), device=logits.device, dtype=torch.float32)
        out_ids = torch.empty((t_tokens, out_k), device=logits.device, dtype=out_ids_dtype)
        out_zero_scale = torch.empty((t_tokens, 1), device=logits.device, dtype=torch.bfloat16)
        try:
            from rtp_llm.ops import rtp_llm_ops
            handled = rtp_llm_ops.longcat_routing_flash(
                logits, e_score_correction_bias, out_ids[:, :top_k], out_weights[:, :top_k],
                out_zero_scale, n_routed_experts, routed_scaling_factor,
            )
        except (ImportError, AttributeError, RuntimeError):
            handled = False
        if handled:
            if out_k > top_k:
                out_weights[:, top_k:], out_ids[:, top_k:] = 0.0, -1
            return out_weights, out_ids, out_zero_scale
    return _launch_router_kernel(
        logits, num_experts, e_score_correction_bias, top_k, n_routed_experts, zero_expert_num,
        routed_scaling_factor, zero_id_sentinel, zero_expert_type, out_ids_dtype, out_k, is_pair=False,
    )


def fused_longcat_router_from_pair(
    logits_pair: torch.Tensor, e_score_correction_bias: Optional[torch.Tensor] = None,
    top_k: int = 12, n_routed_experts: int = 768, zero_expert_num: int = 128,
    routed_scaling_factor: float = 9.0, zero_id_sentinel: int = -1, zero_expert_type: str = "identity",
    out_ids_dtype: torch.dtype = torch.int32, pad_topk_to: int = 0, use_routing_flash: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused hi+lo pair-add + LongCat softmax top-k router directly from ``[T, 2*E]``."""
    t_tokens, double_experts = logits_pair.shape
    num_experts, out_k = double_experts // 2, max(top_k, int(pad_topk_to))
    if t_tokens == 0:
        return (torch.empty((0, out_k), device=logits_pair.device, dtype=torch.float32),
                torch.empty((0, out_k), device=logits_pair.device, dtype=out_ids_dtype),
                torch.empty((0, 1), device=logits_pair.device, dtype=torch.bfloat16))
    bias_ok = e_score_correction_bias is None or (e_score_correction_bias.is_cuda and e_score_correction_bias.dim() == 1 and e_score_correction_bias.shape[0] == num_experts)
    can_pair_triton = (
        logits_pair.is_cuda and logits_pair.dim() == 2 and logits_pair.stride(1) == 1
        and double_experts == 2 * num_experts and out_ids_dtype in (torch.int32, torch.int64)
        and 0 < top_k <= num_experts <= 2048 and (pad_topk_to == 0 or top_k <= pad_topk_to <= 64)
        and zero_expert_type in ("identity", "drop") and bias_ok
    )
    use_flash = (
        t_tokens >= 2048 and use_routing_flash and pad_topk_to in (0, top_k) and zero_id_sentinel == -1
        and zero_expert_type == "identity" and e_score_correction_bias is not None
        and logits_pair.dtype == torch.float32 and num_experts == 896
    )
    if not can_pair_triton or use_flash:
        return fused_longcat_router(
            logits_pair[:, :num_experts] + logits_pair[:, num_experts:],
            e_score_correction_bias=e_score_correction_bias, top_k=top_k, n_routed_experts=n_routed_experts,
            zero_expert_num=zero_expert_num, routed_scaling_factor=routed_scaling_factor,
            zero_id_sentinel=zero_id_sentinel, zero_expert_type=zero_expert_type,
            out_ids_dtype=out_ids_dtype, pad_topk_to=pad_topk_to, use_routing_flash=use_routing_flash,
        )
    return _launch_router_kernel(
        logits_pair, num_experts, e_score_correction_bias, top_k, n_routed_experts, zero_expert_num,
        routed_scaling_factor, zero_id_sentinel, zero_expert_type, out_ids_dtype, out_k, is_pair=True,
    )


# ---------------------------------------------------------------------------
# Stream-safe non-aliasing Add+RMSNorm, zero-expert residual, 3-way add
# ---------------------------------------------------------------------------


def fused_add_rmsnorm(a: torch.Tensor, b: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stream-safe non-aliasing ``(added = a + b, normed = RMSNorm(added, weight, eps))`` via ``flashinfer.norm``."""
    hidden_size = a.shape[-1] if a.dim() >= 1 else 0
    if a.numel() == 0 or hidden_size == 0:
        return torch.empty_like(a), torch.empty_like(a)
    if (a.shape == b.shape and a.dim() >= 2 and weight.shape == (hidden_size,)
        and a.is_cuda and b.is_cuda and weight.is_cuda and a.device == b.device == weight.device
        and a.dtype == b.dtype and a.dtype in (torch.bfloat16, torch.float16) and weight.dtype == a.dtype):
        import flashinfer
        added = a.reshape(-1, hidden_size).contiguous().clone()
        normed = b.reshape(-1, hidden_size).contiguous().clone()
        flashinfer.norm.fused_add_rmsnorm(normed, added, weight, eps=float(eps))
        return added.view_as(a), normed.view_as(b)
    s = a.float() + b.float()
    return s.to(a.dtype), (s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(a.dtype)


@triton.jit
def _zero_expert_residual_kernel(
    routed_ptr, x_ptr, scale_ptr, out_ptr, hidden_size,
    stride_rm, stride_rk, stride_xm, stride_xk, stride_zm, stride_om, stride_ok, BLOCK_N: tl.constexpr,
):
    row, col_blk = tl.program_id(0).to(tl.int64), tl.program_id(1)
    offs_k = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_k < hidden_size
    scale = tl.load(scale_ptr + row * stride_zm).to(tl.float32)
    r_val = tl.load(routed_ptr + row * stride_rm + offs_k * stride_rk, mask=mask, other=0.0).to(tl.float32)
    x_val = tl.load(x_ptr + row * stride_xm + offs_k * stride_xk, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * stride_om + offs_k * stride_ok, (r_val + scale * x_val).to(out_ptr.dtype.element_ty), mask=mask)


def fused_zero_expert_residual(routed_out: torch.Tensor, hidden_states: torch.Tensor, zero_scale: torch.Tensor) -> torch.Tensor:
    """Compute ``routed_out + zero_scale * hidden_states`` in one fused kernel."""
    t_tokens, hidden_size = (routed_out.shape if routed_out.dim() == 2 else (0, 0))
    if routed_out.dim() == 2 and (t_tokens == 0 or hidden_size == 0):
        return torch.empty_like(routed_out)
    scale_ok = routed_out.dim() == 2 and ((zero_scale.dim() == 2 and zero_scale.shape == (t_tokens, 1)) or (zero_scale.dim() == 1 and zero_scale.shape[0] == t_tokens))
    supported = (torch.bfloat16, torch.float16, torch.float32)
    if (routed_out.shape != hidden_states.shape or not scale_ok or not (routed_out.is_cuda and hidden_states.is_cuda and zero_scale.is_cuda)
        or not (routed_out.device == hidden_states.device == zero_scale.device)
        or routed_out.dtype != hidden_states.dtype or routed_out.dtype not in supported or zero_scale.dtype not in supported):
        scale = zero_scale.unsqueeze(-1) if zero_scale.dim() == 1 else zero_scale
        return (routed_out.float() + scale.float() * hidden_states.float()).to(routed_out.dtype)
    out = torch.empty_like(routed_out)
    block_n = 256 if t_tokens <= 16 else 1024
    _zero_expert_residual_kernel[(t_tokens, triton.cdiv(hidden_size, block_n))](
        routed_out, hidden_states, zero_scale, out, hidden_size,
        routed_out.stride(0), routed_out.stride(1), hidden_states.stride(0), hidden_states.stride(1),
        zero_scale.stride(0), out.stride(0), out.stride(1), BLOCK_N=block_n, num_warps=4 if block_n <= 256 else 8,
    )
    return out


@triton.jit
def _scmoe_3way_add_2d_kernel(
    a_ptr, b_ptr, c_ptr, x_ptr, scale_ptr, out_ptr, n_cols,
    stride_am, stride_ak, stride_bm, stride_bk, stride_cm, stride_ck,
    stride_xm, stride_xk, stride_zm, stride_om, stride_ok,
    BLOCK_N: tl.constexpr, HAS_ZERO: tl.constexpr,
):
    row, col_blk = tl.program_id(0).to(tl.int64), tl.program_id(1)
    offs_k = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_k < n_cols
    out = (tl.load(a_ptr + row * stride_am + offs_k * stride_ak, mask=mask, other=0.0).to(tl.float32)
           + tl.load(b_ptr + row * stride_bm + offs_k * stride_bk, mask=mask, other=0.0).to(tl.float32)
           + tl.load(c_ptr + row * stride_cm + offs_k * stride_ck, mask=mask, other=0.0).to(tl.float32))
    if HAS_ZERO:
        out = out + tl.load(scale_ptr + row * stride_zm).to(tl.float32) * tl.load(x_ptr + row * stride_xm + offs_k * stride_xk, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * stride_om + offs_k * stride_ok, out.to(out_ptr.dtype.element_ty), mask=mask)


def fused_scmoe_3way_add(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, zero_x: Optional[torch.Tensor] = None, zero_scale: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Compute ``a + b + c [+ zero_scale * zero_x]`` in one fused kernel."""
    has_zero = zero_x is not None and zero_scale is not None
    if a.numel() == 0 and a.shape == b.shape == c.shape:
        return torch.empty_like(a)
    supported = (torch.bfloat16, torch.float16, torch.float32)
    can_triton = (a.shape == b.shape == c.shape and a.dim() == 2 and a.is_cuda and b.is_cuda and c.is_cuda
                  and a.device == b.device == c.device and a.dtype == b.dtype == c.dtype and a.dtype in supported)
    if can_triton and has_zero:
        assert zero_x is not None and zero_scale is not None
        n_rows = a.shape[0]
        scale_ok = (zero_scale.dim() == 2 and zero_scale.shape == (n_rows, 1)) or (zero_scale.dim() == 1 and zero_scale.shape[0] == n_rows)
        can_triton = (zero_x.shape == a.shape and scale_ok and zero_x.is_cuda and zero_scale.is_cuda
                      and a.device == zero_x.device == zero_scale.device and zero_x.dtype == a.dtype and zero_scale.dtype in supported)
    if not can_triton:
        out = a.float() + b.float() + c.float()
        if has_zero:
            scale = zero_scale.unsqueeze(-1) if zero_scale.dim() == 1 else zero_scale
            out = out + scale.float() * zero_x.float()
        return out.to(a.dtype)
    n_rows, n_cols = a.shape
    out, block_n = torch.empty_like(a), (256 if n_rows <= 16 else 1024)
    x_arg, s_arg = (zero_x, zero_scale) if has_zero else (a, a)
    _scmoe_3way_add_2d_kernel[(n_rows, triton.cdiv(n_cols, block_n))](
        a, b, c, x_arg, s_arg, out, n_cols, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        x_arg.stride(0), x_arg.stride(1), s_arg.stride(0), out.stride(0), out.stride(1),
        BLOCK_N=block_n, HAS_ZERO=has_zero, num_warps=4 if block_n <= 256 else 8,
    )
    return out


@triton.jit
def _scmoe_3way_add_rmsnorm_kernel(
    a_ptr, b_ptr, c_ptr, x_ptr, scale_ptr, w_ptr, sum_ptr, norm_ptr,
    stride_am, stride_bm, stride_cm, stride_xm, stride_zm, stride_sm, stride_nm,
    hidden_size: tl.constexpr, eps, BLOCK_N: tl.constexpr, HAS_ZERO: tl.constexpr,
):
    row, offs = tl.program_id(0).to(tl.int64), tl.arange(0, BLOCK_N)
    valid = offs < hidden_size
    s = (tl.load(a_ptr + row * stride_am + offs, mask=valid, other=0.0).to(tl.float32)
         + tl.load(b_ptr + row * stride_bm + offs, mask=valid, other=0.0).to(tl.float32)
         + tl.load(c_ptr + row * stride_cm + offs, mask=valid, other=0.0).to(tl.float32))
    if HAS_ZERO:
        s = s + tl.load(scale_ptr + row * stride_zm).to(tl.float32) * tl.load(x_ptr + row * stride_xm + offs, mask=valid, other=0.0).to(tl.float32)
    s_out = s.to(sum_ptr.dtype.element_ty)
    tl.store(sum_ptr + row * stride_sm + offs, s_out, mask=valid)
    s_norm = s_out.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(s_norm * s_norm, axis=0) / hidden_size + eps)
    tl.store(norm_ptr + row * stride_nm + offs, ((s_norm * rstd) * tl.load(w_ptr + offs, mask=valid, other=0.0).to(tl.float32)).to(norm_ptr.dtype.element_ty), mask=valid)


def fused_scmoe_3way_add_rmsnorm(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, weight: torch.Tensor,
    eps: float = 1e-6, zero_x: Optional[torch.Tensor] = None, zero_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused cross-layer epilogue: ``(summed = a + b + c [+ zero_scale*zero_x], RMSNorm(summed, weight, eps))``."""
    has_zero = zero_x is not None and zero_scale is not None
    if a.dim() == 2 and (a.shape[0] == 0 or a.shape[1] == 0) and a.shape == b.shape == c.shape:
        return torch.empty_like(a), torch.empty_like(a)
    n_rows, hidden_size = (a.shape if a.dim() == 2 else (0, 0))
    supported = (torch.bfloat16, torch.float16, torch.float32)
    can_triton = (a.shape == b.shape == c.shape and a.dim() == 2 and weight.dim() == 1 and weight.shape[0] == hidden_size
                  and a.is_cuda and b.is_cuda and c.is_cuda and weight.is_cuda and (a.device == b.device == c.device == weight.device)
                  and (a.dtype == b.dtype == c.dtype) and a.dtype in supported and weight.dtype in supported
                  and a.stride(1) == 1 and b.stride(1) == 1 and c.stride(1) == 1 and weight.stride(0) == 1 and hidden_size <= 16384)
    if can_triton and has_zero:
        assert zero_x is not None and zero_scale is not None
        scale_ok = (zero_scale.dim() == 2 and zero_scale.shape == (n_rows, 1)) or (zero_scale.dim() == 1 and zero_scale.shape[0] == n_rows)
        can_triton = (zero_x.shape == a.shape and scale_ok and zero_x.is_cuda and zero_scale.is_cuda
                      and (a.device == zero_x.device == zero_scale.device) and zero_x.dtype == a.dtype and zero_scale.dtype in supported and zero_x.stride(1) == 1)
    if not can_triton:
        summed = fused_scmoe_3way_add(a, b, c, zero_x=zero_x, zero_scale=zero_scale)
        s_f = summed.float()
        return summed, (s_f * torch.rsqrt(s_f.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(summed.dtype)
    summed, normed = torch.empty_like(a), torch.empty_like(a)
    block_n = triton.next_power_of_2(hidden_size)
    x_arg, s_arg = (zero_x, zero_scale) if has_zero else (a, weight)
    _scmoe_3way_add_rmsnorm_kernel[(n_rows,)](
        a, b, c, x_arg, s_arg, weight, summed, normed,
        a.stride(0), b.stride(0), c.stride(0), x_arg.stride(0) if has_zero else 0, s_arg.stride(0) if has_zero else 0,
        summed.stride(0), normed.stride(0), hidden_size=hidden_size, eps=float(eps),
        BLOCK_N=block_n, HAS_ZERO=has_zero, num_warps=4 if block_n <= 2048 else (8 if block_n <= 8192 else 16),
    )
    return summed, normed
