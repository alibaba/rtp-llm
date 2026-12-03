# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501
from typing import Optional

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.triton_kernels.fla.op import exp


# assume x always greater than 1
@triton.jit
def cal_block_idx(x, seq_size_per_block):
    return (x - 1) // seq_size_per_block


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "IS_CONTINUOUS_BATCHING": lambda args: args["block_map"] is not None,
    }
)
@triton.jit(do_not_specialize=["N", "T"])
def fused_recurrent_gated_delta_rule_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    h0,
    ht,
    cu_seqlens,
    block_map,
    sequence_lengths,
    block_map_stride_b: tl.int64,
    scale,
    N,  # num of sequences
    T,  # num of tokens
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_qb: tl.constexpr,  # q stride for batch/token dimension
    stride_qs: tl.constexpr,  # q stride for head dimension
    stride_qh: tl.constexpr,  # q stride for K dimension
    stride_kb: tl.constexpr,  # k stride for batch/token dimension
    stride_ks: tl.constexpr,  # k stride for head dimension
    stride_kh: tl.constexpr,  # k stride for K dimension
    stride_vb: tl.constexpr,  # v stride for batch/token dimension
    stride_vs: tl.constexpr,  # v stride for head dimension
    stride_vh: tl.constexpr,  # v stride for V dimension
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,  # whether to use initial state
    INPLACE_FINAL_STATE: tl.constexpr,  # whether to store final state inplace
    IS_BETA_HEADWISE: tl.constexpr,  # whether beta is headwise vector or scalar,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    SEQ_SIZE_PER_BLOCK: tl.constexpr,
    A_log=None,
    dt_bias=None,
    FUSE_VERIFY_GATES: tl.constexpr = False,
    gate_stride: tl.constexpr = 0,
):
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if FUSE_VERIFY_GATES:
        T = 4
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int64)
        all = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T

    # Skipped graph rows still feed normalization, routing and MoE. Initialize
    # their output deterministically without touching any cache state.
    o_v = i_v * BV + tl.arange(0, BV)
    if IS_CONTINUOUS_BATCHING:
        sequence_length = tl.load(sequence_lengths + i_n).to(tl.int64)
        # Rounded-up CUDA graph buckets use zero-length tail rows.  They own no
        # cache page, so reject them before calculating or loading a block-map
        # offset.  This mirrors the variable-length T <= 0 contract below.
        if sequence_length <= 0:
            for i_t in range(0, T):
                p_zero = o + ((i_k * all + bos + i_t) * HV + i_hv) * V + o_v
                tl.store(p_zero, 0.0, mask=o_v < V)
            return
    else:
        # not used
        sequence_length = 0

    if T <= 0:
        # no tokens to process for this sequence
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + bos * stride_qs + i_h * stride_qh + o_k
    p_k = k + bos * stride_ks + i_h * stride_kh + o_k
    p_v = v + bos * stride_vs + i_hv * stride_vh + o_v
    if FUSE_VERIFY_GATES:
        # g and beta are the raw a and b views into the gate projection.
        p_g = g + bos * gate_stride + i_hv
        p_beta = beta + bos * gate_stride + i_hv
        neg_exp_A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
        bias = tl.load(dt_bias + i_hv).to(tl.float32)
    else:
        p_g = g + bos * HV + i_hv
        if IS_BETA_HEADWISE:
            p_beta = beta + (bos * HV + i_hv) * V + o_v
        else:
            p_beta = beta + bos * HV + i_hv
    p_o = o + ((i_k * all + bos) * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    # V-first b_h: (BV, BK), matches the on-disk ssm_states (V, K) layout.
    mask_h = mask_v[:, None] & mask_k[None, :]

    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            load_block_offset = cal_block_idx(sequence_length - 1, SEQ_SIZE_PER_BLOCK)
            read_block_id = tl.load(
                block_map + i_n * block_map_stride_b + load_block_offset
            ).to(tl.int64)
            if read_block_id <= 0:
                for i_t in range(0, T):
                    p_zero = o + ((i_k * all + bos + i_t) * HV + i_hv) * V + o_v
                    tl.store(p_zero, 0.0, mask=o_v < V)
                return
            p_h0 = h0 + read_block_id * stride_init_state_token
        else:
            p_h0 = h0 + bos * HV * K * V
        p_h0 = p_h0 + i_hv * K * V + o_v[:, None] * K + o_k[None, :]
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_t in tl.range(0, T, loop_unroll_factor=4 if FUSE_VERIFY_GATES else None):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_g = tl.load(p_g).to(tl.float32)
        if FUSE_VERIFY_GATES:
            x = b_g + bias
            b_g = neg_exp_A * tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale
        # [BV, BK]
        b_h *= exp(b_g)
        # b_v[v] -= sum_k b_h[v, k] * b_k[k]
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        if IS_BETA_HEADWISE:
            b_beta = tl.load(p_beta, mask=mask_v, other=0).to(tl.float32)
        else:
            b_beta = tl.load(p_beta).to(tl.float32)
        if FUSE_VERIFY_GATES:
            # The separate CUDA gate kernel stores sigmoid(b) in b.dtype.
            b_beta = tl.sigmoid(b_beta).to(p_beta.dtype.element_ty).to(tl.float32)
        b_v *= b_beta
        # [BV, BK] = outer(b_v, b_k)
        b_h += b_v[:, None] * b_k[None, :]
        # b_o[v] = sum_k b_h[v, k] * b_q[k]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        # keep the states for multi-query tokens
        if INPLACE_FINAL_STATE and IS_CONTINUOUS_BATCHING:
            write_block_offset = (
                cal_block_idx(sequence_length, SEQ_SIZE_PER_BLOCK) + i_t
            )
            write_block_id = tl.load(
                block_map + i_n * block_map_stride_b + write_block_offset
            ).to(tl.int64)
            p_ht = ht + write_block_id * stride_final_state_token
        else:
            p_ht = ht + (bos + i_t) * stride_final_state_token
        p_ht = p_ht + i_hv * K * V + o_v[:, None] * K + o_k[None, :]
        tl.store(
            p_ht,
            b_h.to(p_ht.dtype.element_ty),
            mask=mask_h,
            cache_modifier=".cs" if FUSE_VERIFY_GATES else "",
        )

        p_q += stride_qs
        p_k += stride_ks
        p_o += HV * V
        p_v += stride_vs
        p_g += gate_stride if FUSE_VERIFY_GATES else HV
        p_beta += (
            gate_stride if FUSE_VERIFY_GATES else HV * (V if IS_BETA_HEADWISE else 1)
        )


def fused_recurrent_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    inplace_final_state: bool = True,
    cu_seqlens: Optional[torch.LongTensor] = None,
    block_map: Optional[torch.Tensor] = None,
    seq_size_per_block=1,
    sequence_lengths: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK = triton.next_power_of_2(K)
    BV = 32 if A_log is not None else min(triton.next_power_of_2(V), 8)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"
    num_stages = 3
    num_warps = 1

    o = q.new_empty(NK, *v.shape)
    if inplace_final_state:
        final_state = initial_state
    else:
        final_state = q.new_empty(T, HV, V, K, dtype=initial_state.dtype)

    stride_init_state_token = initial_state.stride(0)
    stride_final_state_token = final_state.stride(0)

    # Get strides for q, k, v tensors to support non-contiguous tensors
    # Expected shape: [B, T, H, K/V]
    stride_qb, stride_qs, stride_qh = q.stride(0), q.stride(1), q.stride(2)
    stride_kb, stride_ks, stride_kh = k.stride(0), k.stride(1), k.stride(2)
    stride_vb, stride_vs, stride_vh = v.stride(0), v.stride(1), v.stride(2)
    assert (
        q.stride(3) == 1 and k.stride(3) == 1 and v.stride(3) == 1
    ), "stride_qd, stride_kd, stride_vd must be 1"

    block_map_stride_b = 0
    if block_map is not None:
        assert block_map.ndim == 2, "block_map must be a 2D tensor"
        block_map_stride_b = block_map.stride(0)

    grid = (NK, NV, N * HV)
    fused_recurrent_gated_delta_rule_fwd_kernel[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        block_map=block_map,
        sequence_lengths=sequence_lengths,
        block_map_stride_b=block_map_stride_b,
        scale=scale,
        N=N,
        T=T,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        stride_qb=stride_qb,
        stride_qs=stride_qs,
        stride_qh=stride_qh,
        stride_kb=stride_kb,
        stride_ks=stride_ks,
        stride_kh=stride_kh,
        stride_vb=stride_vb,
        stride_vs=stride_vs,
        stride_vh=stride_vh,
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        IS_BETA_HEADWISE=beta.ndim == v.ndim,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        INPLACE_FINAL_STATE=inplace_final_state,
        num_warps=num_warps,
        num_stages=num_stages,
        SEQ_SIZE_PER_BLOCK=seq_size_per_block,
        A_log=A_log,
        dt_bias=dt_bias,
        FUSE_VERIFY_GATES=A_log is not None,
        gate_stride=g.stride(0) if A_log is not None else 0,
    )
    o = o.squeeze(0)
    return o, final_state


def try_fused_recurrent_gdn_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
    block_map: Optional[torch.Tensor],
    sequence_lengths: Optional[torch.Tensor],
    seq_size_per_block: int,
) -> Optional[torch.Tensor]:
    """Fuse gating and the four immediate FP32 snapshots for SM120 verification."""
    if q.ndim != 4 or block_map is None or sequence_lengths is None:
        return None
    batch, steps, heads, dim = q.shape
    if not (
        batch in (8, 16)
        and (steps, heads, dim) == (4, 8, 128)
        and k.shape == q.shape
        and v.shape == (batch, steps, 24, dim)
        and q.dtype == k.dtype == v.dtype == a.dtype == b.dtype == torch.bfloat16
        and initial_state.dtype == torch.float32
        and initial_state.shape[1:] == (24, dim, dim)
        and initial_state.stride()[1:] == (dim * dim, dim, 1)
        and initial_state.stride(0) >= 24 * dim * dim
        and a.shape == b.shape == (batch * steps, 24)
        and a.stride() == b.stride()
        and a.stride(1) == 1
        and A_log.numel() == dt_bias.numel() == 24
        and A_log.is_contiguous()
        and dt_bias.is_contiguous()
        and A_log.dtype in (torch.bfloat16, torch.float32)
        and dt_bias.dtype in (torch.bfloat16, torch.float32)
        and block_map.ndim == 2
        and block_map.shape[0] >= batch
        and block_map.stride(1) == 1
        and block_map.dtype in (torch.int32, torch.int64)
        and sequence_lengths.ndim == 1
        and sequence_lengths.numel() >= batch
        and sequence_lengths.is_contiguous()
        and sequence_lengths.dtype in (torch.int32, torch.int64)
        and seq_size_per_block > 0
        and q.is_cuda
        and torch.version.hip is None
        and torch.cuda.get_device_capability(q.device) == (12, 0)
    ):
        return None
    # The recurrent kernel advances batches as contiguous groups of token rows.
    for x in (q, k, v):
        if x.stride(-1) != 1 or x.stride(0) != steps * x.stride(1):
            return None
    if any(
        x.device != q.device
        for x in (
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            initial_state,
            block_map,
            sequence_lengths,
        )
    ):
        return None
    out, _ = fused_recurrent_gated_delta_rule_fwd(
        q,
        k,
        v,
        a,
        b,
        dim**-0.5,
        initial_state,
        block_map=block_map,
        sequence_lengths=sequence_lengths,
        seq_size_per_block=seq_size_per_block,
        use_qk_l2norm_in_kernel=True,
        A_log=A_log,
        dt_bias=dt_bias,
    )
    return out


class FusedRecurrentFunction(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        inplace_final_state: bool = True,
        cu_seqlens: Optional[torch.LongTensor] = None,
        block_map: Optional[torch.Tensor] = None,
        seq_size_per_block=1,
        sequence_lengths: Optional[torch.Tensor] = None,
        use_qk_l2norm_in_kernel: bool = False,
    ):
        o, final_state = fused_recurrent_gated_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            g=g.contiguous(),
            beta=beta.contiguous(),
            scale=scale,
            initial_state=initial_state,
            inplace_final_state=inplace_final_state,
            cu_seqlens=cu_seqlens,
            block_map=block_map,
            seq_size_per_block=seq_size_per_block,
            sequence_lengths=sequence_lengths,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

        return o, final_state


def fused_recurrent_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor = None,
    scale: float = None,
    initial_state: torch.Tensor = None,
    inplace_final_state: bool = True,
    cu_seqlens: Optional[torch.LongTensor] = None,
    block_map: Optional[torch.Tensor] = None,
    seq_size_per_block=1,
    sequence_lengths: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, HV, V]`.
            GVA is applied if `HV > H`.
        g (torch.Tensor):
            g (decays) of shape `[B, T, HV]`.
        beta (torch.Tensor):
            betas of shape `[B, T, HV]`.
        scale (Optional[int]):
            Scale factor for the RetNet attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, HV, V, K]` for `N` input sequences.
            V-first layout: per-head state is contiguous (V, K) to match
            the on-disk ssm_states layout used by LinearCacheConverter.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        inplace_final_state: bool:
            Whether to store the final state in-place to save memory.
            Default: `True`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        ssm_state_indices (Optional[torch.Tensor]):
            Indices to map the input sequences to the initial/final states.
        num_accepted_tokens (Optional[torch.Tensor]):
            Number of accepted tokens for each sequence during decoding.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, HV, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, HV, V, K]`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
        # inputs with equal lengths
        >>> B, T, H, HV, K, V = 4, 2048, 4, 8, 512, 512
        >>> q = torch.randn(B, T, H, K, device='cuda')
        >>> k = F.normalize(torch.randn(B, T, H, K, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T, HV, V, device='cuda')
        >>> g = F.logsigmoid(torch.rand(B, T, HV, device='cuda'))
        >>> beta = torch.rand(B, T, HV, device='cuda').sigmoid()
        >>> h0 = torch.randn(B, HV, V, K, device='cuda')
        >>> o, ht = fused_gated_recurrent_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, g, beta = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, g, beta))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o_var, ht_var = fused_gated_recurrent_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            cu_seqlens=cu_seqlens
        )
    """
    if initial_state is not None:
        V = v.shape[-1]
        K = k.shape[-1]
        if initial_state.shape[-2] != V or initial_state.shape[-1] != K:
            raise ValueError(
                f"initial_state must use V-first layout [N, H, V, K] but got shape "
                f"{tuple(initial_state.shape)} — expected last two dims ({V}, {K}). "
                f"If your state is [N, H, K, V] (K-first), transpose with "
                f"initial_state.transpose(-1, -2)."
            )
        # When V == K, shape alone cannot distinguish V-first from K-first.
        # Use strides to detect transpose-view tensors that are actually K-first:
        # a proper V-first contiguous tensor has stride(-2) == K and stride(-1) == 1.
        if V == K and initial_state.stride(-2) == 1 and initial_state.stride(-1) == V:
            import warnings

            warnings.warn(
                f"initial_state appears to be a transposed K-first view "
                f"(stride(-2)=1, stride(-1)={V}) rather than a true V-first layout. "
                f"Calling .contiguous() to fix. Please update your code to pass "
                f"V-first [N, H, V, K] tensors directly.",
                stacklevel=2,
            )
            initial_state = initial_state.transpose(-1, -2).contiguous()
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(
            f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
            f"Please flatten variable-length inputs before processing."
        )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    else:
        assert scale > 0, "scale must be positive"
    if beta is None:
        beta = torch.ones_like(q[..., 0])
    o, final_state = FusedRecurrentFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        inplace_final_state,
        cu_seqlens,
        block_map,
        seq_size_per_block,
        sequence_lengths,
        use_qk_l2norm_in_kernel,
    )
    return o, final_state
