"""Fused SM103 Blackwell Triton kernels and CUDA-Graph-safe state for Inkling-2
Block Attention Residuals, Cross-Pass Message Attention Residuals, and MessageGate."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import triton
import triton.language as tl

from .sconv import _cdiv, _next_pow2, get_cuda_launch_ctx, launch_triton_fast, stride_spec, triton_ptr_spec

DEFAULT_MAX_BLOCKS = 9
DEFAULT_RMS_NORM_EPS = 1e-6

_ATTN_RES_NO_SPEC = ("M", "inv_H", "inv_sqrt_H", "eps")
_DUAL_NORM_BATCHED_NO_SPEC = ("inv_H", "eps")
_MG_MIX_NO_SPEC = ("inv_H", "eps")
_T5_NORM_BATCHED_NO_SPEC = ("inv_H", "eps")


@triton.jit(do_not_specialize=_ATTN_RES_NO_SPEC)
def _fused_attn_res_rmsnorm_chunked_kernel(
    states_ptr, queries_ptr, norm_w_ptr, out_ptr,
    stride_s_m: tl.int64, stride_s_t: tl.int64, stride_q_q: tl.int64,
    stride_nw_q: tl.int64, stride_o_q: tl.int64, stride_o_t: tl.int64,
    M, H, inv_H, inv_sqrt_H, eps,
    Q: tl.constexpr, M_PAD: tl.constexpr, BLOCK_H: tl.constexpr,
    NORMALIZE_VALUES: tl.constexpr, HAS_NORM: tl.constexpr, QUERIES_PRESCALED: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < M
    q_scale = 1.0 if QUERIES_PRESCALED else inv_sqrt_H

    sum_sq = tl.zeros([M_PAD], dtype=tl.float32)
    dot0 = tl.zeros([M_PAD], dtype=tl.float32)
    if Q >= 2:
        dot1 = tl.zeros([M_PAD], dtype=tl.float32)
    if Q >= 3:
        dot2 = tl.zeros([M_PAD], dtype=tl.float32)
    if Q >= 4:
        dot3 = tl.zeros([M_PAD], dtype=tl.float32)

    s_tok_base, o_tok_base = states_ptr + t * stride_s_t, out_ptr + t * stride_o_t
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        s_tile = tl.load(s_tok_base + m_offs[:, None] * stride_s_m + h_offs[None, :], mask=m_mask[:, None] & h_mask[None, :], other=0.0, eviction_policy="evict_last").to(tl.float32)
        sum_sq += tl.sum(s_tile * s_tile, axis=1)
        dot0 += tl.sum(s_tile * tl.load(queries_ptr + h_offs, mask=h_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)[None, :], axis=1)
        if Q >= 2:
            dot1 += tl.sum(s_tile * tl.load(queries_ptr + stride_q_q + h_offs, mask=h_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)[None, :], axis=1)
        if Q >= 3:
            dot2 += tl.sum(s_tile * tl.load(queries_ptr + 2 * stride_q_q + h_offs, mask=h_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)[None, :], axis=1)
        if Q >= 4:
            dot3 += tl.sum(s_tile * tl.load(queries_ptr + 3 * stride_q_q + h_offs, mask=h_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)[None, :], axis=1)

    inv_rms = tl.where(m_mask, tl.rsqrt(sum_sq * inv_H + eps), 0.0)
    logit_scale = inv_rms * q_scale

    l0 = tl.where(m_mask, dot0 * logit_scale, -float("inf"))
    e0 = tl.where(m_mask, tl.exp(l0 - tl.max(l0, axis=0)), 0.0)
    a0 = e0 / tl.sum(e0, axis=0)
    w0 = a0 * inv_rms if NORMALIZE_VALUES else a0
    if Q >= 2:
        l1 = tl.where(m_mask, dot1 * logit_scale, -float("inf"))
        e1 = tl.where(m_mask, tl.exp(l1 - tl.max(l1, axis=0)), 0.0)
        a1 = e1 / tl.sum(e1, axis=0)
        w1 = a1 * inv_rms if NORMALIZE_VALUES else a1
    if Q >= 3:
        l2 = tl.where(m_mask, dot2 * logit_scale, -float("inf"))
        e2 = tl.where(m_mask, tl.exp(l2 - tl.max(l2, axis=0)), 0.0)
        a2 = e2 / tl.sum(e2, axis=0)
        w2 = a2 * inv_rms if NORMALIZE_VALUES else a2
    if Q >= 4:
        l3 = tl.where(m_mask, dot3 * logit_scale, -float("inf"))
        e3 = tl.where(m_mask, tl.exp(l3 - tl.max(l3, axis=0)), 0.0)
        a3 = e3 / tl.sum(e3, axis=0)
        w3 = a3 * inv_rms if NORMALIZE_VALUES else a3

    if not HAS_NORM:
        for h_start in range(0, H, BLOCK_H):
            h_offs = h_start + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            s_tile = tl.load(s_tok_base + m_offs[:, None] * stride_s_m + h_offs[None, :], mask=m_mask[:, None] & h_mask[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(o_tok_base + h_offs, tl.sum(w0[:, None] * s_tile, axis=0).to(out_ptr.dtype.element_ty), mask=h_mask)
            if Q >= 2:
                tl.store(o_tok_base + stride_o_q + h_offs, tl.sum(w1[:, None] * s_tile, axis=0).to(out_ptr.dtype.element_ty), mask=h_mask)
            if Q >= 3:
                tl.store(o_tok_base + 2 * stride_o_q + h_offs, tl.sum(w2[:, None] * s_tile, axis=0).to(out_ptr.dtype.element_ty), mask=h_mask)
            if Q >= 4:
                tl.store(o_tok_base + 3 * stride_o_q + h_offs, tl.sum(w3[:, None] * s_tile, axis=0).to(out_ptr.dtype.element_ty), mask=h_mask)
    else:
        out_ss0 = 0.0
        if Q >= 2:
            out_ss1 = 0.0
        if Q >= 3:
            out_ss2 = 0.0
        if Q >= 4:
            out_ss3 = 0.0
        for h_start in range(0, H, BLOCK_H):
            h_offs = h_start + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            s_tile = tl.load(s_tok_base + m_offs[:, None] * stride_s_m + h_offs[None, :], mask=m_mask[:, None] & h_mask[None, :], other=0.0, eviction_policy="evict_last").to(tl.float32)
            o0 = tl.sum(w0[:, None] * s_tile, axis=0)
            out_ss0 += tl.sum(o0 * o0, axis=0)
            if Q >= 2:
                o1 = tl.sum(w1[:, None] * s_tile, axis=0)
                out_ss1 += tl.sum(o1 * o1, axis=0)
            if Q >= 3:
                o2 = tl.sum(w2[:, None] * s_tile, axis=0)
                out_ss2 += tl.sum(o2 * o2, axis=0)
            if Q >= 4:
                o3 = tl.sum(w3[:, None] * s_tile, axis=0)
                out_ss3 += tl.sum(o3 * o3, axis=0)

        inv_o0 = tl.rsqrt(out_ss0 * inv_H + eps)
        if Q >= 2:
            inv_o1 = tl.rsqrt(out_ss1 * inv_H + eps)
        if Q >= 3:
            inv_o2 = tl.rsqrt(out_ss2 * inv_H + eps)
        if Q >= 4:
            inv_o3 = tl.rsqrt(out_ss3 * inv_H + eps)

        for h_start in range(0, H, BLOCK_H):
            h_offs = h_start + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            s_tile = tl.load(s_tok_base + m_offs[:, None] * stride_s_m + h_offs[None, :], mask=m_mask[:, None] & h_mask[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
            g0 = tl.load(norm_w_ptr + h_offs, mask=h_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            tl.store(o_tok_base + h_offs, (tl.sum(w0[:, None] * s_tile, axis=0) * inv_o0 * g0).to(out_ptr.dtype.element_ty), mask=h_mask)
            if Q >= 2:
                g1 = tl.load(norm_w_ptr + stride_nw_q + h_offs, mask=h_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                tl.store(o_tok_base + stride_o_q + h_offs, (tl.sum(w1[:, None] * s_tile, axis=0) * inv_o1 * g1).to(out_ptr.dtype.element_ty), mask=h_mask)
            if Q >= 3:
                g2 = tl.load(norm_w_ptr + 2 * stride_nw_q + h_offs, mask=h_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                tl.store(o_tok_base + 2 * stride_o_q + h_offs, (tl.sum(w2[:, None] * s_tile, axis=0) * inv_o2 * g2).to(out_ptr.dtype.element_ty), mask=h_mask)
            if Q >= 4:
                g3 = tl.load(norm_w_ptr + 3 * stride_nw_q + h_offs, mask=h_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                tl.store(o_tok_base + 3 * stride_o_q + h_offs, (tl.sum(w3[:, None] * s_tile, axis=0) * inv_o3 * g3).to(out_ptr.dtype.element_ty), mask=h_mask)


def _select_attn_res_kernel_and_launch(
    states: torch.Tensor, queries: torch.Tensor, norm_weights: Optional[torch.Tensor], out: torch.Tensor,
    *, eps: float, normalize_values: bool, queries_prescaled: bool,
) -> None:
    M, T, H = states.shape
    Q = queries.shape[0]
    assert 1 <= Q <= 4
    M_PAD = 4 if M <= 4 else (8 if M <= 8 else (16 if M <= 16 else _next_pow2(M)))
    has_norm = norm_weights is not None
    dummy_nw = norm_weights if has_norm else queries
    stride_nw_q = norm_weights.stride(0) if has_norm else 0
    inv_H, inv_sqrt_H = 1.0 / float(H), 1.0 / math.sqrt(float(H))
    dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(states.device)
    BLOCK_H = 512 if H % 512 == 0 else (256 if H % 256 == 0 else 512)
    launch_triton_fast(
        _fused_attn_res_rmsnorm_chunked_kernel, (T,),
        (states, queries, dummy_nw, out, states.stride(0), states.stride(1), queries.stride(0),
         stride_nw_q, out.stride(0), out.stride(1), M, H, inv_H, inv_sqrt_H, eps),
        {"Q": Q, "M_PAD": M_PAD, "BLOCK_H": BLOCK_H, "NORMALIZE_VALUES": normalize_values,
         "HAS_NORM": has_norm, "QUERIES_PRESCALED": queries_prescaled},
        num_warps=4, stream_ptr=stream_ptr, dev_idx=dev_idx, capturing=capturing, num_stages=None,
        spec_key=(
            triton_ptr_spec(states, queries, dummy_nw, out),
            stride_spec(states.stride(0), states.stride(1), queries.stride(0), stride_nw_q, out.stride(0), out.stride(1), H),
        ),
    )


def fused_attn_res_rmsnorm(
    states: torch.Tensor, queries: torch.Tensor, norm_weights: Optional[torch.Tensor] = None, *,
    eps: float = DEFAULT_RMS_NORM_EPS, normalize_values: bool = True, queries_prescaled: bool = False,
    out_dtype: Optional[torch.dtype] = None, out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert states.ndim == 3, f"Expected states [M, T, H], got {tuple(states.shape)}"
    M, T, H = states.shape
    assert M >= 1 and states.stride(-1) == 1
    if queries.ndim == 1:
        queries = queries.unsqueeze(0)
    assert queries.ndim == 2 and queries.shape[1] == H
    if queries.stride(-1) != 1:
        queries = queries.contiguous()
    Q = queries.shape[0]
    if norm_weights is not None:
        if norm_weights.ndim == 1:
            norm_weights = norm_weights.unsqueeze(0)
        assert norm_weights.ndim == 2 and norm_weights.shape == (Q, H)
        if norm_weights.stride(-1) != 1:
            norm_weights = norm_weights.contiguous()
    if out_dtype is None:
        out_dtype = norm_weights.dtype if norm_weights is not None else torch.float32
    if out is None:
        out = torch.empty((Q, T, H), dtype=out_dtype, device=states.device)
    else:
        assert tuple(out.shape) == (Q, T, H) and out.stride(-1) == 1
    if T == 0:
        return out
    for q_start in range(0, Q, 4):
        q_end = min(q_start + 4, Q)
        _select_attn_res_kernel_and_launch(
            states, queries[q_start:q_end], norm_weights[q_start:q_end] if norm_weights is not None else None,
            out[q_start:q_end], eps=eps, normalize_values=normalize_values, queries_prescaled=queries_prescaled,
        )
    return out


class Inkling2AttnResState:
    """Preallocated fixed-buffer Block AttnRes state (CUDA-Graph safe)."""

    def __init__(
        self, hidden_states: torch.Tensor, *, max_blocks: int = DEFAULT_MAX_BLOCKS,
        n_layers_per_block: int = 6, state_dtype: torch.dtype = torch.float32,
        enable_loop_buffers: bool = False, max_prev_pass_blocks: Optional[int] = None,
    ) -> None:
        assert hidden_states.ndim == 2
        T, H = hidden_states.shape
        self.max_blocks, self.n_layers_per_block, self.state_dtype = max_blocks, n_layers_per_block, state_dtype
        self.num_tokens, self.hidden_size = T, H
        self.states = torch.empty((max_blocks, T, H), dtype=state_dtype, device=hidden_states.device)
        self.states[0].copy_(hidden_states)
        self.num_blocks = 0
        self._snapshot_num_blocks, self._prev_pass_num_blocks = 0, 0
        self._snapshot_partial: Optional[torch.Tensor] = None
        self._prev_pass_buf: Optional[torch.Tensor] = None
        if enable_loop_buffers:
            prev_cap = max_prev_pass_blocks if max_prev_pass_blocks is not None else max_blocks
            self._snapshot_partial = torch.empty((T, H), dtype=state_dtype, device=hidden_states.device)
            self._prev_pass_buf = torch.empty((prev_cap, T, H), dtype=state_dtype, device=hidden_states.device)

    def reset(self, hidden_states: torch.Tensor) -> None:
        assert hidden_states.shape == (self.num_tokens, self.hidden_size)
        self.num_blocks, self._prev_pass_num_blocks = 0, 0
        self.states[0].copy_(hidden_states)

    @property
    def partial(self) -> torch.Tensor:
        return self.states[self.num_blocks]

    @property
    def active_states(self) -> torch.Tensor:
        return self.states[: self.num_blocks + 1]

    @property
    def prev_pass_states(self) -> torch.Tensor:
        assert self._prev_pass_buf is not None and self._prev_pass_num_blocks > 0
        return self._prev_pass_buf[: self._prev_pass_num_blocks]

    def is_block_boundary(self, layer_idx: int) -> bool:
        return layer_idx % self.n_layers_per_block == 0

    def commit_block(self) -> torch.Tensor:
        next_idx = self.num_blocks + 1
        assert next_idx < self.max_blocks, f"Block count exceeded max_blocks={self.max_blocks}"
        self.num_blocks = next_idx
        return self.states[next_idx]

    def add_attention_output(self, layer_idx: int, attn_output: torch.Tensor, *, is_block_boundary: Optional[bool] = None) -> None:
        boundary = self.is_block_boundary(layer_idx) if is_block_boundary is None else is_block_boundary
        if boundary:
            self.commit_block().copy_(attn_output)
        else:
            self.states[self.num_blocks].add_(attn_output)

    def add_mlp_output(self, mlp_output: torch.Tensor) -> None:
        self.states[self.num_blocks].add_(mlp_output)

    def save_snapshot(self, *, skip_partial_copy: bool = False) -> None:
        self._snapshot_num_blocks = self.num_blocks
        if skip_partial_copy:
            return
        if self._snapshot_partial is None:
            self._snapshot_partial = torch.empty_like(self.states[0])
        self._snapshot_partial.copy_(self.states[self.num_blocks])

    def restore_snapshot(
        self, *, save_prev_pass: bool = True, skip_first_loop_block: int = 1, restore_partial: bool = True,
    ) -> Optional[torch.Tensor]:
        if restore_partial:
            assert self._snapshot_partial is not None, "Call save_snapshot() first"
        prev_view: Optional[torch.Tensor] = None
        if save_prev_pass:
            start_idx, end_idx = self._snapshot_num_blocks + skip_first_loop_block, self.num_blocks + 1
            count = end_idx - start_idx
            assert count >= 1, f"Invalid previous-pass slice [{start_idx}:{end_idx}]"
            if self._prev_pass_buf is None:
                self._prev_pass_buf = torch.empty((self.max_blocks, self.num_tokens, self.hidden_size), dtype=self.state_dtype, device=self.states.device)
            assert count <= self._prev_pass_buf.shape[0]
            self._prev_pass_buf[:count].copy_(self.states[start_idx:end_idx])
            self._prev_pass_num_blocks = count
            prev_view = self._prev_pass_buf[:count]
        self.num_blocks = self._snapshot_num_blocks
        if restore_partial:
            assert self._snapshot_partial is not None
            self.states[self.num_blocks].copy_(self._snapshot_partial)
        return prev_view


class BlockAttentionResidual(nn.Module):
    def __init__(self, hidden_size: int, num_queries: int = 1, eps: float = DEFAULT_RMS_NORM_EPS, normalize_values: bool = True) -> None:
        super().__init__()
        self.hidden_size, self.num_queries, self.eps, self.normalize_values = hidden_size, num_queries, eps, normalize_values
        shape = (hidden_size,) if num_queries == 1 else (num_queries, hidden_size)
        self.query = nn.Parameter(torch.zeros(shape, dtype=torch.float32))

    def forward(
        self, states: torch.Tensor, partial: Optional[torch.Tensor] = None, *,
        norm_weights: Optional[torch.Tensor] = None, out_dtype: Optional[torch.dtype] = None, out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if partial is not None:
            states = torch.cat([states, partial.unsqueeze(0)], dim=0)
        return fused_attn_res_rmsnorm(states, self.query, norm_weights=norm_weights, eps=self.eps, normalize_values=self.normalize_values, out_dtype=out_dtype, out=out)


class MessageAttentionResidual(nn.Module):
    def __init__(self, num_loop_layers: int, hidden_size: int, num_messages: int = 4, eps: float = DEFAULT_RMS_NORM_EPS, normalize_values: bool = True) -> None:
        super().__init__()
        self.num_loop_layers, self.hidden_size, self.num_messages = num_loop_layers, hidden_size, num_messages
        self.eps, self.normalize_values = eps, normalize_values
        self.query = nn.Parameter(torch.zeros(num_loop_layers, num_messages, hidden_size, dtype=torch.float32))

    def forward(
        self, prev_states: torch.Tensor, loop_layer_idx: int, *,
        prev_partial: Optional[torch.Tensor] = None, out_dtype: Optional[torch.dtype] = None, out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if prev_partial is not None:
            prev_states = torch.cat([prev_states, prev_partial.unsqueeze(0)], dim=0)
        return fused_attn_res_rmsnorm(
            prev_states, self.query[loop_layer_idx], norm_weights=None, eps=self.eps,
            normalize_values=self.normalize_values, out_dtype=out_dtype if out_dtype is not None else torch.float32, out=out,
        )


@triton.jit(do_not_specialize=_DUAL_NORM_BATCHED_NO_SPEC)
def _dual_rmsnorm_concat_batched_chunked_kernel(
    h_ptr, m_ptr, out_ptr, stride_h_q: tl.int64, stride_h_t: tl.int64,
    stride_m_q: tl.int64, stride_m_t: tl.int64, stride_o_q: tl.int64, stride_o_t: tl.int64,
    H, inv_H, eps, Q: tl.constexpr, SHARE_H: tl.constexpr, BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    pid_role = tl.program_id(1)
    out_ty = out_ptr.dtype.element_ty
    if SHARE_H:
        src_base = (h_ptr + t * stride_h_t) if pid_role == 0 else (m_ptr + (pid_role - 1) * stride_m_q + t * stride_m_t)
    else:
        q = pid_role // 2
        src_base = (h_ptr + q * stride_h_q + t * stride_h_t) if (pid_role % 2 == 0) else (m_ptr + q * stride_m_q + t * stride_m_t)

    ss = 0.0
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        x = tl.load(src_base + h_offs, mask=h_offs < H, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)
    inv_rms = tl.rsqrt(ss * inv_H + eps)

    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        y = (tl.load(src_base + h_offs, mask=h_mask, other=0.0).to(tl.float32) * inv_rms).to(out_ty)
        if SHARE_H:
            if pid_role == 0:
                for qq in tl.static_range(Q):
                    tl.store(out_ptr + qq * stride_o_q + t * stride_o_t + h_offs, y, mask=h_mask)
            else:
                tl.store(out_ptr + (pid_role - 1) * stride_o_q + t * stride_o_t + H + h_offs, y, mask=h_mask)
        else:
            q = pid_role // 2
            h_off = 0 if (pid_role % 2 == 0) else H
            tl.store(out_ptr + q * stride_o_q + t * stride_o_t + h_off + h_offs, y, mask=h_mask)


def fused_dual_rmsnorm_concat(
    hidden_states: torch.Tensor, message: torch.Tensor, *,
    eps: float = DEFAULT_RMS_NORM_EPS, out_dtype: torch.dtype = torch.bfloat16, out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert hidden_states.ndim == 2 and message.shape == hidden_states.shape
    T, H = hidden_states.shape
    if hidden_states.stride(-1) != 1:
        hidden_states = hidden_states.contiguous()
    if message.stride(-1) != 1:
        message = message.contiguous()
    if out is None:
        out = torch.empty((T, 2 * H), dtype=out_dtype, device=hidden_states.device)
    else:
        assert tuple(out.shape) == (T, 2 * H) and out.stride(-1) == 1
    if T == 0:
        return out
    m3, o3 = message.unsqueeze(0), out.unsqueeze(0)
    dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(hidden_states.device)
    block_h = min(1024, max(64, _next_pow2(H)))
    launch_triton_fast(
        _dual_rmsnorm_concat_batched_chunked_kernel, (T, 2),
        (hidden_states, m3, o3, 0, hidden_states.stride(0), m3.stride(0), m3.stride(1),
         o3.stride(0), o3.stride(1), H, 1.0 / float(H), eps),
        {"Q": 1, "SHARE_H": True, "BLOCK_H": block_h},
        num_warps=8, stream_ptr=stream_ptr, dev_idx=dev_idx, capturing=capturing,
        spec_key=(triton_ptr_spec(hidden_states, m3, o3), stride_spec(0, hidden_states.stride(0), m3.stride(0), m3.stride(1), o3.stride(0), o3.stride(1), H)),
    )
    return out


@triton.jit(do_not_specialize=_MG_MIX_NO_SPEC)
def _fused_message_gate_mix_rmsnorm_chunked_kernel(
    h_ptr, m_ptr, f_ptr, g_ptr, norm_w_ptr, out_ptr,
    stride_h_t: tl.int64, stride_m_t: tl.int64, stride_f_t: tl.int64, stride_g_t: tl.int64, stride_o_t: tl.int64,
    H, inv_H, eps, HAS_NORM: tl.constexpr, BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if HAS_NORM:
        ss = 0.0
        for h_start in range(0, H, BLOCK_H):
            h_offs = h_start + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H
            h = tl.load(h_ptr + t * stride_h_t + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            m = tl.load(m_ptr + t * stride_m_t + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            f = tl.extra.cuda.libdevice.tanh(tl.load(f_ptr + t * stride_f_t + h_offs, mask=h_mask, other=0.0).to(tl.float32))
            g = tl.extra.cuda.libdevice.tanh(tl.load(g_ptr + t * stride_g_t + h_offs, mask=h_mask, other=0.0).to(tl.float32))
            mixed = (1.0 - f) * h + g * m
            ss += tl.sum(mixed * mixed, axis=0)
        inv_rms = tl.rsqrt(ss * inv_H + eps)

    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        h = tl.load(h_ptr + t * stride_h_t + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + t * stride_m_t + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        f = tl.extra.cuda.libdevice.tanh(tl.load(f_ptr + t * stride_f_t + h_offs, mask=h_mask, other=0.0).to(tl.float32))
        g = tl.extra.cuda.libdevice.tanh(tl.load(g_ptr + t * stride_g_t + h_offs, mask=h_mask, other=0.0).to(tl.float32))
        mixed = (1.0 - f) * h + g * m
        if HAS_NORM:
            gamma = tl.load(norm_w_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            mixed = mixed * inv_rms * gamma
        tl.store(out_ptr + t * stride_o_t + h_offs, mixed.to(out_ptr.dtype.element_ty), mask=h_mask)


def fused_message_gate_mix_rmsnorm(
    hidden_states: torch.Tensor, message: torch.Tensor, forget_logits: torch.Tensor, gain_logits: torch.Tensor,
    norm_weight: Optional[torch.Tensor] = None, *, eps: float = DEFAULT_RMS_NORM_EPS,
    out_dtype: Optional[torch.dtype] = None, out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    T, H = hidden_states.shape
    if out_dtype is None:
        out_dtype = norm_weight.dtype if norm_weight is not None else torch.float32
    if out is None:
        out = torch.empty((T, H), dtype=out_dtype, device=hidden_states.device)
    if T == 0:
        return out
    has_norm = norm_weight is not None
    dummy_nw = norm_weight if has_norm else hidden_states
    dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(hidden_states.device)
    block_h = min(1024, max(64, _next_pow2(H)))
    launch_triton_fast(
        _fused_message_gate_mix_rmsnorm_chunked_kernel, (T,),
        (hidden_states, message, forget_logits, gain_logits, dummy_nw, out,
         hidden_states.stride(0), message.stride(0), forget_logits.stride(0), gain_logits.stride(0), out.stride(0), H, 1.0 / float(H), eps),
        {"HAS_NORM": has_norm, "BLOCK_H": block_h},
        num_warps=8, stream_ptr=stream_ptr, dev_idx=dev_idx, capturing=capturing,
        spec_key=(
            triton_ptr_spec(hidden_states, message, forget_logits, gain_logits, dummy_nw, out),
            stride_spec(hidden_states.stride(0), message.stride(0), forget_logits.stride(0), gain_logits.stride(0), out.stride(0), H),
        ),
    )
    return out


@triton.jit(do_not_specialize=("T",))
def _fg_tanh_mix_dot_kernel(
    z_ptr, fg_w_ptr, h_ptr, m_ptr, out_ptr,
    stride_z_q: tl.int64, stride_z_t: tl.int64, stride_w_q: tl.int64, stride_w_h: tl.int64,
    stride_h_q: tl.int64, stride_h_t: tl.int64, stride_m_q: tl.int64, stride_m_t: tl.int64,
    stride_o_q: tl.int64, stride_o_t: tl.int64, T, H, R,
    SHARE_H: tl.constexpr, R_PAD: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr,
    INPUT_PREC: tl.constexpr, USE_BF16_DOT: tl.constexpr = False,
):
    pid_t, pid_h, q = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    t_offs, h_offs, r_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T), pid_h * BLOCK_H + tl.arange(0, BLOCK_H), tl.arange(0, R_PAD)
    t_mask, h_mask, r_mask = t_offs < T, h_offs < H, r_offs < R
    rh_mask = r_mask[:, None] & h_mask[None, :]
    z_ptrs = z_ptr + q * stride_z_q + t_offs[:, None] * stride_z_t + r_offs[None, :]
    fw_ptrs = fg_w_ptr + q * stride_w_q + h_offs[None, :] * stride_w_h + r_offs[:, None]
    gw_ptrs = fg_w_ptr + q * stride_w_q + (H + h_offs[None, :]) * stride_w_h + r_offs[:, None]

    if USE_BF16_DOT:
        z_tile = tl.load(z_ptrs, mask=t_mask[:, None] & r_mask[None, :], other=0.0).to(tl.bfloat16)
        f = tl.extra.cuda.libdevice.tanh(tl.dot(z_tile, tl.load(fw_ptrs, mask=rh_mask, other=0.0, eviction_policy="evict_last").to(tl.bfloat16), out_dtype=tl.float32))
        g = tl.extra.cuda.libdevice.tanh(tl.dot(z_tile, tl.load(gw_ptrs, mask=rh_mask, other=0.0, eviction_policy="evict_last").to(tl.bfloat16), out_dtype=tl.float32))
    else:
        z_tile = tl.load(z_ptrs, mask=t_mask[:, None] & r_mask[None, :], other=0.0).to(tl.float32)
        f = tl.extra.cuda.libdevice.tanh(tl.dot(z_tile, tl.load(fw_ptrs, mask=rh_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), input_precision=INPUT_PREC))
        g = tl.extra.cuda.libdevice.tanh(tl.dot(z_tile, tl.load(gw_ptrs, mask=rh_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), input_precision=INPUT_PREC))

    hq_off, th_mask = (0 if SHARE_H else q * stride_h_q), t_mask[:, None] & h_mask[None, :]
    h_tile = tl.load(h_ptr + hq_off + t_offs[:, None] * stride_h_t + h_offs[None, :], mask=th_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    m_tile = tl.load(m_ptr + q * stride_m_q + t_offs[:, None] * stride_m_t + h_offs[None, :], mask=th_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    tl.store(out_ptr + q * stride_o_q + t_offs[:, None] * stride_o_t + h_offs[None, :], ((1.0 - f) * h_tile + g * m_tile).to(out_ptr.dtype.element_ty), mask=th_mask)


@triton.jit(do_not_specialize=_T5_NORM_BATCHED_NO_SPEC)
def _batched_t5_rmsnorm_chunked_kernel(
    x_ptr, nw_ptr, out_ptr, stride_x_q: tl.int64, stride_x_t: tl.int64, stride_nw_q: tl.int64,
    stride_o_q: tl.int64, stride_o_t: tl.int64, H, inv_H, eps, SHARE_NW: tl.constexpr, BLOCK_H: tl.constexpr,
):
    t, q = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    xb, ob = x_ptr + q * stride_x_q + t * stride_x_t, out_ptr + q * stride_o_q + t * stride_o_t
    nw_off = 0 if SHARE_NW else q * stride_nw_q
    ss = 0.0
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        x = tl.load(xb + h_offs, mask=h_offs < H, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)
    inv = tl.rsqrt(ss * inv_H + eps)
    out_ty = out_ptr.dtype.element_ty
    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        x = tl.load(xb + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        g = tl.load(nw_ptr + nw_off + h_offs, mask=h_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        tl.store(ob + h_offs, (x * inv * g).to(out_ty), mask=h_mask)


def _launch_fg_tanh_mix_and_norm(
    z_3: torch.Tensor, fg_3: torch.Tensor, h_in: torch.Tensor, m_3: torch.Tensor, out_3: torch.Tensor,
    norm_weights: Optional[torch.Tensor], *, H: int, R: int, eps: float, share_h: bool, share_nw: bool,
    down_dtype: torch.dtype, dev_idx: int, stream_ptr: int, capturing: bool,
) -> None:
    Q, T, _ = m_3.shape
    mix_dst = torch.empty((Q, T, H), dtype=torch.float32, device=m_3.device) if norm_weights is not None else out_3
    stride_hq, stride_ht = (0 if share_h else h_in.stride(0)), (h_in.stride(0) if share_h else h_in.stride(1))
    r_pad = max(16, _next_pow2(R))
    use_bf16_dot = (down_dtype == torch.bfloat16) and (fg_3.dtype == torch.bfloat16)
    high_prec = down_dtype == torch.float32
    bt = 16 if T <= 16 else (64 if (use_bf16_dot or high_prec) else 32)
    launch_triton_fast(
        _fg_tanh_mix_dot_kernel, (_cdiv(T, bt), _cdiv(H, 64), Q),
        (z_3, fg_3, h_in, m_3, mix_dst, z_3.stride(0), z_3.stride(1), fg_3.stride(0), fg_3.stride(1),
         stride_hq, stride_ht, m_3.stride(0), m_3.stride(1), mix_dst.stride(0), mix_dst.stride(1), T, H, R),
        {"SHARE_H": share_h, "R_PAD": r_pad, "BLOCK_T": bt, "BLOCK_H": 64,
         "INPUT_PREC": "tf32x3" if high_prec else "tf32", "USE_BF16_DOT": use_bf16_dot},
        num_warps=8 if use_bf16_dot else 4, stream_ptr=stream_ptr, dev_idx=dev_idx, capturing=capturing,
        spec_key=(
            triton_ptr_spec(z_3, fg_3, h_in, m_3, mix_dst),
            stride_spec(z_3.stride(0), z_3.stride(1), fg_3.stride(0), fg_3.stride(1), stride_hq, stride_ht, m_3.stride(0), m_3.stride(1), mix_dst.stride(0), mix_dst.stride(1), H, R),
        ),
    )
    if norm_weights is not None:
        nw_stride = 0 if share_nw else norm_weights.stride(0)
        launch_triton_fast(
            _batched_t5_rmsnorm_chunked_kernel, (T, Q),
            (mix_dst, norm_weights, out_3, mix_dst.stride(0), mix_dst.stride(1), nw_stride, out_3.stride(0), out_3.stride(1), H, 1.0 / float(H), eps),
            {"SHARE_NW": share_nw, "BLOCK_H": min(1024, max(64, _next_pow2(H)))},
            num_warps=8, stream_ptr=stream_ptr, dev_idx=dev_idx, capturing=capturing,
            spec_key=(triton_ptr_spec(mix_dst, norm_weights, out_3), stride_spec(mix_dst.stride(0), mix_dst.stride(1), nw_stride, out_3.stride(0), out_3.stride(1), H)),
        )


def fused_message_gate_batched(
    hidden_states: torch.Tensor, messages: torch.Tensor, down_weights_t: torch.Tensor, fg_weights_packed: torch.Tensor,
    *, norm_weights: Optional[torch.Tensor] = None, eps: float = DEFAULT_RMS_NORM_EPS,
    out_dtype: Optional[torch.dtype] = None, out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    Q, T, H = messages.shape
    R = int(down_weights_t.shape[2])
    share_h = hidden_states.ndim == 2
    assert hidden_states.shape == ((T, H) if share_h else (Q, T, H))
    if hidden_states.stride(-1) != 1:
        hidden_states = hidden_states.contiguous()
    if messages.stride(-1) != 1:
        messages = messages.contiguous()
    if out_dtype is None:
        out_dtype = norm_weights.dtype if norm_weights is not None else torch.float32
    if out is None:
        out = torch.empty((Q, T, H), dtype=out_dtype, device=messages.device)
    else:
        assert tuple(out.shape) == (Q, T, H) and out.stride(-1) == 1
    if T == 0:
        return out

    share_nw = False
    if norm_weights is not None:
        share_nw = norm_weights.ndim == 1
        assert norm_weights.shape == ((H,) if share_nw else (Q, H))
        if norm_weights.stride(-1) != 1:
            norm_weights = norm_weights.contiguous()

    gate_in = torch.empty((Q, T, 2 * H), dtype=down_weights_t.dtype, device=messages.device)
    roles = (Q + 1) if share_h else (2 * Q)
    stride_hq, stride_ht = (0 if share_h else hidden_states.stride(0)), (hidden_states.stride(0) if share_h else hidden_states.stride(1))
    dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(messages.device)
    launch_triton_fast(
        _dual_rmsnorm_concat_batched_chunked_kernel, (T, roles),
        (hidden_states, messages, gate_in, stride_hq, stride_ht, messages.stride(0), messages.stride(1),
         gate_in.stride(0), gate_in.stride(1), H, 1.0 / float(H), eps),
        {"Q": Q, "SHARE_H": share_h, "BLOCK_H": min(1024, max(64, _next_pow2(H)))},
        num_warps=8, stream_ptr=stream_ptr, dev_idx=dev_idx, capturing=capturing,
        spec_key=(triton_ptr_spec(hidden_states, messages, gate_in), stride_spec(stride_hq, stride_ht, messages.stride(0), messages.stride(1), gate_in.stride(0), gate_in.stride(1), H)),
    )
    z = torch.bmm(gate_in, down_weights_t)

    if R <= 128 and H >= 64 and fg_weights_packed.stride(-1) == 1:
        _launch_fg_tanh_mix_and_norm(
            z, fg_weights_packed, hidden_states, messages, out, norm_weights,
            H=H, R=R, eps=eps, share_h=share_h, share_nw=share_nw, down_dtype=down_weights_t.dtype,
            dev_idx=dev_idx, stream_ptr=stream_ptr, capturing=capturing,
        )
        return out

    fg_logits = torch.bmm(z.to(fg_weights_packed.dtype), fg_weights_packed.transpose(1, 2))
    for q in range(Q):
        fused_message_gate_mix_rmsnorm(
            hidden_states if share_h else hidden_states[q], messages[q], fg_logits[q, :, :H], fg_logits[q, :, H:],
            norm_weight=(norm_weights if share_nw else norm_weights[q]) if norm_weights is not None else None,
            eps=eps, out_dtype=out_dtype, out=out[q],
        )
    return out


def fused_message_gate(
    hidden_states: torch.Tensor, message: torch.Tensor, down_weight: torch.Tensor,
    forget_weight: torch.Tensor, gain_weight: torch.Tensor, *,
    norm_weight: Optional[torch.Tensor] = None, eps: float = DEFAULT_RMS_NORM_EPS,
    out_dtype: Optional[torch.dtype] = None, fg_weight_packed: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert hidden_states.ndim == 2 and message.shape == hidden_states.shape
    T, H = hidden_states.shape
    R = down_weight.shape[0]
    if out_dtype is None:
        out_dtype = norm_weight.dtype if norm_weight is not None else torch.float32
    if T == 0:
        return out if out is not None else torch.empty((0, H), dtype=out_dtype, device=hidden_states.device)

    gate_in = fused_dual_rmsnorm_concat(hidden_states, message, eps=eps, out_dtype=down_weight.dtype)
    z_raw = torch.nn.functional.linear(gate_in, down_weight)
    dev_idx, stream_ptr, capturing = get_cuda_launch_ctx(hidden_states.device)

    if fg_weight_packed is not None and R <= 128 and H >= 64 and fg_weight_packed.stride(-1) == 1:
        if out is None:
            out = torch.empty((T, H), dtype=out_dtype, device=hidden_states.device)
        if hidden_states.stride(-1) != 1:
            hidden_states = hidden_states.contiguous()
        if message.stride(-1) != 1:
            message = message.contiguous()
        nw_use = (norm_weight if norm_weight.stride(-1) == 1 else norm_weight.contiguous()) if norm_weight is not None else None
        _launch_fg_tanh_mix_and_norm(
            z_raw.unsqueeze(0), fg_weight_packed.unsqueeze(0), hidden_states, message.unsqueeze(0),
            out.unsqueeze(0), nw_use, H=H, R=R, eps=eps, share_h=True, share_nw=True,
            down_dtype=down_weight.dtype, dev_idx=dev_idx, stream_ptr=stream_ptr, capturing=capturing,
        )
        return out

    fg_dtype = fg_weight_packed.dtype if fg_weight_packed is not None else forget_weight.dtype
    z = z_raw.to(fg_dtype)
    if fg_weight_packed is not None:
        fg_logits = torch.nn.functional.linear(z, fg_weight_packed)
        f_logits, g_logits = fg_logits[:, :H], fg_logits[:, H:]
    else:
        f_logits, g_logits = torch.nn.functional.linear(z, forget_weight), torch.nn.functional.linear(z, gain_weight)
    return fused_message_gate_mix_rmsnorm(hidden_states, message, f_logits, g_logits, norm_weight=norm_weight, eps=eps, out_dtype=out_dtype, out=out)


class MessageGate(nn.Module):
    def __init__(self, hidden_size: int, gate_rank: int = 64, eps: float = DEFAULT_RMS_NORM_EPS,
                 down_dtype: torch.dtype = torch.bfloat16, fg_dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.hidden_size, self.gate_rank, self.eps = hidden_size, gate_rank, eps
        self.down_weight = nn.Parameter(torch.empty(gate_rank, 2 * hidden_size, dtype=down_dtype))
        self.forget_weight = nn.Parameter(torch.empty(hidden_size, gate_rank, dtype=fg_dtype))
        self.gain_weight = nn.Parameter(torch.empty(hidden_size, gate_rank, dtype=fg_dtype))
        self._fg_weight_packed: Optional[torch.Tensor] = None

    def pack_weights(self) -> None:
        fw, gw = self.forget_weight.data, self.gain_weight.data
        if fw.dtype != gw.dtype:
            fw, gw = fw.float(), gw.float()
        packed = torch.cat([fw, gw], dim=0).contiguous()
        if (self._fg_weight_packed is not None and self._fg_weight_packed.shape == packed.shape
                and self._fg_weight_packed.dtype == packed.dtype and self._fg_weight_packed.device == packed.device):
            self._fg_weight_packed.copy_(packed)
        else:
            self._fg_weight_packed = packed

    def forward(self, hidden_states: torch.Tensor, message: torch.Tensor, *, norm_weight: Optional[torch.Tensor] = None,
                out_dtype: Optional[torch.dtype] = None, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        return fused_message_gate(
            hidden_states, message, self.down_weight, self.forget_weight, self.gain_weight,
            norm_weight=norm_weight, eps=self.eps, out_dtype=out_dtype, fg_weight_packed=self._fg_weight_packed, out=out,
        )


__all__ = [
    "DEFAULT_MAX_BLOCKS", "DEFAULT_RMS_NORM_EPS", "BlockAttentionResidual", "Inkling2AttnResState",
    "MessageAttentionResidual", "MessageGate", "fused_attn_res_rmsnorm", "fused_dual_rmsnorm_concat",
    "fused_message_gate", "fused_message_gate_batched", "fused_message_gate_mix_rmsnorm",
]
