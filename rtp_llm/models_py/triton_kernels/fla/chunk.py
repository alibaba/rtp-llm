# Adapted from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import functools
import importlib
import logging
from typing import Optional

import torch
import triton
from einops import rearrange

from rtp_llm.models_py.triton_kernels.fla.block import store_ssm_state_to_block_map
from rtp_llm.models_py.triton_kernels.fla.chunk_delta_h import (
    _prepare_ssm_cache_args,
    chunk_gated_delta_rule_fwd_h,
    chunk_gated_delta_rule_fwd_h_o_cache,
)
from rtp_llm.models_py.triton_kernels.fla.chunk_fwd import (
    chunk_gated_delta_rule_fwd_intra,
    chunk_gated_delta_rule_fwd_intra_a_only,
)
from rtp_llm.models_py.triton_kernels.fla.chunk_o import chunk_fwd_o
from rtp_llm.models_py.triton_kernels.fla.chunk_scaled_dot_kkt import (
    chunk_scaled_dot_kkt_fwd,
    chunk_scaled_dot_kkt_fwd_kernel,
)
from rtp_llm.models_py.triton_kernels.fla.cumsum import (
    chunk_local_cumsum,
    chunk_local_cumsum_scalar_kernel,
)
from rtp_llm.models_py.triton_kernels.fla.index import (
    fast_launch_triton_kernel,
    prepare_chunk_indices,
)
from rtp_llm.models_py.triton_kernels.fla.l2norm import fused_l2norm_qk, l2norm_fwd
from rtp_llm.models_py.triton_kernels.fla.solve_tril import (
    _select_solve_tril_dot_precision,
    solve_tril,
    solve_tril_64x64_kernel,
)
from rtp_llm.models_py.triton_kernels.fla.utils import (
    SUPPRESS_LEVEL,
    autocast_custom_fwd,
    custom_device_ctx,
    env_flag,
    input_guard,
    is_amd,
    is_amd_cdna3,
)
from rtp_llm.models_py.triton_kernels.fla.wy_fast import (
    recompute_w_u_fwd,
    recompute_w_u_fwd_kernel,
)

RCP_LN2 = 1.0 / 0.6931471805599453
logger = logging.getLogger(__name__)

# All Qwen3.5/Qwen3.6 runtime (Hg, H, K, V) shapes that the FlyDSL megakernel
# targets. ENABLED_SHAPES is the subset with validated correctness AND acceptable
# performance. Shapes in TARGET but not ENABLED (e.g. (8,8,128,128)) have passed
# correctness but show FlyDSL perf regression vs Triton, so they stay on Triton.
# Future shapes should be added to TARGET first, then promoted to ENABLED after
# both correctness and performance validation.
FLYDSL_CHUNK_GDN_ENABLED_SHAPES = frozenset({
    (16, 16, 128, 128), (16, 32, 128, 128), (8, 16, 128, 128), (16, 48, 128, 128),
    (16, 64, 128, 128), (8, 24, 128, 128), (8, 32, 128, 128), (4, 16, 128, 128), (2, 8, 128, 128),
})
FLYDSL_CHUNK_GDN_TARGET_SHAPES = FLYDSL_CHUNK_GDN_ENABLED_SHAPES | {(8, 8, 128, 128)}


@functools.lru_cache(maxsize=None)
def _use_flydsl_chunk_gdn() -> bool:
    return env_flag("USE_FLYDSL")


@functools.lru_cache(maxsize=1)
def _is_flydsl_chunk_gdn_importable() -> bool:
    try:
        importlib.import_module("rtp_llm.models_py.triton_kernels.fla._flydsl_compat")
        return True
    except ImportError as exc:
        logger.warning("USE_FLYDSL enabled but AITER/FlyDSL bridge unavailable; falling back to Triton: %s", exc)
        return False


def is_flydsl_chunk_gdn_enabled() -> bool:
    return _use_flydsl_chunk_gdn() and _is_flydsl_chunk_gdn_importable()


def _flydsl_chunk_gdn_shape(q: torch.Tensor, v: torch.Tensor) -> tuple[int, int, int, int]:
    return (q.shape[2], v.shape[2], q.shape[3], v.shape[3])


def is_flydsl_chunk_gdn_shape_supported(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor) -> bool:
    return (
        is_amd_cdna3 and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and beta.dtype in (torch.bfloat16, torch.float32)
        and _flydsl_chunk_gdn_shape(q, v) in FLYDSL_CHUNK_GDN_ENABLED_SHAPES
    )


def _validate_flydsl_chunk_gdn_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor) -> None:
    B, T, Hg, K = q.shape
    _, _, H, V = v.shape
    errors = []
    if not is_amd_cdna3:
        errors.append("AMD/ROCm gfx942 (MI300X/MI308X) backend is required")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        errors.append(f"q/k/v must be bf16, got {q.dtype}/{k.dtype}/{v.dtype}")
    if beta.dtype not in (torch.bfloat16, torch.float32):
        errors.append(f"beta must be bf16 or fp32, got {beta.dtype}")
    shape = (Hg, H, K, V)
    if shape not in FLYDSL_CHUNK_GDN_ENABLED_SHAPES:
        note = "target shape pending correctness" if shape in FLYDSL_CHUNK_GDN_TARGET_SHAPES else "not in Qwen3.5/Qwen3.6 target set"
        errors.append(f"unsupported Hg/H/K/V={shape} ({note})")
    if B < 1 or T < 1:
        errors.append(f"expected non-empty input, got B={B}, T={T}")
    if errors:
        raise ValueError("USE_FLYDSL=1 Chunk-GDN path is unsupported: " + "; ".join(errors))


def chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: Optional[torch.Tensor],
    output_final_state: bool,
    cu_seqlens: Optional[torch.LongTensor] = None,
    state_dtype: Optional[torch.dtype] = None,
):
    # AMD: scale g to log2 domain (multiply cumsum by 1/ln2) so AMD-side
    # downstream kernels can use the single-instruction exp2.
    # NVIDIA: keep the original natural-log domain. The RCP_LN2 (~1.4427) scale
    # is not bit-exact in bf16/fp16 and accumulates non-trivial drift over long
    # contexts, which has been observed to change generation outputs on CUDA.
    if is_amd:
        g = chunk_local_cumsum(
            g,
            chunk_size=64,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
        )
        # AMD-optimized: fused kkt + solve_tril + recompute_w_u
        w, u, A = chunk_gated_delta_rule_fwd_intra(
            k=k,
            v=v,
            g=g,
            beta=beta,
            cu_seqlens=cu_seqlens,
        )
        # The public API must return per-chunk h/v_new. The production FlyDSL
        # path is Qwen3Next's direct-store helper, which skips materialized h.
    else:
        g = chunk_local_cumsum(g, chunk_size=64, cu_seqlens=cu_seqlens)
        # Original pipeline: separate kkt -> solve_tril -> recompute_w_u
        A = chunk_scaled_dot_kkt_fwd(
            k=k,
            beta=beta,
            g_cumsum=g,
            cu_seqlens=cu_seqlens,
            output_dtype=torch.float32,
        )
        A = solve_tril(A=A, cu_seqlens=cu_seqlens, output_dtype=k.dtype)
        w, u = recompute_w_u_fwd(
            k=k,
            v=v,
            beta=beta,
            A=A,
            g_cumsum=g,
            cu_seqlens=cu_seqlens,
        )

    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        state_dtype=state_dtype,
    )
    o = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
    )
    return g, o, A, final_state, w, h, v_new


@torch.compiler.disable
def chunk_gated_delta_rule_flydsl_with_cache_store(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
    prefix_lengths: Optional[torch.Tensor] = None, block_map: Optional[torch.Tensor] = None,
    ssm_states: Optional[torch.Tensor] = None, seq_size_per_block: Optional[int] = None,
    scale: Optional[float] = None, initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = True, cu_seqlens: Optional[torch.LongTensor] = None,
    head_first: bool = False, use_qk_l2norm_in_kernel: bool = False,
):
    """Run the FlyDSL Chunk-GDN megakernel with optional direct SSM block cache writes."""
    if not is_flydsl_chunk_gdn_enabled():
        raise RuntimeError("chunk_gated_delta_rule_flydsl_with_cache_store requires USE_FLYDSL=1 and a compatible AITER/FlyDSL installation")
    if head_first:
        raise ValueError("head_first is deprecated and is not supported by the FlyDSL Chunk-GDN path.")
    if cu_seqlens is not None and q.shape[0] != 1:
        raise ValueError(f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`.")
    if cu_seqlens is not None and initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
        raise ValueError(f"The number of initial states is expected to be {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.")
    _validate_flydsl_chunk_gdn_inputs(q=q, k=k, v=v, beta=beta)
    _, _, H, V = v.shape
    K = k.shape[-1]
    if ssm_states is not None:
        if prefix_lengths is None or block_map is None or seq_size_per_block is None:
            raise ValueError("prefix_lengths, block_map and seq_size_per_block are required when FlyDSL writes ssm_states directly")
        if ssm_states.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"unsupported ssm_states dtype for FlyDSL direct store: {ssm_states.dtype}")
        if ssm_states.stride(1) != K * V or ssm_states.stride(2) != K or ssm_states.stride(3) != 1:
            raise ValueError("FlyDSL direct store expects ssm_states layout [block, head, V, K] with contiguous per-head state")
    scale = k.shape[-1] ** -0.5 if scale is None else scale
    q, k, v, g, beta = q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), beta.contiguous()
    if initial_state is not None:
        initial_state = initial_state.contiguous()
    if prefix_lengths is not None:
        prefix_lengths = prefix_lengths.to(torch.int32).contiguous()
    if block_map is not None:
        block_map = block_map.to(torch.int32).contiguous()
    if use_qk_l2norm_in_kernel:
        if is_amd:
            q, k = fused_l2norm_qk(q, k)
        else:
            q, k = l2norm_fwd(q), l2norm_fwd(k)
    g = chunk_local_cumsum(g, chunk_size=64, scale=RCP_LN2, cu_seqlens=cu_seqlens)
    A = chunk_gated_delta_rule_fwd_intra_a_only(k=k, g=g, beta=beta, cu_seqlens=cu_seqlens)
    from rtp_llm.models_py.triton_kernels.fla.flydsl_chunk_gdn_mi308x import megakernel_fwd

    o, final_state = megakernel_fwd(
        q=q, k=k, v=v, a=A, g=g,
        beta=beta if beta.dtype == torch.bfloat16 else beta.to(torch.bfloat16).contiguous(),
        scale=scale,
        initial_state=initial_state.float() if (initial_state is not None and initial_state.dtype != torch.float32) else initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens.to(torch.long) if (cu_seqlens is not None and cu_seqlens.dtype != torch.long) else cu_seqlens,
        prefix_lengths=prefix_lengths, block_map=block_map, ssm_states=ssm_states, seq_size_per_block=seq_size_per_block,
    )
    return o.to(q.dtype), final_state


def _validate_cuda_cache_store_inputs(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor,
    initial_state: Optional[torch.Tensor], cu_seqlens: Optional[torch.LongTensor], head_first: bool,
) -> tuple[int, int, int, int, int, int, int]:
    """Validate inputs for chunk_gated_delta_rule_cuda_with_cache_store."""
    if head_first:
        raise ValueError("head_first is deprecated and is not supported by chunk_gated_delta_rule_cuda_with_cache_store.")
    assert q.dtype == k.dtype == v.dtype
    assert q.dtype != torch.float32, "ChunkGatedDeltaRuleFunction does not support float32. Please use bfloat16."
    assert len(beta.shape) == 3, "beta must be of shape [B, T, H] if head_first=False."
    B, T, Hg, K = q.shape
    _, _, H, V = v.shape
    if cu_seqlens is not None:
        if B != 1:
            raise ValueError(f"The batch size is expected to be 1 rather than {B} when using `cu_seqlens`.")
        N = len(cu_seqlens) - 1
    else:
        N = B
    if initial_state is not None and (initial_state.ndim != 4 or initial_state.shape != (N, H, V, K)):
        raise ValueError(f"initial_state must have V-first shape ({N}, {H}, {V}, {K}) but got {tuple(initial_state.shape)}.")
    return B, T, Hg, H, K, V, N


def _chunk_cuda_cache_store_impl(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
    prefix_lengths: Optional[torch.Tensor], block_map: Optional[torch.Tensor], ssm_states: Optional[torch.Tensor],
    seq_size_per_block: Optional[int], scale: float, initial_state: Optional[torch.Tensor],
    output_final_state: bool, cu_seqlens: Optional[torch.LongTensor], use_qk_l2norm_in_kernel: bool,
    chunk_indices: Optional[torch.Tensor], chunk_offsets: Optional[torch.Tensor], g_is_cumsum: bool,
    load_ssm_init: bool, B: int, T: int, Hg: int, H: int, K: int, V: int, N: int,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    v, g, beta = v.contiguous(), g.contiguous(), beta.contiguous()
    if initial_state is not None:
        initial_state = initial_state.contiguous()
    if cu_seqlens is not None:
        cu_seqlens = cu_seqlens.contiguous()
        chunk_indices = prepare_chunk_indices(cu_seqlens, 64) if chunk_indices is None else chunk_indices.contiguous()
        if chunk_offsets is not None:
            chunk_offsets = chunk_offsets.contiguous()
    else:
        chunk_indices = chunk_offsets = None
    q, k = q.contiguous(), k.contiguous()
    if use_qk_l2norm_in_kernel:
        q, k = fused_l2norm_qk(q, k)

    if is_amd or K > 128:
        if not g_is_cumsum:
            g = chunk_local_cumsum(g, chunk_size=64, cu_seqlens=cu_seqlens)
        A = solve_tril(A=chunk_scaled_dot_kkt_fwd(k=k, beta=beta, g_cumsum=g, cu_seqlens=cu_seqlens, output_dtype=torch.float32), cu_seqlens=cu_seqlens, output_dtype=k.dtype)
        w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=A, g_cumsum=g, cu_seqlens=cu_seqlens)
        del A
        if K <= 128:
            o, final_state = chunk_gated_delta_rule_fwd_h_o_cache(
                q=q, k=k, w=w, u=u, g=g, scale=scale, initial_state=initial_state, output_final_state=output_final_state,
                chunk_size=64, cu_seqlens=cu_seqlens, prefix_lengths=prefix_lengths, block_map=block_map,
                ssm_states=ssm_states, seq_size_per_block=seq_size_per_block, is_log2=False, load_ssm_init=load_ssm_init,
                chunk_indices=chunk_indices, chunk_offsets=chunk_offsets,
            )
        else:
            need_final = output_final_state or (ssm_states is not None)
            st_dt = ssm_states.dtype if (ssm_states is not None and ssm_states.dtype in (torch.bfloat16, torch.float16)) else None
            h, v_new, final_state = chunk_gated_delta_rule_fwd_h(k=k, w=w, u=u, g=g, initial_state=initial_state, output_final_state=need_final, cu_seqlens=cu_seqlens, state_dtype=st_dt)
            o = chunk_fwd_o(q=q, k=k, v=v_new, h=h, g=g, scale=scale, cu_seqlens=cu_seqlens)
            if ssm_states is not None:
                if prefix_lengths is None or block_map is None or seq_size_per_block is None:
                    raise ValueError("prefix_lengths, block_map and seq_size_per_block are required when ssm_states is provided")
                cu_store = cu_seqlens if cu_seqlens is not None else torch.arange(B + 1, device=q.device, dtype=torch.int32) * T
                store_ssm_state_to_block_map(h=h, final_states=final_state, prefix_lengths=prefix_lengths, cu_seqlens=cu_store, block_map=block_map, ssm_states=ssm_states, seq_size_per_block=seq_size_per_block, chunk_size=64)
            if not output_final_state:
                final_state = None
        return o if o.dtype == q.dtype else o.to(q.dtype), final_state

    assert H % Hg == 0, f"H ({H}) must be divisible by Hg ({Hg})"
    is_varlen = cu_seqlens is not None
    NT = chunk_indices.shape[0] if is_varlen else (T + 63) // 64
    dev_idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    stream = torch.cuda.current_stream(dev_idx).cuda_stream
    cu_dtype = cu_seqlens.dtype if is_varlen else None
    ci_dtype = chunk_indices.dtype if is_varlen else None
    prefix_lengths_p, block_map_p, _, _, _ = _prepare_ssm_cache_args(
        ssm_states=ssm_states, prefix_lengths=prefix_lengths, block_map=block_map,
        seq_size_per_block=seq_size_per_block, N=N, H=H, V=V, K=K,
    )
    ptr_base = q.data_ptr() | k.data_ptr() | v.data_ptr() | beta.data_ptr()
    if is_varlen:
        ptr_base |= cu_seqlens.data_ptr() | chunk_indices.data_ptr()
    if not g_is_cumsum:
        g_cumsum = torch.empty_like(g, dtype=torch.float32)
        fast_launch_triton_kernel(
            chunk_local_cumsum_scalar_kernel,
            ("cumsum_scalar", dev_idx, g.dtype, g_cumsum.dtype, cu_dtype, ci_dtype, B, H, is_varlen, ((ptr_base | g.data_ptr() | g_cumsum.data_ptr()) & 15) == 0),
            NT, B * H, 1, stream, (g, g_cumsum, None, cu_seqlens, chunk_indices, T, B, H, 64, False, False, is_varlen, False),
            num_warps=8, num_stages=3,
        )
        g = g_cumsum

    ptr_with_g = ptr_base | g.data_ptr()
    A = torch.empty(B, T, H, 64, device=k.device, dtype=torch.float32)
    fast_launch_triton_kernel(
        chunk_scaled_dot_kkt_fwd_kernel,
        ("kkt_fwd", dev_idx, k.dtype, beta.dtype, g.dtype, A.dtype, cu_dtype, ci_dtype, H, Hg, K, is_varlen, ((ptr_with_g | A.data_ptr()) & 15) == 0),
        NT, B * H, 1, stream, (k, beta, g, A, cu_seqlens, chunk_indices, T, H, Hg, K, 64, 64, is_varlen, True, False),
        num_warps=2, num_stages=3,
    )
    Ai = torch.empty(B, T, H, 64, device=k.device, dtype=k.dtype)
    solve_prec = _select_solve_tril_dot_precision(Ai.dtype)
    fast_launch_triton_kernel(
        solve_tril_64x64_kernel,
        ("solve_tril_64", dev_idx, A.dtype, Ai.dtype, cu_dtype, ci_dtype, H, is_varlen, solve_prec, ((ptr_with_g | A.data_ptr() | Ai.data_ptr()) & 15) == 0),
        NT, B * H, 1, stream, (A, Ai, cu_seqlens, chunk_indices, T, H, is_varlen, solve_prec),
        num_warps=1, num_stages=3,
    )
    del A

    BK, BV = min(128, max(64, triton.next_power_of_2(K))), min(128, max(64, triton.next_power_of_2(V)))
    use_large = BK >= 128 and BV >= 128
    u, w = torch.empty_like(v), k.new_empty(B, T, H, K)
    fast_launch_triton_kernel(
        recompute_w_u_fwd_kernel,
        ("recompute_w_u", dev_idx, k.dtype, v.dtype, beta.dtype, Ai.dtype, g.dtype, cu_dtype, ci_dtype, H, Hg, K, V, BK, BV, is_varlen, ((ptr_with_g | Ai.data_ptr() | u.data_ptr() | w.data_ptr()) & 15) == 0),
        NT, B * H, 1, stream, (k, v, beta, w, u, Ai, g, cu_seqlens, chunk_indices, T, H, Hg, K, V, 64, BK, BV, is_varlen, False),
        num_warps=8 if use_large else 4, num_stages=2 if use_large else 3,
    )
    del Ai

    o, final_state = chunk_gated_delta_rule_fwd_h_o_cache(
        q=q, k=k, w=w, u=u, g=g, scale=scale, initial_state=initial_state, output_final_state=output_final_state,
        chunk_size=64, cu_seqlens=cu_seqlens, prefix_lengths=prefix_lengths_p, block_map=block_map_p,
        ssm_states=ssm_states, seq_size_per_block=seq_size_per_block, is_log2=False, load_ssm_init=load_ssm_init,
        chunk_indices=chunk_indices, chunk_offsets=chunk_offsets,
    )
    return o if o.dtype == q.dtype else o.to(q.dtype), final_state


@torch.compiler.disable
def chunk_gated_delta_rule_cuda_with_cache_store(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
    prefix_lengths: Optional[torch.Tensor] = None, block_map: Optional[torch.Tensor] = None,
    ssm_states: Optional[torch.Tensor] = None, seq_size_per_block: Optional[int] = None,
    scale: Optional[float] = None, initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = True, cu_seqlens: Optional[torch.LongTensor] = None,
    head_first: bool = False, use_qk_l2norm_in_kernel: bool = False,
    chunk_indices: Optional[torch.Tensor] = None, chunk_offsets: Optional[torch.Tensor] = None,
    g_is_cumsum: bool = False, load_ssm_init: bool = False,
):
    """Run CUDA Chunk-GDN prefill without materializing per-chunk h or v_new."""
    B, T, Hg, H, K, V, N = _validate_cuda_cache_store_inputs(q=q, k=k, v=v, beta=beta, initial_state=initial_state, cu_seqlens=cu_seqlens, head_first=head_first)
    scale = K**-0.5 if scale is None else scale
    if T == 0 or N == 0:
        o = torch.empty_like(v)
        final_state = None if not output_final_state else (initial_state.to(torch.float32).contiguous().clone() if initial_state is not None else k.new_zeros(N, H, V, K, dtype=torch.float32))
        return o, final_state
    dev_idx = q.device.index
    kw = dict(
        q=q, k=k, v=v, g=g, beta=beta, prefix_lengths=prefix_lengths, block_map=block_map, ssm_states=ssm_states,
        seq_size_per_block=seq_size_per_block, scale=scale, initial_state=initial_state, output_final_state=output_final_state,
        cu_seqlens=cu_seqlens, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets, g_is_cumsum=g_is_cumsum, load_ssm_init=load_ssm_init, B=B, T=T, Hg=Hg, H=H, K=K, V=V, N=N,
    )
    if dev_idx is not None and torch.cuda.current_device() != dev_idx:
        with custom_device_ctx(dev_idx):
            return _chunk_cuda_cache_store_impl(**kw)
    return _chunk_cuda_cache_store_impl(**kw)


class ChunkGatedDeltaRuleFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: Optional[torch.Tensor],
        output_final_state: bool,
        cu_seqlens: Optional[torch.LongTensor] = None,
        use_qk_l2norm_in_kernel: bool = False,
        state_dtype: Optional[torch.dtype] = None,
    ):
        q_orig = q
        k_orig = k

        if use_qk_l2norm_in_kernel:
            if is_amd:
                q, k = fused_l2norm_qk(q, k)
            else:
                # NOTE: fused_l2norm_qk is only validated on AMD/ROCm backend.
                # On CUDA, fall back to l2norm_fwd until the fused kernel is verified.
                q = l2norm_fwd(q)
                k = l2norm_fwd(k)

        g, o, A, final_state, w, h, v_new = chunk_gated_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            state_dtype=state_dtype if not torch.is_grad_enabled() else None,
        )
        return o.to(q.dtype), h, final_state


@torch.compiler.disable
def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[torch.LongTensor] = None,
    head_first: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    state_dtype: Optional[torch.dtype] = None,
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]` if `head_first=False` else `[B, H, T, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]` if `head_first=False` else `[B, H, T, K]`.
        v (torch.Tensor):
            values of shape `[B, T, H, V]` if `head_first=False` else `[B, H, T, V]`.
        g (torch.Tensor):
            (forget) gating tensor (in log space!) of shape `[B, T, H]` if `head_first=False` else `[B, H, T]`.
        beta (torch.Tensor):
            betas of shape `[B, T, H]` if `head_first=False` else `[B, H, T]`.
        scale (Optional[int]):
            Scale factor for the RetNet attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, H, V, K]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, H, V, K]`. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        head_first (Optional[bool]):
            Whether the inputs are in the head-first format, which is not supported for variable-length inputs.
            Default: `False`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]` if `head_first=False` else `[B, H, T, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, H, V, K]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        # inputs with equal lengths
        >>> B, T, H, K, V = 4, 2048, 4, 512, 512
        >>> q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> k = F.normalize(torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T, H, V, dtype=torch.bfloat16, device='cuda')
        >>> beta = torch.rand(B, T, H, dtype=torch.bfloat16, device='cuda').sigmoid()
        >>> g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.bfloat16, device='cuda'))
        >>> h0 = torch.randn(B, H, V, K, dtype=torch.bfloat16, device='cuda')
        >>> o, ht = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, beta, g = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, beta, g))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o_var, ht_var = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
    """
    assert q.dtype == k.dtype == v.dtype
    assert (
        q.dtype != torch.float32
    ), "ChunkGatedDeltaRuleFunction does not support float32. Please use bfloat16."
    assert (
        len(beta.shape) == 3
    ), "beta must be of shape [B, T, H] if head_first=False, or [B, H, T] otherwise."

    if head_first:
        raise DeprecationWarning(
            "head_first is deprecated and will be removed in a future version. "
            "Please use head_first=False for now instead."
        )
        q, k, v, beta, g = map(
            lambda x: rearrange(x, "b h t ... -> b t h ..."), (q, k, v, beta, g)
        )
    # if not head_first and q.shape[1] < q.shape[2]:
    #     warnings.warn(
    #         f"Input tensor shape suggests potential format mismatch: seq_len ({q.shape[1]}) < num_heads ({q.shape[2]}). "
    #         "This may indicate the inputs were passed in head-first format [B, H, T, ...] "
    #         "when head_first=False was specified. "
    #         "Please verify your input tensor format matches the expected shape [B, T, H, ...]."
    #     )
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
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing."
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}."
            )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    o, h, final_state = ChunkGatedDeltaRuleFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        use_qk_l2norm_in_kernel,
        state_dtype,
    )
    if head_first:
        o = rearrange(o, "b t h ... -> b h t ...")
    return o, h, final_state
