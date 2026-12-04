"""Hy4-flash ℓ-MoE: latent-space routed experts.

Reference (transformers PR #50903 @ c2ec850):
  * router (modeling_hy_v4.py:502-540, HYV4TopkRouter): fp32 logits →
    sigmoid; expert choice adds ``e_score_correction_bias`` (fp32); with
    n_group = 1 / topk_group = 1 the group stage is the identity, so choice
    reduces to plain top-k over (sigmoid + bias); the routing WEIGHTS are
    the raw sigmoid values gathered at the chosen experts; ``norm_topk_prob``
    divides by their sum (+1e-20); finally × routed_scaling_factor.
  * experts (HYV4FlashExperts + HYV4Experts._apply_gate): gate / up halves of
    the fused ``gate_up_proj`` with a swiglu clamp (gate ≤ limit, |up| ≤
    limit), silu(gate) * up; per-expert 3D weights.
  * ℓ-MoE wrapper (modular:411-444): ``routed_expert_down_proj`` maps the
    hidden state into the latent width before the experts,
    ``routed_expert_up_proj`` maps back after; the shared expert sees the
    full-width input; the block closes with ``combine_output_norm``.

Weight layout contract (post-loader):
  gate        [E, C]                     (W.moe_gate)
  bias        [E] fp32                   (W.e_score_correction_b)
  gate_up     [E, 2 * inter, latent]     (W.moe_w1; gate halves FIRST —
              checkpoint order on the eager path, raw e4m3 + W.moe_s1 block
              scales on the fused path)
  down        [E, latent, inter]         (W.moe_w2; raw e4m3 + W.moe_s2 on
              the fused path)
  routed_down [latent, C]                (W.hy4_routed_expert_down_w)
  routed_up   [C, latent]                (W.hy4_routed_expert_up_w)
  shared w1/w3 [inter, C], w2 [C, inter] (W.hy4_shared_w1/w3/w2)
  combine_norm [C]                       (W.hy4_moe_norm)

Module-EP (P3), ``ep_size > 1``: the routed experts arrive as the rank's
contiguous LOCAL window — gate_up/down carry [E_local, ...] where local
index i <-> global expert ep_rank * E_local + i (LoadConfig
get_selected_experts); gate/bias/routed wrapper/shared expert/combine norm
stay REPLICATED (the router needs the full-E view; the shared expert's
SiLU forbids input-side partial splits). Routing stays GLOBAL; non-local
topk slots contribute zero on this rank and the routed partial is
all-reduced in LATENT space (before the replicated routed_up) over Group.TP
— valid because the model layer only allows ep == tp with dp == 1, where
the TP group spans the whole EP rank set.

Execution paths:
  * fused (DEFAULT, production): the raw fp8 experts + block scales go
    through the DeepGEMM block-FP8 executor (DeepGemmHybridExecutor via the
    fused_moe factory, single-GPU ``fp8_per_block_no_dp`` lane). On SM100/SM103
    decode & DFLY verify (masked lane), executes directly over the exact same
    UE8M0 weights with pre-AllGather FP8 quantization, shared pre-initialized
    masked workspace, deterministic layout/scatter, true global ``expected_m``,
    vectorized SwiGLU-clamp UE8M0 quant, and K-fused combine GEMM; eager
    prefill stays on ``DeepGemmHybridExecutor.execute_contiguous`` to preserve
    prefix-cache bit-consistency.
  * eager (``use_fused_moe=False``, test/reference arm only): the
    per-expert oracle loop — dequantized bf16 experts, identical numerics
    to the module oracles. Not reachable from the production wiring (the
    ``rtp_fused_moe`` opt-in key was removed 2026-11-20).
"""

import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.hy4flash._utils import get_overlap_stream_state
from rtp_llm.models_py.modules.hy4flash.attention import (
    _attn_fp8_runtime_ok,
    _linear_fp8_or_bf16,
    _linear_fp8_prequant,
    _prepare_fp8_linear,
    attn_fp8_usable,
)
from rtp_llm.models_py.modules.hy4flash.norm import hy4_rmsnorm
from rtp_llm.utils.model_weight import W

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only pools
    _HAS_TRITON = False

if _HAS_TRITON:
    from rtp_llm.models_py.modules.hy4flash.router_kernels import (
        _ieee_rn_div_f32,
        _quant_4x128_ue8m0_block,
    )


_UE8M0_ONE_PACKED = 0x7F7F7F7F


def online_quantize_fp8_linear(w: torch.Tensor) -> Optional[tuple]:
    """Quantize a large 2-D CUDA BF16 linear weight [N, K] into DeepGEMM FP8.

    Requires min(N, K) >= 512 and 128-alignment so CPU/small-dim oracle tests stay
    exact BF16 and large SM90+/SM103 GEMMs run natively in FP8.
    """
    if (
        not torch.is_tensor(w)
        or not w.is_cuda
        or w.dtype != torch.bfloat16
        or w.dim() != 2
    ):
        return None
    n, k = int(w.shape[0]), int(w.shape[1])
    if min(n, k) < 512 or (n % 128) != 0 or (k % 128) != 0:
        return None
    if not _attn_fp8_runtime_ok(w.device):
        return None
    from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used

    if is_deep_gemm_e8m0_used():
        from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import (
            quant_weight_ue8m0_packed,
        )

        w_fp8, w_s = quant_weight_ue8m0_packed(w.contiguous())
        return (w_fp8, w_s, True)
    from rtp_llm.models_py.kernels.cuda.fp8_kernel.fp8_kernel import (
        per_block_cast_to_fp8,
    )

    w_q, w_s = per_block_cast_to_fp8(w.contiguous(), use_ue8m0=False)
    _, fp8_meta = _prepare_fp8_linear(w_q, w_s)
    return fp8_meta


if _HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "M",
            "stride_am",
            "stride_bm",
            "stride_fp8_m",
            "stride_s_m",
            "stride_s_k",
        ]
    )
    def _hy4_quant_pair_fp8_ue8m0_kernel(
        a_ptr,  # bf16 [M, LATENT]
        b_ptr,  # bf16 [M, INTER]
        out_fp8_ptr,  # fp8 [M, LATENT + INTER]
        out_scale_ptr,  # int32 [M, NUM_PACKED] MN-major
        M,
        stride_am,
        stride_bm,
        stride_fp8_m,
        stride_s_m,
        stride_s_k,
        LATENT: tl.constexpr,
        INTER: tl.constexpr,
        TOTAL_DIM: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
    ):
        """Read ``routed`` + ``shared_act`` directly into packed UE8M0 FP8 [M, LATENT + INTER]."""
        m = tl.program_id(0).to(tl.int64)
        if m >= M:
            return
        gp = tl.program_id(1)
        offs_4 = tl.arange(0, 4)[:, None]
        offs_128 = tl.arange(0, 128)[None, :]
        col_offs = gp * 512 + offs_4 * 128 + offs_128
        col_mask = col_offs < TOTAL_DIM
        if (LATENT % 512) == 0:
            a_packs: tl.constexpr = LATENT // 512
            if gp < a_packs:
                vals = tl.load(a_ptr + m * tl.cast(stride_am, tl.int64) + col_offs).to(
                    tl.float32
                )
            else:
                b_offs = col_offs - LATENT
                vals = tl.load(
                    b_ptr + m * tl.cast(stride_bm, tl.int64) + b_offs,
                    mask=b_offs < INTER,
                    other=0.0,
                ).to(tl.float32)
        else:
            a_vals = tl.load(
                a_ptr + m * tl.cast(stride_am, tl.int64) + col_offs,
                mask=col_offs < LATENT,
                other=0.0,
            )
            b_offs = col_offs - LATENT
            b_vals = tl.load(
                b_ptr + m * tl.cast(stride_bm, tl.int64) + b_offs,
                mask=(col_offs >= LATENT) & (b_offs < INTER),
                other=0.0,
            )
            vals = tl.where(col_offs < LATENT, a_vals, b_vals).to(tl.float32)
        q, packed_s = _quant_4x128_ue8m0_block(
            vals,
            gp,
            NUM_GROUPS,
            1e-10,
            OUT_DTYPE=out_fp8_ptr.dtype.element_ty,
        )
        tl.store(
            out_fp8_ptr + m * tl.cast(stride_fp8_m, tl.int64) + col_offs,
            q,
            mask=col_mask,
        )
        tl.store(
            out_scale_ptr
            + m * tl.cast(stride_s_m, tl.int64)
            + gp * tl.cast(stride_s_k, tl.int64),
            packed_s,
        )

    @triton.jit(
        do_not_specialize=[
            "M",
            "stride_am",
            "stride_bm",
            "stride_fp8_m",
            "stride_s_m",
            "stride_s_k",
        ]
    )
    def _hy4_quant_pair_fp8_ue8m0_batched_kernel(
        a_ptr,  # bf16 [M, LATENT]
        b_ptr,  # bf16 [M, INTER]
        out_fp8_ptr,  # fp8 [M, LATENT + INTER]
        out_scale_ptr,  # int32 [M, NUM_PACKED] MN-major
        M,
        stride_am,
        stride_bm,
        stride_fp8_m,
        stride_s_m,
        stride_s_k,
        LATENT: tl.constexpr,
        INTER: tl.constexpr,
        TOTAL_DIM: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Batched ``BLOCK_M`` fused quant for ``cat(routed, shared_act)``."""
        pid_m = tl.program_id(0).to(tl.int64)
        gp = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mmask = offs_m < M
        offs_4 = tl.arange(0, 4)
        offs_128 = tl.arange(0, 128)
        col_offs = gp * 512 + offs_4[:, None] * 128 + offs_128[None, :]
        col_mask = col_offs < TOTAL_DIM
        full_mask = mmask[:, None, None] & col_mask[None, :, :]
        s_am = tl.cast(stride_am, tl.int64)
        s_bm = tl.cast(stride_bm, tl.int64)
        s_fm = tl.cast(stride_fp8_m, tl.int64)
        s_sm = tl.cast(stride_s_m, tl.int64)
        s_sk = tl.cast(stride_s_k, tl.int64)
        if (LATENT % 512) == 0:
            a_packs: tl.constexpr = LATENT // 512
            if gp < a_packs:
                vals = tl.load(
                    a_ptr + offs_m[:, None, None] * s_am + col_offs[None, :, :],
                    mask=mmask[:, None, None],
                    other=0.0,
                ).to(tl.float32)
            else:
                b_offs = col_offs - LATENT
                vals = tl.load(
                    b_ptr + offs_m[:, None, None] * s_bm + b_offs[None, :, :],
                    mask=mmask[:, None, None] & (b_offs[None, :, :] < INTER),
                    other=0.0,
                ).to(tl.float32)
        else:
            a_vals = tl.load(
                a_ptr + offs_m[:, None, None] * s_am + col_offs[None, :, :],
                mask=mmask[:, None, None] & (col_offs[None, :, :] < LATENT),
                other=0.0,
            )
            b_offs = col_offs - LATENT
            b_vals = tl.load(
                b_ptr + offs_m[:, None, None] * s_bm + b_offs[None, :, :],
                mask=mmask[:, None, None]
                & (col_offs[None, :, :] >= LATENT)
                & (b_offs[None, :, :] < INTER),
                other=0.0,
            )
            vals = tl.where(col_offs[None, :, :] < LATENT, a_vals, b_vals).to(
                tl.float32
            )
        amax = tl.max(tl.abs(vals), axis=2)
        raw_s = _ieee_rn_div_f32(tl.maximum(amax, 1e-10), 448.0)
        s_bits = raw_s.to(tl.int32, bitcast=True)
        ue8m0_exp = ((s_bits >> 23) & 0xFF) + ((s_bits & 0x7FFFFF) != 0).to(tl.int32)
        ue8m0_exp = tl.minimum(tl.maximum(ue8m0_exp, 1), 253)
        inv_s = ((254 - ue8m0_exp) << 23).to(tl.float32, bitcast=True)
        q = tl.clamp(vals * inv_s[:, :, None], -448.0, 448.0).to(
            out_fp8_ptr.dtype.element_ty
        )
        tl.store(
            out_fp8_ptr + offs_m[:, None, None] * s_fm + col_offs[None, :, :],
            q,
            mask=full_mask,
        )
        exp_valid = tl.where((gp * 4 + offs_4)[None, :] < NUM_GROUPS, ue8m0_exp, 0)
        packed_s = tl.sum(exp_valid << (offs_4 * 8)[None, :], axis=1).to(tl.int32)
        tl.store(
            out_scale_ptr + offs_m * s_sm + gp * s_sk,
            packed_s,
            mask=mmask,
        )

    @triton.jit(
        do_not_specialize=[
            "T",
            "stride_logits_m",
            "stride_in_m",
            "stride_fp8_m",
            "stride_sf_m",
            "stride_idx_m",
            "stride_w_m",
            "stride_sh_m",
        ]
    )
    def _hy4_split_route_pack_mega_moe_fp8_kernel(
        logits_ptr,  # bf16 [T, E]
        rd_sw13_ptr,  # bf16 [T, LATENT + 2*INTER]
        bias_ptr,  # fp32 [E] or dummy
        out_fp8_ptr,  # fp8 [T, LATENT]
        out_sf_ptr,  # int32 [T, LATENT // 128]
        out_idx_ptr,  # int64 [T, K]
        out_w_ptr,  # fp32 [T, K]
        shared_act_ptr,  # bf16 [T, INTER]
        T,
        stride_logits_m,
        stride_in_m,
        stride_fp8_m,
        stride_sf_m,
        stride_idx_m,
        stride_w_m,
        stride_sh_m,
        E: tl.constexpr,
        LATENT: tl.constexpr,
        INTER: tl.constexpr,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        SCALE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        BLOCK_E: tl.constexpr,
        NUM_X_BLKS: tl.constexpr,
        X_SUBS: tl.constexpr,
        BLOCK_SH: tl.constexpr,
        FUSE_SHARED_IN_X: tl.constexpr,
    ):
        """ONE-launch split router (BF16 logits) + 1x32 MXFP8 MegaMoE pack + shared SwiGLU."""
        m = tl.program_id(0).to(tl.int64)
        if m >= T:
            return
        pid_b = tl.program_id(1)
        row_logits = logits_ptr + m * tl.cast(stride_logits_m, tl.int64)
        row_in = rd_sw13_ptr + m * tl.cast(stride_in_m, tl.int64)

        if pid_b == 0:
            offs_e = tl.arange(0, BLOCK_E)
            emask = offs_e < E
            ko = tl.arange(0, K_PAD)
            kmask = ko < K
            acc = tl.load(row_logits + offs_e, mask=emask, other=0.0).to(tl.float32)
            acc = tl.where(tl.abs(acc) < float("inf"), acc, 0.0)
            sig = tl.sigmoid(acc)
            if HAS_BIAS:
                bias = tl.load(bias_ptr + offs_e, mask=emask, other=0.0).to(tl.float32)
                bias = tl.where(tl.abs(bias) < float("inf"), bias, 0.0)
                choice = sig + bias
            else:
                choice = sig
            choice = tl.where(emask, choice + 0.0, float("-inf"))

            b_u32 = choice.to(tl.uint32, bitcast=True)
            b_key = tl.where((b_u32 & 0x80000000) == 0, b_u32 | 0x80000000, ~b_u32)
            packed = (b_key.to(tl.uint64) << 32) | (65535 - offs_e.to(tl.uint64))
            top_packed = tl.topk(packed, K_PAD)
            selected_idx = (65535 - (top_packed & 65535)).to(tl.int32)

            if HAS_BIAS:
                idx_safe = tl.where(kmask, selected_idx, 0)
                sel_acc = tl.load(row_logits + idx_safe, mask=kmask, other=0.0).to(
                    tl.float32
                )
                selected_val = tl.where(kmask, tl.sigmoid(sel_acc), 0.0)
            else:
                top_u32 = (top_packed >> 32).to(tl.uint32) & 0x7FFFFFFF
                selected_val = tl.where(
                    kmask, top_u32.to(tl.float32, bitcast=True), 0.0
                )

            wsum = tl.sum(selected_val, axis=0)
            w = selected_val * ((1.0 / (wsum + 1e-20)) * SCALE)
            tl.store(out_w_ptr + m * tl.cast(stride_w_m, tl.int64) + ko, w, mask=kmask)
            tl.store(
                out_idx_ptr + m * tl.cast(stride_idx_m, tl.int64) + ko,
                selected_idx.to(out_idx_ptr.dtype.element_ty),
                mask=kmask,
            )
        elif pid_b < 1 + NUM_X_BLKS:
            blk = pid_b - 1
            fp8_row = out_fp8_ptr + m * tl.cast(stride_fp8_m, tl.int64)
            sf_row = out_sf_ptr + m * tl.cast(stride_sf_m, tl.int64)
            if X_SUBS == 4:
                offs_16 = tl.arange(0, 16)[:, None]
                offs_32 = tl.arange(0, 32)[None, :]
                cols = blk * 512 + offs_16 * 32 + offs_32
                x = tl.load(row_in + cols).to(tl.float32)
                x = tl.where(tl.abs(x) < float("inf"), x, 0.0)
                block_absmax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
                scale_raw = block_absmax / 448.0
                s_bits = scale_raw.to(tl.int32, bitcast=True)
                exp = ((s_bits >> 23) & 0xFF) + ((s_bits & 0x7FFFFF) != 0).to(tl.int32)
                exp = tl.minimum(tl.maximum(exp, 1), 254)
                scale = (exp << 23).to(tl.float32, bitcast=True)
                q = tl.clamp(x / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
                tl.store(fp8_row + cols, q)
                exp_4x4 = tl.reshape(exp, (4, 4))
                packed_sf4 = tl.sum(
                    exp_4x4 << (tl.arange(0, 4)[None, :] * 8), axis=1
                ).to(tl.int32)
                tl.store(sf_row + blk * 4 + tl.arange(0, 4), packed_sf4)
            else:
                offs_4 = tl.arange(0, 4)[:, None]
                offs_32 = tl.arange(0, 32)[None, :]
                sf_shift = tl.arange(0, 4) * 8
                for sub in tl.static_range(X_SUBS):
                    gblk = blk * X_SUBS + sub
                    cols = gblk * 128 + offs_4 * 32 + offs_32
                    cmask = cols < LATENT
                    x = tl.load(row_in + cols, mask=cmask, other=0.0).to(tl.float32)
                    x = tl.where(tl.abs(x) < float("inf"), x, 0.0)
                    block_absmax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
                    scale_raw = block_absmax / 448.0
                    s_bits = scale_raw.to(tl.int32, bitcast=True)
                    exp = ((s_bits >> 23) & 0xFF) + ((s_bits & 0x7FFFFF) != 0).to(
                        tl.int32
                    )
                    exp = tl.minimum(tl.maximum(exp, 1), 254)
                    scale = (exp << 23).to(tl.float32, bitcast=True)
                    q = tl.clamp(x / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
                    tl.store(fp8_row + cols, q, mask=cmask)
                    packed_sf = tl.sum(exp << sf_shift, axis=0).to(tl.int32)
                    tl.store(sf_row + gblk, packed_sf)
            if FUSE_SHARED_IN_X:
                offs = blk * BLOCK_SH + tl.arange(0, BLOCK_SH)
                smask = offs < INTER
                sh_base = row_in + LATENT
                g = tl.load(sh_base + offs, mask=smask, other=0.0).to(tl.float32)
                u = tl.load(sh_base + INTER + offs, mask=smask, other=0.0).to(
                    tl.float32
                )
                s = (
                    (g * tl.sigmoid(g))
                    .to(shared_act_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                out = (s * u).to(shared_act_ptr.dtype.element_ty)
                tl.store(
                    shared_act_ptr + m * tl.cast(stride_sh_m, tl.int64) + offs,
                    out,
                    mask=smask,
                )
        elif HAS_SHARED and not FUSE_SHARED_IN_X:
            sb = pid_b - 1 - NUM_X_BLKS
            offs = sb * BLOCK_SH + tl.arange(0, BLOCK_SH)
            smask = offs < INTER
            sh_base = row_in + LATENT
            g = tl.load(sh_base + offs, mask=smask, other=0.0).to(tl.float32)
            u = tl.load(sh_base + INTER + offs, mask=smask, other=0.0).to(tl.float32)
            s = (g * tl.sigmoid(g)).to(shared_act_ptr.dtype.element_ty).to(tl.float32)
            out = (s * u).to(shared_act_ptr.dtype.element_ty)
            tl.store(
                shared_act_ptr + m * tl.cast(stride_sh_m, tl.int64) + offs,
                out,
                mask=smask,
            )


def quant_pair_fp8_ue8m0(
    a: torch.Tensor, b: torch.Tensor
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Fuse ``cat(a, b, dim=-1)`` + DeepGEMM 1x128 UE8M0 FP8 quant into ONE launch."""
    if not _HAS_TRITON or not a.is_cuda or not b.is_cuda:
        return None, None
    if a.dim() != 2 or b.dim() != 2 or a.shape[0] != b.shape[0]:
        return None, None
    if a.stride(1) != 1 or b.stride(1) != 1:
        return None, None
    m, latent_dim = int(a.shape[0]), int(a.shape[1])
    inter_dim = int(b.shape[1])
    total_dim = latent_dim + inter_dim
    if (latent_dim % 128) != 0 or (inter_dim % 128) != 0 or total_dim <= 0:
        return None, None
    num_groups = total_dim // 128
    num_packed = _ceil_div(num_groups, 4)
    out_fp8 = torch.empty((m, total_dim), dtype=torch.float8_e4m3fn, device=a.device)
    aligned_m = max(_ceil_align(m, 4), 4)
    out_scale = torch.empty(
        (num_packed, aligned_m), dtype=torch.int32, device=a.device
    ).transpose(0, 1)[:m, :]
    if m == 0:
        return out_fp8, out_scale
    if m >= 64:
        block_m = 4
        _hy4_quant_pair_fp8_ue8m0_batched_kernel[(_ceil_div(m, block_m), num_packed)](
            a,
            b,
            out_fp8,
            out_scale,
            m,
            a.stride(0),
            b.stride(0),
            out_fp8.stride(0),
            out_scale.stride(0),
            out_scale.stride(1),
            LATENT=latent_dim,
            INTER=inter_dim,
            TOTAL_DIM=total_dim,
            NUM_GROUPS=num_groups,
            BLOCK_M=block_m,
            num_warps=4,
        )
    else:
        _hy4_quant_pair_fp8_ue8m0_kernel[(m, num_packed)](
            a,
            b,
            out_fp8,
            out_scale,
            m,
            a.stride(0),
            b.stride(0),
            out_fp8.stride(0),
            out_scale.stride(0),
            out_scale.stride(1),
            LATENT=latent_dim,
            INTER=inter_dim,
            TOTAL_DIM=total_dim,
            NUM_GROUPS=num_groups,
            num_warps=4,
        )
    return out_fp8, out_scale


def split_route_pack_mega_moe_fp8(
    logits: torch.Tensor,
    rd_sw13: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_fp8: torch.Tensor,
    out_sf: torch.Tensor,
    out_idx: torch.Tensor,
    out_w: torch.Tensor,
    latent_dim: int,
    inter_dim: int,
    topk: int,
    route_scale: float,
    *,
    shared_act_out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """ONE-launch split router + 1x32 MXFP8 MegaMoE pack + optional shared SwiGLU."""
    T = int(logits.shape[0])
    expert_num = int(logits.shape[1])
    has_shared = inter_dim > 0
    if has_shared and shared_act_out is None:
        shared_act_out = torch.empty(
            (T, inter_dim), dtype=rd_sw13.dtype, device=rd_sw13.device
        )
    if T == 0:
        return shared_act_out
    x_subs = 4 if (T >= 256 and latent_dim % 512 == 0) else 1
    num_x_blks = latent_dim // (128 * x_subs)
    block_sh = 512 if inter_dim >= 512 else triton.next_power_of_2(max(inter_dim, 64))
    fuse_sh = bool(
        has_shared and x_subs == 4 and inter_dim == latent_dim and block_sh == 512
    )
    n_sh_blks = (
        0 if fuse_sh else (triton.cdiv(inter_dim, block_sh) if has_shared else 0)
    )
    k_pad = max(triton.next_power_of_2(max(topk, 1)), 2)
    block_e = triton.next_power_of_2(max(expert_num, 32))
    n_warps = 8 if block_e >= 1024 else 4
    sh_ptr = shared_act_out if shared_act_out is not None else out_fp8
    sh_stride = int(shared_act_out.stride(0)) if shared_act_out is not None else 1
    _hy4_split_route_pack_mega_moe_fp8_kernel[(T, 1 + num_x_blks + n_sh_blks)](
        logits,
        rd_sw13,
        bias if bias is not None else out_w,
        out_fp8,
        out_sf,
        out_idx,
        out_w,
        sh_ptr,
        T,
        logits.stride(0),
        rd_sw13.stride(0),
        out_fp8.stride(0),
        out_sf.stride(0),
        out_idx.stride(0),
        out_w.stride(0),
        sh_stride,
        E=expert_num,
        LATENT=latent_dim,
        INTER=max(inter_dim, 1),
        K=topk,
        K_PAD=k_pad,
        SCALE=route_scale,
        HAS_BIAS=bias is not None,
        HAS_SHARED=has_shared,
        BLOCK_E=block_e,
        NUM_X_BLKS=num_x_blks,
        X_SUBS=x_subs,
        BLOCK_SH=block_sh,
        FUSE_SHARED_IN_X=fuse_sh,
        num_warps=n_warps,
    )
    return shared_act_out


# SM100/SM103 DeepGEMM m_grouped_fp8_gemm_nt_masked requires M % 128 == 0
# (matching DeepGemmHybridExecutor.EXPERT_ALIGNMENT = 128; M=64 breaks TMA/SF
# group indexing for experts e >= 1).
_MASKED_M_ALIGN = 128
_MEGA_MOE_FP8_MAX_TOKENS_PER_RANK = 1920
# Keep EP>=8 FP8 MegaMoE CP chunk capacity <= 8192 (aligns to SymmBufferFP8 9600
# tokens/rank): wider single-pass caps (e.g. 24576 -> 24960) suffer 1.87x slowdown
# on SM103 due to L2/occupancy thrashing while consuming 2x symm HBM. Keep 16384
# available for EP<=4 (fits 4 GiB and keeps existing EP4 single-pass coverage).
_MEGA_MOE_FP8_CP_CANDIDATES = (32768, 16384, 8192, 5504, 3840, 1920)
_MEGA_MOE_FP8_CP_CANDIDATES_EXT = (32768, 16384, 8192, 5504, 3840, 1920)
_MEGA_MOE_FP8_CP_MAX_SYMM_BYTES = 4 * (1024**3)
_MEGA_MOE_FP8_CP_MAX_SYMM_BYTES_HIGH_MEM = 8 * (1024**3)
_MEGA_MOE_FP8_CP_MIN_FREE_FOR_HIGH_MEM = 32 * (1024**3)
_MEGA_MOE_FP8_CONSENSUS_BUDGET: Dict[Any, int] = {}
_DG_DIRECT_MASKED_CHECKED = False
_DG_DIRECT_MASKED_FN: Optional[Callable[..., Any]] = None
_MEGA_MOE_FP8_EXTRA_WARMED_KEYS: set = set()
_MEGA_MOE_LAYER_COUNTER = 0


def _ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def _ceil_align(x: int, y: int) -> int:
    return _ceil_div(x, y) * y


def _get_direct_fp8_masked_fn() -> Optional[Callable[..., Any]]:
    """Return ``deep_gemm.m_grouped_fp8_gemm_nt_masked`` directly for prepacked scales."""
    global _DG_DIRECT_MASKED_CHECKED, _DG_DIRECT_MASKED_FN
    if not _DG_DIRECT_MASKED_CHECKED:
        _DG_DIRECT_MASKED_CHECKED = True
        try:
            import deep_gemm as _dg

            fn = _dg.m_grouped_fp8_gemm_nt_masked
            _DG_DIRECT_MASKED_FN = fn if callable(fn) else None
        except (ImportError, AttributeError):
            _DG_DIRECT_MASKED_FN = None
    return _DG_DIRECT_MASKED_FN


@dataclass
class _DecodeBackingWorkspace:
    """Shared grow-only flat 1D workspace across all 41 sparse layers and decode buckets.

    Allocated and initialized ONCE (0 for FP8, ``0x7F7F7F7F`` for UE8M0 scales)
    before CUDA Graph capture. Any smaller bucket ``req_max_m <= cap_max_m``
    slices contiguous / TMA MN-major views out of the same flat storage with
    ZERO extra VRAM and ZERO per-layer ``torch.zeros`` FillFunctors.
    """

    cap_max_m: int
    cap_slot_elems: int
    z_fp8_1d: torch.Tensor
    z_scale_1d: torch.Tensor
    upgate_1d: torch.Tensor
    down_in_1d: torch.Tensor
    down_scale_1d: torch.Tensor
    down_out_1d: torch.Tensor
    masked_m: torch.Tensor
    slot_row_idx_1d: torch.Tensor
    captured_in_graph: bool = False


_DecodeBackingKey = Tuple[torch.device, int, int, int]
_SHARED_DECODE_BACKINGS: Dict[_DecodeBackingKey, _DecodeBackingWorkspace] = {}
_RETAINED_CAPTURED_BACKINGS: List[_DecodeBackingWorkspace] = []


def _alloc_decode_backing(
    device: torch.device,
    e_local: int,
    latent: int,
    inter: int,
    cap_max_m: int,
    cap_slot_elems: int,
    capturing: bool,
) -> _DecodeBackingWorkspace:
    from rtp_llm.models_py.modules.hy4flash.router_kernels import fill_1d_triton

    num_packed_z = _ceil_div(latent // 128, 4)
    num_packed_i = _ceil_div(inter // 128, 4)
    z_fp8_u8 = torch.empty(
        (e_local * cap_max_m * latent,), dtype=torch.uint8, device=device
    )
    fill_1d_triton(z_fp8_u8, 0)
    z_fp8_1d = z_fp8_u8.view(torch.float8_e4m3fn)
    z_scale_1d = torch.empty(
        (e_local * num_packed_z * cap_max_m,),
        dtype=torch.int32,
        device=device,
    )
    fill_1d_triton(z_scale_1d, _UE8M0_ONE_PACKED)
    upgate_1d = torch.empty(
        (e_local * cap_max_m * 2 * inter,), dtype=torch.bfloat16, device=device
    )
    down_in_u8 = torch.empty(
        (e_local * cap_max_m * inter,), dtype=torch.uint8, device=device
    )
    fill_1d_triton(down_in_u8, 0)
    down_in_1d = down_in_u8.view(torch.float8_e4m3fn)
    down_scale_1d = torch.empty(
        (e_local * num_packed_i * cap_max_m,),
        dtype=torch.int32,
        device=device,
    )
    fill_1d_triton(down_scale_1d, _UE8M0_ONE_PACKED)
    down_out_1d = torch.empty(
        (e_local * cap_max_m * latent,), dtype=torch.bfloat16, device=device
    )
    masked_m = torch.empty((e_local,), dtype=torch.int32, device=device)
    fill_1d_triton(masked_m, 0)
    slot_row_idx_1d = torch.empty(
        (max(cap_slot_elems, cap_max_m * 16),), dtype=torch.int32, device=device
    )
    return _DecodeBackingWorkspace(
        cap_max_m=cap_max_m,
        cap_slot_elems=int(slot_row_idx_1d.numel()),
        z_fp8_1d=z_fp8_1d,
        z_scale_1d=z_scale_1d,
        upgate_1d=upgate_1d,
        down_in_1d=down_in_1d,
        down_scale_1d=down_scale_1d,
        down_out_1d=down_out_1d,
        masked_m=masked_m,
        slot_row_idx_1d=slot_row_idx_1d,
        captured_in_graph=capturing,
    )


def _get_decode_views(
    device: torch.device,
    e_local: int,
    latent: int,
    inter: int,
    req_max_m: int,
    total_slots: int,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Return tightly-sized contiguous/TMA views for ``req_max_m`` from shared backing."""
    norm_dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device.type == "cuda" and device.index is None
        else device
    )
    key: _DecodeBackingKey = (norm_dev, e_local, latent, inter)
    capturing = bool(
        torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    )
    ws = _SHARED_DECODE_BACKINGS[key] if key in _SHARED_DECODE_BACKINGS else None
    if (
        ws is not None
        and ws.cap_max_m >= req_max_m
        and ws.cap_slot_elems >= total_slots
    ):
        if capturing:
            ws.captured_in_graph = True
    elif capturing:
        # Cold capture fallback (e.g. unit test capturing without prior warmup):
        # allocate graph-local tensors so capture never fails or mutates cache.
        ws = _alloc_decode_backing(
            norm_dev, e_local, latent, inter, req_max_m, total_slots, True
        )
    else:
        if ws is not None and ws.captured_in_graph:
            _RETAINED_CAPTURED_BACKINGS.append(ws)
        new_cap_m = max(req_max_m, ws.cap_max_m if ws is not None else 0)
        new_cap_slots = max(total_slots, ws.cap_slot_elems if ws is not None else 0)
        ws = _alloc_decode_backing(
            norm_dev, e_local, latent, inter, new_cap_m, new_cap_slots, False
        )
        _SHARED_DECODE_BACKINGS[key] = ws

    num_packed_z = _ceil_div(latent // 128, 4)
    num_packed_i = _ceil_div(inter // 128, 4)
    masked_z_fp8 = ws.z_fp8_1d[: e_local * req_max_m * latent].view(
        e_local, req_max_m, latent
    )
    masked_z_scale = (
        ws.z_scale_1d[: e_local * num_packed_z * req_max_m]
        .view(e_local, num_packed_z, req_max_m)
        .transpose(1, 2)
    )
    upgate_out = ws.upgate_1d[: e_local * req_max_m * 2 * inter].view(
        e_local, req_max_m, 2 * inter
    )
    down_in_fp8 = ws.down_in_1d[: e_local * req_max_m * inter].view(
        e_local, req_max_m, inter
    )
    down_in_scale = (
        ws.down_scale_1d[: e_local * num_packed_i * req_max_m]
        .view(e_local, num_packed_i, req_max_m)
        .transpose(1, 2)
    )
    down_out = ws.down_out_1d[: e_local * req_max_m * latent].view(
        e_local, req_max_m, latent
    )
    slot_row_idx_1d = ws.slot_row_idx_1d[:total_slots]
    return (
        masked_z_fp8,
        masked_z_scale,
        upgate_out,
        down_in_fp8,
        down_in_scale,
        down_out,
        ws.masked_m,
        slot_row_idx_1d,
    )


@dataclass
class _StageEpState:
    local_tokens: int
    pad_tokens: int


class _StageEpTls(threading.local):
    state: Optional[_StageEpState] = None


_STAGE_EP_TLS = _StageEpTls()


def _resolve_stage_pad_tokens(
    local_tokens: int,
    device: torch.device,
    *,
    capturing: bool = False,
    dp_capture_pad_tokens: int = 0,
    all_reduce_max_fn: Optional[Callable[[int], int]] = None,
) -> int:
    """Resolve per-rank token pad ceiling across ``Group.STAGE``.

    * Capture / replay (``capturing=True``): NEVER sync D2H or run Gloo! Use
      ``max(local_tokens, dp_capture_pad_tokens)`` where C++ ``captureDecode``
      captures descending so every bucket shares ``max_bs * query_width``.
    * Eager (``capturing=False``): 1 CPU Gloo ``MAX`` reduction via
      ``_stage_gloo_group`` (zero GPU D2H sync), falling back to ``Group.STAGE``
      or ``WORLD`` only when ``_stage_gloo_group`` is absent (standalone tests).
    """
    if capturing:
        return max(int(local_tokens), int(dp_capture_pad_tokens))
    if all_reduce_max_fn is not None:
        return int(all_reduce_max_fn(int(local_tokens)))
    if not torch.distributed.is_initialized():
        return int(local_tokens)
    from rtp_llm.models_py.distributed import collective_torch
    from rtp_llm.models_py.distributed.rank_layout import Group

    gloo_pg = collective_torch._stage_gloo_group
    if gloo_pg is not None:
        t = torch.tensor([int(local_tokens)], dtype=torch.int64, device="cpu")
        torch.distributed.all_reduce(
            t, op=torch.distributed.ReduceOp.MAX, group=gloo_pg
        )
        return int(t.item())
    if collective_torch._initialized:
        pg = collective_torch._get_group(Group.STAGE)
        backend = torch.distributed.get_backend(pg)
        t_dev = device if backend != "gloo" else torch.device("cpu")
        t = torch.tensor([int(local_tokens)], dtype=torch.int64, device=t_dev)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX, group=pg)
        return int(t.item())
    backend = torch.distributed.get_backend()
    t_dev = device if backend != "gloo" else torch.device("cpu")
    t = torch.tensor([int(local_tokens)], dtype=torch.int64, device=t_dev)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
    return int(t.item())


@contextmanager
def stage_ep_step(
    local_tokens: int,
    device: torch.device,
    *,
    enabled: bool = True,
    dp_capture_pad_tokens: int = 0,
    fixed_pad_tokens: Optional[int] = None,
    all_reduce_max_fn: Optional[Callable[[int], int]] = None,
):
    """Step-scoped coordinator so ``stage_ep`` MoE resolves ``pad_tokens``
    ONCE per forward pass instead of repeating CPU/dist MAX across layers."""
    if not enabled:
        yield None
        return
    if fixed_pad_tokens is not None:
        pad_tokens = int(fixed_pad_tokens)
    else:
        capturing = bool(
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        pad_tokens = _resolve_stage_pad_tokens(
            local_tokens,
            device,
            capturing=capturing,
            dp_capture_pad_tokens=dp_capture_pad_tokens,
            all_reduce_max_fn=all_reduce_max_fn,
        )
    prev = _STAGE_EP_TLS.state
    state = _StageEpState(local_tokens=int(local_tokens), pad_tokens=int(pad_tokens))
    _STAGE_EP_TLS.state = state
    try:
        yield state
    finally:
        _STAGE_EP_TLS.state = prev


def _active_stage_ep_pad(local_tokens: int) -> Optional[int]:
    state = _STAGE_EP_TLS.state
    if state is not None and int(state.local_tokens) == int(local_tokens):
        return int(state.pad_tokens)
    return None


def _nvlink_reduce_scatter(nvlink_comm, src: torch.Tensor) -> Optional[torch.Tensor]:
    """Deterministic IEEE-FP32 ReduceScatter over ``nvlink_comm`` (fixed 0..W-1 order)."""
    from rtp_llm.models_py.distributed.collective_torch import nvlink_reduce_scatter

    return nvlink_reduce_scatter(nvlink_comm, src)


class _Hy4FusedMoeConfig:
    """Duck-typed config surface for the fused-MoE factory (the
    ``Fp8Fp4MoeRuntimeConfig`` role, flipped to the FP8_PER_BLOCK family).

    The exact strategy-name pin keeps the registry scan down to
    ``CudaFp8PerBlockNoDPStrategy`` (PureTpRouterFp8PerBlock +
    DeepGemmHybridExecutor): no other strategy's ``can_handle`` ever probes
    this config, so the attribute surface below is complete.
    """

    moe_quant_method = "FP8_PER_BLOCK"  # registry pre-filter
    moe_strategy = "fp8_per_block_no_dp"  # exact-name pin
    activation_type = "silu"
    has_redundant_experts = False

    def __init__(self, args, expert_num: int) -> None:
        self.expert_num = int(expert_num)
        self.physical_expert_num = int(expert_num)
        self.n_local_experts = int(expert_num)
        self.local_expert_start = 0
        self.local_expert_end = int(expert_num)
        self.moe_k = int(args.n_activated_experts)
        self.enable_cuda_graph = bool(args.fused_moe_cuda_graph)
        # Single-GPU lane: the hy4 latent wrapper owns all parallelism.
        self.ep_size = 1
        self.ep_rank = 0
        self.tp_size = 1
        self.dp_size = 1
        self.world_size = 1
        self.world_rank = 0
        self.masked_max_token_num = int(args.masked_max_token_num)
        # Threaded into the executor's silu epilogues (0 = no clamp).
        self.swiglu_limit = float(args.swiglu_limit or 0.0)
        from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig

        self.model_config = SimpleNamespace(
            quant_config=Fp8BlockWiseQuantConfig(is_quanted=True),
            data_type=torch.bfloat16,
        )
        self.moe_config = SimpleNamespace(use_all_gather=True)


def _build_fused_experts(args, lw: Dict, expert_num: int):
    """Build the fused block-FP8 MoE executor from the raw hy4 expert tensors.

    Returns ``(fused_moe, (w13, s13), (w2, s2), use_ue8m0)`` sharing the exact
    same requantized weight tensors with zero extra VRAM.
    """
    # Registry population is an import side effect of the package.
    import rtp_llm.models_py.modules.factory.fused_moe  # noqa: F401
    from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used
    from rtp_llm.models_py.modules.factory.fused_moe.factory import FusedMoeFactory

    for key in (W.moe_w1, W.moe_s1, W.moe_w2, W.moe_s2):
        if key not in lw:
            raise KeyError(
                "HY4_FUSED_MOE_WEIGHTS: the fused path is the default but the layer "
                f"weights lack the raw fp8 expert tensor {key}"
            )
    w13 = lw[W.moe_w1]
    s13 = lw[W.moe_s1].float()
    w2 = lw[W.moe_w2]
    s2 = lw[W.moe_s2].float()
    inter = w13.shape[1] // 2
    if inter % 128 != 0 or w13.shape[2] % 128 != 0:
        raise ValueError(
            "HY4_FUSED_MOE_LAYOUT: the DeepGEMM executor requires 128-aligned "
            f"expert dims, got inter={inter}, latent={w13.shape[2]}"
        )
    # [gate; up] -> [up; gate] along N; scale row-blocks follow the halves.
    w13 = torch.cat([w13[:, inter:], w13[:, :inter]], dim=1)
    half_blocks = s13.shape[1] // 2
    s13 = torch.cat([s13[:, half_blocks:], s13[:, :half_blocks]], dim=1)
    use_ue8m0 = bool(is_deep_gemm_e8m0_used())
    if use_ue8m0:
        from rtp_llm.models_py.kernels.cuda.fp8_kernel import requant_weight_ue8m0

        w13, s13 = requant_weight_ue8m0(w13, s13)
        w2, s2 = requant_weight_ue8m0(w2, s2)
    weights = {
        W.moe_w1: w13,
        W.moe_s1: s13,
        W.moe_w2: w2,
        W.moe_s2: s2,
    }
    fused_moe = FusedMoeFactory().create_fused_moe(
        _Hy4FusedMoeConfig(args, expert_num), weights
    )
    return fused_moe, (w13, s13), (w2, s2), use_ue8m0


class _Hy4MegaMoeConfig:
    """Explicit config adapter for ``FusedMoeFactory`` -> ``CudaMegaMoeFp8Strategy``
    (``MegaMoeExecutor`` over DeepGEMM ``fp8_fp8_mega_moe`` in latent space).
    """

    moe_quant_method = "FP8_PER_BLOCK"
    moe_strategy = "mega_moe_fp8"
    activation_type = "silu"
    has_redundant_experts = False
    has_shared_expert_gate = False
    n_shared_experts = 0

    def __init__(
        self,
        args,
        *,
        ep_size: int,
        ep_rank: int,
        expert_hidden: int,
        local_expert_num: int,
        max_tokens_per_rank: int,
        layer_id: int,
    ) -> None:
        from rtp_llm.config.mega_moe import MegaMoeExecutionPolicy
        from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
        from rtp_llm.ops import RoleType

        self.ep_size = int(ep_size)
        self.ep_rank = int(ep_rank)
        self.world_size = int(ep_size)
        self.world_rank = int(ep_rank)
        self.tp_size = 1
        self.dp_size = int(ep_size)
        self.dim = int(expert_hidden)
        self.moe_inter_dim = int(args.moe_inter_dim)
        self.n_routed_experts = int(args.n_routed_experts)
        self.n_local_experts = int(local_expert_num)
        self.expert_num = int(args.n_routed_experts)
        self.physical_expert_num = int(args.n_routed_experts)
        self.moe_k = int(args.n_activated_experts)
        self.n_activated_experts = int(args.n_activated_experts)
        self.local_expert_start = int(ep_rank * local_expert_num)
        self.local_expert_end = int(self.local_expert_start + local_expert_num)
        self.layer_id = int(layer_id)
        self.route_scale = float(args.route_scale)
        self.swiglu_limit = float(args.swiglu_limit or 0.0)
        self.max_generate_batch_size = int(max_tokens_per_rank)
        self.max_tokens_per_rank = int(max_tokens_per_rank)
        self.warmup_include_capacity = True
        self.enable_cuda_graph = bool(args.fused_moe_cuda_graph)
        self.mega_moe_policy = MegaMoeExecutionPolicy(
            w1_layout="gate_up",
            activation_clamp=(self.swiglu_limit if self.swiglu_limit > 0.0 else None),
            fast_math=True,
        )
        self.model_config = SimpleNamespace(
            quant_config=Fp8BlockWiseQuantConfig(is_quanted=True),
            data_type=torch.bfloat16,
            max_seq_len=int(max_tokens_per_rank),
            gen_num_per_cycle=0,
        )
        self.parallelism_config = SimpleNamespace(
            role_type=RoleType.PDFUSION,
            tp_size=1,
            prefill_cp_config=SimpleNamespace(is_enabled=lambda: False),
            get_ffn_tp_size=lambda: 1,
        )
        self.moe_config = SimpleNamespace(
            ll_num_max_token=int(max_tokens_per_rank),
            use_all_gather=False,
        )


def _can_use_mega_moe_fp8(
    args,
    lw: Dict,
    *,
    ep_size: int,
    ep_rank: int,
    stage_ep: bool,
    allow_single_rank: bool = False,
) -> bool:
    """Eligibility gate for DeepGEMM ``fp8_fp8_mega_moe`` on SM100/SM103."""
    if not (stage_ep or (allow_single_rank and ep_size == 1)):
        return False
    expert_num = int(args.n_routed_experts)
    topk = int(args.n_activated_experts)
    inter = int(args.moe_inter_dim)
    expert_hidden = int(args.routed_expert_hidden or args.dim)
    if (
        ep_size < 1
        or ep_size > 32
        or expert_num % ep_size != 0
        or topk < 1
        or topk > 31
        or expert_hidden % 256 != 0
        or inter % 128 != 0
        or (2 * inter) % 256 != 0
    ):
        return False
    for key in (W.moe_w1, W.moe_s1, W.moe_w2, W.moe_s2):
        if key not in lw:
            return False
    w1, w2 = lw[W.moe_w1], lw[W.moe_w2]
    if (
        not w1.is_cuda
        or not w2.is_cuda
        or w1.dtype != torch.float8_e4m3fn
        or w2.dtype != torch.float8_e4m3fn
    ):
        return False
    if torch.cuda.get_device_capability(w1.device)[0] != 10:
        return False
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return False
    if (
        torch.distributed.get_world_size() != ep_size
        or torch.distributed.get_rank() != ep_rank
    ):
        return False
    from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.buffer import (
        _mega_moe_available,
    )
    from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.fp8_buffer import (
        estimate_mega_moe_fp8_symm_buffer_bytes,
    )

    if not _mega_moe_available(
        kernel_name="fp8_fp8_mega_moe",
        allocator_name="get_symm_buffer_for_mega_moe_fp8",
        allow_single_rank=allow_single_rank,
    ):
        return False
    est_bytes = estimate_mega_moe_fp8_symm_buffer_bytes(
        group_size=ep_size,
        num_experts=expert_num,
        num_max_tokens_per_rank=_MEGA_MOE_FP8_MAX_TOKENS_PER_RANK,
        num_topk=topk,
        hidden=expert_hidden,
        intermediate_hidden=inter,
        num_shared_experts=0,
    )
    return est_bytes is not None and est_bytes > 0


def _resolve_mega_moe_fp8_capacity(
    ep_size: int,
    expert_num: int,
    topk: int,
    expert_hidden: int,
    inter: int,
    *,
    cp_enabled: bool,
    max_symm_bytes: Optional[int] = None,
) -> int:
    """Deterministically pick ``num_max_tokens_per_rank`` identical across all EP ranks.

    Decode (``cp_enabled=False``) stays at 1920 tokens/rank (0.64 GiB @ EP8,
    0.42 GiB @ EP4). Context-parallel Prefill (``cp_enabled=True``) defaults to
    ``<= 4 GiB`` (16384 @ CP4+EP4, 8192 @ CP8+EP8), and when ``max_symm_bytes``
    is expanded on high-VRAM GPUs scales up to 24576 tokens/rank so large
    batched/long-context prefills run as ONE single ``fp8_fp8_mega_moe`` pass.
    """
    if not cp_enabled:
        return _MEGA_MOE_FP8_MAX_TOKENS_PER_RANK
    from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.fp8_buffer import (
        estimate_mega_moe_fp8_symm_buffer_bytes,
    )

    budget = (
        int(max_symm_bytes)
        if max_symm_bytes is not None
        else _MEGA_MOE_FP8_CP_MAX_SYMM_BYTES
    )
    candidates = (
        _MEGA_MOE_FP8_CP_CANDIDATES_EXT
        if budget > _MEGA_MOE_FP8_CP_MAX_SYMM_BYTES
        else _MEGA_MOE_FP8_CP_CANDIDATES
    )
    for cap in candidates:
        if ep_size >= 8 and cap > 8192:
            continue
        if ep_size > 2 and cap > 16384:
            continue
        est = estimate_mega_moe_fp8_symm_buffer_bytes(
            group_size=ep_size,
            num_experts=expert_num,
            num_max_tokens_per_rank=cap,
            num_topk=topk,
            hidden=expert_hidden,
            intermediate_hidden=inter,
            num_shared_experts=0,
        )
        if est is not None and 0 < est <= budget:
            return cap
    return _MEGA_MOE_FP8_MAX_TOKENS_PER_RANK


def _resolve_cp_mega_moe_symm_budget(device: torch.device) -> int:
    """Consensus-safe symm-buffer byte budget across distributed ranks."""
    key = device
    if key in _MEGA_MOE_FP8_CONSENSUS_BUDGET:
        return _MEGA_MOE_FP8_CONSENSUS_BUDGET[key]
    budget = _MEGA_MOE_FP8_CP_MAX_SYMM_BYTES
    if torch.cuda.is_available() and device.type == "cuda":
        try:
            free_bytes = int(torch.cuda.mem_get_info(device)[0])
            if torch.distributed.is_initialized():
                from rtp_llm.models_py.distributed import collective_torch
                from rtp_llm.models_py.distributed.collective_torch import Group

                group = (
                    collective_torch._get_group(Group.STAGE)
                    if collective_torch._initialized
                    else None
                )
                world_sz = (
                    torch.distributed.get_world_size(group)
                    if group is not None
                    else torch.distributed.get_world_size()
                )
                if world_sz > 1:
                    min_t = torch.tensor([free_bytes], dtype=torch.int64, device=device)
                    torch.distributed.all_reduce(
                        min_t, op=torch.distributed.ReduceOp.MIN, group=group
                    )
                    free_bytes = int(min_t.item())
            if free_bytes >= _MEGA_MOE_FP8_CP_MIN_FREE_FOR_HIGH_MEM:
                budget = min(
                    _MEGA_MOE_FP8_CP_MAX_SYMM_BYTES_HIGH_MEM,
                    max(_MEGA_MOE_FP8_CP_MAX_SYMM_BYTES, free_bytes // 8),
                )
        except Exception as exc:
            logging.warning(
                "Failed to resolve CP MegaMoE symmetric buffer budget via distributed free-memory query; falling back to default %d bytes: %s",
                _MEGA_MOE_FP8_CP_MAX_SYMM_BYTES,
                exc,
            )
            budget = _MEGA_MOE_FP8_CP_MAX_SYMM_BYTES
    _MEGA_MOE_FP8_CONSENSUS_BUDGET[key] = budget
    return budget


def _ensure_mega_moe_fp8_block_m_warmed(
    mega_executor, max_tokens_per_rank: int
) -> None:
    """Warm any FP8-specific ``block_m`` bucket missed by MegaMoEExecutor's FP4 resolver."""
    if torch.cuda.is_current_stream_capturing():
        return
    try:
        import deep_gemm

        get_block_m_fp8 = deep_gemm.get_block_m_for_mega_moe_fp8
    except (ImportError, AttributeError):
        return
    cfg = mega_executor.cfg
    key = (
        id(mega_executor._mega_group),
        cfg.ep_size,
        cfg.n_routed_experts,
        cfg.n_activated_experts,
        cfg.dim,
        cfg.moe_inter_dim,
        max_tokens_per_rank,
        mega_executor._activation_clamp,
        mega_executor._fast_math,
    )
    if key in _MEGA_MOE_FP8_EXTRA_WARMED_KEYS:
        return
    from rtp_llm.models_py.modules.factory.fused_moe.utils.mega_moe.jit_warmup import (
        generate_mega_moe_jit_token_counts,
        resolve_mega_num_sms,
    )

    num_sms = resolve_mega_num_sms(deep_gemm, mega_executor._mega_l1_w.device)
    already_counts = mega_executor._resolve_jit_warmup_token_counts(num_sms, deep_gemm)
    already_block_ms = {
        int(
            get_block_m_fp8(
                cfg.ep_size,
                cfg.n_routed_experts,
                max_tokens_per_rank,
                t,
                cfg.n_activated_experts,
            )
        )
        for t in already_counts
    }
    fp8_counts = generate_mega_moe_jit_token_counts(
        num_ranks=cfg.ep_size,
        num_experts=cfg.n_routed_experts,
        num_experts_per_rank=cfg.n_local_experts,
        num_topk=cfg.n_activated_experts,
        intermediate_hidden=cfg.moe_inter_dim,
        num_sms=num_sms,
        max_tokens_per_rank=max_tokens_per_rank,
        include_cap=True,
        block_m_resolver=lambda tokens: get_block_m_fp8(
            cfg.ep_size,
            cfg.n_routed_experts,
            max_tokens_per_rank,
            tokens,
            cfg.n_activated_experts,
        ),
    )
    missing = [
        t
        for t in fp8_counts
        if int(
            get_block_m_fp8(
                cfg.ep_size,
                cfg.n_routed_experts,
                max_tokens_per_rank,
                t,
                cfg.n_activated_experts,
            )
        )
        not in already_block_ms
    ]
    if missing:
        mega_executor.warmup_jit(missing)
    _MEGA_MOE_FP8_EXTRA_WARMED_KEYS.add(key)


def _build_mega_moe_fp8(
    args,
    lw: Dict,
    *,
    ep_size: int,
    ep_rank: int,
    expert_hidden: int,
    local_expert_num: int,
    max_tokens_per_rank: int,
):
    """Build ``MegaMoeExecutor`` (``mega_moe_fp8``) via ``FusedMoeFactory``."""
    global _MEGA_MOE_LAYER_COUNTER
    import rtp_llm.models_py.modules.factory.fused_moe  # noqa: F401
    from rtp_llm.models_py.modules.factory.fused_moe.factory import FusedMoeFactory

    layer_id = _MEGA_MOE_LAYER_COUNTER
    _MEGA_MOE_LAYER_COUNTER += 1
    cfg = _Hy4MegaMoeConfig(
        args,
        ep_size=ep_size,
        ep_rank=ep_rank,
        expert_hidden=expert_hidden,
        local_expert_num=local_expert_num,
        max_tokens_per_rank=max_tokens_per_rank,
        layer_id=layer_id,
    )
    # Pass raw FP8 checkpoint weights in Hy4's native [gate; up] order with
    # float32 block scales so MegaMoeExecutor runs requant_weight_ue8m0 +
    # transform_weights_for_mega_moe_fp8 with zero duplicate copies.
    mega_weights = {
        W.moe_w1: lw[W.moe_w1],
        W.moe_s1: lw[W.moe_s1].float(),
        W.moe_w2: lw[W.moe_w2],
        W.moe_s2: lw[W.moe_s2].float(),
    }
    fused_moe = FusedMoeFactory().create_fused_moe(cfg, mega_weights)
    mega_executor = fused_moe.fused_experts
    _ensure_mega_moe_fp8_block_m_warmed(mega_executor, max_tokens_per_rank)
    return fused_moe, mega_executor


def _swizzle_nvfp4_block_scale(scale: torch.Tensor) -> torch.Tensor:
    """Swizzle ``[E, M, K_blk]`` ``float8_e4m3fn`` scales into CUTLASS MMA layout."""
    if scale.dtype != torch.float8_e4m3fn or scale.dim() != 3:
        raise ValueError(
            f"NVFP4 block scale expects 3D float8_e4m3fn, got {scale.dtype} {tuple(scale.shape)}"
        )
    b, m, k = (int(x) for x in scale.shape)
    m_pad = ((m + 127) // 128) * 128
    k_pad = ((k + 3) // 4) * 4
    if m_pad != m or k_pad != k:
        padded = torch.zeros((b, m_pad, k_pad), dtype=scale.dtype, device=scale.device)
        padded[:, :m, :k] = scale
    else:
        padded = scale
    swizzled = padded.reshape(b, m_pad // 128, 4, 32, k_pad // 4, 4).permute(
        0, 1, 4, 3, 2, 5
    )
    return swizzled.contiguous().reshape(b, m_pad, k_pad)


_TRTLLM_FP4_PERMUTE_CACHE: Dict[Any, Any] = {}


def _can_use_nvfp4_sm10x(
    device: torch.device, latent_dim: int, inter_dim: int, *, trtllm: bool = False
) -> bool:
    if torch.version.hip is not None or device.type != "cuda":
        return False
    inter_align = 64 if trtllm else 16
    if (
        latent_dim < 16
        or (latent_dim % 16) != 0
        or inter_dim < inter_align
        or (inter_dim % inter_align) != 0
    ):
        return False
    try:
        major, minor = torch.cuda.get_device_capability(device)
        if trtllm:
            if major != 10 or minor not in (0, 3, 7):
                return False
            from flashinfer.fused_moe import (  # noqa: F401
                trtllm_fp4_block_scale_routed_moe,
            )

            return True
        if major not in (10, 12):
            return False
        from rtp_llm.models_py.kernels.cuda.fp4_kernel import fp4_kernel

        try:
            return bool(fp4_kernel._NVFP4_READY)
        except AttributeError:
            return False
    except Exception:
        return False


def _extract_nvfp4_i_s(
    i_s: Optional[torch.Tensor], dev: torch.device
) -> Optional[torch.Tensor]:
    if i_s is not None and bool((i_s > 0).all()) and bool(torch.isfinite(i_s).all()):
        return i_s.reshape(-1).float().to(dev).contiguous()
    return None


def _run_aot_nvfp4_linear(
    x: torch.Tensor,
    w_u8: torch.Tensor,
    s_sw: torch.Tensor,
    w_s2: torch.Tensor,
    a_gs_static: Optional[torch.Tensor],
    alpha_static: Optional[torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Execute one precompiled CUTLASS NVFP4 W4A4 quantized linear."""
    from rtp_llm.models_py.kernels.cuda.fp4_kernel.fp4_kernel import (
        cutlass_scaled_fp4_mm_wrapper,
        scaled_fp4_quant_wrapper,
    )

    x_in = x.contiguous()
    if x_in.dtype not in (torch.bfloat16, torch.float16):
        x_in = x_in.to(torch.bfloat16)
    if a_gs_static is not None and alpha_static is not None:
        a_gs, alpha = a_gs_static.reshape(()), alpha_static.reshape(())
    else:
        a_is = x_in.abs().amax().float().clamp_min(1e-12) / (448.0 * 6.0)
        a_gs, alpha = a_is.reciprocal().reshape(()), (a_is * w_s2).reshape(())
    x_q, x_sf = scaled_fp4_quant_wrapper(x_in, a_gs)
    return cutlass_scaled_fp4_mm_wrapper(x_q, w_u8, x_sf, s_sw, alpha, out_dtype)


def _fake_quant_nvfp4_tensor(
    x: torch.Tensor, global_amax: Optional[float] = None, block_size: int = 16
) -> torch.Tensor:
    """Simulated NVFP4 W4A4 block-16 quantize+dequantize oracle for activations."""
    if x.numel() == 0:
        return x
    assert block_size == 16
    from rtp_llm.models.hy4flash.nvfp4_weight import dequantize_nvfp4_weight
    from rtp_llm.models_py.modules.hy4flash.nvfp4_kv_kernels import _quantize_rows_ref

    orig_shape, orig_dtype, k = x.shape, x.dtype, int(x.shape[-1])
    pad = (block_size - (k % block_size)) % block_size
    xf = F.pad(x.reshape(-1, k).float(), (0, pad)) if pad else x.reshape(-1, k).float()
    kp = int(xf.shape[-1])
    amax = (
        float(global_amax)
        if global_amax is not None
        else float(xf.abs().amax().clamp_min(1e-8))
    )
    if amax <= 0.0:
        return x
    inv_gs = torch.tensor((448.0 * 6.0) / amax, device=x.device, dtype=torch.float32)
    packed, l_scale, gs = _quantize_rows_ref(xf, kp, gs_override=inv_gs)
    return dequantize_nvfp4_weight(packed, l_scale, gs, orig_dtype)[:, :k].reshape(
        *orig_shape
    )


class Hy4LatentMoe:
    def __init__(
        self,
        args,
        lw: Dict,
        *,
        use_fused_moe: bool = True,
        use_mega_moe_fp8: Optional[bool] = None,
        mega_moe_max_tokens_per_rank: Optional[int] = None,
        use_nvfp4_cutlass: Optional[bool] = None,
        prefer_nvfp4_grouped: bool = False,
    ):
        """``use_fused_moe`` is a CODE-level constructor arm, not config:
        the production path (block.py) never passes it — the DeepGEMM
        executor is the default. The eager oracle arm stays reachable for
        the equivalence tests, which pass ``use_fused_moe=False``.
        """
        self.args = args
        self._use_fused_moe = bool(use_fused_moe)
        self.expert_num = args.n_routed_experts
        self.topk = args.n_activated_experts
        self.inter = args.moe_inter_dim
        self.latent = args.routed_expert_hidden
        self.scale = args.route_scale
        self.limit = args.swiglu_limit
        self.eps = args.norm_eps
        self.n_shared = args.n_shared_experts
        self.dim = args.dim

        self.ep_size = int(args.ep_size or 1)
        self.ep_rank = int(args.ep_rank or 0)
        self.tp_size = int(args.tp_size or 1)
        self.dp_size = int(args.dp_size or 1)
        self.cp_enabled = bool(args.cp_enabled)
        self.tp_ep = (
            self.ep_size > 1
            and not self.cp_enabled
            and self.dp_size == 1
            and self.tp_size == self.ep_size
        )
        self.stage_ep = self.ep_size > 1 and (self.dp_size > 1 or self.cp_enabled)
        self._dp_capture_pad_tokens = 0
        self.stage_all_reduce_max = None
        self.stage_all_gather = None
        self.stage_reduce_scatter = None
        self.tp_all_reduce: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
        if self.expert_num % self.ep_size != 0:
            raise ValueError(
                f"HY4_MODULE_EP_EXPERTS: expert_num={self.expert_num} not "
                f"divisible by ep_size={self.ep_size}"
            )
        self.local_expert_num = self.expert_num // self.ep_size
        self.local_expert_start = self.ep_rank * self.local_expert_num

        self.gate_w = lw[W.moe_gate]
        self.bias = lw[W.e_score_correction_b] if W.e_score_correction_b in lw else None
        if self.bias is not None:
            self.bias = self.bias.float()
        self.fused_moe = None
        self._mega_executor = None
        self._w13_fp8: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._w2_fp8: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._direct_masked_fn: Optional[Callable[..., Any]] = None
        self._fast_masked_enabled: bool = False
        self._masked_max_token_num = int(args.masked_max_token_num)
        self._fused_moe_cuda_graph = bool(args.fused_moe_cuda_graph)
        self._nvfp4_moe: bool = False
        self._nvfp4_aot: bool = False
        self._nvfp4_trtllm: bool = False
        self._nvfp4_raw: Optional[tuple] = None
        self._nvfp4_buf: Optional[tuple] = None
        self._nvfp4_deq_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._routed_down_fp8 = None
        self._routed_up_fp8 = None
        self._shared_w1_fp8 = None
        self._shared_w2_fp8 = None
        self._shared_w3_fp8 = None

        for name in (W.moe_w1, W.moe_w2):
            stack = lw[name] if name in lw else None
            if stack is not None and stack.shape[0] != self.local_expert_num:
                raise ValueError(
                    f"HY4_MODULE_EP_LAYOUT: {name} carries "
                    f"{stack.shape[0]} experts but ep_size={self.ep_size} "
                    f"implies the rank-local {self.local_expert_num}"
                )
        has_nvfp4_moe = (W.moe_w1_s2 in lw and W.moe_w2_s2 in lw) or (
            W.moe_w1 in lw
            and lw[W.moe_w1] is not None
            and lw[W.moe_w1].dtype == torch.uint8
            and W.moe_s1 in lw
            and lw[W.moe_s1] is not None
            and lw[W.moe_s1].dtype == torch.float8_e4m3fn
        )
        if has_nvfp4_moe:
            self._nvfp4_moe = True
            expert_hidden = self.latent if self.latent else self.dim
            w1_u8, s1_e4m3, w2_u8, s2_e4m3 = (
                lw[W.moe_w1],
                lw[W.moe_s1],
                lw[W.moe_w2],
                lw[W.moe_s2],
            )
            dev = w1_u8.device
            s1_f32 = lw[W.moe_w1_s2].to(dev).reshape(-1).float().contiguous()
            s2_f32 = lw[W.moe_w2_s2].to(dev).reshape(-1).float().contiguous()
            i_s1 = lw[W.moe_w1_i_s] if W.moe_w1_i_s in lw else None
            i_s2 = lw[W.moe_w2_i_s] if W.moe_w2_i_s in lw else None
            i1_vec, i2_vec = _extract_nvfp4_i_s(i_s1, dev), _extract_nvfp4_i_s(
                i_s2, dev
            )
            fused_req = (
                bool(use_fused_moe)
                if use_nvfp4_cutlass is None
                else bool(use_nvfp4_cutlass)
            )
            want_aot = (
                fused_req
                and (not prefer_nvfp4_grouped)
                and _can_use_nvfp4_sm10x(dev, expert_hidden, self.inter)
            )
            want_trtllm = (
                (not want_aot)
                and fused_req
                and _can_use_nvfp4_sm10x(dev, expert_hidden, self.inter, trtllm=True)
            )
            if want_aot:
                self._nvfp4_aot = True
                self._nvfp4_buf = (
                    w1_u8.contiguous(),
                    _swizzle_nvfp4_block_scale(s1_e4m3.contiguous()),
                    s1_f32,
                    i1_vec.reciprocal().contiguous() if i1_vec is not None else None,
                    (i1_vec * s1_f32).contiguous() if i1_vec is not None else None,
                    w2_u8.contiguous(),
                    _swizzle_nvfp4_block_scale(s2_e4m3.contiguous()),
                    s2_f32,
                    i2_vec.reciprocal().contiguous() if i2_vec is not None else None,
                    (i2_vec * s2_f32).contiguous() if i2_vec is not None else None,
                )
            elif want_trtllm:
                from flashinfer.fused_moe.core import (
                    _maybe_get_cached_w3_w1_permute_indices,
                    get_trtllm_moe_sm100_module,
                    get_w2_permute_indices_with_cache,
                )

                from rtp_llm.device.device_impl import CudaImpl

                gate_w, up_w = w1_u8.chunk(2, dim=1)
                w1_ug = torch.cat([up_w, gate_w], dim=1).contiguous()
                gate_s, up_s = s1_e4m3.chunk(2, dim=1)
                s1_ug = torch.cat([up_s, gate_s], dim=1).contiguous()
                prep_fn = CudaImpl.prepare_static_weights_for_trtllm_fp4_moe
                fc1_w, fc1_s_sw = prep_fn(
                    w1_ug,
                    s1_ug,
                    [*w1_ug.shape[:-1], int(w1_ug.shape[-1]) * 2],
                    _maybe_get_cached_w3_w1_permute_indices,
                    _TRTLLM_FP4_PERMUTE_CACHE,
                )
                fc2_w, fc2_s_sw = prep_fn(
                    w2_u8.contiguous(),
                    s2_e4m3.contiguous(),
                    [*w2_u8.shape[:-1], int(w2_u8.shape[-1]) * 2],
                    get_w2_permute_indices_with_cache,
                    _TRTLLM_FP4_PERMUTE_CACHE,
                )
                get_trtllm_moe_sm100_module()
                if i2_vec is None:
                    a2_amax = (
                        min(float(self.limit) ** 2, 100.0) if self.limit > 0 else 32.0
                    )
                    i2_vec = torch.full(
                        (self.local_expert_num,),
                        a2_amax / (448.0 * 6.0),
                        dtype=torch.float32,
                        device=dev,
                    )
                g2_alphas = (i2_vec * s2_f32).contiguous()
                if i1_vec is not None:
                    s_i1 = i1_vec.max().clamp_min(1e-12)
                    a1_gs_s, g1_a_s = (
                        s_i1.reciprocal().reshape(1),
                        (s_i1 * s1_f32).contiguous(),
                    )
                    g1_c_s = (g1_a_s / i2_vec).contiguous()
                    clamp_s = (
                        (float(self.limit) / g1_a_s).float().contiguous()
                        if self.limit > 0
                        else None
                    )
                else:
                    a1_gs_s = g1_a_s = g1_c_s = clamp_s = None
                self._nvfp4_trtllm = True
                self._nvfp4_buf = (
                    fc1_w,
                    fc1_s_sw,
                    s1_f32,
                    a1_gs_s,
                    g1_a_s,
                    g1_c_s,
                    clamp_s,
                    i2_vec,
                    fc2_w,
                    fc2_s_sw,
                    g2_alphas,
                )
            else:
                self._nvfp4_raw = (
                    w1_u8,
                    s1_e4m3,
                    s1_f32,
                    i_s1,
                    w2_u8,
                    s2_e4m3,
                    s2_f32,
                    i_s2,
                )
        elif use_fused_moe:
            allow_single = bool(use_mega_moe_fp8 is True)
            want_mega = (
                False
                if use_mega_moe_fp8 is False
                else _can_use_mega_moe_fp8(
                    args,
                    lw,
                    ep_size=self.ep_size,
                    ep_rank=self.ep_rank,
                    stage_ep=self.stage_ep,
                    allow_single_rank=allow_single,
                )
            )
            if want_mega:
                expert_hidden = self.latent if self.latent else self.dim
                cp_symm_budget = (
                    _resolve_cp_mega_moe_symm_budget(lw[W.moe_w1].device)
                    if (self.cp_enabled and lw[W.moe_w1].is_cuda)
                    else None
                )
                mega_cap = (
                    int(mega_moe_max_tokens_per_rank)
                    if mega_moe_max_tokens_per_rank is not None
                    else _resolve_mega_moe_fp8_capacity(
                        self.ep_size,
                        self.expert_num,
                        self.topk,
                        expert_hidden,
                        self.inter,
                        cp_enabled=self.cp_enabled,
                        max_symm_bytes=cp_symm_budget,
                    )
                )
                self.fused_moe, self._mega_executor = _build_mega_moe_fp8(
                    args,
                    lw,
                    ep_size=self.ep_size,
                    ep_rank=self.ep_rank,
                    expert_hidden=expert_hidden,
                    local_expert_num=self.local_expert_num,
                    max_tokens_per_rank=mega_cap,
                )
            else:
                (
                    self.fused_moe,
                    self._w13_fp8,
                    self._w2_fp8,
                    use_ue8m0,
                ) = _build_fused_experts(args, lw, self.local_expert_num)
                w13 = self._w13_fp8[0]
                if (
                    use_ue8m0
                    and w13.is_cuda
                    and torch.cuda.get_device_capability(w13.device)[0] == 10
                    and self.inter % 128 == 0
                    and int(w13.shape[2]) % 128 == 0
                ):
                    fn = _get_direct_fp8_masked_fn()
                    if fn is not None:
                        self._direct_masked_fn = fn
                        self._fast_masked_enabled = True
        else:
            self.gate_up = lw[W.moe_w1]
            self.down = lw[W.moe_w2]
        self.routed_down = (
            lw[W.hy4_routed_expert_down_w]
            if (self.latent and W.hy4_routed_expert_down_w in lw)
            else None
        )
        self.routed_up = (
            lw[W.hy4_routed_expert_up_w]
            if (self.latent and W.hy4_routed_expert_up_w in lw)
            else None
        )
        if self.latent and (self.routed_down is None or self.routed_up is None):
            raise KeyError(
                f"HY4_MOE_LATENT_WEIGHTS: routed_expert_hidden={self.latent} "
                "requires routed_expert_down_proj and routed_expert_up_proj"
            )
        self.shared_w1 = (
            lw[W.hy4_shared_w1]
            if (self.n_shared > 0 and W.hy4_shared_w1 in lw)
            else None
        )
        self.shared_w2 = (
            lw[W.hy4_shared_w2]
            if (self.n_shared > 0 and W.hy4_shared_w2 in lw)
            else None
        )
        self.shared_w3 = (
            lw[W.hy4_shared_w3]
            if (self.n_shared > 0 and W.hy4_shared_w3 in lw)
            else None
        )
        rd_s = (
            lw[W.hy4_routed_expert_down_s]
            if (self.latent and W.hy4_routed_expert_down_s in lw)
            else None
        )
        ru_s = (
            lw[W.hy4_routed_expert_up_s]
            if (self.latent and W.hy4_routed_expert_up_s in lw)
            else None
        )
        sw1_s = (
            lw[W.hy4_shared_s1]
            if (self.n_shared > 0 and W.hy4_shared_s1 in lw)
            else None
        )
        sw2_s = (
            lw[W.hy4_shared_s2]
            if (self.n_shared > 0 and W.hy4_shared_s2 in lw)
            else None
        )
        sw3_s = (
            lw[W.hy4_shared_s3]
            if (self.n_shared > 0 and W.hy4_shared_s3 in lw)
            else None
        )
        self._rd_s_raw = rd_s
        self._ru_s_raw = ru_s
        self._sw1_s_raw = sw1_s
        self._sw2_s_raw = sw2_s
        self._sw3_s_raw = sw3_s
        # Concatenate shared gate (w1) and up (w3) into one [2*inter, C] matrix
        # for a single GEMM + fused Triton SwiGLU on CUDA.
        if (
            self.shared_w1 is not None
            and self.shared_w3 is not None
            and self.shared_w1.is_cuda
            and self.shared_w3.is_cuda
            and self.shared_w1.dtype == self.shared_w3.dtype
        ):
            self._shared_w13 = torch.cat(
                [self.shared_w1, self.shared_w3], dim=0
            ).contiguous()
        else:
            self._shared_w13 = None
        self._routed_down_shared_w13 = None
        self._rd_sw13_fp8 = None
        self._rd_sw13_ptrs = None
        self._gate_rd_sw13 = None
        self._gate_rd_sw13_ptrs = None
        self._gate_w_bf16 = None
        if (
            self.latent > 0
            and self._shared_w13 is not None
            and self.routed_down is not None
            and self.routed_down.is_cuda
            and self.routed_down.dtype == torch.float8_e4m3fn
            and self._shared_w13.dtype == torch.float8_e4m3fn
            and rd_s is not None
            and sw1_s is not None
            and sw3_s is not None
            and use_fused_moe
            and attn_fp8_usable(self.routed_down, rd_s)
            and attn_fp8_usable(self.shared_w1, sw1_s)
            and attn_fp8_usable(self.shared_w3, sw3_s)
            and self.routed_down.shape[1] == self._shared_w13.shape[1]
            and int(self.routed_down.shape[0]) == self.latent
        ):
            inter_s = int(self.shared_w1.shape[0])
            _, cand = _prepare_fp8_linear(
                torch.cat([self.routed_down, self._shared_w13], dim=0).contiguous(),
                torch.cat([rd_s, sw1_s, sw3_s], dim=0).contiguous(),
            )
            if cand is not None and bool(cand[2]):
                self._rd_sw13_fp8 = cand
                self.shared_w1, self.shared_w3 = (
                    self._shared_w13[:inter_s],
                    self._shared_w13[inter_s:],
                )
                self._rd_sw13_ptrs = (
                    self.routed_down.data_ptr(),
                    self._shared_w13.data_ptr(),
                    self.shared_w1.data_ptr(),
                    self.shared_w3.data_ptr(),
                )
        if self._rd_sw13_fp8 is None:
            if self.routed_down is not None and rd_s is not None:
                self.routed_down, self._routed_down_fp8 = _prepare_fp8_linear(
                    self.routed_down, rd_s
                )
            if self.shared_w1 is not None and sw1_s is not None:
                self.shared_w1, self._shared_w1_fp8 = _prepare_fp8_linear(
                    self.shared_w1, sw1_s
                )
            if self.shared_w3 is not None and sw3_s is not None:
                self.shared_w3, self._shared_w3_fp8 = _prepare_fp8_linear(
                    self.shared_w3, sw3_s
                )
        if self._rd_sw13_fp8 is None and (
            self.latent > 0
            and self._shared_w13 is not None
            and self.routed_down is not None
            and self.routed_down.is_cuda
            and self.routed_down.dtype == torch.bfloat16
            and self._shared_w13.dtype == torch.bfloat16
            and self.routed_down.shape[1] == self._shared_w13.shape[1]
            and int(self.routed_down.shape[0]) == self.latent
        ):
            inter_s = int(self.shared_w1.shape[0])
            rd_sw13_fp8 = None
            if (
                use_fused_moe
                and _HAS_TRITON
                and (self.latent % 128) == 0
                and (self.inter % 128) == 0
                and self.gate_w.is_cuda
                and self.gate_w.dtype in (torch.float32, torch.bfloat16)
                and int(self.gate_w.shape[0]) == self.expert_num
                and int(self.gate_w.shape[1]) == int(self.routed_down.shape[1])
                and self.expert_num <= 4096
                and self.topk <= 32
                and self.topk <= self.expert_num
            ):
                rd_cat = torch.cat(
                    [self.routed_down, self._shared_w13], dim=0
                ).contiguous()
                cand = online_quantize_fp8_linear(rd_cat)
                if cand is not None and bool(cand[2]):
                    rd_sw13_fp8 = cand
                del rd_cat
            if rd_sw13_fp8 is not None:
                self._rd_sw13_fp8 = rd_sw13_fp8
                self.shared_w1 = self._shared_w13[:inter_s]
                self.shared_w3 = self._shared_w13[inter_s:]
                self._rd_sw13_ptrs = (
                    self.routed_down.data_ptr(),
                    self._shared_w13.data_ptr(),
                    self.shared_w1.data_ptr(),
                    self.shared_w3.data_ptr(),
                )
            elif (
                use_fused_moe
                and self.gate_w.is_cuda
                and self.gate_w.dtype in (torch.float32, torch.bfloat16)
                and int(self.gate_w.shape[0]) == self.expert_num
                and int(self.gate_w.shape[1]) == int(self.routed_down.shape[1])
                and self.expert_num <= 4096
                and self.topk <= 32
                and self.topk <= self.expert_num
            ):
                # 4-way fused BF16 pre-MoE matrix: [gate_bf16; routed_down; shared_w1; shared_w3]
                # Zero extra VRAM: gate_w / routed_down / shared_w13 are views of one contiguous matrix.
                gate_bf16 = (
                    self.gate_w
                    if self.gate_w.dtype == torch.bfloat16
                    else self.gate_w.to(torch.bfloat16)
                )
                self._gate_rd_sw13 = torch.cat(
                    [gate_bf16, self.routed_down, self._shared_w13], dim=0
                ).contiguous()
                self.gate_w = self._gate_rd_sw13[: self.expert_num]
                self._gate_w_bf16 = self.gate_w
                self._routed_down_shared_w13 = self._gate_rd_sw13[self.expert_num :]
                self.routed_down = self._routed_down_shared_w13[: self.latent]
                self._shared_w13 = self._routed_down_shared_w13[self.latent :]
                self.shared_w1 = self._shared_w13[:inter_s]
                self.shared_w3 = self._shared_w13[inter_s:]
                self._rd_sw13_ptrs = (
                    self.routed_down.data_ptr(),
                    self._shared_w13.data_ptr(),
                    self.shared_w1.data_ptr(),
                    self.shared_w3.data_ptr(),
                )
                self._gate_rd_sw13_ptrs = (
                    self.gate_w.data_ptr(),
                    self.routed_down.data_ptr(),
                    self._shared_w13.data_ptr(),
                    self.shared_w1.data_ptr(),
                    self.shared_w3.data_ptr(),
                )
            else:
                self._routed_down_shared_w13 = torch.cat(
                    [self.routed_down, self._shared_w13], dim=0
                ).contiguous()
                self.routed_down = self._routed_down_shared_w13[: self.latent]
                self._shared_w13 = self._routed_down_shared_w13[self.latent :]
                self.shared_w1 = self._shared_w13[:inter_s]
                self.shared_w3 = self._shared_w13[inter_s:]
                self._rd_sw13_ptrs = (
                    self.routed_down.data_ptr(),
                    self._shared_w13.data_ptr(),
                    self.shared_w1.data_ptr(),
                    self.shared_w3.data_ptr(),
                )
        if (
            self._gate_w_bf16 is None
            and use_fused_moe
            and self.gate_w.is_cuda
            and self.gate_w.dtype in (torch.float32, torch.bfloat16)
        ):
            self.gate_w = (
                self.gate_w.contiguous()
                if self.gate_w.dtype == torch.bfloat16
                else self.gate_w.to(torch.bfloat16).contiguous()
            )
            self._gate_w_bf16 = self.gate_w
        # K-fused combine matrix [routed_up | shared_w2] [C, latent + inter]:
        # SM100/SM103 DeepGEMM FP8 when large & aligned, else contiguous BF16.
        self._routed_up_shared_w2 = None
        self._ru_sw2_fp8 = None
        self._ru_sw2_ptrs = None
        if (
            self.latent > 0
            and self.n_shared > 0
            and self.routed_up is not None
            and self.shared_w2 is not None
            and self.routed_up.is_cuda
            and self.shared_w2.is_cuda
            and self.routed_up.dtype == torch.float8_e4m3fn
            and self.shared_w2.dtype == torch.float8_e4m3fn
            and ru_s is not None
            and sw2_s is not None
            and use_fused_moe
            and attn_fp8_usable(self.routed_up, ru_s)
            and attn_fp8_usable(self.shared_w2, sw2_s)
            and self.routed_up.shape[0] == self.shared_w2.shape[0]
            and int(self.routed_up.shape[1]) == self.latent
            and int(self.shared_w2.shape[1]) == self.inter
        ):
            _, cand_ru = _prepare_fp8_linear(
                torch.cat([self.routed_up, self.shared_w2], dim=1).contiguous(),
                torch.cat([ru_s, sw2_s], dim=1).contiguous(),
            )
            if cand_ru is not None and bool(cand_ru[2]):
                self._ru_sw2_fp8 = cand_ru
                self._ru_sw2_ptrs = (
                    self.routed_up.data_ptr(),
                    self.shared_w2.data_ptr(),
                )
        if self._ru_sw2_fp8 is None:
            if self.routed_up is not None and ru_s is not None:
                self.routed_up, self._routed_up_fp8 = _prepare_fp8_linear(
                    self.routed_up, ru_s
                )
            if self.shared_w2 is not None and sw2_s is not None:
                self.shared_w2, self._shared_w2_fp8 = _prepare_fp8_linear(
                    self.shared_w2, sw2_s
                )
        if (
            self._ru_sw2_fp8 is None
            and self._routed_up_shared_w2 is None
            and self.latent > 0
            and self.n_shared > 0
            and self.routed_up is not None
            and self.shared_w2 is not None
            and self.routed_up.is_cuda
            and self.shared_w2.is_cuda
            and self.routed_up.dtype == torch.bfloat16
            and self.shared_w2.dtype == torch.bfloat16
            and self.routed_up.shape[0] == self.shared_w2.shape[0]
            and int(self.routed_up.shape[1]) == self.latent
            and int(self.shared_w2.shape[1]) == self.inter
        ):
            ru_sw2_cat = torch.cat([self.routed_up, self.shared_w2], dim=1).contiguous()
            ru_fp8 = None
            if (
                use_fused_moe
                and _HAS_TRITON
                and (self.latent % 128) == 0
                and (self.inter % 128) == 0
            ):
                cand_ru = online_quantize_fp8_linear(ru_sw2_cat)
                if cand_ru is not None and bool(cand_ru[2]):
                    ru_fp8 = cand_ru
            if ru_fp8 is not None:
                self._ru_sw2_fp8 = ru_fp8
                self._ru_sw2_ptrs = (
                    self.routed_up.data_ptr(),
                    self.shared_w2.data_ptr(),
                )
                del ru_sw2_cat
            else:
                self._routed_up_shared_w2 = ru_sw2_cat
                self.routed_up = self._routed_up_shared_w2[:, : self.latent]
                self.shared_w2 = self._routed_up_shared_w2[:, self.latent :]
                self._ru_sw2_ptrs = (
                    self.routed_up.data_ptr(),
                    self.shared_w2.data_ptr(),
                )
        self._wants_input_fp8 = bool(
            self._rd_sw13_fp8 is not None and bool(self._rd_sw13_fp8[2])
        )
        self.combine_norm = lw[W.hy4_moe_norm] if W.hy4_moe_norm in lw else None

    def _should_use_fast_masked(self, token_num: int) -> bool:
        """Exact same masked-vs-contiguous routing split as DeepGemmHybridExecutor."""
        if not self._fast_masked_enabled:
            return False
        if token_num <= self._masked_max_token_num and not self._fused_moe_cuda_graph:
            return True
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.deepgemm_hybrid_executor import (
            _is_cuda_graph_warmup_or_capture,
        )

        return bool(_is_cuda_graph_warmup_or_capture())

    def _can_use_gate_rd_sw13(self, flat: torch.Tensor) -> bool:
        return (
            self._gate_rd_sw13 is not None
            and self.n_shared > 0
            and self._gate_rd_sw13_ptrs
            == (
                self.gate_w.data_ptr(),
                self.routed_down.data_ptr(),
                self._shared_w13.data_ptr(),
                self.shared_w1.data_ptr(),
                self.shared_w3.data_ptr(),
            )
            and flat.is_cuda
            and flat.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        )

    def _can_use_rd_sw13_fp8(self, flat: torch.Tensor) -> bool:
        return (
            self._rd_sw13_fp8 is not None
            and self._gate_w_bf16 is not None
            and self.gate_w.data_ptr() == self._gate_w_bf16.data_ptr()
            and self.n_shared > 0
            and self._rd_sw13_ptrs
            == (
                self.routed_down.data_ptr(),
                self._shared_w13.data_ptr(),
                self.shared_w1.data_ptr(),
                self.shared_w3.data_ptr(),
            )
            and flat.is_cuda
            and flat.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        )

    def _can_use_rd_sw13(self, flat: torch.Tensor) -> bool:
        return (
            self._routed_down_shared_w13 is not None
            and self.n_shared > 0
            and self._rd_sw13_ptrs
            == (
                self.routed_down.data_ptr(),
                self._shared_w13.data_ptr(),
                self.shared_w1.data_ptr(),
                self.shared_w3.data_ptr(),
            )
            and flat.is_cuda
            and flat.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        )

    def _can_use_ru_sw2_fp8(self, flat: torch.Tensor) -> bool:
        return (
            self._ru_sw2_fp8 is not None
            and bool(self._ru_sw2_fp8[2])
            and self.n_shared > 0
            and self._ru_sw2_ptrs
            == (self.routed_up.data_ptr(), self.shared_w2.data_ptr())
            and flat.is_cuda
            and flat.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        )

    def _can_use_ru_sw2(self, flat: torch.Tensor) -> bool:
        return (
            self._routed_up_shared_w2 is not None
            and self.n_shared > 0
            and self._ru_sw2_ptrs
            == (self.routed_up.data_ptr(), self.shared_w2.data_ptr())
            and flat.is_cuda
            and flat.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        )

    def _eval_rd_sw13_fp8(
        self, chunk_flat: torch.Tensor, pre_fp8: Optional[tuple] = None
    ) -> torch.Tensor:
        if pre_fp8 is not None and bool(self._rd_sw13_fp8[2]):
            return _linear_fp8_prequant(
                pre_fp8[0], pre_fp8[1], self._rd_sw13_fp8, (int(chunk_flat.shape[0]),)
            )
        return _linear_fp8_or_bf16(chunk_flat, None, self._rd_sw13_fp8)

    def _run_fast_masked_moe(
        self,
        z_fp8: torch.Tensor,
        z_scale: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        ep_start: int,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """SM100/SM103 streamlined masked DeepGEMM MoE (5 launches, zero FillFunctors)."""
        from rtp_llm.models_py.modules.hy4flash.router_kernels import (
            decode_layout_and_scatter,
            ep_gather_weighted,
            silu_mul_clamp_ue8m0_masked,
        )

        num_tokens = int(z_fp8.shape[0])
        latent_dim = int(z_fp8.shape[1])
        if num_tokens == 0:
            return (
                out
                if out is not None
                else torch.empty(
                    (0, latent_dim), dtype=torch.bfloat16, device=z_fp8.device
                )
            )

        topk = int(topk_ids.shape[1])
        req_max_m = max(_ceil_align(num_tokens, _MASKED_M_ALIGN), _MASKED_M_ALIGN)
        # True per-local-expert mean tokens uses GLOBAL expert_num (512), not E_local (64)!
        expected_m = min(
            req_max_m, max(1, _ceil_div(num_tokens * topk, self.expert_num))
        )
        (
            masked_z_fp8,
            masked_z_scale,
            upgate_out,
            down_in_fp8,
            down_in_scale,
            down_out,
            masked_m,
            slot_row_idx_1d,
        ) = _get_decode_views(
            z_fp8.device,
            self.local_expert_num,
            latent_dim,
            self.inter,
            req_max_m,
            num_tokens * topk,
        )
        slot_row_idx = slot_row_idx_1d.view(num_tokens, topk)

        decode_layout_and_scatter(
            z_fp8,
            z_scale,
            topk_ids,
            masked_m,
            slot_row_idx,
            masked_z_fp8,
            masked_z_scale,
            ep_start,
            self.local_expert_num,
        )

        dg_masked = self._direct_masked_fn
        assert dg_masked is not None
        assert self._w13_fp8 is not None and self._w2_fp8 is not None
        dg_masked(
            (masked_z_fp8, masked_z_scale),
            self._w13_fp8,
            upgate_out,
            masked_m,
            expected_m,
            compiled_dims="nk",
            disable_ue8m0_cast=False,
        )

        silu_mul_clamp_ue8m0_masked(
            upgate_out,
            masked_m,
            down_in_fp8,
            down_in_scale,
            clamp_limit=float(self.limit or 0.0),
            expected_m=expected_m,
        )

        dg_masked(
            (down_in_fp8, down_in_scale),
            self._w2_fp8,
            down_out,
            masked_m,
            expected_m,
            compiled_dims="nk",
            disable_ue8m0_cast=False,
        )

        down_out_2d = down_out.view(self.local_expert_num * req_max_m, latent_dim)
        return ep_gather_weighted(down_out_2d, slot_row_idx, topk_weights, out=out)

    def _route_impl(
        self, hidden: torch.Tensor, *, map_ep: bool = False, pad_m: int = 0
    ):
        """Router: -> (topk_weights, topk_indices, flat, ep_mapped).

        Uses cuBLAS BF16 Tensor-Core GEMM (``cublas_gemm_bf16_bf16_fp32``) +
        single-pass Triton ``tl.topk`` when ``gate_w`` is BF16 on CUDA, or the
        exact FP32 Triton split-C router when ``gate_w`` is FP32.
        """
        flat = hidden.reshape(-1, hidden.shape[-1])
        from rtp_llm.models_py.modules.hy4flash import router_kernels

        if self._use_fused_moe and self.gate_w.dtype == torch.bfloat16 and flat.is_cuda:
            if int(pad_m) <= int(flat.shape[0]):
                w, i = router_kernels.router_bf16_mega_gate(
                    flat,
                    self.gate_w,
                    self.bias,
                    self.topk,
                    self.scale,
                    ep_rank=self.ep_rank,
                    ep_start=self.local_expert_start if map_ep else 0,
                    ep_window=self.local_expert_num if map_ep else 0,
                    want_i32=True,
                )
                if w is not None:
                    return w, i, flat, map_ep
            w, i = router_kernels.cublas_router_bf16(
                flat,
                self.gate_w,
                self.bias,
                self.topk,
                self.scale,
                ep_start=self.local_expert_start if map_ep else 0,
                ep_window=self.local_expert_num if map_ep else 0,
                pad_m=pad_m,
            )
            if w is not None:
                return w, i, flat, map_ep
        w, i = router_kernels.router_fused(
            flat,
            self.gate_w,
            self.bias,
            self.topk,
            self.scale,
            ep_start=self.local_expert_start if map_ep else 0,
            ep_window=self.local_expert_num if map_ep else 0,
            pad_m=pad_m,
        )
        if w is not None:
            return w, i, flat, map_ep
        logits = F.linear(flat.float(), self.gate_w.float())
        scores = logits.sigmoid()
        choice = scores if self.bias is None else scores + self.bias
        topk_weights, topk_indices = torch.topk(choice, self.topk, dim=-1, sorted=False)
        # weights are the RAW sigmoid values at the chosen experts
        topk_weights = scores.gather(1, topk_indices)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = topk_weights * self.scale
        return topk_weights, topk_indices, flat, False

    def route(self, hidden: torch.Tensor):
        """fp32 router: -> (topk_weights, topk_indices, flat) with GLOBAL
        expert indices over [B*S] tokens."""
        w, i, flat, _ = self._route_impl(hidden, map_ep=False)
        return w, i, flat

    def _expert(self, x: torch.Tensor, expert: int) -> torch.Tensor:
        """x [T, latent] -> [T, latent] through one expert (swiglu clamp)."""
        if self._nvfp4_moe:
            return self._expert_nvfp4(x, expert)
        gate_up = F.linear(x, self.gate_up[expert])
        gate, up = gate_up.chunk(2, dim=-1)
        gate = gate.clamp(max=self.limit) if self.limit > 0 else gate
        up = up.clamp(min=-self.limit, max=self.limit) if self.limit > 0 else up
        act = F.silu(gate) * up
        return F.linear(act, self.down[expert])

    def _apply_swiglu(self, gate_up: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        if self.limit > 0:
            gate = gate.clamp(max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
        return F.silu(gate) * up

    def _expert_nvfp4(self, x: torch.Tensor, expert: int) -> torch.Tensor:
        """NVFP4 W4A4 dequant + simulated activation quant oracle for one local expert."""
        assert self._nvfp4_raw is not None
        from rtp_llm.models.hy4flash.nvfp4_weight import dequantize_nvfp4_weight

        w1_u8, s1_e4m3, s1_f32, i_s1, w2_u8, s2_e4m3, s2_f32, i_s2 = self._nvfp4_raw
        cached = (
            self._nvfp4_deq_cache[expert] if expert in self._nvfp4_deq_cache else None
        )
        if cached is None:
            cached = (
                dequantize_nvfp4_weight(
                    w1_u8[expert], s1_e4m3[expert], s1_f32[expert], dtype=x.dtype
                ),
                dequantize_nvfp4_weight(
                    w2_u8[expert], s2_e4m3[expert], s2_f32[expert], dtype=x.dtype
                ),
            )
            self._nvfp4_deq_cache[expert] = cached
        gu_e, dn_e = cached
        a1_amax = (
            float(i_s1[expert]) * 448.0 * 6.0
            if (i_s1 is not None and float(i_s1[expert]) > 0)
            else None
        )
        act = self._apply_swiglu(
            F.linear(_fake_quant_nvfp4_tensor(x, global_amax=a1_amax), gu_e)
        )
        default_a2 = min(float(self.limit) ** 2, 100.0) if self.limit > 0 else 32.0
        a2_amax = (
            float(i_s2[expert]) * 448.0 * 6.0
            if (i_s2 is not None and float(i_s2[expert]) > 0)
            else default_a2
        )
        return F.linear(_fake_quant_nvfp4_tensor(act, global_amax=a2_amax), dn_e)

    def _dispatch_nvfp4_experts(
        self,
        latent_in: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_indices: torch.Tensor,
        expert_fn,
    ) -> torch.Tensor:
        routed = torch.zeros_like(latent_in)
        if latent_in.shape[0] == 0:
            return routed
        valid = (topk_indices >= 0) & (topk_indices < self.expert_num)
        safe_ids = torch.where(
            valid,
            topk_indices.long(),
            torch.full_like(topk_indices, self.expert_num, dtype=torch.long),
        )
        onehot = F.one_hot(safe_ids, num_classes=self.expert_num + 1).permute(2, 1, 0)
        capturing = bool(latent_in.is_cuda and torch.cuda.is_current_stream_capturing())
        for local in range(self.local_expert_num):
            expert = self.local_expert_start + local
            if capturing:
                sel_w = (onehot[expert].transpose(0, 1) * topk_weights).sum(dim=1)
                out = expert_fn(latent_in, local)
                routed = routed + (out * sel_w.unsqueeze(-1)).to(routed.dtype)
                continue
            if bool(onehot[expert].any()):
                slot, token_idx = torch.where(onehot[expert])
                out = expert_fn(latent_in[token_idx], local)
                routed.index_add_(
                    0,
                    token_idx,
                    (out * topk_weights[token_idx, slot].unsqueeze(-1)).to(
                        routed.dtype
                    ),
                )
        return routed

    def _run_nvfp4_aot(
        self,
        latent_in: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        assert self._nvfp4_buf is not None
        (
            w1_u8,
            s1_sw,
            s1_f32,
            a1_gs_v,
            alpha1_v,
            w2_u8,
            s2_sw,
            s2_f32,
            a2_gs_v,
            alpha2_v,
        ) = self._nvfp4_buf
        out_dtype = (
            latent_in.dtype
            if latent_in.dtype in (torch.bfloat16, torch.float16)
            else torch.bfloat16
        )

        def _run_one(x_tok: torch.Tensor, local: int) -> torch.Tensor:
            gu = _run_aot_nvfp4_linear(
                x_tok,
                w1_u8[local],
                s1_sw[local],
                s1_f32[local],
                a1_gs_v[local] if a1_gs_v is not None else None,
                alpha1_v[local] if alpha1_v is not None else None,
                out_dtype,
            )
            return _run_aot_nvfp4_linear(
                self._apply_swiglu(gu),
                w2_u8[local],
                s2_sw[local],
                s2_f32[local],
                a2_gs_v[local] if a2_gs_v is not None else None,
                alpha2_v[local] if alpha2_v is not None else None,
                out_dtype,
            )

        return self._dispatch_nvfp4_experts(
            latent_in, topk_weights, topk_indices, _run_one
        )

    def _run_nvfp4_trtllm(
        self,
        latent_in: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        if latent_in.shape[0] == 0:
            return torch.zeros_like(latent_in)
        from flashinfer import ActivationType
        from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe

        from rtp_llm.models_py.modules.hy4flash.nvfp4_kv_kernels import (
            quantize_nvfp4_linear,
        )

        (
            fc1_w,
            fc1_s_sw,
            s1_f32,
            a1_gs_static,
            g1_alphas_static,
            g1_scale_c_static,
            clamp_static,
            i2_vec,
            fc2_w,
            fc2_s_sw,
            g2_alphas,
        ) = self._nvfp4_buf
        if a1_gs_static is not None:
            a1_gs, g1_alphas, g1_scale_c, clamp_limit = (
                a1_gs_static,
                g1_alphas_static,
                g1_scale_c_static,
                clamp_static,
            )
        else:
            a1_is = (latent_in.abs().amax().clamp_min(1e-6) / (448.0 * 6.0)).to(
                torch.float32
            )
            a1_gs = a1_is.reciprocal().reshape(1)
            g1_alphas = (s1_f32 * a1_is).contiguous()
            g1_scale_c = (g1_alphas / i2_vec).contiguous()
            clamp_limit = (
                (float(self.limit) / g1_alphas).float().contiguous()
                if self.limit > 0
                else None
            )
        hidden_q, hidden_sf = quantize_nvfp4_linear(latent_in.contiguous(), a1_gs)
        act_type = (
            ActivationType.SwigluStep.value
            if clamp_limit is not None
            else ActivationType.Swiglu.value
        )
        valid = (topk_indices >= 0) & (topk_indices < self.expert_num)
        safe_ids = torch.where(valid, topk_indices.to(torch.int32), 0).contiguous()
        safe_weights = torch.where(
            valid, topk_weights.to(torch.float32), 0.0
        ).contiguous()
        out = trtllm_fp4_block_scale_routed_moe(
            topk_ids=(safe_ids, safe_weights),
            routing_bias=None,
            hidden_states=hidden_q,
            hidden_states_scale=hidden_sf.view(torch.float8_e4m3fn),
            gemm1_weights=fc1_w,
            gemm1_weights_scale=fc1_s_sw,
            gemm1_bias=None,
            gemm1_alpha=None,
            gemm1_beta=None,
            gemm1_clamp_limit=clamp_limit,
            gemm2_weights=fc2_w,
            gemm2_weights_scale=fc2_s_sw,
            gemm2_bias=None,
            output1_scale_scalar=g1_scale_c,
            output1_scale_gate_scalar=g1_alphas,
            output2_scale_scalar=g2_alphas,
            num_experts=self.expert_num,
            top_k=self.topk,
            n_group=None,
            topk_group=None,
            intermediate_size=self.inter,
            local_expert_offset=self.local_expert_start,
            local_num_experts=self.local_expert_num,
            routed_scaling_factor=None,
            routing_method_type=1,
            do_finalize=True,
            enable_pdl=False,
            activation_type=act_type,
            tune_max_num_tokens=max(256, int(latent_in.shape[0])),
        )
        if not torch.is_tensor(out):
            out = out[0]
        return out if out.dtype == latent_in.dtype else out.to(latent_in.dtype)

    def _run_local_nvfp4(
        self,
        latent_in: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        if (
            (self._nvfp4_aot or self._nvfp4_trtllm)
            and latent_in.is_cuda
            and not torch.is_grad_enabled()
        ):
            if self._nvfp4_aot:
                return self._run_nvfp4_aot(latent_in, topk_weights, topk_indices)
            return self._run_nvfp4_trtllm(latent_in, topk_weights, topk_indices)
        return self._dispatch_nvfp4_experts(
            latent_in, topk_weights, topk_indices, self._expert_nvfp4
        )

    def _nvfp4_prepare_local(
        self,
        hidden: torch.Tensor,
        pre_fp8: Optional[tuple] = None,
    ):
        topk_weights, topk_indices, flat, _ = self._route_impl(hidden, map_ep=False)
        shared_act_fp8, shared_out = None, 0.0
        if self._can_use_rd_sw13_fp8(flat):
            from rtp_llm.models_py.modules.hy4flash.router_kernels import silu_and_mul

            rd_sw13 = self._eval_rd_sw13_fp8(flat, pre_fp8)
            latent_in = rd_sw13[:, : self.latent]
            if int(flat.shape[0]) > 1:
                latent_in = latent_in.contiguous()
            shared_act = silu_and_mul(rd_sw13[:, self.latent :])
            if self._can_use_ru_sw2_fp8(flat):
                shared_act_fp8 = shared_act
            else:
                shared_out = _linear_fp8_or_bf16(
                    shared_act, self.shared_w2, self._shared_w2_fp8, self._sw2_s_raw
                )
        else:
            latent_in = (
                _linear_fp8_or_bf16(
                    flat, self.routed_down, self._routed_down_fp8, self._rd_s_raw
                )
                if self.latent
                else flat
            )
            shared_out = self._shared(flat) if self.n_shared > 0 else 0.0
        return topk_weights, topk_indices, flat, latent_in, shared_act_fp8, shared_out

    def _nvfp4_forward(
        self,
        hidden: torch.Tensor,
        *,
        skip_post_norm: bool = False,
        pre_fp8: Optional[tuple] = None,
    ) -> torch.Tensor:
        shape = hidden.shape
        if self.stage_ep:
            flat_in = hidden.reshape(-1, shape[-1])
            local_T = int(flat_in.shape[0])
            capturing = bool(
                torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            )
            pad_m = _active_stage_ep_pad(local_T)
            if pad_m is None or capturing:
                step_pad = _resolve_stage_pad_tokens(
                    local_T,
                    hidden.device,
                    capturing=capturing,
                    dp_capture_pad_tokens=self._dp_capture_pad_tokens,
                    all_reduce_max_fn=self.stage_all_reduce_max,
                )
                pad_m = max(pad_m or 0, step_pad) if capturing else step_pad
            if pad_m == 0:
                return hidden.new_empty(shape)
            latent_dim = self.latent if self.latent else self.dim
            if local_T == 0:
                send_latent = torch.zeros(
                    (pad_m, latent_dim), dtype=flat_in.dtype, device=flat_in.device
                )
                send_weights = torch.zeros(
                    (pad_m, self.topk), dtype=torch.float32, device=flat_in.device
                )
                send_ids = torch.full(
                    (pad_m, self.topk), -1, dtype=torch.int32, device=flat_in.device
                )
                shared_act_fp8, shared_out = None, 0.0
            else:
                (
                    topk_weights,
                    topk_indices,
                    flat,
                    latent_in,
                    shared_act_fp8,
                    shared_out,
                ) = self._nvfp4_prepare_local(hidden, pre_fp8=pre_fp8)
                latent_in_c = (
                    latent_in if latent_in.is_contiguous() else latent_in.contiguous()
                )
                weights_c = (
                    topk_weights.float()
                    if topk_weights.dtype != torch.float32
                    else topk_weights
                )
                weights_c = (
                    weights_c if weights_c.is_contiguous() else weights_c.contiguous()
                )
                ids_c = (
                    topk_indices.to(torch.int32)
                    if topk_indices.dtype != torch.int32
                    else topk_indices
                )
                ids_c = ids_c if ids_c.is_contiguous() else ids_c.contiguous()
                if local_T < pad_m:
                    send_latent = torch.zeros(
                        (pad_m, latent_dim), dtype=latent_in_c.dtype, device=flat.device
                    )
                    send_latent[:local_T].copy_(latent_in_c)
                    send_weights = torch.zeros(
                        (pad_m, self.topk), dtype=torch.float32, device=flat.device
                    )
                    send_weights[:local_T].copy_(weights_c)
                    send_ids = torch.full(
                        (pad_m, self.topk), -1, dtype=torch.int32, device=flat.device
                    )
                    send_ids[:local_T].copy_(ids_c)
                else:
                    send_latent, send_weights, send_ids = latent_in_c, weights_c, ids_c
            gathered_latent, gathered_weights, gathered_ids = (
                self._stage_all_gather_packed((send_latent, send_weights, send_ids))
            )
            routed_all = self._run_local_nvfp4(
                gathered_latent, gathered_weights, gathered_ids
            )
            routed_pad = self._stage_reduce_scatter(routed_all)
            if local_T == 0:
                return hidden.new_empty(shape)
            routed = routed_pad[:local_T]
            return self._finish_moe_combine_tail(
                routed,
                shape,
                skip_post_norm=skip_post_norm,
                shared_act_fp8=shared_act_fp8,
                shared_out=shared_out,
            )
        topk_weights, topk_indices, _, latent_in, shared_act_fp8, shared_out = (
            self._nvfp4_prepare_local(hidden, pre_fp8=pre_fp8)
        )
        routed = self._run_local_nvfp4(latent_in, topk_weights, topk_indices)
        if self.ep_size > 1:
            fused_normed = (
                self._try_nvlink_ar_residual_norm(
                    routed, shared_out, shape, skip_post_norm
                )
                if (
                    shared_act_fp8 is None
                    and (self._nvfp4_aot or self._nvfp4_trtllm)
                    and latent_in.is_cuda
                    and not torch.is_grad_enabled()
                )
                else None
            )
            if fused_normed is not None:
                return fused_normed
            routed = self._ep_all_reduce(routed)
        return self._finish_moe_combine_tail(
            routed,
            shape,
            skip_post_norm=skip_post_norm,
            shared_act_fp8=shared_act_fp8,
            shared_out=shared_out,
        )

    def _shared(self, x_full: torch.Tensor) -> torch.Tensor:
        if (
            self._shared_w13 is not None
            and x_full.is_cuda
            and not torch.is_grad_enabled()
            and self._shared_w13.dtype == x_full.dtype
        ):
            from rtp_llm.models_py.modules.hy4flash.router_kernels import silu_and_mul

            gate_up = F.linear(x_full, self._shared_w13)
            return _linear_fp8_or_bf16(
                silu_and_mul(gate_up), self.shared_w2, self._shared_w2_fp8
            )
        gate = _linear_fp8_or_bf16(
            x_full, self.shared_w1, self._shared_w1_fp8, self._sw1_s_raw
        )
        up = _linear_fp8_or_bf16(
            x_full, self.shared_w3, self._shared_w3_fp8, self._sw3_s_raw
        )
        return _linear_fp8_or_bf16(
            F.silu(gate) * up, self.shared_w2, self._shared_w2_fp8, self._sw2_s_raw
        )

    def _stage_all_gather_packed(
        self, tensors: Tuple[torch.Tensor, ...]
    ) -> Tuple[torch.Tensor, ...]:
        hook = self.stage_all_gather
        if hook is not None:
            return tuple(hook(t) for t in tensors)
        from rtp_llm.models_py.distributed import collective_torch
        from rtp_llm.models_py.distributed.rank_layout import Group

        if collective_torch._initialized:
            outs = collective_torch.all_gather_packed(tensors, Group.STAGE)
            return tuple(outs)
        world_size = torch.distributed.get_world_size()
        outs = []
        for t in tensors:
            src = t if t.is_contiguous() else t.contiguous()
            out = torch.empty(
                (world_size * src.shape[0], *src.shape[1:]),
                device=src.device,
                dtype=src.dtype,
            )
            torch.distributed.all_gather_into_tensor(out, src)
            outs.append(out)
        return tuple(outs)

    def _stage_reduce_scatter(self, tensor: torch.Tensor) -> torch.Tensor:
        src = tensor if tensor.is_contiguous() else tensor.contiguous()
        hook = self.stage_reduce_scatter
        if hook is not None:
            return hook(src)
        from rtp_llm.models_py.distributed import collective_torch
        from rtp_llm.models_py.distributed.rank_layout import Group

        if collective_torch._initialized:
            nvlink_comm = collective_torch.get_nvlink_comm(Group.STAGE)
            nv_out = _nvlink_reduce_scatter(nvlink_comm, src)
            if nv_out is not None:
                return nv_out
            if (self.dp_size > 1 or self.cp_enabled) and src.dtype in (
                torch.bfloat16,
                torch.float16,
            ):
                return collective_torch.reduce_scatter(src.float(), Group.STAGE).to(
                    src.dtype
                )
            return collective_torch.reduce_scatter(src, Group.STAGE)
        world_size = torch.distributed.get_world_size()
        chunk = src.shape[0] // world_size
        out = torch.empty((chunk, *src.shape[1:]), device=src.device, dtype=src.dtype)
        torch.distributed.reduce_scatter_tensor(
            out, src, op=torch.distributed.ReduceOp.SUM
        )
        return out

    def _map_ep_sentinels(self, topk_ids: torch.Tensor) -> torch.Tensor:
        from rtp_llm.models_py.modules.hy4flash.router_kernels import ep_sentinel_map

        ids_in = topk_ids.to(torch.int32) if topk_ids.dtype != torch.int32 else topk_ids
        mapped = ep_sentinel_map(ids_in, self.local_expert_start, self.local_expert_num)
        if mapped is not None:
            return mapped
        local = ids_in - self.local_expert_start
        in_window = (local >= 0) & (local < self.local_expert_num)
        return torch.where(in_window, local, torch.full_like(local, -1))

    def _finish_moe_combine(
        self,
        routed: torch.Tensor,
        shared_out,
        shape: torch.Size,
        *,
        skip_post_norm: bool = False,
        out_2d: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        routed_out = (
            _linear_fp8_or_bf16(
                routed, self.routed_up, self._routed_up_fp8, self._ru_s_raw
            )
            if self.latent
            else routed
        )
        if skip_post_norm or self.combine_norm is None:
            combined = routed_out + shared_out
            if out_2d is not None:
                out_2d.copy_(combined)
                return out_2d.view(*shape)
            return combined.view(*shape)
        if torch.is_tensor(shared_out) and shared_out.shape == routed_out.shape:
            from rtp_llm.models_py.modules.hy4flash.norm_kernels import add_rmsnorm

            return add_rmsnorm(
                routed_out.view(*shape),
                shared_out.view(*shape),
                self.combine_norm,
                self.eps,
            )
        combined = (routed_out + shared_out).view(*shape)
        return hy4_rmsnorm(combined, self.combine_norm, self.eps)

    def _finish_moe_combine_fused(
        self,
        combine_buf: torch.Tensor,
        shape: torch.Size,
        *,
        skip_post_norm: bool = False,
        out_2d: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single K-fused GEMM ``[routed | shared_act] @ [routed_up | shared_w2]^T`` + optional norm."""
        if out_2d is not None:
            combined = torch.mm(
                combine_buf, self._routed_up_shared_w2.t(), out=out_2d
            ).view(*shape)
        else:
            combined = F.linear(combine_buf, self._routed_up_shared_w2).view(*shape)
        if skip_post_norm or self.combine_norm is None:
            return combined
        return hy4_rmsnorm(combined, self.combine_norm, self.eps)

    def _finish_moe_combine_fused_fp8(
        self,
        routed: torch.Tensor,
        shared_act: torch.Tensor,
        shape: torch.Size,
        *,
        skip_post_norm: bool = False,
        out_2d: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fused UE8M0 pair quant ``[routed | shared_act]`` + DeepGEMM FP8 combine GEMM."""
        comb_fp8, comb_s = quant_pair_fp8_ue8m0(routed, shared_act)
        if comb_fp8 is None:
            shared_out = F.linear(shared_act, self.shared_w2)
            return self._finish_moe_combine(
                routed, shared_out, shape, skip_post_norm=skip_post_norm, out_2d=out_2d
            )
        w_fp8, w_s, use_ue8m0 = self._ru_sw2_fp8
        m = int(comb_fp8.shape[0])
        if out_2d is not None:
            if m > 0:
                from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import fp8_gemm_nt

                fp8_gemm_nt(
                    (comb_fp8, comb_s),
                    (w_fp8, w_s),
                    out_2d,
                    disable_ue8m0_cast=not use_ue8m0,
                )
            combined = out_2d.view(*shape)
        else:
            combined = _linear_fp8_prequant(
                comb_fp8, comb_s, self._ru_sw2_fp8, shape[:-1]
            )
        if skip_post_norm or self.combine_norm is None:
            return combined
        return hy4_rmsnorm(combined, self.combine_norm, self.eps)

    def _finish_moe_combine_tail(
        self,
        routed: torch.Tensor,
        shape: torch.Size,
        *,
        skip_post_norm: bool,
        shared_act_fp8: Optional[torch.Tensor] = None,
        combine_buf: Optional[torch.Tensor] = None,
        shared_act: Optional[torch.Tensor] = None,
        shared_out=0.0,
        out_2d: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if shared_act_fp8 is not None:
            return self._finish_moe_combine_fused_fp8(
                routed,
                shared_act_fp8,
                shape,
                skip_post_norm=skip_post_norm,
                out_2d=out_2d,
            )
        if combine_buf is not None:
            return self._finish_moe_combine_fused(
                combine_buf,
                shape,
                skip_post_norm=skip_post_norm,
                out_2d=out_2d,
            )
        if shared_act is not None:
            shared_out = F.linear(shared_act, self.shared_w2)
        return self._finish_moe_combine(
            routed,
            shared_out,
            shape,
            skip_post_norm=skip_post_norm,
            out_2d=out_2d,
        )

    def _run_mega_packed_and_combine(
        self,
        mega_exec,
        x_fp8: torch.Tensor,
        chunk_flat: torch.Tensor,
        chunk_T: int,
        chunk_shape: torch.Size,
        skip_norm: bool,
        out_slice: Optional[torch.Tensor],
        pack_fn,
    ) -> torch.Tensor:
        if self._can_use_ru_sw2(chunk_flat):
            from rtp_llm.models_py.modules.hy4flash.router_kernels import copy_2d

            combine_buf = torch.empty(
                (chunk_T, self.latent + self.inter),
                dtype=chunk_flat.dtype,
                device=chunk_flat.device,
            )
            pack_fn(combine_buf[:, self.latent :])
            routed = mega_exec.forward_prepacked(x_fp8)
            copy_2d(routed, combine_buf[:, : self.latent])
            return self._finish_moe_combine_fused(
                combine_buf,
                chunk_shape,
                skip_post_norm=skip_norm,
                out_2d=out_slice,
            )
        shared_act = pack_fn(None)
        routed = mega_exec.forward_prepacked(x_fp8)
        use_fp8_ru = self._can_use_ru_sw2_fp8(chunk_flat)
        return self._finish_moe_combine_tail(
            routed,
            chunk_shape,
            skip_post_norm=skip_norm,
            shared_act_fp8=shared_act if use_fp8_ru else None,
            shared_act=None if use_fp8_ru else shared_act,
            out_2d=out_slice,
        )

    def _stage_ep_mega_forward(
        self,
        hidden: torch.Tensor,
        *,
        skip_post_norm: bool = False,
        pre_fp8: Optional[tuple] = None,
    ) -> torch.Tensor:
        """SM100/SM103 DeepGEMM ``fp8_fp8_mega_moe`` fused EP dispatch+GEMM+combine path.

        Handles DP8+EP8, CP4+EP4, DP4+EP4 (and 1-rank UT), eliminating ``pad_m``
        padding in decode/sp_verify, supporting ``local_T == 0`` idle ranks and
        heterogeneous cross-rank ``local_T``/``BLOCK_M``, and chunking long
        prefills (``> capacity`` tokens/rank) cleanly over the single shared buffer.
        """
        from rtp_llm.models_py.modules.hy4flash.router_kernels import (
            bf16_mega_gate_sigmoid_supported,
            copy_2d,
            pack_mega_moe_fp8_only,
            route_pack_mega_moe_fp8,
            router_bf16_mega_gate,
            router_bf16_mega_gate_into,
        )

        shape = hidden.shape
        flat = hidden.reshape(-1, shape[-1])
        local_T = int(flat.shape[0])
        latent_dim = self.latent if self.latent else self.dim
        mega_exec = self._mega_executor
        assert mega_exec is not None
        capacity = int(mega_exec._mega_buf.num_max_tokens_per_rank)
        capturing = bool(
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        if capturing:
            if local_T > capacity:
                raise ValueError(
                    f"HY4_MEGA_MOE_CAPACITY: CUDA Graph capture local_T={local_T} "
                    f"exceeds mega_moe_fp8 capacity={capacity}"
                )
            max_T = max(local_T, 1)
        elif self.ep_size == 1:
            max_T = local_T
        else:
            pad_m = _active_stage_ep_pad(local_T)
            if pad_m is None:
                pad_m = _resolve_stage_pad_tokens(
                    local_T,
                    hidden.device,
                    capturing=False,
                    all_reduce_max_fn=self.stage_all_reduce_max,
                )
            max_T = int(pad_m)
        if max_T == 0:
            return hidden.new_empty(shape)

        def _run_chunk(
            chunk_flat: torch.Tensor,
            chunk_shape,
            *,
            skip_norm: bool,
            out_slice: Optional[torch.Tensor] = None,
            chunk_pre_fp8: Optional[tuple] = None,
        ) -> torch.Tensor:
            chunk_T = int(chunk_flat.shape[0])
            if chunk_T == 0:
                mega_exec.forward_prepacked(chunk_flat.new_empty((0, latent_dim)))
                return chunk_flat.new_empty(chunk_shape)
            if self._can_use_rd_sw13_fp8(chunk_flat):
                x_fp8, x_sf, topk_idx, topk_weights = mega_exec.prepacked_input_views(
                    chunk_T
                )
                can_mg = chunk_T >= 512 and bf16_mega_gate_sigmoid_supported()
                use_mg = can_mg and router_bf16_mega_gate_into(
                    chunk_flat,
                    self.gate_w,
                    self.bias,
                    self.topk,
                    self.scale,
                    topk_idx,
                    topk_weights,
                    ep_rank=self.ep_rank,
                )
                logits = None
                ov = (
                    get_overlap_stream_state(chunk_flat.device)
                    if (
                        not can_mg
                        and not use_mg
                        and chunk_flat.is_cuda
                        and torch.version.hip is None
                    )
                    else None
                )
                if ov is not None:
                    main_stream = torch.cuda.current_stream(chunk_flat.device)
                    capturing = torch.cuda.is_current_stream_capturing()
                    ov.fork_event.record(main_stream)
                    try:
                        with torch.cuda.stream(ov.stream):
                            try:
                                ov.stream.wait_event(ov.fork_event)
                                logits = F.linear(chunk_flat, self.gate_w)
                            finally:
                                ov.join_event.record(ov.stream)
                        if not capturing:
                            chunk_flat.record_stream(ov.stream)
                            if logits is not None:
                                logits.record_stream(main_stream)
                        rd_sw13 = self._eval_rd_sw13_fp8(chunk_flat, chunk_pre_fp8)
                    finally:
                        main_stream.wait_event(ov.join_event)
                else:
                    rd_sw13 = self._eval_rd_sw13_fp8(chunk_flat, chunk_pre_fp8)
                if use_mg:
                    shared_act = pack_mega_moe_fp8_only(
                        rd_sw13, x_fp8, x_sf, self.latent, self.inter
                    )
                else:
                    if logits is None:
                        logits = F.linear(chunk_flat, self.gate_w)
                    shared_act = split_route_pack_mega_moe_fp8(
                        logits,
                        rd_sw13,
                        self.bias,
                        x_fp8,
                        x_sf,
                        topk_idx,
                        topk_weights,
                        self.latent,
                        self.inter,
                        self.topk,
                        self.scale,
                    )
                routed = mega_exec.forward_prepacked(x_fp8)
                use_fp8_ru = self._can_use_ru_sw2_fp8(chunk_flat)
                combine_buf = None
                if not use_fp8_ru and self._can_use_ru_sw2(chunk_flat):
                    combine_buf = torch.empty(
                        (chunk_T, self.latent + self.inter),
                        dtype=chunk_flat.dtype,
                        device=chunk_flat.device,
                    )
                    copy_2d(routed, combine_buf[:, : self.latent])
                    copy_2d(shared_act, combine_buf[:, self.latent :])
                return self._finish_moe_combine_tail(
                    routed,
                    chunk_shape,
                    skip_post_norm=skip_norm,
                    shared_act_fp8=shared_act if use_fp8_ru else None,
                    combine_buf=combine_buf,
                    shared_act=(
                        None if (use_fp8_ru or combine_buf is not None) else shared_act
                    ),
                    out_2d=out_slice,
                )
            if (
                chunk_T >= 512
                and self._can_use_rd_sw13(chunk_flat)
                and self.gate_w.dtype == torch.bfloat16
            ):
                x_fp8, x_sf, topk_idx, topk_weights = mega_exec.prepacked_input_views(
                    chunk_T
                )
                if router_bf16_mega_gate_into(
                    chunk_flat,
                    self.gate_w,
                    self.bias,
                    self.topk,
                    self.scale,
                    topk_idx,
                    topk_weights,
                    ep_rank=self.ep_rank,
                ):
                    rd_sw13 = F.linear(chunk_flat, self._routed_down_shared_w13)
                    return self._run_mega_packed_and_combine(
                        mega_exec,
                        x_fp8,
                        chunk_flat,
                        chunk_T,
                        chunk_shape,
                        skip_norm,
                        out_slice,
                        lambda sh_out: pack_mega_moe_fp8_only(
                            rd_sw13,
                            x_fp8,
                            x_sf,
                            self.latent,
                            self.inter,
                            shared_act_out=sh_out,
                        ),
                    )
            if self._can_use_gate_rd_sw13(chunk_flat):
                fused_in = F.linear(chunk_flat, self._gate_rd_sw13)
                x_fp8, x_sf, topk_idx, topk_weights = mega_exec.prepacked_input_views(
                    chunk_T
                )
                return self._run_mega_packed_and_combine(
                    mega_exec,
                    x_fp8,
                    chunk_flat,
                    chunk_T,
                    chunk_shape,
                    skip_norm,
                    out_slice,
                    lambda sh_out: route_pack_mega_moe_fp8(
                        fused_in,
                        self.bias,
                        x_fp8,
                        x_sf,
                        topk_idx,
                        topk_weights,
                        self.expert_num,
                        self.latent,
                        self.inter,
                        self.topk,
                        self.scale,
                        shared_act_out=sh_out,
                    ),
                )
            topk_weights, topk_ids, chunk_flat, _ = self._route_impl(
                chunk_flat, map_ep=False
            )
            latent_in = (
                F.linear(chunk_flat, self.routed_down) if self.latent else chunk_flat
            )
            shared_out = self._shared(chunk_flat) if self.n_shared > 0 else 0.0
            routed = mega_exec.forward(
                latent_in,
                (
                    topk_weights.float()
                    if topk_weights.dtype != torch.float32
                    else topk_weights
                ),
                topk_ids.to(torch.int64) if topk_ids.dtype != torch.int64 else topk_ids,
            )
            return self._finish_moe_combine(
                routed,
                shared_out,
                chunk_shape,
                skip_post_norm=skip_norm,
                out_2d=out_slice,
            )

        if max_T <= capacity:
            return _run_chunk(
                flat, shape, skip_norm=skip_post_norm, chunk_pre_fp8=pre_fp8
            )

        if local_T == 0:
            for _start in range(0, max_T, capacity):
                mega_exec.forward_prepacked(flat.new_empty((0, latent_dim)))
            return hidden.new_empty(shape)

        if self._can_use_rd_sw13_fp8(flat):
            rd_sw13_all = self._eval_rd_sw13_fp8(flat, pre_fp8)
            use_mg_all = False
            topk_idx_all = None
            topk_w_all = None
            logits_all = None
            if (
                local_T >= 512
                and bf16_mega_gate_sigmoid_supported()
                and local_T <= 65536
            ):
                topk_w_all, topk_idx_all = router_bf16_mega_gate(
                    flat,
                    self.gate_w,
                    self.bias,
                    self.topk,
                    self.scale,
                    ep_rank=self.ep_rank,
                    want_i32=False,
                )
                use_mg_all = topk_idx_all is not None and topk_w_all is not None
            if not use_mg_all:
                logits_all = F.linear(flat, self.gate_w)

            use_ru_fp8 = self._can_use_ru_sw2_fp8(flat)
            use_ru_bf16 = (not use_ru_fp8) and self._can_use_ru_sw2(flat)
            combine_buf = None
            if use_ru_bf16:
                combine_buf = torch.empty(
                    (local_T, self.latent + self.inter),
                    dtype=flat.dtype,
                    device=flat.device,
                )
                routed_all = combine_buf[:, : self.latent]
                shared_act_all = combine_buf[:, self.latent :]
            else:
                routed_all = torch.empty(
                    (local_T, latent_dim), dtype=flat.dtype, device=flat.device
                )
                shared_act_all = (
                    torch.empty(
                        (local_T, self.inter), dtype=flat.dtype, device=flat.device
                    )
                    if self.inter > 0
                    else None
                )

            for start in range(0, max_T, capacity):
                ls = min(start, local_T)
                le = min(start + capacity, local_T)
                chunk_T = le - ls
                if chunk_T == 0:
                    mega_exec.forward_prepacked(flat.new_empty((0, latent_dim)))
                    continue
                x_fp8, x_sf, topk_idx, topk_weights = mega_exec.prepacked_input_views(
                    chunk_T
                )
                sh_slice = shared_act_all[ls:le] if shared_act_all is not None else None
                if use_mg_all:
                    copy_2d(topk_idx_all[ls:le], topk_idx)
                    copy_2d(topk_w_all[ls:le], topk_weights)
                    pack_mega_moe_fp8_only(
                        rd_sw13_all[ls:le],
                        x_fp8,
                        x_sf,
                        self.latent,
                        self.inter,
                        shared_act_out=sh_slice,
                    )
                else:
                    split_route_pack_mega_moe_fp8(
                        logits_all[ls:le],
                        rd_sw13_all[ls:le],
                        self.bias,
                        x_fp8,
                        x_sf,
                        topk_idx,
                        topk_weights,
                        self.latent,
                        self.inter,
                        self.topk,
                        self.scale,
                        shared_act_out=sh_slice,
                    )
                routed = mega_exec.forward_prepacked(x_fp8)
                copy_2d(routed, routed_all[ls:le])

            del rd_sw13_all, logits_all, topk_idx_all, topk_w_all

            return self._finish_moe_combine_tail(
                routed_all,
                shape,
                skip_post_norm=skip_post_norm,
                shared_act_fp8=shared_act_all if use_ru_fp8 else None,
                combine_buf=combine_buf if use_ru_bf16 else None,
                shared_out=(
                    F.linear(shared_act_all, self.shared_w2)
                    if (
                        not use_ru_fp8
                        and not use_ru_bf16
                        and shared_act_all is not None
                    )
                    else 0.0
                ),
            )

        out_2d = torch.empty((local_T, self.dim), dtype=flat.dtype, device=flat.device)
        can_slice_pre_fp8 = bool(
            pre_fp8 is not None
            and type(pre_fp8) is tuple
            and len(pre_fp8) == 2
            and torch.is_tensor(pre_fp8[0])
            and torch.is_tensor(pre_fp8[1])
            and int(pre_fp8[0].shape[0]) >= local_T
            and int(pre_fp8[1].shape[0]) >= local_T
            and pre_fp8[0].is_contiguous()
            and pre_fp8[1].stride(0) == 1
        )
        for start in range(0, max_T, capacity):
            ls = min(start, local_T)
            le = min(start + capacity, local_T)
            chunk_pre_fp8 = (
                (pre_fp8[0][ls:le], pre_fp8[1][ls:le])
                if (can_slice_pre_fp8 and le > ls and (ls % 4) == 0)
                else None
            )
            _run_chunk(
                flat[ls:le],
                (le - ls, self.dim),
                skip_norm=True,
                out_slice=out_2d[ls:le] if le > ls else None,
                chunk_pre_fp8=chunk_pre_fp8,
            )
        combined = out_2d.view(*shape)
        if skip_post_norm or self.combine_norm is None:
            return combined
        return hy4_rmsnorm(combined, self.combine_norm, self.eps)

    def _stage_ep_forward(
        self,
        hidden: torch.Tensor,
        *,
        skip_post_norm: bool = False,
        pre_fp8: Optional[tuple] = None,
    ) -> torch.Tensor:
        """DP+EP / CP+EP path: ``mega_moe_fp8`` on SM100/SM103 when available,
        otherwise ``AllGather`` + local experts + ``ReduceScatter`` over
        ``Group.STAGE`` in latent space, zero GPU D2H syncs."""
        if (
            self._mega_executor is not None
            and self.stage_all_gather is None
            and self.stage_reduce_scatter is None
        ):
            return self._stage_ep_mega_forward(
                hidden, skip_post_norm=skip_post_norm, pre_fp8=pre_fp8
            )
        shape = hidden.shape
        flat = hidden.reshape(-1, shape[-1])
        local_T = int(flat.shape[0])
        capturing = bool(
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        pad_m = _active_stage_ep_pad(local_T)
        if pad_m is None or capturing:
            step_pad = _resolve_stage_pad_tokens(
                local_T,
                hidden.device,
                capturing=capturing,
                dp_capture_pad_tokens=self._dp_capture_pad_tokens,
                all_reduce_max_fn=self.stage_all_reduce_max,
            )
            pad_m = max(pad_m or 0, step_pad) if capturing else step_pad
        if pad_m == 0:
            return hidden.new_empty(shape)

        latent_dim = self.latent if self.latent else self.dim
        total_T = self.ep_size * pad_m
        # Collective-safe decision: pad_m, ep_size, dtype, and capture/warmup state
        # are identical across all ranks in Group.STAGE, so all ranks (including
        # idle local_T == 0 ranks) enter the exact same AllGather format.
        use_fp8_ag_fast = (
            self._should_use_fast_masked(total_T)
            and flat.is_cuda
            and flat.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        )
        if use_fp8_ag_fast:
            from rtp_llm.models_py.modules.hy4flash.router_kernels import (
                copy_2d,
                init_empty_stage_ep_send,
                quant_latent_fp8_ue8m0,
                route_split_quant_silu_mul,
                split_quant_silu_mul,
            )

            num_packed = _ceil_div(latent_dim // 128, 4)
            scale_cols_aligned = _ceil_align(num_packed, 4)  # 16B-aligned rows
            combine_buf: Optional[torch.Tensor] = None
            shared_act_fp8: Optional[torch.Tensor] = None
            shared_out = 0.0
            if local_T == 0:
                send_fp8, send_scale4, send_weights, send_ids = (
                    init_empty_stage_ep_send(
                        pad_m, latent_dim, scale_cols_aligned, self.topk, flat.device
                    )
                )
            elif self._can_use_gate_rd_sw13(flat):
                fused_in = F.linear(flat, self._gate_rd_sw13)
                if self._can_use_ru_sw2(flat):
                    combine_buf = torch.empty(
                        (local_T, self.latent + self.inter),
                        dtype=flat.dtype,
                        device=flat.device,
                    )
                    send_weights, send_ids, send_fp8, send_scale4, _ = (
                        route_split_quant_silu_mul(
                            fused_in,
                            self.bias,
                            self.expert_num,
                            self.latent,
                            self.inter,
                            self.topk,
                            self.scale,
                            pad_m=pad_m,
                            row_major_scale_align=4,
                            shared_act_out=combine_buf[:, self.latent :],
                        )
                    )
                else:
                    send_weights, send_ids, send_fp8, send_scale4, shared_act = (
                        route_split_quant_silu_mul(
                            fused_in,
                            self.bias,
                            self.expert_num,
                            self.latent,
                            self.inter,
                            self.topk,
                            self.scale,
                            pad_m=pad_m,
                            row_major_scale_align=4,
                        )
                    )
                    if self._can_use_ru_sw2_fp8(flat):
                        shared_act_fp8 = shared_act
                    else:
                        shared_out = F.linear(shared_act, self.shared_w2)
            else:
                send_weights, send_ids, flat, _ = self._route_impl(
                    hidden, map_ep=False, pad_m=pad_m
                )
                # Eager router fallback (e.g. non-power-of-64 E in toy tests)
                if send_weights.shape[0] < pad_m:
                    w_pad = torch.zeros(
                        (pad_m, self.topk), dtype=torch.float32, device=flat.device
                    )
                    w_pad[:local_T].copy_(send_weights.float())
                    send_weights = w_pad
                    i_pad = torch.full(
                        (pad_m, self.topk), -1, dtype=torch.int32, device=flat.device
                    )
                    i_pad[:local_T].copy_(send_ids.to(torch.int32))
                    send_ids = i_pad
                else:
                    if send_weights.dtype != torch.float32:
                        send_weights = send_weights.float()
                    if not send_weights.is_contiguous():
                        send_weights = send_weights.contiguous()
                    if send_ids.dtype != torch.int32:
                        send_ids = send_ids.to(torch.int32)
                    if not send_ids.is_contiguous():
                        send_ids = send_ids.contiguous()

                if self._can_use_rd_sw13_fp8(flat) or self._can_use_rd_sw13(flat):
                    rd_sw13 = (
                        self._eval_rd_sw13_fp8(flat, pre_fp8)
                        if self._can_use_rd_sw13_fp8(flat)
                        else F.linear(flat, self._routed_down_shared_w13)
                    )
                    if self._can_use_ru_sw2_fp8(flat):
                        send_fp8, send_scale4, shared_act_fp8 = split_quant_silu_mul(
                            rd_sw13,
                            self.latent,
                            self.inter,
                            pad_m=pad_m,
                            row_major_scale_align=4,
                        )
                    elif self._can_use_ru_sw2(flat):
                        combine_buf = torch.empty(
                            (local_T, self.latent + self.inter),
                            dtype=flat.dtype,
                            device=flat.device,
                        )
                        send_fp8, send_scale4, _ = split_quant_silu_mul(
                            rd_sw13,
                            self.latent,
                            self.inter,
                            pad_m=pad_m,
                            row_major_scale_align=4,
                            shared_act_out=combine_buf[:, self.latent :],
                        )
                    else:
                        send_fp8, send_scale4, shared_act = split_quant_silu_mul(
                            rd_sw13,
                            self.latent,
                            self.inter,
                            pad_m=pad_m,
                            row_major_scale_align=4,
                        )
                        shared_out = F.linear(shared_act, self.shared_w2)
                else:
                    latent_in = (
                        F.linear(flat, self.routed_down) if self.latent else flat
                    )
                    send_fp8, send_scale4 = quant_latent_fp8_ue8m0(
                        latent_in, pad_m=pad_m, row_major_scale_align=4
                    )
                    shared_out = self._shared(flat) if self.n_shared > 0 else 0.0

            gathered_u8, gathered_scale4, gathered_weights, gathered_ids = (
                self._stage_all_gather_packed(
                    (
                        send_fp8.view(torch.uint8),
                        send_scale4,
                        send_weights,
                        send_ids,
                    )
                )
            )
            gathered_fp8 = gathered_u8.view(torch.float8_e4m3fn)
            routed_all = self._run_fast_masked_moe(
                gathered_fp8,
                gathered_scale4[:, :num_packed],
                gathered_weights,
                gathered_ids,
                ep_start=self.local_expert_start,
            )
            routed_pad = self._stage_reduce_scatter(routed_all)
            if local_T == 0:
                return hidden.new_empty(shape)
            routed = routed_pad[:local_T]
            if combine_buf is not None:
                copy_2d(routed, combine_buf[:, : self.latent])
            return self._finish_moe_combine_tail(
                routed,
                shape,
                skip_post_norm=skip_post_norm,
                shared_act_fp8=shared_act_fp8,
                combine_buf=combine_buf,
                shared_out=shared_out,
            )

        # Fallback / eager prefill BF16 stage_ep path (preserves contiguous prefill).
        if local_T == 0:
            send_latent = torch.zeros(
                (pad_m, latent_dim), dtype=flat.dtype, device=flat.device
            )
            send_weights = torch.zeros(
                (pad_m, self.topk), dtype=torch.float32, device=flat.device
            )
            send_ids = torch.full(
                (pad_m, self.topk), -1, dtype=torch.int32, device=flat.device
            )
            shared_out = None
        else:
            topk_weights, topk_indices, flat, _ = self._route_impl(hidden, map_ep=False)
            if self._can_use_rd_sw13(flat) and local_T <= 256:
                from rtp_llm.models_py.modules.hy4flash.router_kernels import (
                    silu_and_mul,
                )

                rd_sw13 = F.linear(flat, self._routed_down_shared_w13)
                latent_in = rd_sw13[:, : self.latent].contiguous()
                gate_up = rd_sw13[:, self.latent :]
                shared_out = F.linear(silu_and_mul(gate_up), self.shared_w2)
            else:
                latent_in = F.linear(flat, self.routed_down) if self.latent else flat
                shared_out = self._shared(flat) if self.n_shared > 0 else 0.0

            latent_in_c = (
                latent_in if latent_in.is_contiguous() else latent_in.contiguous()
            )
            weights_c = (
                topk_weights.float()
                if topk_weights.dtype != torch.float32
                else topk_weights
            )
            weights_c = (
                weights_c if weights_c.is_contiguous() else weights_c.contiguous()
            )
            ids_c = (
                topk_indices.to(torch.int32)
                if topk_indices.dtype != torch.int32
                else topk_indices
            )
            ids_c = ids_c if ids_c.is_contiguous() else ids_c.contiguous()
            if local_T < pad_m:
                send_latent = torch.zeros(
                    (pad_m, latent_dim), dtype=latent_in_c.dtype, device=flat.device
                )
                send_latent[:local_T].copy_(latent_in_c)
                send_weights = torch.zeros(
                    (pad_m, self.topk), dtype=torch.float32, device=flat.device
                )
                send_weights[:local_T].copy_(weights_c)
                send_ids = torch.full(
                    (pad_m, self.topk), -1, dtype=torch.int32, device=flat.device
                )
                send_ids[:local_T].copy_(ids_c)
            else:
                send_latent = latent_in_c
                send_weights = weights_c
                send_ids = ids_c

        gathered_latent, gathered_weights, gathered_ids = self._stage_all_gather_packed(
            (send_latent, send_weights, send_ids)
        )
        if self.fused_moe is not None:
            mapped = self._map_ep_sentinels(gathered_ids)
            routed_all = self.fused_moe(
                hidden_states=gathered_latent,
                topk_weights=gathered_weights,
                topk_ids=mapped,
                activation="SiGLU",
            )
        else:
            routed_all = torch.zeros_like(gathered_latent)
            valid = (gathered_ids >= 0) & (gathered_ids < self.expert_num)
            safe_ids = torch.where(
                valid,
                gathered_ids.long(),
                torch.full_like(gathered_ids, self.expert_num, dtype=torch.long),
            )
            onehot = F.one_hot(safe_ids, num_classes=self.expert_num + 1).permute(
                2, 1, 0
            )
            capturing = bool(flat.is_cuda and torch.cuda.is_current_stream_capturing())
            for local in range(self.local_expert_num):
                expert = self.local_expert_start + local
                if capturing:
                    sel_w = (onehot[expert].transpose(0, 1) * gathered_weights).sum(
                        dim=1
                    )
                    out = self._expert(gathered_latent, local)
                    routed_all = routed_all + (out * sel_w.unsqueeze(-1)).to(
                        routed_all.dtype
                    )
                    continue
                hit = onehot[expert].any()
                if not bool(hit):
                    continue
                slot, token_idx = torch.where(onehot[expert])
                weight = gathered_weights[token_idx, slot]
                out = self._expert(gathered_latent[token_idx], local)
                routed_all.index_add_(
                    0, token_idx, (out * weight.unsqueeze(-1)).to(routed_all.dtype)
                )

        routed_pad = self._stage_reduce_scatter(routed_all)
        if local_T == 0:
            return hidden.new_empty(shape)
        routed = routed_pad[:local_T]
        return self._finish_moe_combine(
            routed, shared_out, shape, skip_post_norm=skip_post_norm
        )

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        skip_post_norm: bool = False,
        pre_fp8: Optional[tuple] = None,
    ) -> torch.Tensor:
        """hidden [B, S, C] -> [B, S, C] (combine_output_norm applied unless ``skip_post_norm``)."""
        if self._nvfp4_moe:
            return self._nvfp4_forward(
                hidden, skip_post_norm=skip_post_norm, pre_fp8=pre_fp8
            )
        if self.stage_ep:
            return self._stage_ep_forward(
                hidden, skip_post_norm=skip_post_norm, pre_fp8=pre_fp8
            )
        if (
            self._mega_executor is not None
            and self.stage_all_gather is None
            and self.stage_reduce_scatter is None
        ):
            return self._stage_ep_mega_forward(
                hidden, skip_post_norm=skip_post_norm, pre_fp8=pre_fp8
            )
        shape = hidden.shape
        flat_in = hidden.reshape(-1, shape[-1])
        tokens = int(flat_in.shape[0])

        # SM100/SM103 streamlined masked decode / verify path (TP8+EP8 & EP1).
        if (
            self._should_use_fast_masked(tokens)
            and flat_in.is_cuda
            and flat_in.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        ):
            from rtp_llm.models_py.modules.hy4flash.router_kernels import (
                copy_2d,
                quant_latent_fp8_ue8m0,
                route_split_quant_silu_mul,
                split_quant_silu_mul,
            )

            combine_buf: Optional[torch.Tensor] = None
            shared_act_fp8: Optional[torch.Tensor] = None
            shared_out = 0.0
            if self._can_use_gate_rd_sw13(flat_in):
                fused_in = F.linear(flat_in, self._gate_rd_sw13)
                if self._can_use_ru_sw2(flat_in):
                    combine_buf = torch.empty(
                        (tokens, self.latent + self.inter),
                        dtype=flat_in.dtype,
                        device=flat_in.device,
                    )
                    topk_weights, topk_indices, z_fp8, z_scale, _ = (
                        route_split_quant_silu_mul(
                            fused_in,
                            self.bias,
                            self.expert_num,
                            self.latent,
                            self.inter,
                            self.topk,
                            self.scale,
                            shared_act_out=combine_buf[:, self.latent :],
                        )
                    )
                else:
                    topk_weights, topk_indices, z_fp8, z_scale, shared_act = (
                        route_split_quant_silu_mul(
                            fused_in,
                            self.bias,
                            self.expert_num,
                            self.latent,
                            self.inter,
                            self.topk,
                            self.scale,
                        )
                    )
                    if self._can_use_ru_sw2_fp8(flat_in):
                        shared_act_fp8 = shared_act
                    else:
                        shared_out = F.linear(shared_act, self.shared_w2)
            else:
                topk_weights, topk_indices, flat, _ = self._route_impl(
                    hidden, map_ep=False
                )
                if topk_weights.dtype != torch.float32:
                    topk_weights = topk_weights.float()
                if not topk_weights.is_contiguous():
                    topk_weights = topk_weights.contiguous()
                if topk_indices.dtype != torch.int32:
                    topk_indices = topk_indices.to(torch.int32)
                if not topk_indices.is_contiguous():
                    topk_indices = topk_indices.contiguous()

                if self._can_use_rd_sw13_fp8(flat) or self._can_use_rd_sw13(flat):
                    rd_sw13 = (
                        self._eval_rd_sw13_fp8(flat, pre_fp8)
                        if self._can_use_rd_sw13_fp8(flat)
                        else F.linear(flat, self._routed_down_shared_w13)
                    )
                    if self._can_use_ru_sw2_fp8(flat):
                        z_fp8, z_scale, shared_act_fp8 = split_quant_silu_mul(
                            rd_sw13, self.latent, self.inter
                        )
                    elif self._can_use_ru_sw2(flat):
                        combine_buf = torch.empty(
                            (tokens, self.latent + self.inter),
                            dtype=flat.dtype,
                            device=flat.device,
                        )
                        z_fp8, z_scale, _ = split_quant_silu_mul(
                            rd_sw13,
                            self.latent,
                            self.inter,
                            shared_act_out=combine_buf[:, self.latent :],
                        )
                    else:
                        z_fp8, z_scale, shared_act = split_quant_silu_mul(
                            rd_sw13, self.latent, self.inter
                        )
                        shared_out = F.linear(shared_act, self.shared_w2)
                else:
                    latent_in = (
                        F.linear(flat, self.routed_down) if self.latent else flat
                    )
                    z_fp8, z_scale = quant_latent_fp8_ue8m0(latent_in)
                    shared_out = self._shared(flat) if self.n_shared > 0 else 0.0

            direct_combine_out = (
                combine_buf[:, : self.latent]
                if (combine_buf is not None and self.ep_size == 1)
                else None
            )
            routed = self._run_fast_masked_moe(
                z_fp8,
                z_scale,
                topk_weights,
                topk_indices,
                ep_start=self.local_expert_start,
                out=direct_combine_out,
            )
            if self.ep_size > 1:
                # Full-width MoE with sandwich norm: preserve fused 1-shot NVLink AR+norm.
                fused_normed = self._try_nvlink_ar_residual_norm(
                    routed, shared_out, shape, skip_post_norm
                )
                if fused_normed is not None:
                    return fused_normed
                routed = self._ep_all_reduce(routed)
                if combine_buf is not None:
                    copy_2d(routed, combine_buf[:, : self.latent])
            return self._finish_moe_combine_tail(
                routed,
                shape,
                skip_post_norm=skip_post_norm,
                shared_act_fp8=shared_act_fp8,
                combine_buf=combine_buf,
                shared_out=shared_out,
            )

        want_ep_map = self.fused_moe is not None and self.ep_size > 1
        topk_weights, topk_indices, flat, ep_mapped = self._route_impl(
            hidden, map_ep=want_ep_map
        )
        tokens, _ = flat.shape
        shared_act_fp8_ep = None
        shared_out = 0.0
        if self._can_use_rd_sw13_fp8(flat) and tokens <= 256:
            from rtp_llm.models_py.modules.hy4flash.router_kernels import silu_and_mul

            rd_sw13 = self._eval_rd_sw13_fp8(flat, pre_fp8)
            latent_in = rd_sw13[:, : self.latent]
            if tokens > 1:
                latent_in = latent_in.contiguous()
            gate_up = rd_sw13[:, self.latent :]
            shared_act_ep = silu_and_mul(gate_up)
            if self._can_use_ru_sw2_fp8(flat):
                shared_act_fp8_ep = shared_act_ep
            else:
                shared_out = _linear_fp8_or_bf16(
                    shared_act_ep, self.shared_w2, self._shared_w2_fp8, self._sw2_s_raw
                )
        elif self._can_use_rd_sw13(flat) and tokens <= 256:
            from rtp_llm.models_py.modules.hy4flash.router_kernels import silu_and_mul

            rd_sw13 = F.linear(flat, self._routed_down_shared_w13)
            latent_in = rd_sw13[:, : self.latent]
            if tokens > 1:
                latent_in = latent_in.contiguous()
            gate_up = rd_sw13[:, self.latent :]
            shared_out = F.linear(silu_and_mul(gate_up), self.shared_w2)
        else:
            latent_in = (
                _linear_fp8_or_bf16(
                    flat, self.routed_down, self._routed_down_fp8, self._rd_s_raw
                )
                if self.latent
                else flat
            )
            shared_out = self._shared(flat) if self.n_shared > 0 else 0.0
        if self.fused_moe is not None:
            if self.ep_size > 1:
                mapped = (
                    topk_indices if ep_mapped else self._map_ep_sentinels(topk_indices)
                )
                routed = self.fused_moe(
                    hidden_states=latent_in,
                    topk_weights=topk_weights,
                    topk_ids=mapped,
                    activation="SiGLU",
                )
                # Full-width MoE with sandwich norm: fuse EP AllReduce + shared
                # residual add + RMSNorm into 1-shot NVLink IPC kernel when active.
                fused_normed = self._try_nvlink_ar_residual_norm(
                    routed, shared_out, shape, skip_post_norm
                )
                if fused_normed is not None:
                    return fused_normed
                routed = self._ep_all_reduce(routed)
            else:
                routed = self.fused_moe(
                    hidden_states=latent_in,
                    topk_weights=topk_weights,
                    topk_ids=topk_indices,
                    activation="SiGLU",
                )
        else:
            routed = torch.zeros_like(latent_in)
            onehot = F.one_hot(
                topk_indices.long(), num_classes=self.expert_num + 1
            ).permute(2, 1, 0)
            for local in range(self.local_expert_num):
                expert = self.local_expert_start + local
                hit = onehot[expert].any()
                if not bool(hit):
                    continue
                slot, token_idx = torch.where(onehot[expert])
                weight = topk_weights[token_idx, slot]
                out = self._expert(latent_in[token_idx], local)
                routed.index_add_(
                    0, token_idx, (out * weight.unsqueeze(-1)).to(routed.dtype)
                )
            if self.ep_size > 1:
                routed = self._ep_all_reduce(routed)
        return self._finish_moe_combine_tail(
            routed,
            shape,
            skip_post_norm=skip_post_norm,
            shared_act_fp8=shared_act_fp8_ep,
            shared_out=shared_out,
        )

    def _try_nvlink_ar_residual_norm(
        self,
        routed: torch.Tensor,
        shared_out,
        shape,
        skip_post_norm: bool,
    ) -> Optional[torch.Tensor]:
        if (
            skip_post_norm
            or self.latent
            or self.combine_norm is None
            or not torch.is_tensor(shared_out)
            or shared_out.shape != routed.shape
            or self.tp_all_reduce is not None
            or not routed.is_cuda
            or not self.combine_norm.is_cuda
            or self.combine_norm.dtype != routed.dtype
            or not self.combine_norm.is_contiguous()
        ):
            return None
        from rtp_llm.models_py.distributed.collective_torch import (
            Group,
            all_reduce_residual_rmsnorm,
            get_nvlink_comm,
        )

        nvlink_comm = get_nvlink_comm(Group.TP)
        if (
            nvlink_comm is not None
            and routed.ndim == 2
            and routed.is_contiguous()
            and shared_out.is_contiguous()
            and nvlink_comm.can_all_reduce(routed)
            and routed.numel() * routed.element_size() <= nvlink_comm.ar_slot_bytes
            and (routed.shape[-1] * routed.element_size()) % 16 == 0
        ):
            normed, _ = all_reduce_residual_rmsnorm(
                routed,
                shared_out,
                self.combine_norm,
                self.eps,
                Group.TP,
            )
            return normed.view(*shape)
        return None

    def _ep_all_reduce(self, routed: torch.Tensor) -> torch.Tensor:
        """Complete the routed partial sum across the EP rank set."""
        reducer = self.tp_all_reduce
        if reducer is not None:
            return reducer(routed)
        from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce

        return all_reduce(routed, Group.TP, inplace=True)

    def __call__(
        self,
        hidden,
        *,
        skip_post_norm: bool = False,
        pre_fp8: Optional[tuple] = None,
    ):
        return self.forward(hidden, skip_post_norm=skip_post_norm, pre_fp8=pre_fp8)
