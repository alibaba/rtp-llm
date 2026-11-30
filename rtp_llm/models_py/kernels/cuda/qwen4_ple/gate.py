# SPDX-License-Identifier: Apache-2.0
"""PLE gate consumer, following vLLM's fused gate with RTP rounding boundaries.

Reference: vLLM models/qwen4_exp/nvidia/ops/ple.py, _ple_gate_kernel.
Projection quantization and page ownership stay with the caller.
"""

import math

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.utils.device_capability import (
    cached_device_capability,
    sm90_pdl_enabled,
)


def _sm_supported(device: torch.device) -> bool:
    """SM90 (compute capability major 9) or the original SM120 (12, 0)."""
    cap = cached_device_capability(device)
    return cap is not None and (cap[0] == 9 or cap == (12, 0))


@triton.jit
def _gate_branch(
    Key,
    Value,
    Hidden,
    GK,
    GQ,
    GC,
    KS,
    VS,
    row,
    col,
    hc_col,
    valid,
    H: tl.constexpr,
    EPS: tl.constexpr,
    KEY_STRIDE: tl.constexpr,
    VALUE_STRIDE: tl.constexpr,
    HIDDEN_STRIDE: tl.constexpr,
    PROJECTED_FP32: tl.constexpr = False,
    PAGE: tl.constexpr = 128,
    PDL: tl.constexpr = False,
):
    q = tl.load(Hidden + row * HIDDEN_STRIDE + hc_col, valid, other=0).to(tl.float32)
    gk = tl.load(GK + hc_col, valid, other=0).to(tl.float32)
    gq = tl.load(GQ + hc_col, valid, other=0).to(tl.float32)
    gc = tl.load(GC + hc_col, valid, other=0).to(tl.float32)
    qn = (q * tl.rsqrt(tl.sum(q * q, 0) / H + EPS) * (1 + gq)).to(tl.bfloat16)
    if PDL:
        tl.extra.cuda.gdc_wait()
    k = tl.load(Key + row * KEY_STRIDE + hc_col, valid, other=0).to(tl.float32)
    if PROJECTED_FP32:
        k = (k * tl.load(KS + row // PAGE)).to(tl.bfloat16).to(tl.float32)
    kn = (k * tl.rsqrt(tl.sum(k * k, 0) / H + EPS) * (1 + gk)).to(tl.bfloat16)
    product = (kn.to(tl.float32) * qn.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    dot = tl.sum(product, 0).to(tl.bfloat16).to(tl.float32)
    agreement = (dot / tl.sqrt(float(H))).to(tl.bfloat16).to(tl.float32)
    # clamp_min is a BF16 operation in the reference, before BF16 sqrt.
    floor = tl.full((), 1e-6, tl.bfloat16).to(tl.float32)
    magnitude = (
        tl.sqrt(tl.maximum(tl.abs(agreement), floor)).to(tl.bfloat16).to(tl.float32)
    )
    sign = tl.where(agreement > 0, 1.0, tl.where(agreement < 0, -1.0, 0.0))
    signed = (magnitude * sign).to(tl.bfloat16).to(tl.float32)
    gate = tl.sigmoid(signed).to(tl.bfloat16).to(tl.float32)
    value = tl.load(Value + row * VALUE_STRIDE + col, valid, other=0).to(tl.float32)
    if PROJECTED_FP32:
        value = (value * tl.load(VS + row // PAGE)).to(tl.bfloat16).to(tl.float32)
    gated = (gate * value).to(tl.bfloat16)
    f = gated.to(tl.float32)
    normed = f * tl.rsqrt(tl.sum(f * f, 0) / H + EPS) * (1 + gc)
    return gated, normed.to(tl.bfloat16)


@triton.jit
def _ple_gate(
    Key,
    Value,
    Hidden,
    GK,
    GQ,
    GC,
    Gated,
    Normed,
    KS,
    VS,
    StateReads,
    StateWrites,
    StateWriteMode,
    DECODE_BATCH: tl.constexpr,
    DECODE_TILE: tl.constexpr,
    WIDTH: tl.constexpr,
    H: tl.constexpr,
    EPS: tl.constexpr,
    KEY_STRIDE: tl.constexpr,
    VALUE_STRIDE: tl.constexpr,
    HIDDEN_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    PROJECTED_FP32: tl.constexpr = False,
    PAGE: tl.constexpr = 128,
    PDL: tl.constexpr = False,
):
    # The row offset can exceed int32 for long prefill sequences.
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    valid = col < H
    branch = tl.program_id(1)
    hc_col = branch * H + col
    if DECODE_BATCH:
        if branch == 0:
            slots = tl.arange(0, DECODE_TILE)
            target = tl.load(StateWrites + row).to(tl.int32)
            live = slots < DECODE_BATCH
            reads = tl.load(StateReads + slots, live, other=-1).to(tl.int32)
            writes = tl.load(StateWrites + slots, live, other=-1).to(tl.int32)
            aliased = tl.max(((slots != row) & (reads == target)).to(tl.int32), 0)
            superseded = tl.max(((slots > row) & (writes == target)).to(tl.int32), 0)
            # Block zero belongs to the allocator, never to a padding request.
            # A direct write cannot clobber any peer's read, even if that peer
            # stages its write. Only the last request targeting a page writes it.
            mode = tl.where(
                (target <= 0) | (superseded != 0), 0, tl.where(aliased != 0, 2, 1)
            )
            tl.store(StateWriteMode + row, mode)
    gated, normed = _gate_branch(
        Key, Value, Hidden, GK, GQ, GC, KS, VS, row, col, hc_col, valid,
        H, EPS, KEY_STRIDE, VALUE_STRIDE, HIDDEN_STRIDE, PROJECTED_FP32, PAGE, PDL,
    )
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(Gated + row * WIDTH + hc_col, gated, valid)
    tl.store(Normed + row * WIDTH + hc_col, normed, valid)


def try_ple_gate(
    key,
    value,
    hidden,
    norm_key,
    norm_query,
    norm_conv,
    eps,
    projection_scales=None,
    *,
    page_size=128,
    decode_pages=None,
):
    projected = projection_scales is not None
    if projected and not (
        type(page_size) is int
        and page_size > 0
        and page_size % 64 == 0
        and hidden.shape[0] == 1
        and len(projection_scales) == 2
        and all(
            s.shape == (triton.cdiv(hidden.shape[1], page_size),)
            and s.device == hidden.device
            and s.dtype == torch.float32
            and s.is_contiguous()
            for s in projection_scales
        )
    ):
        return None
    if not (
        hidden.is_cuda
        and torch.version.hip is None
        and _sm_supported(hidden.device)
        and hidden.ndim == 3
        and (
            hidden.shape[0] == 1
            or hidden.shape[1] == 1
            or all(x.is_contiguous() for x in (key, value, hidden))
        )
        and hidden.dtype == torch.bfloat16
        and key.dtype == value.dtype == (torch.float32 if projected else torch.bfloat16)
        and hidden.shape[-1] == key.shape[-1] == 10240
        and value.shape[-1] == 2560
        and key.shape[:-1] == value.shape[:-1] == hidden.shape[:-1]
        and all(x.device == hidden.device and x.stride(-1) == 1 for x in (key, value))
        and hidden.stride(-1) == 1
        and all(
            g.shape == (10240,)
            and g.device == hidden.device
            and g.dtype == torch.bfloat16
            and g.is_contiguous()
            for g in (norm_key, norm_query, norm_conv)
        )
        and math.isfinite(eps)
        and eps >= 0
        and not any(
            x.requires_grad
            for x in (key, value, hidden, norm_key, norm_query, norm_conv)
        )
    ):
        return None
    gated = torch.empty(hidden.shape, device=hidden.device, dtype=hidden.dtype)
    normed = torch.empty_like(gated)
    if hidden.shape[1]:
        decode_batch = hidden.shape[0] if decode_pages is not None else 0
        pdl = sm90_pdl_enabled(hidden.device)
        # S=1 projection views may have the packed K/V row stride.
        row_dim = 0 if hidden.shape[1] == 1 else 1
        _ple_gate[(hidden.shape[0] * hidden.shape[1], 4)](
            key,
            value,
            hidden,
            norm_key,
            norm_query,
            norm_conv,
            gated,
            normed,
            *(projection_scales if projected else (None, None)),
            *(decode_pages if decode_pages is not None else (None,) * 3),
            DECODE_BATCH=decode_batch,
            DECODE_TILE=triton.next_power_of_2(decode_batch) if decode_batch else 0,
            WIDTH=10240,
            H=2560,
            EPS=eps,
            KEY_STRIDE=key.stride(row_dim),
            VALUE_STRIDE=value.stride(row_dim),
            HIDDEN_STRIDE=hidden.stride(row_dim),
            BLOCK=4096,
            num_warps=4,
            PROJECTED_FP32=projected,
            PAGE=page_size,
            PDL=pdl,
            launch_pdl=pdl,
        )
    return gated, normed
