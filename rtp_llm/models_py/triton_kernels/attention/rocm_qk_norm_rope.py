"""Single-token Q/K RMSNorm, base RoPE, and packed BF16 cache writes for gfx942."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _qk_norm_rope_cache_kernel(
    qkv,
    q_weight,
    k_weight,
    cos,
    sin,
    padding,
    lengths,
    positions,
    table,
    q,
    cache,
    eps: tl.constexpr,
    table_stride: tl.constexpr,
    cache_stride: tl.constexpr,
    max_query: tl.constexpr,
    PREFILL: tl.constexpr,
    ROWS: tl.constexpr,
):
    head = tl.program_id(0)
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    dim = tl.arange(0, 64)
    pair = tl.arange(0, 32)
    offset = rows[:, None] * 4096 + head * 128 + dim[None, :]
    lower = tl.load(qkv + offset).to(tl.float32)
    upper = tl.load(qkv + offset + 64).to(tl.float32)

    # The native wave reduces adjacent pairs and then uses XOR distances
    # 32, 16, 8, 4, 2, 1. The first exchange is local when both RoPE
    # halves are loaded together. Keep its association for BF16 rounding.
    a, b = tl.split(tl.reshape(lower, (ROWS, 32, 2)))
    c, d = tl.split(tl.reshape(upper, (ROWS, 32, 2)))
    sum_sq = (a * a + b * b) + (c * c + d * d)
    for k in tl.static_range(5):
        partner = tl.broadcast_to((pair ^ (16 >> k))[None, :], (ROWS, 32))
        sum_sq += tl.gather(sum_sq, partner, axis=1)
    scale = tl.rsqrt(sum_sq * (1.0 / 128) + eps)
    scale = tl.reshape(tl.join(scale, scale), (ROWS, 64))
    if head < 16:
        lower_weight = tl.load(q_weight + dim)
        upper_weight = tl.load(q_weight + dim + 64)
    else:
        lower_weight = tl.load(k_weight + dim)
        upper_weight = tl.load(k_weight + dim + 64)
    lower = (lower * scale * lower_weight[None, :]).to(tl.bfloat16).to(tl.float32)
    upper = (upper * scale * upper_weight[None, :]).to(tl.bfloat16).to(tl.float32)

    padded = rows
    if padding is not None:
        padded += tl.load(padding + rows)
    if PREFILL:
        batch = padded // max_query
        slot_position = padded % max_query
        position = slot_position
        q_row = rows
    else:
        batch = padded
        slot_position = tl.load(lengths + batch)
        position = tl.load(positions + rows)
        position = tl.where(position > 0, position, slot_position)
        q_row = batch

    coeff = position[:, None] * 64 + dim[None, :]
    cosine, sine = tl.load(cos + coeff), tl.load(sin + coeff)
    rotated_lower = tl.fma(lower, cosine, upper * (-sine))
    if PREFILL:
        rotated_upper = tl.fma(upper, cosine, lower * sine)
    else:
        rotated_upper = tl.fma(lower, sine, upper * cosine)
    if head < 16:
        out = q + q_row[:, None] * 2048 + head * 128 + dim[None, :]
        tl.store(out, rotated_lower)
        tl.store(out + 64, rotated_upper)
    else:
        page = tl.load(table + batch * table_stride + slot_position // 16).to(tl.int64)
        slot = slot_position % 16
        base = cache + page[:, None] * cache_stride + (head - 16) * 2048
        k_offset = (dim[None, :] // 8) * 128 + slot[:, None] * 8 + dim[None, :] % 8
        tl.store(base + k_offset, rotated_lower)
        tl.store(base + k_offset + 8 * 128, rotated_upper)
        v_offset = (
            16384 + (slot[:, None] // 8) * 1024 + dim[None, :] * 8 + slot[:, None] % 8
        )
        tl.store(base + v_offset, tl.load(qkv + offset + 1024))
        tl.store(base + v_offset + 64 * 8, tl.load(qkv + offset + 1024 + 64))


def prefill_rope_coefficients(max_query, base, device):
    # Match V3's powf(base, -d/64) and double sincos of the FP32 angle.
    dim = torch.arange(64, device=device, dtype=torch.float32)
    frequency = torch.pow(base, -dim / 64)
    angle = torch.outer(
        torch.arange(max_query, device=device, dtype=torch.float32), frequency
    ).double()
    return angle.cos().float(), angle.sin().float()


def _launch_qk_norm_rope_cache(
    qkv, norm, cos, sin, padding, lengths, positions, table, cache
):
    rows = qkv.size(0)
    q = torch.empty((rows, 16, 128), device=qkv.device, dtype=qkv.dtype)
    rows_per_wave = 4 if rows % 4 == 0 else 1
    if lengths is None and rows % 8 == 0:
        rows_per_wave = 8
    _qk_norm_rope_cache_kernel[(24, rows // rows_per_wave)](
        qkv,
        norm.q_weight,
        norm.k_weight,
        cos,
        sin,
        padding,
        lengths,
        positions,
        table,
        q,
        cache,
        norm.eps,
        table.stride(0),
        cache.stride(0),
        cos.size(0),
        lengths is None,
        rows_per_wave,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return q


def prefill_qk_norm_rope_cache(qkv, norm, coefficients, padding, table, cache):
    return _launch_qk_norm_rope_cache(
        qkv, norm, *coefficients, padding, None, None, table, cache
    )


@lru_cache(maxsize=1)
def decode_rope_coefficients(native_cache):
    # Native RoPE stores interleaved FP32 (cos, sin) pairs. Split once so a
    # wave reads contiguous coefficients for each half of every head.
    cos, sin = native_cache.view(native_cache.size(0), 64, 2).unbind(-1)
    return cos.contiguous(), sin.contiguous()


def qk_norm_rope_cache(qkv, norm, coefficients, inputs, table, cache):
    positions = inputs.combo_position_ids
    if positions is None or not positions.numel():
        positions = inputs.sequence_lengths
    padding = inputs.padding_offset
    if padding is not None and not padding.numel():
        padding = None
    return _launch_qk_norm_rope_cache(
        qkv,
        norm,
        *coefficients,
        padding,
        inputs.sequence_lengths,
        positions,
        table,
        cache,
    )
