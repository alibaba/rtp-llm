# SPDX-License-Identifier: Apache-2.0
"""Low-token MoE decode options, in-kernel top-k, and CPU-JAX twin (U-M6)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping, Optional

MOE_DECODE_LOWTOK_OPTS_ENV = "TPU_MOE_DECODE_LOWTOK_OPTS"
MOE_LOWTOK_DEFAULT_MAX_TOKENS = 128

_ROW_TILE = 8
_LEGACY_ROW_TILE = 16
_LANE = 128
_NEG = -3.0e38
_VMEM_FRACTION = 0.75
_LEGACY_VMEM_FRACTION = 1.0
_VMEM_MARGIN = 1.50
_FP8_MAX = 448.0

__all__ = [
    "LowtokDecodeOpts", "MOE_DECODE_LOWTOK_OPTS_ENV", "MOE_LOWTOK_DEFAULT_MAX_TOKENS",
    "_LANE", "_NEG", "_ROW_TILE", "_VMEM_FRACTION", "_VMEM_MARGIN",
    "align_rows", "fused_moe_decode_cpu_twin", "lowtok_opts_enabled", "lowtok_vmem_budget",
    "resolve_lowtok_opts", "resolve_w13_parts", "ring_units_for_w13_parts", "select_topk_table", "vmem_budget_limit",
]


def _check_int(val: Any, name: str) -> int:
    if type(val) is not int:
        raise ValueError(f"{name} must be an integer, got {val!r}")
    return val


def _check_fraction(val: Any, name: str = "vmem_fraction") -> float:
    if type(val) not in (int, float):
        raise ValueError(f"{name} must be a float in (0, 1], got {val!r}")
    f = float(val)
    if not (0.0 < f <= 1.0):
        raise ValueError(f"{name} must be in (0, 1], got {val!r}")
    return f


def lowtok_opts_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    """Parse ``TPU_MOE_DECODE_LOWTOK_OPTS`` (absent / empty / 0-family = False)."""
    raw = (os.environ if env is None else env).get(MOE_DECODE_LOWTOK_OPTS_ENV, "")
    if raw is None:
        return False
    norm = str(raw).strip().lower()
    if norm in ("", "0", "false", "no", "off"):
        return False
    if norm in ("1", "true", "yes", "on"):
        return True
    raise ValueError(f"{MOE_DECODE_LOWTOK_OPTS_ENV} accepts only 0/false/off or 1/true/on, got {raw!r}")


@dataclass(frozen=True)
class LowtokDecodeOpts:
    """Resolved low-token decode knob bundle (OFF = legacy defaults)."""
    enabled: bool = False
    row_tile: int = _LEGACY_ROW_TILE
    vmem_fraction: float = _LEGACY_VMEM_FRACTION
    use_w13_parts_ring: bool = False
    in_kernel_topk: bool = False


def resolve_lowtok_opts(
    *, enabled: Optional[bool] = None, row_tile: Optional[int] = None,
    vmem_fraction: Optional[float] = None, use_w13_parts_ring: Optional[bool] = None,
    in_kernel_topk: bool = False, env: Optional[Mapping[str, str]] = None,
) -> LowtokDecodeOpts:
    """Resolve lowtok decode options from env + explicit overrides."""
    on = lowtok_opts_enabled(env=env) if enabled is None else bool(enabled)
    rt = (_ROW_TILE if on else _LEGACY_ROW_TILE) if row_tile is None else _check_int(row_tile, "row_tile")
    if rt not in (_ROW_TILE, _LEGACY_ROW_TILE):
        raise ValueError(f"row_tile must be 8 or 16, got {rt}")
    vf = (_VMEM_FRACTION if on else _LEGACY_VMEM_FRACTION) if vmem_fraction is None else _check_fraction(vmem_fraction)
    ring = on if use_w13_parts_ring is None else bool(use_w13_parts_ring)
    return LowtokDecodeOpts(enabled=on, row_tile=rt, vmem_fraction=vf, use_w13_parts_ring=ring, in_kernel_topk=bool(in_kernel_topk))


def align_rows(tokens: int, row_tile: int = _ROW_TILE) -> int:
    """Pad `tokens` up to `row_tile` (8 under lowtok opts, 16 legacy)."""
    t, rt = _check_int(tokens, "tokens"), _check_int(row_tile, "row_tile")
    if t < 1:
        raise ValueError(f"tokens must be >= 1, got {t}")
    if rt not in (_ROW_TILE, _LEGACY_ROW_TILE):
        raise ValueError(f"row_tile must be 8 or 16, got {rt}")
    return t + (-t) % rt


def resolve_w13_parts(inter: int, w13_parts: Optional[int] = None) -> int:
    """Choose or validate `w13_parts` for the 3-unit (gate, up, w2) ring."""
    i = _check_int(inter, "inter")
    if i <= 0 or i % _LANE:
        raise ValueError(f"inter={i} must be a positive multiple of {_LANE}")
    if w13_parts is None:
        return 2 if (i // 2) % _LANE == 0 else 1
    parts = _check_int(w13_parts, "w13_parts")
    if parts < 1:
        raise ValueError(f"w13_parts must be >= 1, got {parts}")
    if parts not in (1, 2) and i % (parts * _LANE):
        raise ValueError(f"w13_parts={parts} must divide inter={i} in {_LANE}-lane blocks")
    return parts


def ring_units_for_w13_parts(w13_parts: int) -> int:
    """Ring units per active expert: `w13_parts` gate/up units + 1 `w2` unit."""
    p = _check_int(w13_parts, "w13_parts")
    if p < 1:
        raise ValueError(f"w13_parts must be >= 1, got {p}")
    return p + 1


def vmem_budget_limit(
    *, vmem_fraction: float = _VMEM_FRACTION, info: Any = None, vmem_capacity_bytes: Optional[int] = None
) -> int:
    """Chip VMEM budget after applying `vmem_fraction` (default 0.75)."""
    frac = _check_fraction(vmem_fraction)
    if vmem_capacity_bytes is not None:
        cap = _check_int(vmem_capacity_bytes, "vmem_capacity_bytes")
    elif info is not None:
        cap = int(info.vmem_capacity_bytes)
    else:
        from jax.experimental.pallas import tpu as pltpu

        cap = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    if cap <= 0:
        raise ValueError(f"vmem_capacity_bytes must be > 0, got {cap}")
    return int(cap * frac)


def lowtok_vmem_budget(
    rows: int, hidden: int, inter: int, w13_parts: int, lanes: int, *,
    vmem_fraction: float = _VMEM_FRACTION, vmem_margin: float = _VMEM_MARGIN,
    info: Any = None, vmem_capacity_bytes: Optional[int] = None,
) -> int:
    """Ported ``moe_lowtok._vmem_budget``: declared VMEM * margin, capped at fraction."""
    r, h, i = _check_int(rows, "rows"), _check_int(hidden, "hidden"), _check_int(inter, "inter")
    parts, ln = resolve_w13_parts(i, w13_parts), _check_int(lanes, "lanes")
    h_acc_cols = i if parts == 2 else 2 * i
    weights = parts * (h * 2 * (i // parts)) + i * h
    scales = parts * 4 * (2 * (i // parts)) + 4 * h
    accumulators = r * 4 * (h_acc_cols + h)
    operands = r * 2 * h * 2 + r * 4 * ln + 4 * ln * 8 + 2 * ln * ln
    need = int((weights + scales + accumulators + operands) * float(vmem_margin))
    cap = vmem_budget_limit(vmem_fraction=vmem_fraction, info=info, vmem_capacity_bytes=vmem_capacity_bytes)
    return min(need, cap)


def select_topk_table(scores: Any, topk: int, *, from_logits: bool = True) -> Any:
    """In-kernel / JAX router top-k table `[rows, lanes]` (ported from `moe_lowtok`)."""
    import jax
    import jax.numpy as jnp

    k = _check_int(topk, "topk")
    if scores.ndim != 2 or k <= 0 or k > scores.shape[1]:
        raise ValueError(f"Invalid topk={k} for scores shape {scores.shape}")
    lane = jax.lax.broadcasted_iota(jnp.int32, scores.shape, 1)
    scores_f32 = scores.astype(jnp.float32) if from_logits else scores
    x0 = jnp.where(scores_f32 > _NEG, scores_f32, _NEG)
    x = x0
    masked = jnp.finfo(jnp.float32).min
    wsum = jnp.zeros((x.shape[0], 1), jnp.float32)
    m0 = None
    small = x.shape[0] <= 64
    for r in range(k):
        if small:
            idx = jnp.argmax(x, axis=1).astype(jnp.int32)[:, None]
            m = jnp.max(x, axis=1, keepdims=True)
        else:
            m = jnp.max(x, axis=1, keepdims=True)
            idx = jnp.min(jnp.where(x == m, lane, x.shape[1] - 1), axis=1, keepdims=True)
        if from_logits:
            if r == 0:
                m0 = m
            wsum = wsum + jnp.where(m > _NEG, jnp.exp(m - m0), 0.0)
        else:
            wsum = wsum + m
        x = jnp.where(lane == idx, masked, x)
    num = jnp.exp(x0 - m0) if from_logits else x0
    safe_wsum = jnp.where(wsum > 0, wsum, 1.0)
    wt = jnp.where((x == masked) & (wsum > 0), num / safe_wsum, 0.0)
    return wt.astype(jnp.bfloat16).astype(jnp.float32)


def _pad_route_logits(logits: Any, pad_rows: int, rlanes: int, jnp: Any) -> Any:
    rdtype = logits.dtype if logits.dtype in (jnp.bfloat16, jnp.float32) else jnp.float32
    pval = jnp.asarray(-jnp.inf if rdtype == jnp.bfloat16 else _NEG, dtype=rdtype)
    return jnp.pad(logits.astype(rdtype), ((0, pad_rows), (0, rlanes - logits.shape[1])), constant_values=pval)


def _coeff_from_topk(
    topk_ids: Any, topk_weights: Any, experts: int, expert_start: Any, routed_scale: float, w_dtype: Any, jnp: Any
) -> Any:
    ids = topk_ids if expert_start is None else (topk_ids - expert_start)
    wts = jnp.asarray(topk_weights, w_dtype).astype(jnp.float32)
    if routed_scale != 1.0:
        wts = wts * jnp.float32(routed_scale)
    e_ids = jnp.arange(experts, dtype=jnp.int32)[None, :]
    coeff = jnp.zeros((ids.shape[0], experts), jnp.float32)
    for r in range(int(ids.shape[1])):
        coeff = coeff + (ids[:, r : r + 1] == e_ids).astype(jnp.float32) * wts[:, r : r + 1]
    return coeff


def fused_moe_decode_cpu_twin(
    hidden: Any, w1: Any, w2: Any, w1_scale: Any, w2_scale: Any,
    shared_w1: Any, shared_w1_scale: Any, shared_w2: Any, shared_w2_scale: Any,
    shared_gate_weight: Any, topk_weights: Any = None, topk_ids: Any = None, *,
    routed_scale: float = 1.0, expert_start: int = 0, i_block: Optional[int] = None,
    n_chunk: int = 512, q_block: int = 512, router_logits: Any = None, topk: Optional[int] = None,
) -> Any:
    """Exact JAX W8A8 numerical twin of `fused_moe_decode` / `fused_moe_decode_lowtok`."""
    import jax
    import jax.numpy as jnp

    x_bf16 = jnp.asarray(hidden, jnp.bfloat16)
    tokens, h = x_bf16.shape
    experts, inter, _ = w2.shape
    weight_dtype = w1.dtype
    qmax = float(jnp.finfo(weight_dtype).max)

    def _quant_blocks(mat, blk_sz):
        out = []
        for k in range(0, mat.shape[1], blk_sz):
            b = mat[:, k : k + blk_sz].astype(jnp.float32)
            s = jnp.max(jnp.abs(b), axis=1, keepdims=True) / qmax
            out.append(((b * jnp.where(s == 0, 0.0, 1.0 / s)).astype(weight_dtype), s))
        return out

    x_blocks = _quant_blocks(x_bf16, q_block)

    def _mm_blocks(blocks, w_mat, blk_sz):
        acc_m = None
        for idx, (bq, bs) in enumerate(blocks):
            p = jnp.matmul(bq, w_mat[idx * blk_sz : (idx + 1) * blk_sz, :], preferred_element_type=jnp.float32) * bs
            acc_m = p if acc_m is None else acc_m + p
        return acc_m

    def _accum_expert(acc_out, gu, coeff_col, s1_row, w2_mat, s2_row):
        width = gu.shape[1] // 2
        gu = gu * s1_row
        mid = jnp.where(coeff_col != 0, jax.nn.silu(gu[:, :width]) * gu[:, width:] * coeff_col, 0.0)
        qa = min(q_block, width)
        m_blocks = _quant_blocks(mid, qa)
        cols = [
            _mm_blocks(m_blocks, w2_mat[:, n : n + n_chunk], qa) * s2_row[:, n : n + n_chunk]
            for n in range(0, h, n_chunk)
        ]
        return acc_out + jnp.concatenate(cols, axis=1)

    if router_logits is not None:
        if topk is None:
            raise ValueError("topk required with router_logits")
        eg = router_logits.shape[1]
        rl = jnp.pad(jnp.asarray(router_logits, jnp.float32), ((0, 0), (0, (-eg) % _LANE)), constant_values=_NEG)
        coeff = select_topk_table(rl, topk, from_logits=True)[:, int(expert_start) : int(expert_start) + experts]
        if routed_scale != 1.0:
            coeff = coeff * jnp.float32(routed_scale)
    else:
        coeff = _coeff_from_topk(
            jnp.asarray(topk_ids, jnp.int32), topk_weights, experts, int(expert_start), routed_scale, x_bf16.dtype, jnp
        )

    acc = jnp.zeros((tokens, h), jnp.float32)
    sg = (
        jnp.ones((tokens, 1), jnp.float32)
        if shared_gate_weight is None
        else jax.nn.sigmoid(jnp.dot(x_bf16, jnp.asarray(shared_gate_weight, x_bf16.dtype), preferred_element_type=jnp.float32))
    )
    acc = _accum_expert(acc, _mm_blocks(x_blocks, shared_w1, q_block), sg, shared_w1_scale.reshape(1, -1), shared_w2, shared_w2_scale.reshape(1, -1))
    active = jnp.any(coeff != 0, axis=0)
    ib = inter if i_block is None else int(i_block)
    for e in range(experts):
        if not bool(active[e]):
            continue
        c_col = coeff[:, e : e + 1]
        for b0 in range(0, inter, ib):
            w1_blk = jnp.concatenate([w1[e, :, b0 : b0 + ib], w1[e, :, inter + b0 : inter + b0 + ib]], axis=1)
            s1_blk = jnp.concatenate([w1_scale[e, 0, :, b0 : b0 + ib], w1_scale[e, 0, :, inter + b0 : inter + b0 + ib]], axis=1)
            acc = _accum_expert(acc, _mm_blocks(x_blocks, w1_blk, q_block), c_col, s1_blk, w2[e, b0 : b0 + ib, :], w2_scale[e, 0])
    return acc.astype(x_bf16.dtype)
