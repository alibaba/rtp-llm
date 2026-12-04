# SPDX-License-Identifier: Apache-2.0
"""Weight-slot / VMEM planners for the low-token MoE decode family (U-M6)."""

from __future__ import annotations

from typing import Any, NamedTuple, Optional, Tuple

from rtp_llm.tpu.worker.kernels.moe_decode.lowtok_opts import (
    _LANE, _LEGACY_ROW_TILE, _VMEM_FRACTION,
    _check_fraction, _check_int, align_rows, resolve_w13_parts, vmem_budget_limit,
)

MAX_WEIGHT_PREFETCH_DISTANCE = 2
_I_BLOCKS = (1024, 512, 256, 128)
_VMEM_RESERVE = 8 << 20
_DTYPE_BYTES = {
    "float4_e2m1fn": 1, "int8": 1, "uint8": 1, "float8_e4m3fn": 1, "float8_e5m2": 1, "float8_e8m0fnu": 1,
    "float16": 2, "bfloat16": 2, "int16": 2, "uint16": 2,
    "float32": 4, "int32": 4, "uint32": 4, "float64": 8, "int64": 8, "uint64": 8,
}

__all__ = [
    "MAX_WEIGHT_PREFETCH_DISTANCE", "WeightSlots", "fit_weight_slots",
    "nbuf_for", "plan_lowtok_decode_ring", "shared_tile_width",
]


def shared_tile_width(shared_inter: int, *, target: int = 256) -> int:
    """Choose shared-expert tile width along ``i_s`` dividing ``shared_inter`` in ``_LANE`` blocks."""
    s = _check_int(shared_inter, "shared_inter")
    if s <= 0:
        raise ValueError(f"shared_inter must be > 0, got {s}")
    if s <= target or (s % _LANE) != 0:
        return s
    for cand in (target, _LANE):
        if s % cand == 0:
            return cand
    return s


def _shared_vmem_bytes(h: int, i_s: int, wt: int, shared_i_block: Optional[int] = None) -> int:
    w_s = shared_tile_width(i_s) if shared_i_block is None else _check_int(shared_i_block, "shared_i_block")
    if w_s <= 0 or (i_s % w_s) != 0 or (w_s < i_s and (w_s % _LANE) != 0):
        raise ValueError(f"shared_i_block={w_s} must divide shared_inter={i_s} in {_LANE}-lane blocks")
    return (2 if w_s < i_s else 1) * _unit_bytes(h, w_s, wt)


def _dtype_itemsize(dt: Any) -> int:
    if type(dt) is str and dt in _DTYPE_BYTES:
        return _DTYPE_BYTES[dt]
    if type(dt) is type and dt.__name__ in _DTYPE_BYTES:
        return _DTYPE_BYTES[dt.__name__]
    import numpy as np

    if type(dt) is np.dtype:
        return int(dt.itemsize)
    import jax.numpy as jnp

    return int(jnp.dtype(dt).itemsize)


def nbuf_for(distance: int) -> int:
    """Weight buffer slots a prefetch `distance` needs (`distance + 1`)."""
    d = _check_int(distance, "distance")
    if d < 0:
        raise ValueError(f"prefetch distance must be >= 0, got {d}")
    return d + 1


class WeightSlots(NamedTuple):
    """Weight-slot schedule and VMEM cost (ported from tokamax `fused_moe/host.py`)."""
    distance: int
    nbuf: int
    vmem_bytes: int
    limit: int

    @property
    def fits(self) -> bool:
        return self.vmem_bytes <= self.limit


def _unit_bytes(h: int, width: int, wt: int) -> int:
    """One ring slot: w13 [h, 2 width] + w2 [width, h] plus their f32 scales."""
    return 3 * h * width * wt + (2 * width + h) * 4


def _token_rows_bytes(m: int, h: int, route_lanes: int, n_ranks: int, wt: int, q_block: int, wire_b: int) -> int:
    return m * (
        h * 2 + route_lanes * 4 + 128 * 4 + h * wire_b + h * wt + (h // q_block) * 128 * 4
        + h * 4 + h * wire_b + n_ranks * (h // n_ranks) * wire_b + (h // n_ranks) * wire_b
    )


def _decode_ring_vmem_estimate(
    m: int, hidden: int, inter: int, shared_inter: int, experts: int, *,
    n_ranks: int, wt: int, nbuf: int, i_block: Optional[int], q_block: int, include_reserve: bool,
    shared_i_block: Optional[int] = None,
) -> int:
    w = inter if i_block is None else i_block
    rows = _token_rows_bytes(m, hidden, experts + (-experts) % _LANE, n_ranks, wt, q_block, 2)
    live = (2 if nbuf >= 2 else 1) * m * 2 * w * 4
    return (_VMEM_RESERVE if include_reserve else 0) + live + _shared_vmem_bytes(hidden, shared_inter, wt, shared_i_block) + rows + nbuf * _unit_bytes(hidden, w, wt)


def fit_weight_slots(
    tokens: int, hidden: int, inter: int, shared_inter: int, experts: int, *,
    n_ranks: int = 1, weight_itemsize: int = 1, i_block: Optional[int] = None,
    q_block: int = 512, row_tile: int = _LEGACY_ROW_TILE,
    max_distance: int = MAX_WEIGHT_PREFETCH_DISTANCE, vmem_fraction: float = _VMEM_FRACTION,
    include_reserve: Optional[bool] = None, info: Any = None, limit: Optional[int] = None,
    shared_i_block: Optional[int] = None,
) -> WeightSlots:
    """Walk prefetch `distance` down 1 slot at a time until VMEM fits (`tokamax` port)."""
    max_d = _check_int(max_distance, "max_distance")
    if max_d < 0:
        raise ValueError(f"max_distance must be >= 0, got {max_d}")
    q_blk = _check_int(q_block, "q_block")
    if q_blk <= 0 or q_blk % _LANE or hidden % q_blk:
        raise ValueError(f"hidden={hidden} must be a multiple of q_block={q_blk}")
    if i_block is not None:
        ib = _check_int(i_block, "i_block")
        if ib <= 0 or ib % _LANE or inter % ib:
            raise ValueError(f"i_block={ib} must divide inter={inter} in {_LANE} lanes")
    m = align_rows(tokens, row_tile)
    frac = _check_fraction(vmem_fraction)
    use_reserve = (frac >= 1.0) if include_reserve is None else bool(include_reserve)
    eff_limit = _check_int(limit, "limit") if limit is not None else vmem_budget_limit(vmem_fraction=frac, info=info)
    slots: Optional[WeightSlots] = None
    for distance in range(max_d, -1, -1):
        nbuf = nbuf_for(distance)
        est = _decode_ring_vmem_estimate(
            m, hidden, inter, shared_inter, experts, n_ranks=n_ranks, wt=int(weight_itemsize),
            nbuf=nbuf, i_block=i_block, q_block=q_blk, include_reserve=use_reserve,
            shared_i_block=shared_i_block,
        )
        slots = WeightSlots(distance=distance, nbuf=nbuf, vmem_bytes=est, limit=eff_limit)
        if slots.fits:
            break
    assert slots is not None
    return slots


def _lowtok_token_side_bytes(
    m: int, h: int, i_s: int, route_lanes: int, n_ranks: int, wt: int, q_block: int, *, in_kernel_topk: bool,
    shared_i_block: Optional[int] = None, scatter_rows: bool = True,
) -> int:
    """Everything the fused low-token call declares except the routed weight ring."""
    extra_wtab = (m * route_lanes * 4 + route_lanes * 4) if in_kernel_topk else 0
    wire_b = 2 if m % 16 == 0 else 4
    rows = _token_rows_bytes(m, h, route_lanes, n_ranks, wt, q_block, wire_b)
    if scatter_rows and n_ranks > 1:
        r_loc = max(1, m // n_ranks)
        w_sc = 2 if r_loc % 16 == 0 else 4
        out_r = r_loc if r_loc % 16 == 0 else -(-r_loc // 8) * 8
        rows += max(0, 2 * n_ranks * out_r * h * w_sc - 2 * m * h * wire_b)
    return _shared_vmem_bytes(h, i_s, wt, shared_i_block) + rows + extra_wtab


def _ring_vmem_cost(tok_bytes: int, h: int, w: int, wt: int, m: int, parts: int) -> int:
    return tok_bytes + _unit_bytes(h, w, wt) + m * (w if parts == 2 else 2 * w) * 4


def plan_lowtok_decode_ring(
    m: int, h: int, i: int, i_s: int, experts: int, n_ranks: int, weight_dtype, *,
    i_block: Optional[int] = None, w13_parts: Optional[int] = None, q_block: int = 512,
    vmem_fraction: float = _VMEM_FRACTION, vmem_capacity: Optional[int] = None,
    route_lanes: Optional[int] = None, in_kernel_topk: bool = False,
    shared_i_block: Optional[int] = None, scatter_rows: bool = True,
) -> Tuple[Optional[int], int]:
    """Choose `(ib, w13_parts)` for `fused_moe_decode_lowtok` under `vmem_fraction`."""
    wt = _dtype_itemsize(weight_dtype)
    if vmem_capacity is None:
        from jax.experimental.pallas import tpu as pltpu

        cap = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    else:
        cap = int(vmem_capacity)
    budget = vmem_budget_limit(vmem_fraction=vmem_fraction, vmem_capacity_bytes=cap)
    if vmem_fraction >= 1.0:
        budget = min(budget, cap - _VMEM_RESERVE)
    rlanes = (experts + (-experts) % _LANE) if route_lanes is None else int(route_lanes)
    tok_bytes = _lowtok_token_side_bytes(
        m, h, i_s, rlanes, n_ranks, wt, q_block, in_kernel_topk=in_kernel_topk,
        shared_i_block=shared_i_block, scatter_rows=scatter_rows,
    )
    parts_hint = w13_parts if w13_parts in (None, 1, 2) else None

    if i_block is not None:
        if type(i_block) is not int or i_block <= 0 or i % i_block or i_block % _LANE:
            raise ValueError(f"i_block={i_block} must divide i={i} in {_LANE} lanes")
        return i_block, resolve_w13_parts(i_block, parts_hint)
    whole_parts = resolve_w13_parts(i, w13_parts)
    if _ring_vmem_cost(tok_bytes, h, i, wt, m, whole_parts) <= budget:
        return None, whole_parts
    widths = [w for w in _I_BLOCKS if w < i and i % w == 0]
    for w in widths:
        p = resolve_w13_parts(w, parts_hint)
        if _ring_vmem_cost(tok_bytes, h, w, wt, m, p) <= budget:
            return w, p
    return (widths[-1], resolve_w13_parts(widths[-1], parts_hint)) if widths else (None, whole_parts)


def prep_lowtok_w4_inputs(
    w1: Any, w1_scale: Any, w2: Any, w2_scale: Any, shared_w1: Any, q_block: int, interpret: Any, jax: Any, jnp: Any,
) -> Tuple[Any, Any, int, int, int, int, bool, Any, Any, int]:
    """Prepare routed scale buffers & quant dtypes for W4A8/group-scale or legacy FP8."""
    from rtp_llm.tpu.worker.kernels.mxfp_moe.quantize import has_native_fp4

    w_dt, sw_dt = w1.dtype, shared_w1.dtype
    fp4_dt = jnp.float4_e2m1fn if has_native_fp4(jnp) else None
    is_w4 = fp4_dt is not None and w_dt == fp4_dt
    act_q_dt = jnp.float8_e4m3fn if is_w4 else w_dt
    g1 = int(w1_scale.shape[1]) if w1_scale.ndim >= 4 else 1
    g2 = int(w2_scale.shape[1]) if w2_scale.ndim >= 4 else 1
    if g1 == 1 and g2 == 1 and not is_w4:
        return w1_scale, w2_scale, 1, 1, 1, 1, False, act_q_dt, sw_dt, q_block
    e_num, h, i = int(w1.shape[0]), int(w1.shape[1]), int(w2.shape[1])
    g1_pad = 1 if g1 == 1 else -(-g1 // 8) * 8
    g2_pad = 1 if g2 == 1 else -(-g2 // 8) * 8
    s1 = w1_scale.reshape(e_num, g1, 2 * i).astype(jnp.float32) if g1 > 1 else w1_scale
    s2 = w2_scale.reshape(e_num, g2, h).astype(jnp.float32) if g2 > 1 else w2_scale
    if g1 > 1 and g1_pad > g1:
        s1 = jnp.pad(s1, ((0, 0), (0, g1_pad - g1), (0, 0)))
    if g2 > 1 and g2_pad > g2:
        s2 = jnp.pad(s2, ((0, 0), (0, g2_pad - g2), (0, 0)))
    cast_w = False
    if is_w4 and not interpret and jax.default_backend() == "tpu":
        from jax.experimental.pallas import tpu as pltpu

        cast_w = not pltpu.get_tpu_info().is_matmul_supported(act_q_dt, w_dt)
    return s1, s2, g1, g2, g1_pad, g2_pad, cast_w, act_q_dt, sw_dt, (min(q_block, h // g1) if g1 > 1 else q_block)
