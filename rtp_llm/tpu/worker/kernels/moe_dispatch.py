# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""Regime-adaptive TPU7x MoE kernel dispatcher over OSS ``tokamax`` and ``tpu_inference``."""

from __future__ import annotations

import functools
import importlib.util
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Optional, Protocol, Tuple

from ._whl_loader import import_tokamax, import_tpu_inference

__all__ = [
    "AdaptiveMoeDispatcher", "DEFAULT_MOE_DISPATCHER", "IMoeKernelDispatch",
    "MoeDispatchPolicy", "MoeDispatchSpec", "MoeForwardInputs", "MoeRegime",
    "OssKernelAvailability", "probe_oss_kernel_availability",
    "ragged_a2a_schedule_and_dispatch", "select_moe_regime",
]

_ROWBLK, _LOWTOK_VMEM_DEFAULT = 2, 32 << 20


@dataclass(frozen=True)
class MoeDispatchSpec:
    model_key: str
    phase: str
    dtype: str
    total_tokens: int
    hidden_size: int
    moe_inter: int
    num_experts: int
    topk: int
    ep_size: int = 1
    ep_axis: Optional[str] = None
    tp_size: int = 1
    tp_axis: Optional[str] = None
    layout: str = "dp_ep"
    scale_block_k: int = 0
    has_shared: bool = False
    is_tpu: bool = False
    skew_expected: bool = False
    vmem_capacity_bytes: int = 67_108_864
    sharded_tokens: bool = True


@dataclass(frozen=True)
class MoeDispatchPolicy:
    enable_tpu_inf_lowtok: bool = True
    enable_tpu_inf_gmm_fused_rs: bool = True
    enable_tokamax_fused_moe: bool = False  # outer-mesh / standalone probe opt-in only; never invoked inside shard_map
    enable_repo_lowtok_shared: bool = True
    enable_nvfp4_tokamax: bool = True
    enable_mxfp_qb256: bool = True
    lowtok_max_tokens: int = 128
    shared_lowtok_max_tokens: int = 24
    fused_rs_min_tokens: int = 512
    fused_rs_max_tk: int = 131_072
    tokamax_fused_max_tokens: int = 64
    tokamax_fused_max_vmem_bytes: int = 65_745_715


@dataclass(frozen=True)
class MoeRegime:
    backend: str
    reason: str
    use_qb256_requant: bool = False
    use_m_cap_compaction: bool = True
    use_tp_local_psum: bool = False
    oss_package: str = "in_tree"


@dataclass(frozen=True)
class OssKernelAvailability:
    has_tokamax: bool
    has_tokamax_gmm_v2: bool
    has_tokamax_fused_moe: bool
    has_tpu_inference: bool
    has_tpu_inf_moe_lowtok: bool
    has_tpu_inf_gmm_fused_rs: bool


class MoeForwardInputs(NamedTuple):
    h_local: Any
    w13: Any
    w2: Any
    s13: Any = None
    s2: Any = None
    router_logits: Any = None
    topk_weights: Any = None
    topk_ids: Any = None
    shared_w1: Any = None
    shared_w1_s: Any = None
    shared_w2: Any = None
    shared_w2_s: Any = None
    shared_gate_w: Any = None
    activation: str = "silu"
    clamp_limit: float = 0.0
    local_fallback_fn: Optional[Callable[[], Any]] = None
    mesh: Any = None


class IMoeKernelDispatch(Protocol):
    def select(self, spec: MoeDispatchSpec) -> MoeRegime: ...
    def forward(self, inputs: MoeForwardInputs, spec: MoeDispatchSpec) -> Any: ...


def _has_spec(mod_name: str) -> bool:
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ImportError, ValueError):
        return False


@functools.lru_cache(maxsize=1)
def _probe_oss_cached() -> OssKernelAvailability:
    has_tok, has_tpu_inf = _has_spec("tokamax"), _has_spec("tpu_inference")
    has_lowtok = has_fused_rs = False
    if has_tpu_inf:
        try:
            has_lowtok = "moe_lowtok" in dir(import_tpu_inference("kernels.experimental.moe_lowtok.kernel"))
        except ImportError:
            pass
        try:
            has_fused_rs = "moe_gmm_local_rs_nodedup" in dir(import_tpu_inference("kernels.experimental.fused_moe.fused_moe_rs"))
        except ImportError:
            pass
    return OssKernelAvailability(
        has_tok, has_tok and _has_spec("tokamax._src.ops.gmm_v2.gmm_v2"),
        has_tok and _has_spec("tokamax._src.ops.experimental.fused_moe.layer"),
        has_tpu_inf, has_lowtok, has_fused_rs,
    )


def probe_oss_kernel_availability(*, force_refresh: bool = False) -> OssKernelAvailability:
    """Probe installed ``tokamax`` and ``tpu_inference`` MoE primitives safely."""
    if force_refresh:
        _probe_oss_cached.cache_clear()
    return _probe_oss_cached()


def _tokamax_fused_vmem_ok(spec: MoeDispatchSpec, policy: MoeDispatchPolicy) -> bool:
    ep = max(1, int(spec.ep_size))
    e_loc, raw = max(1, int(spec.num_experts) // ep), max(1, (max(1, int(spec.total_tokens) // ep)) * int(spec.topk))
    tile_m = max(128, 1 << (raw - 1).bit_length())
    q_ratio = tile_m // _ROWBLK
    if q_ratio <= 0 or (q_ratio & (q_ratio - 1)) != 0:
        return False
    h, inter = int(spec.hidden_size), int(spec.moe_inter)
    est = tile_m * (h + 2 * inter) * 2 + (h * 2 * inter + inter * h) // 2 + e_loc * 1024 + tile_m * 64
    return est <= min(int(spec.vmem_capacity_bytes), int(policy.tokamax_fused_max_vmem_bytes))


def _lowtok_ring_ok(spec: MoeDispatchSpec) -> bool:
    h, inter, ep = int(spec.hidden_size), int(spec.moe_inter), max(1, int(spec.ep_size))
    if h <= 0 or inter <= 0 or (h % 128) != 0 or (inter % 128) != 0 or (int(spec.num_experts) % ep) != 0:
        return False
    q_blk = 256 if (h % 256 == 0) else 128
    if spec.scale_block_k > 1 and h > spec.scale_block_k and (h % spec.scale_block_k != 0 or spec.scale_block_k < 128):
        return False
    from .moe_decode.lowtok_opts import _ROW_TILE, align_rows
    from .moe_decode.lowtok_slots import plan_lowtok_decode_ring
    cap = min(int(spec.vmem_capacity_bytes), _LOWTOK_VMEM_DEFAULT) if spec.vmem_capacity_bytes else _LOWTOK_VMEM_DEFAULT
    try:
        plan_lowtok_decode_ring(
            align_rows(max(1, int(spec.total_tokens)), _ROW_TILE), h, inter, inter, max(1, int(spec.num_experts) // ep), ep, "int8",
            q_block=min(q_blk, spec.scale_block_k) if spec.scale_block_k >= 128 else q_blk, vmem_capacity=cap, in_kernel_topk=True,
        )
        return True
    except (ValueError, TypeError):
        return False


def select_moe_regime(
    spec: MoeDispatchSpec, policy: Optional[MoeDispatchPolicy] = None, avail: Optional[OssKernelAvailability] = None,
) -> MoeRegime:
    """Select the empirically optimal MoE execution regime from static ``MoeDispatchSpec``."""
    pol = MoeDispatchPolicy() if policy is None else policy
    av = probe_oss_kernel_availability() if avail is None else avail
    dt, ph, ep = spec.dtype.strip().lower(), spec.phase.strip().lower(), max(1, int(spec.ep_size))
    h, inter, exp, tok = int(spec.hidden_size), int(spec.moe_inter), int(spec.num_experts), int(spec.total_tokens)
    qb256_ok = pol.enable_mxfp_qb256 and (h % 256 == 0) and (inter % 256 == 0)
    is_glm53 = spec.model_key.strip().lower().startswith("glm53") or (h == 6144 and inter == 2048)

    if not spec.is_tpu or ep <= 1:
        if dt == "nvfp4":
            return MoeRegime("nvfp4_tokamax_ep", "non_tpu_or_ep1", oss_package="tokamax")
        if dt == "mxfp4":
            return MoeRegime("mxfp_ragged_tokamax", "non_tpu_or_ep1", use_qb256_requant=qb256_ok, oss_package="tokamax")
        return MoeRegime("repo_ep_ag_gmm_dp", "non_tpu_or_ep1", oss_package="tokamax")
    if spec.layout == "tp_ep" or not spec.sharded_tokens or (spec.tp_axis is not None and spec.tp_axis == spec.ep_axis and int(spec.tp_size) > 1):
        if dt == "nvfp4":
            return MoeRegime("nvfp4_tokamax_ep", "tp_ep_nvfp4", use_tp_local_psum=True, oss_package="tokamax")
        if dt == "mxfp4":
            return MoeRegime("mxfp_ragged_tokamax", "tp_ep_mxfp4", use_qb256_requant=qb256_ok, use_tp_local_psum=True, oss_package="tokamax")
        return MoeRegime("repo_ep_ag_gmm_tp", "tp_ep_local_psum", use_tp_local_psum=True, oss_package="tokamax")
    if dt == "nvfp4":
        if ph == "decode" and spec.has_shared and pol.enable_repo_lowtok_shared and tok <= pol.shared_lowtok_max_tokens and _lowtok_ring_ok(spec):
            return MoeRegime("repo_lowtok_shared", "nvfp4_decode_shared_lowtok", oss_package="in_tree")
        return MoeRegime("nvfp4_tokamax_ep", "nvfp4_tokamax_gmm_v2", oss_package="tokamax")
    if dt == "mxfp4":
        # fused_ep_moe_v2 is a top-level global-mesh shard_map driver; disabled by default for inside-shard_map dispatch.
        if (av.has_tokamax_fused_moe and pol.enable_tokamax_fused_moe and ph == "decode" and tok <= pol.tokamax_fused_max_tokens
                and (h % 512 == 0) and (inter % 512 == 0) and (tok % ep == 0) and (exp % ep == 0) and _tokamax_fused_vmem_ok(spec, pol)):
            return MoeRegime("tokamax_fused_moe", "mxfp4_decode_tokamax_fused", use_qb256_requant=qb256_ok, oss_package="tokamax")
        return MoeRegime("mxfp_ragged_tokamax", "mxfp4_ragged_tokamax", use_qb256_requant=qb256_ok, oss_package="tokamax")
    if ph == "decode" or tok <= pol.lowtok_max_tokens:
        pc_scale = spec.scale_block_k in (0, h)
        if spec.has_shared and pol.enable_repo_lowtok_shared and dt == "fp8" and pc_scale and tok <= pol.shared_lowtok_max_tokens and _lowtok_ring_ok(spec):
            return MoeRegime("repo_lowtok_shared", "fp8_decode_shared_lowtok", oss_package="in_tree")
        if (av.has_tpu_inf_moe_lowtok and pol.enable_tpu_inf_lowtok and dt == "fp8" and pc_scale and tok <= pol.lowtok_max_tokens
                and ((2 * inter) % 512 == 0) and (h % 128 == 0) and (inter % 128 == 0) and (exp % ep == 0) and ((exp // ep) <= 128)):
            return MoeRegime("tpu_inf_moe_lowtok", "fp8_decode_tpu_inf_lowtok", oss_package="tpu_inference")
        return MoeRegime("repo_ep_ag_gmm_dp", "decode_gmm_v2_fallback", oss_package="tokamax")
    tk, min_prefill_tok = tok * int(spec.topk), (4096 if exp >= 512 else pol.fused_rs_min_tokens)
    scale_ok = spec.scale_block_k == 0 or spec.scale_block_k == h or spec.scale_block_k >= 256
    if (av.has_tpu_inf_gmm_fused_rs and pol.enable_tpu_inf_gmm_fused_rs and not is_glm53 and spec.sharded_tokens
            and not spec.skew_expected and dt in ("fp8", "bf16") and tok >= min_prefill_tok and tk <= pol.fused_rs_max_tk
            and (tk % 16 == 0) and (h % 128 == 0) and (inter % 128 == 0) and (tok % ep == 0) and (exp % ep == 0) and scale_ok):
        return MoeRegime("tpu_inf_gmm_fused_rs", "prefill_tpu_inf_gmm_fused_rs", oss_package="tpu_inference")
    return MoeRegime("repo_ep_ag_gmm_dp", "prefill_gmm_v2_fallback", oss_package="tokamax")


def _default_r2a_schedule(jnp: Any, lax: Any, topk_ids: Any, topk_w: Any, *, e_loc: int, ep_axis: str) -> Tuple[Any, ...]:
    i32 = jnp.int32
    t_loc, topk = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    flat_eid, flat_wt = topk_ids.reshape(-1), topk_w.astype(jnp.float32).reshape(-1)
    dst_rank, loc_eid = flat_eid // e_loc, flat_eid % e_loc
    order = jnp.argsort(dst_rank * e_loc + loc_eid, stable=True)
    s_dst, s_eid = dst_rank[order], loc_eid[order]
    s_tok, s_wt = jnp.repeat(jnp.arange(t_loc, dtype=i32), topk)[order], flat_wt[order]
    ep_idx = lax.axis_index(ep_axis)
    n_ranks = int(lax.all_gather(jnp.zeros((1,), dtype=i32), ep_axis, axis=0, tiled=True).shape[0])
    send_sz = jnp.bincount(s_dst, length=n_ranks).astype(i32)
    send_mat = lax.all_gather(send_sz, ep_axis, axis=0)
    recv_sz = send_mat[:, ep_idx].astype(i32)
    return (
        order, s_eid, s_tok, s_wt, n_ranks, send_sz, (jnp.cumsum(send_sz) - send_sz).astype(i32),
        (jnp.cumsum(send_mat, axis=0) - send_mat)[ep_idx].astype(i32), recv_sz,
        (jnp.cumsum(recv_sz) - recv_sz).astype(i32), (jnp.cumsum(send_mat, axis=1) - send_mat)[:, ep_idx].astype(i32),
    )


def _compute_m_cap(buf_cap: int, n_ranks: int, m_cap: Optional[int]) -> int:
    if m_cap is not None:
        return min(buf_cap, max(1, int(m_cap)))
    n_pair = (buf_cap + max(1, n_ranks) - 1) // max(1, n_ranks)
    return min(buf_cap, max(128, ((n_pair + max(128, n_pair // 4) + 127) // 128) * 128))


def ragged_a2a_schedule_and_dispatch(
    x_loc: Any, topk_ids: Any, topk_w: Any, e_loc: int,
    ffn_sorted_fn: Callable[[Any, Optional[Any], Any], Any], *,
    ep_axis: str, xs_loc: Optional[Any] = None, xs_pad_fill: Any = None,
    m_cap: Optional[int] = None, wire_dtype: Any = None, out_dtype: Any = None,
    schedule_fn: Optional[Callable[..., Tuple[Any, ...]]] = None,
) -> Any:
    """Shared ``E0200``-safe 3-tier ``m_cap`` ragged all-to-all dispatch + ``argsort``-gather combine."""
    from jax import lax, numpy as jnp
    t_loc, h_dim = int(x_loc.shape[0]), int(x_loc.shape[1])
    out_dt = out_dtype if out_dtype is not None else x_loc.dtype
    if t_loc == 0:
        return jnp.zeros((0, h_dim), dtype=out_dt)
    w_dt, i32 = (wire_dtype if wire_dtype is not None else jnp.bfloat16), jnp.int32
    n_pair = t_loc * int(topk_ids.shape[1])
    _, s_eid, s_tok, s_wt, n_ranks, send_sz, in_off, out_off, recv_sz, recv_off, back_off = (
        (_default_r2a_schedule if schedule_fn is None else schedule_fn)(jnp, lax, topk_ids, topk_w, e_loc=e_loc, ep_axis=ep_axis)
    )
    buf_cap = n_ranks * n_pair
    recv_x = lax.ragged_all_to_all(x_loc[s_tok], jnp.zeros((buf_cap, h_dim), dtype=x_loc.dtype), in_off, send_sz, out_off, recv_sz, axis_name=ep_axis)
    recv_xs: Optional[Any] = None
    if xs_loc is not None:
        s_dim = int(xs_loc.shape[1])
        xs_buf = jnp.broadcast_to(jnp.asarray(xs_pad_fill, dtype=xs_loc.dtype), (buf_cap, s_dim)) if xs_pad_fill is not None else jnp.ones((buf_cap, s_dim), dtype=xs_loc.dtype)
        recv_xs = lax.ragged_all_to_all(xs_loc[s_tok], xs_buf, in_off, send_sz, out_off, recv_sz, axis_name=ep_axis)
    recv_eid = lax.ragged_all_to_all(s_eid, jnp.zeros((buf_cap,), dtype=i32), in_off, send_sz, out_off, recv_sz, axis_name=ep_axis)
    total_recv, cap_eff = jnp.sum(recv_sz, dtype=i32), _compute_m_cap(buf_cap, n_ranks, m_cap)
    mid_cap = min(buf_cap, ((cap_eff * 2 + 127) // 128) * 128) if m_cap is None else buf_cap
    def _run_cap(cap: int) -> Any:
        valid = jnp.arange(cap, dtype=i32) < total_recv
        sort_key = jnp.where(valid, recv_eid[:cap], i32(e_loc))
        r_order = jnp.argsort(sort_key, stable=True)
        gs = jnp.bincount(sort_key, length=e_loc + 1)[:e_loc].astype(i32)
        y_sorted = ffn_sorted_fn(recv_x[:cap][r_order], None if recv_xs is None else recv_xs[:cap][r_order], gs)
        y_u = jnp.where(valid[:, None], y_sorted.astype(w_dt), jnp.asarray(0, dtype=w_dt))[jnp.argsort(r_order)]
        return jnp.concatenate([y_u, jnp.zeros((buf_cap - cap, h_dim), dtype=w_dt)], axis=0) if cap < buf_cap else y_u
    if cap_eff < mid_cap < buf_cap:
        b_idx = jnp.where(total_recv <= cap_eff, i32(0), jnp.where(total_recv <= mid_cap, i32(1), i32(2)))
        y_recv = lax.switch(b_idx, (lambda _: _run_cap(cap_eff), lambda _: _run_cap(mid_cap), lambda _: _run_cap(buf_cap)), None)
    elif cap_eff < buf_cap:
        y_recv = lax.cond(total_recv <= cap_eff, lambda _: _run_cap(cap_eff), lambda _: _run_cap(buf_cap), None)
    else:
        y_recv = _run_cap(buf_cap)
    y_back = lax.ragged_all_to_all(y_recv, jnp.zeros((n_pair, h_dim), dtype=w_dt), recv_off, recv_sz, back_off, send_sz, axis_name=ep_axis)
    return jnp.zeros((t_loc, h_dim), dtype=jnp.float32).at[s_tok].add(y_back.astype(jnp.float32) * s_wt[:, None]).astype(out_dt)


def _scale_4d(s: Any, jnp: Any) -> Any:
    if s is None:
        return None
    return s[:, None, None, :] if s.ndim == 2 else (jnp.expand_dims(s, 2) if s.ndim == 3 else s)


def _run_tpu_inf_moe_lowtok(inputs: MoeForwardInputs, spec: MoeDispatchSpec) -> Any:
    from jax import lax, numpy as jnp
    h_loc = inputs.h_local
    if int(h_loc.shape[0]) == 0:
        return jnp.zeros_like(h_loc)
    lt_mod = import_tpu_inference("kernels.experimental.moe_lowtok.kernel")
    e_loc, s13_4, s2_4 = int(inputs.w13.shape[0]), _scale_4d(inputs.s13, jnp), _scale_4d(inputs.s2, jnp)
    use_ep = int(spec.ep_size) > 1 and bool(spec.ep_axis)
    h_in = lax.all_gather(jnp.asarray(h_loc, jnp.bfloat16), spec.ep_axis, axis=0, tiled=True) if use_ep else jnp.asarray(h_loc, jnp.bfloat16)
    exp_start = (lax.axis_index(spec.ep_axis) * jnp.int32(e_loc)) if use_ep else jnp.int32(0)
    if inputs.router_logits is not None and inputs.topk_ids is None:
        lg = lax.all_gather(inputs.router_logits.astype(jnp.float32), spec.ep_axis, axis=0, tiled=True) if use_ep else inputs.router_logits.astype(jnp.float32)
        out = lt_mod.moe_lowtok(h_in, lg, inputs.w13, s13_4, inputs.w2, s2_4, experts_start=exp_start, topk=int(spec.topk), from_logits=True)
    else:
        ids = lax.all_gather(inputs.topk_ids.astype(jnp.int32), spec.ep_axis, axis=0, tiled=True) if use_ep else inputs.topk_ids.astype(jnp.int32)
        wts = lax.all_gather(inputs.topk_weights.astype(jnp.float32), spec.ep_axis, axis=0, tiled=True) if use_ep else inputs.topk_weights.astype(jnp.float32)
        loc_ids = jnp.where((ids >= exp_start) & (ids < exp_start + e_loc), ids - exp_start, jnp.int32(-1)) if use_ep else ids
        out = lt_mod.moe_lowtok(h_in, lt_mod.routing_table(loc_ids, wts, e_loc), inputs.w13, s13_4, inputs.w2, s2_4, experts_start=exp_start, topk=None)
    return (lax.psum_scatter(out, spec.ep_axis, scatter_dimension=0, tiled=True) if use_ep else out).astype(h_loc.dtype)


def _run_tpu_inf_gmm_fused_rs(inputs: MoeForwardInputs, spec: MoeDispatchSpec) -> Any:
    from jax import lax, numpy as jnp
    h_loc = inputs.h_local
    if int(h_loc.shape[0]) == 0:
        return jnp.zeros_like(h_loc)
    rs_mod = import_tpu_inference("kernels.experimental.fused_moe.fused_moe_rs")
    h_all = lax.all_gather(jnp.asarray(h_loc, jnp.bfloat16), spec.ep_axis, axis=0, tiled=True)
    ids_all = lax.all_gather(inputs.topk_ids.astype(jnp.int32), spec.ep_axis, axis=0, tiled=True)
    group_offset = (lax.axis_index(spec.ep_axis) * jnp.int32(int(inputs.w13.shape[0]))).reshape((1,))
    return rs_mod.moe_gmm_local_rs_nodedup(
        h_all, inputs.w13, _scale_4d(inputs.s13, jnp), None, inputs.w2, _scale_4d(inputs.s2, jnp), None, None, None,
        group_offset, inputs.topk_weights.astype(jnp.bfloat16), ids_all,  # sp_enabled=True expects (T_loc, K) topk_weights
        activation=inputs.activation, topk=int(spec.topk), ep_size=int(spec.ep_size), ep_axis_name=spec.ep_axis, sp_enabled=True,
    ).astype(h_loc.dtype)


def _run_mxfp_ragged_tokamax(inputs: MoeForwardInputs, spec: MoeDispatchSpec, regime: MoeRegime) -> Any:
    from .mxfp_moe.ep_dispatch import ep_dispatch_mxfp8_ragged_a2a
    return ep_dispatch_mxfp8_ragged_a2a(
        inputs.h_local, inputs.topk_ids, inputs.topk_weights, inputs.w13, inputs.s13, inputs.w2, inputs.s2,
        ep_axis_name=(spec.ep_axis or "ep"), activation=inputs.activation, rhs_layout="kn",
        gemm_mode=("tokamax_b256_fused" if regime.use_qb256_requant else "tokamax_fused"), out_dtype=inputs.h_local.dtype,
    )


def _run_repo_lowtok_shared(inputs: MoeForwardInputs, spec: MoeDispatchSpec) -> Any:
    from jax import lax, numpy as jnp
    if inputs.shared_w1 is None:
        if inputs.local_fallback_fn is not None:
            return inputs.local_fallback_fn()
        raise ValueError("repo_lowtok_shared requires shared_w1 or local_fallback_fn")
    from .moe_decode.lowtok_fused import fused_moe_decode_lowtok
    h_loc = inputs.h_local
    if int(h_loc.shape[0]) == 0:
        return jnp.zeros_like(h_loc)
    hidden, ep_s = int(h_loc.shape[1]), max(1, int(spec.ep_size))
    use_ep = ep_s > 1 and bool(spec.ep_axis)
    nc, qb = next((c for c in (1024, 512, 256, 128) if hidden % c == 0), 512), (256 if hidden % 256 == 0 else 128)
    h_all = lax.all_gather(jnp.asarray(h_loc, jnp.bfloat16), spec.ep_axis, axis=0, tiled=True) if use_ep else jnp.asarray(h_loc, jnp.bfloat16)
    rank = lax.axis_index(spec.ep_axis) if use_ep else jnp.int32(0)
    is_r0 = rank == jnp.int32(0)
    sw1s = jnp.where(is_r0, jnp.asarray(inputs.shared_w1_s, jnp.float32).reshape(1, -1), jnp.float32(0.0))
    sw2s = jnp.where(is_r0, jnp.asarray(inputs.shared_w2_s, jnp.float32).reshape(1, -1), jnp.float32(0.0))
    sg_w = None if inputs.shared_gate_w is None else jnp.asarray(inputs.shared_gate_w, jnp.bfloat16).reshape(hidden, 1)
    exp_start = rank.reshape(1) * jnp.int32(int(inputs.w13.shape[0]))
    s13_4, s2_4 = _scale_4d(inputs.s13, jnp).astype(jnp.float32), _scale_4d(inputs.s2, jnp).astype(jnp.float32)
    lg_all = (lax.all_gather(inputs.router_logits.astype(jnp.float32), spec.ep_axis, axis=0, tiled=True) if use_ep else inputs.router_logits.astype(jnp.float32)) if inputs.router_logits is not None else None
    tw_all = None if lg_all is not None else (lax.all_gather(inputs.topk_weights, spec.ep_axis, axis=0, tiled=True) if use_ep else inputs.topk_weights)
    ti_all = None if lg_all is not None else (lax.all_gather(inputs.topk_ids, spec.ep_axis, axis=0, tiled=True) if use_ep else inputs.topk_ids)
    return fused_moe_decode_lowtok(
        rank.reshape(1), h_all, inputs.w13, inputs.w2, s13_4, s2_4, inputs.shared_w1, sw1s, inputs.shared_w2, sw2s, sg_w,
        topk_weights=tw_all, topk_ids=ti_all, router_logits=lg_all, topk=int(spec.topk),
        n_ranks=ep_s, expert_start=exp_start, scatter_rows=True, n_chunk=nc, q_block=qb,
    )


def _run_tokamax_gmm_v2_or_fallback(inputs: MoeForwardInputs, spec: MoeDispatchSpec, regime: MoeRegime) -> Any:
    if inputs.local_fallback_fn is not None:
        return inputs.local_fallback_fn()
    import jax
    from jax import lax, numpy as jnp
    from rtp_llm.tpu.worker.runtime import spmd_mesh as sp
    from .gmm.gmm_moe_adapter import fused_moe_gmm_local
    h_in = inputs.h_local
    if int(h_in.shape[0]) == 0:
        return jnp.zeros_like(h_in)
    e_loc = int(inputs.w13.shape[0])
    f4_dt = jnp.float4_e2m1fn if "float4_e2m1fn" in dir(jnp) else None
    q_dt = f4_dt if (f4_dt is not None and inputs.w13.dtype == f4_dt) else None
    def _local(h_full: Any, wts_full: Any, ids_full: Any, ep_rank: Any) -> Any:
        return fused_moe_gmm_local(
            h_full.astype(jnp.bfloat16), inputs.w13, inputs.w2, inputs.s13, inputs.s2,
            wts_full.astype(jnp.float32), ids_full.astype(jnp.int32),
            topk=int(spec.topk), activation=inputs.activation, experts_start=ep_rank * jnp.int32(e_loc),
            num_experts=e_loc, rhs_quant_dtype=q_dt, use_tokamax=True, multi_core=True,
        ).astype(h_in.dtype)
    if int(spec.ep_size) > 1 and spec.ep_axis:
        if regime.use_tp_local_psum or not spec.sharded_tokens:
            return lax.psum(_local(h_in, inputs.topk_weights, inputs.topk_ids, lax.axis_index(spec.ep_axis)), spec.ep_axis).astype(h_in.dtype)
        return sp.ep_moe_allgather_psum_scatter(
            h_in.astype(jnp.bfloat16) if str(jax.default_backend()) == "tpu" else h_in,
            inputs.topk_weights, inputs.topk_ids, _local, spec.ep_axis,
        ).astype(h_in.dtype)
    return _local(h_in, inputs.topk_weights, inputs.topk_ids, jnp.int32(0)).astype(h_in.dtype)


def _run_nvfp4_tokamax_ep(inputs: MoeForwardInputs, spec: MoeDispatchSpec) -> Any:
    from .nvfp4_moe.ep_dispatch import nvfp4_ep_moe_forward
    return nvfp4_ep_moe_forward(
        inputs.h_local, inputs.topk_weights, inputs.topk_ids, inputs.w13, inputs.s13, inputs.w2, inputs.s2,
        ep_axis=(spec.ep_axis or "b"), ep_size=int(spec.ep_size), activation=inputs.activation, sharded_tokens=bool(spec.sharded_tokens),
    )


_DISPATCH_TABLE = {
    "tpu_inf_moe_lowtok": lambda inp, sp, _rg: _run_tpu_inf_moe_lowtok(inp, sp),
    "tpu_inf_gmm_fused_rs": lambda inp, sp, _rg: _run_tpu_inf_gmm_fused_rs(inp, sp),
    "tokamax_fused_moe": _run_mxfp_ragged_tokamax,
    "nvfp4_tokamax_ep": lambda inp, sp, _rg: _run_nvfp4_tokamax_ep(inp, sp),
    "mxfp_ragged_tokamax": _run_mxfp_ragged_tokamax,
    "repo_lowtok_shared": lambda inp, sp, _rg: _run_repo_lowtok_shared(inp, sp),
}


class AdaptiveMoeDispatcher:
    """Regime-adaptive ``IMoeKernelDispatch`` over community OSS and repo MoE kernels."""
    def __init__(self, policy: Optional[MoeDispatchPolicy] = None, avail: Optional[OssKernelAvailability] = None) -> None:
        self._policy, self._avail = (MoeDispatchPolicy() if policy is None else policy), avail
    def select(self, spec: MoeDispatchSpec) -> MoeRegime:
        return select_moe_regime(spec, policy=self._policy, avail=self._avail)
    def forward(self, inputs: MoeForwardInputs, spec: MoeDispatchSpec) -> Any:
        regime = self.select(spec)
        return (_DISPATCH_TABLE[regime.backend] if regime.backend in _DISPATCH_TABLE else _run_tokamax_gmm_v2_or_fallback)(inputs, spec, regime)


DEFAULT_MOE_DISPATCHER = AdaptiveMoeDispatcher()
