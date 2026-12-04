# -*- coding: utf-8 -*-
"""Unified EP MoE dispatch, GMM, lowtok decode, W4A8/FP8 prefill, shared expert, and chunked apply."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, List, Optional, Tuple

if TYPE_CHECKING:
    from rtp_llm.tpu.worker.kernels.moe_decode.lowtok_opts import LowtokDecodeOpts

__all__ = [
    "MOE_CHUNK_KEY", "MoeChunkError", "check_chunk_width", "chunked_moe_apply",
    "ep_moe_allgather_gmm", "ep_moe_w4a8_decode_sc", "fp8_ep_moe_prefill_ragged",
    "lowtok_ep_moe_decode_shared", "moe_chunk_spans", "pick_lowtok_tile_cfg",
    "ragged_a2a_schedule", "resolve_chunk_gate", "resolve_moe_chunk",
    "select_decode_moe_regime", "shared_expert_swiglu_decode", "w4a8_ep_moe_prefill_dispatch",
]

MOE_CHUNK_KEY, _DEFAULT_MOCK_VMEM_BYTES, _DENSE_FP8_MIN_HIT_RATIO = "moe_chunk", 32 << 20, 0.80


class MoeChunkError(ValueError):
    """Invalid MoE token-chunking gate or span width."""


def _jnp_lax(jnp: Any, lax: Any) -> Tuple[Any, Any]:
    if jnp is not None and lax is not None:
        return jnp, lax
    import jax, jax.numpy as _jnp
    return (_jnp if jnp is None else jnp), (jax.lax if lax is None else lax)


def _scale_4d(s: Any, jnp: Any) -> Any:
    return jnp.expand_dims(s, 2) if (s is not None and s.ndim == 3) else s


def _infer_scale_block_k(w13: Any, s13: Any, hidden: int, jnp: Any) -> int:
    if s13 is None:
        return 0
    f4_dt = jnp.float4_e2m1fn if "float4_e2m1fn" in dir(jnp) else None
    if (f4_dt is not None and w13.dtype == f4_dt) or w13.dtype in (jnp.uint8, jnp.uint32):
        return 32
    s_ndim = s13.ndim
    n_grp = int(s13.shape[1]) if s_ndim in (3, 4) else 1
    return int(hidden) if n_grp <= 1 else (int(hidden) // n_grp if int(hidden) % n_grp == 0 else 0)


def _moe_spec(
    *, model_key: str, phase: str, w13: Any, s13: Any, total_tokens: int, hidden: int, inter: int,
    n_experts: int, topk: int, ep_size: int, ep_axis: Optional[str], tp_size: int = 1, tp_axis: Optional[str] = None,
    layout: str = "dp_ep", is_tpu: bool = True, sharded_tokens: bool = True, skew_expected: bool = False, jnp: Any,
) -> Any:
    from rtp_llm.tpu.worker.kernels.moe_dispatch import MoeDispatchSpec
    f4_dt = jnp.float4_e2m1fn if "float4_e2m1fn" in dir(jnp) else None
    if (f4_dt is not None and w13.dtype == f4_dt) or w13.dtype in (jnp.uint8, jnp.uint32):
        dt = "mxfp4"
    elif w13.dtype == jnp.float8_e4m3fn:
        dt = "fp8"
    else:
        dt = "bf16"
    eff_key = "glm53" if (not model_key and int(hidden) == 6144 and int(inter) == 2048) else model_key
    return MoeDispatchSpec(
        model_key=eff_key, phase=phase, dtype=dt, total_tokens=int(total_tokens), hidden_size=int(hidden),
        moe_inter=int(inter), num_experts=int(n_experts), topk=int(topk), ep_size=max(1, int(ep_size)),
        ep_axis=ep_axis, tp_size=max(1, int(tp_size)), tp_axis=tp_axis, layout=layout,
        scale_block_k=_infer_scale_block_k(w13, s13, int(hidden), jnp), is_tpu=bool(is_tpu),
        skew_expected=bool(skew_expected), sharded_tokens=bool(sharded_tokens),
    )


def _sort_local_slots(key: Any, e_l: int, n_slots: int, counting_sort_fn: Any, jnp: Any, lax: Any, *, cs_max: int = 8192) -> Tuple[Any, Any]:
    i32 = jnp.int32
    slots = jnp.arange(n_slots, dtype=i32)
    pos, counts = counting_sort_fn(key, e_l + 1) if n_slots <= cs_max else (None, None)
    if pos is not None and counts is not None:
        return counts[:e_l].astype(i32), jnp.zeros((n_slots,), i32).at[pos].set(slots)
    if n_slots < 65536 and e_l < 32767:
        sl_s = lax.sort((key << i32(16)) | slots, dimension=0) & i32(0xFFFF)
    else:
        _, sl_s = lax.sort_key_val(key, slots, dimension=0)
    return jnp.bincount(key, length=e_l + 1)[:e_l].astype(i32), sl_s


def check_chunk_width(value: Any, what: str) -> int:
    """Validate positive int chunk width (rejects bool)."""
    if type(value) is not int or value < 1:
        raise MoeChunkError(f"{what} must be int >= 1, got {value!r}")
    return int(value)


def _gate_value(raw: Any, what: str) -> Optional[int]:
    if raw is None:
        return None
    if type(raw) is not int:
        raise MoeChunkError(f"{what} must be int >= 1, 0 (OFF), or None, got {raw!r}")
    return None if raw == 0 else check_chunk_width(raw, what)


def resolve_chunk_gate(config_raw: Any, inputs_raw: Any, *, what: str) -> Optional[int]:
    """Resolve effective chunk width from config default and optional per-step input override."""
    return _gate_value(inputs_raw, f"{what} (inputs override)") if inputs_raw is not None else _gate_value(config_raw, what)


def resolve_moe_chunk(cfg_map: Optional[Any] = None, inputs: Optional[Any] = None) -> Optional[int]:
    """Resolve ``moe_chunk`` from config mapping and optional per-step inputs."""
    return resolve_chunk_gate(None if cfg_map is None else cfg_map.get(MOE_CHUNK_KEY), None if inputs is None else inputs.get(MOE_CHUNK_KEY), what=MOE_CHUNK_KEY)


def moe_chunk_spans(rows: int, chunk: int) -> List[Tuple[int, int]]:
    """Partition ``[0, rows)`` into contiguous ``(lo, hi)`` spans of at most ``chunk`` rows."""
    c_w, n = check_chunk_width(chunk, "chunk"), int(rows)
    if n < 0:
        raise MoeChunkError(f"rows must be >= 0, got {n}")
    return [(lo, min(lo + c_w, n)) for lo in range(0, max(n, 1), c_w)] if n > 0 else [(0, 0)]


def chunked_moe_apply(xp: Any, fn: Callable[[Any], Any], hidden: Any, chunk: Optional[int]) -> Any:
    """Apply row-independent MoE ``fn`` across token chunks of size ``chunk`` (no-op when ``T <= chunk``)."""
    if chunk is None:
        return fn(hidden)
    spans = moe_chunk_spans(int(hidden.shape[0]), chunk)
    return fn(hidden) if len(spans) == 1 else xp.concatenate([fn(hidden[lo:hi]) for lo, hi in spans], axis=0)


def pick_lowtok_tile_cfg(hidden: int, inter: int, *, preferred_q_block: int = 256) -> Optional[Tuple[int, int]]:
    """Choose ``(n_chunk, q_block)`` dividing ``hidden`` for ``fused_moe_decode_lowtok``, or ``None``."""
    h, inter_i = int(hidden), int(inter)
    if h <= 0 or inter_i <= 0 or (h % 128) or (inter_i % 128):
        return None
    if (n_chunk := next((c for c in (1024, 512, 256, 128) if (h % c) == 0), None)) is None:
        return None
    q_block = next((q for q in dict.fromkeys((int(preferred_q_block), 256, 128)) if q > 0 and (q % 128) == 0 and (h % q) == 0), None)
    return None if q_block is None else (n_chunk, q_block)


def _check_lowtok_ring_eligible(
    total_tokens: int, hidden: int, inter: int, n_loc_experts: int, ep_size: int, w_dtype_name: str, s13_shape: Tuple[int, ...],
) -> bool:
    if len(s13_shape) < 4 or s13_shape[2] != 1 or w_dtype_name not in ("float8_e4m3fn", "float4_e2m1fn"):
        return False
    if (tile := pick_lowtok_tile_cfg(hidden, inter)) is None:
        return False
    g1 = s13_shape[1]
    if g1 < 1 or (g1 > 1 and (hidden % g1 or (hidden // g1) < 128)):
        return False
    from rtp_llm.tpu.worker.kernels.moe_decode.lowtok_opts import _LANE, _ROW_TILE, _VMEM_FRACTION, align_rows, vmem_budget_limit
    from rtp_llm.tpu.worker.kernels.moe_decode.lowtok_slots import _lowtok_token_side_bytes, _unit_bytes, plan_lowtok_decode_ring
    try:
        from jax.experimental.pallas import tpu as pltpu
        cap = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    except Exception:
        cap = _DEFAULT_MOCK_VMEM_BYTES
    m, h, i_d, n_exp, ep_s = align_rows(int(total_tokens), _ROW_TILE), int(hidden), int(inter), int(n_loc_experts), int(ep_size)
    qb = min(tile[1], h // g1) if g1 > 1 else tile[1]
    try:
        plan_lowtok_decode_ring(m, h, i_d, i_d, n_exp, ep_s, "int8", q_block=qb, vmem_capacity=cap, in_kernel_topk=True)
        budget = vmem_budget_limit(vmem_fraction=_VMEM_FRACTION, vmem_capacity_bytes=cap)
        tok_bytes = _lowtok_token_side_bytes(m, h, i_d, n_exp + (-n_exp) % _LANE, ep_s, 1, qb, in_kernel_topk=True)
        return tok_bytes + _unit_bytes(h, 128, 1) <= budget
    except (ValueError, TypeError):
        return False


def select_decode_moe_regime(
    total_tokens: int, n_experts: int, topk: int, hidden: int, inter: int, w13: Any, s13: Any, ep_size: int,
    jax: Any = None, *, has_shared: bool = True, lowtok_max_tokens: int = 24,
) -> str:
    """Select canonical TPU decode MoE regime: ``lowtok_fused``, ``w4a8_sparse_sc``, ``dense_fp8``, or ``fallback``."""
    if jax is None:
        import jax
    t_tot, ep_s, h_dim = int(total_tokens), int(ep_size), int(hidden)
    if str(jax.default_backend()) != "tpu" or ep_s <= 1 or w13 is None or s13 is None:
        return "fallback"
    dt_name = str(w13.dtype)
    is_w4, is_fp8 = dt_name in ("float4_e2m1fn", "uint32"), dt_name == "float8_e4m3fn"
    if not (is_w4 or is_fp8):
        return "fallback"
    s13_shape = tuple(int(d) for d in s13.shape)
    if has_shared and t_tot <= int(lowtok_max_tokens) and _check_lowtok_ring_eligible(t_tot, h_dim, int(inter), max(1, int(w13.shape[0])), ep_s, dt_name, s13_shape):
        return "lowtok_fused"
    if (h_dim % 128) != 0:
        return "fallback"
    if is_w4:
        return "w4a8_sparse_sc"
    if t_tot >= 32 and len(s13_shape) >= 4 and s13_shape[1] == 1 and int(n_experts) > 0:
        if (1.0 - (1.0 - min(1.0, float(topk) / float(n_experts))) ** t_tot) >= _DENSE_FP8_MIN_HIT_RATIO:
            return "dense_fp8"
    return "w4a8_sparse_sc"


def lowtok_ep_moe_decode_shared(
    rank: Any, h_loc: Any, router_logits_loc: Any, w13: Any, w2: Any, s13: Any, s2: Any,
    sw1: Any, sw1s: Any, sw2: Any, sw2s: Any, shared_gate_w: Any, *, topk: Optional[int] = None, ep_axis: str, ep_size: int,
    n_loc_experts: int, n_chunk: Optional[int] = None, q_block: Optional[int] = None, pack_logits_ag: bool = True,
    zero_non_rank0_shared: bool = True, topk_w_loc: Any = None, topk_ids_loc: Any = None, routed_scale: float = 1.0,
    jnp: Any = None, lax: Any = None, lowtok_opts: Optional[LowtokDecodeOpts] = None,
) -> Any:
    """Execute ``fused_moe_decode_lowtok(..., scatter_rows=True)`` with packed AG and rank-0 shared mask."""
    if (topk_w_loc is None) != (topk_ids_loc is None):
        raise ValueError("topk_w_loc and topk_ids_loc must both be provided or both omitted")
    use_topk = topk_w_loc is not None
    if not use_topk and (router_logits_loc is None or topk is None):
        raise ValueError("Either (router_logits_loc, topk) or (topk_w_loc, topk_ids_loc) is required")
    jnp, lax = _jnp_lax(jnp, lax)
    from rtp_llm.tpu.worker.kernels.moe_decode.lowtok_fused import fused_moe_decode_lowtok
    f32, bf16 = jnp.float32, jnp.bfloat16
    t_loc, hidden, ep_s, inter = int(h_loc.shape[0]), int(h_loc.shape[1]), int(ep_size), int(w2.shape[1])
    cfg = pick_lowtok_tile_cfg(hidden, inter)
    nc = int(n_chunk) if n_chunk is not None else (cfg[0] if cfg is not None else 512)
    qb = int(q_block) if q_block is not None else (cfg[1] if cfg is not None else 256)
    h_bf, t_all = jnp.asarray(h_loc, bf16), t_loc * ep_s
    if use_topk:
        kk = int(topk_ids_loc.shape[1])
        tw_f, ti_i = jnp.asarray(topk_w_loc, f32), jnp.asarray(topk_ids_loc, jnp.int32)
        if pack_logits_ag:
            pk = lax.all_gather(jnp.concatenate([lax.bitcast_convert_type(h_bf, jnp.uint16), lax.bitcast_convert_type(tw_f, jnp.uint16).reshape(t_loc, 2 * kk), lax.bitcast_convert_type(ti_i, jnp.uint16).reshape(t_loc, 2 * kk)], axis=1), ep_axis, axis=0, tiled=True)
            h_all = lax.bitcast_convert_type(pk[:, :hidden], bf16)
            w_all = lax.bitcast_convert_type(pk[:, hidden : hidden + 2 * kk].reshape(t_all, kk, 2), f32).reshape(t_all, kk)
            id_all = lax.bitcast_convert_type(pk[:, hidden + 2 * kk :].reshape(t_all, kk, 2), jnp.int32).reshape(t_all, kk)
        else:
            h_all, w_all, id_all = lax.all_gather(h_bf, ep_axis, axis=0, tiled=True), lax.all_gather(tw_f, ep_axis, axis=0, tiled=True), lax.all_gather(ti_i, ep_axis, axis=0, tiled=True)
        route_kw = {"topk_weights": w_all, "topk_ids": id_all, "routed_scale": float(routed_scale), "router_logits": None, "topk": None}
    else:
        lg_f32 = jnp.asarray(router_logits_loc, f32)
        n_exp = int(lg_f32.shape[1])
        if pack_logits_ag:
            pk = lax.all_gather(jnp.concatenate([lax.bitcast_convert_type(h_bf, jnp.uint16), lax.bitcast_convert_type(lg_f32, jnp.uint16).reshape(t_loc, 2 * n_exp)], axis=1), ep_axis, axis=0, tiled=True)
            h_all, lg_all = lax.bitcast_convert_type(pk[:, :hidden], bf16), lax.bitcast_convert_type(pk[:, hidden:].reshape(t_all, n_exp, 2), f32).reshape(t_all, n_exp)
        else:
            h_all, lg_all = lax.all_gather(h_bf, ep_axis, axis=0, tiled=True), lax.all_gather(lg_f32, ep_axis, axis=0, tiled=True)
        route_kw = {"router_logits": lg_all, "topk": int(topk), **({"routed_scale": float(routed_scale)} if routed_scale != 1.0 else {})}
    r_i32 = jnp.asarray(rank, jnp.int32).reshape(())
    s13_4, s2_4 = _scale_4d(s13, jnp), _scale_4d(s2, jnp)
    sw1s_r, sw2s_r = jnp.asarray(sw1s, f32).reshape(1, -1), jnp.asarray(sw2s, f32).reshape(1, -1)
    if zero_non_rank0_shared:
        is_r0 = r_i32 == jnp.int32(0)
        sw1s_r, sw2s_r = jnp.where(is_r0, sw1s_r, f32(0.0)), jnp.where(is_r0, sw2s_r, f32(0.0))
    sg_w = None if shared_gate_w is None else jnp.asarray(shared_gate_w, bf16).reshape(hidden, 1)
    return fused_moe_decode_lowtok(
        r_i32.reshape(1), h_all, w13, w2, s13_4.astype(f32), s2_4.astype(f32), sw1, sw1s_r, sw2, sw2s_r, sg_w,
        n_ranks=ep_s, expert_start=r_i32.reshape(1) * jnp.int32(n_loc_experts),
        scatter_rows=True, n_chunk=nc, q_block=qb, ep_axis=ep_axis, lowtok_opts=lowtok_opts, **route_kw,
    )


def _decode_rhs_quant_info(w13: Any, w2: Any, s13: Any, s2: Any, jnp: Any) -> Tuple[Any, Any, bool, Any, Any, bool]:
    f4_dt = jnp.float4_e2m1fn if "float4_e2m1fn" in dir(jnp) else None
    s13_4, s2_4 = _scale_4d(s13, jnp), _scale_4d(s2, jnp)
    if f4_dt is None and w13.dtype in (jnp.uint8, jnp.uint32) and w2.dtype in (jnp.uint8, jnp.uint32):
        return None, None, False, s13_4, s2_4, True
    if f4_dt is not None and w13.dtype == f4_dt and w2.dtype == f4_dt:
        return jnp.dtype(f4_dt), jnp.dtype(jnp.float8_e4m3fn), True, s13_4, s2_4, False
    if f4_dt is not None and w13.dtype == jnp.uint32 and w2.dtype == jnp.uint32:
        return jnp.dtype(f4_dt), None, True, s13_4, s2_4, False
    if w13.dtype == jnp.float8_e4m3fn and s13_4 is not None:
        can_lq = (int(w13.shape[1]) // max(1, int(s13_4.shape[1]))) >= 256
        return jnp.float8_e4m3fn, (jnp.float8_e4m3fn if can_lq else None), can_lq, s13_4, s2_4, False
    return None, None, False, s13_4, s2_4, False


def ep_moe_w4a8_decode_sc(
    h_loc: Any, topk_w: Any, topk_ids: Any, w13: Any, s13: Any, w2: Any, s2: Any, *,
    ep_axis: Optional[str], ep_size: int, activation: str = "silu", jax: Any = None, jnp: Any = None, lax: Any = None,
) -> Any:
    """Dual-core W4A8/FP8 sparse EP decode with packed AG, counting sort, and SparseCore gather-reduce."""
    if jax is None:
        import jax
    jnp, lax = _jnp_lax(jnp, jax.lax if lax is None else lax)
    from rtp_llm.tpu.worker.kernels.gmm import gmm_moe_adapter
    from rtp_llm.tpu.worker.kernels.gmm.combine_dispatch import counting_sort_positions
    from rtp_llm.tpu.worker.kernels.gmm.tokamax_adapter import tokamax_gmm_call
    from rtp_llm.tpu.worker.kernels.mxfp_moe.kernels import apply_moe_activation
    from rtp_llm.tpu.worker.kernels.mxfp_moe.spmd_ep_w4a8 import _dequant_packed_fp4_cpu, _weight_k_dim
    f32, bf16, i32 = jnp.float32, jnp.bfloat16, jnp.int32
    t_loc, hidden, ep_s = int(h_loc.shape[0]), int(h_loc.shape[1]), max(1, int(ep_size))
    if t_loc == 0:
        return jnp.zeros_like(h_loc)
    t_all, e_l, topk = t_loc * ep_s, int(w13.shape[0]), int(topk_ids.shape[1])
    rhs_q_dt, lhs_q_dt, maybe_qlhs, s13_4, s2_4, cpu_packed = _decode_rhs_quant_info(w13, w2, s13, s2, jnp)
    inter = int(w2.shape[1]) if (cpu_packed or rhs_q_dt is None) else int(w2.shape[1]) * gmm_moe_adapter.get_packing_factor(w2.dtype, rhs_q_dt)
    on_tpu = str(jax.default_backend()) == "tpu"
    n_slots = t_all * topk
    if ep_s > 1 and bool(ep_axis):
        ag = lax.all_gather(jnp.concatenate([lax.bitcast_convert_type(jnp.asarray(h_loc, bf16), jnp.uint16), lax.bitcast_convert_type(topk_w.astype(bf16), jnp.uint16), topk_ids.astype(jnp.uint16)], axis=1), ep_axis, axis=0, tiled=True)
        h_full, wts_flat, ids_flat, start = lax.bitcast_convert_type(ag[:, :hidden], bf16), lax.bitcast_convert_type(ag[:, hidden : hidden + topk], bf16).astype(f32).reshape(n_slots), ag[:, hidden + topk :].astype(i32).reshape(n_slots), lax.axis_index(ep_axis) * i32(e_l)
    else:
        h_full, wts_flat, ids_flat, start = jnp.asarray(h_loc, bf16), jnp.asarray(topk_w, f32).reshape(n_slots), jnp.asarray(topk_ids, i32).reshape(n_slots), i32(0)
    local_e = ids_flat - start
    is_loc = (local_e >= 0) & (local_e < e_l) & (wts_flat != f32(0.0))
    gs, sl_s = _sort_local_slots(jnp.where(is_loc, local_e, i32(e_l)), e_l, n_slots, counting_sort_positions, jnp, lax, cs_max=2048)
    n_loc = jnp.sum(gs, dtype=i32)
    pad_sl = 48 if t_all <= 128 else max(96, n_slots // (4 * ep_s))
    m_cap = min(n_slots, max(128, ((n_slots // ep_s + pad_sl + 127) // 128) * 128))
    pad_h = max(0, _weight_k_dim(w13, s13_4, rhs_q_dt, gmm_moe_adapter, cpu_packed) - hidden)
    h_in_pad = jnp.pad(h_full, ((0, 0), (0, pad_h))) if pad_h > 0 else h_full
    w13_r, s13_r = (_dequant_packed_fp4_cpu(w13, s13_4, jnp), None) if cpu_packed else (w13, s13_4)
    w2_r, s2_r = (_dequant_packed_fp4_cpu(w2, s2_4, jnp), None) if cpu_packed else (w2, s2_4)
    can_fuse = int(w13_r.shape[-1]) % 256 == 0
    gmm_kw = dict(rhs_bias=None, group_sizes=gs, out_dtype=bf16, zero_initialize=True, maybe_quantize_lhs=maybe_qlhs, lhs_quant_dtype=lhs_q_dt, rhs_quant_dtype=rhs_q_dt, use_tokamax=True, multi_core=True)

    def _run_cap(cap: int) -> Any:
        sl_m, valid = sl_s[:cap], jnp.arange(cap, dtype=i32) < n_loc
        tok_s = jnp.where(valid, sl_m // i32(topk), i32(0))
        out1 = tokamax_gmm_call(lhs=h_in_pad[tok_s], rhs=w13_r, rhs_scale=s13_r, fuse_act=(activation if can_fuse else None), **gmm_kw)
        if not can_fuse:
            out1 = apply_moe_activation(out1, activation=activation)
        out2 = tokamax_gmm_call(lhs=(out1 if int(out1.shape[1]) == inter else out1[:, :inter]), rhs=w2_r, rhs_scale=s2_r, fuse_act=None, **gmm_kw)[:, :hidden]
        if on_tpu and topk >= 2 and topk != 8 and (hidden % 128) == 0 and n_slots <= (1 << 20):
            from rtp_llm.tpu.worker.kernels.gmm.sparse_core import ragged_gather_reduce
            g_idx = jnp.zeros((n_slots + 1,), i32).at[jnp.where(valid, sl_m, i32(n_slots))].set(jnp.arange(cap, dtype=i32), mode="drop")[:n_slots]
            return ragged_gather_reduce(out2.astype(bf16), g_idx, jnp.where(is_loc, wts_flat, f32(0.0)), is_loc, topk).astype(bf16)
        upd = (out2.astype(f32) * jnp.where(valid, wts_flat[sl_m], f32(0.0))[:, None]).astype(bf16)
        return jnp.zeros((t_all + 1, hidden), bf16).at[jnp.where(valid, tok_s, i32(t_all))].add(upd, mode="drop")[:t_all]

    routed_full = lax.cond(n_loc <= m_cap, lambda _: _run_cap(m_cap), lambda _: _run_cap(n_slots), None) if m_cap < n_slots else _run_cap(n_slots)
    return (lax.psum_scatter(routed_full, ep_axis, scatter_dimension=0, tiled=True) if (ep_s > 1 and bool(ep_axis)) else routed_full).astype(h_loc.dtype)


def shared_expert_swiglu_decode(
    h_loc: Any, w_sgu: Any, s_sgu: Any, w_sd: Any, s_sd: Any, shared_gate_w: Any = None, *,
    i_s: int, w_is_nk: bool = False, clamp_limit: float = 0.0, jnp: Any = None, lax: Any = None,
) -> Any:
    """Zero-quant W8A16/BF16 shared-expert SwiGLU with optional clamp and sigmoid gate."""
    jnp, lax = _jnp_lax(jnp, lax)
    from rtp_llm.tpu.worker.modules.base.linear import fp8_decode_linear_w8a16
    from rtp_llm.tpu.worker.modules.base.norms import sigmoid, silu_mul
    f32, ih = jnp.float32, int(i_s)
    if type(w_sgu) in (tuple, list):
        w_sg, w_su = w_sgu
        s_sg, s_su = s_sgu if type(s_sgu) in (tuple, list) else (s_sgu, s_sgu)
        g_s = fp8_decode_linear_w8a16(h_loc, w_sg, s_sg, w_is_nk=w_is_nk, out_dtype=f32, jnp=jnp, lax=lax)
        u_s = fp8_decode_linear_w8a16(h_loc, w_su, s_su, w_is_nk=w_is_nk, out_dtype=f32, jnp=jnp, lax=lax)
    else:
        gu = fp8_decode_linear_w8a16(h_loc, w_sgu, s_sgu, w_is_nk=w_is_nk, out_dtype=f32, jnp=jnp, lax=lax)
        g_s, u_s = gu[..., :ih], gu[..., ih:]
    mid = silu_mul(g_s, u_s, clamp_limit=clamp_limit, jnp=jnp).astype(jnp.bfloat16 if h_loc.dtype == jnp.bfloat16 else f32)
    sh_out = fp8_decode_linear_w8a16(mid, w_sd, s_sd, w_is_nk=w_is_nk, out_dtype=f32, jnp=jnp, lax=lax)
    if shared_gate_w is not None:
        gate_logit = lax.dot_general(h_loc.astype(f32), jnp.asarray(shared_gate_w, f32).reshape(int(h_loc.shape[-1]), 1), (((h_loc.ndim - 1,), (0,)), ((), ())), preferred_element_type=f32)
        sh_out = sh_out * sigmoid(gate_logit, jnp=jnp)
    return sh_out.astype(h_loc.dtype)


def ragged_a2a_schedule(jnp: Any, lax: Any, topk_ids: Any, topk_w: Any, *, e_loc: int, ep_axis: str) -> Tuple[Any, ...]:
    """Compute contiguous sort order and ``ragged_all_to_all`` offset/size tables for EP MoE."""
    from rtp_llm.tpu.worker.kernels.moe_dispatch import _default_r2a_schedule
    return _default_r2a_schedule(jnp, lax, topk_ids, topk_w, e_loc=e_loc, ep_axis=ep_axis)


def _has_ragged_a2a(jax_mod: Any) -> bool:
    """Return True when ``jax_mod.lax.ragged_all_to_all`` is available."""
    if jax_mod is None or "lax" not in dir(jax_mod):
        return False
    lax_mod = jax_mod.lax
    return lax_mod is not None and "ragged_all_to_all" in dir(lax_mod) and lax_mod.ragged_all_to_all is not None


def _local_w4a8_prefill(
    h_loc: Any, topk_w: Any, topk_ids: Any, w13: Any, s13: Any, w2: Any, s2: Any, *,
    activation: str = "silu",
) -> Any:
    """Single-rank non-collective W4A8/FP8/BF16 MoE prefill matching ``ep_moe_w4a8_prefill`` semantics."""
    import jax.numpy as jnp
    from jax import lax
    from rtp_llm.tpu.worker.kernels.gmm import gmm_moe_adapter
    from rtp_llm.tpu.worker.kernels.gmm.combine_dispatch import counting_sort_positions
    from rtp_llm.tpu.worker.kernels.gmm.tokamax_adapter import tokamax_gmm_call
    from rtp_llm.tpu.worker.kernels.mxfp_moe.kernels import apply_moe_activation
    from rtp_llm.tpu.worker.kernels.mxfp_moe.spmd_ep_w4a8 import (
        _quant_act_fp8_row, _rhs_quant_info, _run_two_gmm, _weight_k_dim,
    )

    t_loc, hidden = int(h_loc.shape[0]), int(h_loc.shape[1])
    if t_loc == 0:
        return jnp.zeros_like(h_loc)
    e_l, topk = int(w13.shape[0]), int(topk_ids.shape[1])
    n_slots = t_loc * topk
    x_q, x_sc = _quant_act_fp8_row(h_loc, jnp)
    wts_flat, ids_flat = topk_w.reshape(-1).astype(jnp.float32), topk_ids.reshape(-1).astype(jnp.int32)
    is_local = (ids_flat >= 0) & (ids_flat < e_l) & (wts_flat != jnp.float32(0.0))
    key = jnp.where(is_local, ids_flat, jnp.int32(e_l))
    gs, sl_s = _sort_local_slots(key, e_l, n_slots, counting_sort_positions, jnp, lax, cs_max=8192)
    rhs_q_dt, lhs_q_dt, maybe_qlhs, s13_4, s2_4, cpu_packed = _rhs_quant_info(w13, w2, s13, s2, jnp)
    pad_h = max(0, _weight_k_dim(w13, s13_4, rhs_q_dt, gmm_moe_adapter, cpu_packed) - hidden)
    tok_s = sl_s // jnp.int32(topk)
    h_s = (x_q[tok_s].astype(jnp.bfloat16) * x_sc[tok_s]).astype(jnp.bfloat16)
    if pad_h > 0:
        h_s = jnp.pad(h_s, ((0, 0), (0, pad_h)))
    out2 = _run_two_gmm(
        h_s, w13, s13_4, w2, s2_4, gs, activation, rhs_q_dt, lhs_q_dt, maybe_qlhs, cpu_packed,
        tokamax_gmm_call, apply_moe_activation, jnp,
    )[:, :hidden]
    valid_c = jnp.arange(n_slots, dtype=jnp.int32) < jnp.sum(gs, dtype=jnp.int32)
    wts_c = jnp.where(valid_c, wts_flat[sl_s], jnp.float32(0.0))
    tok_dst = jnp.where(valid_c, tok_s, jnp.int32(t_loc))
    upd = (out2.astype(jnp.float32) * wts_c[:, None]).astype(jnp.bfloat16)
    return jnp.zeros((t_loc + 1, hidden), jnp.bfloat16).at[tok_dst].add(upd, mode="drop")[:t_loc].astype(h_loc.dtype)


def _ragged_prefill_m_cap(buf_cap: int, n_ranks: int, m_cap: Optional[int] = None) -> int:
    """Compute compacted row capacity ``m_cap`` (aligned to 128, <= ``buf_cap``) for FP8 EP ragged prefill."""
    if m_cap is not None:
        return min(buf_cap, max(1, int(m_cap)))
    n_pair = (buf_cap + max(1, n_ranks) - 1) // max(1, n_ranks)
    headroom = max(128, n_pair // 4)
    return min(buf_cap, max(128, ((n_pair + headroom + 127) // 128) * 128))


def fp8_ep_moe_prefill_ragged(
    jnp: Any, lax: Any, h_loc: Any, topk_w: Any, topk_ids: Any, w13: Any, w2: Any, s13: Any, s2: Any, *,
    ep_axis: str, ep_size: int, activation: str = "silu", m_cap: Optional[int] = None,
    model_key: str = "", skew_expected: bool = False,
) -> Any:
    """Sparse ``jax.lax.ragged_all_to_all`` + ``tokamax_gmm_call`` FP8 EP MoE prefill with ``m_cap`` compaction."""
    import jax
    if int(h_loc.shape[0]) == 0:
        return jnp.zeros((0, int(h_loc.shape[1])), dtype=jnp.float32)
    from rtp_llm.tpu.worker.kernels.gmm.tokamax_adapter import tokamax_gmm_call
    from rtp_llm.tpu.worker.kernels.mxfp_moe.kernels import apply_moe_activation
    from rtp_llm.tpu.worker.modules.base.linear import quantize_act_fp8
    if str(jax.default_backend()) != "tpu" or not _has_ragged_a2a(jax) or int(ep_size) <= 1 or not ep_axis:
        return w4a8_ep_moe_prefill_dispatch(h_loc, topk_w, topk_ids, w13, s13, w2, s2, ep_axis=(ep_axis or ""), ep_size=int(ep_size), activation=activation)
    f32, bf16, i32, f8 = jnp.float32, jnp.bfloat16, jnp.int32, jnp.float8_e4m3fn
    e_loc, t_loc, h_dim, topk = int(w13.shape[0]), int(h_loc.shape[0]), int(h_loc.shape[1]), int(topk_ids.shape[1])
    inter = int(w2.shape[1])
    s13_4, s2_4 = _scale_4d(s13, jnp), _scale_4d(s2, jnp)
    ep_s = int(ep_size)
    if m_cap is None and t_loc * ep_s >= 512:
        from rtp_llm.tpu.worker.kernels.moe_dispatch import DEFAULT_MOE_DISPATCHER, MoeForwardInputs
        spec = _moe_spec(
            model_key=model_key, phase="prefill", w13=w13, s13=s13_4, total_tokens=t_loc * ep_s, hidden=h_dim, inter=inter,
            n_experts=e_loc * ep_s, topk=topk, ep_size=ep_s, ep_axis=ep_axis, layout="cp_ep",
            is_tpu=True, sharded_tokens=True, skew_expected=skew_expected, jnp=jnp,
        )
        if DEFAULT_MOE_DISPATCHER.select(spec).backend == "tpu_inf_gmm_fused_rs":
            return DEFAULT_MOE_DISPATCHER.forward(
                MoeForwardInputs(h_local=h_loc, w13=w13, w2=w2, s13=s13_4, s2=s2_4, topk_weights=topk_w, topk_ids=topk_ids, activation=activation),
                spec,
            ).astype(f32)
    n_pair = t_loc * topk
    _, s_eid, s_tok, s_wt, n_ranks, send_sz, in_off, out_off, recv_sz, recv_off, back_off = ragged_a2a_schedule(jnp, lax, topk_ids, topk_w, e_loc=e_loc, ep_axis=ep_axis)
    x_q, x_sc_f32 = quantize_act_fp8(h_loc, jnp=jnp)
    x_sc, buf_cap = x_sc_f32.astype(bf16), n_ranks * n_pair
    if (h_dim % 4) == 0:
        w_q32 = h_dim // 4
        w_pad = ((w_q32 + 2 + 31) // 32) * 32
        pk_in = jnp.zeros((n_pair, w_pad), jnp.uint32)
        pk_in = pk_in.at[:, :w_q32].set(lax.bitcast_convert_type(x_q[s_tok].reshape(n_pair, w_q32, 4), jnp.uint32))
        pk_in = pk_in.at[:, w_q32].set(lax.bitcast_convert_type(x_sc[s_tok, 0], jnp.uint16).astype(jnp.uint32))
        pk_in = pk_in.at[:, w_q32 + 1].set(lax.bitcast_convert_type(s_eid, jnp.uint32))
        recv_pk = lax.ragged_all_to_all(pk_in, jnp.zeros((buf_cap, w_pad), jnp.uint32), in_off, send_sz, out_off, recv_sz, axis_name=ep_axis)
        recv_xq = lax.bitcast_convert_type(lax.bitcast_convert_type(recv_pk[:, :w_q32], jnp.uint8).reshape(buf_cap, h_dim), f8)
        recv_xs = lax.bitcast_convert_type(recv_pk[:, w_q32 : w_q32 + 1].astype(jnp.uint16), bf16)
        recv_eid = lax.bitcast_convert_type(recv_pk[:, w_q32 + 1], i32)
    else:
        recv_xq = lax.ragged_all_to_all(x_q[s_tok], jnp.zeros((buf_cap, h_dim), f8), in_off, send_sz, out_off, recv_sz, axis_name=ep_axis)
        recv_xs = lax.ragged_all_to_all(x_sc[s_tok], jnp.ones((buf_cap, 1), bf16), in_off, send_sz, out_off, recv_sz, axis_name=ep_axis)
        recv_eid = lax.ragged_all_to_all(s_eid, jnp.zeros((buf_cap,), i32), in_off, send_sz, out_off, recv_sz, axis_name=ep_axis)
    total_recv = jnp.sum(recv_sz, dtype=i32)
    cap_eff = _ragged_prefill_m_cap(buf_cap, n_ranks, m_cap)
    mid_cap = min(buf_cap, ((cap_eff * 2 + 127) // 128) * 128) if m_cap is None else buf_cap

    def _run_cap(cap: int) -> Any:
        valid = jnp.arange(cap, dtype=i32) < total_recv
        sort_key = jnp.where(valid, recv_eid[:cap], i32(e_loc))
        r_order = jnp.argsort(sort_key, stable=True)
        group_sizes = jnp.bincount(sort_key, length=e_loc + 1)[:e_loc].astype(i32)
        xq_sorted = recv_xq[:cap][r_order]
        xs_sorted = recv_xs[:cap][r_order].astype(f32)
        raw1 = tokamax_gmm_call(
            lhs=xq_sorted, rhs=w13, rhs_scale=s13_4, rhs_bias=None, group_sizes=group_sizes,
            fuse_act=None, out_dtype=bf16, maybe_quantize_lhs=False, lhs_quant_dtype=None,
            rhs_quant_dtype=f8, use_tokamax=True, multi_core=True,
        )
        out1 = apply_moe_activation(raw1.astype(f32) * xs_sorted, activation=activation).astype(bf16)
        gmm_kw = dict(rhs_bias=None, group_sizes=group_sizes, out_dtype=bf16, maybe_quantize_lhs=True, lhs_quant_dtype=f8, rhs_quant_dtype=f8, use_tokamax=True, multi_core=True)
        y_sorted = tokamax_gmm_call(lhs=(out1 if int(out1.shape[1]) == inter else out1[:, :inter]), rhs=w2, rhs_scale=s2_4, fuse_act=None, **gmm_kw)
        y_s = jnp.where(valid[:, None], y_sorted, bf16(0.0))
        y_u = y_s[jnp.argsort(r_order)]
        return jnp.concatenate([y_u, jnp.zeros((buf_cap - cap, h_dim), dtype=bf16)], axis=0) if cap < buf_cap else y_u

    if cap_eff < mid_cap < buf_cap:
        b_idx = jnp.where(total_recv <= cap_eff, i32(0), jnp.where(total_recv <= mid_cap, i32(1), i32(2)))
        y_recv = lax.switch(b_idx, (lambda _: _run_cap(cap_eff), lambda _: _run_cap(mid_cap), lambda _: _run_cap(buf_cap)), None)
    else:
        y_recv = lax.cond(total_recv <= cap_eff, lambda _: _run_cap(cap_eff), lambda _: _run_cap(buf_cap), None) if cap_eff < buf_cap else _run_cap(buf_cap)
    y_back = lax.ragged_all_to_all(y_recv, jnp.zeros((n_pair, h_dim), bf16), recv_off, recv_sz, back_off, send_sz, axis_name=ep_axis)
    return jnp.zeros((t_loc, h_dim), dtype=f32).at[s_tok].add(y_back.astype(f32) * s_wt[:, None])


def w4a8_ep_moe_prefill_dispatch(
    h_loc: Any, topk_w: Any, topk_ids: Any, w13: Any, s13: Any, w2: Any, s2: Any, *,
    ep_axis: str, ep_size: int, activation: str = "silu", min_cap: int = 2048,
    use_sc_gather: bool = True, use_sc_reduce: bool = True, prefer_ragged_a2a: bool = True,
) -> Any:
    """Dispatch W4A8/MXFP4 EP prefill to ``ep_dispatch_mxfp8_ragged_a2a`` on TPU or packed-AG fallback."""
    import jax, jax.numpy as jnp
    if int(h_loc.shape[0]) == 0:
        return jnp.zeros_like(h_loc)
    from rtp_llm.tpu.worker.kernels.mxfp_moe import ep_moe_w4a8_prefill
    if int(ep_size) <= 1 or not ep_axis:
        return _local_w4a8_prefill(h_loc, topk_w, topk_ids, w13, s13, w2, s2, activation=activation)
    f4_dt = jnp.float4_e2m1fn if "float4_e2m1fn" in dir(jnp) else None
    hidden, inter = int(h_loc.shape[1]), int(w2.shape[1])
    if prefer_ragged_a2a and str(jax.default_backend()) == "tpu" and _has_ragged_a2a(jax) and f4_dt is not None and w13.dtype == f4_dt and (hidden % 32) == 0 and (inter % 32) == 0 and s13 is not None and s2 is not None:
        from rtp_llm.tpu.worker.kernels.mxfp_moe.ep_dispatch import ep_dispatch_mxfp8_ragged_a2a
        is_blk = s13.dtype in (jnp.bfloat16, jnp.float32)
        if is_blk:
            from rtp_llm.tpu.worker.kernels.moe_dispatch import DEFAULT_MOE_DISPATCHER
            spec = _moe_spec(
                model_key="", phase="prefill", w13=w13, s13=s13, total_tokens=int(h_loc.shape[0]) * int(ep_size),
                hidden=hidden, inter=inter, n_experts=int(w13.shape[0]) * int(ep_size), topk=int(topk_ids.shape[1]),
                ep_size=int(ep_size), ep_axis=ep_axis, is_tpu=True, sharded_tokens=True, jnp=jnp,
            )
            qb256 = DEFAULT_MOE_DISPATCHER.select(spec).use_qb256_requant
            g_mode = ("tokamax_b256_fused" if qb256 else "tokamax_fused") if ((2 * inter) % 256 == 0) else ("tokamax_b256" if qb256 else "tokamax")
        else:
            g_mode = "pallas_gmm"
        return ep_dispatch_mxfp8_ragged_a2a(h_loc, topk_ids, topk_w, w13, s13, w2, s2, ep_axis_name=ep_axis, activation=activation, rhs_layout="kn", gemm_mode=g_mode, out_dtype=jnp.float32)
    return ep_moe_w4a8_prefill(h_loc, topk_w, topk_ids, w13, s13, w2, s2, ep_axis=ep_axis, ep_size=int(ep_size), activation=activation, min_cap=int(min_cap), use_sc_gather=use_sc_gather, use_sc_reduce=use_sc_reduce)


def _dequant_expert_2d(w: Any, s: Optional[Any], jax: Any, jnp: Any) -> Any:
    f32 = jnp.float32
    if s is None:
        return jnp.asarray(w, f32)
    wf = jax.lax.bitcast_convert_type(w, jnp.float8_e4m3fn) if w.dtype == jnp.uint8 else w
    sf = jnp.asarray(s, f32)
    if sf.ndim <= 1 or (sf.ndim == 2 and (sf.shape[0] == 1 or sf.shape[1] == 1)):
        return wf.astype(f32) * sf
    r, c, sr, sc = int(wf.shape[0]), int(wf.shape[1]), int(sf.shape[0]), int(sf.shape[1])
    br, bc = (128 if sr == (r + 127) // 128 else max(1, (r + sr - 1) // sr)), (128 if sc == (c + 127) // 128 else max(1, (c + sc - 1) // sc))
    return wf.astype(f32) * jnp.repeat(jnp.repeat(sf, br, axis=0)[:r], bc, axis=1)[:, :c]


def _moe_local_fori(
    h_raw: Any, wts_full: Any, ids_full: Any, exp_start: Any, *, w13: Any, w2: Any, s13: Any, s2: Any, w1: Any, w3: Any,
    clamp_limit: float, gmm_rhs_pre: bool, jax: Any, jnp: Any,
) -> Any:
    from rtp_llm.tpu.worker.modules.base.norms import silu_mul
    f32, e_local = jnp.float32, int(w13.shape[0] if w13 is not None else w1.shape[0])

    def _body(e: Any, acc: Any) -> Any:
        mask = ids_full == (exp_start + e)
        def _hit(_: None) -> Any:
            wt = jnp.sum(jnp.where(mask, wts_full.astype(f32), f32(0.0)), axis=-1, keepdims=True)
            hf = h_raw.astype(f32)
            if w13 is not None:
                we13, we2 = _dequant_expert_2d(w13[e], None if s13 is None else s13[e], jax, jnp), _dequant_expert_2d(w2[e], None if s2 is None else s2[e], jax, jnp)
                gu = (hf @ we13) if gmm_rhs_pre else (hf @ we13.T)
                half = int(gu.shape[-1]) // 2
                out_e = silu_mul(gu[:, :half], gu[:, half:], clamp_limit=clamp_limit, jnp=jnp) @ (we2 if gmm_rhs_pre else we2.T)
            else:
                out_e = silu_mul(hf @ jnp.asarray(w1[e], f32).T, hf @ jnp.asarray(w3[e], f32).T, clamp_limit=clamp_limit, jnp=jnp) @ jnp.asarray(w2[e], f32).T
            return acc + out_e * wt
        return jax.lax.cond(jnp.any(mask), _hit, lambda _: acc, operand=None)

    return jax.lax.fori_loop(0, e_local, _body, jnp.zeros(h_raw.shape, dtype=f32))


def ep_moe_allgather_gmm(
    h_local: Any, topk_w: Any, topk_ids: Any, w13: Any, w2: Any, s13: Any = None, s2: Any = None, *,
    ep_axis: Optional[Any] = None, ep_size: int = 1, tp_axis: Optional[str] = None, tp_size: int = 1,
    n_routed: int = 0, activation: str = "silu", clamp_limit: float = 0.0, h_scale: Optional[Any] = None,
    w1: Any = None, w3: Any = None, gmm_rhs_pre: bool = True, use_m_cap_compact: bool = True,
    sharded_tokens: Optional[bool] = None, model_key: str = "", skew_expected: bool = False, router_logits: Any = None,
) -> Any:
    """Unified EP MoE AllGather + ``m_cap`` counting-sort GMM fast path with ``fori_loop`` fallback."""
    import jax, jax.numpy as jnp
    from jax import lax
    from rtp_llm.tpu.worker.runtime import spmd_mesh as sp
    f32, bf16, i32 = jnp.float32, jnp.bfloat16, jnp.int32
    deq = lambda x_s, s_s: x_s if s_s is None else (x_s.astype(bf16) * s_s.astype(bf16))

    if w13 is not None and str(jax.default_backend()) == "tpu" and gmm_rhs_pre and w1 is None and w3 is None and h_scale is None and clamp_limit == 0.0:
        ep_s, t_loc, hidden = max(1, int(ep_size)), int(h_local.shape[0]), int(h_local.shape[1])
        is_sharded = (ep_s > 1 and bool(ep_axis) and ep_axis != tp_axis) if sharded_tokens is None else bool(sharded_tokens)
        is_tp_ep = tp_axis is not None and int(tp_size) > 1 and ep_axis == tp_axis
        if ep_s > 1 and bool(ep_axis) and is_sharded and not is_tp_ep and t_loc > 0:
            from rtp_llm.tpu.worker.kernels.gmm import gmm_moe_adapter
            from rtp_llm.tpu.worker.kernels.moe_dispatch import DEFAULT_MOE_DISPATCHER, MoeForwardInputs
            e_local, t_glob = int(w13.shape[0]), t_loc * ep_s
            f4_dt = jnp.float4_e2m1fn if "float4_e2m1fn" in dir(jnp) else None
            q_dt = f4_dt if (f4_dt is not None and (w13.dtype in (jnp.uint8, jnp.uint32) or w13.dtype == f4_dt)) else None
            inter = int(w2.shape[1]) * (gmm_moe_adapter.get_packing_factor(w2.dtype, q_dt) if q_dt is not None else 1)
            spec = _moe_spec(
                model_key=model_key, phase=("decode" if t_glob <= 128 else "prefill"), w13=w13, s13=s13,
                total_tokens=t_glob, hidden=hidden, inter=inter, n_experts=(int(n_routed) if int(n_routed) > 0 else e_local * ep_s),
                topk=int(topk_ids.shape[1]), ep_size=ep_s, ep_axis=ep_axis, tp_size=int(tp_size), tp_axis=tp_axis,
                layout="cp_ep", is_tpu=True, sharded_tokens=True, skew_expected=skew_expected, jnp=jnp,
            )
            if DEFAULT_MOE_DISPATCHER.select(spec).backend in ("tpu_inf_moe_lowtok", "tpu_inf_gmm_fused_rs"):
                return DEFAULT_MOE_DISPATCHER.forward(
                    MoeForwardInputs(h_local=h_local, w13=w13, w2=w2, s13=s13, s2=s2, router_logits=router_logits, topk_weights=topk_w, topk_ids=topk_ids, activation=activation),
                    spec,
                ).astype(h_local.dtype)

    def _local(h_full: Any, wts_full: Any, ids_full: Any, ep_rank: Any) -> Any:
        if w13 is not None and str(jax.default_backend()) == "tpu" and gmm_rhs_pre:
            try:
                from rtp_llm.tpu.worker.kernels.gmm import combine_dispatch, fused_moe_gmm_local, gmm_moe_adapter, tokamax_adapter
                e_local = int(w13.shape[0])
                h_in, exp_start = (h_full if h_scale is not None else h_full.astype(bf16)), (ep_rank * i32(e_local)).astype(i32)
                f4_dt = jnp.float4_e2m1fn if "float4_e2m1fn" in dir(jnp) else None
                w13_bits = jax.dtypes.itemsize_bits(w13.dtype) if "itemsize_bits" in dir(jax.dtypes) else (4 if (f4_dt is not None and w13.dtype == f4_dt) else 8)
                is_fp4_w = jnp.issubdtype(w13.dtype, jnp.floating) and w13_bits == 4
                is_fp8_w = w13.dtype == jnp.float8_e4m3fn and s13 is not None
                q_dt = f4_dt if (f4_dt is not None and (w13.dtype in (jnp.uint8, jnp.uint32) or is_fp4_w)) else None
                kw_lhs = {"lhs_quant_dtype": jnp.dtype(jnp.float8_e4m3fn)} if (is_fp4_w or is_fp8_w) else {}
                _call_gmm = lambda hx, wts, ids, tk: fused_moe_gmm_local(hx, w13, w2, s13, s2, wts.astype(f32), ids.astype(i32), topk=tk, activation=activation, experts_start=exp_start, num_experts=e_local, rhs_quant_dtype=q_dt, use_tokamax=True, multi_core=True).astype(f32)
                t_glob, k_top = int(h_in.shape[0]), int(wts_full.shape[-1])
                ep = max(1, int(n_routed or (e_local * max(1, int(ep_size)))) // max(1, e_local))
                m_cap = min(t_glob * k_top, max(5120 if t_glob >= 4096 else 64, (((3 * t_glob * k_top) // (2 * ep) + 127) // 128) * 128))
                if use_m_cap_compact and ep > 1 and t_glob * k_top > 32 and m_cap < t_glob * k_top:
                    loc_id, wts_f = ids_full.astype(i32).reshape(-1) - exp_start, wts_full.astype(f32).reshape(-1)
                    valid = (loc_id >= 0) & (loc_id < e_local)
                    pos, counts = combine_dispatch.counting_sort_positions(jnp.where(valid, loc_id, e_local), e_local + 1)
                    if pos is not None:
                        gs, n_loc, s13_4, s2_4 = counts[:e_local], jnp.sum(counts[:e_local]), _scale_4d(s13, jnp), _scale_4d(s2, jnp)

                        def _run_c(_: None) -> Any:
                            dst = jnp.where(valid & (pos < m_cap), pos, m_cap)
                            tok_c = jnp.full((m_cap,), t_glob, i32).at[dst].set(jnp.repeat(jnp.arange(t_glob, dtype=i32), k_top), mode="drop")
                            wts_c = jnp.zeros((m_cap,), f32).at[dst].set(wts_f, mode="drop")
                            ts = jnp.minimum(tok_c, t_glob - 1)
                            x_c = deq(h_in[ts], None if h_scale is None else h_scale[ts])
                            h_dim = int(x_c.shape[1])
                            pad_h = int(w13.shape[1]) * gmm_moe_adapter.get_packing_factor(w13.dtype, q_dt) - h_dim
                            g_kw = dict(rhs_bias=None, group_sizes=gs, zero_initialize=False, maybe_quantize_lhs=True, rhs_quant_dtype=q_dt, use_tokamax=True, multi_core=True, **kw_lhs)
                            g1 = tokamax_adapter.tokamax_gmm_call(lhs=(jnp.pad(x_c, ((0, 0), (0, pad_h))) if pad_h > 0 else x_c), rhs=w13, rhs_scale=s13_4, fuse_act=activation, **g_kw)
                            g2 = tokamax_adapter.tokamax_gmm_call(lhs=g1[:, : int(w2.shape[1]) * gmm_moe_adapter.get_packing_factor(w2.dtype, q_dt)], rhs=w2, rhs_scale=s2_4, fuse_act=None, out_dtype=x_c.dtype, **g_kw)
                            upd = jnp.where((jnp.arange(m_cap, dtype=i32) < n_loc)[:, None], g2[:, :h_dim].astype(bf16) * wts_c[:, None].astype(bf16), bf16(0.0))
                            return jnp.zeros((t_glob, h_dim), bf16).at[tok_c].add(upd, mode="drop").astype(f32)

                        return lax.cond(n_loc <= m_cap, _run_c, lambda _: _call_gmm(deq(h_in, h_scale), wts_full, ids_full, k_top), None)
                return _call_gmm(deq(h_in, h_scale), wts_full, ids_full, k_top)
            except ImportError:
                pass
        e_local = int(w13.shape[0] if w13 is not None else w1.shape[0])
        return _moe_local_fori(deq(h_full, h_scale), wts_full, ids_full, ep_rank * i32(e_local), w13=w13, w2=w2, s13=s13, s2=s2, w1=w1, w3=w3, clamp_limit=clamp_limit, gmm_rhs_pre=gmm_rhs_pre, jax=jax, jnp=jnp)

    if int(ep_size) > 1 and bool(ep_axis):
        if tp_axis is not None and int(tp_size) > 1 and ep_axis == tp_axis:
            return lax.psum(_local(h_local, topk_w, topk_ids, lax.axis_index(ep_axis)), ep_axis).astype(h_local.dtype)
        return sp.ep_moe_allgather_psum_scatter(h_local.astype(bf16) if str(jax.default_backend()) == "tpu" else h_local, topk_w, topk_ids, _local, ep_axis).astype(h_local.dtype)
    return _local(h_local, topk_w, topk_ids, i32(0)).astype(h_local.dtype)
