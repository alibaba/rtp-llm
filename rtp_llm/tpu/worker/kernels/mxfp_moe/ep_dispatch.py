"""MXFP8 EP dispatch & combine helpers (quantize-before-ICI, -48.4% ICI bytes)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from rtp_llm.tpu.worker.runtime.spmd_mesh import shard_map_compat

from .kernels import mxfp_moe_ffn
from .quantize import MXFP_GROUP_SIZE, full_e8m0_unit, quantize_mxfp8_g32

__all__ = [
    "compute_topk_routing", "ep_combine_tokens", "ep_dispatch_mxfp8_allgather", "ep_dispatch_mxfp8_ragged_a2a",
    "ici_bytes_saved_report", "mxfp_ep_moe_forward", "quantize_for_ep_dispatch",
]


def ici_bytes_saved_report(num_tokens: int, hidden: int) -> Dict[str, float]:
    """Return exact ICI payload bytes for BF16 vs MXFP8 (e4m3fn + e8m0 g32)."""
    bf16_bytes = float(num_tokens * hidden * 2)
    mxfp8_bytes = float(num_tokens * (hidden + hidden // MXFP_GROUP_SIZE))
    saved = bf16_bytes - mxfp8_bytes
    pct = 100.0 * saved / max(bf16_bytes, 1.0)
    return {
        "bf16_bytes": bf16_bytes, "mxfp8_bytes": mxfp8_bytes, "bytes_per_elem_bf16": 2.0,
        "bytes_per_elem_mxfp8": mxfp8_bytes / max(num_tokens * hidden, 1), "reduction_pct": pct,
    }


def quantize_for_ep_dispatch(x_bf16: Any) -> Tuple[Any, Any]:
    """Quantize local tokens ``[T_loc, H]`` to MXFP8 ``(xq e4m3fn, xs e8m0 g32)`` before EP ICI."""
    return quantize_mxfp8_g32(x_bf16)


def compute_topk_routing(
    logits: Any, topk: int, *, scoring_func: str = "softmax", router_bias: Optional[Any] = None,
    routed_scaling: float = 1.0, norm_topk_prob: bool = True,
) -> Tuple[Any, Any]:
    """Compute top-k expert IDs & routing weights (supports bias & sqrtsoftplus)."""
    import jax
    import jax.numpy as jnp

    x = logits.astype(jnp.float32)
    mode = scoring_func.strip().lower()
    if mode == "softmax":
        scores = jax.nn.softmax(x, axis=-1)
    elif mode == "sigmoid":
        scores = jax.nn.sigmoid(x)
    elif mode == "sqrtsoftplus":
        scores = jnp.sqrt(jax.nn.softplus(x))
    else:
        raise ValueError(f"Unsupported scoring_func: {scoring_func!r}")

    sel_scores = scores + router_bias.astype(jnp.float32)[None, :] if router_bias is not None else scores
    _, topk_ids = jax.lax.top_k(sel_scores, topk)
    topk_weights = jnp.take_along_axis(scores, topk_ids, axis=-1)
    if norm_topk_prob:
        topk_weights = topk_weights / (jnp.sum(topk_weights, axis=-1, keepdims=True) + jnp.float32(1e-20))
    topk_weights = topk_weights * jnp.float32(routed_scaling)
    return topk_ids.astype(jnp.int32), topk_weights.astype(jnp.float32)


def _bucket_sorted_tokens_3d(
    xq_all: Any, xs_all: Any, ids_all: Any, wts_all: Any, ep_idx: Any, e_loc: int, m_bucket: int,
) -> Tuple[Any, Any, Any, Any, Any, Any]:
    """Sort & scatter cross-rank tokens into local ``[E_loc, M_bucket, H]`` buffers."""
    import jax.numpy as jnp

    t_glob, topk = int(ids_all.shape[0]), int(ids_all.shape[1])
    h_dim = int(xq_all.shape[-1])
    h_grp = int(xs_all.shape[-1])
    n_pairs = t_glob * topk

    flat_ids = ids_all.reshape(-1)
    flat_wts = wts_all.astype(jnp.float32).reshape(-1)
    flat_tok = jnp.repeat(jnp.arange(t_glob, dtype=jnp.int32), topk)

    is_loc = (flat_ids >= ep_idx * e_loc) & (flat_ids < (ep_idx + 1) * e_loc)
    loc_e = jnp.where(is_loc, flat_ids - ep_idx * e_loc, jnp.int32(e_loc))
    order = jnp.argsort(loc_e, stable=True)
    sorted_e = loc_e[order]
    sorted_tok = flat_tok[order]
    sorted_wt = flat_wts[order]

    group_sizes = jnp.bincount(sorted_e, length=e_loc + 1)[:e_loc].astype(jnp.int32)
    starts = jnp.concatenate([jnp.cumsum(group_sizes) - group_sizes, jnp.array([n_pairs], dtype=jnp.int32)])
    slot = jnp.arange(n_pairs, dtype=jnp.int32) - starts[sorted_e]
    valid = (sorted_e < e_loc) & (slot < m_bucket)

    safe_e = jnp.where(valid, sorted_e, jnp.int32(e_loc))
    safe_s = jnp.where(valid, slot, jnp.int32(0))
    src_xq = jnp.where(valid[:, None], xq_all[sorted_tok], jnp.zeros((1, h_dim), dtype=xq_all.dtype))
    src_xs = jnp.where(valid[:, None], xs_all[sorted_tok], full_e8m0_unit((1, h_grp), xs_all.dtype))

    xq_3d = jnp.zeros((e_loc + 1, m_bucket, h_dim), dtype=xq_all.dtype).at[safe_e, safe_s].set(src_xq)[:e_loc]
    xs_3d = full_e8m0_unit((e_loc + 1, m_bucket, h_grp), xs_all.dtype).at[safe_e, safe_s].set(src_xs)[:e_loc]
    return xq_3d, xs_3d, safe_e, safe_s, valid, (sorted_tok, sorted_wt)


def ep_combine_tokens(
    y_pairs: Any, pair_tok_idx: Any, pair_weights: Any, valid_mask: Any, t_total: int, *, ep_axis_name: str,
) -> Any:
    """Weighted unpermute into ``[T_total, H]`` and ``psum_scatter`` back to ``[T_loc, H]``."""
    import jax
    import jax.numpy as jnp

    h_dim = int(y_pairs.shape[-1])
    scaled = jnp.where(valid_mask[:, None], y_pairs.astype(jnp.float32) * pair_weights[:, None], jnp.float32(0.0))
    out_glob = jnp.zeros((t_total, h_dim), dtype=jnp.float32).at[pair_tok_idx].add(scaled)
    return jax.lax.psum_scatter(out_glob, ep_axis_name, scatter_dimension=0, tiled=True)


def ep_dispatch_mxfp8_allgather(
    x_loc: Any, topk_ids_loc: Any, topk_weights_loc: Any, w_gate_up_q: Any, w_gate_up_s: Any, w_down_q: Any,
    w_down_s: Any, *, ep_axis_name: str = "ep", activation: str = "silu", rhs_layout: str = "nk",
    gemm_mode: str = "auto", bucket_capacity: Optional[int] = None, use_sparse_core: Optional[bool] = None,
    out_dtype: Any = None,
) -> Any:
    """Quantize-before-AllGather MXFP8 EP MoE dispatch + compute + psum_scatter combine."""
    import jax
    import jax.numpy as jnp

    if out_dtype is None:
        out_dtype = x_loc.dtype
    if int(x_loc.shape[0]) == 0:
        return jnp.zeros(x_loc.shape, dtype=out_dtype)
    e_loc = int(w_gate_up_q.shape[0])
    ep_idx = jax.lax.axis_index(ep_axis_name)
    ep_size = jax.lax.psum(jnp.int32(1), ep_axis_name)
    xq_loc, xs_loc = quantize_for_ep_dispatch(x_loc)

    xq_all = jax.lax.all_gather(xq_loc, ep_axis_name, axis=0, tiled=True)
    xs_all = jax.lax.all_gather(xs_loc, ep_axis_name, axis=0, tiled=True)
    ids_all = jax.lax.all_gather(topk_ids_loc, ep_axis_name, axis=0, tiled=True)
    wts_all = jax.lax.all_gather(topk_weights_loc, ep_axis_name, axis=0, tiled=True)
    t_glob = int(xq_all.shape[0])
    topk = int(ids_all.shape[1])

    sel = gemm_mode.lower()
    if sel == "auto":
        sel = "scaled_matmul" if t_glob <= 16 else "tokamax"

    if sel == "scaled_matmul":
        m_bucket = int(bucket_capacity) if bucket_capacity is not None else t_glob
        xq_3d, xs_3d, safe_e, safe_s, valid, (sorted_tok, sorted_wt) = _bucket_sorted_tokens_3d(
            xq_all, xs_all, ids_all, wts_all, ep_idx, e_loc, m_bucket
        )
        y_3d = mxfp_moe_ffn(
            xq_3d, xs_3d, w_gate_up_q, w_gate_up_s, w_down_q, w_down_s,
            activation=activation, rhs_layout=rhs_layout, mode="scaled_matmul", out_dtype=jnp.float32,
        )
        y_pairs = y_3d[jnp.minimum(safe_e, e_loc - 1), safe_s]
        return ep_combine_tokens(
            y_pairs, sorted_tok, sorted_wt, valid, t_glob, ep_axis_name=ep_axis_name
        ).astype(out_dtype)

    flat_ids, flat_wts = ids_all.reshape(-1), wts_all.astype(jnp.float32).reshape(-1)
    flat_tok = jnp.repeat(jnp.arange(t_glob, dtype=jnp.int32), topk)
    is_loc = (flat_ids >= ep_idx * e_loc) & (flat_ids < (ep_idx + 1) * e_loc)
    loc_e = jnp.where(is_loc, flat_ids - ep_idx * e_loc, jnp.int32(e_loc))
    order = jnp.argsort(loc_e, stable=True)
    sorted_e, sorted_tok, sorted_wt = loc_e[order], flat_tok[order], flat_wts[order]
    group_sizes = jnp.bincount(sorted_e, length=e_loc + 1)[:e_loc].astype(jnp.int32)
    use_sc = (
        (t_glob >= 1024 and jax.default_backend() == "tpu" and int(xq_all.shape[0]) % 4 == 0 and int(xq_all.shape[1]) % 128 == 0)
        if use_sparse_core is None
        else bool(use_sparse_core)
    )
    if use_sc and jax.default_backend() == "tpu":
        try:
            from rtp_llm.tpu.worker.kernels.gmm.sparse_core import ragged_gather_reduce, ragged_gather_v2
        except ImportError:
            ragged_gather_v2 = None
            ragged_gather_reduce = None
        if ragged_gather_v2 is not None and ragged_gather_reduce is not None:
            tot_loc = jnp.sum(group_sizes, dtype=jnp.int32)
            xq_s = jax.lax.bitcast_convert_type(
                ragged_gather_v2(
                    jax.lax.bitcast_convert_type(xq_all, jnp.int8), sorted_tok, jnp.zeros((1,), dtype=jnp.int32),
                    tot_loc.reshape((1,)),
                ),
                xq_all.dtype,
            )
            y_sorted = mxfp_moe_ffn(
                xq_s, xs_all[sorted_tok], w_gate_up_q, w_gate_up_s, w_down_q, w_down_s,
                group_sizes=group_sizes, activation=activation, rhs_layout=rhs_layout, mode=sel, out_dtype=jnp.bfloat16,
            )
            inv_order = jnp.empty_like(order).at[order].set(jnp.arange(t_glob * topk, dtype=jnp.int32))
            out_g = ragged_gather_reduce(
                y_sorted, inv_order, flat_wts.astype(jnp.bfloat16), is_loc, reduce_group_size=topk
            )
            return jax.lax.psum_scatter(out_g.astype(jnp.float32), ep_axis_name, scatter_dimension=0, tiled=True).astype(out_dtype)

    y_sorted = mxfp_moe_ffn(
        xq_all[sorted_tok], xs_all[sorted_tok], w_gate_up_q, w_gate_up_s, w_down_q, w_down_s,
        group_sizes=group_sizes, activation=activation, rhs_layout=rhs_layout, mode=sel, out_dtype=jnp.float32,
    )
    out_loc = ep_combine_tokens(y_sorted, sorted_tok, sorted_wt, sorted_e < e_loc, t_glob, ep_axis_name=ep_axis_name)
    _ = ep_size
    return out_loc.astype(out_dtype)


def ep_dispatch_mxfp8_ragged_a2a(
    x_loc: Any, topk_ids_loc: Any, topk_weights_loc: Any, w_gate_up_q: Any, w_gate_up_s: Any, w_down_q: Any,
    w_down_s: Any, *, ep_axis_name: str = "ep", activation: str = "silu", rhs_layout: str = "nk",
    gemm_mode: str = "pallas_gmm", out_dtype: Any = None,
) -> Any:
    """MXFP8 EP dispatch via ``jax.lax.ragged_all_to_all`` (padded ``all_to_all`` on CPU 0.4.35)."""
    import jax
    import jax.numpy as jnp

    if out_dtype is None:
        out_dtype = x_loc.dtype
    e_loc = int(w_gate_up_q.shape[0])
    t_loc, h_dim = int(x_loc.shape[0]), int(x_loc.shape[1])
    if t_loc == 0:
        return jnp.zeros(x_loc.shape, dtype=out_dtype)
    topk = int(topk_ids_loc.shape[1])
    n_pair = t_loc * topk
    ep_idx = jax.lax.axis_index(ep_axis_name)
    ep_size = w_gate_up_q.shape[0] * 0 + jax.lax.psum(jnp.int32(1), ep_axis_name)
    _ = ep_size
    from rtp_llm.tpu.worker.modules.moe import ep_moe

    if jax.default_backend() != "tpu" or not ep_moe._has_ragged_a2a(jax):
        return ep_dispatch_mxfp8_allgather(
            x_loc, topk_ids_loc, topk_weights_loc, w_gate_up_q, w_gate_up_s, w_down_q, w_down_s,
            ep_axis_name=ep_axis_name, activation=activation, rhs_layout=rhs_layout,
            gemm_mode="pallas_gmm" if gemm_mode == "auto" else gemm_mode, out_dtype=out_dtype,
        )

    xq_loc, xs_loc = quantize_for_ep_dispatch(x_loc)
    flat_eid = topk_ids_loc.reshape(-1)
    flat_wt = topk_weights_loc.astype(jnp.float32).reshape(-1)
    flat_tok = jnp.repeat(jnp.arange(t_loc, dtype=jnp.int32), topk)
    dst_rank = flat_eid // e_loc
    loc_eid = flat_eid % e_loc

    order = jnp.argsort(dst_rank * e_loc + loc_eid, stable=True)
    s_dst = dst_rank[order]
    s_eid = loc_eid[order]
    s_tok = flat_tok[order]
    s_wt = flat_wt[order]
    s_xq = xq_loc[s_tok]
    s_xs = xs_loc[s_tok]

    dummy_all = jax.lax.all_gather(jnp.zeros((1,), dtype=jnp.int32), ep_axis_name, axis=0, tiled=True)
    n_ranks = int(dummy_all.shape[0])
    send_sizes = jnp.bincount(s_dst, length=n_ranks).astype(jnp.int32)
    input_offsets = (jnp.cumsum(send_sizes) - send_sizes).astype(jnp.int32)
    send_matrix = jax.lax.all_gather(send_sizes, ep_axis_name, axis=0)
    recv_sizes = send_matrix[:, ep_idx].astype(jnp.int32)
    recv_offsets = (jnp.cumsum(recv_sizes) - recv_sizes).astype(jnp.int32)
    output_offsets = (jnp.cumsum(send_matrix, axis=0) - send_matrix)[ep_idx].astype(jnp.int32)

    buf_cap = n_ranks * n_pair
    recv_xq = jax.lax.ragged_all_to_all(
        s_xq, jnp.zeros((buf_cap, h_dim), dtype=s_xq.dtype),
        input_offsets, send_sizes, output_offsets, recv_sizes, axis_name=ep_axis_name,
    )
    recv_xs = jax.lax.ragged_all_to_all(
        s_xs, full_e8m0_unit((buf_cap, int(xs_loc.shape[1])), s_xs.dtype),
        input_offsets, send_sizes, output_offsets, recv_sizes, axis_name=ep_axis_name,
    )
    recv_eid = jax.lax.ragged_all_to_all(
        s_eid, jnp.zeros((buf_cap,), dtype=jnp.int32),
        input_offsets, send_sizes, output_offsets, recv_sizes, axis_name=ep_axis_name,
    )

    total_recv = jnp.sum(recv_sizes)
    valid_r = jnp.arange(buf_cap, dtype=jnp.int32) < total_recv
    sort_key = jnp.where(valid_r, recv_eid, jnp.int32(e_loc))
    r_order = jnp.argsort(sort_key, stable=True)
    group_sizes = jnp.bincount(sort_key, length=e_loc + 1)[:e_loc].astype(jnp.int32)

    y_sorted = mxfp_moe_ffn(
        recv_xq[r_order], recv_xs[r_order], w_gate_up_q, w_gate_up_s, w_down_q, w_down_s, group_sizes=group_sizes,
        activation=activation, rhs_layout=rhs_layout,
        mode="tokamax" if gemm_mode in ("auto", "scaled_matmul") else gemm_mode, out_dtype=jnp.float32,
    )
    y_recv = jnp.zeros((buf_cap, h_dim), dtype=jnp.float32).at[r_order].set(y_sorted)

    out_back_offsets = (jnp.cumsum(send_matrix, axis=1) - send_matrix)[:, ep_idx].astype(jnp.int32)
    y_back = jax.lax.ragged_all_to_all(
        y_recv, jnp.zeros((n_pair, h_dim), dtype=jnp.float32),
        recv_offsets, recv_sizes, out_back_offsets, send_sizes, axis_name=ep_axis_name,
    )
    y_weighted = y_back * s_wt[:, None]
    out_loc = jnp.zeros((t_loc, h_dim), dtype=jnp.float32).at[s_tok].add(y_weighted)
    return out_loc.astype(out_dtype)


def mxfp_ep_moe_forward(
    x: Any, logits: Any, w_gate_up_q: Any, w_gate_up_s: Any, w_down_q: Any, w_down_s: Any, *, mesh: Any,
    ep_axis_name: str = "ep", topk: int = 8, scoring_func: str = "softmax", router_bias: Optional[Any] = None,
    routed_scaling: float = 1.0, norm_topk_prob: bool = True, activation: str = "silu", rhs_layout: str = "nk",
    dispatch_mode: str = "allgather", gemm_mode: str = "auto", bucket_capacity: Optional[int] = None,
    use_sparse_core: Optional[bool] = None,
) -> Any:
    """SPMD-sharded end-to-end MXFP8 EP dispatch + W4A8 MoE + combine via ``shard_map_compat``."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    def _per_shard(x_l: Any, l_l: Any, wgu_q: Any, wgu_s: Any, wd_q: Any, wd_s: Any, bias: Any) -> Any:
        topk_ids, topk_wts = compute_topk_routing(
            l_l, topk, scoring_func=scoring_func, router_bias=bias if router_bias is not None else None,
            routed_scaling=routed_scaling, norm_topk_prob=norm_topk_prob,
        )
        fn = (ep_dispatch_mxfp8_ragged_a2a if dispatch_mode == "ragged_a2a" else ep_dispatch_mxfp8_allgather)
        kw: Dict[str, Any] = dict(
            ep_axis_name=ep_axis_name, activation=activation, rhs_layout=rhs_layout, gemm_mode=gemm_mode,
        )
        if dispatch_mode != "ragged_a2a":
            kw["bucket_capacity"] = bucket_capacity
            kw["use_sparse_core"] = use_sparse_core
        return fn(x_l, topk_ids, topk_wts, wgu_q, wgu_s, wd_q, wd_s, **kw)

    if int(x.shape[0]) == 0:
        return jnp.zeros_like(x)
    dummy_bias = jnp.zeros((int(logits.shape[-1]),), dtype=jnp.float32)
    bias_in = router_bias if router_bias is not None else dummy_bias
    mapped = shard_map_compat(
        jax,
        _per_shard,
        mesh=mesh,
        in_specs=(
            P(ep_axis_name, None), P(ep_axis_name, None), P(ep_axis_name, None, None), P(ep_axis_name, None, None),
            P(ep_axis_name, None, None), P(ep_axis_name, None, None), P(),
        ),
        out_specs=P(ep_axis_name, None),
    )
    return mapped(x, logits, w_gate_up_q, w_gate_up_s, w_down_q, w_down_s, bias_in)
