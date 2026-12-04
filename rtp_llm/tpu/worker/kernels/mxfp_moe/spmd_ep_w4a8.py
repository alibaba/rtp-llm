# -*- coding: utf-8 -*-
"""Shared SPMD W4A8 (MXFP4/packed-FP4 x FP8) expert preparation, EP prefill, and EP decode."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

__all__ = [
    "ep_moe_w4a8_decode",
    "ep_moe_w4a8_prefill",
    "prepare_w4a8_expert_weights",
]

_PREP_W4A8_JIT: Dict[Tuple[Any, ...], Any] = {}


def _quant_w4a8_block_chunk(
    w_chunk: Any, s_chunk: Optional[Any], *, qbs: int, split_last_half: bool, cpu_pack_layout: str,
    jnp: Any, lax: Any, has_fp4: bool,
) -> Tuple[Any, Any]:
    ce, k, n = (int(d) for d in w_chunk.shape)
    if s_chunk is None:
        wf = w_chunk.astype(jnp.float32)
    else:
        q_e4 = (
            lax.bitcast_convert_type(w_chunk, jnp.float8_e4m3fn)
            if jnp.dtype(w_chunk.dtype).kind in "ui"
            else w_chunk
        )
        sb_k = int(s_chunk.shape[1])
        blk_k = k // max(1, sb_k)
        sf = s_chunk.astype(jnp.float32)
        if s_chunk.ndim == 4 and int(s_chunk.shape[2]) == 1 and int(s_chunk.shape[3]) == n:
            wf = (q_e4.reshape(ce, sb_k, blk_k, n).astype(jnp.float32) * sf).reshape(ce, k, n)
        else:
            s_3d = sf.reshape(ce, sb_k, -1)
            sn = int(s_3d.shape[2])
            if sn == n:
                s_full = s_3d
            elif split_last_half and n % 2 == 0 and sn % 2 == 0 and (sn // 2) * 128 != n // 2:
                ih, sh = n // 2, sn // 2
                s_full = jnp.concatenate(
                    [
                        jnp.repeat(s_3d[:, :, :sh], 128, axis=-1)[:, :, :ih],
                        jnp.repeat(s_3d[:, :, sh:], 128, axis=-1)[:, :, :ih],
                    ],
                    axis=-1,
                )
            else:
                rep = max(1, (n + sn - 1) // max(1, sn))
                s_full = jnp.repeat(s_3d, rep, axis=-1)[:, :, :n]
            wf = (q_e4.reshape(ce, sb_k, blk_k, n).astype(jnp.float32) * s_full[:, :, None, :]).reshape(ce, k, n)

    n_q = k // qbs
    w_blk = wf.reshape(ce, n_q, qbs, n)
    amax = jnp.max(jnp.abs(w_blk), axis=2, keepdims=True)
    sc = jnp.maximum(amax * jnp.float32(1.0 / 6.0), jnp.float32(1e-12)).astype(jnp.bfloat16)
    scaled = jnp.clip(w_blk / sc.astype(jnp.float32), -6.0, 6.0).reshape(ce, k, n)
    sc_out = sc.reshape(ce, n_q, 1, n)
    if has_fp4:
        return scaled.astype(jnp.float4_e2m1fn), sc_out
    from .quantize import _quantize_scaled_to_e2m1_nibbles, pack_e2m1_nibbles_u8

    packed_nk = pack_e2m1_nibbles_u8(_quantize_scaled_to_e2m1_nibbles(scaled.swapaxes(1, 2)))
    if cpu_pack_layout == "nk":
        return packed_nk, sc_out
    if cpu_pack_layout == "kn":
        return packed_nk.swapaxes(1, 2), sc_out
    raise ValueError(f"Unsupported cpu_pack_layout={cpu_pack_layout!r}")


def prepare_w4a8_expert_weights(
    w_q: Any, w_scale: Optional[Any] = None, *, block_size: Optional[int] = 256, chunk_size: int = 32,
    split_last_half: bool = False, cpu_pack_layout: str = "kn", jax: Any = None, lax: Any = None,
    jnp: Any = None, device: Any = None,
) -> Tuple[Any, Any]:
    """Chunked conversion of ``[E, K, N]`` FP8/BF16 experts to ``(float4_e2m1fn, bfloat16[E, K//bs, 1, N])``."""
    if jax is None or lax is None or jnp is None:
        import jax as _jax
        import jax.numpy as _jnp
        from jax import lax as _lax

        jax, lax, jnp = _jax, _lax, _jnp

    e, k, n = (int(d) for d in w_q.shape)
    qbs = (
        int(block_size)
        if (block_size is not None and k % int(block_size) == 0)
        else (256 if k % 256 == 0 else (128 if k % 128 == 0 else k))
    )
    if k % qbs != 0:
        raise ValueError(f"K={k} must be divisible by block_size={qbs}")
    from .quantize import has_native_fp4

    has_fp4 = has_native_fp4(jnp)
    c_sz = max(1, min(int(chunk_size), e))
    s_shape = None if w_scale is None else tuple(int(d) for d in w_scale.shape)
    s_dtype = None if w_scale is None else str(w_scale.dtype)

    if jax.core.Tracer in type(w_q).__mro__:
        return _quant_w4a8_block_chunk(
            w_q, w_scale, qbs=qbs, split_last_half=split_last_half, cpu_pack_layout=cpu_pack_layout,
            jnp=jnp, lax=lax, has_fp4=has_fp4,
        )

    q_chunks, s_chunks = [], []
    for lo in range(0, e, c_sz):
        hi = min(e, lo + c_sz)
        qc_in = w_q[lo:hi]
        sc_in = None if w_scale is None else w_scale[lo:hi]
        ckey = (
            hi - lo, k, n, qbs, split_last_half, cpu_pack_layout, str(w_q.dtype), s_shape, s_dtype, has_fp4, id(device),
        )
        fn = _PREP_W4A8_JIT[ckey] if ckey in _PREP_W4A8_JIT else None
        if fn is None:
            conv = lambda a, b=None: _quant_w4a8_block_chunk(
                a, b, qbs=qbs, split_last_half=split_last_half, cpu_pack_layout=cpu_pack_layout,
                jnp=jnp, lax=lax, has_fp4=has_fp4,
            )
            fn = jax.jit(conv, device=device) if device is not None else jax.jit(conv)
            _PREP_W4A8_JIT[ckey] = fn
        if device is not None:
            qc_in = jax.device_put(qc_in, device)
            if sc_in is not None:
                sc_in = jax.device_put(sc_in, device)
        qp, sp = fn(qc_in) if sc_in is None else fn(qc_in, sc_in)
        q_chunks.append(qp)
        s_chunks.append(sp)
    if len(q_chunks) == 1:
        return q_chunks[0], s_chunks[0]
    return jnp.concatenate(q_chunks, axis=0), jnp.concatenate(s_chunks, axis=0)


def _quant_act_fp8_row(x: Any, jnp: Any) -> Tuple[Any, Any]:
    xf = x.astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
    x_sc = (jnp.maximum(amax, jnp.float32(1e-12)) / jnp.float32(448.0)).astype(jnp.bfloat16)
    x_q = jnp.clip(xf / x_sc.astype(jnp.float32), -448.0, 448.0).astype(jnp.float8_e4m3fn)
    return x_q, x_sc


def _pack_prefill_ag(
    lax: Any, jnp: Any, x_q: Any, x_sc: Any, topk_w: Any, topk_ids: Any, ep_axis: str, ep_size: int,
) -> Tuple[Any, Any, Any, Any]:
    t_loc, hidden = int(x_q.shape[0]), int(x_q.shape[1])
    topk = int(topk_ids.shape[1])
    xq_u8 = lax.bitcast_convert_type(x_q, jnp.uint8)
    xs_u8 = lax.bitcast_convert_type(x_sc.astype(jnp.bfloat16), jnp.uint8).reshape(t_loc, 2)
    tw_u8 = lax.bitcast_convert_type(topk_w.astype(jnp.bfloat16), jnp.uint8).reshape(t_loc, 2 * topk)
    ti_u8 = lax.bitcast_convert_type(topk_ids.astype(jnp.uint16), jnp.uint8).reshape(t_loc, 2 * topk)
    packed = jnp.concatenate([xq_u8, xs_u8, tw_u8, ti_u8], axis=1)
    ag = lax.all_gather(packed, ep_axis, axis=0, tiled=True)
    t_all = t_loc * ep_size
    o1, o2, o3 = hidden, hidden + 2, hidden + 2 + 2 * topk
    xq_all = lax.bitcast_convert_type(ag[:, :o1], jnp.float8_e4m3fn)
    xs_all = lax.bitcast_convert_type(ag[:, o1:o2], jnp.bfloat16).reshape(t_all, 1)
    assert xs_all.ndim == 2, f"expected 2D xs_all, got shape {xs_all.shape}"
    wts_full = lax.bitcast_convert_type(ag[:, o2:o3].reshape(t_all, topk, 2), jnp.bfloat16).astype(jnp.float32)
    ids_full = lax.bitcast_convert_type(ag[:, o3:].reshape(t_all, topk, 2), jnp.uint16).astype(jnp.int32)
    return xq_all, xs_all, wts_full, ids_full


def _pack_decode_ag(
    lax: Any, jnp: Any, h_in: Any, topk_w: Any, topk_ids: Any, ep_axis: str, ep_size: int,
) -> Tuple[Any, Any, Any]:
    t_loc, hidden = int(h_in.shape[0]), int(h_in.shape[1])
    topk = int(topk_ids.shape[1])
    # Pack via uint16 (not bfloat16) so small integer expert IDs are not flushed as bf16 subnormals on TPU.
    h_u16 = lax.bitcast_convert_type(h_in.astype(jnp.bfloat16), jnp.uint16)
    tw_u16 = lax.bitcast_convert_type(topk_w.astype(jnp.bfloat16), jnp.uint16)
    packed = jnp.concatenate([h_u16, tw_u16, topk_ids.astype(jnp.uint16)], axis=1)
    ag = lax.all_gather(packed, ep_axis, axis=0, tiled=True)
    t_all = t_loc * ep_size
    return (
        lax.bitcast_convert_type(ag[:, :hidden], jnp.bfloat16),
        lax.bitcast_convert_type(ag[:, hidden : hidden + topk], jnp.bfloat16).astype(jnp.float32).reshape(t_all * topk),
        ag[:, hidden + topk :].astype(jnp.int32).reshape(t_all * topk),
    )


def _dequant_packed_fp4_cpu(w: Any, s_4: Any, jnp: Any) -> Any:
    from .quantize import _E2M1_LUT

    pf = 8 if w.dtype == jnp.uint32 else 2
    sh = jnp.arange(pf, dtype=w.dtype) * jnp.asarray(4, dtype=w.dtype)
    mask = jnp.asarray(0xF, dtype=w.dtype)
    n_dim = int(s_4.shape[3]) if s_4 is not None else int(w.shape[2])
    if int(w.shape[2]) == n_dim:
        e, kp, _ = (int(d) for d in w.shape)
        nib = ((w[:, :, None, :] >> sh.reshape(1, 1, pf, 1)) & mask).astype(jnp.int32).reshape(e, kp * pf, n_dim)
    else:
        e, _, kp = (int(d) for d in w.shape)
        nib = ((w[:, :, :, None] >> sh.reshape(1, 1, 1, pf)) & mask).astype(jnp.int32).reshape(e, n_dim, kp * pf).swapaxes(1, 2)
    wf = jnp.asarray(_E2M1_LUT, dtype=jnp.float32)[nib]
    if s_4 is not None:
        wf = (wf.reshape(e, int(s_4.shape[1]), -1, n_dim) * s_4.astype(jnp.float32)).reshape(e, -1, n_dim)
    return wf.astype(jnp.bfloat16)


def _rhs_quant_info(w13: Any, w2: Any, s13: Any, s2: Any, jnp: Any) -> Tuple[Any, Any, bool, Any, Any, bool]:
    from .quantize import has_native_fp4

    f4_dt = jnp.float4_e2m1fn if has_native_fp4(jnp) else None
    s13_4 = jnp.expand_dims(s13, 2) if (s13 is not None and s13.ndim == 3) else s13
    s2_4 = jnp.expand_dims(s2, 2) if (s2 is not None and s2.ndim == 3) else s2
    is_cpu_packed = f4_dt is None and w13.dtype in (jnp.uint8, jnp.uint32) and w2.dtype in (jnp.uint8, jnp.uint32)
    if is_cpu_packed:
        return None, None, False, s13_4, s2_4, True
    if f4_dt is not None and w13.dtype == f4_dt and w2.dtype == f4_dt:
        return jnp.dtype(f4_dt), jnp.dtype(jnp.float8_e4m3fn), True, s13_4, s2_4, False
    if f4_dt is not None and w13.dtype == jnp.uint32 and w2.dtype == jnp.uint32:
        return jnp.dtype(f4_dt), None, True, s13_4, s2_4, False
    is_f8 = w13.dtype == jnp.float8_e4m3fn
    return jnp.float8_e4m3fn if is_f8 else None, jnp.float8_e4m3fn if is_f8 else None, bool(is_f8), s13_4, s2_4, False


def _weight_k_dim(w: Any, s_4: Any, rhs_q_dt: Any, gmm_mod: Any, cpu_packed: bool) -> int:
    if cpu_packed and s_4 is not None:
        pf = 8 if str(w.dtype) == "uint32" else 2
        return (int(w.shape[1]) if int(w.shape[2]) == int(s_4.shape[3]) else int(w.shape[2])) * pf
    return int(w.shape[1]) * (1 if rhs_q_dt is None else gmm_mod.get_packing_factor(w.dtype, rhs_q_dt))


def _maybe_requant_rhs(
    w: Any, s_4: Any, rhs_block_size: int, rhs_q_dt: Any, cpu_packed: bool, jnp: Any
) -> Tuple[Any, Any, bool]:
    if cpu_packed or rhs_block_size < 256 or s_4 is None or "float4_e2m1fn" not in dir(jnp):
        return w, s_4, False
    if rhs_q_dt != jnp.float4_e2m1fn or int(w.shape[1]) % rhs_block_size != 0 or int(s_4.shape[1]) != int(w.shape[1]) // 32:
        return w, s_4, False
    from .kernels import _requant_to_block_kn

    wq, sc = _requant_to_block_kn(w, s_4[:, :, 0, :], rhs_block_size)
    return wq, sc[:, :, None, :], True


def _run_two_gmm(
    x_in: Any, w13: Any, s13_4: Any, w2: Any, s2_4: Any, gs: Any,
    activation: str, rhs_q_dt: Any, lhs_q_dt: Any, maybe_qlhs: bool, cpu_packed: bool,
    tokamax_call: Any, apply_act_fn: Any, jnp: Any, rhs_block_size: int = 32,
) -> Any:
    w13_r, s13_r = (_dequant_packed_fp4_cpu(w13, s13_4, jnp), None) if cpu_packed else (w13, s13_4)
    w2_r, s2_r = (_dequant_packed_fp4_cpu(w2, s2_4, jnp), None) if cpu_packed else (w2, s2_4)
    w13_r, s13_r, req1 = _maybe_requant_rhs(w13_r, s13_r, rhs_block_size, rhs_q_dt, cpu_packed, jnp)
    w2_r, s2_r, req2 = _maybe_requant_rhs(w2_r, s2_r, rhs_block_size, rhs_q_dt, cpu_packed, jnp)
    lhs_dt1 = jnp.dtype(jnp.float8_e4m3fn) if req1 else lhs_q_dt
    lhs_dt2 = jnp.dtype(jnp.float8_e4m3fn) if req2 else lhs_q_dt
    can_fuse = (int(w13_r.shape[-1]) % 256 == 0)
    out1 = tokamax_call(
        lhs=x_in, rhs=w13_r, rhs_scale=s13_r, rhs_bias=None, group_sizes=gs,
        fuse_act=(activation if can_fuse else None), out_dtype=jnp.bfloat16,
        maybe_quantize_lhs=(maybe_qlhs or req1), lhs_quant_dtype=lhs_dt1, rhs_quant_dtype=rhs_q_dt,
        use_tokamax=True, multi_core=True,
    )
    if not can_fuse:
        out1 = apply_act_fn(out1, activation=activation)
    if cpu_packed:
        inter = int(w2_r.shape[1])
    elif rhs_q_dt is not None:
        from rtp_llm.tpu.worker.kernels.gmm import gmm_moe_adapter

        inter = int(w2_r.shape[1]) * gmm_moe_adapter.get_packing_factor(w2_r.dtype, rhs_q_dt)
    else:
        inter = int(w2_r.shape[1])
    if int(out1.shape[1]) != inter:
        out1 = out1[:, :inter]
    return tokamax_call(
        lhs=out1, rhs=w2_r, rhs_scale=s2_r, rhs_bias=None, group_sizes=gs,
        fuse_act=None, out_dtype=jnp.bfloat16,
        maybe_quantize_lhs=(maybe_qlhs or req2), lhs_quant_dtype=lhs_dt2, rhs_quant_dtype=rhs_q_dt,
        use_tokamax=True, multi_core=True,
    )


def ep_moe_w4a8_prefill(
    h_loc: Any, topk_w: Any, topk_ids: Any, w13: Any, s13: Any, w2: Any, s2: Any, *,
    ep_axis: str, ep_size: int, activation: str = "silu", capacity_factor: float = 1.25,
    min_cap: int = 2048, moe_layer_idx: Any = 0, moe_num_layers: int = 1, use_sc_gather: bool = True,
    use_sc_reduce: bool = True, rhs_block_size: int = 32,
) -> Any:
    """Shared packed-AG + SparseCore/Tokamax W4A8/FP8 EP MoE prefill with ``psum_scatter``."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from rtp_llm.tpu.worker.kernels.gmm import gmm_moe_adapter
    from rtp_llm.tpu.worker.kernels.gmm.combine_dispatch import counting_sort_positions
    from rtp_llm.tpu.worker.kernels.gmm.tokamax_adapter import tokamax_gmm_call
    from .kernels import apply_moe_activation

    t_loc, hidden = int(h_loc.shape[0]), int(h_loc.shape[1])
    if t_loc == 0:
        return jnp.zeros_like(h_loc)
    t_all = t_loc * int(ep_size)
    e_l = int(w13.shape[0]) // max(1, int(moe_num_layers))
    topk = int(topk_ids.shape[1])
    n_slots = t_all * topk

    x_q, x_sc = _quant_act_fp8_row(h_loc, jnp)
    xq_all, xs_all, wts_full, ids_full = _pack_prefill_ag(lax, jnp, x_q, x_sc, topk_w, topk_ids, ep_axis, int(ep_size))

    start = lax.axis_index(ep_axis) * jnp.int32(e_l)
    wts_flat = wts_full.reshape(-1).astype(jnp.float32)
    local_id = ids_full.reshape(-1) - start
    is_local = (local_id >= 0) & (local_id < e_l) & (wts_flat != jnp.float32(0.0))
    key = jnp.where(is_local, local_id, jnp.int32(e_l))
    slots_rng = jnp.arange(n_slots, dtype=jnp.int32)
    if n_slots < 65536 and e_l < 32767:
        sl_s = lax.sort((key << jnp.int32(16)) | slots_rng, dimension=0) & jnp.int32(0xFFFF)
        gs = jnp.bincount(key, length=e_l + 1)[:e_l].astype(jnp.int32)
    else:
        pos_cs, counts_cs = counting_sort_positions(key, e_l + 1) if n_slots <= 8192 else (None, None)
        if pos_cs is not None and counts_cs is not None:
            sl_s = jnp.zeros((n_slots,), dtype=jnp.int32).at[pos_cs].set(slots_rng)
            gs = counts_cs[:e_l].astype(jnp.int32)
        else:
            _, sl_s = lax.sort_key_val(key, slots_rng, dimension=0)
            gs = jnp.bincount(key, length=e_l + 1)[:e_l].astype(jnp.int32)

    n_loc = jnp.sum(gs, dtype=jnp.int32)
    m_cap = min(n_slots, max(int(min_cap), ((int(n_slots * capacity_factor) // max(1, int(ep_size)) + 512 + 127) // 128) * 128))
    rhs_q_dt, lhs_q_dt, maybe_qlhs, s13_4, s2_4, cpu_packed = _rhs_quant_info(w13, w2, s13, s2, jnp)
    k_in = _weight_k_dim(w13, s13_4, rhs_q_dt, gmm_moe_adapter, cpu_packed)
    pad_h = max(0, k_in - hidden)
    on_tpu = jax.default_backend() == "tpu"
    can_sc_gather = on_tpu and bool(use_sc_gather) and (t_all % 4) == 0 and (hidden % 128) == 0
    can_sc_reduce = on_tpu and bool(use_sc_reduce) and topk >= 2 and (hidden % 128) == 0 and n_slots <= (1 << 20)

    def _run_cap(cap: int, use_sc: bool) -> Any:
        sl_m = sl_s[:cap]
        p_idx = jnp.arange(cap, dtype=jnp.int32)
        valid_c = p_idx < n_loc
        tok_s = jnp.where(valid_c, sl_m // jnp.int32(topk), jnp.int32(0))
        if use_sc and can_sc_gather:
            from rtp_llm.tpu.worker.kernels.gmm.sparse_core import ragged_gather_v2

            xq_s = lax.bitcast_convert_type(
                ragged_gather_v2(
                    lax.bitcast_convert_type(xq_all, jnp.int8), tok_s,
                    jnp.zeros((1,), jnp.int32), n_loc.reshape((1,)),
                ),
                jnp.float8_e4m3fn,
            )
            h_s = (xq_s.astype(jnp.bfloat16) * xs_all[tok_s]).astype(jnp.bfloat16)
        else:
            h_s = (xq_all[tok_s].astype(jnp.bfloat16) * xs_all[tok_s]).astype(jnp.bfloat16)
        assert h_s.ndim == 2, f"expected 2D h_s, got shape {h_s.shape}"
        if pad_h > 0:
            h_s = jnp.pad(h_s, ((0, 0), (0, pad_h)))
        gs_gmm = (
            gs
            if int(moe_num_layers) <= 1
            else lax.dynamic_update_slice(jnp.zeros((int(moe_num_layers) * e_l,), jnp.int32), gs, (jnp.int32(moe_layer_idx) * e_l,))
        )
        out2 = _run_two_gmm(
            h_s, w13, s13_4, w2, s2_4, gs_gmm, activation, rhs_q_dt, lhs_q_dt, maybe_qlhs, cpu_packed,
            tokamax_gmm_call, apply_moe_activation, jnp, rhs_block_size=rhs_block_size,
        )[:, :hidden]
        if use_sc and can_sc_reduce:
            dst_sl = jnp.where(valid_c, sl_m, jnp.int32(n_slots))
            g_idx = jnp.zeros((n_slots + 1,), dtype=jnp.int32).at[dst_sl].set(p_idx, mode="drop")[:n_slots]
            from rtp_llm.tpu.worker.kernels.gmm.sparse_core import ragged_gather_reduce as _sc_red
            return _sc_red(out2.astype(jnp.bfloat16), g_idx, wts_flat, is_local, topk).astype(jnp.bfloat16)
        wts_c = jnp.where(valid_c, wts_flat[sl_m], jnp.float32(0.0))
        tok_dst = jnp.where(valid_c, tok_s, jnp.int32(t_all))
        upd = (out2.astype(jnp.float32) * wts_c[:, None]).astype(jnp.bfloat16)
        return jnp.zeros((t_all + 1, hidden), jnp.bfloat16).at[tok_dst].add(upd, mode="drop")[:t_all]

    routed_full = (
        lax.cond(n_loc <= m_cap, lambda _: _run_cap(m_cap, True), lambda _: _run_cap(n_slots, True), None)
        if m_cap < n_slots
        else _run_cap(n_slots, True)
    )
    return lax.psum_scatter(routed_full, ep_axis, scatter_dimension=0, tiled=True).astype(h_loc.dtype)


def ep_moe_w4a8_decode(
    h_loc: Any, topk_w: Any, topk_ids: Any, w13: Any, s13: Any, w2: Any, s2: Any, *,
    ep_axis: str, ep_size: int, activation: str = "silu", moe_layer_idx: Any = 0, moe_num_layers: int = 1,
    rhs_block_size: int = 32,
) -> Any:
    """Shared packed-AG + counting-sort + compact-``m_cap`` W4A8/FP8 EP MoE decode."""
    import jax.numpy as jnp
    from jax import lax
    from rtp_llm.tpu.worker.kernels.gmm import gmm_moe_adapter
    from rtp_llm.tpu.worker.kernels.gmm.combine_dispatch import counting_sort_positions
    from rtp_llm.tpu.worker.kernels.gmm.tokamax_adapter import tokamax_gmm_call
    from .kernels import apply_moe_activation

    t_loc, hidden = int(h_loc.shape[0]), int(h_loc.shape[1])
    if t_loc == 0:
        return jnp.zeros_like(h_loc)
    t_all = t_loc * int(ep_size)
    e_l = int(w13.shape[0]) // max(1, int(moe_num_layers))
    topk = int(topk_ids.shape[1])
    n_slots = t_all * topk

    h_full, wts_flat, ids_flat = _pack_decode_ag(lax, jnp, h_loc, topk_w, topk_ids, ep_axis, int(ep_size))
    start = lax.axis_index(ep_axis) * jnp.int32(e_l)
    local_e = ids_flat - start
    is_loc = (local_e >= 0) & (local_e < e_l) & (wts_flat != jnp.float32(0.0))
    key = jnp.where(is_loc, local_e, jnp.int32(e_l))
    pos, counts = counting_sort_positions(key, e_l + 1) if n_slots <= 2048 else (None, None)
    if pos is not None and counts is not None:
        gs = counts[:e_l].astype(jnp.int32)
        sl_s = jnp.zeros((n_slots,), jnp.int32).at[pos].set(jnp.arange(n_slots, dtype=jnp.int32))
    else:
        _, sl_s = lax.sort_key_val(key, jnp.arange(n_slots, dtype=jnp.int32), dimension=0)
        gs = jnp.bincount(key, length=e_l + 1)[:e_l].astype(jnp.int32)

    n_loc = jnp.sum(gs, dtype=jnp.int32)
    pad_sl = 48 if t_all <= 128 else max(96, n_slots // (4 * max(1, int(ep_size))))
    m_cap = min(n_slots, max(128, ((n_slots // max(1, int(ep_size)) + pad_sl + 127) // 128) * 128))
    rhs_q_dt, lhs_q_dt, maybe_qlhs, s13_4, s2_4, cpu_packed = _rhs_quant_info(w13, w2, s13, s2, jnp)
    pad_h = max(0, _weight_k_dim(w13, s13_4, rhs_q_dt, gmm_moe_adapter, cpu_packed) - hidden)
    h_in_pad = jnp.pad(h_full, ((0, 0), (0, pad_h))) if pad_h > 0 else h_full

    def _run_cap(cap: int) -> Any:
        sl_m = sl_s[:cap]
        valid = jnp.arange(cap, dtype=jnp.int32) < n_loc
        tok_s = jnp.where(valid, sl_m // jnp.int32(topk), jnp.int32(0))
        wts_s = jnp.where(valid, wts_flat[sl_m], jnp.float32(0.0))
        gs_gmm = (
            gs
            if int(moe_num_layers) <= 1
            else lax.dynamic_update_slice(jnp.zeros((int(moe_num_layers) * e_l,), jnp.int32), gs, (jnp.int32(moe_layer_idx) * e_l,))
        )
        out2 = _run_two_gmm(
            h_in_pad[tok_s], w13, s13_4, w2, s2_4, gs_gmm, activation, rhs_q_dt, lhs_q_dt, maybe_qlhs, cpu_packed,
            tokamax_gmm_call, apply_moe_activation, jnp, rhs_block_size=rhs_block_size,
        )[:, :hidden]
        tok_dst = jnp.where(valid, tok_s, jnp.int32(t_all))
        upd = (out2.astype(jnp.float32) * wts_s[:, None]).astype(jnp.bfloat16)
        return jnp.zeros((t_all + 1, hidden), jnp.bfloat16).at[tok_dst].add(upd, mode="drop")[:t_all]

    routed_full = (
        lax.cond(n_loc <= m_cap, lambda _: _run_cap(m_cap), lambda _: _run_cap(n_slots), None)
        if m_cap < n_slots
        else _run_cap(n_slots)
    )
    return lax.psum_scatter(routed_full, ep_axis, scatter_dimension=0, tiled=True).astype(h_loc.dtype)
