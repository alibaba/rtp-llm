# -*- coding: utf-8 -*-
"""Kimi-Linear CP/DP host staging and device MLA, KDA, and EP/TP MoE kernels."""
from __future__ import annotations

from types import FunctionType
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.attention import gdn_kda
from rtp_llm.tpu.worker.modules.base import linear as base_linear, norms as base_norms
from rtp_llm.tpu.worker.modules.moe import router as moe_router
from rtp_llm.tpu.worker.runtime import pd_wire, spmd_mesh
from rtp_llm.tpu.worker.models.kimi.config import (
    RENORM_EPS,
    SPMD_AXIS_NAME,
    choose_bucket,
    require_worker_jax,
)
from rtp_llm.tpu.worker.models.kimi.mla_paged import mla_cp_paged_op, stage_cp_prefill_host
from rtp_llm.tpu.worker.models.kimi.weights import KimiCpPrefillStaged, KimiDpDecodeStaged


def fp8_linear_f32(x: Any, w: Any, ws: Any, jnp: Any, lax: Any) -> Any:
    if ws is not None and require_worker_jax().default_backend() == "tpu" and int(x.shape[0]) >= 128:
        from rtp_llm.tpu.worker.quant.fp8 import quantized_matmul_jax

        return quantized_matmul_jax(x.astype(jnp.bfloat16), w, ws, w8a16_max_rows=127).astype(jnp.float32)
    out = lax.dot_general(x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
    return out * ws[None, :] if ws is not None else out


def fp8_linear(x: Any, w: Any, ws: Any, jnp: Any, lax: Any) -> Any:
    if ws is None:
        return x @ w.T
    return fp8_linear_f32(x, w, ws, jnp, lax).astype(x.dtype)


def _swiglu(x: Any, w_gu: Any, w_d: Any, s_gu: Any, s_d: Any, jnp: Any, lax: Any) -> Any:
    if type(w_gu) is tuple:
        act = base_norms.silu(x @ w_gu[0].T, jnp=jnp, lax=lax).astype(x.dtype) * (x @ w_gu[1].T)
    else:
        gu = fp8_linear(x, w_gu, s_gu, jnp, lax)
        half = int(gu.shape[-1]) // 2
        act = base_norms.silu(gu[:, :half], jnp=jnp, lax=lax).astype(x.dtype) * gu[:, half:]
    return fp8_linear_f32(act, w_d, s_d, jnp, lax).astype(x.dtype)


def _retag_or_put(arr: Any, want_sh: Any, jax: Any) -> Any:
    if pd_wire.is_jax_array(arr):
        return spmd_mesh.zero_copy_mesh_alias(arr, want_sh.mesh, tuple(want_sh.spec))
    return jax.device_put(arr, want_sh)


def _tp_ar(p: Any, tp: int, dt: Any) -> Any:
    return (spmd_mesh.tp_row_allreduce(p, SPMD_AXIS_NAME) if tp > 1 else p).astype(dt)


def _safe_softmax_exp(sc: Any, jnp: Any, keepdims: bool = True) -> Tuple[Any, Any, Any, Any]:
    f32 = jnp.float32
    m = jnp.max(sc, axis=-1, keepdims=keepdims)
    ms = jnp.where(jnp.isinf(m), f32(0.0), m)
    pr = jnp.exp(sc - (ms if keepdims else ms[..., None]))
    den = jnp.sum(pr, axis=-1, keepdims=keepdims)
    return pr, ms, jnp.where(den > f32(0.0), den, f32(1.0)), den


def _pack_dp_ranks(ranks: Sequence[int], dp: int, buckets: Sequence[int], min_b: int = 0) -> Tuple[int, List[int]]:
    mpr = max((ranks.count(r) for r in range(dp)), default=1)
    bb = max(dp * mpr, choose_bucket(max(len(ranks), dp * mpr, int(min_b)), buckets, align=dp))
    bl = bb // dp
    offs = [0] * dp
    dsts: List[int] = []
    for r in ranks:
        dsts.append(r * bl + offs[r])
        offs[r] += 1
    return bb, dsts


def validate_sharded_pool_divisibility(
    dp_size: int,
    num_blocks: int,
    *,
    num_slots: Optional[int] = None,
    pool_sharded: bool = True,
    context: str = "kimi",
) -> Tuple[bool, bool]:
    dp = max(1, int(dp_size))
    if not pool_sharded or dp <= 1:
        return False, False
    if int(num_blocks) % dp != 0:
        raise ValueError(f"{context}: page_sharded num_blocks={num_blocks} must be divisible by dp_size={dp}")
    if num_slots is not None and int(num_slots) % dp != 0:
        raise ValueError(f"{context}: page_sharded num_slots={num_slots} must be divisible by dp_size={dp}")
    return True, (num_slots is not None)


def stage_dp_decode_host(
    token_ids: Sequence[int],
    seq_lens: Sequence[int],
    block_tables: Sequence[Sequence[int]],
    kda_slots: Sequence[Optional[int]],
    *,
    dp_size: int,
    b_bucket: int,
    num_slots: int,
    num_blocks: int,
    page_tokens: int,
    pool_sharded: bool = True,
    remap_pages: bool = False,
) -> KimiDpDecodeStaged:
    import numpy as np

    z, i32 = np.zeros, np.int32
    dp = max(1, int(dp_size))
    b_act = len(seq_lens)
    if len(token_ids) != b_act:
        raise ValueError(f"DP decode requires 1 token/seq: {len(token_ids)} vs {b_act}")
    slots_r = [0 if (i >= len(kda_slots) or kda_slots[i] is None) else int(kda_slots[i]) for i in range(b_act)]
    sh_p, sh_s = validate_sharded_pool_divisibility(
        dp, num_blocks, num_slots=num_slots, pool_sharded=pool_sharded, context="stage_dp_decode_host"
    )
    ppr = num_blocks // dp if sh_p else num_blocks
    spr = num_slots // dp if sh_s else num_slots
    if remap_pages and dp > 1 and num_blocks % dp == 0:
        b_tmp = choose_bucket(max(b_act, dp), (b_bucket,), align=dp)
        remapped, _ = spmd_mesh.remap_dp_block_tables(block_tables, list(range(b_act)), b_tmp, dp, num_blocks // dp)
        ranks = [spmd_mesh.dp_kv_rank_for_slot(i, b_tmp, dp) for i in range(b_act)]
    else:
        remapped = [[int(x) for x in r] for r in block_tables]
        if dp <= 1:
            ranks = [0] * b_act
        else:
            ranks = [
                (
                    min(dp - 1, slots_r[i] // spr)
                    if (sh_s and slots_r[i] > 0)
                    else (min(dp - 1, int(block_tables[i][0]) // ppr) if (sh_p and block_tables[i]) else i % dp)
                )
                for i in range(b_act)
            ]
    b_b, dsts = _pack_dp_ranks(ranks, dp, (b_bucket,), min_b=b_bucket)
    max_pg = max(1, max((len(r) for r in remapped), default=1))
    tok_p, kv_e, sl_g, sl_l, wr_l, wr_g = (z((b_b,), i32) for _ in range(6))
    val = z((b_b,), np.bool_)
    pg_l = z((b_b, max_pg), i32)
    pg_g = z((b_b, max_pg), i32)
    for i, dst in enumerate(dsts):
        tbl, ep = remapped[i], int(seq_lens[i])
        tok_p[dst] = int(token_ids[i])
        kv_e[dst] = ep + 1
        val[dst] = True
        sl_g[dst] = slots_r[i]
        sl_l[dst] = slots_r[i] % spr if sh_s else slots_r[i]
        bi = min(ep // page_tokens, len(tbl) - 1) if tbl else 0
        for j, gid in enumerate(tbl):
            pg_g[dst, j] = gid
            pg_l[dst, j] = gid % ppr if sh_p else gid
        wr_l[dst] = (pg_l[dst, bi] if tbl else 0) * page_tokens + (ep % page_tokens)
        wr_g[dst] = (pg_g[dst, bi] if tbl else 0) * page_tokens + (ep % page_tokens)
    return KimiDpDecodeStaged(
        b_actual=b_act,
        b_bucket=b_b,
        tok_ids=tok_p,
        kv_ends=kv_e,
        valid=val,
        slot_global=sl_g,
        slot_local=sl_l,
        pages_local=pg_l,
        pages_global=pg_g,
        w_row_local=wr_l,
        w_row_global=wr_g,
        seq_gather_idx=np.asarray(dsts, i32),
        max_pages=max_pg,
        pages_per_rank=ppr,
        slots_per_rank=spr,
    )


def _project_kv(
    lat: Any, kv_b: Any, ln_w: Any, heads_l: int, lora: int, nope: int, v_head: int, eps: float, jnp: Any, lax: Any
) -> Tuple[Any, Any]:
    kp = base_norms.rms_norm(lat[:, :lora], ln_w, eps, jnp=jnp, lax=lax)
    up = lax.dot_general(kp, kv_b.astype(kp.dtype), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32).astype(
        kp.dtype
    ).reshape(int(lat.shape[0]), heads_l, nope + v_head)
    k_rope = jnp.broadcast_to(lat[:, lora:][:, None, :], (int(lat.shape[0]), heads_l, int(lat.shape[1]) - lora))
    return jnp.concatenate([up[..., :nope], k_rope], axis=-1), up[..., nope:]


def _project_mla_q_lat(x: Any, w: Tuple[Any, ...], ht: int, nope: int, rope: int, jnp: Any, lax: Any) -> Tuple[Any, ...]:
    qd = ht * (nope + rope)
    if len(w) in (4, 6):
        p = fp8_linear(x, w[0], w[4] if len(w) == 6 else None, jnp, lax)
        return p[:, :qd].reshape(int(x.shape[0]), ht, nope + rope), p[:, qd:], w[1], w[2], w[3], (w[5] if len(w) == 6 else None)
    q = fp8_linear(x, w[0], w[5] if len(w) == 7 else None, jnp, lax).reshape(int(x.shape[0]), ht, nope + rope)
    return q, x @ w[1].T, w[2], w[3], w[4], (w[6] if len(w) == 7 else None)


def mla_cp_op(
    x: Any,
    mla_w: Tuple[Any, ...],
    pool_lat: Any,
    cp_mla_meta: Tuple[Any, ...],
    *,
    cp_axis: str,
    cp_size: int,
    tp_size: int,
    cp_method: str,
    heads_tp: int,
    nope: int,
    rope: int,
    v_head: int,
    lora: int,
    scale: float,
    eps: float,
    pool_sharded: bool,
    jnp: Any,
    lax: Any,
) -> Tuple[Any, Any]:
    del cp_method
    meta_eff = cp_mla_meta if len(cp_mla_meta) > 7 else (*cp_mla_meta, jnp.int32(int(cp_mla_meta[3].shape[0])))
    return mla_cp_paged_op(
        x,
        mla_w,
        pool_lat,
        meta_eff,
        q_proj_fn=_project_mla_q_lat,
        tp_ar_fn=_tp_ar,
        fp8_lin_f32_fn=fp8_linear_f32,
        cp_axis=cp_axis,
        cp_size=cp_size,
        tp_size=tp_size,
        heads_tp=heads_tp,
        nope=nope,
        rope=rope,
        v_head=v_head,
        lora=lora,
        scale=scale,
        eps=eps,
        pool_sharded=pool_sharded,
        jnp=jnp,
        lax=lax,
    )


def mla_dp_decode_op(
    x: Any,
    mla_w: Tuple[Any, ...],
    pool_lat: Any,
    dp_mla_meta: Tuple[Any, ...],
    *,
    tp_size: int,
    heads_tp: int,
    nope: int,
    rope: int,
    v_head: int,
    lora: int,
    scale: float,
    eps: float,
    dp_size: int = 1,
    pool_sharded: bool = False,
    jnp: Any,
    lax: Any,
) -> Tuple[Any, Any]:
    pages_in, kv_ends, w_row_in, valid = dp_mla_meta
    f32, i32, dt, b_loc = jnp.float32, jnp.int32, x.dtype, int(x.shape[0])
    p_r, pt, max_pg = int(pool_lat.shape[0]), int(pool_lat.shape[1]), int(pages_in.shape[1])
    cap, kv_cap = p_r * pt, max_pg * pt
    q_l, lat_l, kv_b, ln_w, o_proj, op_s = _project_mla_q_lat(x, mla_w, heads_tp, nope, rope, jnp, lax)

    def _loc(pl: Any) -> Tuple[Any, Any]:
        po = pl.reshape(cap, lora + rope).at[jnp.where(valid, w_row_in % cap, i32(cap))].set(lat_l.astype(pl.dtype), mode="drop").reshape(pl.shape)
        return po, po[pages_in % p_r].reshape(b_loc, kv_cap, lora + rope).astype(dt)

    if pool_sharded and int(dp_size) > 1:
        dp_idx = lax.axis_index("dp")
        pg_active = valid[:, None] & (jnp.arange(max_pg, dtype=i32)[None, :] < ((kv_ends + i32(pt - 1)) // i32(pt))[:, None])
        any_c = lax.pmax((jnp.any(pg_active & ((pages_in // p_r) != dp_idx)) | jnp.any(valid & ((w_row_in // cap) != dp_idx))).astype(i32), "dp") > 0

        def _xrw(pl: Any) -> Tuple[Any, Any]:
            w_all, v_all, l_all = lax.all_gather((w_row_in, valid, lat_l.astype(pl.dtype)), "dp", axis=0, tiled=True)
            po = pl.reshape(cap, lora + rope).at[jnp.where(v_all & ((w_all // cap) == dp_idx), w_all % cap, i32(cap))].set(l_all, mode="drop").reshape(pl.shape)
            p_all = lax.all_gather(pages_in, "dp", axis=0, tiled=True)
            lp = po[p_all % p_r]
            gath = lax.psum_scatter(jnp.where(((p_all // p_r) == dp_idx)[:, :, None, None], lp, jnp.zeros_like(lp)), "dp", scatter_dimension=0, tiled=True)
            return po, gath.reshape(b_loc, kv_cap, lora + rope).astype(dt)

        pool_out, gathered = lax.cond(any_c, _xrw, _loc, pool_lat)
    else:
        pool_out, gathered = _loc(pool_lat)
    kv_b3 = kv_b.astype(dt).reshape(heads_tp, nope + v_head, lora)
    q_abs = lax.dot_general(q_l[:, :, :nope], kv_b3[:, :nope, :], (((2,), (1,)), ((1,), (0,))), preferred_element_type=f32).swapaxes(0, 1).astype(dt)
    k_lat = base_norms.rms_norm(gathered[:, :, :lora], ln_w, eps, jnp=jnp, lax=lax)
    sc = (
        lax.dot_general(q_abs, k_lat, (((2,), (2,)), ((0,), (0,))), preferred_element_type=f32)
        + lax.dot_general(q_l[:, :, nope:], gathered[:, :, lora:], (((2,), (2,)), ((0,), (0,))), preferred_element_type=f32)
    ) * f32(scale)
    vmask = (valid[:, None] & (jnp.arange(kv_cap, dtype=i32)[None, :] < kv_ends[:, None]))[:, None, :]
    pr, _, sd, _ = _safe_softmax_exp(jnp.where(vmask, sc, f32(-jnp.inf)), jnp, keepdims=True)
    ctx = lax.dot_general((pr / sd).astype(dt), k_lat, (((2,), (1,)), ((0,), (0,))), preferred_element_type=f32).astype(dt)
    v_out = lax.dot_general(ctx, kv_b3[:, nope:, :], (((2,), (2,)), ((1,), (0,))), preferred_element_type=f32).swapaxes(0, 1).reshape(b_loc, heads_tp * v_head).astype(dt)
    return _tp_ar(fp8_linear_f32(v_out, o_proj, op_s, jnp, lax), tp_size, dt), pool_out


def _local_moe_experts(
    h_in: Any,
    w_in: Any,
    i_in: Any,
    start_e: Any,
    w13_l: Any,
    w2_l: Any,
    *,
    s13_l: Any = None,
    s2_l: Any = None,
    experts_local: int,
    moe_inter: int,
    topk: int,
    ep_size: int = 1,
    gmm_entry: Optional[Callable[..., Any]],
    jnp: Any,
    lax: Any,
) -> Any:
    f32, i32 = jnp.float32, jnp.int32
    is_fp8 = type(h_in) is tuple
    h_arr, out_dt = (h_in[0], jnp.bfloat16) if is_fp8 else (h_in, h_in.dtype)
    is_fp4 = str(w13_l.dtype) == "float4_e2m1fn"
    w_qdt = jnp.float4_e2m1fn if is_fp4 else jnp.float8_e4m3fn
    l_qdt = jnp.float8_e4m3fn if is_fp4 else None

    def _deq(xq: Any, sc: Any) -> Any:
        if sc.ndim == 2 and int(sc.shape[1]) > 1:
            from rtp_llm.tpu.worker.quant.mxfp import dequant_mxfp8_g32

            return dequant_mxfp8_g32(xq, sc, out_dtype=out_dt)
        return (xq.astype(f32) * sc).astype(out_dt)

    hb_fn = lambda: _deq(h_arr, h_in[1]) if is_fp8 else h_arr.astype(out_dt)
    if gmm_entry is None:
        hb, hidden = (hb_fn() if is_fp8 else h_arr), int(h_arr.shape[1])
        loc_ids = i_in.astype(i32) - start_e.astype(i32)
        dum = jnp.zeros((experts_local,), i32)
        _dq = lambda w, s: ((w.astype(f32).reshape(int(s.shape[0]), -1, int(w.shape[-1])) * s).reshape(w.shape) if s13_l is not None else w).astype(hb.dtype)

        def _exp_step(acc_e: Any, exs: Tuple[Any, ...]) -> Tuple[Any, None]:
            me = loc_ids == exs[0]

            def _add(c: Any) -> Any:
                gu = hb @ _dq(exs[1], exs[3])[:hidden, : 2 * moe_inter]
                act = base_norms.silu(gu[:, :moe_inter], jnp=jnp, lax=lax).astype(hb.dtype) * gu[:, moe_inter:]
                dn = lax.dot_general(act, _dq(exs[2], exs[4])[:moe_inter, :hidden], (((1,), (0,)), ((), ())), preferred_element_type=f32)
                return c + dn * jnp.where(me, w_in.astype(f32), f32(0.0)).sum(axis=-1)[:, None]

            return lax.cond(jnp.any(me), _add, lambda c: c, acc_e), None

        out_e, _ = lax.scan(
            _exp_step,
            jnp.zeros((hb.shape[0], hidden), f32),
            (jnp.arange(experts_local, dtype=i32), w13_l, w2_l, s13_l if s13_l is not None else dum, s2_l if s2_l is not None else dum),
        )
        return out_e.astype(hb.dtype)
    is_std_gmm = type(gmm_entry) is FunctionType and gmm_entry.__name__ in ("fused_moe_gmm", "fused_moe_gmm_local")
    if not is_std_gmm:
        return gmm_entry(hb_fn() if is_fp8 else h_arr, w13_l, w2_l, s13_l, s2_l, w_in, i_in.astype(i32), topk=topk, activation="silu", experts_start=start_e).astype(out_dt)
    from rtp_llm.tpu.worker.kernels.gmm import combine_dispatch
    from rtp_llm.tpu.worker.kernels.gmm.gmm_moe_adapter import fused_moe_gmm_local
    from rtp_llm.tpu.worker.kernels.gmm.tokamax_adapter import tokamax_gmm_call

    num_t, hidden = int(h_arr.shape[0]), int(h_arr.shape[1])
    tk = int(topk)
    rows, pad_h = num_t * tk, int(w13_l.shape[1])
    can_b256 = is_fp4 and s13_l is not None and s2_l is not None and pad_h == hidden and pad_h % 256 == 0 and int(w2_l.shape[1]) % 256 == 0 and int(w13_l.shape[2]) % 256 == 0
    m_cap = min(rows, 8192)
    tkmx = lambda lhs, rhs, sc, gs, act: tokamax_gmm_call(
        lhs=lhs, rhs=rhs, rhs_scale=sc, rhs_bias=None, group_sizes=gs, group_offset=jnp.zeros((1,), i32), fuse_act=act, out_dtype=out_dt, maybe_quantize_lhs=True, lhs_quant_dtype=l_qdt, rhs_quant_dtype=w_qdt, use_tokamax=True, multi_core=True
    )
    pad_fn = lambda x: jnp.pad(x, ((0, 0), (0, pad_h - hidden))) if pad_h > hidden else x
    _comb = lambda g2, g_idx, val_m: (
        jnp.pad(g2[:, :hidden].astype(out_dt), ((0, 1), (0, 0)))[g_idx].astype(f32) * jnp.where(val_m.reshape(num_t, tk), w_in.astype(f32), f32(0.0))[:, :, None]
    ).sum(axis=1).astype(out_dt)

    def _w4a8(xin: Any, gsin: Any) -> Any:
        if can_b256:
            from rtp_llm.tpu.worker.kernels.mxfp_moe import mxfp_moe_ffn

            return mxfp_moe_ffn(xin, None, w13_l, s13_l, w2_l, s2_l, gsin, activation="silu", rhs_layout="kn", mode="tokamax_b256_fused", out_dtype=out_dt, interleaved_gate_up=False)
        return tkmx(tkmx(xin, w13_l, s13_l, gsin, "silu")[:, : int(w2_l.shape[1])], w2_l, s2_l, gsin, None)

    def _sort() -> Tuple[Any, ...]:
        lids = i_in.astype(i32).reshape(-1) - start_e.astype(i32)
        wf = w_in.astype(f32).reshape(-1)
        vm = (lids >= 0) & (lids < experts_local) & (wf != f32(0.0))
        pos, cnt = combine_dispatch.counting_sort_positions(jnp.where(vm, lids, i32(experts_local)), experts_local + 1)
        return lids, wf, vm, pos, cnt, jnp.arange(num_t, dtype=i32).repeat(tk)

    def _run_fb(hb: Any) -> Any:
        if not is_fp4:
            return fused_moe_gmm_local(
                hb, w13_l, w2_l, s13_l, s2_l, w_in, i_in.astype(i32), topk=tk, activation="silu", experts_start=start_e, skip_padded_tokens=True, use_tokamax=True, multi_core=True
            ).astype(out_dt)
        lids, _, val_m, pos, cnt, tok_f = _sort()
        if pos is not None:
            gs, sp_i = cnt[:experts_local], jnp.where(val_m, pos, i32(rows))
            xs = hb[jnp.zeros((rows + 1,), i32).at[sp_i].set(tok_f, mode="drop")[:rows]]
            g_idx = sp_i.reshape(num_t, tk)
        else:
            key = jnp.where(val_m, lids, i32(experts_local))
            order = jnp.argsort(key, stable=True)
            gs = jnp.bincount(key, length=experts_local + 1)[:experts_local].astype(i32)
            xs = hb[tok_f[order]]
            g_idx = jnp.where(val_m, jnp.empty_like(order).at[order].set(jnp.arange(rows, dtype=i32)), i32(rows)).reshape(num_t, tk)
        return _comb(_w4a8(pad_fn(xs), gs), g_idx, val_m)

    if ep_size > 1 and rows > 2048 and m_cap < rows and (experts_local + 1) <= 512 and rows % 512 == 0:
        si = _sort()
        if si[3] is not None:
            _, wf, val_m, pos, cnt, tok_f = si
            gs, n_loc = cnt[:experts_local], cnt[:experts_local].sum()

            def _sc_fast(_: Any) -> Any:
                from rtp_llm.tpu.worker.kernels.gmm.sparse_core import ragged_gather_reduce, ragged_gather_v2

                ts = jnp.zeros((m_cap + 1,), i32).at[jnp.where(val_m, pos, i32(m_cap))].set(tok_f, mode="drop")[:m_cap]
                g0 = jnp.zeros((1,), i32)
                if is_fp8:
                    gathered = _deq(lax.bitcast_convert_type(ragged_gather_v2(lax.bitcast_convert_type(h_arr, jnp.int8), ts, g0, n_loc.reshape((1,))), h_arr.dtype), h_in[1][ts])
                    xin = pad_fn(gathered)
                else:
                    xin = ragged_gather_v2(pad_fn(h_arr.astype(out_dt)), ts, g0, n_loc.reshape((1,)))
                g2 = _w4a8(xin, gs)
                if tk >= 2:
                    return ragged_gather_reduce(g2[:, :hidden].astype(jnp.bfloat16), jnp.where(val_m, pos, i32(0)), wf, val_m, tk).astype(out_dt)
                return _comb(g2, jnp.where(val_m, pos, i32(m_cap)).reshape(num_t, tk), val_m)

            return lax.cond(n_loc <= i32(m_cap), _sc_fast, lambda _: _run_fb(hb_fn()), None)
    return _run_fb(hb_fn())


def ep_moe_or_dense_op(
    x: Any,
    ffn_w: Tuple[Any, ...],
    valid_tok: Any,
    *,
    is_moe: bool,
    tok_axis: Optional[str],
    tp_size: int,
    ep_size: int,
    experts_local: int,
    moe_inter: int,
    topk: int,
    renorm: bool,
    routed_scale: float,
    gmm_entry: Optional[Callable[..., Any]],
    jnp: Any,
    lax: Any,
) -> Any:
    i32 = jnp.int32
    if not is_moe:
        if len(ffn_w) == 4:
            args = ffn_w
        elif len(ffn_w) == 2:
            args = (ffn_w[0], ffn_w[1], None, None)
        else:
            args = ((ffn_w[0], ffn_w[1]), ffn_w[2], None, None)
        return _tp_ar(_swiglu(x, *args, jnp, lax), tp_size, x.dtype)
    nw = len(ffn_w)
    gate_w, bias, w13_l, w2_l = ffn_w[:4]
    if nw == 10:
        s13_l, s2_l, w_sgu, sd_l, w_sgu_s, sd_s = ffn_w[4:]
    elif nw == 8:
        s13_l, s2_l, w_sgu, sd_l, w_sgu_s, sd_s = (*ffn_w[4:], None, None)
    elif nw == 6:
        s13_l, s2_l, w_sgu, sd_l, w_sgu_s, sd_s = (None, None, ffn_w[4], ffn_w[5], None, None)
    else:
        s13_l, s2_l, w_sgu, sd_l, w_sgu_s, sd_s = (None, None, (ffn_w[4], ffn_w[5]), ffn_w[6], None, None)
    topk_w, ids_eff = moe_router.route_noaux_bias_topk(
        x, gate_w, bias, topk=topk, route_scale=routed_scale, score_func="sigmoid", norm_topk_prob=renorm, norm_eps=RENORM_EPS, topk_impl="sort", nonfinite_uniform_fallback=False, valid_mask=valid_tok, return_ids_first=False
    )
    tp_idx = lax.axis_index(SPMD_AXIS_NAME) if tp_size > 1 else i32(0)
    shared = _swiglu(x, w_sgu, sd_l, w_sgu_s, sd_s, jnp, lax)
    if tok_axis is not None and ep_size > 1:
        _run_ep = lambda hf, wf, if_, tidx: _local_moe_experts(
            hf, wf, if_, (tidx.astype(i32) * i32(tp_size) + tp_idx.astype(i32)) * i32(experts_local), w13_l, w2_l, s13_l=s13_l, s2_l=s2_l, experts_local=experts_local, moe_inter=moe_inter, topk=topk, ep_size=ep_size, gmm_entry=gmm_entry, jnp=jnp, lax=lax
        )
        if int(x.shape[0]) >= 64 and s13_l is not None and x.dtype == jnp.bfloat16:
            if int(x.shape[1]) % 32 == 0:
                from rtp_llm.tpu.worker.quant.mxfp import quantize_mxfp8_g32

                x_q, x_sc = quantize_mxfp8_g32(x, return_u8_scale=True)
            else:
                x_q, x_sc = base_linear.quantize_act_fp8(x, jnp=jnp)
            xqa, sca, wa, ia = lax.all_gather((x_q, x_sc, topk_w, ids_eff), tok_axis, tiled=True)
            routed = lax.psum_scatter(_run_ep((xqa, sca), wa, ia, lax.axis_index(tok_axis)).astype(x.dtype), tok_axis, scatter_dimension=0, tiled=True)
        else:
            routed = spmd_mesh.ep_moe_allgather_psum_scatter(x, topk_w, ids_eff, _run_ep, tok_axis)
    else:
        routed = _local_moe_experts(
            x, topk_w, ids_eff, (tp_idx if ep_size > 1 else i32(0)).astype(i32) * i32(experts_local), w13_l, w2_l, s13_l=s13_l, s2_l=s2_l, experts_local=experts_local, moe_inter=moe_inter, topk=topk, ep_size=1, gmm_entry=gmm_entry, jnp=jnp, lax=lax
        )
    if tp_size > 1:
        if ep_size > 1:
            routed, shared = lax.psum((routed, shared), SPMD_AXIS_NAME)
        else:
            shared = lax.psum(shared, SPMD_AXIS_NAME)
    return (routed + shared).astype(x.dtype)


def _gather_seq_slots(
    arr: Any, seq_slots: Any, slot_sharded: bool, cp_axis: str, cp_size: int, jnp: Any, lax: Any
) -> Any:
    s_r = int(arr.shape[0])
    bcast = (slice(None),) + (None,) * (arr.ndim - 1)
    if slot_sharded and cp_size > 1:
        own = (seq_slots > 0) & ((seq_slots // s_r) == lax.axis_index(cp_axis))
        return lax.psum(jnp.where(own[bcast], arr[seq_slots % s_r], jnp.zeros_like(arr[seq_slots % s_r])), cp_axis)
    return jnp.where((seq_slots > 0)[bcast], arr[seq_slots], jnp.zeros_like(arr[seq_slots]))


def _unpack_kda_proj(
    x: Any, kda_w: Tuple[Any, ...], heads_tp: int, head_dim: int, conv_k: int, jnp: Any, lax: Any
) -> Tuple[Any, ...]:
    ch = heads_tp * head_dim
    if len(kda_w) in (8, 10):
        wi, wc3, fb, gb, al, dtb, on, op = kda_w[:8]
        wis, ops = (kda_w[8], kda_w[9]) if len(kda_w) == 10 else (None, None)
        p = fp8_linear(x, wi, wis, jnp, lax)
        fr, gr = int(fb.shape[1]), int(gb.shape[1])
        return p[:, :ch], p[:, ch : 2 * ch], p[:, 2 * ch : 3 * ch], p[:, 3 * ch : 3 * ch + fr] @ fb.T, p[:, 3 * ch + fr : 3 * ch + fr + gr] @ gb.T, p[:, 3 * ch + fr + gr :], wc3, al, dtb, on, op, ops
    if len(kda_w) in (11, 14):
        wqb, wfg, qc, kc, vc, fb, gb, al, dtb, on, op = kda_w[:11]
        qbs, fgs, ops = (kda_w[11], kda_w[12], kda_w[13]) if len(kda_w) == 14 else (None, None, None)
        qb = fp8_linear(x, wqb, qbs, jnp, lax)
        fg = fp8_linear(x, wfg, fgs, jnp, lax)
        fr = int(fb.shape[1])
        wc3 = jnp.concatenate([c.reshape(ch, conv_k) for c in (qc, kc, vc)], axis=0)
        return qb[:, :ch], qb[:, ch : 2 * ch], qb[:, 2 * ch : 3 * ch], fg[:, :fr] @ fb.T, fg[:, fr:] @ gb.T, qb[:, 3 * ch :], wc3, al, dtb, on, op, ops
    qp, kp, vp, qc, kc, vc, fa, fb, ga, gb, bp, al, dtb, on, op = kda_w
    wc3 = jnp.concatenate([c.reshape(ch, conv_k) for c in (qc, kc, vc)], axis=0)
    return x @ qp.T, x @ kp.T, x @ vp.T, (x @ fa.T) @ fb.T, (x @ ga.T) @ gb.T, x @ bp.T, wc3, al, dtb, on, op, None


def kda_cp_ulysses_op(
    x: Any,
    kda_w: Tuple[Any, ...],
    rec_pool_l: Any,
    conv_pool_l: Any,
    cp_kda_meta: Tuple[Any, ...],
    *,
    cp_axis: str,
    cp_size: int,
    tp_size: int,
    heads_tp: int,
    head_dim: int,
    conv_k: int,
    eps: float,
    gdn_layout: bool,
    pool_sharded: bool,
    jnp: Any,
    lax: Any,
    use_pallas: bool = False,
    mega_kda_ok: bool = False,
) -> Tuple[Any, Any, Any]:
    seq_slots, win_idx, tok_seq_idx, tok_first, tok_last, tok_valid, write_mask, final_idx = cp_kda_meta[:8]
    pref_lens = cp_kda_meta[8] if len(cp_kda_meta) > 8 else jnp.ones_like(seq_slots)
    mega_ok_dyn = (cp_kda_meta[9] != 0) if len(cp_kda_meta) > 9 else jnp.bool_(mega_kda_ok)
    f32, i32 = jnp.float32, jnp.int32
    t_loc, t_pad = int(x.shape[0]), int(x.shape[0]) * int(cp_size)
    hl = heads_tp // int(cp_size)
    ch_l = hl * head_dim
    cp_idx = lax.axis_index(cp_axis) if cp_size > 1 else i32(0)
    on_tpu = require_worker_jax().default_backend() == "tpu"
    qr, kr, vr, fr, gr, br, wc3, alog, dtb, onw, oproj, ops = _unpack_kda_proj(x, kda_w, heads_tp, head_dim, conv_k, jnp, lax)
    if cp_size > 1:
        pad_b = ((-hl) % 128) if on_tpu else 0
        bp = br.reshape(t_loc, cp_size, hl).astype(qr.dtype)
        bp_pad = jnp.pad(bp, ((0, 0), (0, 0), (0, pad_b))) if pad_b else bp
        packed = jnp.concatenate([t.reshape(t_loc, cp_size, ch_l) for t in (qr, kr, vr, fr, gr)] + [bp_pad], axis=2)
        u6 = spmd_mesh.ulysses_seq_to_head(packed, cp_axis, 0, 1).reshape(t_pad, 5 * ch_l + hl + pad_b)
        qh, kh, vh, fh, gh, bh = u6[:, :ch_l], u6[:, ch_l : 2 * ch_l], u6[:, 2 * ch_l : 3 * ch_l], u6[:, 3 * ch_l : 4 * ch_l], u6[:, 4 * ch_l : 5 * ch_l], u6[:, 5 * ch_l : 5 * ch_l + hl]
        w3h = lax.dynamic_slice(wc3.reshape(3, cp_size, ch_l, conv_k), (0, cp_idx, 0, 0), (3, 1, ch_l, conv_k)).reshape(3 * ch_l, conv_k)
        alh = lax.dynamic_slice(alog.reshape(heads_tp), (cp_idx * hl,), (hl,))
        dtbh = lax.dynamic_slice(dtb.reshape(heads_tp, head_dim), (cp_idx * hl, 0), (hl, head_dim))
    else:
        qh, kh, vh, fh, gh, bh, w3h, alh, dtbh = qr, kr, vr, fr, gr, br, wc3, alog, dtb
    b_s, km1 = int(seq_slots.shape[0]), conv_k - 1
    qkv_a, w3d = jnp.concatenate([qh, kh, vh], axis=1).astype(x.dtype), w3h.astype(x.dtype)
    sw_r = lambda a: a if gdn_layout else jnp.swapaxes(a, 2, 3)
    sw_c = lambda a: a if gdn_layout else jnp.swapaxes(a, 1, 2)

    def _conv_pref() -> Tuple[Any, Any, Any]:
        is_cont = (seq_slots > 0) & (pref_lens > 0)
        sc = jnp.where(
            is_cont[:, None, None],
            sw_c(_gather_seq_slots(conv_pool_l, seq_slots, pool_sharded, cp_axis, cp_size, jnp, lax).astype(f32)),
            f32(0.0),
        )
        sr = jnp.where(
            is_cont[:, None, None, None],
            sw_r(_gather_seq_slots(rec_pool_l, seq_slots, pool_sharded, cp_axis, cp_size, jnp, lax).astype(f32)),
            f32(0.0),
        )
        if cp_size > 1:
            sr = lax.dynamic_slice(sr, (0, cp_idx * hl, 0, 0), (b_s, hl, head_dim, head_dim))
            sc = lax.dynamic_slice(sc.reshape(b_s, km1, 3, cp_size, ch_l), (0, 0, 0, cp_idx, 0), (b_s, km1, 3, 1, ch_l)).reshape(b_s, km1, 3 * ch_l)
        tbl = jnp.concatenate([sc.reshape(b_s * km1, 3 * ch_l).astype(x.dtype), qkv_a], axis=0)
        acc_c = sum((tbl[win_idx[:, j]] * w3d[:, j][None, :]).astype(f32) for j in range(conv_k))
        return acc_c, jnp.where(write_mask[:, None, None], tbl[final_idx].astype(f32), sc), sr

    acc, sc_upd, sr_h = _conv_pref()
    yc = base_norms.silu(acc, jnp=jnp, lax=lax)
    qc = yc[:, :ch_l].reshape(t_pad, hl, head_dim)
    kc = yc[:, ch_l : 2 * ch_l].reshape(t_pad, hl, head_dim)
    vc = yc[:, 2 * ch_l :].reshape(t_pad, hl, head_dim)
    fc = fh.astype(f32).reshape(t_pad, hl, head_dim)
    if use_pallas and t_pad >= 64 and t_pad % 64 == 0:
        mega_fn = gdn_kda.kda_cp_vendor_mega if (on_tpu and head_dim == 128) else gdn_kda.kda_cp_pallas_mega
        oscan, sr_upd = lax.cond(
            mega_ok_dyn,
            lambda _: mega_fn(qc, kc, vc, fc, bh, sr_h, seq_slots, tok_seq_idx, tok_valid, alh, dtbh, head_dim=head_dim, out_dtype=x.dtype, jnp=jnp, lax=lax),
            lambda _: gdn_kda.kda_cp_chunked_vtt(
                qc, kc, vc, fc, bh.astype(f32), sr_h, tok_seq_idx, seq_slots[tok_seq_idx] > 0, tok_first, tok_last, tok_valid, alh, dtbh, head_dim=head_dim, conv_k=conv_k, compute_dt=x.dtype, jnp=jnp, lax=lax
            ),
            None,
        )
    else:
        oscan, sr_upd = gdn_kda.kda_cp_chunked_vtt(
            qc, kc, vc, fc, bh.astype(f32), sr_h, tok_seq_idx, seq_slots[tok_seq_idx] > 0, tok_first, tok_last, tok_valid, alh, dtbh, head_dim=head_dim, conv_k=conv_k, compute_dt=x.dtype, jnp=jnp, lax=lax
        )
    yo = base_norms.gated_rms_norm(oscan, gh.reshape(t_pad, hl, head_dim), onw, gate_type="sigmoid", eps=eps, out_dtype=x.dtype, jnp=jnp, lax=lax).reshape(t_pad, ch_l)
    yo_seq = yo if cp_size <= 1 else spmd_mesh.ulysses_head_to_seq(yo.reshape(t_pad, 1, ch_l), cp_axis, 0, 1).reshape(t_loc, heads_tp * head_dim)
    attn = _tp_ar(fp8_linear_f32(yo_seq, oproj, ops, jnp, lax), tp_size, x.dtype)
    rec_f = sw_r(lax.all_gather(sr_upd, cp_axis, axis=1, tiled=True) if cp_size > 1 else sr_upd).astype(rec_pool_l.dtype)
    conv_raw = lax.all_gather(sc_upd.reshape(b_s, km1, 3, 1, ch_l), cp_axis, axis=3, tiled=True).reshape(b_s, km1, 3 * heads_tp * head_dim) if cp_size > 1 else sc_upd
    conv_f = sw_c(conv_raw).astype(conv_pool_l.dtype)
    s_r = int(rec_pool_l.shape[0])
    if pool_sharded and cp_size > 1:
        locs = seq_slots % s_r
        active = write_mask & (seq_slots > 0) & ((seq_slots // s_r) == cp_idx)
    else:
        locs = seq_slots
        active = write_mask & (seq_slots > 0)
    slocs = jnp.where(active, locs, i32(s_r))
    r_o, c_o = lax.cond(
        jnp.any(active),
        lambda rc: (rc[0].at[slocs].set(rec_f, mode="drop"), rc[1].at[slocs].set(conv_f, mode="drop")),
        lambda rc: rc,
        (rec_pool_l, conv_pool_l),
    )
    return attn, r_o, c_o


def kda_dp_decode_op(
    x: Any,
    kda_w: Tuple[Any, ...],
    rec_pool_l: Any,
    conv_pool_l: Any,
    dp_kda_meta: Tuple[Any, ...],
    *,
    tp_size: int,
    heads_tp: int,
    head_dim: int,
    conv_k: int,
    eps: float,
    gdn_layout: bool,
    jnp: Any,
    lax: Any,
) -> Tuple[Any, Any, Any]:
    sl_l, sl_g, valid = dp_kda_meta
    f32, b_loc, ch = jnp.float32, int(x.shape[0]), heads_tp * head_dim
    qr, kr, vr, f_raw, g_out, b_raw, wc3, alog, dtb, onw, oproj, ops = _unpack_kda_proj(x, kda_w, heads_tp, head_dim, conv_k, jnp, lax)
    cr_raw = conv_pool_l[sl_l].astype(f32)
    cr = jnp.where((sl_g > 0)[:, None, None], cr_raw if gdn_layout else jnp.swapaxes(cr_raw, 1, 2), f32(0.0))
    win = jnp.concatenate([cr, jnp.concatenate([qr, kr, vr], axis=-1).astype(f32)[:, None, :]], axis=1)
    yc = base_norms.silu(jnp.einsum("bkc,ck->bc", win, wc3.astype(f32)), jnp=jnp, lax=lax)
    safe_s = jnp.where(valid & (sl_g > 0), sl_l, jnp.int32(conv_pool_l.shape[0]))
    c_upd = (win[:, 1:, :] if gdn_layout else jnp.swapaxes(win[:, 1:, :], 1, 2)).astype(conv_pool_l.dtype)
    c_out = conv_pool_l.at[safe_s].set(c_upd, mode="drop")
    rr = rec_pool_l[sl_l].astype(f32)
    h_in = jnp.where((sl_g > 0)[:, None, None, None], rr if gdn_layout else jnp.swapaxes(rr, 2, 3), jnp.zeros((b_loc, heads_tp, head_dim, head_dim), f32))
    o_raw, h_next = gdn_kda.kda_recurrent_decode_step(
        yc[:, :ch].reshape(b_loc, heads_tp, head_dim),
        yc[:, ch : 2 * ch].reshape(b_loc, heads_tp, head_dim),
        yc[:, 2 * ch :].reshape(b_loc, heads_tp, head_dim),
        f_raw,
        b_raw,
        h_in,
        alog,
        dtb,
        head_dim=head_dim,
        jnp=jnp,
        lax=lax,
    )
    o_norm = base_norms.gated_rms_norm(o_raw.astype(x.dtype), g_out.reshape(b_loc, heads_tp, head_dim), onw, gate_type="sigmoid", eps=eps, out_dtype=x.dtype, jnp=jnp, lax=lax).reshape(b_loc, ch)
    r_upd = (h_next if gdn_layout else jnp.swapaxes(h_next, 2, 3)).astype(rec_pool_l.dtype)
    return _tp_ar(fp8_linear_f32(o_norm, oproj, ops, jnp, lax), tp_size, x.dtype), rec_pool_l.at[safe_s].set(r_upd, mode="drop"), c_out
