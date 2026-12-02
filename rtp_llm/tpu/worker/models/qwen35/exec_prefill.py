# -*- coding: utf-8 -*-
"""Qwen3.5 GDN/FullAttn/MoE layer math ops and SPMD prefill step execution."""
from __future__ import annotations

from typing import Any, Callable, List, Mapping, Optional, Tuple

from rtp_llm.tpu.worker.modules.attention import gdn_kda as mod_gdn, gqa_rpa as mod_rpa
from rtp_llm.tpu.worker.modules.base import linear as mod_linear, norms as mod_norms, rope as mod_rope
from rtp_llm.tpu.worker.modules.moe import ep_moe as mod_ep, router as mod_router
from rtp_llm.tpu.worker.runtime import batch_meta as rt_meta, spmd_mesh as rt_mesh
from rtp_llm.tpu.worker.weights import spec_bind as w_sb
from rtp_llm.tpu.worker.models.qwen35.batching import (
    SpmdForwardOutput,
    pages_per_seq_bucket_of,
    sync_kv_block_locs,
)
from rtp_llm.tpu.worker.models.qwen35.config import LAYER_LINEAR, Qwen35Config
from rtp_llm.tpu.worker.models.qwen35.pools import (
    GdnStackStates,
    StackedGdnStates,
    _prepare_per_layer_gdn_in,
)

def moe_router_device(
    x: Any,
    gate_t: Any,
    topk: int,
    *,
    norm_topk_prob: bool = True,
    jnp: Any = None,
    lax: Any = None,
    jax: Any = None,
) -> Tuple[Any, Any]:
    if jnp is None or lax is None or jax is None:
        jax, lax, jnp = w_sb.require_worker_jax()
    logits = lax.dot_general(
        jnp.asarray(x, jnp.float32),
        jnp.asarray(gate_t, jnp.float32),
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    return mod_router.route_softmax_topk(
        logits, int(topk), renorm=bool(norm_topk_prob), pre_softmax=False, norm_eps=1e-20, jnp=jnp, lax=lax, jax=jax
    )


def gdn_recurrent_step_batched_jax(
    qkv: Any,
    b_raw: Any,
    a_raw: Any,
    conv_in: Any,
    rec_in: Any,
    conv_weight: Any,
    a_log: Any,
    dt_bias: Any,
    *,
    nk: int,
    nv: int,
    dk: int,
    dv: int,
    ker: int,
    jnp: Any = None,
    lax: Any = None,
) -> Tuple[Any, Any, Any]:
    return mod_gdn.gdn_decode_xla_step(
        qkv, b_raw, a_raw, conv_in, rec_in, conv_weight, a_log, dt_bias, nk=nk, nv=nv, dk=dk, dv=dv, ker=ker, q=1, v3_layout=False, jnp=jnp, lax=lax
    )


def _dense_dot(x: Any, w: Any, s: Any, lax: Any, jnp: Any) -> Any:
    if s is None:
        return mod_linear.bf16_dot(x, w, transpose_rhs=False, out_dtype=jnp.float32, lax=lax, jnp=jnp)
    return mod_linear.fp8_decode_linear_w8a16(x, w, s, w_is_nk=False, out_dtype=jnp.float32, lax=lax, jnp=jnp)


def _swiglu_dot(x: Any, w_gu: Any, s_gu: Any, w_d: Any, s_d: Any, lax: Any, jnp: Any) -> Any:
    g, u = jnp.split(_dense_dot(x, w_gu, s_gu, lax, jnp), 2, axis=-1)
    return _dense_dot(mod_norms.silu_mul(g, u, jnp=jnp), w_d, s_d, lax, jnp)


def _eval_ffn_layer(
    x: Any,
    ld: Mapping[str, Any],
    is_moe: bool,
    topk: int,
    n_experts: int,
    ep_ax: Any,
    ep_sz: int,
    tp_ax: Any,
    tp_sz: int,
    gmm_pre: bool,
    jax: Any,
    jnp: Any,
    lax: Any,
    *,
    override_w: Optional[Tuple[Any, Any, Any, Any]] = None,
) -> Any:
    del gmm_pre
    if not is_moe:
        out = _swiglu_dot(x, ld["w_dgu"], ld.get("s_dgu"), ld["w_dd"], ld.get("s_dd"), lax, jnp)
        return lax.psum(out, tp_ax) if tp_ax is not None and tp_sz > 1 else out
    tw, ti = moe_router_device(x, ld["gate_t"], topk, jnp=jnp, lax=lax, jax=jax)
    w13, s13, w2, s2 = override_w if override_w is not None else (ld["w13"], ld.get("s13"), ld["w2"], ld.get("s2"))
    s3 = lambda s: (s[:, :, 0, :] if (s is not None and s.ndim == 4) else s)
    routed = mod_ep.ep_moe_allgather_gmm(
        x,
        tw,
        ti,
        w13,
        w2,
        s3(s13),
        s3(s2),
        ep_axis=ep_ax,
        ep_size=max(1, int(ep_sz)),
        tp_axis=(None if ep_sz > 1 else tp_ax),
        tp_size=(1 if ep_sz > 1 else int(tp_sz)),
        n_routed=n_experts,
        activation="silu",
        gmm_rhs_pre=True,
    )
    if ep_sz <= 1 and tp_ax is not None and tp_sz > 1:
        routed = lax.psum(routed, tp_ax)
    if "w_sgu" in ld:
        sg = mod_norms.sigmoid(
            lax.dot_general(x.astype(jnp.float32), ld["shared_gate_raw_t"], (((1,), (0,)), ((), ()))), jnp=jnp
        )
        sh_l = _swiglu_dot(x, ld["w_sgu"], ld.get("s_sgu"), ld["w_sd"], ld.get("s_sd"), lax, jnp)
        if tp_ax is not None and tp_sz > 1:
            sh_l = lax.psum(sh_l, tp_ax)
        routed = routed + (sh_l * sg.astype(sh_l.dtype)).astype(routed.dtype)
    return routed


def dec_moe_dense_fp8(x: Any, mw: Mapping[str, Any], topk: int, dp: int, jax: Any, jnp: Any, lax: Any) -> Any:
    return _eval_ffn_layer(
        x, mw, True, topk, int(mw["gate_t"].shape[1]), (("dp",) if dp > 1 else None), max(1, int(dp)), None, 1, True, jax, jnp, lax
    )


def dec_moe_dense_w4(x: Any, mw: Mapping[str, Any], topk: int, dp: int, jax: Any, jnp: Any, lax: Any) -> Any:
    w13, s13, w2, s2 = mw["w13"], mw["s13"], mw["w2"], mw["s2"]
    e, k, n2 = int(w13.shape[0]), int(w13.shape[1]), int(w13.shape[2])
    m, g1, g2 = int(w2.shape[1]), int(s13.shape[1]), int(s2.shape[1])
    w13_bf = (w13.reshape(e, g1, k // g1, n2).astype(jnp.bfloat16) * s13.astype(jnp.bfloat16)).reshape(e, k, n2)
    w2_bf = (w2.reshape(e, g2, m // g2, k).astype(jnp.bfloat16) * s2.astype(jnp.bfloat16)).reshape(e, m, k)
    return _eval_ffn_layer(
        x,
        mw,
        True,
        topk,
        int(mw["gate_t"].shape[1]),
        (("dp",) if dp > 1 else None),
        max(1, int(dp)),
        None,
        1,
        True,
        jax,
        jnp,
        lax,
        override_w=(w13_bf, None, w2_bf, None),
    )


def _conv1d_multi_seq(
    qkv: Any,
    cw: Any,
    c_in: Any,
    has_c: Any,
    val: Any,
    starts: Any,
    sid: Any,
    n_slots: int,
    ker: int,
    cp_ax: Any,
    cp_sz: int,
    jnp: Any,
    lax: Any,
) -> Tuple[Any, Any]:
    t_loc, cdim = int(qkv.shape[0]), int(qkv.shape[1])
    km1 = max(0, ker - 1)
    f32, i32 = jnp.float32, jnp.int32
    cw2 = jnp.asarray(cw, f32).reshape(cdim, ker)
    has_cp = cp_ax is not None and cp_sz > 1
    if km1 == 0:
        acc = jnp.where(val[:, None], qkv.astype(f32) * cw2[:, 0][None, :], f32(0.0))
        return (acc * mod_norms.sigmoid(acc, jnp=jnp)).astype(qkv.dtype), jnp.zeros((n_slots, cdim, 0), f32)
    cp_idx = lax.axis_index(cp_ax) if has_cp else i32(0)
    if has_cp and t_loc < km1:
        qa, va, sa = (lax.all_gather(a, cp_ax, axis=0, tiled=True) for a in (qkv, val, sid))
        eq = lax.dynamic_slice(jnp.concatenate([jnp.zeros((km1, cdim), qkv.dtype), qa], 0), (cp_idx * t_loc, 0), (t_loc + km1, cdim))
        ev = lax.dynamic_slice(jnp.concatenate([jnp.zeros((km1,), jnp.bool_), va], 0), (cp_idx * t_loc,), (t_loc + km1,))
        es = lax.dynamic_slice(jnp.concatenate([jnp.zeros((km1,), i32), sa], 0), (cp_idx * t_loc,), (t_loc + km1,))
    else:
        if has_cp:
            fwd = [(i, i + 1) for i in range(cp_sz - 1)]
            hq, hv, hs = (
                jnp.where(cp_idx == 0, z, lax.ppermute(a[-km1:], cp_ax, fwd))
                for a, z in ((qkv, jnp.zeros((km1, cdim), qkv.dtype)), (val, jnp.zeros((km1,), jnp.bool_)), (sid, jnp.zeros((km1,), i32)))
            )
        else:
            hq, hv, hs = jnp.zeros((km1, cdim), qkv.dtype), jnp.zeros((km1,), jnp.bool_), jnp.zeros((km1,), i32)
        eq, ev, es = jnp.concatenate([hq, qkv], 0), jnp.concatenate([hv, val], 0), jnp.concatenate([hs, sid], 0)
    g_off = (cp_idx * i32(t_loc)) if has_cp else i32(0)
    g_t = g_off + jnp.arange(t_loc, dtype=i32)
    s0 = jnp.full((n_slots,), i32(1 << 29)).at[jnp.where(val, sid, i32(0))].min(jnp.where(val & starts, g_t, i32(1 << 29)))
    if has_cp:
        s0 = lax.pmin(s0, cp_ax)
    acc = jnp.zeros((t_loc, cdim), f32)
    for j in range(ker):
        pj = g_t - i32(km1 - j)
        s0t = s0[sid]
        res_m = val & has_c[sid] & (pj < s0t) & (pj >= s0t - km1)
        tok_m = val & ev[j : j + t_loc] & (es[j : j + t_loc] == sid)
        src_val = jnp.where(
            res_m[:, None],
            c_in[sid, :, jnp.clip(km1 - (s0t - pj), 0, km1 - 1)].astype(f32),
            jnp.where(tok_m[:, None], eq[j : j + t_loc].astype(f32), f32(0.0)),
        )
        acc = acc + src_val * cw2[:, j][None, :]
    y = jnp.where(val[:, None], acc * mod_norms.sigmoid(acc, jnp=jnp), f32(0.0)).astype(qkv.dtype)
    se = jnp.full((n_slots,), i32(-1)).at[jnp.where(val, sid, i32(0))].max(jnp.where(val, g_t, i32(-1)))
    if has_cp:
        se = lax.pmax(se, cp_ax)
    io_s = jnp.arange(n_slots, dtype=i32)[:, None]
    want_g = se[:, None] + (jnp.arange(km1, dtype=i32)[None, :] - i32(km1 - 1))
    lidx = jnp.clip(want_g - (g_off - km1), 0, t_loc + km1 - 1)
    in_loc = (se[:, None] >= 0) & (want_g >= g_off) & (want_g < g_off + t_loc) & ev[lidx] & (es[lidx] == io_s) & (want_g >= s0[:, None])
    c_p = jnp.where(in_loc[:, :, None], eq[lidx].astype(f32), f32(0.0))
    if has_cp:
        c_p = lax.psum(c_p, cp_ax)
    from_prev = (se[:, None] >= 0) & has_c[:, None] & (want_g < s0[:, None]) & (want_g >= s0[:, None] - km1)
    c_out = jnp.where(from_prev[:, :, None], c_in[io_s, :, jnp.clip(km1 - (s0[:, None] - want_g), 0, km1 - 1)].astype(f32), c_p)
    return y, c_out.swapaxes(1, 2)


def _gdn_multi_seq_recurrence(
    q: Any,
    k: Any,
    v: Any,
    a: Any,
    b: Any,
    a_log: Any,
    dt_bias: Any,
    r_in: Any,
    has_r: Any,
    val: Any,
    starts: Any,
    sid: Any,
    n_slots: int,
    n_decode: int,
    is_mixed: bool,
    nk: int,
    nv: int,
    dk: int,
    dv: int,
    cp_ax: Any,
    cp_sz: int,
    jnp: Any,
    lax: Any,
) -> Tuple[Any, Any]:
    del n_decode
    f32, i32 = jnp.float32, jnp.int32
    t_loc, rep = int(q.shape[0]), nv // nk
    has_cp = cp_ax is not None and cp_sz > 1
    if cp_sz == 1 and n_slots == 1 and not bool(is_mixed):
        o, rf = mod_gdn.gdn_chunked_pallas_prefill(
            jnp,
            lax,
            q,
            k,
            v,
            a,
            b,
            a_log,
            dt_bias,
            val,
            starts.at[0].set(starts[0] & (~has_r[0])),
            dk=dk,
            dv=dv,
            init_rec=jnp.where(has_r[0], r_in[0], jnp.zeros((nv, dk, dv), f32)),
        )
        return o.astype(v.dtype), r_in.at[0].set(rf)
    qf, kf, vf = q.astype(f32), k.astype(f32), v.astype(f32)
    q_hat = qf * lax.rsqrt(jnp.sum(qf * qf, -1, keepdims=True) + f32(1e-6)) * f32(dk**-0.5)
    k_hat = kf * lax.rsqrt(jnp.sum(kf * kf, -1, keepdims=True) + f32(1e-6))
    gx = a.astype(f32) + dt_bias.astype(f32).reshape(1, nv)
    sp_gx = jnp.where(gx > f32(20.0), gx, jnp.log1p(jnp.exp(jnp.minimum(gx, f32(20.0)))))
    gl = jnp.where(val[:, None], -jnp.exp(a_log.astype(f32).reshape(1, nv)) * sp_gx, f32(0.0))
    bt = jnp.where(val[:, None], f32(1.0) / (f32(1.0) + jnp.exp(-b.astype(f32))), f32(0.0))
    cp_idx = lax.axis_index(cp_ax) if has_cp else i32(0)
    zh = jnp.zeros((nv, dk, dv), f32)

    def _scan_toks(h0: Any, pass_i: int) -> Any:
        def _step(carry: Any, xs: Any) -> Tuple[Any, Any]:
            h, ps = carry
            qt, kt, vt, glt, btt, vt_m, st_m, s_i = xs
            base = jnp.where(st_m & vt_m, jnp.where(has_r[s_i], r_in[s_i], zh), jnp.where(vt_m & (s_i == ps), h, zh))
            hd = base * jnp.exp(glt)[:, None, None]
            kr = jnp.repeat(kt, rep, 0)
            hn = jnp.where(vt_m, hd + kr[:, :, None] * (btt[:, None] * (vt - jnp.einsum("hk,hkv->hv", kr, hd)))[:, None, :], base)
            out_t = jnp.where(vt_m, jnp.einsum("hk,hkv->hv", jnp.repeat(qt, rep, 0), hn), f32(0.0))
            return (hn, jnp.where(vt_m, s_i, ps)), (out_t, hn)

        return lax.scan(_step, (h0, sid[0] if pass_i else i32(-1)), (q_hat, k_hat, vf, gl, bt, val, starts, sid))

    (he, _), (o_loc, h_hist) = _scan_toks(zh, 0)
    if has_cp:
        fwd = [(i, i + 1) for i in range(cp_sz - 1)]
        for _ in range(1, int(cp_sz)):
            hi = jnp.where(cp_idx == 0, zh, lax.ppermute(he, cp_ax, fwd))
            ps = jnp.where(cp_idx == 0, i32(-1), lax.ppermute(jnp.where(val[-1], sid[-1], i32(-1)), cp_ax, fwd))
            (he, _), (o_loc, h_hist) = lax.cond(
                val[0] & (~starts[0]) & (sid[0] == ps),
                lambda x: _scan_toks(x, 1),
                lambda _: ((he, sid[-1]), (o_loc, h_hist)),
                hi,
            )
    is_e = val & jnp.concatenate([(sid[1:] != sid[:-1]) | (~val[1:]), jnp.ones((1,), jnp.bool_)])
    if has_cp:
        bwd = [(i + 1, i) for i in range(cp_sz - 1)]
        nv0, ns0, nst = (
            jnp.where(cp_idx == cp_sz - 1, d, lax.ppermute(a[0], cp_ax, bwd))
            for a, d in ((val, jnp.bool_(False)), (sid, i32(-1)), (starts, jnp.bool_(True)))
        )
        is_e = is_e.at[-1].set(val[-1] & (~(val[-1] & nv0 & (~nst) & (sid[-1] == ns0))))
    r_u = jnp.zeros((n_slots, nv, dk, dv), f32)
    for ti in range(t_loc):
        r_u = jnp.where(is_e[ti], r_u.at[sid[ti]].set(h_hist[ti]), r_u)
    return o_loc.astype(v.dtype), (lax.psum(r_u, cp_ax) if has_cp else r_u)


def _cp_full_attn(
    q_rot: Any,
    k_rot: Any,
    v: Any,
    kv_loc: Any,
    seq_lens: Any,
    cu_q: Any,
    bt_loc: Any,
    owners: Any,
    n_real: int,
    t_bkt: int,
    sm_scale: float,
    cp_ax: str,
    rpa_fn: Any,
    jnp: Any,
    lax: Any,
) -> Tuple[Any, Any]:
    i32, cp_idx = jnp.int32, lax.axis_index(cp_ax)
    t_loc, nq_l, hd = int(q_rot.shape[0]), int(q_rot.shape[1]), int(q_rot.shape[2])
    q_a, k_a, v_a = (lax.all_gather(a, cp_ax, axis=0, tiled=True) for a in (q_rot, k_rot, v))
    n_seqs = int(bt_loc.shape[0])
    idx_g = jnp.arange(t_bkt, dtype=i32)
    t_sid = jnp.zeros((t_bkt,), i32)
    t_val = jnp.zeros((t_bkt,), jnp.bool_)
    for s in range(n_seqs):
        m = (s < n_real) & (idx_g >= cu_q[s]) & (idx_g < cu_q[s + 1])
        t_val = t_val | m
        t_sid = jnp.where(m, i32(s), t_sid)
    m_own = (owners == cp_idx) & (jnp.arange(n_seqs, dtype=i32) < n_real)
    ql_s = cu_q[1:] - cu_q[:-1]
    cu_o = jnp.concatenate([jnp.zeros((1,), i32), jnp.cumsum(jnp.where(m_own, ql_s, i32(0)), dtype=i32)])
    own_t = m_own[t_sid] & t_val
    dst = jnp.where(own_t, cu_o[t_sid] + (idx_g - cu_q[t_sid]), i32(t_bkt - 1))
    scat = lambda x: jnp.zeros_like(x).at[dst].set(jnp.where(own_t[:, None, None], x, jnp.zeros_like(x)))
    nd = jnp.sum((m_own & (ql_s == 1) & (seq_lens > 0)).astype(i32))
    o_p, kv_n = rpa_fn(
        scat(q_a),
        scat(k_a),
        scat(v_a),
        kv_loc,
        jnp.where(m_own, seq_lens + ql_s, i32(0)),
        bt_loc.reshape(-1),
        cu_o,
        jnp.stack([nd, nd, i32(n_seqs)]),
        update_kv_cache=True,
        sm_scale=sm_scale,
    )
    o_all = lax.psum(jnp.where(own_t[:, None, None], o_p[dst], jnp.zeros_like(q_a)), cp_ax)
    return lax.dynamic_slice(o_all, (cp_idx * t_loc, 0, 0), (t_loc, nq_l, hd)), kv_n


def _full_attn_block(
    xn: Any,
    ld: Mapping[str, Any],
    cfg: Qwen35Config,
    lcfg: Qwen35Config,
    kv_l: Any,
    cos: Any,
    sin: Any,
    is_prefill: bool,
    n_decode: int,
    seq_lens: Any,
    cu_q: Any,
    bt_loc: Any,
    owners: Any,
    n_real: int,
    tb: int,
    cp_ax: Any,
    cp_sz: int,
    tp_ax: Any,
    tp_sz: int,
    sm_scale: float,
    jnp: Any,
    lax: Any,
) -> Tuple[Any, Any]:
    nh_l, nkv_l, hd = lcfg.num_attention_heads, lcfg.num_key_value_heads, cfg.head_dim
    qr = _dense_dot(xn, ld["q_w"], ld.get("q_s"), lax, jnp)
    if cfg.attn_output_gate:
        q4 = qr.reshape(-1, nh_l, 2, hd)
        q_h, gate = q4[:, :, 0, :], q4[:, :, 1, :].reshape(-1, nh_l * hd)
    else:
        q_h, gate = qr.reshape(-1, nh_l, hd), None
    k_h = _dense_dot(xn, ld["k_w"], ld.get("k_s"), lax, jnp).reshape(-1, nkv_l, hd)
    v_h = _dense_dot(xn, ld["v_w"], ld.get("v_s"), lax, jnp).reshape(-1, nkv_l, hd)
    q_r = mod_rope.apply_partial_rope(
        mod_norms.zero_centered_rms_norm(q_h, ld["q_norm"], eps=cfg.rms_norm_eps, out_dtype=q_h.dtype, jnp=jnp, lax=lax),
        cos,
        sin,
        jnp=jnp,
    )
    k_r = mod_rope.apply_partial_rope(
        mod_norms.zero_centered_rms_norm(k_h, ld["k_norm"], eps=cfg.rms_norm_eps, out_dtype=k_h.dtype, jnp=jnp, lax=lax),
        cos,
        sin,
        jnp=jnp,
    )
    rpa_fn = mod_rpa.resolve_rpa_fn(head_dim=hd)
    if not is_prefill:
        meta = mod_rpa.build_rpa_decode_meta(bt_loc, seq_lens, int(kv_l.shape[0]), jnp)
        core, kv_out = rpa_fn(
            q_r,
            k_r,
            v_h,
            kv_l,
            meta.kvl_safe,
            meta.bt_safe,
            jnp.arange(int(bt_loc.shape[0]) + 1, dtype=jnp.int32),
            meta.dist_safe,
            update_kv_cache=True,
            sm_scale=sm_scale,
        )
    elif cp_ax is not None and cp_sz > 1:
        core, kv_out = _cp_full_attn(q_r, k_r, v_h, kv_l, seq_lens, cu_q, bt_loc, owners, n_real, tb, sm_scale, cp_ax, rpa_fn, jnp, lax)
    else:
        kv_lens = jnp.where(jnp.arange(int(seq_lens.shape[0]), dtype=jnp.int32) < n_real, seq_lens + (cu_q[1:] - cu_q[:-1]), jnp.int32(0))
        core, kv_out = rpa_fn(
            q_r, k_r, v_h, kv_l, kv_lens, bt_loc.reshape(-1), cu_q, jnp.asarray([n_decode, n_decode, n_real], jnp.int32), update_kv_cache=True, sm_scale=sm_scale
        )
    cf = core.reshape(-1, nh_l * hd)
    if gate is not None:
        cf = cf * mod_norms.sigmoid(gate.astype(jnp.float32), jnp=jnp).astype(cf.dtype)
    attn_out = _dense_dot(cf, ld["o_w"], ld.get("o_s"), lax, jnp)
    return (lax.psum(attn_out, tp_ax) if tp_ax is not None and tp_sz > 1 else attn_out), kv_out


def _run_transformer_layer(
    x: Any,
    ld: Mapping[str, Any],
    kind: str,
    is_moe: bool,
    cfg: Qwen35Config,
    lcfg: Qwen35Config,
    c_in_l: Any,
    r_in_l: Any,
    has_g: Any,
    kv_l: Any,
    cos: Any,
    sin: Any,
    is_prefill: bool,
    is_mixed: bool,
    n_dec: int,
    val: Any,
    st: Any,
    sid: Any,
    sl: Any,
    cu_q: Any,
    bt: Any,
    ow: Any,
    nr: int,
    nsl: int,
    tb: int,
    cp_a: Any,
    cp_s: int,
    ep_a: Any,
    ep_s: int,
    tp_a: Any,
    tp_s: int,
    gmm_pre: bool,
    sm: float,
    jax: Any,
    jnp: Any,
    lax: Any,
) -> Tuple[Any, Any, Any, Any]:
    xn = mod_norms.zero_centered_rms_norm(x, ld["ln1"], eps=cfg.rms_norm_eps, out_dtype=x.dtype, jnp=jnp, lax=lax)
    c_out = r_out = kv_out = None
    if kind == LAYER_LINEAR:
        nk_l, nv_l = lcfg.linear_num_key_heads, lcfg.linear_num_value_heads
        dk, dv, ker = cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.linear_conv_kernel_dim
        qkv, z, ar, br = (_dense_dot(xn, ld[f"{k}_w"], ld.get(f"{k}_s"), lax, jnp) for k in ("qkv", "z", "a", "b"))
        if not is_prefill:
            if mod_gdn.can_use_pallas_gdn_decode(1, c_in_l, r_in_l, int(qkv.shape[-1]), dk, dv, jax):
                core, c_out, r_out = mod_gdn.gdn_decode_pallas_step(
                    qkv,
                    br,
                    ar,
                    c_in_l,
                    r_in_l,
                    ld["conv1d"],
                    ld["A_log"],
                    ld["dt_bias"],
                    mod_gdn.build_gdn_decode_meta(int(qkv.shape[0]), jnp, active_mask=val),
                    nk=nk_l,
                    nv=nv_l,
                    dk=dk,
                    dv=dv,
                    ker=ker,
                    jnp=jnp,
                    v3_layout=False,
                )
            else:
                core, c_out, r_out = mod_gdn.gdn_decode_xla_step(
                    qkv, br, ar, c_in_l, r_in_l, ld["conv1d"], ld["A_log"], ld["dt_bias"], nk=nk_l, nv=nv_l, dk=dk, dv=dv, ker=ker, q=1, v3_layout=False, jnp=jnp, lax=lax
                )
        else:
            qkv_c, c_out = _conv1d_multi_seq(qkv, ld["conv1d"], c_in_l, has_g, val, st, sid, nsl, ker, cp_a, cp_s, jnp, lax)
            d_k = nk_l * dk
            core, r_out = _gdn_multi_seq_recurrence(
                qkv_c[:, :d_k].reshape(-1, nk_l, dk),
                qkv_c[:, d_k : 2 * d_k].reshape(-1, nk_l, dk),
                qkv_c[:, 2 * d_k :].reshape(-1, nv_l, dv),
                ar,
                br,
                ld["A_log"],
                ld["dt_bias"],
                r_in_l,
                has_g,
                val,
                st,
                sid,
                nsl,
                n_dec,
                is_mixed,
                nk_l,
                nv_l,
                dk,
                dv,
                cp_a,
                cp_s,
                jnp,
                lax,
            )
        normed = mod_norms.gated_rms_norm(
            core.reshape(-1, dv), z.reshape(-1, dv), ld["gdn_norm"], gate_type="silu", eps=1e-6, out_dtype=x.dtype, jnp=jnp, lax=lax
        ).reshape(int(x.shape[0]), nv_l * dv)
        attn_out = _dense_dot(normed, ld["out_w"], ld.get("out_s"), lax, jnp)
        if tp_a is not None and tp_s > 1:
            attn_out = lax.psum(attn_out, tp_a)
    else:
        attn_out, kv_out = _full_attn_block(
            xn, ld, cfg, lcfg, kv_l, cos, sin, is_prefill, n_dec, sl, cu_q, bt, ow, nr, tb, cp_a, cp_s, tp_a, tp_s, sm, jnp, lax
        )
    h = x + attn_out
    ffn_in = mod_norms.zero_centered_rms_norm(h, ld["ln2"], eps=cfg.rms_norm_eps, out_dtype=h.dtype, jnp=jnp, lax=lax)
    ffn_out = _eval_ffn_layer(
        ffn_in, ld, is_moe, cfg.num_experts_per_tok, cfg.num_experts, ep_a, ep_s, tp_a, tp_s, gmm_pre, jax, jnp, lax
    )
    return (h + ffn_out).astype(x.dtype), c_out, r_out, kv_out


def run_prefill_step(
    executor: Any,
    token_ids: List[int],
    seq_lens: List[int],
    cu_q: List[int],
    block_tables: List[List[int]],
    gdn_st: Any,
    cmp_lg: bool,
    emit_pn: bool,
    hidden_in: Any,
    seq_keys: Any,
    is_mixed: bool,
    n_decode: int,
    mrope_pos: Any,
    token_resolver: Optional[Callable[[Any], Any]] = None,
) -> SpmdForwardOutput:
    import numpy as np

    jax, _, jnp = w_sb.require_worker_jax()
    n_r, t_r = len(seq_lens), int(cu_q[-1])
    cp_s = max(1, int(executor.mode_cfg.prefill_cp_size))
    tb = (-(-executor.step_exec.pick_prefill_bucket(max(1, t_r)) // cp_s)) * cp_s
    pps = pages_per_seq_bucket_of(max([len(r) for r in block_tables], default=1))
    owners, bt_l = sync_kv_block_locs(executor.owner_map, block_tables, executor._norm_keys(seq_keys, block_tables, n_r), pps, n_r)
    val_n = np.zeros((tb,), np.bool_)
    st_n = np.zeros((tb,), np.bool_)
    sid_n = np.zeros((tb,), np.int32)
    val_n[:t_r] = True
    for s in range(n_r):
        c0, c1 = int(cu_q[s]), int(cu_q[s + 1])
        if c1 > c0:
            st_n[c0] = True
            sid_n[c0:c1] = s
    mesh = executor.w.prefill_mesh
    c_list, r_list, has_g = _prepare_per_layer_gdn_in(
        gdn_st, max(1, n_r), executor._p_gdn, range(n_r), executor.cfg, executor.tp_size, mesh, jax, jnp
    )
    tax = "cp" if ("cp" in mesh.axis_names and cp_s > 1) else None
    se, has_mr = (hidden_in is not None), (mrope_pos is not None)
    tok_sh = rt_mesh.make_sharding(mesh, (tax, None) if tax else ())
    pos_sh = rt_mesh.make_sharding(mesh, (tax,) if tax else ())
    if se:
        entry = jax.device_put(jnp.pad(jnp.asarray(hidden_in, jnp.bfloat16), ((0, tb - t_r), (0, 0)))[:tb], tok_sh)
    else:
        t_arr = jnp.asarray(np.pad(np.asarray(token_ids[:t_r], np.int32), (0, tb - t_r)), jnp.int32)
        entry = jax.device_put(token_resolver(t_arr) if token_resolver is not None else t_arr, pos_sh)
    if not executor._p_full:
        pos_d = None
    elif has_mr:
        mr = np.asarray(mrope_pos, np.int32)
        mr_p = np.zeros((3, tb), np.int32)
        mr_p[:, : mr.shape[1]] = mr
        pos_d = jax.device_put(jnp.asarray(mr_p, jnp.int32), rt_mesh.make_sharding(mesh, (None, tax) if tax else ()))
    else:
        p_np = rt_meta.infer_positions(cu_q, seq_lens)
        pa = np.zeros((tb,), np.int32)
        pa[: len(p_np)] = p_np
        pos_d = jax.device_put(jnp.asarray(pa, jnp.int32), pos_sh)
    meta_tail = (
        jax.device_put(jnp.asarray(seq_lens, jnp.int32), executor._rep_pre),
        jax.device_put(jnp.asarray(cu_q[: n_r + 1], jnp.int32), executor._rep_pre),
        jax.device_put(jnp.asarray(bt_l, jnp.int32), executor._rep_pre),
        jax.device_put(jnp.asarray(val_n), pos_sh),
        jax.device_put(jnp.asarray(st_n), pos_sh),
        jax.device_put(jnp.asarray(sid_n), pos_sh),
        jax.device_put(jnp.asarray(owners, jnp.int32), executor._rep_pre),
        jnp.int32(n_r),
        jnp.int32(n_decode),
        jax.device_put(has_g, executor._rep_pre),
    )
    wv, _ = executor.w.stable_view(is_prefill=True, stage_entry=se, compute_logits=cmp_lg)
    fin, pre_h, lg = executor._run_groups_and_final(
        is_prefill=True,
        tb=tb,
        pps=pps,
        se=se,
        cmp_lg=cmp_lg,
        emit_pn=emit_pn,
        is_mixed=is_mixed,
        has_mr=has_mr,
        entry=entry,
        pos_a=pos_d,
        meta_tail=meta_tail,
        c_list=c_list,
        r_list=r_list,
        wv=wv,
    )
    gdn_out = (
        StackedGdnStates(n_r, executor._p_gdn, tuple(c_list), tuple(r_list), executor._p_gdn, tuple(range(n_r)), 1)
        if executor._p_gdn > 0
        else GdnStackStates.fresh(n_r, 0)
    )
    return SpmdForwardOutput(
        fin[:t_r],
        gdn_out,
        None if lg is None else lg[:t_r],
        None if pre_h is None else pre_h[:t_r],
        fin if executor.stage.is_last_stage else None,
        pre_h,
        n_r,
        t_r,
    )
