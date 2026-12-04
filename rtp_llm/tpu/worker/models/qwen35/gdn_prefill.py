# -*- coding: utf-8 -*-
"""Qwen3.5 multi-sequence Conv1D and chunked Pallas / WY CP-GDN prefill kernels (lazy JAX)."""
from __future__ import annotations

from typing import Any, Optional, Tuple

from rtp_llm.tpu.worker.modules.attention import gdn_kda as mod_gdn
from rtp_llm.tpu.worker.modules.base import norms as mod_norms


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
    *,
    tap_slot: Any = None,
    tap_slots: int = 0,
) -> Any:
    t_loc, cdim = int(qkv.shape[0]), int(qkv.shape[1])
    km1, k_taps = max(0, ker - 1), max(0, int(tap_slots))
    f32, i32 = jnp.float32, jnp.int32
    cw2 = jnp.asarray(cw, f32).reshape(cdim, ker)
    has_cp = cp_ax is not None and cp_sz > 1
    if km1 == 0:
        acc = jnp.where(val[:, None], qkv.astype(f32) * cw2[:, 0][None, :], f32(0.0))
        y = (acc * mod_norms.sigmoid(acc, jnp=jnp)).astype(qkv.dtype)
        c_zero = jnp.zeros((n_slots, cdim, 0), f32)
        if k_taps > 0:
            return y, c_zero, jnp.zeros((k_taps, cdim, 0), f32)
        return y, c_zero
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
    s0t = s0[sid]
    res_base = val & has_c[sid]

    def _gather_src(pj: Any, idx_slice: Any, extra_tok_mask: Any = None) -> Any:
        res_m = res_base & (pj < s0t) & (pj >= s0t - km1)
        tok_m = val & ev[idx_slice] & (es[idx_slice] == sid)
        if extra_tok_mask is not None:
            tok_m = tok_m & extra_tok_mask
        return jnp.where(
            res_m[:, None],
            c_in[sid, :, jnp.clip(km1 - (s0t - pj), 0, km1 - 1)].astype(f32),
            jnp.where(tok_m[:, None], eq[idx_slice].astype(f32), f32(0.0)),
        )

    acc = jnp.zeros((t_loc, cdim), f32)
    for j in range(ker):
        acc = acc + _gather_src(g_t - i32(km1 - j), slice(j, j + t_loc)) * cw2[:, j][None, :]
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
    if k_taps <= 0:
        return y, c_out.swapaxes(1, 2)
    if tap_slot is None:
        return y, c_out.swapaxes(1, 2), jnp.zeros((k_taps, cdim, km1), f32)
    tok_idx = jnp.arange(t_loc, dtype=i32)
    cols = [_gather_src(g_t - i32(km1 - 1 - j), tok_idx + i32(1 + j), (g_t - i32(km1 - 1 - j)) >= s0t) for j in range(km1)]
    tok_conv = jnp.stack(cols, axis=-1)
    ts_idx = jnp.where(val & (tap_slot >= 0) & (tap_slot < k_taps), tap_slot, i32(k_taps))
    conv_taps = jnp.zeros((k_taps, cdim, km1), f32).at[ts_idx].set(tok_conv, mode="drop")
    if has_cp:
        conv_taps = lax.psum(conv_taps, cp_ax)
    return y, c_out.swapaxes(1, 2), conv_taps


def _wy_stage1_chunks(
    q_hat: Any,
    k_hat: Any,
    vf: Any,
    gl: Any,
    bt: Any,
    nt: int,
    c_sz: int,
    nk: int,
    nv: int,
    dk: int,
    dv: int,
    jnp: Any,
    lax: Any,
) -> Tuple[Any, Any, Any, Any, Any, Any]:
    f32, i32, rep = jnp.float32, jnp.int32, nv // nk
    act_dt = jnp.bfloat16 if vf.dtype == jnp.bfloat16 else f32
    qc = q_hat.astype(act_dt).reshape(nt, c_sz, nk, dk).swapaxes(1, 2)
    kc = k_hat.astype(act_dt).reshape(nt, c_sz, nk, dk).swapaxes(1, 2)
    vc = vf.astype(act_dt).reshape(nt, c_sz, nv, dv).swapaxes(1, 2)
    gl_c = gl.reshape(nt, c_sz, nv).swapaxes(1, 2)
    bt_c = bt.reshape(nt, c_sz, nv).swapaxes(1, 2)
    g_cum = jnp.cumsum(gl_c, axis=-1)
    g_map = jnp.exp(jnp.minimum(g_cum[:, :, :, None] - g_cum[:, :, None, :], f32(0.0)))
    g_fwd = jnp.exp(jnp.minimum(g_cum, f32(0.0)))
    g_bwd = jnp.exp(jnp.minimum(g_cum[:, :, -1:] - g_cum, f32(0.0)))
    exp_gl = jnp.exp(jnp.minimum(g_cum[:, :, -1], f32(0.0)))
    iota = jnp.arange(c_sz, dtype=i32)
    s_lower, lower = (iota[:, None] > iota[None, :]), (iota[:, None] >= iota[None, :])
    kk_kq = lax.dot_general(kc, kc, (((3,), (3,)), ((0, 1), (0, 1))), preferred_element_type=f32)
    qk_kq = lax.dot_general(qc, kc, (((3,), (3,)), ((0, 1), (0, 1))), preferred_element_type=f32)
    t_mat = jnp.where(
        iota[:, None] == iota[None, :],
        f32(1.0),
        jnp.where(s_lower[None, None, :, :], jnp.repeat(kk_kq, rep, axis=1) * bt_c[:, :, :, None] * g_map, f32(0.0)),
    )
    t_inv = mod_gdn.invert_lower_tri_batched(jnp, lax, t_mat.reshape(nt * nv, c_sz, c_sz), out_dtype=act_dt).reshape(nt, nv, c_sz, c_sz)
    k_rep, q_rep, dn_cc = jnp.repeat(kc, rep, axis=1), jnp.repeat(qc, rep, axis=1), (((3,), (2,)), ((0, 1), (0, 1)))
    u = lax.dot_general(t_inv, (vc * bt_c[:, :, :, None].astype(vc.dtype)).astype(act_dt), dn_cc, preferred_element_type=f32).astype(act_dt)
    w = lax.dot_general(t_inv, (k_rep * (bt_c * g_fwd)[:, :, :, None].astype(k_rep.dtype)).astype(act_dt), dn_cc, preferred_element_type=f32).astype(act_dt)
    q_g = (q_rep * g_fwd[:, :, :, None].astype(q_rep.dtype)).astype(act_dt)
    k_bwd = (k_rep * g_bwd[:, :, :, None].astype(k_rep.dtype)).astype(act_dt)
    out_qk = (jnp.repeat(qk_kq, rep, axis=1) * jnp.where(lower[None, None, :, :], g_map, f32(0.0))).astype(act_dt)
    return u, w, q_g, k_bwd, out_qk, exp_gl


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
    *,
    tap_slot: Any = None,
    tap_slots: int = 0,
) -> Any:
    del n_decode, is_mixed
    f32, i32 = jnp.float32, jnp.int32
    t_loc, rep, k_taps = int(q.shape[0]), nv // nk, max(0, int(tap_slots))
    has_cp = cp_ax is not None and cp_sz > 1
    cp_idx = lax.axis_index(cp_ax) if has_cp else i32(0)
    zh = jnp.zeros((nv, dk, dv), f32)
    ts_in = jnp.full((t_loc,), i32(-1), i32) if (tap_slot is None or k_taps <= 0) else tap_slot
    c_sz = next((c for c in (64, 32, 16, 8, 4, 2) if t_loc >= c and (t_loc % c) == 0), max(1, t_loc))
    nt = t_loc // c_sz
    g_t = (cp_idx * i32(t_loc) if has_cp else i32(0)) + jnp.arange(t_loc, dtype=i32)

    first_g_loc = jnp.min(jnp.where(val, g_t, i32(1 << 29)))
    first_g = lax.pmin(first_g_loc, cp_ax) if has_cp else first_g_loc
    s0_loc = jnp.min(jnp.where(val & (g_t == first_g), sid, i32(1 << 29)))
    s0_raw = lax.pmin(s0_loc, cp_ax) if has_cp else s0_loc
    s0 = jnp.where(s0_raw < i32(1 << 29), s0_raw, i32(0))

    is_single_local = (~jnp.any(val & starts & (g_t > first_g))) & (~jnp.any(val[1:] & val[:-1] & (sid[1:] != sid[:-1])))
    if has_cp:
        min_sid = lax.pmin(jnp.min(jnp.where(val, sid, i32(1 << 29))), cp_ax)
        max_sid = lax.pmax(jnp.max(jnp.where(val, sid, i32(-1))), cp_ax)
        is_single = (lax.pmin(is_single_local.astype(i32), cp_ax) == 1) & ((max_sid <= min_sid) | (max_sid < 0))
    else:
        is_single = is_single_local

    if k_taps > 0 and c_sz > 1:
        ts_c0 = ts_in.reshape(nt, c_sz)
        val_c0 = val.reshape(nt, c_sz)
        mid_tap_any = jnp.any(val_c0[:, :-1] & (ts_c0[:, :-1] >= 0) & (ts_c0[:, :-1] < k_taps))
        is_single_use = is_single & (~(lax.pmax(mid_tap_any.astype(i32), cp_ax) > 0 if has_cp else mid_tap_any))
    else:
        is_single_use = is_single

    mid_cont_loc = jnp.any(val & starts & (g_t > first_g) & has_r[sid])
    has_mid_cont = (lax.pmax(mid_cont_loc.astype(i32), cp_ax) > 0) if has_cp else mid_cont_loc

    def _finish_single(rf: Any, h_chunks: Any) -> Any:
        rf_fin = lax.psum(jnp.where(cp_idx == cp_sz - 1, rf, zh), cp_ax) if has_cp else rf
        has_any = lax.pmax(jnp.any(val).astype(i32), cp_ax) > 0 if has_cp else jnp.any(val)
        r_u = jnp.where(has_any, jnp.zeros((n_slots, nv, dk, dv), f32).at[s0].set(rf_fin), jnp.zeros((n_slots, nv, dk, dv), f32))
        if k_taps <= 0:
            return r_u
        ts_e, val_e = ts_in.reshape(nt, c_sz)[:, -1], val.reshape(nt, c_sz)[:, -1]
        end_idx = jnp.where(val_e & (ts_e >= 0) & (ts_e < k_taps), ts_e, i32(k_taps))
        rec_taps = jnp.zeros((k_taps, nv, dk, dv), f32).at[end_idx].set(h_chunks, mode="drop")
        return r_u, (lax.psum(rec_taps, cp_ax) if has_cp else rec_taps)

    def _run_pallas_single(_: Any) -> Any:
        init_r = jnp.where(has_r[s0], r_in[s0], zh)
        starts_eff = jnp.where(g_t == first_g, starts & (~has_r[s0]), starts)
        res_s = mod_gdn.cp_gdn_forward(
            jnp, lax, q, k, v, a, b, a_log, dt_bias, val, starts_eff, sid,
            dk=dk, dv=dv, cp_axis=(cp_ax if has_cp else "cp"), cp_size=(cp_sz if has_cp else 1),
            init_rec=init_r, tap_stride_chunks=(1 if k_taps > 0 else None),
        )
        fin = _finish_single(res_s[1], res_s[2] if k_taps > 0 else None)
        if k_taps <= 0:
            return res_s[0].astype(v.dtype), fin
        return res_s[0].astype(v.dtype), fin[0], fin[1]

    def _compute_inputs(*, need_q: bool = True) -> Tuple[Any, Any, Any, Any, Any, Any]:
        qf, kf, vf = (q.astype(f32) if need_q else None), k.astype(f32), v.astype(f32)
        q_hat = None if qf is None else (qf * lax.rsqrt(jnp.sum(qf * qf, -1, keepdims=True) + f32(1e-6)) * f32(dk**-0.5))
        k_hat = kf * lax.rsqrt(jnp.sum(kf * kf, -1, keepdims=True) + f32(1e-6))
        gx = a.astype(f32) + dt_bias.astype(f32).reshape(1, nv)
        sp_gx = jnp.where(gx > f32(20.0), gx, jnp.log1p(jnp.exp(jnp.minimum(gx, f32(20.0)))))
        gl = jnp.where(val[:, None], -jnp.exp(jnp.minimum(a_log.astype(f32).reshape(1, nv), f32(30.0))) * sp_gx, f32(0.0))
        bt = jnp.where(val[:, None], f32(1.0) / (f32(1.0) + jnp.exp(-b.astype(f32))), f32(0.0))
        is_e = val & jnp.concatenate([(sid[1:] != sid[:-1]) | (~val[1:]), jnp.ones((1,), jnp.bool_)])
        if has_cp:
            bwd = [(i + 1, i) for i in range(cp_sz - 1)]
            nv0, ns0, nst = (
                jnp.where(cp_idx == cp_sz - 1, d, lax.ppermute(arr[0], cp_ax, bwd))
                for arr, d in ((val, jnp.bool_(False)), (sid, i32(-1)), (starts, jnp.bool_(True)))
            )
            is_e = is_e.at[-1].set(val[-1] & (~(val[-1] & nv0 & (~nst) & (sid[-1] == ns0))))
        return q_hat, k_hat, vf, gl, bt, is_e

    def _extract_multi_states(init_r: Any, starts_eff: Any, rf: Any, h_chunks: Any) -> Tuple[Any, Any]:
        _, k_hat, vf, gl, bt, is_e = _compute_inputs(need_q=False)
        if has_cp:
            fwd = [(i, i + 1) for i in range(cp_sz - 1)]
            h_enter_0 = jnp.where(cp_idx == 0, init_r, lax.ppermute(rf, cp_ax, fwd))
        else:
            h_enter_0 = init_r
        h_before = jnp.concatenate([h_enter_0[None], h_chunks[:-1]], axis=0) if nt > 1 else h_enter_0[None]
        r_zero = jnp.zeros((n_slots, nv, dk, dv), f32)
        taps_zero = jnp.zeros((max(1, k_taps), nv, dk, dv), f32)

        k_c, v_c = k_hat.reshape(nt, c_sz, nk, dk), vf.reshape(nt, c_sz, nv, dv)
        gl_c, bt_c = gl.reshape(nt, c_sz, nv), bt.reshape(nt, c_sz, nv)
        val_c, st_c, sid_c = val.reshape(nt, c_sz), starts_eff.reshape(nt, c_sz), sid.reshape(nt, c_sz)
        ise_c, ts_c = is_e.reshape(nt, c_sz), ts_in.reshape(nt, c_sz)
        mid_end = jnp.any(ise_c[:, :-1] & val_c[:, 1:], axis=1) if c_sz > 1 else jnp.zeros((nt,), jnp.bool_)
        mid_tap = (jnp.any(val_c[:, :-1] & (ts_c[:, :-1] >= 0) & (ts_c[:, :-1] < k_taps), axis=1) if (k_taps > 0 and c_sz > 1) else jnp.zeros((nt,), jnp.bool_))
        needs_intra = mid_end | mid_tap

        def _extract_step(carry: Tuple[Any, Any], xs: Tuple[Any, ...]) -> Tuple[Tuple[Any, Any], None]:
            r_acc, t_acc = carry
            n_in, hb, he, kc_i, vc_i, glc_i, btc_i, vc_m, st_m, s_i, ie_i, tsi = xs

            def _intra(rt: Tuple[Any, Any]) -> Tuple[Any, Any]:
                def _tok_s(c2: Tuple[Any, Any, Any, Any], x2: Tuple[Any, ...]) -> Tuple[Tuple[Any, Any, Any, Any], None]:
                    h, ps, ra, ta = c2
                    kt, vt, glt, btt, vm, stm, si, em, tst = x2
                    base = jnp.where(stm & vm, zh, jnp.where(vm & (si == ps), h, zh))
                    hd = base * jnp.exp(glt)[:, None, None]
                    kr = jnp.repeat(kt, rep, 0)
                    hn = jnp.where(vm, hd + kr[:, :, None] * (btt[:, None] * (vt - jnp.einsum("hk,hkv->hv", kr, hd)))[:, None, :], base)
                    ra_n = jnp.where(em, ra.at[si].set(hn), ra)
                    if k_taps > 0:
                        ti = jnp.where(vm & (tst >= 0) & (tst < k_taps), tst, i32(k_taps))
                        ta_n = ta.at[ti].set(hn, mode="drop")
                    else:
                        ta_n = ta
                    return (hn, jnp.where(vm, si, ps), ra_n, ta_n), None

                (_, _, r_n, t_n), _ = lax.scan(_tok_s, (hb, s_i[0], rt[0], rt[1]), (kc_i, vc_i, glc_i, btc_i, vc_m, st_m, s_i, ie_i, tsi))
                return r_n, t_n

            def _fast(rt: Tuple[Any, Any]) -> Tuple[Any, Any]:
                ra, ta = rt
                last_s = jnp.max(jnp.where(ie_i, s_i, i32(-1)))
                ra_n = jnp.where(last_s >= 0, ra.at[jnp.clip(last_s, 0, n_slots - 1)].set(he), ra)
                if k_taps > 0:
                    ti = jnp.where(vc_m[-1] & (tsi[-1] >= 0) & (tsi[-1] < k_taps), tsi[-1], i32(k_taps))
                    ta_n = ta.at[ti].set(he, mode="drop")
                else:
                    ta_n = ta
                return ra_n, ta_n

            return lax.cond(n_in, _intra, _fast, (r_acc, t_acc)), None

        (r_u, t_u), _ = lax.scan(
            _extract_step,
            (r_zero, taps_zero),
            (needs_intra, h_before, h_chunks, k_c, v_c, gl_c, bt_c, val_c, st_c, sid_c, ise_c, ts_c),
        )
        if has_cp:
            r_u = lax.psum(r_u, cp_ax)
            if k_taps > 0:
                t_u = lax.psum(t_u, cp_ax)
        return r_u, t_u

    def _run_pallas_multi(_: Any) -> Any:
        init_r = jnp.where(has_r[s0], r_in[s0], zh)
        starts_eff = jnp.where(g_t == first_g, starts & (~has_r[s0]), starts)
        o_s, rf, h_chunks = mod_gdn.cp_gdn_forward(
            jnp, lax, q, k, v, a, b, a_log, dt_bias, val, starts_eff, sid,
            dk=dk, dv=dv, cp_axis=(cp_ax if has_cp else "cp"), cp_size=(cp_sz if has_cp else 1),
            init_rec=init_r, tap_stride_chunks=1,
        )
        r_u, t_u = _extract_multi_states(init_r, starts_eff, rf, h_chunks)
        if k_taps <= 0:
            return o_s.astype(v.dtype), r_u
        return o_s.astype(v.dtype), r_u, t_u

    def _run_pallas_tapped(_: Any) -> Any:
        init_r = jnp.where(has_r[s0], r_in[s0], zh)
        starts_eff = jnp.where(g_t == first_g, starts & (~has_r[s0]), starts)
        o_s, rf, h_chunks = mod_gdn.cp_gdn_forward(
            jnp, lax, q, k, v, a, b, a_log, dt_bias, val, starts_eff, sid,
            dk=dk, dv=dv, cp_axis=(cp_ax if has_cp else "cp"), cp_size=(cp_sz if has_cp else 1),
            init_rec=init_r, tap_stride_chunks=1,
        )
        r_u, t_u = lax.cond(
            is_single_use,
            lambda _: _finish_single(rf, h_chunks),
            lambda _: _extract_multi_states(init_r, starts_eff, rf, h_chunks),
            None,
        )
        return o_s.astype(v.dtype), r_u, t_u

    def _run_multi_chunked(_: Any) -> Any:
        q_hat, k_hat, vf, gl, bt, is_e = _compute_inputs()
        r_zero = jnp.zeros((n_slots, nv, dk, dv), f32)
        taps_zero = jnp.zeros((max(1, k_taps), nv, dk, dv), f32)

        def _tok_scan(h0: Any, ps0: Any, r0: Any, tp0: Any, seqs: Any) -> Tuple[Any, Any]:
            def _step(carry: Any, xs: Any) -> Tuple[Any, Any]:
                h, ps, r_acc, t_acc = carry
                qt, kt, vt, glt, btt, vt_m, st_m, s_i, end_m, ts_t = xs
                base = jnp.where(st_m & vt_m, jnp.where(has_r[s_i], r_in[s_i], zh), jnp.where(vt_m & (s_i == ps), h, zh))
                hd = base * jnp.exp(glt)[:, None, None]
                kr = jnp.repeat(kt, rep, 0)
                hn = jnp.where(vt_m, hd + kr[:, :, None] * (btt[:, None] * (vt - jnp.einsum("hk,hkv->hv", kr, hd)))[:, None, :], base)
                out_t = jnp.where(vt_m, jnp.einsum("hk,hkv->hv", jnp.repeat(qt, rep, 0), hn), f32(0.0))
                r_next = jnp.where(end_m, r_acc.at[s_i].set(hn), r_acc)
                if k_taps > 0:
                    ti = jnp.where(vt_m & (ts_t >= 0) & (ts_t < k_taps), ts_t, i32(k_taps))
                    t_next = t_acc.at[ti].set(hn, mode="drop")
                else:
                    t_next = t_acc
                return (hn, jnp.where(vt_m, s_i, ps), r_next, t_next), out_t

            return lax.scan(_step, (h0, ps0, r0, tp0), seqs)

        if c_sz == 1:
            def _scan_pass(h0: Any, pass_i: int, r0: Any, t0: Any) -> Any:
                return _tok_scan(h0, sid[0] if pass_i else i32(-1), r0, t0, (q_hat, k_hat, vf, gl, bt, val, starts, sid, is_e, ts_in))
        else:
            u_all, w_all, qg_all, kb_all, oqk_all, egl_all = _wy_stage1_chunks(q_hat, k_hat, vf, gl, bt, nt, c_sz, nk, nv, dk, dv, jnp, lax)
            act_dt, dn_cc = u_all.dtype, (((2,), (1,)), ((0,), (0,)))
            val_c, st_c, sid_c, ise_c, ts_c = val.reshape(nt, c_sz), starts.reshape(nt, c_sz), sid.reshape(nt, c_sz), is_e.reshape(nt, c_sz), ts_in.reshape(nt, c_sz)
            clean_c = jnp.all(val_c, axis=1) & (~jnp.any(st_c[:, 1:] | (sid_c[:, 1:] != sid_c[:, :-1]), axis=1))
            if k_taps > 0:
                clean_c = clean_c & (~jnp.any(val_c[:, :-1] & (ts_c[:, :-1] >= 0) & (ts_c[:, :-1] < k_taps), axis=1))
            q_c, k_c, v_c = q_hat.reshape(nt, c_sz, nk, dk), k_hat.reshape(nt, c_sz, nk, dk), vf.reshape(nt, c_sz, nv, dv)
            gl_c, bt_c = gl.reshape(nt, c_sz, nv), bt.reshape(nt, c_sz, nv)

            def _scan_pass(h0: Any, pass_i: int, r0: Any, t0: Any) -> Any:
                def _chunk_step(carry: Any, xs: Any) -> Tuple[Any, Any]:
                    h_cur, ps, r_acc, t_acc = carry
                    cln, u_i, w_i, qg_i, kb_i, oqk_i, egl_i, qc_i, kc_i, vc_i, glc_i, btc_i, vc_m, st_m, s_i, ie_i, tsi = xs

                    def _wy_step(c_in: Tuple[Any, Any, Any, Any]) -> Tuple[Tuple[Any, Any, Any, Any], Any]:
                        hc, psc, racc, tacc = c_in
                        s_first = s_i[0]
                        use_init = st_m[0] | (s_first != psc)
                        h_start = jnp.where(use_init, jnp.where(has_r[s_first], r_in[s_first], zh), hc)
                        hb = h_start.astype(act_dt)
                        oi = lax.dot_general(qg_i, hb, (((2,), (1,)), ((0,), (0,))), preferred_element_type=f32)
                        vn = (u_i.astype(f32) - lax.dot_general(w_i, hb, (((2,), (1,)), ((0,), (0,))), preferred_element_type=f32)).astype(act_dt)
                        h_next = h_start * egl_i[:, None, None] + lax.dot_general(kb_i, vn, (((1,), (1,)), ((0,), (0,))), preferred_element_type=f32)
                        o_c = (oi.astype(f32) + lax.dot_general(oqk_i, vn, dn_cc, preferred_element_type=f32)).swapaxes(0, 1)
                        r_next = jnp.where(ie_i[-1], racc.at[s_i[-1]].set(h_next), racc)
                        if k_taps > 0:
                            ti = jnp.where(vc_m[-1] & (tsi[-1] >= 0) & (tsi[-1] < k_taps), tsi[-1], i32(k_taps))
                            t_next = tacc.at[ti].set(h_next, mode="drop")
                        else:
                            t_next = tacc
                        return (h_next, s_i[-1], r_next, t_next), o_c

                    def _bnd_step(c_in: Tuple[Any, Any, Any, Any]) -> Tuple[Tuple[Any, Any, Any, Any], Any]:
                        return _tok_scan(c_in[0], c_in[1], c_in[2], c_in[3], (qc_i, kc_i, vc_i, glc_i, btc_i, vc_m, st_m, s_i, ie_i, tsi))

                    return lax.cond(cln, _wy_step, _bnd_step, (h_cur, ps, r_acc, t_acc))

                (hf, psf, r_fin, t_fin), o_chunks = lax.scan(
                    _chunk_step,
                    (h0, sid[0] if pass_i else i32(-1), r0, t0),
                    (clean_c, u_all, w_all, qg_all, kb_all, oqk_all, egl_all, q_c, k_c, v_c, gl_c, bt_c, val_c, st_c, sid_c, ise_c, ts_c),
                )
                return (hf, psf, r_fin, t_fin), o_chunks.reshape(t_loc, nv, dv)

        (he, _, r_u, t_u), o_loc = _scan_pass(zh, 0, r_zero, taps_zero)
        if has_cp:
            fwd = [(i, i + 1) for i in range(cp_sz - 1)]

            def _cp_carry_step(_i: Any, st_c: Tuple[Any, Any, Any, Any]) -> Tuple[Any, Any, Any, Any]:
                h_cur, r_cur, t_cur, o_cur = st_c
                hi = jnp.where(cp_idx == 0, zh, lax.ppermute(h_cur, cp_ax, fwd))
                ps = jnp.where(cp_idx == 0, i32(-1), lax.ppermute(jnp.where(val[-1], sid[-1], i32(-1)), cp_ax, fwd))

                def _redo(x: Any) -> Tuple[Any, Any, Any, Any]:
                    (nh, _, nr, nt_), no = _scan_pass(x, 1, r_zero, taps_zero)
                    return nh, nr, nt_, no

                return lax.cond(val[0] & (~starts[0]) & (sid[0] == ps), _redo, lambda _: (h_cur, r_cur, t_cur, o_cur), hi)

            _, r_u, t_u, o_loc = lax.fori_loop(1, int(cp_sz), _cp_carry_step, (he, r_u, t_u, o_loc))
            r_u = lax.psum(r_u, cp_ax)
            if k_taps > 0:
                t_u = lax.psum(t_u, cp_ax)
        if k_taps <= 0:
            return o_loc.astype(v.dtype), r_u
        return o_loc.astype(v.dtype), r_u, t_u

    if k_taps > 0:
        return lax.cond(has_mid_cont, _run_multi_chunked, _run_pallas_tapped, None)
    return lax.cond(
        is_single_use,
        _run_pallas_single,
        lambda _: lax.cond(has_mid_cont, _run_multi_chunked, _run_pallas_multi, None),
        None,
    )
