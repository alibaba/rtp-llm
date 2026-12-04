# -*- coding: utf-8 -*-
"""Qwen3.5 GDN/FullAttn/MoE layer math ops and SPMD prefill step execution."""
from __future__ import annotations

from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.modules.attention import gdn_kda as mod_gdn, gqa_rpa as mod_rpa
from rtp_llm.tpu.worker.modules.base import linear as mod_linear, multimodal as mod_mm, norms as mod_norms, rope as mod_rope
from rtp_llm.tpu.worker.modules.moe import ep_moe as mod_ep, router as mod_router
from rtp_llm.tpu.worker.runtime import async_chain as rt_async, batch_meta as rt_meta, pd_wire as rt_pd, spmd_mesh as rt_mesh
from rtp_llm.tpu.worker.weights import spec_bind as w_sb
from rtp_llm.tpu.worker.models.qwen35.batching import (
    Q35KvPoolExhaustedError,
    SpmdForwardOutput,
    _gather_gdn_state,
)
from rtp_llm.tpu.worker.models.qwen35.config import LAYER_LINEAR, Qwen35Config
from rtp_llm.tpu.worker.models.qwen35.cp_attn import _cp_full_attn
from rtp_llm.tpu.worker.models.qwen35.gdn_prefill import _conv1d_multi_seq, _gdn_multi_seq_recurrence
from rtp_llm.tpu.worker.models.qwen35.pools import (
    GdnStackStates,
    StackedGdnStates,
    _prepare_per_layer_gdn_in,
)
from rtp_llm.tpu.worker.models.qwen35.weights import Qwen35LayerWeights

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
    w_arr = jnp.asarray(w)
    w_f8 = lax.bitcast_convert_type(w_arr, jnp.float8_e4m3fn) if w_arr.dtype.kind in ("u", "i") else w_arr
    s_arr = jnp.asarray(s, jnp.float32)
    m_rows = int(x.shape[0]) if x.ndim == 2 else 0
    if (
        m_rows > 127
        and w_f8.ndim == 2
        and w_f8.dtype == jnp.float8_e4m3fn
        and int(w_f8.shape[0]) % 128 == 0
        and int(w_f8.shape[1]) % 128 == 0
        and (
            (s_arr.ndim == 1 and s_arr.size == int(w_f8.shape[1]))
            or s_arr.shape == (1, int(w_f8.shape[1]))
        )
    ):
        x_q, x_s = mod_linear.quantize_act_fp8(x, jnp=jnp)
        acc = lax.dot_general(x_q, w_f8, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        return acc * x_s * s_arr.reshape(1, -1)
    return mod_linear.fp8_decode_linear_w8a16(x, w, s, w_is_nk=False, out_dtype=jnp.float32, lax=lax, jnp=jnp)


def _swiglu_dot(x: Any, w_gu: Any, s_gu: Any, w_d: Any, s_d: Any, lax: Any, jnp: Any) -> Any:
    g, u = jnp.split(_dense_dot(x, w_gu, s_gu, lax, jnp), 2, axis=-1)
    return _dense_dot(mod_norms.silu_mul(g, u, jnp=jnp), w_d, s_d, lax, jnp)


def _eval_ffn_layer(
    x: Any,
    lw: Qwen35LayerWeights,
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
    cp_sz: int = 1,
    sharded_tokens: Optional[bool] = None,
) -> Any:
    del gmm_pre, cp_sz
    if not is_moe:
        out = _swiglu_dot(x, lw.w_dgu, lw.s_dgu, lw.w_dd, lw.s_dd, lax, jnp)
        return lax.psum(out, tp_ax) if tp_ax is not None and tp_sz > 1 else out
    tw, ti = moe_router_device(x, lw.gate_t, topk, jnp=jnp, lax=lax, jax=jax)
    w13, s13, w2, s2 = override_w if override_w is not None else (lw.w13, lw.s13, lw.w2, lw.s2)
    s3 = lambda s: (s[:, :, 0, :] if (s is not None and s.ndim == 4) else s)
    s13_3, s2_3 = s3(s13), s3(s2)
    sh_tok = (int(ep_sz) > 1 and ep_ax is not None and ep_ax != tp_ax) if sharded_tokens is None else bool(sharded_tokens)
    routed = mod_ep.ep_moe_allgather_gmm(
        x, tw, ti, w13, w2, s13_3, s2_3,
        ep_axis=ep_ax, ep_size=max(1, int(ep_sz)), tp_axis=tp_ax, tp_size=int(tp_sz),
        n_routed=n_experts, activation="silu", gmm_rhs_pre=True, sharded_tokens=sh_tok, model_key="qwen35",
    )
    if ep_sz <= 1 and tp_ax is not None and tp_sz > 1:
        routed = lax.psum(routed, tp_ax)
    if lw.w_sgu is not None:
        sg = mod_norms.sigmoid(
            lax.dot_general(x.astype(jnp.float32), lw.shared_gate_raw_t, (((1,), (0,)), ((), ()))), jnp=jnp
        )
        sh_l = _swiglu_dot(x, lw.w_sgu, lw.s_sgu, lw.w_sd, lw.s_sd, lax, jnp)
        if tp_ax is not None and tp_sz > 1:
            sh_l = lax.psum(sh_l, tp_ax)
        routed = routed + (sh_l * sg.astype(sh_l.dtype)).astype(routed.dtype)
    return routed


def dec_moe_dense_fp8(x: Any, mw: Qwen35LayerWeights, topk: int, dp: int, jax: Any, jnp: Any, lax: Any) -> Any:
    return _eval_ffn_layer(
        x, mw, True, topk, int(mw.gate_t.shape[1]), (("dp",) if dp > 1 else None), max(1, int(dp)), None, 1, True, jax, jnp, lax
    )


def dec_moe_dense_w4(x: Any, mw: Qwen35LayerWeights, topk: int, dp: int, jax: Any, jnp: Any, lax: Any) -> Any:
    w13, s13, w2, s2 = mw.w13, mw.s13, mw.w2, mw.s2
    e, k, n2 = int(w13.shape[0]), int(w13.shape[1]), int(w13.shape[2])
    m, g1, g2 = int(w2.shape[1]), int(s13.shape[1]), int(s2.shape[1])
    w13_bf = (w13.reshape(e, g1, k // g1, n2).astype(jnp.bfloat16) * s13.astype(jnp.bfloat16)).reshape(e, k, n2)
    w2_bf = (w2.reshape(e, g2, m // g2, k).astype(jnp.bfloat16) * s2.astype(jnp.bfloat16)).reshape(e, m, k)
    return _eval_ffn_layer(
        x,
        mw,
        True,
        topk,
        int(mw.gate_t.shape[1]),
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


def _full_attn_block(
    xn: Any,
    lw: Qwen35LayerWeights,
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
    qr = _dense_dot(xn, lw.q_w, lw.q_s, lax, jnp)
    if cfg.attn_output_gate:
        q4 = qr.reshape(-1, nh_l, 2, hd)
        q_h, gate = q4[:, :, 0, :], q4[:, :, 1, :].reshape(-1, nh_l * hd)
    else:
        q_h, gate = qr.reshape(-1, nh_l, hd), None
    k_h = _dense_dot(xn, lw.k_w, lw.k_s, lax, jnp).reshape(-1, nkv_l, hd)
    v_h = _dense_dot(xn, lw.v_w, lw.v_s, lax, jnp).reshape(-1, nkv_l, hd)
    q_r = mod_rope.apply_partial_rope(
        mod_norms.zero_centered_rms_norm(q_h, lw.q_norm, eps=cfg.rms_norm_eps, out_dtype=q_h.dtype, jnp=jnp, lax=lax),
        cos,
        sin,
        jnp=jnp,
    )
    k_r = mod_rope.apply_partial_rope(
        mod_norms.zero_centered_rms_norm(k_h, lw.k_norm, eps=cfg.rms_norm_eps, out_dtype=k_h.dtype, jnp=jnp, lax=lax),
        cos,
        sin,
        jnp=jnp,
    )
    kv_dt = kv_l.dtype
    q_r, k_r, v_h = q_r.astype(kv_dt), k_r.astype(kv_dt), v_h.astype(kv_dt)
    if not is_prefill:
        rpa_fn = mod_rpa.resolve_rpa_fn(head_dim=hd)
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
        core, kv_out = _cp_full_attn(q_r, k_r, v_h, kv_l, seq_lens, cu_q, bt_loc, owners, n_real, tb, sm_scale, cp_ax, jnp, lax)
    else:
        rpa_fn = mod_rpa.resolve_rpa_fn(head_dim=hd)
        kv_lens = jnp.where(jnp.arange(int(seq_lens.shape[0]), dtype=jnp.int32) < n_real, seq_lens + (cu_q[1:] - cu_q[:-1]), jnp.int32(0))
        core, kv_out = rpa_fn(
            q_r, k_r, v_h, kv_l, kv_lens, bt_loc.reshape(-1), cu_q, jnp.asarray([n_decode, n_decode, n_real], jnp.int32), update_kv_cache=True, sm_scale=sm_scale
        )
    cf = core.reshape(-1, nh_l * hd)
    if gate is not None:
        cf = cf * mod_norms.sigmoid(gate.astype(jnp.float32), jnp=jnp).astype(cf.dtype)
    attn_out = _dense_dot(cf, lw.o_w, lw.o_s, lax, jnp)
    return (lax.psum(attn_out, tp_ax) if tp_ax is not None and tp_sz > 1 else attn_out), kv_out


def _run_transformer_layer(
    x: Any,
    lw: Qwen35LayerWeights,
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
    *,
    tap_slot: Any = None,
    tap_slots: int = 0,
) -> Any:
    xn = mod_norms.zero_centered_rms_norm(x, lw.ln1, eps=cfg.rms_norm_eps, out_dtype=x.dtype, jnp=jnp, lax=lax)
    c_out = r_out = kv_out = conv_taps = rec_taps = None
    k_taps = max(0, int(tap_slots)) if is_prefill else 0
    if kind == LAYER_LINEAR:
        nk_l, nv_l = lcfg.linear_num_key_heads, lcfg.linear_num_value_heads
        dk, dv, ker = cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.linear_conv_kernel_dim
        qkv = _dense_dot(xn, lw.qkv_w, lw.qkv_s, lax, jnp)
        z = _dense_dot(xn, lw.z_w, lw.z_s, lax, jnp)
        ar = _dense_dot(xn, lw.a_w, lw.a_s, lax, jnp)
        br = _dense_dot(xn, lw.b_w, lw.b_s, lax, jnp)
        if not is_prefill:
            if mod_gdn.can_use_pallas_gdn_decode(1, c_in_l, r_in_l, int(qkv.shape[-1]), dk, dv, jax):
                core, c_out, r_out = mod_gdn.gdn_decode_pallas_step(
                    qkv,
                    br,
                    ar,
                    c_in_l,
                    r_in_l,
                    lw.conv1d,
                    lw.A_log,
                    lw.dt_bias,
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
                    qkv, br, ar, c_in_l, r_in_l, lw.conv1d, lw.A_log, lw.dt_bias, nk=nk_l, nv=nv_l, dk=dk, dv=dv, ker=ker, q=1, v3_layout=False, jnp=jnp, lax=lax
                )
        else:
            c_res = _conv1d_multi_seq(
                qkv, lw.conv1d, c_in_l, has_g, val, st, sid, nsl, ker, cp_a, cp_s, jnp, lax,
                tap_slot=tap_slot, tap_slots=k_taps,
            )
            if k_taps > 0:
                qkv_c, c_out, conv_taps = c_res
            else:
                qkv_c, c_out = c_res
            d_k = nk_l * dk
            r_res = _gdn_multi_seq_recurrence(
                qkv_c[:, :d_k].reshape(-1, nk_l, dk),
                qkv_c[:, d_k : 2 * d_k].reshape(-1, nk_l, dk),
                qkv_c[:, 2 * d_k :].reshape(-1, nv_l, dv),
                ar,
                br,
                lw.A_log,
                lw.dt_bias,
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
                tap_slot=tap_slot,
                tap_slots=k_taps,
            )
            if k_taps > 0:
                core, r_out, rec_taps = r_res
            else:
                core, r_out = r_res
        normed = mod_norms.gated_rms_norm(
            core.reshape(-1, dv), z.reshape(-1, dv), lw.gdn_norm, gate_type="silu", eps=1e-6, out_dtype=x.dtype, jnp=jnp, lax=lax
        ).reshape(int(x.shape[0]), nv_l * dv)
        attn_out = _dense_dot(normed, lw.out_w, lw.out_s, lax, jnp)
        if tp_a is not None and tp_s > 1:
            attn_out = lax.psum(attn_out, tp_a)
    else:
        attn_out, kv_out = _full_attn_block(
            xn, lw, cfg, lcfg, kv_l, cos, sin, is_prefill, n_dec, sl, cu_q, bt, ow, nr, tb, cp_a, cp_s, tp_a, tp_s, sm, jnp, lax
        )
    h = x + attn_out
    ffn_in = mod_norms.zero_centered_rms_norm(h, lw.ln2, eps=cfg.rms_norm_eps, out_dtype=h.dtype, jnp=jnp, lax=lax)
    ffn_out = _eval_ffn_layer(
        ffn_in, lw, is_moe, cfg.num_experts_per_tok, cfg.num_experts, ep_a, ep_s, tp_a, tp_s, gmm_pre, jax, jnp, lax,
        cp_sz=int(cp_s), sharded_tokens=(int(ep_s) > 1 and ep_a is not None and ep_a != tp_a),
    )
    out_x = (h + ffn_out).astype(x.dtype)
    if k_taps > 0:
        return out_x, c_out, r_out, kv_out, (conv_taps, rec_taps)
    return out_x, c_out, r_out, kv_out


def collect_page_tap_cands(
    seq_lens: Sequence[int],
    cu_q: Sequence[int],
    block_tables: Sequence[Sequence[int]],
    linear_block_tables: Optional[Sequence[Sequence[Optional[int]]]],
    page_size: int,
) -> List[Tuple[int, Tuple[int, ...], int, int]]:
    ps = max(1, int(page_size))
    cands: List[Tuple[int, Tuple[int, ...], int, int]] = []
    for s in range(len(seq_lens)):
        sl0, c0, c1 = int(seq_lens[s]), int(cu_q[s]), int(cu_q[s + 1])
        ql = c1 - c0
        if ql <= 0:
            continue
        f_bt = block_tables[s] if s < len(block_tables) else ()
        l_bt = linear_block_tables[s] if (linear_block_tables is not None and s < len(linear_block_tables)) else ()
        if not l_bt:
            continue
        for end_kv in range(((sl0 // ps) + 1) * ps, sl0 + ql + 1, ps):
            pi = end_kv // ps - 1
            lb = int(l_bt[pi]) if (0 <= pi < len(l_bt) and l_bt[pi] is not None and int(l_bt[pi]) >= 0) else None
            if lb is None or pi + 1 > len(f_bt) or any(int(x) <= 0 for x in f_bt[: pi + 1]):
                continue
            cands.append((c0 + (end_kv - sl0) - 1, tuple(int(x) for x in f_bt[: pi + 1]), lb, end_kv))
    return cands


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
    linear_block_tables: Optional[Sequence[Sequence[int]]] = None,
    last_only: bool = False,
    mm_features: Optional[Sequence[Any]] = None,
    mm_feature_locs: Optional[Sequence[int]] = None,
) -> SpmdForwardOutput:
    del is_mixed, seq_keys
    import numpy as np

    jax, _, jnp = w_sb.require_worker_jax()
    n_r, t_r = len(seq_lens), int(cu_q[-1])
    cp_s = max(1, int(executor.mode_cfg.prefill_cp_size))
    tb = (-(-executor.step_exec.pick_prefill_bucket(max(1, t_r)) // cp_s)) * cp_s
    pps = int(executor.prefill_contract.p_max)
    n_slots = int(executor.prefill_seq_cap_for(n_r))
    ps = max(1, int(executor.kv.page_tokens))
    cap_b = int(executor.kv.num_blocks)
    ppr_kv = max(1, int(executor.kv.pages_per_rank))
    kv_sh = max(1, int(executor.kv.kv_shards))
    bt_l = np.full((n_r, pps), -1, np.int32)
    owners: List[int] = []
    for i in range(n_r):
        ql_i = max(0, int(cu_q[i + 1]) - int(cu_q[i]))
        active_end = max(0, (int(seq_lens[i]) + ql_i + ps - 1) // ps)
        row = block_tables[i] if i < len(block_tables) else ()
        if active_end > pps or (len(row) > pps and any(int(b) >= 0 for b in row[pps:active_end])):
            raise Q35KvPoolExhaustedError(f"Prefill seq {i} active pages {active_end} exceeds p_max={pps}")
        first_r = 0
        saw_blk = False
        for j, b_raw in enumerate(row[:pps]):
            bi = int(b_raw)
            if bi < 0:
                continue
            if active_end > 0 and j >= active_end:
                continue
            if bi >= cap_b:
                raise Q35KvPoolExhaustedError(f"Prefill seq {i} block_id {bi} out of range [0, {cap_b})")
            if not saw_blk:
                first_r = (bi // ppr_kv) if kv_sh > 1 else 0
                saw_blk = True
            bt_l[i, j] = bi
        owners.append(first_r)
    sl_pad = np.zeros((n_slots,), np.int32)
    if n_r > 0:
        sl_pad[:n_r] = np.asarray(seq_lens, np.int32)
    cu_pad = np.full((n_slots + 1,), t_r, np.int32)
    cu_pad[: n_r + 1] = np.asarray(cu_q[: n_r + 1], np.int32)
    last_idx_np = np.zeros((n_slots,), np.int32)
    real_last_n = 0
    for s in range(min(n_r, n_slots)):
        c0, c1 = int(cu_q[s]), int(cu_q[s + 1])
        if c1 > c0:
            last_idx_np[s] = max(0, min(tb - 1, c1 - 1))
            real_last_n += 1
    bt_pad = np.full((n_slots, pps), -1, np.int32)
    if n_r > 0:
        bt_pad[:n_r, : bt_l.shape[1]] = bt_l
    ow_pad = np.zeros((n_slots,), np.int32)
    if n_r > 0:
        ow_pad[:n_r] = np.asarray(owners, np.int32)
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
        gdn_st, n_slots, executor._p_gdn, range(n_r), executor.cfg, executor.tp_size, mesh, jax, jnp
    )
    tax = "cp" if ("cp" in mesh.axis_names and cp_s > 1) else None
    se = hidden_in is not None
    tok_sh = rt_mesh.make_sharding(mesh, (tax, None) if tax else ())
    pos_sh = rt_mesh.make_sharding(mesh, (tax,) if tax else ())
    mpos_sh = rt_mesh.make_sharding(mesh, (None, tax) if tax else ())
    if se:
        entry = jax.device_put(jnp.pad(jnp.asarray(hidden_in, jnp.bfloat16), ((0, tb - t_r), (0, 0)))[:tb], tok_sh)
        mm_emb_d = None
        mm_mask_d = None
    else:
        t_arr = jax.device_put(np.pad(np.asarray(token_ids[:t_r], np.int32), (0, tb - t_r)), executor.primary_device)
        entry = jax.device_put(token_resolver(t_arr) if token_resolver is not None else t_arr, pos_sh)
        if mm_features:
            mm_emb_np, mm_mask_np = mod_mm.scatter_mm_slices_np(
                mm_features, mm_feature_locs, (tb,), executor.cfg.hidden_size, [(0, t_r, (0,))], dtype=np.dtype(jnp.bfloat16)
            )
            mm_emb_d = jax.device_put(mm_emb_np, tok_sh)
            mm_mask_d = jax.device_put(mm_mask_np, pos_sh)
        else:
            mm_emb_d, mm_mask_d = executor.zero_mm_buffers(tb, tok_sh, pos_sh)
    if not executor._p_full:
        pos_d = None
    elif mrope_pos is not None:
        mr = np.asarray(mrope_pos, np.int32)
        mr_p = np.zeros((3, tb), np.int32)
        mr_p[:, : mr.shape[1]] = mr
        pos_d = jax.device_put(jnp.asarray(mr_p, jnp.int32), mpos_sh)
    else:
        p_np = rt_meta.infer_positions(cu_q, seq_lens)
        pa = np.zeros((tb,), np.int32)
        pa[: len(p_np)] = p_np
        mr_p = np.broadcast_to(pa[None, :], (3, tb)).copy()
        pos_d = jax.device_put(jnp.asarray(mr_p, jnp.int32), mpos_sh)
    k_taps = int(executor.tap_slots_for_bucket(tb))
    tap_records: List[Tuple[int, Tuple[int, ...], int, int]] = []
    tap_lists: Optional[Tuple[List[Any], List[Any]]] = None
    extra_meta: Tuple[Any, ...] = ()
    if k_taps > 0 and executor._p_gdn > 0:
        ps = max(1, int(executor.kv.page_tokens))
        cands = collect_page_tap_cands(seq_lens, cu_q, block_tables, linear_block_tables, ps)
        if len(cands) > k_taps:
            step = (len(cands) - 1) / float(max(1, k_taps - 1))
            idxs = sorted({min(len(cands) - 1, int(round(j * step))) for j in range(k_taps - 1)} | {len(cands) - 1})
            kept = [cands[j] for j in idxs[:k_taps]]
        else:
            kept = cands
        tap_slot_np = np.full((tb,), -1, np.int32)
        for si, (ti, fp, lb, ekv) in enumerate(kept):
            tap_slot_np[ti] = si
            tap_records.append((si, fp, lb, ekv))
        extra_meta = (jax.device_put(jnp.asarray(tap_slot_np, jnp.int32), pos_sh),)
        tap_lists = ([None] * executor._p_gdn, [None] * executor._p_gdn)
    meta_tail = (
        jax.device_put(jnp.asarray(sl_pad, jnp.int32), executor._rep_pre),
        jax.device_put(jnp.asarray(cu_pad, jnp.int32), executor._rep_pre),
        jax.device_put(jnp.asarray(bt_pad, jnp.int32), executor._rep_pre),
        jax.device_put(jnp.asarray(val_n), pos_sh),
        jax.device_put(jnp.asarray(st_n), pos_sh),
        jax.device_put(jnp.asarray(sid_n), pos_sh),
        jax.device_put(jnp.asarray(ow_pad, jnp.int32), executor._rep_pre),
        jnp.int32(n_r),
        jnp.int32(n_decode),
        jax.device_put(has_g, executor._rep_pre),
        *extra_meta,
    )
    last_tok_idx_d = jax.device_put(jnp.asarray(last_idx_np, jnp.int32), executor._rep_pre)
    wv, _ = executor.w.stable_view(is_prefill=True, stage_entry=se, compute_logits=cmp_lg)
    fin, pre_h, lg, fin_last, lg_last, pre_last = executor._run_groups_and_final(
        is_prefill=True,
        tb=tb,
        pps=pps,
        se=se,
        cmp_lg=cmp_lg,
        emit_pn=emit_pn,
        entry=entry,
        pos_a=pos_d,
        meta_tail=meta_tail,
        c_list=c_list,
        r_list=r_list,
        wv=wv,
        tap_lists=tap_lists,
        mm_emb=mm_emb_d,
        mm_mask=mm_mask_d,
        last_tok_idx=last_tok_idx_d,
        need_taps_host=bool(tap_records),
    )
    gdn_out = (
        StackedGdnStates(n_r, executor._p_gdn, tuple(c_list), tuple(r_list), executor._p_gdn, tuple(range(n_r)), 1)
        if executor._p_gdn > 0
        else GdnStackStates.fresh(n_r, 0)
    )
    page_taps = (tap_records, tuple(tap_lists[0]), tuple(tap_lists[1])) if (tap_records and tap_lists is not None) else None
    use_last = bool(last_only and fin_last is not None)
    return SpmdForwardOutput(
        fin_last if use_last else fin,
        gdn_out,
        (lg_last if use_last else lg),
        pre_last if (use_last and pre_last is not None) else pre_h,
        fin if executor.stage.is_last_stage else None,
        pre_h,
        real_last_n if use_last else n_r,
        t_r,
        page_taps,
        use_last,
    )


def forward_split_by_s_max(
    executor: Any,
    token_ids: List[int],
    seq_lens: List[int],
    cu_q: List[int],
    block_tables: List[List[int]],
    *,
    gdn_states: Optional[Any],
    compute_logits: bool,
    emit_pre_norm_hidden: bool,
    cfg_map: Optional[Mapping[str, Any]],
    hidden_in: Any,
    seq_keys: Optional[Sequence[Any]],
    mode: Optional[str],
    mm_features: Optional[Sequence[Any]],
    mm_feature_locs: Optional[Sequence[int]],
    mrope_positions: Optional[Any],
    token_resolver: Optional[Callable[[Any], Any]],
    linear_block_tables: Optional[Sequence[Sequence[int]]],
    last_only: bool,
) -> SpmdForwardOutput:
    import numpy as np

    jax, _, _ = w_sb.require_worker_jax()
    n = len(seq_lens)
    s_max = int(executor._s_max)
    sub_outs: List[SpmdForwardOutput] = []
    for s0 in range(0, n, s_max):
        s1 = min(n, s0 + s_max)
        t0, t1 = int(cu_q[s0]), int(cu_q[s1])
        sub_cu = [int(cu_q[k]) - t0 for k in range(s0, s1 + 1)]
        sub_mmf, sub_mml = (
            mod_mm.rebase_mm_features_for_slices(mm_features, mm_feature_locs, [(t0, t1)])
            if mm_features
            else (None, None)
        )
        sub_gdn = None if gdn_states is None else _gather_gdn_state(gdn_states, list(range(s0, s1)))
        sub_outs.append(
            executor.forward(
                list(token_ids[t0:t1]),
                list(seq_lens[s0:s1]),
                sub_cu,
                list(block_tables[s0:s1]),
                all_decode=False,
                gdn_states=sub_gdn,
                compute_logits=compute_logits,
                emit_pre_norm_hidden=emit_pre_norm_hidden,
                cfg_map=cfg_map,
                hidden_in=None if hidden_in is None else hidden_in[t0:t1],
                seq_keys=None if seq_keys is None else list(seq_keys[s0:s1]),
                mode=mode,
                mm_features=sub_mmf,
                mm_feature_locs=sub_mml,
                mrope_positions=None if mrope_positions is None else mrope_positions[:, t0:t1],
                token_resolver=token_resolver,
                linear_block_tables=None if linear_block_tables is None else list(linear_block_tables[s0:s1]),
                last_only=last_only,
            )
        )
    use_last = all(o.is_last_only for o in sub_outs)
    rows_of = lambda o: int(o.real_seqs if use_last else o.real_tokens)

    def _cat_parts(parts: List[Tuple[Any, int]], width: int, *, preserve_dtype: bool = False) -> Any:
        if any(rt_pd.is_jax_array(p) or rt_async.DeviceFuture in type(p).__mro__ for p, _ in parts):
            return rt_async.ChunkedTensorFuture(
                [(p, (0, nr)) for p, nr in parts],
                hidden_size=width,
                preserve_dtype=preserve_dtype,
            )
        return np.concatenate([np.ascontiguousarray(np.asarray(p)[:nr]) for p, nr in parts], axis=0)

    hid = _cat_parts([(o.hidden, rows_of(o)) for o in sub_outs], int(executor.cfg.hidden_size))
    l_parts = [(o.logits, rows_of(o)) for o in sub_outs if o.logits is not None]
    lgs = _cat_parts(l_parts, int(l_parts[0][0].shape[1]), preserve_dtype=True) if len(l_parts) == len(sub_outs) else None
    p_parts = [(o.pre_norm_hidden, rows_of(o)) for o in sub_outs if o.pre_norm_hidden is not None]
    pre = _cat_parts(p_parts, int(p_parts[0][0].shape[1])) if len(p_parts) == len(sub_outs) else None
    if executor._p_gdn > 0:
        stacked_conv = [[o.gdn_states.conv_stack[li] for o in sub_outs if o.gdn_states._is_spmd_stacked] for li in range(executor._p_gdn)]
        stacked_rec = [[o.gdn_states.rec_stack[li] for o in sub_outs if o.gdn_states._is_spmd_stacked] for li in range(executor._p_gdn)]
        if any(stacked_conv) or any(stacked_rec):
            conv_hosts, rec_hosts = jax.device_get((stacked_conv, stacked_rec))
        else:
            conv_hosts, rec_hosts = stacked_conv, stacked_rec
        c_out = []
        r_out = []
        for li in range(executor._p_gdn):
            sc_iter, sr_iter = iter(conv_hosts[li]), iter(rec_hosts[li])
            c_out.append(np.concatenate([np.asarray(next(sc_iter))[list(o.gdn_states.rows)] if o.gdn_states._is_spmd_stacked else np.asarray(o.gdn_states.conv[li]) for o in sub_outs], axis=0))
            r_out.append(np.concatenate([np.asarray(next(sr_iter))[list(o.gdn_states.rows)] if o.gdn_states._is_spmd_stacked else np.asarray(o.gdn_states.recurrent[li]) for o in sub_outs], axis=0))
        gdn_merged: Any = GdnStackStates(n, executor._p_gdn, c_out, r_out)
    else:
        gdn_merged = GdnStackStates.fresh(n, 0)
    merged_taps: Any = None
    tap_subs = [o.page_taps for o in sub_outs if o.page_taps is not None]
    if tap_subs and executor._p_gdn > 0:
        m_recs: List[Tuple[int, Tuple[int, ...], int, int]] = []
        m_c: List[List[Any]] = [[] for _ in range(executor._p_gdn)]
        m_r: List[List[Any]] = [[] for _ in range(executor._p_gdn)]
        slot_off = 0
        for recs_i, tc_i, tr_i in tap_subs:
            n_slots_i = int(tc_i[0].shape[0])
            for si_loc, fp, lb, ekv in recs_i:
                m_recs.append((slot_off + int(si_loc), fp, lb, ekv))
            for li in range(executor._p_gdn):
                m_c[li].append(np.asarray(tc_i[li]))
                m_r[li].append(np.asarray(tr_i[li]))
            slot_off += n_slots_i
        merged_taps = (
            m_recs,
            tuple(np.concatenate(m_c[li], axis=0) for li in range(executor._p_gdn)),
            tuple(np.concatenate(m_r[li], axis=0) for li in range(executor._p_gdn)),
        )
    return SpmdForwardOutput(
        hid,
        gdn_merged,
        lgs,
        pre,
        hid if executor.stage.is_last_stage else None,
        pre,
        sum(o.real_seqs for o in sub_outs),
        sum(o.real_tokens for o in sub_outs),
        merged_taps,
        use_last,
    )
