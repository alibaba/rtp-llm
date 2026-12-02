# -*- coding: utf-8 -*-
"""Kimi mega-fused KDA TPU device parity test targeting modules/attention/gdn_kda and kernels/kda/mega."""

from __future__ import annotations

import numpy as np

from _test_helpers import cos_rel, cos_sim, require_tpu
from rtp_llm.tpu.worker.modules.attention import gdn_kda as kp


def _short_conv_np(x: np.ndarray, w: np.ndarray, state: np.ndarray):
    xf, wf, sf = np.asarray(x, np.float32), np.asarray(w, np.float32), np.asarray(state, np.float32)
    kernel, full = wf.shape[1], np.concatenate([sf.T, xf], axis=0)
    y = np.einsum("tkc,ck->tc", np.stack([full[t : t + kernel] for t in range(xf.shape[0])], axis=0), wf).astype(np.float32)
    return (
        (y / (1.0 + np.exp(-np.clip(y, -80.0, 80.0)))).astype(np.float32),
        np.ascontiguousarray(full[-(kernel - 1) :].T if kernel > 1 else sf, np.float32),
    )


def _kda_recurrent_np(q, k, v, raw_g, raw_beta, a_log, dt_bias, state0_hkv):
    qf, kf, vf, gf, bf = (np.asarray(a, np.float32) for a in (q, k, v, raw_g, raw_beta))
    t_len, heads, k_dim = qf.shape
    scale = float(k_dim) ** -0.5
    a_exp = np.exp(np.minimum(np.asarray(a_log, np.float32).reshape(heads), 80.0))
    bias = np.asarray(dt_bias, np.float32).reshape(heads, k_dim)
    h, o = np.asarray(state0_hkv, np.float32).copy(), np.zeros((t_len, heads, vf.shape[2]), np.float32)
    for t in range(t_len):
        qt = qf[t] / np.sqrt(np.sum(qf[t] * qf[t], axis=-1, keepdims=True) + 1e-6) * scale
        kt = kf[t] / np.sqrt(np.sum(kf[t] * kf[t], axis=-1, keepdims=True) + 1e-6)
        g_in = gf[t] + bias
        h *= np.exp(-a_exp[:, None] * np.where(g_in > 20.0, g_in, np.log1p(np.exp(np.minimum(g_in, 20.0)))))[:, :, None]
        beta = 1.0 / (1.0 + np.exp(-np.clip(bf[t], -80.0, 80.0)))
        h += kt[:, :, None] * (beta[:, None] * (vf[t] - np.einsum("hk,hkv->hv", kt, h)))[:, None, :]
        o[t] = np.einsum("hk,hkv->hv", qt, h)
    return o, h


def _fused_case(jnp, rng, batch, steps, heads, k_dim, kernel, num_slots):
    ch = heads * k_dim
    return (
        jnp.asarray(rng.standard_normal((batch * steps, 3 * ch)) * 0.5, jnp.bfloat16),
        jnp.asarray(rng.standard_normal((batch * steps, ch)) * 0.3, jnp.float32),
        jnp.asarray(rng.standard_normal((batch * steps, heads)) * 1.5, jnp.float32),
        (rng.standard_normal((3 * ch, kernel)) * 0.3).astype(np.float32),
        (rng.standard_normal((num_slots, kernel - 1, 3 * ch)) * 0.4).astype(np.float32),
        (rng.standard_normal((num_slots, heads, k_dim, k_dim)) * 0.3).astype(np.float32),
        [2 + i for i in range(batch)],
    )


def _run_fused(jax, jnp, gdn_cfg, fused_conv1d_gdn, case, batch, steps, heads, k_dim, kernel, a_log_np, dt_bias_np):
    qkv, f_raw, beta_raw, conv_w, conv_pool, rec_pool, slots = case
    dec = steps == 1
    (conv_new, rec_new), out = fused_conv1d_gdn(
        qkv=qkv,
        b=beta_raw,
        a=f_raw,
        states=(jax.device_put(jnp.asarray(conv_pool)), jax.device_put(jnp.asarray(rec_pool))),
        conv_weight=jax.device_put(jnp.asarray(conv_w[:, None, :])),
        conv_bias=None,
        a_log=jax.device_put(jnp.minimum(jnp.asarray(a_log_np), jnp.float32(kp.A_LOG_CLIP_MAX))),
        dt_bias=jax.device_put(jnp.asarray(dt_bias_np).reshape(heads, k_dim)),
        query_start_loc=jnp.asarray([i * steps for i in range(batch + 1)], jnp.int32),
        state_indices=jnp.asarray(slots, jnp.int32),
        distribution=jnp.asarray((batch, batch, batch) if dec else (0, 0, batch), jnp.int32),
        seq_lens=jnp.asarray([steps + 1] * batch, jnp.int32),
        n_kq=heads,
        n_v=heads,
        d_k=k_dim,
        d_v=k_dim,
        kernel_size=kernel,
        attention_mode=gdn_cfg.AttentionMode.KDA,
        gate_lower_bound=None,
        num_spec_tokens=0,
        batched_only=dec,
        prefill_only=(not dec),
    )
    return (
        np.asarray(jax.device_get(out)).reshape(batch, steps, heads, k_dim),
        np.asarray(jax.device_get(rec_new)),
        np.asarray(jax.device_get(conv_new)),
    )


def _fused_oracle(jax, case, batch, steps, heads, k_dim, kernel, a_log_np, dt_bias_np):
    del kernel
    qkv, f_raw, beta_raw, conv_w, conv_pool, rec_pool, slots = case
    ch = heads * k_dim
    qkv_np = np.asarray(jax.device_get(qkv), np.float32)
    f_np = np.asarray(jax.device_get(f_raw), np.float32)
    b_np = np.asarray(jax.device_get(beta_raw), np.float32)
    o_ref = np.zeros((batch, steps, heads, k_dim), np.float32)
    conv_ref, rec_ref = conv_pool.copy(), rec_pool.copy()
    for i, sl in enumerate(slots):
        rows = slice(i * steps, (i + 1) * steps)
        y_all, st_c = _short_conv_np(qkv_np[rows], conv_w, conv_pool[sl].T)
        conv_ref[sl] = st_c.T
        o_ref[i], rec_ref[sl] = _kda_recurrent_np(
            y_all[:, :ch].reshape(steps, heads, k_dim),
            y_all[:, ch : 2 * ch].reshape(steps, heads, k_dim),
            y_all[:, 2 * ch :].reshape(steps, heads, k_dim),
            f_np[rows].reshape(steps, heads, k_dim),
            b_np[rows],
            a_log_np,
            dt_bias_np,
            rec_pool[sl],
        )
    return o_ref, rec_ref, conv_ref


def test_fused_parity_chain_decay_and_mega_prefill() -> None:
    jax, jnp, _ = require_tpu(1)
    from rtp_llm.tpu.worker.kernels.kda.mega.conv import config as gdn_cfg, fused_conv1d_gdn

    a_log = (np.random.default_rng(131).standard_normal(8) * 0.5 - 0.5).astype(np.float32)
    dt_bias = (np.random.default_rng(141).standard_normal(8 * 128) * 0.2).astype(np.float32)
    for batch, steps, slots in ((8, 1, 12), (3, 5, 8)):
        case = _fused_case(jnp, np.random.default_rng(20261102), batch, steps, 8, 128, 4, slots)
        o, rn, cn = _run_fused(jax, jnp, gdn_cfg, fused_conv1d_gdn, case, batch, steps, 8, 128, 4, a_log, dt_bias)
        or_, rr, cr = _fused_oracle(jax, case, batch, steps, 8, 128, 4, a_log, dt_bias)
        assert cos_sim(o, or_) >= 0.999 and cos_sim(rn, rr) >= 0.9999 and cos_rel(rn, rr)[1] <= 2e-2 and cos_sim(cn, cr) >= 0.999

    sc = _fused_case(jnp, np.random.default_rng(83), 1, 6, 4, 128, 4, 4)
    o_s, r_s, c_s = _run_fused(
        jax, jnp, gdn_cfg, fused_conv1d_gdn,
        (sc[0], jax.device_put(jnp.full_like(sc[1], -1736.0, jnp.float32))) + sc[2:],
        1, 6, 4, 128, 4, a_log[:4], dt_bias[: 4 * 128],
    )
    assert np.isfinite(o_s).all() and np.isfinite(r_s).all() and np.isfinite(c_s).all()

    rng = np.random.default_rng(91)
    q, k, v = ((rng.standard_normal((64, 8, 128)) * 0.4).astype(np.float32) for _ in range(3))
    f_raw = (rng.standard_normal((64, 8, 128)) * 0.3).astype(np.float32)
    b_raw = rng.standard_normal((64, 8)).astype(np.float32)
    h0 = (rng.standard_normal((1, 8, 128, 128)) * 0.2).astype(np.float32)
    o_ref, h_ref = _kda_recurrent_np(q, k, v, f_raw, b_raw, a_log, dt_bias, h0[0])
    args = (
        jnp.asarray(q, jnp.bfloat16),
        jnp.asarray(k, jnp.bfloat16),
        jnp.asarray(v, jnp.bfloat16),
        jnp.asarray(f_raw, jnp.float32),
        jnp.asarray(b_raw, jnp.float32),
        jnp.asarray(h0, jnp.float32),
        jnp.asarray([1], jnp.int32),
        jnp.zeros((64,), jnp.int32),
        jnp.ones((64,), jnp.bool_),
        jnp.asarray(a_log, jnp.float32),
        jnp.asarray(dt_bias, jnp.float32),
    )
    for fn in (kp.kda_cp_pallas_mega, kp.kda_cp_vendor_mega):
        o_j, h_j = fn(*args, head_dim=128, out_dtype=jnp.bfloat16, jnp=jnp, lax=jax.lax)
        assert cos_sim(np.asarray(jax.device_get(o_j)), o_ref) >= 0.995
        assert cos_sim(np.asarray(jax.device_get(h_j))[0], h_ref) >= 0.995
