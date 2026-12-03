# -*- coding: utf-8 -*-
"""Unified GDN & KDA prefill and decode kernels (zero top-level jax/torch/numpy imports)."""
from __future__ import annotations

from typing import Any, NamedTuple, Optional, Tuple

__all__ = [
    "A_LOG_CLIP_MAX", "GdnDecodeMeta", "MEGA_GATE_DECAY_CAP", "SOFTPLUS_THRESHOLD",
    "build_gdn_decode_meta", "can_use_pallas_gdn_decode", "cp_gdn_forward",
    "gdn_chunked_pallas_prefill", "gdn_chunked_scan_fast", "gdn_decode_pallas_step",
    "gdn_decode_xla_step", "gdn_v3_prefill_fused", "interchunk_pallas",
    "invert_lower_tri_batched", "kda_cp_chunked_vtt", "kda_cp_pallas_mega",
    "kda_cp_vendor_mega", "kda_recurrent_decode_step", "segments_fit_mega_tile",
    "vectorized_conv1d_silu",
]

A_LOG_CLIP_MAX, MEGA_GATE_DECAY_CAP, SOFTPLUS_THRESHOLD = 80.0, 10.0, 20.0


class GdnDecodeMeta(NamedTuple):
    """Metadata arrays consumed by ``fused_conv1d_gdn(..., batched_only=True)``."""
    slots_i32: Any
    query_start_loc: Any
    distribution: Any
    seq_lens: Any


def _jnp_lax(jnp: Any, lax: Any) -> Tuple[Any, Any]:
    if jnp is not None and lax is not None:
        return jnp, lax
    import jax, jax.numpy as _jnp
    return (_jnp if jnp is None else jnp), (jax.lax if lax is None else lax)


def _sig(jnp: Any, x: Any) -> Any: return jnp.float32(1.0) / (jnp.float32(1.0) + jnp.exp(-x))


def _softplus(jnp: Any, x: Any, thr: float = SOFTPLUS_THRESHOLD) -> Any:
    t = jnp.float32(thr)
    return jnp.where(x > t, x, jnp.log1p(jnp.exp(jnp.minimum(x, t))))


def _l2_qk(jnp: Any, lax: Any, q: Any, k: Any, dk: int, eps: float = 1e-6) -> Tuple[Any, Any]:
    ef = jnp.float32(eps)
    return q * lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + ef) * jnp.float32(float(dk) ** -0.5), k * lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + ef)


def _dma_copy(pltpu: Any, src: Any, dst: Any, sem: Any) -> None:
    cp = pltpu.make_async_copy(src, dst, sem)
    cp.start()
    cp.wait()


def _ensure_strenum_for_py310() -> None:
    import enum
    import sys
    if sys.version_info < (3, 11):
        class _StrEnum(str, enum.Enum):
            @staticmethod
            def _generate_next_value_(name, start, count, last_values):
                return name.lower()

            def __str__(self) -> str:
                return str(self.value)

        enum.StrEnum = _StrEnum  # type: ignore[attr-defined]


def _ensure_vtt(mode: str = "gdn") -> Tuple[Any, ...]:
    import inspect
    import jax as _jax_mod
    _ensure_strenum_for_py310()
    from rtp_llm.tpu.worker.kernels.kda.vtt import AttentionMode, Dtypes, GDNConfig, GDNMode, chunked_gdn_per_seq, chunked_kda_per_seq
    if "dimension_numbers" not in inspect.signature(_jax_mod.lax.dot).parameters:
        orig_dot = _jax_mod.lax.dot

        def _dot_compat(lhs: Any, rhs: Any, **kw: Any) -> Any:
            if "dimension_numbers" in kw:
                return _jax_mod.lax.dot_general(lhs, rhs, dimension_numbers=kw.pop("dimension_numbers"), **kw)
            return orig_dot(lhs, rhs, **kw)

        _jax_mod.lax.dot = _dot_compat  # type: ignore[assignment]
    return (chunked_kda_per_seq if mode == "kda" else chunked_gdn_per_seq), AttentionMode, Dtypes, GDNConfig, GDNMode


def _make_vtt_cfg(Dtypes: Any, GDNConfig: Any, GDNMode: Any, attn_mode: Any, dt: Any, f32: Any, ker: int, tile: int, nk: int, nv: int, dk: int, dv: int) -> Any:
    return GDNConfig(
        mode=GDNMode.PER_SEQ, dtypes=Dtypes(act_in=dt, act_out=dt, compute=dt, recurrent_state=f32, conv_state=f32),
        batch_size=1, dim_size=nv * dv, kernel_size=ker, tile_size=tile, num_kq_heads=nk, num_v_heads=nv,
        kq_head_dim=dk, v_head_dim=dv, attention_mode=attn_mode,
    )


def build_gdn_decode_meta(b: int, jnp: Any = None, *, slots: Any = None, active_mask: Any = None) -> GdnDecodeMeta:
    """Build ``GdnDecodeMeta`` for contiguous (``slots=None``) or pooled (``slots > 0``) decode."""
    if jnp is None: import jax.numpy as jnp
    bs, i32 = int(b), jnp.int32
    if slots is None:
        slots_i32, active = jnp.arange(bs, dtype=i32), (None if active_mask is None else jnp.asarray(active_mask, dtype=jnp.bool_))
    else:
        slots_i32 = jnp.asarray(slots, dtype=i32)
        active = (slots_i32 > i32(0)) & (True if active_mask is None else jnp.asarray(active_mask, dtype=jnp.bool_))
    n_real, seq_lens = (i32(bs), jnp.full((bs,), i32(2), dtype=i32)) if active is None else (jnp.sum(active.astype(i32), dtype=i32), jnp.where(active, i32(2), i32(1)))
    return GdnDecodeMeta(slots_i32, jnp.arange(bs + 1, dtype=i32), jnp.stack([n_real, n_real, n_real]), seq_lens)


def can_use_pallas_gdn_decode(q: int, conv_pool: Any, rec_pool: Any, conv_dim: int, dk: int, dv: int, jax: Any = None) -> bool:
    """Check eligibility for Pallas ``fused_conv1d_gdn(batched_only=True)``."""
    if jax is None: import jax
    if int(q) != 1 or str(jax.default_backend()) != "tpu" or int(conv_dim) % 128 != 0 or int(dk) != 128 or int(dv) != 128:
        return False
    import jax.numpy as jnp
    return jnp.dtype(conv_pool.dtype) == jnp.dtype(jnp.float32) and jnp.dtype(rec_pool.dtype) in (jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16))


def gdn_decode_pallas_step(
    qkv: Any, b_raw: Any, a_raw: Any, conv_pool: Any, rec_pool: Any, conv_weight: Any, a_log: Any, dt_bias: Any,
    meta: GdnDecodeMeta, *, nk: int, nv: int, dk: int, dv: int, ker: int, jnp: Any = None, v3_layout: bool = True,
) -> Tuple[Any, Any, Any]:
    """Run one fused Pallas GDN decode step returning ``(core_bnvd, conv_next, rec_next)``."""
    if jnp is None: import jax.numpy as jnp
    _ensure_strenum_for_py310()
    from rtp_llm.tpu.worker.kernels.kda.mega.conv import config as v3_cfg, fused_conv1d_gdn
    b, conv_dim, nv_i, f32 = int(meta.slots_i32.shape[0]), int(qkv.shape[-1]), int(nv), jnp.float32
    conv_v3 = conv_pool if v3_layout else jnp.swapaxes(conv_pool, -2, -1)
    (conv_out_v3, rec_next), core_flat = fused_conv1d_gdn(
        qkv.reshape(b, conv_dim), b_raw.reshape(b, nv_i), a_raw.reshape(b, nv_i), states=(conv_v3, rec_pool),
        conv_weight=jnp.asarray(conv_weight, f32).reshape(conv_dim, 1, int(ker)), conv_bias=None,
        a_log=jnp.minimum(jnp.asarray(a_log, f32).reshape(nv_i), f32(30.0)), dt_bias=jnp.asarray(dt_bias, f32).reshape(nv_i),
        query_start_loc=meta.query_start_loc, state_indices=meta.slots_i32, distribution=meta.distribution, seq_lens=meta.seq_lens,
        n_kq=int(nk), n_v=nv_i, d_k=int(dk), d_v=int(dv), kernel_size=int(ker), attention_mode=v3_cfg.AttentionMode.GDN, batched_only=True, prefill_only=False,
    )
    return core_flat.reshape(b, 1, nv_i, int(dv)), (conv_out_v3 if v3_layout else jnp.swapaxes(conv_out_v3, -2, -1)), rec_next


def _gdn_recurrent_step(rec_h: Any, q_t: Any, k_t: Any, v_t: Any, dec_t: Any, beta_t: Any, jnp: Any, lax: Any) -> Tuple[Any, Any]:
    h = rec_h * dec_t[:, :, None, None]
    kqh = lax.dot_general(jnp.stack([k_t, q_t], axis=2), h, (((3,), (2,)), ((0, 1), (0, 1))), preferred_element_type=jnp.float32)
    delta = beta_t[:, :, None] * (v_t - kqh[:, :, 0, :])
    return kqh[:, :, 1, :] + jnp.sum(q_t * k_t, axis=-1, keepdims=True) * delta, h + k_t[:, :, :, None] * delta[:, :, None, :]


def gdn_decode_xla_step(
    qkv: Any, b_raw: Any, a_raw: Any, conv_in: Any, rec_in: Any, conv_weight: Any, a_log: Any, dt_bias: Any, *,
    nk: int, nv: int, dk: int, dv: int, ker: int, q: int = 1, slots: Any = None, v3_layout: bool = True,
    softplus_threshold: float = SOFTPLUS_THRESHOLD, l2norm_eps: float = 1e-6, jnp: Any = None, lax: Any = None,
) -> Tuple[Any, Any, Any]:
    """Unified XLA batched GDN step for CPU parity, speculative ``q > 1``, and non-128 shapes."""
    jnp, lax = _jnp_lax(jnp, lax)
    f32, (q_i, nk_i, nv_i, dk_i, dv_i, ker_i) = jnp.float32, (int(q), int(nk), int(nv), int(dk), int(dv), int(ker))
    conv_dim = int(qkv.shape[-1])
    b = int(slots.shape[0]) if slots is not None else (int(qkv.shape[0]) if qkv.ndim == 3 else int(qkv.shape[0]) // q_i)
    qkv_bqc, slots_i32 = jnp.asarray(qkv, f32).reshape(b, q_i, conv_dim), (None if slots is None else jnp.asarray(slots, dtype=jnp.int32))
    st_raw = conv_in if slots_i32 is None else conv_in[slots_i32]
    st_c, km1, c_w = (st_raw if v3_layout else jnp.swapaxes(st_raw, -2, -1)), max(0, ker_i - 1), jnp.asarray(conv_weight, f32).reshape(conv_dim, ker_i)
    if km1 > 0:
        full_c = jnp.concatenate([st_c.astype(f32), qkv_bqc], axis=1)
        acc = full_c[:, :q_i, :] * c_w[:, 0][None, None, :]
        for j in range(1, ker_i): acc = acc + full_c[:, j : j + q_i, :] * c_w[:, j][None, None, :]
        conv_upd = full_c[:, -km1:, :]
    else:
        acc, conv_upd = qkv_bqc * c_w[:, 0][None, None, :], st_c
    conv_upd_l = (conv_upd if v3_layout else jnp.swapaxes(conv_upd, -2, -1)).astype(conv_in.dtype)
    conv_next = conv_upd_l if slots_i32 is None else conv_in.at[slots_i32].set(conv_upd_l)
    y, kd = acc * _sig(jnp, acc), nk_i * dk_i
    q_hat, k_hat = _l2_qk(jnp, lax, y[:, :, :kd].reshape(b, q_i, nk_i, dk_i), y[:, :, kd : 2 * kd].reshape(b, q_i, nk_i, dk_i), dk_i, l2norm_eps)
    v_f = y[:, :, 2 * kd :].reshape(b, q_i, nv_i, dv_i)
    if nv_i // nk_i > 1: q_hat, k_hat = jnp.repeat(q_hat, nv_i // nk_i, axis=2), jnp.repeat(k_hat, nv_i // nk_i, axis=2)
    gate = jnp.asarray(a_raw, f32).reshape(b, q_i, nv_i) + jnp.asarray(dt_bias, f32).reshape(1, 1, nv_i)
    dec, beta = jnp.exp(-jnp.exp(jnp.minimum(jnp.asarray(a_log, f32).reshape(1, 1, nv_i), f32(30.0))) * _softplus(jnp, gate, softplus_threshold)), _sig(jnp, jnp.asarray(b_raw, f32).reshape(b, q_i, nv_i))
    rec_cur, outs = (rec_in if slots_i32 is None else rec_in[slots_i32]).astype(f32), []
    for s_t in range(q_i):
        o_t, rec_cur = _gdn_recurrent_step(rec_cur, q_hat[:, s_t], k_hat[:, s_t], v_f[:, s_t], dec[:, s_t], beta[:, s_t], jnp, lax)
        outs.append(o_t)
    rec_typed = rec_cur.astype(rec_in.dtype)
    return (outs[0][:, None, :, :] if q_i == 1 else jnp.stack(outs, axis=1)), conv_next, (rec_typed if slots_i32 is None else rec_in.at[slots_i32].set(rec_typed))


def vectorized_conv1d_silu(
    jnp: Any, x_t_ch: Any, w_ch_k: Any, valid: Any, starts: Any, *,
    dilation: int = 1, init_st: Any = None, seq_id: Any = None, has_init: Any = None,
) -> Tuple[Any, Any]:
    """Vectorized causal dilated conv1d + SiLU without token-by-token ``lax.scan``."""
    f32, i32 = jnp.float32, jnp.int32
    t, ch, ker, dd = int(x_t_ch.shape[0]), int(x_t_ch.shape[1]), int(w_ch_k.shape[1]), int(dilation)
    st_len, w2, sid = (ker - 1) * dd, jnp.asarray(w_ch_k, f32), (jnp.cumsum(starts.astype(i32)) if seq_id is None else seq_id)
    if st_len <= 0:
        acc = jnp.where(valid[:, None], jnp.asarray(x_t_ch, f32) * w2[:, 0][None, :], f32(0.0))
        return (acc * _sig(jnp, acc)).astype(x_t_ch.dtype), jnp.zeros((ch, 0), f32)
    act_dt = x_t_ch.dtype
    st0_raw = jnp.zeros((st_len, ch), act_dt) if init_st is None else jnp.asarray(init_st, act_dt).reshape(ch, st_len).T
    if has_init is None:
        st0 = st0_raw
        init_val = jnp.bool_(init_st is not None)
    else:
        has_init_b = jnp.asarray(has_init, jnp.bool_)
        st0 = jnp.where(has_init_b, st0_raw, jnp.zeros((st_len, ch), act_dt))
        init_val = jnp.bool_(False) if init_st is None else has_init_b
    full_x = jnp.concatenate([st0, jnp.asarray(x_t_ch, act_dt)], axis=0)
    full_sid = jnp.concatenate([jnp.zeros((st_len,), i32), sid], axis=0)
    full_val = jnp.concatenate([jnp.broadcast_to(init_val, (st_len,)), valid], axis=0)
    acc = jnp.zeros((t, ch), f32)
    for j in range(ker):
        sl = slice(j * dd, j * dd + t)
        acc = acc + jnp.where((full_val[sl] & (full_sid[sl] == sid) & valid)[:, None], full_x[sl].astype(f32), f32(0.0)) * w2[:, j][None, :]
    y = jnp.where(valid[:, None], acc * _sig(jnp, acc), f32(0.0))
    last_idx = jnp.where(valid, jnp.arange(t, dtype=i32), i32(-1)).max()
    has_any = last_idx >= 0
    r_idx = jnp.where(has_any, last_idx + i32(1), i32(0)) + jnp.arange(st_len, dtype=i32)
    last_sid = full_sid[jnp.where(has_any, last_idx + i32(st_len), i32(0))]
    gathered = jnp.where((has_any & full_val[r_idx] & (full_sid[r_idx] == last_sid))[:, None], full_x[r_idx].astype(f32), f32(0.0))
    return y.astype(act_dt), jnp.where(has_any, gathered, st0.astype(f32)).T


def invert_lower_tri_batched(jnp: Any, lax: Any, t_mat: Any, block_size: int = 16, *, out_dtype: Any = None) -> Any:
    """Invert batched unit lower-triangular ``(B, C, C)`` matrices in float32."""
    del block_size
    chunk, f32 = int(t_mat.shape[-1]), jnp.float32
    work_dt = out_dtype if out_dtype is not None else t_mat.dtype
    if chunk <= 1:
        return jnp.broadcast_to(jnp.eye(chunk, dtype=f32)[None], t_mat.shape).astype(work_dt)
    iota = jnp.arange(chunk, dtype=jnp.int32)
    l_cur = jnp.where((iota[:, None] > iota[None, :])[None], t_mat.astype(f32), f32(0.0))
    a_unit = jnp.eye(chunk, dtype=f32)[None] + l_cur
    eye_b = jnp.broadcast_to(jnp.eye(chunk, dtype=f32)[None], a_unit.shape)
    res = lax.linalg.triangular_solve(
        a_unit, eye_b, left_side=True, lower=True, transpose_a=False, unit_diagonal=True,
    )
    return res.astype(work_dt)


def interchunk_pallas(
    w: Any, u: Any, k_bwd: Any, q_g: Any, exp_gl: Any, reset_c: Any, h0: Any, *,
    tap_stride_chunks: Optional[int] = None,
) -> Any:
    """VMEM-resident multi-chunk tiled inter-chunk GDN recurrence across ``(heads_l, nt)``.

    Returns ``(vn_out, oi_out, hf_out)`` when ``tap_stride_chunks is None``, or
    ``(vn_out, oi_out, hf_out, taps)`` with ``taps`` of shape
    ``(nt // tap_stride_chunks, heads_l, k_dim, v_dim)`` in ``float32`` capturing post-chunk
    states at chunk indices ``tap_stride_chunks - 1 :: tap_stride_chunks``.
    """
    import jax, jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    stride = None if tap_stride_chunks is None else int(tap_stride_chunks)
    if stride is not None and stride < 1:
        raise ValueError(f"tap_stride_chunks must be >= 1, got {tap_stride_chunks!r}")
    nt, heads_l, c_sz, k_dim = (int(d) for d in w.shape)
    v_dim, f32, bf16 = int(u.shape[-1]), jnp.float32, jnp.bfloat16
    n_taps = (nt // stride) if stride is not None else 0
    if stride is not None and n_taps == 0:
        vn_out, oi_out, hf_out = interchunk_pallas(w, u, k_bwd, q_g, exp_gl, reset_c, h0)
        return vn_out, oi_out, hf_out, jnp.zeros((0, heads_l, k_dim, v_dim), f32)
    c_blk = (
        next(b for b in (16, 8, 4, 1) if (nt % b) == 0)
        if stride is None
        else next((b for b in (16, 8, 4, 2, 1) if (nt % b) == 0 and ((b % stride) == 0 or (stride % b) == 0)), 1)
    )
    n_cb = nt // c_blk
    bs = lambda sp: pl.BlockSpec((1, c_blk, *sp), lambda h, cb, _rst, _gl: (h, cb, 0, 0))
    in_specs = [bs((c_sz, k_dim)), bs((c_sz, v_dim)), bs((c_sz, k_dim)), bs((c_sz, k_dim)), pl.BlockSpec(memory_space=pltpu.HBM)]
    base_out_specs = [bs((c_sz, v_dim)), bs((c_sz, v_dim)), pl.BlockSpec(memory_space=pltpu.HBM)]
    base_out_shape = [
        jax.ShapeDtypeStruct((heads_l, nt, c_sz, v_dim), bf16),
        jax.ShapeDtypeStruct((heads_l, nt, c_sz, v_dim), bf16),
        pltpu.HBM(shape=(heads_l, k_dim, v_dim), dtype=f32),
    ]
    if stride is None:
        def _kernel(rst_s, gl_ref, w_r, u_r, kg_r, q_r, h0_r, vn_r, oi_r, hf_r, h_b, sem):
            hi, cb = pl.program_id(0), pl.program_id(1)
            @pl.when(cb == 0)
            def _load(): _dma_copy(pltpu, h0_r.at[hi], h_b, sem)
            for lc in range(c_blk):
                ci = cb * c_blk + lc
                @pl.when(rst_s[ci] != 0)
                def _reset(): h_b[...] = jnp.zeros((k_dim, v_dim), f32)
                ht = h_b[...]
                ht_b = ht.astype(bf16)
                oi_r[0, lc] = lax.dot_general(q_r[0, lc], ht_b, (((1,), (0,)), ((), ())), preferred_element_type=f32).astype(bf16)
                vn = (u_r[0, lc].astype(f32) - lax.dot_general(w_r[0, lc], ht_b, (((1,), (0,)), ((), ())), preferred_element_type=f32)).astype(bf16)
                vn_r[0, lc] = vn
                h_b[...] = ht * gl_ref[hi, ci] + lax.dot_general(kg_r[0, lc], vn, (((0,), (0,)), ((), ())), preferred_element_type=f32)
            @pl.when(cb == n_cb - 1)
            def _store(): _dma_copy(pltpu, h_b, hf_r.at[hi], sem)

        vn_out, oi_out, hf_out = pl.pallas_call(
            _kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2, grid=(heads_l, n_cb), in_specs=in_specs, out_specs=base_out_specs,
                scratch_shapes=[pltpu.VMEM((k_dim, v_dim), f32), pltpu.SemaphoreType.DMA],
            ),
            out_shape=base_out_shape,
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")), name="gdn_interchunk_pallas",
        )(reset_c.astype(jnp.int32), exp_gl.swapaxes(0, 1).astype(f32), w.swapaxes(0, 1), u.swapaxes(0, 1), k_bwd.swapaxes(0, 1), q_g.swapaxes(0, 1), h0)
        return vn_out.swapaxes(0, 1), oi_out.swapaxes(0, 1), hf_out

    divides_blk = (c_blk % stride) == 0
    taps_per_blk = c_blk // stride if divides_blk else 0
    step_cb = stride // c_blk if not divides_blk else 0

    def _kernel_taps(rst_s, gl_ref, w_r, u_r, kg_r, q_r, h0_r, vn_r, oi_r, hf_r, htaps_r, h_b, sem):
        hi, cb = pl.program_id(0), pl.program_id(1)
        @pl.when(cb == 0)
        def _load(): _dma_copy(pltpu, h0_r.at[hi], h_b, sem)
        for lc in range(c_blk):
            ci = cb * c_blk + lc
            @pl.when(rst_s[ci] != 0)
            def _reset(): h_b[...] = jnp.zeros((k_dim, v_dim), f32)
            ht = h_b[...]
            ht_b = ht.astype(bf16)
            oi_r[0, lc] = lax.dot_general(q_r[0, lc], ht_b, (((1,), (0,)), ((), ())), preferred_element_type=f32).astype(bf16)
            vn = (u_r[0, lc].astype(f32) - lax.dot_general(w_r[0, lc], ht_b, (((1,), (0,)), ((), ())), preferred_element_type=f32)).astype(bf16)
            vn_r[0, lc] = vn
            h_b[...] = ht * gl_ref[hi, ci] + lax.dot_general(kg_r[0, lc], vn, (((0,), (0,)), ((), ())), preferred_element_type=f32)
            if divides_blk and ((lc + 1) % stride) == 0:
                _dma_copy(pltpu, h_b, htaps_r.at[hi, cb * taps_per_blk + ((lc + 1) // stride - 1)], sem)
        if not divides_blk:
            @pl.when((cb % step_cb) == (step_cb - 1))
            def _store_tap(): _dma_copy(pltpu, h_b, htaps_r.at[hi, cb // step_cb], sem)
        @pl.when(cb == n_cb - 1)
        def _store(): _dma_copy(pltpu, h_b, hf_r.at[hi], sem)

    vn_out, oi_out, hf_out, htaps_out = pl.pallas_call(
        _kernel_taps,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2, grid=(heads_l, n_cb), in_specs=in_specs,
            out_specs=[*base_out_specs, pl.BlockSpec(memory_space=pltpu.HBM)],
            scratch_shapes=[pltpu.VMEM((k_dim, v_dim), f32), pltpu.SemaphoreType.DMA],
        ),
        out_shape=[*base_out_shape, pltpu.HBM(shape=(heads_l, n_taps, k_dim, v_dim), dtype=f32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")), name="gdn_interchunk_pallas_tap",
    )(reset_c.astype(jnp.int32), exp_gl.swapaxes(0, 1).astype(f32), w.swapaxes(0, 1), u.swapaxes(0, 1), k_bwd.swapaxes(0, 1), q_g.swapaxes(0, 1), h0)
    return vn_out.swapaxes(0, 1), oi_out.swapaxes(0, 1), hf_out, htaps_out.swapaxes(0, 1)


def _prep_gdn_inputs(jnp: Any, lax: Any, q_kq: Any, k_kq: Any, v_h: Any, a_h: Any, b_h: Any, a_log: Any, dt_bias: Any, valid: Any, *, dk: int, dt_c: Any) -> Tuple[Any, Any, Any, Any, Any]:
    f32, nv_l, z0, vm3 = jnp.float32, int(v_h.shape[1]), jnp.zeros((), dt_c), valid[:, None, None]
    q_hat, k_hat = _l2_qk(jnp, lax, q_kq.astype(f32), k_kq.astype(f32), dk)
    q_hat, k_hat, v_in = jnp.where(vm3, q_hat.astype(dt_c), z0), jnp.where(vm3, k_hat.astype(dt_c), z0), jnp.where(vm3, v_h.astype(dt_c), z0)
    gl_all = jnp.where(valid[:, None], -jnp.exp(jnp.minimum(a_log.astype(f32).reshape(1, nv_l), f32(30.0))) * _softplus(jnp, a_h.astype(f32) + dt_bias.astype(f32).reshape(1, nv_l)), f32(0.0))
    return q_hat, k_hat, v_in, gl_all, jnp.where(valid[:, None], _sig(jnp, b_h.astype(f32)), f32(0.0))


def gdn_chunked_scan_fast(
    jnp: Any, lax: Any, q_kq: Any, k_kq: Any, v_h: Any, a_h: Any, b_h: Any, a_log: Any, dt_bias: Any, valid: Any, starts: Any, *,
    dk: int, dv: int, init_rec: Any = None, has_init: Any = None, compute_dtype: Any = None,
    tap_stride_chunks: Optional[int] = None,
) -> Any:
    """Chunked WY GDN scan via VTT ``chunked_gdn_per_seq`` with CPU-JAX ``_tok_scan`` fallback.

    When ``has_init is not None``, masks ``init_rec`` in-device via ``jnp.bool_(has_init)`` without
    static graph branching. When ``tap_stride_chunks`` is an int >= 1, returns ``(core, rec_f, taps)``
    where ``taps`` has shape ``((t_pad // 64) // tap_stride_chunks, nv, dk, dv)`` in ``float32``.
    """
    stride = None if tap_stride_chunks is None else int(tap_stride_chunks)
    if stride is not None and stride < 1:
        raise ValueError(f"tap_stride_chunks must be >= 1, got {tap_stride_chunks!r}")
    f32 = jnp.float32
    dt_c = (jnp.bfloat16 if q_kq.dtype == jnp.bfloat16 else f32) if compute_dtype is None else compute_dtype
    t_pad, nk_l, nv_l = int(q_kq.shape[0]), int(q_kq.shape[1]), int(v_h.shape[1])
    rep = nv_l // nk_l
    q_hat, k_hat, v_in, gl_all, beta_all = _prep_gdn_inputs(jnp, lax, q_kq, k_kq, v_h, a_h, b_h, a_log, dt_bias, valid, dk=dk, dt_c=dt_c)
    zero_rec = jnp.zeros((nv_l, dk, dv), f32)
    rec0_raw = zero_rec if init_rec is None else jnp.asarray(init_rec, f32)
    rec0 = rec0_raw if has_init is None else jnp.where(jnp.asarray(has_init, jnp.bool_), rec0_raw, zero_rec)
    seqs_all = (q_hat, k_hat, v_in, gl_all, beta_all, valid, starts)

    def _tok_scan(r0: Any, seqs: Any, *, keep_rec: bool = False) -> Tuple[Any, Any]:
        def _step(rec: Any, xs: Any) -> Tuple[Any, Any]:
            qt, kt, vt, gt, bt, val_t, st_t = xs
            base, qr, kr = jnp.where(st_t, zero_rec, rec), jnp.repeat(qt, rep, axis=0).astype(f32), jnp.repeat(kt, rep, axis=0).astype(f32)
            st = base * jnp.exp(gt)[:, None, None]
            st = st + kr[:, :, None] * ((vt.astype(f32) - jnp.einsum("hk,hkv->hv", kr, st)) * bt[:, None])[:, None, :]
            nxt, out_t = jnp.where(val_t, st, base), jnp.where(val_t, jnp.einsum("hk,hkv->hv", qr, st), f32(0.0))
            return nxt, ((out_t, nxt) if keep_rec else out_t)
        return lax.scan(_step, r0, seqs)

    chunk_sz = 64 if (t_pad >= 64 and t_pad % 64 == 0) else 1
    try:
        if chunk_sz == 1: raise ImportError
        chunked_gdn_per_seq, AttentionMode, Dtypes, GDNConfig, GDNMode = _ensure_vtt("gdn")
    except ImportError:
        if stride is None:
            rec_f, core = _tok_scan(rec0, seqs_all)
            return core, rec_f
        rec_f, (core, r_toks) = _tok_scan(rec0, seqs_all, keep_rec=True)
        if t_pad >= 64 and (t_pad % 64) == 0:
            taps = r_toks.reshape(t_pad // 64, 64, nv_l, dk, dv)[:, -1][stride - 1 :: stride]
        else:
            taps = jnp.zeros((0, nv_l, dk, dv), f32)
        return core, rec_f, taps
    gdn_cfg = _make_vtt_cfg(Dtypes, GDNConfig, GDNMode, AttentionMode.GDN, dt_c, f32, 4, chunk_sz, nk_l, nv_l, dk, dv)

    def _chunk_step(rec: Any, xs_c: Any) -> Tuple[Any, Any]:
        qi, ki, vi, gi, bi, val_i, st_i = xs_c
        def _fast(r: Any) -> Tuple[Any, Any]:
            o_hcv, r_out = chunked_gdn_per_seq(qi.swapaxes(0, 1), ki.swapaxes(0, 1), vi.swapaxes(0, 1), gi[None], bi[None], jnp.where(st_i[0], zero_rec, r), gdn_cfg)
            o_c = o_hcv.swapaxes(0, 1)
            return r_out, ((o_c, r_out) if stride is not None else o_c)
        def _skip(rr: Any) -> Tuple[Any, Any]:
            o_z = jnp.zeros((chunk_sz, nv_l, dv), f32)
            return rr, ((o_z, rr) if stride is not None else o_z)
        def _tok(rr: Any) -> Tuple[Any, Any]:
            if stride is None:
                return _tok_scan(rr, xs_c)
            rf_c, (o_c, _) = _tok_scan(rr, xs_c, keep_rec=True)
            return rf_c, (o_c, rf_c)
        return lax.cond((~jnp.any(st_i[1:])) & jnp.all(val_i), _fast, lambda r: lax.cond(~jnp.any(val_i), _skip, _tok, r), rec)

    if stride is None:
        rec_f, core_chunks = lax.scan(_chunk_step, rec0, tuple(a.reshape(t_pad // chunk_sz, chunk_sz, *a.shape[1:]) for a in seqs_all))
        return core_chunks.reshape(t_pad, nv_l, dv), rec_f
    rec_f, (core_chunks, r_chunks) = lax.scan(_chunk_step, rec0, tuple(a.reshape(t_pad // chunk_sz, chunk_sz, *a.shape[1:]) for a in seqs_all))
    return core_chunks.reshape(t_pad, nv_l, dv), rec_f, r_chunks[stride - 1 :: stride]


def gdn_v3_prefill_fused(
    jnp: Any, qkv_raw: Any, a_raw: Any, b_raw: Any, cw_cat: Any, a_log: Any, dt_bias: Any, valid: Any, starts: Any, *,
    nk: int, nv: int, dk: int, dv: int, ker: int,
    init_conv: Any = None, init_rec: Any = None, has_init: Any = None,
) -> Optional[Tuple[Any, Any, Any]]:
    """Single-kernel ``fused_conv1d_gdn`` for un-CP-sharded cold prefill on TPU.

    ``conv_init``/``rec_init`` continuation state lives in ``vectorized_conv1d_silu(..., init_st=..., has_init=...)``
    and ``gdn_chunked_pallas_prefill(..., init_rec=..., has_init=...)``; returns ``None`` when ``init_conv`` or
    ``init_rec`` is provided so callers route cleanly to that path without static graph branching on ``has_init``.
    """
    del has_init
    if init_conv is not None or init_rec is not None:
        return None
    import jax
    if str(jax.default_backend()) != "tpu": return None
    _ensure_strenum_for_py310()
    from rtp_llm.tpu.worker.kernels.kda.mega.conv import config as v3_cfg, fused_conv1d_gdn
    try: lanes = int(v3_cfg.pltpu.get_tpu_info().num_lanes)
    except Exception: return None
    t_loc, conv_dim, f32, i32 = int(qkv_raw.shape[0]), int(qkv_raw.shape[1]), jnp.float32, jnp.int32
    if int(dk) < lanes or int(dv) < lanes or int(dk) % lanes or int(dv) % lanes or t_loc < 1 or int(starts.shape[0]) != t_loc:
        return None
    max_seqs = min(t_loc, 128)
    is_st = valid & (starts | (jnp.arange(t_loc, dtype=i32) == 0))
    n_seqs = jnp.sum(is_st.astype(i32), dtype=i32)
    counts = jnp.bincount(jnp.where(valid, jnp.cumsum(is_st.astype(i32)) - 1, max_seqs), length=max_seqs + 1)[:max_seqs]
    qsl, sidx = jnp.concatenate([jnp.zeros((1,), i32), jnp.cumsum(counts, dtype=i32)]), jnp.where(jnp.arange(max_seqs, dtype=i32) == jnp.maximum(n_seqs - 1, i32(0)), i32(1), i32(0))
    tri_blk = max(2, min(16, 16 // ((nv + 7) // 8)))
    tile = max(tri_blk, (64 // tri_blk) * tri_blk)
    pad_r = (max(tile, ((t_loc + tri_blk - 1) // tri_blk) * tri_blk) - t_loc) if (t_loc < tile or t_loc % tri_blk) else 0
    pad_f = lambda x: jnp.pad(jnp.asarray(x, f32), ((0, pad_r), (0, 0))) if pad_r else jnp.asarray(x, f32)
    (c_out, r_out), core = fused_conv1d_gdn(
        pad_f(qkv_raw), pad_f(b_raw), pad_f(a_raw), states=(jnp.zeros((2, max(0, ker - 1), conv_dim), f32), jnp.zeros((2, nv, dk, dv), f32)),
        conv_weight=jnp.asarray(cw_cat, f32).reshape(conv_dim, 1, int(ker)), conv_bias=None,
        a_log=jnp.minimum(jnp.asarray(a_log, f32).reshape(int(nv)), f32(30.0)), dt_bias=jnp.asarray(dt_bias, f32).reshape(int(nv)),
        query_start_loc=qsl, state_indices=sidx, distribution=jnp.array([0, n_seqs, n_seqs], i32), seq_lens=counts,
        n_kq=nk, n_v=nv, d_k=dk, d_v=dv, kernel_size=ker, attention_mode=v3_cfg.AttentionMode.GDN, batched_only=False, prefill_only=True,
    )
    has_any = n_seqs > 0
    return (core[:t_loc] if pad_r else core).reshape(t_loc, nv, dv), jnp.where(has_any, c_out[1].T, jnp.zeros((conv_dim, max(0, ker - 1)), f32)), jnp.where(has_any, r_out[1], jnp.zeros((nv, dk, dv), f32))


def _compose_ab(lax: Any, jnp: Any, left: Tuple[Any, Any], right: Tuple[Any, Any]) -> Tuple[Any, Any]:
    dn = (((2,), (1,)), ((0,), (0,)))
    return lax.dot_general(right[0], left[0], dn, preferred_element_type=jnp.float32), lax.dot_general(right[0], left[1], dn, preferred_element_type=jnp.float32) + right[1]


def _incoming_state_ppermute(lax: Any, jnp: Any, a_loc: Any, b_loc: Any, h_init: Any, cp_axis: str, cp_size: int) -> Any:
    idx, a_run, b_run, step = lax.axis_index(cp_axis), a_loc, b_loc, 1
    while step < cp_size:
        fwd = [(i, i + step) for i in range(cp_size - step)]
        a_cmp, b_cmp = _compose_ab(lax, jnp, (lax.ppermute(a_run, cp_axis, fwd), lax.ppermute(b_run, cp_axis, fwd)), (a_run, b_run))
        live = idx >= step
        a_run, b_run, step = jnp.where(live, a_cmp, a_run), jnp.where(live, b_cmp, b_run), step * 2
    shift1 = [(i, i + 1) for i in range(cp_size - 1)]
    return jnp.where(idx == 0, h_init, lax.dot_general(lax.ppermute(a_run, cp_axis, shift1), h_init, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32) + lax.ppermute(b_run, cp_axis, shift1))


def cp_gdn_forward(
    jnp: Any, lax: Any, q_kq: Any, k_kq: Any, v_h: Any, a_h: Any, b_h: Any, a_log: Any, dt_bias: Any,
    valid: Any, starts: Any, seq_ids: Any, *, dk: int, dv: int, cp_axis: str = "cp", cp_size: int = 1,
    init_rec: Any = None, has_init: Any = None, tap_stride_chunks: Optional[int] = None,
) -> Any:
    """Condition-free token-sharded CP-GDN with intra-chunk resets & Hillis-Steele carry.

    When ``has_init is not None``, masks ``init_rec`` in-device via ``jnp.bool_(has_init)`` so
    callers can pass a pre-allocated buffer without static graph branching.
    When ``tap_stride_chunks is None``, returns ``(output, rec_final)``.
    When ``tap_stride_chunks`` is an int >= 1, returns ``(output, rec_final, taps)`` where
    ``taps`` has shape ``(nt // tap_stride_chunks, nv, dk, dv)`` in ``float32``.
    """
    stride = None if tap_stride_chunks is None else int(tap_stride_chunks)
    if stride is not None and stride < 1:
        raise ValueError(f"tap_stride_chunks must be >= 1, got {tap_stride_chunks!r}")
    import jax
    f32, i32 = jnp.float32, jnp.int32
    t_loc, nk, nv = int(q_kq.shape[0]), int(q_kq.shape[1]), int(v_h.shape[1])
    rep, act_dt = nv // nk, (jnp.bfloat16 if v_h.dtype == jnp.bfloat16 else f32)
    q_hat, k_hat, v_in, gl_all, beta_all = _prep_gdn_inputs(jnp, lax, q_kq, k_kq, v_h, a_h, b_h, a_log, dt_bias, valid, dk=dk, dt_c=act_dt)
    chunk_sz = next((c for c in (64, 32, 16, 8, 4, 2) if t_loc >= c and (t_loc % c) == 0), max(1, t_loc))
    nt = t_loc // chunk_sz
    qc, kc, vc = q_hat.reshape(nt, chunk_sz, nk, dk).swapaxes(1, 2), k_hat.reshape(nt, chunk_sz, nk, dk).swapaxes(1, 2), v_in.reshape(nt, chunk_sz, nv, dv).swapaxes(1, 2)
    gl_c, bt_c = gl_all.reshape(nt, chunk_sz, nv).swapaxes(1, 2), beta_all.reshape(nt, chunk_sz, nv).swapaxes(1, 2)
    val_c, st_c, seq_c = valid.reshape(nt, chunk_sz), (starts & valid).reshape(nt, chunk_sz), seq_ids.reshape(nt, chunk_sz)
    seq_diff = jnp.concatenate([jnp.zeros((nt, 1), jnp.bool_), val_c[:, :-1] & (seq_c[:, 1:] != seq_c[:, :-1])], axis=-1)
    seg_loc = jnp.cumsum((st_c | (val_c & seq_diff)).astype(i32), axis=-1)
    tot_res, g_cum = seg_loc[:, -1:], jnp.cumsum(gl_c, axis=-1)
    g_map = jnp.exp(jnp.minimum(g_cum[:, :, :, None] - g_cum[:, :, None, :], f32(0.0)))
    g_fwd = jnp.where((val_c & val_c[:, :1] & (seg_loc == 0))[:, None, :], jnp.exp(jnp.minimum(g_cum, f32(0.0))), f32(0.0))
    g_bwd = jnp.where((val_c & (seg_loc == tot_res))[:, None, :], jnp.exp(jnp.minimum(g_cum[:, :, -1:] - g_cum, f32(0.0))), f32(0.0))
    exp_gl = jnp.where(tot_res == 0, jnp.exp(jnp.minimum(g_cum[:, :, -1], f32(0.0))), f32(0.0))
    iota = jnp.arange(chunk_sz, dtype=i32)
    same_seg = (seg_loc[:, :, None] == seg_loc[:, None, :]) & val_c[:, :, None] & val_c[:, None, :]
    s_lower, lower = (iota[:, None] > iota[None, :])[None] & same_seg, (iota[:, None] >= iota[None, :])[None] & same_seg
    kk_kq, qk_kq = lax.dot_general(kc, kc, (((3,), (3,)), ((0, 1), (0, 1))), preferred_element_type=f32), lax.dot_general(qc, kc, (((3,), (3,)), ((0, 1), (0, 1))), preferred_element_type=f32)
    t_mat = jnp.where(iota[:, None] == iota[None, :], f32(1.0), jnp.where(s_lower[:, None], jnp.repeat(kk_kq, rep, axis=1) * bt_c[:, :, :, None] * g_map, f32(0.0)))
    t_inv = invert_lower_tri_batched(jnp, lax, t_mat.reshape(nt * nv, chunk_sz, chunk_sz), out_dtype=act_dt).reshape(nt, nv, chunk_sz, chunk_sz)
    k_rep, q_rep, dn_cc = jnp.repeat(kc, rep, axis=1), jnp.repeat(qc, rep, axis=1), (((3,), (2,)), ((0, 1), (0, 1)))
    u = lax.dot_general(t_inv, (vc * bt_c[:, :, :, None].astype(vc.dtype)).astype(act_dt), dn_cc, preferred_element_type=f32).astype(act_dt)
    w = lax.dot_general(t_inv, (k_rep * (bt_c * g_fwd)[:, :, :, None].astype(k_rep.dtype)).astype(act_dt), dn_cc, preferred_element_type=f32).astype(act_dt)
    q_g, k_bwd = (q_rep * g_fwd[:, :, :, None].astype(q_rep.dtype)).astype(act_dt), (k_rep * g_bwd[:, :, :, None].astype(k_rep.dtype)).astype(act_dt)
    out_qk = jnp.where(lower[:, None], jnp.repeat(qk_kq, rep, axis=1) * g_map, f32(0.0)).astype(act_dt)
    zero_rec = jnp.zeros((nv, dk, dv), f32)
    rec0_raw = zero_rec if init_rec is None else jnp.asarray(init_rec, f32)
    rec0 = rec0_raw if has_init is None else jnp.where(jnp.asarray(has_init, jnp.bool_), rec0_raw, zero_rec)
    if cp_size > 1:
        eye_k, dn_kv = jnp.eye(dk, dtype=f32), (((2,), (2,)), ((0, 1), (0, 1)))
        a_chunks, ku_all = exp_gl[:, :, None, None] * eye_k[None, None] - lax.dot_general(k_bwd, w, dn_kv, preferred_element_type=f32), lax.dot_general(k_bwd, u, dn_kv, preferred_element_type=f32)
        if nt == 1: a_loc, b_loc = a_chunks[0], ku_all[0]
        else: (a_loc, b_loc), _ = lax.scan(lambda c, p: (_compose_ab(lax, jnp, c, p), None), (jnp.broadcast_to(eye_k, (nv, dk, dk)), jnp.zeros((nv, dk, dv), f32)), (a_chunks, ku_all))
        h_in = _incoming_state_ppermute(lax, jnp, a_loc, b_loc, rec0, cp_axis, cp_size)
    else:
        h_in = rec0
    taps = None
    if str(jax.default_backend()) == "tpu" and chunk_sz == 64 and (dk % 128) == 0 and (dv % 128) == 0 and act_dt == jnp.bfloat16:
        if stride is None:
            vn_out, oi_out, rec_final = interchunk_pallas(w, u, k_bwd, q_g, exp_gl, jnp.zeros((nt,), i32), h_in)
        else:
            vn_out, oi_out, rec_final, taps = interchunk_pallas(w, u, k_bwd, q_g, exp_gl, jnp.zeros((nt,), i32), h_in, tap_stride_chunks=stride)
    else:
        def _replay(h_cur: Any, ch: Any) -> Tuple[Any, Any]:
            wc, uc, kbc, qgc, egc = ch
            hb = h_cur.astype(act_dt)
            oi = lax.dot_general(qgc, hb, (((2,), (1,)), ((0,), (0,))), preferred_element_type=f32)
            vn = (uc.astype(f32) - lax.dot_general(wc, hb, (((2,), (1,)), ((0,), (0,))), preferred_element_type=f32)).astype(act_dt)
            h_next = h_cur * egc[:, None, None] + lax.dot_general(kbc, vn, (((1,), (1,)), ((0,), (0,))), preferred_element_type=f32)
            return h_next, ((vn, oi, h_next) if stride is not None else (vn, oi))
        if stride is None:
            rec_final, (vn_out, oi_out) = lax.scan(_replay, h_in, (w, u, k_bwd, q_g, exp_gl))
        else:
            rec_final, (vn_out, oi_out, h_chunks) = lax.scan(_replay, h_in, (w, u, k_bwd, q_g, exp_gl))
            taps = h_chunks[stride - 1 :: stride]
    out = (oi_out.astype(f32) + lax.dot_general(out_qk, vn_out.astype(act_dt), dn_cc, preferred_element_type=f32)).swapaxes(1, 2).reshape(t_loc, nv, dv)
    return (out, rec_final) if stride is None else (out, rec_final, taps)


def gdn_chunked_pallas_prefill(
    jnp: Any, lax: Any, q_kq: Any, k_kq: Any, v_h: Any, a_h: Any, b_h: Any, a_log: Any, dt_bias: Any,
    valid: Any, starts: Any, *, dk: int, dv: int, init_rec: Any = None, has_init: Any = None,
    tap_stride_chunks: Optional[int] = None,
) -> Any:
    """Parallel Stage-1 + VMEM Pallas Stage-2 scalar GDN prefill with scan fallback."""
    import jax
    if str(jax.default_backend()) != "tpu" or (int(q_kq.shape[0]) % 64) != 0 or (dk % 128) != 0 or (dv % 128) != 0:
        return gdn_chunked_scan_fast(
            jnp, lax, q_kq, k_kq, v_h, a_h, b_h, a_log, dt_bias, valid, starts,
            dk=dk, dv=dv, init_rec=init_rec, has_init=has_init, tap_stride_chunks=tap_stride_chunks,
        )
    return cp_gdn_forward(
        jnp, lax, q_kq, k_kq, v_h, a_h, b_h, a_log, dt_bias, valid, starts,
        jnp.cumsum((starts & valid).astype(jnp.int32)), dk=dk, dv=dv, cp_axis="cp", cp_size=1,
        init_rec=init_rec, has_init=has_init, tap_stride_chunks=tap_stride_chunks,
    )


def segments_fit_mega_tile(cu_q: Any, total_tokens: int, chunk_size: int = 64) -> bool:
    """Return True iff every ``chunk_size``-token tile overlaps at most 2 sequences."""
    if total_tokens <= 0 or total_tokens % chunk_size != 0: return False
    counts = [0] * (total_tokens // chunk_size)
    for i in range(len(cu_q) - 1):
        lo, hi = max(0, int(cu_q[i])), min(total_tokens, int(cu_q[i + 1]))
        for c in range(lo // chunk_size, (hi - 1) // chunk_size + 1) if hi > lo else ():
            counts[c] += 1
            if counts[c] > 2: return False
    return True


def _prep_kda_inputs(q_c: Any, k_c: Any, v_c: Any, f_c: Any, b_c: Any, tok_valid: Any, a_log: Any, dt_bias: Any, *, head_dim: int, out_dtype: Any, clip_a: bool, jnp: Any, lax: Any) -> Tuple[Any, Any, Any, Any, Any, Any]:
    f32, heads_l, vm3, z0 = jnp.float32, int(a_log.shape[0]), tok_valid[:, None, None], jnp.zeros((), dtype=out_dtype)
    q_hat, k_hat = _l2_qk(jnp, lax, q_c.astype(f32), k_c.astype(f32), head_dim)
    q_hat, k_hat, v_in = jnp.where(vm3, q_hat.astype(out_dtype), z0), jnp.where(vm3, k_hat.astype(out_dtype), z0), jnp.where(vm3, v_c.astype(out_dtype), z0)
    a_val = jnp.minimum(a_log.astype(f32).reshape(heads_l), f32(A_LOG_CLIP_MAX)) if clip_a else a_log.astype(f32).reshape(heads_l)
    gl_all = jnp.where(vm3, -jnp.exp(a_val)[None, :, None] * _softplus(jnp, f_c.astype(f32) + dt_bias.astype(f32).reshape(1, heads_l, head_dim)), f32(0.0))
    return q_hat, k_hat, v_in, gl_all, jnp.where(tok_valid[:, None], _sig(jnp, b_c.astype(f32)), f32(0.0)), jnp.zeros((heads_l, head_dim, head_dim), dtype=f32)


def _tok_scan_kda(carry0: Any, seqs: Any, h_zero: Any, out_dtype: Any, heads_l: int, head_dim: int, jnp: Any, lax: Any) -> Any:
    f32 = jnp.float32
    def _step(carry: Any, xs: Any) -> Any:
        h_cur, pool_cur = carry
        q_t, k_t, v_t, g_t, bt_t, sl_t, has_sl, first_t, last_t, val_t = xs
        h_in = lax.cond(first_t & val_t, lambda _: jnp.where(has_sl, pool_cur[sl_t], h_zero), lambda hc: hc, h_cur)
        h_dec = h_in * jnp.exp(g_t)[:, :, None]
        delta = bt_t[:, None] * (v_t.astype(f32) - jnp.einsum("hk,hkv->hv", k_t.astype(f32), h_dec))
        h_next = jnp.where(val_t, h_dec + k_t.astype(f32)[:, :, None] * delta[:, None, :], h_cur)
        o_t = jnp.where(val_t, jnp.einsum("hk,hkv->hv", q_t.astype(f32), h_next), jnp.zeros((heads_l, head_dim), f32))
        return (h_next, lax.cond(val_t & last_t & has_sl, lambda p: p.at[sl_t].set(h_next), lambda p: p, pool_cur)), o_t.astype(out_dtype)
    return lax.scan(_step, carry0, seqs)


def _stage1_kda_intra(q_hat: Any, k_hat: Any, v_in: Any, gl_all: Any, beta_all: Any, *, heads_l: int, head_dim: int, jnp: Any, lax: Any) -> Tuple[Any, ...]:
    f32, bf16, c_sz, bc = jnp.float32, jnp.bfloat16, 64, 8
    n_blk, nt, to_ch = c_sz // bc, int(q_hat.shape[0]) // c_sz, (lambda x: x.reshape(int(q_hat.shape[0]) // c_sz, c_sz, *x.shape[1:]).transpose(0, 2, 1, 3))
    qc_f, kc_f, vc, gc, bc_arr = to_ch(q_hat).astype(f32), to_ch(k_hat).astype(f32), to_ch(v_in), jnp.cumsum(to_ch(gl_all), axis=2), to_ch(beta_all[..., None])
    pairs = [(b_i * bc + i, b_i * bc + j) for b_i in range(n_blk) for i in range(bc) for j in range(i)]
    ii, jj, d_idx = jnp.array([p[0] for p in pairs], jnp.int32), jnp.array([p[1] for p in pairs], jnp.int32), jnp.arange(c_sz, dtype=jnp.int32)
    kc_j_dec = kc_f[:, :, jj, :] * jnp.exp(jnp.minimum(gc[:, :, ii, :] - gc[:, :, jj, :], f32(0.0)))
    aqk_mat = jnp.zeros((nt, heads_l, c_sz, c_sz), f32).at[:, :, d_idx, d_idx].set(jnp.sum(qc_f * kc_f, axis=-1)).at[:, :, ii, jj].set(jnp.sum(qc_f[:, :, ii, :] * kc_j_dec, axis=-1))
    akk_mat = jnp.zeros((nt, heads_l, c_sz, c_sz), f32).at[:, :, ii, jj].set(jnp.sum((kc_f[:, :, ii, :] * bc_arr[:, :, ii, :]) * kc_j_dec, axis=-1))
    qs, ks_a, gs, bs_a = qc_f.reshape(nt, heads_l, n_blk, bc, head_dim), kc_f.reshape(nt, heads_l, n_blk, bc, head_dim), gc.reshape(nt, heads_l, n_blk, bc, head_dim), bc_arr.reshape(nt, heads_l, n_blk, bc, 1)
    aqk_rows, akk_rows = [], []
    for r_b in range(n_blk):
        s0, s1 = r_b * bc, (r_b + 1) * bc
        aqk_d, akk_d = aqk_mat[:, :, s0:s1, s0:s1], akk_mat[:, :, s0:s1, s0:s1]
        if r_b == 0:
            aqk_r, akk_r = aqk_d, akk_d
        else:
            gr, br = gs[:, :, r_b], bs_a[:, :, r_b]
            anc, dec_r = gr[:, :, :1, :], jnp.exp(jnp.minimum(gr - gr[:, :, :1, :], f32(0.0)))
            kp_f, gp_f = ks_a[:, :, :r_b].reshape(nt, heads_l, s0, head_dim), gs[:, :, :r_b].reshape(nt, heads_l, s0, head_dim)
            merged = lax.dot_general(
                jnp.concatenate([(qs[:, :, r_b] * dec_r).astype(bf16), (ks_a[:, :, r_b] * br * dec_r).astype(bf16)], axis=2),
                (kp_f * jnp.exp(jnp.minimum(anc - gp_f, f32(0.0)))).astype(bf16), (((3,), (3,)), ((0, 1), (0, 1))), preferred_element_type=f32,
            )
            aqk_r, akk_r = jnp.concatenate([merged[:, :, :bc], aqk_d], axis=3), jnp.concatenate([merged[:, :, bc:], akk_d], axis=3)
        if (pad_r := c_sz - s1) > 0:
            aqk_r, akk_r = jnp.pad(aqk_r, ((0, 0), (0, 0), (0, 0), (0, pad_r))), jnp.pad(akk_r, ((0, 0), (0, 0), (0, 0), (0, pad_r)))
        aqk_rows.append(aqk_r)
        akk_rows.append(akk_r)
    aqk, l_mat, idx64 = jnp.concatenate(aqk_rows, axis=2), jnp.concatenate(akk_rows, axis=2), d_idx // 8
    l_diag, eye64 = l_mat * (idx64[:, None] == idx64[None, :])[None, None].astype(f32), jnp.eye(c_sz, dtype=f32)[None, None]
    mm = lambda a, b: lax.dot_general(a.astype(bf16), b.astype(bf16), (((3,), (2,)), ((0, 1), (0, 1))), preferred_element_type=f32)
    p_mat, mk = eye64 - l_diag, -l_diag
    for _ in range(2):
        mk = mm(mk, mk)
        p_mat = mm(p_mat, eye64 + mk)
    pf = mm(p_mat, jnp.concatenate([l_mat - l_diag, vc.astype(f32) * bc_arr, kc_f * jnp.exp(gc) * bc_arr], axis=3))
    hm = -pf[:, :, :, :c_sz]
    h2 = mm(hm, hm)
    uw, g_last = mm(mm(mm(eye64 + hm, eye64 + h2), eye64 + mm(h2, h2)), pf[:, :, :, c_sz:]), gc[:, :, c_sz - 1, :]
    return aqk.astype(bf16), uw[:, :, :, :head_dim].astype(bf16), uw[:, :, :, head_dim:].astype(bf16), (kc_f * jnp.exp(g_last[:, :, None, :] - gc)).astype(bf16), jnp.exp(g_last), (qc_f * jnp.exp(gc)).astype(bf16)


def _pallas_kda_stage23(w: Any, u: Any, kg: Any, exp_gl: Any, q_eg: Any, h0: Any) -> Tuple[Any, Any, Any]:
    import jax, jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    nt, heads_l, c_sz, k_dim = w.shape
    v_dim, f32, bf16 = int(u.shape[-1]), jnp.float32, jnp.bfloat16

    def _kernel(w_r, u_r, kg_r, qeg_r, gl_r, h0_r, vn_r, oi_r, hf_r, h_b, sem):
        hi, ci = pl.program_id(0), pl.program_id(1)
        @pl.when(ci == 0)
        def _load(): _dma_copy(pltpu, h0_r.at[hi], h_b, sem)
        ht = h_b[...]
        hb = ht.astype(bf16)
        vn = (u_r[0, 0].astype(f32) - lax.dot_general(w_r[0, 0], hb, (((1,), (1,)), ((), ())), preferred_element_type=f32)).astype(bf16)
        vn_r[0, 0] = vn
        oi_r[0, 0] = lax.dot_general(qeg_r[0, 0], hb, (((1,), (1,)), ((), ())), preferred_element_type=f32).astype(bf16)
        h_b[...] = ht * gl_r[0, 0, :1, :] + lax.dot_general(vn, kg_r[0, 0], (((0,), (0,)), ((), ())), preferred_element_type=f32)
        @pl.when(ci == nt - 1)
        def _store(): _dma_copy(pltpu, h_b, hf_r.at[hi], sem)

    bs = lambda sp: pl.BlockSpec((1, 1, *sp), lambda h, c: (c, h, 0, 0))
    vn_out, oi_out, hft_out = pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0, grid=(heads_l, nt),
            in_specs=[bs((c_sz, k_dim)), bs((c_sz, v_dim)), bs((c_sz, k_dim)), bs((c_sz, k_dim)), bs((8, k_dim)), pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=[bs((c_sz, v_dim)), bs((c_sz, v_dim)), pl.BlockSpec(memory_space=pltpu.HBM)],
            scratch_shapes=[pltpu.VMEM((v_dim, k_dim), f32), pltpu.SemaphoreType.DMA],
        ),
        out_shape=[jax.ShapeDtypeStruct((nt, heads_l, c_sz, v_dim), bf16), jax.ShapeDtypeStruct((nt, heads_l, c_sz, v_dim), bf16), pltpu.HBM(shape=(heads_l, v_dim, k_dim), dtype=f32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")), name="kda_cp_rec_fused23",
    )(w, u, kg, q_eg, jnp.broadcast_to(exp_gl[:, :, None, :], (nt, heads_l, 8, k_dim)), jnp.swapaxes(h0, 1, 2))
    return vn_out, oi_out, jnp.swapaxes(hft_out, 1, 2)


def kda_cp_pallas_mega(
    q_c: Any, k_c: Any, v_c: Any, f_raw: Any, b_raw: Any, seq_rec_h: Any, seq_slots: Any,
    tok_seq_idx: Any, tok_valid: Any, a_log: Any, dt_bias: Any, *, head_dim: int, out_dtype: Any, jnp: Any = None, lax: Any = None,
) -> Any:
    """Fast (8, 128)-aligned Pallas + BF16 MXU chunked KDA on Ulysses head-sharded tensors."""
    import jax as _jax_mod
    jnp, lax = _jnp_lax(jnp, lax)
    f32, bf16, t_pad, heads_l = jnp.float32, jnp.bfloat16, int(q_c.shape[0]), int(a_log.shape[0])
    q_hat, k_hat, v_in, gl_all, beta_all, h_zero = _prep_kda_inputs(q_c, k_c, v_c, f_raw, b_raw, tok_valid, a_log, dt_bias, head_dim=head_dim, out_dtype=bf16, clip_a=True, jnp=jnp, lax=lax)
    single_seq = tok_valid[0] & (~jnp.any((tok_seq_idx[1:] != tok_seq_idx[0]) & tok_valid[1:])) & (~jnp.any(tok_valid[1:] & (~tok_valid[:-1])))
    use_tpu_pallas = (str(_jax_mod.default_backend()) == "tpu") and (head_dim >= 128 and head_dim % 128 == 0)

    def _fast_single(_: Any) -> Any:
        s0 = tok_seq_idx[0]
        h0 = jnp.where(seq_slots[s0] > 0, seq_rec_h[s0].astype(f32), h_zero)
        aqk, u, w, kg, exp_gl, q_eg_all = _stage1_kda_intra(q_hat, k_hat, v_in, gl_all, beta_all, heads_l=heads_l, head_dim=head_dim, jnp=jnp, lax=lax)
        dn = (((3,), (2,)), ((0, 1), (0, 1)))
        if use_tpu_pallas:
            v_new, o_inter, h_fin = _pallas_kda_stage23(w, u, kg, exp_gl, q_eg_all, h0)
            o_c = o_inter.astype(f32) + lax.dot_general(aqk, v_new, dn, preferred_element_type=f32)
        else:
            def _step(h: Any, xs: Any) -> Any:
                wi, ui, kgi, egi = xs
                hb = h.astype(bf16)
                vn = (ui.astype(f32) - lax.dot_general(wi, hb, (((2,), (1,)), ((0,), (0,))), preferred_element_type=f32)).astype(bf16)
                return h * egi[:, :, None] + lax.dot_general(kgi, vn, (((1,), (1,)), ((0,), (0,))), preferred_element_type=f32), (hb, vn)
            h_fin, (h_snap, v_new) = lax.scan(_step, h0, (w, u, kg, exp_gl))
            o_c = lax.dot_general(q_eg_all, h_snap, dn, preferred_element_type=f32) + lax.dot_general(aqk, v_new, dn, preferred_element_type=f32)
        return o_c.astype(out_dtype).transpose(0, 2, 1, 3).reshape(t_pad, heads_l, head_dim), seq_rec_h.astype(f32).at[s0].set(h_fin)

    def _multi_seq(_: Any) -> Any:
        tok_first = tok_valid & jnp.concatenate([jnp.ones((1,), jnp.bool_), (~tok_valid[:-1]) | (tok_seq_idx[1:] != tok_seq_idx[:-1])])
        tok_last = tok_valid & jnp.concatenate([(~tok_valid[1:]) | (tok_seq_idx[1:] != tok_seq_idx[:-1]), jnp.ones((1,), jnp.bool_)])
        (_, rec_upd), o_out = _tok_scan_kda((h_zero, seq_rec_h.astype(f32)), (q_hat, k_hat, v_in, gl_all, beta_all, tok_seq_idx, seq_slots[tok_seq_idx] > 0, tok_first, tok_last, tok_valid), h_zero, out_dtype, heads_l, head_dim, jnp, lax)
        return o_out, rec_upd

    return lax.cond(single_seq, _fast_single, _multi_seq, None)


def kda_cp_vendor_mega(
    q_c: Any, k_c: Any, v_c: Any, f_raw: Any, b_raw: Any, seq_rec_h: Any, seq_slots: Any,
    tok_seq_idx: Any, tok_valid: Any, a_log: Any, dt_bias: Any, *, head_dim: int, out_dtype: Any, jnp: Any = None, lax: Any = None,
) -> Any:
    """Run vendored fused KDA mega-kernel (``_chunk_kda_fwd_native_segids``) on TPU."""
    del lax
    if jnp is None: import jax.numpy as jnp
    from rtp_llm.tpu.worker.kernels.kda.mega.kernel import _chunk_kda_fwd_native_segids
    f32, bf16, i32, hl = jnp.float32, jnp.bfloat16, jnp.int32, int(a_log.shape[0])
    a_v = jnp.minimum(a_log.astype(f32).reshape(hl), f32(A_LOG_CLIP_MAX))
    csp = f32(MEGA_GATE_DECAY_CAP) / jnp.exp(a_v)
    sp_i = jnp.where(csp > f32(SOFTPLUS_THRESHOLD), csp, jnp.log(jnp.expm1(csp)))
    g_in = jnp.minimum(f_raw.astype(f32), (sp_i[:, None] - dt_bias.astype(f32).reshape(hl, head_dim))[None]).astype(bf16)
    bt, seg = _sig(jnp, b_raw.astype(f32)).astype(bf16)[None], jnp.where(tok_valid, tok_seq_idx.astype(i32) + i32(1), i32(0))[None]
    h0 = jnp.where((seq_slots > 0)[:, None, None, None], seq_rec_h.astype(f32), f32(0.0))[None]
    mb = hl if hl <= 8 else next((m for m in (8, 16, 24, 32) if hl % m == 0), hl if hl <= 32 else None)
    use_bf = mb is not None
    q_in, k_in, v_in, g_arg = q_c.astype(bf16)[None], k_c.astype(bf16)[None], v_c.astype(bf16)[None], g_in[None]
    if not use_bf: q_in, k_in, v_in, g_arg = (t.transpose(2, 0, 1, 3) for t in (q_in, k_in, v_in, g_arg))
    oo, ht, *_ = _chunk_kda_fwd_native_segids(
        q=q_in, k=k_in, v=v_in, g=g_arg, beta=bt, segment_ids=seg, initial_state=h0, output_final_state=True,
        scale=float(head_dim) ** -0.5, chunk_size=64, store_h=False, store_v_new=False, disable_recompute=False,
        only_fwd=True, safe_gate=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, A_log=a_v,
        dt_bias=dt_bias.astype(f32).reshape(-1), lower_bound=None, mini_batch=mb, N_max=int(seq_slots.shape[0]),
        residual_chunk_layout=False, batch_first=use_bf,
    )
    return (oo[0] if use_bf else oo.transpose(1, 2, 0, 3)[0]).astype(out_dtype), jnp.where((seq_slots > 0)[:, None, None, None], ht[0], seq_rec_h.astype(f32))


def kda_cp_chunked_vtt(
    q_c: Any, k_c: Any, v_c: Any, f_c: Any, b_c: Any, rec_hkv: Any, tok_seq_idx: Any, tok_has_slot: Any,
    tok_first: Any, tok_last: Any, tok_valid: Any, a_log: Any, dt_bias: Any, *, head_dim: int, conv_k: int,
    compute_dt: Any, jnp: Any = None, lax: Any = None,
) -> Any:
    """VTT chunked KDA prefill with clean ``_tok_scan_kda`` fallback when ``tokamax`` is absent."""
    jnp, lax = _jnp_lax(jnp, lax)
    f32, t_pad, heads_l = jnp.float32, int(q_c.shape[0]), int(a_log.shape[0])
    q_hat, k_hat, v_in, gl_all, beta_all, h_zero = _prep_kda_inputs(q_c, k_c, v_c, f_c, b_c, tok_valid, a_log, dt_bias, head_dim=head_dim, out_dtype=compute_dt, clip_a=False, jnp=jnp, lax=lax)
    all_seqs = (q_hat, k_hat, v_in, gl_all, beta_all, tok_seq_idx, tok_has_slot, tok_first, tok_last, tok_valid)
    chunk_sz = 64 if (t_pad >= 64 and t_pad % 64 == 0) else (16 if (t_pad >= 16 and t_pad % 16 == 0) else 1)
    try:
        if chunk_sz == 1: raise ImportError
        chunked_kda_per_seq, AttentionMode, Dtypes, GDNConfig, GDNMode = _ensure_vtt("kda")
    except ImportError:
        (_, rec_upd), o_scan = _tok_scan_kda((h_zero, rec_hkv), all_seqs, h_zero, compute_dt, heads_l, head_dim, jnp, lax)
        return o_scan, rec_upd
    vtt_cfg = _make_vtt_cfg(Dtypes, GDNConfig, GDNMode, AttentionMode.KDA, compute_dt, f32, int(conv_k), chunk_sz, heads_l, heads_l, head_dim, head_dim)

    def _chunk_step(carry: Any, c_xs: Any) -> Any:
        q_i, k_i, v_i, gl_i, bt_i, sl_i, hsl_i, f_i, l_i, val_i = c_xs
        def _fast(c: Any) -> Any:
            h_cur, pool_cur = c
            h_in = lax.cond(f_i[0], lambda _: jnp.where(hsl_i[0], pool_cur[sl_i[0]], h_zero), lambda hc: hc, h_cur)
            o_hcv, h_new = chunked_kda_per_seq(q_i.swapaxes(0, 1), k_i.swapaxes(0, 1), v_i.swapaxes(0, 1), gl_i.swapaxes(0, 1), bt_i[None], h_in, vtt_cfg)
            return (h_new, lax.cond(l_i[-1] & hsl_i[-1], lambda p: p.at[sl_i[-1]].set(h_new), lambda p: p, pool_cur)), o_hcv.swapaxes(0, 1)
        return lax.cond((~jnp.any(f_i[1:])) & (~jnp.any(l_i[:-1])) & jnp.all(val_i), _fast, lambda c: lax.cond(~jnp.any(val_i), lambda cp: (cp, jnp.zeros((chunk_sz, heads_l, head_dim), compute_dt)), lambda cp: _tok_scan_kda(cp, c_xs, h_zero, compute_dt, heads_l, head_dim, jnp, lax), c), carry)

    (_, rec_upd), o_chunks = lax.scan(_chunk_step, (h_zero, rec_hkv), tuple(a.reshape(t_pad // chunk_sz, chunk_sz, *a.shape[1:]) for a in all_seqs))
    return o_chunks.reshape(t_pad, heads_l, head_dim), rec_upd


def kda_recurrent_decode_step(
    q_c: Any, k_c: Any, v_c: Any, f_raw: Any, beta_raw: Any, rec_h: Optional[Any], a_log: Any, dt_bias: Any, *,
    head_dim: Optional[int] = None, l2norm_eps: float = 1e-6, softplus_threshold: float = SOFTPLUS_THRESHOLD, jnp: Any = None, lax: Any = None,
) -> Tuple[Any, Any]:
    """Single-step batched KDA channelwise-decay decode recurrence returning ``(o, h_next)``."""
    jnp, lax = _jnp_lax(jnp, lax)
    f32, b_loc, heads = jnp.float32, int(q_c.shape[0]), int(q_c.shape[1])
    hd = int(q_c.shape[2]) if head_dim is None else int(head_dim)
    qf, kf, vf = jnp.asarray(q_c, f32), jnp.asarray(k_c, f32), jnp.asarray(v_c, f32)
    h_in = jnp.zeros((b_loc, heads, hd, hd), f32) if rec_h is None else jnp.asarray(rec_h, f32)
    gate_in = jnp.asarray(f_raw, f32).reshape(b_loc, heads, hd) + jnp.asarray(dt_bias, f32).reshape(1, heads, hd)
    decay = jnp.exp(-jnp.exp(jnp.minimum(jnp.asarray(a_log, f32).reshape(1, heads, 1), f32(A_LOG_CLIP_MAX))) * _softplus(jnp, gate_in, softplus_threshold))
    q_hat, k_hat = _l2_qk(jnp, lax, qf, kf, hd, l2norm_eps)
    h_dec = h_in * decay[:, :, :, None]
    delta = _sig(jnp, jnp.asarray(beta_raw, f32).reshape(b_loc, heads))[:, :, None] * (vf - jnp.einsum("bhk,bhkv->bhv", k_hat, h_dec))
    h_next = h_dec + k_hat[:, :, :, None] * delta[:, :, None, :]
    return jnp.einsum("bhk,bhkv->bhv", q_hat, h_next), h_next
