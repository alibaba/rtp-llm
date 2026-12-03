# -*- coding: utf-8 -*-
"""Qwen3.5 unified Ring-Q CP Paged Attention (no cold/hist fork, no unroll, lazy JAX)."""
from __future__ import annotations

from typing import Any, Tuple

from rtp_llm.tpu.worker.models.qwen35.cp_paged_attn import cp_paged_attn_local
from rtp_llm.tpu.worker.modules.attention import gqa_rpa as mod_rpa


def _scatter_kv_ring(
    k_rot: Any,
    v: Any,
    kv_loc: Any,
    p_init: Any,
    s_init: Any,
    v_init: Any,
    bt_loc: Any,
    cp_ax: str,
    cp_sz: int,
    cp_idx: Any,
    jnp: Any,
    lax: Any,
) -> Any:
    i32 = jnp.int32
    t_loc, nkv_l, hd = int(k_rot.shape[0]), int(k_rot.shape[1]), int(k_rot.shape[2])
    ppr, page_size, h_groups, kv_pack, aligned_hd = (int(d) for d in kv_loc.shape)
    total_slots = ppr * page_size
    perm = [(i, (i + 1) % int(cp_sz)) for i in range(int(cp_sz))]
    rank_start = cp_idx.astype(i32) * i32(ppr)
    rank_end = rank_start + i32(ppr)
    max_blk_idx = max(0, int(bt_loc.shape[1]) - 1)
    pad_h = h_groups * kv_pack - nkv_l * 2
    pad_d = aligned_hd - hd
    kv_flat0 = kv_loc.reshape(total_slots, h_groups, kv_pack, aligned_hd)

    def _step(_i: Any, carry: Tuple[Any, ...]) -> Tuple[Any, ...]:
        kc, vc, pc, sc, vc_m, kv_cur = carry
        merged = jnp.pad(
            jnp.concatenate([kc, vc], axis=-1).reshape(t_loc, nkv_l * 2, hd),
            ((0, 0), (0, pad_h), (0, pad_d)),
        ).reshape(t_loc, h_groups, kv_pack, aligned_hd)
        blk_t = jnp.clip(pc // i32(page_size), 0, max_blk_idx)
        off_t = jnp.clip(pc % i32(page_size), 0, max(0, page_size - 1))
        g_slot = bt_loc[sc, blk_t]
        ok = vc_m & (pc >= 0) & (g_slot >= rank_start) & (g_slot < rank_end)
        flat_slot = jnp.where(ok, (g_slot - rank_start) * i32(page_size) + off_t, i32(total_slots))
        kv_next = kv_cur.at[flat_slot].set(merged, mode="drop")
        nk, nv, np_, ns, nvm = lax.ppermute((kc, vc, pc, sc, vc_m), cp_ax, perm)
        return nk, nv, np_, ns, nvm, kv_next

    end_carry = lax.fori_loop(0, int(cp_sz), _step, (k_rot, v, p_init, s_init, v_init, kv_flat0))
    return end_carry[5].reshape(kv_loc.shape)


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
    jnp: Any,
    lax: Any,
) -> Tuple[Any, Any]:
    del owners
    import jax

    i32, f32 = jnp.int32, jnp.float32
    cp_idx = lax.axis_index(cp_ax).astype(i32)
    t_loc, nh_l, hd = int(q_rot.shape[0]), int(q_rot.shape[1]), int(q_rot.shape[2])
    nkv_l = int(k_rot.shape[1])
    cp_sz = max(1, int(t_bkt) // max(1, t_loc))
    n_seqs = int(bt_loc.shape[0])
    ppr, ps = int(kv_loc.shape[0]), int(kv_loc.shape[1])
    p_max = int(bt_loc.shape[1])

    g_loc = cp_idx * i32(t_loc) + jnp.arange(t_loc, dtype=i32)
    s_ar = jnp.arange(n_seqs, dtype=i32)[:, None]
    m_mat = (s_ar < i32(n_real)) & (g_loc[None, :] >= cu_q[:-1, None]) & (g_loc[None, :] < cu_q[1:, None])
    t_val_l = jnp.any(m_mat, axis=0)
    t_sid_l = jnp.argmax(m_mat, axis=0).astype(i32)
    t_off_l = jnp.where(t_val_l, g_loc - cu_q[t_sid_l], i32(0))
    p_init = seq_lens[t_sid_l] + t_off_l

    kv_n = _scatter_kv_ring(k_rot, v, kv_loc, p_init, t_sid_l, t_val_l, bt_loc, cp_ax, cp_sz, cp_idx, jnp, lax)

    kv_lens = jnp.where(jnp.arange(n_seqs, dtype=i32) < i32(n_real), seq_lens + (cu_q[1:] - cu_q[:-1]), i32(0))
    rank_start = cp_idx * i32(ppr)
    rank_end = rank_start + i32(ppr)
    n_live_pg = (kv_lens + i32(ps - 1)) // i32(ps)
    p_ar = jnp.arange(p_max, dtype=i32)[None, :]
    live_pg_per_seq = jnp.any((bt_loc >= rank_start) & (bt_loc < rank_end) & (p_ar < n_live_pg[:, None]), axis=1)
    perm = [(i, (i + 1) % cp_sz) for i in range(cp_sz)]

    def _ring_step(_step: Any, carry: Tuple[Any, ...]) -> Tuple[Any, ...]:
        qc, pc, sqc, vc, oa, la = carry
        active = jnp.any(vc & live_pg_per_seq[jnp.clip(sqc, 0, max(1, n_seqs) - 1)])

        def _do_local(_: Any) -> Tuple[Any, Any]:
            so, sl = cp_paged_attn_local(
                jax,
                jnp,
                lax,
                qc,
                pc,
                sqc,
                vc,
                kv_n,
                bt_loc,
                kv_lens,
                cp_idx,
                blocks_per_rank=ppr,
                nkv_l=nkv_l,
                sm_scale=sm_scale,
            )
            return mod_rpa.merge_attn_states_jax(oa, la, so, sl)

        no, nl = lax.cond(active, _do_local, lambda _: (oa, la), None)
        return lax.ppermute((qc, pc, sqc, vc, no, nl), cp_ax, perm)

    init_o = jnp.zeros((t_loc, nh_l, hd), f32)
    init_lse = jnp.full((t_loc, nh_l), -jnp.inf, f32)
    end_carry = lax.fori_loop(
        0,
        cp_sz,
        _ring_step,
        (q_rot.astype(kv_n.dtype), p_init, t_sid_l, t_val_l, init_o, init_lse),
    )
    out_o = jnp.where(t_val_l[:, None, None], end_carry[4].astype(q_rot.dtype), jnp.zeros_like(q_rot))
    return out_o, kv_n
