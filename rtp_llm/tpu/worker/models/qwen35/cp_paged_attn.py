# -*- coding: utf-8 -*-
"""Qwen3.5 Ring-Q local paged GQA attention: TPU double-buffered VMEM Pallas kernel + pure-JAX fallback."""
from __future__ import annotations

from typing import Any, Tuple

_NEG = -1e9


def _cdiv(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _align_to(x: int, a: int) -> int:
    return _cdiv(x, a) * int(a)


def _pad_leading(jnp: Any, arr: Any, pad: int, cv: Any = 0) -> Any:
    if pad <= 0:
        return arr
    return jnp.pad(arr, ((0, pad),) + ((0, 0),) * (arr.ndim - 1), constant_values=cv)


def _build_local_dense_page_schedule(
    jnp: Any,
    pos_q: Any,
    seq_q: Any,
    val_q: Any,
    page_table: Any,
    kv_lens: Any,
    *,
    rank_i32: Any,
    blocks_per_rank: int,
    ps: int,
    bq: int,
    align_hit_128: bool,
) -> Tuple[Any, Any, Any]:
    i32 = jnp.int32
    s_max, p_max = int(page_table.shape[0]), int(page_table.shape[1])
    t_pad_q = int(pos_q.shape[0])
    n_qb, n_pages_flat = t_pad_q // int(bq), s_max * p_max
    rank_start = rank_i32.astype(i32) * i32(blocks_per_rank)
    rank_end = rank_start + i32(blocks_per_rank)
    pt_flat = page_table.reshape(-1).astype(i32)
    s_of_pg = jnp.repeat(jnp.arange(s_max, dtype=i32), p_max)
    ord_of_pg = jnp.tile(jnp.arange(p_max, dtype=i32), s_max)
    n_live_pg = (kv_lens.astype(i32) + i32(ps - 1)) // i32(ps)
    is_local = (pt_flat >= rank_start) & (pt_flat < rank_end) & (ord_of_pg < n_live_pg[s_of_pg])
    loc_pg_all = jnp.where(is_local, pt_flat - rank_start, i32(0))

    pos_qb = pos_q.reshape(n_qb, int(bq))
    seq_qb = seq_q.reshape(n_qb, int(bq))
    val_qb = val_q.reshape(n_qb, int(bq))
    s_ar = jnp.arange(s_max, dtype=i32)[None, :, None]
    in_s = val_qb[:, None, :] & (seq_qb[:, None, :] == s_ar)
    has_s = jnp.any(in_s, axis=2)
    max_pos_s = jnp.max(jnp.where(in_s, pos_qb[:, None, :], i32(-1)), axis=2)
    ord_ar = jnp.arange(p_max, dtype=i32)[None, None, :]
    causal_hit = (has_s[:, :, None] & ((ord_ar * i32(ps)) <= max_pos_s[:, :, None])).reshape(n_qb, n_pages_flat)

    hit_local = causal_hit & is_local[None, :]
    hit_counts = jnp.sum(hit_local.astype(i32), axis=1)
    max_hit_al = _align_to(n_pages_flat, 128) if align_hit_128 else max(1, n_pages_flat)
    idx = jnp.cumsum(hit_local.astype(i32), axis=1) - i32(1)
    dst = jnp.where(hit_local, idx, i32(max_hit_al))
    q_idx_ar = jnp.arange(n_qb, dtype=i32)[:, None]
    hit_flat = jnp.zeros((n_qb, max_hit_al + 1), i32).at[q_idx_ar, dst].set(
        jnp.arange(n_pages_flat, dtype=i32)[None, :], mode="drop"
    )[:, :max_hit_al]
    hit_loc = jnp.zeros((n_qb, max_hit_al + 1), i32).at[q_idx_ar, dst].set(
        loc_pg_all[None, :], mode="drop"
    )[:, :max_hit_al]
    return hit_flat, hit_loc, hit_counts


def _paged_attn_pallas(
    jax: Any,
    jnp: Any,
    lax: Any,
    q_cur: Any,
    pos_cur: Any,
    seq_cur: Any,
    val_cur: Any,
    kv_loc: Any,
    page_table: Any,
    kv_lens: Any,
    rank_i32: Any,
    *,
    blocks_per_rank: int,
    nkv_l: int,
    sm_scale: float,
    interpret: bool = False,
) -> Tuple[Any, Any]:
    import inspect
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    t_loc, nh_l, hd = (int(x) for x in q_cur.shape)
    ppr, ps, h_g, kv_pack, da = (int(x) for x in kv_loc.shape)
    p_max = int(page_table.shape[1])
    rep_loc = nh_l // max(1, int(nkv_l))
    bq = 128
    t_pad_q = _align_to(t_loc, bq)
    q_pad = t_pad_q - t_loc
    q_in = _pad_leading(jnp, q_cur.astype(jnp.bfloat16), q_pad)
    q_gqa = q_in.reshape(t_pad_q, int(nkv_l), rep_loc, hd).transpose(1, 2, 0, 3)
    pos_pad = _pad_leading(jnp, pos_cur.astype(jnp.int32), q_pad)
    seq_pad = _pad_leading(jnp, seq_cur.astype(jnp.int32), q_pad)
    val_pad = _pad_leading(jnp, val_cur.astype(jnp.bool_), q_pad, False)
    qm_all = jnp.stack(
        [lax.broadcast_in_dim(v.astype(jnp.int32), (t_pad_q, 128), (0,)) for v in (pos_pad, seq_pad, val_pad)],
        axis=0,
    )
    hit_flat, hit_loc, hit_counts = _build_local_dense_page_schedule(
        jnp,
        pos_pad,
        seq_pad,
        val_pad,
        page_table,
        kv_lens,
        rank_i32=rank_i32,
        blocks_per_rank=blocks_per_rank,
        ps=ps,
        bq=bq,
        align_hit_128=True,
    )
    n_qb, max_hit_al = t_pad_q // bq, int(hit_flat.shape[1])
    n_hit_chunks = max_hit_al // 128
    hit_flat_3d = hit_flat.reshape(n_qb, n_hit_chunks, 128)
    hit_loc_3d = hit_loc.reshape(n_qb, n_hit_chunks, 128)
    kv_flat = kv_loc.reshape(ppr, ps * h_g * kv_pack, da)
    rep_pt = ps // 128

    def _kernel(
        hit_cnt_ref,
        kv_lens_ref,
        q_ref,
        qm_ref,
        hit_flat_ref,
        hit_loc_ref,
        kv_hbm_ref,
        out_o_ref,
        out_lse_ref,
        kv_x2_ref,
        o_acc_ref,
        m_acc_ref,
        l_acc_ref,
        hit_flat_smem,
        hit_loc_smem,
        sems,
    ) -> None:
        qi = pl.program_id(0)
        n_steps = hit_cnt_ref[qi]
        f32, bf16 = jnp.float32, jnp.bfloat16
        o_acc_ref[...] = jnp.zeros((int(nkv_l), rep_loc, bq, hd), f32)
        m_acc_ref[...] = jnp.full((int(nkv_l), rep_loc, bq, 128), f32(-1e30), f32)
        l_acc_ref[...] = jnp.zeros((int(nkv_l), rep_loc, bq, 128), f32)

        qp = qm_ref[0] if rep_pt == 1 else jnp.tile(qm_ref[0], (1, rep_pt))
        qs = qm_ref[1] if rep_pt == 1 else jnp.tile(qm_ref[1], (1, rep_pt))
        qv = (qm_ref[2] if rep_pt == 1 else jnp.tile(qm_ref[2], (1, rep_pt))) != 0
        q_vmem = q_ref[...]
        lane_iota = lax.broadcasted_iota(jnp.int32, (bq, ps), 1)
        pt_iota = lax.broadcasted_iota(jnp.int32, (ps, hd), 0)
        stride = h_g * kv_pack
        row_i = lax.broadcasted_iota(jnp.int32, (128, 128 * stride), 0)
        col_j = lax.broadcasted_iota(jnp.int32, (128, 128 * stride), 1)
        kv_sels = [
            (
                (col_j == (row_i * jnp.int32(stride) + jnp.int32(2 * kh))).astype(bf16),
                (col_j == (row_i * jnp.int32(stride) + jnp.int32(2 * kh + 1))).astype(bf16),
            )
            for kh in range(int(nkv_l))
        ]

        @pl.when(n_steps > 0)
        def _attend_pages() -> None:
            cp_hf0 = pltpu.make_async_copy(hit_flat_ref.at[qi, 0], hit_flat_smem.at[0], sems.at[1, 0])
            cp_hl0 = pltpu.make_async_copy(hit_loc_ref.at[qi, 0], hit_loc_smem.at[0], sems.at[2, 0])
            cp_hf0.start()
            cp_hl0.start()
            cp_hf0.wait()
            cp_hl0.wait()

            loc0 = hit_loc_smem[0, 0]
            pltpu.make_async_copy(kv_hbm_ref.at[loc0], kv_x2_ref.at[0], sems.at[0, 0]).start()

            def _step(step: Any, _: Any) -> None:
                slot = lax.rem(step, 2)
                next_slot = 1 - slot
                next_step = step + 1
                chunk = lax.shift_right_arithmetic(step, jnp.int32(7))
                off = step & jnp.int32(127)
                c_slot = lax.rem(chunk, 2)
                next_chunk = chunk + jnp.int32(1)
                next_c_slot = 1 - c_slot

                @pl.when((off == jnp.int32(0)) & ((next_chunk * jnp.int32(128)) < n_steps))
                def _prefetch_sched_chunk() -> None:
                    pltpu.make_async_copy(
                        hit_flat_ref.at[qi, next_chunk], hit_flat_smem.at[next_c_slot], sems.at[1, next_c_slot]
                    ).start()
                    pltpu.make_async_copy(
                        hit_loc_ref.at[qi, next_chunk], hit_loc_smem.at[next_c_slot], sems.at[2, next_c_slot]
                    ).start()

                @pl.when(next_step < n_steps)
                def _prefetch() -> None:
                    n_chunk = lax.shift_right_arithmetic(next_step, jnp.int32(7))
                    n_off = next_step & jnp.int32(127)
                    n_c_slot = lax.rem(n_chunk, 2)

                    @pl.when(n_off == jnp.int32(0))
                    def _wait_sched_chunk() -> None:
                        pltpu.make_async_copy(
                            hit_flat_ref.at[qi, n_chunk], hit_flat_smem.at[n_c_slot], sems.at[1, n_c_slot]
                        ).wait()
                        pltpu.make_async_copy(
                            hit_loc_ref.at[qi, n_chunk], hit_loc_smem.at[n_c_slot], sems.at[2, n_c_slot]
                        ).wait()

                    loc_n = hit_loc_smem[n_c_slot, n_off]
                    pltpu.make_async_copy(kv_hbm_ref.at[loc_n], kv_x2_ref.at[next_slot], sems.at[0, next_slot]).start()

                loc_cur = hit_loc_smem[c_slot, off]
                pltpu.make_async_copy(kv_hbm_ref.at[loc_cur], kv_x2_ref.at[slot], sems.at[0, slot]).wait()

                flat_pg = hit_flat_smem[c_slot, off]
                s_pg = flat_pg // jnp.int32(p_max)
                ord_pg = flat_pg - s_pg * jnp.int32(p_max)
                kv_len_pg = kv_lens_ref[s_pg]
                kp = ord_pg * jnp.int32(ps) + lane_iota
                kv = kp < kv_len_pg
                m_ok = qv & kv & (qs == s_pg) & (kp <= qp)
                row_has = jnp.any(m_ok, axis=1, keepdims=True)
                kv_mask_2d = (ord_pg * jnp.int32(ps) + pt_iota) < kv_len_pg

                kv_2d = kv_x2_ref.at[slot][...].astype(bf16)
                kv_hd = kv_2d if da == hd else kv_2d[:, :hd]
                for kh in range(int(nkv_l)):
                    sk, sv = kv_sels[kh]
                    if rep_pt == 1:
                        k_h = lax.dot_general(sk, kv_hd, (((1,), (0,)), ((), ())), preferred_element_type=f32).astype(
                            bf16
                        )
                        v_h = lax.dot_general(sv, kv_hd, (((1,), (0,)), ((), ())), preferred_element_type=f32).astype(
                            bf16
                        )
                    else:
                        k_h = jnp.concatenate(
                            [
                                lax.dot_general(
                                    sk,
                                    kv_hd[t * 128 * stride : (t + 1) * 128 * stride],
                                    (((1,), (0,)), ((), ())),
                                    preferred_element_type=f32,
                                ).astype(bf16)
                                for t in range(rep_pt)
                            ],
                            axis=0,
                        )
                        v_h = jnp.concatenate(
                            [
                                lax.dot_general(
                                    sv,
                                    kv_hd[t * 128 * stride : (t + 1) * 128 * stride],
                                    (((1,), (0,)), ((), ())),
                                    preferred_element_type=f32,
                                ).astype(bf16)
                                for t in range(rep_pt)
                            ],
                            axis=0,
                        )
                    k_h = jnp.where(kv_mask_2d, k_h, bf16(0))
                    v_h = jnp.where(kv_mask_2d, v_h, bf16(0))
                    for g in range(rep_loc):
                        qk = lax.dot_general(
                            q_vmem[kh, g].astype(bf16), k_h, (((1,), (1,)), ((), ())), preferred_element_type=f32
                        ) * f32(sm_scale)
                        qk = jnp.where(m_ok, qk, f32(_NEG))
                        mt = jnp.where(row_has, jnp.max(qk, axis=1, keepdims=True), f32(-1e30))
                        mp = m_acc_ref[kh, g]
                        mn = jnp.maximum(mp, jnp.broadcast_to(mt, (bq, 128)))
                        a128 = jnp.exp(mp - mn)
                        p = jnp.where(m_ok, jnp.exp(qk - jnp.broadcast_to(mn[:, :1], (bq, ps))), f32(0.0))
                        l_acc_ref[kh, g] = l_acc_ref[kh, g] * a128 + jnp.broadcast_to(
                            jnp.sum(p, axis=1, keepdims=True), (bq, 128)
                        )
                        o_acc_ref[kh, g] = o_acc_ref[kh, g] * jnp.broadcast_to(a128[:, :1], (bq, hd)) + lax.dot_general(
                            p.astype(bf16), v_h, (((1,), (0,)), ((), ())), preferred_element_type=f32
                        )
                        m_acc_ref[kh, g] = mn
                return None

            lax.fori_loop(0, n_steps, _step, None)

        for kh in range(int(nkv_l)):
            for g in range(rep_loc):
                l1 = l_acc_ref[kh, g][:, :1]
                has_l = l1 > f32(0.0)
                out_o_ref[kh, g] = jnp.where(
                    jnp.broadcast_to(has_l, (bq, hd)),
                    o_acc_ref[kh, g] / jnp.broadcast_to(jnp.maximum(l1, f32(1e-30)), (bq, hd)),
                    f32(0.0),
                )
                out_lse_ref[kh, g] = jnp.where(
                    l_acc_ref[kh, g] > f32(0.0),
                    m_acc_ref[kh, g] + jnp.log(jnp.maximum(l_acc_ref[kh, g], f32(1e-30))),
                    -jnp.inf,
                )

    pltpu_dir = dir(pltpu)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM if "HBM" in pltpu_dir else pltpu.ANY)
    cparams_cls = pltpu.CompilerParams if "CompilerParams" in pltpu_dir else pltpu.TPUCompilerParams
    cparams = (
        cparams_cls(dimension_semantics=("parallel",), disable_bounds_checks=True)
        if "disable_bounds_checks" in inspect.signature(cparams_cls).parameters
        else cparams_cls(dimension_semantics=("parallel",))
    )
    out_o, out_lse = pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[
                pl.BlockSpec((int(nkv_l), rep_loc, bq, hd), lambda qi, *_: (0, 0, qi, 0)),
                pl.BlockSpec((3, bq, 128), lambda qi, *_: (0, qi, 0)),
                hbm,
                hbm,
                hbm,
            ],
            out_specs=[
                pl.BlockSpec((int(nkv_l), rep_loc, bq, hd), lambda qi, *_: (0, 0, qi, 0)),
                pl.BlockSpec((int(nkv_l), rep_loc, bq, 128), lambda qi, *_: (0, 0, qi, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((2, ps * h_g * kv_pack, da), kv_loc.dtype),
                pltpu.VMEM((int(nkv_l), rep_loc, bq, hd), jnp.float32),
                pltpu.VMEM((int(nkv_l), rep_loc, bq, 128), jnp.float32),
                pltpu.VMEM((int(nkv_l), rep_loc, bq, 128), jnp.float32),
                pltpu.SMEM((2, 128), jnp.int32),
                pltpu.SMEM((2, 128), jnp.int32),
                pltpu.SemaphoreType.DMA((3, 2)),
            ],
            grid=(n_qb,),
        ),
        out_shape=[
            jax.ShapeDtypeStruct((int(nkv_l), rep_loc, t_pad_q, hd), jnp.float32),
            jax.ShapeDtypeStruct((int(nkv_l), rep_loc, t_pad_q, 128), jnp.float32),
        ],
        compiler_params=cparams,
        interpret=interpret,
        name="q35_cp_paged_attn",
    )(hit_counts, kv_lens.astype(jnp.int32), q_gqa, qm_all, hit_flat_3d, hit_loc_3d, kv_flat)
    o_t = out_o[:, :, :t_loc, :].transpose(2, 0, 1, 3).reshape(t_loc, nh_l, hd)
    lse_t = out_lse[:, :, :t_loc, 0].transpose(2, 0, 1).reshape(t_loc, nh_l)
    return o_t, lse_t


def _paged_attn_jax(
    jnp: Any,
    lax: Any,
    q_cur: Any,
    pos_cur: Any,
    seq_cur: Any,
    val_cur: Any,
    kv_loc: Any,
    page_table: Any,
    kv_lens: Any,
    rank_i32: Any,
    *,
    blocks_per_rank: int,
    nkv_l: int,
    sm_scale: float,
) -> Tuple[Any, Any]:
    t_loc, nh_l, hd = (int(x) for x in q_cur.shape)
    _, ps, h_g, kv_pack, da = (int(x) for x in kv_loc.shape)
    p_max = int(page_table.shape[1])
    kvh = max(1, int(nkv_l))
    rep_loc = nh_l // kvh
    bq = min(128, max(1, t_loc))
    t_pad_q = _align_to(t_loc, bq)
    q_pad = t_pad_q - t_loc
    n_qb = t_pad_q // bq
    pos_pad = _pad_leading(jnp, pos_cur.astype(jnp.int32), q_pad)
    seq_pad = _pad_leading(jnp, seq_cur.astype(jnp.int32), q_pad)
    val_pad = _pad_leading(jnp, val_cur.astype(jnp.bool_), q_pad, False)
    q_pad_arr = _pad_leading(jnp, q_cur.astype(jnp.bfloat16), q_pad)
    hit_flat, hit_loc, hit_counts = _build_local_dense_page_schedule(
        jnp,
        pos_pad,
        seq_pad,
        val_pad,
        page_table,
        kv_lens,
        rank_i32=rank_i32,
        blocks_per_rank=blocks_per_rank,
        ps=ps,
        bq=bq,
        align_hit_128=False,
    )
    q_blk = q_pad_arr.reshape(n_qb, bq, kvh, rep_loc, hd)
    pos_blk = pos_pad.reshape(n_qb, bq)
    seq_blk = seq_pad.reshape(n_qb, bq)
    val_blk = val_pad.reshape(n_qb, bq)
    ar_pt = jnp.arange(ps, dtype=jnp.int32)[None, :]
    f32, bf16 = jnp.float32, jnp.bfloat16

    def _scan_qb(_c: Any, xs: Tuple[Any, ...]) -> Tuple[Any, Tuple[Any, Any]]:
        qt, pqt, sqt, vqt, h_flat, h_loc, h_cnt = xs
        init_o = jnp.zeros((bq, kvh, rep_loc, hd), f32)
        init_m = jnp.full((bq, kvh, rep_loc), f32(-1e30), f32)
        init_l = jnp.zeros((bq, kvh, rep_loc), f32)

        def _step(st: Any, carry: Tuple[Any, Any, Any]) -> Tuple[Any, Any, Any]:
            oa, ma, la = carry
            fpg, lpg = h_flat[st], h_loc[st]
            s_pg = fpg // jnp.int32(p_max)
            ord_pg = fpg - s_pg * jnp.int32(p_max)
            kv_len_pg = kv_lens.astype(jnp.int32)[s_pg]
            kp = ord_pg * jnp.int32(ps) + ar_pt
            kv_1d = kp[0] < kv_len_pg
            kv_2d = kv_loc[lpg].reshape(ps, h_g * kv_pack, da)
            k_pg = kv_2d[:, 0 : 2 * kvh : 2, :hd].astype(bf16)
            v_pg = kv_2d[:, 1 : 2 * kvh : 2, :hd].astype(bf16)
            k_pg = jnp.where(kv_1d[:, None, None], k_pg, bf16(0))
            v_pg = jnp.where(kv_1d[:, None, None], v_pg, bf16(0))
            m_ok = vqt[:, None] & kv_1d[None, :] & (sqt[:, None] == s_pg) & (kp <= pqt[:, None])
            row_has = jnp.any(m_ok, axis=1)
            logits = (
                lax.dot_general(qt, k_pg, (((3,), (2,)), ((1,), (1,))), preferred_element_type=f32).transpose(1, 0, 2, 3)
                * f32(sm_scale)
            )
            logits = jnp.where(m_ok[:, None, None, :], logits, f32(_NEG))
            mt = jnp.where(row_has[:, None, None], jnp.max(logits, axis=-1), f32(-1e30))
            mn = jnp.maximum(ma, mt)
            alpha = jnp.exp(ma - mn)
            p = jnp.where(m_ok[:, None, None, :], jnp.exp(logits - mn[..., None]), f32(0.0))
            pv = lax.dot_general(p.astype(bf16), v_pg, (((3,), (0,)), ((1,), (1,))), preferred_element_type=f32).transpose(
                1, 0, 2, 3
            )
            return oa * alpha[..., None] + pv, mn, la * alpha + jnp.sum(p, axis=-1)

        o_end, m_end, l_end = lax.fori_loop(0, h_cnt, _step, (init_o, init_m, init_l))
        has_l = l_end > f32(0.0)
        o_norm = jnp.where(has_l[..., None], o_end / jnp.maximum(l_end[..., None], f32(1e-30)), f32(0.0)).reshape(
            bq, nh_l, hd
        )
        lse_norm = jnp.where(has_l, m_end + jnp.log(jnp.maximum(l_end, f32(1e-30))), -jnp.inf).reshape(bq, nh_l)
        return None, (o_norm, lse_norm)

    _, (o_all, lse_all) = lax.scan(_scan_qb, None, (q_blk, pos_blk, seq_blk, val_blk, hit_flat, hit_loc, hit_counts))
    return o_all.reshape(t_pad_q, nh_l, hd)[:t_loc], lse_all.reshape(t_pad_q, nh_l)[:t_loc]


def cp_paged_attn_local(
    jax: Any,
    jnp: Any,
    lax: Any,
    q_cur: Any,
    q_pos: Any,
    q_seq: Any,
    q_val: Any,
    kv_loc: Any,
    page_table: Any,
    kv_lens: Any,
    rank_i32: Any,
    *,
    blocks_per_rank: int,
    nkv_l: int,
    sm_scale: float,
) -> Tuple[Any, Any]:
    t_loc, _, hd = (int(x) for x in q_cur.shape)
    _, ps, _, _, da = (int(x) for x in kv_loc.shape)
    is_tpu = str(jax.default_backend()) == "tpu"
    use_pallas = is_tpu and (ps % 128) == 0 and (da % 128) == 0 and (hd % 128) == 0 and t_loc >= 8 and (t_loc % 8) == 0
    if use_pallas:
        return _paged_attn_pallas(
            jax,
            jnp,
            lax,
            q_cur,
            q_pos,
            q_seq,
            q_val,
            kv_loc,
            page_table,
            kv_lens,
            rank_i32,
            blocks_per_rank=blocks_per_rank,
            nkv_l=nkv_l,
            sm_scale=sm_scale,
            interpret=False,
        )
    return _paged_attn_jax(
        jnp,
        lax,
        q_cur,
        q_pos,
        q_seq,
        q_val,
        kv_loc,
        page_table,
        kv_lens,
        rank_i32,
        blocks_per_rank=blocks_per_rank,
        nkv_l=nkv_l,
        sm_scale=sm_scale,
    )


__all__ = ["cp_paged_attn_local"]
