# -*- coding: utf-8 -*-
"""Standalone CPU-JAX tests for Qwen3.8 QSA paged sparse attention (C2)."""
from __future__ import annotations

import ast
import importlib
from pathlib import Path
import sys
import types
from typing import Any, Tuple
from unittest.mock import patch

import numpy as np

import _qwen_test_ckpt as qck
from _test_helpers import cos_sim, require_jax
from rtp_llm.tpu.worker.kernels import gmm as k_gmm
from rtp_llm.tpu.worker.models.qwen38 import config as qcfg, prefill_spmd, qsa_paged_attn as qpa
from rtp_llm.tpu.worker.runtime import spmd_mesh


def _dequant_indexer_np(qi_fp8: np.ndarray, qi_scale_u8: np.ndarray) -> np.ndarray:
    f32 = qi_fp8.astype(np.float32)
    exp_u32 = (qi_scale_u8.astype(np.uint32) & np.uint32(0xFF)) << np.uint32(23)
    scale = exp_u32.view(np.float32)
    return f32 * scale[..., None]


def _dense_qsa_reference_np(
    cfg: qpa.QsaPagedAttnConfig,
    q_rot: np.ndarray,
    q_idx_rot: np.ndarray,
    qk_full: np.ndarray,
    qv_full: np.ndarray,
    qi_fp8_full: np.ndarray,
    qi_scale_full: np.ndarray,
    page_table: np.ndarray,
    pos_q: np.ndarray,
    seq_id_q: np.ndarray,
    valid_q: np.ndarray,
    kv_lens: np.ndarray,
) -> np.ndarray:
    t_tot, ht, d = q_rot.shape
    kvh, pt, c_rat, k_top = cfg.num_key_value_heads, cfg.page_tokens, cfg.indexer_compress_ratio, cfg.indexer_block_topk
    di, p_max = cfg.indexer_head_dim, cfg.p_max
    pb, rep = pt // c_rat, ht // kvh
    qi_deq = _dequant_indexer_np(qi_fp8_full, qi_scale_full)
    out = np.zeros((t_tot, ht, d), dtype=np.float32)
    s_max = int(page_table.shape[0])

    k_seq_list = []
    v_seq_list = []
    qi_seq_list = []
    for s in range(s_max):
        pt_s = np.clip(page_table[s], 0, qk_full.shape[0] - 1)
        k_seq_list.append(qk_full[pt_s].astype(np.float32).reshape(p_max * pt, kvh, d))
        v_seq_list.append(qv_full[pt_s].astype(np.float32).reshape(p_max * pt, kvh, d))
        qi_seq_list.append(qi_deq[pt_s].reshape(p_max * pb, di))

    max_kv = int(np.max(kv_lens))
    early = (max_kv // c_rat) <= k_top

    for t in range(t_tot):
        if not bool(valid_q[t]):
            continue
        s = int(seq_id_q[t])
        qp = int(pos_q[t])
        kvl = int(kv_lens[s])
        lim_tok = min(kvl, qp + 1)
        if lim_tok <= 0:
            continue
        vis_comp = min(kvl // c_rat, (qp + 1) // c_rat)
        tail_start = ((qp + 1) // c_rat) * c_rat
        if early or vis_comp <= k_top:
            sel_set = set(range(vis_comp))
        else:
            qi_s = qi_seq_list[s][:vis_comp]
            raw = np.einsum("hd,bd->hb", q_idx_rot[t].astype(np.float32), qi_s)
            scores = np.sum(np.maximum(raw, 0.0), axis=0) * (di ** -0.5)
            order = np.argsort(-scores, kind="stable")[:k_top]
            sel_set = set(int(idx) for idx in order)

        k_indices = [kp for kp in range(lim_tok) if (kp >= tail_start or (kp // c_rat) in sel_set)]
        if not k_indices:
            continue
        k_sel = k_seq_list[s][k_indices]
        v_sel = v_seq_list[s][k_indices]
        for kh in range(kvh):
            k_h = k_sel[:, kh, :]
            v_h = v_sel[:, kh, :]
            for g in range(rep):
                qh = q_rot[t, kh * rep + g].astype(np.float32)
                logits = (k_h @ qh) * cfg.sm_scale
                logits -= np.max(logits)
                w = np.exp(logits)
                w /= np.sum(w)
                out[t, kh * rep + g] = w @ v_h
    return out


def _make_fixtures(
    jnp: Any, lax: Any, *, seed: int, kv_num_blocks: int, p_max: int, ht: int = 16, kvh: int = 2,
    d: int = 128, ni: int = 4, di: int = 128, pt: int = 128, c_rat: int = 16, k_top: int = 128,
    s_max: int = 1, non_contiguous: bool = False,
) -> Tuple[qpa.QsaPagedAttnConfig, Any, Any, Any, Any, Any]:
    rng = np.random.default_rng(seed)
    cfg = qpa.QsaPagedAttnConfig(
        num_attention_heads=ht, num_key_value_heads=kvh, head_dim=d,
        indexer_n_heads=ni, indexer_head_dim=di, indexer_compress_ratio=c_rat,
        indexer_block_topk=k_top, page_tokens=pt, p_max=p_max, sm_scale=float(d ** -0.5),
    )
    pb = pt // c_rat
    qk = jnp.asarray(rng.normal(0.0, 0.25, (kv_num_blocks, pt, kvh, d)).astype(np.float32), jnp.bfloat16)
    qv = jnp.asarray(rng.normal(0.0, 0.25, (kv_num_blocks, pt, kvh, d)).astype(np.float32), jnp.bfloat16)
    qi_raw = jnp.asarray(rng.normal(0.0, 0.4, (kv_num_blocks, pb, di)).astype(np.float32))
    qi_fp8, qi_scale = qpa.quantize_indexer_blocks_fp8(jnp, lax, qi_raw)

    pad_pg = kv_num_blocks - 1
    pt_np = np.full((s_max, p_max), pad_pg, dtype=np.int32)
    usable = kv_num_blocks - 1
    if non_contiguous:
        perm = rng.permutation(usable).astype(np.int32)
        per_s = min(p_max, usable // s_max)
        for s in range(s_max):
            pt_np[s, :per_s] = perm[s * per_s : (s + 1) * per_s]
    else:
        per_s = min(p_max, usable // s_max)
        for s in range(s_max):
            pt_np[s, :per_s] = np.arange(s * per_s, (s + 1) * per_s, dtype=np.int32)
    return cfg, qk, qv, qi_fp8, qi_scale, jnp.asarray(pt_np)


def test_quantize_and_pack_page_table_to_sal_contract() -> None:
    jax, jnp, _ = require_jax(1)
    rng = np.random.default_rng(7)
    n_phys, pb, di, p_max = 40, 8, 128, 32
    raw = jnp.asarray(rng.normal(0.0, 1.5, (n_phys, pb, di)).astype(np.float32))
    raw = raw.at[0].set(0.0)
    fp8, sc = qpa.quantize_indexer_blocks_fp8(jnp, jax.lax, raw)
    assert fp8.dtype == jnp.float8_e4m3fn and tuple(fp8.shape) == (n_phys, pb, di)
    assert sc.dtype == jnp.uint8 and tuple(sc.shape) == (n_phys, pb)
    sc_np = np.asarray(sc)
    assert np.all((sc_np >= 1) & (sc_np <= 254))
    deq = _dequant_indexer_np(np.asarray(jax.lax.bitcast_convert_type(fp8, jnp.uint8)).view(np.uint8).astype(np.int8) * 0 + np.asarray(fp8.astype(jnp.float32)), sc_np)
    assert cos_sim(deq[1:], np.asarray(raw)[1:]) > 0.998
    np.testing.assert_allclose(deq[0], 0.0, atol=0.0)

    pt_1d = np.full((p_max,), -1, dtype=np.int32)
    pt_1d[:20] = rng.permutation(n_phys)[:20].astype(np.int32)
    sal = qpa.pack_page_table_to_sal(jnp, jax.lax, fp8, sc, jnp.asarray(pt_1d), p_max=p_max, pb=pb, di=di)
    assert sal.dtype == jnp.uint8 and tuple(sal.shape) == (p_max // 16, di // 4 + 1, 4, 128)

    unpacked = np.asarray(qpa._unpack_sal_to_f32(jnp, jax.lax, sal, s_max=1, n_blk=p_max * pb, di=di))[0]
    expected = np.zeros((p_max, pb, di), dtype=np.float32)
    for idx, pg in enumerate(pt_1d):
        if pg >= 0:
            expected[idx] = deq[pg]
    np.testing.assert_allclose(unpacked, expected.reshape(p_max * pb, di), rtol=0.0, atol=0.0)

    raised = False
    try:
        qpa.pack_page_table_to_sal(jnp, jax.lax, fp8, sc, jnp.zeros((10,), jnp.int32), p_max=10, pb=pb, di=di)
    except ValueError:
        raised = True
    assert raised


def test_qsa_paged_attn_hist_zero_early_exit_and_topk() -> None:
    jax, jnp, _ = require_jax(1)
    rng = np.random.default_rng(11)

    for k_top, t_loc, p_max in ((128, 128, 16), (4, 64, 16), (4, 128, 16)):
        cfg, qk, qv, qi_fp8, qi_sc, pt = _make_fixtures(
            jnp, jax.lax, seed=11 + t_loc + k_top, kv_num_blocks=17, p_max=p_max, k_top=k_top,
        )
        q_rot = jnp.asarray(rng.normal(0.0, 0.3, (t_loc, cfg.num_attention_heads, cfg.head_dim)).astype(np.float32), jnp.bfloat16)
        q_idx = jnp.asarray(rng.normal(0.0, 0.3, (t_loc, cfg.indexer_n_heads, cfg.indexer_head_dim)).astype(np.float32), jnp.bfloat16)
        pos_q = jnp.arange(t_loc, dtype=jnp.int32)
        seq_q = jnp.zeros((t_loc,), jnp.int32)
        val_q = jnp.ones((t_loc,), jnp.bool_)
        kv_lens = jnp.array([t_loc], jnp.int32)

        out = np.asarray(jax.jit(lambda q, qi, k, v, qf, qs, tbl, pq, sq, vq, kl: qpa.qsa_paged_attn_forward(
            jax, jnp, jax.lax, cfg, q, qi, k, v, qf, qs, tbl, pq, sq, vq, kl, jnp.int32(t_loc),
            ring_axis=None, ring_size=1, rank_i32=jnp.int32(0), blocks_per_rank=17,
        ))(q_rot, q_idx, qk, qv, qi_fp8, qi_sc, pt, pos_q, seq_q, val_q, kv_lens))

        ref = _dense_qsa_reference_np(
            cfg, np.asarray(q_rot), np.asarray(q_idx), np.asarray(qk), np.asarray(qv),
            np.asarray(qi_fp8), np.asarray(qi_sc), np.asarray(pt),
            np.asarray(pos_q), np.asarray(seq_q), np.asarray(val_q), np.asarray(kv_lens),
        )
        assert not np.any(np.isnan(out))
        np.testing.assert_allclose(out, ref, atol=2e-2, rtol=2e-2)


def test_qsa_paged_attn_hist_nonzero_noncontiguous_and_open_block() -> None:
    jax, jnp, _ = require_jax(1)
    rng = np.random.default_rng(23)

    cases = (
        (2048, 128, 32, 4, 40, False),
        (2048 + 7, 128, 32, 128, 40, True),
        (8192, 128, 80, 128, 80, True),
    )
    for prev, t_loc, p_max, k_top, kv_blks, non_contig in cases:
        cfg, qk, qv, qi_fp8, qi_sc, pt = _make_fixtures(
            jnp, jax.lax, seed=prev + k_top, kv_num_blocks=kv_blks, p_max=p_max, k_top=k_top,
            non_contiguous=non_contig,
        )
        q_rot = jnp.asarray(rng.normal(0.0, 0.25, (t_loc, cfg.num_attention_heads, cfg.head_dim)).astype(np.float32), jnp.bfloat16)
        q_idx = jnp.asarray(rng.normal(0.0, 0.25, (t_loc, cfg.indexer_n_heads, cfg.indexer_head_dim)).astype(np.float32), jnp.bfloat16)
        pos_q = jnp.arange(prev, prev + t_loc, dtype=jnp.int32)
        seq_q = jnp.zeros((t_loc,), jnp.int32)
        val_q = jnp.ones((t_loc,), jnp.bool_)
        kv_lens = jnp.array([prev + t_loc], jnp.int32)

        out = np.asarray(jax.jit(lambda q, qi, k, v, qf, qs, tbl, pq, sq, vq, kl: qpa.qsa_paged_attn_forward(
            jax, jnp, jax.lax, cfg, q, qi, k, v, qf, qs, tbl, pq, sq, vq, kl, jnp.int32(t_loc),
            ring_axis=None, ring_size=1, rank_i32=jnp.int32(0), blocks_per_rank=kv_blks,
        ))(q_rot, q_idx, qk, qv, qi_fp8, qi_sc, pt, pos_q, seq_q, val_q, kv_lens))

        ref = _dense_qsa_reference_np(
            cfg, np.asarray(q_rot), np.asarray(q_idx), np.asarray(qk), np.asarray(qv),
            np.asarray(qi_fp8), np.asarray(qi_sc), np.asarray(pt),
            np.asarray(pos_q), np.asarray(seq_q), np.asarray(val_q), np.asarray(kv_lens),
        )
        assert not np.any(np.isnan(out))
        np.testing.assert_allclose(out, ref, atol=2e-2, rtol=2e-2)


def test_qsa_paged_attn_static_shape_compile_invariance() -> None:
    jax, jnp, _ = require_jax(1)
    rng = np.random.default_rng(37)
    t_loc, kv_blks, p_max = 128, 80, 80
    cfg, qk, qv, qi_fp8, qi_sc, pt = _make_fixtures(
        jnp, jax.lax, seed=37, kv_num_blocks=kv_blks, p_max=p_max, k_top=128, non_contiguous=True,
    )
    q_rot = jnp.asarray(rng.normal(0.0, 0.25, (t_loc, cfg.num_attention_heads, cfg.head_dim)).astype(np.float32), jnp.bfloat16)
    q_idx = jnp.asarray(rng.normal(0.0, 0.25, (t_loc, cfg.indexer_n_heads, cfg.indexer_head_dim)).astype(np.float32), jnp.bfloat16)
    seq_q = jnp.zeros((t_loc,), jnp.int32)
    val_q = jnp.ones((t_loc,), jnp.bool_)

    fn = jax.jit(lambda q, qi, k, v, qf, qs, tbl, pq, sq, vq, kl: qpa.qsa_paged_attn_forward(
        jax, jnp, jax.lax, cfg, q, qi, k, v, qf, qs, tbl, pq, sq, vq, kl, jnp.int32(t_loc),
        ring_axis=None, ring_size=1, rank_i32=jnp.int32(0), blocks_per_rank=kv_blks,
    ))

    cache_counts = []
    for prev in (0, 128, 2048, 8192):
        pos_q = jnp.arange(prev, prev + t_loc, dtype=jnp.int32)
        kv_lens = jnp.array([prev + t_loc], jnp.int32)
        out = np.asarray(fn(q_rot, q_idx, qk, qv, qi_fp8, qi_sc, pt, pos_q, seq_q, val_q, kv_lens))
        cache_counts.append(int(fn._cache_size()))
        assert not np.any(np.isnan(out))
        ref = _dense_qsa_reference_np(
            cfg, np.asarray(q_rot), np.asarray(q_idx), np.asarray(qk), np.asarray(qv),
            np.asarray(qi_fp8), np.asarray(qi_sc), np.asarray(pt),
            np.asarray(pos_q), np.asarray(seq_q), np.asarray(val_q), np.asarray(kv_lens),
        )
        np.testing.assert_allclose(out, ref, atol=2e-2, rtol=2e-2)

    assert cache_counts == [1, 1, 1, 1], f"expected 1 compiled executable across all prev values, got {cache_counts}"


def test_qsa_paged_attn_ring_cp_and_tp_8shards() -> None:
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, PartitionSpec as P

    rng = np.random.default_rng(53)
    kv_blks, p_max, prev = 64, 32, 2048 + 5
    bpr = kv_blks // 8
    cfg, qk_full, qv_full, qi_fp8_full, qi_sc_full, pt = _make_fixtures(
        jnp, jax.lax, seed=53, kv_num_blocks=kv_blks, p_max=p_max, ht=16, kvh=2, k_top=128, non_contiguous=True,
    )

    # 1. 8-shard CP Ring-Q (t_pad=512 -> t_loc=64 per shard)
    t_cp = 512
    q_cp = jnp.asarray(rng.normal(0.0, 0.25, (t_cp, cfg.num_attention_heads, cfg.head_dim)).astype(np.float32), jnp.bfloat16)
    qi_cp = jnp.asarray(rng.normal(0.0, 0.25, (t_cp, cfg.indexer_n_heads, cfg.indexer_head_dim)).astype(np.float32), jnp.bfloat16)
    pos_cp = jnp.arange(prev, prev + t_cp, dtype=jnp.int32)
    seq_cp = jnp.zeros((t_cp,), jnp.int32)
    val_cp = jnp.ones((t_cp,), jnp.bool_)
    kvl_cp = jnp.array([prev + t_cp], jnp.int32)

    mesh_cp = Mesh(np.asarray(devs[:8], dtype=object), ("cp",))
    sh_cp_pool = jax.sharding.NamedSharding(mesh_cp, P("cp"))
    sh_cp_tok = jax.sharding.NamedSharding(mesh_cp, P("cp"))
    sh_cp_repl = jax.sharding.NamedSharding(mesh_cp, P())

    def _run_cp(q_l, qi_l, qk_s, qv_s, qif_s, qis_s, tbl, pq_l, sq_l, vq_l, kvl):
        return qpa.qsa_paged_attn_forward(
            jax, jnp, jax.lax, cfg, q_l, qi_l, qk_s, qv_s, qif_s, qis_s, tbl, pq_l, sq_l, vq_l, kvl, jnp.int32(t_cp),
            ring_axis="cp", ring_size=8, rank_i32=jax.lax.axis_index("cp"), blocks_per_rank=bpr,
        )

    cp_fn = jax.jit(spmd_mesh.shard_map_compat(
        jax, _run_cp, mesh=mesh_cp,
        in_specs=(P("cp", None, None), P("cp", None, None), P("cp"), P("cp"), P("cp"), P("cp"), P(), P("cp"), P("cp"), P("cp"), P()),
        out_specs=P("cp", None, None),
    ))
    out_cp = np.asarray(cp_fn(
        jax.device_put(q_cp, sh_cp_tok), jax.device_put(qi_cp, sh_cp_tok),
        jax.device_put(qk_full, sh_cp_pool), jax.device_put(qv_full, sh_cp_pool),
        jax.device_put(qi_fp8_full, sh_cp_pool), jax.device_put(qi_sc_full, sh_cp_pool),
        jax.device_put(pt, sh_cp_repl), jax.device_put(pos_cp, sh_cp_tok),
        jax.device_put(seq_cp, sh_cp_tok), jax.device_put(val_cp, sh_cp_tok),
        jax.device_put(kvl_cp, sh_cp_repl),
    ))
    out_cp_1d = np.asarray(jax.jit(lambda q, qi, k, v, qf, qs, tbl, pq, sq, vq, kl: qpa.qsa_paged_attn_forward(
        jax, jnp, jax.lax, cfg, q, qi, k, v, qf, qs, tbl, pq, sq, vq, kl, jnp.int32(t_cp),
        ring_axis=None, ring_size=1, rank_i32=jnp.int32(0), blocks_per_rank=kv_blks,
    ))(q_cp, qi_cp, qk_full, qv_full, qi_fp8_full, qi_sc_full, pt, pos_cp, seq_cp, val_cp, kvl_cp))
    ref_cp = _dense_qsa_reference_np(
        cfg, np.asarray(q_cp), np.asarray(qi_cp), np.asarray(qk_full), np.asarray(qv_full),
        np.asarray(qi_fp8_full), np.asarray(qi_sc_full), np.asarray(pt),
        np.asarray(pos_cp), np.asarray(seq_cp), np.asarray(val_cp), np.asarray(kvl_cp),
    )
    assert not np.any(np.isnan(out_cp))
    np.testing.assert_allclose(out_cp, out_cp_1d, atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(out_cp, ref_cp, atol=2e-2, rtol=2e-2)

    # 2. 8-shard TP Ring-Q (ht=16, kvh=2, tp=8 -> ht_loc=2, rep=8)
    t_tp = 128
    q_tp = jnp.asarray(rng.normal(0.0, 0.25, (t_tp, cfg.num_attention_heads, cfg.head_dim)).astype(np.float32), jnp.bfloat16)
    qi_tp = jnp.asarray(rng.normal(0.0, 0.25, (t_tp, cfg.indexer_n_heads, cfg.indexer_head_dim)).astype(np.float32), jnp.bfloat16)
    pos_tp = jnp.arange(prev, prev + t_tp, dtype=jnp.int32)
    seq_tp = jnp.zeros((t_tp,), jnp.int32)
    val_tp = jnp.ones((t_tp,), jnp.bool_)
    kvl_tp = jnp.array([prev + t_tp], jnp.int32)

    mesh_tp = Mesh(np.asarray(devs[:8], dtype=object), ("tp",))
    sh_tp_pool = jax.sharding.NamedSharding(mesh_tp, P("tp"))
    sh_tp_q = jax.sharding.NamedSharding(mesh_tp, P(None, "tp", None))
    sh_tp_repl = jax.sharding.NamedSharding(mesh_tp, P())

    def _run_tp(q_l, qi_r, qk_s, qv_s, qif_s, qis_s, tbl, pq_r, sq_r, vq_r, kvl):
        return qpa.qsa_paged_attn_forward(
            jax, jnp, jax.lax, cfg, q_l, qi_r, qk_s, qv_s, qif_s, qis_s, tbl, pq_r, sq_r, vq_r, kvl, jnp.int32(t_tp),
            ring_axis="tp", ring_size=8, rank_i32=jax.lax.axis_index("tp"), blocks_per_rank=bpr,
        )

    tp_fn = jax.jit(spmd_mesh.shard_map_compat(
        jax, _run_tp, mesh=mesh_tp,
        in_specs=(P(None, "tp", None), P(), P("tp"), P("tp"), P("tp"), P("tp"), P(), P(), P(), P(), P()),
        out_specs=P(None, "tp", None),
    ))
    out_tp = np.asarray(tp_fn(
        jax.device_put(q_tp, sh_tp_q), jax.device_put(qi_tp, sh_tp_repl),
        jax.device_put(qk_full, sh_tp_pool), jax.device_put(qv_full, sh_tp_pool),
        jax.device_put(qi_fp8_full, sh_tp_pool), jax.device_put(qi_sc_full, sh_tp_pool),
        jax.device_put(pt, sh_tp_repl), jax.device_put(pos_tp, sh_tp_repl),
        jax.device_put(seq_tp, sh_tp_repl), jax.device_put(val_tp, sh_tp_repl),
        jax.device_put(kvl_tp, sh_tp_repl),
    ))
    ref_tp = _dense_qsa_reference_np(
        cfg, np.asarray(q_tp), np.asarray(qi_tp), np.asarray(qk_full), np.asarray(qv_full),
        np.asarray(qi_fp8_full), np.asarray(qi_sc_full), np.asarray(pt),
        np.asarray(pos_tp), np.asarray(seq_tp), np.asarray(val_tp), np.asarray(kvl_tp),
    )
    assert not np.any(np.isnan(out_tp))
    np.testing.assert_allclose(out_tp, ref_tp, atol=2e-2, rtol=2e-2)


def test_qsa_paged_attn_nan_injected_unused_pages_and_all_masked_rows() -> None:
    jax, jnp, _ = require_jax(1)
    rng = np.random.default_rng(71)
    kv_blks, p_max, prev, tr, t_loc = 40, 32, 2048 + 3, 60, 128
    cfg, qk, qv, qi_fp8, qi_sc, pt = _make_fixtures(
        jnp, jax.lax, seed=71, kv_num_blocks=kv_blks, p_max=p_max, k_top=128, non_contiguous=True,
    )
    kv_len = prev + tr
    live_pages = set(int(x) for x in np.asarray(pt)[0, : (kv_len + 127) // 128])
    last_pg = int(np.asarray(pt)[0, (kv_len - 1) // 128])
    tail_off = kv_len % 128

    qk_np = np.array(qk.astype(jnp.float32), copy=True)
    qv_np = np.array(qv.astype(jnp.float32), copy=True)
    qif_u8 = np.array(jax.lax.bitcast_convert_type(qi_fp8, jnp.uint8), copy=True)
    qis_np = np.array(qi_sc, copy=True)
    for b in range(kv_blks):
        if b not in live_pages:
            qk_np[b] = np.nan
            qv_np[b] = np.nan
            qif_u8[b] = 0x7F
            qis_np[b] = 0
    if tail_off > 0:
        qk_np[last_pg, tail_off:] = np.nan
        qv_np[last_pg, tail_off:] = np.nan

    qk_nan = jnp.asarray(qk_np, jnp.bfloat16)
    qv_nan = jnp.asarray(qv_np, jnp.bfloat16)
    qi_fp8_nan = jax.lax.bitcast_convert_type(jnp.asarray(qif_u8, jnp.uint8), jnp.float8_e4m3fn)
    qi_sc_nan = jnp.asarray(qis_np, jnp.uint8)

    q_rot = jnp.asarray(rng.normal(0.0, 0.25, (t_loc, cfg.num_attention_heads, cfg.head_dim)).astype(np.float32), jnp.bfloat16)
    q_idx = jnp.asarray(rng.normal(0.0, 0.25, (t_loc, cfg.indexer_n_heads, cfg.indexer_head_dim)).astype(np.float32), jnp.bfloat16)

    pos_np = np.zeros((t_loc,), dtype=np.int32)
    pos_np[:tr] = np.arange(prev, prev + tr, dtype=np.int32)
    pos_np[tr] = -1
    val_np = np.zeros((t_loc,), dtype=bool)
    val_np[: tr + 1] = True
    seq_q = jnp.zeros((t_loc,), jnp.int32)
    kv_lens = jnp.array([kv_len], jnp.int32)

    out = np.asarray(jax.jit(lambda q, qi, k, v, qf, qs, tbl, pq, sq, vq, kl: qpa.qsa_paged_attn_forward(
        jax, jnp, jax.lax, cfg, q, qi, k, v, qf, qs, tbl, pq, sq, vq, kl, jnp.int32(tr),
        ring_axis=None, ring_size=1, rank_i32=jnp.int32(0), blocks_per_rank=kv_blks,
    ))(q_rot, q_idx, qk_nan, qv_nan, qi_fp8_nan, qi_sc_nan, pt, jnp.asarray(pos_np), seq_q, jnp.asarray(val_np), kv_lens))

    assert not np.any(np.isnan(out)) and not np.any(np.isinf(out))
    np.testing.assert_allclose(out[tr:], 0.0, atol=0.0)

    qk_zero = jnp.where(jnp.isnan(qk_nan), jnp.bfloat16(0), qk_nan)
    qv_zero = jnp.where(jnp.isnan(qv_nan), jnp.bfloat16(0), qv_nan)
    ref = _dense_qsa_reference_np(
        cfg, np.asarray(q_rot), np.asarray(q_idx), np.asarray(qk_zero), np.asarray(qv_zero),
        np.asarray(qi_fp8_nan), np.asarray(qi_sc_nan), np.asarray(pt),
        pos_np, np.asarray(seq_q), val_np, np.asarray(kv_lens),
    )
    np.testing.assert_allclose(out[:tr], ref[:tr], atol=2e-2, rtol=2e-2)


def test_qsa_paged_attn_multi_sequence_packed_and_caller_gated_streamindex_contract() -> None:
    jax, jnp, _ = require_jax(1)
    rng = np.random.default_rng(97)
    s_max, kv_blks, p_max, t_loc = 3, 96, 32, 128
    cfg, qk, qv, qi_fp8, qi_sc, pt = _make_fixtures(
        jnp, jax.lax, seed=97, kv_num_blocks=kv_blks, p_max=p_max, s_max=s_max, k_top=128, non_contiguous=True,
    )
    prev0, tr0 = 2048 + 3, 40
    prev2, tr2 = 128, 40
    pos_np = np.zeros((t_loc,), dtype=np.int32)
    seq_np = np.zeros((t_loc,), dtype=np.int32)
    val_np = np.zeros((t_loc,), dtype=bool)
    pos_np[:tr0] = np.arange(prev0, prev0 + tr0, dtype=np.int32)
    seq_np[:tr0] = 0
    val_np[:tr0] = True
    pos_np[tr0 : tr0 + tr2] = np.arange(prev2, prev2 + tr2, dtype=np.int32)
    seq_np[tr0 : tr0 + tr2] = 2
    val_np[tr0 : tr0 + tr2] = True
    kv_lens = jnp.array([prev0 + tr0, 0, prev2 + tr2], jnp.int32)

    q_rot = jnp.asarray(rng.normal(0.0, 0.25, (t_loc, cfg.num_attention_heads, cfg.head_dim)).astype(np.float32), jnp.bfloat16)
    q_idx = jnp.asarray(rng.normal(0.0, 0.25, (t_loc, cfg.indexer_n_heads, cfg.indexer_head_dim)).astype(np.float32), jnp.bfloat16)
    out = np.asarray(jax.jit(lambda q, qi, k, v, qf, qs, tbl, pq, sq, vq, kl: qpa.qsa_paged_attn_forward(
        jax, jnp, jax.lax, cfg, q, qi, k, v, qf, qs, tbl, pq, sq, vq, kl, jnp.int32(tr0 + tr2),
        ring_axis=None, ring_size=1, rank_i32=jnp.int32(0), blocks_per_rank=kv_blks,
    ))(q_rot, q_idx, qk, qv, qi_fp8, qi_sc, pt, jnp.asarray(pos_np), jnp.asarray(seq_np), jnp.asarray(val_np), kv_lens))
    ref = _dense_qsa_reference_np(
        cfg, np.asarray(q_rot), np.asarray(q_idx), np.asarray(qk), np.asarray(qv),
        np.asarray(qi_fp8), np.asarray(qi_sc), np.asarray(pt),
        pos_np, seq_np, val_np, np.asarray(kv_lens),
    )
    assert not np.any(np.isnan(out))
    np.testing.assert_allclose(out, ref, atol=2e-2, rtol=2e-2)

    # Verify TPU caller-gated lax.cond + streamindex_topk contract
    calls = []

    def _spy_streamindex_topk(
        q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens, distribution, *,
        k, compression_ratio, num_kv_pages_per_block=None, num_queries_per_block=None,
        enable_early_exit=False, kv_layout="head_along_sublane", cp_size=1, **kw,
    ):
        del indexer_weights, seq_lens, page_indices, cu_q_lens, distribution, kw
        assert num_kv_pages_per_block is not None and num_queries_per_block is not None
        assert enable_early_exit is False
        assert kv_layout == "seq_along_lane"
        assert int(cp_size) == 1
        assert int(compression_ratio) == cfg.indexer_compress_ratio
        assert tuple(cache_kv.shape) == (s_max * (p_max // 16), cfg.indexer_head_dim // 4 + 1, 4, 128)
        assert cache_kv.dtype == jnp.uint8
        calls.append((tuple(q.shape), int(k)))
        return jnp.full((int(q.shape[0]), int(k)), jnp.int32(99), jnp.int32)

    si_mod_name = "rtp_llm.tpu.worker.kernels.glm53.deepseek_v4.streamindex_topk.streamindex_topk"
    si_mod = None
    try:
        si_mod = importlib.import_module(si_mod_name)
    except ImportError:
        si_mod = None
    if si_mod is None:
        fake_kv_layout = types.SimpleNamespace(SEQ_ALONG_LANE="seq_along_lane")
        fake_si = types.ModuleType(si_mod_name)
        fake_si.KVLayout = fake_kv_layout
        fake_si.streamindex_topk = _spy_streamindex_topk
        mod_ctx = patch.dict(sys.modules, {si_mod_name: fake_si})
    else:
        mod_ctx = patch.object(si_mod, "streamindex_topk", _spy_streamindex_topk)

    with mod_ctx, patch.object(jax, "default_backend", lambda: "tpu"):
        sel_early = np.asarray(qpa._select_topk_blocks(
            jax, jnp, jax.lax, cfg, q_idx, qi_fp8, qi_sc, pt,
            jnp.asarray(pos_np), jnp.asarray(seq_np), jnp.asarray(val_np),
            jnp.array([1024, 0, 512], jnp.int32), ring_axis=None, ring_size=1,
        ))
        sel_full = np.asarray(qpa._select_topk_blocks(
            jax, jnp, jax.lax, cfg, q_idx, qi_fp8, qi_sc, pt,
            jnp.asarray(pos_np), jnp.asarray(seq_np), jnp.asarray(val_np),
            kv_lens, ring_axis=None, ring_size=1,
        ))
        assert len(calls) >= 1
        assert sel_early[0, 0] == 0 and sel_early[0, 1] == 1
        assert np.all(sel_full[:tr0] == 99)


def test_qsa_paged_attn_mosaic_ast_guard_smem_hbm_and_d256_kvh2_parity() -> None:
    """AST guard + grid_spec contract (HBM 3D + SMEM((2,128), int32)) + d=256 kvh=2 kvh_loc=1 + >128-step SMEM parity."""
    src = Path(qpa.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    pallas_fn = next(n for n in tree.body if type(n) is ast.FunctionDef and n.name == "_paged_sparse_attn_pallas")
    kernel_fn = next(n for n in pallas_fn.body if type(n) is ast.FunctionDef and n.name == "_kernel")
    bad_vmem_subs = []
    bad_strided_ds = []
    smem_subs = set()
    for node in ast.walk(kernel_fn):
        if type(node) is ast.Subscript and type(node.value) is ast.Name:
            if node.value.id in ("hit_flat_ref", "hit_loc_ref"):
                bad_vmem_subs.append(f"{node.value.id}@L{node.lineno}")
            if node.value.id in ("hit_flat_smem", "hit_loc_smem"):
                smem_subs.add(node.value.id)
        if type(node) is ast.Call and type(node.func) is ast.Attribute and node.func.attr == "ds":
            if any(kw.arg == "stride" for kw in node.keywords):
                bad_strided_ds.append(f"pl.ds(..., stride=...)@L{node.lineno}")
    assert bad_vmem_subs == [], f"forbidden VMEM dynamic subscript on schedule refs: {bad_vmem_subs}"
    assert bad_strided_ds == [], f"forbidden strided VMEM pl.ds load (fails TPU7x d=256): {bad_strided_ds}"
    assert smem_subs == {"hit_flat_smem", "hit_loc_smem"}

    jax, jnp, devs = require_jax(2)
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    rng = np.random.default_rng(143)
    # 1. d=256, kvh=2, kvh_loc=1 (TP=2), t_loc=256 (n_qb=2), n_steps>=4
    kv_blks, p_max, prev, t_tp = 48, 32, 2048 + 7, 256
    cfg, qk_full, qv_full, qi_fp8_full, qi_sc_full, pt = _make_fixtures(
        jnp, jax.lax, seed=143, kv_num_blocks=kv_blks, p_max=p_max, ht=16, kvh=2, d=256, k_top=128, non_contiguous=True,
    )
    q_tp = jnp.asarray(rng.normal(0.0, 0.25, (t_tp, cfg.num_attention_heads, cfg.head_dim)).astype(np.float32), jnp.bfloat16)
    qi_tp = jnp.asarray(rng.normal(0.0, 0.25, (t_tp, cfg.indexer_n_heads, cfg.indexer_head_dim)).astype(np.float32), jnp.bfloat16)
    pos_tp = jnp.arange(prev, prev + t_tp, dtype=jnp.int32)
    seq_tp = jnp.zeros((t_tp,), jnp.int32)
    val_tp = jnp.ones((t_tp,), jnp.bool_)
    kvl_tp = jnp.array([prev + t_tp], jnp.int32)

    captured: list[tuple[Any, tuple[tuple[int, ...], ...]]] = []
    real_pallas_call = pl.pallas_call

    def _spy_pallas_call(kernel: Any, *, grid_spec: Any, **kw: Any) -> Any:
        runner_fn = real_pallas_call(kernel, grid_spec=grid_spec, **kw)

        def _wrapped(*args: Any) -> Any:
            captured.append((grid_spec, (tuple(args[6].shape), tuple(args[7].shape))))
            return runner_fn(*args)

        return _wrapped

    mesh_tp = Mesh(np.asarray(devs[:2], dtype=object), ("tp",))
    sh_tp_pool = jax.sharding.NamedSharding(mesh_tp, P("tp"))
    sh_tp_q = jax.sharding.NamedSharding(mesh_tp, P(None, "tp", None))
    sh_tp_repl = jax.sharding.NamedSharding(mesh_tp, P())

    with patch.object(pl, "pallas_call", _spy_pallas_call):
        tp_fn = jax.jit(spmd_mesh.shard_map_compat(
            jax,
            lambda ql, qir, qks, qvs, qifs, qiss, tbl, pqr, sqr, vqr, kl: qpa.qsa_paged_attn_forward(
                jax, jnp, jax.lax, cfg, ql, qir, qks, qvs, qifs, qiss, tbl, pqr, sqr, vqr, kl, jnp.int32(t_tp),
                ring_axis="tp", ring_size=2, rank_i32=jax.lax.axis_index("tp"), blocks_per_rank=kv_blks // 2,
            ),
            mesh=mesh_tp,
            in_specs=(P(None, "tp", None), P(), P("tp"), P("tp"), P("tp"), P("tp"), P(), P(), P(), P(), P()),
            out_specs=P(None, "tp", None),
        ))
        out_tp = np.asarray(tp_fn(
            jax.device_put(q_tp, sh_tp_q), jax.device_put(qi_tp, sh_tp_repl),
            jax.device_put(qk_full, sh_tp_pool), jax.device_put(qv_full, sh_tp_pool),
            jax.device_put(qi_fp8_full, sh_tp_pool), jax.device_put(qi_sc_full, sh_tp_pool),
            jax.device_put(pt, sh_tp_repl), jax.device_put(pos_tp, sh_tp_repl),
            jax.device_put(seq_tp, sh_tp_repl), jax.device_put(val_tp, sh_tp_repl),
            jax.device_put(kvl_tp, sh_tp_repl),
        ))

    assert len(captured) >= 1
    gs, (hf_sh, hl_sh) = captured[0]
    assert hf_sh == (2, 1, 128) and hl_sh == (2, 1, 128)
    assert gs.in_specs[3].memory_space is pltpu.HBM and gs.in_specs[4].memory_space is pltpu.HBM
    smem_specs = [s for s in gs.scratch_shapes if s.memory_space is pltpu.SMEM]
    assert len(smem_specs) == 2 and all(tuple(s.shape) == (2, 128) and s.dtype == jnp.int32 for s in smem_specs)
    dma_specs = [s for s in gs.scratch_shapes if s.memory_space is pltpu.SEMAPHORE]
    assert len(dma_specs) == 1 and tuple(dma_specs[0].shape) == (4, 2)

    ref_tp = _dense_qsa_reference_np(
        cfg, np.asarray(q_tp), np.asarray(qi_tp), np.asarray(qk_full), np.asarray(qv_full),
        np.asarray(qi_fp8_full), np.asarray(qi_sc_full), np.asarray(pt),
        np.asarray(pos_tp), np.asarray(seq_tp), np.asarray(val_tp), np.asarray(kvl_tp),
    )
    assert not np.any(np.isnan(out_tp))
    np.testing.assert_allclose(out_tp, ref_tp, atol=2e-2, rtol=2e-2)

    # 2. Multi-chunk SMEM double-buffering (>128 local page steps -> n_hit_chunks=2)
    captured.clear()
    kv_big, p_big, prev_big, t_big = 145, 144, 17800, 256
    cfg_b, qk_b, qv_b, qif_b, qis_b, pt_b = _make_fixtures(
        jnp, jax.lax, seed=199, kv_num_blocks=kv_big, p_max=p_big, ht=8, kvh=2, d=128, k_top=128, non_contiguous=True,
    )
    q_b = jnp.asarray(rng.normal(0.0, 0.2, (t_big, cfg_b.num_attention_heads, cfg_b.head_dim)).astype(np.float32), jnp.bfloat16)
    qi_b = jnp.asarray(rng.normal(0.0, 0.2, (t_big, cfg_b.indexer_n_heads, cfg_b.indexer_head_dim)).astype(np.float32), jnp.bfloat16)
    pos_b = jnp.arange(prev_big, prev_big + t_big, dtype=jnp.int32)
    seq_b = jnp.zeros((t_big,), jnp.int32)
    val_b = jnp.ones((t_big,), jnp.bool_)
    kvl_b = jnp.array([prev_big + t_big], jnp.int32)
    with patch.object(pl, "pallas_call", _spy_pallas_call):
        out_b = np.asarray(jax.jit(lambda q, qi, k, v, qf, qs, tbl, pq, sq, vq, kl: qpa.qsa_paged_attn_forward(
            jax, jnp, jax.lax, cfg_b, q, qi, k, v, qf, qs, tbl, pq, sq, vq, kl, jnp.int32(t_big),
            ring_axis=None, ring_size=1, rank_i32=jnp.int32(0), blocks_per_rank=kv_big,
        ))(q_b, qi_b, qk_b, qv_b, qif_b, qis_b, pt_b, pos_b, seq_b, val_b, kvl_b))
    assert captured[0][1] == ((2, 2, 128), (2, 2, 128))
    ref_b = _dense_qsa_reference_np(
        cfg_b, np.asarray(q_b), np.asarray(qi_b), np.asarray(qk_b), np.asarray(qv_b),
        np.asarray(qif_b), np.asarray(qis_b), np.asarray(pt_b),
        np.asarray(pos_b), np.asarray(seq_b), np.asarray(val_b), np.asarray(kvl_b),
    )
    assert not np.any(np.isnan(out_b))
    np.testing.assert_allclose(out_b, ref_b, atol=2e-2, rtol=2e-2)


def test_qsa_paged_attn_p3_inactive_cp_rank_skip_and_p1_packed_cold_prompts(tmp_path: Path) -> None:
    """Verify P3 inactive CP rank ring-skip parity and P1 packed cold prompts parity + zero-recompile + per-slot states."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, PartitionSpec as P

    rng = np.random.default_rng(211)
    kv_blks, p_max, prev, t_cp = 64, 32, 2048 + 3, 512
    bpr = kv_blks // 8
    cfg, qk_f, qv_f, qif_f, qis_f, pt = _make_fixtures(
        jnp, jax.lax, seed=211, kv_num_blocks=kv_blks, p_max=p_max, ht=16, kvh=2, k_top=128, non_contiguous=False,
    )
    q_cp = jnp.asarray(rng.normal(0.0, 0.25, (t_cp, cfg.num_attention_heads, cfg.head_dim)).astype(np.float32), jnp.bfloat16)
    qi_cp = jnp.asarray(rng.normal(0.0, 0.25, (t_cp, cfg.indexer_n_heads, cfg.indexer_head_dim)).astype(np.float32), jnp.bfloat16)
    # Only ranks 0..1 have valid Q tokens (128 tokens); ranks 2..7 are all padding (valid_q=False)
    pos_np = np.zeros((t_cp,), dtype=np.int32)
    pos_np[:128] = np.arange(prev, prev + 128, dtype=np.int32)
    val_np = np.zeros((t_cp,), dtype=bool)
    val_np[:128] = True
    seq_cp = jnp.zeros((t_cp,), jnp.int32)
    kvl_cp = jnp.array([prev + 128], jnp.int32)
    mesh_cp = Mesh(np.asarray(devs[:8], dtype=object), ("cp",))
    sh_pool, sh_tok, sh_repl = jax.sharding.NamedSharding(mesh_cp, P("cp")), jax.sharding.NamedSharding(mesh_cp, P("cp")), jax.sharding.NamedSharding(mesh_cp, P())
    cp_fn = jax.jit(spmd_mesh.shard_map_compat(
        jax,
        lambda ql, qil, qks, qvs, qifs, qiss, tbl, pql, sql, vql, kvl: qpa.qsa_paged_attn_forward(
            jax, jnp, jax.lax, cfg, ql, qil, qks, qvs, qifs, qiss, tbl, pql, sql, vql, kvl, jnp.int32(t_cp),
            ring_axis="cp", ring_size=8, rank_i32=jax.lax.axis_index("cp"), blocks_per_rank=bpr,
        ),
        mesh=mesh_cp,
        in_specs=(P("cp", None, None), P("cp", None, None), P("cp"), P("cp"), P("cp"), P("cp"), P(), P("cp"), P("cp"), P("cp"), P()),
        out_specs=P("cp", None, None),
    ))
    out_cp = np.asarray(cp_fn(
        jax.device_put(q_cp, sh_tok), jax.device_put(qi_cp, sh_tok),
        jax.device_put(qk_f, sh_pool), jax.device_put(qv_f, sh_pool),
        jax.device_put(qif_f, sh_pool), jax.device_put(qis_f, sh_pool),
        jax.device_put(pt, sh_repl), jax.device_put(jnp.asarray(pos_np), sh_tok),
        jax.device_put(seq_cp, sh_tok), jax.device_put(jnp.asarray(val_np), sh_tok),
        jax.device_put(kvl_cp, sh_repl),
    ))
    ref_cp = _dense_qsa_reference_np(
        cfg, np.asarray(q_cp), np.asarray(qi_cp), np.asarray(qk_f), np.asarray(qv_f),
        np.asarray(qif_f), np.asarray(qis_f), np.asarray(pt),
        pos_np, np.asarray(seq_cp), val_np, np.asarray(kvl_cp),
    )
    np.testing.assert_allclose(out_cp[:128], ref_cp[:128], atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(out_cp[128:], 0.0, atol=0.0)

    # P1: Packed cold prompts (prev == 0) in Qwen38SpmdPrefill -> 0 compiles, exact output & per-slot state parity
    m_cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_p1_pack"), m_cfg, seed=311)
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        from rtp_llm.tpu.worker.models.qwen38 import pools_store, weights_pools as qwl

        devs4 = devs[:4]
        dw = qwl.load_qwen38_device_weights(ckpt, m_cfg, devices=devs4, ple_placement="cpu", verify=False)
        sw = qwl.DeviceLeafSegmentWeights(dw, m_cfg, projection_merged=True)
        mesh4 = Mesh(np.asarray(devs4, dtype=object).reshape(4, 1, 1), ("cp", "tp", "ep"))
        store = pools_store.Qwen38PoolStore(
            m_cfg, jnp, state_slots=8, ple_slots=8, kv_num_blocks=64, page_tokens=16,
            arrays=None, put=jax.device_put, device_of=sw.device_of, jax_mod=jax, mesh=mesh4, pool_axis="cp",
        )
        spmd_cp = qcfg.parse_spmd_config({"prefill_parallel_mode": "cp_ep", "prefill_token_buckets": [32, 64]}, visible_devices=4)
        pf = prefill_spmd.Qwen38SpmdPrefill(m_cfg, sw, store, spmd_cp, devices=devs4, gmm_fn=qck.ep_jax_gmm)
        pf.warmup((32, 64), capture_aux=(False,))
        n_exec0 = int(pf.stats()["layer_compile"]["unique_executables"])

        t0 = tuple(range(1, 11))
        t1 = tuple(range(15, 27))
        t2 = tuple(range(30, 39))
        # Individual serial reference on slots 4, 5, 6
        steps0 = pf._steps
        ref_outs = []
        for idx_s, (tk, sl_r, pg) in enumerate(((t0, 4, (1,)), (t1, 5, (2,)), (t2, 6, (3,)))):
            b1 = qck.q38_batch(tk, tuple(range(len(tk))), (0,), (len(tk),), (0, len(tk)), (pg,), "prefill")
            ref_outs.append(np.asarray(pf.forward(b1, [sl_r], last_only=False)))
        assert pf._steps == steps0 + 3
        ref_cat = np.concatenate(ref_outs, axis=0)
        ref_last = np.stack([r[-1] for r in ref_outs], axis=0)

        # Packed batch (prev == 0, sum = 31 <= 32, len = 3 <= s_max) on slots 1, 2, 3 -> 1 single _forward_single step!
        b_pack = qck.q38_batch(
            t0 + t1 + t2,
            tuple(range(len(t0))) + tuple(range(len(t1))) + tuple(range(len(t2))),
            (0, 0, 0),
            (len(t0), len(t1), len(t2)),
            (0, len(t0), len(t0) + len(t1), len(t0) + len(t1) + len(t2)),
            ((4,), (5,), (6,)),
            "prefill",
        )
        steps_before = pf._steps
        out_pack = np.asarray(pf.forward(b_pack, [1, 2, 3], last_only=False))
        assert pf._steps == steps_before + 1
        out_pack_last = np.asarray(pf.forward(b_pack, [1, 2, 3], last_only=True))
        assert int(pf.stats()["layer_compile"]["unique_executables"]) == n_exec0
        assert cos_sim(out_pack, ref_cat) >= 0.999
        np.testing.assert_allclose(out_pack, ref_cat, atol=2e-2, rtol=2e-2)
        np.testing.assert_allclose(out_pack_last, ref_last, atol=2e-2, rtol=2e-2)

        # Verify per-slot final GDN conv/rec, PLE conv, and QSA ring states match individual runs!
        for sl_p, sl_r in ((1, 4), (2, 5), (3, 6)):
            snap_p, snap_r = store.snapshot_slot(sl_p), store.snapshot_slot(sl_r)
            for lyr in m_cfg.gdn_layers:
                np.testing.assert_allclose(snap_p.gdn_conv[lyr], snap_r.gdn_conv[lyr], atol=2e-2, rtol=2e-2)
                np.testing.assert_allclose(snap_p.gdn_recurrent[lyr], snap_r.gdn_recurrent[lyr], atol=2e-2, rtol=2e-2)
            for lyr in m_cfg.ple_layers:
                np.testing.assert_allclose(snap_p.ple_conv[lyr], snap_r.ple_conv[lyr], atol=2e-2, rtol=2e-2)
            for lyr in m_cfg.full_attn_layers:
                np.testing.assert_allclose(snap_p.qsa_ring[lyr], snap_r.qsa_ring[lyr], atol=2e-2, rtol=2e-2)
            assert pf._history[sl_p] == pf._history[sl_r]


def test_qsa_paged_attn_active_page_bucketing_and_small_kv_gather_parity() -> None:
    """Verify p_max>=256 active-page bucketing shrinks SAL work and <=64-page CP uses single-step psum parity."""
    jax, jnp, devs = require_jax(4)
    from jax.sharding import Mesh, PartitionSpec as P

    rng = np.random.default_rng(317)
    kv_blks, p_max, s_max, t_cp = 128, 256, 4, 256
    bpr = kv_blks // 4
    cfg, qk_f, qv_f, qif_f, qis_f, pt = _make_fixtures(
        jnp, jax.lax, seed=317, kv_num_blocks=kv_blks, p_max=p_max, s_max=s_max, ht=8, kvh=2, k_top=128, non_contiguous=True,
    )
    q_cp = jnp.asarray(rng.normal(0.0, 0.25, (t_cp, cfg.num_attention_heads, cfg.head_dim)).astype(np.float32), jnp.bfloat16)
    qi_cp = jnp.asarray(rng.normal(0.0, 0.25, (t_cp, cfg.indexer_n_heads, cfg.indexer_head_dim)).astype(np.float32), jnp.bfloat16)
    seq_cp = jnp.zeros((t_cp,), jnp.int32)
    val_cp = jnp.ones((t_cp,), jnp.bool_)
    mesh_cp = Mesh(np.asarray(devs[:4], dtype=object), ("cp",))
    sh_pool, sh_tok, sh_repl = jax.sharding.NamedSharding(mesh_cp, P("cp")), jax.sharding.NamedSharding(mesh_cp, P("cp")), jax.sharding.NamedSharding(mesh_cp, P())

    fn = jax.jit(spmd_mesh.shard_map_compat(
        jax,
        lambda ql, qil, qks, qvs, qifs, qiss, tbl, pql, sql, vql, kvl: qpa.qsa_paged_attn_forward(
            jax, jnp, jax.lax, cfg, ql, qil, qks, qvs, qifs, qiss, tbl, pql, sql, vql, kvl, jnp.int32(t_cp),
            ring_axis="cp", ring_size=4, rank_i32=jax.lax.axis_index("cp"), blocks_per_rank=bpr,
        ),
        mesh=mesh_cp,
        in_specs=(P("cp", None, None), P("cp", None, None), P("cp"), P("cp"), P("cp"), P("cp"), P(), P("cp"), P("cp"), P("cp"), P()),
        out_specs=P("cp", None, None),
    ))
    sal_shapes: list[tuple[int, ...]] = []
    orig_pack = qpa.pack_page_table_to_sal

    def _spy_pack(*a: Any, **kw: Any) -> Any:
        out_s = orig_pack(*a, **kw)
        sal_shapes.append(tuple(out_s.shape))
        return out_s

    with patch.object(qpa, "pack_page_table_to_sal", _spy_pack):
        for prev in (512, 2304):
            pos_cp = jnp.arange(prev, prev + t_cp, dtype=jnp.int32)
            kvl_cp = jnp.array([prev + t_cp, 0, 0, 0], jnp.int32)
            out = np.asarray(fn(
                jax.device_put(q_cp, sh_tok), jax.device_put(qi_cp, sh_tok),
                jax.device_put(qk_f, sh_pool), jax.device_put(qv_f, sh_pool),
                jax.device_put(qif_f, sh_pool), jax.device_put(qis_f, sh_pool),
                jax.device_put(pt, sh_repl), jax.device_put(pos_cp, sh_tok),
                jax.device_put(seq_cp, sh_tok), jax.device_put(val_cp, sh_tok),
                jax.device_put(kvl_cp, sh_repl),
            ))
            ref = _dense_qsa_reference_np(
                cfg, np.asarray(q_cp), np.asarray(qi_cp), np.asarray(qk_f), np.asarray(qv_f),
                np.asarray(qif_f), np.asarray(qis_f), np.asarray(pt),
                np.asarray(pos_cp), np.asarray(seq_cp), np.asarray(val_cp), np.asarray(kvl_cp),
            )
            np.testing.assert_allclose(out, ref, atol=2e-2, rtol=2e-2)

    assert int(fn._cache_size()) == 1
    assert any(sh[0] == 2 for sh in sal_shapes) and sal_shapes[-1][0] == (s_max * p_max) // 16
