# -*- coding: utf-8 -*-
"""Standalone 8-device CPU-JAX tests for Qwen3.8 TP dense sharding, FP8 per-shard quant, and Megatron-SP."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from _test_helpers import cos_sim, require_jax
from rtp_llm.tpu.worker.models.qwen38 import batch_types, tp_dense_sharding as tds
from rtp_llm.tpu.worker.modules.base import linear as lin_mod, norms
from rtp_llm.tpu.worker.runtime import spmd_mesh


def _shard_nbytes_sum(arrs: List[Any], rank: int) -> int:
    total = 0
    for a in arrs:
        if a is None:
            continue
        sh = a.addressable_shards[rank].data
        total += int(sh.size) * int(sh.dtype.itemsize)
    return total


def _make_synthetic_layers(
    rng: np.random.Generator,
    *,
    hidden: int = 1024,
    nk: int = 8,
    nv: int = 16,
    dk: int = 128,
    dv: int = 128,
    ht: int = 16,
    kvh: int = 2,
    d: int = 128,
    ni: int = 7,
    di: int = 128,
    shared_inter: int = 1024,
) -> List[batch_types.SegmentLayer]:
    norm_w = lambda sz: np.ones((sz,), dtype=np.float32)
    rand_w = lambda sh: (rng.normal(0.0, 0.04, sh)).astype(np.float32)
    hc = batch_types.HyperConnectionWeights(norm_w(hidden * 2), rand_w((16, hidden * 2)), rand_w((hidden * 2, 16)), rand_w((2, hidden * 2)))
    kd, vd = nk * dk, nv * dv
    gdn_w = batch_types.GdnLayerWeights(
        in_proj_qkv=rand_w((2 * kd + vd, hidden)),
        in_proj_z=rand_w((vd, hidden)),
        in_proj_a=rand_w((nv, hidden)),
        in_proj_b=rand_w((nv, hidden)),
        out_proj=rand_w((hidden, vd)),
        conv1d=rand_w((2 * kd + vd, 1, 4)),
        A_log=rng.uniform(-0.5, 0.5, (nv,)).astype(np.float32),
        dt_bias=rand_w((nv,)),
        norm=norm_w(dv),
    )
    qsa_w = batch_types.QsaLayerWeights(
        q_proj=rand_w((ht * 2 * d, hidden)),
        k_proj=rand_w((kvh * d, hidden)),
        v_proj=rand_w((kvh * d, hidden)),
        o_proj=rand_w((hidden, ht * d)),
        q_norm=norm_w(d),
        k_norm=norm_w(d),
        indexer=batch_types.QsaIndexerWeights(
            index_qk_proj=rand_w(((ni + 1) * di, hidden)),
            q_layernorm=norm_w(di),
            k_layernorm=norm_w(di),
        ),
    )
    moe0 = batch_types.MoeLayerWeights(
        gate=rand_w((4, hidden)),
        experts={},
        shared=(rand_w((shared_inter, hidden)), rand_w((shared_inter, hidden)), rand_w((hidden, shared_inter))),
        shared_gate=rand_w((1, hidden)),
    )
    moe1 = batch_types.MoeLayerWeights(
        gate=rand_w((4, hidden)),
        experts={},
        shared=(rand_w((shared_inter, hidden)), rand_w((shared_inter, hidden)), rand_w((hidden, shared_inter))),
        shared_gate=rand_w((1, hidden)),
    )
    return [
        batch_types.SegmentLayer(0, None, hc, hc, moe0, None, gdn=gdn_w),
        batch_types.SegmentLayer(1, None, hc, hc, moe1, None, qsa=qsa_w),
    ]


def test_tp_dense_sharding_pack_fp8_and_memory_reduction_8dev() -> None:
    """Pack & shard GDN/QSA/shared/embed across tp=8, verify FP8 constraints and ~8x per-chip memory saving."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, PartitionSpec as P

    mesh = Mesh(np.asarray(devs[:8], dtype=object), ("tp",))
    rng = np.random.default_rng(20261202)
    hidden, nk, nv, dk, dv = 1024, 8, 16, 128, 128
    ht, kvh, d, ni, di, shared_inter = 16, 2, 128, 7, 128, 1024
    layers = _make_synthetic_layers(
        rng, hidden=hidden, nk=nk, nv=nv, dk=dk, dv=dv, ht=ht, kvh=kvh, d=d, ni=ni, di=di, shared_inter=shared_inter,
    )
    scache: Dict[Any, Any] = {}
    pack = tds.build_tp_fp8_dense_stacks(layers, mesh, P, 8, jax, jnp, scache, dense_fp8=True)

    assert len(pack.tp_layers) == 2
    assert pack.qsa_kvi_sharded is False  # kvh=2 < tp=8 -> replicated P()
    assert pack.fp8_c_stack and pack.fp8_g_stack and pack.fp8_q_stack

    l0, l1 = pack.tp_layers[0], pack.tp_layers[1]
    assert tuple(l0.gdn_qkvz_w.sharding.spec) == ("tp", None)
    assert tuple(l0.gdn_ba_w.sharding.spec) == ("tp", None)
    assert tuple(l0.gdn_o_w.sharding.spec) == (None, "tp")
    assert tuple(l0.gdn_o_f8[1].sharding.spec) == ()
    assert tuple(l1.qsa_q_w.sharding.spec) == ("tp", None)
    assert tuple(l1.qsa_kvi_w.sharding.spec) == ()
    assert tuple(l1.qsa_o_w.sharding.spec) == (None, "tp")
    assert tuple(l0.shared_gu_w.sharding.spec) == ("tp", None)
    assert tuple(l0.shared_dn_w.sharding.spec) == (None, "tp")

    # Every FP8 shard must satisfy n_out_loc % 128 == 0 and n_in_loc % 128 == 0
    for f8 in (l0.gdn_qkvz_f8, l0.gdn_o_f8, l1.qsa_q_f8, l1.qsa_kvi_f8, l1.qsa_o_f8, l0.shared_gu_f8, l0.shared_dn_f8):
        assert f8 is not None
        sh = f8[0].addressable_shards[0].data.shape
        assert int(sh[0]) % 128 == 0 and int(sh[1]) % 128 == 0

    # Shard embedding vocab=4096 across tp=8
    embed_np = (rng.normal(0.0, 0.04, (4096, hidden))).astype(np.float32)
    embed_sh, vocab_loc = tds.shard_embed_vocab_tp(embed_np, mesh, P, 8, jax)
    assert vocab_loc == 512 and tuple(embed_sh.sharding.spec) == ("tp", None)

    # Verify ~8x per-chip memory reduction on sharded BF16 weights + embedding vs replicated
    sharded_arrs = [
        l0.gdn_qkvz_w, l0.gdn_ba_w, l0.gdn_o_w,
        l1.qsa_q_w, l1.qsa_o_w,
        l0.shared_gu_w, l0.shared_dn_w,
        l1.shared_gu_w, l1.shared_dn_w,
        embed_sh,
    ]
    repl_bytes = sum(int(a.size) * int(a.dtype.itemsize) for a in sharded_arrs)
    chip0_bytes = _shard_nbytes_sum(sharded_arrs, 0)
    assert repl_bytes == chip0_bytes * 8

    # Including replicated qsa_kvi_w (since kvh < tp=8), 4-layer 3:1 GDN:QSA block + vocab=16384 achieves ~7.7x reduction
    layers_4 = _make_synthetic_layers(
        rng, hidden=hidden, nk=nk, nv=nv, dk=dk, dv=dv, ht=ht, kvh=kvh, d=d, ni=ni, di=di, shared_inter=shared_inter,
    )
    layers_4 = [layers_4[0], layers_4[0], layers_4[0], layers_4[1]]
    pack_4 = tds.build_tp_fp8_dense_stacks(layers_4, mesh, P, 8, jax, jnp, scache, dense_fp8=True)
    embed_big, _ = tds.shard_embed_vocab_tp((rng.normal(0.0, 0.04, (16384, hidden))).astype(np.float32), mesh, P, 8, jax)
    sharded_4 = [embed_big]
    for ly in pack_4.tp_layers:
        sharded_4.extend([ly.shared_gu_w, ly.shared_dn_w])
        if ly.gdn_qkvz_w is not None:
            sharded_4.extend([ly.gdn_qkvz_w, ly.gdn_ba_w, ly.gdn_o_w])
        if ly.qsa_q_w is not None:
            sharded_4.extend([ly.qsa_q_w, ly.qsa_o_w])
    all_chip0 = _shard_nbytes_sum(sharded_4 + [pack_4.tp_layers[3].qsa_kvi_w], 0)
    all_repl = sum(int(a.size) * int(a.dtype.itemsize) for a in sharded_4) + int(pack_4.tp_layers[3].qsa_kvi_w.size) * int(pack_4.tp_layers[3].qsa_kvi_w.dtype.itemsize)
    assert all_repl / all_chip0 >= 6.5

    # Verify kvh % tp == 0 shards qsa_kvi_w across P("tp", None) and nk < tp packs cleanly
    layers_kvh8 = _make_synthetic_layers(rng, hidden=256, nk=4, nv=16, dk=32, dv=32, ht=16, kvh=8, d=32, ni=2, di=32, shared_inter=128)
    pack_kvh8 = tds.build_tp_fp8_dense_stacks(layers_kvh8, mesh, P, 8, jax, jnp, scache, dense_fp8=True)
    assert pack_kvh8.qsa_kvi_sharded is True
    assert tuple(pack_kvh8.tp_layers[1].qsa_kvi_w.sharding.spec) == ("tp", None)

    # Verify mixed & non-128-aligned shards cleanly quantize only 128-aligned projections
    layers_512 = _make_synthetic_layers(rng, hidden=256, nk=8, nv=16, dk=16, dv=16, ht=16, kvh=2, d=16, ni=2, di=16, shared_inter=512)
    pack_512 = tds.build_tp_fp8_dense_stacks(layers_512, mesh, P, 8, jax, jnp, scache, dense_fp8=True)
    assert pack_512.tp_layers[0].shared_gu_f8 is not None  # shard (128, 256)
    assert pack_512.tp_layers[0].shared_dn_f8 is None  # shard (256, 64)

    layers_256 = _make_synthetic_layers(rng, hidden=256, nk=8, nv=16, dk=16, dv=16, ht=16, kvh=2, d=16, ni=2, di=16, shared_inter=256)
    pack_256 = tds.build_tp_fp8_dense_stacks(layers_256, mesh, P, 8, jax, jnp, scache, dense_fp8=True)
    assert pack_256.tp_layers[0].shared_gu_f8 is None  # shard (64, 256)
    assert pack_256.tp_layers[0].shared_dn_f8 is None  # shard (256, 32)


def test_tp_sp_forward_parity_fp8_vs_replicated_bf16_8dev() -> None:
    """Verify Megatron-SP h P('tp', None) + sharded FP8 dense projections match replicated BF16 (cosine > 0.999)."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.asarray(devs[:8], dtype=object), ("tp",))
    rng = np.random.default_rng(99)
    hidden, nk, nv, dk, dv = 1024, 8, 16, 128, 128
    ht, kvh, d, ni, di, shared_inter = 16, 2, 128, 7, 128, 1024
    layers = _make_synthetic_layers(
        rng, hidden=hidden, nk=nk, nv=nv, dk=dk, dv=dv, ht=ht, kvh=kvh, d=d, ni=ni, di=di, shared_inter=shared_inter,
    )
    tp_sz = 8
    pack = tds.build_tp_fp8_dense_stacks(layers, mesh, P, tp_sz, jax, jnp, {}, dense_fp8=True)
    l0, l1 = pack.tp_layers[0], pack.tp_layers[1]

    # 1. Vocab-sharded embed lookup -> Megatron-SP tokens P("tp", None)
    t_len = 16
    vocab = 4096
    embed_np = (rng.normal(0.0, 0.05, (vocab, hidden))).astype(np.float32)
    embed_sh, vocab_loc = tds.shard_embed_vocab_tp(embed_np, mesh, P, tp_sz, jax)
    ids_np = rng.integers(0, vocab, size=(t_len,), dtype=np.int32)
    ids_d = spmd_mesh.put_host_array_to_global_sharding(jax, ids_np, ids_np.shape, NamedSharding(mesh, P()))

    emb_sp = spmd_mesh.shard_map_compat(
        jax,
        lambda emb, ids: tds.tp_sp_embed_lookup(jnp, jax.lax, emb, ids, jax.lax.axis_index("tp"), vocab_loc, "tp"),
        mesh=mesh, in_specs=(P("tp", None), P()), out_specs=P("tp", None),
    )(embed_sh, ids_d)
    assert tuple(emb_sp.sharding.spec) == ("tp", None)
    assert tuple(emb_sp.addressable_shards[0].data.shape) == (t_len // tp_sz, hidden)
    np.testing.assert_allclose(np.asarray(emb_sp), embed_np[ids_np], atol=1e-6)

    # 2. Sharded FP8 + Megatron-SP GDN projection & output vs unsharded BF16 reference
    w_gdn = layers[0].gdn
    h_np = (rng.normal(0.0, 0.25, (t_len, hidden))).astype(np.float32)
    h_sp = spmd_mesh.put_host_array_to_global_sharding(jax, h_np, h_np.shape, NamedSharding(mesh, P("tp", None)))
    sg_w = spmd_mesh.place_replicated(jax, layers[0].moe_w.shared_gate, mesh, dtype=jnp.float32)

    kd, vd = nk * dk, nv * dv
    nkl, nvl = nk // tp_sz, nv // tp_sz
    kdl, vdl = nkl * dk, nvl * dv

    def _run_gdn_sp(h_loc: Any, qkvz_w: Any, qkvz_q: Any, qkvz_s: Any, ba_w: Any, o_w: Any, o_q: Any, o_s: Any) -> Tuple[Any, Any]:
        h_all = tds.tp_sp_allgather(jax.lax, h_loc, "tp", tp_sz)
        qkvz_dot = lin_mod.fp8_dense_dot(h_all, qkvz_w, (qkvz_q, qkvz_s), lax=jax.lax, jnp=jnp)
        qkvz_w8 = lin_mod.fp8_decode_linear_w8a16(h_all, qkvz_q, qkvz_s, w_is_nk=True, out_dtype=jnp.float32, jnp=jnp, lax=jax.lax)
        ba = lin_mod.bf16_dot(h_all, ba_w, lax=jax.lax, jnp=jnp)
        core_l = qkvz_w8[:, 2 * kdl : 2 * kdl + vdl] * norms.sigmoid(ba[:, :nvl], jnp=jnp).repeat(dv, axis=-1)
        gate_l = norms.sigmoid(qkvz_w8[:, 2 * kdl + vdl :], jnp=jnp)
        act_l = (core_l * gate_l).astype(jnp.bfloat16)
        o_part_w8 = lin_mod.fp8_decode_linear_w8a16(act_l, o_q, o_s, w_is_nk=True, out_dtype=jnp.float32, jnp=jnp, lax=jax.lax)
        o_part_dot = lin_mod.fp8_dense_dot(act_l, o_w, (o_q, o_s), lax=jax.lax, jnp=jnp)
        return (
            tds.tp_row_reduce_scatter(jax.lax, o_part_w8, "tp", tp_sz),
            tds.tp_row_reduce_scatter(jax.lax, o_part_dot, "tp", tp_sz),
        )

    out_gdn_w8, out_gdn_dot = spmd_mesh.shard_map_compat(
        jax, _run_gdn_sp, mesh=mesh,
        in_specs=(P("tp", None), P("tp", None), P("tp", None), P("tp"), P("tp", None), P(None, "tp"), P(None, "tp"), P()),
        out_specs=(P("tp", None), P("tp", None)),
    )(h_sp, l0.gdn_qkvz_w, l0.gdn_qkvz_f8[0], l0.gdn_qkvz_f8[1], l0.gdn_ba_w, l0.gdn_o_w, l0.gdn_o_f8[0], l0.gdn_o_f8[1])

    qkv_ref = lin_mod.bf16_dot(jnp.asarray(h_np), jnp.asarray(w_gdn.in_proj_qkv), lax=jax.lax, jnp=jnp)
    z_ref = lin_mod.bf16_dot(jnp.asarray(h_np), jnp.asarray(w_gdn.in_proj_z), lax=jax.lax, jnp=jnp)
    b_ref = lin_mod.bf16_dot(jnp.asarray(h_np), jnp.asarray(w_gdn.in_proj_b), lax=jax.lax, jnp=jnp)
    core_ref = qkv_ref[:, 2 * kd :] * norms.sigmoid(b_ref, jnp=jnp).repeat(dv, axis=-1)
    gdn_ref = lin_mod.bf16_dot((core_ref * norms.sigmoid(z_ref, jnp=jnp)).astype(jnp.bfloat16), jnp.asarray(w_gdn.out_proj), lax=jax.lax, jnp=jnp)
    assert cos_sim(np.asarray(out_gdn_w8), np.asarray(gdn_ref)) > 0.999
    assert cos_sim(np.asarray(out_gdn_dot), np.asarray(gdn_ref)) > 0.999

    # 3. Sharded FP8 + Megatron-SP QSA projection & output vs unsharded BF16 reference
    w_qsa = layers[1].qsa
    ht_loc = ht // tp_sz
    kvh_d = kvh * d

    def _run_qsa_sp(h_loc: Any, qw: Any, qq: Any, qs: Any, kvi_w: Any, kvi_q: Any, kvi_s: Any, ow: Any, oq: Any, os_: Any) -> Tuple[Any, Any]:
        h_all = tds.tp_sp_allgather(jax.lax, h_loc, "tp", tp_sz)
        q_w8 = lin_mod.fp8_decode_linear_w8a16(h_all, qq, qs, w_is_nk=True, out_dtype=jnp.float32, jnp=jnp, lax=jax.lax)
        kvi_w8 = lin_mod.fp8_decode_linear_w8a16(h_all, kvi_q, kvi_s, w_is_nk=True, out_dtype=jnp.float32, jnp=jnp, lax=jax.lax)
        q_dot = lin_mod.fp8_dense_dot(h_all, qw, (qq, qs), lax=jax.lax, jnp=jnp)
        q_att = q_w8.reshape(t_len, ht_loc, 2 * d)[..., :d] * norms.sigmoid(kvi_w8[:, :kvh_d].mean(-1)[:, None, None], jnp=jnp)
        q_dot_att = q_dot.reshape(t_len, ht_loc, 2 * d)[..., :d] * norms.sigmoid(
            lin_mod.fp8_dense_dot(h_all, kvi_w, (kvi_q, kvi_s), lax=jax.lax, jnp=jnp)[:, :kvh_d].mean(-1)[:, None, None], jnp=jnp
        )
        o_w8 = lin_mod.fp8_decode_linear_w8a16(q_att.reshape(t_len, ht_loc * d).astype(jnp.bfloat16), oq, os_, w_is_nk=True, out_dtype=jnp.float32, jnp=jnp, lax=jax.lax)
        o_dot = lin_mod.fp8_dense_dot(q_dot_att.reshape(t_len, ht_loc * d).astype(jnp.bfloat16), ow, (oq, os_), lax=jax.lax, jnp=jnp)
        return tds.tp_row_reduce_scatter(jax.lax, o_w8, "tp", tp_sz), tds.tp_row_reduce_scatter(jax.lax, o_dot, "tp", tp_sz)

    out_qsa_w8, out_qsa_dot = spmd_mesh.shard_map_compat(
        jax, _run_qsa_sp, mesh=mesh,
        in_specs=(P("tp", None), P("tp", None), P("tp", None), P("tp"), P(), P(), P(), P(None, "tp"), P(None, "tp"), P()),
        out_specs=(P("tp", None), P("tp", None)),
    )(h_sp, l1.qsa_q_w, l1.qsa_q_f8[0], l1.qsa_q_f8[1], l1.qsa_kvi_w, l1.qsa_kvi_f8[0], l1.qsa_kvi_f8[1], l1.qsa_o_w, l1.qsa_o_f8[0], l1.qsa_o_f8[1])

    q_ref = lin_mod.bf16_dot(jnp.asarray(h_np), jnp.asarray(w_qsa.q_proj), lax=jax.lax, jnp=jnp).reshape(t_len, ht, 2 * d)[..., :d]
    k_ref = lin_mod.bf16_dot(jnp.asarray(h_np), jnp.asarray(w_qsa.k_proj), lax=jax.lax, jnp=jnp)
    qsa_ref = lin_mod.bf16_dot((q_ref * norms.sigmoid(k_ref.mean(-1)[:, None, None], jnp=jnp)).reshape(t_len, ht * d).astype(jnp.bfloat16), jnp.asarray(w_qsa.o_proj), lax=jax.lax, jnp=jnp)
    assert cos_sim(np.asarray(out_qsa_w8), np.asarray(qsa_ref)) > 0.999
    assert cos_sim(np.asarray(out_qsa_dot), np.asarray(qsa_ref)) > 0.999

    # 4. Shared MLP Megatron-SP helper (both fp8_dense_dot and W8A16 FP8) vs unsharded BF16 reference
    inter_loc = shared_inter // tp_sz

    def _run_shared_sp(h_loc: Any, gu_w: Any, gu_q: Any, gu_s: Any, dn_w: Any, dn_q: Any, dn_s: Any, sgate: Any) -> Tuple[Any, Any]:
        tl_sp = tds.TpDenseShardedLayer(
            None, None, None, None, None, None, None, None, None, None, None,
            gu_w, (gu_q, gu_s), dn_w, (dn_q, dn_s),
        )
        y_dot = tds.tp_sp_shared_mlp_forward(jnp, jax.lax, h_loc, tl_sp, sgate, inter_loc=inter_loc, tp_axis="tp", tp_size=tp_sz, use_fp8=True)
        m_all = tds.tp_sp_allgather(jax.lax, h_loc, "tp", tp_sz)
        gu = lin_mod.fp8_decode_linear_w8a16(m_all, gu_q, gu_s, w_is_nk=True, out_dtype=jnp.float32, jnp=jnp, lax=jax.lax)
        sg, su = gu[:, :inter_loc], gu[:, inter_loc:]
        act = (sg * norms.sigmoid(sg, jnp=jnp)).astype(jnp.bfloat16) * su.astype(jnp.bfloat16)
        dn_p = lin_mod.fp8_decode_linear_w8a16(act, dn_q, dn_s, w_is_nk=True, out_dtype=jnp.float32, jnp=jnp, lax=jax.lax)
        y_w8 = tds.tp_row_reduce_scatter(jax.lax, dn_p, "tp", tp_sz) * norms.sigmoid(lin_mod.bf16_dot(h_loc, sgate, lax=jax.lax, jnp=jnp), jnp=jnp)
        return y_dot, y_w8

    sh_dot, sh_w8 = spmd_mesh.shard_map_compat(
        jax, _run_shared_sp, mesh=mesh,
        in_specs=(P("tp", None), P("tp", None), P("tp", None), P("tp"), P(None, "tp"), P(None, "tp"), P(), P()),
        out_specs=(P("tp", None), P("tp", None)),
    )(h_sp, l0.shared_gu_w, l0.shared_gu_f8[0], l0.shared_gu_f8[1], l0.shared_dn_w, l0.shared_dn_f8[0], l0.shared_dn_f8[1], sg_w)

    sh_g, sh_u, sh_d = layers[0].moe_w.shared
    sg_r = lin_mod.bf16_dot(jnp.asarray(h_np), jnp.asarray(sh_g), lax=jax.lax, jnp=jnp)
    su_r = lin_mod.bf16_dot(jnp.asarray(h_np), jnp.asarray(sh_u), lax=jax.lax, jnp=jnp)
    sh_ref = lin_mod.bf16_dot((sg_r * norms.sigmoid(sg_r, jnp=jnp)).astype(jnp.bfloat16) * su_r.astype(jnp.bfloat16), jnp.asarray(sh_d), lax=jax.lax, jnp=jnp) * norms.sigmoid(lin_mod.bf16_dot(jnp.asarray(h_np), jnp.asarray(layers[0].moe_w.shared_gate), lax=jax.lax, jnp=jnp), jnp=jnp)
    assert cos_sim(np.asarray(sh_w8), np.asarray(sh_ref)) > 0.998
    assert cos_sim(np.asarray(sh_dot), np.asarray(sh_ref)) > 0.999


def test_pd_kv_wire_concurrent_read_vs_donate_delete_and_tp1_parity() -> None:
    """Verify kv_wire_read snapshots non-aliased device slices under _rs_pool_lock, skips lock on D2H, and fast-paths tp=1."""
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.models.qwen38 import pd_kv_wire
    from rtp_llm.tpu.worker.runtime import pd_wire

    jax, jnp, devs = require_jax(2)
    mesh = Mesh(np.asarray(devs[:2], dtype=object), ("cp",))
    pool_sh = NamedSharding(mesh, P("cp"))
    nv, nk, dk, dv, km1 = 4, 2, 8, 8, 3
    g_dim = 2 * nk * dk + nv * dv
    rng = np.random.default_rng(20261203)
    rec_np = rng.normal(0.0, 0.2, (4, nv, dk, dv)).astype(np.float32)
    conv_np = rng.normal(0.0, 0.2, (4, g_dim, km1)).astype(np.float32)
    idx_np = rng.normal(0.0, 0.2, (4, 2, 8)).astype(np.float32)

    rec_dev = jax.device_put(jnp.asarray(rec_np), pool_sh)
    conv_dev = jax.device_put(jnp.asarray(conv_np), pool_sh)
    idx_dev = jax.device_put(jnp.asarray(idx_np), pool_sh)
    cfg = SimpleNamespace(
        gdn_layers=(0,), full_attn_layers=(3,), ple_layers=(),
        linear_num_key_heads=nk, linear_num_value_heads=nv,
        linear_key_head_dim=dk, linear_value_head_dim=dv,
        linear_conv_kernel_dim=km1 + 1, gdn_conv_dim=g_dim,
        ngram_size=2, eos_token_id=0, hc_dim=16, ple_conv_state_len=2,
        indexer_compress_ratio=2, indexer_head_dim=8,
    )

    class _TrackLock:
        def __init__(self) -> None:
            self._lk = threading.RLock()
            self.held_by: set[int] = set()

        def __enter__(self) -> "_TrackLock":
            self._lk.acquire()
            self.held_by.add(threading.get_ident())
            return self

        def __exit__(self, *a: Any) -> None:
            self.held_by.discard(threading.get_ident())
            self._lk.release()

    rs_lock = _TrackLock()
    st_lock = _TrackLock()
    st = SimpleNamespace(gdn_recurrent={0: rec_dev}, gdn_conv={0: conv_dev}, indexer={3: idx_dev})
    pl = SimpleNamespace(kv_num_blocks=4)
    sync_calls = [0]

    def _sync(**_kw: Any) -> None:
        sync_calls[0] += 1
        assert threading.get_ident() in rs_lock.held_by

    runner = SimpleNamespace(
        qwen38_config=cfg, _store=st, pools=pl,
        config={"ssm_state_dtype": "float32", "conv_state_dtype": "bfloat16"},
        _staged={"linear": {}}, _blk_to_slot={("linear", 7): 2},
        _rs_pool_lock=rs_lock, _staged_lock=st_lock,
        _sync_store_to_pools=_sync,
    )

    # Expected wire bytes computed from host numpy before donation
    sw_exp, cw_exp = pd_wire.slice_linear_tp_shard(
        np.ascontiguousarray(rec_np[2].swapaxes(-1, -2)),
        np.ascontiguousarray(conv_np[2].T),
        0, 1, num_k_heads=nk, num_v_heads=nv, k_dim=dk, v_dim=dv,
    )
    exp_lin = pd_wire.pack_linear_block(sw_exp, cw_exp, ssm_dtype="float32", conv_dtype="bfloat16")
    exp_idx = pd_wire.pack_opaque_blocks(idx_np[1:2], dtype="bfloat16")

    donate_step = jax.jit(lambda r, c, ix: (r + 1.0, c + 1.0, ix + 1.0), donate_argnums=(0, 1, 2), out_shardings=(pool_sh, pool_sh, pool_sh))
    orig_to_host = spmd_mesh.to_host_np
    donated = [False]
    lock_free_d2h: list[bool] = []

    def _racing_to_host_np(jax_mod: Any, arr: Any, **kw: Any) -> Any:
        # D2H must run OUTSIDE _rs_pool_lock and _staged_lock; simulate concurrent donate_argnums deleting source pools!
        tid = threading.get_ident()
        lock_free_d2h.append((tid not in rs_lock.held_by) and (tid not in st_lock.held_by))
        if not donated[0]:
            donated[0] = True
            with rs_lock:
                st.gdn_recurrent[0], st.gdn_conv[0], st.indexer[3] = donate_step(
                    st.gdn_recurrent[0], st.gdn_conv[0], st.indexer[3],
                )
        return orig_to_host(jax_mod, arr, **kw)

    with patch.object(spmd_mesh, "to_host_np", side_effect=_racing_to_host_np), \
         patch.object(pd_wire, "slice_linear_tp_shard", side_effect=AssertionError("tp=1 must skip slice_linear_tp_shard")):
        # Clear zero cache once so tp=1 fast path runs cleanly without calling slice_linear_tp_shard or use pre-warmed zero
        got_lin = pd_kv_wire.kv_wire_read(runner, [7], [0], "linear")
    assert got_lin == exp_lin
    assert donated[0] is True and sync_calls[0] == 1
    assert lock_free_d2h and all(lock_free_d2h)
    assert rec_dev.is_deleted() and conv_dev.is_deleted()

    # Verify tp=2 sharded read vs tp=1 assembly parity (st was incremented once by donate_step -> rec_np + 1.0)
    raw_tp0 = pd_kv_wire.kv_wire_read(runner, [7], [0], "linear@tp=0/2")
    raw_tp1 = pd_kv_wire.kv_wire_read(runner, [7], [0], "linear@tp=1/2")
    lk, lv = nk // 2, nv // 2
    s0, c0 = pd_wire.unpack_linear_block(raw_tp0, ssm_shape=(lv, dv, dk), conv_shape=(km1, 2 * lk * dk + lv * dv))
    s1, c1 = pd_wire.unpack_linear_block(raw_tp1, ssm_shape=(lv, dv, dk), conv_shape=(km1, 2 * lk * dk + lv * dv))
    assert s0.shape == (lv, dv, dk) and c0.shape == (km1, 2 * lk * dk + lv * dv)
    assert np.allclose(np.concatenate([s0, s1], axis=0), (rec_np[2] + 1.0).swapaxes(-1, -2), atol=1e-5)
    assert c0.size + c1.size == g_dim * km1

    # Reset donated[0] and verify indexer_kv also snapshots under _rs_pool_lock & survives source donation
    donated[0] = False
    lock_free_d2h.clear()
    exp_idx_after = pd_wire.pack_opaque_blocks(idx_np[1:2] + 1.0, dtype="bfloat16")
    with patch.object(spmd_mesh, "to_host_np", side_effect=_racing_to_host_np):
        got_idx = pd_kv_wire.kv_wire_read(runner, [1], [3], "indexer_kv")
    assert got_idx == exp_idx_after and donated[0] is True
    assert lock_free_d2h and all(lock_free_d2h)
    assert len(exp_idx) == len(got_idx)


def test_prefix_ckpt_off_thread_copy_and_zero_copy_view_lifetime() -> None:
    """Verify copy_to_host_async runs off forward thread, inactive store skips D2H, and copy_slices=False uses zero-copy views."""
    import threading
    from unittest.mock import patch
    from rtp_llm.tpu.worker.models.qwen38 import prefix_ckpt

    jax, jnp, _ = require_jax(1)
    rng = np.random.default_rng(77)
    gh_np = rng.normal(0.0, 0.2, (1, 3, 2, 4, 4)).astype(np.float32)
    gc_np = rng.normal(0.0, 0.2, (1, 3, 6, 3)).astype(np.float32)
    tap_kv = np.array([128, 256, 384], dtype=np.int32)

    # 1. Verify _extract_layer_tap_dict(copy_slices=False) returns zero-copy view while copy_slices=True copies
    d_view = prefix_ckpt._extract_layer_tap_dict(gh_np, 1, (0,), copy_slices=False)
    d_copy = prefix_ckpt._extract_layer_tap_dict(gh_np, 1, (0,), copy_slices=True)
    d_dict_view = prefix_ckpt._extract_layer_tap_dict({0: gh_np[0]}, 1, (0,), copy_slices=False)
    assert np.shares_memory(d_view[0], gh_np)
    assert np.shares_memory(d_dict_view[0], gh_np)
    assert not np.shares_memory(d_copy[0], gh_np)
    np.testing.assert_array_equal(d_view[0], gh_np[0, 1])
    np.testing.assert_array_equal(d_dict_view[0], gh_np[0, 1])

    # 2. Verify enqueue_async_tap_save does NOT call copy_to_host_async on forward thread; _commit runs it off-thread
    main_tid = threading.get_ident()
    copy_tids: list[int] = []
    dget_calls = [0]

    class _TrackedLeaf:
        is_fully_addressable = True

        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def copy_to_host_async(self) -> None:
            copy_tids.append(threading.get_ident())

    gh_leaf, gc_leaf = _TrackedLeaf(gh_np), _TrackedLeaf(gc_np)
    orig_dget = jax.device_get

    def _fake_dget(arg: Any) -> Any:
        dget_calls[0] += 1
        if type(arg) is list:
            return [x._arr if type(x) is _TrackedLeaf else orig_dget(x) for x in arg]
        return arg._arr if type(arg) is _TrackedLeaf else orig_dget(arg)

    store_off = prefix_ckpt.Qwen38PrefixCkptStore(max_entries=0, enable_memory_cache=False, enable_disk_cache=False)
    store_on = prefix_ckpt.Qwen38PrefixCkptStore(max_entries=2, enable_memory_cache=True)
    payload = prefix_ckpt.AsyncTapPayload(gh_leaf, gc_leaf, None, None, tap_kv)
    with patch.object(jax, "device_get", side_effect=_fake_dget):
        fut_off = prefix_ckpt.enqueue_async_tap_save(store_off, (10, 11, 12), 0, 384, payload, tuple(range(384)), page_size=128, gdn_layers=(0,))
        assert fut_off.result() == ()
        assert dget_calls[0] == 0 and copy_tids == []

        fut_on = prefix_ckpt.enqueue_async_tap_save(store_on, (10, 11, 12), 0, 384, payload, tuple(range(384)), page_size=128, gdn_layers=(0,))
        # Must NOT have called copy_to_host_async on main_tid synchronously before _commit runs
        assert main_tid not in copy_tids
        saved = fut_on.result()
    assert saved == ((10,), (10, 11), (10, 11, 12))
    assert len(copy_tids) == 2 and all(t != main_tid for t in copy_tids)
    # max_entries=2 evicted (10,), keeping (10, 11) and (10, 11, 12) valid with exact values
    assert store_on.lookup((10,)) is None
    hit1 = store_on.lookup((10, 11))
    hit2 = store_on.lookup((10, 11, 12))
    assert hit1 is not None and hit2 is not None
    np.testing.assert_allclose(hit1.gdn_recurrent[0], gh_np[0, 1], atol=1e-6)
    np.testing.assert_allclose(hit2.gdn_recurrent[0], gh_np[0, 2], atol=1e-6)
    # lookup() returns cloned copy so mutating hit1 doesn't corrupt store
    hit1.gdn_recurrent[0].fill(999.0)
    np.testing.assert_allclose(store_on.lookup((10, 11)).gdn_recurrent[0], gh_np[0, 1], atol=1e-6)
    store_off.clear()
    store_on.clear()


def test_qwen38_config_tp_ep_16384_and_l2_l3_kv_sizing_helper() -> None:
    """Verify tp_ep + prefill_token_buckets >= 16384 readiness and L2/L3 linear_pool_blocks sizing formulas."""
    from rtp_llm.tpu.worker.models.qwen38 import config as qcfg

    # 1. Default parse_init_config / parse_spmd_config preserves existing defaults
    init_def = qcfg.parse_init_config({})
    spmd_def = qcfg.parse_spmd_config({})
    assert init_def.prefill_high_mfu is False and init_def.prefill_token_buckets is None
    assert spmd_def.prefill_token_buckets == () and spmd_def.is_high_mfu_ready is False

    # 2. prefill_high_mfu + visible_devices=8 selects tp_ep & >= 16384 buckets cleanly
    spmd_hi = qcfg.parse_spmd_config({"prefill_high_mfu": True, "pd_role": "prefill"}, visible_devices=8)
    assert spmd_hi.is_tp_ep_prefill is True
    assert spmd_hi.prefill_tp_size == 8 and spmd_hi.prefill_ep_size == 8
    assert spmd_hi.max_prefill_bucket >= 16384 and spmd_hi.is_high_mfu_ready is True

    spmd_chunk = qcfg.parse_spmd_config({"prefill_parallel_mode": "tp_ep", "decode_parallel_mode": "tp_ep", "prefill_chunk": 32768}, visible_devices=8)
    assert 16384 in spmd_chunk.prefill_token_buckets and 32768 in spmd_chunk.prefill_token_buckets
    assert spmd_chunk.is_high_mfu_ready is True

    # 3. L2/L3 CacheCapacityNegotiator proportional sizing matches .118 baseline & 256/256/32G + 256/320/48G presets
    cur = qcfg.compute_qwen38_l2_l3_block_counts(1024, 192, 16384)
    assert (cur.l1_full_usable, cur.l1_linear_usable) == (1023, 191)
    assert (cur.l2_host_full_usable, cur.l2_host_linear_usable) == (661, 123)
    assert cur.l3_survives_linear_eviction is False and len(cur.warnings) == 2

    l2_rec = qcfg.recommend_linear_pool_blocks(target_tier="l2")
    assert (l2_rec.test_block_num, l2_rec.linear_pool_blocks, l2_rec.memory_cache_size_mb) == (256, 256, 32768)
    assert l2_rec.l1_linear_usable == 255 and l2_rec.l2_host_linear_usable == 285 and l2_rec.warnings == ()

    l3_rec = qcfg.recommend_linear_pool_blocks(target_tier="l3")
    assert (l3_rec.test_block_num, l3_rec.linear_pool_blocks, l3_rec.memory_cache_size_mb) == (256, 320, 49152)
    assert (l3_rec.l1_full_usable, l3_rec.l2_host_full_usable) == (255, 345)
    assert (l3_rec.l1_linear_usable, l3_rec.l2_host_linear_usable) == (319, 432)
    assert l3_rec.l3_survives_linear_eviction is True and l3_rec.warnings == ()
