# -*- coding: utf-8 -*-
"""Track E standalone CPU UTs for GLM-5.3 quant, streaming EP/PD/MTP, copy_blocks, pd_wire, and DSA contracts."""
from __future__ import annotations

import concurrent.futures, contextlib, inspect, json, sys, threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest import mock

import numpy as np
import pytest

from _test_helpers import ServerHandle, decode_bf16_wire, require_jax, write_ckpt_shards
from rtp_llm.tpu import protocol
from rtp_llm.tpu.tests.worker.glm53_spmd_ckpt_helper import KV_GROUPS, assert_pools_block_equal, make_fake_lowtok_fn, make_synth_glm53_ckpt, runner_cfg as _runner_cfg, seed_distinct_pools, standard_modules_to_not_convert as _standard_modules_to_not_convert
from rtp_llm.tpu.worker.models import glm53 as g53
from rtp_llm.tpu.worker.models.glm53 import config as g53_cfg, exec_spmd as g53_exec, layer_ops as g53_ops, types as g53_types, weights as g53_weights, weights_stream as g53_stream
from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.modules.moe import ep_moe, router
from rtp_llm.tpu.worker.runtime import async_chain, pd_wire, spmd_mesh
from rtp_llm.tpu.worker.runtime.bf16_wire import f32_to_bf16_u16
from rtp_llm.tpu.worker.server import RunnerBase
from rtp_llm.tpu.worker.weights import remote_cache


def test_bug1_quant_validation_541_entries_and_hack_layer_num(tmp_path: Path) -> None:
    jax, jnp, _ = require_jax(1)
    qc = {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128], "activation_scheme": "dynamic", "modules_to_not_convert": _standard_modules_to_not_convert()}
    assert g53.classify_quant_config(qc, num_hidden_layers=78, num_nextn_predict_layers=1) == "standard_fp8"
    with pytest.raises(ValueError): g53.validate_quantization_config(qc)
    for bad_mod in ("model.layers.*.mlp.gate", "model.layers.0.mlp ", "model.layers.0.mlp", "model.layers.3.mlp.experts.0.gate_proj", "model.layers.3.self_attn.q_b_proj", "model.layers.79.mlp.gate.weight"):
        with pytest.raises(ValueError): g53.classify_quant_config({**qc, "modules_to_not_convert": [bad_mod]}, num_hidden_layers=78, num_nextn_predict_layers=1)
    ckpt = make_synth_glm53_ckpt(tmp_path / "std_ckpt", form="standard_fp8")
    raw_cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    raw_cfg["quantization_config"]["modules_to_not_convert"] = _standard_modules_to_not_convert(4)
    src = remote_cache.TensorSource.from_config({"model_path": str(ckpt)})
    _qa_bf = lambda shp: ("BF16", f32_to_bf16_u16(np.random.default_rng(11).normal(scale=0.05, size=shp).astype(np.float32)))
    raw_tensors = {k: (_qa_bf(src.read_tensor(k, allow_lru=False).shape) if k == "model.layers.0.self_attn.q_a_proj.weight" else (src.tensor_spec(k).dtype, src.read_tensor(k, allow_lru=False))) for k in src.keys() if k != "model.layers.0.self_attn.q_a_proj.weight_scale_inv"}
    write_ckpt_shards(ckpt, raw_cfg, raw_tensors)

    runner = g53.Glm53Runner(_runner_cfg(ckpt, hack_layer_num=2))
    runner.init_plan()
    assert runner._stage_ckpt_form == "standard_fp8"
    runner.init()
    lw0 = runner._jax_trunk._jw_by_phase["prefill"].layers[0]
    assert runner.weights is None and lw0.q_a_s is None and lw0.q_a.dtype == jnp.float32 and lw0.q_b.dtype == jnp.float32
    src_ro = remote_cache.TensorSource.from_config({"model_path": str(ckpt)})
    for proj in ("q_a_proj", "q_b_proj"):
        assert g53_stream._load_linear_dequant(src_ro, f"model.layers.0.self_attn.{proj}", "standard_fp8", dev0=jax.devices()[0], use_tpu=True).dtype == jnp.bfloat16


def test_bug2_streaming_ep4_block512_and_eval_ep_moe_parity(tmp_path: Path) -> None:
    jax, jnp, _ = require_jax(4)
    ckpt = make_synth_glm53_ckpt(tmp_path / "std_ep4", form="standard_fp8")
    live_layers: List[int] = []
    orig_iter = remote_cache.iter_layer_buffers

    def _spy_iter(src: Any, layer_req: Any, *, lookahead: int = 1, allow_lru: bool = False):
        assert lookahead <= 4 and allow_lru is False
        for lid, buf in orig_iter(src, layer_req, lookahead=lookahead, allow_lru=allow_lru):
            assert len(buf) > 0
            live_layers.append(len(buf))
            yield lid, buf

    with mock.patch.object(remote_cache, "iter_layer_buffers", side_effect=_spy_iter):
        runner = g53.Glm53Runner(_runner_cfg(ckpt, cp_size=4, tp_size=1, ep_size=4, prefill_parallel_mode="cp_ep", decode_parallel_mode="dp_ep", dp_size=4))
        runner.init()
    assert len(live_layers) == 4 and runner.weights is None and runner.kv_pools is not None
    lw1 = runner._jax_trunk._jw_by_phase["prefill"].layers[1]
    assert type(lw1) is g53_types.Glm53LayerJaxWeights
    assert (tuple(lw1.w13.shape), lw1.w13.dtype, tuple(lw1.w13_s.shape), tuple(lw1.w2.shape), tuple(lw1.w2_s.shape)) == ((8, 512, 1024), jnp.float8_e4m3fn, (8, 1, 1, 1024), (8, 512, 512), (8, 1, 1, 512))
    assert len(lw1.w13.addressable_shards) >= 4

    rng = np.random.default_rng(19)
    h_in, ref = rng.normal(scale=0.1, size=(4, 512)).astype(np.float32), np.zeros((4, 512), np.float32)
    tk_ids, tk_w = np.array([[0, 5], [1, 7], [2, 3], [4, 6]], dtype=np.int32), np.array([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]], dtype=np.float32)
    w13_fp = np.asarray(jax.device_get(lw1.w13), np.float32) * np.asarray(jax.device_get(lw1.w13_s), np.float32).reshape(8, 1, 1024)
    w2_fp = np.asarray(jax.device_get(lw1.w2), np.float32) * np.asarray(jax.device_get(lw1.w2_s), np.float32).reshape(8, 1, 512)
    for t, k_i in ((ti, ki) for ti in range(4) for ki in range(2)):
        e, gu = int(tk_ids[t, k_i]), h_in[t] @ w13_fp[int(tk_ids[t, k_i])]
        ref[t] += tk_w[t, k_i] * (((gu[:512] / (1.0 + np.exp(-gu[:512]))) * gu[512:]) @ w2_fp[e])

    mesh = runner._jax_trunk._meshes.for_phase("prefill")
    w13_sp = g53.build_jw_pspecs(lw1, tp_axis="tp", ep_axis="cp")
    from jax.sharding import PartitionSpec as P

    got = np.asarray(jax.device_get(spmd_mesh.shard_map_compat(
        jax, lambda x, w, ids, w13, w13_s, w2, w2_s: g53_exec.eval_ep_moe(x, w, ids, w13, w13_s, w2, w2_s, ep_axis="cp", ep_size=4, p_axis="cp", p_size=4, tp_axis="tp", tp_size=1, is_decode=False, use_tpu=False, parity=False),
        mesh=mesh, in_specs=(P("cp", None), P("cp", None), P("cp", None), w13_sp.w13, w13_sp.w13_s, w13_sp.w2, w13_sp.w2_s), out_specs=P("cp", None),
    )(jnp.asarray(h_in), jnp.asarray(tk_w), jnp.asarray(tk_ids), lw1.w13, lw1.w13_s, lw1.w2, lw1.w2_s)))
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)

    q_d, s_d = g53_weights.requant_experts_kn_block512_on_device(
        jax, jnp, np.ascontiguousarray(np.swapaxes(rng.integers(0x18, 0x38, size=(2, 128, 512), dtype=np.uint8), 1, 2)),
        np.ascontiguousarray(np.swapaxes(np.full((2, 1, 4), 0.125, np.float32), 1, 2)), jax.devices()[0], jit_cache={}, block_size=512,
    )
    assert (tuple(q_d.shape), q_d.dtype, tuple(s_d.shape), s_d.dtype) == ((2, 512, 128), jnp.float8_e4m3fn, (2, 1, 1, 128), jnp.float32)


def test_bug2_pd_role_and_lazy_zero_copy_alias_and_mtp_share(tmp_path: Path) -> None:
    jax, _, _ = require_jax(4)
    ckpt = make_synth_glm53_ckpt(tmp_path / "pd_ckpt", form="mixed")
    for role, bad in (("prefill", "decode"), ("decode", "prefill")):
        r_role = g53.Glm53Runner(_runner_cfg(ckpt, pd_role=role, prefill_parallel_mode=("cp_ep" if role == "prefill" else "single"), decode_parallel_mode="dp_ep", cp_size=(4 if role == "prefill" else 1), dp_size=4, tp_size=1, ep_size=4))
        r_role.init()
        assert list(r_role._jax_trunk._jw_by_phase) == [role]
        with pytest.raises(ValueError, match="pd_role"): r_role._jax_trunk._ensure_phase_weights(bad)
    r_h = g53.Glm53Runner(_runner_cfg(ckpt, mtp_enabled=True, glm53_mtp_draft_jit=True, prefill_parallel_mode="cp_ep", decode_parallel_mode="dp_ep", cp_size=2, dp_size=2, tp_size=1, ep_size=2))
    r_h.init()
    jw_p, dw_p = r_h._jax_trunk._jw_by_phase["prefill"], r_h._mtp_draft_jit._dw_by_phase["prefill"]
    assert "prefill" in r_h._jax_trunk._jw_by_phase and list(r_h._mtp_draft_jit._dw_by_phase) == ["prefill"] and dw_p.embed is not None and dw_p.head_w is not None
    r_h._jax_trunk._ensure_phase_weights("decode")
    assert "decode" in r_h._jax_trunk._jw_by_phase
    np.testing.assert_array_equal(np.asarray(jax.device_get(r_h._jax_trunk._jw_by_phase["decode"].embed)), np.asarray(jax.device_get(jw_p.embed)))


def test_bug7_copy_blocks_multitag_partial_dp_and_swap(tmp_path: Path) -> None:
    jax, _, _ = require_jax(1)
    ckpt = make_synth_glm53_ckpt(tmp_path / "copy_ckpt", form="mixed")
    runner = g53.Glm53Runner(_runner_cfg(ckpt, kv_groups={"mla_kv": 8, "indexer_kv": 8}))
    runner.init()
    pools = runner.kv_pools
    assert runner.supports_copy_blocks is True and type(runner).kv_copy_skip_reason is RunnerBase.kv_copy_skip_reason and pools is not None
    seed_distinct_pools(pools)
    assert runner.copy_blocks([0, 1], [1, 0]) == {"copied_blocks": 2, "completed": True} and runner.copy_blocks([], []) == {"copied_blocks": 0, "completed": True}
    with pytest.raises(ValueError, match="unique"): runner.copy_blocks([0, 1], [2, 2])
    np.testing.assert_array_equal(np.asarray(jax.device_get(pools.mla_pair(0)[0][0])), np.full((g53.PAGE_SIZE, 128), 20, np.uint32)), np.testing.assert_array_equal(np.asarray(jax.device_get(pools.mla_pair(0)[0][1])), np.full((g53.PAGE_SIZE, 128), 10, np.uint32)), np.testing.assert_array_equal(np.asarray(jax.device_get(pools.indexer_row(0)[0])), np.full((g53.PAGE_SIZE // 4, 4, g53.indexer_record_width()), 60, np.uint8))

    pools.replace_mla(0, pools.mla_pair(0)[0].at[3].set(555), pools.mla_pair(0)[1].at[3].set(444)), pools.replace_indexer(0, pools.indexer_row(0).at[3].set(222))
    assert runner.copy_blocks([0, 0], [3, 4], layers=[0], tag="default", token_lengths=[17, 0]) == {"copied_blocks": 2, "completed": True}
    mn0, mr0 = pools.mla_pair(0)
    mn3, mr3 = np.asarray(jax.device_get(mn0[3])), np.asarray(jax.device_get(mr0[3])).reshape(g53.PAGE_SIZE, -1)
    assert np.all(mn3[:17] == 20) and np.all(mn3[17:] == 555) and np.all(mr3[:17] == 40) and np.all(mr3[17:] == 444) and np.all(np.asarray(jax.device_get(mn0[4])) == 0)
    assert runner.copy_blocks([0], [3], layers=[0], tag="indexer_kv", token_lengths=[17]) == {"copied_blocks": 1, "completed": True}
    ix3 = np.asarray(jax.device_get(pools.indexer_row(0)[3])).reshape(g53.PAGE_SIZE, -1)
    assert np.all(ix3[:17] == 60) and np.all(ix3[17:] == 222)
    assert runner.copy_blocks([2], [5], layers=[0], tag="mla_kv") == {"copied_blocks": 1, "completed": True} and np.all(np.asarray(jax.device_get(pools.mla_pair(0)[0][5])) == 99)
    with pytest.raises(ValueError): runner.copy_blocks([0], [1], tag="unknown_tag")
    cli = (srv := ServerHandle(g53.runner_factory)).client()
    try:
        cli.init(_runner_cfg(ckpt, kv_groups={"mla_kv": 8, "indexer_kv": 8}))
        assert (sp := srv.runner().kv_pools) is not None
        seed_distinct_pools(sp)
        assert cli.kv_copy([0, 1], [3, 4], layers=[0]) == {"copied_blocks": 2, "completed": True}
        mn_r, mr_r, ix_r = *sp.mla_pair(0), sp.indexer_row(0)
        for src_i, dst_i in ((0, 3), (1, 4)):
            for arr in (mn_r, mr_r, ix_r): np.testing.assert_array_equal(np.asarray(jax.device_get(arr[dst_i])), np.asarray(jax.device_get(arr[src_i])))
        for bad_call, pat in ((lambda: cli.kv_copy([], []), "non-empty"), (lambda: cli.kv_copy([0, 1], [2, 2]), "unique")):
            with pytest.raises(protocol.WorkerRemoteError, match=pat): bad_call()
    finally: cli.close(), srv.close()


def test_bug8_pd_wire_block_major_multiblock_roundtrip(tmp_path: Path) -> None:
    jax, jnp, _ = require_jax(1)
    r_p = g53.Glm53Runner(_runner_cfg(make_synth_glm53_ckpt(tmp_path / "pd_p", form="mixed", seed=101), kv_groups={"mla_kv": 6, "indexer_kv": 6}))
    r_d = g53.Glm53Runner(_runner_cfg(make_synth_glm53_ckpt(tmp_path / "pd_d", form="mixed", seed=202), kv_groups={"mla_kv": 6, "indexer_kv": 6}))
    r_p.init(), r_d.init()
    rng, p_pools = np.random.default_rng(33), r_p.kv_pools
    assert p_pools is not None
    orig_n = {l: rng.integers(0, 1_000_000, size=p_pools.mla_pair(l)[0].shape, dtype=np.uint32) for l in (0, 1)}
    orig_r = {l: rng.integers(0, 1_000_000, size=p_pools.mla_pair(l)[1].shape, dtype=np.uint32) for l in (0, 1)}
    for l in (0, 1): p_pools.replace_mla(l, jnp.asarray(orig_n[l]), jnp.asarray(orig_r[l]))
    wire_bytes, blk_bytes = r_p.kv_read([0, 1, 2], layers=[0], tag="mla_kv"), g53.PAGE_SIZE * 128 * 4 + (g53.PAGE_SIZE // 4) * 128 * 4
    assert len(wire_bytes) == 3 * blk_bytes and wire_bytes[:blk_bytes] == (orig_n[0][0].tobytes() + orig_r[0][0].tobytes())
    t_dst = np.zeros((6, blk_bytes), dtype=np.uint8)
    t_dst[np.asarray([0, 1, 2], dtype=np.int64)] = np.frombuffer(wire_bytes, dtype=np.uint8).reshape(3, blk_bytes)
    r_d.kv_write([4, 5], layers=[0], payload=np.ascontiguousarray(t_dst[np.asarray([2, 0], dtype=np.int64)]).tobytes(), tag="mla_kv")
    dn, dr = r_d.kv_pools.mla_pair(0)
    for dst_b, src_b in ((4, 2), (5, 0)):
        np.testing.assert_array_equal(np.asarray(jax.device_get(dn[dst_b])), orig_n[0][src_b])
        np.testing.assert_array_equal(np.asarray(jax.device_get(dr[dst_b])), orig_r[0][src_b])
    a0, a1 = np.arange(4 * 8 * 4, dtype=np.uint8).reshape(4, 8, 4), (np.arange(4 * 4 * 2, dtype=np.uint8) + 100).reshape(4, 4, 2)
    b0, b1 = np.zeros_like(a0), np.zeros_like(a1)
    ad = pd_wire.PdKvWireAdapter((pd_wire.TagWireDesc("qsa_kv", lambda: 4, lambda: [0], lambda _l: (a0, a1), lambda _l, x: None, "blk"),))
    ad_dst = pd_wire.PdKvWireAdapter((pd_wire.TagWireDesc("qsa_kv", lambda: 4, lambda: [0], lambda _l: (b0, b1), lambda _l, x: (b0.__setitem__(slice(None), x[0]), b1.__setitem__(slice(None), x[1])), "blk"),))
    tq = np.zeros((4, 8 * 4 + 4 * 2), dtype=np.uint8)
    tq[np.asarray([0, 2, 3], dtype=np.int64)] = np.frombuffer(ad.kv_read([0, 2, 3], [0], tag="qsa_kv"), dtype=np.uint8).reshape(3, 8 * 4 + 4 * 2)
    ad_dst.kv_write([3, 1], [0], np.ascontiguousarray(tq[np.asarray([3, 0], dtype=np.int64)]).tobytes(), tag="qsa_kv")
    for dst_i, src_i in ((3, 3), (1, 0)): np.testing.assert_array_equal(b0[dst_i], a0[src_i]), np.testing.assert_array_equal(b1[dst_i], a1[src_i])


def test_bug10_topk_buffer_bounded_and_lazy(tmp_path: Path) -> None:
    require_jax(1)
    ckpt = make_synth_glm53_ckpt(tmp_path / "topk_ckpt", form="mixed")
    cfg_def = _runner_cfg(ckpt, kv_groups={"mla_kv": 4096, "indexer_kv": 4096})
    cfg_def.pop("prefill_token_buckets", None)
    runner = g53.Glm53Runner(cfg_def)
    runner.init_plan()
    assert runner.topk_buffer_plan is not None and runner.topk_buffer_plan.max_num_batched_tokens == max(g53.DEFAULT_PREFILL_TOKEN_BUCKETS) < 4096 * g53.PAGE_SIZE
    runner_small = g53.Glm53Runner(_runner_cfg(ckpt, kv_groups={"mla_kv": 64, "indexer_kv": 64}))
    runner_small.init()
    assert runner_small.topk_buffer is not None and runner_small.topk_buffer.array is None and tuple(runner_small._jax_trunk._ensure_topk_rows(16, phase="prefill").shape) == (16, g53.TOPK)


def test_bug11_prepare_batch_proxy_contract_prefill_reuse_decode_mixed(tmp_path: Path) -> None:
    jax, jnp, devs = require_jax(4)
    runner = g53.Glm53Runner(_runner_cfg(make_synth_glm53_ckpt(tmp_path / "proxy_ckpt", form="mixed")))
    runner.init()
    for ids, sl, ql, cu, pos_in, exp_m, exp_kv in (
        ([1, 2, 3, 4], [0], [4], [0, 4], [0, 1, 2, 3], "prefill", [4]),
        ([5, 6, 7, 8], [12], [4], [0, 4], [12, 13, 14, 15], "prefill", [16]),
        ([9], [20], [1], [0, 1], [20], "decode", [21]),
    ):
        _, pos, step, mode, order, _ = runner._prepare_batch({"input_ids": ids, "seq_lens": sl, "q_lens": ql, "cu_seqlens": cu, "positions": pos_in, "block_tables": [[0]]})
        assert mode == exp_m and pos == pos_in and step.kv_lens.tolist() == exp_kv and (exp_m != "prefill" or len(ids) != 4 or sl != [0] or order is None)

    for inp in (
        {"input_ids": [1, 2, 3, 4], "seq_lens": [5, 10], "q_lens": [3, 1], "cu_seqlens": [0, 3, 4], "positions": [5, 6, 7, 10], "block_tables": [[0], [1]], "last_token_only": True},
        {"input_ids": [1, 2, 3, 4], "seq_lens": [10, 5], "q_lens": [1, 3], "cu_seqlens": [0, 1, 4], "positions": [10, 5, 6, 7], "block_tables": [[0], [1]], "last_token_only": True},
        {"input_ids": [1, 2], "seq_lens": [10, 11], "q_lens": [1, 1], "cu_seqlens": [0, 1, 2], "positions": [10, 11], "block_tables": [[0], [1]], "last_token_only": True},
    ):
        assert runner.forward(inp)["hidden_states"][2] == [2, 512]

    pf_inp = {"input_ids": [1, 2, 3, 4, 5], "seq_lens": [0, 0], "q_lens": [2, 3], "cu_seqlens": [0, 2, 5], "positions": [0, 1, 0, 1, 2], "block_tables": [[0], [1]]}
    full_h = decode_bf16_wire(runner.forward({**pf_inp, "last_token_only": False})["hidden_states"])
    resp_lt = runner.forward({**pf_inp, "last_token_only": True})
    assert resp_lt["hidden_states"][2] == [2, 512]
    np.testing.assert_allclose(decode_bf16_wire(resp_lt["hidden_states"]), full_h[[1, 4]], atol=0.0, rtol=0.0)

    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    mesh_dp = Mesh(np.asarray(devs[:4], dtype=object).reshape(4, 1, 1), ("dp", "tp", "ep"))
    h_raw = np.arange(8 * 8, dtype=np.float32).reshape(8, 8)
    h_sh = jax.device_put(jnp.asarray(h_raw, jnp.bfloat16), NamedSharding(mesh_dp, P("dp", None)))
    w_sel, ok_sel = g53_exec.fetch_wire_and_probe(h_sh, jnp.array(True), 8, (0, 3))
    w_emp, ok_emp = g53_exec.fetch_wire_and_probe(h_sh, jnp.array(True), 0, ())
    assert w_sel[2] == [2, 8] and ok_sel is True and w_emp[2] == [0, 8] and ok_emp is True
    np.testing.assert_allclose(decode_bf16_wire(w_sel), h_raw[[0, 3]], atol=0.5, rtol=1e-2)
    runner._prepare_batch({"input_ids": [1, 2], "seq_lens": [0], "q_lens": [2], "cu_seqlens": [0, 2], "positions": [0, 1], "block_tables": [[0]]})
    runner._prepare_batch({"input_ids": [3], "seq_lens": [5], "q_lens": [1], "cu_seqlens": [0, 1], "positions": [5], "block_tables": [[0]]})
    assert runner.free_blocks([0]) == {"freed_blocks": 1}


def test_bug12_dsa_kernels_real_signatures() -> None:
    _, jnp, _ = require_jax(1)
    kv_layout_cls, real_sigs = None, {}
    try:
        from tokamax._src.ops.lightning_indexer.kernel.config import KVLayout
        from rtp_llm.tpu.worker.kernels.glm53 import coalesced_kv_append as r_app, sparse_ragged_paged_attention as r_att, streamindex_topk as r_tk, update_sparse_mla_kv_cache as r_up

        kv_layout_cls = KVLayout
        assert KVLayout.parse("head_along_sublane") == KVLayout.HEAD_ALONG_SUBLANE
        real_sigs = {"append": inspect.signature(r_app), "topk": inspect.signature(r_tk), "upd": inspect.signature(r_up), "attn": inspect.signature(r_att)}
    except ImportError:
        pass
    split_q_sig = inspect.signature(mla_dsa.mla_split_q_dispatch)

    def _coalesced_kv_append(cache_kv: Any, k_packed: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, kv_layout: Any = "head_along_sublane", *, interpret: bool = False) -> Any:
        del interpret
        assert kv_layout_cls is None or kv_layout_cls.parse(kv_layout) == kv_layout_cls.HEAD_ALONG_SUBLANE
        return cache_kv

    def _streamindex_topk(q: Any, indexer_weights: Any, cache_kv: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, distribution: Any, *, k: int, compression_ratio: int, num_kv_pages_per_block: Any = None, num_queries_per_block: Any = None, kv_layout: Any = "head_along_sublane") -> Any:
        assert k == g53.TOPK and compression_ratio == 1 and num_kv_pages_per_block is not None and num_queries_per_block is not None
        assert (kv_layout_cls.parse(kv_layout) == kv_layout_cls.HEAD_ALONG_SUBLANE) if kv_layout_cls is not None else (kv_layout == "head_along_sublane")
        return q

    def _update_sparse_mla_kv_cache(kv_cache_nope: Any, kv_cache_rope: Any, kv_c_normed: Any, k_pe: Any, seq_lens: Any, block_tables: Any, query_start_loc: Any, *, nope_spec: Any, rope_spec: Any) -> Any:
        assert nope_spec["num_pages"] == int(kv_cache_nope.shape[0]) and rope_spec["head_dim"] == 128
        return kv_cache_nope, kv_cache_rope

    _Layout, _Type = SimpleNamespace(SPARSECORE="sparsecore"), SimpleNamespace(NOPE="nope", ROPE="rope")
    _Spec = SimpleNamespace(create=lambda ktype, klayout, *, num_pages, page_size, head_dim: {"type": ktype, "layout": klayout, "num_pages": num_pages, "page_size": page_size, "head_dim": head_dim})
    calls: Dict[str, Any] = {}

    def _strict_bind(fn: Any, real_sig: Any = None) -> Any:
        sig = inspect.signature(fn)
        def _w(*a: Any, **kw: Any) -> Any:
            sig.bind(*a, **kw)
            if real_sig is not None: real_sig.bind(*a, **kw)
            return fn(*a, **kw)
        return _w

    fake_sp_mod = SimpleNamespace(sparse_ragged_paged_attention=_strict_bind(lambda q_in, cn, cr, tk, pi, cu, dist, **kw: (calls.update({"attn_kw": kw, "q_in_shape": tuple(q_in.shape)}), q_in)[1], real_sigs.get("attn")))
    fake_sparse_pkg = SimpleNamespace(__path__=[], kernel=fake_sp_mod)
    fake_mla_pkg = SimpleNamespace(__path__=[], sparse=fake_sparse_pkg)
    fake_gk = SimpleNamespace(__path__=[], coalesced_kv_append=_strict_bind(_coalesced_kv_append, real_sigs.get("append")), streamindex_topk=_strict_bind(_streamindex_topk, real_sigs.get("topk")), update_sparse_mla_kv_cache=_strict_bind(_update_sparse_mla_kv_cache, real_sigs.get("upd")), KVCacheLayout=_Layout, KVCacheType=_Type, SparseMLAKVCacheSpec=_Spec, mla=fake_mla_pkg)
    dsa = g53.Glm53DsaKernels()
    q, q_r = jnp.zeros((16, 64, 512), jnp.bfloat16), jnp.zeros((16, 64, 64), jnp.bfloat16)
    cn, cr, ic = jnp.zeros((4, 1024, 128), jnp.uint32), jnp.zeros((4, 256, 128), jnp.uint32), jnp.zeros((4, 256, 4, 132), jnp.uint8)
    sl, pi, cu, dist = jnp.ones((1,), jnp.int32), jnp.zeros((1,), jnp.int32), jnp.array([0, 16], jnp.int32), jnp.array([0, 1, 1], jnp.int32)
    split_q_sig.bind(jnp.concatenate([q, q_r], axis=-1), cn, cr, jnp.zeros((16, g53.TOPK), jnp.int32), pi, cu, dist, sm_scale=0.1, k_scale=1.0, q_pe=None, seq_lens=sl, split_q_enabled=False, masked_dense_enabled=False, masked_dense_limits=(2048, 6144), sparse_kwargs={"cache_layout": "sparsecore"})
    with mock.patch.dict(sys.modules, {"rtp_llm.tpu.worker.kernels.glm53": fake_gk, "rtp_llm.tpu.worker.kernels.glm53.mla": fake_mla_pkg, "rtp_llm.tpu.worker.kernels.glm53.mla.sparse": fake_sparse_pkg, "rtp_llm.tpu.worker.kernels.glm53.mla.sparse.kernel": fake_sp_mod}):
        dsa.kv_append_indexer(ic, jnp.zeros((16, 132), jnp.uint8), sl, pi, cu, dist)
        dsa.streamindex_topk(jnp.zeros((16, 32, 128), jnp.float8_e4m3fn), jnp.zeros((16, 32), jnp.float32), ic, sl, pi, cu, dist)
        dsa.mla_kv_update(jnp.zeros((16, 512), jnp.float8_e4m3fn), jnp.zeros((16, 64), jnp.float8_e4m3fn), cn, cr, sl, pi, cu, dist)
        attn_out = dsa.mla_attention(q, q_r, cn, cr, jnp.zeros((16, g53.TOPK), jnp.int32), pi, cu, dist, sm_scale=0.1, k_scale=1.0, seq_lens=sl)
    assert calls["attn_kw"]["cache_layout"] == "sparsecore" and calls["q_in_shape"] == (16, 64, 576) and tuple(attn_out.shape) == (16, 64, 512)


def test_r1_typed_pspec_parities() -> None:
    _, jnp, _ = require_jax(1)
    assert "_layer_to_jax_dict" not in dir(g53_weights)
    arr = jnp.zeros((2, 2))
    lw = g53_types.Glm53LayerJaxWeights(in_norm=arr, post_norm=arr, q_a=arr, q_a_norm=arr, q_b=arr, kv_a=arr, kv_a_norm=arr, w_uk=arr, w_uv=arr, o_proj=arr, w13=arr, w2=arr, sh_gu_dec=arr, sh_gu_dec_s=arr, sh_down_dec=arr, sh_down_dec_s=arr)
    ps = g53.build_jw_pspecs(g53_types.Glm53StageJaxWeights(layers={0: lw}, embed=arr, final_norm=None, lm_head=arr), tp_axis="tp", ep_axis="ep")
    assert type(ps) is g53_types.Glm53StageJaxWeights and ps.final_norm is None and tuple(ps.layers[0].w13) == ("ep", None)
    assert all(tuple(p) == () for p in (ps.layers[0].sh_gu_dec, ps.layers[0].sh_gu_dec_s, ps.layers[0].sh_down_dec, ps.layers[0].sh_down_dec_s))
    assert g53_cfg.DsaBlockConfig is not None and g53_stream.stream_spmd_weights is not None


def test_bug15_bucket_pinning_warmup_and_zero_dp_migration(tmp_path: Path) -> None:
    jax, _, _ = require_jax(4)
    plan = g53.resolve_glm53_spmd_plan({"prefill_parallel_mode": "single", "decode_parallel_mode": "dp_ep", "dp_size": 4, "ep_size": 4, "tp_size": 1}, g53.Glm53Geometry(), visible_devices=4)
    assert {plan.bucket_prefill_shape(100, ns, pps) for ns in (1, 3, 9, 16) for pps in (1, 4, 17, 32)} == {(128, 16, 32)}
    assert {plan.bucket_decode_shape(ns, pps) for ns in (1, 4) for pps in (1, 4, 17, 32)} == {(4, 4, 32)}

    runner = g53.Glm53Runner(_runner_cfg(make_synth_glm53_ckpt(tmp_path / "b15_ckpt", form="standard_fp8"), prefill_token_buckets=[16], decode_buckets=[4], dp_size=4, ep_size=4, prefill_parallel_mode="single", decode_parallel_mode="dp_ep", glm53_warmup_buckets=True, kv_groups={"mla_kv": 16, "indexer_kv": 16}))
    runner.init()
    lc0 = runner.state()["jax_trunk"]["layer_compile"]
    compiled_map = runner._jax_trunk._layer_exec._compiled
    assert lc0["precompiled_executables"] > 0 and ("embed", "decode", 4, True, False) in compiled_map and ("embed", "decode", 4, True, True) in compiled_map
    assert "_migrate_dp_pages_native" not in dir(runner._jax_trunk) and "_kv_mig_cache" not in dir(runner._jax_trunk)
    runner.forward({"input_ids": [1, 2, 3], "seq_lens": [0, 0], "q_lens": [2, 1], "cu_seqlens": [0, 2, 3], "positions": [0, 1, 0], "block_tables": [[0, 1], [4, 5]]})
    runner.forward({"input_ids": [1, 2, 3, 4], "seq_lens": [5, 6, 7, 8], "q_lens": [1, 1, 1, 1], "cu_seqlens": [0, 1, 2, 3, 4], "positions": [5, 6, 7, 8], "block_tables": [[0, 1, 2], [4, 5, 6], [8, 9, 10], [12, 13, 14]]})
    lc1 = runner.state()["jax_trunk"]["layer_compile"]
    assert lc1["precompiled_executables"] == lc0["precompiled_executables"] and lc1["unique_executables"] == lc0["unique_executables"]


def test_decode_moe_routes_and_unmocked_4dev_parity(tmp_path: Path) -> None:
    jax, jnp, devs = require_jax(4)
    from jax.sharding import Mesh, PartitionSpec as P
    from rtp_llm.tpu.worker.kernels import mxfp_moe

    w13_m, w13_sm, w2_m, w2_sm = jnp.zeros((2, 512, 1024), jnp.float8_e4m3fn), jnp.ones((2, 1, 1, 1024), jnp.float32), jnp.zeros((2, 512, 512), jnp.float8_e4m3fn), jnp.ones((2, 1, 1, 512), jnp.float32)
    h_m, tw_m, ti_m = jnp.zeros((4, 512), jnp.bfloat16), jnp.ones((4, 2), jnp.float32), jnp.zeros((4, 2), jnp.int32)
    w13_f4, w13_sf4, w2_f4, w2_sf4 = jnp.zeros((2, 512, 1024), jnp.float4_e2m1fn), jnp.ones((2, 16, 1024), jnp.float8_e8m0fnu), jnp.zeros((2, 512, 512), jnp.float4_e2m1fn), jnp.ones((2, 16, 512), jnp.float8_e8m0fnu)
    seen: List[str] = []
    with (
        mock.patch.object(ep_moe, "ep_moe_w4a8_decode_sc", side_effect=lambda *a, **k: (seen.append("decode_sc"), h_m)[1]), mock.patch.object(ep_moe, "fp8_ep_moe_prefill_ragged", side_effect=lambda *a, **k: (seen.append("prefill_ragged"), h_m)[1]),
        mock.patch.object(ep_moe, "ep_moe_allgather_gmm", side_effect=lambda *a, **k: (seen.append("allgather_gmm"), h_m)[1]), mock.patch.object(ep_moe, "w4a8_ep_moe_prefill_dispatch", side_effect=lambda *a, **k: (seen.append("w4a8_prefill"), h_m)[1]),
        mock.patch.object(mxfp_moe, "mxfp_moe_ffn", side_effect=lambda *a, **k: (seen.append("mxfp_moe_ffn"), jnp.zeros((int(a[0].shape[0]), 512), jnp.float32))[1]),
        mock.patch.object(jax.lax, "axis_index", side_effect=lambda _ax: jnp.int32(0)), mock.patch.object(jax.lax, "psum", side_effect=lambda x, _ax: x),
    ):
        g53_exec.eval_ep_moe(h_m, tw_m, ti_m, w13_m, w13_sm, w2_m, w2_sm, ep_axis="dp", ep_size=4, is_decode=True, use_tpu=True)
        g53_exec.eval_ep_moe(h_m, tw_m, ti_m, w13_m, w13_sm, w2_m, w2_sm, ep_axis="cp", ep_size=4, is_decode=False, use_tpu=True)
        g53_exec.eval_ep_moe(h_m, tw_m, ti_m, w13_m, w13_sm, w2_m, w2_sm, ep_axis="tp", ep_size=4, tp_axis="tp", tp_size=4, is_decode=False, use_tpu=True)
        g53_exec.eval_ep_moe(h_m, tw_m, ti_m, w13_m, w13_sm, w2_m, w2_sm, ep_axis="tp", ep_size=4, tp_axis="tp", tp_size=4, is_decode=True, use_tpu=True)
        g53_exec.eval_ep_moe(h_m, tw_m, ti_m, w13_f4, w13_sf4, w2_f4, w2_sf4, ep_axis="tp", ep_size=4, tp_axis="tp", tp_size=4, is_decode=False, use_tpu=True)
    assert seen == ["decode_sc", "prefill_ragged", "allgather_gmm", "allgather_gmm", "mxfp_moe_ffn"]
    runner = g53.Glm53Runner(_runner_cfg(make_synth_glm53_ckpt(tmp_path / "dec_moe", form="standard_fp8"), cp_size=1, dp_size=4, tp_size=1, ep_size=4, decode_parallel_mode="dp_ep", decode_buckets=[4]))
    runner.init()
    lw1, mesh_dp = runner._jax_trunk._jw_by_phase["decode"].layers[1], runner._jax_trunk._meshes.for_phase("decode")
    w_sp, x_np = g53.build_jw_pspecs(lw1, tp_axis="tp", ep_axis="dp"), np.random.default_rng(29).normal(scale=0.1, size=(4, 512)).astype(np.float32)
    tw_np, ti_np = np.array([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]], dtype=np.float32), np.array([[0, 5], [1, 7], [2, 3], [4, 6]], dtype=np.int32)
    x_j, tw_j, ti_j = jnp.asarray(x_np), jnp.asarray(tw_np), jnp.asarray(ti_np)
    dp_specs = (P("dp", None), P("dp", None), P("dp", None), w_sp.w13, w_sp.w13_s, w_sp.w2, w_sp.w2_s)
    got_sc = np.asarray(jax.device_get(spmd_mesh.shard_map_compat(jax, lambda x, w, ids, a, as_, b, bs: ep_moe.ep_moe_w4a8_decode_sc(x, w, ids, a, as_, b, bs, ep_axis="dp", ep_size=4), mesh=mesh_dp, in_specs=dp_specs, out_specs=P("dp", None))(x_j, tw_j, ti_j, lw1.w13, lw1.w13_s, lw1.w2, lw1.w2_s)))
    got_ref = np.asarray(jax.device_get(spmd_mesh.shard_map_compat(jax, lambda x, w, ids, a, as_, b, bs: g53_exec.eval_ep_moe(x, w, ids, a, as_, b, bs, ep_axis="dp", ep_size=4, p_axis="dp", p_size=4, is_decode=True, use_tpu=False, parity=False), mesh=mesh_dp, in_specs=dp_specs, out_specs=P("dp", None))(x_j, tw_j, ti_j, lw1.w13, lw1.w13_s, lw1.w2, lw1.w2_s)))
    np.testing.assert_allclose(got_sc, got_ref, atol=2e-2, rtol=2e-2)
    mesh_tp, tp_sp = Mesh(np.asarray(devs[:4], dtype=object).reshape(1, 4, 1), ("dp", "tp", "ep")), g53.build_jw_pspecs(lw1, tp_axis="tp", ep_axis="tp")
    tp_specs = (P(), P(), P(), tp_sp.w13, tp_sp.w13_s, tp_sp.w2, tp_sp.w2_s)
    got_tp_tpu = np.asarray(jax.device_get(spmd_mesh.shard_map_compat(jax, lambda x, w, ids, a, as_, b, bs: g53_exec.eval_ep_moe(x, w, ids, a, as_, b, bs, ep_axis="tp", ep_size=4, tp_axis="tp", tp_size=4, is_decode=True, use_tpu=True, parity=False), mesh=mesh_tp, in_specs=tp_specs, out_specs=P())(x_j, tw_j, ti_j, lw1.w13, lw1.w13_s, lw1.w2, lw1.w2_s)))
    got_tp_ref = np.asarray(jax.device_get(spmd_mesh.shard_map_compat(jax, lambda x, w, ids, a, as_, b, bs: g53_exec.eval_ep_moe(x, w, ids, a, as_, b, bs, ep_axis="tp", ep_size=4, tp_axis="tp", tp_size=4, is_decode=True, use_tpu=False, parity=False), mesh=mesh_tp, in_specs=tp_specs, out_specs=P())(x_j, tw_j, ti_j, lw1.w13, lw1.w13_s, lw1.w2, lw1.w2_s)))
    np.testing.assert_allclose(got_tp_tpu, got_ref, atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(got_tp_ref, got_ref, atol=1e-4, rtol=1e-4)
    assert ep_moe.select_decode_moe_regime(4, 8, 2, 512, 512, lw1.w13, lw1.w13_s, 4, jax=SimpleNamespace(default_backend=lambda: "tpu"), has_shared=True) in ("lowtok_fused", "w4a8_sparse_sc") and ep_moe.select_decode_moe_regime(4, 8, 2, 512, 512, lw1.w13, lw1.w13_s, 4, jax=jax, has_shared=True) == "fallback"

def test_lowtok_block512_regime_and_shared_pspecs(tmp_path: Path) -> None:
    jax, jnp, _ = require_jax(4)
    w13_b512, s13_b512, tpu_jax = jnp.zeros((32, 6144, 4096), jnp.float8_e4m3fn), jnp.ones((32, 12, 1, 4096), jnp.float32), SimpleNamespace(default_backend=lambda: "tpu")
    for cap_mb, want in ((64, "lowtok_fused"), (32, "lowtok_fused"), (16, "w4a8_sparse_sc")):
        with mock.patch("jax.experimental.pallas.tpu", SimpleNamespace(get_tpu_info=lambda _m=cap_mb: SimpleNamespace(vmem_capacity_bytes=_m << 20)), create=True):
            assert ep_moe.select_decode_moe_regime(16, 256, 8, 6144, 2048, w13_b512, s13_b512, 8, jax=tpu_jax, has_shared=True) == want
    ckpt = make_synth_glm53_ckpt(tmp_path / "sh_dec", form="standard_fp8")
    runner = g53.Glm53Runner(_runner_cfg(ckpt, cp_size=1, dp_size=4, tp_size=1, ep_size=4, decode_parallel_mode="dp_ep", pd_role="decode", decode_buckets=[4]))
    runner.init()
    lw1_cpu = runner._jax_trunk._jw_by_phase["decode"].layers[1]
    assert lw1_cpu.sh_gu_dec is None and lw1_cpu.sh_down_dec is None
    _, jw_tpu, ps_tpu, _ = g53_stream.stream_spmd_weights(str(ckpt), runner.geometry, runner.layer_plan, runner._jax_trunk.plan, runner._jax_trunk._meshes, cfg_map=runner.config, use_tpu=True)
    lw1_tpu, ps1_tpu = jw_tpu.layers[1], ps_tpu.layers[1]
    assert (tuple(lw1_tpu.sh_gu_dec.shape), tuple(lw1_tpu.sh_gu_dec_s.shape), tuple(lw1_tpu.sh_down_dec.shape), tuple(lw1_tpu.sh_down_dec_s.shape)) == ((512, 1024), (1024,), (512, 512), (512,)) and lw1_tpu.sh_gu_dec.dtype == jnp.float8_e4m3fn and lw1_tpu.sh_down_dec.dtype == jnp.float8_e4m3fn
    assert all(tuple(p) == () for p in (ps1_tpu.sh_gu_dec, ps1_tpu.sh_gu_dec_s, ps1_tpu.sh_down_dec, ps1_tpu.sh_down_dec_s))
    lw1_req = g53_weights._requant_layer_tpu(lw1_cpu)
    assert tuple(lw1_req.sh_gu_dec.shape) == (512, 1024) and tuple(lw1_req.sh_down_dec.shape) == (512, 512)

def test_lowtok_ep_moe_decode_shared_noaux_parity(tmp_path: Path) -> None:
    jax, jnp, _ = require_jax(4)
    from jax.sharding import PartitionSpec as P
    from rtp_llm.tpu.worker.modules.base import linear
    ckpt = make_synth_glm53_ckpt(tmp_path / "lowtok_par", form="standard_fp8")
    runner = g53.Glm53Runner(_runner_cfg(ckpt, cp_size=1, dp_size=4, tp_size=1, ep_size=4, decode_parallel_mode="dp_ep", pd_role="decode", decode_buckets=[4]))
    runner.init()
    mesh_dp = runner._jax_trunk._meshes.for_phase("decode")
    _, jw_tpu, ps_tpu, _ = g53_stream.stream_spmd_weights(str(ckpt), runner.geometry, runner.layer_plan, runner._jax_trunk.plan, runner._jax_trunk._meshes, cfg_map=runner.config, use_tpu=True)
    lw1, lw1_sp = jw_tpu.layers[1], ps_tpu.layers[1]
    w13_q, s13_q = g53_weights.requant_experts_kn_block512_device(lw1.w13, lw1.w13_s.reshape(8, 1, 1024), jnp, block_size=128)
    w2_q, s2_q = g53_weights.requant_experts_kn_block512_device(lw1.w2, lw1.w2_s.reshape(8, 1, 512), jnp, block_size=128)
    lw_g4 = lw1._replace(w13=jax.device_put(w13_q, lw1.w13.sharding), w13_s=jax.device_put(s13_q.reshape(8, 4, 1, 1024), lw1.w13_s.sharding), w2=jax.device_put(w2_q, lw1.w2.sharding), w2_s=jax.device_put(s2_q.reshape(8, 4, 1, 512), lw1.w2_s.sharding))
    h_j = jnp.asarray(np.random.default_rng(41).normal(scale=0.1, size=(4, 512)).astype(np.float32), jnp.bfloat16)
    tk_ids_ref, tk_w_ref = router.route_noaux_bias_topk(h_j.astype(jnp.float32), lw_g4.router_w, lw_g4.router_b, topk=2, route_scale=2.5, score_func="sigmoid", norm_topk_prob=True, pin=False, return_ids_first=True)
    captured: List[Dict[str, Any]] = []
    fake_mod = SimpleNamespace(fused_moe_decode_lowtok=make_fake_lowtok_fn(jax, jnp, "dp", captured))
    in_sp = (P("dp", None), P("dp", None), P("dp", None), lw1_sp.w13, lw1_sp.w2, lw1_sp.w13_s, lw1_sp.w2_s, lw1_sp.sh_gu_dec, lw1_sp.sh_gu_dec_s, lw1_sp.sh_down_dec, lw1_sp.sh_down_dec_s)
    with mock.patch.dict(sys.modules, {"rtp_llm.tpu.worker.kernels.moe_decode.lowtok_fused": fake_mod}):
        got_lowtok = np.asarray(jax.device_get(spmd_mesh.shard_map_compat(jax, lambda x, w, ids, a, b, as_, bs, sg, sgs, sd, sds: ep_moe.lowtok_ep_moe_decode_shared(jax.lax.axis_index("dp"), x, None, a, b, as_, bs, sg, sgs, sd, sds, None, topk=2, ep_axis="dp", ep_size=4, n_loc_experts=2, topk_w_loc=w, topk_ids_loc=ids, routed_scale=1.0), mesh=mesh_dp, in_specs=in_sp, out_specs=P("dp", None))(h_j, tk_w_ref, tk_ids_ref, lw_g4.w13, lw_g4.w2, lw_g4.w13_s, lw_g4.w2_s, lw_g4.sh_gu_dec, lw_g4.sh_gu_dec_s, lw_g4.sh_down_dec, lw_g4.sh_down_dec_s)))
    assert len(captured) == 1 and captured[0]["router_logits"] is None and captured[0]["topk"] is None and captured[0]["sg_w"] is None and captured[0]["routed_scale"] == 1.0 and captured[0]["lowtok_opts"] is None
    ref_routed = np.asarray(jax.device_get(spmd_mesh.shard_map_compat(jax, lambda x, w, ids, a, as_, b, bs: ep_moe.ep_moe_w4a8_decode_sc(x, w, ids, a, as_, b, bs, ep_axis="dp", ep_size=4), mesh=mesh_dp, in_specs=(P("dp", None), P("dp", None), P("dp", None), lw1_sp.w13, lw1_sp.w13_s, lw1_sp.w2, lw1_sp.w2_s), out_specs=P("dp", None))(h_j, tk_w_ref, tk_ids_ref, lw_g4.w13, lw_g4.w13_s, lw_g4.w2, lw_g4.w2_s)))
    ref_shared = np.asarray(jax.device_get(g53_ops._lin(jax.nn.silu(g53_ops._lin(h_j, lw_g4.sh_gate, lw_g4.sh_gate_s, use_tpu=True, parity=False).astype(jnp.float32)) * g53_ops._lin(h_j, lw_g4.sh_up, lw_g4.sh_up_s, use_tpu=True, parity=False).astype(jnp.float32), lw_g4.sh_down, lw_g4.sh_down_s, use_tpu=True, parity=False)))
    np.testing.assert_allclose(got_lowtok, ref_routed.astype(np.float32) + ref_shared.astype(np.float32), atol=2e-2, rtol=2e-2)
    sc_calls, geom, dsa, pools = [], runner.geometry, g53_exec._PureJaxStageDsa(runner.geometry), runner.kv_pools
    mn0, mr0 = pools.mla_pair(1)
    mn_sp, mr_sp, _ = g53.build_pool_pspecs(runner._jax_trunk.plan, "decode")
    sl, ql, cu, pi, dist = jnp.ones((4,), jnp.int32), jnp.ones((4,), jnp.int32), jnp.arange(5, dtype=jnp.int32), jnp.arange(4, dtype=jnp.int32), jnp.array([4, 4, 4], jnp.int32)
    tp_pos, tp_seq, tp_val, tk_b = jnp.zeros((4,), jnp.int32), jnp.arange(4, dtype=jnp.int32), jnp.ones((4,), jnp.bool_), jnp.full((4, g53.TOPK), -1, jnp.int32)
    _call_layer = lambda use_lt: np.asarray(jax.device_get(spmd_mesh.shard_map_compat(jax, lambda x, lw_i, m_n, m_r, t_b, t_p, t_s, t_v: g53_ops.run_layer_core(x, lw_i, None, m_n, m_r, None, t_b, has_idx=False, is_moe=True, eval_ep_moe_fn=g53_ops.eval_ep_moe, geom=geom, dsa=dsa, tok_pos=t_p, tok_seq=t_s, tok_valid=t_v, seq_lens=sl, q_lens=ql, cu_q_lens=cu, page_indices=pi, dist=dist, s_b=4, p_b=1, k_scale=1.0, parity=False, use_tpu=True, is_decode=True, tp_axis=None, tp_size=1, ep_axis="dp", ep_size=4, p_axis="dp", p_size=4, kv_axis="dp", ppr=4, cp_method="allgather")[0], mesh=mesh_dp, in_specs=(P("dp", None), lw1_sp, mn_sp, mr_sp, P("dp", None), P("dp"), P("dp"), P("dp")), out_specs=P("dp", None))(h_j, (lw_g4 if use_lt else lw_g4._replace(sh_gu_dec=None)), mn0, mr0, tk_b, tp_pos, tp_seq, tp_val)))
    with mock.patch.object(jax, "default_backend", lambda: "tpu"), mock.patch.dict(sys.modules, {"rtp_llm.tpu.worker.kernels.moe_decode.lowtok_fused": fake_mod}), mock.patch.object(ep_moe, "ep_moe_w4a8_decode_sc", side_effect=lambda *a, **k: (sc_calls.append(1), jnp.zeros_like(a[0]))[1]), mock.patch.object(linear, "quantized_linear_tpu", side_effect=lambda x, w, ws: linear.fp8_decode_linear_w8a16(x, w, ws, w_is_nk=True, out_dtype=jnp.bfloat16)):
        out_lt = _call_layer(True)
        assert sc_calls == [] and len(captured) == 2 and captured[1]["lowtok_opts"].row_tile == 8 and captured[1]["lowtok_opts"].vmem_fraction == 0.75
    np.testing.assert_allclose(out_lt.astype(np.float32), _call_layer(False).astype(np.float32), atol=2e-2, rtol=2e-2)

def test_mtp_enabled_default_init_without_draft_jit_flag(tmp_path: Path) -> None:
    require_jax(1)
    ckpt = make_synth_glm53_ckpt(tmp_path / "mtp_def", form="mixed")
    r_def, r_rel, r_off = g53.Glm53Runner(_runner_cfg(ckpt, mtp_enabled=True)), g53.Glm53Runner(_runner_cfg(ckpt, mtp_enabled=True, release_host_weights=True)), g53.Glm53Runner(_runner_cfg(ckpt, mtp_enabled=True, glm53_mtp_draft_jit=False))
    r_def.init(), r_rel.init(), r_off.init()
    assert r_def._mtp_proposer is not None and r_def._mtp_draft_jit is not None and r_def.state()["mtp"]["proposer_ready"] is True and r_rel._mtp_proposer is not None and r_off._mtp_proposer is None and r_off.state()["mtp"]["proposer_ready"] is False

def test_pd_role_decode_mtp_commit_and_propose_multitoken(tmp_path: Path) -> None:
    require_jax(4)
    ckpt = make_synth_glm53_ckpt(tmp_path / "mtp_dec_pd", form="mixed")
    r_s = g53.Glm53Runner(_runner_cfg(ckpt, pd_role="decode", mtp_enabled=True, prefill_parallel_mode="single", decode_parallel_mode="single", decode_buckets=[1, 2]))
    r_s.init()
    res_s = r_s._mtp_proposer.commit_and_propose([[1, 2]], np.zeros((2, 512), np.float32), [[0]], [0], 2)
    assert len(res_s.first_proposal) == 1 and len(res_s.draft_tokens) == 1 and len(res_s.draft_tokens[0]) == 2 and res_s.draft_tokens[0][0] == res_s.first_proposal[0] and res_s.kv_lens_after == [3] and res_s.hiddens.shape == (2, 512)
    r_dp = g53.Glm53Runner(_runner_cfg(ckpt, pd_role="decode", mtp_enabled=True, prefill_parallel_mode="single", decode_parallel_mode="dp_ep", dp_size=4, ep_size=4, tp_size=1, decode_buckets=[4], kv_pool_layout="page_sharded", kv_groups={"mla_kv": 16, "indexer_kv": 16}))
    r_dp.init()
    res = r_dp._mtp_proposer.commit_and_propose([[1, 2]], np.ones((2, 512), np.float32) * 0.05, [[0]], [0], 2)
    res2 = r_dp._mtp_proposer.commit_and_propose([[1, 2], [3]], np.ones((3, 512), np.float32) * 0.05, [[0], [4]], [0, 0], 2)
    assert res.hiddens.shape == (2, 512) and res.kv_lens_after == [3] and len(res.draft_tokens) == 1 and res.draft_tokens[0][0] == res.first_proposal[0] and res2.hiddens.shape == (3, 512) and res2.kv_lens_after == [3, 2] and len(res2.draft_tokens) == 2 and [row[0] for row in res2.draft_tokens] == res2.first_proposal

def test_bug17_oversized_prompt_raises_pre_enqueue_error(tmp_path: Path) -> None:
    jax, _, _ = require_jax(1)
    runner = g53.Glm53Runner(_runner_cfg(make_synth_glm53_ckpt(tmp_path / "b17_ckpt", form="mixed"), async_max_in_flight=2, prefill_token_buckets=[16], decode_buckets=[2], pd_role="prefill"))
    runner.init()
    snap_before = np.asarray(jax.device_get(runner.kv_pools.mla_pair(0)[0])).copy()
    with pytest.raises(async_chain.PreEnqueueError, match="exceeds max bucket"): runner.forward({"input_ids": list(range(32)), "seq_lens": [0], "q_lens": [32], "cu_seqlens": [0, 32], "positions": list(range(32)), "block_tables": [[0]]})
    with pytest.raises(async_chain.PreEnqueueError, match="forbids phase"): runner.forward({"input_ids": [1], "seq_lens": [4], "q_lens": [1], "cu_seqlens": [0, 1], "positions": [4], "block_tables": [[0]]})
    st = runner.async_chain.stats()
    assert st["poisoned"] is False and st["in_flight"] == 0 and st["reserved"] == 0
    np.testing.assert_array_equal(np.asarray(jax.device_get(runner.kv_pools.mla_pair(0)[0])), snap_before)
    assert runner.forward({"input_ids": [1, 2, 3, 4], "seq_lens": [0], "q_lens": [4], "cu_seqlens": [0, 4], "positions": [0, 1, 2, 3], "block_tables": [[0]]})["hidden_states"][2] == [4, 512]


def test_bug18_glm53_chunked_prefill_incremental_kv_read_parity(tmp_path: Path) -> None:
    jax, _, _ = require_jax(1)
    ckpt = make_synth_glm53_ckpt(tmp_path / "b18_ckpt", form="mixed")
    cli_p = (srv_p := ServerHandle(g53.runner_factory)).client()
    try:
        cli_p.init(_runner_cfg(ckpt, pd_role="prefill", prefill_token_buckets=[16], decode_buckets=[1], kv_groups={"mla_kv": 8, "indexer_kv": 8}))
        r_d = g53.Glm53Runner(_runner_cfg(ckpt, pd_role="decode", prefill_token_buckets=[16], decode_buckets=[1], kv_groups={"mla_kv": 8, "indexer_kv": 8}))
        r_d.init()
        p_pools, d_pools = srv_p.runner().kv_pools, r_d.kv_pools
        assert p_pools is not None and d_pools is not None
        cli_p.forward({"input_ids": list(range(1, 9)), "seq_lens": [0], "q_lens": [8], "cu_seqlens": [0, 8], "positions": list(range(8)), "block_tables": [[1, 2]]})
        snap_mla = {l: (np.asarray(jax.device_get(p_pools.mla_pair(l)[0][1])).copy(), np.asarray(jax.device_get(p_pools.mla_pair(l)[1][1])).copy()) for l in sorted(p_pools.mla_nope)}
        snap_idx = {l: np.asarray(jax.device_get(p_pools.indexer_row(l)[1])).copy() for l in sorted(p_pools.indexer_kv)}
        for tag in ("mla_kv", "indexer_kv"): r_d.kv_write([1], None, cli_p.kv_read([1], tag=tag), tag=tag)
        cli_p.forward({"input_ids": list(range(9, 17)), "seq_lens": [1024], "q_lens": [8], "cu_seqlens": [0, 8], "positions": list(range(1024, 1032)), "block_tables": [[1, 2]]})
        for l, (mn1, mr1) in snap_mla.items(): (np.testing.assert_array_equal(np.asarray(jax.device_get(p_pools.mla_pair(l)[0][1])), mn1), np.testing.assert_array_equal(np.asarray(jax.device_get(p_pools.mla_pair(l)[1][1])), mr1))
        for l, ix1 in snap_idx.items(): np.testing.assert_array_equal(np.asarray(jax.device_get(p_pools.indexer_row(l)[1])), ix1)
        for tag in ("mla_kv", "indexer_kv"): r_d.kv_write([2], None, cli_p.kv_read([2], tag=tag), tag=tag)
        assert_pools_block_equal(jax, p_pools, d_pools, (1, 2))
        dec_out = r_d.forward({"input_ids": [17], "seq_lens": [1032], "q_lens": [1], "cu_seqlens": [0, 1], "positions": [1032], "block_tables": [[1, 2]]})
        assert dec_out["hidden_states"][2] == [1, 512] and np.all(np.isfinite(decode_bf16_wire(dec_out["hidden_states"])))
    finally: cli_p.close(), srv_p.close()


@pytest.mark.parametrize("scale_kind", ["uint16", "float32"])
def test_requant_experts_nk_to_kn_block512_device_parity(scale_kind: str) -> None:
    jax, jnp, _ = require_jax(1)
    rng = np.random.default_rng(31)
    w_nk_u8, s_f32 = rng.integers(0x18, 0x38, size=(2, 128, 512), dtype=np.uint8), rng.uniform(0.05, 0.25, size=(2, 1, 4)).astype(np.float32)
    if scale_kind == "uint16":
        from rtp_llm.tpu.worker.runtime import bf16_wire
        s_raw, s_ref = (v := f32_to_bf16_u16(s_f32)), bf16_wire.bf16_u16_to_f32(v)
    else: s_raw = s_ref = s_f32
    dev0, w_kn_u8, s_kn_f32 = jax.devices()[0], np.ascontiguousarray(np.swapaxes(w_nk_u8, 1, 2)), np.ascontiguousarray(np.swapaxes(s_ref, 1, 2))
    ref_q, ref_s = g53_weights.requant_experts_kn_block512_on_device(jax, jnp, w_kn_u8, s_kn_f32, dev0, jit_cache={}, block_size=512)
    got_q, got_s = jax.jit(lambda w, s: g53_weights.requant_experts_nk_to_kn_block512_device(w, s, jnp, block_size=512))(jax.device_put(w_nk_u8, dev0), jax.device_put(s_raw, dev0))
    assert tuple(got_q.shape) == (2, 512, 128) and got_q.dtype == jnp.float8_e4m3fn
    assert float(np.max(np.abs((np.asarray(ref_q, np.float32) * np.asarray(ref_s, np.float32)) - (np.asarray(got_q, np.float32) * np.asarray(got_s, np.float32))))) < 1e-2
    np.testing.assert_allclose(np.asarray(got_s, np.float32), np.asarray(ref_s, np.float32), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("avail_gib,expected_depth", [(48, 2), (64, 4)])
def test_remote_cache_depth_cap_memory_guard(avail_gib: int, expected_depth: int) -> None:
    est_3g, seen_workers, orig_tpe = 3 * (1024**3), [], remote_cache.concurrent.futures.ThreadPoolExecutor
    fake_src = type("_FakeSrc", (), {"__contains__": staticmethod(lambda k: k == "w"), "tensor_spec": staticmethod(lambda _k: remote_cache.TensorMeta("w", "U8", (1,), est_3g)), "iter_tensors": staticmethod(lambda keys, **_kw: [(k, k) for k in keys])})()
    _rec_pool = lambda *a, max_workers=1, **kw: (seen_workers.append(int(max_workers)), orig_tpe(*a, max_workers=max_workers, **kw))[1]
    with mock.patch.object(remote_cache, "_proc_mem_available_bytes", return_value=avail_gib * (1024**3)), mock.patch.object(remote_cache.concurrent.futures, "ThreadPoolExecutor", side_effect=_rec_pool):
        list(remote_cache.iter_layer_buffers(fake_src, [(0, ["w"]), (1, ["w"])], lookahead=4, allow_lru=False))
    assert seen_workers[0] == expected_depth


def test_spmd_mesh_replicated_global_placement_zero_slice() -> None:
    from jax.sharding import PartitionSpec as P
    from rtp_llm.tpu.tests.worker import _fake_jax

    fj = _fake_jax.FakeMultiHostJax([_fake_jax.FakeMultiHostDevice(i, i // 8, i % 8) for i in range(32)], local_process_index=1)
    sh, arr = fj.sharding.NamedSharding(_fake_jax.FakeMesh(np.array(fj.devices()).reshape(4, 2, 4), ("dp", "ep", "tp")), P()), np.arange(24, dtype=np.float32).reshape(6, 4)
    with mock.patch.object(sh, "addressable_devices_indices_map", wraps=sh.addressable_devices_indices_map) as spy_idx:
        out = spmd_mesh.put_host_array_to_global_sharding(fj, arr, arr.shape, sh)
    assert spy_idx.call_count == 1 and len(fj.make_array_calls) == 1 and len(out.addressable_shards) == 8 and len(fj.device_put_calls) == 8
    np.testing.assert_array_equal(np.asarray(out.addressable_shards[0].data), arr)


def test_exec_disk_cache_warm_restart_pjrt_hits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    require_jax(1)
    from rtp_llm.tpu.worker.runtime import compile_cache, exec_disk_cache

    ckpt, cc_dir = make_synth_glm53_ckpt(tmp_path / "edc_ckpt", form="mixed"), tmp_path / "cc_dir"
    monkeypatch.setenv("RTP_TPU_EXEC_DISK_CACHE", "1")
    exec_disk_cache.reset_default_cache(), compile_cache.reset_active_scope()
    cfg = _runner_cfg(ckpt, jit_cache=True, jit_cache_dir=str(cc_dir), prefill_token_buckets=[4], decode_buckets=[1], precompile_workers=2)
    r1 = g53.Glm53Runner(cfg)
    r1.init(), r1._jax_trunk.warmup(phases=["prefill", "decode"])
    ec1, ckeys = r1._jax_trunk._layer_exec._exec_cache, r1._jax_trunk._layer_exec.compiled_keys()
    assert len(list(cc_dir.rglob("*.pjrt"))) >= 3 and ec1 is not None and ec1.stats().saves >= 3 and any(type(k) is tuple and k[0] == "layer_prefill_apg3" for k in ckeys) and any(type(k) is tuple and k[0] == "layer_decode" for k in ckeys)
    exec_disk_cache.reset_default_cache(), compile_cache.reset_active_scope()
    r2 = g53.Glm53Runner(cfg)
    r2.init(), r2._jax_trunk.warmup(phases=["prefill", "decode"])
    ec2 = r2._jax_trunk._layer_exec._exec_cache
    assert ec2 is not None and ec2.stats().hits >= 3 and ec2.stats().saves == 0


@pytest.mark.parametrize("in_dtype", ["float32", "bfloat16"])
def test_mtp_draft_fp8_head_w_greedy_and_logits_parity(in_dtype: str) -> None:
    jax, jnp, _ = require_jax(1)
    from rtp_llm.tpu.worker.models.glm53 import mtp_draft as g53_mtp
    from rtp_llm.tpu.worker.modules.base import linear

    rng = np.random.default_rng(42)
    w_bf16 = jnp.asarray(rng.normal(scale=0.25, size=(160, 128)).astype(np.float32), jnp.bfloat16)
    h_in = jnp.asarray(rng.normal(scale=0.35, size=(4, 128)).astype(np.float32), jnp.bfloat16 if in_dtype == "bfloat16" else jnp.float32)
    wq, ws = linear.requant_2d_fp8(w_bf16)
    np.testing.assert_array_equal(np.asarray(jax.device_get(g53_mtp._greedy_sample_head_jax(h_in, (wq, ws), chunk_rows=64))), np.asarray(jax.device_get(g53_mtp._greedy_sample_head_jax(h_in, w_bf16, chunk_rows=64))))
    assert float(np.max(np.abs(np.asarray(jax.device_get(g53_mtp._head_logits_jax(h_in, (wq, ws))), np.float32) - np.asarray(jax.device_get(g53_mtp._head_logits_jax(h_in, w_bf16)), np.float32)))) < 0.25


def test_mtp_round_step_parity_and_exec_disk_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    require_jax(1)
    from rtp_llm.tpu.worker.runtime import compile_cache, exec_disk_cache

    ckpt, cc_dir = make_synth_glm53_ckpt(tmp_path / "mtp_edc", form="mixed"), tmp_path / "mtp_cc"
    monkeypatch.setenv("RTP_TPU_EXEC_DISK_CACHE", "1")
    exec_disk_cache.reset_default_cache(), compile_cache.reset_active_scope()
    cfg = _runner_cfg(ckpt, mtp_enabled=True, jit_cache=True, jit_cache_dir=str(cc_dir), prefill_token_buckets=[4], decode_buckets=[2], precompile_workers=2)
    r1 = g53.Glm53Runner(cfg)
    r1.init(), r1._mtp_draft_jit.warmup(phases=["decode"], k_steps_list=[1, 2])
    assert r1._mtp_draft_jit._layer_exec._exec_cache is not None and r1._mtp_draft_jit._layer_exec._exec_cache.stats().saves >= 3
    ph = np.ones((2, 512), np.float32) * 0.05
    with mock.patch.object(r1._mtp_draft_jit, "round_step", wraps=r1._mtp_draft_jit.round_step) as spy_rs: res_fast = r1._mtp_proposer.commit_and_propose([[3], [4]], ph, [[0], [1]], [0, 0], 3)
    with mock.patch.object(r1._mtp_proposer, "_commit_device", wraps=r1._mtp_proposer._commit_device) as spy_cd: res_ref = r1._mtp_proposer.commit_and_propose([[3], [4]], ph, [[0], [1]], [0, 0], 3)
    assert spy_rs.call_count == 1 and spy_cd.call_count == 1 and res_fast.draft_tokens == res_ref.draft_tokens and res_fast.first_proposal == res_ref.first_proposal
    np.testing.assert_allclose(res_fast.hiddens, res_ref.hiddens, atol=1e-4, rtol=1e-4)
    exec_disk_cache.reset_default_cache(), compile_cache.reset_active_scope()
    r2 = g53.Glm53Runner(cfg)
    r2.init(), r2._mtp_draft_jit.warmup(phases=["decode"], k_steps_list=[1, 2])
    assert r2._mtp_draft_jit._layer_exec._exec_cache is not None and r2._mtp_draft_jit._layer_exec._exec_cache.stats().hits >= 3 and r2._mtp_draft_jit._layer_exec._exec_cache.stats().saves == 0


def test_glm53_bug16_concurrent_kv_read_write_and_forward_no_deleted_array(tmp_path: Path) -> None:
    """BUG-16: concurrent kv_read, kv_write, and donated forward_device never touch deleted buffers."""
    import concurrent.futures, jax
    from rtp_llm.tpu.worker import server_helpers

    require_jax(1)
    r = g53.Glm53Runner(_runner_cfg(make_synth_glm53_ckpt(tmp_path / "bug16_race", form="mixed"), mtp_enabled=True, prefill_token_buckets=[4], decode_buckets=[2]))
    r.init()
    payload, errors = r.kv_read([0], [0], tag=g53.TAG_MLA_KV), []
    assert len(payload) > 0

    def _w(fn: Any) -> None:
        try:
            for _ in range(12): fn()
        except BaseException as exc: errors.append(exc)  # noqa: BLE001

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for f in (
            ex.submit(_w, lambda: r.forward({"token_ids": [1, 2], "positions": [0, 1], "seq_lens": [2], "q_lens": [2], "cu_q_lens": [0, 2], "block_tables": [[0]], "mode": "prefill"})),
            ex.submit(_w, lambda: len(r.kv_read([0], [0], tag=g53.TAG_MLA_KV)) == len(payload) or (_ for _ in ()).throw(AssertionError("len"))),
            ex.submit(_w, lambda: (r.kv_write([1], [0], payload, tag=g53.TAG_MLA_KV), server_helpers._sync_kv_write_completion(r, [0], g53.TAG_MLA_KV))),
        ): f.result()
    assert not errors, errors
    jax.clear_caches()


def test_glm53_bug16_dp_ep_concurrent_kv_write_and_decode_no_deadlock(tmp_path: Path) -> None:
    """BUG-16 lock order: dp_ep decode (_kv_pool_lock) vs kv_write/kv_wait_ready."""
    import concurrent.futures, jax

    require_jax(2)
    ckpt = make_synth_glm53_ckpt(tmp_path / "bug16_dpep", form="mixed")
    r = g53.Glm53Runner(_runner_cfg(ckpt, mtp_enabled=True, prefill_token_buckets=[4], decode_buckets=[2], decode_parallel_mode="dp_ep", dp_size=2, ep_size=2, kv_pool_layout="page_sharded", num_blocks=16))
    r.init()
    payload, errors = r.kv_read([0], [0], tag=g53.TAG_MLA_KV), []

    def _run_dec() -> None:
        try:
            for i in range(10): r.forward({"token_ids": [1, 2], "positions": [1, 1], "seq_lens": [1, 1], "q_lens": [1, 1], "cu_q_lens": [0, 1, 2], "block_tables": [[i % 4], [8 + ((i + 1) % 4)]], "mode": "decode"})
        except BaseException as exc: errors.append(exc)  # noqa: BLE001

    def _run_io(is_write: bool) -> None:
        from rtp_llm.tpu.worker import server_helpers
        try:
            for i in range(10):
                blk = 4 + (i % 4)
                if is_write: r.kv_write([blk], [0], payload, tag=g53.TAG_MLA_KV), server_helpers._sync_kv_write_completion(r, [0], g53.TAG_MLA_KV)
                else: assert len(r.kv_read([blk], [0], tag=g53.TAG_MLA_KV)) == len(payload)
        except BaseException as exc: errors.append(exc)  # noqa: BLE001

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for f in (ex.submit(_run_dec), ex.submit(_run_io, False), ex.submit(_run_io, True)): f.result()
    assert not errors, errors
    jax.clear_caches()


def test_dp_single_rank_ownership_and_zero_d2h_aux(tmp_path: Path) -> None:
    """Cover CUDA-style stateless DP rank ownership (no migration), zero-D2H prefill aux (>s_b), and last-only mtp_commit."""
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.models.glm53 import runner as g53_r
    from rtp_llm.tpu.worker.quant import tuned_v7
    from rtp_llm.tpu.worker.runtime import async_chain, batch_meta, pd_wire, spmd_mesh

    plan_dp = g53_cfg.resolve_glm53_spmd_plan({"decode_parallel_mode": "dp_ep", "dp_size": 2, "ep_size": 2, "decode_buckets": [2, 4]}, g53_cfg.Glm53Geometry(), visible_devices=2)
    step_ok = g53_cfg.build_step_meta({"cu_seqlens": [0, 1], "kv_lens": [17], "block_tables": [[2, 3]]}, num_blocks={"mla_kv": 4, "indexer_kv": 4}, page_size=16)
    _, slots_step, seq_order, eff_sb, _ = g53_exec.resolve_dp_step_stateless(plan_dp, "decode", step_ok, 4, 4, decode_buckets=[2, 4])
    assert seq_order == [0] and eff_sb == 4 and slots_step[0] // 2 == 1
    assert spmd_mesh.resolve_dp_seq_ranks([[0, 1], [2, 3]], [17, 17], [1, 1], 16, 2, 2, exc_type=async_chain.PreEnqueueError) == [0, 1]
    with pytest.raises(async_chain.PreEnqueueError, match="multiple DP ranks"):
        spmd_mesh.resolve_dp_seq_ranks([[0, 3]], [17], [1], 16, 2, 2, exc_type=async_chain.PreEnqueueError)
    for nb, no, ni in ((16, 1536, 5120), (64, 576, 5120), (512, 3072, 5120), (2048, 5120, 1536)):
        assert tuned_v7.lookup(nb, no, ni, "float8_e4m3fn", "float8_e4m3fn") is not None
    assert batch_meta.last_token_indices({"cu_seqlens": [0, 4, 9], "last_token_only": True, "capture_aux_hidden": True, "cache_device_hidden": True}, 9) == [3, 8]
    assert batch_meta.last_token_indices({"cu_seqlens": [0, 4, 9], "last_token_only": True, "capture_aux_hidden": True}, 9) is None
    f_no_aux = g53_r._Glm53AsyncFuture(np.ones((2, 4), np.float32), np.ones((9, 4), np.float32), None, skip_aux_wire=True, lt_idx=[3, 8], total_tokens=9)
    assert f_no_aux.aux_wire(9) is None and f_no_aux.device_get().shape == (9, 4)

    ckpt_pf = make_synth_glm53_ckpt(tmp_path / "ckpt_pf_0d2h", form="mixed")
    r_pf = g53.Glm53Runner({"model_path": str(ckpt_pf), "kv_groups": {"mla_kv": 8, "indexer_kv": 8}, "page_size": g53.PAGE_SIZE, "max_seq_len": 1024, "jax_trunk": True, "mtp_enabled": True, "prefill_parallel_mode": "single", "decode_parallel_mode": "single", "prefill_token_buckets": [32], "decode_buckets": [16], "async_max_in_flight": 2})
    r_pf.init()
    hdl_18 = r_pf.submit_async({protocol.INPUT_TOKEN_IDS: list(range(1, 19)), protocol.INPUT_POSITIONS: list(range(18)), protocol.INPUT_CU_SEQLENS: [0, 18], protocol.INPUT_SEQ_LENS: [0], protocol.INPUT_Q_LENS: [18], protocol.INPUT_BLOCK_TABLES: [[0]], protocol.INPUT_MODE: protocol.MODE_PREFILL, protocol.INPUT_CAPTURE_AUX_HIDDEN: True, protocol.INPUT_CACHE_DEVICE_HIDDEN: True, protocol.INPUT_LAST_TOKEN_ONLY: True})
    pf_res = r_pf.async_chain.fetch(hdl_18, timeout_s=30.0)
    dh_18 = pf_res[protocol.DEVICE_HIDDEN_HANDLE_KEY]
    assert protocol.AUX_HIDDEN_STATES_KEY not in pf_res
    resolved_18 = r_pf.async_chain.spec_cache.resolve_spec_inputs({protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE: dh_18, protocol.MTP_INPUT_PAIRED_HIDDEN_ROWS: list(range(18))})
    assert int(resolved_18[protocol.MTP_INPUT_PAIRED_HIDDENS].tensor.shape[0]) >= 18
    c_res = r_pf.mtp_commit({protocol.MTP_INPUT_ACCEPTED_TOKENS: [list(range(1, 19))], protocol.MTP_INPUT_PAIRED_HIDDENS: resolved_18[protocol.MTP_INPUT_PAIRED_HIDDENS], protocol.MTP_INPUT_DRAFT_BLOCK_TABLES: [[1]], protocol.MTP_INPUT_DRAFT_KV_LENS: [0], "last_only_rows": True, "skip_greedy": True})
    assert c_res["last_only_rows_used"] is True and "hiddens" not in c_res and c_res["last_hidden"][2] == [1, 512] and c_res["first_proposal"] == [0]
    c_skip = r_pf.mtp_commit({protocol.MTP_INPUT_ACCEPTED_TOKENS: [list(range(1, 19))], protocol.MTP_INPUT_PAIRED_HIDDENS: resolved_18[protocol.MTP_INPUT_PAIRED_HIDDENS], protocol.MTP_INPUT_DRAFT_BLOCK_TABLES: [[1]], protocol.MTP_INPUT_DRAFT_KV_LENS: [0], "skip_greedy": True, protocol.MTP_INPUT_SKIP_WIRE_HIDDENS: True})
    assert c_skip["hiddens"][2] == [18, 512] and c_skip["last_hidden"][2] == [1, 512] and c_skip["first_proposal"] == [0]

    # 4. Draft KV layer 0 <-> mtp_layer wire roundtrip and non-mutating pd_wire.prewarm_kv_scatter.
    ckpt = make_synth_glm53_ckpt(tmp_path / "ckpt_draft_wire", form="mixed")
    r = g53.Glm53Runner({"model_path": str(ckpt), "kv_groups": {"mla_kv": 8, "indexer_kv": 8}, "page_size": g53.PAGE_SIZE, "max_seq_len": 1024, "jax_trunk": True, "mtp_enabled": True, "prefill_parallel_mode": "single", "decode_parallel_mode": "single"})
    r.init()
    p_d, pi_d = r.kv_read([1], [0], tag="draft_mla_kv"), r.kv_read([1], [0], tag="draft_indexer_kv")
    assert r.kv_write([2], [0], p_d, tag="draft_mla_kv") >= 0 and r.kv_write([2], [0], pi_d, tag="draft_indexer_kv") >= 0
    mesh = jax.sharding.Mesh(np.array([jax.devices()[0]]), ("x",))
    assert pd_wire.prewarm_kv_scatter([jax.device_put(jnp.zeros((8, 4), jnp.bfloat16), NamedSharding(mesh, P()))], caps=(1, 2)) == 2
    adp, ml = r._pd_kv_wire_adapter(), r.layer_plan.mtp_layer
    assert adp._layer_lock(adp.parse("draft_mla_kv")[0], 0) is pd_wire.get_layer_io_lock(g53.TAG_MLA_KV, ml) and adp._layer_lock(adp.parse("draft_indexer_kv")[0], 0) is pd_wire.get_layer_io_lock(g53.TAG_INDEXER_KV, ml)
    d_errs: list[BaseException] = []

    def _d_fn(fn: Any) -> None:
        try:
            for _ in range(4): fn()
        except BaseException as exc: d_errs.append(exc)  # noqa: BLE001

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(_d_fn, lambda: (lambda mn, mr: r._mtp_draft_jit._store_pools(mn, mr, r.kv_pools.indexer_row(ml)))(*r.kv_pools.mla_pair(ml)) if r._mtp_draft_jit._pool_lock() else None)
        f2 = ex.submit(_d_fn, lambda: r.kv_write([2], [0], r.kv_read([1], [0], tag="draft_mla_kv"), tag="draft_mla_kv"))
        for f in (f1, f2): f.result()
    assert not d_errs, d_errs
    if len(jax.devices()) >= 8:
        r_dp = g53.Glm53Runner({"model_path": str(ckpt), "kv_groups": {"mla_kv": 8, "indexer_kv": 8}, "page_size": g53.PAGE_SIZE, "max_seq_len": 1024, "jax_trunk": True, "mtp_enabled": True, "aot_dispatch": True, "assert_no_runtime_compile": True, "kv_pool_layout": "page_sharded", "pd_role": "decode", "prefill_parallel_mode": "single", "decode_parallel_mode": "dp_ep", "dp_size": 8, "ep_size": 8, "decode_buckets": [1, 2], "prefill_token_buckets": [16, 32], "async_max_in_flight": 2, "async_token_subst": True, "mtp_jit": True, "gen_num_per_cycle": 3, "glm53_warmup_buckets": True})
        r_dp.init()
        hdl = r_dp.submit_async({protocol.INPUT_TOKEN_IDS: [1, 2, 3, 4], protocol.INPUT_POSITIONS: [1, 2, 3, 4], protocol.INPUT_CU_SEQLENS: [0, 4], protocol.INPUT_SEQ_LENS: [1], protocol.INPUT_Q_LENS: [4], protocol.INPUT_BLOCK_TABLES: [[0]], protocol.INPUT_MODE: protocol.MODE_DECODE, protocol.INPUT_IS_TARGET_VERIFY: True, protocol.INPUT_COMPUTE_LM_HEAD: True, protocol.INPUT_RETURN_SAMPLED_TOKENS: True, protocol.INPUT_SKIP_WIRE_HIDDEN: True, protocol.INPUT_CAPTURE_AUX_HIDDEN: True, protocol.INPUT_CACHE_DEVICE_HIDDEN: True})
        dh = r_dp.async_chain.fetch(hdl, timeout_s=30.0)[protocol.DEVICE_HIDDEN_HANDLE_KEY]
        rd = r_dp.mtp_round_dispatch(r_dp.async_chain.spec_cache.resolve_spec_inputs({protocol.MTP_INPUT_ACCEPTED_TOKENS: [[10]], protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE: dh, protocol.MTP_INPUT_PAIRED_HIDDEN_ROWS: [0], protocol.MTP_INPUT_DRAFT_BLOCK_TABLES: [[0]], protocol.MTP_INPUT_DRAFT_KV_LENS: [1], protocol.MTP_INPUT_NUM_TOKENS: 4, protocol.MTP_INPUT_SKIP_WIRE_HIDDENS: True}))
        assert rd.round_future.materialize()["kv_lens_after"] == [5]
    jax.clear_caches()


@pytest.mark.parametrize("skip_wire", [True, False])
def test_glm53_to_host_np_and_skip_wire_no_device_get(tmp_path: Path, skip_wire: bool) -> None:
    import jax
    from rtp_llm.tpu.worker.modules.speculative import mtp
    from rtp_llm.tpu.worker.runtime import pd_wire, spmd_mesh

    ckpt = make_synth_glm53_ckpt(tmp_path / f"ckpt_sw_{int(skip_wire)}", form="mixed")
    prewarm_calls, kv_warm_calls, fetched_shapes, in_th = [], [], [], [0]
    orig = (g53.Glm53Runner.prewarm_sampling_and_future_map, pd_wire.prewarm_kv_gather, pd_wire.prewarm_kv_scatter, spmd_mesh.to_host_np, jax.device_get)

    def _spy_to_host(jm: Any, arr: Any, **kw: Any) -> Any:
        assert type(arr) not in (tuple, list)
        fetched_shapes.append(tuple(int(d) for d in arr.shape))
        in_th[0] += 1
        try: return orig[3](jm, arr, **kw)
        finally: in_th[0] -= 1

    def _spy_dget(*a: Any, **kw: Any) -> Any:
        assert in_th[0] > 0, "direct jax.device_get outside spmd_mesh.to_host_np"
        return orig[4](*a, **kw)

    try:
        g53.Glm53Runner.prewarm_sampling_and_future_map = lambda self, *a, **kw: (prewarm_calls.append(kw), orig[0](self, *a, **kw))[1]
        pd_wire.prewarm_kv_gather = lambda *a, **kw: kv_warm_calls.append("g") or 0
        pd_wire.prewarm_kv_scatter = lambda *a, **kw: kv_warm_calls.append("s") or 0
        r = g53.Glm53Runner({"model_path": str(ckpt), "kv_groups": {"mla_kv": 8, "indexer_kv": 8}, "page_size": g53.PAGE_SIZE, "max_seq_len": 1024, "jax_trunk": True, "mtp_enabled": True, "prefill_parallel_mode": "single", "decode_parallel_mode": "single", "prefill_token_buckets": [32], "decode_buckets": [1, 2], "glm53_warmup_buckets": True})
        r.init()
        assert not kv_warm_calls and len(prewarm_calls) == 2
        assert all((not kw["prewarm_logits"]) and (not kw["prewarm_pad_rows"]) and (not kw["warm_alias"]) for kw in prewarm_calls)
        assert prewarm_calls[0]["warm_future_map"] is False and prewarm_calls[0]["slice_sources"] == (16,) and prewarm_calls[0]["gather_buckets"] is None
        assert prewarm_calls[1]["warm_future_map"] is True and prewarm_calls[1]["slice_sources"] == (1, 2, 16) and prewarm_calls[1]["greedy_buckets"] == (1, 2, 4, 8, 16) and all(db in prewarm_calls[1]["gather_buckets"] for db in (1, 2))
        spmd_mesh.to_host_np, jax.device_get = _spy_to_host, _spy_dget
        res = r.mtp_commit({protocol.MTP_INPUT_ACCEPTED_TOKENS: [[1, 2, 3, 4], [5, 6]], protocol.MTP_INPUT_PAIRED_HIDDENS: mtp.mtp_hidden_to_wire(np.ones((6, 512), np.float32) * 0.05), protocol.MTP_INPUT_DRAFT_BLOCK_TABLES: [[0], [1]], protocol.MTP_INPUT_DRAFT_KV_LENS: [0, 0], "skip_greedy": True, protocol.MTP_INPUT_SKIP_WIRE_HIDDENS: skip_wire})
        assert res["first_proposal"] == [0, 0] and res["last_hidden"][2] == [2, 512]
        assert ((32, 512) not in fetched_shapes) if skip_wire else ((32, 512) in fetched_shapes)
    finally:
        g53.Glm53Runner.prewarm_sampling_and_future_map, pd_wire.prewarm_kv_gather, pd_wire.prewarm_kv_scatter, spmd_mesh.to_host_np, jax.device_get = orig
        jax.clear_caches()


@pytest.mark.parametrize("lean", [True, False])
def test_glm53_fused_round_step_parity_lock_and_lowtok(tmp_path: Path, lean: bool) -> None:
    import jax, jax.numpy as jnp
    from rtp_llm.tpu.worker.modules.moe import ep_moe
    from rtp_llm.tpu.worker.models.glm53 import kv_pools as g53_kv

    tpu_j, orig_vmem = type("_Tpu", (), {"default_backend": staticmethod(lambda: "tpu")}), ep_moe._DEFAULT_MOCK_VMEM_BYTES
    w13_s, s13_s = jax.ShapeDtypeStruct((8, 5120, 3072), jnp.float8_e4m3fn), jax.ShapeDtypeStruct((8, 1, 1, 5120), jnp.float32)
    try:
        ep_moe._DEFAULT_MOCK_VMEM_BYTES = 64 << 20
        assert all(ep_moe.select_decode_moe_regime(t, 256, 8, 5120, 1536, w13_s, s13_s, 32, tpu_j, has_shared=True, lowtok_max_tokens=128) == "lowtok_fused" for t in (32, 64, 96, 128))
    finally: ep_moe._DEFAULT_MOCK_VMEM_BYTES = orig_vmem
    if len(jax.devices()) < 8: return
    ckpt = make_synth_glm53_ckpt(tmp_path / f"ckpt_fused_{int(lean)}", form="mixed")
    r = g53.Glm53Runner({"model_path": str(ckpt), "kv_groups": {"mla_kv": 8, "indexer_kv": 8}, "page_size": g53.PAGE_SIZE, "max_seq_len": 1024, "jax_trunk": True, "mtp_enabled": True, "aot_dispatch": True, "assert_no_runtime_compile": True, "kv_pool_layout": "page_sharded", "pd_role": "decode", "prefill_parallel_mode": "single", "decode_parallel_mode": "dp_ep", "dp_size": 8, "ep_size": 8, "decode_buckets": [8], "prefill_token_buckets": [16, 32], "async_max_in_flight": 2, "mtp_jit": True, "gen_num_per_cycle": 3, "glm53_warmup_buckets": True})
    r.init()
    acc, bt, kvs = [[11, 12], [21]], [[0], [3]], [1, 2]
    dh = r.async_chain.fetch(r.submit_async({protocol.INPUT_TOKEN_IDS: [1, 2, 3, 4], protocol.INPUT_POSITIONS: [1, 2, 3, 4], protocol.INPUT_CU_SEQLENS: [0, 1, 4], protocol.INPUT_SEQ_LENS: [1, 2], protocol.INPUT_Q_LENS: [1, 3], protocol.INPUT_BLOCK_TABLES: bt, protocol.INPUT_MODE: protocol.MODE_DECODE, protocol.INPUT_IS_TARGET_VERIFY: True, protocol.INPUT_COMPUTE_LM_HEAD: True, protocol.INPUT_RETURN_SAMPLED_TOKENS: True, protocol.INPUT_SKIP_WIRE_HIDDEN: True, protocol.INPUT_CAPTURE_AUX_HIDDEN: True, protocol.INPUT_CACHE_DEVICE_HIDDEN: True}), timeout_s=30.0)[protocol.DEVICE_HIDDEN_HANDLE_KEY]
    res_in = r.async_chain.spec_cache.resolve_spec_inputs({protocol.MTP_INPUT_ACCEPTED_TOKENS: acc, protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE: dh, protocol.MTP_INPUT_PAIRED_HIDDEN_ROWS: [1, 2, 0], protocol.MTP_INPUT_DRAFT_BLOCK_TABLES: bt, protocol.MTP_INPUT_DRAFT_KV_LENS: kvs, protocol.MTP_INPUT_NUM_TOKENS: 4, protocol.MTP_INPUT_SKIP_WIRE_HIDDENS: lean})
    ctrl = r._mtp_draft_jit
    with mock.patch.object(ctrl, "round_step", wraps=ctrl.round_step) as spy_rs:
        rd = r.mtp_round_dispatch(res_in)
    assert spy_rs.call_count == 1 and sum(v for k, v in ctrl._layer_exec._launch_counts.items() if k[0] == "draft_step") == 0
    assert rd.device_tokens is not None and rd.device_tokens.is_fully_addressable and rd.round_future.materialize()["draft_tokens"] is not None
    with r._mtp_proposer._lean_round_ctx(lean): fused = r._mtp_proposer.commit_and_propose(acc, res_in[protocol.MTP_INPUT_PAIRED_HIDDENS], bt, kvs, 4)
    errs = []
    assert len([k for k in ctrl._layer_exec.compiled_keys() if type(k) is tuple and k[0] == "round_step"]) <= 24

    def _dp_mut() -> None:
        try:
            for j in range(6):
                r.kv_wait_ready([r.layer_plan.mtp_layer], tag=g53.TAG_MLA_KV)
                r.free_blocks([4])
                del j
        except BaseException as exc: errs.append(exc)  # noqa: BLE001

    def _rd_loop() -> None:
        try:
            for _ in range(3):
                with r._mtp_proposer._lean_round_ctx(lean): r._mtp_proposer.commit_and_propose_device(acc, res_in[protocol.MTP_INPUT_PAIRED_HIDDENS], bt, kvs, 4)
        except BaseException as exc: errs.append(exc)  # noqa: BLE001

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for f in (ex.submit(_dp_mut), ex.submit(_rd_loop)): f.result()
    assert not errs and fused.kv_lens_after == [6, 6] and len(fused.draft_tokens) == 2 and len(fused.draft_tokens[0]) == 4, errs
    orig_cd = r._mtp_proposer._commit_device
    try:
        r._mtp_proposer._commit_device = lambda *a, **kw: orig_cd(*a, **kw)
        ref = r._mtp_proposer.commit_and_propose(acc, res_in[protocol.MTP_INPUT_PAIRED_HIDDENS], bt, kvs, 4)
        assert ref.draft_tokens == fused.draft_tokens and ref.first_proposal == fused.first_proposal
    finally:
        r._mtp_proposer._commit_device = orig_cd
        jax.clear_caches()


@pytest.mark.parametrize("acc", [[[11, 12], [21]], [[11, 12, 13, 14], [21, 22]]])
def test_glm53_pdfusion_sp_verify_routes_round_step_and_lean(tmp_path: Path, acc: list[list[int]]) -> None:
    import jax
    if len(jax.devices()) < 8: return
    r = g53.Glm53Runner({"model_path": str(make_synth_glm53_ckpt(tmp_path / f"ckpt_pdf_{sum(len(a) for a in acc)}", form="mixed")), "kv_groups": {"mla_kv": 8, "indexer_kv": 8}, "page_size": g53.PAGE_SIZE, "max_seq_len": 1024, "jax_trunk": True, "mtp_enabled": True, "aot_dispatch": True, "assert_no_runtime_compile": True, "kv_pool_layout": "page_sharded", "pd_role": "", "prefill_parallel_mode": "cp_ep", "decode_parallel_mode": "dp_ep", "cp_size": 8, "dp_size": 8, "ep_size": 8, "decode_buckets": [8], "prefill_token_buckets": [16, 32], "mtp_jit": True, "gen_num_per_cycle": 3, "glm53_warmup_buckets": True})
    r.init()
    ctrl, kvs = r._mtp_draft_jit, [1, 2]
    with mock.patch.object(ctrl, "round_step", wraps=ctrl.round_step) as spy_rs:
        res = r._mtp_proposer.commit_and_propose(acc, np.ones((sum(len(a) for a in acc), 512), np.float32) * 0.05, [[0], [3]], kvs, 4, defer_ids=True)
    assert spy_rs.call_count == 1 and spy_rs.call_args.kwargs["lean"] is True and sum(v for k, v in ctrl._layer_exec._launch_counts.items() if k[0] == "draft_step") == 0
    assert res.kv_lens_after == [k + len(a) + 3 for k, a in zip(kvs, acc)] and res.draft_ids_device is not None
    jax.clear_caches()


def test_glm53_cp_consume_fn_and_group_io_lock(tmp_path: Path) -> None:
    import jax
    if len(jax.devices()) < 8: return
    r = g53.Glm53Runner({"model_path": str(make_synth_glm53_ckpt(tmp_path / "ckpt_cp_lock", form="mixed")), "kv_groups": {"mla_kv": 8, "indexer_kv": 8}, "page_size": g53.PAGE_SIZE, "max_seq_len": 1024, "jax_trunk": True, "prefill_parallel_mode": "cp_ep", "decode_parallel_mode": "single", "cp_size": 8, "ep_size": 8, "kv_pool_layout": "page_sharded", "prefill_token_buckets": [16], "decode_buckets": [1]})
    r.init()
    assert r._pd_kv_wire_adapter().parse(g53.TAG_MLA_KV)[0].read_lock is None
    orig_g, seen_cf, lock_cls, errs = mla_dsa.mla_cp_gather_kv_group, [], [], []
    try:
        mla_dsa.mla_cp_gather_kv_group = lambda *a, **kw: (seen_cf.append("consume_fn" in kw and kw["consume_fn"] is not None), orig_g(*a, **kw))[1]
        with mock.patch.object(r._jax_trunk._layer_exec, "run_groups", wraps=r._jax_trunk._layer_exec.run_groups) as spy_rg, concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for f in (
                ex.submit(lambda: [r.forward({"token_ids": list(range(1, 9)), "positions": list(range(8)), "seq_lens": [8], "q_lens": [8], "cu_q_lens": [0, 8], "block_tables": [[0]], "mode": "prefill"}) for _ in range(3)]),
                ex.submit(lambda: [r.kv_read([0], [0], tag=g53.TAG_MLA_KV) for _ in range(3)]),
            ): f.result()
        lock_cls.extend(type(c.kwargs["state_lock"]) for c in spy_rg.call_args_list)
    finally:
        mla_dsa.mla_cp_gather_kv_group = orig_g
    assert seen_cf and all(seen_cf) and lock_cls and all(c is g53_exec._GroupIoLock for c in lock_cls) and not errs
    jax.clear_caches()


@pytest.mark.parametrize("reqs", [[16, 30], [30] * 32])
def test_kv_pools_load_aware_dp_rank_32_ranks(reqs: list[int]) -> None:
    from rtp_llm.tpu.worker.runtime import async_chain, spmd_mesh
    seen = spmd_mesh.resolve_dp_seq_ranks(
        [[r_idx * 40 + j for j in range(n_blk)] for r_idx, n_blk in enumerate(reqs)],
        [n_blk * 16 - 1 for n_blk in reqs],
        [1] * len(reqs),
        16,
        32,
        40,
        exc_type=async_chain.PreEnqueueError,
    )
    assert seen == list(range(len(reqs)))


@pytest.mark.parametrize("extra,expect_kv", [({"enable_memory_cache": True}, True), ({"enable_disk_cache": True}, True), ({}, False)])
def test_glm53_prewarm_kv_gather_cache_flags_and_lean_buckets(tmp_path: Path, extra: Dict[str, Any], expect_kv: bool) -> None:
    import jax
    ckpt = make_synth_glm53_ckpt(tmp_path / f"ckpt_pw_{int(expect_kv)}_{len(extra)}", form="mixed")
    pw_calls, kv_calls, orig = [], [], (g53.Glm53Runner.prewarm_sampling_and_future_map, pd_wire.prewarm_kv_gather, pd_wire.prewarm_kv_scatter)
    try:
        g53.Glm53Runner.prewarm_sampling_and_future_map = lambda self, *a, **kw: (pw_calls.append(kw), orig[0](self, *a, **kw))[1]
        pd_wire.prewarm_kv_gather = lambda *a, **kw: kv_calls.append("g") or 0
        pd_wire.prewarm_kv_scatter = lambda *a, **kw: kv_calls.append("s") or 0
        g53.Glm53Runner({"model_path": str(ckpt), "kv_groups": {"mla_kv": 8, "indexer_kv": 8}, "page_size": g53.PAGE_SIZE, "max_seq_len": 1024, "jax_trunk": True, "mtp_enabled": True, "prefill_parallel_mode": "single", "decode_parallel_mode": "single", "prefill_token_buckets": [64], "decode_buckets": [1, 2, 4, 8, 16], "gen_num_per_cycle": 3, "glm53_warmup_buckets": True, **extra}).init()
    finally:
        g53.Glm53Runner.prewarm_sampling_and_future_map, pd_wire.prewarm_kv_gather, pd_wire.prewarm_kv_scatter = orig
        jax.clear_caches()
    assert (kv_calls == ["g", "s"]) is expect_kv and pw_calls[0]["gather_buckets"] is None
    assert pw_calls[1]["greedy_buckets"] == (1, 2, 4, 8, 16, 24, 32, 40, 64) and all(b in pw_calls[1]["slice_sources"] for b in (16, 24, 32, 40, 64))


def test_glm53_kv_wait_ready_copy_zero_hold_layer_lock_before_pool_lock(tmp_path: Path) -> None:
    jax, jnp, _ = require_jax(1)
    r = g53.Glm53Runner(_runner_cfg(make_synth_glm53_ckpt(tmp_path / "lock_dag", form="mixed"), kv_groups={"mla_kv": 8, "indexer_kv": 8}))
    r.init()
    pools, io_mla0 = r.kv_pools, pd_wire.get_layer_io_lock(g53.TAG_MLA_KV, 0)
    assert pools is not None

    def _probe(target: Any, attr: str, orig: Any, fn: Any) -> Tuple[bool, bool]:
        entered, probed, flags = threading.Event(), threading.Event(), [True, True]
        def _obs() -> None:
            assert entered.wait(timeout=5.0)
            for i, lk in enumerate((io_mla0, r._kv_pool_lock)):
                if (got := lk.acquire(blocking=False)): lk.release()
                flags[i] = got
            probed.set()
        t = threading.Thread(target=_obs)
        t.start()
        try:
            with mock.patch.object(target, attr, lambda *a, **kw: (entered.set(), probed.wait(timeout=5.0) or (_ for _ in ()).throw(TimeoutError()), orig(*a, **kw))[2]): fn()
        finally: t.join(timeout=5.0)
        return (flags[0], flags[1])

    assert _probe(pd_wire.LayerReadyGroup, "block_until_ready", pd_wire.LayerReadyGroup.block_until_ready, lambda: r.kv_wait_ready([0], tag=g53.TAG_MLA_KV)) == (False, False)
    assert _probe(pools, "copy_blocks", pools.copy_blocks, lambda: r.copy_blocks([0], [1], layers=[0], tag=g53.TAG_MLA_KV)) == (False, False)
    assert _probe(pools, "zero_blocks", pools.zero_blocks, lambda: r.zero_blocks([1], tag=g53.TAG_MLA_KV)) == (False, False)
    donate_step, bar, errs = jax.jit(lambda a: a + jnp.uint32(0), donate_argnums=(0,)), threading.Barrier(2, timeout=5.0), []
    def _run_bar(fn: Any) -> None:
        try:
            bar.wait()
            for _ in range(4): fn()
        except BaseException as exc: errs.append(exc)  # noqa: BLE001
    def _mut_io() -> None:
        with io_mla0, r._kv_pool_lock: pools.replace_mla(0, donate_step((mn := pools.mla_pair(0))[0]), mn[1])
        r.free_blocks([3])
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for f in (ex.submit(_run_bar, lambda: (r.kv_wait_ready([0], tag=g53.TAG_MLA_KV), r.copy_blocks([0], [1], layers=[0], tag=g53.TAG_MLA_KV), r.zero_blocks([2], tag=g53.TAG_MLA_KV))), ex.submit(_run_bar, _mut_io)): f.result()
    assert not errs, errs
    jax.clear_caches()


def test_glm53_mtp_round_dispatch_no_proposer_nullcontext(tmp_path: Path) -> None:
    require_jax(1)
    from rtp_llm.tpu.worker.modules.speculative.mtp_mixin import MtpRunnerMixin
    r = g53.Glm53Runner(_runner_cfg(make_synth_glm53_ckpt(tmp_path / "mtp_none", form="mixed"), mtp_enabled=False))
    r.init()
    assert r._mtp_proposer is None
    with pytest.raises(RuntimeError, match="mtp_round_dispatch disabled"): r.mtp_round_dispatch({protocol.MTP_INPUT_SKIP_WIRE_HIDDENS: True})
    with mock.patch.object(MtpRunnerMixin, "mtp_round_dispatch", return_value="ok") as spy_super:
        assert r.mtp_round_dispatch({protocol.MTP_INPUT_SKIP_WIRE_HIDDENS: True}) == "ok" and spy_super.call_count == 1

