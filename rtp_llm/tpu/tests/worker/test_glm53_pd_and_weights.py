# -*- coding: utf-8 -*-
"""Track E standalone CPU UTs for GLM-5.3 quant, streaming EP/PD/MTP, copy_blocks, pd_wire, and DSA contracts."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest import mock

import numpy as np
import pytest

from _test_helpers import ServerHandle, decode_bf16_wire, require_jax, write_ckpt_shards
from rtp_llm.tpu import protocol
from rtp_llm.tpu.tests.worker.glm53_spmd_ckpt_helper import KV_GROUPS, make_synth_glm53_ckpt
from rtp_llm.tpu.worker.models import glm53 as g53
from rtp_llm.tpu.worker.models.glm53 import config as g53_cfg
from rtp_llm.tpu.worker.models.glm53 import exec_spmd as g53_exec
from rtp_llm.tpu.worker.models.glm53 import types as g53_types
from rtp_llm.tpu.worker.models.glm53 import weights as g53_weights
from rtp_llm.tpu.worker.models.glm53 import weights_stream as g53_stream
from rtp_llm.tpu.worker.modules.attention import mla_dsa
from rtp_llm.tpu.worker.runtime import async_chain, pd_wire, spmd_mesh
from rtp_llm.tpu.worker.runtime.bf16_wire import f32_to_bf16_u16
from rtp_llm.tpu.worker.server import RunnerBase
from rtp_llm.tpu.worker.weights import remote_cache


def _runner_cfg(model_dir: Path, **extra: Any) -> Dict[str, Any]:
    return {
        "model_path": str(model_dir),
        "kv_groups": dict(KV_GROUPS),
        "hack_layer_num": 4,
        "mtp_enabled": False,
        "glm53_jax_trunk": True,
        "prefill_parallel_mode": "single",
        "decode_parallel_mode": "single",
        "tp_size": 1,
        "dp_size": 1,
        "cp_size": 1,
        "ep_size": 1,
        "prefill_token_buckets": [16, 32],
        "decode_buckets": [1, 2],
        **extra,
    }


def _standard_modules_to_not_convert(num_hidden_layers: int = 78) -> List[str]:
    mtp_lid = int(num_hidden_layers)
    out = [
        "lm_head",
        "model.embed_tokens",
        "model.norm",
        f"model.layers.{mtp_lid}.eh_proj",
        f"model.layers.{mtp_lid}.embed_tokens",
        f"model.layers.{mtp_lid}.enorm",
        f"model.layers.{mtp_lid}.hnorm",
        f"model.layers.{mtp_lid}.input_layernorm",
        f"model.layers.{mtp_lid}.post_attention_layernorm",
        f"model.layers.{mtp_lid}.self_attn.kv_a_layernorm",
        f"model.layers.{mtp_lid}.self_attn.kv_a_proj_with_mqa",
        f"model.layers.{mtp_lid}.self_attn.q_a_layernorm",
        f"model.layers.{mtp_lid}.shared_head.head",
        f"model.layers.{mtp_lid}.shared_head.norm",
    ]
    for lid in range(mtp_lid + 1):
        if lid >= min(3, mtp_lid - 1):
            out.append(f"model.layers.{lid}.mlp.gate.weight")
            out.append(f"model.layers.{lid}.mlp.gate.e_score_correction_bias")
        out.append(f"model.layers.{lid}.self_attn.indexer.weights_proj")
        out.append(f"model.layers.{lid}.self_attn.indexer.k_norm")
        out.append(f"model.layers.{lid}.self_attn.kv_a_proj_with_mqa")
        if lid in (0, 2, mtp_lid):
            out.append(f"model.layers.{lid}.self_attn.q_a_proj")
    return out


def test_bug1_quant_validation_541_entries_and_hack_layer_num(tmp_path: Path) -> None:
    jax, jnp, _ = require_jax(1)
    modules = _standard_modules_to_not_convert()
    qc = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "weight_block_size": [128, 128],
        "activation_scheme": "dynamic",
        "modules_to_not_convert": modules,
    }
    assert g53.classify_quant_config(qc, num_hidden_layers=78, num_nextn_predict_layers=1) == "standard_fp8"
    with pytest.raises(ValueError):
        g53.validate_quantization_config(qc)

    for bad_mod in (
        "model.layers.*.mlp.gate",
        "model.layers.0.mlp ",
        "model.layers.0.mlp",
        "model.layers.3.mlp.experts.0.gate_proj",
        "model.layers.3.self_attn.q_b_proj",
        "model.layers.79.mlp.gate.weight",
    ):
        with pytest.raises(ValueError):
            g53.classify_quant_config({**qc, "modules_to_not_convert": [bad_mod]}, num_hidden_layers=78, num_nextn_predict_layers=1)

    ckpt = make_synth_glm53_ckpt(tmp_path / "std_ckpt", form="standard_fp8")
    cfg_path = ckpt / "config.json"
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["quantization_config"]["modules_to_not_convert"] = _standard_modules_to_not_convert(4)

    # Convert layer 0 q_a_proj to unquantized BF16 (as in GLM-5.3 HF checkpoint) while q_b_proj remains FP8
    src = remote_cache.TensorSource.from_config({"model_path": str(ckpt)})
    dt_map = {"F8_E4M3": "F8_E4M3", "BF16": "BF16", "F32": "F32", "F8_E8M0": "F8_E8M0", "I8": "I8", "U8": "U8"}
    raw_tensors: Dict[str, Any] = {}
    for k in src.keys():
        if k == "model.layers.0.self_attn.q_a_proj.weight_scale_inv":
            continue
        spec = src.tensor_spec(k)
        arr = src.read_tensor(k, allow_lru=False)
        if k == "model.layers.0.self_attn.q_a_proj.weight":
            q_a_f32 = np.random.default_rng(11).normal(scale=0.05, size=arr.shape).astype(np.float32)
            raw_tensors[k] = ("BF16", f32_to_bf16_u16(q_a_f32))
        else:
            raw_tensors[k] = (dt_map[spec.dtype], arr)
    write_ckpt_shards(ckpt, raw_cfg, raw_tensors)

    runner = g53.Glm53Runner(_runner_cfg(ckpt, hack_layer_num=2))
    runner.init_plan()
    assert runner._stage_ckpt_form == "standard_fp8"
    runner.init()
    assert runner.weights is None
    lw0 = runner._jax_trunk._jw_by_phase["prefill"].layers[0]
    assert lw0.q_a_s is None and lw0.q_a.dtype == jnp.float32
    assert lw0.q_b.dtype == jnp.float32
    src_ro = remote_cache.TensorSource.from_config({"model_path": str(ckpt)})
    qa_w = g53_stream._load_linear_dequant(src_ro, "model.layers.0.self_attn.q_a_proj", "standard_fp8", dev0=jax.devices()[0], use_tpu=True)
    qb_w = g53_stream._load_linear_dequant(src_ro, "model.layers.0.self_attn.q_b_proj", "standard_fp8", dev0=jax.devices()[0], use_tpu=True)
    assert qa_w.dtype == jnp.bfloat16 and qb_w.dtype == jnp.bfloat16


def test_bug2_streaming_ep4_block512_and_eval_ep_moe_parity(tmp_path: Path) -> None:
    jax, jnp, _ = require_jax(4)
    ckpt = make_synth_glm53_ckpt(tmp_path / "std_ep4", form="standard_fp8")
    live_layers: List[int] = []
    orig_iter = remote_cache.iter_layer_buffers

    def _spy_iter(src: Any, layer_req: Any, *, lookahead: int = 1, allow_lru: bool = False):
        assert lookahead <= 1 and allow_lru is False
        for lid, buf in orig_iter(src, layer_req, lookahead=lookahead, allow_lru=allow_lru):
            live_layers.append(len(buf))
            assert len(buf) > 0
            yield lid, buf

    with mock.patch.object(remote_cache, "iter_layer_buffers", side_effect=_spy_iter):
        runner = g53.Glm53Runner(_runner_cfg(ckpt, cp_size=4, tp_size=1, ep_size=4, prefill_parallel_mode="cp_ep", decode_parallel_mode="dp_ep", dp_size=4))
        runner.init()

    assert len(live_layers) == 4
    assert runner.weights is None
    assert runner.kv_pools is not None
    jw_pf = runner._jax_trunk._jw_by_phase["prefill"]
    lw1 = jw_pf.layers[1]
    assert type(lw1) is g53_types.Glm53LayerJaxWeights
    assert tuple(lw1.w13.shape) == (8, 512, 1024)
    assert lw1.w13.dtype == jnp.float8_e4m3fn
    assert tuple(lw1.w13_s.shape) == (8, 1, 1, 1024)
    assert tuple(lw1.w2.shape) == (8, 512, 512)
    assert tuple(lw1.w2_s.shape) == (8, 1, 1, 512)
    assert len(lw1.w13.addressable_shards) >= 4

    # Verify (e_loc, K, N) block512 + eval_ep_moe numerical parity vs brute-force dequant ref
    rng = np.random.default_rng(19)
    h_in = rng.normal(scale=0.1, size=(4, 512)).astype(np.float32)
    tk_ids = np.array([[0, 5], [1, 7], [2, 3], [4, 6]], dtype=np.int32)
    tk_w = np.array([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]], dtype=np.float32)

    w13_fp = np.asarray(jax.device_get(lw1.w13), np.float32) * np.asarray(jax.device_get(lw1.w13_s), np.float32).reshape(8, 1, 1024)
    w2_fp = np.asarray(jax.device_get(lw1.w2), np.float32) * np.asarray(jax.device_get(lw1.w2_s), np.float32).reshape(8, 1, 512)
    ref = np.zeros_like(h_in)
    for t in range(4):
        for k_i in range(2):
            e = int(tk_ids[t, k_i])
            gu = h_in[t] @ w13_fp[e]
            g, u = gu[:512], gu[512:]
            act = (g / (1.0 + np.exp(-g))) * u
            ref[t] += tk_w[t, k_i] * (act @ w2_fp[e])

    mesh = runner._jax_trunk._meshes.for_phase("prefill")
    w13_sp = g53.build_jw_pspecs(lw1, tp_axis="tp", ep_axis="cp")
    from jax.sharding import PartitionSpec as P

    def _run_ep(x: Any, w: Any, ids: Any, w13: Any, w13_s: Any, w2: Any, w2_s: Any) -> Any:
        return g53_exec.eval_ep_moe(x, w, ids, w13, w13_s, w2, w2_s, ep_axis="cp", ep_size=4, p_axis="cp", p_size=4, tp_axis="tp", tp_size=1, is_decode=False, use_tpu=False, parity=False)

    got = np.asarray(jax.device_get(spmd_mesh.shard_map_compat(
        jax, _run_ep, mesh=mesh,
        in_specs=(P("cp", None), P("cp", None), P("cp", None), w13_sp.w13, w13_sp.w13_s, w13_sp.w2, w13_sp.w2_s),
        out_specs=P("cp", None),
    )(jnp.asarray(h_in), jnp.asarray(tk_w), jnp.asarray(tk_ids), lw1.w13, lw1.w13_s, lw1.w2, lw1.w2_s)))
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)

    # Direct requant_experts_kn_block512_device round-trip parity check
    raw_u8 = rng.integers(0x18, 0x38, size=(2, 128, 512), dtype=np.uint8)
    raw_sc = np.full((2, 1, 4), 0.125, np.float32)
    raw_kn = np.ascontiguousarray(np.swapaxes(raw_u8, 1, 2))
    sc_kn = np.ascontiguousarray(np.swapaxes(raw_sc, 1, 2))
    q_d, s_d = g53_weights.requant_experts_kn_block512_on_device(jax, jnp, raw_kn, sc_kn, jax.devices()[0], jit_cache={}, block_size=512)
    assert tuple(q_d.shape) == (2, 512, 128) and q_d.dtype == jnp.float8_e4m3fn
    assert tuple(s_d.shape) == (2, 1, 1, 128) and s_d.dtype == jnp.float32


def test_bug2_pd_role_and_lazy_zero_copy_alias_and_mtp_share(tmp_path: Path) -> None:
    jax, _, _ = require_jax(4)
    ckpt = make_synth_glm53_ckpt(tmp_path / "pd_ckpt", form="mixed")

    # 1) pd_role="prefill" only materializes prefill and rejects decode
    r_p = g53.Glm53Runner(_runner_cfg(ckpt, pd_role="prefill", prefill_parallel_mode="cp_ep", decode_parallel_mode="dp_ep", cp_size=4, dp_size=4, tp_size=1, ep_size=4))
    r_p.init()
    assert list(r_p._jax_trunk._jw_by_phase) == ["prefill"]
    with pytest.raises(ValueError, match="pd_role"):
        r_p._jax_trunk._ensure_phase_weights("decode")

    # 2) pd_role="decode" only materializes decode and rejects prefill
    r_d = g53.Glm53Runner(_runner_cfg(ckpt, pd_role="decode", prefill_parallel_mode="single", decode_parallel_mode="dp_ep", dp_size=4, tp_size=1, ep_size=4))
    r_d.init()
    assert list(r_d._jax_trunk._jw_by_phase) == ["decode"]
    with pytest.raises(ValueError, match="pd_role"):
        r_d._jax_trunk._ensure_phase_weights("prefill")

    # 3) pd_role="" lazily zero-copy aliases on secondary phase + MTP shares embed/head_w
    r_h = g53.Glm53Runner(_runner_cfg(ckpt, mtp_enabled=True, glm53_mtp_draft_jit=True, prefill_parallel_mode="cp_ep", decode_parallel_mode="dp_ep", cp_size=2, dp_size=2, tp_size=1, ep_size=2))
    r_h.init()
    assert list(r_h._jax_trunk._jw_by_phase) == ["prefill"]
    assert list(r_h._mtp_draft_jit._dw_by_phase) == ["prefill"]
    jw_p = r_h._jax_trunk._jw_by_phase["prefill"]
    dw_p = r_h._mtp_draft_jit._dw_by_phase["prefill"]
    assert dw_p.embed is not None and dw_p.head_w is not None

    r_h._jax_trunk._ensure_phase_weights("decode")
    assert "decode" in r_h._jax_trunk._jw_by_phase
    jw_d = r_h._jax_trunk._jw_by_phase["decode"]
    # Zero-copy alias retains identical array values without host rebuild
    np.testing.assert_array_equal(np.asarray(jax.device_get(jw_d.embed)), np.asarray(jax.device_get(jw_p.embed)))


def test_bug7_copy_blocks_multitag_partial_dp_and_swap(tmp_path: Path) -> None:
    jax, _, _ = require_jax(1)
    ckpt = make_synth_glm53_ckpt(tmp_path / "copy_ckpt", form="mixed")
    runner = g53.Glm53Runner(_runner_cfg(ckpt, kv_groups={"mla_kv": 8, "indexer_kv": 8}))
    runner.init()
    assert runner.supports_copy_blocks is True
    assert type(runner).kv_copy_skip_reason is RunnerBase.kv_copy_skip_reason

    pools = runner.kv_pools
    assert pools is not None
    # Seed distinct non-zero blocks 0, 1, 2 across both mla_kv and indexer_kv
    for l in sorted(pools.mla_nope):
        mn, mr = pools.mla_pair(l)
        mn = mn.at[0].set(10 + l).at[1].set(20 + l).at[2].set(99)
        mr = mr.at[0].set(30 + l).at[1].set(40 + l).at[2].set(88)
        pools.replace_mla(l, mn, mr)
    for l in sorted(pools.indexer_kv):
        ix = pools.indexer_row(l).at[0].set(50 + l).at[1].set(60 + l).at[2].set(77)
        pools.replace_indexer(l, ix)

    # Multi-tag swap [0, 1] <-> [1, 0] + empty + duplicate target rejection
    assert runner.copy_blocks([0, 1], [1, 0]) == {"copied_blocks": 2, "completed": True}
    assert runner.copy_blocks([], []) == {"copied_blocks": 0, "completed": True}
    with pytest.raises(ValueError, match="unique"):
        runner.copy_blocks([0, 1], [2, 2])
    np.testing.assert_array_equal(np.asarray(jax.device_get(pools.mla_pair(0)[0][0])), np.full((g53.PAGE_SIZE, 128), 20, np.uint32))
    np.testing.assert_array_equal(np.asarray(jax.device_get(pools.mla_pair(0)[0][1])), np.full((g53.PAGE_SIZE, 128), 10, np.uint32))
    np.testing.assert_array_equal(np.asarray(jax.device_get(pools.indexer_row(0)[0])), np.full((g53.PAGE_SIZE // 4, 4, g53.indexer_record_width()), 60, np.uint8))

    # Partial token_lengths (including 0-token no-op!) across mla_nope, mla_rope, indexer_kv
    pools.replace_mla(0, pools.mla_pair(0)[0].at[3].set(555), pools.mla_pair(0)[1].at[3].set(444))
    pools.replace_indexer(0, pools.indexer_row(0).at[3].set(222))
    assert runner.copy_blocks([0, 0], [3, 4], layers=[0], tag="default", token_lengths=[17, 0]) == {"copied_blocks": 2, "completed": True}
    mn0, mr0 = pools.mla_pair(0)
    mn3, mr3 = np.asarray(jax.device_get(mn0[3])), np.asarray(jax.device_get(mr0[3])).reshape(g53.PAGE_SIZE, -1)
    assert np.all(mn3[:17] == 20) and np.all(mn3[17:] == 555)
    assert np.all(mr3[:17] == 40) and np.all(mr3[17:] == 444)
    # token_lengths=[0] copied 0 tokens to block 4
    assert np.all(np.asarray(jax.device_get(mn0[4])) == 0)
    # default tag did NOT copy indexer_kv; verify explicit indexer_kv partial copy
    assert runner.copy_blocks([0], [3], layers=[0], tag="indexer_kv", token_lengths=[17]) == {"copied_blocks": 1, "completed": True}
    ix3 = np.asarray(jax.device_get(pools.indexer_row(0)[3])).reshape(g53.PAGE_SIZE, -1)
    assert np.all(ix3[:17] == 60) and np.all(ix3[17:] == 222)

    # DP physical migration lookup + invalidation
    runner._jax_trunk._logical_to_phys_dp[1] = 2
    assert runner.copy_blocks([1], [5], layers=[0], tag="mla_kv") == {"copied_blocks": 1, "completed": True}
    assert 5 not in runner._jax_trunk._logical_to_phys_dp
    assert np.all(np.asarray(jax.device_get(pools.mla_pair(0)[0][5])) == 99)

    # Invalid tag raises
    with pytest.raises(ValueError):
        runner.copy_blocks([0], [1], tag="unknown_tag")

    # Real loopback WorkerServer (METHOD_KV_COPY) / WorkerClient.kv_copy
    srv = ServerHandle(g53.runner_factory)
    cli = srv.client()
    try:
        cli.init(_runner_cfg(ckpt, kv_groups={"mla_kv": 8, "indexer_kv": 8}))
        srv_pools = srv.runner().kv_pools
        assert srv_pools is not None
        for l in sorted(srv_pools.mla_nope):
            mn_s, mr_s = srv_pools.mla_pair(l)
            srv_pools.replace_mla(l, mn_s.at[0].set(101 + l).at[1].set(201 + l), mr_s.at[0].set(301 + l).at[1].set(401 + l))
        for l in sorted(srv_pools.indexer_kv):
            srv_pools.replace_indexer(l, srv_pools.indexer_row(l).at[0].set(51 + l).at[1].set(61 + l))
        ack = cli.kv_copy([0, 1], [3, 4], layers=[0])
        assert ack == {"copied_blocks": 2, "completed": True}
        mn_r, mr_r = srv_pools.mla_pair(0)
        np.testing.assert_array_equal(np.asarray(jax.device_get(mn_r[3])), np.asarray(jax.device_get(mn_r[0])))
        np.testing.assert_array_equal(np.asarray(jax.device_get(mn_r[4])), np.asarray(jax.device_get(mn_r[1])))
        np.testing.assert_array_equal(np.asarray(jax.device_get(mr_r[3])), np.asarray(jax.device_get(mr_r[0])))
        np.testing.assert_array_equal(np.asarray(jax.device_get(mr_r[4])), np.asarray(jax.device_get(mr_r[1])))
        ix_r = srv_pools.indexer_row(0)
        np.testing.assert_array_equal(np.asarray(jax.device_get(ix_r[3])), np.asarray(jax.device_get(ix_r[0])))
        np.testing.assert_array_equal(np.asarray(jax.device_get(ix_r[4])), np.asarray(jax.device_get(ix_r[1])))
        with pytest.raises(protocol.WorkerRemoteError, match="non-empty"):
            cli.kv_copy([], [])
        with pytest.raises(protocol.WorkerRemoteError, match="unique"):
            cli.kv_copy([0, 1], [2, 2])
    finally:
        cli.close()
        srv.close()


def test_bug8_pd_wire_block_major_multiblock_roundtrip(tmp_path: Path) -> None:
    jax, jnp, _ = require_jax(1)
    ckpt_p = make_synth_glm53_ckpt(tmp_path / "pd_p", form="mixed", seed=101)
    ckpt_d = make_synth_glm53_ckpt(tmp_path / "pd_d", form="mixed", seed=202)
    r_p = g53.Glm53Runner(_runner_cfg(ckpt_p, kv_groups={"mla_kv": 6, "indexer_kv": 6}))
    r_d = g53.Glm53Runner(_runner_cfg(ckpt_d, kv_groups={"mla_kv": 6, "indexer_kv": 6}))
    r_p.init()
    r_d.init()

    rng = np.random.default_rng(33)
    p_pools = r_p.kv_pools
    assert p_pools is not None
    orig_n: Dict[int, np.ndarray] = {}
    orig_r: Dict[int, np.ndarray] = {}
    for l in [0, 1]:
        n_data = rng.integers(0, 1_000_000, size=p_pools.mla_pair(l)[0].shape, dtype=np.uint32)
        r_data = rng.integers(0, 1_000_000, size=p_pools.mla_pair(l)[1].shape, dtype=np.uint32)
        orig_n[l], orig_r[l] = n_data, r_data
        p_pools.replace_mla(l, jnp.asarray(n_data), jnp.asarray(r_data))

    wire_bytes = r_p.kv_read([0, 1, 2], layers=[0], tag="mla_kv")
    blk_bytes = g53.PAGE_SIZE * 128 * 4 + (g53.PAGE_SIZE // 4) * 128 * 4
    assert len(wire_bytes) == 3 * blk_bytes
    expected_b0 = orig_n[0][0].tobytes() + orig_r[0][0].tobytes()
    assert wire_bytes[:blk_bytes] == expected_b0

    # Block-major unpack_wire_chunk + pack_wire_chunk semantics (matching L2 kv_sync.LAYOUT_OPAQUE)
    t_dst = np.zeros((6, blk_bytes), dtype=np.uint8)
    t_dst[np.asarray([0, 1, 2], dtype=np.int64)] = np.frombuffer(wire_bytes, dtype=np.uint8).reshape(3, blk_bytes)
    repacked = np.ascontiguousarray(t_dst[np.asarray([2, 0], dtype=np.int64)]).tobytes()
    r_d.kv_write([4, 5], layers=[0], payload=repacked, tag="mla_kv")

    dn, dr = r_d.kv_pools.mla_pair(0)
    np.testing.assert_array_equal(np.asarray(jax.device_get(dn[4])), orig_n[0][2])
    np.testing.assert_array_equal(np.asarray(jax.device_get(dr[4])), orig_r[0][2])
    np.testing.assert_array_equal(np.asarray(jax.device_get(dn[5])), orig_n[0][0])
    np.testing.assert_array_equal(np.asarray(jax.device_get(dr[5])), orig_r[0][0])

    # Generic 2-array non-alias adapter (Qwen3.8 qsa_kv shape)
    a0 = np.arange(4 * 8 * 4, dtype=np.uint8).reshape(4, 8, 4)
    a1 = (np.arange(4 * 4 * 2, dtype=np.uint8) + 100).reshape(4, 4, 2)
    b0, b1 = np.zeros_like(a0), np.zeros_like(a1)
    ad = pd_wire.PdKvWireAdapter((
        pd_wire.TagWireDesc("qsa_kv", lambda: 4, lambda: [0], lambda _l: (a0, a1), lambda _l, x: None, "blk"),
    ))
    ad_dst = pd_wire.PdKvWireAdapter((
        pd_wire.TagWireDesc("qsa_kv", lambda: 4, lambda: [0], lambda _l: (b0, b1), lambda _l, x: (b0.__setitem__(slice(None), x[0]), b1.__setitem__(slice(None), x[1])), "blk"),
    ))
    pl = ad.kv_read([0, 2, 3], [0], tag="qsa_kv")
    bb = 8 * 4 + 4 * 2
    tq = np.zeros((4, bb), dtype=np.uint8)
    tq[np.asarray([0, 2, 3], dtype=np.int64)] = np.frombuffer(pl, dtype=np.uint8).reshape(3, bb)
    repacked_q = np.ascontiguousarray(tq[np.asarray([3, 0], dtype=np.int64)]).tobytes()
    ad_dst.kv_write([3, 1], [0], repacked_q, tag="qsa_kv")
    np.testing.assert_array_equal(b0[3], a0[3])
    np.testing.assert_array_equal(b1[3], a1[3])
    np.testing.assert_array_equal(b0[1], a0[0])
    np.testing.assert_array_equal(b1[1], a1[0])


def test_bug10_topk_buffer_bounded_and_lazy(tmp_path: Path) -> None:
    require_jax(1)
    ckpt = make_synth_glm53_ckpt(tmp_path / "topk_ckpt", form="mixed")
    cfg_def = _runner_cfg(ckpt, kv_groups={"mla_kv": 4096, "indexer_kv": 4096})
    cfg_def.pop("prefill_token_buckets", None)
    runner = g53.Glm53Runner(cfg_def)
    runner.init_plan()
    assert runner.topk_buffer_plan is not None
    assert runner.topk_buffer_plan.max_num_batched_tokens == max(g53.DEFAULT_PREFILL_TOKEN_BUCKETS)
    assert runner.topk_buffer_plan.max_num_batched_tokens < 4096 * g53.PAGE_SIZE

    runner_small = g53.Glm53Runner(_runner_cfg(ckpt, kv_groups={"mla_kv": 64, "indexer_kv": 64}))
    runner_small.init()
    assert runner_small.topk_buffer is not None and runner_small.topk_buffer.array is None
    arr = runner_small._jax_trunk._ensure_topk_rows(16, phase="prefill")
    assert tuple(arr.shape) == (16, g53.TOPK)


def test_bug11_prepare_batch_proxy_contract_prefill_reuse_decode_mixed(tmp_path: Path) -> None:
    require_jax(1)
    ckpt = make_synth_glm53_ckpt(tmp_path / "proxy_ckpt", form="mixed")
    runner = g53.Glm53Runner(_runner_cfg(ckpt))
    runner.init()

    # 1) Cold prefill (prev=0, q=4, NO kv_lens key)
    _, pos, step, mode, order, _ = runner._prepare_batch({
        "input_ids": [1, 2, 3, 4],
        "seq_lens": [0],
        "q_lens": [4],
        "cu_seqlens": [0, 4],
        "positions": [0, 1, 2, 3],
        "block_tables": [[0]],
    })
    assert mode == "prefill" and order is None and pos == [0, 1, 2, 3]
    assert step.kv_lens.tolist() == [4] and step.seq_lens.tolist() == [4]

    # 2) Reuse prefill (prev=12, q=4, NO kv_lens key)
    _, pos_r, step_r, mode_r, _, _ = runner._prepare_batch({
        "input_ids": [5, 6, 7, 8],
        "seq_lens": [12],
        "q_lens": [4],
        "cu_seqlens": [0, 4],
        "positions": [12, 13, 14, 15],
        "block_tables": [[0]],
    })
    assert mode_r == "prefill" and pos_r == [12, 13, 14, 15]
    assert step_r.kv_lens.tolist() == [16]

    # 3) Decode (prev=20, q=1, NO kv_lens key)
    _, pos_d, step_d, mode_d, _, _ = runner._prepare_batch({
        "input_ids": [9],
        "seq_lens": [20],
        "q_lens": [1],
        "cu_seqlens": [0, 1],
        "positions": [20],
        "block_tables": [[0]],
    })
    assert mode_d == "decode" and pos_d == [20] and step_d.kv_lens.tolist() == [21]

    # 4) Mixed batch through full forward() with last_token_only=True (prefill first, decode second)
    resp = runner.forward({
        "input_ids": [1, 2, 3, 4],
        "seq_lens": [5, 10],
        "q_lens": [3, 1],
        "cu_seqlens": [0, 3, 4],
        "positions": [5, 6, 7, 10],
        "block_tables": [[0], [1]],
        "last_token_only": True,
    })
    assert resp["hidden_states"][2] == [2, 512]

    # 5) C1: order=None batches with last_token_only=True (pure prefill, decode-first mixed, pure decode)
    pf_inp = {"input_ids": [1, 2, 3, 4, 5], "seq_lens": [0, 0], "q_lens": [2, 3], "cu_seqlens": [0, 2, 5], "positions": [0, 1, 0, 1, 2], "block_tables": [[0], [1]]}
    full_h = decode_bf16_wire(runner.forward({**pf_inp, "last_token_only": False})["hidden_states"])
    resp_lt = runner.forward({**pf_inp, "last_token_only": True})
    assert resp_lt["hidden_states"][2] == [2, 512]
    np.testing.assert_allclose(decode_bf16_wire(resp_lt["hidden_states"]), full_h[[1, 4]], atol=0.0, rtol=0.0)
    resp_df = runner.forward({"input_ids": [1, 2, 3, 4], "seq_lens": [10, 5], "q_lens": [1, 3], "cu_seqlens": [0, 1, 4], "positions": [10, 5, 6, 7], "block_tables": [[0], [1]], "last_token_only": True})
    assert resp_df["hidden_states"][2] == [2, 512]
    resp_dc = runner.forward({"input_ids": [1, 2], "seq_lens": [10, 11], "q_lens": [1, 1], "cu_seqlens": [0, 1, 2], "positions": [10, 11], "block_tables": [[0], [1]], "last_token_only": True})
    assert resp_dc["hidden_states"][2] == [2, 512]

    # Direct fetch_wire_and_probe on 4-device P("dp", None) sharded bfloat16 array + empty idx_t=()
    jax, jnp, devs = require_jax(4)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    mesh_dp = Mesh(np.asarray(devs[:4], dtype=object).reshape(4, 1, 1), ("dp", "tp", "ep"))
    h_raw = np.arange(8 * 8, dtype=np.float32).reshape(8, 8)
    h_sh = jax.device_put(jnp.asarray(h_raw, jnp.bfloat16), NamedSharding(mesh_dp, P("dp", None)))
    w_sel, ok_sel = g53_exec.fetch_wire_and_probe(h_sh, jnp.array(True), 8, (0, 3))
    assert w_sel[2] == [2, 8] and ok_sel is True
    np.testing.assert_allclose(decode_bf16_wire(w_sel), h_raw[[0, 3]], atol=0.5, rtol=1e-2)
    w_emp, ok_emp = g53_exec.fetch_wire_and_probe(h_sh, jnp.array(True), 0, ())
    assert w_emp[2] == [0, 8] and ok_emp is True


def test_bug12_dsa_kernels_real_signatures() -> None:
    _, jnp, _ = require_jax(1)
    kv_layout_cls = None
    real_sigs: Dict[str, Any] = {}
    try:
        from tokamax._src.ops.lightning_indexer.kernel.config import KVLayout
        from rtp_llm.tpu.worker.kernels.glm53 import (
            coalesced_kv_append as real_append,
            sparse_ragged_paged_attention as real_attn,
            streamindex_topk as real_topk,
            update_sparse_mla_kv_cache as real_upd,
        )

        kv_layout_cls = KVLayout
        assert KVLayout.parse("head_along_sublane") == KVLayout.HEAD_ALONG_SUBLANE
        real_sigs = {
            "append": inspect.signature(real_append),
            "topk": inspect.signature(real_topk),
            "upd": inspect.signature(real_upd),
            "attn": inspect.signature(real_attn),
        }
    except ImportError:
        pass
    split_q_sig = inspect.signature(mla_dsa.mla_split_q_dispatch)

    def _coalesced_kv_append(cache_kv: Any, k_packed: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, kv_layout: Any = "head_along_sublane", *, interpret: bool = False) -> Any:
        del interpret
        if kv_layout_cls is not None:
            assert kv_layout_cls.parse(kv_layout) == kv_layout_cls.HEAD_ALONG_SUBLANE
        return cache_kv

    def _streamindex_topk(q: Any, indexer_weights: Any, cache_kv: Any, seq_lens: Any, page_indices: Any, cu_q_lens: Any, distribution: Any, *, k: int, compression_ratio: int, num_kv_pages_per_block: Any = None, num_queries_per_block: Any = None, kv_layout: Any = "head_along_sublane") -> Any:
        assert k == g53.TOPK and compression_ratio == 1
        assert num_kv_pages_per_block is not None and num_queries_per_block is not None
        if kv_layout_cls is not None:
            assert kv_layout_cls.parse(kv_layout) == kv_layout_cls.HEAD_ALONG_SUBLANE
        else:
            assert kv_layout == "head_along_sublane"
        return q

    def _update_sparse_mla_kv_cache(kv_cache_nope: Any, kv_cache_rope: Any, kv_c_normed: Any, k_pe: Any, seq_lens: Any, block_tables: Any, query_start_loc: Any, *, nope_spec: Any, rope_spec: Any) -> Any:
        assert nope_spec["num_pages"] == int(kv_cache_nope.shape[0]) and rope_spec["head_dim"] == 128
        return kv_cache_nope, kv_cache_rope

    class _Layout:
        SPARSECORE = "sparsecore"

    class _Type:
        NOPE = "nope"
        ROPE = "rope"

    class _Spec:
        @staticmethod
        def create(ktype: Any, klayout: Any, *, num_pages: int, page_size: int, head_dim: int) -> Dict[str, Any]:
            return {"type": ktype, "layout": klayout, "num_pages": num_pages, "page_size": page_size, "head_dim": head_dim}

    calls: Dict[str, Any] = {}

    def _strict_bind(fn: Any, real_sig: Any = None) -> Any:
        sig = inspect.signature(fn)
        def _w(*a: Any, **kw: Any) -> Any:
            sig.bind(*a, **kw)
            if real_sig is not None:
                real_sig.bind(*a, **kw)
            return fn(*a, **kw)
        return _w

    def _fake_sparse_attn(q_in: Any, cn: Any, cr: Any, tk: Any, pi: Any, cu: Any, dist: Any, **kw: Any) -> Any:
        calls["attn_kw"] = kw
        calls["q_in_shape"] = tuple(q_in.shape)
        return q_in

    fake_sp_mod = SimpleNamespace(sparse_ragged_paged_attention=_strict_bind(_fake_sparse_attn, real_sigs.get("attn")))
    fake_sparse_pkg = SimpleNamespace(__path__=[], kernel=fake_sp_mod)
    fake_mla_pkg = SimpleNamespace(__path__=[], sparse=fake_sparse_pkg)
    fake_gk = SimpleNamespace(
        __path__=[],
        coalesced_kv_append=_strict_bind(_coalesced_kv_append, real_sigs.get("append")),
        streamindex_topk=_strict_bind(_streamindex_topk, real_sigs.get("topk")),
        update_sparse_mla_kv_cache=_strict_bind(_update_sparse_mla_kv_cache, real_sigs.get("upd")),
        KVCacheLayout=_Layout,
        KVCacheType=_Type,
        SparseMLAKVCacheSpec=_Spec,
        mla=fake_mla_pkg,
    )
    dsa = g53.Glm53DsaKernels()

    q = jnp.zeros((16, 64, 512), jnp.bfloat16)
    q_r = jnp.zeros((16, 64, 64), jnp.bfloat16)
    kn = jnp.zeros((16, 512), jnp.float8_e4m3fn)
    kr = jnp.zeros((16, 64), jnp.float8_e4m3fn)
    cn = jnp.zeros((4, 1024, 128), jnp.uint32)
    cr = jnp.zeros((4, 256, 128), jnp.uint32)
    ic = jnp.zeros((4, 256, 4, 132), jnp.uint8)
    sl, pi, cu, dist = jnp.ones((1,), jnp.int32), jnp.zeros((1,), jnp.int32), jnp.array([0, 16], jnp.int32), jnp.array([0, 1, 1], jnp.int32)
    split_q_sig.bind(jnp.concatenate([q, q_r], axis=-1), cn, cr, jnp.zeros((16, g53.TOPK), jnp.int32), pi, cu, dist, sm_scale=0.1, k_scale=1.0, q_pe=None, seq_lens=sl, split_q_enabled=False, masked_dense_enabled=False, masked_dense_limits=(2048, 6144), sparse_kwargs={"cache_layout": "sparsecore"})

    with mock.patch.dict(sys.modules, {
        "rtp_llm.tpu.worker.kernels.glm53": fake_gk,
        "rtp_llm.tpu.worker.kernels.glm53.mla": fake_mla_pkg,
        "rtp_llm.tpu.worker.kernels.glm53.mla.sparse": fake_sparse_pkg,
        "rtp_llm.tpu.worker.kernels.glm53.mla.sparse.kernel": fake_sp_mod,
    }):
        dsa.kv_append_indexer(ic, jnp.zeros((16, 132), jnp.uint8), sl, pi, cu, dist)
        dsa.streamindex_topk(jnp.zeros((16, 32, 128), jnp.float8_e4m3fn), jnp.zeros((16, 32), jnp.float32), ic, sl, pi, cu, dist)
        dsa.mla_kv_update(kn, kr, cn, cr, sl, pi, cu, dist)
        attn_out = dsa.mla_attention(q, q_r, cn, cr, jnp.zeros((16, g53.TOPK), jnp.int32), pi, cu, dist, sm_scale=0.1, k_scale=1.0, seq_lens=sl)

    assert calls["attn_kw"]["cache_layout"] == "sparsecore"
    assert calls["q_in_shape"] == (16, 64, 576)
    assert tuple(attn_out.shape) == (16, 64, 512)


def test_r1_typed_pspec_parities() -> None:
    _, jnp, _ = require_jax(1)
    assert "_layer_to_jax_dict" not in dir(g53_weights)
    arr = jnp.zeros((2, 2))
    lw = g53_types.Glm53LayerJaxWeights(in_norm=arr, post_norm=arr, q_a=arr, q_a_norm=arr, q_b=arr, kv_a=arr, kv_a_norm=arr, w_uk=arr, w_uv=arr, o_proj=arr, w13=arr, w2=arr)
    st = g53_types.Glm53StageJaxWeights(layers={0: lw}, embed=arr, final_norm=None, lm_head=arr)
    ps = g53.build_jw_pspecs(st, tp_axis="tp", ep_axis="ep")
    assert type(ps) is g53_types.Glm53StageJaxWeights
    assert ps.final_norm is None
    assert tuple(ps.layers[0].w13) == ("ep", None)
    assert g53_cfg.DsaBlockConfig is not None and g53_stream.stream_spmd_weights is not None


def test_bug15_bucket_pinning_warmup_and_dp_migration_padding(tmp_path: Path) -> None:
    jax, _, _ = require_jax(4)
    plan = g53.resolve_glm53_spmd_plan({"prefill_parallel_mode": "single", "decode_parallel_mode": "dp_ep", "dp_size": 4, "ep_size": 4, "tp_size": 1}, g53.Glm53Geometry(), visible_devices=4)
    pf_shapes = {plan.bucket_prefill_shape(100, ns, pps) for ns in (1, 3, 9, 16) for pps in (1, 4, 17, 32)}
    dec_shapes = {plan.bucket_decode_shape(ns, pps) for ns in (1, 4) for pps in (1, 4, 17, 32)}
    assert pf_shapes == {(128, 16, 32)}
    assert dec_shapes == {(4, 4, 32)}

    ckpt = make_synth_glm53_ckpt(tmp_path / "b15_ckpt", form="standard_fp8")
    runner = g53.Glm53Runner(_runner_cfg(
        ckpt, prefill_token_buckets=[16], decode_buckets=[4], dp_size=4, ep_size=4,
        prefill_parallel_mode="single", decode_parallel_mode="dp_ep", glm53_warmup_buckets=True,
        kv_groups={"mla_kv": 16, "indexer_kv": 16},
    ))
    runner.init()
    lc0 = runner.state()["jax_trunk"]["layer_compile"]
    assert lc0["precompiled_executables"] > 0
    compiled_map = runner._jax_trunk._layer_exec._compiled
    assert ("embed", "decode", 4, True, False) in compiled_map
    assert ("embed", "decode", 4, True, True) in compiled_map

    # Vary (num_seqs, pages_per_seq) within bucket bounds -> 0 additional compiles
    runner.forward({
        "input_ids": [1, 2, 3],
        "seq_lens": [0, 0],
        "q_lens": [2, 1],
        "cu_seqlens": [0, 2, 3],
        "positions": [0, 1, 0],
        "block_tables": [[0, 1], [2, 3]],
    })
    runner.forward({
        "input_ids": [1, 2, 3, 4],
        "seq_lens": [5, 6, 7, 8],
        "q_lens": [1, 1, 1, 1],
        "cu_seqlens": [0, 1, 2, 3, 4],
        "positions": [5, 6, 7, 8],
        "block_tables": [[0, 1, 2], [4, 5, 6], [8, 9, 10], [12, 13, 14]],
    })
    lc1 = runner.state()["jax_trunk"]["layer_compile"]
    assert lc1["precompiled_executables"] == lc0["precompiled_executables"]
    assert lc1["unique_executables"] == lc0["unique_executables"]

    # DP page migration pads to constant length and never clobbers block 0
    pools = runner.kv_pools
    assert pools is not None
    pools.replace_mla(0, pools.mla_pair(0)[0].at[0].set(111).at[5].set(777), pools.mla_pair(0)[1])
    mesh_d = runner._jax_trunk._meshes.for_phase("decode")
    runner._jax_trunk._migrate_dp_pages_native([(5, 0)], mesh_d)
    n_mig_1 = len(runner._jax_trunk._kv_mig_cache)
    runner._jax_trunk._migrate_dp_pages_native([(1, 2), (3, 4), (6, 7)], mesh_d)
    assert len(runner._jax_trunk._kv_mig_cache) == n_mig_1 == 3
    assert np.all(np.asarray(jax.device_get(pools.mla_pair(0)[0][0])) == 777)


def test_decode_moe_routes_and_unmocked_4dev_parity(tmp_path: Path) -> None:
    jax, jnp, devs = require_jax(4)
    from jax.sharding import Mesh, PartitionSpec as P
    from rtp_llm.tpu.worker.kernels import mxfp_moe
    from rtp_llm.tpu.worker.modules.moe import ep_moe

    w13_m = jnp.zeros((2, 512, 1024), jnp.float8_e4m3fn)
    w13_sm = jnp.ones((2, 1, 1, 1024), jnp.float32)
    w2_m = jnp.zeros((2, 512, 512), jnp.float8_e4m3fn)
    w2_sm = jnp.ones((2, 1, 1, 512), jnp.float32)
    h_m = jnp.zeros((4, 512), jnp.bfloat16)
    tw_m = jnp.ones((4, 2), jnp.float32)
    ti_m = jnp.zeros((4, 2), jnp.int32)
    w13_f4 = jnp.zeros((2, 512, 1024), jnp.float4_e2m1fn)
    w13_sf4 = jnp.ones((2, 16, 1024), jnp.float8_e8m0fnu)
    w2_f4 = jnp.zeros((2, 512, 512), jnp.float4_e2m1fn)
    w2_sf4 = jnp.ones((2, 16, 512), jnp.float8_e8m0fnu)
    seen: List[str] = []

    with (
        mock.patch.object(ep_moe, "ep_moe_w4a8_decode_sc", side_effect=lambda *a, **k: (seen.append("decode_sc"), h_m)[1]),
        mock.patch.object(ep_moe, "fp8_ep_moe_prefill_ragged", side_effect=lambda *a, **k: (seen.append("prefill_ragged"), h_m)[1]),
        mock.patch.object(ep_moe, "ep_moe_allgather_gmm", side_effect=lambda *a, **k: (seen.append("allgather_gmm"), h_m)[1]),
        mock.patch.object(ep_moe, "w4a8_ep_moe_prefill_dispatch", side_effect=lambda *a, **k: (seen.append("w4a8_prefill"), h_m)[1]),
        mock.patch.object(mxfp_moe, "mxfp_moe_ffn", side_effect=lambda *a, **k: (seen.append("mxfp_moe_ffn"), jnp.zeros((int(a[0].shape[0]), 512), jnp.float32))[1]),
        mock.patch.object(jax.lax, "axis_index", side_effect=lambda _ax: jnp.int32(0)),
        mock.patch.object(jax.lax, "psum", side_effect=lambda x, _ax: x),
    ):
        g53_exec.eval_ep_moe(h_m, tw_m, ti_m, w13_m, w13_sm, w2_m, w2_sm, ep_axis="dp", ep_size=4, is_decode=True, use_tpu=True)
        g53_exec.eval_ep_moe(h_m, tw_m, ti_m, w13_m, w13_sm, w2_m, w2_sm, ep_axis="cp", ep_size=4, is_decode=False, use_tpu=True)
        g53_exec.eval_ep_moe(h_m, tw_m, ti_m, w13_m, w13_sm, w2_m, w2_sm, ep_axis="tp", ep_size=4, tp_axis="tp", tp_size=4, is_decode=False, use_tpu=True)
        g53_exec.eval_ep_moe(h_m, tw_m, ti_m, w13_m, w13_sm, w2_m, w2_sm, ep_axis="tp", ep_size=4, tp_axis="tp", tp_size=4, is_decode=True, use_tpu=True)
        g53_exec.eval_ep_moe(h_m, tw_m, ti_m, w13_f4, w13_sf4, w2_f4, w2_sf4, ep_axis="tp", ep_size=4, tp_axis="tp", tp_size=4, is_decode=False, use_tpu=True)

    assert seen == ["decode_sc", "prefill_ragged", "allgather_gmm", "allgather_gmm", "mxfp_moe_ffn"]

    # Unmocked 4-device CPU-JAX dp_ep and tp_ep parity
    ckpt = make_synth_glm53_ckpt(tmp_path / "dec_moe", form="standard_fp8")
    runner = g53.Glm53Runner(_runner_cfg(ckpt, cp_size=1, dp_size=4, tp_size=1, ep_size=4, decode_parallel_mode="dp_ep", decode_buckets=[4]))
    runner.init()
    lw1 = runner._jax_trunk._jw_by_phase["decode"].layers[1]
    mesh_dp = runner._jax_trunk._meshes.for_phase("decode")
    w_sp = g53.build_jw_pspecs(lw1, tp_axis="tp", ep_axis="dp")
    rng = np.random.default_rng(29)
    x_np = rng.normal(scale=0.1, size=(4, 512)).astype(np.float32)
    tw_np = np.array([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]], dtype=np.float32)
    ti_np = np.array([[0, 5], [1, 7], [2, 3], [4, 6]], dtype=np.int32)
    x_j, tw_j, ti_j = jnp.asarray(x_np), jnp.asarray(tw_np), jnp.asarray(ti_np)
    dp_specs = (P("dp", None), P("dp", None), P("dp", None), w_sp.w13, w_sp.w13_s, w_sp.w2, w_sp.w2_s)
    got_sc = np.asarray(jax.device_get(spmd_mesh.shard_map_compat(jax, lambda x, w, ids, a, as_, b, bs: ep_moe.ep_moe_w4a8_decode_sc(x, w, ids, a, as_, b, bs, ep_axis="dp", ep_size=4), mesh=mesh_dp, in_specs=dp_specs, out_specs=P("dp", None))(x_j, tw_j, ti_j, lw1.w13, lw1.w13_s, lw1.w2, lw1.w2_s)))
    got_ref = np.asarray(jax.device_get(spmd_mesh.shard_map_compat(jax, lambda x, w, ids, a, as_, b, bs: g53_exec.eval_ep_moe(x, w, ids, a, as_, b, bs, ep_axis="dp", ep_size=4, p_axis="dp", p_size=4, is_decode=True, use_tpu=False, parity=False), mesh=mesh_dp, in_specs=dp_specs, out_specs=P("dp", None))(x_j, tw_j, ti_j, lw1.w13, lw1.w13_s, lw1.w2, lw1.w2_s)))
    np.testing.assert_allclose(got_sc, got_ref, atol=2e-2, rtol=2e-2)

    mesh_tp = Mesh(np.asarray(devs[:4], dtype=object).reshape(1, 4, 1), ("dp", "tp", "ep"))
    tp_sp = g53.build_jw_pspecs(lw1, tp_axis="tp", ep_axis="tp")
    tp_specs = (P(), P(), P(), tp_sp.w13, tp_sp.w13_s, tp_sp.w2, tp_sp.w2_s)
    got_tp_tpu = np.asarray(jax.device_get(spmd_mesh.shard_map_compat(jax, lambda x, w, ids, a, as_, b, bs: g53_exec.eval_ep_moe(x, w, ids, a, as_, b, bs, ep_axis="tp", ep_size=4, tp_axis="tp", tp_size=4, is_decode=True, use_tpu=True, parity=False), mesh=mesh_tp, in_specs=tp_specs, out_specs=P())(x_j, tw_j, ti_j, lw1.w13, lw1.w13_s, lw1.w2, lw1.w2_s)))
    got_tp_ref = np.asarray(jax.device_get(spmd_mesh.shard_map_compat(jax, lambda x, w, ids, a, as_, b, bs: g53_exec.eval_ep_moe(x, w, ids, a, as_, b, bs, ep_axis="tp", ep_size=4, tp_axis="tp", tp_size=4, is_decode=True, use_tpu=False, parity=False), mesh=mesh_tp, in_specs=tp_specs, out_specs=P())(x_j, tw_j, ti_j, lw1.w13, lw1.w13_s, lw1.w2, lw1.w2_s)))
    np.testing.assert_allclose(got_tp_tpu, got_ref, atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(got_tp_ref, got_ref, atol=1e-4, rtol=1e-4)

    reg_tpu = ep_moe.select_decode_moe_regime(4, 8, 2, 512, 512, lw1.w13, lw1.w13_s, 4, jax=SimpleNamespace(default_backend=lambda: "tpu"), has_shared=True)
    assert reg_tpu in ("lowtok_fused", "w4a8_sparse_sc")
    assert ep_moe.select_decode_moe_regime(4, 8, 2, 512, 512, lw1.w13, lw1.w13_s, 4, jax=jax, has_shared=True) == "fallback"


def test_mtp_enabled_default_init_without_draft_jit_flag(tmp_path: Path) -> None:
    require_jax(1)
    ckpt = make_synth_glm53_ckpt(tmp_path / "mtp_def", form="mixed")
    r_def = g53.Glm53Runner(_runner_cfg(ckpt, mtp_enabled=True))
    r_def.init()
    assert r_def._mtp_proposer is not None and r_def._mtp_draft_jit is not None
    assert r_def.state()["mtp"]["proposer_ready"] is True

    r_rel = g53.Glm53Runner(_runner_cfg(ckpt, mtp_enabled=True, release_host_weights=True))
    r_rel.init()
    assert r_rel._mtp_proposer is not None

    r_off = g53.Glm53Runner(_runner_cfg(ckpt, mtp_enabled=True, glm53_mtp_draft_jit=False))
    r_off.init()
    assert r_off._mtp_proposer is None and r_off.state()["mtp"]["proposer_ready"] is False


def test_pd_role_decode_mtp_commit_and_propose_multitoken(tmp_path: Path) -> None:
    require_jax(4)
    ckpt = make_synth_glm53_ckpt(tmp_path / "mtp_dec_pd", form="mixed")
    r_s = g53.Glm53Runner(_runner_cfg(ckpt, pd_role="decode", mtp_enabled=True, prefill_parallel_mode="single", decode_parallel_mode="single", decode_buckets=[1, 2]))
    r_s.init()
    res_s = r_s._mtp_proposer.commit_and_propose([[1, 2]], np.zeros((2, 512), np.float32), [[0]], [0], 2)
    assert len(res_s.first_proposal) == 1 and len(res_s.draft_tokens) == 1 and len(res_s.draft_tokens[0]) == 2
    assert res_s.draft_tokens[0][0] == res_s.first_proposal[0]
    assert res_s.kv_lens_after == [3] and res_s.hiddens.shape == (2, 512)

    r_dp = g53.Glm53Runner(_runner_cfg(ckpt, pd_role="decode", mtp_enabled=True, prefill_parallel_mode="single", decode_parallel_mode="dp_ep", dp_size=4, ep_size=4, tp_size=1, decode_buckets=[4], kv_pool_layout="page_sharded", kv_groups={"mla_kv": 16, "indexer_kv": 16}))
    r_dp.init()
    res = r_dp._mtp_proposer.commit_and_propose([[1, 2]], np.ones((2, 512), np.float32) * 0.05, [[0]], [0], 2)
    assert res.hiddens.shape == (2, 512) and res.kv_lens_after == [3] and len(res.draft_tokens) == 1
    assert res.draft_tokens[0][0] == res.first_proposal[0]
    res2 = r_dp._mtp_proposer.commit_and_propose([[1, 2], [3]], np.ones((3, 512), np.float32) * 0.05, [[0], [4]], [0, 0], 2)
    assert res2.hiddens.shape == (3, 512) and res2.kv_lens_after == [3, 2] and len(res2.draft_tokens) == 2
    assert [row[0] for row in res2.draft_tokens] == res2.first_proposal


def test_bug17_oversized_prompt_raises_pre_enqueue_error(tmp_path: Path) -> None:
    jax, _, _ = require_jax(1)
    ckpt = make_synth_glm53_ckpt(tmp_path / "b17_ckpt", form="mixed")
    runner = g53.Glm53Runner(_runner_cfg(ckpt, async_max_in_flight=2, prefill_token_buckets=[16], decode_buckets=[2], pd_role="prefill"))
    runner.init()
    snap_before = np.asarray(jax.device_get(runner.kv_pools.mla_pair(0)[0])).copy()

    with pytest.raises(async_chain.PreEnqueueError, match="exceeds max bucket"):
        runner.forward({
            "input_ids": list(range(32)),
            "seq_lens": [0],
            "q_lens": [32],
            "cu_seqlens": [0, 32],
            "positions": list(range(32)),
            "block_tables": [[0]],
        })
    with pytest.raises(async_chain.PreEnqueueError, match="forbids phase"):
        runner.forward({
            "input_ids": [1],
            "seq_lens": [4],
            "q_lens": [1],
            "cu_seqlens": [0, 1],
            "positions": [4],
            "block_tables": [[0]],
        })
    st = runner.async_chain.stats()
    assert st["poisoned"] is False and st["in_flight"] == 0 and st["reserved"] == 0
    np.testing.assert_array_equal(np.asarray(jax.device_get(runner.kv_pools.mla_pair(0)[0])), snap_before)
    ok_resp = runner.forward({
        "input_ids": [1, 2, 3, 4],
        "seq_lens": [0],
        "q_lens": [4],
        "cu_seqlens": [0, 4],
        "positions": [0, 1, 2, 3],
        "block_tables": [[0]],
    })
    assert ok_resp["hidden_states"][2] == [4, 512]


def test_bug18_glm53_chunked_prefill_incremental_kv_read_parity(tmp_path: Path) -> None:
    jax, _, _ = require_jax(1)
    ckpt = make_synth_glm53_ckpt(tmp_path / "b18_ckpt", form="mixed")
    srv_p = ServerHandle(g53.runner_factory)
    cli_p = srv_p.client()
    try:
        cli_p.init(_runner_cfg(ckpt, pd_role="prefill", prefill_token_buckets=[16], decode_buckets=[1], kv_groups={"mla_kv": 8, "indexer_kv": 8}))
        r_d = g53.Glm53Runner(_runner_cfg(ckpt, pd_role="decode", prefill_token_buckets=[16], decode_buckets=[1], kv_groups={"mla_kv": 8, "indexer_kv": 8}))
        r_d.init()
        p_pools = srv_p.runner().kv_pools
        d_pools = r_d.kv_pools
        assert p_pools is not None and d_pools is not None

        # Chunk 1: prefix=0, 8 tokens into block 1
        cli_p.forward({
            "input_ids": list(range(1, 9)),
            "seq_lens": [0],
            "q_lens": [8],
            "cu_seqlens": [0, 8],
            "positions": list(range(8)),
            "block_tables": [[1, 2]],
        })
        snap_mla = {l: (np.asarray(jax.device_get(p_pools.mla_pair(l)[0][1])).copy(), np.asarray(jax.device_get(p_pools.mla_pair(l)[1][1])).copy()) for l in sorted(p_pools.mla_nope)}
        snap_idx = {l: np.asarray(jax.device_get(p_pools.indexer_row(l)[1])).copy() for l in sorted(p_pools.indexer_kv)}
        for tag in ("mla_kv", "indexer_kv"):
            r_d.kv_write([1], None, cli_p.kv_read([1], tag=tag), tag=tag)

        # Chunk 2: prefix=1024, 8 tokens into block 2 -> block 1 stays bit-identical; export ONLY block [2]
        cli_p.forward({
            "input_ids": list(range(9, 17)),
            "seq_lens": [1024],
            "q_lens": [8],
            "cu_seqlens": [0, 8],
            "positions": list(range(1024, 1032)),
            "block_tables": [[1, 2]],
        })
        for l, (mn1, mr1) in snap_mla.items():
            np.testing.assert_array_equal(np.asarray(jax.device_get(p_pools.mla_pair(l)[0][1])), mn1)
            np.testing.assert_array_equal(np.asarray(jax.device_get(p_pools.mla_pair(l)[1][1])), mr1)
        for l, ix1 in snap_idx.items():
            np.testing.assert_array_equal(np.asarray(jax.device_get(p_pools.indexer_row(l)[1])), ix1)
        for tag in ("mla_kv", "indexer_kv"):
            r_d.kv_write([2], None, cli_p.kv_read([2], tag=tag), tag=tag)

        for l in sorted(p_pools.mla_nope):
            for blk in (1, 2):
                np.testing.assert_array_equal(np.asarray(jax.device_get(d_pools.mla_pair(l)[0][blk])), np.asarray(jax.device_get(p_pools.mla_pair(l)[0][blk])))
                np.testing.assert_array_equal(np.asarray(jax.device_get(d_pools.mla_pair(l)[1][blk])), np.asarray(jax.device_get(p_pools.mla_pair(l)[1][blk])))
        for l in sorted(p_pools.indexer_kv):
            for blk in (1, 2):
                np.testing.assert_array_equal(np.asarray(jax.device_get(d_pools.indexer_row(l)[blk])), np.asarray(jax.device_get(p_pools.indexer_row(l)[blk])))

        dec_out = r_d.forward({
            "input_ids": [17],
            "seq_lens": [1032],
            "q_lens": [1],
            "cu_seqlens": [0, 1],
            "positions": [1032],
            "block_tables": [[1, 2]],
        })
        assert dec_out["hidden_states"][2] == [1, 512]
        assert np.all(np.isfinite(decode_bf16_wire(dec_out["hidden_states"])))
    finally:
        cli_p.close()
        srv_p.close()
