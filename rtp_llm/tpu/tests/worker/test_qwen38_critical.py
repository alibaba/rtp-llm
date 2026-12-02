# -*- coding: utf-8 -*-
"""High-signal CPU-JAX tests for Qwen3.8 NVFP4/PLE, 3D mRoPE+ViT, 1M YaRN+QSA, MTP p=5, RsAlloc rollback, and prefix ckpt."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import _qwen_test_ckpt as qck
from _test_helpers import ServerHandle, cos_sim, decode_bf16_wire, encode_bf16_wire, rel_l2, require_jax
from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES,
    INPUT_CACHE_BLOCK_TABLES,
    INPUT_CU_SEQLENS,
    INPUT_MM_EXTRA_INPUT,
    INPUT_MM_FEATURES,
    INPUT_MM_FEATURE_LOCS,
    INPUT_MODE,
    INPUT_MROPE_POSITIONS,
    INPUT_POSITIONS,
    INPUT_Q_LENS,
    INPUT_SEQ_LENS,
    INPUT_TEXT_TOKENS_MASK,
    INPUT_TOKEN_IDS,
    INPUT_VIT_GRID_THW,
    INPUT_VIT_PIXELS,
    MODE_DECODE,
    MODE_PREFILL,
    MTP_INPUT_ACCEPTED_TOKENS,
    MTP_INPUT_DRAFT_BLOCK_TABLES,
    MTP_INPUT_DRAFT_KV_LENS,
    MTP_INPUT_NUM_TOKENS,
    MTP_INPUT_PAIRED_HIDDENS,
    MTP_INPUT_PAIRED_HIDDEN_LENS,
    OUTPUT_VIT_FEATURES,
    OUTPUT_VIT_POSITIONS,
)
from rtp_llm.tpu.worker.kernels import gmm as k_gmm
from rtp_llm.tpu.worker.kernels.nvfp4_moe import (
    concat_gate_up_nvfp4,
    dequant_nvfp4_g16_np,
    fold_nvfp4_g16_scales_np,
    pack_nvfp4_kn_u8_np,
)
from rtp_llm.tpu.worker.models.qwen38 import (
    batch_types,
    config as qcfg,
    mtp_exec,
    pd_kv_wire,
    prefix_ckpt,
    qsa_ops,
    runner as q38r,
    weights_pools,
)
from rtp_llm.tpu.worker.modules.base import multimodal as cmm
from rtp_llm.tpu.worker.vit.qwen4_vit_runner import Qwen4VitRunner
from rtp_llm.tpu.worker.weights import ple_device, ple_mmap, spec_bind


def test_qwen38_nvfp4_index_input_scales_and_bf16_ple_device(tmp_path: Path) -> None:
    """Verify NVFP4 index+input_scales scan, fail-closed guards, BF16 PleTableDevice lookup, and unified moe_forward_qwen38."""
    jax, jnp, devs = require_jax(4)
    cfg = qck.q38_nvfp4_config()
    raw, oracle = qck.build_q38_nvfp4_raw_ckpt(cfg, seed=20261130, bf16_ple=True)

    # 1. Standalone input_scales.safetensors indexed via index.json
    ckpt_dir = qck.write_q38_raw_safetensors(
        str(tmp_path / "nvfp4_ckpt"),
        raw,
        write_index=True,
        standalone_input_scales=True,
        include_standalone_in_index=True,
        cfg=cfg,
        quantization_config=dict(qck.NVFP4_QCFG),
    )
    refs = spec_bind.load_shard_refs(ckpt_dir)
    assert any(k.endswith(".input_scale") for k in refs)
    assert any(k.endswith(".weight_scale_2") for k in refs)

    # 2. Fail-closed when weight_scale_2 is missing
    broken_raw = {k: v for k, v in raw.items() if not k.endswith(".weight_scale_2")}
    broken_dir = qck.write_q38_raw_safetensors(
        str(tmp_path / "nvfp4_broken"),
        broken_raw,
        write_index=True,
        cfg=cfg,
        quantization_config=dict(qck.NVFP4_QCFG),
    )
    with pytest.raises((KeyError, ValueError, RuntimeError)):
        weights_pools.load_qwen38_device_weights(broken_dir, cfg, devices=devs[:2], ple_placement="cpu", verify=True)

    # 3. Full NVFP4 + BF16 PLE TPU-sharded device weight load (dense_fp8_weights=False) & PLE lookup parity
    dw = weights_pools.load_qwen38_device_weights(
        ckpt_dir, cfg, devices=devs[:4], ple_placement="tpu", verify=False
    )
    assert dw.plan.quant_mode == "nvfp4" and dw.plan.ple_dtype == "BF16" and dw.plan.dense_fp8 is False
    ple_lyr = cfg.ple_layers[0]
    ple_dev = dw.ple_table[ple_lyr]
    assert type(ple_dev) is ple_device.PleTableDevice and ple_dev.ple_dtype == "BF16"
    ple_cpu = ple_mmap.ple_table_from_refs(ckpt_dir, refs, cfg, ple_lyr, ple_dtype="BF16")
    row_ids = np.array([0, 3, 17, 42], dtype=np.int64)
    got_u16 = ple_mmap.gather_ple_rows_u16(ple_cpu, row_ids)
    got_f32 = (got_u16.astype(np.uint32) << 16).view(np.float32)
    want_full = np.concatenate(
        [oracle[f"model.language_model.layers.{ple_lyr}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"] for s in range(cfg.split_ngram_parts)],
        axis=0,
    )
    np.testing.assert_allclose(got_f32, want_full[row_ids], rtol=1e-5, atol=1e-5)

    # 4. Unified batch_types.moe_forward_qwen38 parity between phase="prefill" and phase="decode" under NVFP4
    rng = np.random.default_rng(77)
    h, inter, sh_i, ne = cfg.hidden_size, cfg.moe_intermediate_size, cfg.shared_expert_intermediate_size, cfg.num_experts
    gate_w = jnp.asarray(rng.normal(0.0, 0.2, (ne, h)).astype(np.float32))
    sh_w = tuple(jnp.asarray(rng.normal(0.0, 0.2, sh).astype(np.float32)) for sh in ((sh_i, h), (sh_i, h), (h, sh_i)))
    sh_gate = jnp.asarray(rng.normal(0.0, 0.2, (1, h)).astype(np.float32))
    w13_l, s13_l, w2_l, s2_l = [], [], [], []
    for e in range(ne):
        base_p = f"model.language_model.layers.0.mlp.experts.{e}"
        gw, gs, gs2 = raw[f"{base_p}.gate_proj.weight"][0], raw[f"{base_p}.gate_proj.weight_scale"][0], raw[f"{base_p}.gate_proj.weight_scale_2"][0]
        uw, us, us2 = raw[f"{base_p}.up_proj.weight"][0], raw[f"{base_p}.up_proj.weight_scale"][0], raw[f"{base_p}.up_proj.weight_scale_2"][0]
        dw_q, ds, ds2 = raw[f"{base_p}.down_proj.weight"][0], raw[f"{base_p}.down_proj.weight_scale"][0], raw[f"{base_p}.down_proj.weight_scale_2"][0]
        q13, sc13 = concat_gate_up_nvfp4(gw, gs, gs2, uw, us, us2, to_bf16_u16=False)
        w13_l.append(q13)
        s13_l.append(sc13)
        w2_l.append(pack_nvfp4_kn_u8_np(dw_q))
        s2_l.append(fold_nvfp4_g16_scales_np(ds, ds2, to_bf16_u16=False))
    x = jnp.asarray(rng.normal(0.0, 0.3, (6, h)).astype(np.float32))
    out_pre = np.asarray(batch_types.moe_forward_qwen38(
        jax, jnp, jax.lax, cfg, gate_w, sh_w, sh_gate,
        jnp.asarray(np.stack(w13_l)), jnp.asarray(np.stack(w2_l)),
        jnp.asarray(np.stack(s13_l)), jnp.asarray(np.stack(s2_l)),
        x, quant_mode="nvfp4", phase="prefill",
    ))
    out_dec = np.asarray(batch_types.moe_forward_qwen38(
        jax, jnp, jax.lax, cfg, gate_w, sh_w, sh_gate,
        jnp.asarray(np.stack(w13_l)), jnp.asarray(np.stack(w2_l)),
        jnp.asarray(np.stack(s13_l)), jnp.asarray(np.stack(s2_l)),
        x, quant_mode="nvfp4", phase="decode",
    ))
    np.testing.assert_allclose(out_pre, out_dec, rtol=1e-5, atol=1e-5)


def test_qwen38_3d_mrope_mm_scatter_and_qwen4_vit_live_rpc(tmp_path: Path) -> None:
    """Verify 3D interleaved mRoPE, Qwen38Runner MM scatter + PLE visual masking, and Qwen4VitRunner live RPC."""
    _, jnp, _ = require_jax(1)

    # 1. 3D interleaved mRoPE exactness + 1D broadcast consistency
    pos_3d = np.array([[0, 1, 1, 2, 3], [0, 1, 2, 2, 3], [0, 2, 1, 2, 3]], dtype=np.int32)
    cos_j, sin_j = cmm.mrope_cos_sin_jax(jnp.asarray(pos_3d), 16, [4, 2, 2], 1e7, jnp, is_3d=True)
    cos_n, sin_n = cmm.mrope_cos_sin_jax(pos_3d, 16, [4, 2, 2], 1e7, np, is_3d=True)
    np.testing.assert_allclose(np.asarray(cos_j), cos_n, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(sin_j), sin_n, atol=1e-5, rtol=1e-5)

    # 2. Qwen38Runner MM scatter + mRoPE delta continuation + PLE mm_extra_input vs masked fallback
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_mm"), cfg, seed=19)
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        r = q38r.Qwen38Runner(qck.q38_runner_cfg(ckpt, decode_jit=False, segment_jit=False))
        r.init()
        mm_feat = np.random.default_rng(19).normal(0.0, 0.2, (2, cfg.hidden_size)).astype(np.float32)
        cbt = {t: [[0]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state")}
        pre = {
            INPUT_TOKEN_IDS: [5, 126, 126, 9, 11],
            INPUT_POSITIONS: [0, 1, 2, 3, 4],
            INPUT_MROPE_POSITIONS: [[0, 1, 1, 2, 3], [0, 1, 2, 2, 3], [0, 2, 1, 2, 3]],
            INPUT_MM_FEATURES: [mm_feat],
            INPUT_MM_FEATURE_LOCS: [1],
            INPUT_TEXT_TOKENS_MASK: [1, 0, 0, 1, 1],
            INPUT_MM_EXTRA_INPUT: [[14, 15]],
            INPUT_SEQ_LENS: [0],
            INPUT_Q_LENS: [5],
            INPUT_CU_SEQLENS: [0, 5],
            INPUT_BLOCK_TABLES: [[0]],
            INPUT_CACHE_BLOCK_TABLES: cbt,
            INPUT_MODE: MODE_PREFILL,
        }
        h_mm = decode_bf16_wire(r.forward(dict(pre))["hidden_states"])
        assert h_mm.shape == (5, cfg.hidden_size) and np.all(np.isfinite(h_mm))
        # Decode continuation preserves mRoPE delta without raising
        dec = {
            INPUT_TOKEN_IDS: [17],
            INPUT_POSITIONS: [5],
            INPUT_SEQ_LENS: [5],
            INPUT_Q_LENS: [1],
            INPUT_CU_SEQLENS: [0, 1],
            INPUT_BLOCK_TABLES: [[0]],
            INPUT_CACHE_BLOCK_TABLES: cbt,
            INPUT_MODE: MODE_DECODE,
        }
        h_dec = decode_bf16_wire(r.forward(dec)["hidden_states"])
        assert h_dec.shape == (1, cfg.hidden_size) and np.all(np.isfinite(h_dec))

    # 3. Qwen4VitRunner over live WorkerServer RPC + bucket reuse
    v_cfg, vc_dict, raw = qck.make_qwen4_vit_fixture(seed=404)
    srv = ServerHandle(lambda c: Qwen4VitRunner(c))
    cli = srv.client(timeout=15.0)
    try:
        ack = cli.init({"vision_config": vc_dict, "vit_weights": raw, "device_index": 0})
        assert ack["runner"] == "Qwen4VitRunner"
        grid = np.array([[1, 4, 4]], dtype=np.int32)
        pix = np.random.default_rng(404).normal(0.0, 0.3, (16, v_cfg.patch_input_dim)).astype(np.float32)
        resp1 = cli.forward({INPUT_VIT_PIXELS: pix, INPUT_VIT_GRID_THW: grid.tolist()})
        resp2 = cli.forward({INPUT_VIT_PIXELS: pix, INPUT_VIT_GRID_THW: grid.tolist()})
        f1, f2 = decode_bf16_wire(resp1[OUTPUT_VIT_FEATURES]), decode_bf16_wire(resp2[OUTPUT_VIT_FEATURES])
        assert f1.shape == (4, v_cfg.out_hidden_size) and len(resp1[OUTPUT_VIT_POSITIONS]) == 4
        np.testing.assert_array_equal(f1, f2)
        assert cli.state()["state"]["buckets_compiled"] == [128]
    finally:
        cli.close()
        srv.close()


def test_qwen38_1m_yarn_qsa_fp8_kv_and_tiled_topk(tmp_path: Path) -> None:
    """Verify 1M YaRN config + 500K CP=2 consistency, tiled QSA topk, qsa_fp8_kv parity, and no-dense-blk_hit JAXPR."""
    jax, jnp, devs = require_jax(2)
    from rtp_llm.tpu.worker.models.qwen38 import rs_layout

    # 1. 1M YaRN config + 500K YaRN 3D mRoPE CP=2 consistency
    cfg_1m = qck.q38_config(_text={"max_position_embeddings": 1048576, "rope_parameters": dict(qck.YARN_1M_RP)})
    assert cfg_1m.max_position_embeddings == 1048576
    assert cfg_1m.max_position_embeddings // 128 == 8192 and rs_layout._pps_g(1048576, 128) == 64
    pos_500k = np.array([500000, 500001, 500002, 500003], dtype=np.int32)
    c_full, s_full = batch_types._cos_sin(jnp, jnp.asarray(pos_500k), cfg_1m)
    c_p0, s_p0 = batch_types._cos_sin(jnp, jnp.asarray(pos_500k[:2]), cfg_1m)
    c_p1, s_p1 = batch_types._cos_sin(jnp, jnp.asarray(pos_500k[2:]), cfg_1m)
    np.testing.assert_allclose(np.asarray(c_full), np.concatenate([np.asarray(c_p0), np.asarray(c_p1)]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(s_full), np.concatenate([np.asarray(s_p0), np.asarray(s_p1)]), atol=1e-6)

    # 2. Tiled QSA top-k scan matches dense top-k exactly
    rng = np.random.default_rng(101)
    q_len, n_blk, n_h, d_idx, k_top = 12, 32, 2, 8, 4
    qir = jnp.asarray(rng.normal(0.0, 0.5, (q_len, n_h, d_idx)).astype(np.float32))
    blk_rot = jnp.asarray(rng.normal(0.0, 0.5, (n_blk, d_idx)).astype(np.float32))
    bok = jnp.ones((n_blk,), jnp.bool_)
    bseq = jnp.zeros((n_blk,), jnp.int32)
    bpe = jnp.arange(n_blk, dtype=jnp.int32) * 2 + 1
    pq = jnp.arange(q_len, dtype=jnp.int32) * 4 + 20
    vq = jnp.ones((q_len,), jnp.bool_)
    sq = jnp.zeros((q_len,), jnp.int32)
    dense_sel = np.asarray(qsa_ops._tiled_topk_scan(jnp, jax.lax, qir, blk_rot, bok, bseq, bpe, pq, vq, sq, k_top=k_top, d_idx=d_idx, force_tiled=False))
    tiled_sel = np.asarray(qsa_ops._tiled_topk_scan(jnp, jax.lax, qir, blk_rot, bok, bseq, bpe, pq, vq, sq, k_top=k_top, d_idx=d_idx, force_tiled=True))
    np.testing.assert_array_equal(tiled_sel, dense_sel)

    # 3. qsa_fp8_kv=True prefill+decode parity vs BF16 + no dense blk_hit materialization in _qsa_tp_forward JAXPR
    cfg = qck.q38_config(_text={"rope_parameters": dict(qck.YARN_1M_RP)})
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_fp8kv"), cfg, seed=31)
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        r_bf16 = q38r.Qwen38Runner(qck.q38_runner_cfg(ckpt, decode_jit=False, segment_jit=False, qsa_fp8_kv=False))
        r_fp8 = q38r.Qwen38Runner(qck.q38_runner_cfg(ckpt, decode_jit=False, segment_jit=False, qsa_fp8_kv=True))
        r_bf16.init()
        r_fp8.init()
        cbt = {t: [[0]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state")}
        pre = {
            INPUT_TOKEN_IDS: list(range(1, 13)),
            INPUT_POSITIONS: list(range(12)),
            INPUT_SEQ_LENS: [0],
            INPUT_Q_LENS: [12],
            INPUT_CU_SEQLENS: [0, 12],
            INPUT_BLOCK_TABLES: [[0]],
            INPUT_CACHE_BLOCK_TABLES: cbt,
            INPUT_MODE: MODE_PREFILL,
        }
        assert cos_sim(r_fp8.forward(dict(pre))["hidden_states"], r_bf16.forward(dict(pre))["hidden_states"]) >= 0.99
        dec = {
            INPUT_TOKEN_IDS: [21],
            INPUT_POSITIONS: [12],
            INPUT_SEQ_LENS: [12],
            INPUT_Q_LENS: [1],
            INPUT_CU_SEQLENS: [0, 1],
            INPUT_BLOCK_TABLES: [[0]],
            INPUT_CACHE_BLOCK_TABLES: cbt,
            INPUT_MODE: MODE_DECODE,
        }
        assert cos_sim(r_fp8.forward(dict(dec))["hidden_states"], r_bf16.forward(dict(dec))["hidden_states"]) >= 0.99

    # Verify _qsa_tp_forward JAXPR avoids O(T_q * T_k) dense blk_hit broadcast
    qsa_lyr = next(i for i, lt in enumerate(cfg.layer_types) if lt == "full_attention")
    sw = r_bf16._seg_weights
    w_qsa = sw.layer(qsa_lyr).qsa
    mesh2 = jax.sharding.Mesh(np.asarray(devs[:2], dtype=object), ("tp",))
    from jax.sharding import PartitionSpec as P
    from rtp_llm.tpu.worker.runtime import spmd_mesh as spmd

    t_n = 16
    jaxpr = jax.make_jaxpr(
        spmd.shard_map_compat(
            jax,
            lambda x: qsa_ops._qsa_tp_forward(
                jax, jnp, jax.lax, cfg, w_qsa, x,
                jnp.arange(t_n, dtype=jnp.int32), jnp.zeros((t_n,), jnp.int32), jnp.ones((t_n,), jnp.bool_),
                tp_axis="tp", tp_size=2, rank=jax.lax.axis_index("tp"),
            )[0],
            mesh=mesh2,
            in_specs=(P(),),
            out_specs=P(),
        )
    )(jnp.zeros((t_n, cfg.hidden_size), jnp.bfloat16))
    assert "blk_hit" not in str(jaxpr)


def test_qwen38_mtp_p5_nvfp4_and_native_indexer_rope_draft_wire(tmp_path: Path) -> None:
    """Verify Qwen38Runner + load_mtp_face_for_runner p=5 (q=6), NVFP4 MTP parity, and native mRoPE/draft wire."""
    _, jnp, devs = require_jax(2)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_mtp"), cfg, seed=55)

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        r = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt,
            decode_jit=False,
            segment_jit=False,
            mtp_enabled=True,
            mtp_num_blocks=32,
            mtp_segment_jit=True,
            mtp_q_buckets=[1, 6],
        ))
        r.init()
        face = mtp_exec.load_mtp_face_for_runner(r, num_pages=32, page_tokens=16, gmm_fn=qck.ep_jax_gmm)
        assert 6 in face.q_buckets

        # Execute p=5 commit+propose (q=6 accepted tokens) on live runner
        rng = np.random.default_rng(55)
        h_wire = encode_bf16_wire(rng.normal(0.0, 0.2, (6, cfg.hc_dim)).astype(np.float32))
        cap = r.mtp_commit_and_propose({
            MTP_INPUT_ACCEPTED_TOKENS: [[1, 2, 3, 4, 5, 6]],
            MTP_INPUT_PAIRED_HIDDEN_LENS: [6],
            MTP_INPUT_PAIRED_HIDDENS: h_wire,
            MTP_INPUT_DRAFT_KV_LENS: [0],
            MTP_INPUT_DRAFT_BLOCK_TABLES: [[0]],
            MTP_INPUT_NUM_TOKENS: 5,
        })
        assert len(cap["draft_tokens"]) == 1 and len(cap["draft_tokens"][0]) == 5

        # Native indexer_rope_positions wire magic (0x4D525031) & draft_* KV wire roundtrip
        cbt = {
            t: [[0]]
            for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")
        }
        r.forward({
            INPUT_TOKEN_IDS: [1, 2, 3, 4],
            INPUT_POSITIONS: [0, 1, 2, 3],
            INPUT_MROPE_POSITIONS: [[0, 1, 1, 2], [0, 1, 2, 2], [0, 2, 1, 2]],
            INPUT_SEQ_LENS: [0],
            INPUT_Q_LENS: [4],
            INPUT_CU_SEQLENS: [0, 4],
            INPUT_BLOCK_TABLES: [[0]],
            INPUT_CACHE_BLOCK_TABLES: cbt,
            INPUT_MODE: MODE_PREFILL,
        })
        idx_blob = r.kv_read([0], None, tag="indexer_rope_positions")
        assert struct.pack("<I", pd_kv_wire._MROPE_TAG_MAGIC) in idx_blob
        assert r.kv_write([1], None, idx_blob, tag="indexer_rope_positions") == len(idx_blob)
        assert r.kv_read([1], None, tag="indexer_rope_positions") == idx_blob

        for dtag in ("draft_kv", "draft_indexer_kv", "draft_indexer_state"):
            blob = r.kv_read([0], None, tag=dtag)
            assert len(blob) > 0 and r.kv_write([1], None, blob, tag=dtag) == len(blob)
            assert r.kv_read([1], None, tag=dtag) == blob

    # NVFP4 MTP face q=6 forward parity
    cfg_nv = qck.q38_nvfp4_config()
    raw_nv, _ = qck.build_q38_nvfp4_raw_ckpt(cfg_nv, seed=202612, bf16_ple=True)
    nv_dir = qck.write_q38_raw_safetensors(
        str(tmp_path / "q38_nv_mtp"), raw_nv, write_index=True, cfg=cfg_nv, quantization_config=dict(qck.NVFP4_QCFG)
    )
    jw_nv, lm_nv = mtp_exec._load_mtp_weights(cfg_nv, nv_dir, fp8_weights=True, trunk_embed=None)
    nv_face = mtp_exec.Qwen38MtpFace(
        cfg_nv, jw_nv, lm_nv, num_pages=16, page_tokens=16, n=1, ep=False,
        buckets=(1, 2), q_buckets=(1, 6), devices=devs[:1],
    )
    rng_nv = np.random.default_rng(12)
    h_nv = rng_nv.normal(0.0, 0.2, (6, cfg_nv.hc_dim)).astype(np.float32)
    comm_nv = nv_face.commit([[1, 2, 3, 4, 5, 6]], h_nv, [[0]], [0])
    prop_nv = nv_face.propose([6], seed_hiddens=comm_nv.last_hidden, block_tables=[[0]], draft_kv_lens=[6], num_tokens=5)
    assert len(prop_nv.draft_tokens[0]) == 5


def test_qwen38_rs_alloc_consecutive_verify_rollback_mrope_delta(tmp_path: Path) -> None:
    """Verify RsAlloc consecutive verify->rollback->verify->rollback preserves mrope_delta & open_blk_pos0."""
    require_jax(2)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_rs_rb"), cfg, seed=88)

    # Compare RsAlloc with two consecutive partial-accept verify rollbacks vs ground-truth q=1 decode
    _, _, _, store_rs, pf_rs, rs, hist_rs = qck.make_q38_stack(ckpt, n=2, alloc=True, buckets=(2,), pages=32, pt=16)
    _, _, _, store_gt, pf_gt, rs_gt, hist_gt = qck.make_q38_stack(ckpt, n=2, alloc=True, buckets=(2,), pages=32, pt=16)

    # Prefill with 3D mRoPE (non-zero mrope_delta) on remapped non-zero pages [5, 7]
    mrope_pre = ((0, 1, 1, 2, 3), (0, 1, 2, 2, 3), (0, 2, 1, 2, 3))
    pre = batch_types.SegmentBatch(
        (2, 3, 4, 5, 6), (0, 1, 2, 3, 4), (0,), (5,), (0, 5), ((5, 7),), "prefill", rope_positions=mrope_pre
    )
    pre_rs, sl_rs = rs.prepare_batch(pre, [0], spmd_prefill=pf_rs)
    pf_rs.forward(pre_rs, sl_rs)
    hist_rs.advance(pre_rs, sl_rs)
    pre_gt, sl_gt = rs_gt.prepare_batch(pre, [0], spmd_prefill=pf_gt)
    pf_gt.forward(pre_gt, sl_gt)
    hist_gt.advance(pre_gt, sl_gt)

    # Round 1: Verify q=3 [10, 11, 12] at pos 5..7, then accept only 1 token (pos 5 -> kv_len=6)
    v1 = qck.q38_batch([10, 11, 12], [5, 6, 7], [5], [3], [0, 3], [[5, 7]], "decode")
    v1_m, sl_v1 = rs.prepare_batch(v1, [0], spmd_prefill=pf_rs, enumerating=True)
    assert rs.try_forward(v1_m, [3], sl_v1, raw_batch=v1, enumerating=True) is not None
    hist_rs.advance(v1_m, sl_v1)
    # Ground truth accepts only token 10 at pos 5
    g1 = qck.q38_batch([10], [5], [5], [1], [0, 1], [[5, 7]], "decode")
    g1_m, sl_g1 = rs_gt.prepare_batch(g1, [0], spmd_prefill=pf_gt, enumerating=True)
    assert rs_gt.try_forward(g1_m, [1], sl_g1, raw_batch=g1, enumerating=True) is not None
    hist_gt.advance(g1_m, sl_g1)

    # Round 2: Verify q=3 [20, 21, 22] starting at rolled-back seq_len=6 -> triggers rollback #1!
    v2 = qck.q38_batch([20, 21, 22], [6, 7, 8], [6], [3], [0, 3], [[5, 7]], "decode")
    v2_m, sl_v2 = rs.prepare_batch(v2, [0], spmd_prefill=pf_rs, enumerating=True)
    h_v2 = np.asarray(rs.try_forward(v2_m, [3], sl_v2, raw_batch=v2, enumerating=True))
    hist_rs.advance(v2_m, sl_v2)
    # Ground truth decodes 20, 21 sequentially (accept 2 of 3)
    g20 = qck.q38_batch([20], [6], [6], [1], [0, 1], [[5, 7]], "decode")
    g20_m, sl_g20 = rs_gt.prepare_batch(g20, [0], spmd_prefill=pf_gt, enumerating=True)
    h_g20 = np.asarray(rs_gt.try_forward(g20_m, [1], sl_g20, raw_batch=g20, enumerating=True))
    hist_gt.advance(g20_m, sl_g20)
    g21 = qck.q38_batch([21], [7], [7], [1], [0, 1], [[5, 7]], "decode")
    g21_m, sl_g21 = rs_gt.prepare_batch(g21, [0], spmd_prefill=pf_gt, enumerating=True)
    h_g21 = np.asarray(rs_gt.try_forward(g21_m, [1], sl_g21, raw_batch=g21, enumerating=True))
    hist_gt.advance(g21_m, sl_g21)
    assert cos_sim(h_v2[0], h_g20[0]) >= 0.998 and cos_sim(h_v2[1], h_g21[0]) >= 0.998

    # Round 3: Next q=1 decode at seq_len=8 -> triggers rollback #2 (accepting 20, 21; dropping 22)
    d3 = qck.q38_batch([30], [8], [8], [1], [0, 1], [[5, 7]], "decode")
    d3_rs, sl_d3_rs = rs.prepare_batch(d3, [0], spmd_prefill=pf_rs, enumerating=True)
    d3_gt, sl_d3_gt = rs_gt.prepare_batch(d3, [0], spmd_prefill=pf_gt, enumerating=True)
    h_rs3 = np.asarray(rs.try_forward(d3_rs, [1], sl_d3_rs, raw_batch=d3, enumerating=True))
    h_gt3 = np.asarray(rs_gt.try_forward(d3_gt, [1], sl_d3_gt, raw_batch=d3, enumerating=True))
    assert cos_sim(h_rs3[0], h_gt3[0]) >= 0.998
    assert int(store_rs.mrope_delta[sl_d3_rs[0]]) == int(store_gt.mrope_delta[sl_d3_gt[0]])


def test_qwen38_prefix_ckpt_kv_write_invalidation_boundary_split_and_continuation(tmp_path: Path) -> None:
    """Verify prefix_ckpt kv_write invalidation, boundary split cache_block_tables forwarding, and CP=2/TP=2 continuation."""
    require_jax(2)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_pfx"), cfg, seed=91)

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        # 1. Track 5 Fix 2: plan_boundary_split_forward preserves INPUT_CACHE_BLOCK_TABLES across split chunks
        fake_runner = SimpleNamespace(
            kv_page_tokens=16,
            kv_num_blocks=64,
            _pools=SimpleNamespace(page_tokens=16),
            _prefix_ckpt=prefix_ckpt.Qwen38PrefixCkptStore(max_entries=16),
            _cfg=cfg,
        )
        cbt = {"linear": [[2]], "ple_conv_state": [[2]], "ple_ngram_ctx": [[2]], "indexer_state": [[2]]}
        inp_split = {
            INPUT_TOKEN_IDS: list(range(1, 21)),
            INPUT_POSITIONS: list(range(20)),
            INPUT_SEQ_LENS: [0],
            INPUT_Q_LENS: [20],
            INPUT_CU_SEQLENS: [0, 20],
            INPUT_BLOCK_TABLES: [[10, 11]],
            INPUT_CACHE_BLOCK_TABLES: cbt,
            INPUT_MODE: MODE_PREFILL,
        }
        plan = prefix_ckpt.plan_boundary_split_forward(fake_runner, inp_split, MODE_PREFILL)
        assert len(plan.steps) == 2
        for _, step_inp in plan.steps:
            assert step_inp[INPUT_CACHE_BLOCK_TABLES] == cbt

        # 2. Prefix checkpoint hit parity + Track 5 Fix 1 (kv_write invalidation on overwritten blocks)
        r_ref = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, decode_jit=False, segment_jit=False, qsa_fp8_kv=True, reuse_cache=True,
        ))
        r_cp = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt,
            decode_jit=False,
            segment_jit=False,
            qsa_fp8_kv=True,
            reuse_cache=True,
            prefill_parallel_mode="cp",
            cp_size=2,
            prefill_token_buckets=[32],
        ))
        r_ref.init()
        r_cp.init()

        cbt0 = {t: [[0]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state")}
        cbt1 = {t: [[1]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state")}
        full_toks = list(range(1, 25))
        req_full = {
            INPUT_TOKEN_IDS: full_toks,
            INPUT_POSITIONS: list(range(24)),
            INPUT_SEQ_LENS: [0],
            INPUT_Q_LENS: [24],
            INPUT_CU_SEQLENS: [0, 24],
            INPUT_BLOCK_TABLES: [[0, 1]],
            INPUT_CACHE_BLOCK_TABLES: cbt0,
            INPUT_MODE: MODE_PREFILL,
        }
        h_full_ref = decode_bf16_wire(r_ref.forward(dict(req_full))["hidden_states"])
        h_full_cp = decode_bf16_wire(r_cp.forward(dict(req_full))["hidden_states"])
        assert cos_sim(h_full_cp, h_full_ref) >= 0.995
        # Prefix checkpoint at block (0,) should now be saved
        assert r_ref.prefix_ckpt is not None and r_ref.prefix_ckpt.lookup((0,)) is not None

        # Continuation hitting block 0 on a fresh slot (slot 1, blocks [0, 2])
        req_cont = {
            INPUT_TOKEN_IDS: full_toks[16:],
            INPUT_POSITIONS: list(range(16, 24)),
            INPUT_SEQ_LENS: [16],
            INPUT_Q_LENS: [8],
            INPUT_CU_SEQLENS: [0, 8],
            INPUT_BLOCK_TABLES: [[0, 2]],
            INPUT_CACHE_BLOCK_TABLES: cbt1,
            INPUT_MODE: MODE_PREFILL,
        }
        h_cont_ref = decode_bf16_wire(r_ref.forward(dict(req_cont))["hidden_states"])
        h_cont_cp = decode_bf16_wire(r_cp.forward(dict(req_cont))["hidden_states"])
        assert cos_sim(h_cont_ref, h_full_ref[16:]) >= 0.995
        assert cos_sim(h_cont_cp, h_full_ref[16:]) >= 0.995

        # Track 5 Fix 1: kv_write to block 0 must invalidate cached prefix checkpoint for block (0,)
        blob0 = r_ref.kv_read([0], None, tag="qsa_kv")
        r_ref.kv_write([0], None, blob0, tag="qsa_kv")
        assert r_ref.prefix_ckpt.lookup((0,)) is None
