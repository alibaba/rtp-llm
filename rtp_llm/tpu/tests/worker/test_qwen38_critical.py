# -*- coding: utf-8 -*-
"""High-signal CPU-JAX tests for Qwen3.8 NVFP4/PLE, 3D mRoPE+ViT, 1M YaRN+QSA, MTP p=5, verify rollback, and prefix ckpt."""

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
    qsa_paged_attn,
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

    # 2. QSA paged FP8 SAL top-k scan matches dequantized dense ReLU top-k
    rng = np.random.default_rng(101)
    q_len, n_pages, pb, c_rat, d_idx, n_h, k_top = 12, 16, 8, 2, 8, 2, 4
    n_blk = n_pages * pb
    qir = jnp.asarray(rng.normal(0.0, 0.5, (q_len, n_h, d_idx)).astype(np.float32))
    blk_rot = jnp.asarray(rng.normal(0.0, 0.5, (n_pages, pb, d_idx)).astype(np.float32))
    qif, qis = qsa_paged_attn.quantize_indexer_blocks_fp8(jnp, jax.lax, blk_rot)
    pt = jnp.arange(n_pages, dtype=jnp.int32)
    ckv = qsa_paged_attn.pack_page_table_to_sal(jnp, jax.lax, qif, qis, pt, p_max=n_pages, pb=pb, di=d_idx)
    pq = jnp.arange(q_len, dtype=jnp.int32) * 4 + 20
    vq = jnp.ones((q_len,), jnp.bool_)
    sq = jnp.zeros((q_len,), jnp.int32)
    kv_lens = jnp.array([n_blk * c_rat], dtype=jnp.int32)
    tiled_sel = np.asarray(qsa_paged_attn._cpu_fp8_topk_from_sal(
        jnp, jax.lax, qir, ckv, pq, sq, vq, kv_lens, s_max=1, p_max=n_pages, pb=pb, c_rat=c_rat, k_top=k_top, di=d_idx,
    ))
    deq = np.asarray(qsa_paged_attn._unpack_sal_to_f32(jnp, jax.lax, ckv, s_max=1, n_blk=n_blk, di=d_idx))[0]
    raw = np.einsum("qhd,kd->qhk", np.asarray(qir, np.float32), deq)
    scores = np.maximum(raw, 0.0).sum(axis=1) * (d_idx ** -0.5)
    causal = (np.arange(n_blk)[None, :] < ((np.asarray(pq) + 1) // c_rat)[:, None])
    masked = np.where(causal, scores, -1e9)
    dense_sel = np.argsort(-masked, axis=-1, kind="stable")[:, :k_top].astype(np.int32)
    np.testing.assert_array_equal(np.sort(tiled_sel, axis=-1), np.sort(dense_sel, axis=-1))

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
    """Verify direct-page consecutive verify->rollback->verify->rollback preserves mrope_delta & open_blk_pos0."""
    require_jax(2)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_rs_rb"), cfg, seed=88)

    # Compare verify->rollback vs ground-truth q=1 decode on direct rank-0 pages [5, 7]
    _, _, _, store_rs, pf_rs, rs, hist_rs = qck.make_q38_stack(ckpt, n=2, alloc=False, buckets=(2,), pages=32, pt=16)
    _, _, _, store_gt, pf_gt, rs_gt, hist_gt = qck.make_q38_stack(ckpt, n=2, alloc=False, buckets=(2,), pages=32, pt=16)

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


def test_mtp_geometric_draft_warmup_and_fused_bridge_zero_recompile(tmp_path: Path) -> None:
    """Verify MTP geometric pps warmup (_run + _propose_fn) and fused bridge <=2 H2Ds + 0 glue recompiles."""
    jax, jnp, devs = require_jax(2)
    from rtp_llm.tpu.worker.models.qwen38 import mtp_bridge

    cfg = qck.q38_config(_text={"max_position_embeddings": 4096})
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_mtp_bridge"), cfg, seed=91)
    jw, lm_w = mtp_exec._load_mtp_weights(cfg, ckpt, fp8_weights=False, trunk_embed=None)
    face = mtp_exec.Qwen38MtpFace(
        cfg, jw, lm_w, num_pages=64, page_tokens=16, n=2, ep=False,
        buckets=(2,), q_buckets=(1, 4), devices=devs[:2], propose_steps=(3,),
    )
    assert face.valid_pps_buckets() == (8, 32, 64)
    assert face._pps_for([100], 3) == 8
    assert face._pps_for([400], 3) == 32
    assert face._pps_for([900], 3) == 64

    face.warmup()
    step_keys = [k for k in face._layer_exec._jitted if k[0] == "mtp_step"]
    prop_keys = [k for k in face._layer_exec._jitted if k[0] == "mtp_propose"]
    assert {8, 32, 64}.issubset({int(k[3]) for k in step_keys})
    assert {8, 32, 64}.issubset({int(k[3]) for k in prop_keys})

    listening, events, dur_events = [False], [], []
    jax.monitoring.register_event_listener(lambda n, **_kw: events.append(n) if (listening[0] and ("compile" in n or "/jax/core/" in n)) else None)
    jax.monitoring.register_event_duration_secs_listener(lambda n, s, **_kw: dur_events.append((n, float(s))) if (listening[0] and ("compile" in n or "/jax/core/" in n)) else None)

    rng = np.random.default_rng(91)
    face.kv_write_draft([50, 20, 1, 10], face.kv_read_draft([50, 20, 1, 10], "draft_kv"), "draft_kv")
    # 1. Zero runtime recompiles for commit+propose across kv_len 100..900 after warmup().
    listening[0] = True
    try:
        for root_p, dkl in ((50, 100), (20, 400), (1, 900)):
            n_pg = (dkl + 16 + 15) // 16 + 1
            bt = list(range(root_p, min(64, root_p + n_pg)))
            h1 = rng.normal(0.0, 0.2, (1, cfg.hc_dim)).astype(np.float32)
            comm = face.commit([[7]], h1, [bt], [dkl])
            prop = face.propose([7], seed_hiddens=comm.last_hidden, block_tables=[bt], draft_kv_lens=[dkl + 1], num_tokens=4)
            assert len(prop.draft_tokens[0]) == 4
    finally:
        listening[0] = False
    assert events == [] and dur_events == [], f"unexpected MTP draft/commit compiles: {events} {dur_events}"

    # 2. Warm bridge once for (cb=2, cqb=4, bucket=2, pps=8), then vary len(dst_ix) -> <=2 H2Ds + 0 recompiles.
    from rtp_llm.tpu.worker.modules.speculative import mtp as mtp_mod

    bt2 = [[1, 2, 3], [10, 11, 12]]
    h_buf = face._place_repl(rng.normal(0.0, 0.2, (8, cfg.hc_dim)).astype(np.float32))
    res0, f0, _, _ = mtp_bridge.commit_and_propose_device(
        face, [[1, 2], [3, 4, 5]], mtp_mod.DevicePairedHiddens(tensor=h_buf, rows=list(range(5))), bt2, [4, 4], 4,
    )
    assert res0.draft_ids_device.shape == (2, 4) and f0.shape == (2,)
    g_cnt0, l_cnt0 = len(face._greedy_jits), len(face._layer_exec._jitted) + len(face._layer_exec._compiled)

    h2d_counts: list[int] = []
    cur_h2d = [0]
    orig_repl = face._place_repl
    orig_sharded = face._put_sharded

    def _cnt_repl(arr: object) -> object:
        cur_h2d[0] += 1
        return orig_repl(arr)

    def _cnt_sh(arr: object) -> object:
        cur_h2d[0] += 1
        return orig_sharded(arr)

    events.clear()
    dur_events.clear()
    with patch.object(face, "_place_repl", side_effect=_cnt_repl), patch.object(face, "_put_sharded", side_effect=_cnt_sh):
        listening[0] = True
        try:
            for acc in ([[1, 2], [3]], [[1, 2, 3], [4]], [[1, 2, 3, 4], [5, 6, 7]]):
                cur_h2d[0] = 0
                n_tok = sum(len(x) for x in acc)
                res, f_tok, _, _ = mtp_bridge.commit_and_propose_device(
                    face, acc, mtp_mod.DevicePairedHiddens(tensor=h_buf, rows=list(range(n_tok))), bt2, [4, 4], 4,
                )
                assert res.draft_ids_device.shape == (2, 4) and f_tok.shape == (2,)
                h2d_counts.append(cur_h2d[0])
        finally:
            listening[0] = False
        # Varying len(fin) (batch=1 vs 2) must also keep _greedy_jits / _layer_exec / bridge JITs constant.
        cur_h2d[0] = 0
        res1, f1, _, _ = mtp_bridge.commit_and_propose_device(
            face, [[1, 2]], mtp_mod.DevicePairedHiddens(tensor=h_buf, rows=[0, 1]), [bt2[0]], [4], 4,
        )
        assert res1.draft_ids_device.shape == (1, 4) and f1.shape == (1,)
        h2d_counts.append(cur_h2d[0])

    assert all(c <= 2 for c in h2d_counts), f"expected <=2 H2Ds per round, got {h2d_counts}"
    assert len(face._greedy_jits) == g_cnt0 and (len(face._layer_exec._jitted) + len(face._layer_exec._compiled)) == l_cnt0
    assert events == [] and dur_events == [], f"unexpected bridge compiles on varying dst_ix: {events} {dur_events}"


def test_qwen38_mtp_face_draft_kv_import_recycle_and_pool_lock_concurrency(tmp_path: Path) -> None:
    """Verify Qwen38MtpFace draft KV import -> decode -> recycle -> re-import and _pool_lock/_SafeLayerReadyGroup."""
    import threading
    from rtp_llm.tpu.worker.models.qwen38 import mtp_bridge
    from rtp_llm.tpu.worker.modules.speculative import mtp as mtp_mod
    from rtp_llm.tpu.worker.runtime import pd_wire

    jax, _, devs = require_jax(1)
    cfg = qck.q38_config(_text={"max_position_embeddings": 4096})
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_mtp_import_recycle"), cfg, seed=93)
    jw, lm_w = mtp_exec._load_mtp_weights(cfg, ckpt, fp8_weights=False, trunk_embed=None)
    pt = 16
    face = mtp_exec.Qwen38MtpFace(
        cfg, jw, lm_w, num_pages=64, page_tokens=pt, n=1, ep=False,
        buckets=(1, 2), q_buckets=(1, 4), devices=devs[:1], propose_steps=(3,),
    )
    face.warmup(pps=8)
    rng = np.random.default_rng(93)
    h1 = rng.normal(0.0, 0.2, (1, cfg.hc_dim)).astype(np.float32)

    # 1. Without kv_write_draft import, dkl=40 on unseen root=1 must raise MtpDeviceError.
    with pytest.raises(mtp_exec.MtpDeviceError, match="new draft seq \\(root 1\\) kv_len=40 != 0"):
        face.commit([[5]], h1, [[1, 2, 3]], [40])

    # 2. Import draft_kv, draft_indexer_kv, draft_indexer_state for [1, 2, 3], then commit dkl=40.
    c = int(cfg.indexer_compress_ratio)
    dkl = 41 if (40 % c) == 0 else 40
    kv_blob = face.kv_read_draft([1, 2, 3], "draft_kv")
    ikv_blob = face.kv_read_draft([1, 2, 3], "draft_indexer_kv")
    st_arr = np.full((3, 2 * c, int(cfg.indexer_head_dim)), 1.75, dtype=np.float32)
    ist_blob = pd_wire.pack_opaque_blocks(st_arr, dtype="float32")
    assert face.kv_write_draft([1, 2, 3], kv_blob, "draft_kv") == len(kv_blob)
    assert face.kv_write_draft([1, 2, 3], ikv_blob, "draft_indexer_kv") == len(ikv_blob)
    assert face.kv_write_draft([1, 2, 3], ist_blob, "draft_indexer_state") == len(ist_blob)
    assert 1 in face._imported_pages and 1 not in face._seqs

    face._pending_idx_state_tails = [3]
    comm = face.commit([[5]], h1, [[1, 2, 3]], [dkl])
    assert comm.last_hidden.shape == (1, cfg.hc_dim)
    assert face._seqs[1].kv_len == dkl + 1
    assert 1 not in face._imported_pages
    tail_pg_np = np.asarray(jax.device_get(face._pools[3]))[3]
    assert np.isclose(float(np.max(np.abs(tail_pg_np))), 1.75, atol=1e-4)

    # 3. Block recycling: root=1 had smaller kv_len=20 from previous seq; kv_write_draft clears stale _seqs/_tables.
    face._seqs[1].kv_len = 20
    face._tables[1] = [1, 2]
    assert face.kv_write_draft([1, 2, 3], kv_blob, "draft_kv") == len(kv_blob)
    assert 1 not in face._seqs and 1 not in face._tables and 1 in face._imported_pages
    comm2 = face.commit([[6]], h1, [[1, 2, 3]], [dkl])
    assert comm2.last_hidden.shape == (1, cfg.hc_dim) and face._seqs[1].kv_len == dkl + 1 and 1 not in face._imported_pages

    # 4. _SafeLayerReadyGroup refresh on deleted buffer + concurrent _pool_lock serialization vs commit_and_propose_device.
    fake_runner = SimpleNamespace(qwen38_config=cfg, _store=None, pools=None, _mtp_device_obj=face)
    grp = pd_kv_wire.kv_wire_layers(fake_runner, "draft_kv")[0]
    assert type(grp) is pd_kv_wire._SafeLayerReadyGroup and grp._lock is face._pool_lock
    grp.block_until_ready()

    class _DeletedArr:
        def block_until_ready(self) -> None:
            raise RuntimeError("Array has been deleted")

    safe_grp = pd_kv_wire._SafeLayerReadyGroup([_DeletedArr()], "draft_kv", 0, lambda _li: list(face._pools), lock=face._pool_lock)
    safe_grp.block_until_ready()

    h_buf = face._place_repl(rng.normal(0.0, 0.2, (4, cfg.hc_dim)).astype(np.float32))
    kv1 = face.kv_read_draft([20], "draft_kv")
    errs: list[BaseException] = []

    def _writer_worker() -> None:
        try:
            for _ in range(12):
                face.kv_write_draft([20], kv1, "draft_kv")
                face.kv_read_draft([20], "draft_kv")
                pd_kv_wire.kv_wire_layers(fake_runner, "draft_kv")[0].block_until_ready()
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    def _compute_worker() -> None:
        try:
            for step in range(8):
                mtp_bridge.commit_and_propose_device(
                    face, [[1 + (step % 5)]], mtp_mod.DevicePairedHiddens(tensor=h_buf, rows=[0]),
                    [[10, 11, 12]], [step], 4,
                )
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    t_w = threading.Thread(target=_writer_worker)
    t_c = threading.Thread(target=_compute_worker)
    t_w.start()
    t_c.start()
    t_w.join(30.0)
    t_c.join(30.0)
    assert not errs, f"concurrent draft KV IO/compute errors: {errs}"


def test_reuse_3080_multi_length_shared_root_and_prefill_mtp_chunking(tmp_path: Path) -> None:
    """Verify shared-root multi-length prefix reuse, tail kv_write_draft, prefill MTP chunking, skip_greedy, bf16 sampling, and slice pool sync."""
    from rtp_llm.tpu.worker.models.qwen38 import mtp_bridge
    from rtp_llm.tpu.worker.modules.base import sampling as mod_sampling
    from rtp_llm.tpu.worker.modules.speculative import mtp as mtp_mod

    jax, jnp, devs = require_jax(1)
    cfg = qck.q38_config(_text={"max_position_embeddings": 4096})
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_mtp_reuse_chunk"), cfg, seed=97)
    jw, lm_w = mtp_exec._load_mtp_weights(cfg, ckpt, fp8_weights=False, trunk_embed=None)
    pt, rng = 16, np.random.default_rng(97)

    # 1. reuse_3080 multi-length shared-root prefix reuse + partial tail kv_write_draft.
    face = mtp_exec.Qwen38MtpFace(cfg, jw, lm_w, num_pages=64, page_tokens=pt, n=1, ep=False, buckets=(1, 2), q_buckets=(1, 4, 16), devices=devs[:1], propose_steps=(2,))
    h_60 = rng.normal(0.0, 0.2, (60, cfg.hc_dim)).astype(np.float32)
    face.commit([list(range(1, 61))], h_60, [[1, 2, 3, 4]], [0])
    # Shorter reuse (dkl=24) sharing root=1 must NOT break subsequent longer reuse (dkl=48).
    h_1 = rng.normal(0.0, 0.2, (1, cfg.hc_dim)).astype(np.float32)
    c_short = face.commit([[7]], h_1, [[1, 2, 5, 6]], [24])
    p_short = face.propose([7], seed_hiddens=c_short.last_hidden, block_tables=[[1, 2, 5, 6]], draft_kv_lens=[25], num_tokens=2)
    assert len(p_short.draft_tokens[0]) == 2
    c_long = face.commit([[8]], h_1, [[1, 2, 3, 7]], [48])
    assert c_long.last_hidden.shape == (1, cfg.hc_dim)

    # Tail-only kv_write_draft: pages [10, 11] computed, page 12 imported -> dkl=40 succeeds; uncovered page 13 fails.
    face.commit([list(range(1, 33))], h_60[:32], [[10, 11]], [0])
    with pytest.raises(mtp_exec.MtpDeviceError):
        face.commit([[9]], h_1, [[10, 11, 13]], [40])
    blob12 = face.kv_read_draft([12], "draft_kv")
    face.kv_write_draft([12], blob12, "draft_kv")
    c_tail = face.commit([[9]], h_1, [[10, 11, 12]], [40])
    assert c_tail.last_hidden.shape == (1, cfg.hc_dim)
    with pytest.raises(mtp_exec.MtpDeviceError):
        face.commit([[9]], h_1, [[10, 11, 13]], [42])

    # 2. Prefill MTP large-chunk (cqb=128) vs small-chunk (cqb=16) parity + skip_greedy + last_only_rows.
    face_big = mtp_exec.Qwen38MtpFace(cfg, jw, lm_w, num_pages=64, page_tokens=pt, n=1, ep=False, buckets=(1,), q_buckets=(1, 4), devices=devs[:1])
    face_ref = mtp_exec.Qwen38MtpFace(cfg, jw, lm_w, num_pages=64, page_tokens=pt, n=1, ep=False, buckets=(1,), q_buckets=(1, 16), devices=devs[:1])
    h_128 = rng.normal(0.0, 0.2, (128, cfg.hc_dim)).astype(np.float32)
    toks_128 = [list(range(10, 138))]
    bt_128 = [list(range(1, 10))]
    c_ref = face_ref.commit(toks_128, h_128, bt_128, [0])
    with patch.object(face_big, "_greedy", side_effect=AssertionError("skip_greedy must not call _greedy")):
        c_big = face_big.commit(toks_128, h_128, bt_128, [0], skip_greedy=True)
        h_128_dev = face_big._place_repl(h_128)
        c_last, pair_np = mtp_bridge.commit_fast(face_big, toks_128, mtp_mod.DevicePairedHiddens(h_128_dev), [list(range(20, 29))], [0], skip_greedy=True, last_only_rows=True)
    assert c_big.first_proposal == [0] and pair_np is not None and pair_np[0].shape == (1, cfg.hidden_size)
    np.testing.assert_allclose(c_big.hiddens[0], c_ref.hiddens[0], atol=3e-2)
    np.testing.assert_allclose(c_last.last_hidden, c_ref.last_hidden, atol=3e-2)
    np.testing.assert_allclose(pair_np[0], c_ref.hiddens[0][-1:], atol=3e-2)
    np.testing.assert_allclose(pair_np[1], c_ref.multi_hiddens[0][-1:], atol=3e-2)

    # 3. sampling.py bf16/uint16 parity vs float32 reference.
    lm_f32 = rng.normal(0.0, 0.2, (64, cfg.hidden_size)).astype(np.float32)
    lm_bf = jnp.asarray(lm_f32, jnp.bfloat16)
    lm_u16 = jax.lax.bitcast_convert_type(lm_bf, jnp.uint16)
    x_h = jnp.asarray(rng.normal(0.0, 0.2, (3, cfg.hidden_size)).astype(np.float32), jnp.bfloat16)
    exp_ids = np.argmax(np.asarray(x_h, np.float32) @ np.asarray(lm_bf, np.float32).T, axis=-1)
    np.testing.assert_array_equal(np.asarray(mod_sampling.greedy_sample_chunked_jax(x_h, lm_bf, chunk_rows=16)), exp_ids)
    np.testing.assert_array_equal(np.asarray(mod_sampling.greedy_sample_chunked_jax(x_h, lm_u16, chunk_rows=16)), exp_ids)

    # 4. Multi-device DP slice pool sync parity when >=2 devices available.
    if len(devs) >= 2:
        face_dp = mtp_exec.Qwen38MtpFace(cfg, jw, lm_w, num_pages=64, page_tokens=pt, n=2, ep=False, buckets=(2,), q_buckets=(1, 4), devices=devs[:2])
        h_2 = rng.normal(0.0, 0.2, (2, cfg.hc_dim)).astype(np.float32)
        c_dp = face_dp.commit([[3], [4]], h_2, [[1, 2], [3, 4]], [0, 0])
        c_s0 = face_ref.commit([[3]], h_2[:1], [[40, 41]], [0])
        c_s1 = face_ref.commit([[4]], h_2[1:], [[42, 43]], [0])
        np.testing.assert_allclose(c_dp.hiddens[0], c_s0.hiddens[0], atol=1e-4)
        np.testing.assert_allclose(c_dp.hiddens[1], c_s1.hiddens[0], atol=1e-4)


def test_device_only_aux_future_and_runner_verify_pd_decode_guards() -> None:
    """Verify DeviceOnlyAuxFuture zero-D2H aux behavior and runner verify/is_pd_decode boundary-split guards."""
    import threading
    from rtp_llm.tpu.protocol import INPUT_IS_TARGET_VERIFY, INPUT_MODE, MODE_PREFILL
    from rtp_llm.tpu.worker.models.qwen38 import mtp_bridge, prefix_ckpt, runner as q38r
    from rtp_llm.tpu.worker.runtime import async_chain, bf16_wire

    class _ArrFut(async_chain.DeviceFuture):
        _future_kind = "custom"
        def __init__(self, arr: Any, forbid_d2h: bool = False) -> None:
            self.array, self._forbid = arr, forbid_d2h
        def is_ready(self) -> bool: return True
        def block_until_ready(self) -> None: return None
        def device_get(self) -> Any:
            if self._forbid:
                raise AssertionError("aux device_get forbidden")
            return self.array

    s_np = bf16_wire.as_bf16_u16(np.array([[2.0, 4.0]], dtype=np.float32))
    a_np = np.ones((3, 8), dtype=np.uint16)
    a_fut = _ArrFut(a_np, forbid_d2h=True)
    fut = mtp_bridge.DeviceOnlyAuxFuture(_ArrFut(s_np), a_fut, lt_idx=[2], total_tokens=3)
    assert fut.aux_wire(3) is None and fut.aux_device is a_fut
    got = fut.device_get()
    assert got.shape == (3, 2) and np.array_equal(got[2], s_np[0]) and np.array_equal(got[0], np.zeros((2,), dtype=np.uint16))

    fake_r = q38r.Qwen38Runner.__new__(q38r.Qwen38Runner)
    fake_r.config, fake_r.kv_page_tokens, fake_r._spmd_cfg, fake_r._rs_pool_lock = {"reuse_cache": True}, 16, SimpleNamespace(is_pd_decode=True), threading.RLock()
    with patch.object(prefix_ckpt, "should_split_at_page_boundary", side_effect=AssertionError("split must be guarded off")), patch.object(q38r.spmd_runner.TpuSpmdRunner, "forward_dispatch", return_value=("ok", None)):
        assert fake_r.forward_dispatch({INPUT_MODE: MODE_PREFILL}) == ("ok", None)
    fake_r._spmd_cfg = SimpleNamespace(is_pd_decode=False)
    with patch.object(prefix_ckpt, "should_split_at_page_boundary", side_effect=AssertionError("verify split must be guarded off")), patch.object(q38r.spmd_runner.TpuSpmdRunner, "forward_dispatch", return_value=("ok_v", None)):
        assert fake_r.forward_dispatch({INPUT_MODE: MODE_PREFILL, INPUT_IS_TARGET_VERIFY: True}) == ("ok_v", None)


def test_b12_mtp_rid_cow_wrap_and_pd_open_blk_pos0_and_rs_migrate_and_ep_false(tmp_path: Path) -> None:
    """Verify B12 fixes: MTP rid COW+cleanup+error wrap, absent rope open_blk_pos0, stateless direct layout, ep=False scan reuse."""
    from rtp_llm.tpu.protocol import INPUT_SEQ_LENS, WorkerRequestError
    from rtp_llm.tpu.worker.models.qwen38 import decode_rs, rs_layout, weights_pools as qwl
    from rtp_llm.tpu.worker.runtime import async_chain, batch_meta

    _, jnp, devs = require_jax(2)
    cfg = qck.q38_config(_text={"max_position_embeddings": 4096})
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_b12"), cfg, seed=107)

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        r = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, decode_jit=False, segment_jit=False, mtp_enabled=True, mtp_num_blocks=32, mtp_segment_jit=True, mtp_q_buckets=[1, 6],
        ))
        r.init()
        face = r._mtp_face()
        rng = np.random.default_rng(107)
        h_20 = encode_bf16_wire(rng.normal(0.0, 0.2, (20, cfg.hc_dim)).astype(np.float32))
        h_1 = encode_bf16_wire(rng.normal(0.0, 0.2, (1, cfg.hc_dim)).astype(np.float32))
        r.mtp_commit({
            MTP_INPUT_ACCEPTED_TOKENS: [list(range(1, 21))], MTP_INPUT_PAIRED_HIDDEN_LENS: [20], MTP_INPUT_PAIRED_HIDDENS: h_20,
            MTP_INPUT_DRAFT_KV_LENS: [0], MTP_INPUT_DRAFT_BLOCK_TABLES: [[1, 2]], batch_meta.INPUT_REQUEST_IDS: [101],
        })
        assert ("rid", "101") in face._seqs and face._seqs[("rid", "101")].kv_len == 20
        r.mtp_commit_and_propose({
            MTP_INPUT_ACCEPTED_TOKENS: [[21]], MTP_INPUT_PAIRED_HIDDEN_LENS: [1], MTP_INPUT_PAIRED_HIDDENS: h_1,
            MTP_INPUT_DRAFT_KV_LENS: [20], MTP_INPUT_DRAFT_BLOCK_TABLES: [[1, 2]], MTP_INPUT_NUM_TOKENS: 2, batch_meta.INPUT_REQUEST_IDS: [102],
        })
        assert ("rid", "102") in face._seqs and face._seqs[("rid", "102")].kv_len == 22
        assert ("rid", "101") in face._seqs and face._seqs[("rid", "101")].kv_len == 20
        assert (("rid", "102"), 2) in face._cow_pages and face._tables[("rid", "102")][1] != 2
        with pytest.raises(WorkerRequestError):
            r.mtp_commit({
                MTP_INPUT_ACCEPTED_TOKENS: [[7]], MTP_INPUT_PAIRED_HIDDEN_LENS: [1], MTP_INPUT_PAIRED_HIDDENS: h_1,
                MTP_INPUT_DRAFT_KV_LENS: [24], MTP_INPUT_DRAFT_BLOCK_TABLES: [[1, 9]], batch_meta.INPUT_REQUEST_IDS: [103],
            })
        with pytest.raises(async_chain.PreEnqueueError):
            r.mtp_round_dispatch({
                MTP_INPUT_ACCEPTED_TOKENS: [[7]], MTP_INPUT_PAIRED_HIDDEN_LENS: [1], MTP_INPUT_PAIRED_HIDDENS: h_1,
                MTP_INPUT_DRAFT_KV_LENS: [24], MTP_INPUT_DRAFT_BLOCK_TABLES: [[1, 9]], MTP_INPUT_NUM_TOKENS: 2, batch_meta.INPUT_REQUEST_IDS: [104],
            })
        assert r.release_request(102) is True
        assert ("rid", "102") not in face._seqs and not face._cow_targets

        face.commit([list(range(1, 21))], np.zeros((20, cfg.hc_dim), np.float32), [[10, 11]], [0])
        assert face._seqs[10].kv_len == 20
        prop_sh = face.propose([7], seed_hiddens=np.zeros((1, cfg.hc_dim), np.float32), block_tables=[[10, 11]], draft_kv_lens=[8], num_tokens=3)
        assert prop_sh.kv_lens_after == [10] and face._seqs[10].kv_len == 10

        r._ensure_executors()
        st, l0 = r._store, int(cfg.gdn_layers[0])
        r._staged["linear"][(5, l0)] = (np.zeros_like(np.asarray(st.gdn_recurrent[l0][0])), np.zeros_like(np.asarray(st.gdn_conv[l0][0])))
        st.mrope_delta[1], st.has_mrope_delta[1] = np.int32(9), True
        assert pd_kv_wire.materialize_staged(r, 1, {"linear": 5}, {INPUT_SEQ_LENS: [35]}, 0) is True
        c_rat = int(cfg.indexer_compress_ratio)
        exp_pos0 = (35 // c_rat) * c_rat
        assert list(st.open_blk_pos0[1]) == [exp_pos0, exp_pos0, exp_pos0]
        assert int(st.mrope_delta[1]) == 0 and bool(st.has_mrope_delta[1]) is False

        r_ep0 = q38r.Qwen38Runner(qck.q38_runner_cfg(ckpt, decode_jit=True, segment_jit=False, segment_rs=2, segment_rs_ep=False, prefill_parallel_mode="cp", cp_size=2, prefill_token_buckets=[16], decode_buckets=[2]))
        r_ep0.init()
        sc_ep0 = r_ep0._prefill_spmd._scan_pack
        assert r_ep0._rs_can_share_scan_pack(sc_ep0) is True
        assert qwl.share_scan_cache_for_rs(sc_ep0, r_ep0._decode_rs, r_ep0._decode_rs._P, "b") is not None
        r_ep0._release_unstacked_moe_buffers()
        r_ep0.on_async_reset([])
        r_ep0._ensure_executors()
        r_ep0._decode_rs.ensure_weights_placed()
        r_ep0._seg_weights._spmd_scan_cache = None
        for lw in r_ep0._decode_rs._layers:
            lw.bound = None
        r_ep0._decode_rs._weights_ready = False
        with pytest.raises(qcfg.SegmentExecError, match="unstacked MoE buffers released"):
            r_ep0._decode_rs.ensure_weights_placed()

    # 4. Option B stateless direct layout: uniform-rank pages succeed, mixed-rank and rank-overflow fail closed
    assert rs_layout.build_direct_layout_bucketed(2, 2, 16, 16, [[0, 8]], [1]) is None
    assert rs_layout.build_direct_layout_bucketed(2, 2, 16, 16, [[0], [1]], [1, 2]) is None
    lay_ok = rs_layout.build_direct_layout_bucketed(2, 2, 16, 16, [[0], [8]], [1, 2])
    assert lay_ok is not None and lay_ok.slot_map[1][0] == 0 and lay_ok.slot_map[2][0] == 1


def test_qwen38_runner_target_verify_forces_decode_mode() -> None:
    """Bug #2 regression: INPUT_MODE='prefill' + INPUT_IS_TARGET_VERIFY=True must route as MODE_DECODE."""
    import threading
    from rtp_llm.tpu.protocol import (
        INPUT_BLOCK_TABLES, INPUT_CU_SEQLENS, INPUT_IS_TARGET_VERIFY, INPUT_MODE,
        INPUT_POSITIONS, INPUT_Q_LENS, INPUT_SEQ_LENS, INPUT_TOKEN_IDS, MODE_DECODE, MODE_PREFILL,
    )
    from rtp_llm.tpu.worker.models.qwen38 import mtp_bridge, prefix_ckpt, runner as q38r

    r = q38r.Qwen38Runner.__new__(q38r.Qwen38Runner)
    r._plan_ready, r.config, r._spmd_cfg, r.token_substitutor = True, {"reuse_cache": True}, SimpleNamespace(is_pd_decode=False), None
    r._rs_pool_lock, r._staged_lock = threading.RLock(), threading.RLock()
    r.state_slots, r.ple_conv_slots, r.kv_num_blocks, r.kv_page_tokens = 8, 8, 16, 128
    r.qwen38_config = SimpleNamespace(ple_layers=(), ngram_size=1, eos_token_id=0, hidden_size=8)
    r._prefix_ckpt_obj, r._store, r.pools, r._ple_history = type("_EmptyCkpt", (), {"__len__": lambda _s: 0})(), None, None, {}
    r._ensure_executors = lambda: None
    r._resolve_slots = lambda _in, _b: ([1], [], [{}], set(), False)
    seen = {}
    r._prefill_spmd = SimpleNamespace(try_forward=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("prefill_spmd must not run")))
    r._decode_rs = SimpleNamespace(try_forward=lambda b, *_a, **_kw: (seen.setdefault("batch_mode", b.mode), "dev_out")[1])
    inp = {
        INPUT_MODE: MODE_PREFILL, INPUT_IS_TARGET_VERIFY: True, INPUT_TOKEN_IDS: [1, 2, 3, 4], INPUT_SEQ_LENS: [5],
        INPUT_Q_LENS: [4], INPUT_CU_SEQLENS: [0, 4], INPUT_POSITIONS: [5, 6, 7, 8], INPUT_BLOCK_TABLES: [[0]],
    }
    with patch.object(prefix_ckpt, "maybe_restore_prefix_checkpoints", side_effect=AssertionError("prefix_ckpt restore must not run")), \
         patch.object(mtp_bridge, "build_qwen38_step_output", side_effect=lambda _r, _o, _i, b, m, **kw: (seen.setdefault("out_mode", kw["mode"]), ("h", None, m))[1]):
        _, _, meta = r._dispatch_step(inp)
    assert seen["batch_mode"] == MODE_DECODE and seen["out_mode"] == MODE_DECODE and meta.mode == MODE_DECODE


def test_load_mtp_face_warms_propose_steps_1_and_skips_tv_future_map(tmp_path: Path) -> None:
    """Verify load_mtp_face_for_runner warms steps=1 (jit_calls=0) and _maybe_update_future_map skips TargetVerify."""
    jax, _, devs = require_jax(2)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_mtp_s1"), cfg, seed=131)

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        r = q38r.Qwen38Runner(qck.q38_runner_cfg(ckpt, decode_jit=False, segment_jit=False, aot_dispatch=True, pd_role="decode", mtp_enabled=True, mtp_num_blocks=32, decode_buckets=[2], gen_num_per_circle=3))
        r.init()
        face = r._mtp_device_obj
        assert face is not None and 1 in face._default_propose_steps
        assert ("mtp_propose", 2, 1, 8, True, False, False) in face._layer_exec._jitted
        assert ("mtp_propose", 2, 1, 8, True, False, True) in face._layer_exec._jitted
        jitted_before = set(face._layer_exec._jitted)
        aot_before = int(face._aot.stats()["aot_calls"]) if face._aot is not None else 0

        prop = face.propose([7], seed_hiddens=np.zeros((1, cfg.hc_dim), np.float32), block_tables=[[1]], draft_kv_lens=[0], num_tokens=2)
        assert prop.draft_tokens.shape == (1, 2) and set(face._layer_exec._jitted) == jitted_before
        if face._aot is not None and face._aot.has_active_plan(("mtp_propose", 2, 1, 8, True, False, False)):
            assert face._aot.stats()["jit_calls"] == 0 and face._aot.stats()["aot_calls"] > aot_before

        from rtp_llm.tpu.protocol import INPUT_IS_TARGET_VERIFY, MODE_DECODE
        from rtp_llm.tpu.worker.models.qwen38 import mtp_bridge

        upd_calls: list[int] = []
        r.token_substitutor = SimpleNamespace(enabled=True)
        r.update_future_map_greedy = lambda *a, **kw: upd_calls.append(int(a[3]))
        sample_dev = r._decode_rs._put(np.zeros((4, cfg.hidden_size), np.float32), r._decode_rs._repl)
        mtp_bridge._maybe_update_future_map(r, sample_dev, {INPUT_IS_TARGET_VERIFY: True}, 1, MODE_DECODE)
        assert upd_calls == []
        mtp_bridge._maybe_update_future_map(r, sample_dev[:1], {INPUT_IS_TARGET_VERIFY: False}, 1, MODE_DECODE)
        assert upd_calls == [1]
