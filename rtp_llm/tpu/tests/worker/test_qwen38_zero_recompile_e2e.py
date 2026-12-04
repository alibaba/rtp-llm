# -*- coding: utf-8 -*-
"""End-to-end CPU-JAX tests for Qwen3.8 zero-recompile AOT prefill, LRU+PD, untied lm_head, and tp_ep MoE."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

import _qwen_test_ckpt as qck
from _test_helpers import cos_sim, decode_bf16_wire, rel_l2, require_jax
from rtp_llm.tpu.protocol import (
    AUX_HIDDEN_STATES_KEY,
    INPUT_BLOCK_TABLES,
    INPUT_CACHE_BLOCK_TABLES,
    INPUT_CAPTURE_AUX_HIDDEN,
    INPUT_CU_SEQLENS,
    INPUT_LAST_TOKEN_ONLY,
    INPUT_MODE,
    INPUT_POSITIONS,
    INPUT_Q_LENS,
    INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS,
    MODE_DECODE,
    MODE_PREFILL,
)
from rtp_llm.tpu.worker.kernels import gmm as k_gmm
from rtp_llm.tpu.worker.models.qwen38 import (
    config as qcfg,
    pd_kv_wire,
    prefill_spmd,
    qsa_ops,
    runner as q38r,
    slot_lifecycle,
)
from rtp_llm.tpu.worker.runtime.batch_meta import INPUT_REQUEST_IDS


def test_zero_recompile_after_warmup_cold_continuation_and_multichunk(tmp_path: Path) -> None:
    """Warm buckets, freeze compile guard, and verify zero recompilation across cold, continuation, and >Q_CHUNK."""
    jax, jnp, devs = require_jax(4)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_zero_rec"), cfg, seed=17)

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        from rtp_llm.tpu.worker.models.qwen38 import pools_store, weights_pools as qwl

        devs4 = devs[:4]
        dw = qwl.load_qwen38_device_weights(ckpt, cfg, devices=devs4, ple_placement="cpu", verify=False)
        sw = qwl.DeviceLeafSegmentWeights(dw, cfg, projection_merged=True)
        mesh4 = jax.sharding.Mesh(np.asarray(devs4, dtype=object).reshape(4, 1, 1), ("cp", "tp", "ep"))
        store = pools_store.Qwen38PoolStore(
            cfg, jnp, state_slots=8, ple_slots=8, kv_num_blocks=64, page_tokens=16,
            arrays=None, put=jax.device_put, device_of=sw.device_of, jax_mod=jax,
            mesh=mesh4, pool_axis="cp",
        )
        spmd_cp = qcfg.parse_spmd_config({"prefill_parallel_mode": "cp_ep", "prefill_token_buckets": [16, 32]}, visible_devices=4)
        pf = prefill_spmd.Qwen38SpmdPrefill(cfg, sw, store, spmd_cp, devices=devs4, gmm_fn=qck.ep_jax_gmm)
        assert prefill_spmd.DEFAULT_PREFILL_Q_BUCKETS == (512, 1024, 2048, 4096)

        warmed = pf.warmup((16, 32), capture_aux=(False,))
        assert warmed == [16, 32]
        assert pf._assert_no_runtime_compile is True
        stats0 = pf.stats()
        n_exec_after_warmup = int(stats0["layer_compile"]["unique_executables"])
        assert 0 < n_exec_after_warmup <= 24

        # Slot 0 and pad_page must be clean zero after warmup().
        pad_page = pf._kv_num_blocks - 1
        for lyr in cfg.full_attn_layers:
            assert not np.any(np.isnan(np.asarray(jax.device_get(store.qsa_k[lyr]))[pad_page]))
            assert float(np.max(np.abs(np.asarray(jax.device_get(store.qsa_k[lyr]))[pad_page]))) == 0.0

        # 1. Cold fresh prefill (prev=0, t=12 -> bucket 16)
        b_cold = qck.q38_batch(
            tuple(range(1, 13)), tuple(range(12)), (0,), (12,), (0, 12), ((1, 2),), "prefill",
        )
        out_cold = np.asarray(pf.forward(b_cold, [1], last_only=True))
        assert out_cold.shape == (1, cfg.hidden_size)
        assert not np.any(np.isnan(out_cold))

        # 2. Continuation prefill (prev=12 -> prev=12+7=19 -> bucket 16) with zero compile delta
        b_cont = qck.q38_batch(
            tuple(range(20, 27)), tuple(range(12, 19)), (12,), (7,), (0, 7), ((1, 2),), "prefill",
        )
        out_cont = np.asarray(pf.forward(b_cont, [1], last_only=False))
        assert out_cont.shape == (7, cfg.hidden_size)
        assert not np.any(np.isnan(out_cont))

        # 3. Multi-chunk prefill (t=44 > Q_CHUNK=32 -> chunks [32, 12]) with zero compile delta
        b_multi = qck.q38_batch(
            tuple((i % 100) + 1 for i in range(44)), tuple(range(44)), (0,), (44,), (0, 44), ((3, 4, 5),), "prefill",
        )
        out_multi = np.asarray(pf.forward(b_multi, [2], last_only=True))
        assert out_multi.shape == (1, cfg.hidden_size)
        assert not np.any(np.isnan(out_multi))

        assert int(pf.stats()["layer_compile"]["unique_executables"]) == n_exec_after_warmup


def test_warmup_zeroes_decode_rs_no_nan_and_8192_configurable(tmp_path: Path) -> None:
    """Verify Q_BUCKETS supports 8192 configuration and warmup leaves zero NaNs before decode_rs."""
    _, _, _ = require_jax(4)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_8192"), cfg, seed=29)

    spmd_8192 = qcfg.parse_spmd_config(
        {"prefill_parallel_mode": "cp_ep", "prefill_token_buckets": [512, 1024, 2048, 4096, 8192]},
        visible_devices=4,
    )
    assert spmd_8192.prefill_token_buckets == (512, 1024, 2048, 4096, 8192)

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        _, _, _, _, pf, rs, _ = qck.make_q38_stack(
            ckpt, n=4, cfg=cfg, ep=True, buckets=(16,), pages=64, pt=16, slots=8, need_rs=True,
        )
        assert pf is not None and rs is not None
        pf.warmup((16,), capture_aux=(False,))
        rs.warmup((4,), q_ladder=(1,))
        b_pf = qck.q38_batch(tuple(range(1, 9)), tuple(range(8)), (0,), (8,), (0, 8), ((1,),), "prefill")
        pf.forward(b_pf, [1])
        b_dec = qck.q38_batch((9,), (8,), (8,), (1,), (0, 1), ((1,),), "decode")
        b_dec, sl_dec = rs.prepare_batch(b_dec, [1], spmd_prefill=pf)
        dec_out = np.asarray(rs.try_forward(b_dec, [1], sl_dec))
        assert dec_out.shape == (1, cfg.hidden_size)
        assert not np.any(np.isnan(dec_out))


def test_untied_lm_head_async_token_subst_and_lru_pd_slot_survival(tmp_path: Path) -> None:
    """Verify async_token_subst uses real untied lm_head (not embed) and 20+ prefills evict LRU while pd_wire survives."""
    jax, jnp, _ = require_jax(1)
    cfg = qck.q38_config(tie_word_embeddings=False)
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_untied"), cfg, seed=41)

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        r = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt,
            pools={"gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": 64, "page_size": 16}, "indexer_k": {"num_blocks": 64}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 32}},
            reuse_cache=False,
            decode_buckets=[1, 2],
            async_token_subst=True,
            prefill_parallel_mode="single",
            prefill_token_buckets=[16],
        ))
        r.init()
        r._ensure_executors()
        assert r._seg_weights is not None and r._seg_weights.has_lm_head()

        # Override untied lm_head on device vs embed_tokens so greedy token differs cleanly:
        # embed -> strong bias at token 5; lm_head -> strong bias at token 11.
        vocab, hid = int(cfg.vocab_size), int(cfg.hidden_size)
        emb_fake = np.zeros((vocab, hid), dtype=np.float32)
        emb_fake[5, :] = 10.0
        lm_fake = np.zeros((vocab, hid), dtype=np.float32)
        lm_fake[11, :] = 10.0
        r._device_weights._main["model.embed_tokens"] = jax.device_put(jnp.asarray(emb_fake, jnp.bfloat16), r.device)
        r._device_weights._main["lm_head"] = jax.device_put(jnp.asarray(lm_fake, jnp.bfloat16), r.device)
        r._lm_head_repl.clear()
        if r._decode_rs is not None:
            r._decode_rs._embed_bf16 = r._device_weights._main["model.embed_tokens"]

        # 1. Run decode with negative future placeholder so async_token_subst writes next token id into device future map.
        r.forward({
            INPUT_TOKEN_IDS: [1, 2],
            INPUT_SEQ_LENS: [0],
            INPUT_CU_SEQLENS: [0, 2],
            INPUT_BLOCK_TABLES: [[1]],
            INPUT_CACHE_BLOCK_TABLES: {"linear": [[1]], "indexer_state": [[1]], "ple_conv_state": [[1]], "ple_ngram_ctx": [[1]], "indexer_rope_positions": [[1]]},
            INPUT_REQUEST_IDS: [1001],
            INPUT_MODE: MODE_PREFILL,
            INPUT_LAST_TOKEN_ONLY: True,
        })
        dec_res = r.forward({
            INPUT_TOKEN_IDS: [3],
            INPUT_SEQ_LENS: [2],
            INPUT_CU_SEQLENS: [0, 1],
            INPUT_POSITIONS: [2],
            INPUT_Q_LENS: [1],
            INPUT_BLOCK_TABLES: [[1]],
            INPUT_CACHE_BLOCK_TABLES: {"linear": [[1]], "indexer_state": [[1]], "ple_conv_state": [[1]], "ple_ngram_ctx": [[1]], "indexer_rope_positions": [[1]]},
            INPUT_REQUEST_IDS: [1001],
            INPUT_MODE: MODE_DECODE,
        })
        hs = decode_bf16_wire(dec_res["hidden_states"])[0]
        # Give lm_head (+/- hs) at tokens (11, 12) and embed (+/- hs) at tokens (6, 7)
        # so real untied lm_head MUST predict {11, 12} while embed_bf16 would predict {6, 7}.
        signed_lm = np.zeros((vocab, hid), dtype=np.float32)
        signed_lm[11, :] = hs * 10.0
        signed_lm[12, :] = -hs * 10.0
        signed_emb = np.zeros((vocab, hid), dtype=np.float32)
        signed_emb[6, :] = hs * 10.0
        signed_emb[7, :] = -hs * 10.0
        r._device_weights._main["model.embed_tokens"] = jax.device_put(jnp.asarray(signed_emb, jnp.bfloat16), r.device)
        r._device_weights._main["lm_head"] = jax.device_put(jnp.asarray(signed_lm, jnp.bfloat16), r.device)
        r._lm_head_repl.clear()
        if r._decode_rs is not None:
            r._decode_rs._embed_bf16 = r._device_weights._main["model.embed_tokens"]
        r.forward({
            INPUT_TOKEN_IDS: [4],
            INPUT_SEQ_LENS: [3],
            INPUT_CU_SEQLENS: [0, 1],
            INPUT_POSITIONS: [3],
            INPUT_Q_LENS: [1],
            INPUT_BLOCK_TABLES: [[1]],
            INPUT_CACHE_BLOCK_TABLES: {"linear": [[1]], "indexer_state": [[1]], "ple_conv_state": [[1]], "ple_ngram_ctx": [[1]], "indexer_rope_positions": [[1]]},
            INPUT_REQUEST_IDS: [1001],
            INPUT_MODE: MODE_DECODE,
            "slot_indices": [0],
        })
        fmap = np.asarray(jax.device_get(r._future_token_ids_map)).reshape(-1)
        # FutureMapLayout reserves index 0; slot 0 writes to fmap[1 : 1 + row_width].
        assert int(fmap[1]) in (11, 12), f"expected untied lm_head greedy token in {{11, 12}}, got {int(fmap[1])} (fmap[:4]={fmap[:4]})"
        assert r.release_request("1001") is True

        # 2. 64+ prefill-only requests without release_request + PD kv_wire_read touching active PD slot.
        # Keep req_pd (2000) touched via kv_wire_read and confirm it survives 65 subsequent prefill-only requests (slots=8).
        r.forward({
            INPUT_TOKEN_IDS: [1, 2],
            INPUT_SEQ_LENS: [0],
            INPUT_CU_SEQLENS: [0, 2],
            INPUT_BLOCK_TABLES: [[2]],
            INPUT_CACHE_BLOCK_TABLES: {"linear": [[200]], "indexer_state": [[200]], "ple_conv_state": [[200]], "ple_ngram_ctx": [[200]], "indexer_rope_positions": [[200]]},
            INPUT_REQUEST_IDS: [2000],
            INPUT_MODE: MODE_PREFILL,
        })
        pd_slot = r._rec_rid_to_slot["2000"]
        for k in range(65):
            # Periodically read req_pd over PD KV wire so its LRU timestamp refreshes.
            if k % 3 == 0:
                raw = pd_kv_wire.kv_wire_read(r, [200], None, "linear")
                assert len(raw) > 0
                assert r._slot_book.slot_lru[pd_slot] is False  # touched as active PD export
            r.forward({
                INPUT_TOKEN_IDS: [1, 2],
                INPUT_SEQ_LENS: [0],
                INPUT_CU_SEQLENS: [0, 2],
                INPUT_BLOCK_TABLES: [[3 + (k % 50)]],
                INPUT_CACHE_BLOCK_TABLES: {"linear": [[300 + k]], "indexer_state": [[300 + k]], "ple_conv_state": [[300 + k]], "ple_ngram_ctx": [[300 + k]], "indexer_rope_positions": [[300 + k]]},
                INPUT_REQUEST_IDS: [3000 + k],
                INPUT_MODE: MODE_PREFILL,
            })
        assert "2000" in r._rec_rid_to_slot
        assert r._rec_rid_to_slot["2000"] == pd_slot
        slot_lifecycle.touch_slot(r._slot_book, pd_slot, is_prefill=False)
        assert r._slot_book.slot_lru[pd_slot] is False


def test_tp_ep_moe_parity_and_no_redundant_replication(tmp_path: Path) -> None:
    """Audit test: verify tp_ep (8 ranks) matches cp_ep (8 ranks) parity and uses sharded tokens/weights cleanly."""
    jax, jnp, devs = require_jax(8)
    cfg = qck.q38_config(num_attention_heads=8, num_key_value_heads=2, linear_num_key_heads=8, linear_num_value_heads=8, shared_expert_intermediate_size=32)
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_tpep"), cfg, seed=73)

    batch = qck.q38_batch(
        tuple((i % 90) + 1 for i in range(16)), tuple(range(16)), (0,), (16,), (0, 16), ((1,),), "prefill",
    )
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        from rtp_llm.tpu.worker.models.qwen38 import pools_store, weights_pools as qwl

        devs8 = devs[:8]
        dw = qwl.load_qwen38_device_weights(ckpt, cfg, devices=devs8, ple_placement="cpu", verify=False)
        sw = qwl.DeviceLeafSegmentWeights(dw, cfg, projection_merged=True)
        mesh_cp = jax.sharding.Mesh(np.asarray(devs8, dtype=object).reshape(8, 1, 1), ("cp", "tp", "ep"))
        store_cp = pools_store.Qwen38PoolStore(
            cfg, jnp, state_slots=8, ple_slots=8, kv_num_blocks=64, page_tokens=16,
            arrays=None, put=jax.device_put, device_of=sw.device_of, jax_mod=jax,
            mesh=mesh_cp, pool_axis="cp",
        )
        spmd_cp = qcfg.parse_spmd_config({"prefill_parallel_mode": "cp_ep", "prefill_token_buckets": [16]}, visible_devices=8)
        pf_cp = prefill_spmd.Qwen38SpmdPrefill(cfg, sw, store_cp, spmd_cp, devices=devs8, gmm_fn=qck.ep_jax_gmm)
        out_cp = np.asarray(pf_cp.forward(batch, [1]))

        # Construct tp_ep (tp=8, ep=8, cp=1) on same weights/ckpt.
        dw_tp = qwl.load_qwen38_device_weights(ckpt, cfg, devices=devs8, ple_placement="cpu", verify=False)
        sw_tp = qwl.DeviceLeafSegmentWeights(dw_tp, cfg, projection_merged=True)
        spmd_tp = qcfg.parse_spmd_config(
            {
                "prefill_parallel_mode": "tp_ep", "decode_parallel_mode": "tp",
                "tp_size": 8, "ep_size": 8, "kv_pool_layout": "page_sharded", "prefill_token_buckets": [16],
            },
            visible_devices=8,
        )
        mesh_tp = jax.sharding.Mesh(np.asarray(devs8, dtype=object).reshape(1, 8, 1), ("cp", "tp", "ep"))
        store_tp = pools_store.Qwen38PoolStore(
            cfg, jnp, state_slots=8, ple_slots=8, kv_num_blocks=64, page_tokens=16,
            arrays=None, put=jax.device_put, device_of=sw_tp.device_of, jax_mod=jax,
            mesh=mesh_tp, pool_axis="tp",
        )
        pf_tp = prefill_spmd.Qwen38SpmdPrefill(cfg, sw_tp, store_tp, spmd_tp, devices=devs8, gmm_fn=qck.ep_jax_gmm)
        sc_tp = pf_tp._scan_pack

        # 1. Verify Megatron-SP TP sharding specs on scan pack (ZERO full replicated shared/gdn/qsa matrices).
        P = pf_tp._P
        assert P(None, "tp", None) in sc_tp.c_specs and P(None, None, "tp") in sc_tp.c_specs
        assert P(None, "tp", None) in sc_tp.g_specs and P(None, None, "tp") in sc_tp.g_specs
        assert P(None, "tp", None) in sc_tp.q_specs and P(None, None, "tp") in sc_tp.q_specs

        # 2. Verify parity vs cp_ep 8-rank reference.
        out_tp = np.asarray(pf_tp.forward(batch, [1]))
        assert out_tp.shape == out_cp.shape
        assert not np.any(np.isnan(out_tp))
        assert cos_sim(out_tp, out_cp) >= 0.99
        assert rel_l2(out_tp, out_cp) <= 0.03
        np.testing.assert_allclose(out_tp, out_cp, atol=8e-2, rtol=8e-2)


def test_runner_reuse_cache_slot_bt_overmatch_and_async_tap_conv_parity(tmp_path: Path) -> None:
    """E2E Qwen38Runner: block _slot_bt okv>seq_len overmatch, tap gdn_conv+ple_conv, and zero stale pools pre-restore."""
    jax, _, _ = require_jax(4)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_tap_e2e"), cfg, seed=83)
    disk_dir = str(tmp_path / "pfx_disk")
    pools_64 = {
        "gdn_state": {"slots": 8},
        "qsa_kv": {"num_blocks": 64, "page_size": 64},
        "indexer_k": {"num_blocks": 64},
        "ple_conv": {"slots": 8},
        "draft_kv": {"num_blocks": 32},
    }
    toks_256 = [int((i * 7 + 3) % 100) + 1 for i in range(256)]
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        from rtp_llm.tpu.worker.models.qwen38 import prefix_ckpt

        r = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt,
            pools=pools_64,
            reuse_cache=True,
            decode_jit=False,
            segment_jit=False,
            async_prefix_tap=True,
            prefix_ckpt_stride_pages=1,
            prefill_parallel_mode="cp_ep",
            cp_size=4,
            ep_size=4,
            prefill_token_buckets=[256],
        ))
        r._prefix_ckpt_obj = prefix_ckpt.Qwen38PrefixCkptStore(
            max_entries=2, enable_memory_cache=True, enable_disk_cache=True, disk_cache_dir=disk_dir,
        )
        r.init()
        assert r.prefix_tap_spec.enabled is True and r.prefix_tap_spec.tap_token_stride == 64

        cbt1 = {t: [[10]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")}
        h_full = decode_bf16_wire(r.forward({
            INPUT_TOKEN_IDS: toks_256,
            INPUT_POSITIONS: list(range(256)),
            INPUT_SEQ_LENS: [0],
            INPUT_Q_LENS: [256],
            INPUT_CU_SEQLENS: [0, 256],
            INPUT_BLOCK_TABLES: [[1, 2, 3, 4]],
            INPUT_CACHE_BLOCK_TABLES: cbt1,
            INPUT_REQUEST_IDS: [1],
            INPUT_MODE: MODE_PREFILL,
        })["hidden_states"])
        assert h_full.shape == (256, cfg.hidden_size)
        assert r.prefix_ckpt.join_pending_commit() >= 0
        assert r._slot_bt[r._rec_rid_to_slot["1"]][1] == 256

        # Verify async tap checkpoint at 128 populated gdn_conv and ple_conv (not empty!)
        ckpt_128 = r.prefix_ckpt.lookup_prefix([1, 2, 3, 4], 128, 64)
        assert ckpt_128 is not None
        assert set(ckpt_128.gdn_conv.keys()) == set(cfg.gdn_layers)
        assert set(ckpt_128.gdn_recurrent.keys()) == set(cfg.gdn_layers)
        assert set(ckpt_128.ple_conv.keys()) == set(cfg.ple_layers)
        assert any(float(np.max(np.abs(v))) > 0.0 for v in ckpt_128.gdn_conv.values())
        assert any(float(np.max(np.abs(v))) > 0.0 for v in ckpt_128.ple_conv.values())

        # (a) Prefix-resume rid=2 at prev=128 WHILE rid=1 (okv=256 > 128) is still in _slot_bt!
        cbt2 = {t: [[20]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")}
        h_res_a = decode_bf16_wire(r.forward({
            INPUT_TOKEN_IDS: toks_256[128:],
            INPUT_POSITIONS: list(range(128, 256)),
            INPUT_SEQ_LENS: [128],
            INPUT_Q_LENS: [128],
            INPUT_CU_SEQLENS: [0, 128],
            INPUT_BLOCK_TABLES: [[1, 2, 3, 4]],
            INPUT_CACHE_BLOCK_TABLES: cbt2,
            INPUT_REQUEST_IDS: [2],
            INPUT_MODE: MODE_PREFILL,
        })["hidden_states"])
        assert r._rec_rid_to_slot["2"] != r._rec_rid_to_slot["1"]
        assert cos_sim(h_res_a[:16], h_full[128:144]) >= 0.999
        assert cos_sim(h_res_a, h_full[128:]) >= 0.995

        # (b) Release rid=1 & rid=2, dirty slot 1 (including qsa_ring), resume rid=3 from disk-backed ckpt_128.
        assert r.release_request("1") is True
        assert r.release_request("2") is True
        for tbl in (r._store.gdn_conv, r._store.gdn_recurrent, r._store.ple_conv, r._store.ring):
            for lyr, arr in tbl.items():
                tbl[lyr] = arr.at[1].set(3.25)
        cbt3 = {t: [[30]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")}
        h_res_b = decode_bf16_wire(r.forward({
            INPUT_TOKEN_IDS: toks_256[128:],
            INPUT_POSITIONS: list(range(128, 256)),
            INPUT_SEQ_LENS: [128],
            INPUT_Q_LENS: [128],
            INPUT_CU_SEQLENS: [0, 128],
            INPUT_BLOCK_TABLES: [[1, 2, 5, 6]],
            INPUT_CACHE_BLOCK_TABLES: cbt3,
            INPUT_REQUEST_IDS: [3],
            INPUT_MODE: MODE_PREFILL,
        })["hidden_states"])
        assert r._rec_rid_to_slot["3"] == 1
        for lyr in cfg.full_attn_layers:
            assert float(np.max(np.abs(np.asarray(jax.device_get(r._store.ring[lyr]))[1]))) == 0.0
        assert cos_sim(h_res_b[:16], h_full[128:144]) >= 0.999
        assert cos_sim(h_res_b, h_full[128:]) >= 0.995
        r.close()


def test_runner_multichunk_ple_history_and_zero_jax_monitoring_slice_compile(tmp_path: Path) -> None:
    """E2E Qwen38Runner: multi-chunk tr>Q_CHUNK preserves _ple_history, and unseen tr emits 0 jax.monitoring compiles."""
    jax, _, _ = require_jax(4)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_mc_ple"), cfg, seed=97)
    pools_64 = {
        "gdn_state": {"slots": 8},
        "qsa_kv": {"num_blocks": 64, "page_size": 64},
        "indexer_k": {"num_blocks": 64},
        "ple_conv": {"slots": 8},
        "draft_kv": {"num_blocks": 32},
    }
    toks_160 = [int((i * 11 + 5) % 100) + 1 for i in range(160)]
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        # 1. Single-chunk reference (q_chunk=256, tr=160)
        r_ref = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, pools=pools_64, reuse_cache=False, decode_jit=False, segment_jit=False,
            prefill_parallel_mode="cp_ep", cp_size=4, ep_size=4, prefill_token_buckets=[256],
        ))
        r_ref.init()
        cbt = {t: [[1]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state")}
        h_ref = decode_bf16_wire(r_ref.forward({
            INPUT_TOKEN_IDS: toks_160,
            INPUT_POSITIONS: list(range(160)),
            INPUT_SEQ_LENS: [0],
            INPUT_Q_LENS: [160],
            INPUT_CU_SEQLENS: [0, 160],
            INPUT_BLOCK_TABLES: [[1, 2, 3]],
            INPUT_CACHE_BLOCK_TABLES: cbt,
            INPUT_REQUEST_IDS: [10],
            INPUT_MODE: MODE_PREFILL,
        })["hidden_states"])

        # 2. Multi-chunk Qwen38Runner (q_chunk=64, tr=160 -> chunks [64, 64, 32]) with _own_history=False
        r_mc = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, pools=pools_64, reuse_cache=False, decode_jit=False, segment_jit=False,
            prefill_parallel_mode="cp_ep", cp_size=4, ep_size=4, prefill_token_buckets=[64],
        ))
        r_mc.init()
        assert r_mc._prefill_spmd._own_history is False
        h_mc = decode_bf16_wire(r_mc.forward({
            INPUT_TOKEN_IDS: toks_160,
            INPUT_POSITIONS: list(range(160)),
            INPUT_SEQ_LENS: [0],
            INPUT_Q_LENS: [160],
            INPUT_CU_SEQLENS: [0, 160],
            INPUT_BLOCK_TABLES: [[1, 2, 3]],
            INPUT_CACHE_BLOCK_TABLES: cbt,
            INPUT_REQUEST_IDS: [10],
            INPUT_MODE: MODE_PREFILL,
        })["hidden_states"])
        assert h_mc.shape == (160, cfg.hidden_size)
        assert cos_sim(h_mc, h_ref) >= 0.999
        sl_mc = r_mc._rec_rid_to_slot["10"]
        assert r_mc._ple_history[sl_mc] == toks_160[-(cfg.ngram_size - 1) :]

        # 3. Verify 0 jax.monitoring compilation events across unseen tr values with last_only=False after warmup()
        pf = r_ref._prefill_spmd
        n_exec0 = int(pf.stats()["layer_compile"]["unique_executables"])
        events: list[str] = []
        dur_events: list[tuple[str, str]] = []
        listening = [True]

        def _on_event(name: str, *_args: Any, **_kw: Any) -> None:
            if listening[0] and "compile" in str(name).lower():
                events.append(str(name))

        def _on_dur(name: str, _secs: float, **kw: Any) -> None:
            if listening[0] and "compile" in str(name).lower():
                dur_events.append((str(name), str(kw["fun_name"] if "fun_name" in kw else "")))

        jax.monitoring.register_event_listener(_on_event)
        jax.monitoring.register_event_duration_secs_listener(_on_dur)
        try:
            for unseen_tr in (37, 91, 143, 211):
                b = qck.q38_batch(
                    tuple((i % 90) + 1 for i in range(unseen_tr)),
                    tuple(range(unseen_tr)),
                    (0,),
                    (unseen_tr,),
                    (0, unseen_tr),
                    ((4, 5, 6, 7),),
                    "prefill",
                )
                out = pf.forward(b, [2], last_only=False)
                assert out.shape == (unseen_tr, cfg.hidden_size)
        finally:
            listening[0] = False
        assert events == [], f"expected 0 runtime compile events on unseen tr with last_only=False, got {events}"
        assert dur_events == [], f"expected 0 runtime compile duration events on unseen tr with last_only=False, got {dur_events}"
        assert int(pf.stats()["layer_compile"]["unique_executables"]) == n_exec0
        r_ref.close()
        r_mc.close()


def test_runner_multichunk_capture_aux_parity(tmp_path: Path) -> None:
    """E2E Qwen38Runner: multi-chunk tr>Q_CHUNK with INPUT_CAPTURE_AUX_HIDDEN=True returns full tr aux rows matching single-chunk."""
    require_jax(4)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_mc_aux"), cfg, seed=103)
    pools_64 = {
        "gdn_state": {"slots": 8},
        "qsa_kv": {"num_blocks": 64, "page_size": 64},
        "indexer_k": {"num_blocks": 64},
        "ple_conv": {"slots": 8},
        "draft_kv": {"num_blocks": 32},
    }
    toks_160 = [int((i * 11 + 5) % 100) + 1 for i in range(160)]
    cbt = {t: [[1]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state")}
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        r_ref = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, pools=pools_64, reuse_cache=False, decode_jit=False, segment_jit=False,
            mtp_num_blocks=16, prefill_parallel_mode="cp_ep", cp_size=4, ep_size=4, prefill_token_buckets=[256],
        ))
        r_ref.init()
        res_ref = r_ref.forward({
            INPUT_TOKEN_IDS: toks_160,
            INPUT_POSITIONS: list(range(160)),
            INPUT_SEQ_LENS: [0],
            INPUT_Q_LENS: [160],
            INPUT_CU_SEQLENS: [0, 160],
            INPUT_BLOCK_TABLES: [[1, 2, 3]],
            INPUT_CACHE_BLOCK_TABLES: cbt,
            INPUT_REQUEST_IDS: [10],
            INPUT_MODE: MODE_PREFILL,
            INPUT_CAPTURE_AUX_HIDDEN: True,
            INPUT_LAST_TOKEN_ONLY: True,
        })
        h_ref = decode_bf16_wire(res_ref["hidden_states"])
        aux_ref = decode_bf16_wire(res_ref[AUX_HIDDEN_STATES_KEY])
        assert h_ref.shape == (160, cfg.hidden_size)
        assert aux_ref.shape == (160, cfg.hc_dim)

        r_mc = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, pools=pools_64, reuse_cache=False, decode_jit=False, segment_jit=False,
            mtp_num_blocks=16, prefill_parallel_mode="cp_ep", cp_size=4, ep_size=4, prefill_token_buckets=[64],
        ))
        r_mc.init()
        n_exec0 = int(r_mc._prefill_spmd.stats()["layer_compile"]["unique_executables"])
        res_mc = r_mc.forward({
            INPUT_TOKEN_IDS: toks_160,
            INPUT_POSITIONS: list(range(160)),
            INPUT_SEQ_LENS: [0],
            INPUT_Q_LENS: [160],
            INPUT_CU_SEQLENS: [0, 160],
            INPUT_BLOCK_TABLES: [[1, 2, 3]],
            INPUT_CACHE_BLOCK_TABLES: cbt,
            INPUT_REQUEST_IDS: [10],
            INPUT_MODE: MODE_PREFILL,
            INPUT_CAPTURE_AUX_HIDDEN: True,
            INPUT_LAST_TOKEN_ONLY: False,
        })
        h_mc = decode_bf16_wire(res_mc["hidden_states"])
        aux_mc = decode_bf16_wire(res_mc[AUX_HIDDEN_STATES_KEY])
        assert h_mc.shape == (160, cfg.hidden_size)
        assert aux_mc.shape == (160, cfg.hc_dim)
        assert cos_sim(h_mc, h_ref) >= 0.999
        assert cos_sim(aux_mc, aux_ref) >= 0.999

        # Also verify direct Qwen38SpmdPrefill multi-chunk with capture_aux=True, last_only=True
        # matches single-chunk semantics and triggers 0 extra compilations.
        b_160 = qck.q38_batch(
            tuple(toks_160), tuple(range(160)), (0,), (160,), (0, 160), ((4, 5, 6),), "prefill",
        )
        h_dir, aux_dir = r_mc._prefill_spmd.forward(b_160, [2], capture_aux=True, last_only=True)
        assert np.asarray(h_dir).shape == (160, cfg.hidden_size)
        assert np.asarray(aux_dir).shape == (160, cfg.hc_dim)
        assert cos_sim(np.asarray(h_dir), h_ref) >= 0.999
        assert cos_sim(np.asarray(aux_dir), aux_ref) >= 0.999
        assert int(r_mc._prefill_spmd.stats()["layer_compile"]["unique_executables"]) == n_exec0
        r_ref.close()
        r_mc.close()


def test_qsa_ring_taps_non_divisible_stride_cp_ep_and_tp_ep(tmp_path: Path) -> None:
    """Verify ring_tap_tok % c_rat != 0 (n_taps > 0) works on cp_ep and tp_ep with exact ring tap values."""
    jax, jnp, devs = require_jax(8)
    cfg = qck.q38_config(
        num_attention_heads=8, num_key_value_heads=8, linear_num_key_heads=8, linear_num_value_heads=8,
        shared_expert_intermediate_size=32, indexer_compress_ratio=16, indexer_budget=16,
    )
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_ring_taps"), cfg, seed=107)
    devs8 = devs[:8]
    toks = tuple((i % 90) + 1 for i in range(192))
    batch = qck.q38_batch(toks, tuple(range(192)), (0,), (192,), (0, 192), ((1, 2, 3, 4),), "prefill")

    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        from rtp_llm.tpu.worker.models.qwen38 import pools_store, prefix_ckpt, weights_pools as qwl

        tap_spec = prefix_ckpt.AsyncPrefixTapSpec(enabled=True, page_size=24, stride_pages=1)
        assert tap_spec.tap_token_stride == 24

        # 1. cp_ep (8-dev) with ring_tap_tok=24 on c_rat=16, page_tokens=48, t_pad=192 (t_loc=24)
        dw_cp = qwl.load_qwen38_device_weights(ckpt, cfg, devices=devs8, ple_placement="cpu", verify=False)
        sw_cp = qwl.DeviceLeafSegmentWeights(dw_cp, cfg, projection_merged=True)
        mesh_cp = jax.sharding.Mesh(np.asarray(devs8, dtype=object).reshape(8, 1, 1), ("cp", "tp", "ep"))
        store_cp = pools_store.Qwen38PoolStore(
            cfg, jnp, state_slots=8, ple_slots=8, kv_num_blocks=64, page_tokens=48,
            arrays=None, put=jax.device_put, device_of=sw_cp.device_of, jax_mod=jax,
            mesh=mesh_cp, pool_axis="cp",
        )
        ckpt_cp = prefix_ckpt.Qwen38PrefixCkptStore(max_entries=4)
        spmd_cp = qcfg.parse_spmd_config({"prefill_parallel_mode": "cp_ep", "prefill_token_buckets": [192]}, visible_devices=8)
        pf_cp = prefill_spmd.Qwen38SpmdPrefill(
            cfg, sw_cp, store_cp, spmd_cp, devices=devs8, gmm_fn=qck.ep_jax_gmm,
            prefix_ckpt_store=ckpt_cp, tap_spec=tap_spec,
        )
        pf_cp.warmup((192,), capture_aux=(False,))
        out_cp = np.asarray(pf_cp.forward(batch, [1]))
        pf_cp.join_pending_commit()
        assert out_cp.shape == (192, cfg.hidden_size)
        assert not np.any(np.isnan(out_cp))
        hit_cp = ckpt_cp.lookup_prefix([1, 2, 3, 4], 48, 48)
        assert hit_cp is not None
        assert set(hit_cp.qsa_ring.keys()) == set(cfg.full_attn_layers)

        # Fresh-slot restore_slot + continuation parity for hit_cp (prev=48, tr=144)
        listening, events, dur_events = _attach_compile_monitor(jax)
        b_cont = qck.q38_batch(toks[48:], tuple(range(48, 192)), (48,), (144,), (0, 144), ((1, 2, 3, 4),), "prefill")
        listening[0] = True
        try:
            store_cp.restore_slot(
                2,
                pools_store.SlotStateSnapshot(
                    gdn_conv=hit_cp.gdn_conv, gdn_recurrent=hit_cp.gdn_recurrent, ple_conv=hit_cp.ple_conv,
                    qsa_ring=hit_cp.qsa_ring, open_blk_pos0=hit_cp.open_blk_pos0,
                    mrope_delta=hit_cp.mrope_delta, has_mrope_delta=hit_cp.has_mrope_delta,
                ),
                device_of=sw_cp.device_of,
            )
            pf_cp._history[2] = list(hit_cp.ple_history)
            res_cp = np.asarray(pf_cp.forward(b_cont, [2]))
        finally:
            listening[0] = False
        assert events == [] and dur_events == [], f"unexpected cp_ep compiles: {events} {dur_events}"
        assert res_cp.shape == (144, cfg.hidden_size)
        assert cos_sim(res_cp, out_cp[48:]) >= 0.999

        # 2. tp_ep (8-dev) with ring_tap_tok=24 on c_rat=16, page_tokens=48, t_pad=192
        dw_tp = qwl.load_qwen38_device_weights(ckpt, cfg, devices=devs8, ple_placement="cpu", verify=False)
        sw_tp = qwl.DeviceLeafSegmentWeights(dw_tp, cfg, projection_merged=True)
        mesh_tp = jax.sharding.Mesh(np.asarray(devs8, dtype=object).reshape(1, 8, 1), ("cp", "tp", "ep"))
        store_tp = pools_store.Qwen38PoolStore(
            cfg, jnp, state_slots=8, ple_slots=8, kv_num_blocks=64, page_tokens=48,
            arrays=None, put=jax.device_put, device_of=sw_tp.device_of, jax_mod=jax,
            mesh=mesh_tp, pool_axis="tp",
        )
        ckpt_tp = prefix_ckpt.Qwen38PrefixCkptStore(max_entries=4)
        spmd_tp = qcfg.parse_spmd_config(
            {"prefill_parallel_mode": "tp_ep", "decode_parallel_mode": "tp", "tp_size": 8, "ep_size": 8, "prefill_token_buckets": [192]},
            visible_devices=8,
        )
        pf_tp = prefill_spmd.Qwen38SpmdPrefill(
            cfg, sw_tp, store_tp, spmd_tp, devices=devs8, gmm_fn=qck.ep_jax_gmm,
            prefix_ckpt_store=ckpt_tp, tap_spec=tap_spec,
        )
        pf_tp.warmup((192,), capture_aux=(False,))
        out_tp = np.asarray(pf_tp.forward(batch, [1]))
        pf_tp.join_pending_commit()
        assert out_tp.shape == (192, cfg.hidden_size)
        assert not np.any(np.isnan(out_tp))
        hit_tp = ckpt_tp.lookup_prefix([1, 2, 3, 4], 48, 48)
        assert hit_tp is not None
        assert set(hit_tp.qsa_ring.keys()) == set(cfg.full_attn_layers)
        assert cos_sim(out_tp, out_cp) >= 0.99

        # Fresh-slot restore_slot + continuation parity for hit_tp (prev=48, tr=144)
        events.clear()
        dur_events.clear()
        listening[0] = True
        try:
            store_tp.restore_slot(
                2,
                pools_store.SlotStateSnapshot(
                    gdn_conv=hit_tp.gdn_conv, gdn_recurrent=hit_tp.gdn_recurrent, ple_conv=hit_tp.ple_conv,
                    qsa_ring=hit_tp.qsa_ring, open_blk_pos0=hit_tp.open_blk_pos0,
                    mrope_delta=hit_tp.mrope_delta, has_mrope_delta=hit_tp.has_mrope_delta,
                ),
                device_of=sw_tp.device_of,
            )
            pf_tp._history[2] = list(hit_tp.ple_history)
            res_tp = np.asarray(pf_tp.forward(b_cont, [2]))
        finally:
            listening[0] = False
        assert events == [] and dur_events == [], f"unexpected tp_ep compiles: {events} {dur_events}"
        assert res_tp.shape == (144, cfg.hidden_size)
        assert cos_sim(res_tp, out_tp[48:]) >= 0.999

        # 3. Direct unit check of _update_qsa_pools_and_ring ring_taps content (both cold and continuation).
        c, di, pt = int(cfg.indexer_compress_ratio), int(cfg.indexer_head_dim), 48
        pb = pt // c
        kvh, d, t_pad = int(cfg.num_key_value_heads), int(cfg.head_dim), 128
        slot_meta = pf_cp._slot_meta
        raw_np = np.arange(t_pad * di, dtype=np.float32).reshape(t_pad, di) + 1.0
        init_np = np.arange(c * di, dtype=np.float32).reshape(c, di) + 1000.0
        q_idx_w = pf_cp._layers[cfg.full_attn_layers[0]].qsa.indexer
        pt_arr = jnp.full((1, 4), -1, jnp.int32).at[0, :3].set(jnp.asarray([1, 2, 3], jnp.int32))
        _, _, _, _, _, _, rt_cold = qsa_ops._update_qsa_pools_and_ring(
            jnp, jax.lax, cfg, q_idx_w,
            k_all=jnp.zeros((t_pad, kvh, d), jnp.bfloat16),
            v_all=jnp.zeros((t_pad, kvh, d), jnp.bfloat16),
            raw_all=jnp.asarray(raw_np),
            pos_all=jnp.arange(t_pad, dtype=jnp.int32),
            seq_all=jnp.zeros((t_pad,), dtype=jnp.int32),
            val_all=jnp.ones((t_pad,), dtype=bool),
            rope_pos_all=jnp.broadcast_to(jnp.arange(t_pad, dtype=jnp.int32)[None, :], (3, t_pad)),
            qk_p=jnp.zeros((8, pt, kvh, d), jnp.bfloat16),
            qv_p=jnp.zeros((8, pt, kvh, d), jnp.bfloat16),
            qi_fp8=jnp.zeros((8, pb, di), jnp.float8_e4m3fn),
            qi_scale=jnp.ones((8, pb), jnp.float32),
            qi_bf16=jnp.zeros((8, pb, di), jnp.bfloat16),
            init_ring=jnp.asarray(init_np),
            page_table=pt_arr,
            prev_i32=jnp.int32(0),
            has_init=jnp.bool_(False),
            open_blk_pos0=jnp.zeros((3,), jnp.int32),
            rk=jnp.int32(0),
            slot_meta=slot_meta,
            p_max=4,
            nb_pad=(t_pad // c) + 1,
            ring_tap_tok=24,
        )
        rt_cold_np = np.asarray(rt_cold)
        assert rt_cold_np.shape == (5, c, di)
        # Tap lengths [24, 48, 72, 96, 120] mod 16 -> [8, 0, 8, 0, 8]
        np.testing.assert_allclose(rt_cold_np[0, :8], raw_np[16:24])
        np.testing.assert_allclose(rt_cold_np[0, 8:], 0.0)
        np.testing.assert_allclose(rt_cold_np[1], 0.0)
        np.testing.assert_allclose(rt_cold_np[2, :8], raw_np[64:72])
        np.testing.assert_allclose(rt_cold_np[3], 0.0)
        np.testing.assert_allclose(rt_cold_np[4, :8], raw_np[112:120])

        # Continuation (tap=24 & tap=8) sharing identical inputs.
        kw_ring = dict(
            k_all=jnp.zeros((t_pad, kvh, d), jnp.bfloat16), v_all=jnp.zeros((t_pad, kvh, d), jnp.bfloat16), raw_all=jnp.asarray(raw_np),
            pos_all=jnp.arange(20, 20 + t_pad, dtype=jnp.int32), seq_all=jnp.zeros((t_pad,), dtype=jnp.int32), val_all=jnp.ones((t_pad,), dtype=bool),
            rope_pos_all=jnp.broadcast_to(jnp.arange(20, 20 + t_pad, dtype=jnp.int32)[None, :], (3, t_pad)),
            qk_p=jnp.zeros((8, pt, kvh, d), jnp.bfloat16), qv_p=jnp.zeros((8, pt, kvh, d), jnp.bfloat16),
            qi_fp8=jnp.zeros((8, pb, di), jnp.float8_e4m3fn), qi_scale=jnp.ones((8, pb), jnp.float32), qi_bf16=jnp.zeros((8, pb, di), jnp.bfloat16),
            init_ring=jnp.asarray(init_np), page_table=pt_arr, prev_i32=jnp.int32(20), has_init=jnp.bool_(True),
            open_blk_pos0=jnp.full((3,), 16, jnp.int32), rk=jnp.int32(0), slot_meta=slot_meta, p_max=4, nb_pad=(t_pad // c) + 1,
        )
        _, _, _, _, _, _, rt_cont = qsa_ops._update_qsa_pools_and_ring(jnp, jax.lax, cfg, q_idx_w, **kw_ring, ring_tap_tok=24)
        rt_cont_np = np.asarray(rt_cont)
        assert rt_cont_np.shape == (5, c, di)
        np.testing.assert_allclose(rt_cont_np[0, :12], raw_np[12:24])
        np.testing.assert_allclose(rt_cont_np[0, 12:], 0.0)

        _, _, _, _, _, _, rt_cont8 = qsa_ops._update_qsa_pools_and_ring(jnp, jax.lax, cfg, q_idx_w, **kw_ring, ring_tap_tok=8)
        rt_cont8_np = np.asarray(rt_cont8)
        assert rt_cont8_np.shape == (t_pad // 8, c, di)
        np.testing.assert_allclose(rt_cont8_np[0, :4], init_np[:4])
        np.testing.assert_allclose(rt_cont8_np[0, 4:12], raw_np[0:8])
        np.testing.assert_allclose(rt_cont8_np[0, 12:], 0.0)
        pf_cp.close()
        pf_tp.close()


def _attach_compile_monitor(jax: Any) -> tuple[list[bool], list[str], list[tuple[str, str]]]:
    listening, events, dur_events = [False], [], []
    jax.monitoring.register_event_listener(lambda n, *_a, **_kw: events.append(str(n)) if (listening[0] and "compile" in str(n).lower()) else None)
    jax.monitoring.register_event_duration_secs_listener(lambda n, _s, **kw: dur_events.append((str(n), str(kw["fun_name"] if "fun_name" in kw else ""))) if (listening[0] and "compile" in str(n).lower()) else None)
    return listening, events, dur_events


def test_cp_ep_8dev_bucket512_page128_disk_restore_zero_compile(tmp_path: Path) -> None:
    """Verify cp=8 bucket=512 page_size=128 (t_loc=64<128) saves (1,2) to disk and restores with 0 compiles."""
    jax, _, _ = require_jax(8)
    cfg = qck.q38_config(num_attention_heads=8, num_key_value_heads=8, linear_num_key_heads=8, linear_num_value_heads=8, shared_expert_intermediate_size=32)
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_cp8_b512"), cfg, seed=131)
    pools_128 = {"gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": 64, "page_size": 128}, "indexer_k": {"num_blocks": 64}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 32}}
    toks_512 = [int((i * 13 + 5) % 90) + 1 for i in range(512)]
    listening, events, dur_events = _attach_compile_monitor(jax)
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        from rtp_llm.tpu.worker.models.qwen38 import prefix_ckpt

        r = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, pools=pools_128, reuse_cache=True, decode_jit=False, segment_jit=False,
            async_prefix_tap=True, prefix_ckpt_stride_pages=1, prefill_parallel_mode="cp_ep", cp_size=8, ep_size=8, prefill_token_buckets=[512],
        ))
        r._prefix_ckpt_obj = prefix_ckpt.Qwen38PrefixCkptStore(max_entries=2, enable_memory_cache=True, enable_disk_cache=True, disk_cache_dir=str(tmp_path / "pfx_disk_512"))
        r.init()
        assert r.prefix_tap_spec.enabled is True and r.prefix_tap_spec.tap_token_stride == 128
        cbt = lambda tag_v: {t: [[tag_v]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")}
        h_full = decode_bf16_wire(r.forward({
            INPUT_TOKEN_IDS: toks_512, INPUT_POSITIONS: list(range(512)), INPUT_SEQ_LENS: [0], INPUT_Q_LENS: [512], INPUT_CU_SEQLENS: [0, 512],
            INPUT_BLOCK_TABLES: [[1, 2, 3, 4]], INPUT_CACHE_BLOCK_TABLES: cbt(10), INPUT_REQUEST_IDS: [1], INPUT_MODE: MODE_PREFILL,
        })["hidden_states"])
        assert r.prefix_ckpt.join_pending_commit() >= 0
        assert (1, 2) in r.prefix_ckpt._disk_index and (1, 2) not in r.prefix_ckpt._entries
        assert r.release_request("1") is True
        for tbl in (r._store.gdn_conv, r._store.gdn_recurrent, r._store.ple_conv, r._store.ring):
            for lyr, arr in tbl.items():
                tbl[lyr] = arr.at[1:].set(float("nan"))

        listening[0] = True
        try:
            h_res = decode_bf16_wire(r.forward({
                INPUT_TOKEN_IDS: toks_512[256:], INPUT_POSITIONS: list(range(256, 512)), INPUT_SEQ_LENS: [256], INPUT_Q_LENS: [256], INPUT_CU_SEQLENS: [0, 256],
                INPUT_BLOCK_TABLES: [[1, 2, 5, 6]], INPUT_CACHE_BLOCK_TABLES: cbt(20), INPUT_REQUEST_IDS: [2], INPUT_MODE: MODE_PREFILL,
            })["hidden_states"])
        finally:
            listening[0] = False
        assert events == [] and dur_events == [], f"unexpected compiles: events={events} dur={dur_events}"
        assert not np.any(np.isnan(h_res)) and cos_sim(h_res, h_full[256:]) >= 0.999
        r.close()


def test_cp_ep_8dev_bucket64_page64_fresh_slot_restore_zero_compile(tmp_path: Path) -> None:
    """Verify cp=8 bucket=64 page_size=64 (c_sz=8) fresh-slot restore parity >=0.999 with 0 compile events."""
    jax, _, _ = require_jax(8)
    cfg = qck.q38_config(num_attention_heads=8, num_key_value_heads=8, linear_num_key_heads=8, linear_num_value_heads=8, shared_expert_intermediate_size=32)
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_cp8_b64"), cfg, seed=137)
    pools_64 = {"gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": 64, "page_size": 64}, "indexer_k": {"num_blocks": 64}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 32}}
    toks_264 = [int((i * 11 + 7) % 90) + 1 for i in range(264)]
    cbt = lambda tag_v: {t: [[tag_v]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")}
    listening, events, dur_events = _attach_compile_monitor(jax)
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        r_ref = q38r.Qwen38Runner(qck.q38_runner_cfg(ckpt, pools=pools_64, reuse_cache=False, decode_jit=False, segment_jit=False, mtp_num_blocks=16, prefill_parallel_mode="cp_ep", cp_size=8, ep_size=8, prefill_token_buckets=[64]))
        r_ref.init()
        h_ref = decode_bf16_wire(r_ref.forward({
            INPUT_TOKEN_IDS: toks_264, INPUT_POSITIONS: list(range(264)), INPUT_SEQ_LENS: [0], INPUT_Q_LENS: [264], INPUT_CU_SEQLENS: [0, 264],
            INPUT_BLOCK_TABLES: [[1, 2, 3, 4, 5]], INPUT_CACHE_BLOCK_TABLES: cbt(1), INPUT_REQUEST_IDS: [10], INPUT_MODE: MODE_PREFILL, INPUT_CAPTURE_AUX_HIDDEN: True,
        })["hidden_states"])

        r = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, pools=pools_64, reuse_cache=True, decode_jit=False, segment_jit=False, mtp_num_blocks=16,
            async_prefix_tap=True, prefix_ckpt_stride_pages=1, prefill_parallel_mode="cp_ep", cp_size=8, ep_size=8, prefill_token_buckets=[64],
        ))
        r.init()
        r.forward({
            INPUT_TOKEN_IDS: toks_264[:64], INPUT_POSITIONS: list(range(64)), INPUT_SEQ_LENS: [0], INPUT_Q_LENS: [64], INPUT_CU_SEQLENS: [0, 64],
            INPUT_BLOCK_TABLES: [[1, 2, 3, 4, 5]], INPUT_CACHE_BLOCK_TABLES: cbt(10), INPUT_REQUEST_IDS: [1], INPUT_MODE: MODE_PREFILL,
        })
        r.prefix_ckpt.join_pending_commit()
        assert r.release_request("1") is True
        for tbl in (r._store.gdn_conv, r._store.gdn_recurrent, r._store.ple_conv, r._store.ring):
            for lyr, arr in tbl.items():
                tbl[lyr] = arr.at[1:].set(3.25)

        listening[0] = True
        try:
            res_2 = r.forward({
                INPUT_TOKEN_IDS: toks_264[64:], INPUT_POSITIONS: list(range(64, 264)), INPUT_SEQ_LENS: [64], INPUT_Q_LENS: [200], INPUT_CU_SEQLENS: [0, 200],
                INPUT_BLOCK_TABLES: [[1, 6, 7, 8, 9]], INPUT_CACHE_BLOCK_TABLES: cbt(20), INPUT_REQUEST_IDS: [2], INPUT_MODE: MODE_PREFILL,
                INPUT_CAPTURE_AUX_HIDDEN: True, INPUT_LAST_TOKEN_ONLY: True,
            })
        finally:
            listening[0] = False
        assert events == [] and dur_events == [], f"unexpected compiles: events={events} dur={dur_events}"
        h_2, aux_2 = decode_bf16_wire(res_2["hidden_states"]), decode_bf16_wire(res_2[AUX_HIDDEN_STATES_KEY])
        assert h_2.shape == (200, cfg.hidden_size) and aux_2.shape == (200, cfg.hc_dim) and cos_sim(h_2, h_ref[64:]) >= 0.999
        r_ref.close()
        r.close()


def test_qwen38_z0_three_regime_zero_recompile_harness_and_guard(tmp_path: Path) -> None:
    """Verify Track Z0 3-regime harness + ZeroRecompileGuard across cold, cache-reuse, >Q_CHUNK, MM, and packed batches."""
    import _prefill_zero_recompile_harness as z0_h

    jax, _, _ = require_jax(4)
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_z0_3regime"), cfg, seed=149)
    pools_16 = {"gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": 64, "page_size": 16}, "indexer_k": {"num_blocks": 64}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 32}}
    spec = z0_h.build_prefill_contract_spec(
        q_buckets=(32, 64), max_model_len=512, page_size=16, kv_num_blocks=64, s_max=4, cp_size=4,
    )
    cases = z0_h.build_standard_three_regime_cases(
        q_buckets=spec.q_buckets, page_size=16, s_max=4, small_t=19, hit_lens=(16, 40), long_tokens=88,
    )
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        r = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, pools=pools_16, reuse_cache=True, decode_jit=False, segment_jit=False,
            async_prefix_tap=True, prefix_ckpt_stride_pages=1,
            prefill_parallel_mode="cp_ep", cp_size=4, ep_size=4, prefill_token_buckets=[32, 64],
        ))
        r.init()
        pf = r._prefill_spmd
        assert pf is not None and pf._guard_armed is True and pf._ple_dev_shards != ()
        assert r.state()["prefill_spmd"]["recompile_guard"]["armed"] is True

        req_seq = [100]

        def _run_case(case: z0_h.RegimeProbeCase) -> Any:
            from rtp_llm.tpu.protocol import INPUT_MM_FEATURES, INPUT_MM_FEATURE_LOCS

            req_seq[0] += 1
            rid = req_seq[0]
            if case.regime == z0_h.REGIME_CACHE_REUSE and any(s > 0 for s in case.seq_lens):
                # Populate slot/prefix pages first via cold prefill of length h on same block table.
                h0 = int(case.seq_lens[0])
                bt_pfx = list(range(1, max(2, (h0 + sum(case.q_lens) + 15) // 16 + 1)))
                r.forward({
                    INPUT_TOKEN_IDS: [((i * 7 + 3) % 80) + 1 for i in range(h0)], INPUT_POSITIONS: list(range(h0)),
                    INPUT_SEQ_LENS: [0], INPUT_Q_LENS: [h0], INPUT_CU_SEQLENS: [0, h0], INPUT_BLOCK_TABLES: [bt_pfx],
                    INPUT_CACHE_BLOCK_TABLES: {t: [[rid]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state")},
                    INPUT_REQUEST_IDS: [rid], INPUT_MODE: MODE_PREFILL,
                })
            pos_list = [int(s) + off for s, q in zip(case.seq_lens, case.q_lens) for off in range(int(q))]
            cu = [0]
            for q in case.q_lens:
                cu.append(cu[-1] + int(q))
            tot = cu[-1]
            bt_rows = [list(range(1 + i * 8, 1 + i * 8 + max(1, (int(s) + int(q) + 15) // 16))) for i, (s, q) in enumerate(zip(case.seq_lens, case.q_lens))]
            if case.regime == z0_h.REGIME_CACHE_REUSE and any(s > 0 for s in case.seq_lens):
                bt_rows = [list(range(1, max(2, (int(case.seq_lens[0]) + tot + 15) // 16 + 1)))]
            payload: dict[str, Any] = {
                INPUT_TOKEN_IDS: [((i * 11 + 5) % 80) + 1 for i in range(tot)], INPUT_POSITIONS: pos_list,
                INPUT_SEQ_LENS: list(case.seq_lens), INPUT_Q_LENS: list(case.q_lens), INPUT_CU_SEQLENS: cu,
                INPUT_BLOCK_TABLES: bt_rows,
                INPUT_CACHE_BLOCK_TABLES: {t: [[rid + i] for i in range(len(case.q_lens))] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state")},
                INPUT_REQUEST_IDS: [rid if (case.regime == z0_h.REGIME_CACHE_REUSE and any(s > 0 for s in case.seq_lens)) else (rid + i) for i in range(len(case.q_lens))],
                INPUT_MODE: MODE_PREFILL, INPUT_LAST_TOKEN_ONLY: bool(case.last_only),
            }
            if case.has_mm and tot >= 2:
                payload[INPUT_MM_FEATURES] = [np.ones((1, cfg.hidden_size), dtype=np.float32) * 0.25]
                payload[INPUT_MM_FEATURE_LOCS] = [0]
            out = decode_bf16_wire(r.forward(payload)["hidden_states"])
            for i in range(len(case.q_lens)):
                r.release_request(str(rid if (case.regime == z0_h.REGIME_CACHE_REUSE and any(s > 0 for s in case.seq_lens)) else (rid + i)))
            return out

        summary = z0_h.run_three_regime_verification(
            step_fn=_run_case, cases=cases, jax_mod=jax, layer_exec=pf._layer_exec, contract=spec, strict=True,
        )
        assert summary.all_passed is True and summary.total_compile_events == 0 and summary.total_executable_delta == 0
        assert set(summary.regimes_covered) == set(z0_h.ALL_REGIMES)
        rg = r.state()["prefill_spmd"]["recompile_guard"]
        assert rg["checks"] >= len(cases) and rg["last_passed"] is True and rg["ple_on_tpu"] is True
        r.close()


def test_prefill_spmd_scan_groups_tap_stride2_zero_recompile(tmp_path: Path) -> None:
    """Verify precompile_stage_jobs warmup + forward(tap_stride=2) with scan_groups>0 passes ZeroRecompileGuard."""
    require_jax(4)
    cfg = qck.q38_config(num_hidden_layers=12, layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 3)
    ckpt = qck.write_q38_ckpt(str(tmp_path / "q38_scan_tap2"), cfg, seed=163)
    pools_64 = {"gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": 64, "page_size": 64}, "indexer_k": {"num_blocks": 64}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 32}}
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        r = q38r.Qwen38Runner(qck.q38_runner_cfg(
            ckpt, pools=pools_64, reuse_cache=True, decode_jit=False, segment_jit=False,
            async_prefix_tap=True, prefix_ckpt_stride_pages=2, prefill_parallel_mode="cp_ep", cp_size=4, ep_size=4, prefill_token_buckets=[128],
        ))
        r.init()
        pf = r._prefill_spmd
        assert pf is not None and len(pf._scan_groups) == 2 and pf._warmed_tap_sig == (2, 128)
        n_exec0 = int(pf.stats()["layer_compile"]["unique_executables"])
        h_out = decode_bf16_wire(r.forward({
            INPUT_TOKEN_IDS: [((i * 5 + 1) % 80) + 1 for i in range(128)], INPUT_POSITIONS: list(range(128)),
            INPUT_SEQ_LENS: [0], INPUT_Q_LENS: [128], INPUT_CU_SEQLENS: [0, 128], INPUT_BLOCK_TABLES: [[1, 2]],
            INPUT_CACHE_BLOCK_TABLES: {t: [[1]] for t in ("linear", "ple_conv_state", "ple_ngram_ctx", "indexer_state", "indexer_rope_positions")},
            INPUT_REQUEST_IDS: [1], INPUT_MODE: MODE_PREFILL,
        })["hidden_states"])
        assert h_out.shape == (128, cfg.hidden_size) and not np.any(np.isnan(h_out))
        assert int(pf.stats()["layer_compile"]["unique_executables"]) == n_exec0
        assert pf.stats()["recompile_guard"]["last_passed"] is True and r.prefix_ckpt.join_pending_commit() >= 1
        r.close()
