# -*- coding: utf-8 -*-
"""8-device CPU-JAX 3-regime zero-recompile & parity verification for Kimi, Qwen3, and GLM-5.3."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pytest

from _kimi_test_ckpt import spmd_cfg as kimi_spmd_cfg, spmd_weights as kimi_spmd_weights, tiny_cfg_dict as kimi_tiny_cfg_dict
from _test_helpers import cos_sim, encode_bf16_wire, make_qwen3_tiny, mtp_propose_req, require_jax, wire_f32, write_ckpt_shards
from rtp_llm.tpu.protocol import (
    AUX_HIDDEN_STATES_KEY,
    INPUT_BLOCK_TABLES,
    INPUT_CAPTURE_AUX_HIDDEN,
    INPUT_CU_SEQLENS,
    INPUT_IS_TARGET_VERIFY,
    INPUT_LAST_TOKEN_ONLY,
    INPUT_MODE,
    INPUT_POSITIONS,
    INPUT_Q_LENS,
    INPUT_SEQ_LENS,
    INPUT_TOKEN_IDS,
    MODE_DECODE,
    MODE_PREFILL,
    MTP_INPUT_DRAFT_KV_LENS,
)
from rtp_llm.tpu.tests.worker import glm53_spmd_ckpt_helper as ghlp
from rtp_llm.tpu.tests.worker._prefill_zero_recompile_harness import (
    RegimeProbeCase,
    build_standard_three_regime_cases,
    check_output_finite,
    run_three_regime_verification,
)
from rtp_llm.tpu.worker.core.prefill_contract import (
    PrefillContractSpec,
    RuntimeCompileError,
    ZeroRecompileGuard,
)
from rtp_llm.tpu.worker.runtime import async_chain
from rtp_llm.tpu.worker.runtime.bf16_wire import f32_to_bf16_u16


def _write_qwen3_ckpt(out_dir: Path, *, num_layers: int = 2, num_heads: int = 8, num_kv_heads: int = 4, head_dim: int = 8) -> Path:
    cfg, raw_w = make_qwen3_tiny(
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=64,
        vocab_size=64,
        max_position_embeddings=128,
        seed=41,
        embed_scale=0.25,
    )
    qo, kvo = cfg.num_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim
    tensors: Dict[str, Tuple[str, np.ndarray]] = {
        "model.embed_tokens.weight": ("BF16", f32_to_bf16_u16(raw_w["embed"])),
        "model.norm.weight": ("BF16", f32_to_bf16_u16(raw_w["final_norm"])),
    }
    for i, lw in enumerate(raw_w["layers"]):
        p = f"model.layers.{i}"
        q_w = lw["qkv"][:qo]
        k_w = lw["qkv"][qo : qo + kvo]
        v_w = lw["qkv"][qo + kvo :]
        half = lw["gate_up"].shape[0] // 2
        g_w = lw["gate_up"][:half]
        u_w = lw["gate_up"][half:]
        tensors[f"{p}.self_attn.q_proj.weight"] = ("BF16", f32_to_bf16_u16(q_w))
        tensors[f"{p}.self_attn.k_proj.weight"] = ("BF16", f32_to_bf16_u16(k_w))
        tensors[f"{p}.self_attn.v_proj.weight"] = ("BF16", f32_to_bf16_u16(v_w))
        tensors[f"{p}.self_attn.o_proj.weight"] = ("BF16", f32_to_bf16_u16(lw["o"]))
        tensors[f"{p}.self_attn.q_norm.weight"] = ("BF16", f32_to_bf16_u16(lw["q_norm"]))
        tensors[f"{p}.self_attn.k_norm.weight"] = ("BF16", f32_to_bf16_u16(lw["k_norm"]))
        tensors[f"{p}.mlp.gate_proj.weight"] = ("BF16", f32_to_bf16_u16(g_w))
        tensors[f"{p}.mlp.up_proj.weight"] = ("BF16", f32_to_bf16_u16(u_w))
        tensors[f"{p}.mlp.down_proj.weight"] = ("BF16", f32_to_bf16_u16(lw["down"]))
        tensors[f"{p}.input_layernorm.weight"] = ("BF16", f32_to_bf16_u16(lw["ln1"]))
        tensors[f"{p}.post_attention_layernorm.weight"] = ("BF16", f32_to_bf16_u16(lw["ln2"]))
    cfg_json = {
        "hidden_size": cfg.hidden_size,
        "num_hidden_layers": cfg.num_layers,
        "num_attention_heads": cfg.num_heads,
        "num_key_value_heads": cfg.num_kv_heads,
        "head_dim": cfg.head_dim,
        "intermediate_size": cfg.intermediate_size,
        "vocab_size": cfg.vocab_size,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta,
        "max_position_embeddings": cfg.max_position_embeddings,
        "tie_word_embeddings": True,
    }
    return write_ckpt_shards(out_dir, cfg_json, tensors, shards=2)


def _case_tokens_and_tables(
    case: RegimeProbeCase,
    *,
    page_size: int,
    vocab: int,
    seed_base: int,
    block_offset: int = 0,
    req_id_base: int = 1000,
    kv_lens_key: str = INPUT_SEQ_LENS,
    include_q_lens: bool = True,
    include_request_ids: bool = True,
    cap_aux: bool = False,
) -> Tuple[Dict[str, Any], List[Tuple[int, List[int], List[List[int]]]]]:
    cu = [0]
    toks: List[int] = []
    pos: List[int] = []
    bts: List[List[int]] = []
    prefix_seeds: List[Tuple[int, List[int], List[List[int]]]] = []
    next_blk = int(block_offset)
    for i, (hist, qlen) in enumerate(zip(case.seq_lens, case.q_lens)):
        h, q = int(hist), int(qlen)
        tot = h + q
        n_pg = max(1, (tot + page_size - 1) // page_size)
        blk_row = [next_blk + j for j in range(n_pg)]
        next_blk += n_pg
        bts.append(blk_row)
        if h > 0:
            p_toks = [((seed_base + i * 17 + k) % (vocab - 1)) + 1 for k in range(h)]
            prefix_seeds.append((int(req_id_base) + int(case.slot_ids[i]), p_toks, [blk_row]))
        cu.append(cu[-1] + q)
        for j in range(q):
            toks.append(((seed_base + 500 + i * 29 + h + j) % (vocab - 1)) + 1)
            pos.append(h + j)
    req: Dict[str, Any] = {
        INPUT_TOKEN_IDS: toks,
        INPUT_POSITIONS: pos,
        INPUT_CU_SEQLENS: cu,
        kv_lens_key: [int(s) for s in case.seq_lens],
        INPUT_MODE: MODE_PREFILL,
        INPUT_BLOCK_TABLES: bts,
        INPUT_LAST_TOKEN_ONLY: bool(case.last_only),
    }
    if include_q_lens:
        req[INPUT_Q_LENS] = [int(q) for q in case.q_lens]
    if include_request_ids:
        req["request_ids"] = [int(req_id_base) + int(s) for s in case.slot_ids]
    if cap_aux:
        req[INPUT_CAPTURE_AUX_HIDDEN] = True
    return req, prefix_seeds


def _seed_prefix_if_needed(
    runner: Any,
    prefix_seeds: Sequence[Tuple[int, List[int], List[List[int]]]],
    *,
    kv_lens_key: str = INPUT_SEQ_LENS,
    include_q_lens: bool = True,
    include_request_ids: bool = True,
) -> None:
    for req_id, p_toks, blk_rows in prefix_seeds:
        if not p_toks:
            continue
        req: Dict[str, Any] = {
            INPUT_TOKEN_IDS: list(p_toks),
            INPUT_POSITIONS: list(range(len(p_toks))),
            INPUT_CU_SEQLENS: [0, len(p_toks)],
            kv_lens_key: [0],
            INPUT_MODE: MODE_PREFILL,
            INPUT_BLOCK_TABLES: blk_rows,
        }
        if include_q_lens:
            req[INPUT_Q_LENS] = [len(p_toks)]
        if include_request_ids:
            req["request_ids"] = [int(req_id)]
        runner.forward(req)


def _assert_summary(summary: Any, *, model_name: str, expected_cases: int) -> None:
    assert summary.all_passed, f"{model_name} 3-regime failed: {[(r.name, r.passed, r.parity_ok, r.report.detail if r.report else None) for r in summary.results]}"
    assert len(summary.results) == expected_cases
    assert summary.total_compile_events == 0, f"{model_name} compile events: {summary.total_compile_events}"
    assert summary.total_executable_delta == 0, f"{model_name} exec delta: {summary.total_executable_delta}"


def test_kimi_eight_device_three_regimes_and_negative_control(tmp_path: Path) -> None:
    jax, _jnp, devs = require_jax(8)
    from rtp_llm.tpu.worker.models import kimi as km

    km.reset_whole_step_caches()
    rng = np.random.default_rng(2026)
    kcfg = kimi_spmd_cfg(hidden_size=256, kda_num_heads=8, num_attention_heads=8)
    weights = kimi_spmd_weights(rng, kcfg, vocab=32)
    base_d = kimi_tiny_cfg_dict(256)
    cfg_dict = {
        **base_d,
        "max_position_embeddings": 128,
        "num_attention_heads": 8,
        "linear_attn_config": {**base_d["linear_attn_config"], "num_heads": 8},
    }
    ckpt = tmp_path / "kimi_ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")

    q_buckets = [16, 32]
    page_size = 16
    pools_cfg = {
        "kda_state": {"slots": 16},
        "mla_kv": {"num_blocks": 128, "page_tokens": page_size},
    }
    base_cfg = {
        "model_path": str(ckpt),
        "pools": pools_cfg,
        "decode_buckets": [4],
        "enable_cuda_graph": True,
        "aot_dispatch": True,
        "warmup_whole_step": False,
        "assert_no_runtime_compile": True,
        "prefill_seq_capacity": 8,
    }
    r_ref = km.KimiRunner({
        **base_cfg,
        "device_indices": [0],
        "prefill_parallel_mode": "single",
        "decode_parallel_mode": "single",
        "prefill_token_buckets": [16, 32, 128],
        "decode_buckets": [1],
    })
    r_spmd = km.KimiRunner({
        **base_cfg,
        "device_indices": list(range(8)),
        "prefill_parallel_mode": "cp_tp",
        "decode_parallel_mode": "dp_tp",
        "cp_size": 4,
        "dp_size": 4,
        "tp_size": 2,
        "ep_size": 8,
        "prefill_token_buckets": q_buckets,
    })
    for r, ph in ((r_ref, "prefill"), (r_spmd, "prefill")):
        r.init()
        r._device_weights = km.KimiDeviceWeights(r._spmd_engine.shard_weights(weights, phase=ph), "test_spmd")
        r.weights_ready = r._weights_ready = True

    def _warmup_both() -> None:
        r_ref._spmd_engine.warmup_whole_step(weights=r_ref._device_weights, pools=r_ref.pools, routes=tuple(r_ref.routes), compile_cache=r_ref._compile_cache, capture_aux=True)
        r_spmd._spmd_engine.warmup_whole_step(weights=r_spmd._device_weights, pools=r_spmd.pools, routes=tuple(r_spmd.routes), compile_cache=r_spmd._compile_cache, capture_aux=True)

    _warmup_both()
    assert r_spmd.state()["compile_guard"]["armed"] is True

    cases = build_standard_three_regime_cases(
        q_buckets=q_buckets, page_size=page_size, s_max=4, small_t=5, hit_lens=(0, 8, 21), long_tokens=70,
    )
    precomputed: Dict[str, Tuple[Dict[str, Any], np.ndarray]] = {}
    for idx, case in enumerate(cases):
        blk_off = idx * 8
        req, seeds = _case_tokens_and_tables(case, page_size=page_size, vocab=32, seed_base=11 + idx * 3, block_offset=blk_off, req_id_base=1000 + idx * 16)
        _seed_prefix_if_needed(r_ref, seeds)
        _seed_prefix_if_needed(r_spmd, seeds)
        ref_arr = wire_f32(r_ref.forward(dict(req))["hidden_states"])
        precomputed[case.name] = (req, ref_arr)

    def _step(case: RegimeProbeCase) -> np.ndarray:
        req, _ = precomputed[case.name]
        return wire_f32(r_spmd.forward(dict(req))["hidden_states"])

    def _parity(case: RegimeProbeCase, out: np.ndarray) -> bool:
        _, ref_arr = precomputed[case.name]
        exp_rows = len(case.q_lens) if case.last_only else sum(int(q) for q in case.q_lens)
        return tuple(out.shape) == (exp_rows, 256) and cos_sim(out, ref_arr) >= 0.99

    bounds = r_spmd._spmd_engine.prefill_bounds(r_spmd.pools)
    spec = PrefillContractSpec(q_buckets=tuple(q_buckets), q_chunk=bounds.q_chunk, p_max=bounds.p_max, s_max=bounds.s_max, page_size=page_size, cp_size=4, tp_size=2)
    summary = run_three_regime_verification(
        step_fn=_step,
        cases=cases,
        parity_fn=_parity,
        jax_mod=jax,
        layer_exec=r_spmd._layer_exec,
        contract=spec,
        strict=True,
    )
    _assert_summary(summary, model_name="kimi", expected_cases=len(cases))

    # Regression 1: DP decode with 1 <= n_seq <= decode_bucket (b < decode_bucket=4) under aot_dispatch=True & armed guard
    dec_pages = [31, 63, 95, 115]
    ref_dec1 = wire_f32(r_ref.forward({
        INPUT_TOKEN_IDS: [7],
        INPUT_POSITIONS: [0],
        INPUT_CU_SEQLENS: [0, 1],
        INPUT_SEQ_LENS: [0],
        INPUT_Q_LENS: [1],
        INPUT_MODE: MODE_DECODE,
        INPUT_BLOCK_TABLES: [[dec_pages[0]]],
    })["hidden_states"])
    with ZeroRecompileGuard(jax, layer_exec=r_spmd._layer_exec, strict=True, label="kimi.dp_decode_subbucket") as dec_guard:
        for n_dec in (1, 2, 3, 4):
            dec_req = {
                INPUT_TOKEN_IDS: [7 + i for i in range(n_dec)],
                INPUT_POSITIONS: [0] * n_dec,
                INPUT_CU_SEQLENS: list(range(n_dec + 1)),
                INPUT_SEQ_LENS: [0] * n_dec,
                INPUT_Q_LENS: [1] * n_dec,
                INPUT_MODE: MODE_DECODE,
                INPUT_BLOCK_TABLES: [[dec_pages[i]] for i in range(n_dec)],
            }
            dec_out = wire_f32(r_spmd.forward(dict(dec_req))["hidden_states"])
            assert dec_out.shape == (n_dec, 256) and check_output_finite(dec_out)
            if n_dec == 1:
                assert cos_sim(dec_out, ref_dec1) >= 0.99
    assert dec_guard.report is not None and dec_guard.report.passed

    # Bounded LRU prefill slot eviction verification under PD prefill-only load
    for sid in range(24):
        r_spmd.forward({
            INPUT_TOKEN_IDS: [1, 2, 3, 4],
            INPUT_POSITIONS: [0, 1, 2, 3],
            INPUT_CU_SEQLENS: [0, 4],
            INPUT_SEQ_LENS: [0],
            INPUT_Q_LENS: [4],
            INPUT_MODE: MODE_PREFILL,
            INPUT_BLOCK_TABLES: [[sid % 120]],
            "request_ids": [9000 + sid],
        })

    # Regression 2: Bounded LRU eviction MUST NOT clobber active verify/decode slots, and fails closed on exhaustion
    r_lru = km.KimiRunner({
        **base_cfg,
        "pools": {"kda_state": {"slots": 8}, "mla_kv": {"num_blocks": 128, "page_tokens": page_size}},
        "device_indices": list(range(8)),
        "prefill_parallel_mode": "cp_tp",
        "decode_parallel_mode": "dp_tp",
        "cp_size": 4,
        "dp_size": 4,
        "tp_size": 2,
        "ep_size": 8,
        "prefill_token_buckets": q_buckets,
    })
    r_lru.init()
    r_lru._device_weights = km.KimiDeviceWeights(r_lru._spmd_engine.shard_weights(weights, phase="prefill"), "test_spmd")
    r_lru.weights_ready = r_lru._weights_ready = True
    r_lru._spmd_engine.warmup_whole_step(weights=r_lru._device_weights, pools=r_lru.pools, routes=tuple(r_lru.routes), compile_cache=r_lru._compile_cache, capture_aux=False)
    r_lru.forward({
        INPUT_TOKEN_IDS: [3, 4, 5, 6],
        INPUT_POSITIONS: [0, 1, 2, 3],
        INPUT_CU_SEQLENS: [0, 4],
        INPUT_SEQ_LENS: [0],
        INPUT_Q_LENS: [4],
        INPUT_MODE: MODE_PREFILL,
        INPUT_IS_TARGET_VERIFY: True,
        INPUT_BLOCK_TABLES: [[0]],
        "request_ids": [100],
    })
    slot_v = r_lru._kda_wire_book["100"]
    rec_before = float(np.linalg.norm(np.asarray(jax.device_get(r_lru.pools.recurrent(0)))[slot_v]))
    for b_idx in range(6):
        r_lru.forward({
            INPUT_TOKEN_IDS: [1, 2, 3, 4] * 4,
            INPUT_POSITIONS: [0, 1, 2, 3] * 4,
            INPUT_CU_SEQLENS: [0, 4, 8, 12, 16],
            INPUT_SEQ_LENS: [0, 0, 0, 0],
            INPUT_Q_LENS: [4, 4, 4, 4],
            INPUT_MODE: MODE_PREFILL,
            INPUT_BLOCK_TABLES: [[10 + b_idx * 4 + j] for j in range(4)],
            "request_ids": [2000 + b_idx * 4 + j for j in range(4)],
        })
    assert r_lru._kda_wire_book.get("100") == slot_v
    assert float(np.linalg.norm(np.asarray(jax.device_get(r_lru.pools.recurrent(0)))[slot_v])) == pytest.approx(rec_before, rel=1e-5)
    with pytest.raises(RuntimeError, match="kda_state slots exhausted"):
        r_lru.forward({
            INPUT_TOKEN_IDS: [1, 2] * 7,
            INPUT_POSITIONS: [0, 1] * 7,
            INPUT_CU_SEQLENS: [0, 2, 4, 6, 8, 10, 12, 14],
            INPUT_SEQ_LENS: [0] * 7,
            INPUT_Q_LENS: [2] * 7,
            INPUT_MODE: MODE_PREFILL,
            INPUT_BLOCK_TABLES: [[40 + j] for j in range(7)],
            "request_ids": [3000 + j for j in range(7)],
        })
    assert r_lru._kda_wire_book.get("100") == slot_v
    assert float(np.linalg.norm(np.asarray(jax.device_get(r_lru.pools.recurrent(0)))[slot_v])) == pytest.approx(rec_before, rel=1e-5)

    # Negative control: adding an unwarmed bucket after warmup triggers RuntimeCompileError
    with pytest.raises(RuntimeCompileError):
        r_spmd._spmd_engine.cuda_graph_config = dataclasses.replace(
            r_spmd._spmd_engine.cuda_graph_config,
            prefill_token_buckets=(16, 32, 64),
        )
        r_spmd._spmd_engine._prefill_bounds = None
        r_spmd.forward({
            INPUT_TOKEN_IDS: [((k % 30) + 1) for k in range(40)],
            INPUT_POSITIONS: list(range(40)),
            INPUT_CU_SEQLENS: [0, 40],
            INPUT_SEQ_LENS: [0],
            INPUT_Q_LENS: [40],
            INPUT_MODE: MODE_PREFILL,
            INPUT_BLOCK_TABLES: [[10, 11, 12]],
            "request_ids": [9999],
        })


def test_qwen3_eight_device_three_regimes_and_negative_control(tmp_path: Path) -> None:
    jax, _jnp, _devs = require_jax(8)
    from rtp_llm.tpu.worker.models import qwen3 as q3

    ckpt = _write_qwen3_ckpt(tmp_path / "qwen3_ckpt", num_layers=2, num_heads=8, num_kv_heads=4, head_dim=8)
    q_buckets = [16, 32]
    page_size = 16
    base_cfg = {
        "model_path": str(ckpt),
        "num_blocks": 128,
        "page_size": page_size,
        "max_model_len": 128,
        "prefill_seq_capacity": 8,
        "enable_cuda_graph": True,
        "aot_dispatch": True,
        "assert_no_runtime_compile": True,
        "dspark_target_layer_ids": [1],
    }
    r_ref = q3.Qwen3Runner({
        **base_cfg,
        "device_indices": [0],
        "prefill_parallel_mode": "single",
        "decode_parallel_mode": "single",
        "prefill_token_buckets": [16, 32, 128],
        "decode_buckets": [1],
    })
    r_spmd = q3.Qwen3Runner({
        **base_cfg,
        "device_indices": list(range(8)),
        "prefill_parallel_mode": "cp_tp",
        "decode_parallel_mode": "dp_tp",
        "cp_size": 4,
        "dp_size": 4,
        "tp_size": 2,
        "prefill_token_buckets": q_buckets,
        "decode_buckets": [4],
    })
    r_ref.init()
    r_spmd.init()
    assert r_spmd.state()["compile_guard"]["armed"] is True

    cases = build_standard_three_regime_cases(
        q_buckets=q_buckets, page_size=page_size, s_max=4, small_t=5, hit_lens=(0, 8, 21), long_tokens=70,
    )
    precomputed: Dict[str, Tuple[Dict[str, Any], np.ndarray]] = {}
    for idx, case in enumerate(cases):
        blk_off = idx * 8
        req, seeds = _case_tokens_and_tables(
            case, page_size=page_size, vocab=64, seed_base=101 + idx * 5, block_offset=blk_off,
            include_request_ids=False, cap_aux=(idx % 2 == 1),
        )
        _seed_prefix_if_needed(r_ref, seeds, include_request_ids=False)
        _seed_prefix_if_needed(r_spmd, seeds, include_request_ids=False)
        ref_out = r_ref.forward(dict(req))
        assert check_output_finite(wire_f32(ref_out["hidden_states"]))
        precomputed[case.name] = (req, wire_f32(ref_out["hidden_states"]))

    def _step(case: RegimeProbeCase) -> Tuple[np.ndarray, ...]:
        req, _ = precomputed[case.name]
        out = r_spmd.forward(dict(req))
        h_np = wire_f32(out["hidden_states"])
        if req.get(INPUT_CAPTURE_AUX_HIDDEN):
            return (h_np, wire_f32(out[AUX_HIDDEN_STATES_KEY]))
        return (h_np,)

    def _parity(case: RegimeProbeCase, out: Tuple[np.ndarray, ...]) -> bool:
        req, ref_arr = precomputed[case.name]
        eff_lo = bool(case.last_only and not req.get(INPUT_CAPTURE_AUX_HIDDEN))
        exp_rows = len(case.q_lens) if eff_lo else sum(int(q) for q in case.q_lens)
        h_np = out[0]
        if tuple(h_np.shape) != (exp_rows, 64) or cos_sim(h_np, ref_arr) < 0.99:
            return False
        if req.get(INPUT_CAPTURE_AUX_HIDDEN):
            return tuple(out[1].shape) == (exp_rows, 64)
        return True

    eng = r_spmd._spmd_engine
    spec = eng.prefill_contract
    summary = run_three_regime_verification(
        step_fn=_step,
        cases=cases,
        parity_fn=_parity,
        jax_mod=jax,
        layer_exec=eng.layer_exec,
        contract=spec,
        strict=True,
    )
    _assert_summary(summary, model_name="qwen3", expected_cases=len(cases))

    # Regression 4: Decode step with num_seqs != rb (e.g. num_seqs=1,2,3,4 in rb=1, tot=4) under outer ZeroRecompileGuard
    with ZeroRecompileGuard(jax, layer_exec=eng.layer_exec, strict=True, label="qwen3.decode_future_map") as q3_dec_guard:
        for n_dec in (2, 1, 3, 4):
            dec_out = r_spmd.forward({
                INPUT_TOKEN_IDS: [7 + i for i in range(n_dec)],
                INPUT_POSITIONS: [4 + i for i in range(n_dec)],
                INPUT_CU_SEQLENS: list(range(n_dec + 1)),
                INPUT_SEQ_LENS: [4 + i for i in range(n_dec)],
                INPUT_Q_LENS: [1] * n_dec,
                INPUT_MODE: MODE_DECODE,
                INPUT_BLOCK_TABLES: [[i] for i in range(n_dec)],
            })
            dec_h = wire_f32(dec_out["hidden_states"])
            assert dec_h.shape == (n_dec, 64) and check_output_finite(dec_h)
    assert q3_dec_guard.report is not None and q3_dec_guard.report.passed

    # Negative control: unwarmed prefill bucket triggers RuntimeCompileError under armed ZeroRecompileGuard
    with pytest.raises(RuntimeCompileError):
        eng.prefill_contract = dataclasses.replace(eng.prefill_contract, q_buckets=(16, 32, 64), q_chunk=64)
        eng.q_chunk = 64
        r_spmd.forward({
            INPUT_TOKEN_IDS: [((k % 60) + 1) for k in range(40)],
            INPUT_POSITIONS: list(range(40)),
            INPUT_CU_SEQLENS: [0, 40],
            INPUT_SEQ_LENS: [0],
            INPUT_Q_LENS: [40],
            INPUT_MODE: MODE_PREFILL,
            INPUT_BLOCK_TABLES: [[10, 11, 12]],
        })


def test_glm53_eight_device_three_regimes_mtp_and_negative_controls(tmp_path: Path) -> None:
    jax, _jnp, _devs = require_jax(8)
    from rtp_llm.tpu.worker.models import glm53 as g53

    ckpt = ghlp.make_synth_glm53_ckpt(tmp_path / "glm53_ckpt", form="mixed", n_heads=8, seed=91)
    q_buckets = [16, 32]
    page_size = g53.PAGE_SIZE
    kv_groups = {"mla_kv": 32, "indexer_kv": 32}
    base_cfg = {
        "model_path": str(ckpt),
        "kv_groups": kv_groups,
        "page_size": page_size,
        "max_seq_len": 2048,
        "max_prefill_seqs": 4,
        "jax_trunk": True,
        "glm53_warmup_buckets": True,
        "mtp_enabled": True,
        "aot_dispatch": True,
        "assert_no_runtime_compile": True,
        "prefill_chunk_oversized": True,
        "kv_pool_layout": "page_sharded",
    }
    r_ref = g53.Glm53Runner({
        **base_cfg,
        "device_indices": [0],
        "prefill_parallel_mode": "single",
        "decode_parallel_mode": "single",
        "prefill_token_buckets": [16, 32, 128],
        "decode_buckets": [1],
    })
    r_spmd = g53.Glm53Runner({
        **base_cfg,
        "device_indices": list(range(8)),
        "prefill_parallel_mode": "cp_tp_ep",
        "decode_parallel_mode": "dp_tp_ep",
        "cp_size": 4,
        "dp_size": 4,
        "tp_size": 2,
        "ep_size": 8,
        "prefill_token_buckets": q_buckets,
        "decode_buckets": [4],
        "enable_cuda_graph": True,
    })
    r_ref.init()
    r_spmd.init()
    st = r_spmd.state()
    assert st["compile_guard"]["armed"] is True
    assert st["mtp"]["draft_jit"]["compile_guard"]["armed"] is True

    cases = build_standard_three_regime_cases(
        q_buckets=q_buckets, page_size=page_size, s_max=4, small_t=5, hit_lens=(0, 8, 21), long_tokens=70,
    )
    precomputed: Dict[str, Tuple[Dict[str, Any], np.ndarray]] = {}
    for idx, case in enumerate(cases):
        blk_off = idx * 2
        req, seeds = _case_tokens_and_tables(
            case, page_size=page_size, vocab=64, seed_base=211 + idx * 7, block_offset=blk_off,
            kv_lens_key=INPUT_SEQ_LENS, include_q_lens=True, include_request_ids=False, cap_aux=(idx % 2 == 1),
        )
        _seed_prefix_if_needed(r_ref, seeds, kv_lens_key=INPUT_SEQ_LENS, include_q_lens=True, include_request_ids=False)
        _seed_prefix_if_needed(r_spmd, seeds, kv_lens_key=INPUT_SEQ_LENS, include_q_lens=True, include_request_ids=False)
        ref_out = r_ref.forward(dict(req))
        precomputed[case.name] = (req, wire_f32(ref_out["hidden_states"]))

    def _step(case: RegimeProbeCase) -> Tuple[np.ndarray, ...]:
        req, _ = precomputed[case.name]
        out = r_spmd.forward(dict(req))
        h_np = wire_f32(out["hidden_states"])
        if req.get(INPUT_CAPTURE_AUX_HIDDEN):
            return (h_np, wire_f32(out[AUX_HIDDEN_STATES_KEY]))
        return (h_np,)

    def _parity(case: RegimeProbeCase, out: Tuple[np.ndarray, ...]) -> bool:
        req, ref_arr = precomputed[case.name]
        eff_lo = bool(case.last_only and not req.get(INPUT_CAPTURE_AUX_HIDDEN))
        exp_rows = len(case.q_lens) if eff_lo else sum(int(q) for q in case.q_lens)
        h_np = out[0]
        if tuple(h_np.shape) != (exp_rows, 512) or cos_sim(h_np, ref_arr) < 0.99:
            return False
        if req.get(INPUT_CAPTURE_AUX_HIDDEN):
            return tuple(out[1].shape) == (exp_rows, 512)
        return True

    trunk = r_spmd._jax_trunk
    spec = PrefillContractSpec(q_buckets=tuple(q_buckets), q_chunk=max(q_buckets), p_max=trunk.plan.max_pages_per_seq, s_max=trunk.plan.max_prefill_seqs, page_size=page_size, cp_size=4, tp_size=2)
    summary = run_three_regime_verification(
        step_fn=_step,
        cases=cases,
        parity_fn=_parity,
        jax_mod=jax,
        layer_exec=trunk._layer_exec,
        count_executables=lambda: len(trunk._jitted) + len(trunk._kv_mig_cache),
        contract=spec,
        strict=True,
    )
    _assert_summary(summary, model_name="glm53", expected_cases=len(cases))

    # Regression 3: MTP commit_and_propose multi-round, mixed accepted lengths (order=[1, 0]), k_steps=3 & return_logits=True under outer guard
    draft_ctrl = r_spmd._mtp_proposer.draft_ctrl
    jax_mix_h = _jnp.ones((3, 512), _jnp.float32) * 0.05
    jx4_f32 = _jnp.ones((4, 512), _jnp.float32) * 0.05
    jx4_bf16 = _jnp.ones((4, 512), _jnp.bfloat16) * 0.05
    jx16_bf16 = _jnp.ones((16, 512), _jnp.bfloat16) * 0.05
    with ZeroRecompileGuard(
        jax,
        layer_exec=draft_ctrl._layer_exec,
        count_executables=lambda: len(draft_ctrl._jitted) + len(draft_ctrl._mig_cache),
        strict=True,
        label="glm53.mtp_round",
    ) as mtp_guard:
        r_m1 = r_spmd._mtp_proposer.commit_and_propose([[3, 5]], np.ones((2, 512), np.float32) * 0.05, [[20]], [0], 2)
        r_m2 = r_spmd._mtp_proposer.commit_and_propose([[7]], np.ones((1, 512), np.float32) * 0.05, [[21]], [2], 2)
        r_mix = r_spmd._mtp_proposer.commit_and_propose([[3, 5], [7]], np.ones((3, 512), np.float32) * 0.05, [[22], [23]], [0, 0], 2)
        r_mix_jax = r_spmd._mtp_proposer.commit_and_propose([[3, 5], [7]], jax_mix_h, [[22], [23]], [0, 0], 2)
        r_pf_4 = r_spmd._mtp_proposer.commit_and_propose([[1, 2], [3, 4]], jx4_f32, [[26], [27]], [0, 0], 2)
        r_pf_ord_f32 = r_spmd._mtp_proposer.commit_and_propose([[1, 2], [3], [4]], jx4_f32, [[26], [27], [28]], [0, 0, 0], 2)
        r_pf_ord_bf16 = r_spmd._mtp_proposer.commit_and_propose([[1, 2], [3], [4]], jx4_bf16, [[26], [27], [28]], [0, 0, 0], 2)
        r_pf_3_1_bf16 = r_spmd._mtp_proposer.commit_and_propose([[1, 2, 3], [4]], jx4_bf16, [[26], [27]], [0, 0], 2)
        r_pf_16bf = r_spmd._mtp_proposer.commit_and_propose([[1] * 8, [2] * 8], jx16_bf16, [[28], [29]], [0, 0], 2)
        r_k3 = r_spmd._mtp_proposer.commit_and_propose([[3]], np.ones((1, 512), np.float32) * 0.05, [[25]], [0], 3)
        r_k3_dev, r_k3_first, _, _ = r_spmd._mtp_proposer.commit_and_propose_device([[3]], np.ones((1, 512), np.float32) * 0.05, [[25]], [0], 3)
        from rtp_llm.tpu.worker.modules.speculative import mtp as _mtp_mod
        r_log = r_spmd._mtp_proposer.propose([4], _mtp_mod.DraftKVState(block_tables=[[21]], draft_kv_lens=[5], seed_hiddens=r_m2.last_hidden), 3, return_logits=True)
    assert mtp_guard.report is not None and mtp_guard.report.passed
    assert len(mtp_guard.report.compile_events) == 0 and mtp_guard.report.executable_delta == 0
    assert check_output_finite(r_m1.hiddens) and check_output_finite(r_m2.hiddens)
    assert check_output_finite(r_mix.hiddens) and r_mix.hidden_lens == [2, 1] and len(r_mix.draft_tokens) == 2
    assert check_output_finite(r_mix_jax.hiddens) and r_mix_jax.hidden_lens == [2, 1] and len(r_mix_jax.draft_tokens) == 2
    assert check_output_finite(r_pf_4.hiddens) and r_pf_4.hidden_lens == [2, 2] and len(r_pf_4.draft_tokens) == 2
    assert check_output_finite(r_pf_ord_f32.hiddens) and r_pf_ord_f32.hidden_lens == [2, 1, 1] and len(r_pf_ord_f32.draft_tokens) == 3
    assert check_output_finite(r_pf_ord_bf16.hiddens) and r_pf_ord_bf16.hidden_lens == [2, 1, 1] and len(r_pf_ord_bf16.draft_tokens) == 3
    assert check_output_finite(r_pf_3_1_bf16.hiddens) and r_pf_3_1_bf16.hidden_lens == [3, 1] and len(r_pf_3_1_bf16.draft_tokens) == 2
    assert check_output_finite(r_pf_16bf.hiddens) and r_pf_16bf.hidden_lens == [8, 8] and len(r_pf_16bf.draft_tokens) == 2
    assert check_output_finite(r_k3.hiddens) and len(r_k3.draft_tokens[0]) == 3 and r_k3.kv_lens_after == [3]
    assert tuple(r_k3_dev.draft_ids_device.shape) == (4, 3) and r_k3_dev.kv_lens_after == [3] and r_k3.draft_tokens[0][0] == r_k3.first_proposal[0] and int(jax.device_get(r_k3_first)[0]) == r_k3.first_proposal[0]
    assert len(r_log.draft_tokens[0]) == 3 and r_log.step_logits is not None and len(r_log.step_logits) == 3
    assert len(r_m1.draft_tokens[0]) == 2 and r_m2.kv_lens_after == [4]
    assert len(r_spmd.mtp_propose(mtp_propose_req([4], encode_bf16_wire(r_m2.last_hidden), [[21]], [5], 2))["draft_tokens"][0]) == 2

    # Regression 3b: pd_role="decode" DP MTP multi-token & 1-token commit_and_propose under armed ZeroRecompileGuard (NumPy & JAX float32/bfloat16)
    r_dec_mtp = g53.Glm53Runner({
        **base_cfg,
        "device_indices": [0, 1, 2, 3],
        "pd_role": "decode",
        "prefill_parallel_mode": "single",
        "decode_parallel_mode": "dp_ep",
        "dp_size": 4,
        "ep_size": 4,
        "tp_size": 1,
        "prefill_token_buckets": q_buckets,
        "decode_buckets": [4],
        "kv_groups": {"mla_kv": 16, "indexer_kv": 16},
    })
    r_dec_mtp.init()
    dec_ctrl = r_dec_mtp._mtp_proposer.draft_ctrl
    assert r_dec_mtp.state()["mtp"]["draft_jit"]["compile_guard"]["armed"] is True
    assert ("decode", 4, "bfloat16") in dec_ctrl._warmed_perm_keys
    assert ("commit_unperm_last", "decode", 4, "bfloat16") in dec_ctrl._layer_exec.compiled_keys()
    dec_jx_h = _jnp.ones((3, 512), _jnp.float32) * 0.05
    dec_bf_h = _jnp.ones((4, 512), _jnp.bfloat16) * 0.05
    dec_f32_sd_h = _jnp.ones((4, 512), _jnp.float32) * 0.05
    dec_seed_h = _jnp.ones((2, 512), _jnp.float32) * 0.05
    dec_seed_t = _jnp.asarray([1, 2], _jnp.int32)
    from rtp_llm.tpu.worker.runtime import spmd_mesh as _spmd_m
    _rep_dec = _spmd_m.make_sharding(dec_ctrl._meshes.for_phase("decode"), ())
    _bf_rep = _spmd_m.put_to_target(jax, dec_bf_h, _rep_dec)
    _inv_dec = jax.device_put(np.asarray([1, 0, 2, 3], np.int32), _rep_dec)
    with ZeroRecompileGuard(
        jax,
        layer_exec=dec_ctrl._layer_exec,
        count_executables=lambda: len(dec_ctrl._jitted) + len(dec_ctrl._mig_cache),
        strict=True,
        label="glm53.pd_decode_mtp",
    ) as dec_mtp_guard:
        d_np = r_dec_mtp._mtp_proposer.commit_and_propose([[1, 2], [3]], np.ones((3, 512), np.float32) * 0.05, [[0], [4]], [0, 0], 2)
        d_jx = r_dec_mtp._mtp_proposer.commit_and_propose([[1, 2], [3]], dec_jx_h, [[0], [4]], [0, 0], 2)
        d_bf = r_dec_mtp._mtp_proposer.commit_and_propose([[1, 2], [3, 4]], dec_bf_h, [[0], [4]], [0, 0], 2)
        d_bf_1tok = r_dec_mtp._mtp_proposer.commit_and_propose([[1], [2], [3], [4]], dec_bf_h, [[0], [4], [8], [12]], [0, 0, 0, 0], 2)
        d_f32_sd = r_dec_mtp._mtp_proposer.commit_and_propose([[1], [2], [3], [4]], dec_f32_sd_h, [[0], [4], [8], [12]], [0, 0, 0, 0], 2)
        d_bf_perm = r_dec_mtp._mtp_proposer.commit_and_propose([[1, 2, 3], [4]], dec_bf_h, [[0], [4]], [0, 0], 2)
        p_ids, p_hid, _ = dec_ctrl.propose_steps([1, 2], [0, 0], dec_seed_h, [[0], [4]], 2, seed_tokens_dev=dec_seed_t)
        p_bf_ids, p_bf_hid, _ = dec_ctrl.propose_steps([1, 2, 3, 4], [0, 0, 0, 0], dec_bf_h, [[0], [4], [8], [12]], 2)
        _unperm_bf = dec_ctrl._layer_exec.run_stage(("commit_unperm_last", "decode", 4, "bfloat16"), lambda: (lambda a, ix: a[ix]), (_bf_rep, _inv_dec), out_shardings=_rep_dec)
    assert dec_mtp_guard.report is not None and dec_mtp_guard.report.passed
    assert len(dec_mtp_guard.report.compile_events) == 0 and dec_mtp_guard.report.executable_delta == 0
    assert check_output_finite(d_np.hiddens) and d_np.hidden_lens == [2, 1] and len(d_np.draft_tokens) == 2
    assert check_output_finite(d_jx.hiddens) and d_jx.hidden_lens == [2, 1] and len(d_jx.draft_tokens) == 2
    assert check_output_finite(d_bf.hiddens) and d_bf.hidden_lens == [2, 2] and len(d_bf.draft_tokens) == 2
    assert check_output_finite(d_bf_1tok.hiddens) and d_bf_1tok.hidden_lens == [1, 1, 1, 1] and len(d_bf_1tok.draft_tokens) == 4
    assert check_output_finite(d_f32_sd.hiddens) and d_f32_sd.hidden_lens == [1, 1, 1, 1] and len(d_f32_sd.draft_tokens) == 4
    assert check_output_finite(d_bf_perm.hiddens) and d_bf_perm.hidden_lens == [3, 1] and len(d_bf_perm.draft_tokens) == 2
    assert check_output_finite(np.asarray(jax.device_get(p_hid))) and p_ids.shape[1] == 2
    assert check_output_finite(np.asarray(jax.device_get(p_bf_hid))) and p_bf_ids.shape == (4, 2)
    assert check_output_finite(np.asarray(jax.device_get(_unperm_bf), np.float32))

    # Negative control 1: default without prefill_chunk_oversized still rejects oversized prompt (bug17)
    r_strict = g53.Glm53Runner({
        **base_cfg,
        "device_indices": [0],
        "prefill_parallel_mode": "single",
        "decode_parallel_mode": "single",
        "prefill_token_buckets": [16, 32],
        "decode_buckets": [1],
        "mtp_enabled": False,
        "prefill_chunk_oversized": False,
        "async_max_in_flight": 2,
        "kv_groups": {"mla_kv": 16, "indexer_kv": 16},
    })
    r_strict.init()
    with pytest.raises(async_chain.PreEnqueueError):
        r_strict.forward({
            INPUT_TOKEN_IDS: list(range(1, 41)),
            INPUT_POSITIONS: list(range(40)),
            INPUT_CU_SEQLENS: [0, 40],
            "kv_lens": [0],
            INPUT_MODE: MODE_PREFILL,
            INPUT_BLOCK_TABLES: [[0]],
        })

    # Negative control 2: unwarmed bucket under armed guard triggers RuntimeCompileError
    with pytest.raises(RuntimeCompileError):
        trunk.plan = dataclasses.replace(trunk.plan, prefill_token_buckets=(16, 32, 64), q_chunk=64)
        r_spmd.forward({
            INPUT_TOKEN_IDS: [((k % 60) + 1) for k in range(40)],
            INPUT_POSITIONS: list(range(40)),
            INPUT_CU_SEQLENS: [0, 40],
            "kv_lens": [0],
            INPUT_MODE: MODE_PREFILL,
            INPUT_BLOCK_TABLES: [[24]],
        })
