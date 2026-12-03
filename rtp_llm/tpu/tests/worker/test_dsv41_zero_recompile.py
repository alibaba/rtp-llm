# -*- coding: utf-8 -*-
"""Standalone 8-device CPU-JAX tests for DSV4.1 P3 Zero-Recompile + High-MFU Prefill."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from rtp_llm.tpu.tests.worker._prefill_zero_recompile_harness import (
    ALL_REGIMES, REGIME_CACHE_REUSE, REGIME_LONG_CHUNKED, REGIME_PURE_COLD,
    RegimeProbeCase, build_standard_three_regime_cases, check_output_finite, run_three_regime_verification,
)
from rtp_llm.tpu.tests.worker._test_helpers import cos_sim, require_jax, wire_f32
from rtp_llm.tpu.worker.core.prefill_contract import (
    DEFAULT_PREFILL_Q_BUCKETS, DEFAULT_S_MAX, Q_CHUNK, PrefillContractSpec,
    ZeroRecompileGuard, align_to, build_prefill_contract_spec, compute_p_max,
)
from rtp_llm.tpu.worker.models.dsv41 import (
    DEFAULT_DECODE_BUCKETS, DEFAULT_PREFILL_Q_CHUNK, DEFAULT_PREFILL_S_MAX,
    Dsv41ModelParams, Dsv41Runner, Dsv41SliceConfig, Dsv41Tp20JitRuntime, Dsv41ZeroBufCache,
    build_dsv41_spmd_plan, init_spmd_pools, migrate_all_dp_pages_device, prepare_spmd_inputs,
    resolve_tp20_jit_config, ring_q_swa_and_sparse_attn, run_spmd_stage_step,
    select_paged_topk_prefill, shard_stage_weights, write_global_kv_and_csa_first, write_swa_kv_first,
)
from rtp_llm.tpu.worker.runtime import bf16_wire as bfw, spmd_mesh as sp

_DSV41_DIR = Path(__file__).resolve().parents[2] / "worker" / "models" / "dsv41"
_BANNED_BUILTINS = {"isinstance", "getattr", "hasattr", "setattr", "vars", "issubclass"}
_BANNED_MODULES = {"jax", "numpy", "torch", "torchax"}


def _build_tiny_dsv41_model_dir(tmp_path: Path, *, block_size: int = 16) -> Tuple[str, Dict[str, Any]]:
    hidden, num_heads, head_dim, q_lora, rope_dim = 64, 8, 32, 16, 16
    o_groups, o_lora, idx_heads, idx_dim, idx_topk = 8, 4, 8, 16, 4
    swa_win, vocab, hc_mult, n_exp, moe_inter, topk_exp = 24, 128, 2, 8, 16, 2
    ratios = [2, 1]  # L0: ratio=2 kv_source+index_source, L1: ratio=1 kv_source+index_source

    cfg_json = {
        "num_hidden_layers": 2, "compress_ratios": ratios,
        "kv_source_layer_ids": [0, 1], "index_source_layer_ids": [0, 1],
        "engram_layer_ids": [], "candidate_source_layer_id": 0,
        "n_routed_experts": n_exp, "num_nextn_predict_layers": 0,
        "hidden_size": hidden, "num_attention_heads": num_heads, "qk_head_dim": head_dim,
        "q_lora_rank": q_lora, "qk_rope_head_dim": rope_dim, "o_lora_rank": o_lora, "o_groups": o_groups,
        "index_n_heads": idx_heads, "index_head_dim": idx_dim, "index_topk": idx_topk,
        "sliding_window": swa_win, "vocab_size": vocab, "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0, "compress_rope_theta": 10000.0,
        "rope_scaling": {"factor": 1.0, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 4096},
        "hc_mult": hc_mult, "hc_sinkhorn_iters": 2, "hc_eps": 1e-6,
        "n_shared_experts": 1, "num_experts_per_tok": topk_exp, "moe_intermediate_size": moe_inter,
        "routed_scaling_factor": 1.5, "swiglu_limit": 10.0, "scoring_func": "sqrtsoftplus", "norm_topk_prob": True,
    }
    model_dir = tmp_path / "dsv41_tiny"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(cfg_json), encoding="utf-8")

    rng = np.random.default_rng(2026)

    def _w(shape: Tuple[int, ...], scale: float = 0.05) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    hc_w = 2 * hc_mult + hc_mult * hc_mult
    layers_w: List[Dict[str, Any]] = []
    for lid in range(2):
        ratio = ratios[lid]
        layer_d: Dict[str, Any] = {
            "layer_id": lid,
            "ratio": ratio,
            "roles": f"SWA+ratio-{ratio}+kv_source+index_source",
            "attn": {
                "wq_a": _w((q_lora, hidden)),
                "q_norm": np.ones((q_lora,), dtype=np.float32),
                "wq_b": _w((num_heads * head_dim, q_lora)),
                "wkv": _w((head_dim, hidden)),
                "kv_norm": np.ones((head_dim,), dtype=np.float32),
                "wo_a": _w((o_groups * o_lora, (num_heads * head_dim) // o_groups)),
                "wo_b": _w((hidden, o_groups * o_lora)),
                "sink": np.full((num_heads,), -2.0, dtype=np.float32),
            },
            "norms": {
                "attn_norm": np.ones((hidden,), dtype=np.float32),
                "ffn_norm": np.ones((hidden,), dtype=np.float32),
            },
            "hc": {
                "attn_fn": _w((hc_w, hc_mult * hidden)),
                "attn_scale": np.ones((3,), dtype=np.float32) * 0.25,
                "attn_base": np.zeros((hc_w,), dtype=np.float32),
                "ffn_fn": _w((hc_w, hc_mult * hidden)),
                "ffn_scale": np.ones((3,), dtype=np.float32) * 0.25,
                "ffn_base": np.zeros((hc_w,), dtype=np.float32),
            },
            "ffn": {
                "gate": _w((n_exp, hidden)),
                "gate_bias": np.zeros((n_exp,), dtype=np.float32),
                "shared": (_w((moe_inter, hidden)), _w((moe_inter, hidden)), _w((hidden, moe_inter))),
                "w1": _w((n_exp, moe_inter, hidden)),
                "w3": _w((n_exp, moe_inter, hidden)),
                "w2": _w((n_exp, hidden, moe_inter)),
            },
        }
        if ratio > 0:
            comp_d: Dict[str, Any] = {
                "wkv": _w((head_dim, hidden)),
                "norm": np.ones((head_dim,), dtype=np.float32),
            }
            if ratio == 2:
                comp_d["wgate"] = _w((1, hidden))
            layer_d["compressor"] = comp_d
            layer_d["indexer"] = {
                "wq_b": _w((idx_heads * idx_dim, q_lora), scale=0.35),
                "weights_proj": (np.abs(_w((idx_heads, hidden), scale=0.25)) + 0.1).astype(np.float32),
                "wk": _w((idx_dim, head_dim), scale=0.25),
                "k_norm": np.ones((idx_dim,), dtype=np.float32),
            }
        layers_w.append(layer_d)

    syn = {
        "layers": layers_w,
        "embed": _w((vocab, hidden), scale=0.1),
        "final_norm": np.ones((hidden,), dtype=np.float32),
        "lm_head": _w((vocab, hidden), scale=0.05),
    }
    return str(model_dir), syn


def _runner_cfg(
    model_dir: str, syn: Dict[str, Any], *, parallel_mode: str = "cp_ep",
    prefill_buckets: Tuple[int, ...] = (16, 32, 64, 128), decode_buckets: Tuple[int, ...] = (8,),
    s_max: int = 4, q_chunk: int = 128, max_model_len: int = 256, block_size: int = 16,
    num_blocks: int = 128, async_enabled: bool = False, is_first_stage: bool = True,
    is_last_stage: bool = True, warmup_matrix: bool = True,
) -> Dict[str, Any]:
    return {
        "model_path": model_dir, "_synthetic_stage_weights": syn, "full_model": True, "layers": [0, 1],
        "is_first_stage": is_first_stage, "is_last_stage": is_last_stage, "spmd_parallel": True,
        "prefill_parallel_mode": parallel_mode,
        "decode_parallel_mode": "dp_ep" if parallel_mode == "cp_ep" else parallel_mode,
        "cp_size": 8 if parallel_mode == "cp_ep" else 1, "tp_size": 8 if parallel_mode == "tp_ep" else 1,
        "dp_size": 8 if parallel_mode == "cp_ep" else 1, "block_size": block_size, "num_blocks": num_blocks,
        "spmd_blocks_per_rank": max(4, num_blocks // 8), "max_model_len": max_model_len,
        "prefill_s_max": s_max, "prefill_p_max": compute_p_max(max_model_len, block_size, kv_num_blocks=num_blocks),
        "prefill_q_chunk": q_chunk, "prefill_token_buckets": list(prefill_buckets),
        "decode_buckets": list(decode_buckets), "tp20_jit_buckets": True, "warmup_matrix": warmup_matrix,
        "async_enabled": async_enabled, "assert_no_runtime_compile": True,
    }


def _block_table_for(slots: Sequence[int], seq_lens: Sequence[int], q_lens: Sequence[int], p_max: int, block_size: int) -> np.ndarray:
    bt = np.full((len(slots), p_max), -1, dtype=np.int32)
    for i, (sl, s_len, q_len) in enumerate(zip(slots, seq_lens, q_lens)):
        n_pg = max(1, (int(s_len) + int(q_len) + block_size - 1) // block_size)
        base = int(sl) * p_max
        for j in range(min(p_max, n_pg)):
            bt[i, j] = base + j
    return bt


def _run_prefill_case_on_runner(runner: Dsv41Runner, case: RegimeProbeCase, *, block_size: int = 16, q_chunk: int = 128) -> Any:
    rng = np.random.default_rng(sum(ord(c) for c in case.name))
    tot_q = sum(int(q) for q in case.q_lens)
    tokens = rng.integers(1, 120, size=(tot_q,), dtype=np.int32)
    pos_list: List[np.ndarray] = []
    cu_q: List[int] = [0]
    p_max = runner._spmd_plan.prefill_p_max
    for s_len, q_len in zip(case.seq_lens, case.q_lens):
        pos_list.append(np.arange(int(s_len), int(s_len) + int(q_len), dtype=np.int32))
        cu_q.append(cu_q[-1] + int(q_len))
    bt = _block_table_for(case.slot_ids, case.seq_lens, case.q_lens, p_max, block_size)
    inputs: Dict[str, Any] = {
        "phase": "prefill",
        "token_ids": tokens,
        "positions": np.concatenate(pos_list, axis=0),
        "cu_q": cu_q,
        "seq_lens": list(case.seq_lens),
        "q_lens": list(case.q_lens),
        "block_tables": bt,
        "slot_indices": list(case.slot_ids),
        "last_only": bool(case.last_only),
    }
    res = runner.forward(inputs)
    h_np = wire_f32(res["hidden_states"])
    return np.asarray(h_np, dtype=np.float32)


def _reference_write_and_attn_single_seq(
    jax: Any, lax: Any, jnp: Any,
    *,
    h_full: Any, q_a_full: Any, q_rot_full: Any, k_rot_full: Any,
    comp_w: Any, idx_w: Any, cos_full: Any, sin_full: Any,
    ratio: int, params: Any, swa_win: int, sink: Any,
) -> Any:
    """Pure unsharded single-sequence dense reference for SWA + ratio-2 CSA + sparse DSA."""
    t_tot, hd, rd = int(q_rot_full.shape[0]), int(params.head_dim), int(params.qk_rope_head_dim)
    qh, eps = int(params.num_q_heads), float(params.rms_norm_eps)
    ar_t = jnp.arange(t_tot, dtype=jnp.int32)

    # SWA causal logits
    scale = jnp.float32(1.0 / np.sqrt(float(hd)))
    swa_sc = jnp.einsum("qhd,kd->hqk", q_rot_full.astype(jnp.float32), k_rot_full.astype(jnp.float32)) * scale
    swa_ok = (ar_t[:, None] >= ar_t[None, :]) & ((ar_t[:, None] - ar_t[None, :]) < int(swa_win))

    if ratio == 2:
        from rtp_llm.tpu.worker.modules.base import linear as base_linear, norms as base_norms, rope as base_rope

        # Unsharded sequential ratio-2 CSA across full sequence (matching dsa_paged_attn dot_general + rms_norm precision)
        h_b = h_full.astype(jnp.bfloat16)
        vals = lax.dot_general(h_b, comp_w.wkv.astype(jnp.bfloat16), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
        scs = lax.dot_general(h_b, comp_w.wgate.astype(jnp.bfloat16), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
        ev_idx = jnp.arange(0, t_tot, 2, dtype=jnp.int32)
        od_idx = ev_idx + 1
        pv = jnp.stack([vals[ev_idx], vals[od_idx]], axis=1)
        ps = jnp.stack([scs[ev_idx], scs[od_idx]], axis=1)
        ew = jnp.exp(ps - jnp.max(ps, axis=1, keepdims=True))
        lat = base_norms.rms_norm(jnp.sum(pv * (ew / jnp.sum(ew, axis=1, keepdims=True)), axis=1), comp_w.norm, eps=eps, cast_before_scale=True, out_dtype=jnp.bfloat16)

        g_k = base_rope.apply_tail_rope(lat, cos_full[ev_idx], sin_full[ev_idx], rd, inverse=False)
        ik_raw = lax.dot_general(lat, comp_w.wk.astype(jnp.bfloat16), (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        idx_k = base_rope.apply_tail_rope(base_norms.rms_norm(ik_raw, comp_w.k_norm, eps=eps, cast_before_scale=True, out_dtype=jnp.bfloat16), cos_full[ev_idx], sin_full[ev_idx], rd, inverse=False)

        # Indexer Top-K over compressed slots (matching select_paged_topk_prefill)
        qi = base_rope.apply_tail_rope(base_linear.fast_linear_tpu(q_a_full, idx_w.wq_b, idx_w.wq_b_scale, out_dtype=q_a_full.dtype).reshape(t_tot, int(params.indexer_heads), int(params.indexer_head_dim)), cos_full, sin_full, rd)
        wi = base_linear.fast_linear_tpu(h_full, idx_w.weights_proj, out_dtype=jnp.float32) * jnp.float32((int(params.indexer_head_dim) * int(params.indexer_heads)) ** -0.5)
        raw_i = lax.dot_general(qi.astype(jnp.float32), idx_k.astype(jnp.float32), (((2,), (1,)), ((), ())), preferred_element_type=jnp.float32)
        logits_i = jnp.sum(jax.nn.relu(raw_i) * wi[:, :, None], axis=1)
        n_slots = t_tot // 2
        caus_lim = (ar_t + 1) // 2
        slot_ar = jnp.arange(n_slots, dtype=jnp.int32)
        ok_i = slot_ar[None, :] < caus_lim[:, None]
        k_top = min(int(params.index_topk), n_slots)
        _, top_ids = lax.top_k(jnp.where(ok_i, logits_i, jnp.float32(-jnp.inf)), k_top)
        sel_g = jnp.zeros((t_tot, n_slots), dtype=bool).at[ar_t[:, None], top_ids].set(True) & ok_i
        g_sc = jnp.einsum("qhd,sd->hqs", q_rot_full.astype(jnp.float32), g_k.astype(jnp.float32)) * scale

        # Combine SWA + sparse global + sink softmax
        all_sc = jnp.concatenate([swa_sc, g_sc], axis=-1)
        all_ok = jnp.concatenate([swa_ok, sel_g], axis=-1)[None, :, :]
        all_v = jnp.concatenate(
            [
                jnp.broadcast_to(k_rot_full.astype(jnp.float32)[None, :, :], (qh, t_tot, hd)),
                jnp.broadcast_to(g_k.astype(jnp.float32)[None, :, :], (qh, n_slots, hd)),
            ],
            axis=1,
        )
    else:
        all_sc = swa_sc
        all_ok = swa_ok[None, :, :]
        all_v = jnp.broadcast_to(k_rot_full.astype(jnp.float32)[None, :, :], (qh, t_tot, hd))

    neg = jnp.float32(-1e30)
    lg = jnp.where(all_ok, all_sc, neg)
    m_all = jnp.maximum(jnp.max(lg, axis=-1), sink.astype(jnp.float32)[:, None])
    pw = jnp.where(all_ok, jnp.exp(lg - m_all[:, :, None]), jnp.float32(0.0))
    den = jnp.sum(pw, axis=-1) + jnp.exp(sink.astype(jnp.float32)[:, None] - m_all)
    out = jnp.einsum("hqk,hkd->qhd", pw, all_v) / jnp.maximum(den.T[:, :, None], jnp.float32(1e-12))
    return out


# ---------------------------------------------------------------------------
# D5 Test 1: Contract, Buckets, & Clean-Room Static AST Checks
# ---------------------------------------------------------------------------
def test_dsv41_prefill_contract_and_buckets() -> None:
    assert DEFAULT_PREFILL_Q_BUCKETS == (512, 1024, 2048, 4096)
    assert Q_CHUNK == 4096 and DEFAULT_PREFILL_Q_CHUNK == 4096
    assert DEFAULT_PREFILL_S_MAX == DEFAULT_S_MAX == 8
    assert DEFAULT_DECODE_BUCKETS == (1, 2, 4, 8, 16)

    tp20 = resolve_tp20_jit_config({})
    assert tp20.prefill_token_buckets == DEFAULT_PREFILL_Q_BUCKETS
    assert tp20.decode_buckets == DEFAULT_DECODE_BUCKETS
    assert tp20.s_max == DEFAULT_S_MAX
    assert DEFAULT_PREFILL_Q_CHUNK == Q_CHUNK

    spec = build_prefill_contract_spec(max_model_len=8192, page_size=128, kv_num_blocks=256)
    assert type(spec) is PrefillContractSpec
    assert spec.p_max == compute_p_max(8192, 128, kv_num_blocks=256)
    assert align_to(13, 6) == 18

    # Clean-room AST inspection on every file under dsv41/
    for py_file in sorted(_DSV41_DIR.glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        lines = src.splitlines()
        assert len(lines) <= 999, f"{py_file.name} exceeds 999 LOC ({len(lines)})"
        tree = ast.parse(src, filename=str(py_file))
        for node in tree.body:
            if type(node) is ast.Import:
                for alias in node.names:
                    assert alias.name.split(".")[0] not in _BANNED_MODULES, f"top-level {alias.name} in {py_file.name}"
            elif type(node) is ast.ImportFrom and node.module is not None:
                assert node.module.split(".")[0] not in _BANNED_MODULES, f"top-level {node.module} in {py_file.name}"
        for sub in ast.walk(tree):
            if type(sub) is ast.Call and type(sub.func) is ast.Name:
                assert sub.func.id not in _BANNED_BUILTINS, f"banned call {sub.func.id} in {py_file.name}"
            if type(sub) is ast.Attribute:
                assert sub.attr != "__dict__", f"banned __dict__ in {py_file.name}"

    for fname in ("dsa_paged_attn.py", "spmd_plan.py", "trunk.py", "runner.py"):
        text = (_DSV41_DIR / fname).read_text(encoding="utf-8")
        assert "has_pfx" not in text, f"has_pfx leaked in {fname}"
        assert "_gather_g" not in text, f"_gather_g leaked in {fname}"
        if fname != "trunk.py":
            assert "has_prefix" not in text, f"has_prefix leaked in {fname}"


# ---------------------------------------------------------------------------
# D5 Test 2: 8-Device CPU-JAX 3-Regime Zero-Recompile (Sync & Async Runner)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("async_enabled", [False, True])
def test_dsv41_8dev_three_regime_zero_recompile(tmp_path: Path, async_enabled: bool) -> None:
    jax, _, _ = require_jax(8)
    model_dir, syn = _build_tiny_dsv41_model_dir(tmp_path)
    q_buckets = (16, 32, 64, 128)
    cfg = _runner_cfg(
        model_dir, syn,
        parallel_mode="cp_ep", prefill_buckets=q_buckets, decode_buckets=(8,),
        s_max=4, q_chunk=128, max_model_len=256, block_size=16, num_blocks=128,
        async_enabled=async_enabled, warmup_matrix=True,
    )
    runner = Dsv41Runner(cfg)
    runner.init()
    rt = runner._tp20_rt
    assert rt is not None and rt.warmup_done
    assert set(ALL_REGIMES) == {REGIME_PURE_COLD, REGIME_CACHE_REUSE, REGIME_LONG_CHUNKED}
    # Expect <= len(q_buckets) * 4 (last_only x mm/carry unified) prefill + decode executables
    assert len(rt._jit_cache) <= len(q_buckets) * 2 + 2

    cases = build_standard_three_regime_cases(
        q_buckets=q_buckets, page_size=16, s_max=4, hit_lens=(5, 16, 37), long_tokens=150,
    )
    contract = build_prefill_contract_spec(q_buckets=q_buckets, s_max=4, max_model_len=256, page_size=16, kv_num_blocks=128)

    def _step(c: RegimeProbeCase) -> Any:
        out = _run_prefill_case_on_runner(runner, c, block_size=16, q_chunk=128)
        exp_rows = len(c.q_lens) if c.last_only else sum(c.q_lens)
        assert out.shape == (exp_rows, int(runner.params.hidden_size))
        return out

    summary = run_three_regime_verification(
        step_fn=_step,
        cases=cases,
        jax_mod=jax,
        layer_exec=runner.layer_exec,
        count_executables=lambda: len(rt._jit_cache),
        jit_fns=list(rt._jit_cache.values()),
        contract=contract,
        strict=True,
        require_all_regimes=True,
        check_finite=True,
    )
    assert summary.all_passed, f"3-regime summary failed: {summary}"
    assert summary.total_compile_events == 0
    assert summary.total_executable_delta == 0


# ---------------------------------------------------------------------------
# D5 Test 3: Packed Multi-Seq Prefill (Sync + Async) & Global-Pools Migration
# ---------------------------------------------------------------------------
def test_dsv41_8dev_packed_multiseq_and_migrate(tmp_path: Path) -> None:
    jax, _, _ = require_jax(8)
    model_dir, syn = _build_tiny_dsv41_model_dir(tmp_path)
    q_buckets = (16, 32, 64, 128)

    for async_en in (False, True):
        runner = Dsv41Runner(_runner_cfg(
            model_dir, syn,
            parallel_mode="cp_ep", prefill_buckets=q_buckets, decode_buckets=(8,),
            s_max=4, q_chunk=128, max_model_len=256, block_size=16, num_blocks=128,
            async_enabled=async_en, warmup_matrix=True,
        ))
        runner.init()
        rt = runner._tp20_rt
        plan = runner._spmd_plan
        assert rt is not None and plan is not None

        # Run mixed prev_s packed batch (cold prev=0, odd reuse prev=5, cross-page reuse prev=19)
        rng = np.random.default_rng(77)
        p_max = plan.prefill_p_max
        tok_s0 = rng.integers(1, 100, size=(7,), dtype=np.int32)
        tok_s1 = rng.integers(1, 100, size=(9,), dtype=np.int32)
        tok_s2 = rng.integers(1, 100, size=(6,), dtype=np.int32)
        prev_lens = (0, 5, 19)
        q_lens = (7, 9, 6)
        slots = (0, 1, 2)
        bt = _block_table_for(slots, prev_lens, q_lens, p_max, 16)

        with ZeroRecompileGuard(jax, layer_exec=runner.layer_exec, count_executables=lambda: len(rt._jit_cache), jit_fns=list(rt._jit_cache.values()), strict=True, label=f"packed_async_{async_en}") as guard:
            # First run packed batch (full tokens)
            pack_in = {
                "phase": "prefill",
                "token_ids": np.concatenate([tok_s0, tok_s1, tok_s2]),
                "positions": np.concatenate([np.arange(0, 7, dtype=np.int32), np.arange(5, 14, dtype=np.int32), np.arange(19, 25, dtype=np.int32)]),
                "cu_q": [0, 7, 16, 22],
                "seq_lens": list(prev_lens),
                "q_lens": list(q_lens),
                "block_tables": bt,
                "slot_indices": list(slots),
                "last_only": False,
            }
            res = runner.forward(pack_in)
            h_pack = np.asarray(wire_f32(res["hidden_states"]), dtype=np.float32)
            assert h_pack.shape == (22, int(runner.params.hidden_size))
            assert check_output_finite(h_pack)

            # Also run last_only=True across packed multi-seq
            pack_last = dict(pack_in, last_only=True)
            res_l = runner.forward(pack_last)
            h_last = np.asarray(wire_f32(res_l["hidden_states"]), dtype=np.float32)
            assert h_last.shape == (3, int(runner.params.hidden_size))
            assert np.allclose(h_last[0], h_pack[6], atol=1e-2, rtol=1e-2)
            assert np.allclose(h_last[1], h_pack[15], atol=1e-2, rtol=1e-2)
            assert np.allclose(h_last[2], h_pack[21], atol=1e-2, rtol=1e-2)

            # Also run multi-slice packed batch (sum(q_lens) > q_chunk=128)
            big_q = (70, 70)
            bt_big = _block_table_for((0, 3), (0, 0), big_q, p_max, 16)
            big_in = {
                "phase": "prefill",
                "token_ids": rng.integers(1, 100, size=(140,), dtype=np.int32),
                "positions": np.concatenate([np.arange(0, 70, dtype=np.int32), np.arange(0, 70, dtype=np.int32)]),
                "cu_q": [0, 70, 140],
                "seq_lens": [0, 0],
                "q_lens": list(big_q),
                "block_tables": bt_big,
                "slot_indices": [0, 3],
                "last_only": True,
            }
            res_big = runner.forward(big_in)
            h_big = np.asarray(wire_f32(res_big["hidden_states"]), dtype=np.float32)
            assert h_big.shape == (2, int(runner.params.hidden_size))
            assert check_output_finite(h_big)
        assert guard.report is not None and guard.report.passed

    # Direct verification of migrate_all_dp_pages_device across k, v, AND global_pools[0..4]
    pools = runner._spmd_plan.spmd_pools
    assert pools is not None and pools.global_pools is not None
    src_r, dst_r = 0, 1
    src_lp, dst_lp = 2, 3
    assert src_r < int(pools.kv_ranks) and dst_r < int(pools.kv_ranks)

    # Populate distinct deterministic data on (src_r, src_lp) for k, v, and all 5 global_pools
    k0_np = np.array(sp.to_host_np(jax, pools.k[0], dtype=np.float32), copy=True)
    v0_np = np.array(sp.to_host_np(jax, pools.v[0], dtype=np.float32), copy=True)
    k0_np[src_r, src_lp] = 3.25
    v0_np[src_r, src_lp] = -1.75
    dec_mesh = runner._spmd_plan.decode_mesh
    pools.k[0] = sp.shard_array(k0_np.astype(sp.to_host_np(jax, pools.k[0]).dtype), dec_mesh, ("dp", None, None, None))
    pools.v[0] = sp.shard_array(v0_np.astype(sp.to_host_np(jax, pools.v[0]).dtype), dec_mesh, ("dp", None, None, None))

    expected_gp: List[np.ndarray] = []
    for t_idx in range(5):
        arr = np.array(sp.to_host_np(jax, pools.global_pools[t_idx][0]), copy=True)
        pat = np.arange(arr[src_r, src_lp].size, dtype=np.float32).reshape(arr[src_r, src_lp].shape) * 0.01 + (t_idx + 1)
        if arr.dtype == np.uint8:
            pat = (np.arange(arr[src_r, src_lp].size, dtype=np.uint8) % 200 + t_idx).reshape(arr[src_r, src_lp].shape)
        arr[src_r, src_lp] = pat.astype(arr.dtype)
        expected_gp.append(np.array(arr[src_r, src_lp], copy=True))
        pools.global_pools[t_idx][0] = sp.shard_array(arr, dec_mesh, ("dp", None, None, None))

    migrate_all_dp_pages_device(pools, [(src_r, src_lp, dst_r, dst_lp)])

    k_after = sp.to_host_np(jax, pools.k[0], dtype=np.float32)
    v_after = sp.to_host_np(jax, pools.v[0], dtype=np.float32)
    assert np.allclose(k_after[dst_r, dst_lp], 3.25, atol=1e-2)
    assert np.allclose(v_after[dst_r, dst_lp], -1.75, atol=1e-2)
    for t_idx in range(5):
        gp_after = sp.to_host_np(jax, pools.global_pools[t_idx][0])
        assert np.array_equal(gp_after[dst_r, dst_lp], expected_gp[t_idx]), f"global_pools[{t_idx}] did not migrate"


# ---------------------------------------------------------------------------
# D5 Test 4: MM Embeds / FutureMap / StageCarry Zero-Buffer Parity
# ---------------------------------------------------------------------------
def test_dsv41_mm_fmap_carry_zero_buffer(tmp_path: Path) -> None:
    jax, _, _ = require_jax(8)
    model_dir, syn = _build_tiny_dsv41_model_dir(tmp_path)
    q_buckets = (16, 32, 64, 128)
    cfg = _runner_cfg(
        model_dir, syn,
        parallel_mode="cp_ep", prefill_buckets=q_buckets, decode_buckets=(8,),
        s_max=4, q_chunk=128, max_model_len=256, block_size=16, num_blocks=128,
        is_first_stage=True, is_last_stage=False, warmup_matrix=False,
    )
    model_dir_obj, params = Dsv41SliceConfig.from_model_dir(model_dir), Dsv41ModelParams.from_model_dir(model_dir)
    plan = build_dsv41_spmd_plan(cfg)
    shard_stage_weights(plan, syn["layers"], embed=syn["embed"], final_norm=syn["final_norm"], lm_head=syn["lm_head"], params=params, slice_cfg=model_dir_obj)
    init_spmd_pools(plan, params, blocks_per_rank=16, block_size=16, slice_cfg=model_dir_obj)
    tp20 = resolve_tp20_jit_config(cfg)

    # First-stage runtime with future_map enabled: test MM & future_map zero-buffer parity
    rt1 = Dsv41Tp20JitRuntime(plan, params, tp20, cfg_map=cfg, is_first_stage=True, is_last_stage=False, has_future_map=True)
    fmap = sp.place_replicated(jax, np.arange(128, dtype=np.int32), plan.decode_mesh)
    rt1.warmup(future_map=fmap)

    rng = np.random.default_rng(99)
    toks = rng.integers(1, 100, size=(20,), dtype=np.int32)
    pos = np.arange(20, dtype=np.int32)
    bt = _block_table_for([0], [0], [20], plan.prefill_p_max, 16)
    mm_zeros = np.zeros((20, int(params.hidden_size)), dtype=np.float32)
    mm_nonzero = (rng.standard_normal((20, int(params.hidden_size))) * 0.25).astype(np.float32)
    mm_mask_all_false = np.zeros((20,), dtype=bool)
    mm_mask_some_true = np.arange(20) % 2 == 0

    with ZeroRecompileGuard(jax, layer_exec=rt1._layer_exec, count_executables=lambda: len(rt1._jit_cache), jit_fns=list(rt1._jit_cache.values()), strict=True, label="mm_fmap_toggle") as guard1:
        o_none = rt1.run(phase="prefill", token_ids=toks, hidden_in=None, stage_carry=None, positions=pos, block_tables=bt, cu_q=[0, 20], seq_lens=[0])
        o_zmask = rt1.run(phase="prefill", token_ids=toks, hidden_in=None, stage_carry=None, positions=pos, block_tables=bt, cu_q=[0, 20], seq_lens=[0], has_mm_embeds=True, mm_embeds=mm_zeros, mm_mask=mm_mask_all_false)
        o_mm = rt1.run(phase="prefill", token_ids=toks, hidden_in=None, stage_carry=None, positions=pos, block_tables=bt, cu_q=[0, 20], seq_lens=[0], has_mm_embeds=True, mm_embeds=mm_nonzero, mm_mask=mm_mask_some_true)
        # Also verify decode future_map None vs future_map present incurs zero recompile
        d_toks = np.zeros((4,), dtype=np.int32)
        d_pos = np.full((4,), 4, dtype=np.int32)
        d_bt = np.zeros((4, 16), dtype=np.int32)
        _ = rt1.run(phase="decode", token_ids=d_toks, hidden_in=None, stage_carry=None, positions=d_pos, block_tables=d_bt, future_map=None)
        _ = rt1.run(phase="decode", token_ids=d_toks, hidden_in=None, stage_carry=None, positions=d_pos, block_tables=d_bt, future_map=fmap)
    assert guard1.report is not None and guard1.report.passed
    assert np.allclose(o_none.hidden, o_zmask.hidden, atol=1e-4, rtol=1e-4)
    assert not np.allclose(o_none.hidden, o_mm.hidden, atol=1e-3)

    # Non-first-stage runtime: test stage_carry None vs explicit default ([1, 0, ...]) vs non-zero carry
    rt2 = Dsv41Tp20JitRuntime(plan, params, tp20, cfg_map=cfg, is_first_stage=False, is_last_stage=True, has_future_map=False)
    rt2.warmup()
    hin = (rng.standard_normal((20, int(params.hc_mult) * int(params.hidden_size))) * 0.1).astype(np.float32)
    carry_def = np.zeros((20, int(params.hc_mult)), dtype=np.float32)
    carry_def[:, 0] = 1.0
    carry_nz = np.full((20, int(params.hc_mult)), 0.4, dtype=np.float32)

    with ZeroRecompileGuard(jax, layer_exec=rt2._layer_exec, count_executables=lambda: len(rt2._jit_cache), jit_fns=list(rt2._jit_cache.values()), strict=True, label="carry_toggle") as guard2:
        r_none = rt2.run(phase="prefill", token_ids=None, hidden_in=hin, stage_carry=None, positions=pos, block_tables=bt, cu_q=[0, 20], seq_lens=[0])
        r_def = rt2.run(phase="prefill", token_ids=None, hidden_in=hin, stage_carry=carry_def, positions=pos, block_tables=bt, cu_q=[0, 20], seq_lens=[0])
        r_cnz = rt2.run(phase="prefill", token_ids=None, hidden_in=hin, stage_carry=carry_nz, positions=pos, block_tables=bt, cu_q=[0, 20], seq_lens=[0])
    assert guard2.report is not None and guard2.report.passed
    assert np.allclose(r_none.hidden, r_def.hidden, atol=1e-4, rtol=1e-4)
    assert not np.allclose(r_none.hidden, r_cnz.hidden, atol=1e-3)
    assert check_output_finite(r_cnz.hidden)


# ---------------------------------------------------------------------------
# D5 Test 5: Ring-Q + Write-KV-First + CSA Ratio-2 Boundary Numerical Parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("parallel_mode", ["cp_ep", "tp_ep"])
@pytest.mark.parametrize("split_prev", [16, 17, 19])
def test_dsv41_ring_q_and_paged_attn_numerical_parity(tmp_path: Path, parallel_mode: str, split_prev: int) -> None:
    jax, jnp, _ = require_jax(8)
    from rtp_llm.tpu.worker.modules.base import rope as base_rope

    model_dir, syn = _build_tiny_dsv41_model_dir(tmp_path)
    cfg = _runner_cfg(
        model_dir, syn,
        parallel_mode=parallel_mode, prefill_buckets=(16, 32, 64, 128), decode_buckets=(8,),
        s_max=2, q_chunk=64, max_model_len=128, block_size=16, num_blocks=128,
        warmup_matrix=False,
    )
    slice_cfg, params = Dsv41SliceConfig.from_model_dir(model_dir), Dsv41ModelParams.from_model_dir(model_dir)
    plan = build_dsv41_spmd_plan(cfg)
    shard_stage_weights(plan, syn["layers"], embed=syn["embed"], final_norm=syn["final_norm"], lm_head=syn["lm_head"], params=params, slice_cfg=slice_cfg)
    init_spmd_pools(plan, params, blocks_per_rank=16, block_size=16, slice_cfg=slice_cfg)

    from rtp_llm.tpu.worker.models.dsv41.spmd_plan import _dsv41_phase_axes

    mesh, _, cp_sz, _, tp_sz, cp_ax, tp_ax, _, _, _, pool_ax, pool_p = _dsv41_phase_axes(plan, "prefill")
    ring_sz = cp_sz if (pool_ax == "cp") else (tp_sz if pool_ax == "tp" else 1)
    lw = plan.prefill_layers[0]
    comp_w_base = plan.global_meta.prefill[0].compressor
    idx_w = plan.global_meta.prefill[0].indexer

    from rtp_llm.tpu.worker.models.dsv41.config import Dsv41CompStepWeights

    comp_w = Dsv41CompStepWeights(wkv=comp_w_base.wkv, norm=comp_w_base.norm, wgate=comp_w_base.wgate, wk=idx_w.wk, k_norm=idx_w.k_norm)

    # Full sequence of 48 tokens (even total so unsharded ratio-2 has exact pairs)
    t_tot = 48
    rng = np.random.default_rng(1234 + split_prev)
    h_np = (rng.standard_normal((t_tot, int(params.hidden_size))) * 0.25).astype(np.float32)
    q_a_np = (rng.standard_normal((t_tot, int(params.q_lora_rank))) * 0.25).astype(np.float32)
    q_rot_np = (rng.standard_normal((t_tot, int(params.num_q_heads), int(params.head_dim))) * 0.25).astype(np.float32)
    k_rot_np = (rng.standard_normal((t_tot, int(params.head_dim))) * 0.25).astype(np.float32)

    from rtp_llm.tpu.worker.models.dsv41.dsa_paged_attn import _yarn_cs

    cos_full, sin_full = _yarn_cs(jnp.arange(t_tot, dtype=jnp.int32), params, jnp)

    # Unsharded dense reference
    ref_out = np.asarray(
        _reference_write_and_attn_single_seq(
            jax, jax.lax, jnp,
            h_full=jnp.asarray(h_np), q_a_full=jnp.asarray(q_a_np),
            q_rot_full=jnp.asarray(q_rot_np), k_rot_full=jnp.asarray(k_rot_np),
            comp_w=comp_w, idx_w=idx_w, cos_full=cos_full, sin_full=sin_full,
            ratio=2, params=params, swa_win=int(params.sliding_window), sink=lw.attn.sink,
        ),
        dtype=np.float32,
    )

    # Run sharded Write-KV-First + Ring-Q in TWO sequential chunks split at `split_prev` (tests odd prev=17, 19 & even prev=16!)
    pools = plan.spmd_pools
    assert pools is not None and pools.global_pools is not None
    kp0, vp0 = pools.k[0], pools.v[0]
    gp0, ip0, cp0 = pools.global_pools[0][0], pools.global_pools[2][0], pools.global_pools[4][0]

    row_sh = (cp_ax,) if cp_ax else ()
    q_sh = (cp_ax, tp_ax, None) if (cp_ax or tp_ax) else ()
    h_sh = (cp_ax, None) if cp_ax else ()
    bt_all = np.full((2, plan.prefill_p_max), -1, dtype=np.int32)
    for j in range(4):
        bt_all[0, j] = (j * pools.blocks_per_rank) if pool_ax is not None else j  # spread blocks across ranks if sharded!
    bt_dev = sp.place_replicated(jax, bt_all, mesh, dtype=jnp.int32)

    from jax.sharding import PartitionSpec as P

    row_p = P(*row_sh)
    q_p = P(cp_ax, tp_ax, None)
    h_p = P(cp_ax, None)
    sink_p = P(tp_ax) if tp_ax else P()

    def _run_chunk(kp_i, vp_i, gp_i, ip_i, cp_i, h_c, qa_c, qr_c, kr_c, pos_c, val_c, seq_c, st_c, kvl, prevl):
        def _local(kp_l, vp_l, gp_l, ip_l, cp_l, hl, qal, qrl, krl, posl, vall, seql, stl, btl, kvll, prevll, sinkl, w_lw, w_cw, w_iw):
            from rtp_llm.tpu.worker.models.dsv41.dsa_paged_attn import _yarn_cs as _ycs

            kp_n, vp_n = write_swa_kv_first(kp_l, vp_l, krl, posl, vall, seql, btl, cp_ax=cp_ax, cp_sz=cp_sz, pool_ax=pool_ax, ring_size=ring_sz)
            gp_n, ip_n, cp_n = write_global_kv_and_csa_first(hl, w_cw, gp_l, ip_l, cp_l, posl, vall, seql, stl, btl, prevll, ratio=2, params=params, cp_ax=cp_ax, cp_sz=cp_sz, pool_ax=pool_ax, ring_size=ring_sz)
            cs_q, sn_q = _ycs(posl, params, jnp)
            tk_idx, _, _ = select_paged_topk_prefill(hl, qal, w_iw, ip_n, cs_q, sn_q, posl, vall, seql, btl, kvll, ratio=2, params=params, pool_ax=pool_ax, ring_size=ring_sz)
            ao = ring_q_swa_and_sparse_attn(qrl, kp_n, vp_n, posl, vall, seql, btl, kvll, g_pool=gp_n, topk_idx=tk_idx, ratio=2, hd=int(params.head_dim), swa_win=int(params.sliding_window), sink=sinkl, pool_ax=pool_ax, ring_size=ring_sz)
            return ao, kp_n, vp_n, gp_n, ip_n, cp_n

        in_sp = (pool_p, pool_p, pool_p, pool_p, pool_p, h_p, h_p, q_p, h_p, row_p, row_p, row_p, row_p, P(), P(), P(), sink_p, P(), P(), P())
        out_sp = (q_p, pool_p, pool_p, pool_p, pool_p, pool_p)
        return sp.shard_map_compat(jax, _local, mesh=mesh, in_specs=in_sp, out_specs=out_sp)(
            kp_i, vp_i, gp_i, ip_i, cp_i, h_c, qa_c, qr_c, kr_c, pos_c, val_c, seq_c, st_c, bt_dev, kvl, prevl, lw.attn.sink, lw, comp_w, idx_w,
        )

    chunks_out: List[np.ndarray] = []
    for c_lo, c_hi in ((0, split_prev), (split_prev, t_tot)):
        q_len = c_hi - c_lo
        t_pad = 32 if q_len <= 32 else 48
        if cp_sz > 1 and t_pad % (2 * cp_sz) != 0:
            t_pad = ((t_pad + 2 * cp_sz - 1) // (2 * cp_sz)) * (2 * cp_sz)
        pad = t_pad - q_len

        def _p0(a: np.ndarray) -> np.ndarray:
            return np.pad(a, [(0, pad)] + [(0, 0)] * (a.ndim - 1)) if pad > 0 else a

        pos_c = _p0(np.arange(c_lo, c_hi, dtype=np.int32))
        val_c = _p0(np.ones((q_len,), dtype=bool))
        seq_c = np.zeros((t_pad,), dtype=np.int32)
        st_c = _p0(np.array([i == 0 for i in range(q_len)], dtype=bool))
        h_c = _p0(h_np[c_lo:c_hi])
        qa_c = _p0(q_a_np[c_lo:c_hi])
        qr_c = _p0(q_rot_np[c_lo:c_hi])
        kr_c = _p0(k_rot_np[c_lo:c_hi])

        perm = sp.cp_zigzag_perm(t_pad, cp_sz) if (cp_sz > 1 and t_pad % (2 * cp_sz) == 0) else None
        inv_perm = sp.cp_inv_perm(perm) if perm is not None else None
        if perm is not None:
            pos_c, val_c, seq_c, st_c, h_c, qa_c, qr_c, kr_c = pos_c[perm], val_c[perm], seq_c[perm], st_c[perm], h_c[perm], qa_c[perm], qr_c[perm], kr_c[perm]

        kvl_d = sp.place_replicated(jax, np.array([c_hi, 0], dtype=np.int32), mesh, dtype=jnp.int32)
        prevl_d = sp.place_replicated(jax, np.array([c_lo, 0], dtype=np.int32), mesh, dtype=jnp.int32)
        ao, kp0, vp0, gp0, ip0, cp0 = _run_chunk(
            kp0, vp0, gp0, ip0, cp0,
            sp.shard_array(h_c, mesh, h_sh),
            sp.shard_array(qa_c, mesh, h_sh),
            sp.shard_array(qr_c, mesh, q_sh),
            sp.shard_array(kr_c, mesh, h_sh),
            sp.shard_array(pos_c, mesh, row_sh),
            sp.shard_array(val_c, mesh, row_sh),
            sp.shard_array(seq_c, mesh, row_sh),
            sp.shard_array(st_c, mesh, row_sh),
            kvl_d, prevl_d,
        )
        ao_np = sp.to_host_np(jax, ao, dtype=np.float32)
        if inv_perm is not None:
            ao_np = ao_np[inv_perm]
        chunks_out.append(ao_np[:q_len])

    sharded_full = np.concatenate(chunks_out, axis=0)
    assert sharded_full.shape == ref_out.shape
    sim = cos_sim(sharded_full, ref_out)
    assert sim > 0.995, f"cos_sim too low ({sim}) for mode={parallel_mode}, split_prev={split_prev}"
    assert np.allclose(sharded_full, ref_out, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# D5 Test 6: DP Page Migration Round-Trip (rank 0 -> rank 1 -> rank 0) Parity
# ---------------------------------------------------------------------------
def test_dsv41_dp_page_migration_roundtrip_and_slot_consistency(tmp_path: Path) -> None:
    jax, _, _ = require_jax(8)
    from rtp_llm.tpu.worker.models.dsv41.trunk import _alloc_local_page, release_spmd_blocks

    model_dir, syn = _build_tiny_dsv41_model_dir(tmp_path)
    cfg = _runner_cfg(
        model_dir, syn,
        parallel_mode="cp_ep", prefill_buckets=(16, 32, 64, 128), decode_buckets=(8,),
        s_max=4, q_chunk=128, max_model_len=256, block_size=16, num_blocks=128,
        warmup_matrix=True,
    )
    r_mig, r_ref = Dsv41Runner(cfg), Dsv41Runner(cfg)
    r_mig.init()
    r_ref.init()
    rt_mig = r_mig._tp20_rt
    plan = r_mig._spmd_plan
    assert rt_mig is not None and plan is not None and plan.spmd_pools is not None
    ppr = int(plan.spmd_pools.blocks_per_rank)

    toks = np.random.default_rng(303).integers(1, 100, size=(32,), dtype=np.int32)
    bt = np.full((1, plan.prefill_p_max), -1, dtype=np.int32)
    bt[0, 0], bt[0, 1] = 10, 11

    ref = np.asarray(wire_f32(r_ref.forward({
        "phase": "prefill", "token_ids": toks, "positions": np.arange(32, dtype=np.int32),
        "cu_q": [0, 32], "seq_lens": [0], "q_lens": [32],
        "block_tables": bt, "slot_indices": [0], "last_only": False,
    })["hidden_states"]), dtype=np.float32)

    with ZeroRecompileGuard(
        jax, layer_exec=r_mig.layer_exec,
        count_executables=lambda: len(rt_mig._jit_cache),
        jit_fns=list(rt_mig._jit_cache.values()),
        strict=True, label="dp_migration_roundtrip",
    ) as guard:
        # Step 1: slot 0 (rank 0), prev=0 -> allocates blocks 10, 11 on rank 0
        r_mig.forward({
            "phase": "prefill", "token_ids": toks[:10], "positions": np.arange(0, 10, dtype=np.int32),
            "cu_q": [0, 10], "seq_lens": [0], "q_lens": [10],
            "block_tables": bt, "slot_indices": [0], "last_only": False,
        })
        assert (0, 10) in plan.dp_by_rank and (0, 11) in plan.dp_by_rank

        # Step 2: slot 1 (rank 1), prev=10 -> migrates blocks 10, 11 to rank 1 and evicts rank 0 ownership
        r_mig.forward({
            "phase": "prefill", "token_ids": toks[10:20], "positions": np.arange(10, 20, dtype=np.int32),
            "cu_q": [0, 10], "seq_lens": [10], "q_lens": [10],
            "block_tables": bt, "slot_indices": [1], "last_only": False,
        })
        assert (1, 10) in plan.dp_by_rank and (1, 11) in plan.dp_by_rank
        assert (0, 10) not in plan.dp_by_rank and (0, 11) not in plan.dp_by_rank
        assert 10 not in plan.dp_used.get(0, {}).values() and 11 not in plan.dp_used.get(0, {}).values()

        # Step 3: slot 0 (rank 0), prev=20 -> migrates blocks 10, 11 back to rank 0 (round-trip!)
        out = np.asarray(wire_f32(r_mig.forward({
            "phase": "prefill", "token_ids": toks[20:32], "positions": np.arange(20, 32, dtype=np.int32),
            "cu_q": [0, 12], "seq_lens": [20], "q_lens": [12],
            "block_tables": bt, "slot_indices": [0], "last_only": False,
        })["hidden_states"]), dtype=np.float32)

    assert guard.report is not None and guard.report.passed
    assert guard.report.compile_events == () and guard.report.executable_delta == 0
    assert (0, 10) in plan.dp_by_rank and (0, 11) in plan.dp_by_rank
    assert (1, 10) not in plan.dp_by_rank and (1, 11) not in plan.dp_by_rank
    assert 10 not in plan.dp_used.get(1, {}).values() and 11 not in plan.dp_used.get(1, {}).values()
    max_diff = float(np.max(np.abs(out - ref[20:32])))
    assert max_diff == 0.0 or np.allclose(out, ref[20:32], atol=1e-4, rtol=1e-4), f"round-trip max_diff={max_diff}"

    # Verify release_spmd_blocks + ppr-full collision guard leaves zero stale state
    release_spmd_blocks(plan, [10, 11])
    assert 10 not in plan.dp_block_map and 11 not in plan.dp_block_map
    assert (0, 10) not in plan.dp_by_rank and (0, 11) not in plan.dp_by_rank
    assert not plan.dp_used.get(0, {})
    for bid in range(ppr):
        _alloc_local_page(plan, bid, 0, ppr)
    with pytest.raises(ValueError, match="exhausted"):
        _alloc_local_page(plan, ppr, 0, ppr)
    assert ppr not in plan.dp_block_map and (0, ppr) not in plan.dp_by_rank
    assert set(plan.dp_used[0].values()) == set(range(ppr))


# ---------------------------------------------------------------------------
# D5 Test 7: Decode -1 bt Guard, TPU StreamIndex Layout Guard, Cross-Ratio cand_bitmap
# ---------------------------------------------------------------------------
def test_dsv41_hardening_decode_neg_bt_and_cross_ratio_cand_bitmap(tmp_path: Path) -> None:
    jax, jnp, _ = require_jax(8)
    from rtp_llm.tpu.worker.models.dsv41.dsa_paged_attn import _try_tpu_streamindex_topk, decode_select_topk

    model_dir, syn = _build_tiny_dsv41_model_dir(tmp_path)
    cfg = _runner_cfg(
        model_dir, syn,
        parallel_mode="cp_ep", prefill_buckets=(16, 32, 64, 128), decode_buckets=(8,),
        s_max=4, q_chunk=128, max_model_len=256, block_size=16, num_blocks=128,
        warmup_matrix=False,
    )
    slice_cfg, params = Dsv41SliceConfig.from_model_dir(model_dir), Dsv41ModelParams.from_model_dir(model_dir)
    plan = build_dsv41_spmd_plan(cfg)
    shard_stage_weights(plan, syn["layers"], embed=syn["embed"], final_norm=syn["final_norm"], lm_head=syn["lm_head"], params=params, slice_cfg=slice_cfg)
    init_spmd_pools(plan, params, blocks_per_rank=16, block_size=16, slice_cfg=slice_cfg)

    # 1. Decode -1-padded block_tables must not allocate negative block IDs
    dec_bt = np.array([[3, 4, -1, -1] + [-1] * 12], dtype=np.int32)
    prep = prepare_spmd_inputs(
        plan, phase="decode", params=params, token_ids=np.array([5], dtype=np.int32),
        positions=np.array([20], dtype=np.int32), block_tables=dec_bt, slot_indices=np.array([0], dtype=np.int32),
        bucket_size=8,
    )
    assert prep.t_pad == 8
    assert -1 not in plan.dp_block_map and (0, -1) not in plan.dp_by_rank
    assert -1 not in plan.dp_used.get(0, {}).values()
    assert 3 in plan.dp_block_map and 4 in plan.dp_block_map

    # 2. _try_tpu_streamindex_topk rejects non-HEAD_ALONG_SUBLANE uint8 pools cleanly
    class _FakeTpuJax:
        def default_backend(self) -> str:
            return "tpu"

    bad_u8_pool = jnp.zeros((1, 4, 8, 128), dtype=jnp.uint8)
    assert _try_tpu_streamindex_topk(
        _FakeTpuJax(), jnp, jax.lax,
        jnp.zeros((16, 8, 16), jnp.float32), jnp.zeros((16, 8), jnp.float32), bad_u8_pool,
        jnp.zeros((1, 4), jnp.int32), jnp.array([16], jnp.int32),
        jnp.arange(16, dtype=jnp.int32), jnp.zeros((16,), jnp.int32), jnp.ones((16,), jnp.bool_),
        ratio=2, bs=16, k_top=4,
    ) is None

    # 3. Cross-ratio cand_bitmap (ratio=2 publisher -> ratio=1 restricted): second-half slots must obey cb_r2, not clamp to cb_r2[:, -1]
    idx_w = plan.global_meta.prefill[1].indexer
    t_loc, s_max, p_max, bs = 16, 1, 4, 16
    rng = np.random.default_rng(404)
    h_l = jnp.asarray((rng.standard_normal((t_loc, int(params.hidden_size))) * 0.2).astype(np.float32))
    q_a = jnp.asarray((rng.standard_normal((t_loc, int(params.q_lora_rank))) * 0.2).astype(np.float32))
    cos1 = jnp.ones((t_loc, int(params.qk_rope_head_dim) // 2), jnp.float32)
    sin1 = jnp.zeros((t_loc, int(params.qk_rope_head_dim) // 2), jnp.float32)
    # Build ratio=1 pool (1, ppr=16, pb=16, ihd=16) and ratio=2 cand_bitmap width = (4 * 8) // 8 = 4 blocks (vs ratio=1 8 blocks)
    i_pool_r1 = jnp.asarray((rng.standard_normal((1, 16, bs, int(params.indexer_head_dim))) * 0.3).astype(np.float32))
    cb_r2 = jnp.array([[True, True, False, True]] * t_loc, dtype=jnp.bool_)  # block 2 (ratio=1 slots 32..47) blocked; block 3 allowed
    pos_l = jnp.arange(t_loc, dtype=jnp.int32) + jnp.int32(48)
    val_l = jnp.ones((t_loc,), dtype=jnp.bool_)
    seq_l = jnp.zeros((t_loc,), dtype=jnp.int32)
    bt_r1 = jnp.array([[0, 1, 2, 3]], dtype=jnp.int32)
    kvl_r1 = jnp.array([64], dtype=jnp.int32)
    ti_pref, tv_pref, _ = select_paged_topk_prefill(
        h_l, q_a, idx_w, i_pool_r1, cos1, sin1, pos_l, val_l, seq_l, bt_r1, kvl_r1,
        ratio=1, params=params, pool_ax=None, ring_size=1, cand_mode="restricted",
        cand_bitmap=cb_r2, cand_bsz=8, cand_ratio=2,
    )
    ti_np, tv_np = np.asarray(ti_pref), np.asarray(tv_pref)
    assert np.all(tv_np)
    # Slots 32..47 map to cb_r2[:, 2] == False -> must never be selected despite cb_r2[:, 3] == True
    assert not np.any((ti_np >= 32) & (ti_np < 48)), f"blocked cross-ratio slots selected: {ti_np}"

    # Verify decode_select_topk cross-ratio cand_bitmap indexing too (n_slots=64, cb_r2 width=4)
    i_ctx_r1 = i_pool_r1[0, :4].reshape(1, 64, int(params.indexer_head_dim))
    ti_dec, tv_dec, _ = decode_select_topk(
        h_l[:1], q_a[:1], idx_w, i_ctx_r1, cos1[:1], sin1[:1],
        jnp.array([63], jnp.int32), jnp.ones((1,), jnp.bool_),
        ratio=1, params=params, cand_mode="restricted", cand_bitmap=cb_r2[:1], cand_bsz=8, cand_ratio=2,
    )
    assert np.all(np.asarray(tv_dec))
    assert not np.any((np.asarray(ti_dec) >= 32) & (np.asarray(ti_dec) < 48))


# D5 Test 8: Intra-Batch Shared-Prefix Collision (Prefill & Decode) + Same-Rank Decode + tp_ep Loop
def test_dsv41_shared_prefix_collision_prefill_and_decode(tmp_path: Path) -> None:
    jax, _, _ = require_jax(8)
    mdir, syn = _build_tiny_dsv41_model_dir(tmp_path)
    cfg = _runner_cfg(mdir, syn, parallel_mode="cp_ep", prefill_buckets=(16, 32, 64, 128), decode_buckets=(8, 16), s_max=4, q_chunk=128, max_model_len=256, block_size=16, num_blocks=128, warmup_matrix=True)
    rng = np.random.default_rng(909)
    pfx, q0, q1, q2 = rng.integers(1, 100, (16,), np.int32), rng.integers(1, 100, (6,), np.int32), rng.integers(1, 100, (6,), np.int32), rng.integers(1, 100, (8,), np.int32)
    for order in ([0, 1, 8], [1, 0, 8]):
        r_col, r_ref = Dsv41Runner(cfg), Dsv41Runner(cfg)
        r_col.init()
        r_ref.init()
        pm, ppr = r_col._spmd_plan.prefill_p_max, int(r_col._spmd_plan.spmd_pools.blocks_per_rank)
        bt_pfx, bt_ref = np.full((1, pm), -1, np.int32), np.full((1, pm), -1, np.int32)
        bt_pfx[0, 0], bt_ref[0, 0], bt_ref[0, 1] = 10, 10, 12
        for rr in (r_col, r_ref):
            rr.forward({"phase": "prefill", "token_ids": pfx, "positions": np.arange(16, dtype=np.int32), "cu_q": [0, 16], "seq_lens": [0], "q_lens": [16], "block_tables": bt_pfx, "slot_indices": [0], "last_only": False})
        ref_p = np.asarray(wire_f32(r_ref.forward({"phase": "prefill", "token_ids": q0, "positions": np.arange(16, 22, dtype=np.int32), "cu_q": [0, 6], "seq_lens": [16], "q_lens": [6], "block_tables": bt_ref, "slot_indices": [0], "last_only": False})["hidden_states"]), np.float32)
        by_slot = {0: (q0, np.arange(16, 22, dtype=np.int32), 16, [10, 12]), 1: (q1, np.arange(16, 22, dtype=np.int32), 16, [10, 13]), 8: (q2, np.arange(0, 8, dtype=np.int32), 0, [26])}
        cu_l, bt_pk = [0], np.full((3, pm), -1, np.int32)
        for idx, sl in enumerate(order):
            cu_l.append(cu_l[-1] + len(by_slot[sl][0]))
            for j, b in enumerate(by_slot[sl][3]):
                bt_pk[idx, j] = b
        rt = r_col._tp20_rt
        with ZeroRecompileGuard(jax, layer_exec=r_col.layer_exec, count_executables=lambda: len(rt._jit_cache), jit_fns=list(rt._jit_cache.values()), strict=True, label=f"pfx_col_{order}") as g_p:
            out_p = np.asarray(wire_f32(r_col.forward({"phase": "prefill", "token_ids": np.concatenate([by_slot[s][0] for s in order]), "positions": np.concatenate([by_slot[s][1] for s in order]), "cu_q": cu_l, "seq_lens": [by_slot[s][2] for s in order], "q_lens": [len(by_slot[s][0]) for s in order], "block_tables": bt_pk, "slot_indices": order, "last_only": False})["hidden_states"]), np.float32)
        assert g_p.report is not None and g_p.report.passed and g_p.report.executable_delta == 0
        i0 = order.index(0)
        assert float(np.max(np.abs(out_p[cu_l[i0] : cu_l[i0 + 1]] - ref_p))) == 0.0
        pl = r_col._spmd_plan
        assert pl.dp_by_rank == {(v // ppr, k): v for k, v in pl.dp_block_map.items()}
        assert {r: {lp: bid for (rk, bid), v in pl.dp_by_rank.items() if rk == r for lp in [v % ppr]} for r in pl.dp_used if pl.dp_used[r]} == {r: d for r, d in pl.dp_used.items() if d}
    r_dec, r_dref = Dsv41Runner(cfg), Dsv41Runner(cfg)
    for rr in (r_dec, r_dref):
        rr.init()
        bt_p = np.full((1, rr._spmd_plan.prefill_p_max), -1, np.int32)
        bt_p[0, 0] = 10
        rr.forward({"phase": "prefill", "token_ids": pfx, "positions": np.arange(16, dtype=np.int32), "cu_q": [0, 16], "seq_lens": [0], "q_lens": [16], "block_tables": bt_p, "slot_indices": [0], "last_only": False})
    d_ref = np.asarray(wire_f32(r_dref.forward({"phase": "decode", "token_ids": np.array([42], np.int32), "positions": np.array([16], np.int32), "block_tables": np.array([[10, 12]], np.int32), "slot_indices": [0]})["hidden_states"]), np.float32)
    with ZeroRecompileGuard(jax, layer_exec=r_dec.layer_exec, count_executables=lambda: len(r_dec._tp20_rt._jit_cache), jit_fns=list(r_dec._tp20_rt._jit_cache.values()), strict=True, label="dec_col") as g_d:
        d_out = np.asarray(wire_f32(r_dec.forward({"phase": "decode", "token_ids": np.array([42, 43, 44], np.int32), "positions": np.array([16, 16, 0], np.int32), "block_tables": np.array([[10, 12], [10, 13], [26, -1]], np.int32), "slot_indices": [0, 1, 8]})["hidden_states"]), np.float32)
    assert g_d.report is not None and g_d.report.passed and g_d.report.executable_delta == 0 and float(np.max(np.abs(d_out[:1] - d_ref))) == 0.0


def test_dsv41_decode_same_rank_bucket_and_tp_ep_loop(tmp_path: Path) -> None:
    jax, _, _ = require_jax(8)
    mdir, syn = _build_tiny_dsv41_model_dir(tmp_path)
    r_ok = Dsv41Runner(_runner_cfg(mdir, syn, parallel_mode="cp_ep", prefill_buckets=(16, 32), decode_buckets=(4, 8, 16), s_max=4, q_chunk=32, max_model_len=128, block_size=16, num_blocks=128, warmup_matrix=True))
    r_ok.init()
    dec_in = {"phase": "decode", "token_ids": np.array([7, 8], np.int32), "positions": np.array([1, 1], np.int32), "block_tables": np.array([[0, -1], [1, -1]], np.int32), "slot_indices": [0, 8]}
    with ZeroRecompileGuard(jax, layer_exec=r_ok.layer_exec, count_executables=lambda: len(r_ok._tp20_rt._jit_cache), jit_fns=list(r_ok._tp20_rt._jit_cache.values()), strict=True, label="dec_same_rank") as g_sr:
        out_sr = np.asarray(wire_f32(r_ok.forward(dict(dec_in))["hidden_states"]), np.float32)
    assert out_sr.shape == (2, int(r_ok.params.hidden_size)) and g_sr.report is not None and g_sr.report.passed and g_sr.report.executable_delta == 0
    r_bad = Dsv41Runner(_runner_cfg(mdir, syn, parallel_mode="cp_ep", prefill_buckets=(16, 32), decode_buckets=(8,), s_max=4, q_chunk=32, max_model_len=128, block_size=16, num_blocks=128, warmup_matrix=True))
    r_bad.init()
    with pytest.raises(ValueError, match="exceeds max bucket"):
        r_bad.forward(dict(dec_in))
    r_tp = Dsv41Runner(_runner_cfg(mdir, syn, parallel_mode="tp_ep", prefill_buckets=(16, 32), decode_buckets=(8,), s_max=4, q_chunk=32, max_model_len=128, block_size=16, num_blocks=64, warmup_matrix=True))
    r_tp.init()
    bt_tp = np.full((1, r_tp._spmd_plan.prefill_p_max), -1, dtype=np.int32)
    bt_tp[0, 0] = 0
    with ZeroRecompileGuard(jax, layer_exec=r_tp.layer_exec, count_executables=lambda: len(r_tp._tp20_rt._jit_cache), jit_fns=list(r_tp._tp20_rt._jit_cache.values()), strict=True, label="tp_ep_loop") as g_tp:
        r_tp.forward({"phase": "prefill", "token_ids": np.arange(1, 17, dtype=np.int32), "positions": np.arange(16, dtype=np.int32), "cu_q": [0, 16], "seq_lens": [0], "q_lens": [16], "block_tables": bt_tp, "slot_indices": [0], "last_only": False})
        r_tp.forward({"phase": "decode", "token_ids": np.array([5], np.int32), "positions": np.array([16], np.int32), "block_tables": np.array([[0, 1] + [-1] * 6], np.int32), "slot_indices": [0]})
        r_tp.forward({"phase": "prefill", "token_ids": np.arange(1, 13, dtype=np.int32), "positions": np.arange(17, 29, dtype=np.int32), "cu_q": [0, 12], "seq_lens": [17], "q_lens": [12], "block_tables": np.pad(np.array([[0, 1]], np.int32), ((0, 0), (0, r_tp._spmd_plan.prefill_p_max - 2)), constant_values=-1), "slot_indices": [0], "last_only": False})
    assert g_tp.report is not None and g_tp.report.passed and g_tp.report.executable_delta == 0


def test_dsv41_dp_atomicity_and_strict_bucket_order(tmp_path: Path) -> None:
    require_jax(8)
    import copy

    mdir, syn = _build_tiny_dsv41_model_dir(tmp_path)
    cfg = _runner_cfg(mdir, syn, parallel_mode="cp_ep", prefill_buckets=(16, 32), decode_buckets=(8, 16), s_max=4, q_chunk=32, max_model_len=32, block_size=16, num_blocks=16, warmup_matrix=True)
    cfg["spmd_blocks_per_rank"] = 2
    rng = np.random.default_rng(909)
    tok32 = rng.integers(1, 100, (32,), np.int32)
    for phase in ("prefill", "decode"):
        r_ex, r_ref = Dsv41Runner(cfg), Dsv41Runner(cfg)
        r_ex.init()
        r_ref.init()
        pm = r_ex._spmd_plan.prefill_p_max
        bt0 = np.full((1, pm), -1, np.int32)
        bt0[0, 0], bt0[0, 1] = 10, 11
        for rr in (r_ex, r_ref):
            rr.forward({"phase": "prefill", "token_ids": tok32, "positions": np.arange(32, dtype=np.int32), "cu_q": [0, 32], "seq_lens": [0], "q_lens": [32], "block_tables": bt0, "slot_indices": [0], "last_only": False})
        snap = (copy.deepcopy(r_ex._spmd_plan.dp_block_map), copy.deepcopy(r_ex._spmd_plan.dp_by_rank), copy.deepcopy(r_ex._spmd_plan.dp_used))
        if phase == "prefill":
            bt_fail = np.full((2, pm), -1, np.int32)
            bt_fail[0, 0], bt_fail[1, 0] = 10, 12
            with pytest.raises(ValueError, match="exhausted"):
                r_ex.forward({"phase": "prefill", "token_ids": tok32[:16], "positions": np.concatenate([np.arange(16, 24, dtype=np.int32), np.arange(0, 8, dtype=np.int32)]), "cu_q": [0, 8, 16], "seq_lens": [16, 0], "q_lens": [8, 8], "block_tables": bt_fail, "slot_indices": [1, 8], "last_only": False})
            assert (r_ex._spmd_plan.dp_block_map, r_ex._spmd_plan.dp_by_rank, r_ex._spmd_plan.dp_used) == snap
            bt1 = np.full((1, pm), -1, np.int32)
            bt1[0, 0] = 10
            q_ok = {"phase": "prefill", "token_ids": tok32[:4], "positions": np.arange(16, 20, dtype=np.int32), "cu_q": [0, 4], "seq_lens": [16], "q_lens": [4], "block_tables": bt1, "slot_indices": [1], "last_only": False}
        else:
            with pytest.raises(ValueError, match="exhausted"):
                r_ex.forward({"phase": "decode", "token_ids": np.array([5, 6], np.int32), "positions": np.array([16, 0], np.int32), "block_tables": np.array([[10, -1], [12, -1]], np.int32), "slot_indices": [1, 8]})
            assert (r_ex._spmd_plan.dp_block_map, r_ex._spmd_plan.dp_by_rank, r_ex._spmd_plan.dp_used) == snap
            q_ok = {"phase": "decode", "token_ids": np.array([5], np.int32), "positions": np.array([16], np.int32), "block_tables": np.array([[10, -1]], np.int32), "slot_indices": [1]}
        ref_out = np.asarray(wire_f32(r_ref.forward(dict(q_ok))["hidden_states"]), np.float32)
        got_out = np.asarray(wire_f32(r_ex.forward(dict(q_ok))["hidden_states"]), np.float32)
        assert float(np.max(np.abs(got_out - ref_out))) == 0.0
    # Misaligned strict_bucket must fail before allocating/migrating DP pages in both decode and prefill
    cfg_m = _runner_cfg(mdir, syn, parallel_mode="cp_ep", prefill_buckets=(16,), decode_buckets=(12,), s_max=4, q_chunk=32, max_model_len=32, block_size=16, num_blocks=16, warmup_matrix=False)
    cfg_m["assert_no_runtime_compile"] = False
    r_mis = Dsv41Runner(cfg_m)
    r_mis.init()
    plan_m = r_mis._spmd_plan
    assert plan_m is not None
    bt_m = np.full((1, plan_m.prefill_p_max), -1, np.int32)
    bt_m[0, 0] = 10
    r_mis.forward({"phase": "prefill", "token_ids": tok32[:16], "positions": np.arange(16, dtype=np.int32), "cu_q": [0, 16], "seq_lens": [0], "q_lens": [16], "block_tables": bt_m, "slot_indices": [0], "last_only": False})
    snap_m = (copy.deepcopy(plan_m.dp_block_map), copy.deepcopy(plan_m.dp_by_rank), copy.deepcopy(plan_m.dp_used))
    with pytest.raises(ValueError, match="selected bucket_size=12"):
        r_mis.forward({"phase": "decode", "token_ids": np.array([5], np.int32), "positions": np.array([16], np.int32), "block_tables": np.array([[10, -1]], np.int32), "slot_indices": [1]})
    assert (plan_m.dp_block_map, plan_m.dp_by_rank, plan_m.dp_used) == snap_m
    with pytest.raises(ValueError, match="selected bucket_size=20"):
        run_spmd_stage_step(plan_m, phase="prefill", params=r_mis.params, token_ids=tok32[:16], positions=np.arange(16, dtype=np.int32), cu_q=[0, 16], seq_lens=[0], block_tables=bt_m, slot_indices=[1], bucket_size=20, strict_bucket=True)
    assert (plan_m.dp_block_map, plan_m.dp_by_rank, plan_m.dp_used) == snap_m
