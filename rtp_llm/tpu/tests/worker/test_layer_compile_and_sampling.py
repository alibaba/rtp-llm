# -*- coding: utf-8 -*-
"""Regression tests for Phase 1 layer_compile, compiled sampling/spec-verify, and zero-copy gqa_rpa scatter."""
from __future__ import annotations

import numpy as np

from _test_helpers import require_jax
from rtp_llm.tpu.worker.modules.attention import gqa_rpa
from rtp_llm.tpu.worker.modules.base import sampling
from rtp_llm.tpu.worker.runtime import layer_compile as lc
from rtp_llm.tpu.worker.runtime.bf16_wire import f32_to_bf16_u16

def test_compiled_layer_executor_unique_executables_donation_and_aux() -> None:
    jax, jnp, _ = require_jax(1)
    assert lc.plan_layer_groups(()) == ()
    pt = lc.plan_layer_groups(["dense_head", "gdn", "full", "gdn", "full", "gdn", "full", "tail_moe"])
    assert lc.unique_group_sigs(pt) == (("dense_head",), ("gdn", "full"), ("tail_moe",))
    n_layers, hidden = 6, 8
    groups, ex, rng = lc.plan_layer_groups(["gqa"] * n_layers), lc.CompiledLayerExecutor(jax=jax, label="unit_hom"), np.random.default_rng(17)
    ws = [jnp.asarray(rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.2) for _ in range(n_layers)]
    states = [jnp.zeros((2, hidden), jnp.float32) for _ in range(n_layers)]
    h0, bias = jnp.asarray(rng.standard_normal((2, hidden)).astype(np.float32)), jnp.asarray(np.full((hidden,), 0.05, np.float32))
    h_out, aux = ex.run_groups(h0, groups, phase="decode", bucket_key=2, get_group_weights=lambda g: ws[g.layer_indices[0]], get_group_state=lambda g: states[g.layer_indices[0]], set_group_state=lambda g, v: states.__setitem__(g.layer_indices[0], v), build_group_fn=lambda _grp: (lambda h, st, w, b: ((nh := h @ w + b), st + nh)), shared_args=(bias,), donate_argnums=(1,), aux_layers=(1, 4))
    assert ex.executable_count("decode") == 1 and ex.stats()["total_launches"] == n_layers
    ref, ref_aux = np.asarray(h0), {}
    for i in range(n_layers):
        ref = ref @ np.asarray(ws[i]) + 0.05
        if i in (1, 4):
            ref_aux[i] = ref.copy()
    np.testing.assert_allclose(np.asarray(h_out), ref, rtol=1e-5, atol=1e-5)
    for lid in (1, 4):
        np.testing.assert_allclose(np.asarray(aux[lid]), ref_aux[lid], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(states[-1]), ref, rtol=1e-5, atol=1e-5)
    hyb, ex_h = lc.plan_layer_groups(["gdn", "full"] * 3), lc.CompiledLayerExecutor(jax=jax, label="unit_hyb")
    st_h = [jnp.zeros((2, hidden), jnp.float32) for _ in hyb]
    built = ex_h.precompile_unique_groups("prefill", hyb, 4, build_group_fn=lambda _g: (lambda h, st, w: (h + w[0] + w[1], st + 1.0)), sample_args_fn=lambda g: (h0, st_h[0], (ws[g.layer_indices[0]][0], ws[g.layer_indices[1]][0])), donate_argnums=(1,))
    assert len(built) == 1 and ex_h.stats()["precompiled_executables"] == 1
    for i, g in enumerate(hyb):
        h0, st_h[i] = ex_h.call_executable(("prefill", g.sig, 4), (h0, st_h[i], (ws[g.layer_indices[0]][0], ws[g.layer_indices[1]][0])))
    assert ex_h.executable_count("prefill") == 1 and ex_h.stats()["total_launches"] == 3

def test_compiled_sampling_chunked_greedy_stochastic_and_spec_verify() -> None:
    jax, jnp, _ = require_jax(1)
    sampling.reset_sampling_compile_cache()
    rng, vocab, hidden, rows = np.random.default_rng(23), 37, 12, 3
    h_np, lm_np = rng.standard_normal((rows, hidden)).astype(np.float32), rng.standard_normal((vocab, hidden)).astype(np.float32)
    want = np.argmax(h_np @ lm_np.T, axis=-1).astype(np.int32)
    np.testing.assert_array_equal(sampling.compiled_greedy_sample_chunked(h_np, lm_np, chunk_rows=10), want)
    got_f32 = sampling.compiled_greedy_sample_chunked(jnp.asarray(h_np), jnp.asarray(lm_np), chunk_rows=10)
    assert type(got_f32).__module__.startswith(("jax", "jaxlib")) and len(sampling._COMPILED_CACHE) >= 1
    np.testing.assert_array_equal(np.asarray(got_f32), want)
    lm_u16 = f32_to_bf16_u16(lm_np)
    np.testing.assert_array_equal(np.asarray(sampling.compiled_greedy_sample_chunked(jnp.asarray(h_np), jnp.asarray(lm_u16), chunk_rows=8)), sampling.compiled_greedy_sample_chunked(h_np, lm_u16, chunk_rows=8))
    ids_g, _ = sampling.compiled_sample_tokens(jnp.asarray(h_np), jnp.asarray(lm_np), temperature=0.0, chunk_rows=12)
    np.testing.assert_array_equal(np.asarray(ids_g), want)
    k0 = jax.random.PRNGKey(99)
    toks_a, k1 = sampling.compiled_sample_tokens(jnp.asarray(h_np), jnp.asarray(lm_np), temperature=0.8, top_k=6, top_p=0.9, rng_key=k0, chunk_rows=12)
    toks_b, _ = sampling.compiled_sample_tokens(jnp.asarray(h_np), jnp.asarray(lm_np), temperature=0.8, top_k=6, top_p=0.9, rng_key=k0, chunk_rows=12)
    assert np.array_equal(np.asarray(toks_a), np.asarray(toks_b)) and not np.array_equal(np.asarray(k0), np.asarray(k1)) and np.all((np.asarray(toks_a) >= 0) & (np.asarray(toks_a) < vocab))
    lg_toks, _ = sampling.compiled_sample_tokens(jnp.asarray(h_np @ lm_np.T), temperature=0.7, top_k=5, top_p=0.85, rng_key=k1)
    assert tuple(lg_toks.shape) == (rows,) and np.all((np.asarray(lg_toks) >= 0) & (np.asarray(lg_toks) < vocab))
    vg = sampling.compiled_spec_verify_accept(jnp.asarray([[5, 6, 7, 8], [1, 9, 3, 4], [2, 2, 2, 2]], jnp.int32), jnp.asarray([[5, 6, 7], [1, 2, 3], [0, 2, 2]], jnp.int32), greedy=True)
    np.testing.assert_array_equal(np.asarray(vg["accept_counts"]), [3, 1, 0])
    np.testing.assert_array_equal(np.asarray(vg["bonus_tokens"]), [8, 9, 2])
    np.testing.assert_array_equal(np.asarray(vg["output_tokens"]), [[5, 6, 7, 8], [1, 9, -1, -1], [2, -1, -1, -1]])
    tgt_lg = jnp.asarray(rng.standard_normal((2, 4, vocab)).astype(np.float32))
    vs = sampling.compiled_spec_verify_accept(tgt_lg, jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32), draft_probs=jax.nn.softmax(tgt_lg[:, :3, :], axis=-1), rng_key=k0, greedy=False)
    np.testing.assert_array_equal(np.asarray(vs["accept_counts"]), [3, 3])
    assert tuple(vs["output_tokens"].shape) == (2, 4) and not np.array_equal(np.asarray(vs["next_rng_key"]), np.asarray(k0))

def test_gqa_rpa_mode_drop_inplace_scatter_and_xla_input_output_alias() -> None:
    jax, jnp, _ = require_jax(1)
    max_t, qh, kvh, hd, total_pages, page_size = 4, 4, 2, 8, 6, 4
    rng = np.random.default_rng(31)
    q, k, v = (jnp.asarray(rng.standard_normal((max_t, h, hd)).astype(np.float32)) for h in (qh, kvh, kvh))
    sentinel = np.full((total_pages, page_size, 2, 2, hd), 7.5, np.float32)
    kv0, kv_lens, page_idx, cu_q, dist = jnp.asarray(sentinel), jnp.asarray([3, 1], jnp.int32), jnp.asarray([1, 2, -1, -1], jnp.int32), jnp.asarray([0, 3, 4], jnp.int32), jnp.asarray([0, 0, 1], jnp.int32)
    jfn = jax.jit(lambda qq, kk, vv, kv, kl, pi, cq, ds: gqa_rpa.rpa_paged_attention_jax(qq, kk, vv, kv, kl, pi, cq, ds, sm_scale=hd ** -0.5), donate_argnums=(3,))
    compiled = jfn.lower(q, k, v, kv0, kv_lens, page_idx, cu_q, dist).compile()
    assert "input_output_alias" in compiled.as_text()
    out, kv1 = compiled(q, k, v, kv0, kv_lens, page_idx, cu_q, dist)
    assert kv0.is_deleted()
    kv1_np = np.asarray(kv1)
    for pg in (0, 2, 3, 4, 5):
        np.testing.assert_array_equal(kv1_np[pg], sentinel[pg])
    np.testing.assert_array_equal(kv1_np[1, 3], sentinel[1, 3])
    np.testing.assert_allclose(kv1_np[1, :3, :, 0, :], np.asarray(k)[:3], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(kv1_np[1, :3, :, 1, :], np.asarray(v)[:3], rtol=1e-6, atol=1e-6)
    q_np, k_np, v_np = np.asarray(q)[:3].reshape(3, kvh, qh // kvh, hd), np.asarray(k)[:3], np.asarray(v)[:3]
    sc = np.where(np.tril(np.ones((3, 3), bool))[:, None, None, :], np.einsum("tkgd,skd->tkgs", q_np, k_np) * (hd ** -0.5), -1e30)
    pr = np.exp(sc - sc.max(axis=-1, keepdims=True))
    pr /= pr.sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(np.asarray(out)[:3], np.einsum("tkgs,skd->tkgd", pr, v_np).reshape(3, qh, hd), rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(np.asarray(out)[3], np.zeros((qh, hd), np.float32))


def test_gqa_rpa_rejects_mismatched_kv_dtype() -> None:
    import pytest

    jax, jnp, _ = require_jax(1)
    max_t, qh, kvh, hd, total_pages, page_size = 4, 4, 2, 8, 6, 4
    q_bf16 = jnp.zeros((max_t, qh, hd), jnp.bfloat16)
    k_f32 = jnp.zeros((max_t, kvh, hd), jnp.float32)
    v_f32 = jnp.zeros((max_t, kvh, hd), jnp.float32)
    k_bf16 = jnp.zeros((max_t, kvh, hd), jnp.bfloat16)
    v_bf16 = jnp.zeros((max_t, kvh, hd), jnp.bfloat16)
    kv_bf16 = jnp.zeros((total_pages, page_size, kvh, 2, hd), jnp.bfloat16)
    kl = jnp.asarray([2, 0], jnp.int32)
    pi = jnp.asarray([1, -1, -1, -1], jnp.int32)
    cq = jnp.asarray([0, 2, 2], jnp.int32)
    ds = jnp.asarray([0, 0, 1], jnp.int32)

    for upd in (True, False):
        with pytest.raises(ValueError, match="kv_cache\\.dtype"):
            gqa_rpa.rpa_paged_attention_jax(q_bf16, k_f32, v_bf16, kv_bf16, kl, pi, cq, ds, update_kv_cache=upd)
        with pytest.raises(ValueError, match="kv_cache\\.dtype"):
            gqa_rpa.rpa_paged_attention_jax(q_bf16, k_bf16, v_f32, kv_bf16, kl, pi, cq, ds, update_kv_cache=upd)
        out, _ = gqa_rpa.rpa_paged_attention_jax(q_bf16, k_bf16, v_bf16, kv_bf16, kl, pi, cq, ds, update_kv_cache=upd)
        assert out.dtype == jnp.bfloat16
