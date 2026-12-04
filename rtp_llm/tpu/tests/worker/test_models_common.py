# -*- coding: utf-8 -*-
"""Clean-room zero-JAX import contract across all 8 models & subpackages plus core runtime/multimodal invariants."""

from __future__ import annotations

import inspect
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from _test_helpers import require_jax, run_py_snippet, write_st
from rtp_llm.tpu.protocol import (
    AUX_HIDDEN_STATES_KEY,
    INPUT_MODE,
    INPUT_Q_LENS,
    INPUT_TOKEN_IDS,
    MODE_DECODE,
    MODE_MIXED,
    MODE_PREFILL,
    WorkerError,
    WorkerRemoteError,
    WorkerRequestError,
)
from rtp_llm.tpu.worker.modules.base import multimodal as mm_mod
from rtp_llm.tpu.worker.modules.base import norms, rope
from rtp_llm.tpu.worker.modules.speculative import dspark, mtp
from rtp_llm.tpu.worker.quant import fp8, mxfp
from rtp_llm.tpu.worker.runtime import (
    async_chain,
    batch_meta as fm,
    bf16_wire,
    kv_pools,
    pd_wire as kwu,
    runner_base,
    spmd_mesh,
)
from rtp_llm.tpu.worker.weights import spec_bind as w_mod

PAGE, NPAGES = 128, 64
_ACCEPT = (
    ([0, 1, 2], [10, 20], [[0], [1]], [1, 1], MODE_DECODE, {}),
    ([0, 5, 7], [10, 20], [[0], [2, 3]], [5, 2], MODE_MIXED, {}),
    ([0, 200], [0], [[0, 1]], [200], MODE_PREFILL, {}),
    ([0], [], [], None, MODE_DECODE, {}),
    ([0, 1], [127], [[0]], [1], MODE_DECODE, {}),
)
_REJECT = (
    ([0, 1], [10, 20], [[0], [1]], [1, 1], MODE_DECODE, {}),
    ([1, 1, 2], [10, 20], [[0], [1]], [1, 1], MODE_DECODE, {}),
    ([0, 1, 2], [10, 20], [[0], [1]], [1, 1], MODE_DECODE, {"total_tokens": 5}),
    ([0, 1], [128], [[0]], [1], MODE_DECODE, {}),
    ([0, 5], [10], [[]], [5], MODE_PREFILL, {}),
    ([0, 1], [10], [[100]], [1], MODE_DECODE, {}),
    ([0, 1], [10], [[-1]], [1], MODE_DECODE, {}),
    ([0, 1], [10], [[0]], ["x"], MODE_DECODE, {}),
)

_CLEAN_ROOM_MODULES = (
    "runtime.batch_meta", "runtime.kv_pools", "runtime.pd_wire", "runtime.bf16_wire",
    "runtime.async_chain", "runtime.async_spec_pipeline", "runtime.spmd_mesh",
    "runtime.layer_compile", "runtime.spmd_runner", "runtime.distributed",
    "multi_node_spmd", "spmd_async_proxy", "server_helpers",
    "kernels.nvfp4_moe", "kernels.mxfp_moe", "kernels.moe_decode", "kernels.gmm._pallas_gmm_common",
    "vit", "modules.base.sampling", "modules.base.multimodal",
    "quant.fp8", "quant.mxfp", "weights.spec_bind", "weights.ple_mmap", "weights.ple_device",
    "modules.speculative.mtp", "modules.speculative.mtp_mixin", "modules.speculative.dspark",
    "models", "models.qwen3", "models.dsv32", "models.dsv41", "models.glm5", "models.glm53",
    "models.qwen35", "models.qwen35.config", "models.qwen35.weights", "models.qwen35.pools",
    "models.qwen35.batching", "models.qwen35.exec_prefill", "models.qwen35.exec_decode",
    "models.qwen38", "models.qwen38.config", "models.qwen38.batch_types", "models.qwen38.pd_kv_wire",
    "models.qwen38.rs_rollback", "models.qwen38.qsa_ops", "models.qwen38.prefix_ckpt",
    "models.qwen38.pools_store", "models.qwen38.weights_pools", "models.qwen38.weight_patterns",
    "models.kimi", "models.kimi.config", "models.kimi.weights", "models.kimi.ops",
    "models.kimi.exec_spmd", "models.kimi.mtp", "models.kimi.runner",
)


def test_models_common_clean_room_imports_and_core_contracts(tmp_path) -> None:
    """Verify clean-room zero-JAX imports across all 8 models & subpackages plus core runtime/MM/RoPE/wire invariants."""
    assert WorkerRemoteError in WorkerRequestError.__mro__ and WorkerError in WorkerRemoteError.__mro__
    for cu, sl, bt, ql, mode, kw in _ACCEPT:
        fm.validate_forward_meta(cu, sl, bt, ql, mode, **{"page_size": PAGE, "num_pages": NPAGES, **kw})
    for cu, sl, bt, ql, mode, kw in _REJECT:
        with pytest.raises(WorkerRequestError):
            fm.validate_forward_meta(cu, sl, bt, ql, mode, **{"page_size": PAGE, "num_pages": NPAGES, **kw})

    assert {"num_layers", "num_pages", "page_size", "layers"} <= set(kv_pools.KvPoolLike.__annotations__)
    assert inspect.isfunction(kv_pools.KvPoolLike.block_shape)
    assert inspect.isfunction(kv_pools.KvPoolLike.block_nbytes)
    assert inspect.isfunction(kv_pools.KvPoolLike.replace_layer)

    run_py_snippet(
        "import importlib, sys\n"
        f"mods = {_CLEAN_ROOM_MODULES!r}\n"
        "for m in mods:\n"
        "    importlib.import_module('rtp_llm.tpu.worker.' + m)\n"
        "for bad in ('jax', 'torch', 'torchax'):\n"
        "    assert bad not in sys.modules, bad + ' leaked'\n"
    )

    # Wire, BF16, FP8/MXFP, weights, async, and speculative contracts
    assert kwu.parse_wire_tag("full@tp=1/4@scale=64", ("mla_kv",), aliases={"full": "mla_kv"}) == kwu.WireTag(
        base="mla_kv", tp_rank=1, tp_size=4, scale_bytes=64, is_alias=True
    )
    for bad in ("unknown", "mla_kv@tp=4/4", "mla_kv@scale=0", "mla_kv@bogus=1"):
        with pytest.raises(ValueError):
            kwu.parse_wire_tag(bad, ("mla_kv",))
    arr = np.arange(24, dtype=np.float32).reshape(4, 2, 3)
    upd = kwu.write_device_blocks(np.zeros_like(arr), np.array([0, 2]), kwu.read_device_blocks(arr, np.array([1, 3])))
    assert np.array_equal(upd[0], arr[1]) and np.array_equal(upd[2], arr[3])
    kwu.layer_ready_groups({0: [arr, None]})[0].block_until_ready()

    vals = np.array([[0.0, 1.0, -2.5, 16.0], [0.5, -0.25, 3.0, 8.0]], dtype=np.float32)
    assert np.array_equal(bf16_wire.bf16_u16_to_f32(bf16_wire.f32_to_bf16_u16(vals, preserve_special=True)), vals)
    hdl = bf16_wire.DeviceHiddenHandle(vals, total_tokens=1, hidden_size=4)
    with pytest.raises(TypeError, match="cannot cross RPC"):
        pickle.dumps(hdl)
    assert bf16_wire.materialize_wire_response({"hidden_states": hdl})["hidden_states"][0] == bf16_wire.to_bf16_bytes(vals[:1])

    w = np.random.default_rng(13).standard_normal((130, 140)).astype(np.float32)
    q, sc = fp8.quantize_blockwise_fp8(w, block=128)
    assert fp8.E4M3_MAX == 448.0 and np.linalg.norm(fp8.dequant_blockwise_fp8(q, sc, block=128) - w) / np.linalg.norm(w) < 0.05
    bits_u8, snapped = mxfp.encode_ue8m0_scale_host(np.array([0.0, 1.0, 3.0], np.float32), dtype_max=1.0)
    assert np.array_equal(mxfp.e8m0_to_fp32_host_bits(bits_u8), snapped)

    assert async_chain.resolve_async_window({"async_max_in_flight": 2}) == 2
    out = async_chain.materialize_hidden_to_wire(np.ones((3, 4), np.float32), 2, hidden_size=4, aux=np.ones((3, 4), np.float32))
    assert out["hidden_states"][2] == [2, 4] and out[AUX_HIDDEN_STATES_KEY][2] == [2, 4]
    assert np.array_equal(spmd_mesh.zero_array_preserving_sharding(np.ones((2, 2))), np.zeros((2, 2)))
    assert runner_base.init_async_token_subst(SimpleNamespace(), enabled=False) is None

    write_st(tmp_path / "model-00001-of-00001.safetensors", {"model.layers.0.q_proj.weight": ("BF16", np.arange(8, dtype=np.uint16).reshape(2, 4))})
    assert w_mod.load_inventory(str(tmp_path), indexed=False).shards and "model.layers.0.q_proj.weight" in w_mod.load_shard_refs(str(tmp_path), indexed=False)
    m = w_mod.map_weight_name("model.layers.3.q_proj.weight", (w_mod.WeightPattern(r"model\.layers\.(?P<L>\d+)\.q_proj\.weight", "attn", "L{L}.q"),))
    assert (m.layer, m.runner_key) == (3, "L3.q")
    assert fm.pick_bucket(5, [4, 8, 16], align=2) == 8 and fm.chunk_gate_triggers({INPUT_MODE: MODE_PREFILL, INPUT_Q_LENS: [5], INPUT_TOKEN_IDS: [0] * 5}, 4) is True
    w_a = mtp.mtp_hidden_to_wire(np.ones((2, 4), np.float32))
    assert mtp.parse_draft_pool_config({"mtp_num_blocks": 8}) == 8 and dspark.validate_dspark_phase({"dspark_phase": "commit"}) == "commit" and mtp.merge_aux_hidden_wire(w_a, w_a)[2] == [2, 8]

    # Multimodal PLE/mRoPE & JAX norms/RoPE/wire sanity
    res_restored = mm_mod.resolve_ple_token_ids(
        [10, 999, 999, 20, 999, 30], eos_token_id=2, text_tokens_mask=[1, 0, 0, 1, 0, 1],
        mm_extra_input=[[50, 51], [60]], mm_feature_locs=[1, 4],
    )
    assert res_restored.tolist() == [10, 50, 51, 20, 60, 30]
    sliced = mm_mod.slice_multimodal_inputs(
        {
            "mrope_positions": [[0, 1, 2, 3], [0, 2, 4, 6], [0, 3, 6, 9]],
            "mm_features": [np.ones((2, 4), dtype=np.float32)],
            "mm_feature_locs": [1],
            "mm_extra_input": [[77, 88]],
            "text_tokens_mask": [1, 0, 0, 1],
        },
        2, 4, total_tokens=4,
    )
    assert sliced["mm_feature_locs"] == [0] and sliced["mm_extra_input"] == [[88]] and sliced["text_tokens_mask"] == [0, 1]

    jax, jnp, _ = require_jax(1)
    x = jnp.ones((2, 1, 8), dtype=jnp.float32)
    assert np.allclose(np.asarray(norms.rms_norm(x, jnp.ones((8,), jnp.float32), 1e-6, zero_centered=True, jnp=jnp, lax=jax.lax)), 2.0, atol=1e-5)
    cos, sin = rope.rope_cos_sin(jnp.asarray([0, 1], jnp.int32), 4, 10000.0, jnp=jnp)
    assert tuple(rope.apply_rope(x, cos, sin, interleaved=True, jnp=jnp).shape) == (2, 1, 8)
    assert np.allclose(np.asarray(bf16_wire.wire_to_jax(bf16_wire.encode_bf16_wire(np.ones((2, 4), np.float32)))), 1.0, atol=1e-2)
    pos_3d = jnp.asarray([[0, 1, 2], [0, 5, 2], [0, 9, 2]], dtype=jnp.int32)
    cos_3d, sin_3d = mm_mod.mrope_cos_sin_jax(pos_3d, 64, (11, 11, 10), 10000000.0, jnp, is_3d=True)
    cos_b3, _ = mm_mod.mrope_cos_sin_jax(jnp.asarray([[1, 2], [3, 4], [5, 6]], dtype=jnp.int32), 64, (11, 11, 10), 10000000.0, jnp, is_3d=False)
    assert cos_3d.shape == (3, 64) and sin_3d.shape == (3, 64) and cos_b3.shape == (3, 2, 64)


def test_gdn_kda_invert_lower_tri_batched_and_cp_gdn_forward_no_nan():
    from rtp_llm.tpu.worker.modules.attention import gdn_kda

    jax, jnp, _ = require_jax(1)
    lax = jax.lax
    for c_sz in (1, 8, 16, 64):
        base = np.tril(np.full((c_sz, c_sz), 0.95, dtype=np.float32), k=-1)
        t_np = np.stack([np.eye(c_sz, dtype=np.float32) + base, np.eye(c_sz, dtype=np.float32) + 0.5 * base], axis=0)
        ref = np.stack([np.linalg.solve(m, np.eye(c_sz, dtype=np.float32)) for m in t_np], axis=0)
        for dt, tol in ((jnp.bfloat16, 3e-2), (jnp.float32, 1e-4)):
            got = np.asarray(
                gdn_kda.invert_lower_tri_batched(jnp, lax, jnp.asarray(t_np, dtype=dt), out_dtype=dt),
                dtype=np.float32,
            )
            assert np.all(np.isfinite(got))
            assert np.allclose(np.triu(got, k=1), 0.0, atol=1e-6)
            assert np.allclose(np.diagonal(got, axis1=-2, axis2=-1), 1.0, atol=1e-6)
            if dt == jnp.float32 or c_sz <= 16:
                assert np.allclose(got, ref, atol=tol, rtol=tol)
            else:
                # At c=64 with constant 0.95 strictly lower entries, condition number of (I+L) is bounded
                # and triangular_solve must match exact float32 inverse without NaN/Inf.
                assert np.allclose(got, ref, atol=5e-2, rtol=5e-2)

    # cp_gdn_forward: extreme a_log=100.0, padding (valid=False), multi-segment starts, and chunk continuation.
    rng = np.random.default_rng(19)
    t_len, nk, nv, dk, dv = 16, 2, 4, 8, 8
    q = jnp.asarray(np.broadcast_to(rng.normal(0.0, 0.1, (t_len, nk, dk)).astype(np.float32), (t_len, nk, dk)), dtype=jnp.bfloat16)
    k = jnp.asarray((np.ones((t_len, nk, dk), dtype=np.float32) * 0.35 + rng.normal(0.0, 0.02, (t_len, nk, dk))).astype(np.float32), dtype=jnp.bfloat16)
    v = jnp.asarray(rng.normal(0.0, 0.2, (t_len, nv, dv)).astype(np.float32), dtype=jnp.bfloat16)
    a = jnp.asarray(np.full((t_len, nv), -10.0, dtype=np.float32), dtype=jnp.bfloat16)
    b = jnp.asarray(np.full((t_len, nv), 2.0, dtype=np.float32), dtype=jnp.bfloat16)
    a_log = jnp.asarray(np.full((nv,), 100.0, dtype=np.float32), dtype=jnp.float32)
    dt_bias = jnp.asarray(np.full((nv,), -10.0, dtype=np.float32), dtype=jnp.float32)
    valid = jnp.asarray([True] * 12 + [False] * 4, dtype=jnp.bool_)
    starts = jnp.asarray([i in (0, 6) for i in range(t_len)], dtype=jnp.bool_)
    seq_ids = jnp.asarray([0] * 6 + [1] * 6 + [1] * 4, dtype=jnp.int32)

    out_full, rec_full = gdn_kda.cp_gdn_forward(
        jnp, lax, q, k, v, a, b, a_log, dt_bias, valid, starts, seq_ids, dk=dk, dv=dv, cp_size=1,
    )
    out_np, rec_np = np.asarray(out_full, dtype=np.float32), np.asarray(rec_full, dtype=np.float32)
    assert np.all(np.isfinite(out_np)) and np.all(np.isfinite(rec_np))
    assert np.allclose(out_np[12:], 0.0, atol=1e-6)

    # Chunk continuation parity (single sequence across 2 x 8-token chunks vs full 16-token call).
    val_seq = jnp.ones((t_len,), dtype=jnp.bool_)
    st_seq = jnp.asarray([i == 0 for i in range(t_len)], dtype=jnp.bool_)
    sid_seq = jnp.zeros((t_len,), dtype=jnp.int32)
    out_all, rec_all = gdn_kda.cp_gdn_forward(jnp, lax, q, k, v, a, b, a_log, dt_bias, val_seq, st_seq, sid_seq, dk=dk, dv=dv)
    o1, r1 = gdn_kda.cp_gdn_forward(jnp, lax, q[:8], k[:8], v[:8], a[:8], b[:8], a_log, dt_bias, val_seq[:8], st_seq[:8], sid_seq[:8], dk=dk, dv=dv)
    o2, r2 = gdn_kda.cp_gdn_forward(jnp, lax, q[8:], k[8:], v[8:], a[8:], b[8:], a_log, dt_bias, val_seq[8:], st_seq[8:], sid_seq[8:], dk=dk, dv=dv, init_rec=r1)
    assert np.allclose(np.asarray(jnp.concatenate([o1, o2], axis=0), dtype=np.float32), np.asarray(out_all, dtype=np.float32), atol=2e-2, rtol=2e-2)
    assert np.allclose(np.asarray(r2, dtype=np.float32), np.asarray(rec_all, dtype=np.float32), atol=2e-2, rtol=2e-2)


def test_gdn_kda_has_init_parity_and_single_jit_compile() -> None:
    from rtp_llm.tpu.worker.modules.attention import gdn_kda

    jax, jnp, _ = require_jax(1)
    lax = jax.lax
    rng = np.random.default_rng(29)
    t_len, nk, nv, dk, dv, ker = 128, 2, 4, 8, 8, 4
    conv_dim = 2 * nk * dk + nv * dv
    q = jnp.asarray(rng.normal(0.0, 0.2, (t_len, nk, dk)).astype(np.float32), dtype=jnp.float32)
    k = jnp.asarray(rng.normal(0.0, 0.2, (t_len, nk, dk)).astype(np.float32), dtype=jnp.float32)
    v = jnp.asarray(rng.normal(0.0, 0.2, (t_len, nv, dv)).astype(np.float32), dtype=jnp.float32)
    a = jnp.asarray(rng.normal(-1.0, 0.3, (t_len, nv)).astype(np.float32), dtype=jnp.float32)
    b = jnp.asarray(rng.normal(0.5, 0.3, (t_len, nv)).astype(np.float32), dtype=jnp.float32)
    a_log = jnp.asarray(rng.normal(0.0, 0.2, (nv,)).astype(np.float32), dtype=jnp.float32)
    dt_bias = jnp.asarray(rng.normal(-0.5, 0.2, (nv,)).astype(np.float32), dtype=jnp.float32)
    valid = jnp.ones((t_len,), dtype=jnp.bool_)
    starts = jnp.zeros((t_len,), dtype=jnp.bool_)
    seq_ids = jnp.zeros((t_len,), dtype=jnp.int32)
    buf_rec = jnp.asarray(rng.normal(0.0, 0.4, (nv, dk, dv)).astype(np.float32), dtype=jnp.float32)

    out_none, rec_none = gdn_kda.cp_gdn_forward(jnp, lax, q, k, v, a, b, a_log, dt_bias, valid, starts, seq_ids, dk=dk, dv=dv, init_rec=None)
    out_state, rec_state = gdn_kda.cp_gdn_forward(jnp, lax, q, k, v, a, b, a_log, dt_bias, valid, starts, seq_ids, dk=dk, dv=dv, init_rec=buf_rec)
    for false_val, true_val in ((jnp.bool_(False), jnp.bool_(True)), (jnp.float32(0.0), jnp.float32(1.0))):
        out_f, rec_f = gdn_kda.cp_gdn_forward(jnp, lax, q, k, v, a, b, a_log, dt_bias, valid, starts, seq_ids, dk=dk, dv=dv, init_rec=buf_rec, has_init=false_val)
        out_t, rec_t = gdn_kda.cp_gdn_forward(jnp, lax, q, k, v, a, b, a_log, dt_bias, valid, starts, seq_ids, dk=dk, dv=dv, init_rec=buf_rec, has_init=true_val)
        assert np.allclose(np.asarray(out_f), np.asarray(out_none), atol=1e-6, rtol=1e-6)
        assert np.allclose(np.asarray(rec_f), np.asarray(rec_none), atol=1e-6, rtol=1e-6)
        assert np.allclose(np.asarray(out_t), np.asarray(out_state), atol=1e-6, rtol=1e-6)
        assert np.allclose(np.asarray(rec_t), np.asarray(rec_state), atol=1e-6, rtol=1e-6)

    # Same dynamic has_init parity on gdn_chunked_pallas_prefill & vectorized_conv1d_silu.
    p_none, pr_none = gdn_kda.gdn_chunked_pallas_prefill(jnp, lax, q, k, v, a, b, a_log, dt_bias, valid, starts, dk=dk, dv=dv, init_rec=None)
    p_state, pr_state = gdn_kda.gdn_chunked_pallas_prefill(jnp, lax, q, k, v, a, b, a_log, dt_bias, valid, starts, dk=dk, dv=dv, init_rec=buf_rec)
    p_f, pr_f = gdn_kda.gdn_chunked_pallas_prefill(jnp, lax, q, k, v, a, b, a_log, dt_bias, valid, starts, dk=dk, dv=dv, init_rec=buf_rec, has_init=jnp.bool_(False))
    p_t, pr_t = gdn_kda.gdn_chunked_pallas_prefill(jnp, lax, q, k, v, a, b, a_log, dt_bias, valid, starts, dk=dk, dv=dv, init_rec=buf_rec, has_init=jnp.bool_(True))
    assert np.allclose(np.asarray(p_f), np.asarray(p_none), atol=1e-6, rtol=1e-6)
    assert np.allclose(np.asarray(pr_f), np.asarray(pr_none), atol=1e-6, rtol=1e-6)
    assert np.allclose(np.asarray(p_t), np.asarray(p_state), atol=1e-6, rtol=1e-6)
    assert np.allclose(np.asarray(pr_t), np.asarray(pr_state), atol=1e-6, rtol=1e-6)

    x_conv = jnp.asarray(rng.normal(0.0, 0.3, (t_len, conv_dim)).astype(np.float32), dtype=jnp.float32)
    w_conv = jnp.asarray(rng.normal(0.0, 0.2, (conv_dim, ker)).astype(np.float32), dtype=jnp.float32)
    buf_conv = jnp.asarray(rng.normal(0.0, 0.5, (conv_dim, ker - 1)).astype(np.float32), dtype=jnp.float32)
    cy_none, cs_none = gdn_kda.vectorized_conv1d_silu(jnp, x_conv, w_conv, valid, starts, init_st=None)
    cy_state, cs_state = gdn_kda.vectorized_conv1d_silu(jnp, x_conv, w_conv, valid, starts, init_st=buf_conv)
    cy_f, cs_f = gdn_kda.vectorized_conv1d_silu(jnp, x_conv, w_conv, valid, starts, init_st=buf_conv, has_init=jnp.bool_(False))
    cy_t, cs_t = gdn_kda.vectorized_conv1d_silu(jnp, x_conv, w_conv, valid, starts, init_st=buf_conv, has_init=jnp.bool_(True))
    assert np.allclose(np.asarray(cy_f), np.asarray(cy_none), atol=1e-6, rtol=1e-6)
    assert np.allclose(np.asarray(cs_f), np.asarray(cs_none), atol=1e-6, rtol=1e-6)
    assert np.allclose(np.asarray(cy_t), np.asarray(cy_state), atol=1e-6, rtol=1e-6)
    assert np.allclose(np.asarray(cs_t), np.asarray(cs_state), atol=1e-6, rtol=1e-6)

    # Single XLA compilation check across False and True for both cp_gdn_forward and vectorized_conv1d_silu.
    compile_count = [0]

    @jax.jit
    def _jit_gdn_and_conv(rec_buf, conv_buf, flag):
        compile_count[0] += 1
        yc, cs = gdn_kda.vectorized_conv1d_silu(jnp, x_conv, w_conv, valid, starts, init_st=conv_buf, has_init=flag)
        og, rg = gdn_kda.cp_gdn_forward(jnp, lax, q, k, v, a, b, a_log, dt_bias, valid, starts, seq_ids, dk=dk, dv=dv, init_rec=rec_buf, has_init=flag)
        return yc, cs, og, rg

    yc0, cs0, og0, rg0 = _jit_gdn_and_conv(buf_rec, buf_conv, jnp.bool_(False))
    assert compile_count[0] == 1
    yc1, cs1, og1, rg1 = _jit_gdn_and_conv(buf_rec, buf_conv, jnp.bool_(True))
    assert compile_count[0] == 1
    assert np.allclose(np.asarray(yc0), np.asarray(cy_none), atol=1e-6, rtol=1e-6)
    assert np.allclose(np.asarray(og0), np.asarray(out_none), atol=1e-6, rtol=1e-6)
    assert np.allclose(np.asarray(rg0), np.asarray(rec_none), atol=1e-6, rtol=1e-6)
    assert np.allclose(np.asarray(yc1), np.asarray(cy_state), atol=1e-6, rtol=1e-6)
    assert np.allclose(np.asarray(cs1), np.asarray(cs_state), atol=1e-6, rtol=1e-6)
    assert np.allclose(np.asarray(og1), np.asarray(out_state), atol=1e-6, rtol=1e-6)
    assert np.allclose(np.asarray(rg1), np.asarray(rec_state), atol=1e-6, rtol=1e-6)


def test_gdn_kda_tap_stride_chunks_parity_and_compat() -> None:
    from rtp_llm.tpu.worker.modules.attention import gdn_kda

    jax, jnp, _ = require_jax(1)
    lax = jax.lax
    rng = np.random.default_rng(43)
    t_len, nk, nv, dk, dv = 256, 2, 4, 8, 8
    q = jnp.asarray(rng.normal(0.0, 0.15, (t_len, nk, dk)).astype(np.float32), dtype=jnp.float32)
    k = jnp.asarray(rng.normal(0.0, 0.15, (t_len, nk, dk)).astype(np.float32), dtype=jnp.float32)
    v = jnp.asarray(rng.normal(0.0, 0.2, (t_len, nv, dv)).astype(np.float32), dtype=jnp.float32)
    a = jnp.asarray(rng.normal(-1.0, 0.3, (t_len, nv)).astype(np.float32), dtype=jnp.float32)
    b = jnp.asarray(rng.normal(0.3, 0.3, (t_len, nv)).astype(np.float32), dtype=jnp.float32)
    a_log = jnp.asarray(rng.normal(0.0, 0.2, (nv,)).astype(np.float32), dtype=jnp.float32)
    dt_bias = jnp.asarray(rng.normal(-0.5, 0.2, (nv,)).astype(np.float32), dtype=jnp.float32)
    valid = jnp.ones((t_len,), dtype=jnp.bool_)
    starts = jnp.asarray([i == 0 for i in range(t_len)], dtype=jnp.bool_)
    seq_ids = jnp.zeros((t_len,), dtype=jnp.int32)

    res_none = gdn_kda.cp_gdn_forward(jnp, lax, q, k, v, a, b, a_log, dt_bias, valid, starts, seq_ids, dk=dk, dv=dv, tap_stride_chunks=None)
    assert type(res_none) is tuple and len(res_none) == 2
    out_none, rec_none = res_none

    res_tap = gdn_kda.cp_gdn_forward(jnp, lax, q, k, v, a, b, a_log, dt_bias, valid, starts, seq_ids, dk=dk, dv=dv, tap_stride_chunks=2)
    assert type(res_tap) is tuple and len(res_tap) == 3
    out_tap, rec_tap, taps = res_tap
    assert tuple(taps.shape) == (2, nv, dk, dv) and taps.dtype == jnp.float32
    assert np.allclose(np.asarray(out_tap), np.asarray(out_none), atol=1e-6, rtol=1e-6)
    assert np.allclose(np.asarray(rec_tap), np.asarray(rec_none), atol=1e-6, rtol=1e-6)

    # Sequential 128-token chunked execution parity (each 128 tokens = 2 x 64-token chunks).
    o_p1, r_p1 = gdn_kda.cp_gdn_forward(jnp, lax, q[:128], k[:128], v[:128], a[:128], b[:128], a_log, dt_bias, valid[:128], starts[:128], seq_ids[:128], dk=dk, dv=dv)
    o_p2, r_p2 = gdn_kda.cp_gdn_forward(jnp, lax, q[128:], k[128:], v[128:], a[128:], b[128:], a_log, dt_bias, valid[128:], starts[128:], seq_ids[128:], dk=dk, dv=dv, init_rec=r_p1)
    assert np.allclose(np.asarray(taps[0]), np.asarray(r_p1), atol=1e-4, rtol=1e-4)
    assert np.allclose(np.asarray(taps[1]), np.asarray(r_p2), atol=1e-4, rtol=1e-4)
    assert np.allclose(np.asarray(taps[1]), np.asarray(rec_tap), atol=1e-4, rtol=1e-4)
    assert np.allclose(np.asarray(jnp.concatenate([o_p1, o_p2], axis=0)), np.asarray(out_tap), atol=1e-4, rtol=1e-4)

    # gdn_chunked_pallas_prefill fallback parity & backward compat.
    pf_none = gdn_kda.gdn_chunked_pallas_prefill(jnp, lax, q, k, v, a, b, a_log, dt_bias, valid, starts, dk=dk, dv=dv)
    assert type(pf_none) is tuple and len(pf_none) == 2
    pf_o, pf_r, pf_taps = gdn_kda.gdn_chunked_pallas_prefill(jnp, lax, q, k, v, a, b, a_log, dt_bias, valid, starts, dk=dk, dv=dv, tap_stride_chunks=2)
    assert tuple(pf_taps.shape) == (2, nv, dk, dv)
    assert np.allclose(np.asarray(pf_o), np.asarray(pf_none[0]), atol=1e-6, rtol=1e-6)
    assert np.allclose(np.asarray(pf_r), np.asarray(pf_none[1]), atol=1e-6, rtol=1e-6)
    assert np.allclose(np.asarray(pf_taps[0]), np.asarray(r_p1), atol=1e-4, rtol=1e-4)
    assert np.allclose(np.asarray(pf_taps[1]), np.asarray(r_p2), atol=1e-4, rtol=1e-4)

    # Short sequence (< tap_stride_chunks * 64) yields 0 taps; invalid stride raises ValueError.
    _, _, empty_taps = gdn_kda.cp_gdn_forward(jnp, lax, q[:64], k[:64], v[:64], a[:64], b[:64], a_log, dt_bias, valid[:64], starts[:64], seq_ids[:64], dk=dk, dv=dv, tap_stride_chunks=2)
    assert tuple(empty_taps.shape) == (0, nv, dk, dv)
    with pytest.raises(ValueError, match="tap_stride_chunks"):
        gdn_kda.cp_gdn_forward(jnp, lax, q, k, v, a, b, a_log, dt_bias, valid, starts, seq_ids, dk=dk, dv=dv, tap_stride_chunks=0)


def test_glm5_tpu_dsa_kernels_contract_and_signatures() -> None:
    import sys
    from unittest import mock

    from rtp_llm.tpu.worker.models import glm5

    _, jnp, _ = require_jax(1)
    kv_layout_cls = None
    real_sigs = {}
    try:
        from tokamax._src.ops.lightning_indexer.kernel.config import KVLayout
        from rtp_llm.tpu.worker.kernels.glm53 import (
            coalesced_kv_append as real_append,
            sparse_ragged_paged_attention as real_attn,
            streamindex_topk as real_topk,
        )

        kv_layout_cls = KVLayout
        assert KVLayout.parse("head_along_sublane") == KVLayout.HEAD_ALONG_SUBLANE
        real_sigs = {
            "append": inspect.signature(real_append),
            "topk": inspect.signature(real_topk),
            "attn": inspect.signature(real_attn),
        }
    except ImportError:
        pass

    recorded = {}

    def _coalesced_kv_append(cache_kv, k_packed, seq_lens, page_indices, cu_q_lens, kv_layout="head_along_sublane", *, interpret=False):
        del interpret
        if kv_layout_cls is not None:
            assert kv_layout_cls.parse(kv_layout) == kv_layout_cls.HEAD_ALONG_SUBLANE
        recorded["append_kv_layout"] = kv_layout
        return cache_kv

    def _streamindex_topk(
        q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens, distribution, *,
        k, compression_ratio, num_kv_pages_per_block=None, num_queries_per_block=None,
        kv_layout="head_along_sublane",
    ):
        del indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens, distribution
        if kv_layout_cls is not None:
            assert kv_layout_cls.parse(kv_layout) == kv_layout_cls.HEAD_ALONG_SUBLANE
        recorded.setdefault("topk_calls", []).append({
            "k": k,
            "compression_ratio": compression_ratio,
            "num_kv_pages_per_block": num_kv_pages_per_block,
            "num_queries_per_block": num_queries_per_block,
            "kv_layout": kv_layout,
        })
        return jnp.zeros((int(q.shape[0]), int(k)), dtype=jnp.int32)

    def _update_sparse_mla_kv_cache(
        kv_cache_nope, kv_cache_rope, kv_c_normed, k_pe, seq_lens, block_tables, query_start_loc, *,
        nope_spec, rope_spec,
    ):
        del kv_c_normed, k_pe, seq_lens, block_tables, query_start_loc
        recorded["nope_spec"] = nope_spec
        recorded["rope_spec"] = rope_spec
        return kv_cache_nope, kv_cache_rope

    def _sparse_ragged_paged_attention(
        q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices, cu_q_lens, distribution, *,
        sm_scale=1.0, k_scale=1.0, cache_layout="tensorcore",
    ):
        del cache_kv_nope, cache_kv_rope, topk_indices, page_indices, cu_q_lens, distribution
        recorded["attn_kw"] = {"sm_scale": sm_scale, "k_scale": k_scale, "cache_layout": cache_layout}
        return q

    def _strict_bind(fn, real_sig=None):
        sig = inspect.signature(fn)
        def _wrapped(*args, **kwargs):
            sig.bind(*args, **kwargs)
            if real_sig is not None:
                real_sig.bind(*args, **kwargs)
            return fn(*args, **kwargs)
        return _wrapped

    fake_gk = SimpleNamespace(
        KVCacheLayout=SimpleNamespace(SPARSECORE="sparsecore"),
        KVCacheType=SimpleNamespace(NOPE="nope", ROPE="rope"),
        SparseMLAKVCacheSpec=SimpleNamespace(
            create=lambda ktype, klayout, *, num_pages, page_size, head_dim: {
                "type": ktype, "layout": klayout, "num_pages": num_pages, "page_size": page_size, "head_dim": head_dim,
            }
        ),
        coalesced_kv_append=_strict_bind(_coalesced_kv_append, real_sigs["append"] if "append" in real_sigs else None),
        streamindex_topk=_strict_bind(_streamindex_topk, real_sigs["topk"] if "topk" in real_sigs else None),
        update_sparse_mla_kv_cache=_strict_bind(_update_sparse_mla_kv_cache),
        sparse_ragged_paged_attention=_strict_bind(_sparse_ragged_paged_attention, real_sigs["attn"] if "attn" in real_sigs else None),
    )

    sl = jnp.asarray([4], jnp.int32)
    pi = jnp.asarray([0, 1], jnp.int32)
    cu = jnp.asarray([0, 4], jnp.int32)
    dist = jnp.asarray([0, 1, 1], jnp.int32)
    ic = jnp.zeros((2, 256, 4, 256), jnp.uint8)
    cn = jnp.zeros((2, 1024, 128), jnp.uint32)
    cr = jnp.zeros((2, 256, 128), jnp.uint32)

    with mock.patch.dict(sys.modules, {"rtp_llm.tpu.worker.kernels.glm53": fake_gk}):
        kernels = glm5._TpuDsaKernels(
            sm_scale=0.125, k_scale=1.5, page_size=1024, latent_dim=512, rope_dim=64, num_pages=2, topk=128,
        )
        kernels.indexer_k_append(ic, jnp.zeros((4, 256), jnp.uint8), sl, pi, cu)
        kernels.indexer_topk(jnp.zeros((8, 32, 128), jnp.float8_e4m3fn), jnp.zeros((8, 32), jnp.bfloat16), ic, sl, pi, cu, dist)
        kernels.indexer_topk(jnp.zeros((32, 32, 128), jnp.float8_e4m3fn), jnp.zeros((32, 32), jnp.bfloat16), ic, sl, pi, cu, dist)
        kernels.mla_kv_update(cn, cr, jnp.zeros((4, 512), jnp.float8_e4m3fn), jnp.zeros((4, 64), jnp.float8_e4m3fn), sl, pi, cu)
        kernels.sparse_attention(jnp.zeros((4, 64, 576), jnp.bfloat16), cn, cr, jnp.zeros((4, 128), jnp.int32), pi, cu, dist, seq_lens=sl)

    assert recorded["append_kv_layout"] == "head_along_sublane"
    assert recorded["topk_calls"] == [
        {"k": 128, "compression_ratio": 1, "num_kv_pages_per_block": (1, 1, 1), "num_queries_per_block": (8, 8, 8), "kv_layout": "head_along_sublane"},
        {"k": 128, "compression_ratio": 1, "num_kv_pages_per_block": (1, 1, 1), "num_queries_per_block": (16, 32, 32), "kv_layout": "head_along_sublane"},
    ]
    assert recorded["nope_spec"] == {"type": "nope", "layout": "sparsecore", "num_pages": 2, "page_size": 1024, "head_dim": 512}
    assert recorded["rope_spec"] == {"type": "rope", "layout": "sparsecore", "num_pages": 2, "page_size": 1024, "head_dim": 128}
    assert recorded["attn_kw"] == {"sm_scale": 0.125, "k_scale": 1.5, "cache_layout": "sparsecore"}


def test_mla_split_q_dispatch_forwards_sparse_call_kwargs() -> None:
    from rtp_llm.tpu.worker.modules.attention import mla_dsa

    _, jnp, _ = require_jax(1)
    q = jnp.ones((4, 8, 64), jnp.bfloat16)
    q_pe = jnp.full((4, 8, 32), 2.0, jnp.bfloat16)
    cn = jnp.zeros((2, 1024, 128), jnp.uint32)
    cr = jnp.zeros((2, 256, 128), jnp.uint32)
    tk = jnp.zeros((4, 128), jnp.int32)
    pi = jnp.asarray([0, 1], jnp.int32)
    cu = jnp.asarray([0, 4], jnp.int32)
    dist = jnp.asarray([0, 1, 1], jnp.int32)

    captured = []

    def _spy_sparse(q_in, c_nope, c_rope, topk_idx, page_idx, cu_q, dist_in, **kw):
        del c_nope, c_rope, topk_idx, page_idx, cu_q, dist_in
        captured.append((q_in, kw))
        return q_in

    out_split = mla_dsa.mla_split_q_dispatch(
        q, cn, cr, tk, pi, cu, dist,
        sm_scale=0.25, k_scale=0.5, q_pe=q_pe, split_q_enabled=True, masked_dense_enabled=False,
        sparse_kwargs={"cache_layout": "sparsecore"}, sparse_call=_spy_sparse, supports_split_q=lambda _q, _qp: True,
    )
    assert tuple(out_split.shape) == (4, 8, 64)
    q_sent_split, kw_split = captured[0]
    assert tuple(q_sent_split.shape) == (4, 8, 64)
    assert kw_split["sm_scale"] == 0.25 and kw_split["k_scale"] == 0.5
    assert kw_split["cache_layout"] == "sparsecore"
    assert kw_split["q_pe"] is q_pe

    out_merged = mla_dsa.mla_split_q_dispatch(
        q, cn, cr, tk, pi, cu, dist,
        sm_scale=0.125, k_scale=0.75, q_pe=q_pe, split_q_enabled=False, masked_dense_enabled=False,
        sparse_kwargs={"cache_layout": "sparsecore"}, sparse_call=_spy_sparse,
    )
    assert tuple(out_merged.shape) == (4, 8, 96)
    q_sent_merged, kw_merged = captured[1]
    assert tuple(q_sent_merged.shape) == (4, 8, 96)
    assert kw_merged == {"cache_layout": "sparsecore", "sm_scale": 0.125, "k_scale": 0.75}


def test_qwen4_vit_config_accepts_mapping_proxy_and_abc_mapping() -> None:
    from collections.abc import Mapping as AbcMapping
    from types import MappingProxyType

    from rtp_llm.tpu.worker.vit.qwen4_vit_weights import parse_qwen4_vit_config

    class _CustomMap(AbcMapping):
        def __init__(self, data):
            self._d = data

        def __getitem__(self, key):
            return self._d[key]

        def __iter__(self):
            return iter(self._d)

        def __len__(self):
            return len(self._d)

    cfg_mp = parse_qwen4_vit_config(MappingProxyType({"vision_config": MappingProxyType({"depth": 12, "hidden_size": 768})}))
    assert cfg_mp.depth == 12 and cfg_mp.hidden_size == 768
    cfg_cm = parse_qwen4_vit_config(_CustomMap({"vision_config": _CustomMap({"depth": 6, "num_heads": 8})}))
    assert cfg_cm.depth == 6 and cfg_cm.num_heads == 8
    with pytest.raises(ValueError, match="vision_config must be mapping"):
        parse_qwen4_vit_config({"vision_config": [1, 2, 3]})


def test_b6_yarn_divisibility_kda_and_runner_fixes() -> None:
    from types import SimpleNamespace
    import jax.numpy as jnp
    import numpy as np
    from rtp_llm.tpu.worker.models import dsv32, glm5, qwen3
    from rtp_llm.tpu.worker.models.kimi import ops as kimi_ops, runner as kimi_runner, slot_lifecycle as ksl
    from rtp_llm.tpu.worker.runtime import async_chain
    from rtp_llm.tpu.worker.weights import spec_bind

    c_dec = spec_bind.yarn_freqs_cis(8, 1, theta=10000.0, factor=2.0, original_seq_len=16, beta_fast=32, beta_slow=1, positions=[20])
    c_pre = spec_bind.yarn_freqs_cis(8, 21, theta=10000.0, factor=2.0, original_seq_len=16, beta_fast=32, beta_slow=1)
    np.testing.assert_allclose(c_dec[0], c_pre[20], atol=1e-6)

    with pytest.raises(ValueError, match="divisible by dp_size"):
        kimi_ops.validate_sharded_pool_divisibility(2, 5)
    with pytest.raises(ValueError, match="divisible by dp_size"):
        kimi_ops.stage_dp_decode_host([1, 2], [1, 1], [[0], [1]], [1, 2], dp_size=2, b_bucket=2, num_slots=4, num_blocks=5, page_tokens=16)

    kr = kimi_runner.KimiRunner.__new__(kimi_runner.KimiRunner)
    kr._plan_ready, kr.weights_ready, kr._device_weights = True, True, {"embed": 1}
    kr.mla_page_tokens, kr.mla_num_blocks, kr.routes, kr.pools = 16, 4, (), SimpleNamespace(binding=SimpleNamespace(kda_state=SimpleNamespace(num_slots=4, layers=(0,)), mla_latent=SimpleNamespace(num_blocks=4)), zero_state_slots=lambda _s: None)
    kr.parallel_plan, kr._spmd_engine, kr.pool_gdn_layout = None, None, True
    kr._kda_wire_book, kr._kda_wire_meta, kr._kda_prefill_lru = {}, {}, {}
    kr._kda_skip_zero_slots, kr._kda_churn_zero_slots = set(), set()
    kr._kda_blk_to_slot, kr._kda_slot_to_blks, kr._kda_staged_linear = {}, {}, {}
    with pytest.raises(async_chain.PreEnqueueError):
        kr._dispatch_step({"token_ids": [1], "seq_lens": [-1], "cu_seqlens": [0, 1], "block_tables": [[0]], "request_ids": ["r1"]})
    assert kr._kda_wire_book == {}

    out_k = ksl.resolve_kda_batch_inputs(kr, {"seq_lens": [1], "cu_seqlens": [0, 1], "block_tables": [[0, 1]], "cache_block_tables": {"linear": [[9]]}, "mode": "prefill"})
    assert len(out_k["kda_state_slots"]) == 1 and 9 in kr._kda_blk_to_slot
    ksl.resolve_kda_batch_inputs(kr, {"seq_lens": [1], "cu_seqlens": [0, 1], "block_tables": [[0]], "cache_block_tables": {"linear": [[2]]}, "mode": "decode"})
    assert 9 not in kr._kda_blk_to_slot

    assert glm5._pow2_ceil(3000) == 4096 and dsv32.Dsv32Runner({"model_path": "x"})._lm_head_matrix() is None
    assert qwen3._capture_indices({"aux_layer_ids": [0, 5]}, 6) == (0, 5)
    assert jnp.zeros((1, 2)).shape == (1, 2)


def test_kimi_mtp_and_dsv32_lm_head_wave1b_fixes() -> None:
    from rtp_llm.tpu.protocol import MTP_INPUT_ACCEPTED_TOKENS, MTP_INPUT_DRAFT_BLOCK_TABLES, MTP_INPUT_DRAFT_KV_LENS, MTP_INPUT_NUM_TOKENS, MTP_INPUT_PAIRED_HIDDENS, MTP_INPUT_SEED_HIDDENS, MTP_INPUT_SEED_TOKENS, MTP_INPUT_SKIP_WIRE_HIDDENS
    from rtp_llm.tpu.worker.models import dsv32
    from rtp_llm.tpu.worker.models.kimi import config as kimi_cfg, mtp as kimi_mtp
    from rtp_llm.tpu.worker.quant import fp8 as qfp8
    from rtp_llm.tpu.worker.weights import spec_bind as sbind

    jax, jnp, devs = require_jax(1)
    cfg = kimi_cfg.KimiMtpConfig.fabricated(16, 32, head_dim=8, num_kv_heads=1, num_hidden_layers=1)
    head, _ = kimi_mtp._load_or_random_mtp_head("", cfg, seed=3)
    emb = jnp.asarray(np.random.default_rng(5).normal(scale=0.05, size=(32, 16)), jnp.bfloat16)
    ex1 = kimi_mtp.KimiMtpSpmdExecutor(cfg=cfg, head=head, embed_jax=emb, num_blocks=4, page_size=4, devices=[devs[0]], decode_buckets=(2, 4), aot_enabled=False)
    seed_h = bf16_wire.encode_bf16_wire(np.ones((2, 16), np.float32) * 0.1)
    prop = ex1.propose_from_payload({MTP_INPUT_SEED_TOKENS: [1, 2], MTP_INPUT_NUM_TOKENS: 3, MTP_INPUT_DRAFT_KV_LENS: [0, 0], MTP_INPUT_DRAFT_BLOCK_TABLES: [[2], [0]], MTP_INPUT_SEED_HIDDENS: seed_h})
    assert len(prop["draft_tokens"][0]) == 3 and prop["kv_lens_after"] == [2, 2]
    paired = bf16_wire.encode_bf16_wire(np.arange(64, dtype=np.float32).reshape(4, 16) * 0.01)
    c_inp = {MTP_INPUT_ACCEPTED_TOKENS: [[1, 2, 3], [4]], MTP_INPUT_PAIRED_HIDDENS: paired, MTP_INPUT_DRAFT_BLOCK_TABLES: [[2], [0]], MTP_INPUT_DRAFT_KV_LENS: [0, 0], MTP_INPUT_NUM_TOKENS: 3, MTP_INPUT_SKIP_WIRE_HIDDENS: False}
    hd_g, lh_g, sh_g, ids_g, kvl_a, ql = ex1.commit_and_propose_device(c_inp)
    assert tuple(hd_g.shape) == (4, 16) and tuple(lh_g.shape) == (2, 16) and tuple(sh_g.shape) == (2, 2, 16) and tuple(ids_g.shape) == (2, 3) and kvl_a == [5, 3] and ql == [3, 1]
    rd1 = ex1.round_dispatch(c_inp).round_future.materialize()
    h1_np = bf16_wire.bf16_u16_to_f32(bf16_wire.wire_to_bf16_u16(rd1["hiddens"][0], rd1["hiddens"][2]))
    assert h1_np.shape == (4, 16) and rd1["kv_lens_after"] == [5, 3]

    # Dsv32Runner._lm_head_matrix: [H, V] -> [V, H] for both unquantized and FP8 quantized Fp8Weight.
    H, V = 4, 8
    w_vh = np.zeros((V, H), np.float32)
    w_vh[5] = [1.0, 2.0, 3.0, 4.0]
    r_dsv = dsv32.Dsv32Runner({"model_path": "x", "async_token_subst": True})
    r_dsv.dsv32_config = SimpleNamespace(quant=SimpleNamespace(weight_block_size=(2, 2)))
    r_dsv.stage = SimpleNamespace(is_last_stage=True)
    r_dsv.token_substitutor = async_chain.AsyncTokenSubstitutor.create({"async_token_subst": True}, capacity=8, row_width=1)
    r_dsv._future_token_ids_map = None
    out_dev = jax.device_put(jnp.asarray([[1.0, 2.0, 3.0, 4.0]], jnp.bfloat16), devs[0])
    r_dsv.weights = SimpleNamespace(device0=devs[0], lm_head=dsv32.Fp8Weight(jax.device_put(jnp.asarray(w_vh.T, jnp.bfloat16), devs[0]), None))
    assert tuple(r_dsv._lm_head_matrix().shape) == (V, H)
    r_dsv._update_future_tokens({INPUT_MODE: MODE_DECODE, "slot_indices": [1]}, out_dev)
    assert int(jax.device_get(r_dsv._future_token_ids_map)[-r_dsv.token_substitutor.layout.placeholder(1, 0)]) == 5

    q_u8, sc_f = qfp8.quantize_blockwise_fp8(w_vh, 2)
    r_dsv._lm_head_2d = None
    r_dsv._future_token_ids_map = None
    r_dsv.weights = SimpleNamespace(device0=devs[0], lm_head=dsv32.Fp8Weight(*sbind.fp8_e4m3_to_jax_and_scale(np.ascontiguousarray(q_u8.T), np.ascontiguousarray(sc_f.T), devs[0])))
    assert tuple(r_dsv._lm_head_matrix().shape) == (V, H)
    r_dsv._update_future_tokens({INPUT_MODE: MODE_DECODE, "slot_indices": [2]}, out_dev)
    assert int(jax.device_get(r_dsv._future_token_ids_map)[-r_dsv.token_substitutor.layout.placeholder(2, 0)]) == 5


def test_kimi_mtp_dp2_gather_and_round_dispatch() -> None:
    from rtp_llm.tpu.protocol import MTP_INPUT_ACCEPTED_TOKENS, MTP_INPUT_DRAFT_BLOCK_TABLES, MTP_INPUT_DRAFT_KV_LENS, MTP_INPUT_NUM_TOKENS, MTP_INPUT_PAIRED_HIDDENS, MTP_INPUT_SKIP_WIRE_HIDDENS
    from rtp_llm.tpu.worker.models.kimi import config as kimi_cfg, mtp as kimi_mtp

    _, jnp, devs = require_jax(2)
    cfg = kimi_cfg.KimiMtpConfig.fabricated(16, 32, head_dim=8, num_kv_heads=1, num_hidden_layers=1)
    head, _ = kimi_mtp._load_or_random_mtp_head("", cfg, seed=11)
    emb = jnp.asarray(np.random.default_rng(13).normal(scale=0.05, size=(32, 16)), jnp.bfloat16)
    ex1 = kimi_mtp.KimiMtpSpmdExecutor(cfg=cfg, head=head, embed_jax=emb, num_blocks=4, page_size=4, devices=[devs[0]], decode_buckets=(2, 4), aot_enabled=False)
    spmd_eng = SimpleNamespace(parallel_plan=SimpleNamespace(mode_cfg=SimpleNamespace(decode_dp_size=2, decode_tp_size=1)), mesh_for_phase=lambda _p: spmd_mesh.build_stage_mesh(devs[:2], (2, 1), ("dp", "tp"), ring_order=False))
    ex2 = kimi_mtp.KimiMtpSpmdExecutor(cfg=cfg, head=head, embed_jax=emb, num_blocks=4, page_size=4, devices=devs[:2], spmd_engine=spmd_eng, decode_buckets=(2, 4), aot_enabled=True)
    # Force non-identity dst=[1, 0] with unequal ql=[3, 1] (mq=4) to verify [dst[i] * mq + j] + dp_gather/psum_scatter.
    paired = bf16_wire.encode_bf16_wire(np.arange(64, dtype=np.float32).reshape(4, 16) * 0.02)
    c_inp = {MTP_INPUT_ACCEPTED_TOKENS: [[1, 2, 3], [4]], MTP_INPUT_PAIRED_HIDDENS: paired, MTP_INPUT_DRAFT_BLOCK_TABLES: [[2], [0]], MTP_INPUT_DRAFT_KV_LENS: [0, 0], MTP_INPUT_NUM_TOKENS: 3, MTP_INPUT_SKIP_WIRE_HIDDENS: False}
    _, dst, _ = ex2._route_dp([[2], [0]])
    assert dst == [1, 0]
    rd1 = ex1.round_dispatch(c_inp).round_future.materialize()
    rd2 = ex2.round_dispatch(c_inp).round_future.materialize()
    h1 = bf16_wire.bf16_u16_to_f32(bf16_wire.wire_to_bf16_u16(rd1["hiddens"][0], rd1["hiddens"][2]))
    h2 = bf16_wire.bf16_u16_to_f32(bf16_wire.wire_to_bf16_u16(rd2["hiddens"][0], rd2["hiddens"][2]))
    assert rd2["draft_tokens"] == rd1["draft_tokens"] and rd2["kv_lens_after"] == [5, 3]
    np.testing.assert_allclose(h2, h1, atol=1e-2, rtol=1e-2)


def test_qwen3_wave1b_aot_multichunk_dspark_reset_and_8chip(caplog) -> None:
    import logging
    from unittest import mock
    from _test_helpers import make_qwen3_tiny
    from rtp_llm.tpu import protocol
    from rtp_llm.tpu.worker.models import qwen3
    from rtp_llm.tpu.worker.runtime import aot_compile

    jax, jnp, devs = require_jax(1)
    m_cfg, raw_w = make_qwen3_tiny(num_layers=2, num_heads=4, num_kv_heads=4, head_dim=8, intermediate_size=32, vocab_size=32, max_position_embeddings=64)
    eng = qwen3.Qwen3SpmdEngine(
        m_cfg, raw_w,
        {"pp_size": 3, "pp_rank": 1, "layer_range": [0, 1], "is_first_stage": False, "is_last_stage": False, "prefill_token_buckets": [4], "decode_buckets": [1], "capture_aux_layer_ids": [], "num_blocks": 4, "assert_no_runtime_compile": False},
        devices=[devs[0], devs[0], devs[0]], pages_per_rank=4, page_size=16, aot_dispatcher=aot_compile.AotDispatcher(),
    )
    carry_p = jnp.ones((4, m_cfg.hidden_size), jnp.bfloat16) * 0.05
    hp, ap = eng.prefill([1, 2, 3, 4, 5, 6], list(range(6)), [0, 6], [0], [[0, 1]], 1, carry_hidden=carry_p, return_aux=True, last_only=False)
    assert tuple(hp.shape) == (6, m_cfg.hidden_size) and ap is None
    hp_lo, ap_lo = eng.prefill([1, 2, 3, 4, 5, 6], list(range(6)), [0, 6], [0], [[0, 1]], 1, carry_hidden=carry_p, return_aux=True, last_only=True)
    assert tuple(hp_lo.shape) == (1, m_cfg.hidden_size) and ap_lo is None
    hd, ad = eng.decode([1], [6], [7], [[0]], 1, carry_hidden=jnp.ones((1, m_cfg.hidden_size), jnp.bfloat16) * 0.05, return_aux=True)
    assert tuple(hd.shape) == (1, m_cfg.hidden_size) and ad is None

    r_q3 = qwen3.Qwen3Runner.__new__(qwen3.Qwen3Runner)
    rst_spy = mock.Mock()
    r_q3._spmd_engine = SimpleNamespace(kv_pool=SimpleNamespace(reset_layers=rst_spy), future_token_map="x", _last_guard_report="r")
    r_q3._future_token_ids_map, r_q3._mtp_proposer, r_q3._dspark_proposer = "m", None, None
    r_q3._reset_spmd_pools([0])
    assert not rst_spy.called and r_q3._spmd_engine.future_token_map is None and r_q3._future_token_ids_map is None

    r_q3._dspark_proposer = SimpleNamespace(pool=SimpleNamespace(layers=[jnp.zeros((1, 4))]), propose_forward=lambda _i: jnp.zeros((2, 4), jnp.bfloat16))
    chain = async_chain.AsyncForwardChain(lambda inp: (lambda o, _kv, m: async_chain.DispatchResult(async_chain.ensure_future(o), None, m))(*r_q3._dispatch_dspark(inp, "propose")), max_in_flight=2)
    h_ds = chain.submit({"seq_lens": [1, 1], "dspark_phase": "propose"})
    ack = async_chain.build_submit_ack(h_ds, chain)
    assert protocol.validate_submit_ack(ack).bucket == "dspark_propose" and ack["mode"] is None
    chain.fetch(h_ds)

    class _StopInit(BaseException):
        pass

    fake_devs = [SimpleNamespace(id=i) for i in range(8)]
    tiny_qcfg = qwen3.Qwen3Config({"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 4, "intermediate_size": 64, "vocab_size": 32})
    with (
        mock.patch.object(jax, "devices", lambda: fake_devs),
        mock.patch.object(jax, "default_backend", lambda: "tpu"),
        mock.patch.object(qwen3.Qwen3Config, "from_model_dir", classmethod(lambda _cls, _d: tiny_qcfg)),
        mock.patch.object(qwen3.Qwen3Runner, "_arm_compile_cache", lambda *_a, **_kw: (_ for _ in ()).throw(_StopInit())),
    ):
        for flag_k in ("reuse_cache", "prefix_cache", "disable_tpu_8chip_expand"):
            rk = qwen3.Qwen3Runner({"model_path": "m", "cp_size": 4, "dp_size": 4, "num_blocks": 16, flag_k: True})
            with pytest.raises(_StopInit):
                rk.init()
            assert rk.config["cp_size"] == 4 and "tp_size" not in rk.config and rk._spmd_plan.mode.prefill_cp_size == 4
        with caplog.at_level(logging.INFO, logger=qwen3.__name__):
            ru = qwen3.Qwen3Runner({"model_path": "m", "prefill_cp_size": 4, "dp_size": 4, "num_blocks": 16})
            with pytest.raises(_StopInit):
                ru.init()
    assert ru.config["cp_size"] == 2 and ru.config["prefill_cp_size"] == 2 and ru.config["dp_size"] == 2 and ru.config["tp_size"] == 4
    assert ru._spmd_plan.mode.prefill_mode == "cp_tp" and "8-chip topology rewrite" in caplog.text


def test_linear_qmm_small_batch_sampling_sharding_key_and_cp_gather_fastpath() -> None:
    jax, jnp, devs = require_jax(4)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.modules.attention import mla_dsa
    from rtp_llm.tpu.worker.modules.base import linear as mod_linear, sampling as mod_sampling

    for m in (1, 4, 5, 8, 16):
        bbs, obs, ibs, _ = mod_linear.select_qmm_tuned(m, 6144, 6144, "float8_e4m3fn", tpu_version=7)
        assert bbs == 16 and obs >= 1024 and ibs >= 2048, (m, bbs, obs, ibs)

    mod_sampling.reset_sampling_compile_cache()
    mesh = Mesh(np.array(devs[:4]), ("dp",))
    h = jax.device_put(jnp.ones((2, 8), jnp.bfloat16), NamedSharding(mesh, P()))
    w = jax.device_put(jnp.ones((16, 8), jnp.bfloat16), NamedSharding(mesh, P()))
    mod_sampling.compiled_greedy_sample_chunked(h, w, out_sharding=NamedSharding(mesh, P()))
    n_after_first = len(mod_sampling._COMPILED_CACHE)
    mod_sampling.compiled_greedy_sample_chunked(h, w, out_sharding=NamedSharding(mesh, P()))
    assert len(mod_sampling._COMPILED_CACHE) == n_after_first

    pool_u8 = jax.device_put(np.arange(16 * 2 * 8, dtype=np.uint8).reshape(16, 2, 8), NamedSharding(mesh, P("dp", None, None)))
    bt = jax.device_put(np.array([[0, 4, 8, 12, 1, 5, 9, -1]], np.int32), NamedSharding(mesh, P()))
    out_ag = spmd_mesh.shard_map_compat(
        jax, lambda p, b: mla_dsa.mla_cp_gather_kv(pool=p, page_indices=b, kv_axis="dp", ppr=4),
        mesh=mesh, in_specs=(P("dp", None, None), P()), out_specs=P(),
    )(pool_u8, bt)
    exp = np.where(np.asarray(bt)[..., None, None] >= 0, np.asarray(pool_u8)[np.clip(np.asarray(bt), 0, 15)], 0)
    np.testing.assert_array_equal(np.asarray(out_ag), exp)
    bt_sm = jax.device_put(np.array([[3, 15, -1]], np.int32), NamedSharding(mesh, P()))
    out_ps = spmd_mesh.shard_map_compat(
        jax, lambda p, b: mla_dsa.mla_cp_gather_kv(pool=p, page_indices=b, kv_axis="dp", ppr=4),
        mesh=mesh, in_specs=(P("dp", None, None), P()), out_specs=P(),
    )(pool_u8, bt_sm)
    exp_sm = np.where(np.asarray(bt_sm)[..., None, None] >= 0, np.asarray(pool_u8)[np.clip(np.asarray(bt_sm), 0, 15)], 0)
    np.testing.assert_array_equal(np.asarray(out_ps), exp_sm)


def test_select_jax_sample_rows_cp_mesh_indivisible_bs1_and_bs3() -> None:
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.modules.base import sampling as mod_sampling
    from rtp_llm.tpu.worker.runtime import runner_base

    mesh = Mesh(np.array(devs[:8]).reshape(8, 1), ("cp", "tp"))
    host = np.arange(16 * 8, dtype=np.float32).reshape(16, 8)
    arr = jax.device_put(jnp.asarray(host, dtype=jnp.bfloat16), NamedSharding(mesh, P("cp", None)))
    lm = jax.device_put(jnp.ones((32, 8), dtype=jnp.bfloat16), NamedSharding(mesh, P()))
    rep = NamedSharding(mesh, P())
    mod_sampling.reset_sampling_compile_cache()
    runner_base._SAMPLE_ROW_SELECT_CACHE.clear()

    sel1 = runner_base.select_rows_for_lm_head(arr, {}, n_seq=1, total_toks=16, cu_q=[0, 12], mode="prefill")
    assert tuple(int(d) for d in sel1.shape) == (1, 8)
    np.testing.assert_allclose(np.asarray(sel1, dtype=np.float32), host[[11]], rtol=0, atol=0)
    tok1 = mod_sampling.compiled_greedy_sample_chunked(sel1, lm, out_sharding=rep)
    assert tuple(int(d) for d in tok1.shape) == (1,)

    sel3 = runner_base.select_rows_for_lm_head(arr, {}, n_seq=3, total_toks=16, cu_q=[0, 4, 9, 15], mode="prefill")
    assert tuple(int(d) for d in sel3.shape) == (3, 8)
    np.testing.assert_allclose(np.asarray(sel3, dtype=np.float32), host[[3, 8, 14]], rtol=0, atol=0)
    tok3 = mod_sampling.compiled_greedy_sample_chunked(sel3, lm, out_sharding=rep)
    assert tuple(int(d) for d in tok3.shape) == (3,)


@pytest.mark.parametrize("n_act", [0, 8, 32, 160])
def test_mla_cp_gather_kv_active_page_only_zero_all_gather(n_act: int) -> None:
    jax, _, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.modules.attention import mla_dsa

    n_pg, s_b, p_b, cp = 40, 16, 32, 8
    mesh, rng = Mesh(np.array(devs[:8]).reshape(cp, 1), ("cp", "tp")), np.random.default_rng(7 + n_act)
    p_nps = (rng.integers(0, 251, (cp * n_pg, 4, 8), np.uint8), rng.integers(0, 251, (cp * n_pg, 2, 8), np.uint8), rng.integers(0, 100000, (cp * n_pg, 2, 8), np.uint32))
    bt_np = np.full((s_b, p_b), -1, dtype=np.int32)
    if n_act > 0:
        bt_np.reshape(-1)[:n_act] = rng.integers(0, cp * n_pg, size=(n_act,), dtype=np.int32)
    sh_p = NamedSharding(mesh, P("cp", None, None))
    p0, p1, p2 = (jax.device_put(a, sh_p) for a in p_nps)
    bt = jax.device_put(bt_np, NamedSharding(mesh, P()))
    grp_fn = jax.jit(spmd_mesh.shard_map_compat(
        jax, lambda a, b, c, ix: mla_dsa.mla_cp_gather_kv_group((a, b, c), page_indices=ix, kv_axis="cp", ppr=n_pg),
        mesh=mesh, in_specs=(P("cp", None, None), P("cp", None, None), P("cp", None, None), P()), out_specs=(P(), P(), P()),
    ))
    assert "all-gather(" not in grp_fn.lower(p0, p1, p2, bt).compile().as_text()
    for got, ref_p in zip(grp_fn(p0, p1, p2, bt), p_nps):
        np.testing.assert_array_equal(np.asarray(got), np.where(bt_np[..., None, None] >= 0, ref_p[np.clip(bt_np, 0, cp * n_pg - 1)], 0))


@pytest.mark.parametrize("n_act,exp_cap", [(0, 8), (8, 8), (32, 32), (160, 512)])
def test_mla_cp_gather_kv_group_consume_fn_compact_parity(n_act: int, exp_cap: int) -> None:
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.modules.attention import mla_dsa

    n_pg, s_b, p_b, cp = 40, 16, 32, 8
    mesh, rng = Mesh(np.array(devs[:8]).reshape(cp, 1), ("cp", "tp")), np.random.default_rng(17 + n_act)
    p_nps = (rng.integers(0, 251, (cp * n_pg, 4, 8), np.uint8), rng.integers(0, 100000, (cp * n_pg, 2, 8), np.uint32))
    bt_np = np.full((s_b, p_b), -1, dtype=np.int32)
    if n_act > 0:
        vals = rng.integers(0, cp * n_pg, size=(n_act,), dtype=np.int32)
        if n_act >= 4:
            vals[2] = vals[0]
        bt_np.reshape(-1)[:n_act] = vals
    bt_np[0, -1] = 0x7FFFFFFF
    sh_p = NamedSharding(mesh, P("cp", None, None))
    p0, p1 = (jax.device_put(a, sh_p) for a in p_nps)
    bt = jax.device_put(bt_np, NamedSharding(mesh, P()))
    seen_caps = []

    def _consume(c_pools, c_bt):
        seen_caps.append(int(c_pools[0].shape[0]))
        return tuple(mla_dsa.mla_cp_gather_kv(pool=cp_a, page_indices=c_bt) for cp_a in c_pools)

    fn_compact = jax.jit(spmd_mesh.shard_map_compat(
        jax, lambda a, b, ix: mla_dsa.mla_cp_gather_kv_group((a, b), page_indices=ix, kv_axis="cp", ppr=n_pg, consume_fn=_consume),
        mesh=mesh, in_specs=(P("cp", None, None), P("cp", None, None), P()), out_specs=(P(), P()),
    ))
    fn_ref = jax.jit(spmd_mesh.shard_map_compat(
        jax, lambda a, b, ix: mla_dsa.mla_cp_gather_kv_group((a, b), page_indices=ix, kv_axis="cp", ppr=n_pg),
        mesh=mesh, in_specs=(P("cp", None, None), P("cp", None, None), P()), out_specs=(P(), P()),
    ))
    assert "all-gather(" not in fn_compact.lower(p0, p1, bt).compile().as_text()
    assert sorted(set(seen_caps)) == [8, 32, 128, s_b * p_b]
    for got, ref in zip(fn_compact(p0, p1, bt), fn_ref(p0, p1, bt)):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
    assert exp_cap in seen_caps
    c0, r_bt = mla_dsa.mla_cp_gather_kv_group((p0,), page_indices=bt, kv_axis=None, consume_fn=lambda ps, ix: (ps[0], ix))
    assert c0 is p0 and np.array_equal(np.asarray(r_bt), np.where((bt_np >= 0) & (bt_np < cp * n_pg), bt_np, -1))
