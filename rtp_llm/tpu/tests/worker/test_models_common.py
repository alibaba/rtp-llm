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
