# SPDX-License-Identifier: Apache-2.0
"""FP8 KV cache pool spec, quantization, write_blocks scale guard, and JAX alloc roundtrip tests."""
from __future__ import annotations

import contextlib
import importlib.util
from unittest.mock import patch

import numpy as np
import pytest

from _test_helpers import require_jax
from rtp_llm.tpu.worker.quant import fp8 as q_mod, kv_fp8 as pool_mod

_HAS_TPU_INFERENCE = importlib.util.find_spec("tpu_inference") is not None
KVH, HD, PAGE, LAYERS = 8, 128, 128, 36
SHAPE_FP8, SHAPE_BF16, BLOCK_FP8 = (64, 128, 4, 4, 128), (64, 128, 8, 2, 128), 128 * 4 * 4 * 128


def test_fp8_kv_pool_spec_quant_scale_guard_and_jax_roundtrip() -> None:
    s = pool_mod.Fp8KvPoolSpec(LAYERS, 64, PAGE, KVH, HD, "fp8_e4m3")
    b = pool_mod.Fp8KvPoolSpec(LAYERS, 64, PAGE, KVH, HD, "bfloat16")
    assert s.shape == SHAPE_FP8 and b.shape == SHAPE_BF16 and s.block_nbytes == BLOCK_FP8 == 262144
    assert (s.kv_packing, s.itemsize, s.pd_view_dtype) == (4, 1, "uint8")
    with pytest.raises(ValueError, match="kv_dtype"):
        pool_mod.Fp8KvPoolSpec(2, 4, PAGE, KVH, HD, "fp8_e4m7")
    with pytest.raises(ValueError, match="hd64"):
        pool_mod.Fp8KvPoolSpec(2, 4, PAGE, KVH, 64)

    jax, jnp, _ = require_jax(1)
    parity_ctx = (
        contextlib.nullcontext()
        if _HAS_TPU_INFERENCE
        else patch.object(pool_mod.Fp8KvCache, "_check_kernel_shape_parity", lambda self: None)
    )
    with parity_ctx:
        p = pool_mod.Fp8KvCache(2, 4, PAGE, KVH, HD)
    assert tuple(p.shape) == (4,) + SHAPE_FP8[1:] and str(p.layers[0].dtype) == "float8_e4m3fn"
    one = (np.arange(BLOCK_FP8, dtype=np.int64) % 126 + 1).astype(np.uint8).tobytes()
    assert p.write_blocks([2], None, one + one) == 2 * BLOCK_FP8 and p.read_blocks([2], None) == one + one
    for exp, rcv in (((1.0, 2.0), (1.0, 3.0)), ((1.0, 2.0), None)):
        with pytest.raises(ValueError, match="FP8 KV scale mismatch"):
            p.write_blocks([0], [0], one, expected_scale=exp, received_scale=rcv)
    assert tuple(p.flat_view(0).shape) == (4 * PAGE, 16, 128)
    p.replace_layer(0, jnp.zeros(SHAPE_FP8, dtype=p.layers[0].dtype))
    assert p.layers[0].shape == SHAPE_FP8

    x = np.random.default_rng(9).standard_normal(513).astype(np.float32) * 3.0
    cpu_f16 = jax.default_backend() == "cpu" and float(jnp.asarray(np.float32(2.8743477)).astype(jnp.float8_e4m3fn)) != 2.75
    arr = x.astype(np.float16).astype(np.float32) if cpu_f16 else x
    spec = q_mod.KvQuantizeSpec(k_scale=0.25, v_scale=0.5)
    kq_h, vq_h = q_mod.quantize_kv_host(arr, arr * 0.5, spec)
    kq_j, vq_j = q_mod.quantize_kv_jax(jnp.asarray(arr), jnp.asarray(arr * 0.5), spec)
    assert (np.asarray(kq_j.view(jnp.uint8)) == kq_h).all() and (np.asarray(vq_j.view(jnp.uint8)) == vq_h).all()
