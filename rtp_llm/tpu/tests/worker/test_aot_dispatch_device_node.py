# -*- coding: utf-8 -*-
"""TPU device probe for AotDispatcher: capture, execute_sharded, donate_argnums, DCE & 4/8-chip SPMD."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from _test_helpers import require_tpu
from rtp_llm.tpu.worker.runtime import aot_compile as aot, spmd_mesh as spmd


def _run_spmd_mesh_probe(jax: Any, jnp: Any, devs: Any, mesh_shape: Tuple[int, int]) -> None:
    from jax.sharding import NamedSharding, PartitionSpec as P

    dp_n, tp_n = mesh_shape
    mesh = jax.sharding.Mesh(np.asarray(devs, dtype=object).reshape(dp_n, tp_n), ("dp", "tp"))
    p_x, p_w, p_kv = P("dp", None), P("tp", None), P("dp", None, "tp")
    sh_x, sh_w, sh_kv = NamedSharding(mesh, p_x), NamedSharding(mesh, p_w), NamedSharding(mesh, p_kv)
    traces, batch, dim = [0], dp_n * 2, tp_n * 8

    def _spmd_body(x_l, w_l, kv_l):
        hp = jnp.einsum("bd,fd->bf", x_l, w_l, precision=jax.lax.Precision.HIGHEST)
        return jax.lax.all_gather(hp, "tp", axis=-1, tiled=True), kv_l + hp[:, None, :] * 0.1

    mapped = spmd.shard_map_compat(jax, _spmd_body, mesh=mesh, in_specs=(p_x, p_w, p_kv), out_specs=(p_x, p_kv))

    def _wrapped(x, stable, kv):
        traces[0] += 1
        return mapped(x, stable["w"], kv)

    jfn = jax.jit(_wrapped, donate_argnums=(2,))
    rng = np.random.default_rng(71 + dp_n * 10 + tp_n)
    w_np = rng.normal(scale=0.15, size=(dim, dim)).astype(np.float32)
    stable = {"w": jax.device_put(jnp.asarray(w_np, jnp.float32), sh_w)}
    kv_sh = jax.device_put(jnp.zeros((batch, 2, dim), jnp.float32), sh_kv)
    disp = aot.AotDispatcher()
    for _ in range(4):
        x_np = rng.normal(scale=0.4, size=(batch, dim)).astype(np.float32)
        out_sh, kv_sh = disp.call(("spmd", dp_n, tp_n), jfn, (jax.device_put(jnp.asarray(x_np, jnp.float32), sh_x),), stable, (kv_sh,))
        np.testing.assert_allclose(np.asarray(jax.device_get(out_sh), np.float32), x_np @ w_np.T, atol=1e-4, rtol=1e-4)
        assert out_sh.sharding == sh_x and kv_sh.sharding == sh_kv
    assert traces[0] == 1 and disp.stats()["aot_calls"] == 3 and disp.stats()["capture_failures"] == 0


def test_tpu_aot_dispatch_single_and_spmd_probe() -> None:
    """Verify AotDispatcher DCE/donate on 1 TPU plus 4-chip and 8-chip SPMD meshes when available."""
    jax, jnp, devs = require_tpu(1)
    dev, traces, rng = devs[0], [0], np.random.default_rng(11)

    def _put(a, dt=jnp.bfloat16):
        return jax.device_put(jnp.asarray(a, dt), dev)

    def _fn(x, scale, stable, kv):
        traces[0] += 1
        return jnp.tanh(x @ stable["w1"]) @ stable["w2"] * scale, kv

    jfn = jax.jit(_fn)
    x0, s0 = _put(rng.normal(scale=0.3, size=(4, 16))), _put(0.5, jnp.float32)
    stable = {
        "w1": _put(rng.normal(scale=0.2, size=(16, 32))),
        "w2": _put(rng.normal(scale=0.2, size=(32, 16))),
        "unused_dead": _put(np.ones((8, 8)), jnp.float32),
    }
    kv_out, disp = _put(np.zeros((2, 8, 16))), aot.AotDispatcher()
    _, kv_out = disp.call(("dce_bucket", 4), jfn, (x0, s0), stable, (kv_out,))
    plan = disp._plans[("dce_bucket", 4)]
    assert traces[0] == 1 and plan._kept_idx is not None and len(plan._kept_idx) < (2 + len(stable) + 1)
    for step in range(4):
        x_i, s_i = _put(rng.normal(scale=0.3, size=(4, 16))), _put(0.25 + 0.1 * step, jnp.float32)
        y_aot, kv_out = disp.call(("dce_bucket", 4), jfn, (x_i, s_i), stable, (kv_out,))
        y_ref, _ = jfn(x_i, s_i, stable, kv_out)
        np.testing.assert_allclose(np.asarray(jax.device_get(y_aot), np.float32), np.asarray(jax.device_get(y_ref), np.float32), atol=1e-4, rtol=1e-4)
    assert traces[0] == 1 and disp.stats()["aot_calls"] == 4 and disp.stats()["capture_failures"] == 0

    t2 = [0]

    def _step(row, idx, weights, kv_buf):
        t2[0] += 1
        delta = jnp.einsum("bd,dh->bh", row, weights["proj"], precision=jax.lax.Precision.HIGHEST)
        return delta, kv_buf.at[idx].add(delta[0])

    jstep = jax.jit(_step, donate_argnums=(3,))
    w_np = rng.normal(scale=0.2, size=(16, 16)).astype(np.float32)
    weights = {"proj": _put(w_np, jnp.float32)}
    kv_aot, kv_ref, d2 = _put(np.zeros((8, 16)), jnp.float32), np.zeros((8, 16), np.float32), aot.AotDispatcher()
    for step in range(5):
        r_np, slot = rng.normal(scale=0.4, size=(1, 16)).astype(np.float32), step % 4
        out, kv_aot = d2.call(("donate", 1), jstep, (_put(r_np, jnp.float32), _put(slot, jnp.int32)), weights, (kv_aot,))
        kv_ref[slot] += (r_np @ w_np)[0]
        np.testing.assert_allclose(np.asarray(jax.device_get(out), np.float32), r_np @ w_np, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(jax.device_get(kv_aot), np.float32), kv_ref, atol=1e-4, rtol=1e-4)
    assert t2[0] == 1 and d2.stats()["aot_calls"] == 4

    if len(devs) >= 4:
        _run_spmd_mesh_probe(jax, jnp, devs[:4], (2, 2))
    if len(devs) >= 8:
        _run_spmd_mesh_probe(jax, jnp, devs[:8], (4, 2))
