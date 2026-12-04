# -*- coding: utf-8 -*-
"""CPU-JAX unit tests for exec_disk_cache, compile_cache, aot_compile, layer_compile, ple_device, and qwen38 warmup_plan."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import threading
from unittest.mock import patch

import numpy as np
import pytest

from _qwen_test_ckpt import (
    NVFP4_QCFG, build_q38_nvfp4_raw_ckpt, ep_jax_gmm, make_q38_stack, q35_config, q38_batch, q38_config,
    q38_nvfp4_config, q38_runner_cfg, write_q38_ckpt, write_q38_raw_safetensors,
)
from _test_helpers import cos_sim, require_jax
from rtp_llm.tpu.protocol import (
    INPUT_BLOCK_TABLES, INPUT_CACHE_BLOCK_TABLES, INPUT_CU_SEQLENS, INPUT_MODE, INPUT_POSITIONS, INPUT_Q_LENS,
    INPUT_SEQ_LENS, INPUT_TOKEN_IDS, MODE_DECODE,
)
from rtp_llm.tpu.worker.kernels import gmm as k_gmm
from rtp_llm.tpu.worker.models.qwen35 import weights as q35w
from rtp_llm.tpu.worker.models.qwen38 import (
    batch_types, config as qcfg, decode_rs, mtp_bridge, mtp_exec, pools_store, prefill_scan_weights, prefill_spmd,
    qsa_paged_attn, runner as q38r, warmup_plan, weights_fp8, weights_pools,
)
from rtp_llm.tpu.worker.modules.base import sampling as mod_sampling
from rtp_llm.tpu.worker.modules.moe import ep_moe
from rtp_llm.tpu.worker.runtime import aot_compile, async_spec_pipeline, compile_cache, exec_disk_cache, layer_compile, spmd_mesh, spmd_runner
from rtp_llm.tpu.worker.weights import peer_clone, ple_device, ple_mmap, quant_bind as w_qb, remote_cache as rc, safetensors_io as stio, spec_bind as sbind


def test_exec_disk_cache_roundtrip_invalidation_budget_and_corrupt_fallback(monkeypatch, tmp_path: Path) -> None:
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    compile_cache.reset_active_scope()
    exec_disk_cache.reset_default_cache()
    monkeypatch.setenv(exec_disk_cache.EXEC_DISK_CACHE_ENV, "1")
    scope_dir = tmp_path / "scope_a"
    scope_dir.mkdir(parents=True, exist_ok=True)
    cache = exec_disk_cache.ExecDiskCache(scope_dir=str(scope_dir), scope_key="scope_a_v1")

    mesh8 = Mesh(np.array(devs[:8]).reshape(4, 2), ("cp", "tp"))
    sh_in = NamedSharding(mesh8, P("cp", None))
    sh_st = NamedSharding(mesh8, P("cp"))
    traces = [0]

    def _raw(x, st):
        traces[0] += 1
        return x + 2.0, st * 3.0

    jf = jax.jit(_raw, donate_argnums=(1,), in_shardings=(sh_in, sh_st), out_shardings=(sh_in, sh_st))
    x0 = jax.device_put(np.ones((4, 2), np.float32), sh_in)
    st0 = jax.device_put(np.ones((8,), np.float32), sh_st)

    assert cache.load(("k", 1), jf, (x0, st0)) is None
    prev_cc = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        comp = jf.lower(x0, st0).compile()
    finally:
        jax.config.update("jax_enable_compilation_cache", prev_cc)
    assert traces[0] == 1
    assert cache.save(("k", 1), jf, (x0, st0), comp) is True
    assert not list(Path(cache.cache_dir() or "").glob("*.tmp.*"))

    loaded = cache.load(("k", 1), jf, (x0, st0))
    assert loaded is not None and traces[0] == 1
    x1 = jax.device_put(np.full((4, 2), 5.0, np.float32), sh_in)
    st1 = jax.device_put(np.full((8,), 4.0, np.float32), sh_st)
    ox, ost = loaded(x1, st1)
    assert st1.is_deleted()
    np.testing.assert_allclose(np.asarray(ox), np.full((4, 2), 7.0, np.float32))
    np.testing.assert_allclose(np.asarray(ost), np.full((8,), 12.0, np.float32))

    # Invalidation dimensions: logical_key, shape, dtype, scope_key, donate_argnums, compiler_options, topology.
    k_base = exec_disk_cache.build_exec_cache_key(scope_key="scope_a_v1", logical_key=("k", 1), fn=jf, sample_args=(x0, st0))
    k_diff_l = exec_disk_cache.build_exec_cache_key(scope_key="scope_a_v1", logical_key=("k", 2), fn=jf, sample_args=(x0, st0))
    k_diff_sc = exec_disk_cache.build_exec_cache_key(scope_key="scope_b_v1", logical_key=("k", 1), fn=jf, sample_args=(x0, st0))
    k_diff_dn = exec_disk_cache.build_exec_cache_key(scope_key="scope_a_v1", logical_key=("k", 1), fn=jf, sample_args=(x0, st0), donate_argnums=())
    k_diff_op = exec_disk_cache.build_exec_cache_key(scope_key="scope_a_v1", logical_key=("k", 1), fn=jf, sample_args=(x0, st0), compiler_options={"xla_tpu_foo": "1"})
    x_alt = jax.ShapeDtypeStruct((8, 2), jnp.float32, sharding=sh_in)
    x_bf = jax.ShapeDtypeStruct((4, 2), jnp.bfloat16, sharding=sh_in)
    k_diff_sh = exec_disk_cache.build_exec_cache_key(scope_key="scope_a_v1", logical_key=("k", 1), fn=jf, sample_args=(x_alt, st0))
    k_diff_dt = exec_disk_cache.build_exec_cache_key(scope_key="scope_a_v1", logical_key=("k", 1), fn=jf, sample_args=(x_bf, st0))
    mesh4_a = Mesh(np.array(devs[:4]).reshape(2, 2), ("cp", "tp"))
    mesh4_b = Mesh(np.array(devs[4:8]).reshape(2, 2), ("cp", "tp"))
    xa = jax.ShapeDtypeStruct((4, 2), jnp.float32, sharding=NamedSharding(mesh4_a, P("cp", None)))
    xb = jax.ShapeDtypeStruct((4, 2), jnp.float32, sharding=NamedSharding(mesh4_b, P("cp", None)))
    k_m4a = exec_disk_cache.build_exec_cache_key(scope_key="scope_a_v1", logical_key=("k", 1), fn=jf, sample_args=(xa,))
    k_m4b = exec_disk_cache.build_exec_cache_key(scope_key="scope_a_v1", logical_key=("k", 1), fn=jf, sample_args=(xb,))
    assert len({k_base, k_diff_l, k_diff_sc, k_diff_dn, k_diff_op, k_diff_sh, k_diff_dt}) == 7
    assert k_m4a != k_m4b
    assert cache.load(("k", 2), jf, (x0, st0)) is None

    # Corrupt artifact falls back cleanly without raising.
    art = Path(cache.artifact_path(k_base) or "")
    art.write_bytes(b"BADMAGIC_CORRUPT")
    assert cache.load(("k", 1), jf, (x0, st0)) is None
    st_snap = cache.stats()
    assert st_snap.hits == 1 and st_snap.saves == 1 and st_snap.errors >= 1 and st_snap.fallbacks >= 1

    # Free-space / max_cache_bytes guard blocks write cleanly when budget exhausted.
    low_budget_cache = exec_disk_cache.ExecDiskCache(
        scope_dir=str(tmp_path / "low_scope"), scope_key="low", min_free_bytes=10**18
    )
    assert low_budget_cache.save(("k", 1), jf, (x0, st0), comp) is False
    assert low_budget_cache.stats().fallbacks == 1

    # Env disable toggle and compile_cache active_scope_* + xla_caches knob.
    monkeypatch.setenv(exec_disk_cache.EXEC_DISK_CACHE_ENV, "0")
    assert cache.enabled is False and cache.load(("k", 1), jf, (x0, st0)) is None
    monkeypatch.delenv(exec_disk_cache.EXEC_DISK_CACHE_ENV, raising=False)
    cc_dir = tmp_path / "cc_root"
    model_d = tmp_path / "m_cc"
    model_d.mkdir(parents=True, exist_ok=True)
    (model_d / "config.json").write_text('{"hidden_size":16}', encoding="utf-8")
    mgr = compile_cache.CompileCacheManager(
        model_dir=str(model_d), buckets=[1, 2], pages_per_seq=4, num_layers=2, root=str(cc_dir)
    )
    assert mgr.setup()
    assert compile_cache.active_scope_dir() == mgr.scope_dir()
    assert compile_cache.active_scope_key() == mgr.scope_key()
    knobs = mgr.applied_jax_knobs()
    assert ("jax_persistent_cache_enable_xla_caches" in knobs and knobs["jax_persistent_cache_enable_xla_caches"] == "all")


def test_aot_register_compiled_and_layer_compile_parallel_disk_cache(monkeypatch, tmp_path: Path) -> None:
    jax, jnp, devs = require_jax(4)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    compile_cache.reset_active_scope()
    exec_disk_cache.reset_default_cache()
    monkeypatch.setenv(exec_disk_cache.EXEC_DISK_CACHE_ENV, "1")
    assert aot_compile.default_precompile_workers() == min(16, max(4, (os.cpu_count() or 8) // 4))
    assert aot_compile.precompile_workers_from(None) == aot_compile.default_precompile_workers()
    assert aot_compile.precompile_workers_from({"precompile_workers": 0}) == aot_compile.default_precompile_workers()
    assert aot_compile.precompile_workers_from({"precompile_workers": 6}) == 6

    scope_dir = tmp_path / "aot_scope"
    scope_dir.mkdir(parents=True, exist_ok=True)
    cache = exec_disk_cache.ExecDiskCache(scope_dir=str(scope_dir), scope_key="aot_s1")
    mesh = Mesh(np.array(devs[:4]).reshape(2, 2), ("cp", "tp"))
    sh_x, sh_w = NamedSharding(mesh, P("cp", None)), NamedSharding(mesh, P(None, "tp"))

    trace_counts = {2: 0, 4: 0}

    def _make_fn(b: int):
        def _core(x, w):
            trace_counts[b] += 1
            return (x @ w) + 1.0

        return jax.jit(_core)

    w_dev = jax.device_put(np.eye(4, dtype=np.float32) * 2.0, sh_w)
    entries = []
    for b in (2, 4):
        x_sds = jax.ShapeDtypeStruct((b, 4), jnp.float32, sharding=sh_x)
        entries.append((("stage", b), _make_fn(b), (x_sds, w_dev)))

    kept1 = aot_compile.precompile_bucket_ladder(entries, workers=0, label="ut_cold", exec_cache=cache)
    assert kept1 is not None and len(kept1) == 2 and trace_counts == {2: 1, 4: 1}
    assert cache.stats().saves == 2 and cache.stats().misses == 2

    # Warm run: disk cache hit skips BOTH fn.lower() and lo.compile() -> trace_counts unchanged!
    entries2 = [(("stage", b), _make_fn(b), (jax.ShapeDtypeStruct((b, 4), jnp.float32, sharding=sh_x), w_dev)) for b in (2, 4)]
    kept2 = aot_compile.precompile_bucket_ladder(entries2, workers=0, label="ut_warm", exec_cache=cache)
    assert kept2 is not None and len(kept2) == 2 and kept2[0][0] is None and kept2[1][0] is None
    assert trace_counts == {2: 1, 4: 1} and cache.stats().hits == 2

    # AotDispatcher.register_compiled via CompiledLayerExecutor.precompile_stage_jobs -> zero jit_calls!
    model_d = tmp_path / "lc_model"
    model_d.mkdir(parents=True, exist_ok=True)
    (model_d / "config.json").write_text('{"hidden_size":4}', encoding="utf-8")
    cm = compile_cache.CompileCacheManager(model_dir=str(model_d), buckets=[2, 4], pages_per_seq=4, num_layers=2, root=str(tmp_path / "lc_root"))
    assert cm.setup()
    aot_disp = aot_compile.AotDispatcher()
    ex = layer_compile.CompiledLayerExecutor(jax=jax, aot_dispatcher=aot_disp, compile_cache_mgr=cm, label="ut_lc")
    jobs = [
        layer_compile.StagePrecompileJob(("stage", b), _make_fn(b), (x_sds, w_dev), aot_split=layer_compile.StageAotSplit((x_sds,), w_dev, ()))
        for b in (2, 4) for x_sds in (jax.ShapeDtypeStruct((b, 4), jnp.float32, sharding=sh_x),)
    ]
    built = ex.precompile_stage_jobs(jobs, workers=2)
    assert len(built) == 2 and aot_disp.has_active_plan(("stage", 2)) and aot_disp.has_active_plan(("stage", 4))
    x_real = jax.device_put(np.ones((2, 4), np.float32) * 3.0, sh_x)
    out = ex.call_executable(("stage", 2), (x_real, w_dev), aot_head=(x_real,), aot_stable=w_dev, aot_tail=())
    np.testing.assert_allclose(np.asarray(out), np.full((2, 4), 7.0, np.float32))
    assert aot_disp.stats()["jit_calls"] == 0 and aot_disp.stats()["aot_calls"] == 1

    # Verify parallel lower fallback to serial when parallel thread trace raises once.
    main_tid = threading.get_ident()

    class _ThreadFailFn:
        def __init__(self, real_fn):
            self._real = real_fn

        def lower(self, *args):
            if threading.get_ident() != main_tid:
                raise RuntimeError("simulated non-threadsafe trace")
            return self._real.lower(*args)

    fb_entries = [(("fb", b), _ThreadFailFn(_make_fn(b)), (jax.ShapeDtypeStruct((b, 4), jnp.float32, sharding=sh_x), w_dev)) for b in (2, 4)]
    kept_fb = aot_compile.precompile_bucket_ladder(fb_entries, workers=2, label="ut_fb", use_exec_disk_cache=False)
    assert kept_fb is not None and len(kept_fb) == 2


def test_exec_disk_cache_invalidates_on_output_pytree_and_shard_map_out_specs(monkeypatch, tmp_path: Path) -> None:
    """Same input signature + changed output pytree (e.g. 6-array vs 11-tuple scan_taps) must miss stale .pjrt."""
    jax, jnp, devs = require_jax(4)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    compile_cache.reset_active_scope()
    exec_disk_cache.reset_default_cache()
    monkeypatch.setenv(exec_disk_cache.EXEC_DISK_CACHE_ENV, "1")
    prev_cc = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        scope_dir = tmp_path / "out_tree_scope"
        scope_dir.mkdir(parents=True, exist_ok=True)
        cache = exec_disk_cache.ExecDiskCache(scope_dir=str(scope_dir), scope_key="out_tree_s1")
        mesh = Mesh(np.array(devs[:4]).reshape(2, 2), ("cp", "tp"))
        sh = NamedSharding(mesh, P("cp", None))
        x0 = jax.device_put(np.ones((4, 2), np.float32), sh)

        def _make_sm_jit(n_out: int, traces: list[int]):
            def _body(x):
                traces[0] += 1
                return tuple(x + float(i + 1) for i in range(n_out))

            sm = spmd_mesh.shard_map_compat(jax, _body, mesh=mesh, in_specs=(P("cp", None),), out_specs=tuple(P("cp", None) for _ in range(n_out)))
            return aot_compile.step_jit(jax)(sm)

        tr6_a, tr6_b, tr11 = [0], [0], [0]
        fn6_a = _make_sm_jit(6, tr6_a)
        fn6_b = _make_sm_jit(6, tr6_b)
        fn11 = _make_sm_jit(11, tr11)

        k6_a = exec_disk_cache.build_exec_cache_key(scope_key="out_tree_s1", logical_key=("scan", 1), fn=fn6_a, sample_args=(x0,))
        k6_b = exec_disk_cache.build_exec_cache_key(scope_key="out_tree_s1", logical_key=("scan", 1), fn=fn6_b, sample_args=(x0,))
        k11 = exec_disk_cache.build_exec_cache_key(scope_key="out_tree_s1", logical_key=("scan", 1), fn=fn11, sample_args=(x0,))
        assert k6_a == k6_b and k6_a != k11

        comp6 = fn6_a.lower(x0).compile()
        assert cache.save(("scan", 1), fn6_a, (x0,), comp6) is True
        assert cache.load(("scan", 1), fn6_b, (x0,)) is not None and tr6_b[0] == 0
        assert cache.load(("scan", 1), fn11, (x0,)) is None

        kept11 = aot_compile.precompile_bucket_ladder([(("scan", 1), fn11, (x0,))], workers=1, label="ut_out11", exec_cache=cache)
        assert kept11 is not None and len(kept11[0][1](x0)) == 11 and tr11[0] == 1
        assert len(cache.load(("scan", 1), fn6_b, (x0,))(x0)) == 6
        assert len(cache.load(("scan", 1), _make_sm_jit(11, [0]), (x0,))(x0)) == 11

        # Explicit out_tree / out_avals overrides also invalidate stale keys and load().
        k_ot2 = exec_disk_cache.build_exec_cache_key(scope_key="s", logical_key="k", fn=None, sample_args=(x0,), out_tree=(x0, x0))
        k_ot3 = exec_disk_cache.build_exec_cache_key(scope_key="s", logical_key="k", fn=None, sample_args=(x0,), out_tree=(x0, x0, x0))
        k_oa2 = exec_disk_cache.build_exec_cache_key(scope_key="s", logical_key="k", fn=None, sample_args=(x0,), out_avals=(jax.ShapeDtypeStruct((4, 2), jnp.float32),))
        k_oa3 = exec_disk_cache.build_exec_cache_key(scope_key="s", logical_key="k", fn=None, sample_args=(x0,), out_avals=(jax.ShapeDtypeStruct((4, 3), jnp.float32),))
        assert k_ot2 != k_ot3 and k_oa2 != k_oa3
        assert cache.load(("scan", 1), fn6_b, (x0,), out_tree=(x0,) * 11) is None
    finally:
        jax.config.update("jax_enable_compilation_cache", prev_cc)


def test_exec_disk_cache_invalidates_on_shard_map_partition_spec_layouts(monkeypatch, tmp_path: Path) -> None:
    """jax.P / PartitionSpec layouts (P('tp'), P(None,'tp'), P(None,('tp','ep'))) must produce distinct keys and miss stale .pjrt."""
    jax, _, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    jax_p = jax.P if "P" in dir(jax) else PartitionSpec
    compile_cache.reset_active_scope()
    exec_disk_cache.reset_default_cache()
    monkeypatch.setenv(exec_disk_cache.EXEC_DISK_CACHE_ENV, "1")
    prev_cc = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        cache = exec_disk_cache.ExecDiskCache(scope_dir=str(tmp_path / "pspec_scope"), scope_key="pspec_s1")
        mesh = Mesh(np.array(devs[:8]).reshape(2, 2, 2), ("cp", "tp", "ep"))
        x_repl = jax.device_put(np.ones((4, 4), np.float32), NamedSharding(mesh, jax_p(None, None)))
        specs = (jax_p("tp"), jax_p("tp", None), jax_p(None, "tp"), jax_p(None, ("tp", "ep")))
        assert len({repr(exec_disk_cache._canon_sig(s)) for s in specs}) == 4
        assert exec_disk_cache._canon_sig(jax_p(None, ("tp", "ep"))) == exec_disk_cache._canon_sig(PartitionSpec(None, ("tp", "ep")))
        assert exec_disk_cache._sharding_sig(NamedSharding(mesh, jax_p("tp"))) != exec_disk_cache._sharding_sig(NamedSharding(mesh, jax_p(None, "tp")))
        if "unreduced" in dir(jax_p()):
            assert exec_disk_cache._canon_sig(jax_p("tp", unreduced={"cp"})) not in (exec_disk_cache._canon_sig(jax_p("tp")), exec_disk_cache._canon_sig(jax_p("tp", unreduced={"ep"})))

        _make_sm = lambda isp, osp: aot_compile.step_jit(jax)(spmd_mesh.shard_map_compat(jax, lambda x: x + 1.0, mesh=mesh, in_specs=(isp,), out_specs=osp))
        fns_out = [_make_sm(jax_p(None, None), sp) for sp in specs]
        keys_out = [exec_disk_cache.build_exec_cache_key(scope_key="pspec_s1", logical_key=("sm", 1), fn=f, sample_args=(x_repl,)) for f in fns_out]
        assert len(set(keys_out)) == 4 and keys_out[3] == exec_disk_cache.build_exec_cache_key(scope_key="pspec_s1", logical_key=("sm", 1), fn=_make_sm(PartitionSpec(None, None), PartitionSpec(None, ("tp", "ep"))), sample_args=(x_repl,))
        assert len({exec_disk_cache.build_exec_cache_key(scope_key="pspec_s1", logical_key=("sm_in", 1), fn=_make_sm(sp, jax_p(None, None)), sample_args=(jax.device_put(np.ones((4, 4), np.float32), NamedSharding(mesh, sp)),)) for sp in specs}) == 4
        assert cache.save(("sm", 1), fns_out[0], (x_repl,), fns_out[0].lower(x_repl).compile()) is True
        assert cache.load(("sm", 1), _make_sm(PartitionSpec(None, None), PartitionSpec("tp")), (x_repl,)) is not None
        assert all(cache.load(("sm", 1), alt, (x_repl,)) is None for alt in fns_out[1:])
        kept = aot_compile.precompile_bucket_ladder([(("sm", 1), fns_out[3], (x_repl,))], workers=1, label="ut_pspec", exec_cache=cache)
        assert kept is not None and kept[0][1](x_repl).shape == (4, 16)
        assert cache.load(("sm", 1), fns_out[0], (x_repl,))(x_repl).shape == (8, 4) and cache.load(("sm", 1), fns_out[3], (x_repl,))(x_repl).shape == (4, 16)
    finally:
        jax.config.update("jax_enable_compilation_cache", prev_cc)


@pytest.mark.parametrize("variant", ["body_op", "const_val", "helper_fn", "lowered_hlo"])
def test_exec_disk_cache_invalidates_on_code_helper_and_hlo_changes(monkeypatch, tmp_path: Path, variant: str) -> None:
    """Same input/output signature + changed body/const/helper/HLO must produce distinct keys and miss stale .pjrt."""
    jax, _, devs = require_jax(4)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    compile_cache.reset_active_scope()
    exec_disk_cache.reset_default_cache()
    monkeypatch.setenv(exec_disk_cache.EXEC_DISK_CACHE_ENV, "1")
    prev_cc = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        scope_dir = tmp_path / f"code_{variant}"
        scope_dir.mkdir(parents=True, exist_ok=True)
        cache = exec_disk_cache.ExecDiskCache(scope_dir=str(scope_dir), scope_key=f"code_{variant}_s1")
        mesh = Mesh(np.array(devs[:4]).reshape(2, 2), ("cp", "tp"))
        sh = NamedSharding(mesh, P("cp", None))
        x0 = jax.device_put(np.full((4, 2), 2.0, np.float32), sh)

        if variant == "body_op":
            fn_a = jax.jit(lambda x: x + 1.5, in_shardings=(sh,), out_shardings=sh)
            fn_b = jax.jit(lambda x: x * 2.0 + 5.0, in_shardings=(sh,), out_shardings=sh)
            exp_a, exp_b = 3.5, 9.0
        elif variant == "const_val":
            fn_a = jax.jit(lambda x: x + 2.5, in_shardings=(sh,), out_shardings=sh)
            fn_b = jax.jit(lambda x: x + 5.5, in_shardings=(sh,), out_shardings=sh)
            exp_a, exp_b = 4.5, 7.5
        elif variant == "helper_fn":
            def _h1(z):
                return z + 3.5

            def _h2(z):
                return z + 9.5

            def _wrap(h):
                return jax.jit(lambda x: h(x), in_shardings=(sh,), out_shardings=sh)

            fn_a, fn_b = _wrap(_h1), _wrap(_h2)
            exp_a, exp_b = 5.5, 11.5
        else:
            fn_a = jax.jit(lambda x: x + 4.5, in_shardings=(sh,), out_shardings=sh)
            fn_b = jax.jit(lambda x: x + 7.5, in_shardings=(sh,), out_shardings=sh)
            lo_a, lo_b = fn_a.lower(x0), fn_b.lower(x0)
            k_lo_a = exec_disk_cache.build_exec_cache_key(scope_key="s", logical_key="k", fn=lo_a, sample_args=(x0,))
            k_lo_b = exec_disk_cache.build_exec_cache_key(scope_key="s", logical_key="k", fn=lo_b, sample_args=(x0,))
            k_kw_a = exec_disk_cache.build_exec_cache_key(scope_key="s", logical_key="k", fn=None, sample_args=(x0,), lowered=lo_a)
            k_kw_b = exec_disk_cache.build_exec_cache_key(scope_key="s", logical_key="k", fn=None, sample_args=(x0,), lowered=lo_b)
            assert k_lo_a != k_lo_b and k_kw_a != k_kw_b
            exp_a, exp_b = 6.5, 9.5

        ka = exec_disk_cache.build_exec_cache_key(scope_key=cache.scope_key(), logical_key=("body", 1), fn=fn_a, sample_args=(x0,))
        kb = exec_disk_cache.build_exec_cache_key(scope_key=cache.scope_key(), logical_key=("body", 1), fn=fn_b, sample_args=(x0,))
        assert ka != kb

        kept_a = aot_compile.precompile_bucket_ladder([(("body", 1), fn_a, (x0,))], workers=1, label=f"ut_{variant}_a", exec_cache=cache)
        assert kept_a is not None
        np.testing.assert_allclose(np.asarray(kept_a[0][1](x0)), np.full((4, 2), exp_a, np.float32))
        assert cache.load(("body", 1), fn_b, (x0,)) is None

        kept_b = aot_compile.precompile_bucket_ladder([(("body", 1), fn_b, (x0,))], workers=1, label=f"ut_{variant}_b", exec_cache=cache)
        assert kept_b is not None
        np.testing.assert_allclose(np.asarray(kept_b[0][1](x0)), np.full((4, 2), exp_b, np.float32))
        assert cache.stats().misses == 3 and cache.stats().saves == 2
        np.testing.assert_allclose(np.asarray(cache.load(("body", 1), fn_a, (x0,))(x0)), np.full((4, 2), exp_a, np.float32))
        np.testing.assert_allclose(np.asarray(cache.load(("body", 1), fn_b, (x0,))(x0)), np.full((4, 2), exp_b, np.float32))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev_cc)


def test_ple_device_depth2_async_dus_parity_and_allow_lru(monkeypatch, tmp_path: Path) -> None:
    jax, jnp, devs = require_jax(4)

    # 1. resolve_ple_allow_lru checks explicit, env, shm rejection, and writable non-shm dir.
    monkeypatch.delenv("RTP_TPU_PLE_ALLOW_LRU", raising=False)
    prev_cfg = rc.configure_shard_cache(cache_dir=None, shared=False, min_free_bytes=None)
    try:
        assert ple_device.resolve_ple_allow_lru(True) is True
        assert ple_device.resolve_ple_allow_lru(False) is False
        assert ple_device.resolve_ple_allow_lru(None) is False
        rc.configure_shard_cache(cache_dir="/dev/shm/ut_ple_shm")
        assert ple_device.resolve_ple_allow_lru(None) is False
        nvme_dir = tmp_path / "nvme_lru"
        nvme_dir.mkdir(parents=True, exist_ok=True)
        rc.configure_shard_cache(cache_dir=str(nvme_dir))
        assert ple_device.resolve_ple_allow_lru(None) is True
        monkeypatch.setenv("RTP_TPU_PLE_ALLOW_LRU", "0")
        assert ple_device.resolve_ple_allow_lru(None) is False
        monkeypatch.setenv("RTP_TPU_PLE_ALLOW_LRU", "1")
        assert ple_device.resolve_ple_allow_lru(None) is True
    finally:
        monkeypatch.delenv("RTP_TPU_PLE_ALLOW_LRU", raising=False)
        rc.configure_shard_cache(**prev_cfg)

    # 2. Depth-2 async DUS bit-exact parity vs PleTableMmap across multiple shards & partial pack_rows (F8_E4M3 + BF16).
    cfg = q38_config()
    ckpt = write_q38_ckpt(str(tmp_path / "ple_ckpt"), cfg, seed=37)
    scan = stio.scan_checkpoint(ckpt)
    _, lax, _ = sbind.require_worker_jax()
    put = sbind.DevicePutFace(jax, lax, jnp, devs[:4])
    assert put.is_real_jax is True
    nv4_cfg = q38_nvfp4_config()
    nv4_raw, _ = build_q38_nvfp4_raw_ckpt(nv4_cfg, seed=41, bf16_ple=True)
    bdir = write_q38_raw_safetensors(
        str(tmp_path / "ple_bf16"), nv4_raw, write_index=True, cfg=nv4_cfg, quantization_config=NVFP4_QCFG
    )
    bscan = stio.scan_checkpoint(bdir)
    for ple_dt in ("F8_E4M3", "BF16"):
        if ple_dt == "BF16":
            refs_use, mdir_use, parts_use, p_dt_use, ple_lyr = bscan.refs, bdir, nv4_cfg, "BF16", nv4_cfg.ple_layers[0]
        else:
            refs_use, mdir_use, parts_use, p_dt_use, ple_lyr = scan.refs, ckpt, cfg, "F8_E4M3", cfg.ple_layers[0]

        ple_device._DUS_FN_CACHE.clear()
        pf_handle = ple_device.prefetch_ple_shards(
            mdir_use, refs_use, parts_use, [ple_lyr], keep_in_memory=True, allow_lru=False
        )
        pf_stats = pf_handle.join(timeout=30.0)
        assert pf_stats.errors == 0 and pf_stats.fetched_shards >= 1
        ref_tbl = ple_mmap.ple_table_from_refs(mdir_use, refs_use, parts_use, ple_lyr, ple_dtype=p_dt_use)
        dev_tbl = ple_device.stream_ple_table_to_device(
            mdir_use, refs_use, parts_use, ple_lyr, devs[:4], put, verify=True, ple_dtype=p_dt_use, prefetch_handle=pf_handle
        )
        cache_len_1 = len(ple_device._DUS_FN_CACHE)
        assert cache_len_1 >= 1
        # Second stream reuses bounded _DUS_FN_CACHE without growing it.
        dev_tbl2 = ple_device.stream_ple_table_to_device(
            mdir_use, refs_use, parts_use, ple_lyr, devs[:4], put, verify=False, ple_dtype=p_dt_use
        )
        assert len(ple_device._DUS_FN_CACHE) == cache_len_1
        rows = np.asarray([0, 3, 7, 15, ref_tbl.num_rows - 1], np.int64)
        if p_dt_use == "BF16":
            np.testing.assert_array_equal(dev_tbl.raw_rows_u16(rows), ref_tbl.raw_rows_u16(rows))
            np.testing.assert_array_equal(dev_tbl2.raw_rows_u16(rows), ref_tbl.raw_rows_u16(rows))
        else:
            np.testing.assert_array_equal(dev_tbl.raw_rows_u8(rows), ref_tbl.raw_rows_u8(rows))
            np.testing.assert_array_equal(dev_tbl2.raw_rows_u8(rows), ref_tbl.raw_rows_u8(rows))
        np.testing.assert_allclose(dev_tbl.dequant_rows(rows), ref_tbl.dequant_rows(rows), rtol=0.0, atol=0.0)
        ref_tbl.close()


def test_qwen38_warmup_plan_key_parity_and_zero_recompile(tmp_path: Path) -> None:
    jax, _, devs = require_jax(4)
    cfg = q38_config(_text={"max_position_embeddings": 512})
    ckpt = write_q38_ckpt(str(tmp_path / "q38_wp"), cfg, seed=53)

    # 1. Prefill warmup_plan parity + ZeroRecompileGuard check.
    _, dw, sw, store, pf_ref, rs_ref, _ = make_q38_stack(ckpt, n=4, cfg=cfg, ep=True, buckets=(4, 8), pages=64, pt=16, slots=8, need_rs=True)
    spmd_cp = qcfg.parse_spmd_config({"prefill_parallel_mode": "cp_ep", "prefill_token_buckets": [16, 32], "aot_dispatch": True}, visible_devices=4)
    pf_ref_cp = prefill_spmd.Qwen38SpmdPrefill(cfg, sw, store, spmd_cp, devices=devs[:4], gmm_fn=ep_jax_gmm)
    pf_new_cp = prefill_spmd.Qwen38SpmdPrefill(cfg, sw, store, spmd_cp, devices=devs[:4], gmm_fn=ep_jax_gmm)
    pf_ref_cp.warmup((16, 32), capture_aux=(False, True))
    res_pf = warmup_plan.run_prefill_warmup_plan(pf_new_cp, (16, 32), capture_aux=(False, True), workers=2)
    assert res_pf.buckets == (16, 32)
    assert set(pf_new_cp._layer_exec._jitted) == set(pf_ref_cp._layer_exec._jitted)
    assert set(pf_new_cp._compiled_keys) == set(pf_ref_cp._compiled_keys)
    assert pf_new_cp._aot is not None and pf_new_cp._aot.stats()["jit_calls"] == 0
    b_cold = q38_batch(tuple(range(1, 13)), tuple(range(12)), (0,), (12,), (0, 12), ((1, 2),), "prefill")
    out_pf = np.asarray(pf_new_cp.forward(b_cold, [1], last_only=True))
    assert out_pf.shape == (1, cfg.hidden_size) and not np.any(np.isnan(out_pf))
    assert pf_new_cp._aot.stats()["aot_calls"] >= 2 and pf_new_cp._aot.stats()["jit_calls"] == 0
    assert pf_new_cp.stats()["recompile_guard"]["last_passed"] is True

    # 2. Decode RS warmup_plan parity + ZeroRecompile check.
    _, _, sw2, store2, _, rs_a, _ = make_q38_stack(ckpt, n=4, cfg=cfg, ep=True, buckets=(4,), pages=64, pt=16, slots=8, need_rs=True)
    rs_b = type(rs_a)(
        cfg, store2, sw2, rs_a._ple_prefix, n=4, kv_num_blocks=64, page_tokens=16, state_slots=8, ple_slots=8,
        gmm_fn=ep_jax_gmm, ep=True, buckets=(4,), aot_on=True, devices=devs[:4], ple_history=rs_a._ple_history,
    )
    rs_a._aot = rs_a._layer_exec.aot = aot_compile.AotDispatcher()
    rs_a.warmup((4,), q_ladder=(1,), capture_aux_modes=(False,), workers=2)
    res_rs = warmup_plan.run_decode_rs_warmup_plan(rs_b, (4,), q_ladder=(1,), capture_aux_modes=(False,), workers=2)
    assert list(res_rs.warmed) == rs_a._warmed_keys
    assert set(rs_b._layer_exec._jitted) == set(rs_a._layer_exec._jitted)
    assert rs_b._warmed_direct_shapes == rs_a._warmed_direct_shapes
    assert rs_b._aot is not None and rs_b._aot.stats()["jit_calls"] == 0

    # 3. MTP warmup_plan parity + prefill Q buckets + bridge callback.
    jw, lm_w = mtp_exec._load_mtp_weights(cfg, ckpt, fp8_weights=False, trunk_embed=None)
    face = mtp_exec.Qwen38MtpFace(
        cfg, jw, lm_w, num_pages=32, page_tokens=16, n=2, ep=False, aot_on=True,
        buckets=(2,), q_buckets=(1, 4), devices=devs[:2], propose_steps=(3,),
    )
    bridge_calls = [0]

    def _bridge_cb(f, bs, qs, pps):
        del pps
        bridge_calls[0] += 1
        return [(("dev_pack_pad", int(bs[0]), int(qs[0]), int(f.cfg.hc_dim)), mtp_bridge.get_pack_fn(f, bs[0], qs[0], int(f.cfg.hc_dim)), (jax.ShapeDtypeStruct((int(bs[0]) * int(qs[0]), int(f.cfg.hc_dim)), jax.numpy.float32, sharding=f._repl), jax.ShapeDtypeStruct((2, int(bs[0]) * int(qs[0])), jax.numpy.int32, sharding=f._repl)))]

    res_mtp = warmup_plan.run_mtp_warmup_plan(
        face, pps=8, propose_steps=(3,), include_prefill_q_buckets=True, bridge_prewarm_fn=_bridge_cb, workers=2
    )
    assert bridge_calls[0] == 1 and res_mtp.bridge_keys == 1 and res_mtp.sample_keys == 1
    step_qs = {int(k[2]) for k in face._layer_exec._jitted if k[0] == "mtp_step"}
    assert {1, 4, 128, 512, 1024}.issubset(step_qs)
    assert ("mtp_propose", 2, 3, 8, True, False, False) in face._layer_exec._jitted
    assert ("mtp_propose", 2, 3, 8, True, False, True) in face._layer_exec._jitted
    assert face._aot is not None and face._aot.stats()["jit_calls"] == 0
    comm = face.commit([[5, 6]], np.zeros((2, cfg.hc_dim), np.float32), [[1, 2]], [0])
    assert len(comm.first_proposal) == 1 and face._aot.stats()["aot_calls"] >= 1 and face._aot.stats()["jit_calls"] == 0


def test_wired_prefill_decode_rs_zero_recompile_and_verify_weights_default(tmp_path: Path) -> None:
    """End-to-end wired prefill/decode_rs warmups (0 recompiles) and verify_weights=False default + True override."""
    jax, jnp, devs = require_jax(4)
    cfg = q38_config()
    ckpt = write_q38_ckpt(str(tmp_path / "q38_wired_pf_rs"), cfg, seed=71)

    with patch.object(k_gmm, "fused_moe_gmm", ep_jax_gmm):
        devs4 = devs[:4]
        dw = weights_pools.load_qwen38_device_weights(ckpt, cfg, devices=devs4, ple_placement="cpu", verify=False)
        sw = weights_pools.DeviceLeafSegmentWeights(dw, cfg, projection_merged=True)
        mesh4 = jax.sharding.Mesh(np.asarray(devs4, dtype=object).reshape(4, 1, 1), ("cp", "tp", "ep"))
        store = pools_store.Qwen38PoolStore(cfg, jnp, state_slots=8, ple_slots=8, kv_num_blocks=64, page_tokens=16, arrays=None, put=jax.device_put, device_of=sw.device_of, jax_mod=jax, mesh=mesh4, pool_axis="cp")
        spmd_cp = qcfg.parse_spmd_config({"prefill_parallel_mode": "cp_ep", "prefill_token_buckets": [16, 32]}, visible_devices=4)
        pf = prefill_spmd.Qwen38SpmdPrefill(cfg, sw, store, spmd_cp, devices=devs4, gmm_fn=ep_jax_gmm)
        warmed_pf = pf.warmup((16, 32), capture_aux=(False,))
        assert warmed_pf == [16, 32]
        assert pf._assert_no_runtime_compile is True
        execs0 = int(pf.stats()["layer_compile"]["unique_executables"])
        assert execs0 > 0

        out_cold = np.asarray(pf.forward(q38_batch(tuple(range(1, 13)), tuple(range(12)), (0,), (12,), (0, 12), ((1, 2),), "prefill"), [1], last_only=True))
        out_cont = np.asarray(pf.forward(q38_batch(tuple(range(20, 27)), tuple(range(12, 19)), (12,), (7,), (0, 7), ((1, 2),), "prefill"), [1], last_only=False))
        out_mult = np.asarray(pf.forward(q38_batch(tuple((i % 100) + 1 for i in range(44)), tuple(range(44)), (0,), (44,), (0, 44), ((3, 4, 5),), "prefill"), [2], last_only=True))
        assert out_cold.shape == (1, cfg.hidden_size) and not np.any(np.isnan(out_cold))
        assert out_cont.shape == (7, cfg.hidden_size) and not np.any(np.isnan(out_cont))
        assert out_mult.shape == (1, cfg.hidden_size) and not np.any(np.isnan(out_mult))
        assert int(pf.stats()["layer_compile"]["unique_executables"]) == execs0
        assert pf.stats()["recompile_guard"]["last_passed"] is True

        hist = {s: [] for s in range(8)}
        rs = decode_rs.Qwen38RegimeSDecode(cfg, store, sw, (lambda _sl, *, fresh=False: None), n=4, kv_num_blocks=64, page_tokens=16, state_slots=8, ple_slots=8, gmm_fn=ep_jax_gmm, ep=True, buckets=(4,), aot_on=True, devices=devs4, ple_history=hist)
        warmed_rs = rs.warmup((4,), q_ladder=(1,), capture_aux_modes=(False,))
        assert (4, 1, 8, False) in warmed_rs
        assert rs._warmed_direct_shapes and rs._aot is not None and rs._aot.stats()["jit_calls"] == 0
        b_dec, sl_dec = rs.prepare_batch(q38_batch((9,), (19,), (19,), (1,), (0, 1), ((1, 2),), "decode"), [1], spmd_prefill=pf)
        dec_out = np.asarray(rs.try_forward(b_dec, [1], sl_dec))
        assert dec_out.shape == (1, cfg.hidden_size) and not np.any(np.isnan(dec_out))
        assert rs._aot.stats()["jit_calls"] == 0 and rs._aot.stats()["aot_calls"] >= 1

        # Verify Runner verify_weights defaults to False, honors verify_weights=True, and prewarms future map.
        seen_verify: list[bool] = []
        orig_load = weights_pools.load_qwen38_device_weights

        def _spy_load(*args, **kwargs):
            seen_verify.append(bool(kwargs["verify"] if "verify" in kwargs else True))
            return orig_load(*args, **kwargs)

        with patch.object(weights_pools, "load_qwen38_device_weights", side_effect=_spy_load):
            mod_sampling._COMPILED_CACHE.clear()
            r_def = q38r.Qwen38Runner(q38_runner_cfg(
                ckpt, reuse_cache=False, decode_buckets=[2], prefill_parallel_mode="single",
                prefill_token_buckets=[16], async_token_subst=True, enable_cuda_graph=True, aot_dispatch=True,
                pools={"gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": 64, "page_size": 16}, "indexer_k": {"num_blocks": 64}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 32}},
            ))
            r_def.init()
            assert seen_verify[-1] is False
            assert r_def._future_token_ids_map is not None
            assert len(mod_sampling._COMPILED_CACHE) >= 1
            r_def.close()

            r_true = q38r.Qwen38Runner(q38_runner_cfg(
                ckpt, reuse_cache=False, verify_weights=True, decode_buckets=[2], prefill_parallel_mode="single",
                prefill_token_buckets=[16],
                pools={"gdn_state": {"slots": 8}, "qsa_kv": {"num_blocks": 64, "page_size": 16}, "indexer_k": {"num_blocks": 64}, "ple_conv": {"slots": 8}, "draft_kv": {"num_blocks": 32}},
            ))
            r_true.init()
            assert seen_verify[-1] is True
            r_true.close()


def test_wired_mtp_device_warmup_bridge_prefill_buckets_and_lru_guardrails(monkeypatch, tmp_path: Path) -> None:
    """Wired MtpDevice.warmup prewarms _PREFILL_Q_BUCKETS + mtp_bridge with 0 post-boot compiles + LRU guardrail."""
    _, _, devs = require_jax(2)
    cfg = q38_config()
    ckpt = write_q38_ckpt(str(tmp_path / "q38_wired_mtp"), cfg, seed=83)

    with patch.object(k_gmm, "fused_moe_gmm", ep_jax_gmm):
        jw, lm_w = mtp_exec._load_mtp_weights(cfg, ckpt, fp8_weights=False, trunk_embed=None)
        face = mtp_exec.Qwen38MtpFace(
            cfg, jw, lm_w, num_pages=32, page_tokens=16, n=2, ep=False, aot_on=True,
            buckets=(2,), q_buckets=(1, 4), devices=devs[:2], propose_steps=(3,), gmm_fn=ep_jax_gmm,
        )
        face._pd_role = "prefill"
        face._prefill_token_buckets = (128, 512)
        warmed = face.warmup(pps=8, propose_steps=(3,))
        assert (2, 128, 8) in warmed and (2, 512, 8) in warmed and (2, 1024, 8) in warmed
        assert face._aot is not None and face._aot.stats()["jit_calls"] == 0
        aot_before = int(face._aot.stats()["aot_calls"])

        pk_fn = mtp_bridge.get_pack_fn(face, 2, 128, int(cfg.hc_dim))
        upd_fn = mtp_bridge._get_upd_last_pad_fn(face, 1, 128, int(cfg.hidden_size), int(cfg.hc_dim))
        assert pk_fn._cache_size() >= 1
        pk_before = int(pk_fn._cache_size())

        # Prefill q_len=40 exercises cqb=128 + batch=1 upd_last_pad without triggering new compiles.
        comm_pf, last_pair = mtp_bridge.commit_fast(face, [list(range(1, 41))], np.zeros((40, cfg.hc_dim), np.float32), [[1, 2, 3]], [0], last_only_rows=True)
        assert len(comm_pf.first_proposal) == 1 and last_pair is not None
        assert upd_fn is face._greedy_jits[("dev_upd_last_pad", 1, 128, int(cfg.hidden_size), int(cfg.hc_dim))]
        assert int(pk_fn._cache_size()) == pk_before
        assert face._aot.stats()["jit_calls"] == 0 and face._aot.stats()["aot_calls"] > aot_before

        face_both = mtp_exec.Qwen38MtpFace(cfg, jw, lm_w, num_pages=32, page_tokens=16, n=2, ep=False, aot_on=True, buckets=(2,), q_buckets=(1, 4), devices=devs[:2], propose_steps=(3,), gmm_fn=ep_jax_gmm)
        face_both.warmup(pps=8, propose_steps=(3,))
        assert face_both._aot is not None
        prop_res = face_both.propose([7], np.zeros((1, cfg.hc_dim), np.float32), [[4, 5]], [0], num_tokens=4)
        assert prop_res.draft_tokens.shape == (1, 4) and face_both._aot.stats()["jit_calls"] == 0
        round_res, first_toks, _, _ = face_both.commit_and_propose_device([list(range(1, 3))], np.zeros((2, cfg.hc_dim), np.float32), [[4, 5]], [0], 2)
        assert round_res.draft_ids_device is not None and first_toks is not None and round_res.draft_tokens is not None

    # Verify ple_device.resolve_ple_allow_lru guardrail: /dev/shm must disable LRU, explicit non-shm obeys free headroom.
    monkeypatch.setenv("RTP_TPU_PLE_LRU", "1")
    monkeypatch.setenv("RTP_TPU_REMOTE_CACHE_DIR", "/dev/shm/rtp_ple_guardrail_test")
    assert ple_device.resolve_ple_allow_lru() is False
    monkeypatch.setenv("RTP_TPU_REMOTE_CACHE_DIR", str(tmp_path / "ple_nvme"))
    monkeypatch.setenv("RTP_TPU_PLE_LRU", "0")
    assert ple_device.resolve_ple_allow_lru() is False


def test_qsa_configurable_p_buckets_and_fp8_scan_weights_parity(monkeypatch, tmp_path: Path) -> None:
    """Verify QSA configurable p_buckets parity and weights_fp8/prefill_scan_weights pipelined transfer parity."""
    jax, jnp, devs = require_jax(4)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    # 1. QSA configurable p_cands ladder + parity up to p_max.
    base_cfg = qsa_paged_attn.QsaPagedAttnConfig(
        num_attention_heads=4, num_key_value_heads=2, head_dim=128,
        indexer_n_heads=2, indexer_head_dim=128, indexer_compress_ratio=16,
        indexer_block_topk=32, page_tokens=128, p_max=512, sm_scale=float(128 ** -0.5),
    )
    assert qsa_paged_attn._resolve_p_cands(base_cfg, 512, 8) == [64, 256]
    assert qsa_paged_attn._resolve_p_cands(base_cfg._replace(p_buckets=(128, 256)), 512, 8) == [128, 256]
    monkeypatch.setenv("RTP_TPU_QSA_P_BUCKETS", "64,128")
    assert qsa_paged_attn._resolve_p_cands(base_cfg, 512, 8) == [64, 128]
    monkeypatch.delenv("RTP_TPU_QSA_P_BUCKETS", raising=False)

    rng = np.random.default_rng(19)
    n_phys, p_max, pb, di, kvh, ht, d, t_loc = 256, 256, 8, 128, 2, 4, 128, 8
    qk = jnp.asarray(rng.normal(0.0, 0.2, (n_phys, 128, kvh, d)).astype(np.float32), jnp.bfloat16)
    qv = jnp.asarray(rng.normal(0.0, 0.2, (n_phys, 128, kvh, d)).astype(np.float32), jnp.bfloat16)
    qi_f, qi_s = qsa_paged_attn.quantize_indexer_blocks_fp8(jnp, jax.lax, jnp.asarray(rng.normal(0.0, 0.2, (n_phys, pb, di)), jnp.float32))
    pt = jnp.asarray(np.arange(p_max, dtype=np.int32).reshape(1, p_max))
    q_r = jnp.asarray(rng.normal(0.0, 0.2, (t_loc, ht, d)).astype(np.float32), jnp.bfloat16)
    q_i = jnp.asarray(rng.normal(0.0, 0.2, (t_loc, 2, di)).astype(np.float32), jnp.bfloat16)
    seq_q = jnp.zeros((t_loc,), jnp.int32)
    val_q = jnp.ones((t_loc,), jnp.bool_)

    off_cfg = base_cfg._replace(p_max=p_max, p_buckets=())
    lat_cfg = base_cfg._replace(p_max=p_max, p_buckets=(32, 128))
    for prev in (0, 128, 2048):
        pos_q = jnp.arange(prev, prev + t_loc, dtype=jnp.int32)
        kvl = jnp.array([prev + t_loc], jnp.int32)
        ref = np.asarray(qsa_paged_attn.qsa_paged_attn_forward(jax, jnp, jax.lax, off_cfg, q_r, q_i, qk, qv, qi_f, qi_s, pt, pos_q, seq_q, val_q, kvl, jnp.int32(t_loc), ring_axis=None, ring_size=1, rank_i32=jnp.int32(0), blocks_per_rank=n_phys))
        got = np.asarray(qsa_paged_attn.qsa_paged_attn_forward(jax, jnp, jax.lax, lat_cfg, q_r, q_i, qk, qv, qi_f, qi_s, pt, pos_q, seq_q, val_q, kvl, jnp.int32(t_loc), ring_axis=None, ring_size=1, rank_i32=jnp.int32(0), blocks_per_rank=n_phys))
        np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)

    cfg = q38_config()
    ckpt = write_q38_ckpt(str(tmp_path / "q38_fp8_scan"), cfg, seed=97)
    devs4 = devs[:4]
    dw = weights_pools.load_qwen38_device_weights(ckpt, cfg, devices=devs4, ple_placement="cpu", verify=False)
    sw = weights_pools.DeviceLeafSegmentWeights(dw, cfg, projection_merged=True)
    mesh4 = Mesh(np.asarray(devs4, dtype=object).reshape(4, 1, 1), ("cp", "tp", "ep"))
    ep_sh, stk_ep, repl_sh = NamedSharding(mesh4, P("cp", "tp")), NamedSharding(mesh4, P(None, "cp", "tp")), NamedSharding(mesh4, P())
    n_lyr, n_exp, hid, inter = 2, int(cfg.num_experts), int(cfg.hidden_size), int(cfg.moe_intermediate_size)
    e_l = n_exp // 4
    w_q = rng.normal(0.0, 0.1, (n_lyr, n_exp, hid, inter)).astype(np.float32)
    w_s = rng.uniform(0.1, 1.0, (n_lyr, n_exp, 1, 1, inter)).astype(np.float32)
    out_ep = weights_fp8.place_group([[w_q[li], w_s[li]] for li in range(n_lyr)], {0, 1}, ((0, 1),), cp_sz=4, tp_sz=1, ep_sz=4, e_l=e_l, devs=devs4, ep_sh=ep_sh, repl_sh=repl_sh, stk_ep=stk_ep, jax=jax, lax=jax.lax, jnp=jnp, scache={}, reblock=True)
    np.testing.assert_allclose(np.asarray(jax.device_get(out_ep[0])).reshape(n_lyr, n_exp, hid, inter), w_q, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(jax.device_get(out_ep[1])).reshape(n_lyr, n_exp, inter), w_s.reshape(n_lyr, n_exp, inter), atol=1e-5, rtol=1e-5)

    wa_t = jnp.asarray(rng.normal(0.0, 0.25, (256, 256)).astype(np.float32), jnp.bfloat16)
    wb_t = jnp.asarray(rng.normal(0.0, 0.25, (256, 256)).astype(np.float32), jnp.bfloat16)
    qa_1, sa_1 = weights_fp8.quantize_2d_fp8(wa_t, jax=jax, jnp=jnp, device=devs4[0])
    qb_1, sb_1 = weights_fp8.quantize_2d_fp8(wb_t, jax=jax, jnp=jnp, device=devs4[0])
    pair_q = weights_fp8._quant_pair_2d_fp8(wa_t, wb_t, jax=jax, jnp=jnp, device=devs4[0])
    assert pair_q is not None and len(pair_q) == 6
    for idx_q, ref_q in enumerate((qa_1, sa_1, qb_1, sb_1)):
        np.testing.assert_allclose(np.asarray(pair_q[idx_q], np.float32), np.asarray(ref_q, np.float32), atol=0.0, rtol=0.0)
    layers = [sw.layer(i) for i in range(cfg.num_hidden_layers)]
    sc = weights_fp8.build_tp_dense_scan_pack(cfg, layers, sw.mixer(), flatten_fn=weights_pools.flatten_segment_layer, make_bound_fn=weights_pools.make_dense_bound, jax=jax, lax=jax.lax, jnp=jnp, mesh=mesh4, cp_sz=4, tp_sz=1, ep_sz=4, P=P, ep_axes=("cp", "tp"), dense_fp8=False, devs=devs4, dev_key=tuple(spmd_mesh.device_id(d, i) for i, d in enumerate(devs4)), is_tpu=False, is_nvfp4=False)
    assert len(sc.c_stack) > 0
    l_sigs = tuple((bool(x), bool(y)) for x, y in zip(sc.is_gdn, sc.has_ple))
    head_g, scan_g, tail_g = prefill_scan_weights.split_longest_scan_groups(layer_compile.plan_layer_groups(l_sigs))
    layer_w, _layer_sp, scan_w, _scan_sp = prefill_scan_weights.build_prefill_layer_and_scan_weights(sc, head_g, scan_g, tail_g, mesh=mesh4, P=P, jax=jax, jnp=jnp, drop_scan_stacks=True)
    assert len(layer_w) == cfg.num_hidden_layers and (scan_w is None if not scan_g else len(scan_w) > 0)
    assert sc.c_stack == () and sc.g_stack == () and sc.q_stack == () and sc.p_stack == ()
    assert all(not a.is_deleted() for a in sc.m_flat if a is not None and "is_deleted" in dir(a))


def test_prefill_zero_recompile_guard_enforced_and_bucket_mapped(tmp_path: Path) -> None:
    """Verify warmup maps raw buckets via _bucket_for and ZeroRecompileGuard fails loudly on unwarmed buckets."""
    jax, jnp, devs = require_jax(4)
    cfg = q38_config()
    ckpt = write_q38_ckpt(str(tmp_path / "q38_guard_strict"), cfg, seed=101)
    with patch.object(k_gmm, "fused_moe_gmm", ep_jax_gmm):
        devs4 = devs[:4]
        dw = weights_pools.load_qwen38_device_weights(ckpt, cfg, devices=devs4, ple_placement="cpu", verify=False)
        sw = weights_pools.DeviceLeafSegmentWeights(dw, cfg, projection_merged=True)
        mesh4 = jax.sharding.Mesh(np.asarray(devs4, dtype=object).reshape(4, 1, 1), ("cp", "tp", "ep"))
        store = pools_store.Qwen38PoolStore(cfg, jnp, state_slots=8, ple_slots=8, kv_num_blocks=64, page_tokens=16, arrays=None, put=jax.device_put, device_of=sw.device_of, jax_mod=jax, mesh=mesh4, pool_axis="cp")
        spmd_b = qcfg.parse_spmd_config({"prefill_parallel_mode": "cp_ep", "prefill_token_buckets": [16, 32]}, visible_devices=4)
        pf = prefill_spmd.Qwen38SpmdPrefill(cfg, sw, store, spmd_b, devices=devs4, gmm_fn=ep_jax_gmm)
        assert pf.warmup((12,), capture_aux=(False,)) == [16]
        assert pf._assert_no_runtime_compile is True and pf._guard_armed is True
        execs0 = int(pf.stats()["layer_compile"]["unique_executables"])
        b_ok = q38_batch(tuple(range(1, 9)), tuple(range(8)), (0,), (8,), (0, 8), ((1,),), "prefill")
        out_ok = np.asarray(pf.forward(b_ok, [1], last_only=True))
        assert out_ok.shape == (1, cfg.hidden_size) and not np.any(np.isnan(out_ok))
        assert int(pf.stats()["layer_compile"]["unique_executables"]) == execs0
        assert pf.stats()["recompile_guard"]["checks"] == 1 and pf.stats()["recompile_guard"]["last_passed"] is True
        b_unwarmed = q38_batch(tuple(range(1, 25)), tuple(range(24)), (0,), (24,), (0, 24), ((2, 3),), "prefill")
        with pytest.raises(qcfg.SpmdPrefillError, match="runtime compile forbidden after warmup"):
            pf.forward(b_unwarmed, [2], last_only=True)


@pytest.mark.parametrize("mesh_shape,tp,is_fp8", [((4, 1), 1, True), ((1, 4), 4, True), ((1, 4), 4, False)])
def test_qwen35_multidevice_fp8_weights_no_device_mismatch(mesh_shape, tp, is_fp8) -> None:
    """Verify qwen35/weights.py _load_bf16_mat/_load_linear_mat/_load_swiglu_pair work on cp>1 and tp>1 FP8 meshes."""
    from types import SimpleNamespace

    jax, jnp, devs = require_jax(4)
    rng = np.random.default_rng(109)
    cfg35 = q35_config()
    h, inter, q_dim = int(cfg35.hidden_size), int(cfg35.shared_expert_intermediate_size or 64), int(cfg35.num_attention_heads) * int(cfg35.head_dim)
    w_m = np.asarray(jnp.asarray(rng.normal(0.0, 0.2, (256, 256)).astype(np.float32), jnp.float8_e4m3fn))
    s_m = rng.uniform(0.1, 0.5, (2, 2)).astype(np.float32)
    w_q = np.asarray(jnp.asarray(rng.normal(0.0, 0.2, (q_dim, h)).astype(np.float32), jnp.float8_e4m3fn))
    s_q = rng.uniform(0.1, 0.5, (max(1, (q_dim + 127) // 128), max(1, (h + 127) // 128))).astype(np.float32)

    class _Src(dict):
        def iter_tensors(self, names):
            for nm in names:
                if nm in self:
                    yield nm, self[nm]

        def tensor_spec(self, key):
            a = self[key]
            return SimpleNamespace(dtype=("F8_E4M3" if a.dtype == np.uint8 or "float8" in str(a.dtype) else "F32"), shape=tuple(a.shape))

    src = _Src({
        "m.weight": w_m, "m.weight_scale_inv": s_m,
        "model.layers.0.self_attn.q_proj.weight": w_q, "model.layers.0.self_attn.q_proj.weight_scale_inv": s_q,
        "model.layers.0.self_attn.o_proj.weight": w_q, "model.layers.0.self_attn.o_proj.weight_scale_inv": s_q,
        "model.layers.0.mlp.shared_expert.gate_proj.weight": rng.normal(0.0, 0.2, (inter, h)).astype(np.float32),
        "model.layers.0.mlp.shared_expert.up_proj.weight": rng.normal(0.0, 0.2, (inter, h)).astype(np.float32),
        "model.layers.0.mlp.shared_expert.down_proj.weight": rng.normal(0.0, 0.2, (h, inter)).astype(np.float32),
    })
    mesh = jax.sharding.Mesh(np.asarray(devs[:4], dtype=object).reshape(mesh_shape), ("cp", "tp"))
    mat = q35w._load_bf16_mat(src, "m.weight", src, devs[0], mesh, jax, jnp)
    ref_m = w_qb.dequant_fp8_blockwise_np(w_m, s_m)
    assert mat.sharding.mesh == mesh and cos_sim(np.asarray(jax.device_get(mat), np.float32), ref_m) >= 0.999
    for sdim in (0, 1):
        k_nm = "model.layers.0.self_attn.o_proj.weight" if sdim == 1 else "model.layers.0.self_attn.q_proj.weight"
        lw, ls = q35w._load_linear_mat(src, k_nm, src, cfg35, tp, is_fp8, jax, jnp, jax.lax, mesh, slice_dim=sdim)
        assert lw.sharding.mesh == mesh
        assert (ls is not None and ls.sharding.mesh == mesh) if is_fp8 else (ls is None)
    wgu, sgu, wdd, sdd = q35w._load_swiglu_pair(src, "model.layers.0.mlp.shared_expert", src, cfg35, tp, True, jax, jnp, mesh)
    assert wgu.sharding.mesh == mesh and sgu.sharding.mesh == mesh and wdd.sharding.mesh == mesh and sdd.sharding.mesh == mesh


@pytest.mark.parametrize("mtp_layers", [0, 1])
def test_qwen38_runner_decode_async_zero_recompile_across_n_seq(tmp_path: Path, mtp_layers: int) -> None:
    """Verify Qwen38Runner Decode Async (row_width=1 and >1) triggers 0 runtime compiles across n_seq=1..8."""
    jax, jnp, devs = require_jax(8)
    cfg = q38_config(
        num_attention_heads=8, num_key_value_heads=2, linear_num_key_heads=8, linear_num_value_heads=8,
        mtp_num_hidden_layers=mtp_layers,
    )
    ckpt = write_q38_ckpt(str(tmp_path / f"q38_dec_async_{mtp_layers}"), cfg, seed=113 + mtp_layers)
    if mtp_layers == 0:
        import json as _json, struct as _struct
        from _test_helpers import write_st

        for sf in sorted(Path(ckpt).glob("*.safetensors")):
            blob = sf.read_bytes()
            hlen = _struct.unpack("<Q", blob[:8])[0]
            hdr, pay = _json.loads(blob[8 : 8 + hlen]), blob[8 + hlen :]
            write_st(sf, {k: (v["dtype"], v["shape"], pay[v["data_offsets"][0] : v["data_offsets"][1]]) for k, v in hdr.items() if k != "__metadata__" and not k.startswith("mtp.")})
    with patch.object(k_gmm, "fused_moe_gmm", ep_jax_gmm):
        mod_sampling.reset_sampling_compile_cache()
        spmd_runner._PAD_1D_JIT_CACHE.clear()
        spmd_runner._PAD_2D_JIT_CACHE.clear()
        spmd_runner._BCAST_ROWS_JIT_CACHE.clear()
        r = q38r.Qwen38Runner(q38_runner_cfg(
            ckpt,
            pools={"gdn_state": {"slots": 16}, "qsa_kv": {"num_blocks": 128, "page_size": 16}, "indexer_k": {"num_blocks": 128}, "ple_conv": {"slots": 16}, "draft_kv": {"num_blocks": 32}},
            reuse_cache=False, decode_buckets=[4, 8], async_token_subst=True, enable_cuda_graph=True, aot_dispatch=True,
            prefill_parallel_mode="cp_ep", decode_parallel_mode="dp_ep", prefill_token_buckets=[16],
        ))
        r.init()
        cbt_keys = ("linear", "indexer_state", "ple_conv_state", "ple_ngram_ctx", "indexer_rope_positions")
        for n_seq in range(1, 9):
            sam_b, aux_b = set(mod_sampling._COMPILED_CACHE), set(mod_sampling._AUX_JIT_CACHE)
            p1_b, p2_b, bc_b = len(spmd_runner._PAD_1D_JIT_CACHE), len(spmd_runner._PAD_2D_JIT_CACHE), len(spmd_runner._BCAST_ROWS_JIT_CACHE)
            u_b = async_spec_pipeline._make_update_future_map_jit(False)._cache_size()
            rw_b = async_spec_pipeline._make_update_future_map_rows_jit(False)._cache_size()
            rs_b = async_spec_pipeline._make_resolve_future_ids_jit()._cache_size()
            r.forward({
                INPUT_TOKEN_IDS: [10 + i for i in range(n_seq)], INPUT_SEQ_LENS: [4] * n_seq,
                INPUT_CU_SEQLENS: list(range(n_seq + 1)), INPUT_POSITIONS: [4] * n_seq, INPUT_Q_LENS: [1] * n_seq,
                INPUT_BLOCK_TABLES: [[i * 16 + 1] for i in range(n_seq)],
                INPUT_CACHE_BLOCK_TABLES: {t: [[i * 16 + 1] for i in range(n_seq)] for t in cbt_keys},
                "request_ids": [100 + i for i in range(n_seq)], INPUT_MODE: MODE_DECODE,
            })
            assert set(mod_sampling._COMPILED_CACHE) == sam_b and set(mod_sampling._AUX_JIT_CACHE) == aux_b
            assert len(spmd_runner._PAD_1D_JIT_CACHE) == p1_b and len(spmd_runner._PAD_2D_JIT_CACHE) == p2_b and len(spmd_runner._BCAST_ROWS_JIT_CACHE) == bc_b
            assert async_spec_pipeline._make_update_future_map_jit(False)._cache_size() == u_b
            assert async_spec_pipeline._make_update_future_map_rows_jit(False)._cache_size() == rw_b
            assert async_spec_pipeline._make_resolve_future_ids_jit()._cache_size() == rs_b
        # Also guard decode_buckets=[1, 2, 4, 8] when dp_size=4 returns (4, H) for n_seq=1.
        r.decode_buckets = [1, 2, 4, 8]
        r.update_future_map_greedy(
            jax.device_put(jnp.zeros((4, cfg.hidden_size), jnp.float32), r._decode_rs._repl),
            r._decode_rs.embed_bf16(), {"slot_indices": [0]}, 1,
            sharding_or_device=r._decode_rs._repl, align_hidden=False, buckets=(1, 2, 4, 8),
        )
        r.close()


def test_qwen38_mtp_draft_pps_bucket_aligned_with_valid_buckets(tmp_path: Path) -> None:
    """Verify Qwen38MtpFace._draft_pps_bucket aligns with valid_pps_buckets (num_pages=32, qlen=700 -> jit_calls=0)."""
    _, _, devs = require_jax(2)
    cfg = q38_config()
    ckpt = write_q38_ckpt(str(tmp_path / "q38_mtp_pps32"), cfg, seed=127)
    with patch.object(k_gmm, "fused_moe_gmm", ep_jax_gmm):
        jw, lm_w = mtp_exec._load_mtp_weights(cfg, ckpt, fp8_weights=False, trunk_embed=None)
        face = mtp_exec.Qwen38MtpFace(
            cfg, jw, lm_w, num_pages=32, page_tokens=16, n=2, ep=False, aot_on=True,
            buckets=(2,), q_buckets=(1, 4), devices=devs[:2], propose_steps=(3,), gmm_fn=ep_jax_gmm,
        )
        face.warmup(propose_steps=(3,))
        assert face.valid_pps_buckets() == (8, 32) and face._draft_pps_bucket(44) == 32
        assert face._aot is not None and face._aot.stats()["jit_calls"] == 0
        res, _ = mtp_bridge.commit_fast(
            face, [list(range(1, 701))], np.zeros((700, cfg.hc_dim), np.float32), [list(range(32))], [0],
        )
        assert len(res.first_proposal) == 1 and face._aot.stats()["jit_calls"] == 0


def test_exec_disk_cache_default_16g_and_decode_role_skips_prefill_q_buckets(monkeypatch) -> None:
    """Verify ExecDiskCache defaults to 16 GiB (overridable) and PD decode skips unused prefill_q_buckets."""
    from rtp_llm.tpu.worker.models.qwen38 import warmup_plan
    from rtp_llm.tpu.worker.runtime import exec_disk_cache

    assert exec_disk_cache._DEFAULT_MAX_BYTES == 16 * (1 << 30)
    monkeypatch.delenv(exec_disk_cache.EXEC_DISK_MAX_BYTES_ENV, raising=False)
    assert exec_disk_cache.ExecDiskCache(enabled=False)._max_cache_bytes == 16 * (1 << 30)
    monkeypatch.setenv(exec_disk_cache.EXEC_DISK_MAX_BYTES_ENV, str(4 * (1 << 30)))
    assert exec_disk_cache.ExecDiskCache(enabled=False)._max_cache_bytes == 4 * (1 << 30)

    seen_flags = []
    with patch.object(warmup_plan, "run_mtp_warmup_plan", side_effect=lambda *a, **kw: seen_flags.append(kw["include_prefill_q_buckets"]) or type("_R", (), {"warmed": ()})()):
        for role, expected in (("decode", False), ("prefill", True), ("both", True)):
            fake_face = type("_F", (), {"_pd_role": role, "_pool_lock": threading.Lock(), "_precompile_workers": 1})()
            mtp_exec.Qwen38MtpFace.warmup(fake_face)
            assert seen_flags[-1] is expected


def test_ple_table_device_sharded_for_mesh_matches_set_ordered_addressable_devices() -> None:
    """PleTableDevice.sharded_for_mesh must map shards by device_id even when len(addr_devs) == len(shards)."""
    jax, jnp, devs = require_jax(4)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from rtp_llm.tpu.worker.weights import ple_device

    fake_devs = [type("_Dev", (), {"id": i})() for i in range(4)]
    fake_shards = [type("_Sh", (), {"device_id": i, "data": np.full((2, 4), float(i), np.float32)})() for i in range(4)]
    tbl_fake = ple_device.PleTableDevice(
        fake_shards, fake_devs, num_rows=8, rows_per_rank=2, packed_rows_per_rank=2, pack_rows=1,
        head_dim=4, scale=1.0, scale_name="s", split_parts=1, real_jax=True, ple_dtype="BF16",
    )
    rev_order = [fake_devs[2], fake_devs[0], fake_devs[3], fake_devs[1]]
    captured = {}

    class _FakeSharding:
        def __init__(self, mesh, spec) -> None:
            self.mesh, self.spec, self.addressable_devices = mesh, spec, set(rev_order)

    class _FakeJax:
        def make_array_from_single_device_arrays(self, shape, sharding, arrays):
            captured.update({"shape": shape, "addr": list(sharding.addressable_devices), "arrays": list(arrays)})
            return ("sharded", shape)

    fake_mesh = type("_Mesh", (), {"devices": np.array(fake_devs, dtype=object)})()
    fake_sh = _FakeSharding(fake_mesh, P("dp", None))
    assert tbl_fake.sharded_for_mesh(_FakeJax(), fake_mesh, fake_sh) == ("sharded", (4, 2, 4))
    assert [int(a.device_id) for a in captured["arrays"]] == [int(d.id) for d in captured["addr"]]

    raw = np.arange(32, dtype=np.float32).reshape(4, 2, 4)
    shards_real = [jax.device_put(raw[i : i + 1], devs[i]) for i in range(4)]
    tbl_real = ple_device.PleTableDevice(
        shards_real, devs[:4], num_rows=8, rows_per_rank=2, packed_rows_per_rank=2, pack_rows=1,
        head_dim=4, scale=1.0, scale_name="s", split_parts=1, real_jax=True, jax_mod=jax, lax_mod=jax.lax, jnp_mod=jnp, ple_dtype="BF16",
    )
    mesh = Mesh(np.array(devs[:4]), ("b",))
    arr_sh = tbl_real.sharded_for_mesh(jax, mesh, NamedSharding(mesh, P("b", None, None)))
    assert arr_sh is not None
    np.testing.assert_allclose(np.asarray(jax.device_get(arr_sh)), raw)


def _load_temp_rtp_mod(monkeypatch, name: str, path: Path, src: str):
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


def test_exec_disk_cache_invalidates_on_deep_module_chain_and_referenced_constants(monkeypatch, tmp_path: Path) -> None:
    """Nested depth>=4 module chain + referenced scalar/tuple/nested constants invalidate keys; unreferenced globals do not."""
    jax, _, devs = require_jax(4)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    compile_cache.reset_active_scope()
    exec_disk_cache.reset_default_cache()
    monkeypatch.setenv(exec_disk_cache.EXEC_DISK_CACHE_ENV, "1")
    prev_cc = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        mod_b = _load_temp_rtp_mod(
            monkeypatch, "rtp_llm._ut_depth_b", tmp_path / "ut_depth_b.py",
            "SCALAR_SCALE = 2\nTUPLE_CFG = (1, 'v1', b'\\x01', True, 0.5, frozenset((7,)))\nNESTED_OFFSET = 5\nUNRELATED_CONST = 999\n"
            "def unrelated_fn(z):\n    return z + 100.0\n"
            "def helper_with_default(z, *, k=24):\n    return (z + float(k)) * float(SCALAR_SCALE)\n"
            "def g3(z):\n    def _inner(v):\n        return v + float(NESTED_OFFSET)\n"
            "    return _inner(helper_with_default(z)) + float(TUPLE_CFG[0])\n",
        )
        mod_a = _load_temp_rtp_mod(
            monkeypatch, "rtp_llm._ut_depth_a", tmp_path / "ut_depth_a.py",
            "import sys\nmod_b = sys.modules['rtp_llm._ut_depth_b']\ndef g2(z):\n    return mod_b.g3(z)\n",
        )
        g1 = lambda z: mod_a.g2(z)
        mesh = Mesh(np.array(devs[:4]).reshape(2, 2), ("cp", "tp"))
        sh = NamedSharding(mesh, P("cp", None))
        x0 = jax.device_put(np.ones((4, 2), np.float32), sh)
        traces = [0]

        def _body(x):
            traces[0] += 1
            return g1(x)

        jf = jax.jit(spmd_mesh.shard_map_compat(jax, _body, mesh=mesh, in_specs=(P("cp", None),), out_specs=P("cp", None)))
        cache = exec_disk_cache.ExecDiskCache(scope_dir=str(tmp_path / "deep_scope"), scope_key="deep_s1")
        k0 = exec_disk_cache.build_exec_cache_key(scope_key="deep_s1", logical_key=("deep", 1), fn=jf, sample_args=(x0,))
        kept0 = aot_compile.precompile_bucket_ladder([(("deep", 1), jf, (x0,))], workers=1, label="ut_deep_cold", exec_cache=cache)
        assert kept0 is not None and traces[0] == 1 and cache.stats().saves == 1
        kept_hit = aot_compile.precompile_bucket_ladder([(("deep", 1), jf, (x0,))], workers=1, label="ut_deep_hit", exec_cache=cache)
        assert kept_hit is not None and kept_hit[0][0] is None and traces[0] == 1 and cache.stats().hits == 1

        mod_b.UNRELATED_CONST = 7777
        mod_b.unrelated_fn = lambda z: z - 55.0
        mod_b.EXTRA_UNREF = (9, 8)
        assert exec_disk_cache.build_exec_cache_key(scope_key="deep_s1", logical_key=("deep", 1), fn=jf, sample_args=(x0,)) == k0
        assert cache.load(("deep", 1), jf, (x0,)) is not None

        def _mut_b(sc=2, tp=(1, "v1", b"\x01", True, 0.5, frozenset((7,))), no=5, k=24):
            mod_b.SCALAR_SCALE, mod_b.TUPLE_CFG, mod_b.NESTED_OFFSET = sc, tp, no
            mod_b.helper_with_default.__kwdefaults__["k"] = k

        for mut_kw in ({"k": 32}, {"sc": 3}, {"tp": (1, "v2", b"\x01", False, 0.5, frozenset((8,)))}, {"no": 9}):
            _mut_b(**mut_kw)
            assert exec_disk_cache.build_exec_cache_key(scope_key="deep_s1", logical_key=("deep", 1), fn=jf, sample_args=(x0,)) != k0
            assert cache.load(("deep", 1), jf, (x0,)) is None
            _mut_b()
            assert exec_disk_cache.build_exec_cache_key(scope_key="deep_s1", logical_key=("deep", 1), fn=jf, sample_args=(x0,)) == k0

        jf_moe = jax.jit(lambda x: batch_types.moe_forward_qwen38(None, None, None, None, None, None, None, None, None, None, None, x))
        km_base = exec_disk_cache.build_exec_cache_key(scope_key="deep_s1", logical_key=("moe", 1), fn=jf_moe, sample_args=(x0,))
        monkeypatch.setitem(ep_moe.select_decode_moe_regime.__kwdefaults__, "lowtok_max_tokens", 32)
        assert exec_disk_cache.build_exec_cache_key(scope_key="deep_s1", logical_key=("moe", 1), fn=jf_moe, sample_args=(x0,)) != km_base
    finally:
        jax.config.update("jax_enable_compilation_cache", prev_cc)


