# -*- coding: utf-8 -*-
"""Standalone CPU-JAX unit tests for Qwen3.8 axis-0 pool sharding, mesh alias, and on-device RS sync."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import numpy as np
import pytest

import _fake_jax as fj
import _qwen_test_ckpt as qck
from _test_helpers import require_jax
from rtp_llm.tpu.worker.models.qwen38 import pool_sharding as ps, pools_store
from rtp_llm.tpu.worker.runtime import spmd_mesh


def test_sharded_pool_spec_validation_and_partition_spec() -> None:
    """Verify ShardedPoolSpec divisibility checks, ShardedSlotMeta, and pool_partition_spec."""
    _, _, _ = require_jax(1)
    from jax.sharding import PartitionSpec as P

    spec = ps.ShardedPoolSpec(
        pool_axis="cp",
        num_shards=8,
        kv_num_blocks=64,
        state_slots=64,
        ple_conv_slots=64,
        page_tokens=128,
    )
    meta = spec.slot_meta()
    assert meta == ps.ShardedSlotMeta(slots_per_rank=8, blocks_per_rank=8)
    assert ps.pool_partition_spec(P, "cp") == P("cp")
    assert ps.pool_partition_spec(P, "tp") == P("tp")
    assert ps.pool_partition_spec(P, None) == P()

    with pytest.raises(ValueError, match="kv_num_blocks"):
        ps.ShardedPoolSpec("cp", 8, 63, 64, 64, 128)
    with pytest.raises(ValueError, match="state_slots"):
        ps.ShardedPoolSpec("tp", 8, 64, 65, 64, 128)
    with pytest.raises(ValueError, match="num_shards"):
        ps.ShardedPoolSpec("cp", 0, 64, 64, 64, 128)


def test_alias_pool_on_mesh_zero_copy_pointer_identity() -> None:
    """Verify alias_pool_on_mesh preserves identical shard buffer pointers across cp/tp/b meshes."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    m_cp = Mesh(np.asarray(devs, dtype=object), ("cp",))
    m_tp = Mesh(np.asarray(devs, dtype=object), ("tp",))
    m_b = Mesh(np.asarray(devs, dtype=object), ("b",))

    host = np.arange(64 * 16, dtype=np.float32).reshape(64, 16)
    arr_cp = jax.device_put(jnp.asarray(host), NamedSharding(m_cp, P("cp")))
    arr_tp = ps.alias_pool_on_mesh(jax, arr_cp, m_tp, "tp")
    arr_b = ps.alias_pool_on_mesh(jax, arr_tp, m_b, "b")

    ptrs_cp = [s.data.unsafe_buffer_pointer() for s in arr_cp.addressable_shards]
    ptrs_tp = [s.data.unsafe_buffer_pointer() for s in arr_tp.addressable_shards]
    ptrs_b = [s.data.unsafe_buffer_pointer() for s in arr_b.addressable_shards]
    assert ptrs_cp == ptrs_tp == ptrs_b
    np.testing.assert_array_equal(np.asarray(jax.device_get(arr_b)), host)


def test_sharded_slot_read_write_and_local_page_rows_all_slots() -> None:
    """Verify sharded_slot_read/write and local_page_rows across all 64 slots on 8 CPU devices."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.asarray(devs, dtype=object), ("cp",))
    meta = ps.ShardedSlotMeta(slots_per_rank=8, blocks_per_rank=4)
    pool_sh = NamedSharding(mesh, P("cp"))
    repl_sh = NamedSharding(mesh, P())

    pool = jax.device_put(jnp.zeros((64, 6), dtype=jnp.float32), pool_sh)
    ref = np.zeros((64, 6), dtype=np.float32)

    def _step(pool_shard: Any, slot_arr: Any, val_arr: Any) -> Tuple[Any, Any]:
        rk = jax.lax.axis_index("cp")
        sl = slot_arr.reshape(())
        upd = ps.sharded_slot_write(jnp, pool_shard, val_arr, sl, rk, meta)
        got = ps.sharded_slot_read(jnp, jax.lax, upd, sl, rk, meta, "cp")
        return upd, got

    step_fn = jax.jit(
        spmd_mesh.shard_map_compat(
            jax,
            _step,
            mesh=mesh,
            in_specs=(P("cp"), P(), P()),
            out_specs=(P("cp"), P()),
        )
    )

    for sl in range(64):
        val = np.full((6,), float(sl + 100), dtype=np.float32)
        ref[sl] = val
        pool, got = step_fn(
            pool,
            jax.device_put(jnp.int32(sl), repl_sh),
            jax.device_put(jnp.asarray(val), repl_sh),
        )
        np.testing.assert_allclose(np.asarray(jax.device_get(got)), val, atol=1e-6)

    np.testing.assert_allclose(np.asarray(jax.device_get(pool)), ref, atol=1e-6)

    # Also test single-rank (axis_name=None) read fallback.
    single_got = ps.sharded_slot_read(
        jnp,
        jax.lax,
        jnp.asarray(ref),
        jnp.int32(17),
        jnp.int32(0),
        meta,
        None,
    )
    np.testing.assert_allclose(np.asarray(single_got), ref[17], atol=1e-6)

    # Verify local_page_rows + mode='drop' scatter across 8 ranks (32 blocks x 16 tokens = 512 rows).
    page_tokens = 16
    kv_pool = jax.device_put(jnp.zeros((32, page_tokens, 4), dtype=jnp.float32), pool_sh)
    global_rows = np.array([-1, 0, 15, 64, 65, 255, 511, 512], dtype=np.int32)
    row_vals = np.arange(len(global_rows) * 4, dtype=np.float32).reshape(len(global_rows), 4) + 1.0

    def _write_rows(kv_shard: Any, grows: Any, vals: Any) -> Any:
        rk = jax.lax.axis_index("cp")
        loc_ix = ps.local_page_rows(jnp, grows, page_tokens, rk, meta)
        flat = kv_shard.reshape(-1, 4).at[loc_ix].set(vals, mode="drop")
        return flat.reshape(kv_shard.shape)

    kv_out = jax.jit(
        spmd_mesh.shard_map_compat(
            jax,
            _write_rows,
            mesh=mesh,
            in_specs=(P("cp"), P(), P()),
            out_specs=P("cp"),
        )
    )(kv_pool, jax.device_put(jnp.asarray(global_rows), repl_sh), jax.device_put(jnp.asarray(row_vals), repl_sh))
    kv_flat = np.asarray(jax.device_get(kv_out)).reshape(-1, 4)
    kv_ref = np.zeros((32 * page_tokens, 4), dtype=np.float32)
    for i, gr in enumerate(global_rows):
        if 0 <= gr < 32 * page_tokens:
            kv_ref[gr] = row_vals[i]
    np.testing.assert_allclose(kv_flat, kv_ref, atol=1e-6)


def test_build_resident_and_unstack_on_device_zero_to_host_np() -> None:
    """Verify build_resident_sharded_pools + unstack_pool_to_store_on_device round-trip with ZERO to_host_np."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    m_rs = Mesh(np.asarray(devs, dtype=object), ("b",))
    m_cp = Mesh(np.asarray(devs, dtype=object), ("cp",))
    shard_b = NamedSharding(m_rs, P("b"))
    shard_cp = NamedSharding(m_cp, P("cp"))
    repl_rs = NamedSharding(m_rs, P())

    kv_blocks, state_slots, scratch_page = 32, 16, 31
    rng = np.random.default_rng(2026)

    qsa_k_0 = rng.normal(0.0, 1.0, (kv_blocks, 4, 8)).astype(np.float32)
    qsa_v_0 = rng.normal(0.0, 1.0, (kv_blocks, 4, 8)).astype(np.float32)
    idx_1 = rng.normal(0.0, 1.0, (kv_blocks, 2, 4)).astype(np.float32)
    gdn_0 = rng.normal(0.0, 1.0, (state_slots, 3, 4)).astype(np.float32)
    ple_1 = rng.normal(0.0, 1.0, (state_slots, 5)).astype(np.float32)

    # Exercise single-device, P("b") on m_rs, and P("cp") on m_cp store arrays.
    store_by_kind: Dict[str, Dict[int, Any]] = {
        "qsa_k": {0: jax.device_put(jnp.asarray(qsa_k_0), devs[2])},
        "qsa_v": {0: jax.device_put(jnp.asarray(qsa_v_0), shard_b)},
        "indexer": {1: jax.device_put(jnp.asarray(idx_1), shard_cp)},
        "gdn_recurrent": {0: jax.device_put(jnp.asarray(gdn_0), devs[5])},
        "ple_conv": {1: jax.device_put(jnp.asarray(ple_1), shard_cp)},
    }
    order = [("qsa_k", 0), ("qsa_v", 0), ("indexer", 1), ("gdn_recurrent", 0), ("ple_conv", 1)]

    # Rank r owns pages [2*r, 2*r+1]; shared prefix page 30 in col 2; scratch_page 31 in col 3.
    row_indices_by_rank = np.array(
        [[2 * r, 2 * r + 1, 30, scratch_page] for r in range(8)],
        dtype=np.int32,
    )
    # Lane 0 is scratch (-1); rank r owns active slot r+1 (1..8).
    slot_rows = np.array([[-1, r + 1, -1] for r in range(8)], dtype=np.int32)

    def _forbid(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("spmd_mesh.to_host_np must NEVER be called by pool_sharding")

    with patch.object(spmd_mesh, "to_host_np", side_effect=_forbid):
        stacked = ps.build_resident_sharded_pools(
            jax,
            m_rs,
            shard_b,
            store_by_kind,
            order,
            row_indices_by_rank,
            slot_rows,
            scratch_page,
        )
        assert set(stacked) == set(order)
        for key in order:
            assert stacked[key].sharding == shard_b

        st_qk = np.asarray(jax.device_get(stacked[("qsa_k", 0)]))
        st_ix = np.asarray(jax.device_get(stacked[("indexer", 1)]))
        st_gdn = np.asarray(jax.device_get(stacked[("gdn_recurrent", 0)]))
        st_ple = np.asarray(jax.device_get(stacked[("ple_conv", 1)]))

        for r in range(8):
            np.testing.assert_allclose(st_qk[r, 0], qsa_k_0[2 * r], atol=1e-6)
            np.testing.assert_allclose(st_qk[r, 1], qsa_k_0[2 * r + 1], atol=1e-6)
            np.testing.assert_allclose(st_qk[r, 2], qsa_k_0[30], atol=1e-6)
            np.testing.assert_allclose(st_qk[r, 3], np.zeros_like(qsa_k_0[0]), atol=1e-6)
            np.testing.assert_allclose(st_ix[r, 0], idx_1[2 * r], atol=1e-6)
            np.testing.assert_allclose(st_gdn[r, 0], np.zeros_like(gdn_0[0]), atol=1e-6)
            np.testing.assert_allclose(st_gdn[r, 1], gdn_0[r + 1], atol=1e-6)
            np.testing.assert_allclose(st_gdn[r, 2], np.zeros_like(gdn_0[0]), atol=1e-6)
            np.testing.assert_allclose(st_ple[r, 1], ple_1[r + 1], atol=1e-6)

        # Mutate stacked pools on-device (keeping shared prefix page 30 unchanged) and unstack back.
        add_delta = jax.device_put(jnp.float32(5.0), repl_rs)
        mut_stacked = {
            k: jax.jit(lambda a, d: a + d, out_shardings=shard_b)(v, add_delta)
            for k, v in stacked.items()
        }
        # Only scatter owned rank pages (columns 0, 1) and active slots; keep prefix/scratch masked.
        unstack_rows = np.array(
            [[2 * r, 2 * r + 1, scratch_page, scratch_page] for r in range(8)],
            dtype=np.int32,
        )
        ps.unstack_pool_to_store_on_device(
            jax,
            m_rs,
            mut_stacked,
            store_by_kind,
            unstack_rows,
            slot_rows,
            scratch_page,
        )

    assert store_by_kind["qsa_k"][0].sharding == jax.sharding.SingleDeviceSharding(devs[2])
    assert store_by_kind["qsa_v"][0].sharding == shard_b
    assert store_by_kind["indexer"][1].sharding == shard_cp
    assert store_by_kind["gdn_recurrent"][0].sharding == jax.sharding.SingleDeviceSharding(devs[5])
    assert store_by_kind["ple_conv"][1].sharding == shard_cp

    out_qk = np.asarray(jax.device_get(store_by_kind["qsa_k"][0]))
    out_qv = np.asarray(jax.device_get(store_by_kind["qsa_v"][0]))
    out_ix = np.asarray(jax.device_get(store_by_kind["indexer"][1]))
    out_gdn = np.asarray(jax.device_get(store_by_kind["gdn_recurrent"][0]))
    out_ple = np.asarray(jax.device_get(store_by_kind["ple_conv"][1]))

    for r in range(8):
        np.testing.assert_allclose(out_qk[2 * r], qsa_k_0[2 * r] + 5.0, atol=1e-5)
        np.testing.assert_allclose(out_qk[2 * r + 1], qsa_k_0[2 * r + 1] + 5.0, atol=1e-5)
        np.testing.assert_allclose(out_qv[2 * r], qsa_v_0[2 * r] + 5.0, atol=1e-5)
        np.testing.assert_allclose(out_qv[2 * r + 1], qsa_v_0[2 * r + 1] + 5.0, atol=1e-5)
        np.testing.assert_allclose(out_ix[2 * r], idx_1[2 * r] + 5.0, atol=1e-5)
        np.testing.assert_allclose(out_gdn[r + 1], gdn_0[r + 1] + 5.0, atol=1e-5)
        np.testing.assert_allclose(out_ple[r + 1], ple_1[r + 1] + 5.0, atol=1e-5)

    # Unreferenced prefix page 30, scratch page 31, and unowned slot 0 / slot 15 must be untouched.
    np.testing.assert_allclose(out_qk[30], qsa_k_0[30], atol=1e-6)
    np.testing.assert_allclose(out_qk[scratch_page], qsa_k_0[scratch_page], atol=1e-6)
    np.testing.assert_allclose(out_gdn[0], gdn_0[0], atol=1e-6)
    np.testing.assert_allclose(out_gdn[15], gdn_0[15], atol=1e-6)
    np.testing.assert_allclose(out_ple[0], ple_1[0], atol=1e-6)


def test_verify_donated_alias_bytes() -> None:
    """Verify verify_donated_alias_bytes passes on donated sharded pool and fails on shortfall."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.asarray(devs, dtype=object), ("cp",))
    sh = NamedSharding(mesh, P("cp"))
    pool = jax.device_put(jnp.zeros((64, 16), dtype=jnp.float32), sh)
    x = jnp.ones((16,), dtype=jnp.float32)

    fn = jax.jit(lambda a, p: (a + 1.0, p.at[0].set(a)), donate_argnums=(1,))
    comp = fn.lower(x, pool).compile()
    expected_shard_bytes = (64 // 8) * 16 * 4

    ps.verify_donated_alias_bytes(comp, expected_shard_bytes)
    with pytest.raises(RuntimeError, match="alias mismatch"):
        ps.verify_donated_alias_bytes(comp, expected_shard_bytes + 1)


def test_unstack_pool_to_store_on_device_zero_retrace_on_repeat() -> None:
    """Verify _UNSTACK_SCATTER_JITS caches closures across repeated unstack_pool_to_store_on_device calls."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    m_rs = Mesh(np.asarray(devs, dtype=object), ("b",))
    shard_b = NamedSharding(m_rs, P("b"))
    repl_rs = NamedSharding(m_rs, P())
    kv_blocks, state_slots, scratch_page = 32, 16, 31
    rng = np.random.default_rng(77)
    store_by_kind: Dict[str, Dict[int, Any]] = {
        "qsa_k": {0: jax.device_put(jnp.zeros((kv_blocks, 2, 4), dtype=jnp.float32), shard_b)},
        "gdn_recurrent": {0: jax.device_put(jnp.zeros((state_slots, 2, 4), dtype=jnp.float32), shard_b)},
    }
    row_ix = np.array([[2 * r, 2 * r + 1] for r in range(8)], dtype=np.int32)
    slot_ix = np.array([[r + 1] for r in range(8)], dtype=np.int32)
    st0 = {
        ("qsa_k", 0): jax.device_put(jnp.asarray(rng.normal(0.0, 1.0, (8, 2, 2, 4)).astype(np.float32)), shard_b),
        ("gdn_recurrent", 0): jax.device_put(jnp.asarray(rng.normal(0.0, 1.0, (8, 1, 2, 4)).astype(np.float32)), shard_b),
    }
    ps.unstack_pool_to_store_on_device(jax, m_rs, st0, store_by_kind, row_ix, slot_ix, scratch_page)
    cache_sz = len(ps._UNSTACK_SCATTER_JITS)
    assert cache_sz >= 2

    st1 = {k: jax.jit(lambda a: a + jnp.asarray(1.0, a.dtype), out_shardings=shard_b)(v) for k, v in st0.items()}
    jit_calls = [0]
    orig_jit = jax.jit

    def _count_jit(*a: Any, **kw: Any) -> Any:
        jit_calls[0] += 1
        return orig_jit(*a, **kw)

    comp_events: list[str] = []
    listening = [True]
    jax.monitoring.register_event_listener(
        lambda name, **_kw: comp_events.append(name) if (listening[0] and ("compile" in name or "/jax/core/" in name)) else None
    )
    try:
        with patch.object(jax, "jit", side_effect=_count_jit):
            ps.unstack_pool_to_store_on_device(jax, m_rs, st1, store_by_kind, row_ix, slot_ix, scratch_page)
    finally:
        listening[0] = False

    assert jit_calls[0] == 0
    assert comp_events == []
    assert len(ps._UNSTACK_SCATTER_JITS) == cache_sz
    out_q = np.asarray(jax.device_get(store_by_kind["qsa_k"][0]))
    exp_q = np.asarray(jax.device_get(st1[("qsa_k", 0)]))
    for r in range(8):
        np.testing.assert_allclose(out_q[2 * r], exp_q[r, 0], atol=1e-5)
        np.testing.assert_allclose(out_q[2 * r + 1], exp_q[r, 1], atol=1e-5)
    del repl_rs


def _assert_read_jits_no_collective(jax_mod: Any, store: Any) -> None:
    seen_keys: set[Any] = set()
    for tbl in (store.gdn_conv, store.gdn_recurrent, store.ple_conv, store.ring):
        for arr in tbl.values():
            for sh in arr.addressable_shards:
                ck = (tuple(sh.data.shape), str(sh.data.dtype), sh.device)
                if ck in store._slot_read_jits and ck not in seen_keys:
                    seen_keys.add(ck)
                    hlo = store._slot_read_jits[ck].lower(sh.data, jax_mod.device_put(np.int32(0), sh.device)).as_text().lower()
                    assert "all-gather" not in hlo and "all-to-all" not in hlo and "collective" not in hlo
    assert seen_keys == set(store._slot_read_jits.keys()) and len(seen_keys) > 0


@pytest.mark.parametrize("spec", [(), ("b",), ("cp",), (None, "tp"), ("cp", "tp")])
def test_pool_store_slot_io_no_repl_allgather(spec: Tuple[Any, ...]) -> None:
    """Verify _read_slot_row_host, warmup_slot_io, zero_slot, snapshot_slot, and restore_slot avoid P() all-gather."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    mesh = Mesh(np.asarray(devs, dtype=object), ("b",)) if spec == ("b",) else Mesh(np.asarray(devs, dtype=object).reshape(4, 2), ("cp", "tp"))
    sh = NamedSharding(mesh, P(*spec))
    cfg = qck.q38_config()
    rng = np.random.default_rng(113 + len(spec))
    store = pools_store.Qwen38PoolStore(
        cfg, jnp, state_slots=8, ple_slots=8, kv_num_blocks=8, page_tokens=8,
        arrays=None, put=jax.device_put, device_of=lambda _: devs[0], jax_mod=jax,
    )
    refs: Dict[Tuple[str, int], np.ndarray] = {}
    for kind, tbl in (("gdn_conv", store.gdn_conv), ("gdn_recurrent", store.gdn_recurrent), ("ple_conv", store.ple_conv), ("ring", store.ring)):
        for lyr, arr in list(tbl.items()):
            host = rng.normal(0.0, 1.0, tuple(int(d) for d in arr.shape)).astype(np.float32)
            refs[(kind, int(lyr))] = host
            tbl[lyr] = jax.device_put(jnp.asarray(host), sh)

    read_out_sh: List[Any] = []
    warm_out_sh: List[Any] = []
    phase = ["read"]
    orig_jit = jax.jit

    def _spy_jit(fn: Any, *a: Any, **kw: Any) -> Any:
        osh = kw["out_shardings"] if "out_shardings" in kw else None
        if osh is not None:
            (read_out_sh if phase[0] == "read" else warm_out_sh).append(osh)
        return orig_jit(fn, *a, **kw)

    g0 = int(cfg.gdn_layers[0])
    with patch.object(jax, "jit", side_effect=_spy_jit):
        for sl in (0, 1, 7):
            np.testing.assert_allclose(
                pools_store._read_slot_row_host(store.gdn_conv[g0], sl, jit_cache={}),
                refs[("gdn_conv", g0)][sl],
                atol=1e-6,
            )
        phase[0] = "warm"
        store.warmup_slot_io(0)

    assert read_out_sh == []
    if spec != ():
        assert not any(spmd_mesh._is_named_sharding(s) and not any(s.spec) for s in warm_out_sh)
    _assert_read_jits_no_collective(jax, store)

    comp_events: List[str] = []
    listening = [True]
    jax.monitoring.register_event_listener(
        lambda name, **_kw: comp_events.append(name) if (listening[0] and ("compile" in name or "/jax/core/" in name)) else None
    )
    try:
        snap1 = store.snapshot_slot(1)
        snap7 = store.snapshot_slot(7)
        for kind, map_obj in (("gdn_conv", snap1.gdn_conv), ("gdn_recurrent", snap1.gdn_recurrent), ("ple_conv", snap1.ple_conv), ("ring", snap1.qsa_ring)):
            for lyr, row in map_obj.items():
                np.testing.assert_allclose(row, refs[(kind, lyr)][1], atol=1e-6)
        for kind, map_obj in (("gdn_conv", snap7.gdn_conv), ("gdn_recurrent", snap7.gdn_recurrent), ("ple_conv", snap7.ple_conv), ("ring", snap7.qsa_ring)):
            for lyr, row in map_obj.items():
                np.testing.assert_allclose(row, refs[(kind, lyr)][7], atol=1e-6)
        store.restore_slot(0, snap1)
        snap0 = store.snapshot_slot(0)
        for lyr, row in snap0.gdn_conv.items():
            np.testing.assert_allclose(row, refs[("gdn_conv", lyr)][1], atol=1e-6)
        store.restore_slot(1, snap7)
        snap1b = store.snapshot_slot(1)
        for lyr, row in snap1b.gdn_recurrent.items():
            np.testing.assert_allclose(row, refs[("gdn_recurrent", lyr)][7], atol=1e-6)
    finally:
        listening[0] = False
    assert comp_events == []

    read_calls = [0]
    orig_read = pools_store._read_slot_row_host

    def _count_read(*a: Any, **kw: Any) -> Any:
        read_calls[0] += 1
        return orig_read(*a, **kw)

    with patch.object(pools_store, "_read_slot_row_host", side_effect=_count_read):
        store.zero_slot(0)
        store.zero_slot(7)
    assert read_calls[0] == 0
    for kind, tbl in (("gdn_conv", store.gdn_conv), ("gdn_recurrent", store.gdn_recurrent), ("ple_conv", store.ple_conv), ("ring", store.ring)):
        for lyr, arr in tbl.items():
            np.testing.assert_array_equal(pools_store._read_slot_row_host(arr, 0), np.zeros(arr.shape[1:], dtype=np.float32))
            np.testing.assert_array_equal(pools_store._read_slot_row_host(arr, 7), np.zeros(arr.shape[1:], dtype=np.float32))
            np.testing.assert_allclose(pools_store._read_slot_row_host(arr, 2), refs[(kind, int(lyr))][2], atol=1e-6)


def test_read_slot_row_host_fallbacks_and_pre_post_alias_warmup() -> None:
    """Verify SingleDeviceSharding, FakeQ38Array, StrictMultiHostArray, and pre->post alias warmup."""
    jax, jnp, devs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    host = np.arange(8 * 4, dtype=np.float32).reshape(8, 4)
    arr_sd = jax.device_put(jnp.asarray(host), devs[3])
    np.testing.assert_allclose(pools_store._read_slot_row_host(arr_sd, 5, jit_cache={}), host[5], atol=1e-6)
    np.testing.assert_allclose(pools_store._read_slot_row_host(fj.FakeQ38Array(host, devs[0]), 6), host[6], atol=1e-6)

    fake_jax, all_devs, _ = fj.make_strict_jax(process_index=1, num_processes=2, devs_per_proc=4)
    j_mod, jnp_mod, lax_mod = fj.make_jax_modules(fake_jax)
    with fj.patch_sys_modules({"jax": j_mod, "jax.numpy": jnp_mod, "jax.lax": lax_mod}):
        fmesh = fake_jax.sharding.Mesh(np.asarray(all_devs, dtype=object).reshape(2, 4), ("dp", "tp"))
        for fspec in (("dp", None), ()):
            farr = fj.StrictMultiHostArray(host, sharding=fake_jax.sharding.NamedSharding(fmesh, fspec), addressable=False)
            np.testing.assert_array_equal(pools_store._read_slot_row_host(farr, 3, jit_cache={}), host[3])

    # Pre-alias (SingleDeviceSharding) -> post-alias (NamedSharding P("cp")) warmup_slot_io(0) leaves 0 runtime compiles.
    cfg = qck.q38_config()
    store = pools_store.Qwen38PoolStore(
        cfg, jnp, state_slots=8, ple_slots=8, kv_num_blocks=8, page_tokens=8,
        arrays=None, put=jax.device_put, device_of=lambda _: devs[0], jax_mod=jax,
    )
    store.warmup_slot_io(0)
    mesh_cp = Mesh(np.asarray(devs, dtype=object), ("cp",))
    for tbl in (store.gdn_conv, store.gdn_recurrent, store.ple_conv, store.ring):
        for lyr, arr in list(tbl.items()):
            tbl[lyr] = ps.alias_pool_on_mesh(jax, arr, mesh_cp, "cp")
            assert tbl[lyr].sharding == NamedSharding(mesh_cp, P("cp"))
    store.warmup_slot_io(0)
    comp_events: List[str] = []
    listening = [True]
    jax.monitoring.register_event_listener(
        lambda name, **_kw: comp_events.append(name) if (listening[0] and ("compile" in name or "/jax/core/" in name)) else None
    )
    try:
        for sl in (0, 1, 7):
            snap = store.snapshot_slot(sl)
            store.restore_slot(sl, snap)
    finally:
        listening[0] = False
    assert comp_events == []


@pytest.mark.parametrize(
    "seq_pages,slots,expect_ok,expected_ranks",
    [
        ([[1], [9]], [1, 2], True, (0, 1)),
        ([[1, 2], [9, 10]], [1, 2], True, (0, 1)),
        ([[1, 8], [9]], [1, 2], False, ()),
        ([[1], [2]], [1, 2], False, ()),
    ],
)
def test_try_incremental_layout_stateless_rank_and_fail_closed(
    seq_pages: List[List[int]], slots: List[int], expect_ok: bool, expected_ranks: Tuple[int, ...]
) -> None:
    """Verify try_incremental_layout derives rank from pages and fails closed on mixed rank or rank overflow."""
    from rtp_llm.tpu.worker.models.qwen38 import rs_layout

    lay0 = rs_layout.build_direct_layout_bucketed(2, 2, 16, 16, [[0], [8]], [1, 2], min_local_pages=4)
    assert lay0 is not None
    res = ps.try_incremental_layout(lay0, seq_pages, slots, [{row[-1]} for row in seq_pages])
    if not expect_ok:
        assert res is None
    else:
        assert res is not None
        lay_new, _, _ = res
        assert tuple(lay_new.slot_map[sl][0] for sl in slots) == expected_ranks
