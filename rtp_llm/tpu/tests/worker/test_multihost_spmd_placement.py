# -*- coding: utf-8 -*-
"""Unit tests for multi-host JAX distributed init, device ordering, and strict non-addressable placement."""

from __future__ import annotations

import argparse
from pathlib import Path
import types
from unittest.mock import patch

import numpy as np
import pytest

import _fake_jax as fj
import _qwen_test_ckpt as qck
from rtp_llm.tpu.worker import server as worker_server
from rtp_llm.tpu.worker.models.qwen38 import mtp_exec, pools_store, rs_layout, weights_pools
from rtp_llm.tpu.worker.runtime import bf16_wire, compile_cache, distributed, pd_wire, spmd_mesh
from rtp_llm.tpu.worker.weights import ple_device, spec_bind


def test_distributed_init_idempotency_server_pending_and_lazy_compile_cache(tmp_path: Path) -> None:
    """Verify distributed CLI/config idempotency, conflict guard, WorkerServer pending health, and lazy compile cache."""
    distributed.reset_distributed_state_for_tests()
    try:
        parser = argparse.ArgumentParser()
        distributed.add_distributed_cli_args(parser)
        ns = parser.parse_args([
            "--jax-coordinator-address", "10.0.0.1:8476",
            "--jax-num-processes", "4",
            "--jax-process-id", "2",
        ])
        cli = distributed.extract_distributed_cli_args(ns)
        assert cli == {
            "jax_coordinator_address": "10.0.0.1:8476",
            "jax_num_processes": 4,
            "jax_process_id": 2,
        }
        assert distributed.is_multihost_pending(cli) is True

        devs = [fj.FakeMultiHostDevice(p * 8 + i, p) for p in range(4) for i in range(8)]
        fake_jax = fj.FakeMultiHostJax(devs, local_process_index=2)
        assert distributed.ensure_jax_distributed_initialized(cli, jax_mod=fake_jax) is True
        assert distributed.is_distributed_initialized() is True
        assert len(fake_jax.distributed.calls) == 1
        # Idempotent re-init with same args
        assert distributed.ensure_jax_distributed_initialized(cli, jax_mod=fake_jax) is True
        assert len(fake_jax.distributed.calls) == 1
        # Conflicting config raises RuntimeError
        with pytest.raises(RuntimeError):
            distributed.ensure_jax_distributed_initialized({**cli, "jax_process_id": 1}, jax_mod=fake_jax)

        assert distributed.sync_global_devices_if_multihost("barrier_test", jax_mod=fake_jax) is True
        assert fake_jax.experimental.multihost_utils.sync_tags == ["barrier_test"]

        # WorkerServer health reports distributed_pending before init and supports omit_outputs
        distributed.reset_distributed_state_for_tests()
        srv = worker_server.WorkerServer(
            host="127.0.0.1",
            port=0,
            runner_factory=lambda c: worker_server.RunnerBase(c),
            distributed_cli=cli,
        )
        health = srv._m_health({})
        assert health["distributed_pending"] is True and health["devices"] == 0

        # CompileCacheManager remains lazy on construction when cache dir is configured
        mgr = compile_cache.CompileCacheManager(
            model_dir=str(tmp_path),
            buckets=(1, 2),
            pages_per_seq=16,
            num_layers=2,
            root=str(tmp_path / "cc"),
        )
        assert mgr.enabled is True and mgr._applied_knobs == {}
    finally:
        distributed.reset_distributed_state_for_tests()


def test_canonical_device_ordering_submesh_selection_and_global_sharding_put() -> None:
    """Verify multi-host device ordering, select_worker_devices guards, global sharding put, and DevicePutFace."""
    # Disordered multi-host devices across 2 processes x 4 devices
    raw_devs = [
        fj.FakeMultiHostDevice(dev_id, proc, coords=(proc, idx // 2, idx % 2), core=idx % 2)
        for proc, ids in ((1, [7, 5, 6, 4]), (0, [3, 1, 2, 0]))
        for idx, dev_id in enumerate(ids)
    ]
    ordered = spmd_mesh.order_tpu_ring_devices(raw_devs, pp_size=1)
    assert len(ordered) == 8
    assert spmd_mesh.device_ids(spmd_mesh.select_worker_devices(ordered, {"device_indices": [0, 1, 2, 3]})) == tuple(
        d.id for d in ordered[:4]
    )
    for bad in ([], [99], [0, 0], [True], "0,1"):
        with pytest.raises(spmd_mesh.ParallelConfigError):
            spmd_mesh.select_worker_devices(ordered, {"device_indices": bad})

    # Balanced stage mesh across 2 hosts
    devs2 = [fj.FakeMultiHostDevice(p * 4 + i, p) for p in range(2) for i in range(4)]
    fake_jax = fj.FakeMultiHostJax(devs2, local_process_index=1)
    j_mod, jnp_mod, lax_mod = fj.make_jax_modules(fake_jax)
    j_mod.process_count = fake_jax.process_count
    j_mod.default_backend = fake_jax.default_backend
    with fj.patch_sys_modules({"jax": j_mod, "jax.numpy": jnp_mod, "jax.lax": lax_mod, "jax.sharding": j_mod.sharding}):
        mesh = spmd_mesh.build_stage_mesh(devs2, (2, 4), ("dp", "tp"), pp_size=1, pp_rank=0, ring_order=False)
        assert mesh.devices.shape == (2, 4) and mesh.axis_names == ("dp", "tp")

        sh = fake_jax.sharding.NamedSharding(mesh, ("dp", None))
        host_arr = np.arange(8 * 4, dtype=np.float32).reshape(8, 4)
        placed = spmd_mesh.put_host_array_to_global_sharding(fake_jax, host_arr, (8, 4), sh)
        assert type(placed) is fj.FakeMultiHostArray and placed.shape == (8, 4)
        assert len(fake_jax.make_array_calls) == 1
        assert len(placed.addressable_shards) == 4
        assert all(s.device.process_index == 1 for s in placed.addressable_shards)

        # DevicePutFace uses local addressable devices cleanly
        face = spec_bind.DevicePutFace(fake_jax, lax_mod, jnp_mod, devs2)
        arr_local = face.put_dev(np.ones((2, 4), np.float32), 0)
        assert arr_local.shape == (2, 4) and arr_local.device.process_index == 1


def test_strict_32dev_rank1_non_addressable_placement_across_subsystems() -> None:
    """Verify rank-1 in a 4-host x 8-device (32-dev) topology never touches non-addressable remote devices."""
    fake_jax, all_devs, local_devs = fj.make_strict_jax(process_index=1, num_processes=4, devs_per_proc=8)
    j_mod, jnp_mod, lax_mod = fj.make_jax_modules(fake_jax)
    assert len(all_devs) == 32 and len(local_devs) == 8 and {d.process_index for d in local_devs} == {1}

    with fj.patch_sys_modules({"jax": j_mod, "jax.numpy": jnp_mod, "jax.lax": lax_mod, "jax.sharding": j_mod.sharding}):
        # 1. spmd_mesh helpers on strict non-addressable sharded arrays
        assert spmd_mesh.ensure_local_device(fake_jax, all_devs[0]).process_index == 1
        mesh = fake_jax.sharding.Mesh(np.asarray(all_devs, dtype=object).reshape(4, 8), ("dp", "tp"))
        sh_repl = fake_jax.sharding.NamedSharding(mesh, ())
        sh_dp = fake_jax.sharding.NamedSharding(mesh, ("dp", None))
        arr_repl = spmd_mesh.place_replicated(fake_jax, np.ones((4, 8), np.float32), mesh)
        assert arr_repl.shape == (4, 8) and not arr_repl.is_fully_addressable
        # to_host_np uses process_allgather rather than device_get on non-addressable array
        host_np = spmd_mesh.to_host_np(fake_jax, arr_repl)
        np.testing.assert_array_equal(host_np, np.ones((4, 8), np.float32))
        assert spmd_mesh.is_fully_addressable(arr_repl) is False
        assert spmd_mesh.is_sharding_target(sh_dp) is True

        # 2. bf16_wire & pd_wire non-addressable host extraction + device block write
        wire_b = bf16_wire.to_bf16_bytes(host_np)
        assert len(wire_b) == 4 * 8 * 2
        pool_arr = fj.StrictMultiHostArray(np.arange(32, dtype=np.int32).reshape(4, 8), sharding=sh_dp, addressable=False)
        got_blk = pd_wire.read_device_blocks(pool_arr, np.array([1, 3], dtype=np.int32))
        np.testing.assert_array_equal(
            np.frombuffer(got_blk, dtype=np.int32).reshape(2, 8),
            np.arange(32, dtype=np.int32).reshape(4, 8)[[1, 3]],
        )
        upd_blk = pd_wire.write_device_blocks(
            pool_arr, np.array([0], dtype=np.int32), np.full((1, 8), 9, np.int32).tobytes()
        )
        assert upd_blk._host_np[0, 0] == 9

        # 3. Qwen38DevicePools & Qwen38PoolStore + weights_pools._place_repl on rank-1
        cfg = qck.q38_config()
        pools = pools_store.Qwen38DevicePools(
            cfg, state_slots=4, ple_conv_slots=4, kv_num_blocks=8, page_tokens=16, devices=all_devs
        )
        assert len(pools.local_devices) == 8 and all(d.process_index == 1 for d in pools.local_devices)
        store = pools_store.Qwen38PoolStore(
            cfg, jnp_mod, state_slots=4, ple_slots=4, kv_num_blocks=8, page_tokens=16,
            arrays=None, put=fake_jax.device_put, device_of=lambda _layer: local_devs[0], jax_mod=fake_jax,
        )
        assert len(store._by_kind) > 0 and len(store.qsa_k) > 0
        repl_w = weights_pools._place_repl(np.ones((4, 4), np.float32), all_devs, sh_repl, fake_jax, jnp_mod)
        assert repl_w.shape == (4, 4)

        # 4. PleTableDevice & Qwen38MtpFace device normalization on rank-1
        ple_dev = ple_device.PleTableDevice(
            [np.zeros((8, 4), np.uint8) for _ in range(len(local_devs))],
            local_devs,
            num_rows=64,
            rows_per_rank=8,
            packed_rows_per_rank=8,
            pack_rows=1,
            head_dim=4,
            scale=1.0,
            scale_name="s",
            split_parts=4,
            real_jax=False,
            jax_mod=fake_jax,
            lax_mod=lax_mod,
            jnp_mod=jnp_mod,
        )
        assert len(ple_dev.shards) == 8 and all(d.process_index == 1 for d in ple_dev.devices)

        # Verify zero remote device_put or remote jit calls occurred anywhere
        local_ids = {d.id for d in local_devs}
        for kind, target in fake_jax._puts:
            if kind == "dev":
                assert target in local_ids
        for dev_id in fake_jax._jits:
            if dev_id is not None:
                assert dev_id in local_ids
        # Smoke rs_layout & mtp_exec import/symbol accessibility under fake jax
        assert callable_check_ok(rs_layout._slot_rows_of)
        assert (
            mtp_exec.resolve_mtp_segment_jit(
                {mtp_exec.MTP_SEGMENT_JIT_CONFIG_KEY: True}, device_on=True, mtp_enabled=True, segment_jit_on=True
            )
            is True
        )
        assert mtp_exec.resolve_mtp_segment_jit({}, device_on=True, mtp_enabled=True, segment_jit_on=True) is False


def callable_check_ok(fn: object) -> bool:
    return type(fn) is types.FunctionType


def test_spmd_mesh_ep_default_infers_visible_devices_and_auto_ep() -> None:
    """Verify spmd_mesh does not silently default to ep=2 on 8-core MoE when visible_devices=None or ep_size is None."""
    with fj.patch_sys_modules({"jax": fj.FakeMultiHostJax([fj.FakeMultiHostDevice(i, 0) for i in range(8)])}):
        p_vis = spmd_mesh.resolve_parallel_mode({"prefill_parallel_mode": "cp_ep"}, is_moe=True, visible_devices=8)
        p_none = spmd_mesh.resolve_parallel_mode({"prefill_parallel_mode": "cp_ep"}, is_moe=True, visible_devices=None)
        p_tp_auto = spmd_mesh.resolve_parallel_mode({"tp_size": 2, "prefill_cp_size": 1}, is_moe=True, visible_devices=None)
        p_cptp_auto = spmd_mesh.resolve_parallel_mode({"prefill_parallel_mode": "cp_tp_ep", "tp_size": 2}, is_moe=True, visible_devices=None)
        assert p_vis.prefill_ep_size == 8
        assert p_none.prefill_ep_size == 8
        assert p_tp_auto.prefill_mode == "tp_ep" and p_tp_auto.prefill_ep_size == 2
        assert p_cptp_auto.prefill_mode == "cp_tp_ep" and p_cptp_auto.prefill_cp_size == 4 and p_cptp_auto.prefill_ep_size == 8

    # Without jax in sys.modules, defaults to jax_local_device_ids count or 8 rather than ep=2.
    fake_none = types.SimpleNamespace()
    with fj.patch_sys_modules({"jax": fake_none}):
        import sys as _sys
        _sys.modules.pop("jax", None)
        p_ids = spmd_mesh.resolve_parallel_mode(
            {"prefill_parallel_mode": "cp_ep", "jax_local_device_ids": "0,1,2,3,4,5,6,7"},
            is_moe=True,
            visible_devices=None,
        )
        p_def = spmd_mesh.resolve_parallel_mode({"prefill_parallel_mode": "cp_ep"}, is_moe=True, visible_devices=None)
        assert p_ids.prefill_ep_size == 8 and p_def.prefill_ep_size == 8


def test_zero_copy_mesh_alias_handles_set_ordered_addressable_devices() -> None:
    """Verify zero_copy_mesh_alias succeeds with zero device_put fallback when addressable_devices is set/permuted."""
    devs = [fj.FakeMultiHostDevice(i, 0) for i in range(8)]
    fake_jax = fj.FakeMultiHostJax(devs, local_process_index=0)
    j_mod, jnp_mod, lax_mod = fj.make_jax_modules(fake_jax)

    class _SetNamedSharding(fj.FakeNamedSharding):
        def __init__(self, mesh: fj.FakeMesh, spec: tuple[object, ...]) -> None:
            super().__init__(mesh, spec, local_process_index=0)
            self._ordered = list(self.addressable_devices)
            self.addressable_devices = set(reversed(self._ordered))

        def addressable_devices_indices_map(self, full_shape: tuple[int, ...]) -> dict[object, tuple[slice, ...]]:
            orig, self.addressable_devices = self.addressable_devices, self._ordered
            try:
                return super().addressable_devices_indices_map(full_shape)
            finally:
                self.addressable_devices = orig

    j_mod.sharding = types.SimpleNamespace(
        Mesh=fj.FakeMesh, NamedSharding=_SetNamedSharding, PartitionSpec=lambda *a: tuple(a),
    )
    with fj.patch_sys_modules({"jax": j_mod, "jax.numpy": jnp_mod, "jax.lax": lax_mod, "jax.sharding": j_mod.sharding}):
        m_cp = fj.FakeMesh(np.asarray(devs, dtype=object), ("cp",))
        m_tp = fj.FakeMesh(np.asarray(devs, dtype=object), ("tp",))
        arr = fj.FakeMultiHostArray(np.arange(32, dtype=np.float32).reshape(16, 2), sharding=_SetNamedSharding(m_cp, ("cp",)))
        arr.addressable_shards = [
            fj.FakeShard(d, (slice(2 * i, 2 * (i + 1)), slice(None)), np.arange(i * 4, (i + 1) * 4, dtype=np.float32).reshape(2, 2))
            for i, d in enumerate(devs)
        ]
        aliased = spmd_mesh.zero_copy_mesh_alias(arr, m_tp, ("tp",))
        assert fake_jax.device_put_calls == []
        assert len(fake_jax.make_array_calls) == 1
        np.testing.assert_array_equal(np.asarray(aliased), np.arange(32, dtype=np.float32).reshape(16, 2))

    from _test_helpers import require_jax

    jax, jnp, rdevs = require_jax(8)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    m1 = Mesh(np.asarray(rdevs, dtype=object), ("cp",))
    m2 = Mesh(np.asarray(rdevs, dtype=object), ("tp",))
    host = np.arange(64, dtype=np.float32).reshape(16, 4)
    arr_cp = jax.device_put(jnp.asarray(host), NamedSharding(m1, P("cp")))
    comp_events: list[str] = []
    listening = [True]
    jax.monitoring.register_event_listener(
        lambda name, **_kw: comp_events.append(name) if (listening[0] and ("compile" in name or "device_put" in name)) else None
    )
    try:
        with patch.object(jax, "device_put", side_effect=AssertionError("unexpected fallback to jax.device_put")):
            arr_tp = spmd_mesh.zero_copy_mesh_alias(arr_cp, m2, ("tp",))
    finally:
        listening[0] = False
    assert comp_events == []
    assert [s.data.unsafe_buffer_pointer() for s in arr_tp.addressable_shards] == [
        s.data.unsafe_buffer_pointer() for s in arr_cp.addressable_shards
    ]
    np.testing.assert_array_equal(np.asarray(jax.device_get(arr_tp)), host)
