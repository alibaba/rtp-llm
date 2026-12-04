# -*- coding: utf-8 -*-
"""Critical multi-host SPMD config/spawn routing, fail-fast reclaim, parallelism topology, and TP-group binding tests."""

from __future__ import annotations

import fcntl as _fcntl
import json
import os
from pathlib import Path
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from _fakes import EnvSandbox, FakeClock, FakeParallelismConfig, FakePopen, SpawnClientFactory, tp1_parallel_cfg
from rtp_llm.tpu.engine.config import engine_config, parallel_config as tpu_pc, tpu_config
from rtp_llm.tpu.engine.proxy.parallel import configure_proxy_parallelism
from rtp_llm.tpu.engine.runtime import spawn
from rtp_llm.tpu.engine.runtime.spawn import TpuSpawnError, TpuWorkerSpawner, TpuWorkerSpec


def test_multihost_spmd_resolution_validation_and_spawn_routing(tmp_path: Path) -> None:
    pc = FakeParallelismConfig(dp_size=16, ep_size=16, world_size=1)
    eng = {
        "jax_coordinator_address": "10.0.0.10:8476",
        "jax_num_processes": 2,
        "jax_process_id": 0,
        "jax_local_device_ids": [0, 1, 2, 3, 4, 5, 6, 7],
        "spmd_peer_addrs": [("10.0.0.11", 9790)],
        "slice_topology": "2x2x4",
        "multihost_spmd": True,
        "spmd_coordinator_timeout_s": 1200.0,
    }
    cfg = tpu_pc.resolve_tpu_parallel_config(pc, eng)
    tpu_pc.validate_parallelism_topology(cfg, pd_mode=False)
    frag = cfg.to_worker_init_fragment()
    assert frag["jax_coordinator_address"] == "10.0.0.10:8476" and frag["spmd_peer_addrs"] == [["10.0.0.11", 9790]] and frag["multihost_spmd"] is True

    # Decode role with cp_size=64 in worker_init does not falsely reject 2x4x4 EP64 topology.
    dec_cfg = tpu_pc.resolve_tpu_parallel_config(
        FakeParallelismConfig(dp_size=64, ep_size=64, world_size=1),
        {"cp_size": 64, "decode_parallel_mode": "dp_ep", "jax_coordinator_address": "10.0.1.0:8476", "jax_num_processes": 8, "jax_process_id": 0, "spmd_peer_addrs": [f"10.0.1.{i}:9790" for i in range(1, 8)], "slice_topology": "2x4x4", "multihost_spmd": True},
    )
    tpu_pc.validate_parallelism_topology(dec_cfg, role="DECODE", pd_mode=True)

    for bad_eng in (
        {"jax_num_processes": 2, "jax_process_id": 0},
        {"jax_num_processes": 2, "jax_coordinator_address": "invalid_no_port"},
        {"jax_num_processes": 2, "jax_coordinator_address": "10.0.0.1:8476", "jax_process_id": 2},
        {"jax_num_processes": 4, "jax_coordinator_address": "10.0.0.1:8476", "jax_process_id": 0, "spmd_peer_addrs": ["10.0.0.2:9790"]},
        {"jax_num_processes": 1, "multihost_spmd": True},
        {"jax_num_processes": 1, "jax_local_device_ids": [0, 0]},
    ):
        with pytest.raises(ValueError):
            tpu_pc.validate_parallelism_topology(tpu_pc.resolve_tpu_parallel_config(FakeParallelismConfig(world_size=1), bad_eng))

    # Runner routing: multi-host rank-0 -> "spmd", peer rank-1 -> inner runner, pp_size=2 -> "pipeline".
    extra = {**eng, "jax_local_device_ids": [0, 1, 2, 3], "spmd_peer_addrs": [["10.0.0.11", 9790]]}
    assert spawn.resolve_runner_for_model_type("qwen_4_exp_tpu", pp_size=1, extra_init_config=extra) == "spmd" and extra["inner_runner"] == "qwen38"
    assert spawn.resolve_runner_for_model_type("qwen_4_exp_tpu", pp_size=1, extra_init_config={"jax_num_processes": 2, "jax_process_id": 1}) == "qwen38"
    pp_extra = {"stage1_host": "192.0.2.2", "stage1_port": 9791}
    assert spawn.resolve_runner_for_model_type("glm_53_tpu", pp_size=2, extra_init_config=pp_extra) == "pipeline" and pp_extra["inner_runner"] == "glm53"

    with patch.object(spawn, "cfg_value", return_value=None), patch.object(spawn, "cfg_str", return_value=None):
        spec = TpuWorkerSpec.from_config(python_path=sys.executable, host="127.0.0.1", port=9790, bind="0.0.0.0", model_type="qwen_4_exp_tpu", extra_init_config=dict(extra))
    argv = spec.build_argv()
    assert spec.runner == "spmd" and "--jax-coordinator-address" in argv and "10.0.0.10:8476" in argv and "--jax-local-device-ids" in argv and "0,1,2,3" in argv

    # Fail-fast spawn reclaim: identity mismatch & early exit cleanly terminate child and manage libtpu lock.
    wpy, ldir, llock = tmp_path / "venv" / "bin" / "python", tmp_path / "logs", tmp_path / "libtpu_lockfile"
    wpy.parent.mkdir(parents=True)
    wpy.write_text("#!/bin/sh\nexit 0\n")
    wpy.chmod(0o755)
    ldir.mkdir()
    spawn.reset_for_tests()
    try:
        with EnvSandbox():
            FakePopen._pending_exit_code, FakePopen._pending_hang, FakePopen._pending_unkillable, FakePopen._pending_log_line, FakePopen.instances = 1, False, False, "jax init failed", []
            clk = FakeClock()
            sp_early = TpuWorkerSpawner(TpuWorkerSpec(python_path=str(wpy), host="127.0.0.1", port=9790, bind="127.0.0.1", log_dir=str(ldir), pythonpath="/opt/pkg"), health_timeout_s=5.0, health_poll_s=1.0, init_timeout_s=60.0, stop_timeout_s=5.0, libtpu_lockfile=str(llock), popen_factory=lambda a, env=None, **kw: FakePopen(a, env=env, **kw), client_factory=SpawnClientFactory({}), version_runner=lambda _p: "3.12", clock=clk, sleep=clk.sleep)
            with pytest.raises(TpuSpawnError, match="(?s)exited before healthy.*jax init failed"):
                sp_early.ensure_worker("/models/Qwen3-4B")
            assert sp_early.handle is None and not os.path.exists(str(llock))

            llock.write_text("old", encoding="utf-8")
            FakePopen._pending_exit_code, FakePopen._pending_log_line, FakePopen.instances = None, "", []
            sp_id = TpuWorkerSpawner(TpuWorkerSpec(python_path=str(wpy), host="127.0.0.1", port=9790, bind="127.0.0.1", log_dir=str(ldir), pythonpath="/opt/pkg"), health_timeout_s=5.0, health_poll_s=1.0, init_timeout_s=60.0, stop_timeout_s=5.0, libtpu_lockfile=str(llock), popen_factory=lambda a, env=None, **kw: FakePopen(a, env=env, **kw), client_factory=SpawnClientFactory({"health_pid": 9999}), version_runner=lambda _p: "3.12", clock=clk, sleep=clk.sleep)
            with pytest.raises(TpuSpawnError, match="identity mismatch.*9999"):
                sp_id.ensure_worker("/models/Qwen3-4B")
            assert llock.exists() and FakePopen.instances[0].terminated
    finally:
        spawn.reset_for_tests()


def test_parallelism_composition_tp_group_and_cuda_graph_projection(monkeypatch) -> None:
    def _pns(*, prefill_cp_size=1, cp_method="DISABLED", **ov):
        return tp1_parallel_cfg(local_rank=ov["world_rank"] if "world_rank" in ov else 0, prefill_cp_config=SimpleNamespace(prefill_cp_size=prefill_cp_size, method=cp_method), **ov)

    for pp, cp, tp, dp, ep, method, world, role, exp_p, exp_d in (
        (1, 1, 8, 1, 1, "DISABLED", 8, None, "tp", "tp"),
        (2, 4, 1, 1, 8, "ALL_GATHER_WITH_OVERLAP", 1, "PREFILL", "cp_ep", "single"),
        (2, 4, 2, 1, 8, "ALLTOALL", 16, "PREFILL", "cp_ep", "tp_ep"),
        (2, 1, 1, 4, 8, "DISABLED", 8, "DECODE", "single", "dp_ep"),
        (2, 1, 2, 4, 8, "DISABLED", 16, "DECODE", "tp_ep", "dp_ep"),
    ):
        cfg = tpu_pc.resolve_tpu_parallel_config(_pns(tp_size=tp, ep_size=ep, dp_size=dp, pp_size=pp, prefill_cp_size=cp, cp_method=method, world_size=world))
        tpu_pc.validate_parallelism_topology(cfg, role=role, pd_mode=(role is not None))
        assert (cfg.prefill_parallel_mode, cfg.decode_parallel_mode) == (exp_p, exp_d)

    with pytest.raises(ValueError, match="single-process SPMD host with tp_size > 1"):
        tpu_pc.validate_parallelism_topology(tpu_pc.resolve_tpu_parallel_config(_pns(tp_size=4, ep_size=8, pp_size=2, world_size=1, prefill_cp_size=4, cp_method="PREFILL_CP")), role="PREFILL", pd_mode=True)
    with pytest.raises(ValueError, match="world_rank=4 out of bounds"):
        tpu_pc.validate_parallelism_topology(tpu_pc.resolve_tpu_parallel_config(_pns(tp_size=4, world_size=4, world_rank=4)))

    # Group.TP binding under DP+TP.
    sentinel, seen_g = object(), []
    f_dist = types.ModuleType("torch.distributed")
    f_dist.is_initialized = lambda: True
    f_mp, f_d, f_col, f_rl = (types.ModuleType(n) for n in ("rtp_llm.models_py", "rtp_llm.models_py.distributed", "rtp_llm.models_py.distributed.collective_torch", "rtp_llm.models_py.distributed.rank_layout"))
    f_mp.__path__ = f_d.__path__ = []
    f_col._get_group, f_rl.Group, f_d.collective_torch, f_d.rank_layout = (lambda grp: seen_g.append(grp) or sentinel), SimpleNamespace(TP="TP"), f_col, f_rl
    for name, mod in (("torch.distributed", f_dist), ("rtp_llm.models_py", f_mp), ("rtp_llm.models_py.distributed", f_d), ("rtp_llm.models_py.distributed.collective_torch", f_col), ("rtp_llm.models_py.distributed.rank_layout", f_rl)):
        monkeypatch.setitem(sys.modules, name, mod)
    p_dp_tp, dummy = _pns(tp_size=2, dp_size=2, world_size=4, world_rank=2, tp_rank=0, dp_rank=1), SimpleNamespace()
    with patch.object(torch, "distributed", f_dist, create=True):
        configure_proxy_parallelism(dummy, p_dp_tp)
        assert seen_g == ["TP"] and dummy._tp_group is sentinel and dummy._tp_root_rank == 2
        f_col._get_group = lambda _g: (_ for _ in ()).throw(RuntimeError("group missing"))
        with pytest.raises(RuntimeError, match="Group.TP"):
            configure_proxy_parallelism(SimpleNamespace(), p_dp_tp)

    # CUDA-graph flag projection preserves explicit overrides and sorts buckets.
    f1: dict = {}
    hw = SimpleNamespace(enable_cuda_graph=True, enable_cuda_graph_debug_mode=True, decode_capture_batch_sizes=[8, 1, 4, 4], generation_prefill_capture_token_buckets=[2048, 512, 1024], prefill_capture_seq_lens=[])
    engine_config.project_cuda_graph_to_fragment(f1, hw_kernel_config=hw, engine_cfg={})
    assert f1 == {"enable_cuda_graph": True, "decode_jit": True, "prefill_jit": True, "cuda_graph_debug_mode": True, "decode_buckets": [1, 4, 8], "prefill_token_buckets": [512, 1024, 2048]}


def test_worker_spawn_locks_singleton_and_tpu_config_env(tmp_path: Path, monkeypatch) -> None:
    wpy, ldir, llock, dev_lock = tmp_path / "venv" / "bin" / "python", tmp_path / "logs", tmp_path / "libtpu_lockfile", tmp_path / "tpu_dev.lock"
    wpy.parent.mkdir(parents=True)
    wpy.write_text("#!/bin/sh\nexit 0\n")
    wpy.chmod(0o755)
    ldir.mkdir()

    def _mk(*, dev_lock_path=None, dev_lock_fd=None, dev_lock_wait=0.1):
        FakePopen._pending_exit_code, FakePopen._pending_hang, FakePopen._pending_unkillable, FakePopen._pending_log_line, FakePopen.instances = None, False, False, "", []
        clk = FakeClock()
        spec = TpuWorkerSpec(python_path=str(wpy), host="127.0.0.1", port=9790, bind="127.0.0.1", log_dir=str(ldir), pythonpath="/opt/pkg")
        return TpuWorkerSpawner(spec, health_timeout_s=5.0, health_poll_s=1.0, init_timeout_s=60.0, stop_timeout_s=5.0, dev_lock_path=dev_lock_path, dev_lock_fd=dev_lock_fd, dev_lock_wait_s=dev_lock_wait, libtpu_lockfile=str(llock), popen_factory=lambda a, env=None, **kw: FakePopen(a, env=env, **kw), client_factory=SpawnClientFactory({}), version_runner=lambda _p: "3.12", clock=clk, sleep=clk.sleep)

    spawn.reset_for_tests()
    try:
        with EnvSandbox():
            lock_path = str(tmp_path / "parent_dev.lock")
            p_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
            _fcntl.flock(p_fd, _fcntl.LOCK_EX)
            try:
                sp_ad = _mk(dev_lock_path=lock_path, dev_lock_fd=p_fd)
                assert sp_ad.ensure_worker("/models/Qwen3-4B").spawned
                sp_ad.stop()
                b_fd = os.open(lock_path, os.O_RDWR)
                try:
                    with pytest.raises(TpuSpawnError, match="flock failed"):
                        _mk(dev_lock_path=lock_path, dev_lock_fd=b_fd).ensure_worker("/models/Qwen3-4B")
                finally:
                    os.close(b_fd)
            finally:
                _fcntl.flock(p_fd, _fcntl.LOCK_UN)
                os.close(p_fd)

            sp_a = _mk(dev_lock_path=str(dev_lock))
            assert sp_a.ensure_worker("/models/Qwen3-4B").spawned
            with pytest.raises(TpuSpawnError, match="busy after"):
                _mk(dev_lock_path=str(dev_lock), dev_lock_wait=0.0).ensure_worker("/models/Qwen3-4B")
            sp_a.stop()

            sp_kb = _mk()
            sp_kb.wait_health = lambda: (_ for _ in ()).throw(KeyboardInterrupt())
            with pytest.raises(KeyboardInterrupt):
                spawn.ensure_worker("/models/Qwen3-4B", spawner=sp_kb)
            assert spawn.active_spawner() is None and FakePopen.instances[0].terminated
    finally:
        spawn.reset_for_tests()

    cfg = tpu_config.TPUConfig()
    cfg.worker_init_config = {"prefill_jit": True, "decode_jit": None, "zero_val": 0}
    monkeypatch.delenv(tpu_config.TPU_WORKER_INIT_CONFIG_ENV, raising=False)
    tpu_config.set_active_tpu_config(cfg)
    try:
        assert tpu_config.get_active_tpu_config() is cfg and json.loads(os.environ[tpu_config.TPU_WORKER_INIT_CONFIG_ENV]) == {"prefill_jit": True, "zero_val": 0}
        tpu_config.reset_active_tpu_config()
        monkeypatch.setenv(tpu_config.TPU_WORKER_INIT_CONFIG_ENV, "[1, 2]")
        with pytest.raises(ValueError, match="JSON object"):
            tpu_config.get_active_tpu_config()
    finally:
        tpu_config.reset_active_tpu_config()


def test_resolve_tpu_parallel_config_clamps_local_world_size_to_world_size() -> None:
    cfg1 = tpu_pc.resolve_tpu_parallel_config(FakeParallelismConfig(world_size=1, local_world_size=4))
    cfg2 = tpu_pc.resolve_tpu_parallel_config(FakeParallelismConfig(world_size=2, local_world_size=4))
    assert cfg1.local_world_size == 1
    assert cfg2.local_world_size == 2


def test_b8_glm5_mtp_spec_and_pp_pipeline_routing() -> None:
    import rtp_llm.tpu.engine as tpu_engine

    assert "glm_5_tpu_mtp" not in [s[0] for s in tpu_engine._TPU_MODEL_SPECS]
    assert "glm_5_tpu_mtp" not in spawn.MODEL_TYPE_TO_RUNNER
    extra: dict = {}
    assert spawn.resolve_runner_for_model_type("qwen_3_tpu", pp_size=2, extra_init_config=extra) == "pipeline"
    assert extra["inner_runner"] == spawn.MODEL_TYPE_TO_RUNNER["qwen_3_tpu"]


def test_engine_config_projects_shard_cache_keys_to_worker_fragment() -> None:
    from rtp_llm.tpu.engine.config import engine_config

    frag = engine_config.project_host_config_to_fragment(
        {},
        engine_cfg={
            "shard_cache_dir": "/dev/shm/liukan_w8/shard_lru",
            "allow_shm_shard_cache": True,
            "shard_lru_port": 19850,
            "ple_allow_lru": False,
            "ple_pin_lru": False,
            "trunk_allow_lru": True,
            "trunk_allow_lru_write": False,
            "peer_shard_base_urls": "http://192.0.2.118:19850",
        },
    )
    assert frag["shard_cache_dir"] == "/dev/shm/liukan_w8/shard_lru"
    assert frag["allow_shm_shard_cache"] is True and frag["shard_lru_port"] == 19850
    assert frag["ple_allow_lru"] is False and frag["trunk_allow_lru_write"] is False
    assert frag["peer_shard_base_urls"] == "http://192.0.2.118:19850"
