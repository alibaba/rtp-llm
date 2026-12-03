# -*- coding: utf-8 -*-
"""Wave 1A PR #1804 Batch B4 (dsv41) + Batch B5 (glm53) regression unit tests."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List
from unittest import mock

import numpy as np
import pytest

from rtp_llm.tpu.protocol import WorkerRequestError
from rtp_llm.tpu.tests.worker._test_helpers import require_jax
from rtp_llm.tpu.tests.worker.glm53_spmd_ckpt_helper import KV_GROUPS, make_synth_glm53_ckpt
from rtp_llm.tpu.tests.worker.test_dsv41_zero_recompile import _build_tiny_dsv41_model_dir
from rtp_llm.tpu.worker.models.dsv41 import config as d41_cfg
from rtp_llm.tpu.worker.models.dsv41 import dp_pages as d41_dp
from rtp_llm.tpu.worker.models.dsv41 import runner as d41_run
from rtp_llm.tpu.worker.models.dsv41 import spmd_plan as d41_spmd
from rtp_llm.tpu.worker.models.dsv41 import trunk as d41_trunk
from rtp_llm.tpu.worker.models.glm53 import config as g53_cfg
from rtp_llm.tpu.worker.models.glm53 import exec_spmd as g53_exec
from rtp_llm.tpu.worker.models.glm53 import kv_pools as g53_kv
from rtp_llm.tpu.worker.models.glm53 import layer_ops as g53_ops
from rtp_llm.tpu.worker.models.glm53 import runner as g53_run
from rtp_llm.tpu.worker.runtime import async_chain, spmd_mesh

_MODELS_DIR = Path(__file__).resolve().parents[2] / "worker" / "models"


def _d41_base_cfg(model_dir: str, **extra: Any) -> Any:
    cfg = {
        "model_path": model_dir,
        "layers": [0, 1],
        "full_model": True,
        "block_size": 16,
        "num_blocks": 8,
        "prefill_parallel_mode": "cp_ep",
        "decode_parallel_mode": "dp_ep",
        "tp_size": 1,
        "dp_size": 2,
        "cp_size": 2,
        "ep_size": 2,
        "tp20_jit_buckets": False,
        "warmup_matrix": False,
        "prefill_token_buckets": [16, 32],
        "decode_buckets": [2, 4],
    }
    cfg.update(extra)
    return cfg


def _g53_base_cfg(model_dir: Path, **extra: Any) -> Any:
    cfg = {
        "model_path": str(model_dir),
        "kv_groups": dict(KV_GROUPS),
        "hack_layer_num": 4,
        "mtp_enabled": False,
        "glm53_jax_trunk": True,
        "prefill_parallel_mode": "single",
        "decode_parallel_mode": "single",
        "tp_size": 1,
        "dp_size": 1,
        "cp_size": 1,
        "ep_size": 1,
        "prefill_token_buckets": [16, 32],
        "decode_buckets": [1, 2],
    }
    cfg.update(extra)
    return cfg


def test_b4_host_wire_block_bytes_and_indexer_uniformity(tmp_path: Path) -> None:
    model_dir, _ = _build_tiny_dsv41_model_dir(tmp_path, block_size=16)
    sc = d41_cfg.Dsv41SliceConfig.from_model_dir(model_dir)
    nb = {t: 4 for t in d41_cfg.ALL_TAGS}
    tags = d41_cfg.DsaCacheSet(sc, nb, block_size=128).tag_specs
    assert tags[d41_cfg.TAG_SWA].geometry.block_bytes == 128 * d41_cfg.HOST_SWA_BYTES_PER_TOKEN
    assert tags[d41_cfg.TAG_SWA].geometry.block_bytes == 67584

    idx_spec = tags[d41_cfg.TAG_INDEXER]
    idx_l0 = [a for a in idx_spec.arrays if a.layer == idx_spec.layers[0]]
    exp_idx_bytes = d41_cfg.indexer_page_rows(128, 1) * d41_cfg._SLOTPACK * d41_cfg.HOST_INDEXER_BYTES_PER_ENTRY
    assert idx_spec.geometry.block_bytes == exp_idx_bytes
    for lid in idx_spec.layers:
        arr_l = [a for a in idx_spec.arrays if a.layer == lid]
        assert sum(a.nbytes() for a in arr_l) // 4 == sum(a.nbytes() for a in idx_l0) // 4

    tags_small = d41_cfg.DsaCacheSet(sc, nb, block_size=16).tag_specs
    assert tags_small[d41_cfg.TAG_SWA].geometry.block_bytes == 16 * 528


def test_b4_is_spmd_active_includes_tp_and_cp_keys() -> None:
    assert d41_cfg.is_spmd_active({"tp_size": 2, "dp_size": 1, "ep_size": 1}) is True
    assert d41_cfg.is_spmd_active({"spmd_tp_size": 2}) is True
    assert d41_cfg.is_spmd_active({"spmd_cp_size": 2}) is True
    assert d41_cfg.is_spmd_active({"cp_size": 2}) is True
    assert d41_cfg.is_spmd_active({"decode_tp_size": 4}) is True
    assert d41_cfg.is_spmd_active({"prefill_cp_size": 2}) is True
    assert d41_cfg.is_spmd_active({"tp_size": 1, "dp_size": 1, "cp_size": 1, "ep_size": 1}) is False


def test_b4_active_spmd_ensure_ready_and_fail_closed(tmp_path: Path) -> None:
    _, _, _ = require_jax(2)
    model_dir, syn = _build_tiny_dsv41_model_dir(tmp_path, block_size=16)
    r = d41_run.Dsv41Runner(_d41_base_cfg(model_dir, dry_run=True))
    r.init()
    assert d41_run._active_spmd(r, d41_cfg.TAG_SWA) is None

    r_fail = d41_run.Dsv41Runner(_d41_base_cfg(model_dir, dry_run=False, _synthetic_stage_weights=syn))
    r_fail.pools = r.pools
    r_fail.layer_plans = r.layer_plans
    r_fail.layers = r.layers
    r_fail.params = r.params
    r_fail.slice_cfg = r.slice_cfg
    r_fail.block_size = 16
    r_fail._spmd_plan = None
    with mock.patch.object(r_fail, "_ensure_ready", return_value=None) as mocked_ready:
        with pytest.raises(RuntimeError, match="refusing fallback to DsaCacheSet"):
            d41_run._active_spmd(r_fail, d41_cfg.TAG_SWA)
        assert mocked_ready.called

    r_lazy = d41_run.Dsv41Runner(_d41_base_cfg(model_dir, dry_run=False, _synthetic_stage_weights=syn, skip_direct_warmup=True))
    r_lazy.pools = r.pools
    r_lazy.layer_plans = r.layer_plans
    r_lazy.layers = r.layers
    r_lazy.params = r.params
    r_lazy.slice_cfg = r.slice_cfg
    r_lazy.block_size = 16
    r_lazy._spmd_plan = None
    act = d41_run._active_spmd(r_lazy, d41_cfg.TAG_SWA)
    assert act is not None and act[1] == d41_cfg.TAG_SWA


def test_b4_spmd_locs_and_kv_wire_roundtrip_all_tags(tmp_path: Path) -> None:
    require_jax(4)
    model_dir, syn = _build_tiny_dsv41_model_dir(tmp_path, block_size=16)
    r = d41_run.Dsv41Runner(
        _d41_base_cfg(model_dir, _synthetic_stage_weights=syn, dp_size=2, cp_size=2, ep_size=2, num_blocks=6, skip_direct_warmup=True)
    )
    r.init()
    plan = r._spmd_plan
    assert plan is not None and plan.spmd_pools is not None
    ppr = plan.spmd_pools.blocks_per_rank
    assert ppr == 6
    st = r.state()
    assert st["blocks_per_rank"] == 6
    assert st["kv_ranks"] == 2
    assert st["spmd_blocks_total"] == 12

    plan.dp_block_map[3] = ppr + 2
    locs = d41_run._spmd_locs(plan, plan.spmd_pools, [3, 1])
    assert locs[0] == [1, 0] and locs[1] == [2, 1]

    for tag in (d41_cfg.TAG_SWA, d41_cfg.TAG_GLOBAL_KV2, d41_cfg.TAG_GLOBAL_KV1, d41_cfg.TAG_INDEXER, d41_cfg.TAG_CSA_STATE):
        exp_read = d41_run.runner_kv_read(r, [0, 3], None, tag=tag)
        rng = np.random.default_rng(17)
        if tag == d41_cfg.TAG_CSA_STATE:
            payload = (rng.standard_normal(len(exp_read) // 4) * 0.25).astype(np.float32).tobytes()
        else:
            # Build clean bf16-representable payload so unused tail padding stays 0 and round-trip is exact.
            u16 = rng.integers(0x3C00, 0x4200, size=len(exp_read) // 2, dtype=np.uint16)
            payload = u16.tobytes()
        written = d41_run.runner_kv_write(r, [0, 3], None, payload, tag=tag)
        assert written == len(payload)
        got1 = d41_run.runner_kv_read(r, [0, 3], None, tag=tag)
        assert len(got1) == len(payload) and any(b != 0 for b in got1)
        written2 = d41_run.runner_kv_write(r, [0, 3], None, got1, tag=tag)
        assert written2 == len(got1)
        got2 = d41_run.runner_kv_read(r, [0, 3], None, tag=tag)
        assert got2 == got1


def test_b4_mxfp4_real_dimension_wire_roundtrip() -> None:
    rng = np.random.default_rng(2027)
    for tag, dim, wire_b, gsz, rows in (
        (d41_cfg.TAG_GLOBAL_KV2, 512, d41_cfg.HOST_GLOBAL_KV_BYTES_PER_ENTRY, 16, 8),
        (d41_cfg.TAG_GLOBAL_KV1, 512, d41_cfg.HOST_GLOBAL_KV_BYTES_PER_ENTRY, 16, 16),
        (d41_cfg.TAG_INDEXER, 128, d41_cfg.HOST_INDEXER_BYTES_PER_ENTRY, 32, 16),
        (d41_cfg.TAG_SWA, 1024, d41_cfg.HOST_SWA_BYTES_PER_TOKEN, 64, 16),
    ):
        assert dim * 2 > wire_b
        # Use exact MXFP4 E2M1 magnitudes (0.5, 1.5, 6.0, -1.0, etc.) to verify lossless grid roundtrip too.
        grid = np.asarray([0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -3.0, 4.0, -6.0, 6.0], dtype=np.float32)
        vals = grid[rng.integers(0, len(grid), size=(2, rows, dim))]
        vals[:, :, 0] = 6.0
        vals[:, :, -1] = -6.0
        packed = d41_dp.pack_mxfp4_rows(vals, wire_b, gsz)
        assert packed.shape == (2, rows, wire_b) and packed.dtype == np.uint8
        unpacked = d41_dp.unpack_mxfp4_rows(packed, dim, gsz, "float32")
        assert unpacked.shape == (2, rows, dim) and unpacked.dtype == np.float32
        np.testing.assert_allclose(unpacked, vals, atol=0.0, rtol=0.0)

        seg = d41_dp.pack_spmd_wire_entry(
            tag, "float32", vals, rows, 2,
            csa_entries=d41_cfg.HOST_CSA_STATE_ENTRIES,
            swa_b=d41_cfg.HOST_SWA_BYTES_PER_TOKEN,
            glob_b=d41_cfg.HOST_GLOBAL_KV_BYTES_PER_ENTRY,
            idx_b=d41_cfg.HOST_INDEXER_BYTES_PER_ENTRY,
        )
        assert len(seg) == 2 * rows * wire_b
        dec = d41_dp.unpack_spmd_wire_entry(
            tag, seg, 2, rows, (1, 2, rows, dim), "float32",
            idx_b=d41_cfg.HOST_INDEXER_BYTES_PER_ENTRY,
            glob_b=d41_cfg.HOST_GLOBAL_KV_BYTES_PER_ENTRY,
            swa_b=d41_cfg.HOST_SWA_BYTES_PER_TOKEN,
        )
        np.testing.assert_allclose(dec, vals, atol=0.0, rtol=0.0)

        rand_vals = (rng.standard_normal((2, rows, dim)) * 0.5).astype(np.float32)
        seg_r = d41_dp.pack_spmd_wire_entry(
            tag, "float32", rand_vals, rows, 2,
            csa_entries=d41_cfg.HOST_CSA_STATE_ENTRIES,
            swa_b=d41_cfg.HOST_SWA_BYTES_PER_TOKEN,
            glob_b=d41_cfg.HOST_GLOBAL_KV_BYTES_PER_ENTRY,
            idx_b=d41_cfg.HOST_INDEXER_BYTES_PER_ENTRY,
        )
        dec_r = d41_dp.unpack_spmd_wire_entry(
            tag, seg_r, 2, rows, (1, 2, rows, dim), "float32",
            idx_b=d41_cfg.HOST_INDEXER_BYTES_PER_ENTRY,
            glob_b=d41_cfg.HOST_GLOBAL_KV_BYTES_PER_ENTRY,
            swa_b=d41_cfg.HOST_SWA_BYTES_PER_TOKEN,
        )
        assert dec_r.shape == rand_vals.shape and np.all(np.isfinite(dec_r))
        cos = float(np.sum(dec_r * rand_vals) / (np.linalg.norm(dec_r) * np.linalg.norm(rand_vals)))
        assert cos > 0.96, f"{tag} MXFP4 cosine similarity too low: {cos}"

    with pytest.raises(ValueError, match="unsupported spmd wire tag"):
        d41_dp.unpack_spmd_wire_entry(
            "unknown_tag", b"\x00" * 68, 1, 1, (1, 1, 1, 128), "float32",
            idx_b=d41_cfg.HOST_INDEXER_BYTES_PER_ENTRY,
            glob_b=d41_cfg.HOST_GLOBAL_KV_BYTES_PER_ENTRY,
        )


def test_b4_dp_pages_overflow_and_pre_enqueue_error(tmp_path: Path) -> None:
    require_jax(2)
    model_dir, _ = _build_tiny_dsv41_model_dir(tmp_path, block_size=16)
    plan = d41_spmd.build_dsv41_spmd_plan(_d41_base_cfg(model_dir, dp_size=2, cp_size=2, ep_size=2))
    bt_bad = np.array([[0, 1, 2, 3, 4]], dtype=np.int32)
    bt_arr = np.zeros((1, 4), dtype=np.int32)
    with pytest.raises(WorkerRequestError, match="beyond limit=4"):
        d41_dp.allocate_prefill_dp_pages(plan, bt_bad, [0], [0], bt_arr, 1, 4, 2, 2)

    bt_oob = np.array([[99, -1]], dtype=np.int32)
    with pytest.raises(WorkerRequestError, match="exceeds spmd capacity"):
        d41_dp.allocate_decode_dp_pages(plan, bt_oob, [(0, 0)], 1, np.zeros((1, 2), dtype=np.int32), 2, 2)

    r = d41_run.Dsv41Runner(_d41_base_cfg(model_dir, dry_run=True))
    r.init()
    with mock.patch.object(r, "_run_backend", side_effect=WorkerRequestError("bad blocks")):
        with pytest.raises(async_chain.PreEnqueueError, match="bad blocks"):
            r._dispatch_step({"input_ids": [1], "positions": [0]})
    with mock.patch.object(r, "_run_backend", side_effect=ValueError("rank pool exhausted")):
        with pytest.raises(async_chain.PreEnqueueError, match="rank pool exhausted"):
            r._dispatch_step({"input_ids": [1], "positions": [0]})


def test_b4_pp_kv_source_validation_and_engram_fail_closed(tmp_path: Path) -> None:
    require_jax(2)
    model_dir, syn = _build_tiny_dsv41_model_dir(tmp_path, block_size=16)
    cfg_path = Path(model_dir) / "config.json"
    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    # Layer 1 has ratio=1; if kv_source_layer_ids=[0], layer 1's kv_source_of becomes 0.
    # Running a stage with layers=[1] only must fail-fast because kv_source_of=0 is not in stage.
    cfg_raw["kv_source_layer_ids"] = [0]
    cfg_raw["index_source_layer_ids"] = [0]
    cfg_path.write_text(json.dumps(cfg_raw), encoding="utf-8")

    with pytest.raises(ValueError, match="requires kv_source_of="):
        r_bad_pp = d41_run.Dsv41Runner(_d41_base_cfg(model_dir, layers=[1], full_model=False, dry_run=True))
        r_bad_pp.init()

    cfg_raw["kv_source_layer_ids"] = [0, 1]
    cfg_raw["index_source_layer_ids"] = [0, 1]
    cfg_path.write_text(json.dumps(cfg_raw), encoding="utf-8")

    plan = d41_spmd.build_dsv41_spmd_plan(
        _d41_base_cfg(model_dir, dp_size=1, cp_size=1, ep_size=1, prefill_parallel_mode="single", decode_parallel_mode="single")
    )
    bad_layers = [dict(syn["layers"][1], ratio=1, roles="SWA+ratio-1")]
    cfg_raw["kv_source_layer_ids"] = [0]
    cfg_raw["index_source_layer_ids"] = [0]
    cfg_path.write_text(json.dumps(cfg_raw), encoding="utf-8")
    with pytest.raises(ValueError, match="kv_source_of=0"):
        d41_spmd.shard_stage_weights(
            plan,
            bad_layers,
            embed=syn["embed"],
            final_norm=syn["final_norm"],
            params=d41_cfg.Dsv41ModelParams.from_model_dir(model_dir),
            slice_cfg=d41_cfg.Dsv41SliceConfig.from_model_dir(model_dir),
        )

    cfg_raw["kv_source_layer_ids"] = [0, 1]
    cfg_raw["index_source_layer_ids"] = [0, 1]
    cfg_raw["engram_layer_ids"] = [0]
    cfg_path.write_text(json.dumps(cfg_raw), encoding="utf-8")
    r_eng = d41_run.Dsv41Runner(_d41_base_cfg(model_dir, dry_run=False, _synthetic_stage_weights=syn))
    with pytest.raises(NotImplementedError, match="engram"):
        r_eng.init()


def test_b4_spmd_cp_eq_dp_and_swap_pools_mesh_assert(tmp_path: Path) -> None:
    _, _, devs = require_jax(4)
    model_dir, _ = _build_tiny_dsv41_model_dir(tmp_path, block_size=16)
    with pytest.raises(spmd_mesh.ParallelConfigError):
        d41_spmd.build_dsv41_spmd_plan(
            _d41_base_cfg(
                model_dir,
                prefill_parallel_mode="cp_tp",
                decode_parallel_mode="dp_ep",
                prefill_cp_size=2,
                prefill_tp_size=2,
                decode_dp_size=4,
                decode_ep_size=4,
            ),
            devices=devs[:4],
        )

    plan = d41_spmd.build_dsv41_spmd_plan(
        _d41_base_cfg(model_dir, dp_size=2, cp_size=2, ep_size=2, prefill_parallel_mode="cp_ep", decode_parallel_mode="dp_ep"),
        devices=devs[:2],
    )
    bad_plan = d41_spmd.Dsv41SpmdPlan(
        mode_cfg=plan.mode_cfg,
        prefill_mesh=plan.prefill_mesh,
        decode_mesh=plan.decode_mesh,
        ep_mesh=plan.ep_mesh,
        stage_devices=plan.stage_devices,
        spmd_pools=d41_spmd.Dsv41SpmdPools(k=[], v=[], blocks_per_rank=4, kv_ranks=4, block_size=16),
    )
    with pytest.raises(spmd_mesh.ParallelConfigError, match="kv_ranks=4"):
        d41_trunk._swap_pools_mesh(bad_plan, [], [], ((), (), (), (), ()), to_prefill=False)


def test_b4_direct_bucketing_compile_cache_and_future_unperm(tmp_path: Path) -> None:
    jax, jnp, _ = require_jax(2)
    model_dir, syn = _build_tiny_dsv41_model_dir(tmp_path, block_size=16)
    r = d41_run.Dsv41Runner(
        _d41_base_cfg(
            model_dir,
            _synthetic_stage_weights=syn,
            dp_size=2,
            cp_size=2,
            ep_size=2,
            prefill_token_buckets=[8, 16],
            decode_buckets=[2, 4],
            direct_warmup_max_q=16,
            jit_cache_dir=str(tmp_path / "cc_dir"),
        )
    )
    r.init()
    st = r.state()
    assert st["direct_compile_cache"]["enabled"] is True
    assert r._direct_contract is not None and r._direct_contract.q_buckets == (8, 16)
    assert r._direct_decode_buckets == (2, 4)

    p_b = d41_trunk.pick_step_bucket_size("prefill", np.arange(5, dtype=np.int32), None, r._spmd_plan.mode_cfg, r._direct_contract, r._direct_decode_buckets)
    d_b = d41_trunk.pick_step_bucket_size("decode", np.array([0], dtype=np.int32), np.array([0], dtype=np.int32), r._spmd_plan.mode_cfg, r._direct_contract, r._direct_decode_buckets)
    assert p_b == 8 and d_b == 2

    seen_h: List[np.ndarray] = []
    r.token_substitutor = SimpleNamespace(enabled=True)
    r.update_future_map_greedy = lambda h, lm_head, inp, n_tok, **kw: seen_h.append(np.asarray(jax.device_get(h), dtype=np.float32))
    h_packed = jnp.asarray([[10.0, 10.0], [20.0, 20.0]], dtype=jnp.float32)
    r._update_future_tokens({"slot_indices": [1, 0]}, [1, 0], 2, hidden_dev=h_packed, packed_idx=[1, 0])
    assert len(seen_h) == 1
    assert np.allclose(seen_h[0], np.array([[20.0, 20.0], [10.0, 10.0]], dtype=np.float32))


def test_b5_topk_buffer_pow2_ceil() -> None:
    p5 = g53_cfg.Glm53TopkBufferPlan(max_num_batched_tokens=5, topk=2048)
    assert p5.shape() == (8, 2048)
    p16 = g53_cfg.Glm53TopkBufferPlan(max_num_batched_tokens=16, topk=2048)
    assert p16.shape() == (16, 2048)
    p17 = g53_cfg.Glm53TopkBufferPlan(max_num_batched_tokens=17, topk=2048)
    assert p17.shape() == (32, 2048)


def test_b5_dp_used_persistence_exhaustion_deferred_evict_and_prefill_reuse() -> None:
    l2p: Any = {}
    dp_used: Any = {}
    # Prefill request allocates logical block 0 (on rank 0)
    phys_p = g53_kv.resolve_dp_prefill_pages([[0]], 4, l2p, dp_used)
    assert phys_p == [[0]] and l2p == {0: 0} and dp_used == {0: 0}

    # Same logical block 0 used in decode on rank 0 reuses physical 0 with zero moves
    phys_reuse, moves_r = g53_kv.build_dp_migration_plan([[0]], [0], 2, 2, 2, l2p, dp_used=dp_used)
    assert phys_reuse == [[0]] and moves_r == []

    # Second logical block 1 (for slot 0 on rank 0) gets physical 1
    phys_d1, moves1 = g53_kv.build_dp_migration_plan([[1]], [0], 2, 2, 2, l2p, dp_used=dp_used)
    assert phys_d1 == [[1]] and moves1 == [] and dp_used == {0: 0, 1: 1}

    # Rank 0 now has 2/2 used pages (0 and 1); requesting logical block 2 on rank 0 MUST fail cleanly
    with pytest.raises(ValueError, match="exhausted"):
        g53_kv.build_dp_migration_plan([[2]], [0], 2, 2, 2, l2p, dp_used=dp_used)

    # Migrating logical block 1 to rank 1 (slot 1 -> pages 2..3) moves (1 -> 3) and frees old physical 1
    phys_mig, moves_m = g53_kv.build_dp_migration_plan([[1]], [1], 2, 2, 2, l2p, dp_used=dp_used)
    assert phys_mig == [[3]] and moves_m == [(1, 3)]
    assert 1 not in dp_used and dp_used[3] == 1

    # Releasing logical block 0 frees physical page 0; brand-new block 2 fits on rank 0 without spurious copy
    g53_kv.release_dp_pages([0], l2p, dp_used)
    assert 0 not in dp_used
    phys_fit, moves_f = g53_kv.build_dp_migration_plan([[2]], [0], 2, 2, 2, l2p, dp_used=dp_used)
    assert phys_fit == [[0]] and moves_f == [] and dp_used[0] == 2

    # When a block is genuinely PD-written at physical page 2 (dp_used[2] == 2), migrating to rank 0 emits (2, 0)
    g53_kv.release_dp_pages([2], l2p, dp_used)
    dp_used[2] = 2
    phys_pd, moves_pd = g53_kv.build_dp_migration_plan([[2]], [0], 2, 2, 2, l2p, dp_used=dp_used)
    assert phys_pd == [[0]] and moves_pd == [(2, 0)] and dp_used[0] == 2 and 2 not in dp_used


def test_b5_dp_shared_block_and_colliding_new_block_edge_cases() -> None:
    # 1. Shared logical block across 2 DP ranks in one batch (both slot orders [0, 1] and [1, 0])
    for slots in ([0, 1], [1, 0]):
        l2p: Any = {0: 0}
        dp_used: Any = {0: 0}
        phys, copies = g53_kv.build_dp_migration_plan([[0], [0]], slots, 2, 2, 2, l2p, dp_used=dp_used)
        exp_phys = [[0], [2]] if slots == [0, 1] else [[2], [0]]
        assert phys == exp_phys and copies == [(0, 2)]
        assert dp_used == {0: 0, 2: 0}
        # Subsequent decode step reuses both rank-local physical pages with zero copies
        phys2, copies2 = g53_kv.build_dp_migration_plan([[0], [0]], slots, 2, 2, 2, l2p, dp_used=dp_used)
        assert phys2 == exp_phys and copies2 == [] and dp_used == {0: 0, 2: 0}
        g53_kv.release_dp_pages([0], l2p, dp_used)
        assert l2p == {} and dp_used == {}

    # 2. Brand-new logical block 2 colliding numerically with {10: 2} allocates cand=3 with zero copies
    l2p_c: Any = {10: 2}
    dp_used_c: Any = {2: 10}
    phys_c, copies_c = g53_kv.build_dp_migration_plan([[2]], [1], 2, 2, 2, l2p_c, dp_used=dp_used_c)
    assert phys_c == [[3]] and copies_c == []
    assert l2p_c == {10: 2, 2: 3} and dp_used_c == {2: 10, 3: 2}


def test_b5_dp_shared_block_dp4_parallel_scatter() -> None:
    _, jnp, _ = require_jax(1)
    # 1. dp_size=4, ppr=2 with rank 0 resident and ranks 1 & 2 sharing block 0
    l2p1: Any = {0: 0}
    dp_used1: Any = {0: 0}
    phys1, copies1 = g53_kv.build_dp_migration_plan([[0], [0], [0]], [0, 1, 2], 4, 4, 2, l2p1, dp_used=dp_used1)
    assert phys1 == [[0], [2], [4]]
    assert copies1 == [(0, 2), (0, 4)]
    assert l2p1 == {0: 4} and dp_used1 == {0: 0, 2: 0, 4: 0}
    pool1 = jnp.full((8,), -999, dtype=jnp.int32).at[0].set(42)
    s1 = jnp.asarray([c[0] for c in copies1], dtype=jnp.int32)
    d1 = jnp.asarray([c[1] for c in copies1], dtype=jnp.int32)
    out1 = pool1.at[d1].set(pool1[s1], mode="drop")
    assert [int(out1[idx]) for idx in (0, 2, 4)] == [42, 42, 42]

    # 2. Non-resident ranks [1, 2] only (rank 0 absent from batch)
    l2p2: Any = {0: 0}
    dp_used2: Any = {0: 0}
    phys2, copies2 = g53_kv.build_dp_migration_plan([[0], [0]], [1, 2], 4, 4, 2, l2p2, dp_used=dp_used2)
    assert phys2 == [[2], [4]]
    assert copies2 == [(0, 2), (0, 4)]
    assert l2p2 == {0: 4} and dp_used2 == {2: 0, 4: 0}
    pool2 = jnp.full((8,), -999, dtype=jnp.int32).at[0].set(42)
    s2 = jnp.asarray([c[0] for c in copies2], dtype=jnp.int32)
    d2 = jnp.asarray([c[1] for c in copies2], dtype=jnp.int32)
    out2 = pool2.at[d2].set(pool2[s2], mode="drop")
    assert [int(out2[idx]) for idx in (2, 4)] == [42, 42]

    # 3. Ranks [1, 2, 3, 0] sharing block 0 (rank 0 appears last)
    l2p3: Any = {0: 0}
    dp_used3: Any = {0: 0}
    phys3, copies3 = g53_kv.build_dp_migration_plan([[0], [0], [0], [0]], [1, 2, 3, 0], 4, 4, 2, l2p3, dp_used=dp_used3)
    assert phys3 == [[2], [4], [6], [0]]
    assert copies3 == [(0, 2), (0, 4), (0, 6)]
    assert dp_used3 == {0: 0, 2: 0, 4: 0, 6: 0}
    pool3 = jnp.full((8,), -999, dtype=jnp.int32).at[0].set(42)
    s3 = jnp.asarray([c[0] for c in copies3], dtype=jnp.int32)
    d3 = jnp.asarray([c[1] for c in copies3], dtype=jnp.int32)
    out3 = pool3.at[d3].set(pool3[s3], mode="drop")
    assert [int(out3[idx]) for idx in (0, 2, 4, 6)] == [42, 42, 42, 42]


def test_b5_dequant_local_expert_native_fp4() -> None:
    jax, jnp, _ = require_jax(1)
    if "float4_e2m1fn" not in dir(jnp) or "float8_e8m0fnu" not in dir(jnp):
        pytest.skip("ENV-SKIP: JAX build lacks float4_e2m1fn/float8_e8m0fnu")
    e2m1 = jnp.float4_e2m1fn
    e8m0 = jnp.float8_e8m0fnu
    vals_nk = jnp.array([[1.5, -2.0] * 32], dtype=e2m1)
    scales_nk = jnp.ones((1, 2), dtype=jnp.float32).astype(e8m0)
    vals_kn = vals_nk.T
    scales_kn = scales_nk.T
    out_kn = g53_ops._dequant_local_expert(vals_kn, scales_kn, jnp)
    out_nk_t = g53_ops._dequant_local_expert(vals_nk, scales_nk, jnp)
    assert out_kn.shape == (64, 1) and out_nk_t.shape == (64, 1)
    kn_np = np.asarray(jax.device_get(out_kn), dtype=np.float32)
    nk_np = np.asarray(jax.device_get(out_nk_t), dtype=np.float32)
    assert np.all(np.isfinite(kn_np))
    assert np.allclose(kn_np, nk_np)


def test_b5_rotate_last_token_indices_and_mtp_prefill_translation(tmp_path: Path) -> None:
    require_jax(4)
    ckpt = make_synth_glm53_ckpt(tmp_path / "g53_rot_mtp", form="mixed")

    r_rot = g53_run.Glm53Runner(
        _g53_base_cfg(
            ckpt,
            stage_device_rotate=True,
            pp_size=2,
            pp_rank=1,
            layer_range=[2, 3],
        )
    )
    r_rot.init()
    step = g53_cfg.build_step_meta(
        {"cu_seqlens": [0, 2, 4], "kv_lens": [2, 2], "block_tables": [[0], [1]]},
        num_blocks=r_rot.num_blocks,
        page_size=r_rot.page_size,
    )
    h_in = (np.zeros((4, 512), np.uint16).tobytes(), "bfloat16", [4, 512])
    res_full = g53_exec.run_stage_rotate_forward(r_rot, [1, 2, 3, 4], [0, 1, 0, 1], step, hidden_in=h_in, last_token_indices=None)
    res_last = g53_exec.run_stage_rotate_forward(r_rot, [1, 2, 3, 4], [0, 1, 0, 1], step, hidden_in=h_in, last_token_indices=[1, 3])
    assert res_full["hidden_states"][2] == [4, 512]
    assert res_last["hidden_states"][2] == [2, 512]

    r_dp = g53_run.Glm53Runner(
        _g53_base_cfg(
            ckpt,
            pd_role="decode",
            mtp_enabled=True,
            prefill_parallel_mode="single",
            decode_parallel_mode="dp_ep",
            dp_size=4,
            ep_size=4,
            tp_size=1,
            decode_buckets=[4],
            kv_pool_layout="page_sharded",
            kv_groups={"mla_kv": 16, "indexer_kv": 16},
        )
    )
    r_dp.init()
    prop = r_dp._mtp_proposer
    assert prop is not None
    # Simulate an existing decode-translated logical block 5 -> physical page 11 in draft pool state
    prop.draft_ctrl._logical_to_phys_dp[5] = 11
    prop.draft_ctrl._dp_used[11] = 5
    step_p = g53_cfg.build_step_meta(
        {"cu_seqlens": [0, 2], "kv_lens": [2], "block_tables": [[5]]},
        num_blocks=r_dp.num_blocks,
        page_size=r_dp.page_size,
    )
    _, _, _, eff_step, _, _, _ = prop.draft_ctrl._prepare_draft_pools("prefill", step_p, 1)
    assert int(eff_step.page_indices[0]) == 11

    res1 = prop.commit_and_propose([[1]], np.ones((1, 512), np.float32) * 0.05, [[5]], [0], 2)
    assert res1.kv_lens_after == [2] and len(res1.draft_tokens[0]) == 2
    assert res1.draft_tokens[0][0] == res1.first_proposal[0]
    res0 = prop.commit_and_propose([[1]], np.ones((1, 512), np.float32) * 0.05, [[5]], [0], 1)
    assert res0.kv_lens_after == [1] and len(res0.draft_tokens[0]) == 1
    assert res0.draft_tokens[0][0] == res0.first_proposal[0]


def test_b4_b5_zero_dynamic_get_in_owned_modules() -> None:
    checked = [
        _MODELS_DIR / "dsv41" / "config.py",
        _MODELS_DIR / "dsv41" / "dp_pages.py",
        _MODELS_DIR / "dsv41" / "spmd_plan.py",
        _MODELS_DIR / "dsv41" / "runner.py",
        _MODELS_DIR / "glm53" / "config.py",
        _MODELS_DIR / "glm53" / "layer_ops.py",
        _MODELS_DIR / "glm53" / "runner.py",
        _MODELS_DIR / "glm53" / "weights.py",
        _MODELS_DIR / "glm53" / "weights_stream.py",
    ]
    for path in checked:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        hits = [
            node.lineno
            for node in ast.walk(tree)
            if type(node) is ast.Call and type(node.func) is ast.Attribute and node.func.attr == "get"
        ]
        assert hits == [], f"{path} has forbidden .get() calls at lines {hits}"
