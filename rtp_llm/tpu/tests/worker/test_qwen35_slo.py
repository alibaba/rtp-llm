# -*- coding: utf-8 -*-
"""Qwen3.5 Pure-Python SLO regression tests (P0-A/B/C/D, zero-HLO, boot, pre-sharded H2D, wire)."""
from __future__ import annotations

import importlib.util, os, threading
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import patch
import numpy as np

import _qwen_test_ckpt as qck
from _test_helpers import cos_sim, decode_bf16_wire, require_jax
from rtp_llm.tpu.protocol import (
    INPUT_CACHE_BLOCK_TABLES, INPUT_CACHE_DEVICE_HIDDEN, INPUT_CAPTURE_AUX_HIDDEN, INPUT_COMPUTE_LM_HEAD,
    INPUT_IS_TARGET_VERIFY, INPUT_LAST_TOKEN_ONLY, INPUT_MODE, INPUT_Q_LENS, INPUT_RETURN_SAMPLED_TOKENS,
    INPUT_SKIP_WIRE_HIDDEN, MODE_DECODE, MODE_PREFILL, MTP_INPUT_ACCEPTED_TOKENS, MTP_INPUT_DRAFT_BLOCK_TABLES,
    MTP_INPUT_DRAFT_KV_LENS, MTP_INPUT_PAIRED_HIDDENS, OUTPUT_LOGITS, OUTPUT_SAMPLED_TOKENS,
)
from rtp_llm.tpu.worker import server as worker_server, server_helpers as worker_server_helpers
from rtp_llm.tpu.worker.core.prefill_contract import ZeroRecompileGuard
from rtp_llm.tpu.worker.models import qwen35 as q35
from rtp_llm.tpu.worker.models.qwen35 import batching as batching_mod, exec_decode as exec_decode_mod, kv_wire_io as kvw_mod, pools as pools_mod, state_mtp as smtp_mod
from rtp_llm.tpu.worker.modules.base import sampling as mod_sampling
from rtp_llm.tpu.worker.modules.speculative import mtp as mod_mtp
from rtp_llm.tpu.worker.runtime import async_spec_pipeline as rt_asp, batch_meta as rt_meta, pd_wire as rt_pd, runner_base as rt_rb, spmd_mesh as rt_mesh

_slo_cfg = lambda *, num_layers=2, mtp_layers=0, **kw: qck.q35_config(_text={"num_hidden_layers": num_layers, "full_attention_interval": 2, "layer_types": ["linear_attention" if i % 2 == 0 else "full_attention" for i in range(num_layers)], "max_position_embeddings": 8192, "mtp_num_hidden_layers": mtp_layers, **kw})
_rcfg = lambda ckpt, **kw: {"model_path": ckpt, "pools": qck.q35_pools(num_blocks=64, page_size=8, slots=16), **kw}


def test_slo_fix1_gdn_pool_zero_h2d_and_zero_prepare_bs16(tmp_path) -> None:
    """P0-A: bs=16 steady decode uses resident SpmdGdnPool with 0 _prepare_per_layer_gdn_in, 0 H2D/D2H, 0 compiles."""
    import jax

    require_jax(8)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "slo_f1"), _slo_cfg(num_layers=2), shards=1)
    runner = q35.Qwen35Runner(_rcfg(ckpt, pd_role="decode", decode_parallel_mode="dp_ep", dp_size=2, ep_size=2, decode_buckets=[1, 4, 16], prefill_token_buckets=[16], reuse_cache=True, allow_unseen_decode_state=True))
    runner.init()
    assert runner._executor.gdn_pool is not None and any(k[0] == "decode_pool" for k in runner._executor._layer_exec._jitted)
    assert not any(k[0] == "decode_mq" or (k[0] == "decode" and k[1] not in ("embed", "final_norm")) for k in runner._executor._layer_exec._jitted)
    rids, bts = list(range(101, 117)), [[i + 1] for i in range(16)]
    for step in range(2):
        runner.forward(qck.q35_req([((i * 7 + step * 3 + 5) % 80) + 1 for i in range(16)], [step] * 16, list(range(17)), bts, MODE_DECODE, **{INPUT_Q_LENS: [1] * 16, "request_ids": rids}))
    assert all(type(runner._gdn_state_cycle()._states[rt_meta.rid_key(rid)].conv) is pools_mod._PoolSlotView for rid in rids)
    to_host_calls, dget_calls, prep_calls, scat_calls = [], [], [], []
    orig_to_host, orig_dget = rt_mesh.to_host_np, jax.device_get
    step3_toks = [((i * 11 + 3) % 80) + 1 for i in range(16)]
    with (
        patch.object(rt_mesh, "to_host_np", side_effect=lambda *a, **k: (to_host_calls.append(1), orig_to_host(*a, **k))[1]),
        patch.object(jax, "device_get", side_effect=lambda x: (dget_calls.append(1), orig_dget(x))[1]),
        patch.object(pools_mod, "_prepare_per_layer_gdn_in", side_effect=lambda *a, **k: prep_calls.append(1)),
        patch.object(exec_decode_mod, "scatter_gdn_pool_host", side_effect=lambda *a, **k: scat_calls.append(1)),
        ZeroRecompileGuard(jax, layer_exec=runner._executor._layer_exec, strict=True, label="p0a_bs16") as guard,
    ):
        fut, _, meta3 = runner._dispatch_step(qck.q35_req(step3_toks, [2] * 16, list(range(17)), bts, MODE_DECODE, **{INPUT_Q_LENS: [1] * 16, "request_ids": rids}))
        assert not to_host_calls and not dget_calls and not prep_calls and not scat_calls
    assert guard.report.passed and not guard.report.compile_events and np.all(np.isfinite(decode_bf16_wire(runner.forward_materialize(fut, meta3)["hidden_states"])))


def test_slo_fix2_verify_c4_interleaved_partial_accept_zero_replay_and_slot_reuse(tmp_path) -> None:
    """P0-B: c=4 multi-rid interleaved partial-accept (0,1,2,3) + q=1 fallback + slot reuse match unrolled ref with 0 replay."""
    import jax

    require_jax(8)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "slo_f2"), _slo_cfg(num_layers=2, mtp_layers=1), shards=1)
    pools = qck.q35_pools(mtp=16, num_blocks=128, page_size=8, slots=32)
    r_dec = q35.Qwen35Runner({"model_path": ckpt, "pools": pools, "pd_role": "decode", "decode_parallel_mode": "dp_ep", "dp_size": 2, "ep_size": 2, "decode_buckets": [4, 8], "prefill_token_buckets": [16, 64], "allow_unseen_decode_state": True, "mtp_num_blocks": 16, "gen_num_per_cycle": 5, "warmup_capture_aux": True})
    r_ref = q35.Qwen35Runner({"model_path": ckpt, "pools": pools, "prefill_parallel_mode": "single", "decode_parallel_mode": "single", "decode_buckets": [4], "prefill_token_buckets": [16], "allow_unseen_decode_state": True})
    for r in (r_dec, r_ref): r.init()
    assert 4 in r_dec._executor._warmed_verify_qs and 5 in r_dec._executor._warmed_verify_qs and r_dec._executor.gdn_pool.conv_hist[0].shape[1] == 5 and "_maybe_rollback_gdn_verify" not in dir(r_dec)
    rids, bts, seed_toks = [201, 202, 203, 204], [[2 * i + 1, 2 * i + 2] for i in range(4)], [11, 22, 33, 44]
    r_dec.forward(qck.q35_req(seed_toks, [0] * 4, [0, 1, 2, 3, 4], bts, MODE_DECODE, **{INPUT_Q_LENS: [1] * 4, "request_ids": rids}))
    for i in range(4):
        r_ref.forward(qck.q35_req([seed_toks[i]], [0], [0, 1], [bts[i]], MODE_DECODE, **{INPUT_Q_LENS: [1], "request_ids": [1000 + i]}))
    accepts, ver1_toks, ver2_toks, q1_toks = [0, 1, 2, 3], [[10 + i * 5 + t for t in range(4)] for i in range(4)], [[50 + i * 5 + t for t in range(4)] for i in range(4)], [71, 72, 73, 74]
    ver1_req = qck.q35_req([t for r in ver1_toks for t in r], [1] * 4, [0, 4, 8, 12, 16], bts, MODE_DECODE, **{INPUT_Q_LENS: [4] * 4, INPUT_IS_TARGET_VERIFY: True, INPUT_CAPTURE_AUX_HIDDEN: True, "request_ids": rids})
    ver2_req = qck.q35_req([t for r in ver2_toks for t in r], [1 + a for a in accepts], [0, 4, 8, 12, 16], bts, MODE_DECODE, **{INPUT_Q_LENS: [4] * 4, INPUT_IS_TARGET_VERIFY: True, INPUT_CAPTURE_AUX_HIDDEN: True, "request_ids": rids})
    q1_req = qck.q35_req(q1_toks, [1 + a + 2 for a in accepts], [0, 1, 2, 3, 4], bts, MODE_DECODE, **{INPUT_Q_LENS: [1] * 4, "request_ids": rids})
    pre_calls = []
    with (patch.object(exec_decode_mod, "run_prefill_step", side_effect=lambda *a, **k: pre_calls.append(1)), ZeroRecompileGuard(jax, layer_exec=r_dec._executor._layer_exec, strict=True, label="p0b_c4") as guard):
        _ = r_dec.forward(ver1_req)
        dec_v2, dec_q1 = r_dec.forward(ver2_req), r_dec.forward(q1_req)
    assert not pre_calls and guard.report.passed and not guard.report.compile_events
    ref_v2, ref_q1 = [], []
    for i, a in enumerate(accepts):
        r_b2, r_bq = [100 + 2 * i + 1, 100 + 2 * i + 2], [110 + 2 * i + 1, 110 + 2 * i + 2]
        for rid_r, r_bt in ((2000 + i, r_b2), (3000 + i, r_bq)):
            r_ref.forward(qck.q35_req([seed_toks[i]], [0], [0, 1], [r_bt], MODE_DECODE, **{INPUT_Q_LENS: [1], "request_ids": [rid_r]}))
            for t in range(a):
                r_ref.forward(qck.q35_req([ver1_toks[i][t]], [1 + t], [0, 1], [r_bt], MODE_DECODE, **{INPUT_Q_LENS: [1], "request_ids": [rid_r]}))
        for t in range(4):
            ref_v2.append(decode_bf16_wire(r_ref.forward(qck.q35_req([ver2_toks[i][t]], [1 + a + t], [0, 1], [r_b2], MODE_DECODE, **{INPUT_Q_LENS: [1], "request_ids": [2000 + i]}))["hidden_states"])[0])
        for t in range(2):
            r_ref.forward(qck.q35_req([ver2_toks[i][t]], [1 + a + t], [0, 1], [r_bq], MODE_DECODE, **{INPUT_Q_LENS: [1], "request_ids": [3000 + i]}))
        ref_q1.append(decode_bf16_wire(r_ref.forward(qck.q35_req([q1_toks[i]], [1 + a + 2], [0, 1], [r_bq], MODE_DECODE, **{INPUT_Q_LENS: [1], "request_ids": [3000 + i]}))["hidden_states"])[0])
    assert cos_sim(decode_bf16_wire(dec_v2["hidden_states"]), np.stack(ref_v2, 0)) >= 0.9999 and cos_sim(decode_bf16_wire(dec_q1["hidden_states"]), np.stack(ref_q1, 0)) >= 0.9999
    old_slot = r_dec._gdn_state_cycle()._resident_slots[rt_meta.rid_key(201)]
    assert r_dec.release_request(201) is True and rt_meta.rid_key(201) not in r_dec._gdn_state_cycle()._resident_slots
    r_dec.forward(qck.q35_req([9, 10, 11, 12], [0, 1 + accepts[1] + 3, 1 + accepts[2] + 3, 1 + accepts[3] + 3], [0, 1, 2, 3, 4], bts, MODE_DECODE, **{INPUT_Q_LENS: [1] * 4, "request_ids": [299, 202, 203, 204]}))
    assert r_dec._gdn_state_cycle()._resident_slots[rt_meta.rid_key(299)] == old_slot


def test_slo_fix3_prefill_taps_deferred_batched_device_get(tmp_path) -> None:
    """Fix 3: reuse_cache=True prefill defers new_taps device_get out of layer-group loop to <=1 batched copy."""
    import jax

    require_jax(2)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "slo_f3"), _slo_cfg(num_layers=4), shards=1)
    runner = q35.Qwen35Runner(_rcfg(ckpt, pd_role="prefill", reuse_cache=True, prefill_token_buckets=[16, 32], decode_buckets=[1, 2]))
    runner.init()
    ex = runner._executor
    assert len(ex._layer_groups) >= 2
    toks = [((i * 5 + 3) % 80) + 1 for i in range(20)]
    orig_dget, orig_call, orig_rgf = jax.device_get, ex._layer_exec.call_executable, ex._run_groups_and_final
    dget_in_groups, dget_post_groups, state = [], [], {"active": False, "final_seen": False}

    def _spy_call(key: Any, *a: Any, **kw: Any) -> Any:
        state["final_seen"] |= (len(key) >= 2 and key[0] == "prefill" and key[1] == "final_norm")
        return orig_call(key, *a, **kw)

    def _spy_rgf(*a: Any, **kw: Any) -> Any:
        state["active"], state["final_seen"] = bool(kw.get("need_taps_host", False)), False
        try: return orig_rgf(*a, **kw)
        finally: state["active"] = False

    with (patch.object(ex, "_run_groups_and_final", side_effect=_spy_rgf), patch.object(ex._layer_exec, "call_executable", side_effect=_spy_call), patch.object(jax, "device_get", side_effect=lambda x: ((dget_post_groups if state["final_seen"] else dget_in_groups).append(1) if state["active"] else None, orig_dget(x))[1])):
        out1 = runner.forward(qck.q35_req(toks[:16], [0], [0, 16], [[1, 2]], MODE_PREFILL, **{INPUT_Q_LENS: [16], INPUT_CACHE_BLOCK_TABLES: {"full": [[1, 2]], "linear": [[1, 2]]}, "request_ids": [301]}))
    assert not dget_in_groups and len(dget_post_groups) == 1 and np.all(np.isfinite(decode_bf16_wire(out1["hidden_states"])))
    cont = runner.forward(qck.q35_req(toks[16:20], [16], [0, 4], [[1, 2, 3]], MODE_PREFILL, **{INPUT_Q_LENS: [4], INPUT_CACHE_BLOCK_TABLES: {"full": [[1, 2, 3]], "linear": [[1, 2, 3]]}, "request_ids": [302]}))
    full = runner.forward(qck.q35_req(toks[:20], [0], [0, 20], [[4, 5, 6]], MODE_PREFILL, **{INPUT_Q_LENS: [20], "request_ids": [303]}))
    assert cos_sim(decode_bf16_wire(cont["hidden_states"]), decode_bf16_wire(full["hidden_states"])[16:20]) >= 0.9999


def test_slo_p0d_mtp_prewarm_and_last_only_and_smax_and_sampling_key(tmp_path) -> None:
    """P0-D prewarm 0-miss (bp=4,8,16,32; accept=1..3; num_tokens=1/4) + last_only_rows + s_max + sampling _sharding_key."""
    import jax, jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    require_jax(2)
    assert q35.resolve_qwen35_s_max({"pd_role": "prefill"}) == 1 and q35.resolve_qwen35_s_max({"pd_role": "prefill", "max_context_batch_size": 8}) == 8
    with patch.dict(os.environ, {"RTP_LLM_TPU_PREFILL_S_MAX": "16"}):
        assert q35.resolve_qwen35_s_max({"pd_role": "prefill"}) == 16 and q35.resolve_qwen35_s_max({"pd_role": "prefill", "max_context_batch_size": 1}) == 16
    ckpt = qck.write_q35_ckpt(str(tmp_path / "slo_p0d"), _slo_cfg(num_layers=2, mtp_layers=1), shards=1)
    cfg = q35.Qwen35Config.from_dir(ckpt)
    prop = smtp_mod.load_spmd_mtp_proposer(cfg, ckpt, None, num_pages=16, page_tokens=8, devices=jax.devices()[:1])
    prop.prewarm(batch_buckets=(4, 8, 16, 32), num_tokens=4, src_row_buckets=(4, 8, 16, 32))
    mod_sampling.reset_sampling_compile_cache()
    mesh = rt_mesh.build_stage_mesh(jax.devices()[:2], (2, 1), ("dp", "tp"), pp_size=1, pp_rank=0, ring_order=False)
    sh1, sh2, rep_sh = NamedSharding(mesh, P("dp")), NamedSharding(mesh, P("dp")), NamedSharding(mesh, P())
    assert id(sh1) != id(sh2)
    h_dev, w_dev = jax.device_put(np.ones((4, cfg.hidden_size), dtype=np.float32), sh1), jax.device_put(np.ones((cfg.vocab_size, cfg.hidden_size), dtype=np.float32), rep_sh)
    _ = mod_sampling.compiled_greedy_sample_chunked(h_dev, w_dev, out_sharding=sh1)
    _ = mod_sampling.compiled_sample_tokens(h_dev, w_dev, temperature=0.8, top_k=4, top_p=0.9, out_sharding=sh1)
    _ = mod_sampling.compiled_lm_head_logits(h_dev, w_dev, out_sharding=sh1)
    n_sc = len(mod_sampling._COMPILED_CACHE)
    with ZeroRecompileGuard(jax, strict=True, label="p0d_and_sampling") as guard:
        _ = mod_sampling.compiled_greedy_sample_chunked(h_dev, w_dev, out_sharding=sh2), mod_sampling.compiled_sample_tokens(h_dev, w_dev, temperature=0.8, top_k=4, top_p=0.9, out_sharding=sh2), mod_sampling.compiled_lm_head_logits(h_dev, w_dev, out_sharding=sh2)
        assert len(mod_sampling._COMPILED_CACHE) == n_sc
        for bp in (4, 8, 16, 32):
            _ = prop.propose([1] * bp, mod_mtp.DraftKVState([[0]] * bp, [0] * bp, jax.device_put(jnp.zeros((bp, cfg.hidden_size), dtype=jnp.bfloat16), jax.devices()[0])), 1)
            for acc in (1, 2, 3): _ = prop.commit_and_propose([[1] * acc for _ in range(bp)], jax.device_put(jnp.zeros((bp * acc, cfg.hidden_size), dtype=jnp.bfloat16), jax.devices()[0]), [[0]] * bp, [0] * bp, 1, defer_ids=True)
    assert guard.report.passed and not guard.report.compile_events
    wire = mod_mtp.mtp_hidden_to_wire(np.ones((4, cfg.hidden_size), dtype=np.float32))
    out_last = mod_mtp.mtp_commit_from_payload(prop, {MTP_INPUT_ACCEPTED_TOKENS: [[1, 2, 3, 4]], MTP_INPUT_PAIRED_HIDDENS: wire, MTP_INPUT_DRAFT_BLOCK_TABLES: [[0]], MTP_INPUT_DRAFT_KV_LENS: [0], "last_only_rows": True})
    assert out_last["last_only_rows_used"] is True and out_last["wire_hiddens_skipped"] is True and "hiddens" not in out_last


def test_slo_concurrent_kv_io_exec_decode_race_and_wire_contracts(tmp_path) -> None:
    """Verify _kv_pool_lock race safety, vectorized read_linear_wire_bytes parity, and TpuProxyModel last_only w/ lm_head."""
    require_jax(4)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "slo_conc"), _slo_cfg(num_layers=2), shards=1)
    runner = q35.Qwen35Runner(_rcfg(ckpt, pd_role="decode", decode_parallel_mode="dp_ep", dp_size=2, ep_size=2, decode_buckets=[2, 4], prefill_token_buckets=[16], allow_unseen_decode_state=True))
    runner.init()
    assert runner.supports_concurrent_kv_io and runner.forwards_wait_for_completion and runner.handles_wait_for_completion
    runner.forward(qck.q35_req([5, 6], [0, 0], [0, 1, 2], [[1], [2]], MODE_DECODE, **{INPUT_Q_LENS: [1, 1], "request_ids": [1, 2]}))
    sample_raw, (_, _, sdt, cdt), cyc = runner.kv_read([1], [1], tag="full"), runner._linear_geom(), runner._gdn_state_cycle()
    st1 = cyc._states[rt_meta.rid_key(1)]
    cyc._blk_to_key[1] = rt_meta.rid_key(1)
    lin_raw = runner.kv_read([1], [0], tag="linear")
    cyc._blk_to_key.pop(1, None)
    assert lin_raw == rt_pd.pack_linear_block(np.asarray(st1.recurrent[0])[0].swapaxes(-1, -2), np.asarray(st1.conv[0])[0].T, ssm_dtype=sdt, conv_dtype=cdt)
    errs, stop = [], threading.Event()

    def _io_worker(blk: int) -> None:
        try:
            for _ in range(12):
                if stop.is_set(): break
                runner.kv_write([blk], [1], sample_raw, tag="full", wait_for_completion=True)
                assert len(runner.kv_read([blk], [1], tag="full")) == len(sample_raw)
        except BaseException as exc:  # noqa: BLE001
            (errs.append(exc), stop.set())

    ts = [threading.Thread(target=_io_worker, args=(3 + i,)) for i in range(4)]
    for t in ts: t.start()
    for step in range(1, 10): runner.forward(qck.q35_req([7 + step, 8 + step], [step, step], [0, 1, 2], [[1], [2]], MODE_DECODE, **{INPUT_Q_LENS: [1, 1], "request_ids": [1, 2]}))
    for t in ts: t.join(15.0)
    assert not errs, f"concurrent KV IO vs exec_decode failed: {errs!r}"
    if importlib.util.find_spec("torch") is not None:
        import pathlib, sys, torch
        eng_t = str(pathlib.Path(__file__).resolve().parents[1] / "engine")
        if eng_t not in sys.path: sys.path.insert(0, eng_t)
        from _ast_util import load_torch_proxy_class
        px_cls, kv_sync = load_torch_proxy_class(), sys.modules["rtp_llm.tpu.engine.proxy.kv_sync"]
        assert kv_sync._stream_count() == 4
        pages, rpc_calls = 4, []
        _cli = SimpleNamespace(send_request=lambda m, p, timeout=None: (rpc_calls.append((m, list(p["layers"]), p.get("wait_for_completion"))), {"written": len(p["payload"]), **({"completed": True} if p.get("wait_for_completion") else {})})[1])
        hc_pools = {"full": torch.zeros(pages, 2, 2, 4, 128, dtype=torch.bfloat16), "linear": torch.zeros(pages, 16, dtype=torch.uint8)}
        grps41 = [[SimpleNamespace(tag="full", kv_cache_base=hc_pools["full"], kv_scale_base=None)] for _ in range(10)] + [[SimpleNamespace(tag="linear", kv_cache_base=hc_pools["linear"], kv_scale_base=None)] for _ in range(31)]
        hc41 = SimpleNamespace(layer_count=41, get_layer_cache_groups=lambda l: grps41[l], get_seq_size_per_block=lambda _t="": 4)
        br = kv_sync.NativePdBridge(("127.0.0.1", 1), client=_cli)
        pcfg = SimpleNamespace(tp_size=1, dp_size=1, ep_size=1, pp_size=1, world_size=1, world_rank=0, local_rank=0, local_world_size=1, tp_rank=0, dp_rank=0, pp_rank=0, prefill_cp_config=None, role_type="DECODE")
        kcfg = SimpleNamespace(reuse_cache=False, enable_memory_cache=False, enable_disk_cache=False, enable_remote_cache=False)
        br.configure(SimpleNamespace(kv_cache_config=kcfg, parallelism_config=pcfg, py_model=SimpleNamespace(supports_pd_prefix_cache=True)), "DECODE")
        br.import_loaded(hc41, 1, {"full": [1], "linear": [1]}, 10000, tags=("full", "linear"))
        assert len(rpc_calls) <= 3 and sum(bool(w) for _, _, w in rpc_calls) == 1 and rpc_calls[-1][2] is True
        px, seen_pl = px_cls.__new__(px_cls), []
        px._kv_cache_tag, px._page_size, px._max_prefill_tokens, px._capture_aux_hidden, px.is_draft_model = "full", 4, None, False, False
        px._tp_size, px._world_size, px._forward_transport, px._native_pd_bridge = 1, 1, px_cls.TRANSPORT_ASYNC_CONSUMER, None
        px.supports_pd_prefix_cache, px.supports_device_lm_head, px.supports_device_sampling, px._extra_payload_inputs = True, True, True, (lambda *_a: None)
        px._async_forward = SimpleNamespace(forward=lambda pl: (seen_pl.append(dict(pl)), {OUTPUT_SAMPLED_TOKENS: (np.array([1], np.int32).tobytes(), "int32", [1]), "wire_hidden_skipped": True})[1])
        attn = SimpleNamespace(is_prefill=True, is_target_verify=False, input_lengths=torch.tensor([4]), prefix_lengths=torch.tensor([0]), sequence_lengths=torch.tensor([]), kv_cache_kernel_block_id=torch.tensor([[1]]), request_id=None, cache_store_inputs=None)
        _ = px.forward(SimpleNamespace(input_ids=torch.tensor([1, 2, 3, 4]), combo_position_ids=None, attention_inputs=attn, multimodal_inputs=None, input_hiddens=None, embedding_inputs=None, compute_lm_head=True, return_sampled_tokens=True, capture_hidden_states=False, need_all_hidden_states=False, need_all_logits=False))
        assert seen_pl[0][INPUT_LAST_TOKEN_ONLY] is True and seen_pl[0][INPUT_SKIP_WIRE_HIDDEN] is True


def test_slo_8dev_replicated_hidden_align_and_lm_head_prewarm(tmp_path) -> None:
    """8-device replicated out.hidden + single-device [0] _dec_lm_vh: PREFILL/DECODE lm_head + prewarm + kv_wait_ready."""
    import jax, jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    require_jax(8)
    mod_sampling.reset_sampling_compile_cache()
    ckpt = qck.write_q35_ckpt(str(tmp_path / "slo_8dev"), _slo_cfg(num_layers=2), shards=1)
    runner = q35.Qwen35Runner(_rcfg(ckpt, pd_role="prefill", prefill_parallel_mode="cp_ep", cp_size=4, ep_size=2, prefill_token_buckets=[16], decode_buckets=[1, 4], reuse_cache=True))
    runner.init()
    assert runner.handles_wait_for_completion is True and type(runner).kv_wait_ready is not worker_server.RunnerBase.kv_wait_ready and len(tuple(runner._dec_lm_vh.devices())) == 1
    assert runner.kv_wait_ready([1], tag="full") is None and runner.kv_wait_ready(tag="linear") is None
    worker_server_helpers._sync_kv_write_completion(runner, [1], "full")
    n_sc_init = len(mod_sampling._COMPILED_CACHE)
    assert any(k[0] == "lm_head_logits" and k[1] == 1 for k in mod_sampling._COMPILED_CACHE)
    with ZeroRecompileGuard(jax, layer_exec=runner._executor._layer_exec, strict=True, label="pre_lm_zero") as guard:
        pre_out = runner.forward(qck.q35_req([1, 2, 3, 4], [0], [0, 4], [[1]], MODE_PREFILL, **{INPUT_Q_LENS: [4], INPUT_COMPUTE_LM_HEAD: True, INPUT_LAST_TOKEN_ONLY: True, "request_ids": [901]}))
    assert guard.report.passed and not guard.report.compile_events and OUTPUT_LOGITS in pre_out and len(mod_sampling._COMPILED_CACHE) == n_sc_init
    mesh = rt_mesh.build_stage_mesh(jax.devices()[:8], (2, 4), ("dp", "tp"), pp_size=1, pp_rank=0, ring_order=False)
    rep8, hid_dim = NamedSharding(mesh, P(None, None)), int(runner._dec_lm_vh.shape[1])
    hid_np, lm_np = np.linspace(-0.4, 0.5, 4 * hid_dim, dtype=np.float32).reshape(4, hid_dim), np.asarray(jax.device_get(runner._dec_lm_vh), dtype=np.float32)
    _mk_out = lambda arr_np, *, last_only, tot, pre_b=None: (lambda h8: batching_mod.SpmdForwardOutput(h8, pools_mod.GdnStackStates.fresh(1, runner._executor._p_gdn), None, None, h8, pre_b, 1, tot, None, last_only))(jax.device_put(jnp.asarray(arr_np, dtype=jnp.bfloat16), rep8))
    with patch.object(runner, "_run_executor", return_value=_mk_out(hid_np[:1], last_only=True, tot=4, pre_b=jax.device_put(jnp.zeros((1, hid_dim), jnp.bfloat16), rep8))):
        fut_p1, _, meta_p1 = q35.dispatch_qwen35_step(runner, qck.q35_req([1, 2, 3, 4], [0], [0, 4], [[1]], MODE_PREFILL, **{INPUT_COMPUTE_LM_HEAD: True, INPUT_LAST_TOKEN_ONLY: True, INPUT_CAPTURE_AUX_HIDDEN: True, INPUT_CACHE_DEVICE_HIDDEN: True, "request_ids": [902]}), all_decode=False)
    assert type(fut_p1) is rt_rb.SampledOutputFuture
    mat_p1 = runner.forward_materialize(fut_p1, meta_p1)
    assert np.allclose(np.frombuffer(mat_p1[OUTPUT_LOGITS][0], np.float32).reshape(tuple(mat_p1[OUTPUT_LOGITS][2])), hid_np[:1] @ lm_np.T, atol=2e-2, rtol=2e-2)
    with patch.object(runner, "_run_executor", return_value=_mk_out(hid_np, last_only=False, tot=4)):
        fut_p2, _, meta_p2 = q35.dispatch_qwen35_step(runner, qck.q35_req([1, 2, 3, 4], [0], [0, 4], [[1]], MODE_PREFILL, **{INPUT_COMPUTE_LM_HEAD: True, "request_ids": [903]}), all_decode=False)
    mat_p2 = runner.forward_materialize(fut_p2, meta_p2)
    assert np.allclose(np.frombuffer(mat_p2[OUTPUT_LOGITS][0], np.float32).reshape(tuple(mat_p2[OUTPUT_LOGITS][2])), hid_np[3:4] @ lm_np.T, atol=2e-2, rtol=2e-2) and len(mod_sampling._COMPILED_CACHE) == n_sc_init
    mod_sampling.reset_sampling_compile_cache()
    r_dec = q35.Qwen35Runner(_rcfg(ckpt, pd_role="decode", decode_parallel_mode="dp_ep", dp_size=2, ep_size=2, decode_buckets=[2, 4], prefill_token_buckets=[16], allow_unseen_decode_state=True))
    r_dec.init()
    n_dec_init, lm_dec_np = len(mod_sampling._COMPILED_CACHE), np.asarray(jax.device_get(r_dec._dec_lm_vh), dtype=np.float32)
    assert any(k[0] == "lm_head_logits" and k[1] == 2 for k in mod_sampling._COMPILED_CACHE)
    with patch.object(r_dec, "_run_executor", return_value=_mk_out(hid_np[:1], last_only=False, tot=1)):
        fut_d, _, meta_d = q35.dispatch_qwen35_step(r_dec, qck.q35_req([5], [4], [0, 1], [[1]], MODE_DECODE, **{INPUT_RETURN_SAMPLED_TOKENS: True, "request_ids": [904]}), all_decode=True)
    mat_d = r_dec.forward_materialize(fut_d, meta_d)
    assert int(np.frombuffer(mat_d[OUTPUT_SAMPLED_TOKENS][0], np.int32).reshape(tuple(mat_d[OUTPUT_SAMPLED_TOKENS][2]))[0]) == int(np.argmax(hid_np[:1] @ lm_dec_np.T, axis=-1)[0]) and len(mod_sampling._COMPILED_CACHE) == n_dec_init


def test_slo_zero_hlo_bucketed_sampling_gather_pd_wire_migrate_defer_and_preshard(tmp_path) -> None:
    """Zero-HLO unbucketed rows (sampling, gather_rows, pd_wire RW, migrate cap=32/64/128, defer_ids, pre-sharded tp_ax)."""
    import jax, jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    require_jax(8)
    mod_sampling.reset_sampling_compile_cache()
    mesh = rt_mesh.build_stage_mesh(jax.devices()[:8], (2, 4), ("dp", "tp"), pp_size=1, pp_rank=0, ring_order=False)
    rep_sh, d0 = NamedSharding(mesh, P()), jax.devices()[0]
    bks = (1, 2, 4, 8, 16, 32)
    h_w = jax.device_put(jnp.asarray(np.linspace(-0.3, 0.4, 24 * 16, np.float32).reshape(24, 16), jnp.bfloat16), d0)
    for b in bks:
        dh = jax.device_put(jnp.zeros((b, 16), jnp.bfloat16), d0)
        _ = mod_sampling.compiled_greedy_sample_chunked(dh, h_w, buckets=bks, out_sharding=d0.sharding if "sharding" in dir(d0) else None, return_bucketed=True)
        _ = mod_sampling.compiled_lm_head_logits(dh, h_w, buckets=bks, return_bucketed=True)
    hid_64 = jax.device_put(jnp.asarray(np.arange(64 * 16, dtype=np.float32).reshape(64, 16) * 0.01, jnp.bfloat16), d0)
    for b in (1, 2, 4, 8, 16):
        _ = mod_sampling.compiled_gather_rows_bucketed(hid_64, np.zeros((b,), np.int32), buckets=bks)
    kv_arr = jax.device_put(jnp.zeros((128, 4, 8), jnp.bfloat16), NamedSharding(mesh, P("dp", None, "tp")))
    kv_arr = rt_pd.prewarm_device_blocks_write(kv_arr, buckets=(1, 4, 16, 64))
    in_b_map = {b: jax.device_put(jnp.ones((b, 16), jnp.bfloat16), d0) for b in bks}
    n_sc, n_aux = len(mod_sampling._COMPILED_CACHE), len(mod_sampling._AUX_JIT_CACHE)

    with ZeroRecompileGuard(jax, strict=True, label="zero_hlo_all") as guard:
        for n in (1, 3, 6, 9, 13, 15, 17):
            in_b = in_b_map[mod_sampling._pick_bucket(n, bks)]
            sm_b, lg_b = mod_sampling.compiled_greedy_sample_chunked(in_b, h_w, buckets=bks, return_bucketed=True), mod_sampling.compiled_lm_head_logits(in_b, h_w, buckets=bks, return_bucketed=True)
            ext = rt_rb.SampledOutputFuture(in_b, logits=lg_b, sampled_tokens=sm_b, logits_rows=n, sampled_rows=n).extra_keys()
            assert ext[OUTPUT_SAMPLED_TOKENS][2] == [n] and ext[OUTPUT_LOGITS][2] == [n, 24]
            if n <= 15:
                idx = [i * 4 + 3 for i in range(n)]
                g_b = mod_sampling.compiled_gather_rows_bucketed(hid_64, idx, buckets=bks)
                assert g_b.shape == (mod_sampling._pick_bucket(n, bks), 16) and np.allclose(np.asarray(jax.device_get(g_b))[:n], np.asarray(jax.device_get(hid_64))[idx], atol=1e-2)
        for nb in (3, 17, 31, 45):
            ix, raw = np.arange(nb, dtype=np.int32), (np.arange(nb * 4 * 8, dtype=np.uint16).reshape(nb, 4, 8) + 16256 + nb).tobytes()
            kv_arr = rt_pd.write_device_blocks(kv_arr, ix, raw, (4, 8))
            assert rt_pd.read_device_blocks(kv_arr, ix) == raw
    assert guard.report.passed and not guard.report.compile_events and len(mod_sampling._COMPILED_CACHE) == n_sc and len(mod_sampling._AUX_JIT_CACHE) == n_aux
    # migrate_kv_slots cap=32/64/128 zero-compile + defer_ids=True bucketed + SpecRoundFuture host slice
    pool_m = pools_mod.SpmdKvPool([jax.device_put(jnp.zeros((256, 2, 4, 2, 128), jnp.bfloat16), NamedSharding(mesh, P("dp", None, "tp")))], num_blocks=256, pages_per_rank=128, page_tokens=2, kv_shards=2, tp_size=4, layer_indices=(1,), layout="page_sharded", prefill_mesh=mesh, decode_mesh=mesh, prefill_spec=P("dp", None, "tp"), decode_spec=P("dp", None, "tp"), local_shape=(128, 2, 1, 2, 128), num_kv_heads=4)
    batching_mod.prewarm_kv_migrate(pool_m)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "slo_zh"), _slo_cfg(num_layers=2, mtp_layers=1), shards=1)
    cfg = q35.Qwen35Config.from_dir(ckpt)
    prop = smtp_mod.load_spmd_mtp_proposer(cfg, ckpt, None, num_pages=64, page_tokens=8, devices=[d0])
    prop.prewarm(batch_buckets=(4, 8, 16), num_tokens=4, src_row_buckets=(4, 8, 16))
    assert rt_pd.sharding_mesh(prop.pool.kv_pages.sharding) is None
    kvw_mod.prewarm_full_kv_wire(None, draft_pool=prop.pool)
    ph_bkt, n_pj = {bp: jax.device_put(jnp.zeros((bp, cfg.hidden_size), jnp.bfloat16), d0) for bp in (4, 8, 16)}, len(prop._step_jits)
    with ZeroRecompileGuard(jax, strict=True, label="mig_and_defer") as g2:
        for nm in (17, 33, 65): batching_mod.migrate_kv_slots(pool_m, [(0, i, 1, i) for i in range(nm)])
        for nb in (1, 3, 15, 45):
            ix_d = np.arange(nb, dtype=np.int32)
            raw_d = (np.arange(nb * int(np.prod(prop.pool.kv_pages.shape[1:])), dtype=np.uint16).reshape(nb, *prop.pool.kv_pages.shape[1:]) % 0x3F00 + 0x3F80).tobytes()
            prop.pool.kv_pages = rt_pd.write_device_blocks(prop.pool.kv_pages, ix_d, raw_d)
            assert rt_pd.read_device_blocks(prop.pool.kv_pages, ix_d) == raw_d
        for nb in (1, 3, 6, 15):
            bp = 4 if nb <= 4 else (8 if nb <= 8 else 16)
            res = prop.commit_and_propose([[1]] * nb, mod_mtp.DevicePairedHiddens(ph_bkt[bp], list(range(nb))), [[0]] * nb, [0] * nb, 4, defer_ids=True)
            assert int(res.draft_ids_device.shape[0]) == bp and len(rt_asp.SpecRoundFuture(draft_ids_device=res.draft_ids_device, kv_lens_after=res.kv_lens_after, batch=nb).materialize()["draft_tokens"]) == nb
    assert g2.report.passed and not g2.report.compile_events and len(prop._step_jits) == n_pj
    g_pool = pools_mod.build_spmd_gdn_pool(cfg, 1, 8, 4, mesh, jax, jnp, dp_ax="dp")
    seen_sh, orig_pr = [], pools_mod._place_rep
    with patch.object(pools_mod, "_place_rep", side_effect=lambda jx, a, sh, **kw: (seen_sh.append(sh.spec if sh is not None and "spec" in dir(sh) else sh), orig_pr(jx, a, sh, **kw))[1]):
        _ = pools_mod.scatter_gdn_pool_host(g_pool, [0], [None], cfg, mesh, jax, jnp, bucket_k=1)
    assert P(None, None, "tp", None) in seen_sh and P(None, None, "tp", None, None) in seen_sh
    seen_full_sh, orig_pt = [], rt_mesh.put_to_target
    with patch.object(rt_mesh, "put_to_target", side_effect=lambda jx, ha, tg, **kw: (seen_full_sh.append(tg.spec if tg is not None and "spec" in dir(tg) else tg), orig_pt(jx, ha, tg, **kw))[1]):
        _ = kvw_mod.spmd_write_full_layers(pool_m, None, [0], [0], np.zeros((1, 2, 4, 2, 128), np.uint16).tobytes(), wait_for_completion=True)
    assert P(None, None, "tp") in seen_full_sh


def test_slo_r5_linear_wire_shard_map_meshes_and_lock_release(tmp_path) -> None:
    """R5: single-buf read_linear_wire_bytes parity, shard_map zero-all-to-all (dp=1/8), _gdn_pool_lock release."""
    import jax, jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    require_jax(8)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "slo_r5"), _slo_cfg(num_layers=2, linear_num_key_heads=8, linear_num_value_heads=16, num_attention_heads=16, num_key_value_heads=8), shards=1)
    cfg = q35.Qwen35Config.from_dir(ckpt)
    assert pools_mod.resolve_gdn_admit_buckets((8, 16, 32, 64), 8) == (1, 2, 4, 8, 16, 32, 64) and kvw_mod._WIRE_BUCKETS[-1] == 512 and kvw_mod.wire_bucket_cap(300) == 512
    rng, runner = np.random.default_rng(7), q35.Qwen35Runner(_rcfg(ckpt, pd_role="decode", decode_parallel_mode="dp_ep", dp_size=8, ep_size=8, decode_buckets=[8, 16], prefill_token_buckets=[16], allow_unseen_decode_state=True))
    runner.init()
    cyc, lays = runner._gdn_state_cycle(), tuple(runner._executor.stage_gdn_layers)
    cdim, km1, nv, dk, dv = cfg.gdn_conv_dim, max(0, cfg.linear_conv_kernel_dim - 1), cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
    for b in (2, 5):
        for l in lays: cyc._staged_linear[(b, l)] = (rng.standard_normal((nv, dk, dv)).astype(np.float32), rng.standard_normal((cdim, km1)).astype(np.float32))
    raw_f32 = b""
    for sdt, cdt in (("float32", "bfloat16"), ("bfloat16", "bfloat16")):
        raw = kvw_mod.read_linear_wire_bytes(cfg, lays, sdt, cdt, cyc, runner._executor._gdn_pool_lock, [2, 5], lays, 0, 1, "decode")
        assert raw == b"".join(rt_pd.pack_linear_block(cyc._staged_linear[(b, l)][0].swapaxes(-1, -2), cyc._staged_linear[(b, l)][1].T, ssm_dtype=sdt, conv_dtype=cdt) for l in lays for b in (2, 5))
        if sdt == "float32": raw_f32 = raw
    lock_held_in_unpack, orig_unpack = [], rt_pd.unpack_linear_block
    with patch.object(rt_pd, "unpack_linear_block", side_effect=lambda *a, **kw: (lock_held_in_unpack.append(runner._executor._gdn_pool_lock._is_owned()), orig_unpack(*a, **kw))[1]):
        assert runner.kv_write([6, 7], list(lays), raw_f32, tag="linear") == len(raw_f32) and lock_held_in_unpack == [False, False]
    for dp_s, tp_s, d_ax, p_sp in ((8, 1, "dp", P("dp")), (1, 8, None, P(None, None, "tp")), (2, 4, "dp", P("dp", None, "tp"))):
        mesh = rt_mesh.build_stage_mesh(jax.devices()[:8], (dp_s, tp_s), ("dp", "tp"), pp_size=1, pp_rank=0, ring_order=False)
        gp = pools_mod.prewarm_gdn_pool_helpers(pools_mod.build_spmd_gdn_pool(cfg, 1, 16, tp_s, mesh, jax, jnp, dp_ax=d_ax), (1, 2, 4), (), cfg, tp_s, mesh, jax, jnp, block=True)
        h_g = 2 * cfg.num_key_value_heads
        kvp = pools_mod.SpmdKvPool([rt_mesh.shard_array(jnp.zeros((16, 4, h_g // 2, 2, 128), jnp.bfloat16), mesh, tuple(p_sp))], num_blocks=16, pages_per_rank=16 // dp_s, page_tokens=4, kv_shards=dp_s, tp_size=tp_s, layer_indices=(1,), layout="page_sharded" if dp_s > 1 else "head_sharded", prefill_mesh=mesh, decode_mesh=mesh, prefill_spec=p_sp, decode_spec=p_sp, local_shape=(16 // dp_s, 4, (h_g // 2) // tp_s, 2, 128), num_kv_heads=cfg.num_key_value_heads)
        kvw_mod.prewarm_full_kv_wire(kvp, buckets=(1, 4))
        om = batching_mod.RequestOwnerMap(dp_s, 16 // dp_s, allow_lru_evict=False)
        rows = [pools_mod.GdnStackStates(1, 1, [rng.standard_normal((1, cdim, km1)).astype(np.float32)], [rng.standard_normal((1, nv, dk, dv)).astype(np.float32)]) for _ in range(2)]
        slots, kv_pl = ([0, (16 // dp_s) + 1] if dp_s > 1 else [0, 5]), (np.arange(2 * 4 * h_g * 128, dtype=np.uint16).reshape(2, 4, h_g // 2, 2, 128) % 0x3F00 + 0x3F80).tobytes()
        with ZeroRecompileGuard(jax, strict=True, label=f"r5_{dp_s}_{tp_s}") as gr:
            gp = pools_mod.scatter_gdn_pool_host(gp, slots, rows, cfg, mesh, jax, jnp, bucket_k=2)
            assert kvw_mod.spmd_write_full_layers(kvp, om, [1, 2], [0], kv_pl, wait_for_completion=True) == len(kv_pl)
            c_got, r_got = pools_mod.read_gdn_pool_slots_host(gp, slots, mesh, jax, jnp)
            assert pools_mod.read_gdn_pool_slots_host(gp, slots[:1], mesh, jax, jnp)[0].shape[0] == 1 and pools_mod.read_gdn_pool_slots_host(gp, [0, 1, 2], mesh, jax, jnp)[0].shape[0] == 3
        assert gr.report.passed and not gr.report.compile_events and kvw_mod.spmd_read_full_layers(kvp, om, [1, 2], [0]) == kv_pl
        for idx_s, row in enumerate(rows):
            for a, b in ((c_got[idx_s, 0], row.conv[0][0]), (r_got[idx_s, 0], row.recurrent[0][0])): np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
        if dp_s == 8:
            om_l2 = batching_mod.RequestOwnerMap(8, 2, allow_lru_evict=False)
            om_l2.pack_dp_batch([("blk", 1001)], [1], [2], [[1, 2]], None, None, 8, 2, kv_pool=kvp, owners=[2])
            om_l2.local_page(5, 5, protected=(5,))
            assert om_l2.preferred_rank_for([1, 5]) == 5
            om_l2.pack_dp_batch([("blk", 1002), ("blk", 1003)], [9, 11], [10, 12], [[1, 5], [6]], None, None, 8, 2, kv_pool=kvp, owners=[2, 0])
            assert sum(len(om_l2._h2l[r]) for r in range(8)) == 4 and {1, 5}.issubset(om_l2._h2l[2]) and 6 in om_l2._h2l[0] and 2 in {b for r in range(8) for b in om_l2._h2l[r]}
            om_rb = batching_mod.RequestOwnerMap(4, 2, allow_lru_evict=False)
            for r_i, b_i in ((0, 10), (0, 11), (1, 12), (2, 13), (2, 14), (3, 15)): om_rb.local_page(r_i, b_i)
            assert batching_mod.rebalance_rank_slots(kvp, om_rb, 0, 1, {10}, reserved_by_rank={1: {20}, 3: {15}}) == 1
            assert 11 in om_rb._h2l[3] and 11 not in om_rb._h2l[1] and 11 not in om_rb._h2l[0]
        fn_a = pools_mod._cached_admit_host_fn(jax, jnp, 1, 2, gp.conv[0].sharding, gp.rec[0].sharding)
        sh_rep, sh_cs, sh_rs = pools_mod._host_admit_shardings(mesh, gp.conv[0].sharding, gp.rec[0].sharding)
        assert "all-to-all" not in fn_a.lower(gp.conv, gp.rec, jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh_rep), jax.ShapeDtypeStruct((2, 1, cdim, km1), jnp.float32, sharding=sh_cs), jax.ShapeDtypeStruct((2, 1, nv, dk, dv), jnp.float32, sharding=sh_rs)).compile().as_text()


def test_slo_r6_draft_kv_pages_lock_unification_and_concurrent_donation_race(tmp_path) -> None:
    """R6: unified _draft_pool_lock vs donate_argnums=(0,) write_device_blocks + commit_and_propose/commit/propose."""
    import jax, jax.numpy as jnp

    require_jax(2)
    ckpt = qck.write_q35_ckpt(str(tmp_path / "slo_r6"), _slo_cfg(num_layers=2, mtp_layers=1), shards=1)
    runner = q35.Qwen35Runner({"model_path": ckpt, "pools": qck.q35_pools(mtp=16, num_blocks=32, page_size=8, slots=16), "pd_role": "decode", "decode_parallel_mode": "single", "decode_buckets": [1, 4], "prefill_token_buckets": [16], "allow_unseen_decode_state": True, "mtp_num_blocks": 16, "gen_num_per_cycle": 5, "warmup_capture_aux": True})
    runner.init()
    prop = runner._mtp_proposer
    assert prop is not None and prop._pool_lock is runner._draft_pool_lock and runner._draft_lock() is runner._draft_pool_lock and prop._primary_dev_cached is not None and len(prop._kv_ref_devs) == 1
    standalone = smtp_mod.load_spmd_mtp_proposer(q35.Qwen35Config.from_dir(ckpt), ckpt, None, num_pages=8, page_tokens=8, devices=jax.devices()[:1])
    assert standalone._pool_lock is not None and standalone._primary_dev_cached is not None
    d0, hid = prop._primary_dev_cached, runner.qwen35_config.hidden_size
    ph1 = jax.device_put(jnp.asarray(np.linspace(-0.2, 0.2, hid, np.float32).reshape(1, hid), jnp.bfloat16), d0)
    sh1 = jax.device_put(jnp.asarray(np.linspace(0.1, 0.3, hid, np.float32).reshape(1, hid), jnp.bfloat16), d0)
    prop.commit_and_propose([[3]], mod_mtp.DevicePairedHiddens(ph1, [0]), [[0]], [0], 2, defer_ids=False)
    ref_c = prop.commit([[4]], mod_mtp.DevicePairedHiddens(ph1, [0]), [[1]], [0])
    ref_p = prop.propose([4], mod_mtp.DraftKVState([[2]], [0], sh1), 2)
    ref_cp = prop.commit_and_propose([[5]], mod_mtp.DevicePairedHiddens(ph1, [0]), [[3]], [0], 2, defer_ids=False)
    blk_shp = tuple(int(d) for d in prop.pool.kv_pages.shape[1:])
    raw_w = {b: (np.arange(int(np.prod(blk_shp)), dtype=np.uint16).reshape(blk_shp) % 0x3F00 + 0x3F80 + b).tobytes() for b in (4, 5)}
    grp = runner.kv_layers("draft_kv")[0]
    assert type(grp) is not type(prop.pool.kv_pages) and runner.kv_write([4], [0], raw_w[4], tag="draft_kv", wait_for_completion=True) == len(raw_w[4])
    grp.block_until_ready()
    errs, bar = [], threading.Barrier(4)

    def _writer(blk: int) -> None:
        try:
            bar.wait(10.0)
            for it in range(16):
                if it % 2 == 0:
                    assert runner.kv_write([blk], [0], raw_w[blk], tag="draft_kv", wait_for_completion=True) == len(raw_w[blk])
                else:
                    with prop._pool_lock: prop.pool.kv_pages = rt_pd.write_device_blocks(prop.pool.kv_pages, np.asarray([blk], np.int32), raw_w[blk])
        except BaseException as exc: errs.append(exc)  # noqa: BLE001

    def _proposer(mode: str) -> None:
        try:
            bar.wait(10.0)
            for _ in range(12):
                if mode == "cp":
                    out = prop.commit_and_propose([[5]], mod_mtp.DevicePairedHiddens(ph1, [0]), [[3]], [0], 2, defer_ids=False)
                    assert out.first_proposal == ref_cp.first_proposal and np.asarray(jax.device_get(out.draft_tokens)).tolist() == np.asarray(jax.device_get(ref_cp.draft_tokens)).tolist()
                else:
                    c_out, p_out = prop.commit([[4]], mod_mtp.DevicePairedHiddens(ph1, [0]), [[1]], [0]), prop.propose([4], mod_mtp.DraftKVState([[2]], [0], sh1), 2)
                    assert c_out.first_proposal == ref_c.first_proposal and np.asarray(jax.device_get(p_out.draft_tokens)).tolist() == np.asarray(jax.device_get(ref_p.draft_tokens)).tolist()
                runner.kv_layers("draft_kv")[0].block_until_ready()
        except BaseException as exc: errs.append(exc)  # noqa: BLE001

    ts = [threading.Thread(target=_writer, args=(4,)), threading.Thread(target=_writer, args=(5,)), threading.Thread(target=_proposer, args=("cp",)), threading.Thread(target=_proposer, args=("c_p",))]
    for t in ts: t.start()
    for t in ts: t.join(30.0)
    assert not errs, f"concurrent draft_pool.kv_pages donation race failed: {errs!r}"
    assert runner.kv_read([4], [0], tag="draft_kv") == raw_w[4] and runner.kv_read([5], [0], tag="draft_kv") == raw_w[5]
