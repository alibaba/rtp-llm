# -*- coding: utf-8 -*-
"""Two-process gloo regression for TPU proxy TP broadcast error consensus and aux_hidden_states."""

import datetime
import multiprocessing
from types import SimpleNamespace

import pytest

from _ast_util import load_proxy_class
from _fakes import FakeOutputs, bf16_wire
from rtp_llm.tpu.protocol import TensorPayload, WorkerRemoteError, WorkerRequestError


def _rank_worker(rank: int, rendezvous: str, mode: str, arg, results) -> None:
    import torch
    import torch.distributed as dist
    from rtp_llm.tpu.engine.proxy.kv_sync import NativePdBridge

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=datetime.timedelta(seconds=15))
    try:
        cls = load_proxy_class(extra_ns={"torch": torch, "TensorPayload": TensorPayload, "NativePdBridge": NativePdBridge, "PyModelOutputs": FakeOutputs})
        proxy = object.__new__(cls)
        proxy._world_rank = proxy._tp_rank = rank
        proxy._tp_size = proxy._world_size = 2
        proxy._tp_root_rank, proxy._tp_group, proxy._native_pd_bridge = 0, None, None

        if mode == "aux":
            hidden = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
            aux = torch.tensor([[5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]], dtype=torch.bfloat16)
            aux_wire = (b"\x00\x00", "bfloat16", [2, 4]) if arg else bf16_wire(aux)
            proxy._client_forward = lambda _p: (_ for _ in ()).throw(AssertionError()) if rank != 0 else {"hidden_states": bf16_wire(hidden), "aux_hidden_states": aux_wire}
            try:
                out = proxy._forward_tp_outputs({}, None, "decode")
                assert torch.equal(out.hidden_states, hidden) and torch.equal(out.mtp_target_hidden_states, aux)
                results.put((rank, "ok", ""))
            except (WorkerRequestError, WorkerRemoteError) as exc:
                results.put((rank, type(exc).__name__, str(exc)))
            return

        if arg.startswith("copy"):
            t = torch.zeros((5, 2, 1, 4, 128), dtype=torch.bfloat16)
            proxy.kv_cache = SimpleNamespace(layer_count=1, get_layer_cache_groups=lambda _: [SimpleNamespace(tag="default", kv_cache_base=t, kv_scale_base=None)])
            calls = []

            def _copy(src, dst):
                assert rank == 0 and src == [1, 2] and dst == [2, 1]
                calls.append((src, dst))
                if arg == "copy_failure":
                    raise RuntimeError("copy failed")
                return {"copied_blocks": 2, "completed": True}

            proxy._client = SimpleNamespace(kv_copy=_copy)
            try:
                proxy.on_kv_cache_copy(torch.tensor([[0, 1, 2], [0, 2, 1]], dtype=torch.int32), ["default"])
                results.put((rank, "ok", ""))
            except WorkerRemoteError as exc:
                results.put((rank, type(exc).__name__, str(exc)))
            assert len(calls) == (1 if rank == 0 else 0)
            return

        expected = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16)
        good = {"hidden_states": bf16_wire(expected)}

        def _fwd(_p):
            assert rank == 0
            if arg == "rejected":
                raise WorkerRequestError("rejected before mutation")
            if arg == "fatal":
                raise WorkerRemoteError("execution failed " + "x" * 3000)
            return {"hidden_states": (b"\x00\x00", "bfloat16", [2, 2])} if arg == "malformed" else good

        proxy._client_forward = _fwd
        try:
            val, _ = proxy._forward_tp_outputs_pair({}, None, "decode")
            assert torch.equal(val, expected)
            results.put((rank, "ok", ""))
        except (WorkerRequestError, WorkerRemoteError) as exc:
            if arg == "rejected":
                proxy._client_forward = lambda _: good
                val, _ = proxy._forward_tp_outputs_pair({}, None, "decode")
                assert torch.equal(val, expected)
            results.put((rank, type(exc).__name__, str(exc)))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "mode,arg,error_type",
    [
        ("main", "success", "ok"),
        ("main", "rejected", "WorkerRequestError"),
        ("main", "fatal", "WorkerRemoteError"),
        ("main", "malformed", "WorkerRemoteError"),
        ("main", "copy", "ok"),
        ("main", "copy_failure", "WorkerRemoteError"),
        ("aux", False, "ok"),
        ("aux", True, "WorkerRemoteError"),
    ],
)
def test_tp_forward_error_consensus_and_aux_broadcast(tmp_path, mode, arg, error_type) -> None:
    ctx = multiprocessing.get_context("spawn")
    results = ctx.Queue()
    procs = [ctx.Process(target=_rank_worker, args=(r, (tmp_path / f"gloo_{mode}_{arg}").as_uri(), mode, arg, results)) for r in range(2)]
    try:
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=25)
            assert not p.is_alive() and p.exitcode == 0
        msgs = sorted(results.get(timeout=2) for _ in procs)
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        results.close()
    assert [m[1] for m in msgs] == [error_type, error_type] and msgs[0][2] == msgs[1][2] and len(msgs[0][2].encode("utf-8")) <= 2048


def test_b9_proxy_bridge_mixed_pd_and_poison_guards() -> None:
    """Regressions for B9: Ill, IoD, IJj/is_partial_batch, Ii9, GM_."""
    from _ast_util import load_registry_namespace
    from _fakes import FakeWorkerClient, kv_cache_cfg, tp1_model_cfg
    from rtp_llm.tpu.engine.proxy import kv_sync, mixed_pd, parallel

    # Ill: PREFILL/DECODE bridge rejects tp_size > 1 even without cache tiers; PDFUSION leaves bridge disabled.
    from _fakes import tp1_parallel_cfg
    for role in ("PREFILL", "DECODE"):
        br = kv_sync.NativePdBridge(("127.0.0.1", 1), client=FakeWorkerClient())
        mcfg = tp1_model_cfg(reuse_cache=False, enable_memory_cache=False, enable_disk_cache=False)
        mcfg.parallelism_config = tp1_parallel_cfg(tp_size=2, role_type=role)
        mcfg.py_model = SimpleNamespace(supports_pd_prefix_cache=True, _tp_size=2, _tp_rank=0, _tp_root_rank=0, _dp_size=1, _ep_size=1, _pp_size=1, _cp_size=1, _world_size=2, _world_rank=0)
        with pytest.raises(ValueError, match="tp_size=2"):
            parallel.configure_bridge(br, mcfg, role)
    br_fus = kv_sync.NativePdBridge(("127.0.0.1", 1), client=FakeWorkerClient())
    mcfg_fus = tp1_model_cfg(reuse_cache=True, enable_memory_cache=False, enable_disk_cache=False)
    mcfg_fus.parallelism_config = tp1_parallel_cfg(tp_size=2, role_type="PDFUSION")
    mcfg_fus.py_model = SimpleNamespace(supports_pd_prefix_cache=True, _tp_size=2, _tp_rank=0, _tp_root_rank=0, _dp_size=1, _ep_size=1, _pp_size=1, _cp_size=1, _world_size=2, _world_rank=0)
    parallel.configure_bridge(br_fus, mcfg_fus, "PDFUSION")
    assert br_fus.enabled is False

    # IoD: store_hook errors in mixed_pd & parallel convert to WorkerRequestError.
    for err in (kv_sync.PdSeamError("bad kv"), TimeoutError("timeout"), RuntimeError("rt")):
        with pytest.raises(WorkerRequestError):
            mixed_pd._invoke_store_hook(lambda *_a, **_k: (_ for _ in ()).throw(err), SimpleNamespace(), {}, "prefill")
        with __import__("unittest.mock").mock.patch("torch.distributed.broadcast", lambda *_a, **_k: None), pytest.raises(WorkerRequestError):
            parallel.forward_tp_broadcast(
                SimpleNamespace(_tp_size=1, _tp_rank=0, _tp_root_rank=0, _world_size=1, _tp_group=None, _client_forward=lambda _p: {"hidden_states": bf16_wire(__import__("torch").zeros((1, 2), dtype=__import__("torch").bfloat16))}),
                {}, None, "prefill", aux_key="aux_hidden_states", tensor_payload_cls=TensorPayload,
                store_hook=lambda *_a, **_k: (_ for _ in ()).throw(err), req_err_cls=WorkerRequestError, remote_err_cls=WorkerRemoteError,
            )

    # IJj/IA5/GSM/IDt: mixed_pd sets is_partial_batch=True on both ctx & dec payloads.
    seen_payloads = []
    t_mod = __import__("torch")
    m_stub = SimpleNamespace(supports_mixed_pd_step=False, _logged_mixed_pd_mode=True, _kv_cache_tag="default", _tp_size=1, _tp_rank=0, _world_size=1, _extra_payload_inputs=lambda *_a: None, _capture_aux_hidden=False)
    inp_stub = SimpleNamespace(combo_position_ids=t_mod.tensor([0, 1]), input_hiddens=None)
    attn_stub = SimpleNamespace(kv_cache_kernel_block_id=None, lru_cache_block_id=None)
    with __import__("unittest.mock").mock.patch.object(mixed_pd, "extract_multimodal_payload", return_value={}), \
         __import__("unittest.mock").mock.patch.object(mixed_pd, "extract_explicit_request_ids", return_value=None), \
         __import__("unittest.mock").mock.patch.object(mixed_pd, "dispatch_forward_payload", side_effect=lambda _m, pl, *_a: seen_payloads.append(pl) or FakeOutputs(hidden_states=t_mod.zeros((1, 4), dtype=t_mod.bfloat16))):
        mixed_pd.forward_mixed_pd(m_stub, inp_stub, attn_stub, SimpleNamespace(), [10, 20], [0], [1], [1, 1], FakeOutputs)
    assert [p["is_partial_batch"] for p in seen_payloads] == [True, True]

    # GM_ + Ii9: mid-write failure poisons bridge; forward_reset clears _poisoned; no post-run_units deadline check.
    class _PoisonClient(FakeWorkerClient):
        fail_write = True
        def send_request(self, method, params=None, timeout=None):
            if method == "kv_write":
                if self.fail_write:
                    raise RuntimeError("boom during write")
                return {"written": len(params["payload"]), "completed": True}
            if method == "forward_reset":
                return {"reset": True}
            return super().send_request(method, params, timeout=timeout)
    kv_t = t_mod.zeros((4, 2, 1, 4, 128), dtype=t_mod.bfloat16)
    kv_c = SimpleNamespace(layer_count=1, get_layer_cache_groups=lambda _lid: [SimpleNamespace(tag="default", kv_cache_base=kv_t, kv_scale_base=None)])
    br_p = kv_sync.NativePdBridge(("127.0.0.1", 1), client=_PoisonClient())
    br_p.role, br_p.enabled = "DECODE", True
    with pytest.raises(RuntimeError, match="boom during write"):
        br_p.import_loaded(kv_c, 1, {"default": [1]}, 5000)
    assert br_p._poisoned is not None
    with pytest.raises(RuntimeError, match="restart the worker"):
        br_p.import_loaded(kv_c, 1, {"default": [1]}, 5000)
    assert br_p.forward_reset() == {"reset": True} and br_p._poisoned is None

    br_p._client.fail_write = False
    ticks = iter([100.0, 100.0, 100.0, 200.0])
    with __import__("unittest.mock").mock.patch.object(kv_sync.time, "monotonic", side_effect=lambda: next(ticks, 200.0)):
        br_p.import_loaded(kv_c, 1, {"default": [1]}, 5000)

    # B9 engine/models regressions: G53, GVJ/Hjs, Gb8, HSN, G32.
    from rtp_llm.tpu.engine.models import base as tpu_base
    assert tpu_base.GLM5_MOE_MODES == ("mesh",)

    ns = load_registry_namespace(__name__="b9_models_check_test")
    assert ns["TpuDsparkDraftQwen3Model"].get_weight_cls() is ns["TpuDsparkDraftQwen3Weight"]
    dspark = object.__new__(ns["TpuDsparkDraftQwen3Model"])
    dspark._last_runner_state = {"dspark_draft_weights": "random", "dspark_enabled": True}
    with pytest.raises(ns["TpuSpecConfigError"], match="random"):
        dspark._check_draft_worker_state()

    dsv32 = object.__new__(ns["TpuDsv32Model"])
    dsv32.model_config = SimpleNamespace(attn_config=SimpleNamespace(size_per_head=192), num_nextn_predict_layers=0, gen_num_per_cycle=1, kv_cache_spec_descs=[[SimpleNamespace(tag="default", cache_type="MLA"), SimpleNamespace(tag="indexer_kv", cache_type="OPAQUE_KV")]])
    dsv32.kv_cache_config = kv_cache_cfg(reuse_cache=True, enable_memory_cache=True, enable_disk_cache=True)
    dsv32.parallelism_config = tp1_parallel_cfg(role_type="PREFILL")
    dsv32.sp_config, dsv32._last_runner_state = None, None
    ex32 = dsv32._proxy_extra_args()
    assert ex32.native_pd is not None and ex32.native_pd.native_pd_layout == "mla"
    assert ex32.native_pd.native_pd_tag_map == {"default": "mla_kv", "indexer_kv": "indexer_kv"}

    q3 = object.__new__(ns["TpuQwen3Model"])
    q3.model_config = SimpleNamespace(max_seq_len=128)
    q3.kv_cache_config = kv_cache_cfg(seq_size_per_block=16, kernel_seq_size_per_block=16, test_block_num=4)
    q3.parallelism_config = SimpleNamespace(tp_size=1, dp_size=1, pp_size=1, world_size=1, prefill_cp_config=None)
    with pytest.raises(RuntimeError, match="max_seq_len"):
        q3._check_worker_runner_state({"page_size": 16, "num_pages": 4, "pages_per_rank": 4, "tp_size": 1})

    glm5_d = object.__new__(ns["TpuMtpDraftGlm5Model"])
    glm5_d._last_runner_state = {"mtp_enabled": False}
    with pytest.raises(ns["TpuGlm5SpecConfigError"], match="mtp_enabled"):
        glm5_d._check_draft_worker_state()
