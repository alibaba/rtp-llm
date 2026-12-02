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
