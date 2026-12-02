# -*- coding: utf-8 -*-
"""Critical M6 Memory+Disk KV cache, NativePdBridge poison/copy/multi-group, and loopback PD E2E tests."""

from __future__ import annotations

import contextlib
import os
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest
import torch

from _ast_util import load_registry_namespace, load_torch_proxy_class
from _fakes import (
    FakeWriter,
    HostKvCache,
    kv_cache_cfg,
    loopback_client,
    make_proxy_stub,
    make_py_inputs,
    patch_engine_cfg,
    tp1_model_cfg,
    tp1_parallel_cfg,
)
from rtp_llm.tpu import protocol
from rtp_llm.tpu.engine.proxy.kv_sync import (
    CFG_NATIVE_LAYER_PUBLISH,
    CFG_PD_PUBLICATION_TIMEOUT_MS,
    CFG_STREAMS,
    ENV_CACHE_STORE_PUBLICATION_TIMEOUT_MS,
    LAYOUT_MHA,
    LAYOUT_OPAQUE,
    NativePdBridge,
    PdSeamError,
    normalize_blocks,
    proxy_forward_store_hook,
    resolve_transfer_plans,
    run_units,
    tensor_to_bytes,
)
from rtp_llm.tpu.protocol import INPUT_CACHE_BLOCK_TABLES, MODE_DECODE, MODE_PREFILL, WorkerClient
from rtp_llm.tpu.worker.server import RunnerBase, WorkerServer

_ProxyCls = load_torch_proxy_class(
    PyModelOutputs=lambda hidden_states=None: SimpleNamespace(hidden_states=hidden_states),
    proxy_forward_store_hook=proxy_forward_store_hook,
)
_ON_KV_CACHE_COPY = _ProxyCls.on_kv_cache_copy
_HIDDEN_ACK = {"hidden_states": (b"\x00\x00", "bfloat16", [1, 1])}


def _q38_pd_model(
    *,
    reuse_cache: bool = False,
    enable_remote_cache: bool = False,
    enable_memory_cache: bool = False,
    enable_disk_cache: bool = False,
    supports_pd_prefix_cache: bool = True,
    tp_size: int = 1,
    dp_size: int = 1,
    ep_size: int = 1,
    cp_size: int = 1,
):
    cp_cfg = SimpleNamespace(prefill_cp_size=cp_size, method="all_gather") if cp_size > 1 else None
    return SimpleNamespace(
        kv_cache_config=kv_cache_cfg(
            reuse_cache=reuse_cache,
            enable_remote_cache=enable_remote_cache,
            enable_memory_cache=enable_memory_cache,
            enable_disk_cache=enable_disk_cache,
        ),
        parallelism_config=tp1_parallel_cfg(
            tp_size=tp_size,
            ep_size=ep_size,
            dp_size=dp_size,
            prefill_cp_config=cp_cfg,
            world_size=max(tp_size, dp_size, ep_size, cp_size),
        ),
        py_model=SimpleNamespace(supports_pd_prefix_cache=supports_pd_prefix_cache),
    )


def test_m6_memory_disk_fail_closed_gates() -> None:
    for role, extra_par, expect_enabled in (
        ("PREFILL", {"cp_size": 4, "ep_size": 4}, True),
        ("DECODE", {"dp_size": 4, "ep_size": 4}, True),
        ("PDFUSION", {"dp_size": 1, "ep_size": 1}, False),
    ):
        br = NativePdBridge(("127.0.0.1", 19790))
        br.configure(
            _q38_pd_model(reuse_cache=True, enable_memory_cache=True, enable_disk_cache=True, tp_size=1, **extra_par),
            role,
        )
        assert br.role == role and br.enabled is expect_enabled

    for role in ("PREFILL", "DECODE", "PDFUSION"):
        for opt in ("enable_memory_cache", "enable_disk_cache"):
            with pytest.raises(ValueError, match="tp_size=2"):
                NativePdBridge(("127.0.0.1", 19790)).configure(_q38_pd_model(tp_size=2, ep_size=2, **{opt: True}), role)
        with pytest.raises(ValueError, match="enable_remote_cache"):
            NativePdBridge(("127.0.0.1", 19790)).configure(
                _q38_pd_model(reuse_cache=True, enable_remote_cache=True, tp_size=1), role
            )
        for opt in ("enable_memory_cache", "enable_disk_cache", "enable_remote_cache"):
            with pytest.raises(ValueError, match=opt):
                NativePdBridge(("127.0.0.1", 19790)).configure(
                    _q38_pd_model(supports_pd_prefix_cache=False, **{opt: True}), role
                )

    with pytest.raises(ValueError, match="reuse_cache"):
        NativePdBridge(("127.0.0.1", 19790)).configure(_q38_pd_model(supports_pd_prefix_cache=False, reuse_cache=True), "DECODE")
    br_hbm = NativePdBridge(("127.0.0.1", 19790))
    br_hbm.configure(_q38_pd_model(supports_pd_prefix_cache=False, reuse_cache=True), "PDFUSION")
    assert br_hbm.role == "PDFUSION" and br_hbm.enabled is False

    with patch_engine_cfg({"pd_source_worker_addr": "127.0.0.1:19790", "pd_target_worker_addr": "127.0.0.1:19790"}):
        with pytest.raises(ValueError, match="distinct worker KV pools"):
            NativePdBridge(("127.0.0.1", 19790)).configure(_q38_pd_model(), "PREFILL")


class _MultiTagHostCache:
    layer_count = 2

    def __init__(self, pages: int = 8) -> None:
        self.pools = {
            "full": torch.zeros(pages, 2, 2, 4, 128, dtype=torch.bfloat16),
            "linear": torch.zeros(pages, 48, dtype=torch.uint8),
            "indexer_kv": torch.zeros(pages, 4, 16, dtype=torch.uint8),
            "ple_conv_state": torch.zeros(pages, 6, 8, dtype=torch.bfloat16),
        }
        self._groups = [
            [
                SimpleNamespace(tag="linear", kv_cache_base=self.pools["linear"], kv_scale_base=None),
                SimpleNamespace(tag="ple_conv_state", kv_cache_base=self.pools["ple_conv_state"], kv_scale_base=None),
            ],
            [
                SimpleNamespace(tag="full", kv_cache_base=self.pools["full"], kv_scale_base=None),
                SimpleNamespace(tag="indexer_kv", kv_cache_base=self.pools["indexer_kv"], kv_scale_base=None),
            ],
        ]

    def get_layer_cache_groups(self, layer: int):
        return self._groups[layer]

    def get_seq_size_per_block(self, _tag: str = "") -> int:
        return 4


class _MultiTagTpuRunner(RunnerBase):
    accepts_kv_tag = True

    def __init__(self, pages: int = 8) -> None:
        super().__init__({})
        self.pools = {
            "full": torch.arange(pages * 4 * 2 * 2 * 128, dtype=torch.int32).remainder(113).add(1).reshape(pages, 4, 2, 2, 128).to(torch.bfloat16),
            "linear": torch.arange(pages * 48, dtype=torch.int32).remainder(251).add(1).reshape(pages, 48).to(torch.uint8),
            "indexer_kv": torch.arange(pages * 4 * 16, dtype=torch.int32).remainder(241).add(1).reshape(pages, 4, 16).to(torch.uint8),
            "ple_conv_state": (torch.arange(pages * 6 * 8, dtype=torch.float32).reshape(pages, 6, 8) * 0.25 + 1.0).to(torch.bfloat16),
        }
        self.fail_read = False

    def kv_read(self, blocks: List[int], layers: Optional[List[int]] = None, tag: Optional[str] = None) -> bytes:
        del layers
        if self.fail_read:
            raise RuntimeError("injected worker kv_read timeout")
        assert tag in self.pools
        return tensor_to_bytes(self.pools[tag].index_select(0, torch.tensor(blocks, dtype=torch.long)))

    def kv_wait_ready(self, layers: Optional[List[int]] = None, *, tag: Optional[str] = None) -> None:
        del layers, tag

    def kv_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str] = None) -> int:
        del layers
        assert tag in self.pools
        t = self.pools[tag]
        rec = torch.frombuffer(bytearray(payload), dtype=t.dtype).view(len(blocks), *t.shape[1:])
        t.index_copy_(0, torch.tensor(blocks, dtype=torch.long), rec)
        return len(payload)


@pytest.mark.parametrize("role", ["PREFILL", "DECODE", "PDFUSION"])
def test_qwen38_e2e_memory_disk_export_evict_restore_roundtrip(role: str) -> None:
    ns = load_registry_namespace(__name__=f"q38_m6_e2e_{role.lower()}", TpuProxyModel=_ProxyCls)
    descs = [
        [SimpleNamespace(tag="linear"), SimpleNamespace(tag="ple_conv_state")],
        [SimpleNamespace(tag="full"), SimpleNamespace(tag="indexer_kv")],
    ]
    model = ns["TpuQwen38Model"].__new__(ns["TpuQwen38Model"])
    model.model_config = SimpleNamespace(
        attn_config=SimpleNamespace(size_per_head=128, tokens_per_block=128, use_mla=False),
        kv_cache_spec_descs=descs,
    )
    model.parallelism_config = tp1_parallel_cfg(role_type=role)
    model.kv_cache_config = kv_cache_cfg(reuse_cache=True, enable_memory_cache=True, enable_disk_cache=True)
    model.weight = model.fmha_config = model.hw_kernel_config = None
    model.max_generate_batch_size, model._last_runner_state = 4, {}

    extra = model._proxy_extra_kwargs()
    assert extra["supports_pd_prefix_cache"] is True and extra["native_pd_tags"] == ("linear", "ple_conv_state", "full", "indexer_kv")

    model._create_python_model()
    proxy = model.py_model
    runner = _MultiTagTpuRunner(pages=8)
    proxy._native_pd_bridge = NativePdBridge(("127.0.0.1", 19790), client=loopback_client(runner))
    proxy._native_pd_bridge.configure(model, role)
    assert proxy._native_pd_bridge.role == role and proxy._native_pd_bridge.enabled is (role != "PDFUSION")

    host_cache = _MultiTagHostCache(pages=8)
    assert proxy.initialize(SimpleNamespace(kv_cache=host_cache, is_speculative=False)) is True

    orig = {
        "full": runner.pools["full"][[1, 2]].clone(),
        "indexer_kv": runner.pools["indexer_kv"][[1, 2]].clone(),
        "linear": runner.pools["linear"][[3]].clone(),
        "ple_conv_state": runner.pools["ple_conv_state"][[3]].clone(),
    }
    proxy.on_kv_cache_export(9001, {"full": [1, 2], "indexer_kv": [1, 2], "linear": [-1, 3], "ple_conv_state": [-1, 3]}, 10000)

    for t in runner.pools.values():
        t.zero_()
    for tag, src_ids, dst_ids in (("full", [1, 2], [4, 5]), ("indexer_kv", [1, 2], [4, 5]), ("linear", [3], [6]), ("ple_conv_state", [3], [6])):
        for s_id, d_id in zip(src_ids, dst_ids):
            host_cache.pools[tag][d_id].copy_(host_cache.pools[tag][s_id])

    proxy.on_kv_cache_loaded(9002, {"full": [4, 5], "indexer_kv": [4, 5], "linear": [-1, 6], "ple_conv_state": [-1, 6]}, 10000)
    assert torch.equal(runner.pools["full"][[4, 5]], orig["full"])
    assert torch.equal(runner.pools["indexer_kv"][[4, 5]], orig["indexer_kv"])
    assert torch.equal(runner.pools["linear"][[6]], orig["linear"])
    assert torch.equal(runner.pools["ple_conv_state"][[6]], orig["ple_conv_state"])

    runner.fail_read = True
    with pytest.raises(Exception, match="kv_read timeout"):
        proxy.on_kv_cache_export(9003, {"full": [4]}, 10000)
    assert proxy._native_pd_bridge._poisoned is None
    runner.fail_read = False
    with pytest.raises(RuntimeError, match="unknown cache group"):
        proxy.on_kv_cache_export(9004, {"bogus_tag": [1]}, 10000)


def test_native_pd_poison_guard_and_multigroup_opaque_roundtrip() -> None:
    class _MemWorker:
        def __init__(self) -> None:
            self.layers = [torch.zeros(6, 4, 2, 2, 128, dtype=torch.bfloat16) for _ in range(2)]
            self.calls: List[str] = []
            self.fail_write = False

        def send_request(self, method, params, timeout=None):
            assert timeout > 0
            self.calls.append(method)
            if method == "kv_write" and self.fail_write:
                raise TimeoutError("write completion unknown")
            return {"written": len(params.get("payload", b"")), "completed": True}

        def forward(self, payload):
            del payload
            self.calls.append("forward")
            return {}

    w1 = _MemWorker()
    b1 = NativePdBridge(("test", 1), client=w1)
    b1.configure(tp1_model_cfg(), "DECODE")
    w1.fail_write = True
    with pytest.raises(TimeoutError):
        b1.import_loaded(HostKvCache(capacity=6), 4, {"default": [2]}, 10000)
    n_calls = len(w1.calls)
    for fn in (lambda: b1.forward({}), lambda: b1.import_loaded(HostKvCache(capacity=6), 5, {"default": [2]}, 10000)):
        with pytest.raises(RuntimeError, match="restart"):
            fn()
    assert len(w1.calls) == n_calls

    tags = ("full", "linear", "ple_conv_state", "indexer_kv")

    def _mk_cache():
        lin_backing = torch.zeros(6, 96, dtype=torch.uint8)
        pools = {
            "full": torch.zeros(6, 2, 2, 4, 128, dtype=torch.bfloat16),
            "linear": torch.empty(0, dtype=torch.uint8).set_(lin_backing.untyped_storage(), 0, (6, 80), (96, 1)),
            "ple_conv_state": torch.zeros(6, 6, 16, dtype=torch.bfloat16),
            "indexer_kv": torch.zeros(6, 4, 16, dtype=torch.uint8),
        }
        groups = [
            [SimpleNamespace(tag=t, kv_cache_base=pools[t], kv_scale_base=None) for t in ts]
            for ts in (("linear", "ple_conv_state"), ("full", "indexer_kv"))
        ]
        return SimpleNamespace(layer_count=2, pools=pools, lin_backing=lin_backing, get_layer_cache_groups=lambda l: groups[l], get_seq_size_per_block=lambda _t="": 0)

    p_cache, d_cache = _mk_cache(), _mk_cache()
    assert {p.tag: p.layout for p in resolve_transfer_plans(p_cache, tags=tags)} == {"full": LAYOUT_MHA, "linear": LAYOUT_OPAQUE, "ple_conv_state": LAYOUT_OPAQUE, "indexer_kv": LAYOUT_OPAQUE}
    assert normalize_blocks([-1, 2, -1, 4, 2], 6) == [2, 4]
    srcs = {
        "full": torch.arange(6 * 4 * 2 * 2 * 128, dtype=torch.int32).reshape(6, 4, 2, 2, 128).to(torch.bfloat16),
        "ple_conv_state": (torch.arange(6 * 6 * 16, dtype=torch.float32).reshape(6, 6, 16) * 0.25).to(torch.bfloat16),
        "indexer_kv": torch.arange(6 * 4 * 16, dtype=torch.int32).reshape(6, 4, 16).remainder(251).to(torch.uint8),
    }
    src_lin_compact, dst_recv = bytes(range(72)), {}

    class _MultiWorker:
        def send_request(self, method, params, timeout=None):
            del timeout
            t, blks = params["tag"], params["blocks"]
            if method == "kv_read":
                return src_lin_compact * len(blks) if t == "linear" else tensor_to_bytes(srcs[t].index_select(0, torch.tensor(blks, dtype=torch.long)))
            dst_recv[t] = (list(blks), bytes(params["payload"]))
            return {"written": len(params["payload"]), "completed": True}

    bp = NativePdBridge(("test", 1), client=_MultiWorker())
    bp.configure(tp1_model_cfg(), "PREFILL")
    bp.export_prefill(p_cache, {"full": [1, 3], "linear": [-1, 2], "ple_conv_state": [2], "indexer_kv": [1, 3]}, 10000, tags=tags)
    for k, s_b, d_b in (("full", [1, 3], [4, 5]), ("ple_conv_state", [2], [4]), ("indexer_kv", [1, 3], [4, 5])):
        for sb, db in zip(s_b, d_b):
            d_cache.pools[k][db].copy_(p_cache.pools[k][sb])
    d_cache.lin_backing[4].copy_(p_cache.lin_backing[2])
    assert bytes(p_cache.lin_backing[2, :72].tolist()) == src_lin_compact and bytes(p_cache.lin_backing[2, 72:].tolist()) == b"\x00" * 24

    bd = NativePdBridge(("test", 1), client=_MultiWorker())
    bd.configure(tp1_model_cfg(), "DECODE")
    bd.import_loaded(d_cache, 88, {"full": [4, 5], "linear": [-1, 4], "ple_conv_state": [4], "indexer_kv": [4, 5]}, 10000, tags=tags)
    assert dst_recv["linear"] == ([4], src_lin_compact + b"\x00" * 24)
    for t, idx in (("full", [1, 3]), ("ple_conv_state", [2]), ("indexer_kv", [1, 3])):
        assert dst_recv[t][1] == tensor_to_bytes(srcs[t].index_select(0, torch.tensor(idx)))


def test_native_pd_kv_copy_guard_and_layer_publish_seam(monkeypatch, capsys) -> None:
    _Plain = type("_Plain", (RunnerBase,), {"forward": lambda s, i: dict(_HIDDEN_ACK)})
    _Fail = type("_Fail", (_Plain,), {"copy_blocks": lambda s, src, dst, layers=None: (_ for _ in ()).throw(ValueError("copy boom"))})

    b_fail = NativePdBridge(("test", 1), client=loopback_client(_Fail({})))
    b_fail.configure(tp1_model_cfg(), "DECODE")
    with pytest.raises(protocol.WorkerRemoteError):
        b_fail.copy_blocks([1, 2], [2, 1])
    assert b_fail._poisoned is not None
    with pytest.raises(RuntimeError, match="restart"):
        b_fail.forward({})

    p_self = lambda kv, br=None: SimpleNamespace(kv_cache=kv, _native_pd_bridge=br, _client=None, _worker_addr=("u", 1), _tp_size=1, _world_rank=0, _tp_rank=0, _tp_root_rank=0, _tp_group=None, _kv_copy_mirror_skip_reason=None)
    mapping = torch.tensor([[0, 1, 2], [0, 2, 1]], dtype=torch.int32)
    with pytest.raises(ValueError, match="CPU int32"):
        _ON_KV_CACHE_COPY(p_self(HostKvCache(), b_fail), torch.tensor([[0, 1, 2]], dtype=torch.int64), ["default"])
    with pytest.raises(ValueError, match="outside the allocated pool"):
        _ON_KV_CACHE_COPY(p_self(HostKvCache(capacity=4), b_fail), torch.tensor([[0, 1, 5]], dtype=torch.int32), ["default"])

    events: List[str] = []

    class _StubBridge:
        enabled = True
        role = "PREFILL"

        def export_prefill(self, kv_cache, blocks, timeout_ms, on_layer_staged=None):
            del blocks, timeout_ms
            events.append("export-begin")
            for lid in range(kv_cache.layer_count):
                events.append(f"staged:{lid}")
                if on_layer_staged is not None:
                    on_layer_staged(lid)
            events.append("export-end")

    m = SimpleNamespace(
        _native_pd_bridge=_StubBridge(),
        _page_size=128,
        _kv_cache_tag=None,
        _kv_cache_head_dim=None,
        _native_pd_tags=None,
        _native_pd_tag_map=None,
        _native_pd_layout=None,
        config=None,
        kv_cache=HostKvCache(capacity=16, layers=2, tag=""),
    )
    attn = SimpleNamespace(
        input_lengths=[300],
        prefix_lengths=[128],
        kv_cache_block_id=[[10, -1, 12, 13]],
        kv_cache_kernel_block_id=[[10, -1, 12, 13]],
        cache_store_inputs=SimpleNamespace(request_id=[71]),
        cache_store_writer=FakeWriter(events=events),
    )
    assert proxy_forward_store_hook(m, attn, mode=MODE_PREFILL, cfg={CFG_NATIVE_LAYER_PUBLISH: "1"}) is True
    assert events == ["export-begin", "staged:0", "write:0", "staged:1", "write:1", "export-end"]
    assert "[native-pd] exported_blocks=3 layers=2" in capsys.readouterr().out
    monkeypatch.setenv(ENV_CACHE_STORE_PUBLICATION_TIMEOUT_MS, "0")
    with pytest.raises(PdSeamError, match="positive publication timeout"):
        proxy_forward_store_hook(m, attn, mode=MODE_PREFILL, cfg={CFG_PD_PUBLICATION_TIMEOUT_MS: 0})


def test_qwen35_hybrid_pd_loopback_e2e() -> None:
    class _HybridHostCache:
        layer_count = 4

        def __init__(self, pages: int = 8) -> None:
            self.full = {3: torch.zeros(pages, 2, 2, 4, 256, dtype=torch.bfloat16)}
            self.linear = {l: torch.zeros(pages, 64, dtype=torch.uint8) for l in (0, 1, 2)}

        def get_layer_cache_groups(self, layer: int):
            if layer == 3:
                return [SimpleNamespace(tag="full", layer_id=3, kv_cache_base=self.full[3], kv_scale_base=None)]
            return [SimpleNamespace(tag="linear", layer_id=layer, kv_cache_base=self.linear[layer], kv_scale_base=None)]

        def get_seq_size_per_block(self, _tag: str = "") -> int:
            return 0

    class _FakeQwen35Runner(RunnerBase):
        accepts_kv_tag = True

        def __init__(self, pages: int = 8, seed_val: int = 0) -> None:
            super().__init__({})
            self.kv_layers_full = {3: torch.full((pages, 4, 2, 2, 256), seed_val, dtype=torch.bfloat16)}
            self.kv_layers_lin = {l: torch.full((pages, 64), (seed_val + l) % 251, dtype=torch.uint8) for l in (0, 1, 2)}
            self.forward_calls: List[Dict[str, Any]] = []

        def kv_wait_ready(self, layers=None, *, tag=None) -> None:
            del layers, tag

        def kv_read(self, blocks: List[int], layers: Optional[List[int]] = None, tag: Optional[str] = None) -> bytes:
            idx = torch.tensor(blocks, dtype=torch.long)
            if tag == "linear":
                return b"".join(tensor_to_bytes(self.kv_layers_lin[int(l)].index_select(0, idx)) for l in ([0, 1, 2] if layers is None else layers))
            return b"".join(tensor_to_bytes(self.kv_layers_full[int(l)].index_select(0, idx)) for l in ([3] if layers is None else layers))

        def kv_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str] = None) -> int:
            idx = torch.tensor(blocks, dtype=torch.long)
            if tag == "linear":
                sel = [0, 1, 2] if layers is None else [int(l) for l in layers]
                stride = len(payload) // len(sel)
                for i, l in enumerate(sel):
                    self.kv_layers_lin[l].index_copy_(0, idx, torch.frombuffer(bytearray(payload[i * stride : (i + 1) * stride]), dtype=torch.uint8).view(len(blocks), 64))
                return len(payload)
            sel = [3] if layers is None else [int(l) for l in layers]
            stride = len(payload) // len(sel)
            for i, l in enumerate(sel):
                self.kv_layers_full[l].index_copy_(0, idx, torch.frombuffer(bytearray(payload[i * stride : (i + 1) * stride]), dtype=torch.bfloat16).view(len(blocks), 4, 2, 2, 256))
            return len(payload)

        def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
            self.forward_calls.append(dict(inputs))
            arr = torch.zeros((len(inputs.get("seq_lens") or [0]), 16), dtype=torch.bfloat16)
            return {"hidden_states": (tensor_to_bytes(arr), "bfloat16", [arr.shape[0], 16])}

    @contextlib.contextmanager
    def _pair(pr, dr):
        def _start(runner):
            srv, pending, seq = WorkerServer(host="127.0.0.1", port=0, runner_factory=lambda cfg: runner), {}, [0]

            def _m_submit(params):
                res = runner.forward(params["inputs"])
                seq[0] += 1
                pending[seq[0]] = res
                return {"handle": seq[0], "in_flight": 1, "queue_ahead": 0, "shape": res["hidden_states"][2], "dtype": res["hidden_states"][1], "bucket": "seq1", "mode": str(params["inputs"].get("mode", "decode"))}

            srv._methods["health"] = lambda _p: {"pid": os.getpid(), "jax_version": "0.0.0-fake", "devices": 1, "protocol_version": 2}
            srv._methods["forward_submit"] = _m_submit
            srv._methods["forward_fetch"] = lambda p: {"ready": True, "handle": int(p["handle"]), **pending.pop(int(p["handle"])), "in_flight": 0, "unconfirmed": 0, "timings_us": {}}
            srv._bind()
            port = srv._listen_sock.getsockname()[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            c = WorkerClient("127.0.0.1", port, timeout=10.0)
            c.init({"test": True})
            return srv, port, c, t

        ps, pp, pc, pt = _start(pr)
        ds, dp, dc, dt = _start(dr)
        try:
            yield pp, dp
        finally:
            for c in (pc, dc):
                c.close()
            for srv, t in ((ps, pt), (ds, dt)):
                srv.shutdown()
                t.join(timeout=2.0)

    def _mk_proxy(port: int, role: str):
        br = NativePdBridge(("127.0.0.1", port))
        br.configure(tp1_model_cfg(), role)
        return make_proxy_stub(_ProxyCls, addr=("127.0.0.1", port), bridge=br, page_size=4, kv_tag="full", _kv_cache_head_dim=256, _native_pd_tags=("full", "linear"))

    p_runner, d_runner = _FakeQwen35Runner(pages=8, seed_val=7), _FakeQwen35Runner(pages=8, seed_val=0)
    with _pair(p_runner, d_runner) as (p_port, d_port), patch_engine_cfg({"pd_native_layer_publish": "1"}):
        p_proxy, d_proxy = _mk_proxy(p_port, "PREFILL"), _mk_proxy(d_port, "DECODE")
        p_proxy.kv_cache, d_proxy.kv_cache = _HybridHostCache(), _HybridHostCache()
        assert p_proxy.initialize(SimpleNamespace(kv_cache=p_proxy.kv_cache, is_speculative=False))
        assert d_proxy.initialize(SimpleNamespace(kv_cache=d_proxy.kv_cache, is_speculative=False))
        writer = FakeWriter()
        cs_f, cs_l = SimpleNamespace(request_id=[4242], tag="full"), SimpleNamespace(request_id=[4242], tag="linear")
        mk_a = lambda blks, cs: SimpleNamespace(is_prefill=True, is_target_verify=False, input_lengths=torch.tensor([6], dtype=torch.int32), prefix_lengths=torch.tensor([0], dtype=torch.int32), sequence_lengths=torch.tensor([], dtype=torch.int32), kv_cache_block_id=torch.tensor([blks], dtype=torch.int32), kv_cache_kernel_block_id=torch.tensor([blks], dtype=torch.int32), cache_store_inputs=cs, cache_store_writer=writer)
        p_proxy.forward(make_py_inputs(torch.tensor([11, 12, 13, 14, 15, 16], dtype=torch.int32), {"full": mk_a([1, 2], cs_f), "linear": mk_a([-1, 3], cs_l)}))
        assert p_runner.forward_calls[-1][INPUT_CACHE_BLOCK_TABLES] == {"linear": [[-1, 3]]} and len(writer.writes) == 4
        d_proxy.kv_cache.full[3][5].copy_(p_proxy.kv_cache.full[3][1])
        d_proxy.kv_cache.full[3][7].copy_(p_proxy.kv_cache.full[3][2])
        for l in (0, 1, 2):
            d_proxy.kv_cache.linear[l][4].copy_(p_proxy.kv_cache.linear[l][3])
        d_proxy.on_kv_cache_loaded(4242, {"full": [5, 7], "linear": [-1, 4]}, 10000)
        assert torch.equal(d_runner.kv_layers_full[3][5], p_runner.kv_layers_full[3][1])
        assert all(torch.equal(d_runner.kv_layers_lin[l][4], p_runner.kv_layers_lin[l][3]) for l in (0, 1, 2))
        d_attn = {
            "full": SimpleNamespace(is_prefill=False, is_target_verify=False, input_lengths=torch.tensor([], dtype=torch.int32), prefix_lengths=torch.tensor([], dtype=torch.int32), sequence_lengths=torch.tensor([6], dtype=torch.int32), kv_cache_block_id=torch.tensor([[5, 7]], dtype=torch.int32), kv_cache_kernel_block_id=torch.tensor([[5, 7]], dtype=torch.int32), cache_store_inputs=None, cache_store_writer=None),
            "linear": SimpleNamespace(is_prefill=False, is_target_verify=False, kv_cache_block_id=torch.tensor([[-1, 4]], dtype=torch.int32), kv_cache_kernel_block_id=None, cache_store_inputs=None, cache_store_writer=None),
        }
        d_proxy.forward(make_py_inputs(torch.tensor([200], dtype=torch.int32), d_attn))
        assert d_runner.forward_calls[-1][INPUT_CACHE_BLOCK_TABLES] == {"linear": [[-1, 4]]}
        assert proxy_forward_store_hook(d_proxy, {"full": SimpleNamespace(cache_store_inputs=None, cache_store_writer=None)}, mode=MODE_DECODE) is False


def test_stream_pool_concurrency_and_error_cleanup() -> None:
    lock, started = threading.Lock(), []
    barrier, t_before = threading.Barrier(3, timeout=10), threading.active_count()

    def _hfail(client, unit):
        with lock:
            started.append((client, unit))
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass
        if client in ("c0", "c1"):
            raise RuntimeError(f"boom-{client}")
        time.sleep(0.01)
        return unit

    with pytest.raises(RuntimeError, match="boom-c0"):
        run_units(list(range(40)), stream_count=3, client_for=lambda i: f"c{i}", handle=_hfail)
    assert len(started) < 40 and {c for c, _ in started} == {"c0", "c1", "c2"}
    assert threading.active_count() == t_before

    class _FreshWorker:
        def __init__(self) -> None:
            self.closed = False

        def send_request(self, method, params, timeout=None):
            del method, params, timeout
            return bytes(2 * 2 * 2 * 4 * 128 * 2)

        def close(self) -> None:
            self.closed = True

    fresh = _FreshWorker()
    bad_primary = _FreshWorker()
    bad_primary.send_request = lambda *a, **k: (_ for _ in ()).throw(TimeoutError("stream rpc lost"))
    br = NativePdBridge(("test", 1), client=bad_primary)
    br.configure(tp1_model_cfg(), "PREFILL")
    with (
        patch.object(NativePdBridge, "_new_stream_client", lambda _self: fresh),
        patch_engine_cfg({CFG_STREAMS: "2"}),
        pytest.raises(TimeoutError, match="stream rpc lost"),
    ):
        br.export_prefill(HostKvCache(capacity=8), [1, 3], 10000)
    assert fresh.closed is True
