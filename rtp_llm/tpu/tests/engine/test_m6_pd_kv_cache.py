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


def _q38_pd_model(*, reuse_cache: bool = False, enable_remote_cache: bool = False, enable_memory_cache: bool = False, enable_disk_cache: bool = False, supports_pd_prefix_cache: bool = True, tp_size: int = 1, dp_size: int = 1, ep_size: int = 1, cp_size: int = 1):
    cp_cfg = SimpleNamespace(prefill_cp_size=cp_size, method="all_gather") if cp_size > 1 else None
    return SimpleNamespace(
        kv_cache_config=kv_cache_cfg(reuse_cache=reuse_cache, enable_remote_cache=enable_remote_cache, enable_memory_cache=enable_memory_cache, enable_disk_cache=enable_disk_cache),
        parallelism_config=tp1_parallel_cfg(tp_size=tp_size, ep_size=ep_size, dp_size=dp_size, prefill_cp_config=cp_cfg, world_size=max(tp_size, dp_size, ep_size, cp_size)),
        py_model=SimpleNamespace(supports_pd_prefix_cache=supports_pd_prefix_cache),
    )


def test_m6_memory_disk_fail_closed_gates() -> None:
    for role, extra_par, expect_enabled in (("PREFILL", {"cp_size": 4, "ep_size": 4}, True), ("DECODE", {"dp_size": 4, "ep_size": 4}, True), ("PDFUSION", {"dp_size": 1, "ep_size": 1}, False)):
        br = NativePdBridge(("127.0.0.1", 19790))
        br.configure(_q38_pd_model(reuse_cache=True, enable_memory_cache=True, enable_disk_cache=True, tp_size=1, **extra_par), role)
        assert br.role == role and br.enabled is expect_enabled

    for role in ("PREFILL", "DECODE", "PDFUSION"):
        for opt in ("enable_memory_cache", "enable_disk_cache"):
            with pytest.raises(ValueError, match="tp_size=2"):
                NativePdBridge(("127.0.0.1", 19790)).configure(_q38_pd_model(tp_size=2, ep_size=2, **{opt: True}), role)
        with pytest.raises(ValueError, match="enable_remote_cache"):
            NativePdBridge(("127.0.0.1", 19790)).configure(_q38_pd_model(reuse_cache=True, enable_remote_cache=True, tp_size=1), role)
        for opt in ("enable_memory_cache", "enable_disk_cache", "enable_remote_cache"):
            with pytest.raises(ValueError, match=opt):
                NativePdBridge(("127.0.0.1", 19790)).configure(_q38_pd_model(supports_pd_prefix_cache=False, **{opt: True}), role)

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

    extra = model._proxy_extra_args()
    assert extra.supports_pd_prefix_cache is True and extra.native_pd is not None and extra.native_pd.native_pd_tags == ("linear", "ple_conv_state", "full", "indexer_kv")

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
    if role == "DECODE":
        runner.fail_read = True
        assert proxy._native_pd_bridge.export_local_cache(host_cache, 9001, {"full": [1, 2]}, 10000) == 0
        proxy.on_kv_cache_export(9001, {"full": [1, 2], "indexer_kv": [1, 2], "linear": [-1, 3], "ple_conv_state": [-1, 3]}, 10000)
        assert torch.all(host_cache.pools["full"] == 0)
        runner.fail_read = False
        host_cache.pools["full"][[4, 5]] = orig["full"].permute(0, 3, 2, 1, 4)
        host_cache.pools["indexer_kv"][[4, 5]] = orig["indexer_kv"]
        host_cache.pools["linear"][[6]] = orig["linear"]
        host_cache.pools["ple_conv_state"][[6]] = orig["ple_conv_state"]
    else:
        proxy.on_kv_cache_export(9001, {"full": [1, 2], "indexer_kv": [1, 2], "linear": [-1, 3], "ple_conv_state": [-1, 3]}, 10000)
        for tag, src_ids, dst_ids in (("full", [1, 2], [4, 5]), ("indexer_kv", [1, 2], [4, 5]), ("linear", [3], [6]), ("ple_conv_state", [3], [6])):
            for s_id, d_id in zip(src_ids, dst_ids):
                host_cache.pools[tag][d_id].copy_(host_cache.pools[tag][s_id])
    for t in runner.pools.values():
        t.zero_()

    proxy.on_kv_cache_loaded(9002, {"full": [4, 5], "indexer_kv": [4, 5], "linear": [-1, 6], "ple_conv_state": [-1, 6]}, 10000)
    assert torch.equal(runner.pools["full"][[4, 5]], orig["full"])
    assert torch.equal(runner.pools["indexer_kv"][[4, 5]], orig["indexer_kv"])
    assert torch.equal(runner.pools["linear"][[6]], orig["linear"])
    assert torch.equal(runner.pools["ple_conv_state"][[6]], orig["ple_conv_state"])

    if role != "DECODE":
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
            return {"written": len(params["payload"] if "payload" in params else b""), "completed": True}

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

    m = SimpleNamespace(_native_pd_bridge=_StubBridge(), _page_size=128, _kv_cache_tag=None, _kv_cache_head_dim=None, _native_pd_tags=None, _native_pd_tag_map=None, _native_pd_layout=None, config=None, kv_cache=HostKvCache(capacity=16, layers=2, tag=""))
    attn = SimpleNamespace(input_lengths=[300], prefix_lengths=[128], kv_cache_block_id=[[10, -1, 12, 13]], kv_cache_kernel_block_id=[[10, -1, 12, 13]], cache_store_inputs=SimpleNamespace(request_id=[71]), cache_store_writer=FakeWriter(events=events))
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
            arr = torch.zeros((len((inputs["seq_lens"] if "seq_lens" in inputs else None) or [0]), 16), dtype=torch.bfloat16)
            return {"hidden_states": (tensor_to_bytes(arr), "bfloat16", [arr.shape[0], 16])}

    @contextlib.contextmanager
    def _pair(pr, dr):
        def _start(runner):
            srv, pending, seq = WorkerServer(host="127.0.0.1", port=0, runner_factory=lambda cfg: runner), {}, [0]

            def _m_submit(params):
                res = runner.forward(params["inputs"])
                seq[0] += 1
                pending[seq[0]] = res
                return {"handle": seq[0], "in_flight": 1, "queue_ahead": 0, "shape": res["hidden_states"][2], "dtype": res["hidden_states"][1], "bucket": "seq1", "mode": str(params["inputs"]["mode"] if "mode" in params["inputs"] else "decode")}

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


def test_on_kv_cache_copy_multi_group_opaque_and_guards() -> None:
    def _mk_glm_cache(cap_default: int = 8, cap_idx: int = 8):
        pools = {
            "default": torch.arange(cap_default * 4 * 16, dtype=torch.int32).reshape(cap_default, 4, 16).remainder(251).to(torch.uint8),
            "indexer_kv": (torch.arange(cap_idx * 4 * 8, dtype=torch.int32).reshape(cap_idx, 4, 8).remainder(239) + 1).to(torch.uint8),
        }
        groups = [[SimpleNamespace(tag="default", kv_cache_base=pools["default"], kv_scale_base=None), SimpleNamespace(tag="indexer_kv", kv_cache_base=pools["indexer_kv"], kv_scale_base=None)]]
        return SimpleNamespace(layer_count=1, pools=pools, get_layer_cache_groups=lambda l: groups[l], get_seq_size_per_block=lambda _t="": 0)

    copy_calls = []

    class _CopyClient:
        def kv_copy(self, src, dst):
            copy_calls.append((list(src), list(dst)))
            return {"copied_blocks": len(src), "completed": True}

    p_self = lambda kv, *, ntags=("default", "indexer_kv"), layout="opaque": SimpleNamespace(kv_cache=kv, _native_pd_bridge=None, _client=_CopyClient(), _worker_addr=("u", 1), _native_pd_tags=ntags, _native_pd_layout=layout, _kv_cache_tag="default", _tp_size=1, _world_rank=0, _tp_rank=0, _tp_root_rank=0, _tp_group=None, _kv_copy_mirror_skip_reason=None)

    kv = _mk_glm_cache()
    _ON_KV_CACHE_COPY(p_self(kv), torch.tensor([[0, 1, 2], [0, 3, 4], [1, 1, 2], [1, 3, 4]], dtype=torch.int32), ["default", "indexer_kv"])
    assert copy_calls == [([1, 3], [2, 4])]

    copy_calls.clear()
    kv2 = _mk_glm_cache()
    with pytest.raises(ValueError, match="distinct"):
        _ON_KV_CACHE_COPY(p_self(kv2), torch.tensor([[0, 1, 2], [1, 3, 4]], dtype=torch.int32), ["default", "indexer_kv"])
    assert copy_calls == []

    with pytest.raises(ValueError, match="partial-group"):
        _ON_KV_CACHE_COPY(p_self(_mk_glm_cache()), torch.tensor([[0, 1, 2]], dtype=torch.int32), ["default", "indexer_kv"])
    with pytest.raises(ValueError, match="partial-group"):
        _ON_KV_CACHE_COPY(p_self(_mk_glm_cache()), torch.tensor([[1, 1, 2]], dtype=torch.int32), ["default", "indexer_kv"])
    assert copy_calls == []

    with pytest.raises(ValueError, match="invalid cache group index"):
        _ON_KV_CACHE_COPY(p_self(_mk_glm_cache()), torch.tensor([[2, 1, 2]], dtype=torch.int32), ["default", "indexer_kv"])
    with pytest.raises(ValueError, match="outside the allocated pool"):
        _ON_KV_CACHE_COPY(p_self(_mk_glm_cache(cap_default=8, cap_idx=4)), torch.tensor([[1, 1, 5]], dtype=torch.int32), ["default", "indexer_kv"])
    with pytest.raises(ValueError, match="unique"):
        _ON_KV_CACHE_COPY(p_self(_mk_glm_cache()), torch.tensor([[1, 1, 2], [1, 3, 2]], dtype=torch.int32), ["default", "indexer_kv"])

    proxy_skip = p_self(_mk_glm_cache(), ntags=("default",))
    _ON_KV_CACHE_COPY(proxy_skip, torch.tensor([[0, 1, 2], [1, 1, 2]], dtype=torch.int32), ["default", "indexer_kv"])
    assert proxy_skip._kv_copy_mirror_skip_reason is not None and "mismatch" in proxy_skip._kv_copy_mirror_skip_reason


def test_bug18_chunked_prefill_incremental_pd_export() -> None:
    pages = 14

    class _DualHostCache:
        layer_count = 1

        def __init__(self) -> None:
            self.pools = {
                "default": torch.zeros(pages, 4, 16, dtype=torch.uint8),
                "indexer_kv": torch.zeros(pages, 4, 8, dtype=torch.uint8),
            }
            self._groups = [[
                SimpleNamespace(tag="default", kv_cache_base=self.pools["default"], kv_scale_base=None),
                SimpleNamespace(tag="indexer_kv", kv_cache_base=self.pools["indexer_kv"], kv_scale_base=None),
            ]]

        def get_layer_cache_groups(self, layer: int):
            return self._groups[layer]

        def get_seq_size_per_block(self, _tag: str = "") -> int:
            return 1024

    class _DualReadSpy(RunnerBase):
        accepts_kv_tag = True

        def __init__(self) -> None:
            super().__init__({})
            self.pools = {
                "mla_kv": (torch.arange(pages * 4 * 16, dtype=torch.int32).reshape(pages, 4, 16).remainder(251) + 1).to(torch.uint8),
                "indexer_kv": (torch.arange(pages * 4 * 8, dtype=torch.int32).reshape(pages, 4, 8).remainder(239) + 1).to(torch.uint8),
            }
            self.read_calls: List[tuple] = []
            self.fail_read = False

        def kv_read(self, blocks: List[int], layers: Optional[List[int]] = None, tag: Optional[str] = None) -> bytes:
            del layers
            if self.fail_read:
                raise RuntimeError("injected kv_read failure")
            self.read_calls.append((tag, tuple(int(b) for b in blocks)))
            return tensor_to_bytes(self.pools[tag].index_select(0, torch.tensor(blocks, dtype=torch.long)))

        def copy_blocks(self, source: List[int], target: List[int], layers: Optional[List[int]] = None):
            del layers
            for s, t in zip(source, target):
                for p in self.pools.values():
                    p[t].copy_(p[s])
            return {"copied_blocks": len(source), "completed": True}

    host_cache = _DualHostCache()
    spy = _DualReadSpy()
    bridge = NativePdBridge(("127.0.0.1", 19790), client=loopback_client(spy))
    bridge.enabled, bridge.role = True, "PREFILL"
    writer = FakeWriter()
    model = SimpleNamespace(
        _native_pd_bridge=bridge,
        _page_size=1024,
        _kv_cache_tag="default",
        _kv_cache_head_dim=None,
        _native_pd_tags=("default", "indexer_kv"),
        _native_pd_tag_map={"default": "mla_kv", "indexer_kv": "indexer_kv"},
        _native_pd_layout="opaque",
        config=None,
        kv_cache=host_cache,
    )
    mk_attn = lambda rids, pref, inp, blks: {
        t: SimpleNamespace(
            input_lengths=inp,
            prefix_lengths=pref,
            kv_cache_block_id=blks,
            kv_cache_kernel_block_id=blks,
            cache_store_inputs=SimpleNamespace(request_id=rids),
            cache_store_writer=writer,
        )
        for t in ("default", "indexer_kv")
    }

    # Case 1: 12K cold 2-chunk prefill (8192 + 3517, page_size=1024) exports 16 + 8 = 24 blocks (vs 40)
    blks12 = [list(range(1, 13))]
    assert proxy_forward_store_hook(model, mk_attn([1001], [0], [8192], blks12), mode=MODE_PREFILL) is True
    assert spy.read_calls == [("mla_kv", tuple(range(1, 9))), ("indexer_kv", tuple(range(1, 9)))]
    spy.read_calls.clear()
    assert proxy_forward_store_hook(model, mk_attn([1001], [8192], [3517], blks12), mode=MODE_PREFILL) is True
    assert spy.read_calls == [("mla_kv", (9, 10, 11, 12)), ("indexer_kv", (9, 10, 11, 12))]
    assert torch.equal(host_cache.pools["default"][1:13], spy.pools["mla_kv"][1:13])
    assert torch.equal(host_cache.pools["indexer_kv"][1:13], spy.pools["indexer_kv"][1:13])

    # Case 2: reuse_len=2048 Chunk 1 (8192) exports [1..10], Chunk 2 (1469) exports only [11, 12]
    spy.read_calls.clear()
    assert proxy_forward_store_hook(model, mk_attn([1002], [2048], [8192], blks12), mode=MODE_PREFILL) is True
    assert spy.read_calls == [("mla_kv", tuple(range(1, 11))), ("indexer_kv", tuple(range(1, 11)))]
    spy.read_calls.clear()
    assert proxy_forward_store_hook(model, mk_attn([1002], [10240], [1469], blks12), mode=MODE_PREFILL) is True
    assert spy.read_calls == [("mla_kv", (11, 12)), ("indexer_kv", (11, 12))]

    # Case 3: unaligned chunk boundary (0+1500 then 1500+1000) skips [1] and re-exports partial [2] + new [3]
    spy.read_calls.clear()
    assert proxy_forward_store_hook(model, mk_attn([1003], [0], [1500], [[1, 2, 3]]), mode=MODE_PREFILL) is True
    assert spy.read_calls == [("mla_kv", (1, 2)), ("indexer_kv", (1, 2))]
    spy.read_calls.clear()
    assert proxy_forward_store_hook(model, mk_attn([1003], [1500], [1000], [[1, 2, 3]]), mode=MODE_PREFILL) is True
    assert spy.read_calls == [("mla_kv", (2, 3)), ("indexer_kv", (2, 3))]

    # Case 4: row shift, export_local_cache cleanup, recycled rid, copy_blocks invalidation, failure atomicity
    spy.read_calls.clear()
    assert proxy_forward_store_hook(model, mk_attn([99, 1004], [0, 0], [1024, 2048], [[1], [5, 6, 7]]), mode=MODE_PREFILL) is True
    spy.read_calls.clear()
    assert proxy_forward_store_hook(model, mk_attn([1004], [2048], [1024], [[5, 6, 7]]), mode=MODE_PREFILL) is True
    assert spy.read_calls == [("mla_kv", (7,)), ("indexer_kv", (7,))]

    bridge.export_local_cache(host_cache, 1001, {"default": [1], "indexer_kv": [1]}, 10000, tags=("default", "indexer_kv"), layout="opaque", tag_map={"default": "mla_kv", "indexer_kv": "indexer_kv"})
    spy.read_calls.clear()
    assert proxy_forward_store_hook(model, mk_attn([1001], [2048], [1024], [[1, 2, 3]]), mode=MODE_PREFILL) is True
    assert spy.read_calls == [("mla_kv", (1, 2, 3)), ("indexer_kv", (1, 2, 3))]

    spy.read_calls.clear()
    assert proxy_forward_store_hook(model, mk_attn([1002], [0], [1024], [[1, 2]]), mode=MODE_PREFILL) is True
    assert spy.read_calls == [("mla_kv", (1,)), ("indexer_kv", (1,))]

    assert proxy_forward_store_hook(model, mk_attn([1005], [0], [1024], [[5, 6]]), mode=MODE_PREFILL) is True
    bridge.copy_blocks([3], [5])
    spy.read_calls.clear()
    assert proxy_forward_store_hook(model, mk_attn([1005], [1024], [1024], [[5, 6]]), mode=MODE_PREFILL) is True
    assert spy.read_calls == [("mla_kv", (5, 6)), ("indexer_kv", (5, 6))]

    spy.fail_read = True
    with pytest.raises(Exception, match="injected kv_read failure"):
        proxy_forward_store_hook(model, mk_attn([1006], [0], [1024], [[1, 2]]), mode=MODE_PREFILL)
    spy.fail_read = False
    spy.read_calls.clear()
    assert proxy_forward_store_hook(model, mk_attn([1006], [1024], [1024], [[1, 2]]), mode=MODE_PREFILL) is True
    assert spy.read_calls == [("mla_kv", (1, 2)), ("indexer_kv", (1, 2))]


def test_native_pd_import_loaded_does_not_block_decode_forward_or_copy() -> None:
    write_entered, release_write = threading.Event(), threading.Event()
    written_mock: Dict[int, bytes] = {}
    mock_lock = threading.Lock()

    class _ConcurrentMockClient:
        def health(self):
            return {"ok": True}

        def forward_submit(self, inputs, **_kw):
            del inputs
            return {"handle": 7}

        def forward_fetch(self, handle, **_kw):
            return {"ready": True, "handle": handle}

        def mtp_round_submit(self, inputs, **_kw):
            del inputs
            return {"handle": 9}

        def mtp_round_fetch(self, handle, **_kw):
            return {"ready": True, "handle": handle}

        def kv_copy(self, src, dst, **_kw):
            return {"copied_blocks": len(src), "completed": True, "dst": list(dst)}

        def send_request(self, method, params=None, timeout=None):
            del timeout
            assert method == protocol.METHOD_KV_WRITE
            write_entered.set()
            assert release_write.wait(5.0)
            with mock_lock:
                written_mock[int(params["layers"][0])] = bytes(params["payload"])
            return {"written": len(params["payload"]), "completed": True}

    hc_mock = HostKvCache(capacity=6, fill_pattern=True)
    br_mock = NativePdBridge(("test", 1), client=_ConcurrentMockClient())
    br_mock.configure(tp1_model_cfg(), "DECODE")
    err_mock: List[BaseException] = []
    t_mock = threading.Thread(target=lambda: _run_catch(err_mock, lambda: br_mock.import_loaded(hc_mock, 201, {"default": [1, 2]}, 10000)))
    t_mock.start()
    assert write_entered.wait(5.0)
    assert br_mock.health() == {"ok": True}
    assert br_mock.forward_submit({"input_ids": [1]}) == {"handle": 7}
    assert br_mock.forward_fetch(7) == {"ready": True, "handle": 7}
    assert br_mock.mtp_round_submit({"seed": [1]}) == {"handle": 9}
    assert br_mock.mtp_round_fetch(9) == {"ready": True, "handle": 9}
    br_mock.copy_blocks([3], [4])
    release_write.set()
    t_mock.join(5.0)
    assert not err_mock and len(written_mock) == 2

    # Real loopback TCP WorkerServer (client=None -> production path)
    tcp_entered, tcp_release = threading.Event(), threading.Event()
    tcp_written: Dict[int, bytes] = {}
    srv = WorkerServer(host="127.0.0.1", port=0, runner_factory=lambda _c: RunnerBase({}))
    srv._LOCK_FREE_METHODS = frozenset(srv._LOCK_FREE_METHODS | {protocol.METHOD_KV_WRITE})
    srv._methods["health"] = lambda _p: {"pid": os.getpid(), "protocol_version": 2}
    srv._methods["forward_submit"] = lambda _p: {"handle": 11}
    srv._methods["forward_fetch"] = lambda p: {"ready": True, "handle": int(p["handle"])}
    srv._methods["mtp_round_submit"] = lambda _p: {"handle": 12}
    srv._methods["mtp_round_fetch"] = lambda p: {"ready": True, "handle": int(p["handle"])}
    srv._methods["kv_copy"] = lambda p: {"copied_blocks": len(p["source_blocks"]), "completed": True}

    def _tcp_write(p):
        tcp_entered.set()
        assert tcp_release.wait(5.0)
        tcp_written[int(p["layers"][0])] = bytes(p["payload"])
        return {"written": len(p["payload"]), "completed": True}

    srv._methods["kv_write"] = _tcp_write
    srv._bind()
    port = srv._listen_sock.getsockname()[1]
    srv_t = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_t.start()
    try:
        br_tcp = NativePdBridge(("127.0.0.1", port))
        br_tcp.configure(tp1_model_cfg(), "DECODE")
        hc_tcp = HostKvCache(capacity=6, fill_pattern=True)
        err_tcp: List[BaseException] = []
        t_tcp = threading.Thread(target=lambda: _run_catch(err_tcp, lambda: br_tcp.import_loaded(hc_tcp, 202, {"default": [1, 2]}, 10000)))
        t_tcp.start()
        assert tcp_entered.wait(5.0)
        assert br_tcp.forward_fetch(11) == {"ready": True, "handle": 11}
        assert br_tcp.mtp_round_fetch(12) == {"ready": True, "handle": 12}
        assert br_tcp.health()["protocol_version"] == 2
        assert br_tcp.forward_submit({"input_ids": [1]}) == {"handle": 11}
        assert br_tcp.mtp_round_submit({"seed": [1]}) == {"handle": 12}
        br_tcp.copy_blocks([3], [4])
        tcp_release.set()
        t_tcp.join(5.0)
        assert not err_tcp and len(tcp_written) == 2
        br_tcp._conn_only().close()
    finally:
        srv.shutdown()
        srv_t.join(timeout=2.0)


def _run_catch(errs: List[BaseException], fn) -> None:
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001
        errs.append(exc)


def test_native_pd_concurrent_disjoint_vs_overlapping_block_io_and_integrity() -> None:
    pools_lock = threading.Lock()
    worker_pools = torch.zeros(8, 4, 2, 2, 128, dtype=torch.bfloat16)
    for b in range(1, 8):
        worker_pools[b].fill_(float(b * 3))
    b1_entered, b1_release, overlap_entered = threading.Event(), threading.Event(), threading.Event()
    gate_block1, fail_b6 = [True], [False]
    trace: List[str] = []

    class _IoWorker:
        def forward_submit(self, inputs, **_kw):
            return {"handle": int(inputs["h"] if "h" in inputs else 1)}

        def forward_fetch(self, handle, **_kw):
            return {"ready": True, "handle": handle}

        def send_request(self, method, params=None, timeout=None):
            del timeout
            blks = [int(b) for b in params["blocks"]]
            if method == protocol.METHOD_KV_WRITE:
                if fail_b6[0] and 6 in blks:
                    raise TimeoutError("injected b6 write error")
                if gate_block1[0] and 1 in blks:
                    trace.append("w1_enter")
                    b1_entered.set()
                    assert b1_release.wait(5.0)
                    trace.append("w1_exit")
                raw = bytes(params["payload"])
                rec = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(len(blks), 4, 2, 2, 128)
                with pools_lock:
                    worker_pools.index_copy_(0, torch.tensor(blks, dtype=torch.long), rec)
                return {"written": len(raw), "completed": True}
            if gate_block1[0] and 1 in blks:
                trace.append("r1_enter")
                overlap_entered.set()
            with pools_lock:
                return tensor_to_bytes(worker_pools.index_select(0, torch.tensor(blks, dtype=torch.long)))

    host_cache = HostKvCache(capacity=8, layers=1, fill_pattern=True)
    host_cache.layers[0][1].fill_(99.0)
    br = NativePdBridge(("test", 1), client=_IoWorker())
    br.configure(tp1_model_cfg(), "PREFILL")

    # 1) Disjoint blocks [2], [3] complete while [1] is paused
    e1: List[BaseException] = []
    t1 = threading.Thread(target=lambda: _run_catch(e1, lambda: br.import_loaded(host_cache, 301, {"default": [1]}, 10000)))
    t1.start()
    assert b1_entered.wait(5.0)
    br.import_loaded(host_cache, 302, {"default": [2]}, 10000)
    br.export_local_cache(host_cache, 303, {"default": [3]}, 10000)
    b1_release.set()
    t1.join(5.0)
    assert not e1

    # 2) Overlapping block [1] serializes export_local_cache behind in-flight import_loaded
    b1_entered.clear()
    b1_release.clear()
    trace.clear()
    host_cache.layers[0][1].fill_(77.0)
    e2, e3 = [], []
    t_w = threading.Thread(target=lambda: _run_catch(e2, lambda: br.import_loaded(host_cache, 304, {"default": [1]}, 10000)))
    t_w.start()
    assert b1_entered.wait(5.0)
    t_r = threading.Thread(target=lambda: _run_catch(e3, lambda: br.export_local_cache(host_cache, 305, {"default": [1]}, 10000)))
    t_r.start()
    assert not overlap_entered.wait(0.05)
    b1_release.set()
    t_w.join(5.0)
    t_r.join(5.0)
    assert not e2 and not e3 and overlap_entered.is_set()
    assert trace == ["w1_enter", "w1_exit", "r1_enter"]
    assert torch.all(host_cache.layers[0][1] == 77.0)

    # 3) Concurrent mixed stress + poison guard
    gate_block1[0] = False
    host_cache.layers[0][4].fill_(44.0)
    worker_pools[5].fill_(55.0)
    errs: List[BaseException] = []
    ts = [
        threading.Thread(target=lambda: _run_catch(errs, lambda: br.import_loaded(host_cache, 306, {"default": [4]}, 10000))),
        threading.Thread(target=lambda: _run_catch(errs, lambda: br.export_local_cache(host_cache, 307, {"default": [5]}, 10000))),
        threading.Thread(target=lambda: _run_catch(errs, lambda: br.forward_submit({"h": 42}))),
        threading.Thread(target=lambda: _run_catch(errs, lambda: br.forward_fetch(42))),
    ]
    for t in ts:
        t.start()
    for t in ts:
        t.join(5.0)
    assert not errs
    assert torch.all(worker_pools[4] == 44.0) and torch.all(host_cache.layers[0][5] == 55.0)

    fail_b6[0] = True
    with pytest.raises(TimeoutError, match="injected b6"):
        br.import_loaded(host_cache, 308, {"default": [6]}, 10000)
    for fn in (lambda: br.forward_submit({}), lambda: br.copy_blocks([1], [2]), lambda: br.import_loaded(host_cache, 309, {"default": [7]}, 10000)):
        with pytest.raises(RuntimeError, match="native TPU PD import failed"):
            fn()


def test_native_pd_bounded_io_conns_and_poison_before_release() -> None:
    plock, wpools = threading.Lock(), torch.zeros(8, 16, 4, 2, 2, 128, dtype=torch.bfloat16)
    srv = WorkerServer(host="127.0.0.1", port=0, runner_factory=lambda _c: RunnerBase({}))
    srv._LOCK_FREE_METHODS = frozenset(srv._LOCK_FREE_METHODS | {protocol.METHOD_KV_WRITE, protocol.METHOD_KV_READ})
    srv._methods["health"] = lambda _p: {"pid": os.getpid(), "protocol_version": 2}
    srv._methods["forward_submit"] = lambda p: {"handle": int(p["inputs"]["h"] if "h" in p["inputs"] else 1)}
    srv._methods["forward_fetch"] = lambda p: {"ready": True, "handle": int(p["handle"])}

    def _w(p):
        time.sleep(0.005)
        idx, lid, raw = torch.tensor(p["blocks"], dtype=torch.long), int(p["layers"][0]), bytes(p["payload"])
        with plock:
            wpools[lid].index_copy_(0, idx, torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(len(idx), 4, 2, 2, 128))
        return {"written": len(raw), "completed": True}

    def _r(p):
        time.sleep(0.005)
        idx, lid = torch.tensor(p["blocks"], dtype=torch.long), int(p["layers"][0])
        with plock:
            return tensor_to_bytes(wpools[lid].index_select(0, idx))

    srv._methods["kv_write"], srv._methods["kv_read"] = _w, _r
    srv._bind()
    srv_t = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_t.start()
    br = NativePdBridge(("127.0.0.1", srv._listen_sock.getsockname()[1]))
    try:
        br.configure(tp1_model_cfg(), "PREFILL")
        assert br.health()["protocol_version"] == 2
        hc2, hc8 = HostKvCache(capacity=16, layers=2, fill_pattern=True), HostKvCache(capacity=16, layers=8, fill_pattern=True)
        for b in range(1, 13):
            for l in range(2):
                hc2.layers[l][b].fill_(float(b + 10 * (l + 1)))
                wpools[l][b].fill_(float(b + 100 * (l + 1)))
        for l in range(8):
            hc8.layers[l][13].fill_(float(30 + l))

        def _run_concurrent(jobs, streams: str) -> None:
            errs: List[BaseException] = []
            with patch_engine_cfg({CFG_STREAMS: streams}):
                ts = [threading.Thread(target=lambda f=fn: _run_catch(errs, f)) for fn in jobs]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join(10.0)
            assert not errs and br._poisoned is None

        _run_concurrent([*[lambda b=1+i: br.import_loaded(hc2, 400+b, {"default": [b]}, 10000) for i in range(4)], *[lambda b=5+i: br.export_local_cache(hc2, 500+b, {"default": [b]}, 10000) for i in range(4)], br.health, lambda: br.forward_fetch(br.forward_submit({"h": 3})["handle"])], "1")
        for b in range(1, 5):
            assert all(torch.equal(wpools[l][b], hc2.layers[l][b].permute(2, 0, 1, 3)) for l in range(2))
        for b in range(5, 9):
            assert all(torch.equal(hc2.layers[l][b].permute(2, 0, 1, 3), wpools[l][b]) for l in range(2))
        _run_concurrent([*[lambda b=9+i: br.import_loaded(hc2, 600+b, {"default": [b]}, 10000) for i in range(2)], *[lambda b=11+i: br.export_local_cache(hc2, 700+b, {"default": [b]}, 10000) for i in range(2)], br.health, lambda: br.forward_fetch(br.forward_submit({"h": 4})["handle"])], "2")
        for b in (9, 10):
            assert all(torch.equal(wpools[l][b], hc2.layers[l][b].permute(2, 0, 1, 3)) for l in range(2))
        for b in (11, 12):
            assert all(torch.equal(hc2.layers[l][b].permute(2, 0, 1, 3), wpools[l][b]) for l in range(2))
        with patch_engine_cfg({CFG_STREAMS: "16"}):
            br.import_loaded(hc8, 800, {"default": [13]}, 10000)
        assert br._poisoned is None and br._active_io_conns == 0 and not br._active_io_blocks and all(torch.equal(wpools[l][13], hc8.layers[l][13].permute(2, 0, 1, 3)) for l in range(8))
        br._conn_only().close()
    finally:
        srv.shutdown()
        srv_t.join(timeout=2.0)

    entered, rel, calls = threading.Event(), threading.Event(), [0]

    class _FailFirstClient:
        def send_request(self, *_a, **_k):
            calls[0] += 1
            entered.set()
            assert rel.wait(5.0)
            raise TimeoutError("first failed")

    bp = NativePdBridge(("test", 1), client=_FailFirstClient())
    bp.configure(tp1_model_cfg(), "DECODE")
    e_first: List[BaseException] = []
    e_wait: List[BaseException] = []
    t1 = threading.Thread(target=lambda: _run_catch(e_first, lambda: bp.import_loaded(HostKvCache(capacity=4, layers=1), 1, {"default": [1]}, 10000)))
    t1.start()
    assert entered.wait(5.0)
    t2 = threading.Thread(target=lambda: _run_catch(e_wait, lambda: bp.import_loaded(HostKvCache(capacity=4, layers=1), 2, {"default": [1]}, 10000)))
    t2.start()
    while not bp._io_cv._waiters:
        time.sleep(0.005)
    rel.set()
    t1.join(5.0)
    t2.join(5.0)
    assert len(e_first) == 1 and type(e_first[0]) is TimeoutError and len(e_wait) == 1 and "native TPU PD import failed" in str(e_wait[0]) and calls[0] == 1
