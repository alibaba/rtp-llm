# -*- coding: utf-8 -*-
"""Shared fake doubles, sandboxes, and wire/input builders for engine CPU tests."""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import patch

from rtp_llm.tpu import protocol as p
from rtp_llm.tpu.worker.server import WorkerServer

_BF16_1_0, _BF16_2_0 = b"\x80\x3f", b"\x00\x40"


class FakeParallelismConfig:
    """Typed parallelism config double shared across multi-host SPMD and engine tests."""

    def __init__(
        self,
        *,
        tp_size: int = 1,
        dp_size: int = 1,
        pp_size: int = 1,
        ep_size: int = 1,
        world_size: int = 1,
        world_rank: int = 0,
        local_rank: int = 0,
        local_world_size: int = 1,
        tp_rank: int = 0,
        dp_rank: int = 0,
        pp_rank: int = 0,
        prefill_cp_config: Any = None,
        role_type: Any = None,
    ) -> None:
        self.tp_size = tp_size
        self.dp_size = dp_size
        self.pp_size = pp_size
        self.ep_size = ep_size
        self.world_size = world_size
        self.world_rank = world_rank
        self.local_rank = local_rank
        self.local_world_size = local_world_size
        self.tp_rank = tp_rank
        self.dp_rank = dp_rank
        self.pp_rank = pp_rank
        self.prefill_cp_config = prefill_cp_config
        self.role_type = role_type


class FakeQwen4ExpHost:
    """Shared host Qwen4Exp base double for Qwen3.8 NVFP4 and multimodal engine-face tests."""

    @classmethod
    def _create_config(cls, ckpt_path: str):
        cfg_file = Path(ckpt_path) / "config.json"
        raw = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
        cfg = SimpleNamespace(
            ckpt_path=ckpt_path,
            model_type="qwen4_exp",
            mm_model_config=SimpleNamespace(is_multimodal=False, include_sep_tokens=False),
            language_model_only=bool(raw["language_model_only"] if "language_model_only" in raw else False),
        )
        cls._parse_mm_config(raw, cfg)
        return cfg

    @classmethod
    def _parse_mm_config(cls, config_json, config):
        if config.language_model_only:
            config.mm_model_config.is_multimodal = False
            return
        config.mm_model_config.include_sep_tokens = True
        config.mm_model_config.is_multimodal = True

    @classmethod
    def _parse_normalization_config(cls, config_json, config):
        del config_json
        config.has_post_decoder_layernorm = True

    @classmethod
    def configure_engine_config(cls, engine_config, model_config):
        del model_config
        engine_config.qwen4_hook_called = True

    @classmethod
    def _post_build_model_config(cls, model_config):
        model_config.qwen4_post_called = True


class HostKvCache:
    """Shared host-side CPU MHA KV cache double with static get_seq_size_per_block."""

    def __init__(
        self,
        capacity: int = 9,
        layers: int = 2,
        heads: int = 2,
        tokens: int = 4,
        dim: int = 128,
        tag: str = "default",
        groups: int = 1,
        *,
        seq_size_per_block: int = 0,
        fill_pattern: bool = False,
    ) -> None:
        import torch

        self.layer_count = layers
        self.tag = tag
        self.groups = groups
        self._seq_size_per_block = int(seq_size_per_block)
        if fill_pattern:
            n_el = capacity * 2 * heads * tokens * dim
            self.layers = [
                torch.arange(n_el, dtype=torch.int32)
                .remainder(97)
                .reshape(capacity, 2, heads, tokens, dim)
                .to(torch.bfloat16)
                for _ in range(layers)
            ]
        else:
            self.layers = [torch.zeros(capacity, 2, heads, tokens, dim, dtype=torch.bfloat16) for _ in range(layers)]

    def get_layer_cache_groups(self, layer: int):
        return [
            SimpleNamespace(tag=self.tag, kv_cache_base=self.layers[layer], kv_scale_base=None, index=layer)
            for _ in range(self.groups)
        ]

    def get_seq_size_per_block(self, _tag: str = "") -> int:
        return self._seq_size_per_block


def start_loopback_worker_server(runner_factory, *, max_connections: int = 4):
    """Start a real TCP loopback WorkerServer on an ephemeral port and return ``(srv, thread, port)``."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    srv = WorkerServer(host="127.0.0.1", port=port, runner_factory=runner_factory, max_connections=max_connections)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    deadline = time.time() + 10.0
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return srv, th, port
        except OSError:
            time.sleep(0.05)
    srv.shutdown()
    th.join(timeout=2.0)
    raise RuntimeError("WorkerServer did not start")


class _FakeTpuProxyModel:
    instances: list = []

    def __init__(
        self,
        model_config,
        parallelism_config,
        weight,
        max_generate_batch_size=None,
        fmha_config=None,
        py_hw_kernel_config=None,
        device_resource_config=None,
        worker_addr=None,
        gen_num_per_circle=None,
        kda_state_slots=None,
        kda_dp_size=1,
        kda_mla_num_blocks=0,
        kda_page_sharded=False,
        kda_delegate_to_worker=False,
        kv_cache_tag=None,
        kv_cache_head_dim=None,
        capture_aux_hidden=False,
        native_pd_layout=None,
        native_pd_tags=None,
        native_pd_tag_map=None,
        native_pd_expected_block_bytes=None,
        supports_pd_prefix_cache=False,
    ):
        del fmha_config, py_hw_kernel_config, device_resource_config
        self.model_config, self.parallelism_config, self.weight = model_config, parallelism_config, weight
        self.max_generate_batch_size, self.gen_num_per_circle = max_generate_batch_size, gen_num_per_circle
        self.kda_state_slots, self.kda_dp_size, self.kda_mla_num_blocks = kda_state_slots, kda_dp_size, kda_mla_num_blocks
        self.kda_page_sharded, self.kda_delegate_to_worker = kda_page_sharded, kda_delegate_to_worker
        self.kv_cache_tag, self.kv_cache_head_dim, self.capture_aux_hidden = kv_cache_tag, kv_cache_head_dim, capture_aux_hidden
        self.native_pd_layout, self.native_pd_tags = native_pd_layout, native_pd_tags
        self.native_pd_tag_map, self.native_pd_expected_block_bytes = native_pd_tag_map, native_pd_expected_block_bytes
        self.supports_pd_prefix_cache = bool(supports_pd_prefix_cache)
        self.worker_addr, self._native_pd_bridge, self._client = worker_addr, None, None
        self._worker_addr = worker_addr or ("127.0.0.1", 9790)
        type(self).instances.append(self)


class _FakeWorkerClient:
    instances: list = []
    next_state: dict = {}

    def __init__(self, host, port):
        self.host, self.port, self.closed = host, port, False
        type(self).instances.append(self)

    def state(self):
        return dict(type(self).next_state)

    def close(self):
        self.closed = True


class FakeWorkerClient(p.WorkerClient):
    """Unified in-memory WorkerClient double for handler-dict, async-depth, mixed-PD, and MTP tests."""

    def __init__(
        self,
        handlers: Optional[Dict[str, Callable[[Dict[str, Any]], Any]]] = None,
        *,
        respond_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        max_in_flight: int = 2,
        proto_v2: bool = True,
        hidden_dim: int = 4,
        hidden_wire: Optional[Tuple[bytes, str, List[int]]] = None,
        aux_wire: Optional[Tuple[bytes, str, List[int]]] = None,
        device_handles: bool = False,
    ) -> None:
        super().__init__("127.0.0.1", 9790)
        self.handlers = dict(handlers) if handlers is not None else None
        self._respond_fn, self.max_in_flight, self._proto_v2 = respond_fn, int(max_in_flight), proto_v2
        self.hidden_dim = int(hidden_wire[2][-1]) if hidden_wire is not None else int(hidden_dim)
        self.hidden_wire, self.aux_wire, self._device_handles = hidden_wire, aux_wire, device_handles
        self.calls: List[Tuple[str, Dict[str, Any]]] = []
        self.payloads, self.submits, self.v1_forwards, self.mtp_propose_calls, self.mtp_commit_calls = [], [], [], [], []
        self.pending: Dict[int, Tuple[Dict[str, Any], Optional[Dict[str, Any]]]] = {}
        self.pending_submits = self.max_observed = self.resets = self._seq = 0

    def connect(self) -> None:
        raise AssertionError("FakeWorkerClient must never touch the network")

    def method_inputs(self, method: str) -> List[Dict[str, Any]]:
        return [pr["inputs"] if "inputs" in pr else pr for m, pr in self.calls if m == method]

    def _wire_out(self, inp: Dict[str, Any]) -> Dict[str, Any]:
        if self._respond_fn is not None:
            return self._respond_fn(inp)
        if self.hidden_wire is not None:
            return {"hidden_states": self.hidden_wire, **({p.AUX_HIDDEN_STATES_KEY: self.aux_wire} if self.aux_wire is not None else {})}
        n = sum((inp[p.INPUT_Q_LENS] if p.INPUT_Q_LENS in inp else None) or []) or len((inp[p.INPUT_TOKEN_IDS] if p.INPUT_TOKEN_IDS in inp else None) or []) or 1
        return {"hidden_states": (_BF16_1_0 * n * self.hidden_dim, "bfloat16", [n, self.hidden_dim])}

    def send_request(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None) -> Any:
        del timeout
        params = dict(params or {})
        self.calls.append((method, params))
        if self.handlers is not None:
            handler = self.handlers[method] if method in self.handlers else None
            assert handler is not None, f"unexpected RPC method {method!r}"
            if method == p.METHOD_FORWARD_SUBMIT:
                self.pending_submits += 1
                if self.pending_submits > self.max_in_flight:
                    raise p.WorkerRemoteError(f"forward_submit failed on worker: InFlightLimitError: in-flight 1 >= max {self.max_in_flight}")
            try:
                return handler(params)
            finally:
                if method == p.METHOD_FORWARD_FETCH:
                    self.pending_submits -= 1
        if method == p.METHOD_HEALTH:
            return {"pid": 1, "ok": True, "protocol_version": p.PROTOCOL_VERSION_V2 if self._proto_v2 else 1}
        if method == p.METHOD_FORWARD:
            inp = dict(params["inputs"])
            self.payloads.append(inp)
            self.v1_forwards.append(inp)
            return self._wire_out(inp)
        if method == p.METHOD_FORWARD_SUBMIT:
            if len(self.pending) >= self.max_in_flight:
                raise p.WorkerRemoteError("forward_submit failed on worker: InFlightLimitError")
            self._seq += 1
            h, inp = self._seq, dict(params["inputs"])
            self.payloads.append(inp)
            self.submits.append(inp)
            self.pending[h] = (inp, self._respond_fn(inp) if self._respond_fn is not None else None)
            self.max_observed = max(self.max_observed, len(self.pending))
            rows = len((inp[p.INPUT_TOKEN_IDS] if p.INPUT_TOKEN_IDS in inp else None) or [1])
            return {"handle": h, "in_flight": len(self.pending), "queue_ahead": len(self.pending) - 1, "shape": [rows, self.hidden_dim], "dtype": "bfloat16", "bucket": f"seq{rows}", "mode": inp[p.INPUT_MODE] if p.INPUT_MODE in inp else p.MODE_DECODE, **({p.DEVICE_HIDDEN_HANDLE_KEY: h} if self._device_handles else {})}
        if method == p.METHOD_FORWARD_FETCH:
            h = int(params["handle"])
            inp, pre = self.pending.pop(h)
            base = {"ready": True, "handle": h, "in_flight": len(self.pending), "unconfirmed": len(self.pending), **({p.DEVICE_HIDDEN_HANDLE_KEY: h} if self._device_handles else {})}
            if "skip_wire_hidden" in inp and inp["skip_wire_hidden"]:
                return {**base, p.WIRE_HIDDEN_SKIPPED_KEY: True, "timings_us": {"enqueue_to_ready_us": 100, "d2h_to_wire_us": 0}}
            if pre is not None:
                return {**base, "timings_us": {}, **pre}
            if self.hidden_wire is not None:
                return {**base, "timings_us": {"enqueue_to_ready_us": 100, "d2h_to_wire_us": 10}, **self._wire_out(inp)}
            return {**base, "hidden_states": (bytes([h & 0xFF, 0x3F]) * self.hidden_dim, "bfloat16", [1, self.hidden_dim]), "timings_us": {"enqueue_to_ready_us": 200, "d2h_to_wire_us": 50}}
        if method == p.METHOD_FORWARD_RESET:
            self.resets += 1
            dropped = list(self.pending)
            self.pending.clear()
            return {"dropped": dropped, "stats_before": {}, "poisoned_before": False, "runner_rebuild_required": False}
        if method == p.METHOD_MTP_PROPOSE:
            inp = dict(params["inputs"])
            self.mtp_propose_calls.append(inp)
            seeds = list(inp[p.MTP_INPUT_SEED_TOKENS])
            return {"draft_tokens": [[s, s] for s in seeds], "draft_hiddens": (_BF16_1_0 * len(seeds) * self.hidden_dim, "bfloat16", [len(seeds), 1, self.hidden_dim]), "kv_lens_after": list(inp[p.MTP_INPUT_DRAFT_KV_LENS])}
        if method == p.METHOD_MTP_COMMIT:
            inp = dict(params["inputs"])
            self.mtp_commit_calls.append(inp)
            b = len(inp[p.MTP_INPUT_ACCEPTED_TOKENS])
            return {"hiddens": (_BF16_2_0 * b * self.hidden_dim, "bfloat16", [b, self.hidden_dim]), "hidden_lens": [1] * b, "first_proposal": [7] * b, "last_hidden": (_BF16_1_0 * b * self.hidden_dim, "bfloat16", [b, self.hidden_dim])}
        if method == p.METHOD_MTP_COMMIT_AND_PROPOSE:
            inp = dict(params["inputs"])
            acc, k = inp[p.MTP_INPUT_ACCEPTED_TOKENS], int(inp[p.MTP_INPUT_NUM_TOKENS])
            return {"draft_tokens": [[7 + i + j for j in range(k)] for i in range(len(acc))], "first_proposal": [7 + i for i in range(len(acc))], "kv_lens_after": [int(x) + len(acc[i]) + k - 1 for i, x in enumerate(inp[p.MTP_INPUT_DRAFT_KV_LENS])], "hidden_lens": [len(r) for r in acc], "wire_hiddens_skipped": bool(inp[p.MTP_INPUT_SKIP_WIRE_HIDDENS] if p.MTP_INPUT_SKIP_WIRE_HIDDENS in inp else False)}
        if method == p.METHOD_MTP_ROUND_SUBMIT:
            inp = dict(params["inputs"])
            self._seq += 1
            return {"handle": self._seq, "in_flight": self._seq, "queue_ahead": self._seq - 1, "batch": len(inp[p.MTP_INPUT_ACCEPTED_TOKENS]), "num_tokens": int(inp[p.MTP_INPUT_NUM_TOKENS]), p.DEVICE_HIDDEN_HANDLE_KEY: 100 + self._seq}
        if method == p.METHOD_MTP_ROUND_FETCH:
            return {"ready": True, "handle": int(params["handle"]), "in_flight": 0, "unconfirmed": 0, "timings_us": {"enqueue_to_ready_us": 50, "materialize_us": 10}, "result": {"draft_tokens": [[11, 12, 13]], "first_proposal": [11], "kv_lens_after": [9], "hidden_lens": [2], "wire_hiddens_skipped": True}}
        raise AssertionError(f"unexpected RPC method {method!r}")


def submit_ack(handle: int = 1, *, shape: Tuple[int, int] = (1, 2560), bucket: str = "seq1", mode: str = "decode") -> Dict[str, Any]:
    return {"handle": handle, "in_flight": 1, "queue_ahead": 0, "shape": list(shape), "dtype": "bfloat16", "bucket": bucket, "mode": mode}

def fetch_ack(handle: int = 1) -> Dict[str, Any]:
    return {"ready": True, "handle": handle, "hidden_states": (b"\x01\x02" * 2560, "bfloat16", [1, 2560]), "in_flight": 0, "unconfirmed": 0, "timings_us": {"enqueue_to_ready_us": 4100, "d2h_to_wire_us": 180}}

def decode_payload(**ov: Any) -> Dict[str, Any]:
    return {"token_ids": [7], "positions": [9], "seq_lens": [8], "block_tables": [[1]], "cu_seqlens": [0, 1], "q_lens": [1], "mode": p.MODE_DECODE, **ov}

def v2_handlers(**ov: Any) -> Dict[str, Callable[[Dict[str, Any]], Any]]:
    return {p.METHOD_HEALTH: lambda _p: {"pid": 1, "protocol_version": p.PROTOCOL_VERSION_V2}, p.METHOD_FORWARD_SUBMIT: lambda _p: submit_ack(), p.METHOD_FORWARD_FETCH: lambda _p: fetch_ack(), **ov}

def rpc_methods(client: FakeWorkerClient) -> List[str]:
    return [m for m, _ in client.calls]


class FakePdBridge:
    def __init__(self, enabled: bool = False) -> None:
        self.enabled, self.supports_async, self.forwards = enabled, False, []

    def forward(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self.forwards.append(payload)
        return {"hidden_states": (b"\x02\x03", "bfloat16", [1, 1])}


class SpawnFakeClient:
    def __init__(self, host, port, timeout, behavior, counter):
        self.host, self.port, self.timeout, self.behavior, self._counter = host, port, timeout, dict(behavior), counter
        self.health_calls, self.init_configs, self.closed = 0, [], False

    def health(self):
        self.health_calls += 1
        self._counter["health"] += 1
        mode, pid = (self.behavior["health"] if "health" in self.behavior else "ok"), (self.behavior["health_pid"] if "health_pid" in self.behavior else 4242)
        if mode == "ok" or (mode == "raise_then_ok" and self._counter["health"] > 2):
            return {"pid": pid, "jax_version": "0.11.2", "devices": 1, "protocol_version": 1}
        raise p.WorkerError(f"conn refused ({self.host}:{self.port})")

    def init(self, config, timeout=None):
        del timeout
        self.init_configs.append(dict(config))
        if ("init" in self.behavior and self.behavior["init"] == "raise"):
            raise p.WorkerRemoteError("init failed on worker: RuntimeError: boom in jax init")
        if ("init" in self.behavior and self.behavior["init"] == "die_after_reply"):
            FakePopen.instances[0].exit_code = 1
        return {"runner": "Qwen3Runner", "protocol_version": 1, "kv_pool": None, "state": {}}

    def close(self):
        self.closed = True


class SpawnClientFactory:
    def __init__(self, behavior):
        self.behavior, self.clients, self.counter = dict(behavior), [], {"health": 0}

    def __call__(self, host, port, timeout):
        c = SpawnFakeClient(host, port, timeout, self.behavior, self.counter)
        self.clients.append(c)
        return c


def make_attn_stub(is_prefill: bool, *, inp=None, pref=None, seq=None, blks=None, writer=None, cs=None) -> SimpleNamespace:
    return SimpleNamespace(
        is_prefill=is_prefill, is_target_verify=False, input_lengths=inp, prefix_lengths=pref,
        sequence_lengths=seq, kv_cache_kernel_block_id=blks, kv_cache_block_id=blks,
        cache_store_inputs=cs, cache_store_writer=writer,
    )


def make_proxy_stub(
    proxy_cls: type,
    *,
    client: Any = None,
    bridge: Any = None,
    async_forward: Any = None,
    addr: Tuple[str, int] = ("127.0.0.1", 9790),
    page_size: int = 128,
    kv_tag: Optional[str] = None,
    capture_aux: bool = False,
    supports_mixed_pd_step: Optional[bool] = None,
    supports_pd_prefix_cache: bool = False,
    _client_forward: Any = None,
    _extra_payload_inputs: Any = None,
    _kv_cache_head_dim: Optional[int] = None,
    _native_pd_tags: Any = None,
    _native_pd_tag_map: Any = None,
    _native_pd_layout: Any = None,
    _native_pd_expected_block_bytes: Any = None,
    gen_num_per_circle: Optional[int] = None,
    _dspark_phase: Optional[str] = None,
    _dspark_seed_hiddens_handle: Optional[int] = None,
    config: Any = None,
) -> Any:
    px = object.__new__(proxy_cls)
    px._worker_addr, px._client, px._async_forward, px._native_pd_bridge = addr, client, async_forward, bridge
    px._forward_transport, px._kv_cache_tag, px._page_size, px.kv_cache = None, kv_tag, page_size, None
    px._tp_size, px._world_size, px._world_rank, px._tp_rank, px._capture_aux_hidden = 1, 1, 0, 0, capture_aux
    px._kv_cache_head_dim = _kv_cache_head_dim
    px._native_pd_tags = _native_pd_tags
    px._native_pd_tag_map = _native_pd_tag_map
    px._native_pd_layout = _native_pd_layout
    px._native_pd_expected_block_bytes = _native_pd_expected_block_bytes
    px.supports_pd_prefix_cache = supports_pd_prefix_cache
    px.config = config
    if supports_mixed_pd_step is not None:
        px.supports_mixed_pd_step = supports_mixed_pd_step
    if _client_forward is not None:
        px._client_forward = _client_forward
    if _extra_payload_inputs is not None:
        px._extra_payload_inputs = _extra_payload_inputs
    if gen_num_per_circle is not None:
        px.gen_num_per_circle = gen_num_per_circle
    if _dspark_phase is not None:
        px._dspark_phase = _dspark_phase
    if _dspark_seed_hiddens_handle is not None:
        px._dspark_seed_hiddens_handle = _dspark_seed_hiddens_handle
    return px


def ensure_ops_stub(repo_root: Path) -> None:
    if not (repo_root / "rtp_llm" / "models_py" / "kernels" / "cuda" / "quant_layouts.py").is_file():
        ql_name = "rtp_llm.models_py.kernels.cuda.quant_layouts"
        if ql_name not in sys.modules:
            for pkg_name in ("rtp_llm.models_py", "rtp_llm.models_py.kernels", "rtp_llm.models_py.kernels.cuda"):
                if pkg_name not in sys.modules:
                    pkg = types.ModuleType(pkg_name)
                    pkg.__path__ = [str(repo_root.joinpath(*pkg_name.split(".")))]
                    sys.modules[pkg_name] = pkg
            ql = types.ModuleType(ql_name)
            ql.FP4_BLOCK = 16
            ql.convert_fp8_moe_to_fp4_ue8m0 = None
            ql.quantize_moe_weight_to_fp4_ue8m0 = None
            sys.modules[ql_name] = ql
    if "rtp_llm.ops" in sys.modules or (repo_root / "rtp_llm" / "libs" / "libth_transformer_config.so").exists():
        return
    if not (os.environ.get("TEST_SRCDIR") or os.environ.get("RUNFILES_DIR")):
        b = repo_root / "bazel-bin"
        if b.is_dir() and any(next(b.glob(pat), None) is not None for pat in ("libth_transformer_config.so", "*/libth_transformer_config.so", "*/*/libth_transformer_config.so")):
            return
    ops = types.ModuleType("rtp_llm.ops")
    ops.__getattr__ = lambda _n: None
    sys.modules["rtp_llm.ops"] = ops
    if "rtp_llm" in sys.modules:
        sys.modules["rtp_llm"].ops = ops


class FakeGptBase:
    def __init__(self, model_config=None, parallelism_config=None, weight=None, **kw):
        self.model_config, self.parallelism_config, self.weight = model_config, parallelism_config, weight
        self.max_generate_batch_size = kw["max_generate_batch_size"] if "max_generate_batch_size" in kw else None
        self.fmha_config = kw["fmha_config"] if "fmha_config" in kw else None
        self.hw_kernel_config = kw["py_hw_kernel_config"] if "py_hw_kernel_config" in kw else None
        self.device_resource_config = kw["device_resource_config"] if "device_resource_config" in kw else None

    def _disable_capture_context(self):
        pass


class FakeOutputs:
    def __init__(self, hidden_states=None, mtp_target_hidden_states=None):
        self.hidden_states, self.mtp_target_hidden_states, self.pp_intermediates = hidden_states, mtp_target_hidden_states, {}
        self.logits, self.sampled_tokens, self.sampled_probs = None, None, None


class FakeWriter:
    def __init__(self, events=None):
        self.writes, self.events = [], events

    def write(self, inputs, layer_kv):
        self.writes.append((inputs, layer_kv))
        if self.events is not None:
            self.events.append(f"write:{layer_kv.index}")


class LoopbackSock:
    def __init__(self, handler) -> None:
        self._handler, self.settimeout_values, self._inbox = handler, [], b""
        self.shutdown_called = False
        self.closed = False

    def settimeout(self, value) -> None:
        self.settimeout_values.append(value)

    def sendall(self, data: bytes) -> None:
        self._inbox += p.encode_frame(p.encode_response(self._handler(p.decode_request(data[p.HEADER_SIZE :]))))

    def recv(self, n: int) -> bytes:
        assert self._inbox
        chunk, self._inbox = self._inbox[:n], self._inbox[n:]
        return chunk

    def shutdown(self, _how: int = 0) -> None:
        self.shutdown_called = True

    def close(self) -> None:
        self.closed = True


def loopback_client(runner) -> p.WorkerClient:
    srv = WorkerServer()
    srv._runner = runner
    c = p.WorkerClient("127.0.0.1", 1)
    c._sock = LoopbackSock(srv._handle_request)
    return c


@contextlib.contextmanager
def patch_engine_cfg(mapping: Optional[Dict[str, Any]] = None):
    from rtp_llm.tpu.engine.config import engine_config as eng_cfg
    state = dict(mapping or {})
    with patch.object(eng_cfg, "active_engine_config", lambda cfg=None: dict(cfg) if cfg is not None else dict(state)):
        yield state


def tp1_parallel_cfg(**ov: Any) -> SimpleNamespace:
    return SimpleNamespace(**{"tp_size": 1, "ep_size": 1, "dp_size": 1, "pp_size": 1, "prefill_cp_config": None, "world_size": 1, "world_rank": 0, "local_rank": 0, "tp_rank": 0, "dp_rank": 0, "pp_rank": 0, "role_type": None, **ov})


def kv_cache_cfg(**ov: Any) -> SimpleNamespace:
    return SimpleNamespace(**{"seq_size_per_block": 128, "kernel_seq_size_per_block": 128, "test_block_num": 64, "linear_pool_blocks": 0, "swa_pool_blocks": 0, "memory_cache_size_mb": 0, "disk_cache_paths": "", "reuse_cache": False, "enable_memory_cache": False, "enable_disk_cache": False, "enable_remote_cache": False, **ov})


def tp1_model_cfg(**cache_ov: Any) -> SimpleNamespace:
    return SimpleNamespace(parallelism_config=tp1_parallel_cfg(), kv_cache_config=kv_cache_cfg(**cache_ov), py_model=None)


def bf16_wire(tensor) -> Tuple[bytes, str, List[int]]:
    import torch
    return (bytes(tensor.detach().to(torch.bfloat16).contiguous().view(torch.uint8).reshape(-1).tolist()), "bfloat16", [int(d) for d in tensor.shape])


def make_py_inputs(
    input_ids,
    attention_inputs,
    *,
    combo_position_ids=None,
    input_hiddens=None,
    multimodal_inputs=None,
    embedding_inputs=None,
    compute_lm_head: bool = False,
    return_sampled_tokens: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        input_ids=input_ids,
        attention_inputs=attention_inputs,
        combo_position_ids=combo_position_ids,
        input_hiddens=input_hiddens,
        multimodal_inputs=multimodal_inputs,
        embedding_inputs=embedding_inputs,
        capture_hidden_states=False,
        need_all_logits=False,
        need_all_hidden_states=False,
        compute_lm_head=compute_lm_head,
        return_sampled_tokens=return_sampled_tokens,
    )


class EnvSandbox:
    def __init__(self, **overrides):
        self._overrides, self._backup = {k: str(v) for k, v in overrides.items()}, None

    def __enter__(self):
        self._backup = dict(os.environ)
        for k in [k for k in os.environ if k.startswith(("TPU_", "RTP_")) or k == "LOG_DIR"]:
            del os.environ[k]
        os.environ.update(self._overrides)
        return os.environ

    def __exit__(self, *exc):
        os.environ.clear()
        os.environ.update(self._backup)
        return False


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakePopen:
    instances, _pending_exit_code, _pending_hang, _pending_unkillable, _pending_log_line = [], None, False, False, ""

    def __init__(self, argv, env=None, stdout=None, stderr=None, cwd=None, close_fds=True, **_kw):
        del stderr, cwd, close_fds
        self.argv, self.env, self.stdout, self.pid = list(argv), dict(env or {}), stdout, 4242
        self.terminated, self.killed, self.wait_calls = False, False, 0
        self.exit_code, self.hang, self.unkillable = FakePopen._pending_exit_code, FakePopen._pending_hang, FakePopen._pending_unkillable
        if FakePopen._pending_log_line and stdout is not None:
            stdout.write((FakePopen._pending_log_line + "\n").encode("utf-8"))
            stdout.flush()
        FakePopen.instances.append(self)

    def poll(self):
        return self.exit_code

    @property
    def returncode(self):
        return self.exit_code

    def terminate(self):
        self.terminated = True
        if not self.hang:
            self.exit_code = 0

    def kill(self):
        self.killed = True
        if not self.unkillable:
            self.exit_code = -9

    def wait(self, timeout=None):
        self.wait_calls += 1
        if self.exit_code is None:
            raise subprocess.TimeoutExpired(cmd=" ".join(self.argv), timeout=timeout)
        return self.exit_code
