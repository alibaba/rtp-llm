# -*- coding: utf-8 -*-
"""Multi-host SPMD lockstep coordinator runner (L3)."""

from __future__ import annotations

from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .. import protocol
from .._spmd_parse import parse_peer_addrs
from .runtime import async_chain as ad
from .server import RunnerBase
from .server_helpers import _resolve_runner_factory
from .spmd_async_proxy import (
    _SpmdAsyncChainProxy, _SpmdHandleProxyMixin, _SpmdSpecPipelineProxy,
    _peer_inputs_for_rank, _peer_mtp_commit_and_propose, _peer_mtp_round_fetch, _peer_mtp_round_submit,
)

LOGGER = logging.getLogger("rtp_llm.tpu.worker.multi_node_spmd")
_DEFAULT_COORDINATOR_TIMEOUT_S = 1800.0
_DEFAULT_HEALTH_POLL_S = 0.25

__all__ = [
    "SpmdCoordinatorRunner", "_SpmdAsyncChainProxy", "_SpmdHandleProxyMixin", "_SpmdSpecPipelineProxy",
    "_peer_mtp_commit_and_propose", "_peer_mtp_round_fetch", "_peer_mtp_round_submit",
]


def _close_quietly(client: Any) -> None:
    if client is None:
        return
    try:
        client.close()
    except Exception:  # noqa: BLE001
        pass


def _default_client_factory(host: str, port: int, timeout: float) -> protocol.WorkerClient:
    return protocol.WorkerClient(host, port, timeout=timeout)


class SpmdCoordinatorRunner(RunnerBase):
    """Lockstep multi-host SPMD coordinator running rank 0 locally and ranks 1..N-1 remotely."""

    name = "spmd"
    forwards_wait_for_completion: bool = True
    _forwards_wait_for_completion: bool = True
    accepts_kv_tag: bool = True
    supports_kv_wire: bool = True
    manages_peer_device_handles: bool = True

    _clients: List[Any] = []
    _executor: Optional[ThreadPoolExecutor] = None
    _async_proxy: Optional[_SpmdAsyncChainProxy] = None
    _spec_proxy: Optional[_SpmdSpecPipelineProxy] = None
    _lock: Optional[threading.RLock] = None
    _local_lock: Optional[threading.Lock] = None
    _local_runner: Any = None
    _closed: bool = False
    _local_runner_closed: bool = False

    def __init__(
        self, config: Dict[str, Any], *,
        local_runner_factory: Optional[Callable[[Dict[str, Any]], RunnerBase]] = None,
        client_factory: Optional[Callable[[str, int, float], Any]] = None,
        sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(config)
        self._base_config = dict(config)
        self._peer_addrs: List[Tuple[str, int]] = list(parse_peer_addrs(config["spmd_peer_addrs"] if "spmd_peer_addrs" in config else None, what="spmd_peer_addrs"))
        raw_num = config["jax_num_processes"] if "jax_num_processes" in config else None
        self._num_processes = int(raw_num) if raw_num is not None else (len(self._peer_addrs) + 1)
        if self._num_processes <= 1:
            raise ValueError(f"SpmdCoordinatorRunner requires jax_num_processes > 1, got {self._num_processes}")
        if len(self._peer_addrs) != self._num_processes - 1:
            raise ValueError(f"spmd_peer_addrs count ({len(self._peer_addrs)}) must equal jax_num_processes - 1 ({self._num_processes - 1})")
        raw_pid = config["jax_process_id"] if "jax_process_id" in config else 0
        self._process_id = int(0 if raw_pid is None else raw_pid)
        if self._process_id != 0:
            raise ValueError(f"SpmdCoordinatorRunner must run on jax_process_id=0, got {self._process_id}")
        self._inner_runner_spec = str((config["inner_runner"] if "inner_runner" in config else None) or "qwen38")
        raw_timeout = config["spmd_coordinator_timeout_s"] if "spmd_coordinator_timeout_s" in config else None
        self._timeout_s = float(raw_timeout) if raw_timeout is not None else _DEFAULT_COORDINATOR_TIMEOUT_S
        if self._timeout_s <= 0:
            raise ValueError(f"spmd_coordinator_timeout_s must be > 0, got {self._timeout_s}")
        self._rpc_timeout_s = float((config["spmd_rpc_timeout_s"] if "spmd_rpc_timeout_s" in config else None) or self._timeout_s)
        self._poll_s = float((config["spmd_health_poll_s"] if "spmd_health_poll_s" in config else None) or _DEFAULT_HEALTH_POLL_S)
        self._sleep, self._clock = sleep, clock
        self._client_factory = client_factory or _default_client_factory
        self._local_runner_factory = local_runner_factory or _resolve_runner_factory(self._inner_runner_spec)
        local_cfg = {k: v for k, v in self._base_config.items() if k not in ("spmd_peer_addrs", "inner_runner")}
        local_cfg["jax_process_id"], local_cfg["jax_num_processes"] = 0, self._num_processes
        self._local_config: Dict[str, Any] = local_cfg
        self.kv_pool: Any = None
        self._kv_pool_factory: Optional[Callable[[Any], Any]] = None
        self._local_runner: RunnerBase = self._local_runner_factory(local_cfg)
        self._clients, self._executor = [], None
        self._async_proxy, self._spec_proxy = None, None
        self._initialized = self._closed = self._local_runner_closed = self._tainted = False
        self._tainted_reason: Optional[str] = None
        self._lock, self._local_lock = threading.RLock(), threading.Lock()

    def _mark_tainted(self, reason: str) -> None:
        assert self._lock is not None
        with self._lock:
            if not self._tainted:
                self._tainted, self._tainted_reason = True, str(reason)

    def _require_not_tainted(self, op_name: str) -> None:
        assert self._lock is not None
        with self._lock:
            if self._tainted:
                raise RuntimeError(
                    f"SpmdCoordinatorRunner is tainted ({self._tainted_reason}); refusing {op_name!r} — close and re-init coordinator"
                )

    @property
    def supports_mixed_pd_step(self) -> bool: return bool(self._local_runner.supports_mixed_pd_step)
    @property
    def spec_cache(self) -> Any: return ad.resolve_runner_spec_cache(self._local_runner)
    @property
    def has_fused_mtp(self) -> bool: return bool(self._local_runner.has_fused_mtp)
    @property
    def has_mtp_pair(self) -> bool: return bool(self._local_runner.has_mtp_pair)
    @property
    def has_mtp_round_dispatch(self) -> bool: return bool(self._local_runner.has_mtp_round_dispatch)
    @property
    def has_async_reset_hook(self) -> bool: return bool(self._local_runner.has_async_reset_hook)

    @property
    def async_chain(self) -> Optional[ad.AsyncForwardChain]:
        if self._async_proxy is not None:
            return self._async_proxy
        local_chain = self._local_runner.async_chain
        if local_chain is not None and ad.AsyncForwardChain in type(local_chain).__mro__:
            self._async_proxy = _SpmdAsyncChainProxy(self, local_chain)
            return self._async_proxy
        return None

    @property
    def spec_pipeline(self) -> Optional[ad.AsyncSpecPipeline]:
        if self._spec_proxy is not None:
            return self._spec_proxy
        local_pipe = self._local_runner.spec_pipeline
        if local_pipe is None and self._local_runner.has_mtp_round_dispatch:
            local_pipe = ad.resolve_runner_spec_pipeline(self._local_runner)
        if local_pipe is not None and ad.AsyncSpecPipeline in type(local_pipe).__mro__:
            self._spec_proxy = _SpmdSpecPipelineProxy(self, local_pipe)
            return self._spec_proxy
        return None

    @spec_pipeline.setter
    def spec_pipeline(self, pipe: Optional[ad.AsyncSpecPipeline]) -> None:
        if pipe is None:
            self._spec_proxy = None
        elif _SpmdSpecPipelineProxy in type(pipe).__mro__:
            self._spec_proxy = pipe
        else:
            self._spec_proxy = _SpmdSpecPipelineProxy(self, pipe)

    def _ensure_executor(self) -> ThreadPoolExecutor:
        assert self._lock is not None
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=self._num_processes, thread_name_prefix="spmd-coord")
            return self._executor

    def _wait_peer_health(self, host: str, port: int, rank: int, stop_event: threading.Event) -> Any:
        deadline, last_err = self._clock() + self._timeout_s, None
        while not stop_event.is_set():
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise TimeoutError(f"SPMD peer rank={rank} ({host}:{port}) did not become healthy within {self._timeout_s}s (last error: {last_err})")
            client = self._client_factory(host, port, min(self._rpc_timeout_s, max(0.5, remaining)))
            try:
                client.health()
                if stop_event.is_set():
                    _close_quietly(client)
                    return None
                return client
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                _close_quietly(client)
            delay = min(self._poll_s, max(0.01, deadline - self._clock()))
            if self._sleep is time.sleep:
                stop_event.wait(delay)
            else:
                self._sleep(delay)
        return None

    def _build_peer_init_config(self, rank: int) -> Dict[str, Any]:
        cfg = {k: v for k, v in self._base_config.items() if k not in ("spmd_peer_addrs", "inner_runner")}
        cfg["jax_process_id"], cfg["jax_num_processes"] = rank, self._num_processes
        return cfg

    def _shutdown_executor_nowait(self) -> None:
        if self._lock is None:
            return
        with self._lock:
            if self._executor is not None:
                self._executor.shutdown(wait=False, cancel_futures=True)
                self._executor = None

    def init(self) -> None:
        executor = self._ensure_executor()
        assert self._lock is not None and self._local_lock is not None
        with self._lock:
            self._tainted, self._tainted_reason = False, None
            if self._local_runner_closed:
                self._local_runner = self._local_runner_factory(self._local_config)
                self._local_runner_closed = False
            self._closed = False
            self._async_proxy, self._spec_proxy = None, None
        self._local_runner.kv_pool = self.kv_pool

        stop_health = threading.Event()
        health_futs = [executor.submit(self._wait_peer_health, host, port, rank, stop_health) for rank, (host, port) in enumerate(self._peer_addrs, start=1)]
        h_done, h_not_done = wait(health_futs, return_when=FIRST_EXCEPTION) if health_futs else (set(), set())
        clients_by_idx: Dict[int, Any] = {}
        first_health_exc: Optional[BaseException] = None
        for idx, fut in enumerate(health_futs):
            if fut in h_done:
                exc = fut.exception()
                if exc is not None:
                    first_health_exc = first_health_exc or exc
                elif (client := fut.result()) is not None:
                    clients_by_idx[idx] = client
        clients = [clients_by_idx[i] for i in range(len(health_futs)) if i in clients_by_idx]
        if first_health_exc is not None:
            stop_health.set()
            for fut in h_not_done:
                fut.cancel()
            self._shutdown_peers_quietly(clients)
            self._shutdown_executor_nowait()
            raise first_health_exc

        init_futs: List[Any] = []
        done: Any = set()
        rank0_abort = threading.Event()
        try:
            self._clients = clients

            def _init_rank0() -> None:
                from .runtime import distributed as _dist
                _dist.ensure_jax_distributed_initialized(self._local_config)
                assert self._local_lock is not None
                with self._local_lock:
                    if rank0_abort.is_set():
                        return
                    if self.kv_pool is None and self._kv_pool_factory is not None and "kv_pool" in self._local_config and self._local_config["kv_pool"] is not None:
                        self.kv_pool = self._kv_pool_factory(self._local_config["kv_pool"])
                    self._local_runner.kv_pool = self.kv_pool
                    self._local_runner.init()

            init_futs = [executor.submit(_init_rank0)] + [
                executor.submit(client.init, self._build_peer_init_config(rank), timeout=self._timeout_s)
                for rank, client in enumerate(self._clients, start=1)
            ]
            done, not_done = wait(init_futs, return_when=FIRST_EXCEPTION)
            first_init_exc = next((fut.exception() for fut in init_futs if fut in done and fut.exception() is not None), None)
            if first_init_exc is not None:
                for fut in not_done:
                    fut.cancel()
                raise first_init_exc
        except BaseException:
            rank0_abort.set()
            succeeded_peers = [
                c for idx, c in enumerate(clients)
                if idx + 1 < len(init_futs) and init_futs[idx + 1] in done and init_futs[idx + 1].exception() is None
            ]
            with self._local_lock:
                _close_quietly(self._local_runner)
                self._local_runner_closed = True
            self._shutdown_peers_quietly(clients, gang_shutdown_clients=succeeded_peers)
            self._clients = []
            self._shutdown_executor_nowait()
            raise

        self._initialized = True
        local_chain = self._local_runner.async_chain
        if local_chain is not None and ad.AsyncForwardChain in type(local_chain).__mro__:
            self._async_proxy = _SpmdAsyncChainProxy(self, local_chain)
        local_pipe = self._local_runner.spec_pipeline
        if local_pipe is not None and ad.AsyncSpecPipeline in type(local_pipe).__mro__:
            self._spec_proxy = _SpmdSpecPipelineProxy(self, local_pipe)

    def _shutdown_peers_quietly(
        self, clients: Optional[List[Any]] = None, *, gang_shutdown_clients: Optional[List[Any]] = None
    ) -> None:
        if gang_shutdown_clients:
            for client in gang_shutdown_clients:
                try:
                    client.gang_shutdown(timeout=2.0)
                except Exception:  # noqa: BLE001
                    pass
        for client in list(self._clients if clients is None else clients):
            _close_quietly(client)
        if clients is None:
            self._clients = []

    def _fanout_all(self, local_fn: Callable[[], Any], peer_fn: Callable[[Any], Any], *, op_name: str) -> List[Any]:
        return self._fanout_per_peer(local_fn, [peer_fn for _ in self._clients], op_name=op_name)

    def _fanout_per_peer(
        self, local_fn: Callable[[], Any], peer_fns: List[Callable[[Any], Any]], *, op_name: str
    ) -> List[Any]:
        if len(peer_fns) != len(self._clients):
            raise RuntimeError(f"{op_name}: expected {len(self._clients)} peers, got {len(peer_fns)}")
        executor = self._ensure_executor()
        futs = [executor.submit(local_fn)] + [executor.submit(fn, c) for c, fn in zip(self._clients, peer_fns)]
        rank_by_fut = {fut: rank for rank, fut in enumerate(futs)}
        remaining, results_by_rank, first_exc = set(futs), {}, None
        while remaining and first_exc is None:
            done, remaining = wait(remaining, return_when=FIRST_EXCEPTION)
            for fut in done:
                rank, exc = rank_by_fut[fut], fut.exception()
                if exc is not None:
                    first_exc = first_exc or exc
                    LOGGER.error("SPMD %s failed on rank %d: %s", op_name, rank, exc)
                else:
                    results_by_rank[rank] = fut.result()
        if first_exc is not None:
            for fut in remaining:
                fut.cancel()
            if op_name != "close":
                self._mark_tainted(f"partial {op_name} failure: {type(first_exc).__name__}: {first_exc}")
            raise first_exc
        return [results_by_rank[rank] for rank in range(len(futs))]

    def state(self) -> Dict[str, Any]:
        out = dict(self._local_runner.state())
        out["spmd_coordinator"] = {
            "inner_runner": self._inner_runner_spec, "jax_num_processes": self._num_processes,
            "jax_process_id": self._process_id, "peer_count": len(self._peer_addrs),
            "peer_addrs": [f"{h}:{p}" for h, p in self._peer_addrs], "initialized": self._initialized,
            "tainted": self._tainted, "tainted_reason": self._tainted_reason,
        }
        return out

    def load_weight_meta(self, names_and_shapes: List[Any]) -> None:
        self._fanout_all(lambda: self._local_runner.load_weight_meta(names_and_shapes), lambda c: c.load_weight_meta(names_and_shapes), op_name="load_weight_meta")

    def load_weight_chunk(self, name: str, tensor_bytes: bytes, dtype: str, shape: List[int]) -> None:
        self._fanout_all(
            lambda: self._local_runner.load_weight_chunk(name, tensor_bytes, dtype, shape),
            lambda c: c.load_weight_chunk(name, tensor_bytes, dtype, shape), op_name="load_weight_chunk",
        )

    def load_weight_finish(self) -> None:
        self._fanout_all(lambda: self._local_runner.load_weight_finish(), lambda c: c.load_weight_finish(), op_name="load_weight_finish")

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        self._require_not_tainted("forward")
        return dict(self._fanout_all(lambda: self._local_runner.forward(inputs), lambda c: c.forward(inputs, omit_outputs=True), op_name="forward")[0])

    def forward_stage(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        self._require_not_tainted("forward_stage")
        return dict(self._fanout_all(lambda: self._local_runner.forward_stage(inputs), lambda c: c.forward_stage(inputs), op_name="forward_stage")[0])

    def forward_submit(self, inputs: Dict[str, Any], client_window: int = protocol.DEFAULT_CLIENT_WINDOW) -> int:
        self._require_not_tainted("forward_submit")
        chain = self.async_chain
        if chain is None:
            raise NotImplementedError("inner runner does not expose async_chain")
        submit_in = dict(inputs)
        submit_in.setdefault(protocol.INPUT_CLIENT_WINDOW, client_window)
        return chain.submit(submit_in)

    def forward_fetch(self, handle: int, *, block: bool = True, timeout_ms: int = ad.FETCH_TIMEOUT_MS_DEFAULT) -> Dict[str, Any]:
        self._require_not_tainted("forward_fetch")
        chain = self.async_chain
        if chain is None:
            raise NotImplementedError("inner runner does not expose async_chain")
        return ad.fetch_runner_forward(chain, handle, block=block, timeout_ms=timeout_ms)

    def forward_reset(self) -> Dict[str, Any]:
        """Reset async chains across ranks (drains pending slots; keeps coordinator taint until re-init/close)."""
        if self.async_chain is None:
            raise NotImplementedError("inner runner does not expose async_chain")
        return ad.reset_runner_forward(self)

    def on_async_reset(self, dropped_handles: List[int]) -> None:
        if self._local_runner.has_async_reset_hook:
            self._local_runner.on_async_reset(dropped_handles)

    def _resolve_local_spec_inputs(self, inputs: Dict[str, Any], method: str) -> Dict[str, Any]:
        p_hdl = inputs[protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE] if protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE in inputs else None
        s_hdl = inputs[protocol.MTP_INPUT_SEED_HIDDENS_HANDLE] if protocol.MTP_INPUT_SEED_HIDDENS_HANDLE in inputs else None
        if p_hdl is None and s_hdl is None:
            return inputs
        cache = ad.resolve_runner_spec_cache(self._local_runner)
        if cache is None:
            raise protocol.WorkerRequestError(f"{method}: runner has no DeviceSpecStateCache for device hidden handle")
        try:
            return cache.resolve_spec_inputs(inputs)
        except KeyError as exc:
            raise protocol.WorkerRequestError(f"{method}: {exc}") from exc

    def _mtp_fanout(self, method: str, inputs: Dict[str, Any], local_call: Callable[[Dict[str, Any]], Dict[str, Any]], peer_call: Callable[[Any, Dict[str, Any]], Dict[str, Any]]) -> Dict[str, Any]:
        self._require_not_tainted(method)
        local_in = self._resolve_local_spec_inputs(inputs, method)
        peer_fns = [(lambda c, pi=i: peer_call(c, _peer_inputs_for_rank(self, inputs, pi))) for i in range(len(self._clients))]
        return dict(self._fanout_per_peer(lambda: local_call(local_in), peer_fns, op_name=method)[0])

    def mtp_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return self._mtp_fanout("mtp_propose", inputs, self._local_runner.mtp_propose, lambda c, p_in: c.mtp_propose(p_in, omit_outputs=True))

    def mtp_commit(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return self._mtp_fanout("mtp_commit", inputs, self._local_runner.mtp_commit, lambda c, p_in: c.mtp_commit(p_in, omit_outputs=True))

    def mtp_commit_and_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return self._mtp_fanout("mtp_commit_and_propose", inputs, self._local_runner.mtp_commit_and_propose, _peer_mtp_commit_and_propose)

    def mtp_round_submit(self, inputs: Dict[str, Any]) -> int:
        self._require_not_tainted("mtp_round_submit")
        pipe = self.spec_pipeline
        if pipe is None:
            raise NotImplementedError("inner runner does not expose spec_pipeline")
        return pipe.submit(inputs)

    def mtp_round_fetch(self, handle: int, *, block: bool = True, timeout_ms: int = ad.FETCH_TIMEOUT_MS_DEFAULT) -> Dict[str, Any]:
        self._require_not_tainted("mtp_round_fetch")
        pipe = self.spec_pipeline
        if pipe is None:
            raise NotImplementedError("inner runner does not expose spec_pipeline")
        return ad.fetch_runner_mtp_round(pipe, handle, block=block, timeout_ms=timeout_ms)

    def copy_blocks(self, source_blocks: List[int], target_blocks: List[int], layers: Optional[List[int]] = None) -> Dict[str, Any]:
        return dict(self._fanout_all(
            lambda: self._local_runner.copy_blocks(source_blocks, target_blocks, layers),
            lambda c: c.kv_copy(source_blocks, target_blocks, layers), op_name="copy_blocks",
        )[0])

    def kv_write(
        self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str] = None, *, wait_for_completion: bool = False
    ) -> int:
        return int(self._fanout_all(
            lambda: (self._local_runner.kv_write(blocks, layers, payload, tag=tag) if (tag is not None and self._local_runner.accepts_kv_tag) else self._local_runner.kv_write(blocks, layers, payload)),
            lambda c: c.kv_write(blocks, layers, payload, tag=tag, wait_for_completion=wait_for_completion), op_name="kv_write",
        )[0])

    def kv_read(self, blocks: List[int], layers: Optional[List[int]] = None, tag: Optional[str] = None) -> bytes:
        return self._fanout_all(
            lambda: (self._local_runner.kv_read(blocks, layers, tag=tag) if (tag is not None and self._local_runner.accepts_kv_tag) else self._local_runner.kv_read(blocks, layers)),
            lambda c: c.kv_read(blocks, layers, tag=tag), op_name="kv_read",
        )[0]

    def kv_layers(self, tag: Optional[str] = None) -> Any:
        return self._local_runner.kv_layers(tag=tag) if (tag is not None and self._local_runner.accepts_kv_tag) else self._local_runner.kv_layers()

    def kv_wait_ready(self, layers: Optional[List[int]] = None, *, tag: Optional[str] = None) -> None:
        if type(self._local_runner).kv_wait_ready is not RunnerBase.kv_wait_ready:
            if tag is not None and self._local_runner.accepts_kv_tag:
                self._local_runner.kv_wait_ready(layers, tag=tag)
            else:
                self._local_runner.kv_wait_ready(layers)
            return
        cache_layers = self.kv_layers(tag=tag)
        if cache_layers is None and self._local_runner.kv is not None:
            cache_layers = self._local_runner.kv.layers
        if cache_layers is not None:
            selected = layers if layers is not None else (cache_layers.keys() if type(cache_layers) is dict else range(len(cache_layers)))
            for layer in selected:
                cache_layers[layer].block_until_ready()
            return
        import jax
        jax.effects_barrier()

    def close_for_reinit(self) -> None: self.close(shutdown_peers=False)

    def close(self, *, shutdown_peers: bool = True) -> None:
        if self._closed:
            return
        self._closed = True

        def _close_local() -> None:
            if self._local_runner is None:
                return
            if self._local_lock is not None:
                with self._local_lock:
                    self._local_runner.close()
                    self._local_runner_closed = True
            else:
                self._local_runner.close()
                self._local_runner_closed = True

        def _close_peer(client: Any) -> None:
            if shutdown_peers:
                try:
                    client.gang_shutdown(timeout=5.0)
                except Exception:  # noqa: BLE001
                    pass
            _close_quietly(client)

        try:
            if self._clients and shutdown_peers:
                self._fanout_all(_close_local, _close_peer, op_name="close")
            else:
                for client in list(self._clients):
                    _close_quietly(client)
                _close_local()
        finally:
            self._clients = []
            if self._async_proxy is not None:
                self._async_proxy._clear_maps()
            if self._spec_proxy is not None:
                self._spec_proxy._clear_maps()
            if self._lock is not None:
                with self._lock:
                    if self._executor is not None:
                        self._executor.shutdown(wait=False)
                        self._executor = None
