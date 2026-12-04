"""TPU Worker TCP RPC server (L1: stdlib + protocol only, thread-per-connection)."""

from __future__ import annotations

import argparse
import contextlib
import itertools
import logging
import os
import pickle
import signal
import socket
import threading
import time
from collections.abc import Mapping
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .. import protocol
from ..protocol import Request, Response
from .server_helpers import (
    LOGGER, _NON_CALLABLE_BUILTINS, _apply_sync_debug_init, _call_runner_checked, _format_error,
    _is_sync_disallowed, _is_transient_accept_error, _omit_result_keys, _parse_blocks_layers,
    _parse_fetch_args, _preflight_kv_read_frame_size, _publish_kernel_gate_config, _require_bytes,
    _require_inputs_dict, _resolve_runner_factory, _sync_kv_write_completion, _validate_hidden_result,
    _validate_int_list, _validate_names_and_shapes, kv_copy_skipped_ack,
)

DEFAULT_MAX_CONNECTIONS = 32
_ACCEPT_POLL_INTERVAL_S = 1.0
_ACCEPT_WARN_INTERVAL_S = 5.0
_ACCEPT_TRANSIENT_BACKOFF_S = 0.05
_PARENT_WATCHDOG_ENV = "TPU_WORKER_PARENT_WATCHDOG"
_PARENT_WATCHDOG_POLL_ENV = "TPU_WORKER_PARENT_WATCHDOG_POLL_S"
_DEFAULT_PARENT_WATCHDOG_POLL_S = 1.0
_PARENT_WATCHDOG_EXIT_GRACE_S = 3.0
_LOG_LEVELS = {
    "CRITICAL": logging.CRITICAL, "ERROR": logging.ERROR, "WARNING": logging.WARNING,
    "WARN": logging.WARNING, "INFO": logging.INFO, "DEBUG": logging.DEBUG,
}


class RunnerBase:
    """Canonical static TPU runner interface (L1)."""

    name: str = "runner_base"
    kv_copy_skip_reason: str = "runner does not implement KV page copies (RunnerBase safe default)"
    supports_mixed_pd_step: bool = False
    supports_kv_wire: bool = False
    supports_concurrent_kv_io: bool = False
    supports_device_lm_head: bool = False
    supports_device_sampling: bool = False
    accepts_kv_tag: bool = False
    forwards_wait_for_completion: bool = False
    handles_wait_for_completion: bool = False
    manages_peer_device_handles: bool = False
    precompile_workers: int = 0
    hidden_size: int = 0
    async_chain: Any = None
    spec_cache: Any = None
    spec_pipeline: Any = None
    token_substitutor: Any = None
    kv_pool: Any = None
    _compile_cache: Any = None
    page_size: Optional[int] = None

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config: Dict[str, Any] = dict(config)
        self.kv: Any = None

    @property
    def supports_async_forward(self) -> bool: return self.async_chain is not None

    @property
    def has_fused_mtp(self) -> bool: return type(self).mtp_commit_and_propose is not RunnerBase.mtp_commit_and_propose

    @property
    def has_mtp_pair(self) -> bool:
        return type(self).mtp_commit is not RunnerBase.mtp_commit and type(self).mtp_propose is not RunnerBase.mtp_propose

    @property
    def has_mtp_round_dispatch(self) -> bool: return type(self).mtp_round_dispatch is not RunnerBase.mtp_round_dispatch

    @property
    def has_async_reset_hook(self) -> bool: return type(self).on_async_reset is not RunnerBase.on_async_reset

    @property
    def supports_mtp(self) -> bool:
        return self.has_fused_mtp or self.has_mtp_pair or self.has_mtp_round_dispatch or self.spec_pipeline is not None

    def init(self) -> None: return None
    def state(self) -> Dict[str, Any]: return {}
    def close(self) -> None: return None
    def close_for_reinit(self) -> None: self.close()
    def on_async_reset(self, dropped_handles: List[int]) -> None: del dropped_handles

    def ensure_future_token_map(self, sharding_or_device: Any = None) -> Any:
        del sharding_or_device
        return None
    def load_weight_meta(self, names_and_shapes: List[Any]) -> None: raise NotImplementedError("RunnerBase.load_weight_meta not implemented")
    def load_weight_chunk(self, name: str, tensor_bytes: bytes, dtype: str, shape: List[int]) -> None: raise NotImplementedError("RunnerBase.load_weight_chunk not implemented")
    def load_weight_finish(self) -> None: raise NotImplementedError("RunnerBase.load_weight_finish not implemented")
    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]: raise NotImplementedError("RunnerBase.forward not implemented")
    def forward_stage(self, inputs: Dict[str, Any]) -> Dict[str, Any]: raise NotImplementedError("runner does not implement forward_stage")
    def kv_read(self, blocks: List[int], layers: Optional[List[int]] = None, tag: Optional[str] = None) -> bytes:
        del tag
        return self._require_rpa_kv().read_blocks(blocks, layers)
    def kv_write(self, blocks: List[int], layers: Optional[List[int]], payload: bytes, tag: Optional[str] = None) -> int:
        del tag
        return self._require_rpa_kv().write_blocks(blocks, layers, payload)
    def kv_layers(self, tag: Optional[str] = None) -> Optional[Any]:
        del tag
        return None
    def kv_wait_ready(self, layers: Optional[List[int]] = None, *, tag: Optional[str] = None) -> None:
        del layers, tag
        import jax
        jax.effects_barrier()
    def kv_preflight_geometry(self, tag: Optional[str] = None) -> Tuple[Optional[int], Optional[int]]:
        del tag
        return (None, None) if self.kv is None else (int(self.kv.num_layers), int(self.kv.block_nbytes()))
    def copy_blocks(self, source_blocks: List[int], target_blocks: List[int], layers: Optional[List[int]] = None) -> Dict[str, Any]:
        del target_blocks, layers
        return kv_copy_skipped_ack(self.name, self.kv_copy_skip_reason, source_blocks)
    def release_request(self, request_id: Any) -> bool:
        del request_id
        return False
    def free_blocks(self, block_ids: List[int], *, tag: Optional[str] = None) -> int:
        del block_ids, tag
        return 0
    def mtp_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]: raise NotImplementedError("runner does not expose mtp_propose")
    def mtp_commit(self, inputs: Dict[str, Any]) -> Dict[str, Any]: raise NotImplementedError("runner does not expose mtp_commit")
    def mtp_commit_and_propose(self, inputs: Dict[str, Any]) -> Dict[str, Any]: raise NotImplementedError("runner does not expose mtp_commit_and_propose")
    def mtp_round_dispatch(self, inputs: Dict[str, Any]) -> Any: raise NotImplementedError("runner does not expose mtp_round_dispatch")
    def profile_control(self, *, action: str, logdir: Optional[str] = None) -> Dict[str, Any]:
        from .runtime import runner_base as _rb
        return _rb.runner_profile_control(self, action=action, logdir=logdir)
    def _require_rpa_kv(self) -> Any:
        if self.kv is None: raise NotImplementedError("runner has no RPA KV cache (self.kv is None)")
        return self.kv


TpuRunnerBase = RunnerBase


def _default_runner_factory(config: Dict[str, Any]) -> RunnerBase:
    return RunnerBase(config)


def _close_runner_best_effort(runner: Optional[RunnerBase], ctx: str) -> None:
    if runner is None:
        return
    try:
        runner.close()
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("runner.close during %s failed: %s", ctx, exc)


def _async_mod() -> Any:
    from .runtime import async_chain  # deferred: L1 purity
    return async_chain


class WorkerServer:
    """Thread-per-connection TPU Worker TCP RPC server (SO_REUSEADDR)."""

    _LOCK_FREE_METHODS = frozenset({
        protocol.METHOD_HEALTH, protocol.METHOD_FORWARD_FETCH, protocol.METHOD_MTP_ROUND_FETCH,
        protocol.METHOD_ASYNC_STATS, protocol.METHOD_GANG_SHUTDOWN,
    })
    _LIFECYCLE_METHODS = frozenset({
        protocol.METHOD_INIT, protocol.METHOD_LOAD_WEIGHT_META,
        protocol.METHOD_LOAD_WEIGHT_CHUNK, protocol.METHOD_LOAD_WEIGHT_FINISH,
        protocol.METHOD_FORWARD_RESET, protocol.METHOD_KV_COPY,
        protocol.METHOD_KV_FREE, protocol.METHOD_RELEASE_REQUEST,
    })
    _ASYNC_SUBMIT_METHODS = frozenset({
        protocol.METHOD_FORWARD_SUBMIT, protocol.METHOD_MTP_ROUND_SUBMIT,
    })
    _COMPUTE_METHODS = frozenset({
        protocol.METHOD_FORWARD, protocol.METHOD_FORWARD_STAGE,
        protocol.METHOD_MTP_PROPOSE, protocol.METHOD_MTP_COMMIT,
        protocol.METHOD_MTP_COMMIT_AND_PROPOSE,
    })

    def __init__(
        self, host: str = protocol.DEFAULT_HOST, port: int = protocol.DEFAULT_PORT, handler: Any = None,
        runner_factory: Optional[Callable[[Dict[str, Any]], RunnerBase]] = None,
        max_frame_bytes: int = protocol.MAX_FRAME_BYTES, conn_timeout_s: Optional[float] = None,
        backlog: int = 64, max_connections: int = 0, distributed_cli: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._max_connections = max_connections if max_connections > 0 else DEFAULT_MAX_CONNECTIONS
        self._host, self._port, self._max_frame_bytes = host, port, max_frame_bytes
        self._conn_timeout_s, self._backlog = conn_timeout_s, backlog
        self._distributed_cli: Dict[str, Any] = dict(distributed_cli) if distributed_cli else {}
        self._runner_factory = runner_factory or _default_runner_factory
        self._runner: Optional[RunnerBase] = None
        self._lifecycle_lock, self._compute_lock, self._conn_lock = threading.RLock(), threading.RLock(), threading.Lock()
        self._active_cond = threading.Condition()
        self._active_shared, self._lifecycle_depth, self._lifecycle_owner = 0, 0, None
        self._conns: Set[socket.socket] = set()
        self._conn_seq = itertools.count(1)
        self._max_combined_in_flight = 0
        self._listen_sock: Optional[socket.socket] = None
        self._running, self._sweep_pending, self._sync_debug = False, False, False
        self._serve_thread: Optional[threading.Thread] = None
        self._last_accept_warn_monotonic: Optional[float] = None
        self._fallback: Optional[Callable[[str, Dict[str, Any]], Any]] = None
        self._methods: Dict[str, Callable[[Dict[str, Any]], Any]] = {}
        self._register_builtin_methods()
        if handler is not None:
            if type(handler) is dict or Mapping in type(handler).__mro__:
                for name, method_fn in handler.items():
                    self.register(name, method_fn)
            elif type(handler) not in _NON_CALLABLE_BUILTINS:
                self._fallback = handler
            else:
                raise TypeError(f"handler must be a Mapping or callable, got {type(handler).__name__}")

    @property
    def host(self) -> str: return self._host

    @property
    def port(self) -> int: return self._port

    @property
    def methods(self) -> List[str]: return sorted(self._methods)

    def register(self, name: str, method_fn: Callable[[Dict[str, Any]], Any]) -> None:
        if type(name) is not str or not name:
            raise ValueError(f"method name must be non-empty str, got {name!r}")
        if type(method_fn) in _NON_CALLABLE_BUILTINS:
            raise TypeError(f"method {name!r} must be callable, got {type(method_fn).__name__}")
        self._methods[name] = method_fn

    def _register_builtin_methods(self) -> None:
        self._methods.update({
            protocol.METHOD_HEALTH: self._m_health, protocol.METHOD_INIT: self._m_init,
            protocol.METHOD_LOAD_WEIGHT_META: self._m_load_weight_meta,
            protocol.METHOD_LOAD_WEIGHT_CHUNK: self._m_load_weight_chunk,
            protocol.METHOD_LOAD_WEIGHT_FINISH: self._m_load_weight_finish,
            protocol.METHOD_FORWARD: self._m_forward, protocol.METHOD_FORWARD_STAGE: self._m_forward_stage,
            protocol.METHOD_FORWARD_SUBMIT: self._m_forward_submit, protocol.METHOD_FORWARD_FETCH: self._m_forward_fetch,
            protocol.METHOD_FORWARD_RESET: self._m_forward_reset, protocol.METHOD_ASYNC_STATS: self._m_async_stats,
            protocol.METHOD_KV_READ: self._m_kv_read, protocol.METHOD_KV_WRITE: self._m_kv_write,
            protocol.METHOD_KV_COPY: self._m_kv_copy, protocol.METHOD_KV_FREE: self._m_kv_free,
            protocol.METHOD_RELEASE_REQUEST: self._m_release_request, protocol.METHOD_STATE: self._m_state,
            protocol.METHOD_MTP_PROPOSE: self._m_mtp_propose, protocol.METHOD_MTP_COMMIT: self._m_mtp_commit,
            protocol.METHOD_MTP_COMMIT_AND_PROPOSE: self._m_mtp_commit_and_propose,
            protocol.METHOD_MTP_ROUND_SUBMIT: self._m_mtp_round_submit,
            protocol.METHOD_MTP_ROUND_FETCH: self._m_mtp_round_fetch,
            protocol.METHOD_GANG_SHUTDOWN: self._m_gang_shutdown,
            protocol.METHOD_PROFILE: self._m_profile,
        })

    @contextlib.contextmanager
    def _exclusive_lifecycle_slot(self):
        tid = threading.get_ident()
        with self._lifecycle_lock:
            with self._active_cond:
                if self._lifecycle_depth == 0:
                    self._lifecycle_owner, self._lifecycle_depth = tid, 1
                    while self._active_shared > 0:
                        self._active_cond.wait()
                else:
                    self._lifecycle_depth += 1
            try:
                yield
            finally:
                with self._active_cond:
                    self._lifecycle_depth -= 1
                    if self._lifecycle_depth == 0:
                        self._lifecycle_owner = None
                        self._active_cond.notify_all()

    @contextlib.contextmanager
    def _shared_lifecycle_slot(self):
        tid = threading.get_ident()
        with self._active_cond:
            while self._lifecycle_depth > 0 and self._lifecycle_owner != tid:
                self._active_cond.wait()
            self._active_shared += 1
        try:
            yield
        finally:
            with self._active_cond:
                self._active_shared -= 1
                if self._active_shared == 0:
                    self._active_cond.notify_all()

    def _runner_supports_concurrent_kv_io(self) -> bool:
        runner = self._runner
        return runner is not None and bool(runner.supports_concurrent_kv_io)

    def _handle_request(self, request: Request) -> Response:
        try:
            return Response(id=request.id, ok=True, result=self._dispatch(request.method, request.params))
        except protocol.WorkerRequestError as exc:
            LOGGER.warning("request %s#%d failed: %s", request.method, request.id, exc, exc_info=True)
            return protocol.make_error_response(request.id, _format_error(exc), error_code="REQUEST_REJECTED")
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("request %s#%d failed: %s", request.method, request.id, exc, exc_info=True)
            return protocol.make_error_response(request.id, _format_error(exc), error_code="EXECUTION_ERROR")

    def _dispatch(self, method: str, params: Dict[str, Any]) -> Any:
        if method in self._methods:
            method_fn = self._methods[method]
            if method in self._LOCK_FREE_METHODS:
                return method_fn(params)
            if method in self._LIFECYCLE_METHODS:
                with self._exclusive_lifecycle_slot():
                    return method_fn(params)
            if method in self._ASYNC_SUBMIT_METHODS:
                with self._shared_lifecycle_slot():
                    if self._runner_supports_concurrent_kv_io():
                        return method_fn(params)
                    with self._compute_lock:
                        return method_fn(params)
            if method in self._COMPUTE_METHODS:
                with self._shared_lifecycle_slot():
                    with self._compute_lock:
                        return method_fn(params)
            if method == protocol.METHOD_KV_READ:
                with self._shared_lifecycle_slot():
                    if self._runner_supports_concurrent_kv_io():
                        return method_fn(params)
                    with self._compute_lock:
                        return method_fn(params)
            if method == protocol.METHOD_KV_WRITE:
                with self._shared_lifecycle_slot():
                    if method_fn == self._m_kv_write:
                        return method_fn(params)
                    if self._runner_supports_concurrent_kv_io():
                        return method_fn(params)
                    with self._compute_lock:
                        return method_fn(params)
            if method in (protocol.METHOD_STATE, protocol.METHOD_PROFILE):
                with self._shared_lifecycle_slot():
                    return method_fn(params)
            with self._exclusive_lifecycle_slot():
                return method_fn(params)
        if self._fallback is not None:
            with self._exclusive_lifecycle_slot():
                return self._fallback(method, params)
        raise NotImplementedError(f"unknown method {method!r}; known methods: {sorted(self._methods)}")

    def _require_runner(self) -> RunnerBase:
        if self._runner is None:
            raise RuntimeError("runner not initialized: call init(config) before this method")
        return self._runner

    def _m_state(self, params: Dict[str, Any]) -> Dict[str, Any]:
        del params
        return {
            "runner": type(self._runner).__name__ if self._runner is not None else None,
            "state": dict(self._runner.state()) if self._runner is not None else None,
        }

    def _m_health(self, params: Dict[str, Any]) -> Dict[str, Any]:
        del params
        from .runtime import distributed as _dist
        if _dist.is_multihost_pending(self._distributed_cli):
            jax_ver = "unknown"
            try:
                import jax  # deferred version probe only; avoid jax.device_count() before distributed init
                jax_ver = str(jax.__version__)
            except Exception:  # noqa: BLE001
                pass
            return {
                "pid": os.getpid(), "jax_version": jax_ver, "devices": 0, "distributed_pending": True,
                "protocol_version": protocol.PROTOCOL_VERSION,
                "runner": type(self._runner).__name__ if self._runner is not None else None,
            }
        if self._runner is None:
            import jax  # deferred probe without locking PJRT before init()
            return {
                "pid": os.getpid(), "jax_version": str(jax.__version__), "devices": 0,
                "distributed_pending": False, "initialized": False,
                "protocol_version": protocol.PROTOCOL_VERSION, "runner": None,
            }
        import jax
        return {
            "pid": os.getpid(), "jax_version": jax.__version__, "devices": jax.device_count(),
            "protocol_version": protocol.PROTOCOL_VERSION, "runner": type(self._runner).__name__,
        }

    def _m_init(self, params: Dict[str, Any]) -> Dict[str, Any]:
        raw_cfg = params["config"] if "config" in params else None
        if type(raw_cfg) is not dict:
            raise TypeError("init requires a dict param 'config'")
        from .runtime import distributed as _dist
        config = _dist.merge_distributed_cli_into_config({**raw_cfg}, self._distributed_cli)
        self._sync_debug = _apply_sync_debug_init(config)
        _publish_kernel_gate_config(config)
        old_runner = self._runner
        if old_runner is not None:
            self._runner = None
            try:
                old_runner.close_for_reinit()
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("previous runner.close during re-init failed: %s", exc)
        # On rank-0 SPMD coordinator, defer jax.distributed.initialize() into
        # SpmdCoordinatorRunner.init() so it runs concurrently with peer init() RPCs.
        if "spmd_peer_addrs" in config and config["spmd_peer_addrs"]:
            runner = self._runner_factory(config)
            runner.init()
        else:
            _dist.ensure_jax_distributed_initialized(config)
            runner = self._runner_factory(config)
            runner.init()
        self._runner = runner
        return {"runner": type(runner).__name__, "protocol_version": protocol.PROTOCOL_VERSION, "state": dict(runner.state())}

    def _m_load_weight_meta(self, params: Dict[str, Any]) -> Dict[str, Any]:
        runner, names_and_shapes = self._require_runner(), (params["names_and_shapes"] if "names_and_shapes" in params else None)
        _validate_names_and_shapes(names_and_shapes)
        runner.load_weight_meta(names_and_shapes)
        return {"accepted": len(names_and_shapes)}

    def _m_load_weight_chunk(self, params: Dict[str, Any]) -> Dict[str, Any]:
        runner = self._require_runner()
        name = params["name"] if "name" in params else None
        raw_bytes = params["tensor_bytes"] if "tensor_bytes" in params else None
        dtype = params["dtype"] if "dtype" in params else None
        shape = params["shape"] if "shape" in params else None
        if type(name) is not str or not name:
            raise TypeError(f"load_weight_chunk requires non-empty str 'name', got {name!r}")
        tensor_bytes = _require_bytes(raw_bytes, "load_weight_chunk 'tensor_bytes'")
        if type(dtype) is not str or not dtype:
            raise TypeError(f"load_weight_chunk requires non-empty str 'dtype', got {dtype!r}")
        if type(shape) is not list or not all(type(d) is int and d >= 0 for d in shape):
            raise TypeError(f"load_weight_chunk 'shape' must be list[int], got {shape!r}")
        if len(tensor_bytes) > protocol.MAX_WEIGHT_CHUNK_BYTES:
            raise ValueError(f"weight chunk {name!r} ({len(tensor_bytes)}B) exceeds {protocol.MAX_WEIGHT_CHUNK_BYTES}")
        if dtype in protocol.DTYPE_ITEMSIZE:
            itemsize = protocol.DTYPE_ITEMSIZE[dtype]
            num_el = 1
            for d in shape:
                num_el *= d
            if len(tensor_bytes) != num_el * itemsize:
                raise ValueError(f"weight chunk {name!r} size mismatch: {len(tensor_bytes)}B vs {shape} {dtype}")
        runner.load_weight_chunk(name, tensor_bytes, dtype, shape)
        return {"name": name, "received_bytes": len(tensor_bytes)}

    def _m_load_weight_finish(self, params: Dict[str, Any]) -> Dict[str, Any]:
        del params
        self._require_runner().load_weight_finish()
        return {"status": "ok"}

    def _m_forward(self, params: Dict[str, Any]) -> Dict[str, Any]:
        runner, inputs = self._require_runner(), _require_inputs_dict(params, "forward")
        if _is_sync_disallowed(inputs, runner_has_async=runner.supports_async_forward, sync_debug=self._sync_debug):
            raise protocol.WorkerRequestError(
                "TPU decode/mixed is async-only; synchronous 'forward' RPC is disabled — use forward_submit/forward_fetch"
            )
        try:
            result = _validate_hidden_result(_call_runner_checked(runner.forward, inputs), "forward")
        except Exception as exc:
            try:
                pre_err = _async_mod().PreEnqueueError
            except Exception:  # noqa: BLE001
                pre_err = None
            if pre_err is not None and pre_err in type(exc).__mro__:
                raise protocol.WorkerRequestError(f"forward payload: {exc}") from exc
            raise
        return _omit_result_keys(result, "hidden_states") if (("omit_outputs" in params and params["omit_outputs"]) or ("omit_outputs" in inputs and inputs["omit_outputs"])) else result

    def _m_forward_stage(self, params: Dict[str, Any]) -> Dict[str, Any]:
        runner, inputs = self._require_runner(), _require_inputs_dict(params, "forward_stage")
        if "hidden_states" in inputs and inputs["hidden_states"] is not None:
            try:
                protocol.TensorPayload.from_wire(inputs["hidden_states"]).validate()
            except (protocol.ProtocolError, TypeError, ValueError) as exc:
                raise protocol.WorkerRequestError(f"forward_stage payload hidden_states: {exc}") from exc
        try:
            return _validate_hidden_result(_call_runner_checked(runner.forward_stage, inputs), "forward_stage")
        except Exception as exc:
            try:
                pre_err = _async_mod().PreEnqueueError
            except Exception:  # noqa: BLE001
                pre_err = None
            if pre_err is not None and pre_err in type(exc).__mro__:
                raise protocol.WorkerRequestError(f"forward_stage payload: {exc}") from exc
            raise

    def _m_forward_submit(self, params: Dict[str, Any]) -> Dict[str, Any]:
        ad, runner, inputs = _async_mod(), self._require_runner(), _require_inputs_dict(params, "forward_submit")
        try:
            chain = ad.resolve_runner_chain(runner)
            handle = ad.submit_runner_forward(runner, inputs)
        except (ad.PreEnqueueError, ValueError, TypeError) as exc:
            raise protocol.WorkerRequestError(f"forward_submit payload: {exc}") from exc
        try:
            ack = ad.build_submit_ack(handle, chain)
            ad.validate_submit_ack(ack)
        except Exception:
            if "reset" in dir(chain):
                chain.reset()
            raise
        if "async_chain" in dir(runner) and runner.async_chain is not None and ad.AsyncForwardChain in type(runner.async_chain).__mro__:
            self._max_combined_in_flight = max(self._max_combined_in_flight, int(ad.stats_runner_forward(runner)["stats"]["combined_in_flight"]))
        return ack

    def _m_forward_fetch(self, params: Dict[str, Any]) -> Dict[str, Any]:
        ad = _async_mod()
        chain = ad.resolve_runner_chain(self._require_runner())
        handle, block, timeout_ms, probe_only = _parse_fetch_args(params, "forward_fetch")
        result = ad.fetch_runner_forward(chain, handle, block=block, timeout_ms=timeout_ms, probe_only=probe_only)
        if probe_only:
            return result
        ad.validate_fetch_ack(result)
        return _omit_result_keys(result, "hidden_states") if ("omit_outputs" in params and params["omit_outputs"]) else result

    def _m_forward_reset(self, params: Dict[str, Any]) -> Dict[str, Any]:
        del params
        ad = _async_mod()
        ack = ad.reset_runner_forward(self._require_runner())
        self._max_combined_in_flight = 0
        ad.validate_reset_ack(ack)
        return ack

    def _m_async_stats(self, params: Dict[str, Any]) -> Dict[str, Any]:
        del params
        ad = _async_mod()
        ack = ad.stats_runner_forward(self._require_runner())
        ack["stats"]["combined_max_in_flight"] = max(self._max_combined_in_flight, int(ack["stats"]["max_observed_in_flight"] if "max_observed_in_flight" in ack["stats"] else 0))
        ad.validate_stats_ack(ack)
        return ack

    def _resolve_device_handles(self, runner: RunnerBase, inputs: Dict[str, Any], method: str) -> Dict[str, Any]:
        if (protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE not in inputs or inputs[protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE] is None) and (
            protocol.MTP_INPUT_SEED_HIDDENS_HANDLE not in inputs or inputs[protocol.MTP_INPUT_SEED_HIDDENS_HANDLE] is None
        ):
            return inputs
        cache = _async_mod().resolve_runner_spec_cache(runner)
        if cache is None:
            raise protocol.WorkerRequestError(f"{method}: runner has no DeviceSpecStateCache for device hidden handle")
        try:
            return cache.resolve_spec_inputs(inputs)
        except KeyError as exc:
            raise protocol.WorkerRequestError(f"{method}: {exc}") from exc

    def _run_mtp_commit_and_propose(self, runner: RunnerBase, inputs: Dict[str, Any]) -> Dict[str, Any]:
        resolved = inputs if bool(runner.manages_peer_device_handles) else self._resolve_device_handles(runner, inputs, protocol.METHOD_MTP_COMMIT_AND_PROPOSE)
        if runner.has_fused_mtp:
            return _call_runner_checked(runner.mtp_commit_and_propose, resolved)
        if not runner.has_mtp_pair:
            raise NotImplementedError("runner does not expose mtp_commit_and_propose")
        c_res = _call_runner_checked(runner.mtp_commit, resolved)
        acc = resolved[protocol.MTP_INPUT_ACCEPTED_TOKENS]
        kv_after_commit = [int(resolved[protocol.MTP_INPUT_DRAFT_KV_LENS][i]) + len(acc[i]) for i in range(len(acc))]
        p_in = {
            protocol.MTP_INPUT_SEED_TOKENS: list(c_res["first_proposal"]),
            protocol.MTP_INPUT_SEED_HIDDENS: c_res["last_hidden"],
            protocol.MTP_INPUT_DRAFT_BLOCK_TABLES: resolved[protocol.MTP_INPUT_DRAFT_BLOCK_TABLES],
            protocol.MTP_INPUT_DRAFT_KV_LENS: kv_after_commit,
            protocol.MTP_INPUT_NUM_TOKENS: int(resolved[protocol.MTP_INPUT_NUM_TOKENS]),
        }
        return {**c_res, **_call_runner_checked(runner.mtp_propose, p_in)}

    def _ensure_spec_pipeline(self, runner: RunnerBase) -> Any:
        ad = _async_mod()
        try:
            return ad.resolve_runner_spec_pipeline(runner)
        except NotImplementedError:
            pass
        if not (runner.has_fused_mtp or runner.has_mtp_pair):
            raise NotImplementedError("runner does not expose mtp_round_submit / mtp_commit_and_propose")
        import concurrent.futures
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="tpu-spec-round")
        cache, chain = ad.resolve_runner_spec_cache(runner), runner.async_chain
        win = max(2, int(chain.max_in_flight)) if (chain is not None and ad.AsyncForwardChain in type(chain).__mro__) else 2

        def _dispatch(inp: Dict[str, Any]) -> Any:
            ev = threading.Event()
            fut = pool.submit(self._run_mtp_commit_and_propose, runner, inp)
            fut.add_done_callback(lambda _f, _e=ev: _e.set())
            rf = ad.SpecRoundFuture(materialize_fn=fut.result, ready_probe_fn=fut.done, wait_ready_fn=ev.wait)
            return ad.SpecDispatchResult(
                round_future=rf, batch=len(inp[protocol.MTP_INPUT_ACCEPTED_TOKENS]), num_tokens=int(inp[protocol.MTP_INPUT_NUM_TOKENS])
            )

        pipe = ad.AsyncSpecPipeline(_dispatch, spec_cache=cache, max_in_flight=win, name=f"{type(runner).__name__}_spec")
        runner.spec_pipeline = pipe
        return pipe

    def _m_mtp_propose(self, params: Dict[str, Any]) -> Dict[str, Any]:
        ad, runner, inputs = _async_mod(), self._require_runner(), _require_inputs_dict(params, "mtp_propose")
        ad.validate_mtp_propose_inputs(inputs)
        resolved = inputs if bool(runner.manages_peer_device_handles) else self._resolve_device_handles(runner, inputs, protocol.METHOD_MTP_PROPOSE)
        result = _call_runner_checked(runner.mtp_propose, resolved)
        ad.validate_mtp_propose_result(result, len(inputs[protocol.MTP_INPUT_SEED_TOKENS]), int(inputs[protocol.MTP_INPUT_NUM_TOKENS]))
        return _omit_result_keys(result, "draft_hiddens") if (("omit_outputs" in params and params["omit_outputs"]) or ("omit_outputs" in inputs and inputs["omit_outputs"])) else result

    def _m_mtp_commit(self, params: Dict[str, Any]) -> Dict[str, Any]:
        ad, runner, inputs = _async_mod(), self._require_runner(), _require_inputs_dict(params, "mtp_commit")
        ad.validate_mtp_commit_inputs(inputs)
        resolved = inputs if bool(runner.manages_peer_device_handles) else self._resolve_device_handles(runner, inputs, protocol.METHOD_MTP_COMMIT)
        result = _call_runner_checked(runner.mtp_commit, resolved)
        ad.validate_mtp_commit_result(result, len(inputs[protocol.MTP_INPUT_ACCEPTED_TOKENS]))
        return _omit_result_keys(result, "hiddens", "last_hidden") if (("omit_outputs" in params and params["omit_outputs"]) or ("omit_outputs" in inputs and inputs["omit_outputs"])) else result

    def _m_mtp_commit_and_propose(self, params: Dict[str, Any]) -> Dict[str, Any]:
        ad, runner, inputs = _async_mod(), self._require_runner(), _require_inputs_dict(params, "mtp_commit_and_propose")
        batch, num_tokens = ad.validate_mtp_commit_and_propose_inputs(inputs)
        result = self._run_mtp_commit_and_propose(runner, inputs)
        ad.validate_mtp_commit_and_propose_result(result, batch, num_tokens)
        return _omit_result_keys(result, "hiddens", "last_hidden", "draft_hiddens") if (("omit_outputs" in params and params["omit_outputs"]) or ("omit_outputs" in inputs and inputs["omit_outputs"])) else result

    def _m_mtp_round_submit(self, params: Dict[str, Any]) -> Dict[str, Any]:
        ad, runner, inputs = _async_mod(), self._require_runner(), _require_inputs_dict(params, "mtp_round_submit")
        ad.validate_mtp_commit_and_propose_inputs(inputs)
        pipe = self._ensure_spec_pipeline(runner)
        try:
            ack = pipe.describe(pipe.submit(inputs))
        except (ad.PreEnqueueError, KeyError, ValueError, TypeError) as exc:
            raise protocol.WorkerRequestError(f"mtp_round_submit payload: {exc}") from exc
        protocol.validate_mtp_round_submit_ack(ack)
        if "async_chain" in dir(runner) and runner.async_chain is not None and ad.AsyncForwardChain in type(runner.async_chain).__mro__:
            self._max_combined_in_flight = max(self._max_combined_in_flight, int(ad.stats_runner_forward(runner)["stats"]["combined_in_flight"]))
        return ack

    def _m_mtp_round_fetch(self, params: Dict[str, Any]) -> Dict[str, Any]:
        ad = _async_mod()
        pipe = self._ensure_spec_pipeline(self._require_runner())
        handle, block, timeout_ms, probe_only = _parse_fetch_args(params, "mtp_round_fetch", min_handle=1)
        ack = ad.fetch_runner_mtp_round(pipe, handle, block=block, timeout_ms=timeout_ms, probe_only=probe_only)
        if probe_only:
            return ack
        protocol.validate_mtp_round_fetch_ack(ack)
        if "omit_outputs" in params and params["omit_outputs"]:
            out = dict(ack)
            if "result" in out and type(out["result"]) is dict:
                out["result"] = _omit_result_keys(out["result"], "hiddens", "last_hidden", "draft_hiddens")
            out["omitted"] = True
            return out
        return ack

    def _m_kv_read(self, params: Dict[str, Any]) -> bytes:
        runner = self._require_runner()
        blocks, layers, tag = _parse_blocks_layers(params)
        _preflight_kv_read_frame_size(runner, blocks, layers, tag=tag)
        payload = runner.kv_read(blocks, layers, tag=tag) if (tag is not None and runner.accepts_kv_tag) else runner.kv_read(blocks, layers)
        return _require_bytes(payload, "runner.kv_read return")

    @staticmethod
    def _invoke_runner_kv_write(
        runner: RunnerBase, blocks: List[int], layers: Optional[List[int]],
        payload: bytes, tag: Any, wait_for_completion: bool,
    ) -> int:
        if runner.forwards_wait_for_completion:
            if tag is not None and runner.accepts_kv_tag:
                return runner.kv_write(blocks, layers, payload, tag=tag, wait_for_completion=wait_for_completion)
            return runner.kv_write(blocks, layers, payload, wait_for_completion=wait_for_completion)
        if tag is not None and runner.accepts_kv_tag:
            return runner.kv_write(blocks, layers, payload, tag=tag)
        return runner.kv_write(blocks, layers, payload)

    def _m_kv_write(self, params: Dict[str, Any]) -> Dict[str, Any]:
        runner = self._require_runner()
        blocks, layers, tag = _parse_blocks_layers(params)
        payload = _require_bytes(params["payload"] if "payload" in params else None, "kv_write 'payload'")
        wait_for_completion = bool(params["wait_for_completion"] if "wait_for_completion" in params else False)
        if bool(runner.supports_concurrent_kv_io):
            written = self._invoke_runner_kv_write(runner, blocks, layers, payload, tag, wait_for_completion)
        else:
            with self._compute_lock:
                written = self._invoke_runner_kv_write(runner, blocks, layers, payload, tag, wait_for_completion)
        result: Dict[str, Any] = {"written": int(written), "bytes": int(written)}
        if wait_for_completion:
            if not bool(runner.handles_wait_for_completion):
                _sync_kv_write_completion(runner, layers, tag)
            result["completed"] = True
        return result

    def _m_kv_copy(self, params: Dict[str, Any]) -> Dict[str, Any]:
        runner = self._require_runner()
        source = _validate_int_list(params["source_blocks"] if "source_blocks" in params else None, "source_blocks")
        target = _validate_int_list(params["target_blocks"] if "target_blocks" in params else None, "target_blocks")
        if len(source) != len(target) or len(set(target)) != len(target):
            raise ValueError("KV copy requires equal lengths and unique target pages")
        raw_layers = params["layers"] if "layers" in params else None
        layers = _validate_int_list(raw_layers, "layers") if raw_layers is not None else None
        if layers is not None and len(set(layers)) != len(layers):
            raise ValueError("KV copy layers must be nonempty and unique")
        result = runner.copy_blocks(source, target, layers)
        if type(result) is not dict or ("copied_blocks" not in result or result["copied_blocks"] != len(source)) or ("completed" not in result or result["completed"] is not True):
            raise RuntimeError("runner did not acknowledge completed KV copy")
        return result

    def _m_kv_free(self, params: Dict[str, Any]) -> Dict[str, Any]:
        runner = self._require_runner()
        try:
            blocks = _validate_int_list(params["blocks"] if "blocks" in params else None, "blocks")
        except TypeError as exc:
            raise protocol.WorkerRequestError(f"kv_free: {exc}") from exc
        if any(b < 0 for b in blocks):
            raise protocol.WorkerRequestError(f"kv_free block ids must be >= 0, got {blocks!r}")
        tag = params["tag"] if "tag" in params else None
        if tag is not None and type(tag) is not str:
            raise protocol.WorkerRequestError(f"kv_free 'tag' must be str or None, got {type(tag).__name__}")
        res = runner.free_blocks(blocks, tag=tag) if (tag is not None and runner.accepts_kv_tag) else runner.free_blocks(blocks)
        return {"freed_blocks": len(blocks) if res is None else int(res), "completed": True}

    def _m_release_request(self, params: Dict[str, Any]) -> Dict[str, Any]:
        runner = self._require_runner()
        if "request_id" not in params:
            raise protocol.WorkerRequestError("release_request requires 'request_id'")
        rid = params["request_id"]
        if type(rid) is bool or (type(rid) is not int and not (type(rid) is str and rid.strip())):
            raise protocol.WorkerRequestError(f"release_request invalid request_id={rid!r}")
        return {"released": bool(runner.release_request(rid)), "request_id": rid}

    def _m_profile(self, params: Dict[str, Any]) -> Dict[str, Any]:
        runner = self._require_runner()
        action = params["action"] if "action" in params else None
        if type(action) is not str or not action.strip():
            raise protocol.WorkerRequestError(f"profile requires non-empty str 'action', got {action!r}")
        logdir = params["logdir"] if "logdir" in params else None
        if logdir is not None and type(logdir) is not str:
            raise protocol.WorkerRequestError(f"profile 'logdir' must be str or None, got {type(logdir).__name__}")
        try:
            return runner.profile_control(action=action.strip(), logdir=logdir)
        except ValueError as exc:
            raise protocol.WorkerRequestError(f"profile: {exc}") from exc

    def _m_gang_shutdown(self, params: Dict[str, Any]) -> Dict[str, Any]:
        del params

        def _finish() -> None:
            with self._exclusive_lifecycle_slot():
                runner, self._runner = self._runner, None
                _close_runner_best_effort(runner, "gang_shutdown")
            self.shutdown()

        timer = threading.Timer(0.05, _finish)
        timer.daemon = True
        timer.start()
        return {"shutting_down": True}

    def _bind(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self._host, self._port))
        sock.listen(self._backlog)
        sock.settimeout(_ACCEPT_POLL_INTERVAL_S)
        self._listen_sock = sock
        LOGGER.info("listening on %s:%d (methods: %s)", self._host, self._port, sorted(self._methods))

    def serve_forever(self) -> None:
        if self._listen_sock is None:
            self._bind()
        listen_sock = self._listen_sock
        assert listen_sock is not None
        self._running, self._serve_thread = True, threading.current_thread()
        try:
            while self._running:
                try:
                    conn, addr = listen_sock.accept()
                except socket.timeout:
                    continue
                except OSError as exc:
                    if not self._running:
                        break
                    if _is_transient_accept_error(exc):
                        self._warn_transient_accept(exc)
                        time.sleep(_ACCEPT_TRANSIENT_BACKOFF_S)
                        continue
                    LOGGER.exception("accept() failed")
                    break
                with self._conn_lock:
                    if len(self._conns) >= self._max_connections:
                        try:
                            conn.close()
                        except OSError:
                            pass
                        LOGGER.warning("connection rejected (limit=%d): %s", self._max_connections, addr)
                        continue
                    self._conns.add(conn)
                try:
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
                conn.settimeout(self._conn_timeout_s)
                threading.Thread(
                    target=self._serve_connection, args=(conn, addr),
                    name=f"tpu-worker-conn-{next(self._conn_seq)}", daemon=True,
                ).start()
        finally:
            self._running = False
            try:
                if self._sweep_pending:
                    self._sweep_conns()
            finally:
                self._serve_thread = None

    def _warn_transient_accept(self, exc: OSError) -> None:
        now = time.monotonic()
        if self._last_accept_warn_monotonic is None or now - self._last_accept_warn_monotonic >= _ACCEPT_WARN_INTERVAL_S:
            self._last_accept_warn_monotonic = now
            LOGGER.warning("transient accept() error (errno=%r), retrying: %s", exc.errno, exc)

    def _serve_connection(self, conn: socket.socket, addr: Any) -> None:
        peer = f"{addr[0]}:{addr[1]}" if type(addr) is tuple else str(addr)
        LOGGER.info("connection accepted from %s", peer)
        try:
            while self._running:
                try:
                    payload = protocol.recv_frame(conn, self._max_frame_bytes)
                except protocol.ConnectionClosedError:
                    break
                except socket.timeout:
                    LOGGER.info("connection %s idle timeout (%ss)", peer, self._conn_timeout_s)
                    break
                except protocol.FrameTooLargeError as exc:
                    self._try_send_error(conn, -1, f"frame too large: {exc}")
                    break
                try:
                    request = protocol.decode_request(payload)
                except protocol.ProtocolError as exc:
                    self._try_send_error(conn, -1, f"malformed request: {exc}")
                    continue
                response = self._handle_request(request)
                try:
                    protocol.send_frame(conn, protocol.encode_response(response))
                except OSError:
                    LOGGER.warning("failed to send response to %s; closing", peer)
                    break
                except protocol.FrameTooLargeError as exc:
                    self._try_send_error(conn, request.id, f"response frame too large: {exc}")
                    LOGGER.warning("response to %s#%d exceeds frame limit (%s); closing", request.method, request.id, exc)
                    break
                except (protocol.ProtocolError, pickle.PickleError, TypeError, RecursionError) as exc:
                    self._try_send_error(conn, request.id, f"response encode failed: {_format_error(exc)}")
                    LOGGER.warning("response to %s#%d unencodable (%s); closing", request.method, request.id, type(exc).__name__)
                    break
        except Exception:  # noqa: BLE001
            LOGGER.exception("unexpected error serving %s", peer)
        finally:
            self._close_conn(conn)
            LOGGER.info("connection %s closed", peer)

    def _close_conn(self, conn: socket.socket) -> None:
        with self._conn_lock:
            self._conns.discard(conn)
        try:
            conn.close()
        except OSError:
            pass

    def _try_send_error(self, conn: socket.socket, request_id: int, message: str) -> None:
        try:
            protocol.send_frame(conn, protocol.encode_response(protocol.make_error_response(request_id, message)))
        except OSError:
            pass

    def shutdown(self) -> None:
        self._running, self._sweep_pending = False, True
        sock, self._listen_sock = self._listen_sock, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if self._serve_thread is not None and threading.current_thread() is self._serve_thread:
            return
        self._sweep_conns()

    def _sweep_conns(self) -> None:
        self._sweep_pending = False
        with self._conn_lock:
            conns = list(self._conns)
        for conn in conns:
            for op in (lambda c: c.shutdown(socket.SHUT_RDWR), lambda c: c.close()):
                try:
                    op(conn)
                except OSError:
                    pass

    def __enter__(self) -> "WorkerServer": return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool:
        del exc_type, exc_value, traceback
        self.shutdown()
        return False


def _watchdog_disabled() -> bool:
    raw = (os.environ[_PARENT_WATCHDOG_ENV] if _PARENT_WATCHDOG_ENV in os.environ else "").strip().lower()
    return raw in ("0", "false", "no", "off")


def _resolve_watchdog_poll_s(poll_interval_s: Optional[float]) -> float:
    if poll_interval_s is not None:
        return max(0.05, float(poll_interval_s))
    raw = (os.environ[_PARENT_WATCHDOG_POLL_ENV] if _PARENT_WATCHDOG_POLL_ENV in os.environ else "").strip()
    if raw:
        try:
            return max(0.05, float(raw))
        except ValueError:
            LOGGER.warning("invalid %s=%r; using default %.1fs", _PARENT_WATCHDOG_POLL_ENV, raw, _DEFAULT_PARENT_WATCHDOG_POLL_S)
    return _DEFAULT_PARENT_WATCHDOG_POLL_S


def _start_parent_watchdog(*, initial_ppid: Optional[int] = None, poll_interval_s: Optional[float] = None, exit_grace_s: float = _PARENT_WATCHDOG_EXIT_GRACE_S, on_parent_exit: Optional[Callable[[], None]] = None, stop_event: Optional[threading.Event] = None) -> Optional[threading.Thread]:
    """Start daemon parent-PID watchdog so reparented workers release TPU FDs instead of orphaning."""
    if _watchdog_disabled(): return None
    ppid0 = os.getppid() if initial_ppid is None else int(initial_ppid)
    if ppid0 <= 1: return None
    poll_s, grace_s = _resolve_watchdog_poll_s(poll_interval_s), max(0.1, float(exit_grace_s))
    stop = stop_event if stop_event is not None else threading.Event()
    def _watch() -> None:
        while not stop.wait(poll_s):
            if (cur_ppid := os.getppid()) == ppid0: continue
            LOGGER.warning("parent process exited (initial_ppid=%d, current_ppid=%d); stopping TPU worker pid=%d", ppid0, cur_ppid, os.getpid())
            if on_parent_exit is not None:
                try: on_parent_exit()
                except Exception: LOGGER.exception("parent watchdog shutdown callback failed")  # noqa: BLE001
            try: os.kill(os.getpid(), signal.SIGTERM)
            except OSError: pass
            if stop.wait(grace_s): return
            LOGGER.error("TPU worker pid=%d still alive %.2fs after parent exit; forcing os._exit(0)", os.getpid(), grace_s)
            os._exit(0)
    th = threading.Thread(target=_watch, name="tpu-worker-parent-watchdog", daemon=True)
    th.start()
    return th

def main(argv: Optional[List[str]] = None) -> int:
    from .runtime import distributed as _dist
    p = argparse.ArgumentParser(prog="python -m rtp_llm.tpu.worker.server", description="RTP-LLM TPU Worker RPC server")
    p.add_argument("--host", default=protocol.DEFAULT_HOST)
    p.add_argument("--port", type=int, default=protocol.DEFAULT_PORT)
    p.add_argument("--conn-timeout", type=float, default=None, dest="conn_timeout")
    p.add_argument("--max-connections", type=int, default=0, dest="max_connections")
    p.add_argument("--runner", default=None)
    p.add_argument("--log-level", default="INFO", dest="log_level")
    _dist.add_distributed_cli_args(p)
    args = p.parse_args(argv)
    lvl_name = args.log_level.upper()
    logging.basicConfig(level=_LOG_LEVELS[lvl_name] if lvl_name in _LOG_LEVELS else logging.INFO, format="%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s")
    protocol.install_soft_watchdog()
    server = WorkerServer(host=args.host, port=args.port, runner_factory=_resolve_runner_factory(args.runner) if args.runner else None, conn_timeout_s=args.conn_timeout, max_connections=args.max_connections, distributed_cli=_dist.extract_distributed_cli_args(args))
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda signum, _frame: (LOGGER.info("signal %s received, shutting down", signum), server.shutdown()))
    watchdog_stop = threading.Event()
    _start_parent_watchdog(on_parent_exit=server.shutdown, stop_event=watchdog_stop)
    from .weights import remote_cache as _rc
    if (lru_url := _rc.maybe_start_shard_lru_server()) is not None:
        LOGGER.info("started TPU shard LRU HTTP server at %s", lru_url)
    LOGGER.info("starting TPU worker server at %s:%d", args.host, args.port)
    try:
        server.serve_forever()
    finally:
        watchdog_stop.set()
    LOGGER.info("TPU worker server stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
