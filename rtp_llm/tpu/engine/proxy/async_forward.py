"""Engine-side async forward consumer (pipelined ``forward_submit`` / ``forward_fetch``)."""

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Tuple

from ...protocol import (
    AUX_HIDDEN_STATES_KEY, CFG_SYNC_DEBUG, DEFAULT_ASYNC_CLIENT_WINDOW, DEFAULT_CLIENT_WINDOW,
    DEVICE_HIDDEN_HANDLE_KEY, FETCH_TIMEOUT_MS_DEFAULT, INPUT_MODE, MAX_CLIENT_WINDOW, METHOD_FORWARD_RESET,
    METHOD_FORWARD_SUBMIT, MODE_DECODE, MODE_MIXED, PROTOCOL_VERSION_V2, SYNC_DEBUG_LOG_PREFIX,
    WIRE_HIDDEN_SKIPPED_KEY, FetchAck, SubmitAck, WorkerError, WorkerRemoteError, WorkerRequestError,
    validate_fetch_ack, validate_submit_ack,
)
from ..config.engine_config import resolve_sync_debug

__all__ = [
    "CFG_ASYNC_FORWARD", "CFG_ASYNC_PIPELINE_DEPTH", "CFG_FETCH_TIMEOUT_MS", "MODE_OFF", "MODE_PROBING",
    "MODE_ASYNC", "MODE_V1", "AsyncStepStats", "is_decode_payload", "resolve_enabled", "resolve_fetch_timeout_ms",
    "resolve_pipeline_depth", "AsyncForwardConsumer",
]


@dataclass(frozen=True)
class AsyncStepStats:
    """Host-only typed step timing and pipeline observability record."""

    handle: int
    wire_shape: Tuple[int, ...]
    queue_ahead: int
    bucket: Optional[str]
    mode: Optional[str]
    pipeline_overlap: bool
    in_flight_after: int
    submit_to_fetch_ms: float
    fetch_rt_ms: float
    server_timings_us: Optional[Dict[str, int]]
    unconfirmed: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "handle": self.handle,
            "wire_shape": list(self.wire_shape),
            "queue_ahead": self.queue_ahead,
            "bucket": self.bucket,
            "mode": self.mode,
            "pipeline_overlap": self.pipeline_overlap,
            "in_flight_after": self.in_flight_after,
            "submit_to_fetch_ms": self.submit_to_fetch_ms,
            "fetch_rt_ms": self.fetch_rt_ms,
            "server_timings_us": dict(self.server_timings_us) if self.server_timings_us is not None else None,
            "unconfirmed": self.unconfirmed,
        }

CFG_ASYNC_FORWARD, CFG_FETCH_TIMEOUT_MS = "async_forward", "async_forward_fetch_ms"
CFG_ASYNC_PIPELINE_DEPTH = "async_pipeline_depth"
MODE_OFF, MODE_PROBING, MODE_ASYNC, MODE_V1 = "off", "probing", "async", "v1"
_TRUTHY, _LOGGER = ("1", "true", "yes", "on"), logging.getLogger(__name__)
_WORKER_FAILED_PREFIX = f"{METHOD_FORWARD_SUBMIT} failed on worker: "


def is_decode_payload(payload: Mapping[str, Any]) -> bool:
    if payload.get("dspark_phase") is not None:
        return True
    mode = payload.get(INPUT_MODE)
    return mode in (MODE_DECODE, MODE_MIXED) if mode is not None else "token_ids" in payload


def resolve_enabled(cfg: Optional[Dict[str, Any]] = None) -> bool:
    from ..config.engine_config import cfg_value
    raw = cfg_value(cfg, CFG_ASYNC_FORWARD)
    return True if (raw is None or not str(raw).strip()) else str(raw).strip().lower() in _TRUTHY


def resolve_fetch_timeout_ms(cfg: Optional[Dict[str, Any]] = None) -> int:
    from ..config.engine_config import cfg_value
    raw = cfg_value(cfg, CFG_FETCH_TIMEOUT_MS)
    if raw is None or not str(raw).strip():
        return FETCH_TIMEOUT_MS_DEFAULT
    val = int(str(raw).strip())
    if not 1 <= val < 120_000:
        raise ValueError(f"{CFG_FETCH_TIMEOUT_MS} must be within [1, 120000) ms, got {val}")
    return val


def resolve_pipeline_depth(cfg: Optional[Dict[str, Any]] = None) -> int:
    from ..config.engine_config import cfg_value
    raw = cfg_value(cfg, CFG_ASYNC_PIPELINE_DEPTH)
    if raw is None or not str(raw).strip():
        return 2
    val = int(str(raw).strip())
    if not 1 <= val <= MAX_CLIENT_WINDOW:
        raise ValueError(f"{CFG_ASYNC_PIPELINE_DEPTH} must be within [1, {MAX_CLIENT_WINDOW}], got {val}")
    return val


class AsyncForwardConsumer:
    """Engine-side consumer for two-phase pipelined ``forward_submit`` / ``forward_fetch`` RPCs."""

    def __init__(
        self,
        client_getter: Callable[[], Any],
        *,
        cfg: Optional[Dict[str, Any]] = None,
        fetch_client_getter: Optional[Callable[[], Any]] = None,
        pipeline_depth: Optional[int] = None,
        sync_debug: Optional[bool] = None,
    ) -> None:
        if client_getter is None:
            raise TypeError("client_getter must not be None")
        self._client_getter = client_getter
        self._fetch_client_getter = fetch_client_getter if fetch_client_getter is not None else client_getter
        self._enabled = resolve_enabled(cfg)
        self._sync_debug = bool(sync_debug) if sync_debug is not None else resolve_sync_debug(cfg)
        self._fetch_timeout_ms = resolve_fetch_timeout_ms(cfg)
        if self._sync_debug:
            self._pipeline_depth = DEFAULT_CLIENT_WINDOW
            _LOGGER.warning(
                "%s sync_debug=True enabled on AsyncForwardConsumer: forcing pipeline_depth=1 and allowing sync/v1 forward",
                SYNC_DEBUG_LOG_PREFIX,
            )
        else:
            self._pipeline_depth = resolve_pipeline_depth(cfg) if pipeline_depth is None else max(1, min(int(pipeline_depth), MAX_CLIENT_WINDOW))
        self._lock, self._mode, self._reason = threading.RLock(), (MODE_PROBING if self._enabled else MODE_OFF), None
        self._recent: Deque[AsyncStepStats] = deque(maxlen=32)
        self._last: Optional[AsyncStepStats] = None
        self._in_flight: Deque[Tuple[SubmitAck, float]] = deque()
        self._max_in_flight_observed = 0
        self._pipelined_steps = 0
        self._last_device_hidden_handle: Optional[int] = None
        self._device_hidden_handles: Dict[int, int] = {}

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def pipeline_depth(self) -> int:
        return self._pipeline_depth

    @property
    def in_flight_depth(self) -> int:
        with self._lock:
            return len(self._in_flight)

    @property
    def in_flight_handles(self) -> List[int]:
        with self._lock:
            return [ack.handle for ack, _ in self._in_flight]

    @property
    def last_device_hidden_handle(self) -> Optional[int]:
        with self._lock:
            return self._last_device_hidden_handle

    def device_hidden_handle_for(self, handle: int) -> Optional[int]:
        with self._lock:
            return self._device_hidden_handles[handle] if handle in self._device_hidden_handles else None

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "mode": self._mode, "enabled": self._enabled, "sync_debug": self._sync_debug, "reason": self._reason,
                "fetch_timeout_ms": self._fetch_timeout_ms, "pipeline_depth": self._pipeline_depth,
                "in_flight_depth": len(self._in_flight), "max_in_flight_observed": self._max_in_flight_observed,
                "pipelined_steps": self._pipelined_steps, "last_device_hidden_handle": self._last_device_hidden_handle,
                "last_step": self._last.to_dict() if self._last is not None else None, "recent_steps": len(self._recent),
            }

    def last_step_stats(self) -> Optional[AsyncStepStats]:
        with self._lock:
            return self._last

    def _probe_if_needed_locked(self) -> None:
        if self._mode != MODE_PROBING:
            return
        health = self._client_getter().health()
        ver = health.get("protocol_version") if type(health) is dict else None
        if type(ver) is not int:
            self._set_mode(MODE_V1, f"health().protocol_version malformed: {ver!r}")
        elif ver < PROTOCOL_VERSION_V2:
            self._set_mode(MODE_V1, f"worker protocol v{ver} < v{PROTOCOL_VERSION_V2} (forward_submit absent)", logging.INFO)
        else:
            self._set_mode(MODE_ASYNC, f"worker protocol v{ver} >= v{PROTOCOL_VERSION_V2}", logging.INFO)

    def submit_async(self, payload: Dict[str, Any], *, client_window: Optional[int] = None) -> SubmitAck:
        """Non-blocking phase 1: enqueue ``payload`` on worker and return ``SubmitAck`` immediately."""
        is_dec = is_decode_payload(payload)
        if not self._enabled:
            raise WorkerRequestError("TPU decode is async-only; async_forward cannot be disabled for submit_async")
        eff_win = max(DEFAULT_CLIENT_WINDOW, min(int(client_window) if client_window is not None else (DEFAULT_CLIENT_WINDOW if self._sync_debug else max(DEFAULT_ASYNC_CLIENT_WINDOW, self._pipeline_depth)), MAX_CLIENT_WINDOW))
        with self._lock:
            self._probe_if_needed_locked()
            if self._mode == MODE_V1:
                raise WorkerError(f"TPU full-async mode forbids synchronous v1 fallback; submit_async requires protocol v2 ({self._reason})")
            client, t0 = self._client_getter(), time.monotonic()
            try:
                raw_ack = client.forward_submit(payload, client_window=eff_win)
                ack = validate_submit_ack(raw_ack)
            except WorkerRemoteError as exc:
                if _is_capability_miss(exc):
                    self._set_mode(MODE_V1, f"forward_submit unsupported on worker: {exc}")
                    if not self._sync_debug or is_dec:
                        raise WorkerError(f"TPU full-async mode requires forward_submit on worker: {exc}") from exc
                raise
            self._in_flight.append((ack, t0))
            if len(self._in_flight) > self._max_in_flight_observed:
                self._max_in_flight_observed = len(self._in_flight)
            if ack.device_hidden_handle is not None:
                self._device_hidden_handles[ack.handle] = int(ack.device_hidden_handle)
                self._last_device_hidden_handle = ack.device_hidden_handle
            return ack

    def fetch_async(
        self, handle: Optional[int] = None, *, block: bool = True, timeout_ms: Optional[int] = None
    ) -> Dict[str, Any]:
        """Phase 2: collect a previously submitted handle in FIFO order (non-blocking when ``block=False``)."""
        eff_timeout = self._fetch_timeout_ms if timeout_ms is None else int(timeout_ms)
        with self._lock:
            if not self._in_flight:
                raise WorkerError("fetch_async called with no in-flight forward handles")
            oldest_ack, t0 = self._in_flight[0]
            target_handle = oldest_ack.handle if handle is None else int(handle)
            if target_handle != oldest_ack.handle:
                raise WorkerError(f"out-of-order fetch_async: handle {target_handle} != oldest {oldest_ack.handle}")
            was_overlapped = len(self._in_flight) >= 2
            fetch_client = self._fetch_client_getter()
            separate_conn = self._fetch_client_getter is not self._client_getter

        t1 = time.monotonic()
        try:
            if separate_conn:
                raw_fetch = fetch_client.forward_fetch(target_handle, block=bool(block), timeout_ms=eff_timeout)
            else:
                with self._lock:
                    raw_fetch = fetch_client.forward_fetch(target_handle, block=bool(block), timeout_ms=eff_timeout)
            fack = validate_fetch_ack(raw_fetch)
        except WorkerRemoteError as exc:
            with self._lock:
                self._in_flight.clear()
                self._device_hidden_handles.clear()
                self._recover_stranded_handle_locked(self._client_getter(), exc, is_remote=True)
            raise
        except WorkerError as exc:
            with self._lock:
                self._in_flight.clear()
                self._device_hidden_handles.clear()
                self._recover_stranded_handle_locked(self._client_getter(), exc, is_remote=False)
            raise

        if not fack.ready:
            if block:
                with self._lock:
                    self._in_flight.clear()
                    self._device_hidden_handles.clear()
                    msg = f"forward_fetch returned ready={fack.ready} for handle {target_handle}"
                    self._fail_stranded(self._client_getter(), msg, f"{msg} with block=True (server contract violation)")
            return {"ready": False, "handle": target_handle, "in_flight": fack.in_flight, "unconfirmed": fack.unconfirmed}

        if fack.hidden is None and not fack.wire_hidden_skipped:
            with self._lock:
                self._in_flight.clear()
                self._device_hidden_handles.clear()
                msg = f"forward_fetch returned hidden=None for handle {target_handle}"
                self._fail_stranded(self._client_getter(), msg, f"{msg} with block=True (server contract violation)")
        if fack.handle != target_handle:
            with self._lock:
                self._in_flight.clear()
                self._device_hidden_handles.clear()
                self._fail_stranded(self._client_getter(), f"forward_fetch handle mismatch: submitted {target_handle}, ack {fack.handle}")

        with self._lock:
            if self._in_flight and self._in_flight[0][0].handle == target_handle:
                self._in_flight.popleft()
            submit_dev_hdl = self._device_hidden_handles.pop(target_handle, None)
            eff_dev_hdl = fack.device_hidden_handle if fack.device_hidden_handle is not None else submit_dev_hdl
            if was_overlapped:
                self._pipelined_steps += 1
            if eff_dev_hdl is not None:
                self._last_device_hidden_handle = int(eff_dev_hdl)
            step = AsyncStepStats(
                handle=oldest_ack.handle,
                wire_shape=tuple(oldest_ack.shape),
                queue_ahead=oldest_ack.queue_ahead,
                bucket=oldest_ack.bucket,
                mode=oldest_ack.mode,
                pipeline_overlap=was_overlapped,
                in_flight_after=len(self._in_flight),
                submit_to_fetch_ms=round((t1 - t0) * 1000.0, 3),
                fetch_rt_ms=round((time.monotonic() - t1) * 1000.0, 3),
                server_timings_us=dict(fack.timings_us) if fack.timings_us is not None else None,
                unconfirmed=fack.unconfirmed,
            )
            self._last = step
            self._recent.append(step)

        return _pack_fetch_result(fack, raw_fetch, device_hidden_handle=eff_dev_hdl)

    def submit_and_collect_prev(
        self, payload: Dict[str, Any], *, client_window: Optional[int] = None, timeout_ms: Optional[int] = None
    ) -> Tuple[SubmitAck, Optional[Dict[str, Any]]]:
        """Submit step ``t`` at depth >= 2, then lazily collect completed step ``t-1`` if window is full."""
        eff_depth = max(2, self._pipeline_depth if client_window is None else int(client_window))
        ack = self.submit_async(payload, client_window=eff_depth)
        if self.in_flight_depth >= eff_depth:
            return ack, self.fetch_async(block=True, timeout_ms=timeout_ms)
        return ack, None

    def drain(self, *, timeout_ms: Optional[int] = None) -> List[Dict[str, Any]]:
        """Collect all remaining in-flight handles in FIFO order."""
        results: List[Dict[str, Any]] = []
        while self.in_flight_depth > 0:
            results.append(self.fetch_async(block=True, timeout_ms=timeout_ms))
        return results

    def forward(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        is_dec = is_decode_payload(payload)
        if not self._enabled:
            if is_dec and not self._sync_debug:
                raise WorkerRequestError("TPU decode is async-only; async_forward cannot be disabled for decode")
            return self._client_getter().forward(payload)
        with self._lock:
            self._probe_if_needed_locked()
            if self._mode == MODE_V1:
                if not self._sync_debug:
                    raise WorkerError(
                        f"TPU full-async mode forbids synchronous v1 fallback across all phases ({self._reason})"
                    )
                return self._client_getter().forward(payload)
            win = DEFAULT_CLIENT_WINDOW if self._sync_debug else max(DEFAULT_ASYNC_CLIENT_WINDOW, self._pipeline_depth)
            try:
                ack = self.submit_async(payload, client_window=win)
            except WorkerRemoteError:
                if self._mode == MODE_V1 and self._sync_debug:
                    return self._client_getter().forward(payload)
                raise
            res: Dict[str, Any] = {}
            while self._in_flight:
                cur_h = self._in_flight[0][0].handle
                res = self.fetch_async(cur_h, block=True)
                if cur_h == ack.handle:
                    break
            return res

    def _set_mode(self, mode: str, reason: str, level: int = logging.WARNING) -> None:
        self._mode, self._reason = mode, reason
        _LOGGER.log(level, "async forward consumer -> %s: %s", mode, reason)

    def _fail_stranded(self, client: Any, detail: str, raise_detail: Optional[str] = None) -> None:
        self._recover_stranded_handle_locked(client, WorkerError(detail))
        raise WorkerError(raise_detail or detail)

    def reset(self) -> Any:
        with self._lock:
            self._in_flight.clear()
            self._device_hidden_handles.clear()
            self._last_device_hidden_handle = None
            return self._client_getter().send_request(METHOD_FORWARD_RESET)

    def _recover_stranded_handle_locked(
        self, client: Any, exc: WorkerError, *, is_remote: bool = False
    ) -> None:
        if is_remote and "ChainExecutionError" in str(exc):
            _LOGGER.error("async forward fetch failed with chain poison; no auto-reset: %s", exc)
            return
        try:
            dropped = client.send_request(METHOD_FORWARD_RESET)
            _LOGGER.warning("async forward fetch failed (%s); forward_reset dropped handles=%s", exc, dropped.get("dropped") if type(dropped) is dict else dropped)
        except Exception as reset_exc:  # noqa: BLE001
            _LOGGER.warning("forward_reset after fetch failure failed: %s", reset_exc)


def _pack_fetch_result(fack: FetchAck, raw_fetch: Any, *, device_hidden_handle: Optional[int] = None) -> Dict[str, Any]:
    from rtp_llm.tpu.protocol import OUTPUT_LOGITS, OUTPUT_SAMPLED_PROBS, OUTPUT_SAMPLED_TOKENS

    out: Dict[str, Any] = {}
    if fack.hidden is not None:
        out["hidden_states"] = fack.hidden
    if fack.wire_hidden_skipped:
        out[WIRE_HIDDEN_SKIPPED_KEY] = True
    eff_dev_hdl = fack.device_hidden_handle if fack.device_hidden_handle is not None else device_hidden_handle
    if eff_dev_hdl is not None:
        out[DEVICE_HIDDEN_HANDLE_KEY] = int(eff_dev_hdl)
    if fack.logits is not None:
        out[OUTPUT_LOGITS] = fack.logits
    if fack.sampled_tokens is not None:
        out[OUTPUT_SAMPLED_TOKENS] = fack.sampled_tokens
    if fack.sampled_probs is not None:
        out[OUTPUT_SAMPLED_PROBS] = fack.sampled_probs
    if type(raw_fetch) is dict and raw_fetch.get(AUX_HIDDEN_STATES_KEY) is not None:
        out[AUX_HIDDEN_STATES_KEY] = raw_fetch[AUX_HIDDEN_STATES_KEY]
    return out


def _is_capability_miss(exc: WorkerRemoteError) -> bool:
    if not (txt := str(exc)).startswith(_WORKER_FAILED_PREFIX):
        return False
    return txt[len(_WORKER_FAILED_PREFIX) :].split(":", 1)[0].strip() == "NotImplementedError"
