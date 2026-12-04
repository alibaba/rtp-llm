# -*- coding: utf-8 -*-
"""Shared FIFO async queue base, speculative round pipeline, device spec cache, and future-token map."""

from __future__ import annotations

import collections
import concurrent.futures
import itertools
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from typing import Any, Callable, Deque, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

from rtp_llm.tpu import protocol
from rtp_llm.tpu.protocol import (
    DEVICE_HIDDEN_HANDLE_KEY, MTP_INPUT_PAIRED_HIDDENS, MTP_INPUT_PAIRED_HIDDENS_HANDLE,
    MTP_INPUT_PAIRED_HIDDEN_ROWS, MTP_INPUT_REQUEST_SLOTS, MTP_INPUT_SEED_HIDDENS,
    MTP_INPUT_SEED_HIDDENS_HANDLE, MTP_INPUT_USE_AUX_HIDDEN, WorkerError,
)

from .batch_meta import BoolResolution, resolve_flag
from .bf16_wire import jax_to_wire

__all__ = [
    "ASYNC_SUBST_CONFIG_KEY", "ASYNC_SUBST_ENV_KEY", "AsyncSpecPipeline", "AsyncTokenSubstitutor",
    "ChainError", "ChainExecutionError", "ChainPoisonedError", "ChainRecoveryRequiredError",
    "ChainStateError", "ChainTimeoutError", "DeviceFuture", "DeviceSpecEntry", "DeviceSpecStateCache",
    "FetchOrderError", "ForwardMeta", "FutureMapLayout", "InFlightLimitError", "META_TOTAL_TOKENS", "PendingState",
    "PostEnqueueError", "PreEnqueueError", "SpecDispatchResult", "SpecRoundFuture", "SpecStepMeta",
    "_FifoAsyncQueueBase", "_is_jax_obj", "async_token_subst_enabled", "prewarm_future_map_helpers",
    "resolve_future_token_ids", "update_future_token_ids_map", "update_future_token_map_rows", "validate_mtp_commit_and_propose_inputs",
    "validate_mtp_commit_and_propose_result", "validate_mtp_commit_inputs", "validate_mtp_commit_result",
    "validate_mtp_propose_inputs", "validate_mtp_propose_result",
]

ASYNC_SUBST_CONFIG_KEY, ASYNC_SUBST_ENV_KEY, META_TOTAL_TOKENS = "async_token_subst", "TPU_ASYNC_TOKEN_SUBST", "total_tokens"
_NON_CALLABLE_BUILTINS = (type(None), bool, int, float, str, bytes, bytearray, list, tuple, dict, set, frozenset)


class ChainError(WorkerError): pass
class ChainStateError(ChainError): pass
class InFlightLimitError(ChainStateError): pass
class FetchOrderError(ChainStateError): pass
class ChainPoisonedError(ChainError): pass
class ChainRecoveryRequiredError(ChainError): pass
class ChainExecutionError(ChainError): pass
class ChainTimeoutError(ChainError): pass
class PreEnqueueError(ChainError): pass
class PostEnqueueError(ChainError): pass


class PendingState(Enum):
    SUBMITTED = "submitted"
    FETCHING = "fetching"
    MATERIALIZED = "materialized"
    FAILED = "failed"


class DeviceFuture:
    """Static base contract for asynchronous device result futures."""

    _future_kind: str = ""
    has_aux_or_extra: bool = False

    def is_ready(self) -> bool: raise NotImplementedError  # pragma: no cover
    def block_until_ready(self) -> None: raise NotImplementedError  # pragma: no cover
    def device_get(self) -> Any: raise NotImplementedError  # pragma: no cover

    def aux_wire(self, total_tokens: int) -> Optional[Tuple[bytes, str, List[int]]]:
        del total_tokens
        return None

    def extra_keys(self) -> Dict[str, Any]: return {}


def _is_jax_obj(val: Any) -> bool:
    mod = type(val).__module__
    return mod.startswith("jax") or mod.startswith("jaxlib")


def _extract_device_refs(hidden_obj: Any, aux_obj: Any = None) -> Tuple[Any, Any]:
    """Extract raw device arrays from futures without triggering any host sync."""
    mro = type(hidden_obj).__mro__
    if DeviceFuture in mro:
        kind = hidden_obj._future_kind
        if kind in ("multi", "sampled") or "MultiTensorFuture" in {c.__name__ for c in mro}:
            return hidden_obj.hidden_device, (hidden_obj.aux_device if aux_obj is None else aux_obj)
        if kind == "jax":
            return hidden_obj.array, aux_obj
        if kind == "host":
            return hidden_obj._arr, aux_obj
    return hidden_obj, aux_obj


def _concat_device_aux(aux_obj: Any, axis: int = -1) -> Any:
    if type(aux_obj) not in (tuple, list):
        return aux_obj
    items = [a.array if (DeviceFuture in type(a).__mro__ and a._future_kind == "jax") else a for a in aux_obj]
    if len(items) == 1:
        return items[0]
    if any(_is_jax_obj(it) for it in items):
        import jax.numpy as jnp
        return jnp.concatenate(items, axis=axis)
    import numpy as np
    return np.concatenate([np.asarray(it) for it in items], axis=axis)


@dataclass(frozen=True)
class ForwardMeta:
    """Host-only typed step metadata for AsyncForwardChain and RunnerBase."""

    total_tokens: int
    bucket_rows: int
    hidden_size: int
    dtype: str = "bfloat16"
    mode: Optional[str] = None
    num_seqs: Optional[int] = None
    bucket: Optional[str] = None
    device_hidden_handle: Optional[int] = None
    skip_wire_hidden: bool = False
    aux_fut_tok: Optional[int] = None
    prefix_hit_tokens: Optional[Tuple[int, ...]] = None
    stage_carry_dev: Any = None


@dataclass(frozen=True)
class SpecStepMeta:
    """Host-only typed metadata for speculative round dispatch results."""

    first_dev: Any = None
    total_tokens: Optional[int] = None


@dataclass
class DeviceSpecEntry:
    """Device-resident hidden/aux/token entry cached without host materialization."""
    handle: int
    hidden: Any = None
    aux: Any = None
    tokens: Any = None
    meta: Optional[Union[ForwardMeta, SpecStepMeta]] = None
    created_ts: float = field(default_factory=time.monotonic)


class DeviceSpecStateCache:
    """Bounded device-resident cache for verify hiddens/aux/tokens keyed by step handle or slot."""

    def __init__(self, max_entries: int = 16) -> None:
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError(f"max_entries must be int >= 1, got {max_entries!r}")
        self._max_entries = int(max_entries)
        self._lock = threading.RLock()
        self._entries: "collections.OrderedDict[int, DeviceSpecEntry]" = collections.OrderedDict()
        self._by_slot: Dict[int, DeviceSpecEntry] = {}
        self._hits = self._misses = self._puts = self._evictions = 0

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def put(
        self, handle: int, *, hidden: Any = None, aux: Any = None, tokens: Any = None,
        slots: Optional[Sequence[int]] = None, meta: Optional[Union[ForwardMeta, SpecStepMeta]] = None,
    ) -> int:
        dev_h, dev_a = _extract_device_refs(hidden, aux)
        entry = DeviceSpecEntry(int(handle), dev_h, dev_a, tokens, meta)
        with self._lock:
            self._entries.pop(entry.handle, None)
            while len(self._entries) >= self._max_entries:
                _, evicted = self._entries.popitem(last=False)
                self._evictions += 1
                for sk in [k for k, v in self._by_slot.items() if v.handle == evicted.handle]:
                    self._by_slot.pop(sk, None)
            self._entries[entry.handle] = entry
            self._puts += 1
            if slots is not None:
                for slot in slots:
                    if type(slot) is int and slot >= 0:
                        self._by_slot[int(slot)] = entry
        return entry.handle

    def get(self, handle: int) -> Optional[DeviceSpecEntry]:
        with self._lock:
            if (entry := (self._entries[int(handle)] if int(handle) in self._entries else None)) is None:
                self._misses += 1
                return None
            self._hits += 1
            self._entries.move_to_end(entry.handle)
            return entry

    def get_by_slot(self, slot: int) -> Optional[DeviceSpecEntry]:
        with self._lock:
            if (entry := (self._by_slot[int(slot)] if int(slot) in self._by_slot else None)) is None:
                self._misses += 1
                return None
            self._hits += 1
            return entry

    def get_device_tensor(self, handle: int, *, prefer_aux: bool = True, rows: Optional[Sequence[int]] = None, slice_to_total: bool = True) -> Any:
        entry = self.get(handle)
        if entry is None:
            raise KeyError(f"device_hidden_handle {handle} not found in DeviceSpecStateCache")
        raw = entry.aux if (prefer_aux and entry.aux is not None) else entry.hidden
        if raw is None:
            raise KeyError(f"device_hidden_handle {handle} has no cached hidden/aux tensor")
        tensor = _concat_device_aux(raw)
        if rows is not None:
            row_idx = [int(r) for r in rows]
            if _is_jax_obj(tensor):
                import jax.numpy as jnp
                return tensor[jnp.asarray(row_idx, dtype=jnp.int32)]
            import numpy as np
            return np.asarray(tensor)[np.asarray(row_idx, dtype=np.int64)]
        tot = entry.meta.total_tokens if entry.meta is not None else None
        if slice_to_total and tot is not None and len(tensor.shape) >= 2 and int(tot) < int(tensor.shape[0]):
            return tensor[: int(tot)]
        return tensor

    def resolve_spec_inputs(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        """Resolve paired_hiddens_handle / seed_hiddens_handle into device tensors with zero D2H."""
        out, prefer_aux = dict(inputs), bool(inputs[MTP_INPUT_USE_AUX_HIDDEN] if MTP_INPUT_USE_AUX_HIDDEN in inputs else True)
        if (p_hdl := (out[MTP_INPUT_PAIRED_HIDDENS_HANDLE] if MTP_INPUT_PAIRED_HIDDENS_HANDLE in out else None)) is not None and (MTP_INPUT_PAIRED_HIDDENS not in out or out[MTP_INPUT_PAIRED_HIDDENS] is None):
            p_rows = out[MTP_INPUT_PAIRED_HIDDEN_ROWS] if MTP_INPUT_PAIRED_HIDDEN_ROWS in out else None
            dev_t = self.get_device_tensor(int(p_hdl), prefer_aux=prefer_aux, rows=None, slice_to_total=False)
            if p_rows is None and (entry := self.get(int(p_hdl))) is not None and entry.meta is not None and len(dev_t.shape) >= 2 and int(entry.meta.total_tokens) < int(dev_t.shape[0]):
                if _is_jax_obj(dev_t):
                    p_rows = list(range(int(entry.meta.total_tokens)))
                else:
                    dev_t = dev_t[: int(entry.meta.total_tokens)]
            from rtp_llm.tpu.worker.modules.speculative.mtp import DevicePairedHiddens
            out[MTP_INPUT_PAIRED_HIDDENS] = DevicePairedHiddens(dev_t, rows=p_rows)
        if (s_hdl := (out[MTP_INPUT_SEED_HIDDENS_HANDLE] if MTP_INPUT_SEED_HIDDENS_HANDLE in out else None)) is not None and (MTP_INPUT_SEED_HIDDENS not in out or out[MTP_INPUT_SEED_HIDDENS] is None):
            out[MTP_INPUT_SEED_HIDDENS] = self.get_device_tensor(int(s_hdl), prefer_aux=prefer_aux, rows=(out[MTP_INPUT_PAIRED_HIDDEN_ROWS] if MTP_INPUT_PAIRED_HIDDEN_ROWS in out else None))
        return out

    def evict(self, handle: int) -> bool:
        with self._lock:
            if (removed := self._entries.pop(int(handle), None)) is None:
                return False
            for sk in [k for k, v in self._by_slot.items() if v.handle == removed.handle]:
                self._by_slot.pop(sk, None)
            return True

    def clear(self) -> int:
        with self._lock:
            n = len(self._entries)
            self._entries.clear()
            self._by_slot.clear()
            return n

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "entries": len(self._entries), "max_entries": self._max_entries, "slot_entries": len(self._by_slot),
                "puts": self._puts, "hits": self._hits, "misses": self._misses, "evictions": self._evictions,
            }


class _FifoAsyncQueueBase:
    """Shared FIFO reservation, epoch, poison, fetch-order, timing, and reset machinery."""

    _queue_kind: str = "chain"

    def __init__(
        self, dispatch_fn: Any, *, max_in_flight: int = 1, name: str = "async_chain",
        spec_cache: Optional[DeviceSpecStateCache] = None,
    ) -> None:
        if type(dispatch_fn) in _NON_CALLABLE_BUILTINS:
            raise TypeError(f"dispatch_fn must be callable, got {type(dispatch_fn).__name__}")
        if type(max_in_flight) is not int or max_in_flight < 1:
            raise ValueError(f"max_in_flight must be int >= 1, got {max_in_flight!r}")
        self._dispatch_fn, self._max_in_flight, self._name = dispatch_fn, int(max_in_flight), str(name)
        self._lock = threading.RLock()
        self._pending: "collections.OrderedDict[int, Any]" = collections.OrderedDict()
        self._reserved = self._epoch = self._submitted_total = self._materialized_total = 0
        self._host_sync_count = self._max_observed_in_flight = 0
        self._handle_seq = itertools.count(1)
        self._poisoned: Optional[BaseException] = None
        self._recovery_required: Optional[str] = None
        self._timings: Deque[Dict[str, int]] = collections.deque(maxlen=256)
        self._spec_cache = spec_cache if spec_cache is not None else DeviceSpecStateCache(max(16, int(max_in_flight) * 4))

    @property
    def name(self) -> str: return self._name
    @property
    def max_in_flight(self) -> int: return self._max_in_flight
    @property
    def spec_cache(self) -> DeviceSpecStateCache: return self._spec_cache

    def _check_poison_locked(self) -> None:
        if self._poisoned is not None:
            suffix = "; call forward_reset" if self._queue_kind == "chain" else ""
            raise ChainPoisonedError(f"[{self._name}] {self._queue_kind} poisoned: {self._poisoned}{suffix}") from self._poisoned

    def _check_recovery_locked(self) -> None:
        if self._recovery_required is not None:
            raise ChainRecoveryRequiredError(f"[{self._name}] chain recovery required: {self._recovery_required}")

    def _reserve_slot(self, *, check_recovery: bool = False) -> int:
        with self._lock:
            self._check_poison_locked()
            if check_recovery:
                self._check_recovery_locked()
            if len(self._pending) + self._reserved >= self._max_in_flight:
                raise InFlightLimitError(f"[{self._name}] in-flight {len(self._pending) + self._reserved} >= max {self._max_in_flight}")
            self._reserved += 1
            return self._epoch

    def _release_reserved(self, epoch: int) -> None:
        with self._lock:
            if epoch == self._epoch:
                self._reserved -= 1

    def _commit_pending_locked(self, handle: int, entry: Any) -> int:
        self._pending[handle] = entry
        self._submitted_total += 1
        if len(self._pending) > self._max_observed_in_flight:
            self._max_observed_in_flight = len(self._pending)
        return handle

    def _require_oldest_locked(self, handle: int) -> Any:
        if (pending := (self._pending[handle] if handle in self._pending else None)) is None:
            raise ChainStateError(f"[{self._name}] unknown or consumed handle {handle} (pending={list(self._pending)})")
        if handle != (oldest := next(iter(self._pending))):
            raise FetchOrderError(f"[{self._name}] out-of-order fetch: handle {handle} precedes oldest {oldest}")
        return pending

    def _begin_fetch(self, handle: int) -> Any:
        if type(handle) is not int:
            raise ChainStateError(f"handle must be int, got {handle!r}")
        with self._lock:
            pending = self._require_oldest_locked(handle)
            if pending.state == PendingState.FAILED:
                raise ChainExecutionError(f"[{self._name}] handle {handle} failed") from pending.error
            if pending.state == PendingState.FETCHING:
                raise ChainStateError(f"[{self._name}] handle {handle} already fetching")
            self._check_poison_locked()
            pending.state = PendingState.FETCHING
            return pending

    def _wait_ready_or_not_ready(
        self, pending: Any, probe_fn: Callable[[], bool], *, block: bool, timeout_s: Optional[float], poll_interval_s: float
    ) -> Optional[Dict[str, Any]]:
        if block:
            deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
            rf = pending.round_future if "round_future" in dir(pending) else None
            wfn = rf._wait_ready_fn if (rf is not None and "_wait_ready_fn" in dir(rf)) else None
            sleep_s = min(max(0.0, float(poll_interval_s)), 0.00005)
            max_sleep = max(0.0, float(poll_interval_s))
            while not probe_fn():
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise ChainTimeoutError(f"[{self._name}] fetch handle {pending.handle} timed out after {timeout_s}s")
                else:
                    rem = None
                if wfn is not None:
                    wfn(rem)
                else:
                    time.sleep(sleep_s)
                    sleep_s = min(max_sleep, sleep_s * 1.5) if max_sleep > 0 else 0.0
            return None
        if not probe_fn():
            with self._lock:
                return {"ready": False, "handle": pending.handle, "in_flight": len(self._pending), "unconfirmed": self._submitted_total - self._materialized_total}
        return None

    def _complete_fetch(self, pending: Any, timings: Dict[str, int], *, host_sync: bool) -> Tuple[int, int]:
        with self._lock:
            pending.state = PendingState.MATERIALIZED
            self._pending.pop(pending.handle, None)
            self._materialized_total += 1
            if host_sync:
                self._host_sync_count += 1
            self._timings.append(timings)
            return len(self._pending), self._submitted_total - self._materialized_total

    def _restore_fetching(self, pending: Any) -> None:
        with self._lock:
            if pending.state == PendingState.FETCHING:
                pending.state = PendingState.SUBMITTED

    def _fail(self, pending: Any, exc: BaseException) -> bool:
        with self._lock:
            if pending.epoch != self._epoch:
                return False
            pending.state, pending.error = PendingState.FAILED, exc
            if self._poisoned is None:
                self._poisoned = exc
            return True

    def _base_stats(self, *, include_recovery: bool = False) -> Dict[str, Any]:
        with self._lock:
            cs = self._spec_cache.stats()
            out: Dict[str, Any] = {
                "name": self._name, "max_in_flight": self._max_in_flight, "in_flight": len(self._pending),
                "in_flight_depth": len(self._pending), "max_observed_in_flight": self._max_observed_in_flight,
                "reserved": self._reserved, "poisoned": self._poisoned is not None,
                "submitted_total": self._submitted_total, "materialized_total": self._materialized_total,
                "unconfirmed": self._submitted_total - self._materialized_total,
                "host_sync_count": self._host_sync_count, "device_hidden_hits": cs["hits"],
                "device_hidden_misses": cs["misses"], "device_hidden_entries": cs["entries"],
                "pending_handles": list(self._pending), "timings_us_recent": list(self._timings)[-8:],
            }
            if include_recovery:
                out["recovery_required"] = self._recovery_required is not None
            return out

    def _reset_queue(self, *, clear_spec_cache: bool = False) -> List[int]:
        with self._lock:
            dropped = list(self._pending)
            self._pending.clear()
            self._reserved = 0
            self._epoch += 1
            self._poisoned = None
            if clear_spec_cache:
                self._spec_cache.clear()
            return dropped


class SpecRoundFuture:
    """Deferred speculative round handle materializing only token IDs on fetch (0 D2H for hiddens when skipped)."""

    def __init__(
        self, *, draft_ids_device: Any = None, draft_tokens: Optional[List[List[int]]] = None,
        first_proposal: Optional[List[int]] = None, kv_lens_after: Sequence[int] = (),
        hidden_lens: Sequence[int] = (), hiddens: Any = None, last_hidden: Any = None, step_hiddens: Any = None,
        skip_wire_hiddens: bool = True, materialize_fn: Optional[Callable[[], Dict[str, Any]]] = None,
        ready_probe_fn: Optional[Callable[[], bool]] = None, wait_ready_fn: Optional[Callable[[Optional[float]], Any]] = None,
        device_hidden_handle: Optional[int] = None, batch: Optional[int] = None,
    ) -> None:
        self._draft_ids_device, self._draft_tokens = draft_ids_device, draft_tokens
        self._first_proposal = list(first_proposal) if first_proposal is not None else None
        self._kv_lens_after, self._hidden_lens = [int(v) for v in kv_lens_after], [int(v) for v in hidden_lens]
        self._hiddens, self._last_hidden, self._step_hiddens = hiddens, last_hidden, step_hiddens
        self._skip_wire_hiddens = bool(skip_wire_hiddens)
        self._materialize_fn, self._ready_probe_fn, self._wait_ready_fn = materialize_fn, ready_probe_fn, wait_ready_fn
        self._device_hidden_handle, self._did_host_sync = device_hidden_handle, False
        self._batch = None if batch is None else int(batch)

    @property
    def did_host_sync(self) -> bool: return self._did_host_sync

    def is_ready(self) -> bool:
        if self._ready_probe_fn is not None:
            return bool(self._ready_probe_fn())
        target = self._draft_ids_device if self._draft_ids_device is not None else self._last_hidden
        if target is None:
            return True
        return bool(target.is_ready()) if (_is_jax_obj(target) or DeviceFuture in type(target).__mro__) else True

    def materialize(self) -> Dict[str, Any]:
        if self._materialize_fn is not None:
            out = dict(self._materialize_fn())
            self._did_host_sync = True
            if self._device_hidden_handle is not None:
                out.setdefault(DEVICE_HIDDEN_HANDLE_KEY, self._device_hidden_handle)
            return out
        if self._draft_ids_device is not None:
            if _is_jax_obj(self._draft_ids_device):
                import jax
                from . import spmd_mesh
                rows = (
                    spmd_mesh.to_host_np(jax, self._draft_ids_device).tolist()
                    if not spmd_mesh.is_fully_addressable(self._draft_ids_device)
                    else jax.device_get(self._draft_ids_device).tolist()
                )
                self._did_host_sync = True
            elif type(self._draft_ids_device).__module__ == "numpy":
                rows = self._draft_ids_device.tolist()
            else:
                rows = list(self._draft_ids_device)
            if self._batch is not None:
                rows = rows[: self._batch]
            draft_tokens = [[int(t) for t in r] for r in rows]
        else:
            raw_dt = self._draft_tokens or []
            if self._batch is not None:
                raw_dt = raw_dt[: self._batch]
            draft_tokens = [[int(t) for t in r] for r in raw_dt]
        first = [r[0] for r in draft_tokens] if (self._first_proposal is None and draft_tokens) else [int(v) for v in (self._first_proposal or [])]
        out: Dict[str, Any] = {
            "draft_tokens": draft_tokens, "first_proposal": first, "kv_lens_after": list(self._kv_lens_after),
            "hidden_lens": list(self._hidden_lens), "wire_hiddens_skipped": self._skip_wire_hiddens,
        }
        if not self._skip_wire_hiddens:
            for key, arr in (("hiddens", self._hiddens), ("last_hidden", self._last_hidden), ("draft_hiddens", self._step_hiddens)):
                if arr is not None:
                    out[key] = jax_to_wire(arr)
                    self._did_host_sync = True
        if self._device_hidden_handle is not None:
            out[DEVICE_HIDDEN_HANDLE_KEY] = self._device_hidden_handle
        return out


@dataclass
class SpecDispatchResult:
    """Non-blocking speculative round dispatch output."""
    round_future: Any
    batch: int
    num_tokens: int
    device_hidden: Any = None
    device_tokens: Any = None
    meta: Optional[SpecStepMeta] = None


@dataclass
class _PendingSpec:
    handle: int
    batch: int
    num_tokens: int
    round_future: Any
    submit_ts: float
    device_hidden_handle: Optional[int] = None
    state: PendingState = PendingState.SUBMITTED
    error: Optional[BaseException] = None
    epoch: int = 0


def _spec_future_is_ready(rf: Any) -> bool:
    if type(rf) is dict:
        return True
    if concurrent.futures.Future in type(rf).__mro__:
        return bool(rf.done())
    return bool(rf.is_ready())


def _spec_future_materialize(rf: Any) -> Tuple[Dict[str, Any], bool]:
    if type(rf) is dict:
        return dict(rf), True
    if concurrent.futures.Future in type(rf).__mro__:
        return rf.result(), True
    return rf.materialize(), (bool(rf.did_host_sync) if SpecRoundFuture in type(rf).__mro__ else True)


class AsyncSpecPipeline(_FifoAsyncQueueBase):
    """Two-phase (submit / FIFO fetch) asynchronous pipeline for fused MTP/speculative rounds."""

    _queue_kind = "spec pipeline"

    def __init__(
        self, dispatch_fn: Callable[[Dict[str, Any]], SpecDispatchResult], *,
        spec_cache: Optional[DeviceSpecStateCache] = None, max_in_flight: int = 2, name: str = "async_spec_pipeline",
        sync_debug: bool = False,
    ) -> None:
        self._sync_debug = bool(sync_debug)
        super().__init__(dispatch_fn, max_in_flight=(1 if self._sync_debug else max_in_flight), name=name, spec_cache=spec_cache)

    def submit(self, inputs: Dict[str, Any]) -> int:
        epoch = self._reserve_slot(check_recovery=False)
        try:
            res = self._dispatch_fn(self._spec_cache.resolve_spec_inputs(inputs))
            if type(res) is not SpecDispatchResult:
                raise TypeError(f"spec dispatch_fn must return SpecDispatchResult, got {type(res).__name__}")
        except (PreEnqueueError, PostEnqueueError):
            self._release_reserved(epoch)
            raise
        except BaseException as exc:
            self._release_reserved(epoch)
            raise PostEnqueueError(f"[{self._name}] spec dispatch failure: {type(exc).__name__}: {exc}") from exc
        with self._lock:
            if epoch != self._epoch:
                raise ChainStateError(f"[{self._name}] spec pipeline reset during dispatch")
            self._reserved -= 1
            handle = next(self._handle_seq)
            dev_hdl = (
                self._spec_cache.put(handle, hidden=res.device_hidden, tokens=res.device_tokens, slots=(inputs[MTP_INPUT_REQUEST_SLOTS] if MTP_INPUT_REQUEST_SLOTS in inputs else None), meta=res.meta)
                if (res.device_hidden is not None or res.device_tokens is not None)
                else None
            )
            entry = _PendingSpec(handle, int(res.batch), int(res.num_tokens), res.round_future, time.monotonic(), dev_hdl, epoch=epoch)
            return self._commit_pending_locked(handle, entry)

    def describe(self, handle: int) -> Dict[str, Any]:
        with self._lock:
            if (p := (self._pending[int(handle)] if int(handle) in self._pending else None)) is None:
                raise ChainStateError(f"[{self._name}] unknown or consumed spec handle {handle}")
            ack: Dict[str, Any] = {
                "handle": p.handle, "in_flight": len(self._pending),
                "queue_ahead": list(self._pending).index(p.handle), "batch": p.batch, "num_tokens": p.num_tokens,
            }
            if p.device_hidden_handle is not None:
                ack[DEVICE_HIDDEN_HANDLE_KEY] = p.device_hidden_handle
            return ack

    def probe_ready(self, handle: int) -> Dict[str, Any]:
        """Collective-free readiness check; never invokes materialize / device_get / process_allgather."""
        pending = self._begin_fetch(handle)
        try:
            ready = _spec_future_is_ready(pending.round_future)
            with self._lock:
                return {"ready": ready, "handle": pending.handle, "in_flight": len(self._pending), "unconfirmed": self._submitted_total - self._materialized_total}
        finally:
            self._restore_fetching(pending)

    def try_fetch(self, handle: int) -> Dict[str, Any]:
        return self._fetch(handle, block=False, timeout_s=None, poll_interval_s=0.0)

    def fetch(self, handle: int, timeout_s: Optional[float] = 30.0, poll_interval_s: float = 0.0005) -> Dict[str, Any]:
        return self._fetch(handle, block=True, timeout_s=timeout_s, poll_interval_s=poll_interval_s)

    def _fetch(self, handle: int, *, block: bool, timeout_s: Optional[float], poll_interval_s: float) -> Dict[str, Any]:
        pending = self._begin_fetch(handle)
        try:
            rf = pending.round_future
            not_ready = self._wait_ready_or_not_ready(
                pending, lambda: _spec_future_is_ready(rf), block=block, timeout_s=timeout_s, poll_interval_s=poll_interval_s
            )
            if not_ready is not None:
                return not_ready
            t_ready = time.monotonic()
            try:
                result, host_sync = _spec_future_materialize(rf)
            except Exception as exc:  # noqa: BLE001
                self._fail(pending, exc)
                raise ChainExecutionError(f"[{self._name}] spec handle {handle} execution failed: {exc}") from exc
            timings = {"enqueue_to_ready_us": int((t_ready - pending.submit_ts) * 1e6), "materialize_us": int((time.monotonic() - t_ready) * 1e6)}
            in_flight, unconfirmed = self._complete_fetch(pending, timings, host_sync=host_sync)
            return {"ready": True, "handle": pending.handle, "result": result, "in_flight": in_flight, "unconfirmed": unconfirmed, "timings_us": timings}
        finally:
            self._restore_fetching(pending)

    def stats(self) -> Dict[str, Any]: return self._base_stats(include_recovery=False)
    def reset(self) -> List[int]: return self._reset_queue(clear_spec_cache=False)


def async_token_subst_enabled(cfg_map: Any = None) -> BoolResolution:
    if cfg_map and protocol.CFG_SYNC_DEBUG in cfg_map and bool(cfg_map[protocol.CFG_SYNC_DEBUG]):
        return resolve_flag({ASYNC_SUBST_CONFIG_KEY: False}, ASYNC_SUBST_CONFIG_KEY, default=False)
    return resolve_flag(cfg_map, ASYNC_SUBST_CONFIG_KEY, default=True, env_key=ASYNC_SUBST_ENV_KEY)


def _require_jax() -> Tuple[Any, Any]:
    try:
        import jax
        import jax.numpy as jnp
        return jax, jnp
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(f"async_token_subst requires jax; got {exc}") from exc


class FutureMapLayout(NamedTuple):
    capacity: int
    row_width: int

    @property
    def map_size(self) -> int: return 1 + self.capacity * self.row_width
    def placeholder(self, slot: int, j: int = 0) -> int: return -(1 + int(slot) * self.row_width + int(j))
    def placeholder_row(self, slot: int, width: Optional[int] = None) -> List[int]:
        w = self.row_width if width is None else int(width)
        return [self.placeholder(slot, j) for j in range(w)]

    @staticmethod
    def is_placeholder(token_id: int) -> bool: return int(token_id) < 0


@lru_cache(maxsize=4)
def _make_update_future_map_jit(donate_map: bool = False) -> Any:
    jax, jnp = _require_jax()

    def _upd(fmap: Any, slots: Any, toks: Any, mask: Any) -> Any:
        ms, s = int(fmap.shape[0]), slots.astype(jnp.int32)
        act = jnp.ones_like(s, dtype=jnp.bool_) if mask is None else mask.astype(jnp.bool_)
        fm = fmap if fmap.dtype == jnp.int32 else fmap.astype(jnp.int32)
        return fm.at[jnp.where(act & (s >= 0) & ((s + 1) < ms), s + 1, jnp.int32(ms))].set(toks.astype(jnp.int32), mode="drop")

    return jax.jit(_upd, donate_argnums=(0,) if donate_map else ())


def update_future_token_ids_map(fmap: Any, slots: Any, toks: Any, valid_mask: Any = None, *, donate_map: bool = False) -> Any:
    _, jnp = _require_jax()
    s_a = slots if _is_jax_obj(slots) else jnp.asarray(slots, jnp.int32)
    t_a = toks if _is_jax_obj(toks) else jnp.asarray(toks, jnp.int32)
    m_a = None if valid_mask is None else (valid_mask if _is_jax_obj(valid_mask) else jnp.asarray(valid_mask, jnp.bool_))
    return _make_update_future_map_jit(bool(donate_map))(fmap, s_a, t_a, m_a)


@lru_cache(maxsize=2)
def _make_resolve_future_ids_jit() -> Any:
    jax, jnp = _require_jax()
    return jax.jit(lambda ids, fmap: jnp.where(ids.astype(jnp.int32) < 0, fmap.astype(jnp.int32)[jnp.clip(-ids.astype(jnp.int32), 0, max(int(fmap.shape[0]) - 1, 0))], ids.astype(jnp.int32)))


def resolve_future_token_ids(input_ids: Any, future_token_ids_map: Any) -> Any:
    return _make_resolve_future_ids_jit()(input_ids, future_token_ids_map)


@lru_cache(maxsize=8)
def _make_update_future_map_rows_jit(donate_map: bool = False) -> Any:
    jax, jnp = _require_jax()

    def _upd(fmap: Any, slots: Any, rows: Any, mask: Any) -> Any:
        ms, w, s = int(fmap.shape[0]), int(rows.shape[1]), slots.astype(jnp.int32).reshape(-1)
        act = jnp.ones_like(s, dtype=jnp.bool_) if mask is None else mask.astype(jnp.bool_).reshape(-1)
        tgt = 1 + s[:, None] * w + jnp.arange(w, dtype=jnp.int32)[None, :]
        fm = fmap if fmap.dtype == jnp.int32 else fmap.astype(jnp.int32)
        return fm.at[jnp.where(act[:, None] & (s[:, None] >= 0) & (tgt < ms), tgt, jnp.int32(ms))].set(rows.astype(jnp.int32), mode="drop")

    return jax.jit(_upd, donate_argnums=(0,) if donate_map else ())


def update_future_token_map_rows(fmap: Any, slots: Any, rows: Any, valid_mask: Any = None, *, donate_map: bool = False) -> Any:
    _, jnp = _require_jax()
    s_a = slots if _is_jax_obj(slots) else jnp.asarray(slots, jnp.int32)
    r_a = rows if _is_jax_obj(rows) else jnp.asarray(rows, jnp.int32)
    m_a = None if valid_mask is None else (valid_mask if _is_jax_obj(valid_mask) else jnp.asarray(valid_mask, jnp.bool_))
    return _make_update_future_map_rows_jit(bool(donate_map))(fmap, s_a, r_a, m_a)


def prewarm_future_map_helpers(
    buckets: Sequence[int],
    *,
    future_map: Any = None,
    map_size: int = 65,
    row_width: int = 1,
    sharding_or_device: Any = None,
    donate_map: bool = False,
    resolve_buckets: Optional[Sequence[int]] = None,
    warm_1d: bool = True,
) -> Tuple[int, ...]:
    """Pre-warm ``_make_update_future_map_jit`` / rows / ``resolve_future_token_ids`` across buckets."""
    eff_b = tuple(sorted({int(b) for b in buckets if int(b) > 0}))
    if not eff_b:
        return ()
    from . import spmd_mesh

    jax, jnp = _require_jax()
    _put = lambda shp, fv, sh: (
        jax.jit(lambda _s=shp, _v=fv: jnp.full(_s, _v, dtype=jnp.int32), out_shardings=sh)()
        if (sh is not None and spmd_mesh.is_sharding_target(sh))
        else (jax.device_put(jnp.full(shp, fv, dtype=jnp.int32), sh) if sh is not None else jnp.full(shp, fv, dtype=jnp.int32))
    )
    fmap_d = _put((max(1, int(map_size)),), 0, sharding_or_device) if future_map is None else future_map
    max_b = max(eff_b)
    sl_max, tk_max = _put((max_b,), -1, sharding_or_device), _put((max_b,), 0, sharding_or_device)
    dp_sh, dp_sz = None, 1
    if sharding_or_device is not None and spmd_mesh._is_named_sharding(sharding_or_device) and "dp" in sharding_or_device.mesh.axis_names:
        dp_sz = int(sharding_or_device.mesh.shape["dp"])
        if dp_sz > 1:
            dp_sh = jax.sharding.NamedSharding(sharding_or_device.mesh, jax.sharding.PartitionSpec("dp", None))
    ready: List[Any] = []
    rw = max(1, int(row_width))
    for b in eff_b:
        sl_d = sl_max if b == max_b else sl_max[:b]
        if warm_1d:
            tk_d = tk_max if b == max_b else tk_max[:b]
            fmap_out = update_future_token_ids_map(fmap_d, sl_d, tk_d, donate_map=donate_map)
            ready.append(fmap_out)
            if donate_map:
                fmap_d = fmap_out
        for r_w in ({rw, rw - 1} if rw > 2 else {rw}):
            if r_w > 1:
                for r_sh in ((sharding_or_device, dp_sh) if (dp_sh is not None and b % dp_sz == 0) else (sharding_or_device,)):
                    fmap_row_out = update_future_token_map_rows(fmap_d, sl_d, _put((b, r_w), 0, r_sh), donate_map=donate_map)
                    ready.append(fmap_row_out)
                    if donate_map:
                        fmap_d = fmap_row_out
    if warm_1d:
        res_b = tuple(sorted({int(b) for b in resolve_buckets if int(b) > 0})) if resolve_buckets is not None else eff_b
        id_max = _put((max(res_b),), 0, sharding_or_device)
        for rb in res_b:
            ready.append(resolve_future_token_ids(id_max if rb == max(res_b) else id_max[:rb], fmap_d))
    if ready:
        jax.block_until_ready(ready)
    return eff_b


class AsyncTokenSubstitutor(NamedTuple):
    resolution: BoolResolution
    layout: FutureMapLayout

    @property
    def enabled(self) -> bool: return bool(self.resolution.value)

    def resolve_tokens(self, input_ids: Any, future_map: Any = None) -> Any:
        return input_ids if (not self.enabled or future_map is None) else resolve_future_token_ids(input_ids, future_map)

    @classmethod
    def create(cls, cfg_map: Optional[Mapping[str, Any]] = None, *, capacity: int = 1, row_width: int = 1) -> "AsyncTokenSubstitutor":
        cap, w = int(capacity), int(row_width)
        if cap <= 0 or w <= 0:
            raise ValueError(f"capacity/row_width must be positive, got {capacity}/{row_width}")
        return cls(async_token_subst_enabled(cfg_map), FutureMapLayout(cap, w))


def _mtp_int_list(value: Any, name: str) -> List[int]:
    if type(value) not in (list, tuple) or not value:
        raise protocol.WorkerRequestError(f"mtp_propose/commit payload: {name} must be a non-empty list[int], got {value!r}")
    out: List[int] = []
    for item in value:
        if type(item) is not int:
            raise protocol.WorkerRequestError(f"mtp_propose/commit payload: {name} item must be int, got {item!r}")
        out.append(item)
    return out


def _mtp_tensor(value: Any, name: str) -> protocol.TensorPayload:
    try:
        p = protocol.TensorPayload.from_wire(value)
        p.validate()
        return p
    except protocol.ProtocolError as exc:
        raise protocol.WorkerRequestError(f"mtp_propose/commit payload {name}: {exc}") from exc


def _mtp_block_tables(inputs: Dict[str, Any], batch: int) -> None:
    tables = inputs[protocol.MTP_INPUT_DRAFT_BLOCK_TABLES] if protocol.MTP_INPUT_DRAFT_BLOCK_TABLES in inputs else None
    if type(tables) is not list or len(tables) != batch:
        got = f"len {len(tables)}" if type(tables) is list else type(tables).__name__
        raise protocol.WorkerRequestError(f"mtp draft_block_tables must be list[list[int]] x {batch}, got {got}")
    for i, row in enumerate(tables):
        _mtp_int_list(row, f"draft_block_tables[{i}]")


def validate_mtp_propose_inputs(inputs: Dict[str, Any]) -> None:
    batch = len(_mtp_int_list(inputs[protocol.MTP_INPUT_SEED_TOKENS] if protocol.MTP_INPUT_SEED_TOKENS in inputs else None, "seed_tokens"))
    num_tokens = inputs[protocol.MTP_INPUT_NUM_TOKENS] if protocol.MTP_INPUT_NUM_TOKENS in inputs else None
    if type(num_tokens) is not int or num_tokens < 1:
        raise protocol.WorkerRequestError(f"mtp_propose num_tokens must be int >= 1, got {num_tokens!r}")
    if len(_mtp_int_list(inputs[protocol.MTP_INPUT_DRAFT_KV_LENS] if protocol.MTP_INPUT_DRAFT_KV_LENS in inputs else None, "draft_kv_lens")) != batch:
        raise protocol.WorkerRequestError(f"mtp_propose draft_kv_lens row count != {batch}")
    _mtp_block_tables(inputs, batch)
    if (sh_hdl := (inputs[protocol.MTP_INPUT_SEED_HIDDENS_HANDLE] if protocol.MTP_INPUT_SEED_HIDDENS_HANDLE in inputs else None)) is not None:
        if type(sh_hdl) is not int or sh_hdl < 1:
            raise protocol.WorkerRequestError(f"mtp_propose seed_hiddens_handle must be int >= 1, got {sh_hdl!r}")
        return
    sh = _mtp_tensor(inputs[protocol.MTP_INPUT_SEED_HIDDENS] if protocol.MTP_INPUT_SEED_HIDDENS in inputs else None, "seed_hiddens").shape
    if len(sh) != 2 or sh[0] != batch:
        raise protocol.WorkerRequestError(f"mtp_propose seed_hiddens must be [{batch}, H], got {sh}")


def validate_mtp_commit_inputs(inputs: Dict[str, Any]) -> None:
    accepted = inputs[protocol.MTP_INPUT_ACCEPTED_TOKENS] if protocol.MTP_INPUT_ACCEPTED_TOKENS in inputs else None
    if type(accepted) is not list or not accepted:
        raise protocol.WorkerRequestError(f"mtp_commit accepted_tokens must be non-empty ragged list, got {accepted!r}")
    batch = len(accepted)
    for i, tokens in enumerate(accepted):
        _mtp_int_list(tokens, f"accepted_tokens[{i}]")
    lens = _mtp_int_list(inputs[protocol.MTP_INPUT_PAIRED_HIDDEN_LENS] if protocol.MTP_INPUT_PAIRED_HIDDEN_LENS in inputs else None, "paired_hidden_lens")
    if len(lens) != batch or [int(x) for x in lens] != [len(t) for t in accepted]:
        raise protocol.WorkerRequestError(f"mtp_commit paired_hidden_lens {lens} != {[len(t) for t in accepted]}")
    if (ph_hdl := (inputs[protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE] if protocol.MTP_INPUT_PAIRED_HIDDENS_HANDLE in inputs else None)) is not None:
        if type(ph_hdl) is not int or ph_hdl < 1:
            raise protocol.WorkerRequestError(f"mtp_commit paired_hiddens_handle must be int >= 1, got {ph_hdl!r}")
        if (rows := (inputs[protocol.MTP_INPUT_PAIRED_HIDDEN_ROWS] if protocol.MTP_INPUT_PAIRED_HIDDEN_ROWS in inputs else None)) is not None:
            rlist = _mtp_int_list(rows, "paired_hidden_rows")
            if len(rlist) != sum(lens) or any(r < 0 for r in rlist):
                raise protocol.WorkerRequestError(f"mtp_commit paired_hidden_rows must have {sum(lens)} non-negative ints")
    else:
        ps = _mtp_tensor(inputs[protocol.MTP_INPUT_PAIRED_HIDDENS] if protocol.MTP_INPUT_PAIRED_HIDDENS in inputs else None, "paired_hiddens").shape
        if len(ps) != 2 or ps[0] != sum(lens):
            raise protocol.WorkerRequestError(f"mtp_commit paired_hiddens must be [{sum(lens)}, H], got {ps}")
    _mtp_block_tables(inputs, batch)
    if len(_mtp_int_list(inputs[protocol.MTP_INPUT_DRAFT_KV_LENS] if protocol.MTP_INPUT_DRAFT_KV_LENS in inputs else None, "draft_kv_lens")) != batch:
        raise protocol.WorkerRequestError(f"mtp_commit draft_kv_lens row count != {batch}")


def validate_mtp_commit_and_propose_inputs(inputs: Dict[str, Any]) -> Tuple[int, int]:
    validate_mtp_commit_inputs(inputs)
    num_tokens = inputs[protocol.MTP_INPUT_NUM_TOKENS] if protocol.MTP_INPUT_NUM_TOKENS in inputs else None
    if type(num_tokens) is not int or num_tokens < 1:
        raise protocol.WorkerRequestError(f"mtp_commit_and_propose num_tokens must be int >= 1, got {num_tokens!r}")
    return len(inputs[protocol.MTP_INPUT_ACCEPTED_TOKENS]), int(num_tokens)


def validate_mtp_propose_result(result: Any, batch: int, num_tokens: int) -> None:
    if type(result) is not dict:
        raise TypeError(f"runner.mtp_propose must return a dict, got {type(result).__name__}")
    dt = result["draft_tokens"] if "draft_tokens" in result else None
    if type(dt) is not list or len(dt) != batch or not all(type(r) is list and len(r) == num_tokens and all(type(t) is int for t in r) for r in dt):
        raise TypeError(f"runner.mtp_propose draft_tokens must be [{batch}, {num_tokens}] ints, got {dt!r}")
    if not bool(result["wire_hiddens_skipped"] if "wire_hiddens_skipped" in result else False):
        h = protocol.TensorPayload.from_wire(result["draft_hiddens"] if "draft_hiddens" in result else None)
        h.validate()
        if len(h.shape) != 3 or h.shape[0] != batch or h.shape[1] != num_tokens - 1:
            raise TypeError(f"runner.mtp_propose draft_hiddens must be [{batch}, {num_tokens - 1}, H], got {h.shape}")
    kvl = result["kv_lens_after"] if "kv_lens_after" in result else None
    if type(kvl) is not list or len(kvl) != batch or not all(type(v) is int for v in kvl):
        raise TypeError(f"runner.mtp_propose kv_lens_after must be list[int] x {batch}, got {kvl!r}")


def validate_mtp_commit_result(result: Any, batch: int) -> None:
    if type(result) is not dict:
        raise TypeError(f"runner.mtp_commit must return a dict, got {type(result).__name__}")
    hl = result["hidden_lens"] if "hidden_lens" in result else None
    if type(hl) is not list or len(hl) != batch or not all(type(v) is int and v >= 1 for v in hl):
        raise TypeError(f"runner.mtp_commit hidden_lens must be list[int >= 1] x {batch}, got {hl!r}")
    skipped = bool(result["wire_hiddens_skipped"] if "wire_hiddens_skipped" in result else False)
    if not skipped:
        h = protocol.TensorPayload.from_wire(result["hiddens"] if "hiddens" in result else None)
        h.validate()
        if len(h.shape) != 2 or h.shape[0] != sum(hl):
            raise TypeError(f"runner.mtp_commit hiddens must be [{sum(hl)}, H], got {h.shape}")
    first = result["first_proposal"] if "first_proposal" in result else None
    if type(first) is not list or len(first) != batch or not all(type(v) is int for v in first):
        raise TypeError(f"runner.mtp_commit first_proposal must be list[int] x {batch}, got {first!r}")
    if not skipped:
        last = protocol.TensorPayload.from_wire(result["last_hidden"] if "last_hidden" in result else None)
        last.validate()
        if len(last.shape) != 2 or last.shape[0] != batch:
            raise TypeError(f"runner.mtp_commit last_hidden must be [{batch}, H], got {last.shape}")


def validate_mtp_commit_and_propose_result(result: Any, batch: int, num_tokens: int) -> None:
    if type(result) is not dict:
        raise TypeError(f"runner.mtp_commit_and_propose must return a dict, got {type(result).__name__}")
    validate_mtp_commit_result(result, batch)
    validate_mtp_propose_result(result, batch, num_tokens)
