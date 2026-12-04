# -*- coding: utf-8 -*-
"""Async forward dispatch chain, device futures, runner glue, and two-stage PP pipeline."""

from __future__ import annotations

import concurrent.futures
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

from rtp_llm.tpu.protocol import (
    AUX_HIDDEN_STATES_KEY, CFG_SYNC_DEBUG, DEFAULT_CLIENT_WINDOW, DEVICE_HIDDEN_HANDLE_KEY, FETCH_ACK_KEYS,
    FETCH_PARAM_BLOCK, FETCH_PARAM_HANDLE, FETCH_PARAM_TIMEOUT_MS, FETCH_TIMEOUT_MS_DEFAULT,
    INPUT_CACHE_DEVICE_HIDDEN, INPUT_CAPTURE_AUX_HIDDEN, INPUT_CLIENT_WINDOW, INPUT_IS_TARGET_VERIFY,
    INPUT_LAST_TOKEN_ONLY, INPUT_SKIP_WIRE_HIDDEN, MAX_CLIENT_WINDOW, METHOD_ASYNC_STATS, METHOD_FORWARD_FETCH,
    METHOD_FORWARD_RESET, METHOD_FORWARD_SUBMIT, METHOD_MTP_COMMIT_AND_PROPOSE, METHOD_MTP_ROUND_FETCH,
    METHOD_MTP_ROUND_SUBMIT, MTP_INPUT_PAIRED_HIDDENS_HANDLE, MTP_INPUT_REQUEST_SLOTS,
    MTP_INPUT_SEED_HIDDENS_HANDLE, PROTOCOL_VERSION_V2, SUBMIT_ACK_KEYS, WIRE_HIDDEN_SKIPPED_KEY, FetchAck,
    MtpRoundFetchAck, MtpRoundSubmitAck, ProtocolError, SubmitAck, validate_fetch_ack,
    validate_mtp_round_fetch_ack, validate_mtp_round_submit_ack, validate_submit_ack,
)

from .async_spec_pipeline import (
    ASYNC_SUBST_CONFIG_KEY, ASYNC_SUBST_ENV_KEY, AsyncSpecPipeline, AsyncTokenSubstitutor, ChainError,
    ChainExecutionError, ChainPoisonedError, ChainRecoveryRequiredError, ChainStateError, ChainTimeoutError,
    DeviceFuture, DeviceSpecEntry, DeviceSpecStateCache, FetchOrderError, ForwardMeta, FutureMapLayout, InFlightLimitError,
    META_TOTAL_TOKENS, PendingState, PostEnqueueError, PreEnqueueError, SpecDispatchResult, SpecRoundFuture,
    SpecStepMeta, _FifoAsyncQueueBase, async_token_subst_enabled, resolve_future_token_ids, update_future_token_ids_map,
    update_future_token_map_rows, validate_mtp_commit_and_propose_inputs, validate_mtp_commit_and_propose_result,
    validate_mtp_commit_inputs, validate_mtp_commit_result, validate_mtp_propose_inputs,
    validate_mtp_propose_result,
)
from .batch_meta import last_token_indices
from .bf16_wire import as_bf16_u16, f32_to_bf16_u16, hidden_to_wire, jax_to_wire, wire_to_bf16_u16

__all__ = [
    "ASYNC_STATS_ACK_KEYS", "ASYNC_SUBST_CONFIG_KEY", "ASYNC_SUBST_ENV_KEY", "AsyncForwardChain",
    "AsyncSpecPipeline", "AsyncTokenSubstitutor", "BackgroundStepFuture", "CONFIG_KEY_ASYNC_MAX_IN_FLIGHT",
    "ChainError", "ChainExecutionError", "ChainPoisonedError", "ChainRecoveryRequiredError", "ChainStateError",
    "ChainTimeoutError", "ChunkedTensorFuture", "DEFAULT_CLIENT_WINDOW", "DeviceFuture", "DeviceSpecEntry", "DeviceSpecStateCache",
    "DispatchFn", "DispatchResult", "FETCH_ACK_KEYS", "FETCH_PARAM_BLOCK", "FETCH_PARAM_HANDLE",
    "FETCH_PARAM_TIMEOUT_MS", "FETCH_TIMEOUT_MS_DEFAULT", "FetchAck", "FetchOrderError", "ForwardMeta", "FutureMapLayout",
    "INPUT_CLIENT_WINDOW", "InFlightLimitError", "JaxArrayFuture", "MAX_CLIENT_WINDOW", "META_BUCKET",
    "META_BUCKET_ROWS", "META_DTYPE", "META_HIDDEN_SIZE", "META_MODE", "META_NUM_SEQS", "META_TOTAL_TOKENS",
    "METHOD_ASYNC_STATS", "METHOD_FORWARD_FETCH", "METHOD_FORWARD_RESET", "METHOD_FORWARD_SUBMIT",
    "METHOD_MTP_COMMIT_AND_PROPOSE", "METHOD_MTP_ROUND_FETCH", "METHOD_MTP_ROUND_SUBMIT", "MtpRoundFetchAck",
    "MtpRoundSubmitAck", "MultiTensorFuture", "PROTOCOL_VERSION_V2", "PendingState", "PostEnqueueError",
    "PreEnqueueError", "RESET_ACK_KEYS", "RESULT_PREFIX_HIT_TOKENS", "RUNNER_RESET_HOOK", "SUBMIT_ACK_KEYS",
    "SpecDispatchResult", "SpecRoundFuture", "SpecStepMeta", "SubmitAck", "TwoStageAsyncPipeline", "_EnrichedAsyncChain",
    "async_d2h_get", "async_h2d_put", "async_token_subst_enabled", "build_submit_ack", "ensure_future",
    "f32_to_bf16_u16", "fetch_runner_forward", "fetch_runner_mtp_round", "hidden_to_wire", "make_forward_meta",
    "materialize_hidden_to_wire", "negotiate_client_window", "normalize_meta", "reset_runner_forward",
    "resolve_async_window", "resolve_future_token_ids", "resolve_runner_chain",
    "resolve_runner_spec_cache", "resolve_runner_spec_pipeline", "stats_runner_forward", "submit_runner_forward",
    "update_future_token_ids_map", "update_future_token_map_rows", "validate_fetch_ack",
    "validate_mtp_commit_and_propose_inputs", "validate_mtp_commit_and_propose_result", "validate_mtp_commit_inputs",
    "validate_mtp_commit_result", "validate_mtp_propose_inputs", "validate_mtp_propose_result",
    "validate_mtp_round_fetch_ack", "validate_mtp_round_submit_ack", "validate_reset_ack", "validate_stats_ack",
    "validate_submit_ack", "wire_shape", "wire_to_bf16_u16",
]

CONFIG_KEY_ASYNC_MAX_IN_FLIGHT, RESULT_PREFIX_HIT_TOKENS, RUNNER_RESET_HOOK = "async_max_in_flight", "prefix_hit_tokens", "on_async_reset"
META_MODE, META_NUM_SEQS, META_BUCKET_ROWS, META_HIDDEN_SIZE, META_DTYPE, META_BUCKET = "mode", "num_seqs", "bucket_rows", "hidden_size", "dtype", "bucket"
RESET_ACK_KEYS = ("dropped", "stats_before", "poisoned_before", "runner_rebuild_required")
ASYNC_STATS_ACK_KEYS, _BF16_DTYPE = ("stats", "pending"), "bfloat16"


def make_forward_meta(
    total_tokens: int, bucket_rows: int, hidden_size: int, dtype: str = _BF16_DTYPE,
    mode: Optional[str] = None, num_seqs: Optional[int] = None, bucket: Optional[str] = None,
    *, device_hidden_handle: Optional[int] = None, skip_wire_hidden: bool = False,
    aux_fut_tok: Optional[int] = None, prefix_hit_tokens: Optional[Sequence[int]] = None,
    stage_carry_dev: Any = None,
) -> ForwardMeta:
    hits = None if prefix_hit_tokens is None else tuple(int(h) for h in prefix_hit_tokens)
    return ForwardMeta(
        total_tokens=int(total_tokens),
        bucket_rows=int(bucket_rows),
        hidden_size=int(hidden_size),
        dtype=str(dtype),
        mode=mode,
        num_seqs=None if num_seqs is None else int(num_seqs),
        bucket=bucket,
        device_hidden_handle=None if device_hidden_handle is None else int(device_hidden_handle),
        skip_wire_hidden=bool(skip_wire_hidden),
        aux_fut_tok=None if aux_fut_tok is None else int(aux_fut_tok),
        prefix_hit_tokens=hits,
        stage_carry_dev=stage_carry_dev,
    )


def normalize_meta(meta: Any) -> ForwardMeta:
    if type(meta) is ForwardMeta:
        for k, v in (
            (META_TOTAL_TOKENS, meta.total_tokens),
            (META_BUCKET_ROWS, meta.bucket_rows),
            (META_HIDDEN_SIZE, meta.hidden_size),
        ):
            if type(v) is not int or v < 0:
                raise ValueError(f"meta.{k} must be int >= 0, got {v!r}")
        if meta.bucket_rows < meta.total_tokens:
            raise ValueError(f"meta[{META_BUCKET_ROWS!r}]={meta.bucket_rows} < {meta.total_tokens}")
        if meta.hidden_size <= 0:
            raise ValueError(f"meta[{META_HIDDEN_SIZE!r}] must be > 0")
        if meta.dtype != _BF16_DTYPE:
            raise ValueError(f"meta dtype must be {_BF16_DTYPE!r}, got {meta.dtype!r}")
        return meta
    if type(meta) in (dict, MappingProxyType) or Mapping in type(meta).__mro__:
        for k in (META_TOTAL_TOKENS, META_BUCKET_ROWS, META_HIDDEN_SIZE, META_DTYPE):
            if k not in meta:
                raise ValueError(f"meta missing required key {k!r}: {sorted(meta)}")
        for k in (META_TOTAL_TOKENS, META_BUCKET_ROWS, META_HIDDEN_SIZE):
            if type(meta[k]) is not int or meta[k] < 0:
                raise ValueError(f"meta[{k!r}] must be int >= 0, got {meta[k]!r}")
        if meta[META_BUCKET_ROWS] < meta[META_TOTAL_TOKENS]:
            raise ValueError(f"meta[{META_BUCKET_ROWS!r}]={meta[META_BUCKET_ROWS]} < {meta[META_TOTAL_TOKENS]}")
        if meta[META_HIDDEN_SIZE] <= 0:
            raise ValueError(f"meta[{META_HIDDEN_SIZE!r}] must be > 0")
        if meta[META_DTYPE] != _BF16_DTYPE:
            raise ValueError(f"meta dtype must be {_BF16_DTYPE!r}, got {meta[META_DTYPE]!r}")
        raw_num_seqs = meta[META_NUM_SEQS] if META_NUM_SEQS in meta else None
        raw_dev_hdl = meta[DEVICE_HIDDEN_HANDLE_KEY] if DEVICE_HIDDEN_HANDLE_KEY in meta else None
        raw_aux_tok = meta["_aux_fut_tok"] if "_aux_fut_tok" in meta else None
        raw_hits = meta[RESULT_PREFIX_HIT_TOKENS] if RESULT_PREFIX_HIT_TOKENS in meta else None
        return ForwardMeta(
            total_tokens=int(meta[META_TOTAL_TOKENS]),
            bucket_rows=int(meta[META_BUCKET_ROWS]),
            hidden_size=int(meta[META_HIDDEN_SIZE]),
            dtype=str(meta[META_DTYPE]),
            mode=meta[META_MODE] if META_MODE in meta else None,
            num_seqs=None if raw_num_seqs is None else int(raw_num_seqs),
            bucket=meta[META_BUCKET] if META_BUCKET in meta else None,
            device_hidden_handle=None if raw_dev_hdl is None else int(raw_dev_hdl),
            skip_wire_hidden=bool(meta["_skip_wire_hidden"] if "_skip_wire_hidden" in meta else False),
            aux_fut_tok=None if raw_aux_tok is None else int(raw_aux_tok),
            prefix_hit_tokens=None if raw_hits is None else tuple(int(h) for h in raw_hits),
            stage_carry_dev=meta["_stage_carry_dev"] if "_stage_carry_dev" in meta else None,
        )
    raise TypeError(f"meta must be ForwardMeta or Mapping, got {type(meta).__name__}")


def wire_shape(meta: ForwardMeta) -> List[int]:
    return [int(meta.total_tokens), int(meta.hidden_size)]


def _parse_window(raw: Any, key: str) -> Optional[int]:
    if raw is None or raw is False:
        return None
    if raw is True:
        return 1
    if type(raw) is not int or raw < 1:
        raise ValueError(f"{key}={raw!r} invalid: expected int >= 1")
    return raw


def resolve_async_window(cfg_map: Optional[Mapping[str, Any]]) -> Optional[int]:
    if not cfg_map:
        return None
    if CFG_SYNC_DEBUG in cfg_map and bool(cfg_map[CFG_SYNC_DEBUG]):
        return 1
    return _parse_window(cfg_map[CONFIG_KEY_ASYNC_MAX_IN_FLIGHT] if CONFIG_KEY_ASYNC_MAX_IN_FLIGHT in cfg_map else None, CONFIG_KEY_ASYNC_MAX_IN_FLIGHT)


def materialize_hidden_to_wire(hidden: Any, total_tokens: int, *, hidden_size: Optional[int] = None, aux: Any = None) -> Dict[str, Any]:
    total = int(total_tokens)
    if DeviceFuture in type(hidden).__mro__:
        hidden.block_until_ready()
        data, dt, shape = jax_to_wire(hidden.device_get(), rows=total)
    else:
        data, dt, shape = jax_to_wire(hidden, rows=total)
    if hidden_size is not None and (len(shape) != 2 or shape[-1] != int(hidden_size)):
        raise ValueError(f"hidden_states shape {shape} width != expected hidden_size={hidden_size}")
    out: Dict[str, Any] = {"hidden_states": (data, dt, shape)}
    if aux is not None:
        out[AUX_HIDDEN_STATES_KEY] = jax_to_wire(aux, rows=total)
    return out


class JaxArrayFuture(DeviceFuture):
    _future_kind = "jax"

    def __init__(self, arr: Any) -> None: self._arr = arr
    @property
    def array(self) -> Any: return self._arr
    def is_ready(self) -> bool: return bool(self._arr.is_ready())

    def block_until_ready(self) -> None:
        import jax
        jax.block_until_ready(self._arr)

    def device_get(self) -> Any:
        import jax
        from . import spmd_mesh
        return spmd_mesh.to_host_np(jax, self._arr) if not spmd_mesh.is_fully_addressable(self._arr) else jax.device_get(self._arr)


class _HostArrayFuture(DeviceFuture):
    _future_kind = "host"

    def __init__(self, arr: Any) -> None:
        import numpy as np
        self._arr = np.asarray(arr)

    def is_ready(self) -> bool: return True
    def block_until_ready(self) -> None: return None
    def device_get(self) -> Any: return self._arr


def ensure_future(val: Any) -> Any:
    if DeviceFuture in type(val).__mro__:
        return val
    mod = type(val).__module__
    if mod == "numpy":
        return _HostArrayFuture(val)
    if mod.startswith(("jax", "jaxlib")):
        return JaxArrayFuture(val)
    return val


def async_h2d_put(tree: Any, sharding_or_device: Any = None) -> Any:
    import jax
    if sharding_or_device is None:
        return jax.device_put(tree)
    from . import spmd_mesh
    if spmd_mesh.is_sharding_target(sharding_or_device) and not spmd_mesh.is_sharding_fully_addressable(sharding_or_device):
        return jax.tree_util.tree_map(lambda x: spmd_mesh.put_to_target(jax, x, sharding_or_device), tree)
    return jax.device_put(tree, sharding_or_device)


def async_d2h_get(tensors: Union[Any, Sequence[Any]]) -> Any:
    is_seq = type(tensors) in (tuple, list)
    leaves = list(tensors) if is_seq else [tensors]
    for item in leaves:
        if type(item).__module__.startswith(("jax", "jaxlib")):
            try:
                item.copy_to_host_async()
            except Exception:  # noqa: BLE001
                pass
    import jax
    from . import spmd_mesh
    got = (
        tuple(spmd_mesh.to_host_np(jax, item) for item in leaves)
        if any(not spmd_mesh.is_fully_addressable(item) for item in leaves)
        else jax.device_get(tuple(leaves))
    )
    return got if is_seq else got[0]


class MultiTensorFuture(DeviceFuture):
    """DeviceFuture coordinating hidden plus optional aux (single or multi-layer)."""

    _future_kind = "multi"
    has_aux_or_extra = True

    def __init__(self, hidden: Any, aux: Any = None, *, aux_concat_axis: int = -1) -> None:
        self._hidden, self._aux, self._aux_concat_axis = hidden, aux, int(aux_concat_axis)
        self._hidden_fut = ensure_future(hidden)
        self._aux_futs: Tuple[Any, ...] = (
            () if aux is None else (tuple(ensure_future(a) for a in aux) if type(aux) in (tuple, list) else (ensure_future(aux),))
        )
        self._lock, self._cached_hidden, self._cached_aux = threading.Lock(), None, None

    @property
    def hidden_device(self) -> Any:
        return self._hidden_fut.array if type(self._hidden_fut) is JaxArrayFuture else self._hidden

    @property
    def aux_device(self) -> Any:
        if self._aux is None:
            return None
        if type(self._aux) in (tuple, list):
            return tuple(f.array if type(f) is JaxArrayFuture else raw for f, raw in zip(self._aux_futs, self._aux))
        return self._aux_futs[0].array if (self._aux_futs and type(self._aux_futs[0]) is JaxArrayFuture) else self._aux

    def is_ready(self) -> bool:
        return bool(self._hidden_fut.is_ready()) and all(bool(f.is_ready()) for f in self._aux_futs)

    def block_until_ready(self) -> None:
        self._hidden_fut.block_until_ready()
        for fut in self._aux_futs:
            fut.block_until_ready()

    def device_get(self) -> Any:
        import numpy as np
        with self._lock:
            if self._cached_hidden is not None:
                return self._cached_hidden
        items = [self._hidden_fut, *self._aux_futs]
        if all(type(it) is JaxArrayFuture for it in items):
            hosts = async_d2h_get([it.array for it in items])
            host_h, aux_hosts = as_bf16_u16(hosts[0]), [np.asarray(h) for h in hosts[1:]]
        else:
            host_h, aux_hosts = as_bf16_u16(self._hidden_fut.device_get()), [np.asarray(f.device_get()) for f in self._aux_futs]
        host_aux = as_bf16_u16(aux_hosts[0] if len(aux_hosts) == 1 else np.concatenate(aux_hosts, axis=self._aux_concat_axis)) if aux_hosts else None
        with self._lock:
            self._cached_hidden, self._cached_aux = host_h, host_aux
            return host_h

    def get_aux_host(self) -> Any:
        if not self._aux_futs:
            return None
        with self._lock:
            if self._cached_aux is not None:
                return self._cached_aux
        self.device_get()
        with self._lock:
            return self._cached_aux

    def aux_wire(self, total_tokens: int) -> Optional[Tuple[bytes, str, List[int]]]:
        return None if (ha := self.get_aux_host()) is None else hidden_to_wire(ha, int(total_tokens))


def _is_jax_val(x: Any) -> bool:
    return type(x).__module__.startswith(("jax", "jaxlib"))


def _flatten_chunk_parts(
    items: Sequence[Tuple[Any, Optional[Tuple[int, int]]]],
) -> Tuple[Tuple[Any, Tuple[int, int]], ...]:
    out: List[Tuple[Any, Tuple[int, int]]] = []
    for arr, sl in items:
        if type(arr) is ChunkedTensorFuture:
            if sl is None:
                out.extend(arr._parts)
                continue
            lo, hi = int(sl[0]), int(sl[1])
            off = 0
            for p_arr, (p_lo, p_hi) in arr._parts:
                plen = p_hi - p_lo
                ov_lo, ov_hi = max(lo, off), min(hi, off + plen)
                if ov_hi > ov_lo:
                    out.append((p_arr, (p_lo + ov_lo - off, p_lo + ov_hi - off)))
                off += plen
            continue
        n_r = int(arr.shape[0])
        lo, hi = (0, n_r) if sl is None else (max(0, int(sl[0])), min(n_r, int(sl[1])))
        out.append((arr, (lo, hi)))
    return tuple(out)


class ChunkedTensorFuture(DeviceFuture):
    """DeviceFuture assembling multi-chunk device tensors lazily via batched async_d2h_get."""

    _future_kind = "chunked"

    def __init__(
        self,
        parts: Sequence[Tuple[Any, Optional[Tuple[int, int]]]],
        aux_parts: Sequence[Tuple[Any, Optional[Tuple[int, int]]]] = (),
        *,
        hidden_size: int,
        aux_size: Optional[int] = None,
        preserve_dtype: bool = False,
    ) -> None:
        self._parts = _flatten_chunk_parts(parts)
        self._aux_parts = _flatten_chunk_parts(aux_parts)
        self._total_rows = sum(hi - lo for _, (lo, hi) in self._parts)
        self._width = int(hidden_size)
        self._aux_width = (
            int(aux_size) if aux_size is not None else (int(self._aux_parts[0][0].shape[1]) if self._aux_parts else 0)
        )
        self._preserve_dtype = bool(preserve_dtype)
        self.has_aux_or_extra = bool(self._aux_parts)
        self._lock = threading.Lock()
        self._cached_hidden: Any = None
        self._cached_aux: Any = None

    @property
    def shape(self) -> Tuple[int, int]:
        return (self._total_rows, self._width)

    @property
    def ndim(self) -> int:
        return 2

    def is_ready(self) -> bool:
        for arr, _ in (*self._parts, *self._aux_parts):
            if DeviceFuture in type(arr).__mro__ or _is_jax_val(arr):
                if not bool(arr.is_ready()):
                    return False
        return True

    def block_until_ready(self) -> None:
        jax_items: List[Any] = []
        for arr, _ in (*self._parts, *self._aux_parts):
            if DeviceFuture in type(arr).__mro__:
                arr.block_until_ready()
            elif _is_jax_val(arr):
                jax_items.append(arr)
        if jax_items:
            import jax

            jax.block_until_ready(jax_items)

    def _assemble(self, plist: Tuple[Tuple[Any, Tuple[int, int]], ...], width: int, host_map: Dict[int, Any]) -> Any:
        import numpy as np

        if not plist:
            return np.zeros((0, width), dtype=(np.float32 if self._preserve_dtype else np.uint16))
        slices: List[Any] = []
        for arr, (lo, hi) in plist:
            if id(arr) in host_map:
                host = host_map[id(arr)]
            elif DeviceFuture in type(arr).__mro__:
                host = arr.device_get()
            else:
                host = np.asarray(arr)
            conv = np.asarray(host) if self._preserve_dtype else as_bf16_u16(host)
            slices.append(conv[lo:hi])
        return np.ascontiguousarray(slices[0] if len(slices) == 1 else np.concatenate(slices, axis=0))

    def device_get(self) -> Any:
        with self._lock:
            if self._cached_hidden is not None:
                return self._cached_hidden
        uniq: Dict[int, Any] = {}
        for arr, _ in (*self._parts, *self._aux_parts):
            if _is_jax_val(arr) and id(arr) not in uniq:
                uniq[id(arr)] = arr
        host_map: Dict[int, Any] = {}
        if uniq:
            items = list(uniq.values())
            hosts = async_d2h_get(items)
            host_map = {id(arr): h for arr, h in zip(items, hosts)}
        host_h = self._assemble(self._parts, self._width, host_map)
        host_a = self._assemble(self._aux_parts, self._aux_width, host_map) if self._aux_parts else None
        with self._lock:
            self._cached_hidden, self._cached_aux = host_h, host_a
            return host_h

    def get_aux_host(self) -> Any:
        if not self._aux_parts:
            return None
        with self._lock:
            if self._cached_aux is not None:
                return self._cached_aux
        self.device_get()
        with self._lock:
            return self._cached_aux

    def aux_wire(self, total_tokens: int) -> Optional[Tuple[bytes, str, List[int]]]:
        return None if (ha := self.get_aux_host()) is None else hidden_to_wire(ha, int(total_tokens))


class BackgroundStepFuture(DeviceFuture):
    _future_kind = "background"
    has_aux_or_extra = True

    def __init__(self, fut: "concurrent.futures.Future[Dict[str, Any]]", *, lt_idx: Optional[List[int]] = None) -> None:
        self._fut, self._lock, self._result, self._lt_idx = fut, threading.Lock(), None, lt_idx

    def is_ready(self) -> bool: return self._fut.done()
    def block_until_ready(self) -> None: self._resolve()

    def _resolve(self) -> Dict[str, Any]:
        with self._lock:
            if self._result is None:
                self._result = self._fut.result()
            return self._result

    def _slice_lt(self, arr: Any) -> Any:
        if self._lt_idx is not None and len(self._lt_idx) < int(arr.shape[0]):
            return arr[self._lt_idx]
        return arr

    def device_get(self) -> Any:
        data, _dt, shp = self._resolve()["hidden_states"]
        return self._slice_lt(wire_to_bf16_u16(data, shp))

    def aux_wire(self, total_tokens: int) -> Optional[Tuple[bytes, str, List[int]]]:
        res = self._resolve()
        raw = res[AUX_HIDDEN_STATES_KEY] if AUX_HIDDEN_STATES_KEY in res else None
        return None if raw is None else hidden_to_wire(self._slice_lt(wire_to_bf16_u16(raw[0], raw[2])), int(total_tokens))

    def extra_keys(self) -> Dict[str, Any]:
        return {k: v for k, v in self._resolve().items() if k not in ("hidden_states", AUX_HIDDEN_STATES_KEY)}


@dataclass
class DispatchResult:
    hidden: Any
    new_kv: Any = None
    meta: Optional[ForwardMeta] = None


DispatchFn = Callable[[Dict[str, Any]], DispatchResult]


@dataclass
class _Pending:
    handle: int
    meta: ForwardMeta
    hidden: Any
    new_kv: Any
    submit_ts: float
    state: PendingState = PendingState.SUBMITTED
    error: Optional[BaseException] = None
    epoch: int = 0

    def describe(self, queue_ahead: int, in_flight: int) -> Dict[str, Any]:
        return {
            "handle": self.handle, "state": self.state.value, "queue_ahead": queue_ahead, "in_flight": in_flight,
            "mode": self.meta.mode, "bucket": self.meta.bucket, "num_seqs": self.meta.num_seqs,
            "total_tokens": self.meta.total_tokens, "bucket_rows": self.meta.bucket_rows,
        }


class AsyncForwardChain(_FifoAsyncQueueBase):
    """Two-phase (submit / FIFO fetch) asynchronous worker forward pipeline."""

    _queue_kind = "chain"

    def __init__(
        self, dispatch_fn: DispatchFn, *, max_in_flight: int = 1, name: str = "async_chain",
        spec_cache: Optional[DeviceSpecStateCache] = None, sync_debug: bool = False,
    ) -> None:
        self._sync_debug = bool(sync_debug)
        super().__init__(dispatch_fn, max_in_flight=(1 if self._sync_debug else max_in_flight), name=name, spec_cache=spec_cache)

    def submit(self, inputs: Dict[str, Any]) -> int:
        epoch = self._reserve_slot(check_recovery=True)
        skip_wire = False if self._sync_debug else bool(inputs[INPUT_SKIP_WIRE_HIDDEN] if INPUT_SKIP_WIRE_HIDDEN in inputs else False)
        emit_dev_hdl = bool(
            (inputs[INPUT_CACHE_DEVICE_HIDDEN] if INPUT_CACHE_DEVICE_HIDDEN in inputs else None)
            or (inputs[INPUT_IS_TARGET_VERIFY] if INPUT_IS_TARGET_VERIFY in inputs else None)
            or ("dspark_phase" in inputs and inputs["dspark_phase"] is not None) or skip_wire
        )
        cache_dev = bool(emit_dev_hdl or (inputs[INPUT_CAPTURE_AUX_HIDDEN] if INPUT_CAPTURE_AUX_HIDDEN in inputs else None))
        try:
            needs_res = (
                (MTP_INPUT_SEED_HIDDENS_HANDLE in inputs and inputs[MTP_INPUT_SEED_HIDDENS_HANDLE] is not None)
                or (MTP_INPUT_PAIRED_HIDDENS_HANDLE in inputs and inputs[MTP_INPUT_PAIRED_HIDDENS_HANDLE] is not None)
            )
            result = self._dispatch_fn(self._spec_cache.resolve_spec_inputs(inputs) if needs_res else dict(inputs))
            if type(result) is not DispatchResult:
                raise TypeError(f"dispatch_fn must return DispatchResult, got {type(result).__name__}")
            meta = normalize_meta(result.meta)
        except (PreEnqueueError, PostEnqueueError):
            self._release_reserved(epoch)
            raise
        except BaseException as exc:
            self._release_reserved(epoch)
            raise PostEnqueueError(f"[{self._name}] dispatch failure: {type(exc).__name__}: {exc}") from exc
        with self._lock:
            if epoch != self._epoch:
                raise ChainStateError(f"[{self._name}] chain reset during dispatch ({epoch} -> {self._epoch})")
            self._reserved -= 1
            handle = next(self._handle_seq)
            if cache_dev:
                self._spec_cache.put(handle, hidden=result.hidden, slots=(inputs[MTP_INPUT_REQUEST_SLOTS] if MTP_INPUT_REQUEST_SLOTS in inputs else None), meta=meta)
            if emit_dev_hdl or skip_wire:
                meta = replace(
                    meta,
                    device_hidden_handle=(handle if emit_dev_hdl else meta.device_hidden_handle),
                    skip_wire_hidden=(True if skip_wire else meta.skip_wire_hidden),
                )
            return self._commit_pending_locked(handle, _Pending(handle, meta, result.hidden, result.new_kv, time.monotonic(), epoch=epoch))

    def probe_ready(self, handle: int) -> Dict[str, Any]:
        """Collective-free readiness probe; never invokes device_get or process_allgather."""
        pending = self._begin_fetch(handle)
        try:
            ready = self._probe_ready(pending)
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
            not_ready = self._wait_ready_or_not_ready(
                pending, lambda: self._probe_ready(pending), block=block, timeout_s=timeout_s, poll_interval_s=poll_interval_s,
            )
            return not_ready if not_ready is not None else self._materialize(pending)
        finally:
            self._restore_fetching(pending)

    def _probe_ready(self, pending: _Pending) -> bool:
        try:
            return bool(pending.hidden.is_ready())
        except Exception as exc:  # noqa: BLE001
            msg = "chain poisoned until reset" if self._fail(pending, exc) else "stale epoch ignored"
            raise ChainExecutionError(f"[{self._name}] handle {pending.handle} ready probe failed ({msg})") from exc

    def _materialize(self, pending: _Pending) -> Dict[str, Any]:
        dev_hdl = pending.meta.device_hidden_handle
        has_extra = DeviceFuture in type(pending.hidden).__mro__ and pending.hidden.has_aux_or_extra
        try:
            if pending.meta.skip_wire_hidden:
                extra = pending.hidden.extra_keys() if has_extra else {}
                timings = {"enqueue_to_ready_us": int((time.monotonic() - pending.submit_ts) * 1e6), "d2h_to_wire_us": 0}
                in_flight, unconfirmed = self._complete_fetch(pending, timings, host_sync=False)
                out: Dict[str, Any] = {
                    "ready": True, "handle": pending.handle, WIRE_HIDDEN_SKIPPED_KEY: True,
                    "in_flight": in_flight, "unconfirmed": unconfirmed, "timings_us": timings,
                }
            else:
                pending.hidden.block_until_ready()
                t_ready = time.monotonic()
                wire = hidden_to_wire(pending.hidden.device_get(), pending.meta.total_tokens)
                extra = pending.hidden.extra_keys() if has_extra else {}
                timings = {"enqueue_to_ready_us": int((t_ready - pending.submit_ts) * 1e6), "d2h_to_wire_us": int((time.monotonic() - t_ready) * 1e6)}
                in_flight, unconfirmed = self._complete_fetch(pending, timings, host_sync=True)
                out = {"ready": True, "handle": pending.handle, "hidden_states": wire, "in_flight": in_flight, "unconfirmed": unconfirmed, "timings_us": timings}
        except Exception as exc:  # noqa: BLE001
            msg = "chain poisoned until reset" if self._fail(pending, exc) else "stale epoch ignored"
            raise ChainExecutionError(f"[{self._name}] handle {pending.handle} execution failed ({msg})") from exc
        if dev_hdl is not None:
            out[DEVICE_HIDDEN_HANDLE_KEY] = int(dev_hdl)
        for k, v in extra.items():
            out.setdefault(k, v)
        return out

    def _pending_or_raise(self, handle: int) -> _Pending:
        if (pending := (self._pending[handle] if handle in self._pending else None)) is None:
            raise ChainStateError(f"unknown or consumed handle {handle}")
        return pending

    def describe(self, handle: int) -> Dict[str, Any]:
        with self._lock:
            p = self._pending_or_raise(handle)
            out = {**p.describe(list(self._pending).index(handle), len(self._pending)), "shape": wire_shape(p.meta), "dtype": p.meta.dtype}
            if (dev_hdl := p.meta.device_hidden_handle) is not None:
                out[DEVICE_HIDDEN_HANDLE_KEY] = int(dev_hdl)
            return out

    def pending_snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            hs = list(self._pending)
            return [self._pending[h].describe(i, len(hs)) for i, h in enumerate(hs)]

    def meta_of(self, handle: int) -> ForwardMeta:
        if type(handle) is not int:
            raise ChainStateError(f"handle must be int, got {handle!r}")
        with self._lock:
            return self._pending_or_raise(handle).meta

    def stats(self) -> Dict[str, Any]: return self._base_stats(include_recovery=True)
    def reset(self) -> List[int]: return self._reset_queue(clear_spec_cache=True)

    def mark_recovery_required(self, reason: str) -> None:
        with self._lock:
            self._recovery_required = str(reason)

    def clear_recovery_required(self) -> None:
        with self._lock:
            self._recovery_required = None


class _EnrichedAsyncChain(AsyncForwardChain):
    def __init__(
        self, dispatch_fn: Any, enrich_fn: Callable[[Optional[ForwardMeta], Dict[str, Any]], Dict[str, Any]], *,
        max_in_flight: int, name: str, drop_meta_fn: Optional[Callable[[Optional[ForwardMeta]], None]] = None,
        prune_aux_fn: Optional[Callable[[Set[int]], None]] = None, sync_debug: bool = False,
    ) -> None:
        super().__init__(dispatch_fn, max_in_flight=max_in_flight, name=name, sync_debug=sync_debug)
        self._enrich_fn, self._drop_meta_fn, self._prune_aux_fn = enrich_fn, drop_meta_fn, prune_aux_fn

    def _safe_meta(self, handle: int) -> Optional[ForwardMeta]:
        try:
            return self.meta_of(handle)
        except ChainError:
            return None

    def submit(self, inputs: Dict[str, Any]) -> int:
        try:
            return super().submit(inputs)
        except BaseException:
            if self._prune_aux_fn is not None:
                with self._lock:
                    active = {int(p.meta.aux_fut_tok) for p in self._pending.values() if p.meta.aux_fut_tok is not None}
                self._prune_aux_fn(active)
            raise

    def _fetch_enriched(self, handle: int, call_fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
        meta = self._safe_meta(handle)
        try:
            res = call_fn()
        except ChainTimeoutError:
            raise
        except BaseException:
            if self._drop_meta_fn is not None:
                self._drop_meta_fn(meta)
            raise
        return self._enrich_fn(meta, res) if ("ready" in res and res["ready"]) else res

    def fetch(self, handle: int, *, timeout_s: Optional[float] = None, poll_interval_s: float = 0.00002) -> Dict[str, Any]:
        return self._fetch_enriched(handle, lambda: super(_EnrichedAsyncChain, self).fetch(handle, timeout_s=timeout_s, poll_interval_s=poll_interval_s))

    def try_fetch(self, handle: int) -> Dict[str, Any]:
        return self._fetch_enriched(handle, lambda: super(_EnrichedAsyncChain, self).try_fetch(handle))

    def reset(self) -> List[int]:
        dropped = super().reset()
        if self._prune_aux_fn is not None:
            self._prune_aux_fn(set())
        return dropped


def build_submit_ack(handle: int, chain: AsyncForwardChain) -> Dict[str, Any]:
    d = chain.describe(handle)
    ack: Dict[str, Any] = {
        "handle": handle, "in_flight": d["in_flight"], "queue_ahead": d["queue_ahead"],
        "shape": d["shape"], "dtype": d["dtype"], "bucket": d["bucket"], "mode": d["mode"],
    }
    if (dev_hdl := (d[DEVICE_HIDDEN_HANDLE_KEY] if DEVICE_HIDDEN_HANDLE_KEY in d else None)) is not None:
        ack[DEVICE_HIDDEN_HANDLE_KEY] = int(dev_hdl)
    return ack


def resolve_runner_chain(runner: Any) -> AsyncForwardChain:
    chain = runner.async_chain
    if chain is None or AsyncForwardChain not in type(chain).__mro__:
        raise NotImplementedError("runner does not expose async_chain (async forward disabled)")
    return chain


def resolve_runner_spec_cache(runner: Any) -> Optional[DeviceSpecStateCache]:
    if (cache := runner.spec_cache) is not None and DeviceSpecStateCache in type(cache).__mro__:
        return cache
    if (chain := runner.async_chain) is not None and AsyncForwardChain in type(chain).__mro__:
        return chain.spec_cache
    return None


def resolve_runner_spec_pipeline(runner: Any) -> AsyncSpecPipeline:
    if (pipe := runner.spec_pipeline) is not None and AsyncSpecPipeline in type(pipe).__mro__:
        return pipe
    if runner.has_mtp_round_dispatch:
        chain = runner.async_chain
        win = max(2, int(chain.max_in_flight)) if (chain is not None and AsyncForwardChain in type(chain).__mro__) else 2
        pipe = AsyncSpecPipeline(runner.mtp_round_dispatch, spec_cache=resolve_runner_spec_cache(runner), max_in_flight=win, name=f"{type(runner).__name__}_spec")
        runner.spec_pipeline = pipe
        return pipe
    raise NotImplementedError("runner does not expose spec_pipeline or mtp_round_dispatch")


def fetch_runner_mtp_round(
    pipe: AsyncSpecPipeline, handle: int, *, block: bool, timeout_ms: int = FETCH_TIMEOUT_MS_DEFAULT, probe_only: bool = False
) -> Dict[str, Any]:
    if probe_only:
        return pipe.probe_ready(handle)
    return pipe.fetch(handle, timeout_s=max(0.0, float(timeout_ms) / 1000.0)) if block else pipe.try_fetch(handle)


def negotiate_client_window(inputs: Dict[str, Any], server_max: int) -> int:
    value = inputs[INPUT_CLIENT_WINDOW] if INPUT_CLIENT_WINDOW in inputs else DEFAULT_CLIENT_WINDOW
    if type(value) is not int or value < 1:
        raise ValueError(f"client_window must be int >= 1, got {value!r}")
    return max(DEFAULT_CLIENT_WINDOW, min(value, min(int(server_max), MAX_CLIENT_WINDOW)))


def submit_runner_forward(runner: Any, inputs: Dict[str, Any]) -> int:
    chain = resolve_runner_chain(runner)
    negotiate_client_window(inputs, chain.max_in_flight)
    return chain.submit(inputs)


def fetch_runner_forward(
    chain: AsyncForwardChain, handle: int, *, block: bool, timeout_ms: int = FETCH_TIMEOUT_MS_DEFAULT, probe_only: bool = False
) -> Dict[str, Any]:
    if probe_only:
        return chain.probe_ready(handle)
    return chain.fetch(handle, timeout_s=max(0.0, float(timeout_ms) / 1000.0)) if block else chain.try_fetch(handle)


def reset_runner_forward(runner: Any) -> Dict[str, Any]:
    chain = resolve_runner_chain(runner)
    stats_before, hooked = chain.stats(), bool(runner.has_async_reset_hook)
    if hooked:
        chain.mark_recovery_required("on_async_reset in progress")
    dropped = chain.reset()
    if (pipe := runner.spec_pipeline) is not None and AsyncSpecPipeline in type(pipe).__mro__:
        pipe.reset()
    if hooked:
        try:
            runner.on_async_reset([int(h) for h in dropped])
        except BaseException as exc:
            chain.mark_recovery_required(f"on_async_reset interrupted: {type(exc).__name__}: {exc}"[:512])
            raise
        chain.clear_recovery_required()
    return {"dropped": [int(h) for h in dropped], "stats_before": stats_before, "poisoned_before": bool(stats_before["poisoned"] if "poisoned" in stats_before else False), "runner_rebuild_required": not hooked}


def stats_runner_forward(runner: Any) -> Dict[str, Any]:
    chain = resolve_runner_chain(runner)
    st = chain.stats()
    pipe = runner.spec_pipeline
    sp_stats = pipe.stats() if (pipe is not None and AsyncSpecPipeline in type(pipe).__mro__) else None
    if sp_stats is not None:
        st["spec_pipeline"] = sp_stats
        st["combined_in_flight"] = int(st["in_flight"]) + int(sp_stats["in_flight"])
    else:
        st["combined_in_flight"] = int(st["in_flight"])
    return {"stats": st, "pending": chain.pending_snapshot()}


def validate_reset_ack(obj: Any) -> Dict[str, Any]:
    if type(obj) is not dict:
        raise ProtocolError(f"reset ack must be dict, got {type(obj).__name__}")
    if (missing := [k for k in RESET_ACK_KEYS if k not in obj]):
        raise ProtocolError(f"reset ack missing keys: {missing}")
    dropped = obj["dropped"]
    if type(dropped) is not list or not all(type(h) is int and h >= 1 for h in dropped):
        raise ProtocolError(f"reset ack dropped invalid: {dropped!r}")
    if type(obj["stats_before"]) is not dict or type(obj["poisoned_before"]) is not bool or type(obj["runner_rebuild_required"]) is not bool:
        raise ProtocolError("reset ack field types invalid")
    return {"dropped": list(dropped), "stats_before": dict(obj["stats_before"]), "poisoned_before": obj["poisoned_before"], "runner_rebuild_required": obj["runner_rebuild_required"]}


def validate_stats_ack(obj: Any) -> Dict[str, Any]:
    if type(obj) is not dict:
        raise ProtocolError(f"async stats ack must be dict, got {type(obj).__name__}")
    if (missing := [k for k in ASYNC_STATS_ACK_KEYS if k not in obj]):
        raise ProtocolError(f"async stats ack missing keys: {missing}")
    stats, pending = obj["stats"], obj["pending"]
    if type(stats) is not dict:
        raise ProtocolError(f"async stats ack stats must be dict, got {stats!r}")
    for k in ("name", "max_in_flight", "in_flight", "submitted_total", "materialized_total", "poisoned"):
        if k not in stats:
            raise ProtocolError(f"async stats ack stats missing key {k!r}")
    for k in ("in_flight", "submitted_total", "materialized_total"):
        if type(stats[k]) is not int or stats[k] < 0:
            raise ProtocolError(f"async stats ack stats[{k!r}] invalid: {stats[k]!r}")
    if type(pending) is not list or not all(type(p) is dict for p in pending):
        raise ProtocolError(f"async stats ack pending invalid: {pending!r}")
    return {"stats": dict(stats), "pending": [dict(p) for p in pending]}


class TwoStageAsyncPipeline:
    """Ordered 2-stage FIFO executor overlapping Stage-0 step t+1 with Stage-1 RPC step t."""

    def __init__(self) -> None:
        self._s0_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pp-s0")
        self._s1_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pp-s1")

    def submit(
        self, s0_runner: Any, s1_client: Any, req_in: Dict[str, Any], carry_keys: Tuple[str, ...], *,
        hidden_size: int, host_future_map: Optional[Any] = None,
    ) -> Tuple[BackgroundStepFuture, ForwardMeta]:
        if "dspark_phase" in req_in and req_in["dspark_phase"] is not None:
            raise PreEnqueueError("dspark_phase is not supported on TwoStageAsyncPipeline")
        if host_future_map is not None and "token_ids" in req_in and type(req_in["token_ids"]) is list and any(int(t) < 0 for t in req_in["token_ids"]):
            msize = int(host_future_map.shape[0])
            req_in = {**req_in, "token_ids": [int(host_future_map[min(-int(t), msize - 1)]) if int(t) < 0 else int(t) for t in req_in["token_ids"]]}
        toks = (req_in["token_ids"] if "token_ids" in req_in else None) or []
        seq_lens = req_in["seq_lens"] if "seq_lens" in req_in else None
        lt_idx = last_token_indices(req_in, len(toks))
        out_rows = len(lt_idx) if lt_idx is not None else max(0, len(toks))
        mode_val = req_in["mode"] if "mode" in req_in else None
        meta = make_forward_meta(out_rows, out_rows, max(1, int(hidden_size)), mode=mode_val, num_seqs=len(seq_lens) if type(seq_lens) is list else None)
        stage_in = {k: v for k, v in req_in.items() if k != INPUT_LAST_TOKEN_ONLY} if lt_idx is not None else req_in
        s0_fut = self._s0_pool.submit(s0_runner.forward_stage, stage_in)

        def _run_s1() -> Dict[str, Any]:
            s0_out = s0_fut.result()
            return s1_client.forward_stage({**stage_in, "hidden_states": s0_out["hidden_states"], **{k: s0_out[k] for k in carry_keys if k in s0_out and s0_out[k] is not None}})

        return BackgroundStepFuture(self._s1_pool.submit(_run_s1), lt_idx=lt_idx), meta

    def close(self) -> None:
        self._s0_pool.shutdown(wait=False)
        self._s1_pool.shutdown(wait=False)
