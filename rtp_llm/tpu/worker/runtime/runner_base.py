# -*- coding: utf-8 -*-
"""Unified TPU model runner base class, async runner mixin, and manifest helpers."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.protocol import INPUT_TOKEN_IDS, attach_aux_hidden_states
from rtp_llm.tpu.worker.server import RunnerBase, TpuRunnerBase

from .async_chain import (
    FETCH_TIMEOUT_MS_DEFAULT,
    META_DTYPE,
    META_TOTAL_TOKENS,
    RESULT_PREFIX_HIT_TOKENS,
    AsyncForwardChain,
    AsyncTokenSubstitutor,
    DispatchResult,
    MultiTensorFuture,
    _EnrichedAsyncChain,
    async_h2d_put,
    ensure_future,
    fetch_runner_forward,
    hidden_to_wire,
    normalize_meta,
    resolve_async_window,
    resolve_future_token_ids,
    update_future_token_ids_map,
    update_future_token_map_rows,
)
from .compile_cache import CompileCacheManager, arm_compile_cache

__all__ = [
    "GenericAsyncRunnerMixin",
    "PendingEntry",
    "RunnerBase",
    "TpuModelRunnerBase",
    "TpuRunnerBase",
    "arm_compile_cache",
    "init_async_token_subst",
    "pending_by_segment",
    "positive_pool_field",
    "require_worker_jax",
    "resolve_runner_input_ids",
]


@dataclass(frozen=True)
class PendingEntry:
    segment: str
    trigger: str
    milestone: str

    def as_dict(self) -> Dict[str, str]:
        return {"segment": self.segment, "trigger": self.trigger, "milestone": self.milestone}


def pending_by_segment(pending: Tuple[PendingEntry, ...], segment: str) -> PendingEntry:
    for entry in pending:
        if entry.segment == segment:
            return entry
    raise KeyError(segment)


def positive_pool_field(tag: str, key: str, value: Any, default: Optional[int] = None) -> int:
    if value is None and default is not None:
        return default
    if type(value) is not int or value <= 0:
        raise ValueError(f"pools[{tag!r}].{key} must be positive int, got {value!r}")
    return int(value)


def require_worker_jax(runner_name: str, detail: str) -> Any:
    try:
        import jax
        return jax
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            f"{runner_name} device section requires py3.12 + jax + libtpu; got ImportError: {exc} ({detail})."
        ) from exc


def init_async_token_subst(
    runner: Any,
    cfg_map: Optional[Mapping[str, Any]] = None,
    *,
    enabled: bool = True,
    capacity: int = 64,
    row_width: int = 1,
) -> Optional[AsyncTokenSubstitutor]:
    subst = (
        AsyncTokenSubstitutor.create(cfg_map, capacity=max(1, int(capacity)), row_width=max(1, int(row_width)))
        if enabled
        else None
    )
    runner.token_substitutor = subst
    return subst


def resolve_runner_input_ids(runner: Any, inputs: Mapping[str, Any]) -> Any:
    raw_ids = inputs.get(INPUT_TOKEN_IDS)
    if raw_ids is None:
        return None
    subst = runner.token_substitutor
    if subst is None:
        return raw_ids
    return subst.resolve_tokens(raw_ids)


class GenericAsyncRunnerMixin:
    """Reusable async forward, multi-tensor aux, and token-substitution mixin for TPU runners."""

    _async_window: Optional[int] = None
    _async_reset_callback: Optional[Callable[[List[int]], None]] = None
    _async_aux_lock: Optional[threading.Lock] = None
    _async_aux_seq: int = 0
    token_substitutor: Optional[AsyncTokenSubstitutor] = None
    _future_token_ids_map: Any = None
    async_chain: Optional[AsyncForwardChain] = None
    has_async_reset_hook: bool = True

    def _init_async_runner(
        self,
        cfg_map: Optional[Mapping[str, Any]],
        *,
        chain_name: str = "tpu_async_chain",
        capacity: int = 64,
        row_width: int = 1,
        reset_fn: Optional[Callable[[List[int]], None]] = None,
    ) -> None:
        self._async_window = resolve_async_window(cfg_map)
        self._async_reset_callback = reset_fn
        self._async_aux_lock = threading.Lock()
        self._async_aux_futures: Dict[int, Any] = {}
        self._async_aux_seq = 0
        self.token_substitutor = AsyncTokenSubstitutor.create(
            cfg_map, capacity=max(1, int(capacity)), row_width=max(1, int(row_width))
        )
        self._future_token_ids_map = None
        if self._async_window is None:
            self.async_chain = None
        else:
            self.async_chain = _EnrichedAsyncChain(
                self._async_dispatch_fn,
                self._enrich_fetched_ack,
                max_in_flight=self._async_window,
                name=chain_name,
                drop_meta_fn=self._drop_aux_meta,
                prune_aux_fn=self._prune_aux_futures,
            )

    @property
    def async_enabled(self) -> bool:
        return self._async_window is not None and self.async_chain is not None

    @property
    def supports_async_forward(self) -> bool:
        return self.async_enabled

    def ensure_future_token_map(self, sharding_or_device: Any = None) -> Any:
        if self._future_token_ids_map is None:
            import jax.numpy as jnp

            ms = self.token_substitutor.layout.map_size if self.token_substitutor is not None else 65
            self._future_token_ids_map = async_h2d_put(jnp.zeros((ms,), dtype=jnp.int32), sharding_or_device)
        return self._future_token_ids_map

    def resolve_device_input_ids(self, input_ids: Any) -> Any:
        sub = self.token_substitutor
        fmap = self._future_token_ids_map
        if sub is not None and sub.enabled and fmap is not None:
            return resolve_future_token_ids(input_ids, fmap)
        return input_ids

    def update_device_future_map(
        self,
        req_slot_indices: Any,
        next_tokens_or_rows: Any,
        valid_mask: Any = None,
        *,
        donate_map: bool = False,
        sharding_or_device: Any = None,
    ) -> Any:
        fmap = self.ensure_future_token_map(sharding_or_device)
        fn = (
            update_future_token_map_rows
            if len(next_tokens_or_rows.shape) == 2
            else update_future_token_ids_map
        )
        self._future_token_ids_map = fn(
            fmap, req_slot_indices, next_tokens_or_rows, valid_mask, donate_map=donate_map
        )
        return self._future_token_ids_map

    def _dispatch_step(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, Dict[str, Any]]:
        raise NotImplementedError("Subclass must implement _dispatch_step or forward_dispatch")

    def forward_dispatch(self, inputs: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        hidden, aux, meta = self._dispatch_step(inputs)
        if MultiTensorFuture in type(hidden).__mro__:
            return hidden, meta
        if aux is not None:
            return MultiTensorFuture(hidden, aux), meta
        return ensure_future(hidden), meta

    def _enrich_wire_result(self, base: Dict[str, Any], fut: Any, meta: Mapping[str, Any]) -> Dict[str, Any]:
        total_tokens = int(meta[META_TOTAL_TOKENS])
        out = dict(base)
        if fut is not None:
            aw = fut.aux_wire(total_tokens)
            if aw is not None:
                out = attach_aux_hidden_states(out, aw)
        if (hits := meta.get(RESULT_PREFIX_HIT_TOKENS)) is not None:
            out[RESULT_PREFIX_HIT_TOKENS] = [int(h) for h in hits]
        if fut is not None:
            for k, v in fut.extra_keys().items():
                out.setdefault(k, v)
        return out

    def forward_materialize(self, hidden: Any, meta: Dict[str, Any]) -> Dict[str, Any]:
        fut = ensure_future(hidden)
        fut.block_until_ready()
        base = {"hidden_states": hidden_to_wire(fut.device_get(), int(meta[META_TOTAL_TOKENS]))}
        return self._enrich_wire_result(base, fut, meta)

    def _register_aux_future(self, fut: Any) -> int:
        assert self._async_aux_lock is not None
        with self._async_aux_lock:
            self._async_aux_seq += 1
            self._async_aux_futures[self._async_aux_seq] = fut
            return self._async_aux_seq

    def _pop_aux_future(self, tok: Optional[int]) -> Any:
        if tok is None or self._async_aux_lock is None:
            return None
        with self._async_aux_lock:
            return self._async_aux_futures.pop(int(tok), None)

    def _drop_aux_meta(self, meta: Optional[Dict[str, Any]]) -> None:
        if meta is not None:
            self._pop_aux_future(meta.get("_aux_fut_tok"))

    def _prune_aux_futures(self, active_tokens: Set[int]) -> None:
        if self._async_aux_lock is None:
            return
        with self._async_aux_lock:
            for tok in [k for k in self._async_aux_futures if k not in active_tokens]:
                self._async_aux_futures.pop(tok, None)

    def _enrich_fetched_ack(self, meta: Optional[Dict[str, Any]], res: Dict[str, Any]) -> Dict[str, Any]:
        if meta is None:
            return res
        return self._enrich_wire_result(res, self._pop_aux_future(meta.get("_aux_fut_tok")), meta)

    def _async_dispatch_fn(self, inputs: Dict[str, Any]) -> DispatchResult:
        fut, meta = self.forward_dispatch(inputs)
        norm_meta = normalize_meta({META_DTYPE: "bfloat16", **meta})
        if fut.has_aux_or_extra:
            norm_meta["_aux_fut_tok"] = self._register_aux_future(fut)
        return DispatchResult(hidden=fut, new_kv=None, meta=norm_meta)

    def submit_async(self, inputs: Dict[str, Any]) -> int:
        if not self.async_enabled or self.async_chain is None:
            raise NotImplementedError("async_max_in_flight is OFF on this runner")
        return self.async_chain.submit(inputs)

    def fetch_async(
        self, handle: int, *, block: bool = True, timeout_ms: int = FETCH_TIMEOUT_MS_DEFAULT
    ) -> Dict[str, Any]:
        if not self.async_enabled or self.async_chain is None:
            raise NotImplementedError("async_max_in_flight is OFF on this runner")
        return fetch_runner_forward(self.async_chain, handle, block=block, timeout_ms=timeout_ms)

    def _forward_via_chain(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        handle = self.submit_async(inputs)
        assert self.async_chain is not None
        res = self.async_chain.fetch(handle, timeout_s=None)
        skip = ("ready", "handle", "in_flight", "unconfirmed", "timings_us", "hidden_states")
        return {"hidden_states": res["hidden_states"], **{k: v for k, v in res.items() if k not in skip}}

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if self.async_enabled:
            return self._forward_via_chain(inputs)
        hidden, meta = self.forward_dispatch(inputs)
        return self.forward_materialize(hidden, meta)

    def on_async_reset(self, dropped_handles: List[int]) -> None:
        if self._async_aux_lock is not None:
            with self._async_aux_lock:
                self._async_aux_futures.clear()
        if self._async_reset_callback is not None:
            self._async_reset_callback(list(dropped_handles))

    def _async_state_panel(self, out: Dict[str, Any]) -> None:
        if self.async_enabled and self.async_chain is not None:
            out["async_stats"] = self.async_chain.stats()
        sub = self.token_substitutor
        if sub is not None and sub.enabled:
            out["async_token_subst"] = {
                "enabled": True,
                "capacity": sub.layout.capacity,
                "row_width": sub.layout.row_width,
            }


class TpuModelRunnerBase(GenericAsyncRunnerMixin, RunnerBase):
    """Canonical base class for TPU model runners combining RunnerBase and async dispatch."""

    name: str = "tpu_model_runner"

    def __init__(self, config: Dict[str, Any]) -> None:
        RunnerBase.__init__(self, config)
        self._compile_cache: Optional[CompileCacheManager] = None

    def _arm_compile_cache(
        self,
        *,
        model_dir: str,
        buckets: Sequence[int],
        pages_per_seq: int,
        num_layers: int,
        page_size: Optional[int] = None,
        num_pages: Optional[int] = None,
        cfg_map: Optional[Mapping[str, Any]] = None,
    ) -> CompileCacheManager:
        cc = arm_compile_cache(
            self.config if cfg_map is None else cfg_map,
            model_dir=model_dir,
            buckets=buckets,
            pages_per_seq=pages_per_seq,
            num_layers=num_layers,
            page_size=page_size,
            num_pages=num_pages,
        )
        self._compile_cache = cc
        return cc

    def _compile_cache_state_panel(self, out: Dict[str, Any]) -> None:
        if self._compile_cache is not None:
            out["compile_cache"] = self._compile_cache.stats()
