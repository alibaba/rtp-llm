# -*- coding: utf-8 -*-
"""Unified TPU model runner base class, async runner mixin, and manifest helpers."""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from rtp_llm.tpu.protocol import (
    CFG_SYNC_DEBUG, INPUT_CACHE_DEVICE_HIDDEN, INPUT_IS_TARGET_VERIFY, INPUT_MODE, INPUT_NEED_ALL_LOGITS,
    INPUT_RETURN_SAMPLED_TOKENS, INPUT_TOKEN_IDS, MODE_DECODE, MODE_PREFILL, OUTPUT_LOGITS,
    OUTPUT_SAMPLED_PROBS, OUTPUT_SAMPLED_TOKENS, SYNC_DEBUG_LOG_PREFIX, WIRE_HIDDEN_SKIPPED_KEY,
    attach_aux_hidden_states,
)
from rtp_llm.tpu.worker.server import RunnerBase, TpuRunnerBase

from .async_chain import (
    FETCH_TIMEOUT_MS_DEFAULT,
    RESULT_PREFIX_HIT_TOKENS,
    AsyncForwardChain,
    AsyncTokenSubstitutor,
    DispatchResult,
    ForwardMeta,
    JaxArrayFuture,
    MultiTensorFuture,
    _EnrichedAsyncChain,
    async_d2h_get,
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
    "SampledOutputFuture",
    "TpuModelRunnerBase",
    "TpuRunnerBase",
    "arm_compile_cache",
    "build_sampled_step_output",
    "init_async_token_subst",
    "pending_by_segment",
    "positive_pool_field",
    "require_worker_jax",
    "resolve_runner_input_ids",
    "runner_profile_control",
    "select_rows_for_lm_head",
]


_PROFILER_ENV_DIR = "TPU_JAX_PROFILER_DIR"
_PROFILER_ENV_STEPS = "TPU_JAX_PROFILER_STEPS"
_PROFILER_ENV_PHASE = "TPU_JAX_PROFILER_PHASE"
_PROFILER_LOCK = threading.Lock()
_PROFILER_TLS = threading.local()


@dataclass
class _ProfilerRuntimeState:
    active: bool = False
    logdir: Optional[str] = None
    owner: Optional[str] = None


_PROFILER_STATE = _ProfilerRuntimeState()


def _import_jax_profiler() -> Any:
    import jax
    try:
        import jax.profiler as _prof
        return _prof
    except ImportError:
        return jax.profiler


def _parse_profiler_steps(raw: str) -> Tuple[int, int]:
    text = raw.strip()
    if not text:
        return 0, 9
    if ":" in text:
        s_raw, _, e_raw = text.partition(":")
        start, end = int(s_raw.strip()), int(e_raw.strip())
    else:
        start = end = int(text)
    if start < 0 or end < start:
        raise ValueError(f"invalid {_PROFILER_ENV_STEPS}={raw!r}; expected 'start:end' with 0 <= start <= end")
    return start, end


def _parse_profiler_phase(raw: str) -> str:
    phase = raw.strip().lower() or "all"
    if phase not in ("prefill", "decode", "all"):
        raise ValueError(f"invalid {_PROFILER_ENV_PHASE}={raw!r}; expected prefill|decode|all")
    return phase


def _infer_step_phase(inputs: Mapping[str, Any]) -> str:
    mode = str(inputs.get(INPUT_MODE) or "").strip().lower()
    if mode in (MODE_PREFILL, MODE_DECODE):
        return mode
    if mode == "mixed":
        return "mixed"
    seq_lens = inputs.get("seq_lens")
    q_lens = inputs.get("q_lens")
    if type(seq_lens) in (list, tuple) and any(type(s) is int and s > 0 for s in seq_lens):
        if type(q_lens) in (list, tuple) and any(type(q) is int and q > 1 for q in q_lens):
            return MODE_PREFILL
        return MODE_DECODE
    return MODE_PREFILL


def runner_profile_control(runner: Any, *, action: str, logdir: Optional[str] = None) -> Dict[str, Any]:
    del runner
    act = str(action or "").strip().lower()
    if act == "status":
        with _PROFILER_LOCK:
            return {
                "status": "active" if _PROFILER_STATE.active else "idle",
                "active": _PROFILER_STATE.active,
                "logdir": _PROFILER_STATE.logdir,
                "owner": _PROFILER_STATE.owner,
            }
    if act == "start":
        target = (logdir if logdir is not None else os.environ.get(_PROFILER_ENV_DIR, "")).strip()
        if not target:
            raise ValueError(f"profile start requires non-empty 'logdir' or {_PROFILER_ENV_DIR}")
        with _PROFILER_LOCK:
            if _PROFILER_STATE.active:
                raise RuntimeError(f"jax.profiler trace already active ({_PROFILER_STATE.logdir})")
            _import_jax_profiler().start_trace(target)
            _PROFILER_STATE.active = True
            _PROFILER_STATE.logdir = target
            _PROFILER_STATE.owner = "rpc"
        return {"status": "started", "active": True, "logdir": target}
    if act == "stop":
        with _PROFILER_LOCK:
            if not _PROFILER_STATE.active:
                return {"status": "idle", "active": False, "logdir": None}
            prev_dir = _PROFILER_STATE.logdir
            _import_jax_profiler().stop_trace()
            _PROFILER_STATE.active = False
            _PROFILER_STATE.logdir = None
            _PROFILER_STATE.owner = None
        return {"status": "stopped", "active": False, "logdir": prev_dir}
    raise ValueError(f"unsupported profile action {action!r}; expected start|stop|status")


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
    _sync_debug: bool = False
    _async_reset_callback: Optional[Callable[[List[int]], None]] = None
    _async_aux_lock: Optional[threading.Lock] = None
    _async_aux_seq: int = 0
    token_substitutor: Optional[AsyncTokenSubstitutor] = None
    _future_token_ids_map: Any = None
    async_chain: Optional[AsyncForwardChain] = None
    has_async_reset_hook: bool = True
    _profiler_env_step: int = 0
    _profiler_env_started: bool = False
    _profiler_env_done: bool = False

    def _profiler_enter_step(self, inputs: Mapping[str, Any]) -> Optional[int]:
        if self._profiler_env_done:
            return None
        logdir = os.environ.get(_PROFILER_ENV_DIR, "").strip()
        if not logdir:
            return None
        target_phase = _parse_profiler_phase(os.environ.get(_PROFILER_ENV_PHASE, ""))
        if target_phase != "all" and _infer_step_phase(inputs) != target_phase:
            return None
        start_step, end_step = _parse_profiler_steps(os.environ.get(_PROFILER_ENV_STEPS, ""))
        with _PROFILER_LOCK:
            step = self._profiler_env_step
            self._profiler_env_step = step + 1
            if not self._profiler_env_started and not _PROFILER_STATE.active and start_step <= step <= end_step:
                _import_jax_profiler().start_trace(logdir)
                _PROFILER_STATE.active = True
                _PROFILER_STATE.logdir = logdir
                _PROFILER_STATE.owner = "env"
                self._profiler_env_started = True
            return step

    def _profiler_exit_step(self, step: Optional[int]) -> None:
        if step is None:
            return
        _, end_step = _parse_profiler_steps(os.environ.get(_PROFILER_ENV_STEPS, ""))
        with _PROFILER_LOCK:
            if self._profiler_env_started and step >= end_step:
                if _PROFILER_STATE.active and _PROFILER_STATE.owner == "env":
                    _import_jax_profiler().stop_trace()
                    _PROFILER_STATE.active = False
                    _PROFILER_STATE.logdir = None
                    _PROFILER_STATE.owner = None
                self._profiler_env_started = False
                self._profiler_env_done = True

    def _stop_env_profiler(self) -> None:
        with _PROFILER_LOCK:
            if self._profiler_env_started:
                if _PROFILER_STATE.active and _PROFILER_STATE.owner == "env":
                    _import_jax_profiler().stop_trace()
                    _PROFILER_STATE.active = False
                    _PROFILER_STATE.logdir = None
                    _PROFILER_STATE.owner = None
                self._profiler_env_started = False
                self._profiler_env_done = True

    @contextlib.contextmanager
    def _profiler_step(self, inputs: Mapping[str, Any]):
        depth = int(_PROFILER_TLS.depth) if "depth" in dir(_PROFILER_TLS) else 0
        if depth > 0:
            yield
            return
        _PROFILER_TLS.depth = 1
        step_idx: Optional[int] = None
        try:
            step_idx = self._profiler_enter_step(inputs)
            yield
        finally:
            _PROFILER_TLS.depth = 0
            self._profiler_exit_step(step_idx)

    def _init_async_runner(
        self,
        cfg_map: Optional[Mapping[str, Any]],
        *,
        chain_name: str = "tpu_async_chain",
        capacity: int = 64,
        row_width: int = 1,
        reset_fn: Optional[Callable[[List[int]], None]] = None,
    ) -> None:
        raw_sd = cfg_map[CFG_SYNC_DEBUG] if (cfg_map is not None and CFG_SYNC_DEBUG in cfg_map) else False
        self._sync_debug = raw_sd.strip().lower() in ("1", "true", "yes", "on") if type(raw_sd) is str else bool(raw_sd)
        eff_cfg: Optional[Mapping[str, Any]]
        if self._sync_debug:
            eff_cfg = {**dict(cfg_map or {}), "async_max_in_flight": 1, "async_token_subst": False}
            self._async_window = 1
            logging.getLogger(__name__).warning(
                "%s sync_debug=True enabled on runner: async_max_in_flight=1, async_token_subst=False",
                SYNC_DEBUG_LOG_PREFIX,
            )
        else:
            eff_cfg = cfg_map
            self._async_window = resolve_async_window(eff_cfg)
        self._async_reset_callback = reset_fn
        self._async_aux_lock = threading.Lock()
        self._async_aux_futures: Dict[int, Any] = {}
        self._async_aux_seq = 0
        self.token_substitutor = AsyncTokenSubstitutor.create(
            eff_cfg, capacity=max(1, int(capacity)), row_width=max(1, int(row_width))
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
                sync_debug=self._sync_debug,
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
        elif sharding_or_device is not None and type(self._future_token_ids_map).__module__.startswith(("jax", "jaxlib")) and "sharding" in dir(self._future_token_ids_map) and self._future_token_ids_map.sharding != sharding_or_device:
            self._future_token_ids_map = async_h2d_put(self._future_token_ids_map, sharding_or_device)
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

    def _dispatch_step(self, inputs: Dict[str, Any]) -> Tuple[Any, Any, ForwardMeta]:
        raise NotImplementedError("Subclass must implement _dispatch_step or forward_dispatch")

    def forward_dispatch(self, inputs: Dict[str, Any]) -> Tuple[Any, ForwardMeta]:
        with self._profiler_step(inputs):
            hidden, aux, meta = self._dispatch_step(inputs)
        if MultiTensorFuture in type(hidden).__mro__:
            return hidden, meta
        if aux is not None:
            return MultiTensorFuture(hidden, aux), meta
        return ensure_future(hidden), meta

    def _enrich_wire_result(self, base: Dict[str, Any], fut: Any, meta: ForwardMeta) -> Dict[str, Any]:
        total_tokens = int(meta.total_tokens)
        out = dict(base)
        if fut is not None:
            aw = fut.aux_wire(total_tokens)
            if aw is not None:
                out = attach_aux_hidden_states(out, aw)
        if (hits := meta.prefix_hit_tokens) is not None:
            out[RESULT_PREFIX_HIT_TOKENS] = [int(h) for h in hits]
        if fut is not None:
            for k, v in fut.extra_keys().items():
                out.setdefault(k, v)
        return out

    def forward_materialize(self, hidden: Any, meta: ForwardMeta) -> Dict[str, Any]:
        fut = ensure_future(hidden)
        fut.block_until_ready()
        if meta.skip_wire_hidden:
            base: Dict[str, Any] = {WIRE_HIDDEN_SKIPPED_KEY: True}
        else:
            base = {"hidden_states": hidden_to_wire(fut.device_get(), int(meta.total_tokens))}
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

    def _drop_aux_meta(self, meta: Optional[ForwardMeta]) -> None:
        if meta is not None:
            self._pop_aux_future(meta.aux_fut_tok)

    def _prune_aux_futures(self, active_tokens: Set[int]) -> None:
        if self._async_aux_lock is None:
            return
        with self._async_aux_lock:
            for tok in [k for k in self._async_aux_futures if k not in active_tokens]:
                self._async_aux_futures.pop(tok, None)

    def _enrich_fetched_ack(self, meta: Optional[ForwardMeta], res: Dict[str, Any]) -> Dict[str, Any]:
        if meta is None:
            return res
        return self._enrich_wire_result(res, self._pop_aux_future(meta.aux_fut_tok), meta)

    def _async_dispatch_fn(self, inputs: Dict[str, Any]) -> DispatchResult:
        fut, meta = self.forward_dispatch(inputs)
        norm_meta = normalize_meta(meta)
        if fut.has_aux_or_extra:
            norm_meta = replace(norm_meta, aux_fut_tok=self._register_aux_future(fut))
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
        extra = {k: v for k, v in res.items() if k not in skip}
        if "hidden_states" in res and res["hidden_states"] is not None:
            return {"hidden_states": res["hidden_states"], **extra}
        return extra

    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if self.async_enabled:
            return self._forward_via_chain(inputs)
        with self._profiler_step(inputs):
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


class SampledOutputFuture(MultiTensorFuture):
    """MultiTensorFuture carrying device-computed logits and/or sampled tokens/probs."""

    _future_kind = "sampled"
    has_aux_or_extra = True

    def __init__(
        self,
        hidden: Any,
        aux: Any = None,
        *,
        logits: Any = None,
        sampled_tokens: Any = None,
        sampled_probs: Any = None,
        skip_aux_wire: bool = False,
        logits_rows: Optional[int] = None,
        sampled_rows: Optional[int] = None,
    ) -> None:
        super().__init__(hidden, aux)
        self._logits_fut = None if logits is None else ensure_future(logits)
        self._sampled_tokens_fut = None if sampled_tokens is None else ensure_future(sampled_tokens)
        self._sampled_probs_fut = None if sampled_probs is None else ensure_future(sampled_probs)
        self._skip_aux_wire = bool(skip_aux_wire)
        self._logits_rows = None if logits_rows is None else max(0, int(logits_rows))
        self._sampled_rows = None if sampled_rows is None else max(0, int(sampled_rows))
        self._cached_extra: Optional[Dict[str, Any]] = None

    def is_ready(self) -> bool:
        if not super().is_ready():
            return False
        for fut in (self._logits_fut, self._sampled_tokens_fut, self._sampled_probs_fut):
            if fut is not None and not bool(fut.is_ready()):
                return False
        return True

    def block_until_ready(self) -> None:
        for fut in (self._logits_fut, self._sampled_tokens_fut, self._sampled_probs_fut):
            if type(fut) is JaxArrayFuture:
                try:
                    fut.array.copy_to_host_async()
                except Exception:  # noqa: BLE001
                    pass
        super().block_until_ready()
        for fut in (self._logits_fut, self._sampled_tokens_fut, self._sampled_probs_fut):
            if fut is not None:
                fut.block_until_ready()

    def aux_wire(self, total_tokens: int) -> Optional[Tuple[bytes, str, List[int]]]:
        if self._skip_aux_wire:
            return None
        return super().aux_wire(total_tokens)

    @staticmethod
    def _array_to_wire(arr: Any, max_rows: Optional[int] = None) -> Tuple[bytes, str, List[int]]:
        import numpy as np
        from . import bf16_wire

        if max_rows is not None and int(arr.shape[0]) > int(max_rows):
            arr = arr[: int(max_rows)]
        dt_name = str(arr.dtype).lower()
        if "bfloat16" in dt_name:
            u16 = bf16_wire.as_bf16_u16(arr)
            return (u16.tobytes(), "bfloat16", [int(d) for d in u16.shape])
        if "int" in dt_name:
            np_arr = np.ascontiguousarray(np.asarray(arr, dtype=np.int32))
            return (np_arr.tobytes(), "int32", [int(d) for d in np_arr.shape])
        if "float16" in dt_name:
            np_arr = np.ascontiguousarray(np.asarray(arr, dtype=np.float16))
            return (np_arr.tobytes(), "float16", [int(d) for d in np_arr.shape])
        np_arr = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
        return (np_arr.tobytes(), "float32", [int(d) for d in np_arr.shape])

    @classmethod
    def _encode_output_wire(cls, fut: Any, max_rows: Optional[int] = None) -> Tuple[bytes, str, List[int]]:
        fut.block_until_ready()
        return cls._array_to_wire(fut.device_get(), max_rows=max_rows)

    def extra_keys(self) -> Dict[str, Any]:
        with self._lock:
            if self._cached_extra is not None:
                return dict(self._cached_extra)
            out: Dict[str, Any] = {}
            pairs = [
                (OUTPUT_LOGITS, self._logits_fut, self._logits_rows),
                (OUTPUT_SAMPLED_TOKENS, self._sampled_tokens_fut, self._sampled_rows),
                (OUTPUT_SAMPLED_PROBS, self._sampled_probs_fut, self._sampled_rows),
            ]
            jax_items = [(k, f, r) for k, f, r in pairs if type(f) is JaxArrayFuture]
            if jax_items:
                hosts = async_d2h_get([f.array for _, f, _ in jax_items])
                for (k, _, r), arr in zip(jax_items, hosts):
                    out[k] = self._array_to_wire(arr, max_rows=r)
            for k, f, r in pairs:
                if f is not None and type(f) is not JaxArrayFuture:
                    out[k] = self._encode_output_wire(f, r)
            self._cached_extra = dict(out)
            return out


_SAMPLE_ROW_SELECT_CACHE: Dict[Any, Any] = {}


def _aligned_row_sharding(jax: Any, sh: Any, n_rows: int) -> Any:
    from rtp_llm.tpu.worker.modules.base import sampling

    return sampling.aligned_row_sharding(jax, sh, n_rows)


def _select_jax_sample_rows(sample: Any, idx: Sequence[int], *, return_bucketed: bool = False, out_sharding: Any = None) -> Any:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from rtp_llm.tpu.worker.modules.base import sampling
    from . import spmd_mesh

    if return_bucketed:
        return sampling.compiled_gather_rows_bucketed(sample, idx, out_sharding=out_sharding)

    n_rows, n_idx = int(sample.shape[0]), len(idx)
    sh = sample.sharding if "sharding" in dir(sample) else None
    sh_tgt = sh if spmd_mesh.is_sharding_target(sh) else None
    out_sh = _aligned_row_sharding(jax, sh_tgt, n_idx) if out_sharding is None else out_sharding
    if n_idx == n_rows and list(idx) == list(range(n_rows)) and (out_sharding is None or sh_tgt == out_sh):
        return sample
    idx_np = np.asarray(idx, dtype=np.int32)
    idx_dev = spmd_mesh.put_replicated_for_array(jax, sample, idx_np) if sh_tgt is not None else jnp.asarray(idx_np, dtype=jnp.int32)
    ck = (n_rows, tuple(int(d) for d in sample.shape[1:]), str(sample.dtype), n_idx, sampling._sharding_key(sh_tgt), sampling._sharding_key(out_sh))
    fn = _SAMPLE_ROW_SELECT_CACHE[ck] if ck in _SAMPLE_ROW_SELECT_CACHE else None
    if fn is None:
        jkw: Dict[str, Any] = {"out_shardings": out_sh} if out_sh is not None else {}
        fn = _SAMPLE_ROW_SELECT_CACHE.setdefault(
            ck, jax.jit(lambda s, ix: s[jnp.clip(ix, 0, max(0, int(s.shape[0]) - 1))], **jkw)
        )
    return fn(sample, idx_dev)


def _slice_jax_prefix_rows(sample: Any, n_rows: int, *, out_sharding: Any = None) -> Any:
    import jax
    from rtp_llm.tpu.worker.modules.base import sampling

    if int(sample.shape[0]) <= n_rows:
        return sample
    return sampling._slice_rows(jax, sample, n_rows, out_sharding=out_sharding)


def select_rows_for_lm_head(
    sample: Any,
    inputs: Mapping[str, Any],
    *,
    n_seq: int,
    total_toks: int,
    cu_q: Sequence[int],
    mode: str,
    last_only_rows: Optional[int] = None,
    return_bucketed: bool = False,
    out_sharding: Any = None,
) -> Any:
    is_jax = type(sample).__module__.startswith(("jax", "jaxlib"))
    if last_only_rows is not None:
        if int(sample.shape[0]) <= last_only_rows:
            return sample
        return _slice_jax_prefix_rows(sample, last_only_rows, out_sharding=out_sharding) if is_jax else sample[:last_only_rows]
    if int(sample.shape[0]) == n_seq:
        return sample
    is_tv = bool(inputs.get(INPUT_IS_TARGET_VERIFY))
    if mode == MODE_PREFILL and not bool(inputs.get(INPUT_NEED_ALL_LOGITS)) and not is_tv and total_toks > n_seq > 0:
        idx = [int(cu_q[i + 1]) - 1 for i in range(n_seq)]
        if is_jax:
            return _select_jax_sample_rows(sample, idx, return_bucketed=return_bucketed, out_sharding=out_sharding)
        import numpy as np

        return np.asarray(sample)[np.asarray(idx, dtype=np.int64)]
    if int(sample.shape[0]) > total_toks:
        return _slice_jax_prefix_rows(sample, total_toks, out_sharding=out_sharding) if is_jax else sample[:total_toks]
    return sample


def build_sampled_step_output(
    sample: Any,
    aux: Any,
    inputs: Mapping[str, Any],
    lm_head: Any,
    *,
    n_seq: int,
    total_toks: int,
    cu_q: Sequence[int],
    mode: str,
    out_sharding: Any = None,
    last_only_rows: Optional[int] = None,
    after_sample_fn: Optional[Callable[[Any], None]] = None,
    future_cls: Any = None,
    **future_kw: Any,
) -> Tuple[Any, Optional[Any]]:
    from rtp_llm.tpu.worker.modules.base import sampling

    is_jax_s = type(sample).__module__.startswith(("jax", "jaxlib"))
    is_tv = bool(inputs.get(INPUT_IS_TARGET_VERIFY))
    is_compact_pf = mode == MODE_PREFILL and not bool(inputs.get(INPUT_NEED_ALL_LOGITS)) and not is_tv and total_toks > n_seq > 0
    sample_rows: Optional[int] = (
        int(last_only_rows)
        if last_only_rows is not None
        else (n_seq if is_compact_pf else (n_seq if int(sample.shape[0]) == n_seq else total_toks))
    )
    eff_last_rows = last_only_rows
    if is_jax_s and eff_last_rows is not None and int(sample.shape[0]) > eff_last_rows:
        eff_last_rows = sampling._pick_bucket(max(1, eff_last_rows), sampling.DEFAULT_SAMPLE_BUCKETS)
    sample_lm = select_rows_for_lm_head(
        sample, inputs, n_seq=n_seq, total_toks=total_toks, cu_q=cu_q, mode=mode,
        last_only_rows=eff_last_rows, return_bucketed=(is_jax_s and is_compact_pf), out_sharding=out_sharding,
    )
    if is_jax_s and sample_rows is None:
        cur_r = 1 if sample_lm.ndim == 1 else int(sample_lm.shape[0])
        sample_rows = cur_r
    want_sampled = bool(inputs.get(INPUT_RETURN_SAMPLED_TOKENS))
    logits_out = sampled_out = None
    if want_sampled:
        sampled_out = sampling.compiled_greedy_sample_chunked(sample_lm, lm_head, out_sharding=out_sharding, return_bucketed=is_jax_s)
    else:
        logits_out = sampling.compiled_lm_head_logits(sample_lm, lm_head, out_sharding=out_sharding, return_bucketed=is_jax_s)
    if after_sample_fn is not None:
        after_sample_fn(sampled_out)
    cls = SampledOutputFuture if future_cls is None else future_cls
    kw = dict(future_kw)
    if want_sampled:
        kw.setdefault("sampled_rows", sample_rows)
    else:
        kw.setdefault("logits_rows", sample_rows)
    fut = cls(
        sample,
        aux,
        logits=logits_out,
        sampled_tokens=sampled_out,
        skip_aux_wire=bool(inputs.get(INPUT_CACHE_DEVICE_HIDDEN)),
        **kw,
    )
    return fut, sampled_out


class TpuModelRunnerBase(GenericAsyncRunnerMixin, RunnerBase):
    """Canonical base class for TPU model runners combining RunnerBase and async dispatch."""

    name: str = "tpu_model_runner"

    def __init__(self, config: Dict[str, Any]) -> None:
        RunnerBase.__init__(self, config)
        self._compile_cache: Optional[CompileCacheManager] = None
        self._profiler_env_step = 0
        self._profiler_env_started = False
        self._profiler_env_done = False

    def profile_control(self, action: str, logdir: Optional[str] = None) -> Dict[str, Any]:
        return runner_profile_control(self, action=action, logdir=logdir)

    def close(self) -> None:
        self._stop_env_profiler()
        RunnerBase.close(self)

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
