# -*- coding: utf-8 -*-
"""Unified AOT execute_sharded dispatch, parallel precompile pool, and TPU XLA compiler options."""

from __future__ import annotations

import functools
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from .batch_meta import BoolResolution, resolve_flag

__all__ = [
    "CONFIG_KEY",
    "ENV_KEY",
    "PRECOMPILE_WORKERS_CONFIG_KEY",
    "PRECOMPILE_WORKERS_ENV",
    "TPU_VMEM_BYTES_BY_CHIP",
    "AotDispatchPlan",
    "AotDispatcher",
    "aot_dispatch_enabled",
    "get_sampling_compiler_options",
    "get_step_fn_compiler_options",
    "precompile_bucket_ladder",
    "precompile_workers_from",
    "precompile_workers_of",
    "reset_step_option_probe_cache",
    "resolve_sparse_core_offload_threshold_bytes",
    "step_compiler_options_for_backend",
    "step_jit",
]

TPU_VMEM_BYTES_BY_CHIP: Dict[str, int] = {
    "v5p": 67108864,
    "v5litepod": 134217728,
    "v6e": 134217728,
    "tpu7x": 67108864,
    "v7x": 67108864,
}
_DEFAULT_TPU_VMEM_BYTES = 67108864
_SC_AR_KEY = "xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes"
_SC_AG_KEY = "xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes"
_TPU_SAMPLING_COMPILER_OPTIONS: Dict[str, str] = {
    "xla_tpu_enable_sparse_core_collective_offload_all_gather": "false",
    "xla_tpu_enable_sparse_core_collective_offload_2d_all_gather": "false",
    "xla_tpu_enable_sparse_core_collective_offload_3d_all_gather": "false",
}
_TPU_STEP_COMPILER_OPTIONS: Dict[str, str] = {
    "xla_tpu_enable_async_collective_fusion": "true",
    "xla_tpu_enable_async_collective_fusion_fuse_all_gather": "true",
    "xla_tpu_enable_async_collective_fusion_multiple_steps": "true",
    "xla_tpu_overlap_compute_collective_tc": "true",
    "xla_tpu_all_gather_collective_matmul_mode": "post_spmd_conservative",
    "xla_tpu_reduce_scatter_collective_matmul_mode": "post_spmd_conservative",
    "xla_tpu_use_minor_sharding_for_major_trivial_input": "true",
}
_TPU_STEP_OPTIONAL_COMPILER_OPTIONS: Dict[str, str] = {
    "xla_tpu_use_dynamic_smem_negotiation": "true",
}
_RESOLVED_TPU_STEP_OPTIONS_CACHE: Dict[Tuple[Optional[int], int], Dict[str, str]] = {}
CONFIG_KEY = "aot_dispatch"
ENV_KEY = "TPU_AOT_DISPATCH"
_ST_ACTIVE = "active"
_ST_FALLBACK = "fallback"
PRECOMPILE_WORKERS_ENV = "TPU_COMPILE_PRECOMPILE_WORKERS"
PRECOMPILE_WORKERS_CONFIG_KEY = "precompile_workers"
_PRECOMPILE_STACK_BYTES = 64 << 20


def reset_step_option_probe_cache() -> None:
    _RESOLVED_TPU_STEP_OPTIONS_CACHE.clear()


def _match_chip_vmem_bytes(chip_name: Optional[str]) -> Optional[int]:
    if not chip_name:
        return None
    norm = str(chip_name).strip().lower()
    return next(
        (sz for prefix, sz in TPU_VMEM_BYTES_BY_CHIP.items() if norm.startswith(prefix) or prefix in norm),
        None,
    )


def resolve_sparse_core_offload_threshold_bytes(
    tpu_chip: Optional[str] = None,
    *,
    jax: Any = None,
    threshold_bytes: Optional[int] = None,
) -> Optional[int]:
    if threshold_bytes is not None:
        return int(threshold_bytes) if int(threshold_bytes) > 0 else None
    if (matched := _match_chip_vmem_bytes(tpu_chip)) is not None:
        return matched
    if jax is not None and str(jax.default_backend()) == "tpu":
        try:
            devices = jax.local_devices()
            if devices and (dk := _match_chip_vmem_bytes(devices[0].device_kind)) is not None:
                return dk
        except Exception:  # noqa: BLE001
            pass
        try:
            from jax.experimental.pallas import tpu as pltpu  # type: ignore

            vmem_cap = pltpu.get_tpu_info().vmem_capacity_bytes
            if type(vmem_cap) is int and vmem_cap > 0:
                return vmem_cap
        except Exception:  # noqa: BLE001
            pass
    return _DEFAULT_TPU_VMEM_BYTES


def _build_step_candidate_options(
    *,
    tpu_chip: Optional[str] = None,
    jax: Any = None,
    sc_offload_min_bytes: Optional[int] = None,
    include_optional_tpu_flags: bool = False,
) -> Dict[str, str]:
    opts = dict(_TPU_STEP_COMPILER_OPTIONS)
    sc_bytes = resolve_sparse_core_offload_threshold_bytes(
        tpu_chip=tpu_chip, jax=jax, threshold_bytes=sc_offload_min_bytes
    )
    if sc_bytes is not None and sc_bytes > 0:
        opts[_SC_AR_KEY] = str(sc_bytes)
        opts[_SC_AG_KEY] = str(sc_bytes)
    if include_optional_tpu_flags:
        opts.update(_TPU_STEP_OPTIONAL_COMPILER_OPTIONS)
    return opts


def _probe_tpu_step_options(
    jax: Any,
    *,
    tpu_chip: Optional[str] = None,
    sc_offload_min_bytes: Optional[int] = None,
) -> Dict[str, str]:
    sc_bytes = resolve_sparse_core_offload_threshold_bytes(
        tpu_chip=tpu_chip, jax=jax, threshold_bytes=sc_offload_min_bytes
    )
    key = (sc_bytes, id(jax))
    if (cached := _RESOLVED_TPU_STEP_OPTIONS_CACHE.get(key)) is not None:
        return dict(cached)
    import jax.numpy as jnp

    accepted: Dict[str, str] = {}
    probe_x = jnp.ones((1,), dtype=jnp.float32)
    candidates = _build_step_candidate_options(
        tpu_chip=tpu_chip,
        jax=jax,
        sc_offload_min_bytes=sc_offload_min_bytes,
        include_optional_tpu_flags=True,
    )
    for k, v in candidates.items():
        try:
            jax.jit(lambda a: a + 1.0, compiler_options={k: v})(probe_x).block_until_ready()
            accepted[k] = v
        except Exception:  # noqa: BLE001
            pass
    _RESOLVED_TPU_STEP_OPTIONS_CACHE[key] = accepted
    return dict(accepted)


def get_sampling_compiler_options(platform: str = "tpu") -> Dict[str, str]:
    return dict(_TPU_SAMPLING_COMPILER_OPTIONS) if platform == "tpu" else {}


def get_step_fn_compiler_options(
    platform: str = "tpu",
    extra: Optional[Mapping[str, str]] = None,
    *,
    tpu_chip: Optional[str] = None,
    sc_offload_min_bytes: Optional[int] = None,
    include_optional_tpu_flags: bool = False,
) -> Dict[str, str]:
    if platform != "tpu":
        return {}
    opts = _build_step_candidate_options(
        tpu_chip=tpu_chip,
        sc_offload_min_bytes=sc_offload_min_bytes,
        include_optional_tpu_flags=include_optional_tpu_flags,
    )
    if extra:
        opts.update({str(k): str(v) for k, v in extra.items()})
    return opts


def step_compiler_options_for_backend(
    jax: Any,
    extra: Optional[Mapping[str, str]] = None,
    *,
    tpu_chip: Optional[str] = None,
    sc_offload_min_bytes: Optional[int] = None,
) -> Dict[str, str]:
    if str(jax.default_backend()) != "tpu":
        return {}
    opts = _probe_tpu_step_options(jax, tpu_chip=tpu_chip, sc_offload_min_bytes=sc_offload_min_bytes)
    if extra:
        opts.update({str(k): str(v) for k, v in extra.items()})
    return opts


def step_jit(
    jax: Any,
    extra_compiler_options: Optional[Mapping[str, str]] = None,
    *,
    tpu_chip: Optional[str] = None,
    sc_offload_min_bytes: Optional[int] = None,
    **jit_kwargs: Any,
) -> Any:
    opts = step_compiler_options_for_backend(
        jax, extra=extra_compiler_options, tpu_chip=tpu_chip, sc_offload_min_bytes=sc_offload_min_bytes
    )
    if opts:
        return functools.partial(jax.jit, compiler_options=opts, **jit_kwargs)
    return functools.partial(jax.jit, **jit_kwargs) if jit_kwargs else jax.jit


def aot_dispatch_enabled(cfg_map: Any) -> BoolResolution:
    return resolve_flag(cfg_map, CONFIG_KEY, default=False, env_key=ENV_KEY)


class _StableReplaced(Exception):
    pass


class _ShapeMismatch(Exception):
    pass


class _JaxBridge:
    def __init__(self) -> None:
        self._use_shard_lists = True
        self._ja_mod: Any = None
        self._jc_mod: Any = None
        self._avals: Dict[Tuple[Any, Any], Any] = {}
        self._equiv_sh: set = set()
        self._equiv_refs: List[Tuple[Any, Any]] = []

    def flatten(self, tree: Any) -> Tuple[List[Any], Any]:
        import jax

        return jax.tree_util.tree_flatten(tree)

    def unflatten(self, treedef: Any, leaves: List[Any]) -> Any:
        import jax

        return jax.tree_util.tree_unflatten(treedef, leaves)

    def shape_of(self, arr: Any) -> Tuple[int, ...]:
        return tuple(int(d) for d in arr.shape)

    def spec_of(self, arr: Any) -> Tuple[Any, Any, Any]:
        sh = None if type(arr).__module__ in ("builtins", "numpy") else arr.sharding
        return (self.shape_of(arr), arr.dtype, sh)

    def buffer_of(self, arr: Any) -> Any:
        raw = arr._arrays
        if not self._use_shard_lists and len(raw) > 1:
            return arr
        return raw[0] if len(raw) == 1 else list(raw)

    def wrap_buffer(self, buf: Any, spec: Tuple[Any, Any, Any]) -> Any:
        shape, dtype, sharding = spec
        if sharding is None:
            raise RuntimeError("Output leaf missing sharding spec")
        shard_bufs = list(buf) if type(buf) in (list, tuple) else [buf]
        if self._ja_mod is not False:
            try:
                if self._ja_mod is None:
                    from jax._src import array as _ja, core as _jc

                    self._ja_mod, self._jc_mod = _ja, _jc
                av = self._avals.get((shape, dtype))
                if av is None:
                    av = self._avals.setdefault((shape, dtype), self._jc_mod.ShapedArray(shape, dtype))
                return self._ja_mod.ArrayImpl(av, sharding, shard_bufs, committed=True, _skip_checks=True)
            except Exception:  # noqa: BLE001
                self._ja_mod = False
        import jax

        return jax.make_array_from_single_device_arrays(shape, sharding, shard_bufs)

    def executable_of(self, jitted_fn: Any, full_args: Tuple[Any, ...]) -> Any:
        return self.compile_bundle(jitted_fn, full_args)[0]

    def compile_bundle(
        self, jitted_fn: Any, full_args: Tuple[Any, ...]
    ) -> Tuple[Any, Optional[Tuple[int, ...]], Optional[Tuple[Any, ...]]]:
        compiled = jitted_fn.lower(*full_args).compile()
        py_exe = compiled._executable
        raw_kept = py_exe._kept_var_idx
        sh_all = tuple(compiled._input_shardings_flat())
        if raw_kept is not None:
            kept_idx: Optional[Tuple[int, ...]] = tuple(sorted(int(i) for i in raw_kept))
        elif any(s is None for s in sh_all):
            kept_idx = tuple(i for i, s in enumerate(sh_all) if s is not None)
        else:
            kept_idx = None
        if kept_idx is not None and all(i < len(sh_all) for i in kept_idx):
            kept_sh: Optional[Tuple[Any, ...]] = tuple(sh_all[i] for i in kept_idx)
        else:
            kept_sh = sh_all
        exe = compiled.runtime_executable()
        doc = exe.execute_sharded.__doc__ or ""
        mod = type(exe).__module__ or ""
        self._use_shard_lists = not (
            "jaxlib._jax" in mod or ("collections.abc.Sequence[Array]" in doc and "Array |" not in doc)
        )
        return exe, kept_idx, kept_sh

    def ensure_sharding(self, arr: Any, sharding: Any) -> Any:
        if sharding is None:
            return arr
        if type(arr).__module__ in ("builtins", "numpy"):
            import jax
            from . import spmd_mesh

            return spmd_mesh.put_host_array_to_global_sharding(jax, arr, arr.shape, sharding)
        cur_sh = arr.sharding
        if cur_sh is not None:
            key = (id(cur_sh), id(sharding), int(arr.ndim))
            if cur_sh == sharding or key in self._equiv_sh:
                return arr
            if cur_sh.is_equivalent_to(sharding, arr.ndim):
                if len(self._equiv_sh) < 256:
                    self._equiv_sh.add(key)
                    self._equiv_refs.append((cur_sh, sharding))
                return arr
        import jax

        return jax.device_put(arr, sharding)


class AotDispatchPlan:
    def __init__(self, key: Any) -> None:
        self.key = key
        self.state = _ST_ACTIVE
        self.executable: Any = None
        self.stable_buffers: Tuple[Any, ...] = ()
        self._stable_ref: Any = None
        self._stable_id = -1
        self.out_treedef: Any = None
        self.out_specs: Tuple[Any, ...] = ()
        self._head_shapes: Tuple[Any, ...] = ()
        self._tail_shapes: Tuple[Any, ...] = ()
        self.n_head = 0
        self.n_stable = 0
        self.n_tail = 0
        self.jit_calls = 0
        self.aot_calls = 0
        self.shape_misses = 0
        self._kept_idx: Optional[Tuple[int, ...]] = None
        self._kept_shardings: Optional[Tuple[Any, ...]] = None
        self._stable_buf_map: Dict[int, Any] = {}
        self._buf_template: List[Any] = []
        self._dyn_slots: List[Tuple[int, bool, int, Any]] = []
        self.jit_ms_total = 0.0
        self.aot_ms_total = 0.0
        self.capture_ms = 0.0
        self.capture_error: Optional[str] = None

    def capture(
        self,
        bridge: Any,
        jitted_fn: Any,
        head: Tuple[Any, ...],
        stable: Any,
        tail: Tuple[Any, ...],
        outs: Any,
    ) -> None:
        full_args = tuple(head) + (stable,) + tuple(tail)
        head_l, _ = bridge.flatten(tuple(head))
        stable_l, _ = bridge.flatten(stable)
        tail_l, _ = bridge.flatten(tuple(tail))
        out_l, self.out_treedef = bridge.flatten(outs)
        is_jax_bridge = _JaxBridge in type(bridge).__mro__
        t0 = time.perf_counter()
        if is_jax_bridge:
            self.executable, kept_idx, kept_sh = bridge.compile_bundle(jitted_fn, full_args)
        else:
            self.executable, kept_idx, kept_sh = bridge.executable_of(jitted_fn, full_args), None, None
        self.capture_ms = (time.perf_counter() - t0) * 1e3
        self.n_head, self.n_stable, self.n_tail = len(head_l), len(stable_l), len(tail_l)
        self._kept_idx, self._kept_shardings = kept_idx, kept_sh
        if kept_idx is None:
            self.stable_buffers = tuple(bridge.buffer_of(l) for l in stable_l)
            self._stable_buf_map = {}
            self._buf_template = []
            self._dyn_slots = []
        else:
            s_end = self.n_head + self.n_stable
            buf_map: Dict[int, Any] = {}
            tpl: List[Any] = [None] * len(kept_idx)
            dyn: List[Tuple[int, bool, int, Any]] = []
            for pos, gi in enumerate(kept_idx):
                sh = kept_sh[pos] if kept_sh is not None and pos < len(kept_sh) else None
                if self.n_head <= gi < s_end:
                    leaf = stable_l[gi - self.n_head]
                    if is_jax_bridge and sh is not None:
                        leaf = bridge.ensure_sharding(leaf, sh)
                    buf = bridge.buffer_of(leaf)
                    tpl[pos] = buf
                    buf_map[gi] = buf
                else:
                    dyn.append((pos, gi < self.n_head, gi if gi < self.n_head else gi - s_end, sh))
            self._stable_buf_map = buf_map
            self.stable_buffers = tuple(buf_map.values())
            self._buf_template = tpl
            self._dyn_slots = dyn
        self._stable_ref = stable
        self._stable_id = id(stable)
        self.out_specs = tuple(bridge.spec_of(l) for l in out_l)
        self._head_shapes = tuple(bridge.shape_of(l) for l in head_l)
        self._tail_shapes = tuple(bridge.shape_of(l) for l in tail_l)

    def dispatch(
        self, bridge: Any, head: Tuple[Any, ...], stable: Any, tail: Tuple[Any, ...]
    ) -> Any:
        if id(stable) != self._stable_id:
            raise _StableReplaced("Stable weight pytree identity changed")
        head_l, _ = bridge.flatten(tuple(head))
        tail_l, _ = bridge.flatten(tuple(tail))
        sh_fn = bridge.shape_of
        buf_fn = bridge.buffer_of
        if (
            len(head_l) != self.n_head
            or len(tail_l) != self.n_tail
            or tuple(sh_fn(l) for l in head_l) != self._head_shapes
            or tuple(sh_fn(l) for l in tail_l) != self._tail_shapes
        ):
            raise _ShapeMismatch(f"Dynamic shapes mismatch captured {self._head_shapes}/{self._tail_shapes}")
        if self._kept_idx is None:
            bufs = [buf_fn(l) for l in head_l] + list(self.stable_buffers) + [buf_fn(l) for l in tail_l]
        else:
            is_jax_bridge = _JaxBridge in type(bridge).__mro__
            bufs = self._buf_template.copy()
            for pos, is_h, idx, sh in self._dyn_slots:
                leaf = head_l[idx] if is_h else tail_l[idx]
                if is_jax_bridge and sh is not None:
                    leaf = bridge.ensure_sharding(leaf, sh)
                bufs[pos] = buf_fn(leaf)
        out_bufs = self.executable.execute_sharded(bufs)
        if type(out_bufs) not in (list, tuple):
            out_bufs = [
                (lf[0] if len(lf) == 1 else list(lf))
                for lf in out_bufs.disassemble_into_single_device_arrays()
            ]
        if len(out_bufs) != len(self.out_specs):
            raise RuntimeError(f"aot dispatch key={self.key} output count {len(out_bufs)} != {len(self.out_specs)}")
        return bridge.unflatten(
            self.out_treedef, [bridge.wrap_buffer(b, s) for b, s in zip(out_bufs, self.out_specs)]
        )


class AotDispatcher:
    def __init__(self, bridge: Any = None) -> None:
        self._bridge = bridge
        self._plans: Dict[Any, AotDispatchPlan] = {}
        self.capture_failures = 0
        self._warned: set = set()

    def call(
        self,
        key: Any,
        jitted_fn: Callable[..., Any],
        head: Tuple[Any, ...],
        stable: Any,
        tail: Tuple[Any, ...],
    ) -> Any:
        if (plan := self._plans.get(key)) is None:
            return self._first_call(key, jitted_fn, head, stable, tail)
        if plan.state != _ST_ACTIVE:
            return self._plain(plan, jitted_fn, head, stable, tail)
        t0 = time.perf_counter()
        try:
            outs = plan.dispatch(self._resolve_bridge(), head, stable, tail)
        except _StableReplaced as exc:
            plan.state = _ST_FALLBACK
            self._warn_once(f"key={key} permanent fallback to plain jit: {exc}")
            return self._plain(plan, jitted_fn, head, stable, tail)
        except _ShapeMismatch as exc:
            plan.shape_misses += 1
            self._warn_once(f"key={key} fallback to plain jit: {exc}")
            return self._plain(plan, jitted_fn, head, stable, tail)
        plan.aot_calls += 1
        plan.aot_ms_total += (time.perf_counter() - t0) * 1e3
        return outs

    def stats(self) -> Dict[str, Any]:
        plans = {
            str(k): {
                "state": p.state,
                "jit_calls": p.jit_calls,
                "aot_calls": p.aot_calls,
                "shape_misses": p.shape_misses,
                "capture_ms": round(p.capture_ms, 3),
                "jit_dispatch_ms_avg": round(p.jit_ms_total / p.jit_calls, 3) if p.jit_calls else None,
                "aot_dispatch_ms_avg": round(p.aot_ms_total / p.aot_calls, 3) if p.aot_calls else None,
                "args": {"head": p.n_head, "stable": p.n_stable, "tail": p.n_tail},
                **({"capture_error": p.capture_error} if p.capture_error is not None else {}),
            }
            for k, p in self._plans.items()
        }
        return {
            "enabled": True,
            "plans": plans,
            "capture_failures": self.capture_failures,
            "jit_calls": sum(p.jit_calls for p in self._plans.values()),
            "aot_calls": sum(p.aot_calls for p in self._plans.values()),
        }

    def _resolve_bridge(self) -> Any:
        if self._bridge is None:
            self._bridge = _JaxBridge()
        return self._bridge

    def _first_call(
        self,
        key: Any,
        jitted_fn: Any,
        head: Tuple[Any, ...],
        stable: Any,
        tail: Tuple[Any, ...],
    ) -> Any:
        plan = AotDispatchPlan(key)
        self._plans[key] = plan
        outs = self._plain(plan, jitted_fn, head, stable, tail)
        try:
            plan.capture(self._resolve_bridge(), jitted_fn, head, stable, tail, outs)
        except Exception as exc:  # noqa: BLE001
            plan.state = _ST_FALLBACK
            plan.capture_error = f"{type(exc).__name__}: {exc}"
            self.capture_failures += 1
            self._warn_once(f"key={key} capture failed, permanent fallback: {plan.capture_error}")
        return outs

    def _plain(
        self,
        plan: AotDispatchPlan,
        jitted_fn: Any,
        head: Tuple[Any, ...],
        stable: Any,
        tail: Tuple[Any, ...],
    ) -> Any:
        t0 = time.perf_counter()
        outs = jitted_fn(*head, stable, *tail)
        plan.jit_calls += 1
        plan.jit_ms_total += (time.perf_counter() - t0) * 1e3
        return outs

    def _warn_once(self, msg: str) -> None:
        if msg not in self._warned:
            self._warned.add(msg)
            print(f"[aot_dispatch] {msg}", flush=True)


def _parse_workers(raw: Any, key: str) -> int:
    if type(raw) is bool:
        raise ValueError(f"{key}={raw!r}: must be int >= 0")
    try:
        n = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{key}={raw!r}: must be int >= 0") from None
    if n < 0 or (type(raw) is float and raw != n):
        raise ValueError(f"{key}={raw!r}: must be int >= 0")
    return n


def precompile_workers_from(cfg_map: Any = None) -> int:
    if (raw_env := os.environ.get(PRECOMPILE_WORKERS_ENV)):
        return _parse_workers(raw_env, f"env {PRECOMPILE_WORKERS_ENV}")
    raw = None if cfg_map is None else cfg_map.get(PRECOMPILE_WORKERS_CONFIG_KEY)
    return 0 if raw is None else _parse_workers(raw, PRECOMPILE_WORKERS_CONFIG_KEY)


def precompile_workers_of(holder: Any) -> int:
    return 0 if holder is None else int(holder.precompile_workers or 0)


def precompile_bucket_ladder(
    entries: List[Tuple[Any, Any, Tuple[Any, ...]]],
    *,
    workers: int,
    label: str,
    timer: Any = None,
) -> Optional[List[Tuple[Any, Any]]]:
    if workers <= 0 or not entries:
        return None
    t0 = time.perf_counter()
    lowered: List[Tuple[Any, Any]] = []
    for key, fn, args in entries:
        try:
            lowered.append((key, fn.lower(*args)))
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"[{label}] key={key} precompile lower failed: {type(exc).__name__}: {exc}"
            ) from exc
    t1 = time.perf_counter()
    prev_stack = threading.stack_size()
    secs: Dict[Any, float] = {}
    kept: List[Any] = [None] * len(lowered)

    def _compile(lo: Any) -> Tuple[float, Any]:
        ts = time.perf_counter()
        return time.perf_counter() - ts, lo.compile()

    try:
        threading.stack_size(_PRECOMPILE_STACK_BYTES)
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rtp-tpu-precompile") as pool:
            futs = {pool.submit(_compile, lo): (idx, key, lo) for idx, (key, lo) in enumerate(lowered)}
            for fut in as_completed(futs):
                idx, key, lo = futs[fut]
                try:
                    secs[key], compiled = fut.result()
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(
                        f"[{label}] key={key} parallel compile failed: {type(exc).__name__}: {exc}"
                    ) from exc
                kept[idx] = (lo, compiled)
    finally:
        threading.stack_size(prev_stack)
    t2 = time.perf_counter()
    if timer is not None:
        timer.mark("lower", t1 - t0)
        timer.mark("compile", t2 - t1)
    for key, _lo in lowered:
        print(f"[{label}] key={key} precompile in {secs[key]:.1f}s", flush=True)
    print(
        f"[{label}] precompile {len(lowered)} keys: lower {t1 - t0:.1f}s + compile {t2 - t1:.1f}s (workers={workers})",
        flush=True,
    )
    return kept
