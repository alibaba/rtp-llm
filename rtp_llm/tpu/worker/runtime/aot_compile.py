# -*- coding: utf-8 -*-
"""Unified AOT execute_sharded dispatch, parallel precompile pool, and TPU XLA compiler options."""

from __future__ import annotations

import functools
import importlib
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
    "default_precompile_workers",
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
    if (cached := (_RESOLVED_TPU_STEP_OPTIONS_CACHE[key] if key in _RESOLVED_TPU_STEP_OPTIONS_CACHE else None)) is not None:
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
                av = self._avals[(shape, dtype)] if (shape, dtype) in self._avals else None
                if av is None:
                    av = self._avals.setdefault((shape, dtype), self._jc_mod.ShapedArray(shape, dtype))
                return self._ja_mod.ArrayImpl(av, sharding, shard_bufs, committed=True, _skip_checks=True)
            except Exception:  # noqa: BLE001
                self._ja_mod = False
        import jax

        return jax.make_array_from_single_device_arrays(shape, sharding, shard_bufs)

    def executable_of(self, jitted_fn: Any, full_args: Tuple[Any, ...]) -> Any:
        return self.compile_bundle(jitted_fn, full_args)[0]

    def bundle_from_compiled(
        self, compiled: Any
    ) -> Tuple[Any, Optional[Tuple[int, ...]], Optional[Tuple[Any, ...]], Any, Tuple[Tuple[Any, Any, Any], ...]]:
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
        out_avals = py_exe.out_avals
        out_shs = py_exe._out_shardings
        out_specs = tuple(
            (tuple(int(d) for d in av.shape), av.dtype, osh)
            for av, osh in zip(out_avals, out_shs)
        )
        return exe, kept_idx, kept_sh, compiled.out_tree, out_specs

    def compile_bundle(
        self, jitted_fn: Any, full_args: Tuple[Any, ...]
    ) -> Tuple[Any, Optional[Tuple[int, ...]], Optional[Tuple[Any, ...]]]:
        compiled = jitted_fn.lower(*full_args).compile()
        exe, kept_idx, kept_sh, _, _ = self.bundle_from_compiled(compiled)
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

    def _populate_bindings(
        self,
        bridge: Any,
        head_l: Sequence[Any],
        stable_l: Sequence[Any],
        tail_l: Sequence[Any],
        kept_idx: Optional[Tuple[int, ...]],
        kept_sh: Optional[Tuple[Any, ...]],
        is_jax_bridge: bool,
        stable: Any,
    ) -> None:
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
        self._head_shapes = tuple(bridge.shape_of(l) for l in head_l)
        self._tail_shapes = tuple(bridge.shape_of(l) for l in tail_l)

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
        self.out_specs = tuple(bridge.spec_of(l) for l in out_l)
        self._populate_bindings(bridge, head_l, stable_l, tail_l, kept_idx, kept_sh, is_jax_bridge, stable)

    def capture_from_compiled(
        self,
        bridge: Any,
        compiled: Any,
        head: Tuple[Any, ...],
        stable: Any,
        tail: Tuple[Any, ...],
        *,
        capture_ms: float = 0.0,
    ) -> None:
        head_l, _ = bridge.flatten(tuple(head))
        stable_l, _ = bridge.flatten(stable)
        tail_l, _ = bridge.flatten(tuple(tail))
        is_jax_bridge = _JaxBridge in type(bridge).__mro__
        t0 = time.perf_counter()
        if is_jax_bridge or "bundle_from_compiled" in dir(bridge):
            self.executable, kept_idx, kept_sh, self.out_treedef, self.out_specs = bridge.bundle_from_compiled(compiled)
        else:
            self.executable = compiled.runtime_executable()
            kept_idx, kept_sh = None, None
            self.out_treedef = compiled.out_tree
            if "out_specs" in dir(compiled):
                self.out_specs = tuple(compiled.out_specs)
            else:
                out_l, _ = bridge.flatten(compiled.out_info)
                self.out_specs = tuple(bridge.spec_of(l) for l in out_l)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        self.capture_ms = float(capture_ms) if capture_ms > 0.0 else elapsed_ms
        self._populate_bindings(bridge, head_l, stable_l, tail_l, kept_idx, kept_sh, is_jax_bridge, stable)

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
        if (plan := (self._plans[key] if key in self._plans else None)) is None:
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

    def has_plan(self, key: Any) -> bool:
        return key in self._plans

    def has_active_plan(self, key: Any) -> bool:
        return (plan := (self._plans[key] if key in self._plans else None)) is not None and plan.state == _ST_ACTIVE

    def register_compiled(
        self,
        key: Any,
        compiled: Any,
        head: Tuple[Any, ...],
        stable: Any,
        tail: Tuple[Any, ...],
        *,
        capture_ms: float = 0.0,
    ) -> AotDispatchPlan:
        if (
            (existing := (self._plans[key] if key in self._plans else None)) is not None
            and existing.state == _ST_ACTIVE
            and existing._stable_id == id(stable)
        ):
            return existing
        plan = AotDispatchPlan(key)
        self._plans[key] = plan
        try:
            plan.capture_from_compiled(
                self._resolve_bridge(), compiled, head, stable, tail, capture_ms=capture_ms
            )
        except Exception as exc:  # noqa: BLE001
            plan.state = _ST_FALLBACK
            plan.capture_error = f"{type(exc).__name__}: {exc}"
            self.capture_failures += 1
            self._warn_once(f"key={key} capture_from_compiled failed, permanent fallback: {plan.capture_error}")
        return plan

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


def default_precompile_workers() -> int:
    return min(16, max(4, (os.cpu_count() or 8) // 4))


def precompile_workers_from(cfg_map: Any = None) -> int:
    if (raw_env := (os.environ[PRECOMPILE_WORKERS_ENV] if PRECOMPILE_WORKERS_ENV in os.environ else None)):
        n = _parse_workers(raw_env, f"env {PRECOMPILE_WORKERS_ENV}")
        return n if n > 0 else default_precompile_workers()
    raw = None if (cfg_map is None or PRECOMPILE_WORKERS_CONFIG_KEY not in cfg_map) else cfg_map[PRECOMPILE_WORKERS_CONFIG_KEY]
    if raw is None:
        return default_precompile_workers()
    n = _parse_workers(raw, PRECOMPILE_WORKERS_CONFIG_KEY)
    return n if n > 0 else default_precompile_workers()


def precompile_workers_of(holder: Any) -> int:
    n = 0 if holder is None else int(holder.precompile_workers or 0)
    return n if n > 0 else default_precompile_workers()


_TPU_WHEEL_TOKAMAX_SUBMODULES: Tuple[str, ...] = (
    "tokamax._src.config",
    "tokamax._src.ops.router_topk.pallas_mosaic_tpu_kernel",
    "tokamax._src.ops.router_topk.reference",
    "tokamax._src.ops.lightning_indexer",
    "tokamax._src.ops.lightning_indexer.kernel",
    "tokamax._src.ops.lightning_indexer.kernel.bref_override",
    "tokamax._src.ops.lightning_indexer.kernel.config",
    "tokamax._src.ops.lightning_indexer.kernel.metadata",
    "tokamax._src.ops.gmm_v2.gmm_v2",
    "tokamax._src.ops.experimental.fused_moe_decode.fused_moe_decode_kernel",
    "tokamax._src.ops.ragged_gather_reduce.pallas_mosaic_tpu_kernel",
    "tokamax._src.ops.ragged_gather_reduce.reference",
    "tokamax._src.ops.causal_conv1d_gated_delta_rule.config",
    "tokamax._src.ops.causal_conv1d_gated_delta_rule.wrapper",
)
_TPU_WHEEL_TPU_INF_SUBMODULES: Tuple[str, ...] = (
    "tpu_inference.kernels.quantized_matmul.kernel",
    "tpu_inference.kernels.quantized_matmul.tuned_block_sizes",
    "tpu_inference.kernels.quantized_matmul.util",
    "tpu_inference.kernels.ragged_paged_attention.v3.kernel",
    "tpu_inference.kernels.ragged_paged_attention.v3.tuned_block_sizes",
    "tpu_inference.kernels.ragged_paged_attention.v3.util",
    "tpu_inference.kernels.ragged_paged_attention.v2.ragged_kv_cache_update",
    "tpu_inference.kernels.megablox.tuned_block_sizes",
    "tpu_inference.kernels.sparse_core.ragged_gather_reduce_v2",
    "tpu_inference.kernels.sparse_core.ragged_gather_reduce_v3",
    "tpu_inference.kernels.sparse_core.core_map_helper",
)
_WHEEL_PREWARM_LOCK = threading.Lock()
_WHEEL_PREWARM_STATE = [False]


def prewarm_tpu_wheel_imports(*, force: bool = False) -> None:
    """Eagerly import lazy ``tokamax`` / ``tpu_inference`` wheel modules on the calling thread."""
    if _WHEEL_PREWARM_STATE[0] and not force:
        return
    with _WHEEL_PREWARM_LOCK:
        if _WHEEL_PREWARM_STATE[0] and not force:
            return
        try:
            importlib.import_module("jax.experimental.pallas.tpu")
        except Exception:  # noqa: BLE001
            pass
        for mod_name in _TPU_WHEEL_TOKAMAX_SUBMODULES:
            try:
                importlib.import_module(mod_name)
            except ImportError:
                pass
        try:
            from rtp_llm.tpu.worker.kernels._whl_loader import ensure_tpu_inference_loaded
            ensure_tpu_inference_loaded()
        except ImportError:
            pass
        else:
            for mod_name in _TPU_WHEEL_TPU_INF_SUBMODULES:
                try:
                    importlib.import_module(mod_name)
                except ImportError:
                    pass
        _WHEEL_PREWARM_STATE[0] = True


def _lower_entries_parallel(
    misses: List[Tuple[int, Any, Any, Tuple[Any, ...]]],
    eff_workers: int,
    label: str,
) -> List[Tuple[int, Any, Any, Tuple[Any, ...], Any]]:
    lowered_items: List[Any] = [None] * len(misses)
    if eff_workers > 1 and len(misses) > 1:
        prewarm_tpu_wheel_imports()
        prev_stack = threading.stack_size()
        try:
            threading.stack_size(_PRECOMPILE_STACK_BYTES)
            with ThreadPoolExecutor(
                max_workers=min(eff_workers, len(misses)),
                thread_name_prefix="rtp-tpu-lower",
            ) as pool:
                futs = {
                    pool.submit(fn.lower, *args): pos
                    for pos, (_idx, _key, fn, args) in enumerate(misses)
                }
                for fut in as_completed(futs):
                    pos = futs[fut]
                    idx, key, fn, args = misses[pos]
                    lowered_items[pos] = (idx, key, fn, args, fut.result())
            return lowered_items
        except Exception as exc:  # noqa: BLE001
            print(
                f"[{label}] parallel lower fallback to serial: {type(exc).__name__}: {exc}",
                flush=True,
            )
        finally:
            threading.stack_size(prev_stack)
    for pos, item in enumerate(misses):
        if lowered_items[pos] is not None:
            continue
        idx, key, fn, args = item
        try:
            lowered_items[pos] = (idx, key, fn, args, fn.lower(*args))
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"[{label}] key={key} precompile lower failed: {type(exc).__name__}: {exc}"
            ) from exc
    return lowered_items


def precompile_bucket_ladder(
    entries: List[Tuple[Any, Any, Tuple[Any, ...]]],
    *,
    workers: int = 0,
    label: str,
    timer: Any = None,
    use_exec_disk_cache: bool = True,
    exec_cache: Any = None,
) -> Optional[List[Tuple[Any, Any]]]:
    if not entries:
        return None
    eff_workers = int(workers) if int(workers) > 0 else default_precompile_workers()
    cache = exec_cache
    if cache is None and use_exec_disk_cache:
        from . import exec_disk_cache

        cache = exec_disk_cache.get_default_cache()
    cache_active = bool(use_exec_disk_cache and cache is not None and cache.enabled)
    t0 = time.perf_counter()
    secs: Dict[Any, float] = {}
    kept: List[Any] = [None] * len(entries)
    misses: List[Tuple[int, Any, Any, Tuple[Any, ...]]] = []
    disk_hits = 0

    if cache_active:
        def _probe_cache(item: Tuple[int, Any, Any, Tuple[Any, ...]]) -> Tuple[float, Optional[Any]]:
            ts = time.perf_counter()
            comp = cache.load(item[1], item[2], item[3])
            return time.perf_counter() - ts, comp

        if eff_workers > 1 and len(entries) > 1:
            with ThreadPoolExecutor(
                max_workers=min(eff_workers, len(entries)),
                thread_name_prefix="rtp-tpu-exec-load",
            ) as pool:
                futs = {
                    pool.submit(_probe_cache, (idx, key, fn, args)): (idx, key, fn, args)
                    for idx, (key, fn, args) in enumerate(entries)
                }
                for fut in as_completed(futs):
                    idx, key, fn, args = futs[fut]
                    dt_l, comp = fut.result()
                    if comp is not None:
                        kept[idx] = (None, comp)
                        secs[key] = dt_l
                        disk_hits += 1
                    else:
                        misses.append((idx, key, fn, args))
        else:
            for idx, (key, fn, args) in enumerate(entries):
                dt_l, comp = _probe_cache((idx, key, fn, args))
                if comp is not None:
                    kept[idx] = (None, comp)
                    secs[key] = dt_l
                    disk_hits += 1
                else:
                    misses.append((idx, key, fn, args))
    else:
        misses = [(idx, key, fn, args) for idx, (key, fn, args) in enumerate(entries)]

    t_low0 = time.perf_counter()
    lowered = _lower_entries_parallel(misses, eff_workers, label) if misses else []
    t1 = time.perf_counter()

    if lowered:
        prev_stack = threading.stack_size()

        def _compile(key: Any, fn: Any, args: Tuple[Any, ...], lo: Any) -> Tuple[float, Any]:
            ts = time.perf_counter()
            comp = lo.compile()
            if cache_active:
                cache.save(key, fn, args, comp)
            return time.perf_counter() - ts, comp

        try:
            threading.stack_size(_PRECOMPILE_STACK_BYTES)
            with ThreadPoolExecutor(
                max_workers=min(eff_workers, len(lowered)),
                thread_name_prefix="rtp-tpu-precompile",
            ) as pool:
                futs = {
                    pool.submit(_compile, key, fn, args, lo): (idx, key, lo)
                    for idx, key, fn, args, lo in lowered
                }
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
        timer.mark("lower", t1 - t_low0)
        timer.mark("compile", t2 - t1)
    for key, _fn, _args in entries:
        print(f"[{label}] key={key} precompile in {secs[key]:.1f}s", flush=True)
    print(
        f"[{label}] precompile {len(entries)} keys: disk_hits={disk_hits} misses={len(misses)} "
        f"lower {t1 - t_low0:.1f}s + compile {t2 - t1:.1f}s (total {t2 - t0:.1f}s, workers={eff_workers})",
        flush=True,
    )
    return kept
