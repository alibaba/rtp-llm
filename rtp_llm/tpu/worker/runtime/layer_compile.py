# -*- coding: utf-8 -*-
"""Per-layer and hybrid-ratio-cycle compilation planner and zero-sync multi-launch executor."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from . import aot_compile, compile_cache

__all__ = [
    "CompiledLayerExecutor",
    "LayerGroupSpec",
    "MacroSegment",
    "detect_superblock",
    "plan_layer_groups",
    "plan_periodic_segments",
    "unique_group_sigs",
]


@dataclass(frozen=True)
class MacroSegment:
    """Static execution segment: either unrolled layer indices or a periodic loop."""
    kind: str
    indices: Tuple[int, ...] = ()
    start: int = 0
    period: int = 0
    cycles: int = 0
    pattern: Tuple[Any, ...] = ()


def detect_superblock(kinds: Sequence[Any]) -> Tuple[int, Tuple[Any, ...]]:
    """Find smallest repeating period ``p`` dividing ``len(kinds)``, returning ``(p, pattern)``."""
    n, tup = len(kinds), tuple(kinds)
    for p in range(1, n + 1):
        if n % p == 0 and tup == tup[:p] * (n // p):
            return p, tup[:p]
    return n, tup


def _best_periodic_span(
    sig: Tuple[Any, ...],
    lo: int,
    hi: int,
    candidate_periods: Tuple[int, ...],
    min_cover: int,
) -> Tuple[int, int, int]:
    best, span = (-1, 0, 0, 0, 0), hi - lo
    if span < min_cover:
        return lo, 0, 0
    for p_rank, period in enumerate(candidate_periods):
        if period * 2 > span:
            continue
        for s in range(lo, hi - 2 * period + 1):
            pat, c = sig[s : s + period], 1
            while s + (c + 1) * period <= hi and sig[s + c * period : s + (c + 1) * period] == pat:
                c += 1
            if c >= 2 and (cand := (c * period, -p_rank, s, period, c))[:2] > best[:2]:
                best = cand
    return (lo, 0, 0) if best[0] < min_cover else (best[2], best[3], best[4])


def _emit_periodic_range(
    sig: Tuple[Any, ...],
    lo: int,
    hi: int,
    out: List[MacroSegment],
    candidate_periods: Tuple[int, ...],
    min_cover: int,
) -> None:
    if lo >= hi:
        return
    start, period, cycles = _best_periodic_span(sig, lo, hi, candidate_periods, min_cover)
    if cycles < 2:
        out.append(MacroSegment(kind="unroll", indices=tuple(range(lo, hi))))
        return
    if start > lo:
        _emit_periodic_range(sig, lo, start, out, candidate_periods, min_cover)
    out.append(MacroSegment(kind="loop", start=start, period=period, cycles=cycles, pattern=sig[start : start + period]))
    if (end := start + cycles * period) < hi:
        _emit_periodic_range(sig, end, hi, out, candidate_periods, min_cover)


def plan_periodic_segments(
    tags: Sequence[Any],
    *,
    candidate_periods: Tuple[int, ...] = (4, 1, 2, 8),
    min_cover: int = 4,
) -> Tuple[MacroSegment, ...]:
    """Partition layer ``tags`` into condition-free unroll and periodic-loop ``MacroSegment``s."""
    if not (sig := tuple(tags)):
        return ()
    out: List[MacroSegment] = []
    _emit_periodic_range(sig, 0, len(sig), out, candidate_periods, int(min_cover))
    return tuple(out)


@dataclass(frozen=True)
class LayerGroupSpec:
    """Single compiled-launch group covering one layer or one repeating hybrid cycle."""
    sig: Tuple[Any, ...]
    layer_indices: Tuple[int, ...]
    period: int
    is_hybrid_cycle: bool


def _emit_single_groups(sigs: Tuple[Any, ...], indices: Sequence[int], out: List[LayerGroupSpec]) -> None:
    for idx in indices:
        out.append(LayerGroupSpec(sig=(sigs[idx],), layer_indices=(int(idx),), period=1, is_hybrid_cycle=False))


def plan_layer_groups(layer_sigs: Sequence[Any], *, max_cycle_period: int = 8) -> Tuple[LayerGroupSpec, ...]:
    """Partition ``layer_sigs`` into per-layer homogeneous groups and repeating hybrid-cycle groups."""
    sigs, n = tuple(layer_sigs), len(layer_sigs)
    if n == 0:
        return ()
    max_p = max(1, int(max_cycle_period))
    min_p, min_pat = detect_superblock(sigs)
    if min_p == 1:
        return tuple(LayerGroupSpec((sigs[i],), (i,), 1, False) for i in range(n))
    if 1 < min_p <= max_p and n >= 2 * min_p and len(set(min_pat)) > 1:
        return tuple(LayerGroupSpec(min_pat, tuple(range(c * min_p, (c + 1) * min_p)), min_p, True) for c in range(n // min_p))
    cand_periods = tuple(range(1, min(max_p, n // 2) + 1)) if n >= 2 else (1,)
    segments = plan_periodic_segments(sigs, candidate_periods=cand_periods, min_cover=2)
    groups: List[LayerGroupSpec] = []
    for seg in segments:
        if seg.kind != "loop" or seg.cycles < 2:
            _emit_single_groups(sigs, seg.indices, groups)
            continue
        p_red, pat_red = detect_superblock(seg.pattern)
        span_end = seg.start + seg.cycles * seg.period
        if p_red == 1 or len(set(pat_red)) <= 1 or p_red > max_p:
            _emit_single_groups(sigs, range(seg.start, span_end), groups)
            continue
        for c in range((span_end - seg.start) // p_red):
            lo = seg.start + c * p_red
            groups.append(LayerGroupSpec(pat_red, tuple(range(lo, lo + p_red)), p_red, True))
    return tuple(groups)


def unique_group_sigs(groups: Sequence[LayerGroupSpec]) -> Tuple[Tuple[Any, ...], ...]:
    """Return order-preserving unique group signatures from ``groups``."""
    seen: Dict[Tuple[Any, ...], None] = {}
    for g in groups:
        seen.setdefault(g.sig, None)
    return tuple(seen.keys())


class CompiledLayerExecutor:
    """Cache and dispatch per-signature layer/hybrid-cycle compiled XLA executables with zero host sync."""

    def __init__(
        self, *, jax: Any = None, aot_dispatcher: Optional[aot_compile.AotDispatcher] = None,
        compile_cache_mgr: Optional[compile_cache.CompileCacheManager] = None,
        extra_compiler_options: Optional[Mapping[str, str]] = None, tpu_chip: Optional[str] = None, label: str = "layer_compile",
    ) -> None:
        self._jax, self.aot, self.compile_cache = jax, aot_dispatcher, compile_cache_mgr
        self._extra_opts = dict(extra_compiler_options) if extra_compiler_options else None
        self._tpu_chip, self.label = tpu_chip, str(label)
        self._jitted: Dict[Any, Any] = {}
        self._compiled: Dict[Any, Any] = {}
        self._donated_keys: Dict[Any, bool] = {}
        self._launch_counts: Dict[Any, int] = {}
        self._compile_secs: Dict[Any, float] = {}

    def _get_jax(self) -> Any:
        if self._jax is None:
            import jax as _jax
            self._jax = _jax
        return self._jax

    def get_or_build(
        self, key: Any, builder_fn: Callable[[], Callable[..., Any]], *,
        donate_argnums: Any = (), out_shardings: Any = None, in_shardings: Any = None, static_argnums: Any = (),
    ) -> Any:
        """Return cached ``step_jit`` executable for ``key``, compiling at most once per unique signature."""
        if (fn := self._jitted.get(key)) is not None:
            return fn
        jm, raw_fn = self._get_jax(), builder_fn()
        jit_kw: Dict[str, Any] = {}
        has_donate = bool(donate_argnums) or donate_argnums == 0
        if has_donate:
            jit_kw["donate_argnums"] = donate_argnums
        if out_shardings is not None:
            jit_kw["out_shardings"] = out_shardings
        if in_shardings is not None:
            jit_kw["in_shardings"] = in_shardings
        if static_argnums:
            jit_kw["static_argnums"] = static_argnums
        wrapped = aot_compile.step_jit(jm, extra_compiler_options=self._extra_opts, tpu_chip=self._tpu_chip, **jit_kw)(raw_fn)
        self._jitted[key], self._donated_keys[key] = wrapped, has_donate
        self._launch_counts.setdefault(key, 0)
        return wrapped

    def compile_key(self, key: Any, jitted_fn: Any, sample_args: Tuple[Any, ...]) -> Any:
        """Lower and compile ``jitted_fn`` once into a cached ``jax.stages.Compiled`` executable."""
        if (comp := self._compiled.get(key)) is not None:
            return comp
        t0 = time.perf_counter()
        snap = self.compile_cache.snapshot() if self.compile_cache is not None else None
        comp = jitted_fn.lower(*sample_args).compile()
        dt = time.perf_counter() - t0
        self._compiled[key], self._compile_secs[key] = comp, dt
        if self.compile_cache is not None:
            self.compile_cache.observe_warmup(str(key), dt, before=snap)
        return comp

    def precompile_unique_groups(
        self, phase: str, groups: Sequence[LayerGroupSpec], bucket_key: Any, *,
        build_group_fn: Callable[[LayerGroupSpec], Callable[..., Any]], sample_args_fn: Callable[[LayerGroupSpec], Tuple[Any, ...]],
        donate_argnums: Any = (), out_shardings: Any = None, in_shardings: Any = None, workers: int = 0,
    ) -> Dict[Any, Any]:
        """Precompile ONLY unique ``(phase, group.sig, bucket_key)`` executables (never per layer)."""
        rep_by_sig: Dict[Tuple[Any, ...], LayerGroupSpec] = {}
        for g in groups:
            rep_by_sig.setdefault(g.sig, g)
        entries, built = [], {}
        for sig, rep in rep_by_sig.items():
            key = (phase, sig, bucket_key)
            jitted = self.get_or_build(key, lambda _r=rep: build_group_fn(_r), donate_argnums=donate_argnums, out_shardings=out_shardings, in_shardings=in_shardings)
            if key in self._compiled:
                built[key] = self._compiled[key]
            else:
                entries.append((key, jitted, tuple(sample_args_fn(rep))))
        if not entries:
            return built
        if int(workers) > 0 and len(entries) > 1:
            t0 = time.perf_counter()
            snap = self.compile_cache.snapshot() if self.compile_cache is not None else None
            kept = aot_compile.precompile_bucket_ladder(entries, workers=int(workers), label=f"{self.label}:{phase}")
            dt = time.perf_counter() - t0
            if kept is not None:
                for (key, _fn, _args), (_lo, comp) in zip(entries, kept):
                    self._compiled[key], self._compile_secs[key], built[key] = comp, dt / max(1, len(entries)), comp
                if self.compile_cache is not None:
                    self.compile_cache.observe_warmup(f"{phase}:{bucket_key}", dt, before=snap)
                return built
        for key, jitted, s_args in entries:
            built[key] = self.compile_key(key, jitted, s_args)
        return built

    def call_executable(
        self, key: Any, args: Tuple[Any, ...], *, aot_head: Optional[Tuple[Any, ...]] = None, aot_stable: Any = (), aot_tail: Optional[Tuple[Any, ...]] = None,
    ) -> Any:
        """Dispatch a cached executable with zero host sync (preferring precompiled AOT binary)."""
        self._launch_counts[key] = self._launch_counts.get(key, 0) + 1
        if (comp := self._compiled.get(key)) is not None:
            return comp(*args)
        jitted = self._jitted[key]
        if self.aot is not None and not self._donated_keys.get(key, False) and aot_head is not None and aot_tail is not None:
            return self.aot.call(key, jitted, aot_head, aot_stable, aot_tail)
        return jitted(*args)

    def run_stage(
        self, key: Any, builder_fn: Callable[[], Callable[..., Any]], args: Tuple[Any, ...], *,
        donate_argnums: Any = (), out_shardings: Any = None, in_shardings: Any = None, static_argnums: Any = (),
    ) -> Any:
        """Build (if unseen) and dispatch a lightweight compiled stage (e.g. embed or final_norm)."""
        self.get_or_build(key, builder_fn, donate_argnums=donate_argnums, out_shardings=out_shardings, in_shardings=in_shardings, static_argnums=static_argnums)
        return self.call_executable(key, args)

    def run_groups(
        self, h: Any, groups: Sequence[LayerGroupSpec], *, phase: str, bucket_key: Any,
        get_group_weights: Callable[[LayerGroupSpec], Any], get_group_state: Callable[[LayerGroupSpec], Any],
        set_group_state: Callable[[LayerGroupSpec, Any], None], build_group_fn: Callable[[LayerGroupSpec], Callable[..., Any]],
        shared_args: Tuple[Any, ...] = (), donate_argnums: Any = (1,), out_shardings: Any = None, in_shardings: Any = None,
        aux_layers: Optional[Sequence[int]] = None,
    ) -> Tuple[Any, Dict[int, Any]]:
        """Launch compiled layer/cycle groups in a tight zero-sync loop with per-group buffer donation."""
        aux_set, aux_out = ({int(i) for i in aux_layers} if aux_layers else set()), {}
        for grp in groups:
            key = (phase, grp.sig, bucket_key)
            self.get_or_build(key, lambda _g=grp: build_group_fn(_g), donate_argnums=donate_argnums, out_shardings=out_shardings, in_shardings=in_shardings)
            res = self.call_executable(key, (h, get_group_state(grp), get_group_weights(grp), *shared_args))
            if type(res) is tuple and len(res) == 3:
                h, new_state, step_h = res
                if aux_set and step_h is not None:
                    for j, lyr in enumerate(grp.layer_indices):
                        if lyr in aux_set:
                            aux_out[lyr] = step_h[j]
            else:
                h, new_state = res
                if aux_set and grp.layer_indices[-1] in aux_set:
                    aux_out[grp.layer_indices[-1]] = h
            set_group_state(grp, new_state)
        return h, aux_out

    def executable_count(self, phase: Optional[str] = None) -> int:
        return len(self._jitted) if phase is None else sum(1 for k in self._jitted if type(k) is tuple and len(k) >= 1 and k[0] == phase)

    def compiled_keys(self) -> List[Any]:
        return list(self._jitted.keys())

    def stats(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "label": self.label, "unique_executables": len(self._jitted), "precompiled_executables": len(self._compiled),
            "total_launches": sum(self._launch_counts.values()),
            "launches_by_key": {str(k): int(v) for k, v in self._launch_counts.items()},
            "compile_secs": {str(k): round(float(v), 3) for k, v in self._compile_secs.items()},
        }
        return {**out, "aot": self.aot.stats()} if self.aot is not None else out
