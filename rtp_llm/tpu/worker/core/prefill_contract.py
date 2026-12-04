# -*- coding: utf-8 -*-
"""Shared zero-recompile prefill contract, bounds spec, and runtime compile guard (lazy JAX)."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Callable, List, Optional, Sequence, Tuple

__all__ = [
    "DEFAULT_PREFILL_Q_BUCKETS", "DEFAULT_P_ALIGN", "DEFAULT_Q_CHUNK", "DEFAULT_S_MAX",
    "PrefillBucketSpec", "PrefillContractSpec", "PrefillWarmupContract", "PrefillWarmupPlan",
    "Q_CHUNK", "RuntimeCompileError", "ZeroRecompileGuard", "ZeroRecompileReport",
    "align_to", "build_prefill_contract_spec", "compute_p_max", "executable_count_of",
]

DEFAULT_PREFILL_Q_BUCKETS: Tuple[int, ...] = (512, 1024, 2048, 4096)
DEFAULT_Q_CHUNK: int = 4096
Q_CHUNK: int = DEFAULT_Q_CHUNK
DEFAULT_S_MAX: int = 8
DEFAULT_P_ALIGN: int = 16


class RuntimeCompileError(RuntimeError):
    """Raised when ZeroRecompileGuard detects runtime XLA compilation or executable growth."""


def align_to(value: int, align: int) -> int:
    v, a = int(value), int(align)
    if a < 1 or v < 0:
        raise ValueError(f"Expected value >= 0 and align >= 1, got value={value!r}, align={align!r}")
    return ((v + a - 1) // a) * a


def compute_p_max(
    max_model_len: int, page_size: int, *, kv_num_blocks: Optional[int] = None,
    align: int = DEFAULT_P_ALIGN, min_blocks_to_cap: int = 128,
) -> int:
    ml, ps, al = int(max_model_len), int(page_size), int(align)
    if ml < 1 or ps < 1 or al < 1:
        raise ValueError(f"Invalid compute_p_max args: max_model_len={ml}, page_size={ps}, align={al}")
    pages = max(1, (ml + ps - 1) // ps)
    if kv_num_blocks is not None and int(kv_num_blocks) >= int(min_blocks_to_cap):
        pages = min(pages, int(kv_num_blocks))
    return max(1, align_to(pages, al))


@dataclass(frozen=True)
class PrefillContractSpec:
    """Static shape & compile-gate invariants shared across all 3 prefill regimes."""

    q_buckets: Tuple[int, ...] = DEFAULT_PREFILL_Q_BUCKETS
    q_chunk: int = DEFAULT_Q_CHUNK
    p_max: int = DEFAULT_P_ALIGN
    s_max: int = DEFAULT_S_MAX
    page_size: int = 128
    cp_size: int = 1
    tp_size: int = 1
    assert_no_runtime_compile: bool = True

    def __post_init__(self) -> None:
        if type(self.q_buckets) is not tuple or not self.q_buckets:
            raise ValueError(f"q_buckets must be non-empty tuple of ints, got {self.q_buckets!r}")
        prev = 0
        for b in self.q_buckets:
            if type(b) is not int or b < 1 or b <= prev:
                raise ValueError(f"q_buckets must be strictly increasing positive ints, got {self.q_buckets!r}")
            prev = b
        if type(self.q_chunk) is not int or self.q_chunk != max(self.q_buckets):
            raise ValueError(f"q_chunk={self.q_chunk!r} must equal max(q_buckets)={max(self.q_buckets)}")
        for name, val in (("p_max", self.p_max), ("s_max", self.s_max), ("page_size", self.page_size), ("cp_size", self.cp_size), ("tp_size", self.tp_size)):
            if type(val) is not int or val < 1:
                raise ValueError(f"{name} must be positive int, got {val!r}")

    @property
    def spmd_align(self) -> int:
        return max(1, int(self.cp_size), int(self.tp_size))

    def pick_bucket(self, t_real: int, *, align: Optional[int] = None) -> int:
        tr = int(t_real)
        if tr < 1:
            raise ValueError(f"t_real must be >= 1, got {t_real!r}")
        div = max(1, int(self.spmd_align if align is None else align))
        for b in self.q_buckets:
            if b >= tr and (b % div) == 0:
                return b
        raise ValueError(f"No bucket in {self.q_buckets} satisfies b >= {tr} and b % {div} == 0")

    def plan_chunks(self, total_tokens: int) -> Tuple[Tuple[int, int], ...]:
        n = int(total_tokens)
        if n < 0:
            raise ValueError(f"total_tokens must be >= 0, got {total_tokens!r}")
        return () if n == 0 else tuple((lo, min(n, lo + self.q_chunk)) for lo in range(0, n, self.q_chunk))

    def validate_step_bounds(self, *, t_pad: int, n_seq: int, p_pages: int) -> None:
        tp, ns, pp = int(t_pad), int(n_seq), int(p_pages)
        if tp not in self.q_buckets:
            raise ValueError(f"t_pad={tp} not in q_buckets={self.q_buckets}")
        if ns < 1 or ns > self.s_max:
            raise ValueError(f"n_seq={ns} out of bounds [1, {self.s_max}]")
        if pp < 1 or pp > self.p_max:
            raise ValueError(f"p_pages={pp} out of bounds [1, {self.p_max}]")


PrefillBucketSpec = PrefillContractSpec


def build_prefill_contract_spec(
    *, q_buckets: Optional[Sequence[int]] = None, max_model_len: int = 4096, page_size: int = 128,
    kv_num_blocks: Optional[int] = None, s_max: int = DEFAULT_S_MAX, cp_size: int = 1, tp_size: int = 1,
    p_align: int = DEFAULT_P_ALIGN, assert_no_runtime_compile: bool = True,
) -> PrefillContractSpec:
    qb = DEFAULT_PREFILL_Q_BUCKETS if q_buckets is None else tuple(int(b) for b in q_buckets)
    if not qb:
        raise ValueError("q_buckets must not be empty")
    p_max = compute_p_max(max_model_len, page_size, kv_num_blocks=kv_num_blocks, align=p_align)
    return PrefillContractSpec(
        q_buckets=qb, q_chunk=max(qb), p_max=p_max, s_max=int(s_max), page_size=int(page_size),
        cp_size=int(cp_size), tp_size=int(tp_size), assert_no_runtime_compile=bool(assert_no_runtime_compile),
    )


@dataclass(frozen=True)
class PrefillWarmupPlan:
    buckets: Tuple[int, ...] = DEFAULT_PREFILL_Q_BUCKETS
    capture_aux_modes: Tuple[bool, ...] = (False,)
    last_only_modes: Tuple[bool, ...] = (False, True)
    has_mm_modes: Tuple[bool, ...] = (False,)
    aot_repeat: int = 1

    def total_variants(self) -> int:
        return len(self.buckets) * len(self.capture_aux_modes) * len(self.last_only_modes) * len(self.has_mm_modes) * max(1, int(self.aot_repeat))


PrefillWarmupContract = PrefillWarmupPlan


@dataclass(frozen=True)
class ZeroRecompileReport:
    label: str
    compile_events: Tuple[str, ...]
    compile_durations: Tuple[Tuple[str, str, float], ...]
    executable_delta: int
    passed: bool
    detail: str


def executable_count_of(layer_exec: Any) -> Optional[int]:
    if layer_exec is None:
        return None
    names = dir(layer_exec)
    for attr in ("executable_count", "unique_executables", "_cache_size"):
        if attr in names:
            val = layer_exec.executable_count if attr == "executable_count" else (layer_exec.unique_executables if attr == "unique_executables" else layer_exec._cache_size)
            return val if type(val) is int else int(val())
    if "stats" in names:
        st = layer_exec.stats if type(layer_exec.stats) is dict else layer_exec.stats()
        if type(st) is dict:
            if "unique_executables" in st:
                return int(st["unique_executables"])
            if "layer_compile" in st and type(st["layer_compile"]) is dict and "unique_executables" in st["layer_compile"]:
                return int(st["layer_compile"]["unique_executables"])
    return None


class ZeroRecompileGuard:
    """Context manager asserting zero JAX compilation events and zero executable growth."""

    def __init__(
        self, jax_mod: Any = None, *, layer_exec: Any = None, count_executables: Optional[Callable[[], int]] = None,
        jit_fns: Sequence[Any] = (), assert_no_runtime_compile: bool = True, strict: Optional[bool] = None,
        label: str = "prefill",
    ) -> None:
        self._jax_mod, self._layer_exec, self._count_executables = jax_mod, layer_exec, count_executables
        self._jit_fns = tuple(jit_fns)
        self._strict = bool(assert_no_runtime_compile if strict is None else strict)
        self._label = str(label)
        self._mon: Any = None
        self._reg_ev = self._reg_dur = self._active = False
        self._owner_tid: int = 0
        self._events: List[str] = []
        self._durations: List[Tuple[str, str, float]] = []
        self._exec_before: Optional[int] = None
        self.report: Optional[ZeroRecompileReport] = None

    def _snapshot_executables(self) -> Optional[int]:
        total, seen = 0, False
        if self._count_executables is not None:
            total, seen = total + int(self._count_executables()), True
        for obj in (self._layer_exec, *self._jit_fns):
            if (cnt := executable_count_of(obj)) is not None:
                total, seen = total + cnt, True
        return total if seen else None

    def _on_event(self, name: str, *_args: Any, **_kwargs: Any) -> None:
        if self._active and threading.get_ident() == self._owner_tid and "compile" in str(name).lower():
            self._events.append(str(name))

    def _on_duration(self, name: str, secs: float, **kwargs: Any) -> None:
        if self._active and threading.get_ident() == self._owner_tid and "compile" in str(name).lower():
            self._durations.append((str(name), str(kwargs["fun_name"]) if "fun_name" in kwargs else "", float(secs)))

    def __enter__(self) -> "ZeroRecompileGuard":
        jm = self._jax_mod
        if jm is None:
            import jax as _jax
            jm = _jax
        self._exec_before = self._snapshot_executables()
        self._owner_tid = threading.get_ident()
        self._events, self._durations, self._reg_ev, self._reg_dur, self._active = [], [], False, False, True
        self._mon = jm.monitoring if (jm is not None and "monitoring" in dir(jm)) else None
        if self._mon is not None:
            mon_names = dir(self._mon)
            if "register_event_listener" in mon_names:
                self._mon.register_event_listener(self._on_event)
                self._reg_ev = True
            if "register_event_duration_secs_listener" in mon_names:
                self._mon.register_event_duration_secs_listener(self._on_duration)
                self._reg_dur = True
        return self

    def __exit__(self, exc_type: Any, _exc_val: Any, _exc_tb: Any) -> bool:
        self._active, mon = False, self._mon
        try:
            if mon is not None and self._reg_ev and "unregister_event_listener" in dir(mon):
                try:
                    mon.unregister_event_listener(self._on_event)
                except (KeyError, ValueError, RuntimeError):
                    pass
        finally:
            if mon is not None and self._reg_dur and "unregister_event_duration_listener" in dir(mon):
                try:
                    mon.unregister_event_duration_listener(self._on_duration)
                except (KeyError, ValueError, RuntimeError):
                    pass
        exec_after = self._snapshot_executables()
        exec_delta = max(0, exec_after - self._exec_before) if (exec_after is not None and self._exec_before is not None) else 0
        ev_t, dur_t = tuple(self._events), tuple(self._durations)
        passed = len(ev_t) == 0 and len(dur_t) == 0 and exec_delta <= 0
        detail = f"label={self._label} passed={passed} events={len(ev_t)} durations={len(dur_t)} exec_delta={exec_delta}"
        if not passed:
            detail = f"{detail} sample_ev={ev_t[:2]} sample_dur={dur_t[:2]}"
        self.report = ZeroRecompileReport(self._label, ev_t, dur_t, exec_delta, passed, detail)
        if exc_type is None and self._strict and not passed:
            raise RuntimeCompileError(detail)
        return False
