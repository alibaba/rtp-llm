# -*- coding: utf-8 -*-
"""Reusable 3-regime zero-recompile prefill verification harness and 8-device CPU-JAX toy runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

from rtp_llm.tpu.worker.core.prefill_contract import (
    DEFAULT_PREFILL_Q_BUCKETS, DEFAULT_S_MAX, PrefillContractSpec,
    RuntimeCompileError, ZeroRecompileGuard, ZeroRecompileReport, build_prefill_contract_spec,
)

__all__ = [
    "ALL_REGIMES", "REGIME_CACHE_REUSE", "REGIME_LONG_CHUNKED", "REGIME_PURE_COLD",
    "RegimeProbeCase", "RegimeRunResult", "ThreeRegimeSummary", "build_standard_three_regime_cases",
    "build_toy_spmd_prefill_runner", "check_output_finite", "run_self_test", "run_three_regime_verification",
]

REGIME_PURE_COLD, REGIME_CACHE_REUSE, REGIME_LONG_CHUNKED = "pure_cold", "cache_reuse", "long_chunked"
ALL_REGIMES = (REGIME_PURE_COLD, REGIME_CACHE_REUSE, REGIME_LONG_CHUNKED)


@dataclass(frozen=True)
class RegimeProbeCase:
    name: str
    regime: str
    seq_lens: Tuple[int, ...]
    q_lens: Tuple[int, ...]
    slot_ids: Tuple[int, ...]
    has_prefix: bool = False
    has_mm: bool = False
    last_only: bool = False


@dataclass(frozen=True)
class RegimeRunResult:
    name: str
    regime: str
    output: Any
    report: ZeroRecompileReport
    passed: bool
    parity_ok: bool = True


@dataclass(frozen=True)
class ThreeRegimeSummary:
    contract: PrefillContractSpec
    results: Tuple[RegimeRunResult, ...]
    regimes_covered: Tuple[str, ...]
    total_compile_events: int
    total_executable_delta: int
    all_passed: bool


def build_standard_three_regime_cases(
    *, q_buckets: Sequence[int] = DEFAULT_PREFILL_Q_BUCKETS, page_size: int = 128,
    s_max: int = DEFAULT_S_MAX, small_t: Optional[int] = None,
    hit_lens: Optional[Sequence[int]] = None, long_tokens: Optional[int] = None,
) -> Tuple[RegimeProbeCase, ...]:
    qb = tuple(int(b) for b in q_buckets)
    ps, sm = max(1, int(page_size)), max(1, int(s_max))
    t0 = max(1, qb[0] - 13) if small_t is None else max(1, int(small_t))
    t1 = max(1, (qb[1] - 13) if len(qb) > 1 else max(1, qb[0] // 2))
    q_hit = max(1, min(qb[0] - 19, qb[0] // 3))
    hits = (0, max(1, ps // 2), 2 * ps + 17) if hit_lens is None else tuple(int(h) for h in hit_lens)
    lt = (max(qb) * 2 + max(1, qb[0] // 3)) if long_tokens is None else max(1, int(long_tokens))
    cases: List[RegimeProbeCase] = [
        RegimeProbeCase("pure_cold_b0", REGIME_PURE_COLD, (0,), (t0,), (0,), has_mm=False, last_only=False),
        RegimeProbeCase("pure_cold_b1", REGIME_PURE_COLD, (0,), (t1,), (1 % sm,), has_mm=True, last_only=True),
    ]
    for idx, h in enumerate(hits):
        cases.append(RegimeProbeCase(
            f"cache_reuse_h{h}", REGIME_CACHE_REUSE, (h,), (q_hit,), ((2 + idx) % sm,),
            has_prefix=True, has_mm=(idx % 2 == 1), last_only=(idx % 2 == 0),
        ))
    cases.append(RegimeProbeCase("long_chunked", REGIME_LONG_CHUNKED, (0,), (lt,), (0,), has_mm=False, last_only=False))
    packed_ns = (1, 2, 4) if sm >= 4 else ((1, 2) if sm >= 2 else (1,))
    for n_seq in packed_ns:
        cases.append(RegimeProbeCase(
            f"packed_n{n_seq}_mm{int(n_seq > 1)}", REGIME_PURE_COLD, tuple(0 for _ in range(n_seq)),
            tuple(max(1, (qb[0] // (n_seq + 1)) + i * 7) for i in range(n_seq)),
            tuple(range(n_seq)), has_mm=(n_seq > 1), last_only=(n_seq % 2 == 1),
        ))
    return tuple(cases)


def check_output_finite(out: Any) -> bool:
    if out is None:
        return False
    if type(out) in (tuple, list):
        return bool(out) and all(check_output_finite(item) for item in out)
    import numpy as np
    arr = np.asarray(out)
    return arr.size > 0 and bool(np.all(np.isfinite(arr)))


def _validate_case_regime(case: RegimeProbeCase, contract: Optional[PrefillContractSpec]) -> None:
    if case.regime not in ALL_REGIMES:
        raise ValueError(f"Unknown regime {case.regime!r} in case {case.name!r}")
    if len(case.seq_lens) != len(case.q_lens) or len(case.seq_lens) != len(case.slot_ids) or not case.q_lens:
        raise ValueError(f"Invalid case lengths in {case.name!r}")
    if case.regime == REGIME_PURE_COLD and (any(int(s) != 0 for s in case.seq_lens) or case.has_prefix):
        raise ValueError(f"pure_cold case {case.name!r} must have all seq_lens==0 and has_prefix=False")
    if case.regime == REGIME_CACHE_REUSE and all(int(s) == 0 for s in case.seq_lens) and not case.has_prefix:
        raise ValueError(f"cache_reuse case {case.name!r} must have seq_len > 0 or has_prefix=True")
    if case.regime == REGIME_LONG_CHUNKED and contract is not None and sum(int(q) for q in case.q_lens) <= contract.q_chunk:
        raise ValueError(f"long_chunked case {case.name!r} must exceed q_chunk={contract.q_chunk}")


def run_three_regime_verification(
    *, step_fn: Callable[[RegimeProbeCase], Any], cases: Sequence[RegimeProbeCase],
    warmup_fn: Optional[Callable[[], Any]] = None, parity_fn: Optional[Callable[[RegimeProbeCase, Any], bool]] = None,
    jax_mod: Any = None, layer_exec: Any = None, count_executables: Optional[Callable[[], int]] = None,
    jit_fns: Sequence[Any] = (), contract: Optional[PrefillContractSpec] = None,
    strict: bool = True, require_all_regimes: bool = True, check_finite: bool = True,
) -> ThreeRegimeSummary:
    if warmup_fn is not None:
        warmup_fn()
    for case in cases:
        _validate_case_regime(case, contract)
    covered = tuple(dict.fromkeys(c.regime for c in cases))
    if require_all_regimes and set(covered) != set(ALL_REGIMES):
        raise ValueError(f"Missing required regimes: covered={covered}, required={ALL_REGIMES}")
    results: List[RegimeRunResult] = []
    tot_ev, tot_delta, all_ok = 0, 0, True
    for case in cases:
        with ZeroRecompileGuard(jax_mod, layer_exec=layer_exec, count_executables=count_executables, jit_fns=jit_fns, strict=strict, label=case.name) as guard:
            out = step_fn(case)
        rep = guard.report
        fin_ok = check_output_finite(out) if check_finite else True
        par_ok = bool(parity_fn(case, out)) if parity_fn is not None else True
        ok = bool(rep is not None and rep.passed and fin_ok and par_ok)
        tot_ev += (len(rep.compile_events) + len(rep.compile_durations)) if rep is not None else 0
        tot_delta += rep.executable_delta if rep is not None else 0
        all_ok = all_ok and ok
        results.append(RegimeRunResult(case.name, case.regime, out, rep, ok, par_ok))
    return ThreeRegimeSummary(contract if contract is not None else PrefillContractSpec(), tuple(results), covered, tot_ev, tot_delta, all_ok)


class _ToySpmRunner:
    def __init__(self, jax_mod: Any, jnp: Any, devs: Sequence[Any], spec: PrefillContractSpec, hidden_dim: int, force_branch_bug: bool) -> None:
        import numpy as np
        from jax.sharding import NamedSharding, PartitionSpec as P
        from rtp_llm.tpu.worker.runtime import spmd_mesh
        self._jax, self._jnp, self._np, self._spec = jax_mod, jnp, np, spec
        self._hdim, self._bug, self._cp = int(hidden_dim), bool(force_branch_bug), len(devs)
        self._mesh = spmd_mesh.build_stage_mesh(list(devs), (self._cp,), ("cp",), ring_order=False)
        self._repl_sh = NamedSharding(self._mesh, P())
        self._total_pages = spec.s_max * spec.p_max
        self._kv_pages = jax_mod.device_put(np.zeros((self._total_pages, spec.page_size, self._hdim), dtype=np.float32), self._repl_sh)
        self._state_slots = jax_mod.device_put(np.zeros((spec.s_max, self._hdim), dtype=np.float32), self._repl_sh)

        def _local_step(kv_p, st_s, toks_loc, mm_loc, mask_loc, seq_loc, pos_loc, slots, prevs, ptbl, lt_idx):
            x_loc = jnp.sin(toks_loc[:, None].astype(jnp.float32) * 0.1 + jnp.arange(self._hdim, dtype=jnp.float32)[None, :] * 0.05)
            x_loc = jnp.where(((seq_loc >= 0) & (seq_loc < spec.s_max))[:, None], jnp.where(mask_loc[:, None], x_loc + mm_loc, x_loc), 0.0)
            x_all = jax_mod.lax.all_gather(x_loc, "cp", axis=0, tiled=True)
            seq_all, pos_all = jax_mod.lax.all_gather(seq_loc, "cp", axis=0, tiled=True), jax_mod.lax.all_gather(pos_loc, "cp", axis=0, tiled=True)
            valid_all = (seq_all >= 0) & (seq_all < spec.s_max)
            pg_idx = jnp.where(valid_all, ptbl[jnp.clip(seq_all, 0, spec.s_max - 1), jnp.clip(pos_all // spec.page_size, 0, spec.p_max - 1)], self._total_pages)
            flat_idx = jnp.where(valid_all, pg_idx * spec.page_size + (pos_all % spec.page_size), self._total_pages * spec.page_size)
            kv_next = kv_p.reshape((self._total_pages * spec.page_size, self._hdim)).at[flat_idx].set(x_all, mode="drop").reshape((self._total_pages, spec.page_size, self._hdim))
            one_hot = (seq_all[:, None] == jnp.arange(spec.s_max, dtype=jnp.int32)[None, :]).astype(jnp.float32)
            seq_x = one_hot[:, :, None] * x_all[:, None, :]
            cum_incl = jnp.cumsum(seq_x, axis=0)
            init_st = jnp.where((prevs > 0)[:, None], st_s[jnp.clip(slots, 0, spec.s_max - 1)], 0.0)
            out_all = jnp.where(valid_all[:, None], x_all + 0.05 * (jnp.einsum("ts,sh->th", one_hot, init_st) + jnp.einsum("ts,tsh->th", one_hot, cum_incl - seq_x)), 0.0)
            st_next = st_s.at[slots].set(init_st + cum_incl[-1], mode="drop")
            t_loc = toks_loc.shape[0]
            out_loc = jax_mod.lax.dynamic_slice_in_dim(out_all, jax_mod.lax.axis_index("cp") * t_loc, t_loc, axis=0)
            return kv_next, st_next, out_loc, out_all[jnp.clip(lt_idx, 0, out_all.shape[0] - 1)]

        sh_step = spmd_mesh.shard_map_compat(
            jax_mod, _local_step, mesh=self._mesh,
            in_specs=(P(), P(), P("cp"), P("cp"), P("cp"), P("cp"), P("cp"), P(), P(), P(), P()), out_specs=(P(), P(), P("cp"), P()),
        )
        if self._bug:
            def _bug_fn(kv_p, st_s, toks, mm, mask, seq, pos, slots, prevs, ptbl, lt_idx, branch_flag):
                kv_n, st_n, out_l, last_o = sh_step(kv_p, st_s, toks, mm, mask, seq, pos, slots, prevs, ptbl, lt_idx)
                return (kv_n, st_n, out_l * 1.0, last_o) if branch_flag else (kv_n, st_n, out_l, last_o)
            self._jit_step = jax_mod.jit(_bug_fn, donate_argnums=(0, 1), static_argnums=(11,))
        else:
            self._jit_step = jax_mod.jit(sh_step, donate_argnums=(0, 1))

    def executable_count(self) -> int:
        return int(self._jit_step._cache_size())

    def _tok_embed(self, tok_id: int, pos: int, has_mm: bool) -> Any:
        np = self._np
        x = np.sin(np.float32(tok_id) * 0.1 + np.arange(self._hdim, dtype=np.float32) * 0.05)
        return x + np.float32(0.25 * np.cos(pos)) if (has_mm and (pos % 11) == 0) else x

    def _run_chunk(self, toks: Any, mm: Any, mask: Any, seq: Any, pos: Any, slots: Any, prevs: Any, ptbl: Any, lt_idx: Any, branch_flag: bool) -> Tuple[Any, Any]:
        args = (self._kv_pages, self._state_slots, toks, mm, mask, seq, pos, slots, prevs, ptbl, lt_idx)
        self._kv_pages, self._state_slots, out_pad, last_out = self._jit_step(*args, branch_flag) if self._bug else self._jit_step(*args)
        return self._np.asarray(out_pad), self._np.asarray(last_out)

    def warmup(self) -> None:
        np, sm, pm = self._np, self._spec.s_max, self._spec.p_max
        ptbl = np.arange(self._total_pages, dtype=np.int32).reshape((sm, pm))
        slots, prevs, lt_idx = np.full((sm,), sm, dtype=np.int32), np.zeros((sm,), dtype=np.int32), np.zeros((sm,), dtype=np.int32)
        for b in self._spec.q_buckets:
            self._run_chunk(np.zeros((b,), dtype=np.int32), np.zeros((b, self._hdim), dtype=np.float32), np.zeros((b,), dtype=bool), np.full((b,), -1, dtype=np.int32), np.zeros((b,), dtype=np.int32), slots, prevs, ptbl, lt_idx, False)

    def _seed_prefix(self, case: RegimeProbeCase) -> None:
        np = self._np
        st_np = np.asarray(self._state_slots).copy()
        for idx, (s_len, sl) in enumerate(zip(case.seq_lens, case.slot_ids)):
            acc = np.zeros((self._hdim,), dtype=np.float32)
            for p in range(int(s_len)):
                acc = acc + self._tok_embed(((idx * 31 + p * 7 + 13) % 97) + 1, p, case.has_mm)
            st_np[int(sl)] = acc
        self._state_slots = self._jax.device_put(st_np, self._repl_sh)

    def forward(self, case: RegimeProbeCase) -> Any:
        np, sm, pm = self._np, self._spec.s_max, self._spec.p_max
        self._seed_prefix(case)
        ptbl = np.arange(self._total_pages, dtype=np.int32).reshape((sm, pm))
        all_toks, all_mm, all_mask, all_seq, all_pos = [], [], [], [], []
        for idx, (s_len, q_len) in enumerate(zip(case.seq_lens, case.q_lens)):
            for off in range(int(q_len)):
                p = int(s_len) + off
                all_toks.append(((idx * 31 + p * 7 + 13) % 97) + 1)
                all_mm.append(np.full((self._hdim,), np.float32(0.25 * np.cos(p)), dtype=np.float32))
                all_mask.append(bool(case.has_mm and (p % 11) == 0))
                all_seq.append(idx)
                all_pos.append(p)
        chunks_out, last_seen = [], np.zeros((len(case.q_lens), self._hdim), dtype=np.float32)
        for c_idx, (lo, hi) in enumerate(self._spec.plan_chunks(len(all_toks))):
            t_ch = hi - lo
            t_pad = t_ch if (self._bug and t_ch % self._cp == 0) else self._spec.pick_bucket(t_ch)
            toks_p, mm_p = np.zeros((t_pad,), dtype=np.int32), np.zeros((t_pad, self._hdim), dtype=np.float32)
            mask_p, seq_p, pos_p = np.zeros((t_pad,), dtype=bool), np.full((t_pad,), -1, dtype=np.int32), np.zeros((t_pad,), dtype=np.int32)
            toks_p[:t_ch], mm_p[:t_ch], mask_p[:t_ch] = np.asarray(all_toks[lo:hi], dtype=np.int32), np.asarray(all_mm[lo:hi], dtype=np.float32), np.asarray(all_mask[lo:hi], dtype=bool)
            seq_p[:t_ch], pos_p[:t_ch] = np.asarray(all_seq[lo:hi], dtype=np.int32), np.asarray(all_pos[lo:hi], dtype=np.int32)
            slots, prevs, lt_idx = np.full((sm,), sm, dtype=np.int32), np.zeros((sm,), dtype=np.int32), np.zeros((sm,), dtype=np.int32)
            for idx, (sl, s_len) in enumerate(zip(case.slot_ids, case.seq_lens)):
                slots[idx], prevs[idx] = int(sl), int(s_len) + (1 if c_idx > 0 else 0)
                matches = [k for k in range(t_ch) if all_seq[lo + k] == idx]
                if matches:
                    lt_idx[idx] = matches[-1]
            self._spec.validate_step_bounds(t_pad=t_pad, n_seq=len(case.q_lens), p_pages=pm)
            out_pad, last_out = self._run_chunk(toks_p, mm_p, mask_p, seq_p, pos_p, slots, prevs, ptbl, lt_idx, bool(self._bug and (any(s > 0 for s in case.seq_lens) or case.has_prefix)))
            chunks_out.append(out_pad[:t_ch])
            for idx in range(len(case.q_lens)):
                if any(all_seq[lo + k] == idx for k in range(t_ch)):
                    last_seen[idx] = last_out[idx]
        return last_seen if case.last_only else np.concatenate(chunks_out, axis=0)

    def reference_forward(self, case: RegimeProbeCase) -> Any:
        np, rows, last_rows = self._np, [], []
        for idx, (s_len, q_len) in enumerate(zip(case.seq_lens, case.q_lens)):
            acc = np.zeros((self._hdim,), dtype=np.float32)
            for p in range(int(s_len) + int(q_len)):
                x = self._tok_embed(((idx * 31 + p * 7 + 13) % 97) + 1, p, case.has_mm)
                if p >= int(s_len):
                    rows.append(x + np.float32(0.05) * acc)
                acc = acc + x
            last_rows.append(rows[-1])
        return np.stack(last_rows, axis=0) if case.last_only else np.stack(rows, axis=0)


def build_toy_spmd_prefill_runner(jax_mod: Any, jnp: Any, devs: Sequence[Any], *, spec: PrefillContractSpec, hidden_dim: int = 16, force_branch_bug: bool = False) -> _ToySpmRunner:
    return _ToySpmRunner(jax_mod, jnp, devs, spec, hidden_dim, force_branch_bug)


def run_self_test(num_devices: int = 8) -> ThreeRegimeSummary:
    import jax
    import jax.numpy as jnp
    import numpy as np
    devs = list(jax.devices())[: int(num_devices)]
    spec = build_prefill_contract_spec(q_buckets=(64, 128, 256), max_model_len=1024, page_size=64, s_max=4, cp_size=len(devs))
    cases = build_standard_three_regime_cases(q_buckets=spec.q_buckets, page_size=spec.page_size, s_max=spec.s_max)
    runner = build_toy_spmd_prefill_runner(jax, jnp, devs, spec=spec, hidden_dim=16, force_branch_bug=False)
    summary = run_three_regime_verification(
        step_fn=runner.forward, cases=cases, warmup_fn=runner.warmup,
        parity_fn=lambda c, out: bool(np.allclose(np.asarray(out), runner.reference_forward(c), atol=1e-4, rtol=1e-4)),
        jax_mod=jax, count_executables=runner.executable_count, contract=spec, strict=True,
    )
    if not summary.all_passed or summary.total_compile_events != 0 or summary.total_executable_delta != 0:
        raise AssertionError(f"Positive control failed: {summary}")
    bug_runner = build_toy_spmd_prefill_runner(jax, jnp, devs, spec=spec, hidden_dim=16, force_branch_bug=True)
    saw_compile_error = False
    try:
        run_three_regime_verification(step_fn=bug_runner.forward, cases=cases, warmup_fn=bug_runner.warmup, jax_mod=jax, count_executables=bug_runner.executable_count, contract=spec, strict=True)
    except RuntimeCompileError:
        saw_compile_error = True
    if not saw_compile_error:
        raise AssertionError("Negative control (force_branch_bug=True) did not raise RuntimeCompileError")
    return summary


if __name__ == "__main__":
    s = run_self_test()
    print(f"Z0 harness self-test PASS: cases={len(s.results)} regimes={s.regimes_covered} compile_events={s.total_compile_events}")
