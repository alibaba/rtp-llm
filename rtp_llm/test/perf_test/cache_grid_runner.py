"""Explicit prefix-cache performance grid runner.

The ordinary ``GridRunner`` varies only batch size and total input length.  This
runner adds a cache dimension without adding an engine/server argument: each
case first inserts a unique prefix into the normal prefix cache, then sends
three unique continuations sharing exactly that prefix.  The measured
``aux_info.reuse_len`` is recorded, so a requested cache length is never
silently treated as a hit.  End-to-end TTFT is measured around the HTTP call;
the server's auxiliary timing remains available as a separate diagnostic.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

import requests

from rtp_llm.test.perf_test.deepseek_v4_prefill_formula_fit import _median_run_time
from rtp_llm.test.perf_test.perf_utils import _sanitize_provenance_value


def _encode(tokenizer: Any, text: str) -> List[int]:
    return list(tokenizer.encode(text))


class PrefixPromptFactory:
    """Build exact-length prompts and verify their shared token prefix."""

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        # BPE tokenizers generally preserve this family exactly.  We still
        # verify every generated prompt before sending it to the server.
        self._word = " hello"
        # The filler is a single stable token for this tokenizer.  Use a
        # one-pass candidate and retain its token ids instead of repeatedly
        # re-encoding exponentially growing strings.
        self._filler_ids = _encode(self.tokenizer, self._word)
        self._fast_path = len(self._filler_ids) == 1
        self._last_exact_key = None
        self._last_exact_ids = None
        self._last_exact_text = None

    def _store_exact(self, key, text, ids):
        self._last_exact_key = key
        self._last_exact_text = text
        self._last_exact_ids = ids
        return text, ids

    def _exact_text_and_ids(self, target_len: int, prefix: str):
        if target_len <= 0:
            raise ValueError(f"input length must be positive, got {target_len}")
        key = (int(target_len), prefix)
        if self._last_exact_key == key and self._last_exact_ids is not None:
            return self._last_exact_text, self._last_exact_ids

        # Fast path: with a one-token filler, construct the exact target in one
        # full encode.  Prefix/suffix boundaries are checked by the caller.
        if self._fast_path:
            prefix_ids = _encode(self.tokenizer, prefix)
            needed = target_len - len(prefix_ids)
            if needed >= 0:
                candidate = prefix + self._word * needed
                candidate_ids = _encode(self.tokenizer, candidate)
                if len(candidate_ids) == target_len:
                    return self._store_exact(key, candidate, candidate_ids)

        # Conservative fallback for tokenizers whose filler merges or expands.
        text = prefix
        repeats = 1
        while len(_encode(self.tokenizer, text + self._word * repeats)) < target_len:
            repeats *= 2
        lo, hi = 0, repeats
        while lo < hi:
            mid = (lo + hi) // 2
            if len(_encode(self.tokenizer, text + self._word * mid)) < target_len:
                lo = mid + 1
            else:
                hi = mid
        candidate = text + self._word * lo
        candidate_ids = _encode(self.tokenizer, candidate)
        if len(candidate_ids) == target_len:
            return self._store_exact(key, candidate, candidate_ids)

        lo, hi = 0, len(candidate)
        best = prefix
        best_ids = _encode(self.tokenizer, best)
        while lo <= hi:
            mid = (lo + hi) // 2
            cur = candidate[:mid]
            cur_ids = _encode(self.tokenizer, cur)
            n = len(cur_ids)
            if n <= target_len:
                if n == target_len:
                    return self._store_exact(key, cur, cur_ids)
                best, best_ids = cur, cur_ids
                lo = mid + 1
            else:
                hi = mid - 1
        if len(best_ids) != target_len:
            raise ValueError(
                f"cannot construct exact tokenizer length {target_len}; "
                f"got {len(best_ids)}"
            )
        return self._store_exact(key, best, best_ids)

    def _exact_text(self, target_len: int, prefix: str) -> str:
        text, _ = self._exact_text_and_ids(target_len, prefix)
        return text

    def make_case(self, case_id: int, total_len: int, cache_len: int) -> Tuple[str, str, int]:
        if cache_len < 0 or cache_len >= total_len:
            raise ValueError(
                f"cache_len must satisfy 0 <= cache_len < total_len, "
                f"got {cache_len}/{total_len}"
            )
        # Keep cases independent. A shared prefix makes the observed reuse
        # depend on which earlier case happened to populate the prefix tree.
        marker = f"cache_grid_case_{case_id}_prefix_"
        if cache_len == 0:
            target, target_ids = self._exact_text_and_ids(total_len, marker)
            return target, "", len(target_ids)

        prefix, prefix_ids = self._exact_text_and_ids(cache_len, marker)
        target, target_ids = self._exact_text_and_ids(total_len, prefix + " __suffix_")
        if len(target_ids) != total_len or target_ids[:cache_len] != prefix_ids:
            target, target_ids = self._exact_text_and_ids(total_len, prefix)
        if len(target_ids) != total_len or target_ids[:cache_len] != prefix_ids:
            raise ValueError(
                f"unable to preserve exact prefix for case={case_id}: "
                f"prefix={cache_len}, target={len(target_ids)}"
            )
        return target, prefix, len(target_ids)

    def make_seed(
        self, case_id: int, prefix: str, cache_len: int, commit_tail_tokens: int
    ) -> str:
        if cache_len <= 0:
            return ""
        seed_len = cache_len + commit_tail_tokens
        seed, seed_ids = self._exact_text_and_ids(
            seed_len, prefix + f" __seed_commit_{case_id}_"
        )
        prefix_ids = _encode(self.tokenizer, prefix)
        if len(prefix_ids) != cache_len or seed_ids[:cache_len] != prefix_ids:
            seed, seed_ids = self._exact_text_and_ids(seed_len, prefix)
        if len(seed_ids) != seed_len or seed_ids[:cache_len] != prefix_ids:
            raise ValueError(
                f"unable to build cache seed for case={case_id}: "
                f"prefix={cache_len}, seed={len(seed_ids)}"
            )
        return seed


def _post_prefill(
    port: int, prompt: str, timeout: int, request_id: str
) -> Dict[str, Any]:
    body = {
        "prompt": prompt,
        "generate_config": {
            "max_new_tokens": 1,
            "min_new_tokens": 1,
            "force_sp_accept": True,
        },
    }
    started = time.perf_counter()
    try:
        response = requests.post(
            f"http://127.0.0.1:{port}", json=body, timeout=timeout
        )
    except Exception as exc:
        return {
            "success": False,
            "error": repr(exc),
            "request_id": request_id,
            "client_wall_time_ms": (time.perf_counter() - started) * 1000.0,
        }
    client_wall_time_ms = (time.perf_counter() - started) * 1000.0
    if response.status_code != 200:
        return {
            "success": False,
            "error": f"HTTP {response.status_code}: {response.text[:500]}",
            "request_id": request_id,
            "client_wall_time_ms": client_wall_time_ms,
        }
    try:
        data = response.json()
    except Exception as exc:
        return {
            "success": False,
            "error": f"invalid JSON: {exc}",
            "request_id": request_id,
            "client_wall_time_ms": client_wall_time_ms,
        }
    aux = data.get("aux_info") or {}
    return {
        "success": True,
        "request_id": request_id,
        "input_len": int(aux.get("input_len", 0)),
        "output_len": int(aux.get("output_len", 0)),
        "reuse_len": int(aux.get("reuse_len", 0)),
        "prefill_time_ms": float(aux.get("first_token_cost_time", 0.0)),
        "total_time_ms": float(aux.get("cost_time", 0.0)),
        "wait_time_ms": float(aux.get("wait_time", 0.0)),
        "client_wall_time_ms": client_wall_time_ms,
        "ttft_ms": client_wall_time_ms,
        "ttft_source": "client_http_wall_max_new_tokens_1",
    }


class CacheGridRunner:
    """Run and checkpoint a total-seq × prefix-cache grid."""

    CHECKPOINT_SCHEMA_VERSION = 2

    def __init__(
        self,
        port: int,
        tokenizer: Any,
        cases: Iterable[Dict[str, int]],
        result_dir: str,
        *,
        request_timeout: int = 7200,
        measure_runs: int = 3,
        checkpoint_every: int = 1,
        cache_commit_tail_tokens: int = 4096,
        run_config: Mapping[str, Any] | None = None,
    ):
        self.port = port
        self.factory = PrefixPromptFactory(tokenizer)
        self.cases = list(cases)
        self.result_dir = Path(result_dir)
        self.result_dir.mkdir(parents=True, exist_ok=True)
        if request_timeout <= 0:
            raise ValueError("request_timeout must be positive")
        if measure_runs <= 0:
            raise ValueError("measure_runs must be positive")
        if cache_commit_tail_tokens <= 0:
            raise ValueError("cache_commit_tail_tokens must be positive")
        self.request_timeout = request_timeout
        self.measure_runs = measure_runs
        self.checkpoint_every = max(1, checkpoint_every)
        self.cache_commit_tail_tokens = cache_commit_tail_tokens
        self.result_path = self.result_dir / "cache_grid_results.json"
        tokenizer_identity = {
            "class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
            "name_or_path": _sanitize_provenance_value(
                "tokenizer_path",
                getattr(tokenizer, "name_or_path", None),
                allow_plaintext=True,
            ),
        }
        normalized_cases = sorted(
            (
                {
                    "case_id": int(case["case_id"]),
                    "batch_size": int(case.get("batch_size", 1)),
                    "input_len": int(case["input_len"]),
                    "cache_len": int(case["cache_len"]),
                }
                for case in self.cases
            ),
            key=lambda case: (
                case["batch_size"],
                case["input_len"],
                case["cache_len"],
                case["case_id"],
            ),
        )
        implementation_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.fingerprint_config = {
            "checkpoint_schema_version": self.CHECKPOINT_SCHEMA_VERSION,
            "implementation_sha256": implementation_sha256,
            "tokenizer": tokenizer_identity,
            "cases": normalized_cases,
            "request_timeout": self.request_timeout,
            "measure_runs": self.measure_runs,
            "cache_commit_tail_tokens": self.cache_commit_tail_tokens,
            "run_config": dict(run_config or {}),
        }
        canonical_config = json.dumps(
            self.fingerprint_config,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        self.run_fingerprint = hashlib.sha256(canonical_config).hexdigest()
        self._cases_by_key = {self.case_key(case): case for case in self.cases}
        self._results: Dict[str, Dict[str, Any]] = {}
        if self.result_path.exists():
            with self.result_path.open(encoding="utf-8") as f:
                payload = json.load(f)
            if payload.get("run_fingerprint") == self.run_fingerprint:
                for record in payload.get("metrics", []):
                    if self._is_reusable_record(record):
                        self._results[str(record["case_key"])] = record
            else:
                logging.info("cache grid: checkpoint fingerprint changed; rerunning all cases")

    @staticmethod
    def case_key(case: Dict[str, int]) -> str:
        return f"bs{case['batch_size']}_seq{case['input_len']}_cache{case['cache_len']}"

    def _is_reusable_record(self, record: Any) -> bool:
        if not isinstance(record, dict):
            return False
        key = str(record.get("case_key", ""))
        case = self._cases_by_key.get(key)
        if case is None or record.get("run_fingerprint") != self.run_fingerprint:
            return False
        try:
            requested_cache_len = int(record.get("cache_len_requested", -1))
            metadata_matches = bool(
                int(record.get("case_id", -1)) == int(case["case_id"])
                and int(record.get("batch_size", -1))
                == int(case.get("batch_size", 1))
                and int(record.get("input_len", -1)) == int(case["input_len"])
                and requested_cache_len == int(case["cache_len"])
                and int(record.get("measure_runs", -1)) == self.measure_runs
                and int(record.get("cache_commit_tail_tokens", -1))
                == self.cache_commit_tail_tokens
            )
        except (TypeError, ValueError):
            return False
        if not metadata_matches:
            return False
        _, observed_cache_len, reason = _median_run_time(record, requested_cache_len)
        return reason is None and observed_cache_len == requested_cache_len

    def _save(self, *, complete: bool = False) -> None:
        successful_cases = sum(
            self._is_reusable_record(record) for record in self._results.values()
        )
        payload = {
            "schema_version": self.CHECKPOINT_SCHEMA_VERSION,
            "mode": "prefix_cache_grid",
            "run_fingerprint": self.run_fingerprint,
            "fingerprint_config": self.fingerprint_config,
            "complete": complete and successful_cases == len(self.cases),
            "total_cases": len(self.cases),
            "completed_cases": successful_cases,
            "recorded_cases": len(self._results),
            "metrics": list(self._results.values()),
        }
        tmp = self.result_path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, self.result_path)

    def run(self) -> List[Dict[str, Any]]:
        pending = [c for c in self.cases if self.case_key(c) not in self._results]
        logging.info(
            "cache grid: %d total cases, %d already complete, %d pending",
            len(self.cases),
            len(self._results),
            len(pending),
        )
        for idx, case in enumerate(pending, 1):
            key = self.case_key(case)
            total_len = int(case["input_len"])
            cache_len = int(case["cache_len"])
            batch_size = int(case.get("batch_size", 1))
            if batch_size < 1:
                raise ValueError("prefix cache grid requires batch_size>=1")
            if cache_len and cache_len % self.cache_commit_tail_tokens:
                raise ValueError(
                    f"cache_len must align to commit tail "
                    f"{self.cache_commit_tail_tokens}, got {cache_len}"
                )
            if cache_len and cache_len + self.cache_commit_tail_tokens > total_len:
                raise ValueError(
                    f"cache_len must leave at least {self.cache_commit_tail_tokens} "
                    f"tokens for seed commit, got {cache_len}/{total_len}"
                )
            started = time.time()
            try:
                target, prefix, built_len = self.factory.make_case(
                    int(case["case_id"]), total_len, cache_len
                )
                seed_result: Dict[str, Any] = {}
                if cache_len:
                    seed = self.factory.make_seed(
                        int(case["case_id"]),
                        prefix,
                        cache_len,
                        self.cache_commit_tail_tokens,
                    )
                    seed_result = _post_prefill(
                        self.port,
                        seed,
                        self.request_timeout,
                        f"{key}:seed",
                    )
                    if not seed_result.get("success"):
                        raise RuntimeError(seed_result.get("error", "seed request failed"))

                    # 13.107 readiness barrier: BlockTreeCache insert becomes
                    # visible only after ~7 request cycles; probe until the
                    # prefix is resident so all 10 measured runs hit. Env/file
                    # gate; default off (original behavior preserved).
                    _rb_on = (
                        os.environ.get("M3PRO_CACHE_GRID_READY_BARRIER") == "1"
                        or os.path.exists("/tmp/m3pro_cache_ready_barrier.enabled")
                    )
                    if _rb_on:
                        probe_body_prefix = seed[:-16] if len(seed) > 16 else seed
                        for _probe in range(16):
                            pr = _post_prefill(
                                self.port, probe_body_prefix, self.request_timeout,
                                f"{key}:probe{_probe}",
                            )
                            if pr.get("success") and int(pr.get("reuse_len", -1)) == cache_len:
                                break

                prefix_ids = _encode(self.factory.tokenizer, prefix) if cache_len else []
                runs: List[Dict[str, Any]] = []
                expected_count = self.measure_runs * batch_size
                from concurrent.futures import ThreadPoolExecutor

                for run_idx in range(self.measure_runs):
                    targets = []
                    for b_idx in range(batch_size):
                        # Vary only the continuation suffix; this prevents the
                        # measured target itself from becoming a larger cache hit.
                        if cache_len:
                            run_target, run_ids = self.factory._exact_text_and_ids(
                                total_len, prefix + f" __run_{run_idx}_{b_idx}_"
                            )
                            if run_ids[:cache_len] != prefix_ids:
                                raise ValueError(
                                    f"run {run_idx}/{b_idx} did not preserve cache prefix"
                                )
                        else:
                            run_target, _ = self.factory._exact_text_and_ids(
                                total_len,
                                f"case_{case['case_id']}_cold_run_{run_idx}_{b_idx}_",
                            )
                        targets.append((run_target, f"{key}:run{run_idx}:{b_idx}"))
                    with ThreadPoolExecutor(max_workers=batch_size) as pool:
                        batch_results = list(
                            pool.map(
                                lambda t: _post_prefill(
                                    self.port, t[0], self.request_timeout, t[1]
                                ),
                                targets,
                            )
                        )
                    runs.extend(batch_results)

                successful = [r for r in runs if r.get("success")]
                expected_reuse = cache_len
                reuse_values = [int(r.get("reuse_len", -1)) for r in successful]
                reuse_exact = bool(
                    len(successful) == expected_count
                    and all(x == expected_reuse for x in reuse_values)
                )
                shape_exact = bool(
                    len(successful) == expected_count
                    and all(
                        int(r.get("input_len", -1)) == total_len for r in successful
                    )
                    and all(int(r.get("output_len", -1)) == 1 for r in successful)
                )
                ttft_values = [
                    float(r["ttft_ms"])
                    for r in successful
                    if float(r.get("ttft_ms", 0.0)) > 0.0
                ]
                timing_valid = len(ttft_values) == expected_count
                metric = {
                    "case_key": key,
                    "case_id": int(case["case_id"]),
                    "batch_size": batch_size,
                    "input_len": total_len,
                    "cache_len_requested": cache_len,
                    "cache_len_observed": reuse_values,
                    "input_len_observed": [int(r.get("input_len", 0)) for r in successful],
                    "expected_reuse_len": expected_reuse,
                    "success_runs": len(successful),
                    "expected_requests": expected_count,
                    "measure_runs": self.measure_runs,
                    "cache_commit_tail_tokens": self.cache_commit_tail_tokens,
                    "seed": seed_result,
                    "runs": runs,
                    "reuse_exact": reuse_exact,
                    "shape_exact": shape_exact,
                    "timing_valid": timing_valid,
                    "ttft_ms": ttft_values,
                    "median_ttft_ms": (
                        statistics.median(ttft_values) if timing_valid else None
                    ),
                    "avg_ttft_ms": (
                        statistics.fmean(ttft_values) if timing_valid else None
                    ),
                    "elapsed_s": time.time() - started,
                    "status": (
                        "ok"
                        if reuse_exact and shape_exact and timing_valid
                        else "invalid_shape"
                        if len(successful) == expected_count and not shape_exact
                        else "invalid_timing"
                        if len(successful) == expected_count and not timing_valid
                        else "invalid_reuse"
                        if len(successful) == expected_count
                        else "failed"
                    ),
                }
            except Exception as exc:
                metric = {
                    "case_key": key,
                    "case_id": int(case["case_id"]),
                    "batch_size": batch_size,
                    "input_len": total_len,
                    "cache_len_requested": cache_len,
                    "measure_runs": self.measure_runs,
                    "cache_commit_tail_tokens": self.cache_commit_tail_tokens,
                    "status": "error",
                    "error": repr(exc),
                    "elapsed_s": time.time() - started,
                }
            metric["run_fingerprint"] = self.run_fingerprint
            self._results[key] = metric
            if idx % self.checkpoint_every == 0:
                self._save()
            logging.info(
                "[CACHE_GRID] %d/%d %s status=%s reuse=%s",
                idx,
                len(pending),
                key,
                metric.get("status"),
                metric.get("cache_len_observed", []),
            )
        self._save(complete=len(self._results) == len(self.cases))
        return list(self._results.values())
