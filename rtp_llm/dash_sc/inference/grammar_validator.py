# Copyright (c) Alibaba, Inc. and its affiliates.
"""Dash-SC inference admission-time validation of structured-output grammars.

In a PD deployment a grammar that fails to compile is only discovered at runtime
inside the prefill EngineCore (a separate process) and can never reach the client
over the PD protocol -- the request just hangs and 504s. We turn a bad grammar into
a clean HTTP 4xx at admission, before dispatch.

Every request runs cheap shape checks first, then trial-compiles in a spawned worker
pool. An uncatchable SIGSEGV/OOM therefore only kills the worker, never DashLLM.

The trial compile only needs a classified answer, so the compiled grammar is never
shipped. Successful compiles and compiler rejections are served from an LRU; transient
pool failures are raised and never cached.
"""

from __future__ import annotations

import copy
import errno
import faulthandler
import functools
import json
import logging
import multiprocessing
import os
import queue
import resource
import signal
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future
from enum import Enum
from multiprocessing.reduction import DupFd
from typing import Any, BinaryIO, NamedTuple

from jsonschema import Draft7Validator

from rtp_llm.config.grammar_constraint import (
    SCHEMA_MAP_KEYWORDS,
    SCHEMA_VALUE_KEYWORDS,
    without_string_patterns,
)
from rtp_llm.config.py_config_modules import GrammarAdmissionConfig
from rtp_llm.dash_sc.inference.core_dump_control import (
    _configure_xgrammar_sandbox_core_dump_for_current_process,
)
from rtp_llm.ops import GrammarConfig
from rtp_llm.telemetry import internal_span

logger = logging.getLogger(__name__)

_MAX_COMPILE_ERROR_MESSAGE_LENGTH = 4096
_MAX_WORKER_FAULT_TRACE_BYTES = 16 * 1024
_MAX_AUTO_SANDBOX_POOL_SIZE = 8
_SANDBOX_COMPILE_THREADS = 8
_CRASH_CIRCUIT_MAX_ENTRIES = 256
_CRASH_CIRCUIT_TTL_S = 10.0
_REPLACEMENT_BACKOFF_INITIAL_S = 0.1
_REPLACEMENT_BACKOFF_MAX_S = 2.0
_JSON_OBJECT_RESPONSE_SCHEMA = {"anyOf": [{"type": "object"}, {"type": "array"}]}


class _WorkerStatus(Enum):
    VALID = "valid"
    INVALID = "invalid"
    OVERLOADED = "overloaded"
    UNAVAILABLE = "unavailable"


class _GrammarCheckResult(NamedTuple):
    ok: bool
    compile_error: str = ""
    cacheable: bool = False
    normalized_spec: str | None = None


def _rebuild_dup_fd(dup_fd: Any) -> Any:
    return dup_fd


class _DeferredDupFd:
    """Create DupFd only while multiprocessing owns process serialization."""

    def __init__(self, fd: int) -> None:
        self._fd = fd

    def __reduce__(self) -> tuple[Any, tuple[Any]]:
        # Calling DupFd before Process.start() registers an extra descriptor with
        # resource_sharer, which has no public cancellation API if startup fails.
        # During spawn serialization it instead uses Popen's child-owned fd wrapper.
        return _rebuild_dup_fd, (DupFd(self._fd),)


# Per-thread request id for log correlation (dashserving is thread-per-request): validate_*
# stashes it here, the logging calls read it. Kept off the method args so it never becomes
# part of the lru_cache key.
_req_ctx = threading.local()


def _rid() -> str:
    return getattr(_req_ctx, "rid", "")


def _with_request_id(message: str) -> str:
    request_id = _rid()
    return f"{message}, request_id={request_id}" if request_id else message


_NATIVE_ALLOCATION_FAILURE_MARKERS = (
    "bad_alloc",
    "out of memory",
    "cannot allocate memory",
    "memoryallocation",
)


def _is_native_allocation_failure(error: BaseException, message: str) -> bool:
    """Return whether the trial compile failed because the worker ran out of memory.

    tvm-ffi may surface C++ std::bad_alloc as a RuntimeError. The worker must
    retire without caching the error as an invalid grammar.
    """
    if isinstance(error, MemoryError):
        return True
    lowered = message.lower()
    return any(marker in lowered for marker in _NATIVE_ALLOCATION_FAILURE_MARKERS)


def _compile_exception_reply(error: Exception) -> tuple[_WorkerStatus, bool, str]:
    """Classify exceptions from the request's trial compile, not worker startup or IPC."""
    message = (str(error) or type(error).__name__)[:_MAX_COMPILE_ERROR_MESSAGE_LENGTH]
    # tvm-ffi can surface pthread_create's EAGAIN as a plain RuntimeError.
    if (
        isinstance(error, BlockingIOError)
        or (isinstance(error, RuntimeError) and message == os.strerror(errno.EAGAIN))
        or _is_native_allocation_failure(error, message)
    ):
        return _WorkerStatus.OVERLOADED, True, message
    # xgrammar uses RuntimeError for validation failures and unsupported grammars.
    # Treat those compile errors as request rejections, regardless of their text.
    if isinstance(error, (RuntimeError, ValueError, TypeError)):
        return _WorkerStatus.INVALID, False, message
    return _WorkerStatus.UNAVAILABLE, True, message


def _format_worker_exitcode(exitcode: int | None) -> str:
    if exitcode is None:
        return "exit status unavailable"
    if exitcode < 0:
        signal_number = -exitcode
        try:
            signal_name = signal.Signals(signal_number).name
        except ValueError:
            signal_name = "UNKNOWN_SIGNAL"
        return f"terminated by {signal_name} (signal {signal_number})"
    return f"exited with code {exitcode}"


def _describe_worker_exit(process: Any) -> str:
    try:
        process.join(timeout=0.2)
        exitcode = process.exitcode
    except Exception:
        exitcode = None
    return _format_worker_exitcode(exitcode)


def _worker_died_from_signal(process: Any) -> bool:
    try:
        exitcode = process.exitcode
        return isinstance(exitcode, int) and exitcode < 0
    except Exception:
        return False


def _terminate_and_join_process(process: Any) -> None:
    """Stop a worker and reap it, escalating to kill when termination stalls."""
    if process is None:
        return
    try:
        if process.is_alive():
            process.terminate()
    except Exception:
        pass
    try:
        process.join(timeout=1.0)
    except Exception:
        pass
    try:
        if process.is_alive():
            process.kill()
            process.join(timeout=1.0)
    except Exception:
        pass


def _read_worker_fault_trace(fault_file: BinaryIO | None) -> str:
    if fault_file is None:
        return ""
    try:
        fault_file.seek(0)
        raw_trace = fault_file.read(_MAX_WORKER_FAULT_TRACE_BYTES + 1)
    except (OSError, ValueError):
        return ""
    truncated = len(raw_trace) > _MAX_WORKER_FAULT_TRACE_BYTES
    trace = raw_trace[:_MAX_WORKER_FAULT_TRACE_BYTES].decode("utf-8", errors="replace")
    trace = trace.strip()
    if truncated:
        trace += "\n[worker fatal traceback truncated]"
    return trace


def _with_worker_fault_trace(message: str, fault_trace: str) -> str:
    if not fault_trace:
        return message
    return f"{message}\nworker fatal traceback:\n{fault_trace}"


def _enable_worker_faulthandler(fault_file: BinaryIO) -> None:
    """Route fatal Python signal diagnostics into the sandbox fault file."""
    faulthandler.enable(file=fault_file, all_threads=True)


def _strip_xgrammar_string_length_bounds(node: Any, *, in_json_schema: bool) -> bool:
    """Remove string bounds only from schemas, preserving instance-valued keywords."""
    normalized = False
    if isinstance(node, list):
        for value in node:
            normalized = (
                _strip_xgrammar_string_length_bounds(
                    value, in_json_schema=in_json_schema
                )
                or normalized
            )
        return normalized
    if not isinstance(node, dict):
        return False

    if in_json_schema:
        node_type = node.get("type")
        if node_type == "string" or (
            isinstance(node_type, list) and "string" in node_type
        ):
            for length_key in ("minLength", "maxLength"):
                if length_key in node:
                    # Draft 7 does not inspect newer schema positions such as
                    # $defs/prefixItems. Check each bound before deleting it.
                    Draft7Validator.check_schema({length_key: node[length_key]})
                    del node[length_key]
                    normalized = True

        for key, value in node.items():
            if key in SCHEMA_MAP_KEYWORDS:
                if isinstance(value, dict):
                    for schema in value.values():
                        normalized = (
                            _strip_xgrammar_string_length_bounds(
                                schema, in_json_schema=True
                            )
                            or normalized
                        )
            elif key in SCHEMA_VALUE_KEYWORDS:
                normalized = (
                    _strip_xgrammar_string_length_bounds(value, in_json_schema=True)
                    or normalized
                )
        return normalized

    legacy_schema_item = "schema" in node and "begin" in node and "end" in node
    for key, value in node.items():
        child_is_schema = key == "json_schema" or (
            legacy_schema_item and key == "schema" and value is not None
        )
        if child_is_schema:
            # Validate the original schema before removing bounds: an invalid
            # negative/fractional bound must not become a valid grammar.
            Draft7Validator.check_schema(value)
        normalized = (
            _strip_xgrammar_string_length_bounds(value, in_json_schema=child_is_schema)
            or normalized
        )
    return normalized


class GrammarCheckUnavailable(RuntimeError):
    """The grammar check could not get an answer for transient infrastructure reasons.
    Callers may reject the request, but this result must not be cached as invalid."""


class GrammarCheckOverloaded(GrammarCheckUnavailable):
    """Grammar validation capacity or worker resources are temporarily exhausted."""


class GrammarCheckTimeout(GrammarCheckUnavailable):
    """A checked-out grammar sandbox exceeded its compilation deadline."""


class GrammarCompilationError(ValueError):
    """An xgrammar compiler rejection returned by a sandbox worker."""


class GrammarValidator:
    def __init__(
        self,
        tokenizer_info_json: str,
        grammar_config: GrammarConfig,
        admission_config: GrammarAdmissionConfig,
    ) -> None:
        self._result_cache_max_entries = int(admission_config.result_cache_max_entries)
        if self._result_cache_max_entries < 0:
            raise ValueError(
                "grammar admission result_cache_max_entries must be non-negative"
            )
        self._result_cache_lock = threading.Lock()
        self._result_cache: OrderedDict[tuple[str, str], _GrammarCheckResult] = (
            OrderedDict()
        )
        self._crash_circuit_lock = threading.Lock()
        self._crash_circuit: OrderedDict[tuple[str, str], float] = OrderedDict()
        # The parent backend only proves that the tokenizer/xgrammar pair is usable;
        # every trial compile happens in a worker, so the parent keeps no cache.
        self._initialize_compiler(tokenizer_info_json, grammar_config, admission_config)
        self._worker_tokenizer_info_json = tokenizer_info_json
        self._worker_grammar_config = grammar_config
        self._worker_admission_config = admission_config
        # Per sandbox-worker memory headroom beyond the spawned process's initialized
        # Python/xgrammar/compiler baseline. Applied only in the worker: a pathological
        # grammar kills/rejects that worker while the DashLLM parent replaces it.
        self._worker_memory_limit_bytes = (
            max(0, int(admission_config.sandbox_process_memory_limit_mb)) * 1024 * 1024
        )
        self._queue_timeout_s = float(admission_config.queue_timeout_s)
        self._compile_timeout_s = float(admission_config.compile_timeout_s)
        if self._queue_timeout_s <= 0:
            raise ValueError("grammar admission queue_timeout_s must be greater than 0")
        if self._compile_timeout_s <= 0:
            raise ValueError(
                "grammar admission compile_timeout_s must be greater than 0"
            )

        configured_pool_size = int(admission_config.sandbox_pool_size)
        if configured_pool_size < 0:
            raise ValueError("grammar admission sandbox_pool_size must be non-negative")
        if configured_pool_size > 0:
            self._pool_target = configured_pool_size
        else:
            cores = len(os.sched_getaffinity(0))
            # Preserve the engine's CPU reservation and account for the sandbox's own fanout.
            threads_per_slot = max(_SANDBOX_COMPILE_THREADS, grammar_config.num_workers)
            self._pool_target = max(
                1,
                min(_MAX_AUTO_SANDBOX_POOL_SIZE, cores // (2 * threads_per_slot)),
            )

        # Persistent pool of N spawned workers, each compiling one spec at a time, so
        # concurrent validate_* calls compile in parallel (up to N). A worker that crashes
        # mid-compile is retired and replaced in the background. Idle workers block on a
        # pipe recv (~0 CPU), so the standing cost is memory, not CPU.
        #
        self._mp: Any = None
        self._idle: Any = None  # queue.Queue of idle (proc, conn, fault_file)
        self._pool_lock = threading.Lock()  # guards worker/replacement state
        self._close_lock = threading.Lock()
        # functools.lru_cache protects its own state but allows concurrent cache misses
        # for the same key to execute more than once. Keep one in-flight Future per exact
        # grammar so duplicate requests share the leader's compile result.
        self._inflight_lock = threading.Lock()
        self._inflight: dict[tuple[str, str], Future[_GrammarCheckResult]] = {}
        self._live = 0
        self._spawning = 0
        self._coordinator_running = False
        self._coordinator_thread: threading.Thread | None = None
        self._replacement_timer: threading.Timer | None = None
        self._replacement_failures = 0
        self._replacement_not_before = 0.0
        self._last_spawn_error = ""
        self._closed = False
        self._mp = multiprocessing.get_context("spawn")
        self._idle = queue.Queue()
        self._ensure_pool()  # warm N workers in the background; never blocks init

        logger.debug(
            "GrammarValidator mode=sandbox compile_backend=on queue_timeout_s=%g "
            "compile_timeout_s=%g worker_compile_threads=%d worker_compiler_cache_budget_bytes=%d "
            "result_cache_max_entries=%d pool=%d worker_address_space_headroom_mb=%d",
            self._queue_timeout_s,
            self._compile_timeout_s,
            _SANDBOX_COMPILE_THREADS,
            self._cache_limit_bytes,
            self._result_cache_max_entries,
            self._pool_target,
            self._worker_memory_limit_bytes // (1024 * 1024),
        )

    # -- public entry points (shape checks first, then maybe compile) ------- #

    def validate_json(self, schema: str | dict, request_id: str = "") -> bool:
        return self.validate_and_norm_json(schema, request_id)[0]

    def validate_and_norm_json(
        self, schema: str | dict, request_id: str = ""
    ) -> tuple[bool, str | None]:
        _req_ctx.rid = request_id
        return self._check_grammar("json", schema)

    def validate_structural_tag(
        self, payload: str | dict, request_id: str = ""
    ) -> bool:
        return self.validate_and_norm_structural_tag(payload, request_id)[0]

    def validate_and_norm_structural_tag(
        self, payload: str | dict, request_id: str = ""
    ) -> tuple[bool, str | None]:
        _req_ctx.rid = request_id
        return self._check_grammar("structural_tag", payload)

    def validate_response_format(
        self, response_format: str | dict, request_id: str = ""
    ) -> bool:
        return self.validate_and_norm_response_format(response_format, request_id)[0]

    def validate_and_norm_response_format(
        self, response_format: str | dict, request_id: str = ""
    ) -> tuple[bool, str | None]:
        """Validate and trial-compile one OpenAI-style response_format envelope."""
        _req_ctx.rid = request_id
        payload = self._as_nonempty_dict(response_format)
        if payload is None:
            return False, None

        fmt_type = payload.get("type")
        if fmt_type == "text":
            return True, None
        if fmt_type == "json_object":
            return self._check_grammar("json", _JSON_OBJECT_RESPONSE_SCHEMA)
        if fmt_type == "json_schema":
            inner = payload.get("json_schema")
            schema = (
                inner["schema"]
                if isinstance(inner, dict) and "schema" in inner
                else inner
            )
            ok, normalized = self._check_grammar("json", schema)
            if normalized is None:
                return ok, None
            normalized_schema = json.loads(normalized)
            if isinstance(inner, dict) and "schema" in inner:
                normalized_schema = {**inner, "schema": normalized_schema}
            return ok, json.dumps({**payload, "json_schema": normalized_schema})
        if fmt_type == "regex":
            pattern = payload.get("pattern")
            if not isinstance(pattern, str) or not pattern.strip():
                return False, None
            return self._check_grammar("regex", pattern)
        if fmt_type == "ebnf":
            grammar = payload.get("grammar")
            if not isinstance(grammar, str) or not grammar.strip():
                return False, None
            return self._check_grammar("ebnf", grammar)
        if fmt_type == "structural_tag":
            ok, normalized = self._check_grammar(
                "structural_tag", payload.get("structural_tag")
            )
            if normalized is None:
                return ok, None
            return ok, json.dumps({**payload, "structural_tag": json.loads(normalized)})
        return False, None

    @staticmethod
    def normalize_json_for_xgrammar(
        schema: str | dict,
    ) -> tuple[str | None, str | None]:
        payload = GrammarValidator._as_nonempty_dict(schema)
        if payload is None:
            return None, "invalid JSON schema"
        if isinstance(schema, dict):
            payload = copy.deepcopy(payload)
        try:
            Draft7Validator.check_schema(payload)
            normalized = _strip_xgrammar_string_length_bounds(
                payload, in_json_schema=True
            )
            schema = without_string_patterns("json_schema", payload)
        except Exception:
            return None, "invalid Draft 7 JSON schema"
        return (
            json.dumps(schema) if normalized or schema is not payload else None
        ), None

    @staticmethod
    def normalize_structural_tag_for_xgrammar(
        structural_tag: str | dict,
    ) -> tuple[str | None, str | None]:
        payload = GrammarValidator._as_nonempty_dict(structural_tag)
        if payload is None:
            return None, "invalid structural tag"
        if isinstance(structural_tag, dict):
            payload = copy.deepcopy(payload)
        try:
            normalized = _strip_xgrammar_string_length_bounds(
                payload, in_json_schema=False
            )
            tag = without_string_patterns("structural_tag", payload)
        except Exception:
            return None, "invalid Draft 7 JSON schema"
        return (json.dumps(tag) if normalized or tag is not payload else None), None

    @staticmethod
    def normalize_response_format_for_xgrammar(
        response_format: str | dict,
    ) -> tuple[str | None, str | None]:
        payload = GrammarValidator._as_nonempty_dict(response_format)
        if payload is None:
            return None, "invalid response_format"
        if payload.get("type") != "json_schema":
            return None, None

        inner = payload.get("json_schema")
        schema = (
            inner["schema"] if isinstance(inner, dict) and "schema" in inner else inner
        )
        normalized, error = GrammarValidator.normalize_json_for_xgrammar(schema)
        if error is not None or normalized is None:
            return None, error

        normalized_schema = json.loads(normalized)
        if isinstance(inner, dict) and "schema" in inner:
            normalized_schema = {**inner, "schema": normalized_schema}
        return json.dumps({**payload, "json_schema": normalized_schema}), None

    # -- grammar admission check ------------------------------------------- #

    def _check_grammar(self, kind: str, spec: Any) -> tuple[bool, str | None]:
        """Memoized full admission result for ``spec``. Once grammar validation is enabled, an
        unavailable check rejects the request instead of letting a risky grammar reach the engine.
        """
        logger.debug(
            _with_request_id(
                f"GrammarValidator: start sandbox check grammar kind={kind}"
            )
        )
        try:
            # no sort_keys: validate/cache the exact string xgrammar will compile.
            spec_str = spec if isinstance(spec, str) else json.dumps(spec)
        except Exception as e:
            detail = (str(e) or type(e).__name__)[:_MAX_COMPILE_ERROR_MESSAGE_LENGTH]
            logger.warning(
                _with_request_id(
                    f"GrammarValidator: cannot serialize grammar spec ({detail}); rejecting it"
                )
            )
            raise GrammarCompilationError(
                f"cannot serialize grammar spec: {detail}"
            ) from e
        try:
            result = self._check_grammar_singleflight(kind, spec_str)
            if result.compile_error:
                raise GrammarCompilationError(result.compile_error)
            return result.ok, result.normalized_spec
        except GrammarCompilationError:
            raise
        except GrammarCheckUnavailable as e:
            logger.warning(
                _with_request_id(
                    f"GrammarValidator: grammar check unavailable ({e}); request may be retried"
                )
            )
            raise
        except Exception as e:
            detail = (str(e) or type(e).__name__)[:_MAX_COMPILE_ERROR_MESSAGE_LENGTH]
            logger.warning(
                _with_request_id(
                    f"GrammarValidator: unexpected grammar check failure ({detail}); request may be retried"
                )
            )
            raise GrammarCheckUnavailable(
                f"unexpected grammar validation failure: {detail}"
            ) from e

    def _check_grammar_singleflight(
        self, kind: str, spec_str: str
    ) -> _GrammarCheckResult:
        """Collapse concurrent checks for one exact grammar into a single compile."""
        key = (kind, spec_str)
        cached_result = self._get_cached_result(key)
        if cached_result is not None:
            return cached_result

        with self._inflight_lock:
            future = self._inflight.get(key)
            if future is None:
                future = Future()
                self._inflight[key] = future
                is_leader = True
            else:
                is_leader = False

        if not is_leader:
            logger.debug(
                _with_request_id(
                    f"GrammarValidator: join in-flight grammar check kind={kind}"
                )
            )
            return future.result()

        try:
            # Close the race where a previous leader populated the result cache
            # between this request's first lookup and its in-flight registration.
            result = self._get_cached_result(key)
            if result is None:
                result = self._check_grammar_uncached(kind, spec_str)
                if result.cacheable:
                    self._cache_result(key, result)
        except BaseException as e:
            # Followers receive the same transient/deterministic failure. Exceptions
            # are not stored, so a later request can become a fresh leader.
            future.set_exception(e)
            raise
        else:
            future.set_result(result)
            return result
        finally:
            with self._inflight_lock:
                if self._inflight.get(key) is future:
                    del self._inflight[key]

    def _get_cached_result(self, key: tuple[str, str]) -> _GrammarCheckResult | None:
        if self._result_cache_max_entries == 0:
            return None
        with self._result_cache_lock:
            result = self._result_cache.get(key)
            if result is not None:
                self._result_cache.move_to_end(key)
            return result

    def _cache_result(self, key: tuple[str, str], result: _GrammarCheckResult) -> None:
        if self._result_cache_max_entries == 0:
            return
        with self._result_cache_lock:
            self._result_cache[key] = result
            self._result_cache.move_to_end(key)
            while len(self._result_cache) > self._result_cache_max_entries:
                self._result_cache.popitem(last=False)

    def _raise_if_crash_circuit_open(self, key: tuple[str, str]) -> None:
        now = time.monotonic()
        with self._crash_circuit_lock:
            expiry = self._crash_circuit.get(key)
            if expiry is None:
                return
            if expiry <= now:
                del self._crash_circuit[key]
                return
            self._crash_circuit.move_to_end(key)
        raise GrammarCheckUnavailable(
            "sandbox worker previously crashed compiling this grammar; retry later"
        )

    def _record_native_crash(self, key: tuple[str, str]) -> None:
        expiry = time.monotonic() + _CRASH_CIRCUIT_TTL_S
        with self._crash_circuit_lock:
            self._crash_circuit[key] = expiry
            self._crash_circuit.move_to_end(key)
            while len(self._crash_circuit) > _CRASH_CIRCUIT_MAX_ENTRIES:
                self._crash_circuit.popitem(last=False)

    def _check_grammar_uncached(self, kind: str, spec_str: str) -> _GrammarCheckResult:
        """Full admission result for one exact grammar string.
        The result contains whether shape/support checks and compilation passed, plus
        xgrammar's bounded diagnostic for catchable compiler rejections.
        Raises GrammarCheckUnavailable for transient worker-pool failures.
        """
        t0 = time.perf_counter()
        result: _GrammarCheckResult | None = None
        try:
            if kind == "json":
                normalized_spec, error = self.normalize_json_for_xgrammar(spec_str)
                if error is not None:
                    result = _GrammarCheckResult(False)
                    return result
            elif kind == "structural_tag":
                normalized_spec, error = self.normalize_structural_tag_for_xgrammar(
                    spec_str
                )
                if error is not None:
                    result = _GrammarCheckResult(False)
                    return result
                if not self.check_structural_tag(normalized_spec or spec_str):
                    result = _GrammarCheckResult(False)
                    return result
            elif kind in ("regex", "ebnf"):
                if not spec_str.strip():
                    result = _GrammarCheckResult(False)
                    return result
                normalized_spec = None
            else:
                raise ValueError(f"unsupported grammar kind {kind!r}")

            compile_spec = normalized_spec or spec_str
            try:
                result = _GrammarCheckResult(
                    self._compile_in_worker(kind, compile_spec),
                    cacheable=True,
                    normalized_spec=normalized_spec,
                )
            except GrammarCompilationError as e:
                # GrammarCompilationError is raised only for an explicit INVALID reply
                # from a worker; compiler rejections follow the invalid-result cache policy.
                result = _GrammarCheckResult(
                    ok=False,
                    compile_error=str(e),
                    cacheable=True,
                    normalized_spec=normalized_spec,
                )
            return result
        finally:
            if result is None:
                result_name = "unavailable"
            elif result.ok:
                result_name = "ok"
            else:
                result_name = "fail"
            logger.debug(
                _with_request_id(
                    f"GrammarValidator grammar check: kind={kind} mode=sandbox result={result_name} took={(time.perf_counter() - t0) * 1000.0:.1f}ms"
                )
            )

    def _initialize_compiler(
        self,
        tokenizer_info_json: str,
        grammar_config: GrammarConfig,
        admission_config: GrammarAdmissionConfig,
    ) -> None:
        """Build the compiler state shared by the parent compatibility check and workers."""
        self._disable_any_whitespace = bool(
            grammar_config.constrained_json_disable_any_whitespace
        )
        self._cache_limit_bytes = max(0, int(admission_config.compiler_cache_bytes))
        self._tokenizer_info_json = str(tokenizer_info_json)
        # Fail service startup if the configured xgrammar/tokenizer pair is unusable.
        # Spawned workers independently build the same backend before announcing ready.
        self._backend = self._build_backend()

    def _compile(self, kind: str, spec_str: str) -> None:
        """Trial-compile directly with xgrammar. Raises on a catchable error; may SIGSEGV
        the process on an uncatchable one (0.1.29), which is why sandbox mode exists.
        Catchable error text is returned to the parent for the client-facing 400."""
        xgr = self._xgrammar()
        any_whitespace = not self._disable_any_whitespace
        if kind == "json":
            self._backend.compile_json_schema(
                spec_str,
                any_whitespace=any_whitespace,
                indent=None,
                separators=None,
                strict_mode=True,
            )
        elif kind == "structural_tag":
            s_tag = json.loads(spec_str)
            if "structures" in s_tag:  # deprecated legacy form
                tags = [
                    xgr.StructuralTagItem(
                        begin=s["begin"], schema=json.dumps(s["schema"]), end=s["end"]
                    )
                    for s in s_tag["structures"]
                ]
                self._backend.compile_structural_tag(tags, s_tag["triggers"])
            else:
                self._backend.compile_structural_tag(spec_str)
        elif kind == "regex":
            self._backend.compile_regex(spec_str)
        elif kind == "ebnf":
            self._backend.compile_grammar(spec_str)
        else:
            raise ValueError(f"unsupported compile kind {kind!r}")

    def _build_backend(self) -> Any:
        """Build a compiler from the same serialized TokenizerInfo as EngineCore.

        Raises on failure so compile/sandbox cannot silently become shape-only.
        """
        xgr = self._xgrammar()
        if xgr is None:
            raise RuntimeError(
                "GrammarValidator requires xgrammar for compile/sandbox validation"
            )
        try:
            tokenizer_info = xgr.TokenizerInfo.deserialize_json(
                self._tokenizer_info_json
            )
            return xgr.GrammarCompiler(
                tokenizer_info,
                max_threads=_SANDBOX_COMPILE_THREADS,
                cache_enabled=self._cache_limit_bytes > 0,
                cache_limit_bytes=self._cache_limit_bytes,
            )
        except Exception as e:
            raise RuntimeError(
                f"GrammarValidator failed to initialize GrammarCompiler: {e}"
            ) from e

    # -- persistent sandbox worker pool ------------------------------------- #

    def _compile_in_worker(self, kind: str, spec_str: str) -> bool:
        """Compile with independent checkout and execution budgets.

        A checked-out worker is always either returned healthy or retired. Queue/compile
        timeouts, transport failures, and Python MemoryError exceptions are
        transient unavailable outcomes and are never cached as invalid input. A worker that
        reports resource exhaustion is retired after replying.
        """
        key = (kind, spec_str)
        self._raise_if_crash_circuit_open(key)
        if self._closed:
            raise GrammarCheckUnavailable("grammar sandbox is closed")
        checkout_deadline = time.monotonic() + self._queue_timeout_s
        queue_wait_s = 0.0
        last_error: Exception | None = None
        owned_worker: tuple[Any, Any, BinaryIO] | None = None
        reuse_worker = False
        self._ensure_pool()

        def checkout_failure(message: str) -> GrammarCheckUnavailable:
            with self._pool_lock:
                unavailable = self._live == 0 and bool(self._last_spawn_error)
                spawn_error = self._last_spawn_error
            if unavailable:
                return GrammarCheckUnavailable(
                    f"grammar sandbox unavailable: {spawn_error}"
                )
            return GrammarCheckOverloaded(message)

        def retire_owned() -> None:
            nonlocal owned_worker
            worker = owned_worker
            owned_worker = None
            if worker is not None:
                self._retire(*worker)

        def release_owned() -> None:
            nonlocal owned_worker
            worker = owned_worker
            owned_worker = None
            if worker is None:
                return
            proc, conn, _ = worker
            try:
                healthy = proc is not None and proc.is_alive()
            except Exception:
                healthy = False
            with self._pool_lock:
                return_to_pool = healthy and not self._closed
                if return_to_pool:
                    self._idle.put(worker)
            if not return_to_pool:
                self._retire(*worker)

        try:
            while True:
                remaining = checkout_deadline - time.monotonic()
                if remaining <= 0:
                    detail = (
                        f" after worker error: {last_error}"
                        if last_error is not None
                        else ""
                    )
                    raise checkout_failure(
                        f"no idle sandbox worker within {self._queue_timeout_s:g}s{detail}"
                    )
                try:
                    checkout_started = time.monotonic()
                    owned_worker = self._idle.get(timeout=remaining)
                    queue_wait_s += time.monotonic() - checkout_started
                except queue.Empty as e:
                    queue_wait_s += time.monotonic() - checkout_started
                    raise checkout_failure(
                        f"no idle sandbox worker within {self._queue_timeout_s:g}s"
                    ) from e

                proc, conn, fault_file = owned_worker
                try:
                    alive = proc is not None and proc.is_alive()
                except Exception:
                    alive = False
                if not alive:
                    exit_detail = _describe_worker_exit(proc)
                    fault_trace = _read_worker_fault_trace(fault_file)
                    logger.warning(
                        _with_worker_fault_trace(
                            _with_request_id(
                                "GrammarValidator: sandbox worker died while idle "
                                f"({exit_detail})"
                            ),
                            fault_trace,
                        )
                    )
                    retire_owned()
                    continue

                # Queue time is no longer relevant after checkout: this worker gets a full
                # compile budget even if checkout completed on the queue-timeout boundary.
                with internal_span(
                    "rtp_llm.frontend.xgrammar_compile", grammar_kind=kind
                ) as span:
                    compile_started = time.monotonic()
                    try:
                        conn.send((kind, spec_str))
                    except (EOFError, OSError, BrokenPipeError, ValueError) as e:
                        last_error = e
                        if span is not None:
                            span.finish(error=e)
                        retire_owned()  # the spec never landed, so this is infrastructure-only
                        continue

                    if not conn.poll(self._compile_timeout_s):
                        # A partial thread-pool startup in xgrammar 0.2.9 can hang at
                        # RLIMIT_AS. Inspect the worker before retiring its process.
                        if self._sandbox_address_space_exhausted(proc.pid):
                            raise GrammarCheckOverloaded(
                                "sandbox grammar compiler exhausted its address space"
                            )
                        logger.warning(
                            _with_request_id(
                                f"GrammarValidator: sandbox compile timed out after {self._compile_timeout_s:g}s; retiring the worker"
                            )
                        )
                        raise GrammarCheckTimeout("sandbox grammar compile timed out")

                    try:
                        reply = conn.recv()
                    except (EOFError, OSError, BrokenPipeError, ValueError) as e:
                        exit_detail = _describe_worker_exit(proc)
                        native_crash = _worker_died_from_signal(proc)
                        fault_trace = _read_worker_fault_trace(fault_file)
                        if native_crash:
                            self._record_native_crash(key)
                        logger.warning(
                            _with_worker_fault_trace(
                                _with_request_id(
                                    "GrammarValidator: sandbox worker died or disconnected while "
                                    f"compiling this spec ({exit_detail}; transport_error={e}); "
                                    "treating the result as transient"
                                ),
                                fault_trace,
                            )
                        )
                        raise GrammarCheckUnavailable(
                            f"sandbox worker unavailable while compiling grammar ({exit_detail})"
                        ) from e

                    if (
                        not isinstance(reply, tuple)
                        or len(reply) != 3
                        or not isinstance(reply[0], _WorkerStatus)
                        or not isinstance(reply[1], bool)
                        or not isinstance(reply[2], str)
                    ):
                        raise GrammarCheckUnavailable(
                            f"invalid sandbox worker reply: {reply!r}"
                        )

                    status, retire_after_reply, compile_error = reply
                    compile_ms = (time.monotonic() - compile_started) * 1000.0
                    error_log = f" error={compile_error}" if compile_error else ""
                    logger.debug(
                        _with_request_id(
                            "GrammarValidator sandbox compile finished "
                            f"kind={kind} result={status.value} "
                            f"queue_ms={queue_wait_s * 1000.0:.3f} "
                            f"compile_ms={compile_ms:.3f}{error_log}"
                        )
                    )
                    if status is _WorkerStatus.OVERLOADED:
                        detail = compile_error or "worker resources exhausted"
                        raise GrammarCheckOverloaded(
                            f"sandbox grammar compiler overloaded: {detail}"
                        )
                    if status is _WorkerStatus.UNAVAILABLE:
                        detail = compile_error or "worker runtime failure"
                        raise GrammarCheckUnavailable(
                            f"sandbox grammar compiler unavailable: {detail}"
                        )
                    reuse_worker = not retire_after_reply
                    if status is _WorkerStatus.INVALID:
                        raise GrammarCompilationError(
                            compile_error or "sandbox compiler rejected the grammar"
                        )
                    return status is _WorkerStatus.VALID
        finally:
            # Covers future early returns/exceptions: checkout ownership must never vanish.
            if reuse_worker:
                release_owned()
            elif owned_worker is not None:
                retire_owned()

    def close(self) -> None:
        """Stop idle workers and prevent any background replacement from restarting them."""
        with self._close_lock:
            with self._pool_lock:
                if self._closed:
                    return
                self._closed = True
                self._pool_target = 0
                replacement_timer = self._replacement_timer
                self._replacement_timer = None
                coordinator_thread = self._coordinator_thread
            if replacement_timer is not None:
                replacement_timer.cancel()
            if (
                coordinator_thread is not None
                and coordinator_thread is not threading.current_thread()
            ):
                coordinator_thread.join(timeout=self._compile_timeout_s + 1.0)
            while True:
                try:
                    worker = self._idle.get_nowait()
                except queue.Empty:
                    break
                self._retire(*worker)

    def _retire(self, proc: Any, conn: Any, fault_file: BinaryIO | None = None) -> None:
        """Kill a dead/bad worker and schedule a bounded-rate replacement."""
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        _terminate_and_join_process(proc)
        if fault_file is not None:
            try:
                fault_file.close()
            except Exception:
                pass
        with self._pool_lock:
            self._live = max(0, self._live - 1)
        self._ensure_pool()

    def _schedule_replacement_locked(self, delay_s: float) -> None:
        if self._closed or self._replacement_timer is not None:
            return
        timer = threading.Timer(delay_s, self._replacement_timer_fired)
        timer.name = "grammar-sandbox-replacement-backoff"
        timer.daemon = True
        self._replacement_timer = timer
        timer.start()

    def _replacement_timer_fired(self) -> None:
        with self._pool_lock:
            self._replacement_timer = None
        self._ensure_pool()

    def _ensure_pool(self) -> None:
        """Top up the pool through one coordinator, backing off failed replacements."""
        with self._pool_lock:
            if self._closed or self._coordinator_running:
                return
            deficit = self._pool_target - self._live - self._spawning
            if deficit <= 0:
                return
            delay_s = self._replacement_not_before - time.monotonic()
            if delay_s > 0:
                self._schedule_replacement_locked(delay_s)
                return
            self._spawning += deficit
            self._coordinator_running = True
            coordinator = threading.Thread(
                target=self._spawn_many,
                args=(deficit,),
                name="grammar-sandbox-coordinator",
                daemon=True,
            )
            self._coordinator_thread = coordinator
            coordinator.start()

    def _spawn_many(self, count: int) -> None:
        unattempted = 0
        try:
            for index in range(count):
                if not self._spawn_one():
                    unattempted = count - index - 1
                    break
        finally:
            with self._pool_lock:
                if unattempted:
                    self._spawning = max(0, self._spawning - unattempted)
                self._coordinator_running = False
                self._coordinator_thread = None
            self._ensure_pool()

    def _spawn_one(self) -> bool:
        """Spawn one worker and return whether it joined the idle pool."""
        proc = None
        parent_conn = None
        child_conn = None
        fault_file: BinaryIO | None = None
        try:
            parent_conn, child_conn = self._mp.Pipe()
            fault_file = tempfile.TemporaryFile(
                mode="w+b", prefix="rtp_llm_xgrammar_fault_"
            )
            proc = self._mp.Process(
                target=_spawned_sandbox_worker,
                args=(
                    child_conn,
                    self._worker_tokenizer_info_json,
                    self._worker_grammar_config,
                    self._worker_admission_config,
                    self._worker_memory_limit_bytes,
                    _DeferredDupFd(fault_file.fileno()),
                ),
                name="grammar-sandbox-worker",
                daemon=True,
            )
            proc.start()
            child_conn.close()  # parent keeps only its end -> sees EOF when worker dies
            child_conn = None
            if not parent_conn.poll(self._compile_timeout_s):
                raise TimeoutError("worker readiness handshake timed out")
            handshake = parent_conn.recv()
            if not isinstance(handshake, tuple) or len(handshake) not in (2, 3):
                raise RuntimeError(f"unexpected handshake {handshake!r}")
            tag, ok = handshake[:2]
            if tag != "__ready__":
                raise RuntimeError(f"unexpected handshake tag {tag!r}")
            if not ok:
                detail = f": {handshake[2]}" if len(handshake) == 3 else ""
                raise RuntimeError(
                    f"sandbox worker failed to initialize its compiler backend{detail}"
                )
            with self._pool_lock:
                self._spawning = max(0, self._spawning - 1)
                accepted = not self._closed
                if accepted:
                    self._live += 1
                    self._replacement_failures = 0
                    self._replacement_not_before = 0.0
                    self._last_spawn_error = ""
                    self._idle.put((proc, parent_conn, fault_file))
                    proc = parent_conn = fault_file = None  # pool owns them now
            if not accepted:
                raise RuntimeError("grammar sandbox closed during worker startup")
            logger.debug("GrammarValidator sandbox worker ready (backend=on)")
            return True
        except Exception as e:
            with self._pool_lock:
                self._spawning = max(0, self._spawning - 1)
                if not self._closed:
                    self._replacement_failures += 1
                    backoff_step = min(self._replacement_failures - 1, 16)
                    delay_s = min(
                        _REPLACEMENT_BACKOFF_INITIAL_S * (2**backoff_step),
                        _REPLACEMENT_BACKOFF_MAX_S,
                    )
                    self._replacement_not_before = time.monotonic() + delay_s
                    self._last_spawn_error = str(e) or type(e).__name__
            for conn in (parent_conn, child_conn):
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
            _terminate_and_join_process(proc)
            exit_detail = _describe_worker_exit(proc) if proc is not None else ""
            fault_trace = _read_worker_fault_trace(fault_file)
            detail = f"; {exit_detail}" if exit_detail else ""
            logger.warning(
                _with_worker_fault_trace(
                    f"GrammarValidator: sandbox worker spawn failed ({e}{detail}); "
                    "retrying with backoff",
                    fault_trace,
                )
            )
            if fault_file is not None:
                try:
                    fault_file.close()
                except Exception:
                    pass
            return False

    def _worker_loop(self, conn: Any) -> None:
        """Spawned worker: announce its local compiler, then serve compile requests.

        A bad-case compile may SIGSEGV this process. The parent always treats process
        death as transient infrastructure failure and never caches it as a rejection.
        """
        backend_ready = self._backend is not None
        # A deliberately small inherited or configured limit may still fit the request.
        # Only preempt compilation when a worker has lost headroom since it became ready.
        had_headroom_at_start = not self._sandbox_address_space_exhausted()
        try:
            conn.send(("__ready__", backend_ready))
        except (EOFError, OSError):
            return
        if not backend_ready:
            return
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                return
            try:
                kind, spec_str = msg
            except Exception:
                continue
            status = _WorkerStatus.INVALID
            exit_after_reply = False
            compile_error = ""
            try:
                self._worker_fault_file.seek(0)
                self._worker_fault_file.truncate(0)
            except (OSError, ValueError):
                pass
            try:
                if had_headroom_at_start and self._sandbox_address_space_exhausted():
                    raise MemoryError("sandbox worker address space exhausted")
                self._compile(kind, spec_str)
                status = _WorkerStatus.VALID
            except Exception as e:
                status, exit_after_reply, compile_error = _compile_exception_reply(e)
                if not exit_after_reply and self._sandbox_address_space_exhausted():
                    # This worker is at its RLIMIT_AS cap: every later compile of any
                    # grammar fails the same way, so retire it instead of returning a
                    # verdict that would keep a spent worker in the pool.
                    status = _WorkerStatus.OVERLOADED
                    exit_after_reply = True
                    compile_error = (
                        f"{compile_error} (sandbox worker address space exhausted)"
                    )
            try:
                conn.send((status, exit_after_reply, compile_error))
            except (EOFError, OSError):
                return
            if exit_after_reply:
                return

    # -- helpers ------------------------------------------------------------ #

    @staticmethod
    def _current_vsz_bytes(pid: int = 0) -> int:
        """Return the current virtual address space (VmSize) of a worker."""
        with open(f"/proc/{pid or 'self'}/statm") as f:
            return int(f.read().split()[0]) * resource.getpagesize()

    @classmethod
    def _set_worker_memory_limit(cls, headroom_bytes: int) -> None:
        """Cap this initialized worker without relaxing an inherited address-space limit."""
        if headroom_bytes > 0:
            cap = cls._current_vsz_bytes() + headroom_bytes
            inherited, _ = resource.getrlimit(resource.RLIMIT_AS)
            if inherited != resource.RLIM_INFINITY:
                cap = min(cap, inherited)
            resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    # A worker this close to its RLIMIT_AS cap cannot complete a meaningful compile,
    # and stays unusable for every later grammar, so it must be replaced rather than
    # kept in the pool.
    _ADDRESS_SPACE_RETIRE_MARGIN_BYTES = 64 * 1024 * 1024

    def _sandbox_address_space_exhausted(self, pid: int = 0) -> bool:
        """Return whether this worker is close enough to its RLIMIT_AS cap to be spent."""
        try:
            soft, _ = resource.prlimit(pid, resource.RLIMIT_AS)
            if soft == resource.RLIM_INFINITY:
                return False
            return (
                self._current_vsz_bytes(pid) + self._ADDRESS_SPACE_RETIRE_MARGIN_BYTES
                >= soft
            )
        except Exception:
            return False

    @staticmethod
    @functools.lru_cache(maxsize=1)
    def _xgrammar() -> Any:
        """The xgrammar module if importable, else None (memoized)."""
        try:
            import xgrammar as xgr

            return xgr
        except Exception:
            # Not just ImportError: xgrammar's tvm-ffi loader raises RuntimeError
            # (or OSError from dlopen) when libxgrammar_bindings.so is not
            # locatable, e.g. in bazel runfiles layouts.
            return None

    @staticmethod
    def _as_nonempty_dict(payload: str | dict) -> dict | None:
        """Parse a JSON string (or accept a dict) to a non-empty dict, else None."""
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except Exception:
                return None
        if not isinstance(payload, dict) or len(payload) == 0:
            return None
        return payload

    # -- shape checks (pure; never build/compile a grammar) ----------------- #

    @staticmethod
    def _has_oversized_min_length(node: Any) -> bool:
        """Return whether any nested JSON value requests ``minLength > 128``.

        Large minimum string lengths currently make xgrammar bitmask generation
        pathologically slow. Keep this admission guard until the upstream issue is
        fixed: https://github.com/mlc-ai/xgrammar/issues/805.
        """
        if isinstance(node, dict):
            min_length = node.get("minLength")
            if (
                isinstance(min_length, (int, float))
                and not isinstance(min_length, bool)
                and min_length > 128
            ):
                return True
            return any(
                GrammarValidator._has_oversized_min_length(value)
                for value in node.values()
            )
        if isinstance(node, list):
            return any(
                GrammarValidator._has_oversized_min_length(value) for value in node
            )
        return False

    @staticmethod
    def validate_json_schema(json_schema: str | dict) -> bool:
        """Return whether the schema parses and is valid Draft 7 JSON Schema.

        Feature support is checked by the native xgrammar trial compile at the
        ``compile`` and ``sandbox`` levels.
        """
        schema = GrammarValidator._as_nonempty_dict(json_schema)
        if schema is None:
            return False
        try:
            Draft7Validator.check_schema(schema)
        except Exception:
            return False
        if GrammarValidator._has_oversized_min_length(schema):
            return False
        return True

    @staticmethod
    def check_structural_tag(structural_tag: str | dict) -> bool:
        """Validate a structural_tag payload without compiling. Legacy structures/triggers
        form gets a hand-rolled check; the new format form is validated against xgrammar's
        own pydantic model (falls back to _check_structural_format without xgrammar)."""
        structural_tag = GrammarValidator._as_nonempty_dict(structural_tag)
        if structural_tag is None:
            return False
        if GrammarValidator._has_oversized_min_length(structural_tag):
            return False

        if structural_tag.get("structures") is not None:  # legacy form
            structures = structural_tag.get("structures")
            triggers = structural_tag.get("triggers")
            if not isinstance(structures, list) or len(structures) == 0:
                return False
            if not isinstance(triggers, list) or len(triggers) == 0:
                return False
            for structure in structures:
                if not isinstance(structure, dict):
                    return False
                if not isinstance(structure.get("begin"), str) or not isinstance(
                    structure.get("end"), str
                ):
                    return False
                schema = structure.get("schema")
                if schema is not None and not GrammarValidator.validate_json_schema(
                    schema
                ):
                    return False
            return True

        # New form: prefer xgrammar's pydantic validator; fall back without xgrammar.
        xgr = GrammarValidator._xgrammar()
        if xgr is not None:
            try:
                xgr.StructuralTag.model_validate(structural_tag)
                return True
            except Exception:
                return False

        fmt = structural_tag.get("format")
        if not isinstance(fmt, dict):
            return False
        return GrammarValidator._check_structural_format(fmt)

    @staticmethod
    def _check_structural_format(fmt: Any) -> bool:
        """Recursively validate a structural-tag format dict (fallback when xgrammar is
        unavailable). Mirrors xgrammar's format types; inner schemas go through validate_json_schema.
        """
        if not isinstance(fmt, dict):
            return False
        fmt_type = fmt.get("type")
        if not isinstance(fmt_type, str):
            return False

        if fmt_type in {"json_schema", "qwen_xml_parameter"}:
            schema = fmt.get("json_schema")
            return schema is None or GrammarValidator.validate_json_schema(schema)
        if fmt_type in {
            "const_string",
            "any_text",
            "token",
            "exclude_token",
            "any_tokens",
            "grammar",
            "regex",
        }:
            return True
        if fmt_type in {"tag", "optional", "plus", "star", "repeat"}:
            content = fmt.get("content")
            return content is None or GrammarValidator._check_structural_format(content)
        if fmt_type in {"sequence", "or"}:
            elements = fmt.get("elements")
            if not isinstance(elements, list) or len(elements) == 0:
                return False
            return all(GrammarValidator._check_structural_format(e) for e in elements)
        if fmt_type in {
            "triggered_tags",
            "token_triggered_tags",
            "tags_with_separator",
        }:
            tags = fmt.get("tags")
            if not isinstance(tags, list) or len(tags) == 0:
                return False
            return all(GrammarValidator._check_structural_format(t) for t in tags)
        if fmt_type in {"dispatch", "token_dispatch"}:
            return True  # version-specific layout; accept structurally in this fallback
        return False  # unknown -> reject


def _spawned_sandbox_worker(
    conn: Any,
    tokenizer_info_json: str,
    grammar_config: GrammarConfig,
    admission_config: GrammarAdmissionConfig,
    worker_memory_limit_bytes: int,
    fault_trace_fd: Any,
) -> None:
    """Spawn entry point: construct all Python/xgrammar state inside the child."""
    fault_file: BinaryIO | None = None
    try:
        _configure_xgrammar_sandbox_core_dump_for_current_process()
        fault_file = os.fdopen(fault_trace_fd.detach(), "wb", buffering=0)
        os.dup2(fault_file.fileno(), 2)
        _enable_worker_faulthandler(fault_file)
        # Do not call GrammarValidator.__init__ here: the public validator always owns a
        # sandbox pool, while a worker only needs its local compiler and request loop.
        validator = GrammarValidator.__new__(GrammarValidator)
        validator._initialize_compiler(
            tokenizer_info_json, grammar_config, admission_config
        )
        # Include the initialized compiler in the baseline. A worker that cannot
        # install its limit must fail the startup handshake before serving requests.
        validator._set_worker_memory_limit(worker_memory_limit_bytes)
        validator._worker_fault_file = fault_file
    except BaseException as e:
        try:
            detail = f"{type(e).__name__}: {e}"[:512]
            conn.send(("__ready__", False, detail))
        except (EOFError, OSError):
            pass
        finally:
            conn.close()
            if fault_file is not None:
                faulthandler.disable()
                fault_file.close()
        return

    try:
        validator._worker_loop(conn)
    finally:
        conn.close()
        faulthandler.disable()
        fault_file.close()
