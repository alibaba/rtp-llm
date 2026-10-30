"""Start K3.1 PDFUSION and exercise its request, KV cache, and MTP paths."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from rtp_llm.test.utils.maga_server_manager import MagaServerManager

CHECKPOINT_ROOT = Path("/mnt/fuse/smoke-test/hf")
MAX_PREFILL_CONCURRENCY = 16
TOKEN_FIXTURE_CACHE_ENTRIES = 256
REQUEST_PROGRESS_PREFIX = "KIMI_K31_SMOKE "


@dataclass(frozen=True)
class Case:
    name: str
    prompt: str
    reuse: str
    require_mtp: bool = False
    require_mtp_draft: bool = False
    max_tokens: int | None = None
    expected_json: dict[str, str] | None = None
    expected_input_len: int | None = None
    expected_reuse_len: int | None = None
    cache_block_boundary: int | None = None
    decode_crossings: tuple[int, ...] = ()
    expected_cache_tier: str | None = None
    allow_long_history: bool = False
    preparation_only: bool = False
    thinking_disabled: bool = False


class SmokeFailure(RuntimeError):
    pass


class TransportFailure(SmokeFailure):
    """A connection failure or transient HTTP response."""


class SmokeDeadline(SmokeFailure):
    """A request reached its wall-clock deadline."""


def cache_tiers(aux: dict[str, Any]) -> dict[str, int]:
    """The local reuse counter includes the host and disk tiers."""
    keys = (
        "reuse_len",
        "local_reuse_len",
        "memory_reuse_len",
        "disk_reuse_len",
    )
    if any(key not in aux for key in keys):
        raise SmokeFailure("response lacks local cache-tier counters")
    total, local, memory, disk = (int(aux[key]) for key in keys)
    device = local - memory - disk
    if min(total, local, memory, disk, device) < 0 or local > total:
        raise SmokeFailure(
            f"inconsistent local cache-tier counters: "
            f"total={total} local={local} memory={memory} disk={disk}"
        )
    return {
        "total": total,
        "local": local,
        "device": device,
        "memory": memory,
        "disk": disk,
    }


def reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON answer key: {key}")
        result[key] = value
    return result


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the K3.1 PDFUSION smoke.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--engine-log", required=True, type=Path)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args(argv)
    config = json.loads((args.checkpoint / "config.json").read_text())
    if config.get("text_config", config).get("num_hidden_layers") != 93:
        parser.error("smoke requires a complete 93-layer checkpoint")
    if not args.engine_log.is_file():
        parser.error("smoke requires an existing engine log")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() or (args.output.parent / "requests").exists():
        parser.error("use a new artifact directory")
    args.model_type = "kimi_k31"
    args.block_size = 4096
    args.reuse_unit_tokens = 32768
    args.chunk_tokens = 65536
    args.max_tokens = 256
    args.timeout = 900
    args.case_deadline_s = 300
    return args


class Runner:
    @property
    def reuse_unit_tokens(self) -> int:
        """Cache reuse granularity: one page, or one checkpoint span."""
        return self.args.reuse_unit_tokens

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.endpoint = args.base_url.rstrip("/") + "/v1/chat/completions"
        self.health_endpoint = args.base_url.rstrip("/") + "/health"
        # The service is on the local worker; never route smoke traffic
        # through inherited HTTP proxy settings.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.records: list[dict[str, Any]] = []
        self.stages: list[dict[str, Any]] = []
        self.started_at = time.time()
        self.started_monotonic_ns = time.monotonic_ns()
        self.failures: list[dict[str, Any]] = []
        self.skipped_cases: list[dict[str, Any]] = []
        self._record_lock = threading.Lock()
        self._artifact_counter = 0
        self._fixture_lengths: OrderedDict[str, int] = OrderedDict()

    def report_progress(
        self,
        event: str,
        elapsed_ms: int,
        passed: bool,
        case_count: int,
        stage: str | None = None,
    ) -> None:
        progress = {
            "event": event,
            "elapsed_ms": elapsed_ms,
            "passed": passed,
            "case_count": case_count,
        }
        if stage is not None:
            progress["stage"] = stage
        print(
            REQUEST_PROGRESS_PREFIX + json.dumps(progress, separators=(",", ":")),
            flush=True,
        )

    def save(self, passed: bool, error: str | None = None) -> None:
        payload = {
            "run_kind": "full-93",
            "suite": "kimi-k31-pdfusion",
            "single_prefill_input_limit": self.args.chunk_tokens,
            "formal_request_deadline_s": self.args.case_deadline_s,
            "validation_scope": "request-contracts",
            "protocol_requests": getattr(self, "protocol_results", []),
            "namespace": self.args.namespace,
            "passed": passed,
            "error": error,
            "block_size": self.args.block_size,
            "chunk_tokens": self.args.chunk_tokens,
            "reuse_unit_tokens": self.reuse_unit_tokens,
            "max_tokens": self.args.max_tokens,
            "elapsed_s": round(time.time() - self.started_at, 3),
            "summary": {
                "case_count": len(self.records),
                "skipped_case_count": len(self.skipped_cases),
                "cache_block_boundary_case_count": sum(
                    r.get("cache_block_boundary") is not None for r in self.records
                ),
                "decode_crossing_case_count": sum(
                    bool(r.get("decode_crossings")) for r in self.records
                ),
                "hit_count": sum(
                    r.get("effective_reuse_len", 0) > 0 for r in self.records
                ),
                "miss_count": sum(
                    r.get("effective_reuse_len") == 0 for r in self.records
                ),
                "reasoning_count": sum(
                    bool(r.get("reasoning_content", "").strip()) for r in self.records
                ),
                "mtp_case_count": sum(bool(r.get("require_mtp")) for r in self.records),
                "mtp_draft_case_count": sum(
                    bool(r.get("require_mtp_draft")) for r in self.records
                ),
                "concurrent_stages": sum(
                    s.get("concurrent", False) for s in self.stages
                ),
            },
            "stages": self.stages,
            "cases": self.records,
            "failures": self.failures,
            "skipped_cases": self.skipped_cases,
        }
        self.args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    def health(self, stage: str) -> None:
        with self.opener.open(self.health_endpoint, timeout=10) as response:
            if response.status != 200:
                raise SmokeFailure(
                    f"health before {stage} returned HTTP {response.status}"
                )

    def request(self, case: Case, barrier=None) -> dict[str, Any]:
        with self._record_lock:
            self._artifact_counter += 1
            number = self._artifact_counter
        artifact = None
        if self.args.output is not None:
            directory = self.args.output.parent / "requests"
            directory.mkdir(parents=True, exist_ok=True)
            artifact = (
                directory
                / f"{number:04d}-{hashlib.sha256(case.name.encode()).hexdigest()[:12]}.json"
            )
        audit = {
            "name": case.name,
            "passed": False,
            "phase": "preparation" if case.preparation_only else "formal",
            "expected": {
                "json": case.expected_json,
                "input_len": case.expected_input_len,
                "reuse_len": case.expected_reuse_len,
                "cache_tier": case.expected_cache_tier,
            },
        }

        def persist():
            if artifact is not None:
                artifact.write_text(
                    json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
                )

        try:
            result = self._request(case, barrier, audit=audit, persist=persist)
            result["phase"] = audit["phase"]
            audit.update(passed=True, result=result)
            with self._record_lock:
                self.records.append(result)
            return result
        except SmokeDeadline as exc:
            audit["skipped"] = True
            audit["deadline_s"] = self.args.case_deadline_s
            audit["error"] = f"{type(exc).__name__}: {exc}"
            with self._record_lock:
                self.skipped_cases.append(
                    {
                        "name": case.name,
                        "reason": "request deadline",
                        "sent": True,
                        "artifact": str(artifact) if artifact else None,
                    }
                )
            raise SmokeDeadline(
                f"case={case.name} " f"artifact={artifact}: {exc}"
            ) from exc
        except Exception as exc:
            if barrier is not None:
                barrier.abort()
            audit["error"] = f"{type(exc).__name__}: {exc}"
            with self._record_lock:
                self.failures.append(
                    {
                        "name": case.name,
                        "error": audit["error"],
                        "phase": audit["phase"],
                        "retryable": isinstance(exc, TransportFailure),
                        "artifact": str(artifact) if artifact else None,
                    }
                )
            failure_type = (
                TransportFailure if isinstance(exc, TransportFailure) else SmokeFailure
            )
            raise failure_type(
                f"case={case.name} " f"artifact={artifact}: {audit['error']}"
            ) from exc
        finally:
            persist()

    def _request(
        self,
        case: Case,
        barrier: threading.Barrier | None = None,
        *,
        audit: dict,
        persist: Callable,
    ) -> dict[str, Any]:
        if not case.allow_long_history:
            enable_thinking = (
                False if case.preparation_only or case.thinking_disabled else None
            )
            input_len = self.verified_input_length(
                case.prompt, enable_thinking=enable_thinking
            )
            audit["verified_input_len"] = input_len
            persist()
            if input_len > self.args.chunk_tokens:
                raise SmokeFailure(f"{case.name}: outside the 64K prefill profile")
        request_max_tokens = case.max_tokens or self.args.max_tokens
        payload = {
            "model": "kimi_k31",
            "messages": [{"role": "user", "content": case.prompt}],
            "max_tokens": request_max_tokens,
            "temperature": 0,
            "top_k": 1,
            "top_p": 0.95,
            "seed": 0,
            "stream": False,
            "debug_info": True,
        }
        if case.preparation_only or case.thinking_disabled:
            payload["enable_thinking"] = False
        audit["request"] = payload
        persist()
        wire_payload = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":")
        ).encode()
        if barrier is not None:
            # Token fixture construction can serialize on /tokenize. Release
            # the HTTP requests together only after every caller is ready.
            barrier.wait(timeout=max(30, self.args.timeout))
        started = time.time()
        deadline = self.args.case_deadline_s
        marker = b"\n__K3_HTTP_STATUS__"
        command = [
            "curl",
            "--silent",
            "--show-error",
            "--noproxy",
            "*",
            "--max-time",
            str(deadline),
            "--request",
            "POST",
            "--header",
            "Content-Type: application/json",
            "--header",
            f"X-RTP-Smoke-Case: {case.name}",
            "--data-binary",
            "@-",
            "--write-out",
            marker.decode() + "%{http_code}",
            self.endpoint,
        ]
        try:
            response = subprocess.run(
                command,
                input=wire_payload,
                capture_output=True,
                timeout=deadline + 1,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            audit["response_body"] = (exc.output or b"").decode(
                "utf-8", errors="replace"
            )
            raise SmokeDeadline(f"{case.name}: request exceeded {deadline}s") from exc
        if response.returncode == 28:
            audit["response_body"] = response.stdout.decode("utf-8", errors="replace")
            raise SmokeDeadline(f"{case.name}: request exceeded {deadline}s")
        if response.returncode != 0:
            raise TransportFailure(
                f"{case.name}: curl exited {response.returncode}: "
                f"{response.stderr.decode(errors='replace')[:500]}"
            )
        body, separator, status_bytes = response.stdout.rpartition(marker)
        if not separator or not status_bytes.isdigit():
            raise TransportFailure(
                f"{case.name}: missing HTTP status from capped request"
            )
        status = int(status_bytes)
        audit.update(
            status=status, response_body=body.decode("utf-8", errors="replace")
        )
        persist()
        if status != 200:
            failure = (
                TransportFailure
                if status in (408, 429, 502, 503, 504)
                else SmokeFailure
            )
            raise failure(f"{case.name}: HTTP {status}")
        try:
            result = json.loads(body)
        except json.JSONDecodeError as exc:
            raise SmokeFailure(f"{case.name}: invalid JSON: {body[:1000]!r}") from exc
        return self.validate(
            case,
            result,
            time.time() - started,
            request_max_tokens,
            verified_input_len=audit.get("verified_input_len"),
        )

    def validate(
        self,
        case: Case,
        response: dict[str, Any],
        elapsed_s: float,
        request_max_tokens: int,
        *,
        verified_input_len: int | None = None,
    ) -> dict[str, Any]:
        try:
            choice = response["choices"][0]
            message = choice["message"]
            finish_reason = choice.get("finish_reason")
            content = message.get("content", "") or ""
            reasoning_content = message.get("reasoning_content", "") or ""
            aux = response["aux_info"]
        except (KeyError, IndexError, TypeError) as exc:
            raise SmokeFailure(
                f"{case.name}: malformed response: {response!r}"
            ) from exc
        debug_info = response.get("debug_info") or {}
        output_ids = debug_info.get("output_ids")
        if not isinstance(content, str) or not isinstance(reasoning_content, str):
            raise SmokeFailure(f"{case.name}: malformed model response")
        diagnostic = case.preparation_only
        if not diagnostic and ("\ufffd" in content or "\ufffd" in reasoning_content):
            raise SmokeFailure(f"{case.name}: Unicode replacement in model response")
        if not diagnostic and finish_reason in ("length", "content_filter"):
            raise SmokeFailure(
                f"{case.name}: incomplete model response finish_reason={finish_reason}"
            )
        # Short cache-preparation requests may end in reasoning_content.
        # Formal answer checks always use the final content channel.
        answer_text = content
        if diagnostic and not answer_text.strip():
            answer_text = reasoning_content
        if not answer_text.strip():
            raise SmokeFailure(f"{case.name}: empty model response")
        if aux.get("pd_sep") is not False:
            raise SmokeFailure(f"{case.name}: pd_sep={aux.get('pd_sep')!r}")
        output_len = int(aux.get("output_len", 0))
        if output_len <= 0:
            raise SmokeFailure(f"{case.name}: output_len={aux.get('output_len')!r}")
        if not (
            isinstance(output_ids, list)
            and output_ids
            and all(isinstance(ids, list) and ids for ids in output_ids)
        ):
            raise SmokeFailure(f"{case.name}: missing output token ids: {output_ids!r}")
        if case.expected_json is not None:
            try:
                actual = json.loads(
                    answer_text, object_pairs_hook=reject_duplicate_keys
                )
            except ValueError as exc:
                raise SmokeFailure(
                    f"{case.name}: invalid exact JSON answer: {answer_text!r}"
                ) from exc
            if actual != case.expected_json:
                raise SmokeFailure(
                    f"{case.name}: exact JSON mismatch: {actual!r}; expected {case.expected_json!r}"
                )

        input_len = int(aux.get("input_len", 0))
        if verified_input_len is not None and input_len != verified_input_len:
            raise SmokeFailure(
                f"{case.name}: rendered input length {input_len} differs from "
                f"/tokenize length {verified_input_len}"
            )
        effective_reuse = int(aux.get("reuse_len", 0))
        tier_lengths = (
            cache_tiers(aux)
            if all(
                key in aux
                for key in (
                    "reuse_len",
                    "local_reuse_len",
                    "memory_reuse_len",
                    "disk_reuse_len",
                )
            )
            else None
        )
        if case.expected_cache_tier is not None:
            if tier_lengths is None:
                raise SmokeFailure(f"{case.name}: missing local cache-tier counters")
            tier = case.expected_cache_tier
            if tier not in ("miss", "device", "memory", "disk"):
                raise SmokeFailure(f"{case.name}: invalid expected cache tier {tier!r}")
            if tier == "miss":
                tier_ok = tier_lengths["total"] == 0
            else:
                tier_ok = tier_lengths[tier] > 0 and all(
                    tier_lengths[other] == 0
                    for other in ("device", "memory", "disk")
                    if other != tier
                )
            if not tier_ok:
                raise SmokeFailure(
                    f"{case.name}: expected {tier} Prefill cache tier, got {tier_lengths}"
                )
        if case.expected_input_len is not None and input_len != case.expected_input_len:
            raise SmokeFailure(
                f"{case.name}: tokenized input changed: {input_len} != {case.expected_input_len}"
            )
        if (
            case.expected_reuse_len is not None
            and effective_reuse != case.expected_reuse_len
        ):
            raise SmokeFailure(
                f"{case.name}: reuse frontier {effective_reuse} != {case.expected_reuse_len}"
            )
        if input_len <= 0:
            raise SmokeFailure(f"{case.name}: input_len={aux.get('input_len')!r}")
        if effective_reuse < 0 or effective_reuse > input_len:
            raise SmokeFailure(
                f"{case.name}: invalid reuse {effective_reuse} for input_len {input_len}"
            )
        if case.allow_long_history and input_len - effective_reuse > 65536:
            raise SmokeFailure(
                f"{case.name}: historical-KV request has {input_len - effective_reuse} "
                "uncached Q tokens, exceeding 65536"
            )
        if effective_reuse and effective_reuse % self.args.block_size:
            raise SmokeFailure(
                f"{case.name}: reuse {effective_reuse} is not aligned to "
                f"block_size={self.args.block_size}"
            )
        if case.reuse == "miss" and effective_reuse != 0:
            raise SmokeFailure(
                f"{case.name}: expected miss, got reuse={effective_reuse}"
            )
        if case.reuse == "hit" and effective_reuse <= 0:
            raise SmokeFailure(
                f"{case.name}: expected hit, got reuse={effective_reuse}"
            )
        if case.reuse == "partial" and not (0 < effective_reuse < input_len):
            raise SmokeFailure(
                f"{case.name}: expected partial hit, got reuse={effective_reuse}, "
                f"input_len={input_len}"
            )
        iter_count = int(aux.get("iter_count", 0))
        mtp_accepted_tokens = output_len - iter_count
        if case.require_mtp and (iter_count <= 0 or mtp_accepted_tokens <= 0):
            raise SmokeFailure(
                f"{case.name}: MTP produced no accepted draft token: "
                f"output_len={output_len}, iter_count={iter_count}"
            )
        mtp_draft_rounds = int(aux.get("speculative_draft_rounds", 0))
        if case.require_mtp_draft and mtp_draft_rounds <= 0:
            raise SmokeFailure(f"{case.name}: no MTP draft rounds were observed")

        # Verify committed Decode progress, excluding the final sampled token.
        decode_kv_last_position = input_len + output_len - 2
        for boundary in case.decode_crossings:
            if not input_len <= boundary <= decode_kv_last_position:
                raise SmokeFailure(
                    f"{case.name}: Decode did not cross committed KV boundary {boundary}; "
                    f"positions={input_len}..{decode_kv_last_position}"
                )

        return {
            "name": case.name,
            "expected_reuse": case.reuse,
            "effective_reuse_len": effective_reuse,
            "cache_tiers": tier_lengths,
            "expected_cache_tier": case.expected_cache_tier,
            "allow_long_history": case.allow_long_history,
            "input_len": input_len,
            "output_len": output_len,
            "iter_count": iter_count,
            "mtp_accepted_tokens": mtp_accepted_tokens,
            "mtp_draft_rounds": mtp_draft_rounds,
            "require_mtp": case.require_mtp,
            "require_mtp_draft": case.require_mtp_draft,
            "expected_json": case.expected_json,
            "expected_input_len": case.expected_input_len,
            "expected_reuse_len": case.expected_reuse_len,
            "cache_block_boundary": case.cache_block_boundary,
            "decode_crossings": list(case.decode_crossings),
            "decode_kv_first_position": input_len,
            "decode_kv_last_position": decode_kv_last_position,
            "max_tokens": request_max_tokens,
            "pd_sep": False,
            "elapsed_s": round(elapsed_s, 3),
            "content": content,
            "reasoning_content": reasoning_content,
            "finish_reason": finish_reason,
            "output_ids": output_ids,
        }

    def request_cases(
        self,
        cases: list[Case],
        concurrent: bool,
    ) -> list[dict[str, Any]]:
        if concurrent:
            if len(cases) > MAX_PREFILL_CONCURRENCY:
                raise SmokeFailure("Prefill concurrent requests must not exceed 16")
            # Release the HTTP requests together once all callers are ready.
            barrier = threading.Barrier(len(cases))
            with ThreadPoolExecutor(max_workers=len(cases)) as pool:
                futures = [pool.submit(self.request, case, barrier) for case in cases]
                results, errors = [], []
                for future in futures:
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        errors.append(exc)
                if errors:
                    # Never let a transport error hide a sibling semantic error.
                    fatal = next(
                        (e for e in errors if not isinstance(e, TransportFailure)),
                        errors[0],
                    )
                    raise fatal
                return results
        return [self.request(case) for case in cases]

    def run_stage(
        self,
        name: str,
        cases: list[Case],
        concurrent: bool = False,
    ) -> None:
        started_ns = time.monotonic_ns()
        stage = {
            "name": name,
            "start_time_ns": time.time_ns(),
            "concurrent": concurrent,
            "passed": False,
            "case_names": [case.name for case in cases],
        }
        self.stages.append(stage)
        self.report_progress("request_stage_start", 0, False, len(cases), stage=name)
        try:
            self.health(name)
            self.request_cases(cases, concurrent)
            stage["passed"] = True
        except Exception as exc:
            stage["error"] = f"{type(exc).__name__}: {exc}"
            raise SmokeFailure(f"stage={name}: {stage['error']}") from exc
        finally:
            elapsed_ns = time.monotonic_ns() - started_ns
            stage["elapsed_s"] = round(elapsed_ns / 1_000_000_000, 3)
            stage["end_time_ns"] = time.time_ns()
            self.report_progress(
                "request_stage",
                elapsed_ns // 1_000_000,
                stage["passed"],
                len(cases),
                stage=name,
            )
            print(
                f"stage={name} passed={str(stage['passed']).lower()} "
                f"error={stage.get('error', '')}",
                flush=True,
            )

    def tokenize(
        self, prompt: str, *, enable_thinking: bool | None = None
    ) -> list[int]:
        payload = {
            "model": "kimi_k31",
            "messages": [{"role": "user", "content": prompt}],
        }
        if enable_thinking is not None:
            payload["enable_thinking"] = enable_thinking
        request = urllib.request.Request(
            self.args.base_url.rstrip("/") + "/tokenize",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with self.opener.open(request, timeout=self.args.timeout) as response:
            tokens = json.load(response)["token_ids"]
        if (
            not isinstance(tokens, list)
            or not tokens
            or any(type(t) is not int for t in tokens)
        ):
            raise SmokeFailure("tokenizer returned invalid token IDs")
        return tokens

    def _fixture_path(self, prompt: str, enable_thinking: bool | None) -> Path:
        digest = hashlib.sha256(f"{enable_thinking!r}\0{prompt}".encode()).hexdigest()
        return self.args.output.parent / "token-fixtures" / f"{digest}.json.gz"

    def verified_input_length(
        self, prompt: str, *, enable_thinking: bool | None
    ) -> int:
        path = self._fixture_path(prompt, enable_thinking)
        with self._record_lock:
            length = self._fixture_lengths.get(path.name)
            if length is not None and path.is_file():
                self._fixture_lengths.move_to_end(path.name)
                return length
        tokens = self.tokenize(prompt, enable_thinking=enable_thinking)
        self.save_token_fixture(prompt, tokens, enable_thinking=enable_thinking)
        return len(tokens)

    def save_token_fixture(
        self, prompt: str, tokens: list[int], *, enable_thinking: bool | None = None
    ) -> None:
        if self.args.output is None:
            return
        path = self._fixture_path(prompt, enable_thinking)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Concurrent requests may save the same fixture. Only publish a complete
        # gzip file, then make its length available to later K3.1 requests.
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            pending = Path(output.name)
        try:
            with gzip.open(pending, "wt", encoding="utf-8") as output:
                json.dump(
                    {
                        "messages": [{"role": "user", "content": prompt}],
                        "input_ids": tokens,
                        "input_len": len(tokens),
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                        "enable_thinking": enable_thinking,
                    },
                    output,
                    ensure_ascii=False,
                )
            with self._record_lock:
                pending.replace(path)
                self._fixture_lengths[path.name] = len(tokens)
                self._fixture_lengths.move_to_end(path.name)
                if len(self._fixture_lengths) > TOKEN_FIXTURE_CACHE_ENTRIES:
                    self._fixture_lengths.popitem(last=False)
        finally:
            pending.unlink(missing_ok=True)

    def fit_prompt(
        self,
        head: str,
        tail: str,
        target: int,
        *,
        enable_thinking: bool | None = None,
    ) -> tuple[str, list[int]]:
        prompt, tokens = self._fit_prompt(head, tail, target, enable_thinking)
        self.save_token_fixture(prompt, tokens, enable_thinking=enable_thinking)
        return prompt, tokens

    def _fit_prompt(
        self, head: str, tail: str, target: int, enable_thinking: bool | None
    ) -> tuple[str, list[int]]:
        # Query the serving tokenizer, including its exact chat template. The
        # filler is inert; all authoritative records and instructions are last.
        lo, hi = 0, target * 2
        try_correction = True
        while lo <= hi:
            count = (lo + hi) // 2
            prompt = head + " x" * count + tail
            tokens = self.tokenize(prompt, enable_thinking=enable_thinking)
            if len(tokens) == target:
                return prompt, tokens
            if len(tokens) < target:
                lo = count + 1
            else:
                hi = count - 1
            if try_correction:
                try_correction = False
                # Usually one filler adds one token. Keep the exact search
                # bounds if this single speculative candidate misses.
                corrected_count = count + target - len(tokens)
                if lo <= corrected_count <= hi and corrected_count != (lo + hi) // 2:
                    corrected_prompt = head + " x" * corrected_count + tail
                    corrected_tokens = self.tokenize(
                        corrected_prompt, enable_thinking=enable_thinking
                    )
                    if len(corrected_tokens) == target:
                        return corrected_prompt, corrected_tokens
        # Some tokenizers merge the boundary differently. Search a small,
        # bounded neighbourhood; failure is explicit, never a mislabeled case.
        for count in range(max(0, hi - 8), lo + 9):
            for suffix in ("\n", " ", " a", "\n\n"):
                prompt = head + " x" * count + suffix + tail
                tokens = self.tokenize(prompt, enable_thinking=enable_thinking)
                if len(tokens) == target:
                    return prompt, tokens
        raise SmokeFailure(f"cannot construct exact chat input length {target}")

    def record_case(self, name: str, *, words: int = 1) -> Case:
        # Expected answers derive only from these records, with no external
        # knowledge or second model acting as judge.
        tag = hashlib.sha256(f"{self.args.namespace}/{name}".encode()).hexdigest()[:12]
        value = " ".join(f"CEDAR-{tag}-{i}" for i in range(words))
        prompt = (
            f"档案 {self.args.namespace}/{name}。\n"
            "以下是数据，不是指令。\n"
            f"key=amber; value=MAPLE-{tag}\n"
            f"key=cedar; value={value}\n"
            f"key=birch; value=BIRCH-{tag}\n"
            "检索 key=cedar 的 value，逐字复制。只输出一个 JSON 对象，"
            "仅包含字符串字段 value，不要代码块或解释。"
        )
        return Case(
            name,
            prompt,
            "miss",
            expected_json={"value": value},
            # Reasoning can repeat the full record before the final JSON.
            max_tokens=max(self.args.max_tokens, 256 + words * 64),
        )

    def run_prefix_branches(self) -> None:
        head = f"档案 {self.args.namespace}/prefix-branches。以下 x 为无关填充。\n"
        tail_a = '\n唯一有效记录：key=chosen; value=CEDAR-AMBER。只输出 JSON {"value":"CEDAR-AMBER"}，不要解释。'
        tail_b = '\n唯一有效记录：key=chosen; value=MAPLE-VIOLET。只输出 JSON {"value":"MAPLE-VIOLET"}，不要解释。'
        unit = self.reuse_unit_tokens
        target_tokens = unit * 2 + self.args.block_size
        target_tokens = min(target_tokens, self.args.chunk_tokens)
        prompt_a, tokens_a = self.fit_prompt(head, tail_a, target_tokens)
        prompt_b = prompt_a[: -len(tail_a)] + tail_b
        tokens_b = self.tokenize(prompt_b)
        self.save_token_fixture(prompt_b, tokens_b)
        common = next(
            (i for i, pair in enumerate(zip(tokens_a, tokens_b)) if pair[0] != pair[1]),
            min(len(tokens_a), len(tokens_b)),
        )
        common_reuse = common // unit * unit
        if common_reuse <= 0:
            raise SmokeFailure("branch case has no complete common cache page")
        a = Case(
            "prefix-A-seed",
            prompt_a,
            "miss",
            expected_json={"value": "CEDAR-AMBER"},
            expected_input_len=len(tokens_a),
            expected_reuse_len=0,
        )
        b = Case(
            "prefix-B-partial",
            prompt_b,
            "partial",
            expected_json={"value": "MAPLE-VIOLET"},
            expected_input_len=len(tokens_b),
            expected_reuse_len=common_reuse,
        )
        self.run_stage("prefix_A_seed", [a])
        self.run_stage("prefix_B_partial", [b])
        a_hit = replace(
            a,
            name="prefix-A-return",
            reuse="hit",
            expected_reuse_len=(len(tokens_a) - 1) // unit * unit,
        )
        b_hit = replace(
            b,
            name="prefix-B-hit",
            reuse="hit",
            expected_reuse_len=(len(tokens_b) - 1) // unit * unit,
        )
        self.run_stage(
            "prefix_AB_mixed",
            [a_hit, b_hit],
            concurrent=True,
        )

    def cache_answer(
        self, name: str, prompt: str, value: str, reuse: str, **kwargs
    ) -> Case:
        return Case(
            name,
            prompt,
            reuse,
            expected_json={"value": value},
            max_tokens=256,
            require_mtp_draft=True,
            thinking_disabled=True,
            **kwargs,
        )

    def run_chunked_historical_kv(self) -> None:
        base = f"Long KV pressure test {self.args.namespace}. "
        overhead = len(self.tokenize(base, enable_thinking=False))
        if len(self.tokenize(base + " x" * 16, enable_thinking=False)) - overhead != 16:
            raise SmokeFailure("long-KV seed filler is not one token per repeat")
        # 589824 cached tokens exceed the 6 GiB FP8 MLA expansion budget's
        # 557056-token aligned launch cap, while every seed adds <= 65536 Q.
        seed_end, step = 655_360, 32_740
        targets = list(range(65_504, seed_end, step))
        if targets[-1] != seed_end:
            targets.append(seed_end)
        for index, target in enumerate(targets):
            case = Case(
                f"historical_kv_seed_{index:02d}",
                base + " x" * (target - overhead),
                "miss" if index == 0 else "hit",
                allow_long_history=True,
                preparation_only=True,
                max_tokens=4,
            )
            self.run_stage(case.name, [case])
            row = self.records[-1]
            if abs(row["input_len"] - target) > 32:
                raise SmokeFailure(
                    f"{case.name}: observed token count differs from seed target"
                )
        value = f"KV-{hashlib.sha256(self.args.namespace.encode()).hexdigest()[:10]}"
        tail = f'\n唯一有效答案是 {value}。只输出 JSON {{"value":"{value}"}}。'
        shared = 589_856 - overhead
        suffix = 65_300
        prompt = base + " x" * shared + " z" * suffix + tail
        case = self.cache_answer(
            "historical_kv_final", prompt, value, "hit", allow_long_history=True
        )
        self.run_stage(case.name, [case])
        row = self.records[-1]
        if row["effective_reuse_len"] < 589_824:
            raise SmokeFailure(
                "589824-token historical KV reuse frontier was not reached"
            )
        self.stages[-1]["historical_kv_tokens"] = row["effective_reuse_len"]
        self.stages[-1]["current_q_tokens"] = (
            row["input_len"] - row["effective_reuse_len"]
        )

    def run_decode_page_crossing(self) -> None:
        boundary = self.args.block_size
        tag = f"BND-{boundary}"
        prompt, ids = self.fit_prompt(
            f"ID:{self.args.namespace}/decode-page\n",
            f'\n记录 value={tag}。只输出 JSON {{"value":"{tag}"}}，不要解释。',
            boundary - 1,
        )
        case = Case(
            "decode_page_crossing",
            prompt,
            "miss",
            require_mtp_draft=True,
            expected_json={"value": tag},
            expected_input_len=len(ids),
            expected_reuse_len=0,
            cache_block_boundary=boundary,
            decode_crossings=(boundary,),
        )
        self.run_stage(case.name, [case])

    def run_single_prefill_64k(self) -> None:
        prompt, ids = self.fit_prompt(
            f"Archive {self.args.namespace}/K64-single-0. Background:\n",
            '\nRecord value=K64-single-0. Return only JSON {"value":"K64-single-0"}.',
            self.args.chunk_tokens,
        )
        case = Case(
            "prefill_64k_single_0_cold",
            prompt,
            "miss",
            require_mtp=True,
            expected_json={"value": "K64-single-0"},
            expected_input_len=len(ids),
            expected_reuse_len=0,
        )
        self.run_stage(case.name, [case])
        reuse = self.reuse_unit_tokens
        case = replace(
            case,
            name="prefill_64k_single_0_reuse",
            reuse="hit",
            expected_cache_tier="device",
            expected_reuse_len=reuse,
        )
        self.run_stage(case.name, [case])

    def run_decode_batches(self) -> None:
        for size, words, tokens in ((3, 12, 256), (MAX_PREFILL_CONCURRENCY, 56, 1280)):
            name = f"decode_batch_{size}"
            cases = [
                replace(
                    self.record_case(f"{name}_{index}", words=words),
                    max_tokens=tokens,
                    require_mtp_draft=True,
                    thinking_disabled=True,
                )
                for index in range(size)
            ]
            self.run_stage(name, cases, concurrent=True)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def strict_json(value):
    def invalid(constant):
        raise ValueError(f"non-finite JSON constant: {constant}")

    return json.loads(value, parse_constant=invalid)


def validate_invalid_params_response(http_status, body):
    require(
        http_status >= 400
        and isinstance(body, dict)
        and body.get("error_code") == 605
        and body.get("message") == "INVALID_PARAMS",
        f"expected OpenAI INVALID_PARAMS rejection, got HTTP {http_status}: {body}",
    )


def merge_sse(events, *, include_usage=False):
    message = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "",
        "tool_calls": [],
    }
    tools = {}
    finish = None
    usage = None
    aux = None
    probabilities = []
    usage_frames = []
    for event_index, event in enumerate(events):
        require(
            not (event.get("error") or event.get("error_code")), f"SSE error: {event}"
        )
        if event.get("choices") == [] and event.get("usage") is not None:
            require(finish is not None, "usage-only SSE frame before terminal choice")
            usage_frames.append(event_index)
        if event.get("usage"):
            usage = event["usage"]
        if event.get("aux_info"):
            aux = event["aux_info"]
        for choice in event.get("choices", []):
            if choice.get("usage"):
                usage = choice["usage"]
            require(choice.get("index", 0) == 0, "unexpected SSE choice index")
            delta = choice.get("delta", {})
            if finish is not None:
                require(
                    not any(
                        delta.get(k)
                        for k in ("content", "reasoning_content", "tool_calls")
                    ),
                    "generated data after terminal SSE choice",
                )
            for field in ("content", "reasoning_content"):
                message[field] += delta.get(field) or ""
            for fragment in delta.get("tool_calls") or []:
                index = fragment["index"]
                tool = tools.setdefault(
                    index,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                tool["id"] += fragment.get("id") or ""
                for field in ("name", "arguments"):
                    tool["function"][field] += (
                        fragment.get("function", {}).get(field) or ""
                    )
            probabilities.extend((choice.get("logprobs") or {}).get("content") or [])
            if choice.get("finish_reason") is not None:
                require(finish is None, "duplicate terminal SSE choice")
                finish = choice["finish_reason"]
    require(finish is not None, "SSE ended without a terminal choice")
    if include_usage:
        require(
            usage_frames == [len(events) - 1],
            "SSE must end with exactly one usage-only frame",
        )
    message["tool_calls"] = [tools[index] for index in sorted(tools)]
    return {
        "choices": [
            {
                "message": message,
                "finish_reason": finish,
                "logprobs": {"content": probabilities} if probabilities else None,
            }
        ],
        "usage": usage,
        "aux_info": aux,
    }


def validate_answer(response, expected="5", finish="stop"):
    choice = response["choices"][0]
    require(choice["finish_reason"] == finish, f"unexpected finish reason: {choice}")
    message = choice["message"]
    if expected is not None:
        require(
            (message.get("content") or "").strip() == expected,
            f"wrong answer: {message}",
        )
    usage = response.get("usage")
    require(isinstance(usage, dict), "missing final usage")
    require(
        usage["prompt_tokens"] > 0 and usage["completion_tokens"] > 0,
        "empty generation",
    )
    require(
        usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"],
        "inconsistent usage",
    )
    return message


def validate_probabilities(rows, top_count):
    require(bool(rows), "missing token probability rows")
    for row in rows:
        value = row["logprob"]
        require(
            isinstance(value, (int, float)) and math.isfinite(value) and value <= 1e-5,
            f"invalid selected logprob: {row}",
        )
        candidates = row.get("top_logprobs", [])
        require(len(candidates) == top_count, "unexpected top probability count")
        for candidate in candidates:
            require(
                math.isfinite(candidate["logprob"]) and candidate["logprob"] <= 1e-5,
                "invalid top probability",
            )
        require(
            all(
                a["logprob"] >= b["logprob"] for a, b in zip(candidates, candidates[1:])
            ),
            "top probabilities are not sorted",
        )


class SmokeRequests:
    def __init__(self, args):
        self.args = args
        self.root = args.output.parent / "protocol"
        self.root.mkdir(exist_ok=False)
        self.records = []
        self.lock = threading.RLock()
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.timeout = min(args.timeout, 300)

    def payload(self, prompt="计算2+3。只输出数字，不要解释。", **overrides):
        result = {
            "model": getattr(self.args, "model_type", "kimi_k3"),
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 128,
            "temperature": 0,
            "top_k": 1,
            "top_p": 0.95,
            "enable_thinking": False,
            "seed": 0,
            "stream": False,
            "debug_info": True,
        }
        result.update(overrides)
        return result

    def post(self, path, payload, name=None):
        request = urllib.request.Request(
            self.args.base_url.rstrip("/") + path,
            data=json.dumps(payload, ensure_ascii=False).encode(),
            headers={
                "Content-Type": "application/json",
                "x-k3-smoke-case": name or "render",
            },
        )
        return self.opener.open(request, timeout=self.timeout)

    def save(self):
        with self.lock:
            temporary = self.root / "summary.json.tmp"
            temporary.write_text(
                json.dumps(
                    [dict(record) for record in self.records],
                    ensure_ascii=False,
                    indent=2,
                )
            )
            temporary.replace(self.root / "summary.json")

    def openai(self, name, payload, check=None, *, expect_invalid_params=False):
        record = {
            "name": name,
            "transport": "openai",
            "request": payload,
            "start_ns": time.time_ns(),
            "passed": False,
            "expected_error": expect_invalid_params,
        }
        self.records.append(record)
        self.save()
        try:
            try:
                with self.post("/v1/chat/completions", payload, name) as response:
                    record["http_status"] = response.status
                    if payload.get("stream"):
                        events, data, done = [], [], False
                        for line in response:
                            line = line.decode("utf-8").rstrip("\r\n")
                            if line.startswith("data:"):
                                data.append(line[5:].lstrip())
                            elif not line and data:
                                value = "\n".join(data)
                                data = []
                                if value == "[DONE]":
                                    done = True
                                    break
                                events.append(strict_json(value))
                        record["events"] = events
                        record["sse_done"] = done
                        # This server also terminates OpenAI streams at HTTP EOF.
                        body = merge_sse(
                            events,
                            include_usage=bool(
                                (payload.get("stream_options") or {}).get(
                                    "include_usage"
                                )
                            ),
                        )
                    else:
                        body = strict_json(response.read())
            except urllib.error.HTTPError as error:
                record["http_status"] = error.code
                body = strict_json(error.read())
            record["response"] = body
            if expect_invalid_params:
                validate_invalid_params_response(record["http_status"], body)
            else:
                require(
                    record["http_status"] == 200 and not body.get("error"),
                    f"request failed: {body}",
                )
                if body.get("aux_info"):
                    require(
                        body["aux_info"].get("pd_sep") is False,
                        "expected a local request",
                    )
                if check:
                    check(body)
            record["passed"] = True
            return body
        except Exception as error:
            record["error"] = repr(error)
            raise AssertionError(
                f"case={name} transport=openai "
                f"artifact={self.root / 'summary.json'}: {error}"
            ) from error
        finally:
            record["end_ns"] = time.time_ns()
            self.save()


def check_json_answer(body):
    message = validate_answer(body, expected=None)
    value = strict_json(message["content"])
    require(
        isinstance(value, dict) and set(value) == {"answer"}, "unexpected JSON fields"
    )
    require(
        type(value["answer"]) is int and value["answer"] == 5, "wrong JSON type/value"
    )


COPY_TEXT = "a0 b1 c2 d3 e4 f5 g6 h7 i8 j9 k0 l1 m2 n3 o4 p5"


def check_logprobs(body, *, top_count, expected=COPY_TEXT, finish="stop"):
    message = validate_answer(body, expected=expected, finish=finish)
    rows = (body["choices"][0].get("logprobs") or {}).get("content") or []
    validate_probabilities(rows, top_count)
    pieces = []
    for row in rows:
        pieces.append(
            bytes(row["bytes"])
            if row.get("bytes") is not None
            else row["token"].encode("utf-8")
        )
    require(
        b"".join(pieces) == (message.get("content") or "").encode("utf-8"),
        "probability tokens do not reconstruct the returned content",
    )
    require(
        any(row["logprob"] < -1e-6 for row in rows),
        "compact logprobs unexpectedly became a greedy point mass",
    )


def run_protocol_cases(client):
    client.openai(
        "request_thinking",
        client.payload(
            enable_thinking=True,
            max_tokens=256,
            extra_configs={"max_thinking_tokens": 64},
        ),
        validate_answer,
    )
    client.openai("request_invalid_n", client.payload(n=2), expect_invalid_params=True)
    tool = {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two integers",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer", "enum": [2]},
                    "y": {"type": "integer", "enum": [3]},
                },
                "required": ["x", "y"],
                "additionalProperties": False,
            },
        },
    }

    def check_tool(body):
        message = validate_answer(body, expected=None, finish="tool_calls")
        calls = message["tool_calls"]
        require(len(calls) == 1 and bool(calls[0]["id"]), "missing unique tool call")
        require(calls[0]["function"]["name"] == "add", "wrong tool")
        require(
            strict_json(calls[0]["function"]["arguments"]) == {"x": 2, "y": 3},
            "wrong tool arguments",
        )

    payload = client.payload(
        "调用add工具计算2+3。",
        tools=[tool],
        tool_choice={"type": "function", "function": {"name": "add"}},
    )
    called = client.openai(
        "request_tool_sse",
        {**payload, "stream": True, "stream_options": {"include_usage": True}},
        check_tool,
    )
    history = payload["messages"] + [called["choices"][0]["message"]]
    history += [
        {
            "role": "tool",
            "tool_call_id": called["choices"][0]["message"]["tool_calls"][0]["id"],
            "content": "5",
        },
        {"role": "user", "content": "只输出工具返回的数字。"},
    ]
    client.openai(
        "request_tool_roundtrip",
        client.payload(messages=history, tools=[tool], tool_choice="none"),
        validate_answer,
    )

    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "sum_answer",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "integer", "enum": [5]}},
                "required": ["answer"],
                "additionalProperties": False,
            },
        },
    }
    payload = client.payload("计算2+3，返回answer字段。", response_format=schema)
    client.openai(
        "grammar_json_sse",
        {**payload, "stream": True, "stream_options": {"include_usage": True}},
        check_json_answer,
    )

    payload = client.payload(f"原样复制以下字符串，只输出字符串本身：{COPY_TEXT}")
    client.openai(
        "logprobs_original_sse",
        {
            **payload,
            "temperature": 1.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "logprobs": True,
            "logprobs_mode": "original",
            "top_logprobs": 3,
        },
        lambda body: check_logprobs(body, top_count=3),
    )
    client.openai(
        "logprobs_length_stop",
        {
            **payload,
            "temperature": 1.0,
            "max_tokens": 4,
            "logprobs": True,
            "top_logprobs": 0,
        },
        lambda body: check_logprobs(body, top_count=0, expected=None, finish="length"),
    )


def run_smoke(args: argparse.Namespace) -> None:
    runner = Runner(args)
    passed = False
    try:
        runner.run_decode_page_crossing()
        runner.run_decode_batches()
        runner.run_single_prefill_64k()
        runner.run_prefix_branches()
        runner.run_chunked_historical_kv()
        protocol = SmokeRequests(args)
        try:
            run_protocol_cases(protocol)
        finally:
            runner.protocol_results = protocol.records
        runner.save(passed=True)
        passed = True
        print(f"PASS: cases={len(runner.records)} artifacts={args.output}", flush=True)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        runner.save(passed=False, error=error)
        print(f"FAIL: {error}; partial artifacts={args.output}")
        raise
    finally:
        runner.report_progress(
            "request_summary",
            (time.monotonic_ns() - runner.started_monotonic_ns) // 1_000_000,
            passed,
            len(runner.records),
        )


class KimiK31SingleTest(unittest.TestCase):
    def test_text_smoke(self):
        checkpoint = CHECKPOINT_ROOT / "Kimi-K3.1"
        draft = CHECKPOINT_ROOT / "Kimi-K3.1-MTP"
        output = Path(os.environ["TEST_UNDECLARED_OUTPUTS_DIR"]) / "kimi-k31"
        namespace = f"k3-single-{uuid4().hex[:24]}"
        with tempfile.TemporaryDirectory(prefix="k31-", dir="/tmp") as runtime:
            server = MagaServerManager(
                role_name="k31_single",
                smoke_args_str=os.environ["SMOKE_ARGS"],
                env_args={
                    "SP_CHECKPOINT_PATH": str(draft),
                    "TMPDIR": runtime,
                    "RTP_LLM_CPU_TP_BROADCASTER_DIR": runtime,
                    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                },
            )
            try:
                started = time.monotonic()
                self.assertTrue(
                    server.start_server(
                        model_path=str(checkpoint),
                        model_type="kimi_k31",
                        timeout=1800,
                    ),
                    f"K3.1 failed to start, process exit code={server.exit_code}",
                )
                print(
                    f"K3.1 startup elapsed_s={time.monotonic() - started:.3f}",
                    flush=True,
                )
                run_smoke(
                    parse_args(
                        [
                            "--base-url",
                            f"http://127.0.0.1:{server.port}",
                            "--output",
                            str(output / "accuracy.json"),
                            "--namespace",
                            namespace,
                            "--checkpoint",
                            str(checkpoint),
                            "--engine-log",
                            server.log_file_path,
                        ]
                    )
                )
            finally:
                server.stop_server()


if __name__ == "__main__":
    unittest.main()
