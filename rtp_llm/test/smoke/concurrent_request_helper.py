"""Reusable concurrent streaming request helpers for custom_smoke_test cases."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import unittest

import requests

from rtp_llm.server.request_headers import QOS_PRIORITY_HEADER

PRIORITY_PREEMPTED_ERROR_CODE = 8429


def parse_stream_line(raw_line: str) -> Optional[Dict[str, Any]]:
    line = raw_line.strip()
    if line.startswith("data:"):
        line = line[5:].strip()
    if not line or line.lower() == "[done]":
        return None
    try:
        parsed = json.loads(line)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def is_preempted_result(result: Mapping[str, Any]) -> bool:
    return str(result.get("error_code")) == str(PRIORITY_PREEMPTED_ERROR_CODE)


def manager_log_files(manager: Any) -> List[Path]:
    log_path = getattr(manager, "log_file_path", None)
    return sorted(Path(log_path).parent.glob("*.log")) if log_path else []


def manager_log_offsets(manager: Any) -> Dict[Tuple[int, int], int]:
    offsets = {}
    for path in manager_log_files(manager):
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue  # The log rotated after glob().
        offsets[(stat.st_dev, stat.st_ino)] = stat.st_size
    return offsets


def read_manager_logs(manager: Any, offsets: Optional[Mapping[Tuple[int, int], int]] = None) -> str:
    chunks = []
    for path in manager_log_files(manager):
        try:
            with path.open("rb") as log:
                stat = os.fstat(log.fileno())
                offset = offsets.get((stat.st_dev, stat.st_ino), 0) if offsets else 0
                if offset <= stat.st_size:
                    log.seek(offset)
                chunks.append(log.read().decode("utf-8", errors="ignore"))
        except FileNotFoundError:
            continue
    return "\n".join(chunks)


def stream_request(
    port: int,
    label: str,
    prompt: str,
    max_new_tokens: int,
    *,
    priority: Optional[int] = None,
    headers: Optional[Mapping[str, str]] = None,
    first_chunk_event: Optional[threading.Event] = None,
    extra_generate_config: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
    timeout: float = 300.0,
) -> Dict[str, Any]:
    req_headers = dict(headers) if headers else {}
    if priority is not None:
        req_headers[QOS_PRIORITY_HEADER] = str(priority)
    gen_cfg: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": max_new_tokens,
        "top_k": 1,
        "top_p": 1.0,
        "reuse_cache": False,
        "aux_info": True,
        **(extra_generate_config or {}),
    }
    res: Dict[str, Any] = {
        "label": label,
        "http_status": None,
        "finished": False,
        "error_code": None,
        "error_message": None,
        "chunks": 0,
        "raw_tail": "",
    }
    try:
        with requests.Session() as session:
            session.trust_env = False
            with session.post(
                f"http://127.0.0.1:{port}/",
                json={"prompt": prompt, "yield_generator": True, "generate_config": gen_cfg},
                headers=req_headers,
                stream=True,
                timeout=timeout,
            ) as resp:
                res["http_status"] = resp.status_code
                if resp.status_code != 200:
                    res["raw_tail"] = resp.text[-500:]
                    parsed = parse_stream_line(resp.text)
                    if parsed:
                        res["error_code"] = parsed.get("error_code")
                        res["error_message"] = parsed.get("message") or parsed.get("error_message")
                    return res

                for line in resp.iter_lines(chunk_size=1, decode_unicode=True):
                    if not line:
                        continue
                    res["raw_tail"] = line[-500:]
                    parsed = parse_stream_line(line)
                    if not parsed:
                        continue
                    if parsed.get("error_code"):
                        res["error_code"] = parsed.get("error_code")
                        res["error_message"] = parsed.get("message") or parsed.get("error_message")
                        break
                    res["chunks"] += 1
                    if first_chunk_event and not first_chunk_event.is_set():
                        first_chunk_event.set()
                    if parsed.get("finished") is True:
                        res["finished"] = True
    except Exception as exc:
        res["error_message"] = str(exc)
    finally:
        if first_chunk_event and not first_chunk_event.is_set():
            first_chunk_event.set()
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{label}.concurrent.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    return res


def run_concurrent_requests(
    port: int,
    initial_requests: Sequence[Dict[str, Any]],
    *,
    followup_requests: Sequence[Dict[str, Any]] = (),
    extra_generate_config: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
    start_timeout_s: float = 120.0,
    request_timeout_s: float = 180.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run ``initial_requests`` concurrently; optionally wait for first chunks then run ``followup_requests``."""
    events = [threading.Event() for _ in initial_requests]
    workers = max(1, len(initial_requests) + len(followup_requests))

    def _submit(pool: ThreadPoolExecutor, req: Dict[str, Any], evt: Optional[threading.Event]):
        cfg = {**(extra_generate_config or {}), **(req.get("extra_generate_config") or {})} or None
        return pool.submit(
            stream_request,
            port,
            req["label"],
            req["prompt"],
            req["max_new_tokens"],
            priority=req.get("priority"),
            headers=req.get("headers"),
            first_chunk_event=evt,
            extra_generate_config=cfg,
            output_dir=output_dir,
            timeout=request_timeout_s,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        init_futs = [_submit(pool, req, events[i]) for i, req in enumerate(initial_requests)]
        if followup_requests:
            for i, ev in enumerate(events):
                if not ev.wait(timeout=start_timeout_s):
                    raise TimeoutError(f"Stream {initial_requests[i]['label']!r} did not emit first chunk")
        follow_futs = [_submit(pool, req, None) for req in followup_requests]
        return (
            [f.result(timeout=request_timeout_s) for f in init_futs],
            [f.result(timeout=request_timeout_s) for f in follow_futs],
        )


def assert_priority_scheduler_enabled(test_case: unittest.TestCase, role_managers: Mapping[str, Any]) -> None:
    for role, manager in role_managers.items():
        test_case.assertIn(
            "create priority scheduler done",
            read_manager_logs(manager),
            f"Expected PriorityScheduler enabled by default on {role}",
        )


def assert_priority_preemption(
    test_case: unittest.TestCase,
    port: int,
    target_manager: Any,
    total_slots: int,
    *,
    all_role_managers: Optional[Mapping[str, Any]] = None,
    extra_generate_config: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
    low_tokens: int = 256,
    equal_tokens: int = 32,
    high_tokens: int = 8,
    start_timeout_s: float = 120.0,
    request_timeout_s: float = 180.0,
) -> None:
    test_case.assertGreaterEqual(total_slots, 1)
    assert_priority_scheduler_enabled(test_case, all_role_managers or {"server": target_manager})

    def _run_wave(prefix: str, init_prio: Optional[int], init_tokens: int, follow_prio: Optional[int]):
        return run_concurrent_requests(
            port,
            [
                {"label": f"{prefix}_init_{i}", "prompt": f"Request {i}: count slowly from 1 to 1000:", "max_new_tokens": init_tokens, "priority": init_prio}
                for i in range(total_slots)
            ],
            followup_requests=[
                {"label": f"{prefix}_follow", "prompt": "Reply OK:", "max_new_tokens": high_tokens, "priority": follow_prio}
            ],
            extra_generate_config=extra_generate_config,
            output_dir=output_dir,
            start_timeout_s=start_timeout_s,
            request_timeout_s=request_timeout_s,
        )

    # 1. high(90) preempts low(20)
    offsets = manager_log_offsets(target_manager)
    lows, highs = _run_wave("high_vs_low", 20, low_tokens, 90)
    test_case.assertEqual(highs[0]["http_status"], 200, highs[0])
    test_case.assertTrue(highs[0]["finished"] and highs[0]["error_code"] is None, highs[0])
    test_case.assertTrue(any(is_preempted_result(r) for r in lows), f"Expected preemption: {lows}")
    new_log = read_manager_logs(target_manager, offsets)
    test_case.assertIn("PriorityScheduler marked victim stream", new_log)
    test_case.assertIn(f"code={PRIORITY_PREEMPTED_ERROR_CODE}", new_log)

    # 2. unset (default 50) preempts low(20)
    lows2, defaults = _run_wave("default_vs_low", 20, low_tokens, None)
    test_case.assertTrue(defaults[0]["finished"] and defaults[0]["error_code"] is None, defaults[0])
    test_case.assertTrue(any(is_preempted_result(r) for r in lows2), f"Expected default(50) preemption: {lows2}")

    # 3. equal unset (50 vs 50) does not preempt
    eqs, eq_extra = _run_wave("equal_default", None, equal_tokens, None)
    for res in (*eqs, *eq_extra):
        test_case.assertTrue(res["finished"] and not is_preempted_result(res), f"Unexpected preemption: {res}")
