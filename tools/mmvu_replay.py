#!/usr/bin/env python3
"""Replay the 1,875 original Chimp MMVU multiple-choice requests locally."""

import argparse
import base64
import fcntl
import hashlib
import ipaddress
import json
import os
import re
import shlex
import subprocess
import uuid
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from http.client import HTTPException, IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROUNDS = (1, 2, 3)
VALIDATION_IDS = {f"validation_{i}" for i in range(1000)}
NUM_CHOICES = 625
BASELINE_CORRECT = 1534
SOURCE_SHA256 = "a324bf9ebb14dbf4296a53bb052de0aa5de9b06ac0fc3e14efb19fef6ac454e2"
VIDEO_PATH = re.compile(r"videos/[A-Za-z0-9_-]+/[A-Za-z0-9_-]+\.mp4")
CHOICE = re.compile(r"\{\s*([A-E])\s*\}", re.IGNORECASE)
ANSWER_LINE = re.compile(
    r"(?:(?:correct|final) answer\s*:\s*)?([A-E])\.?", re.IGNORECASE
)
IDENTITY_FIELDS = {
    "source_revision": 40,
    "source_tree_sha256": 64,
    "runtime_sha256": 64,
    "deployment_sha256": 64,
    "checkpoint_manifest_sha256": 64,
}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path, data):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(data)
    temporary.replace(path)


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def write_json(path, value):
    atomic_write(path, json_bytes(value) + b"\n")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_cases(data_dir):
    cases_file = data_dir / "cases-mcq.json"
    if sha256(data_dir / "source-mcq.json") != SOURCE_SHA256:
        raise ValueError("source manifest is not the approved Chimp 166212 snapshot")
    source = read_json(data_dir / "source-mcq.json")
    if sha256(cases_file) != source["cases_sha256"]:
        raise ValueError("inference cases differ from the frozen Chimp 166212 manifest")
    cases = read_json(cases_file)
    ids = {row["id"] for row in cases}
    if (
        len(cases) != NUM_CHOICES
        or len(ids) != NUM_CHOICES
        or not ids <= VALIDATION_IDS
    ):
        raise ValueError("expected all 625 Chimp multiple-choice IDs exactly once")
    for row in cases:
        if set(row) != {"id", "prompt", "video_path"}:
            raise ValueError(
                "inference case file may only contain ID, prompt, and video path"
            )
        if not row["prompt"].strip() or not VIDEO_PATH.fullmatch(row["video_path"]):
            raise ValueError(f"invalid prompt or media path for {row['id']}")
    return cases


def load_gold(data_dir, cases):
    gold_file = data_dir / "gold-mcq.json"
    source = read_json(data_dir / "source-mcq.json")
    if sha256(gold_file) != source["gold_sha256"]:
        raise ValueError("gold file differs from the frozen Chimp 166212 manifest")
    rows = read_json(gold_file)
    gold = {row["id"]: row for row in rows}
    if len(rows) != NUM_CHOICES or set(gold) != {row["id"] for row in cases}:
        raise ValueError("invalid gold data coverage")
    for row in rows:
        letter = row["ground_truth"]
        if letter not in {"A", "B", "C", "D", "E"} or not row["choices"].get(letter):
            raise ValueError(f"invalid correct choice for {row['id']}")
    return gold


def load_media_manifest(data_dir, cases):
    path = data_dir / "videos-manifest.json"
    source = read_json(data_dir / "source-mcq.json")
    if sha256(path) != source["videos_manifest_sha256"]:
        raise ValueError("media manifest differs from the frozen Chimp 166212 data")
    rows = read_json(path)
    manifest = {row["path"]: row for row in rows}
    referenced = {row["video_path"] for row in cases}
    if (
        len(rows) != 583
        or len(manifest) != len(rows)
        or not referenced <= set(manifest)
    ):
        raise ValueError("expected the archived Chimp videos")
    return {path: manifest[path] for path in sorted(referenced)}


def verify_media(data_dir, cases):
    manifest = load_media_manifest(data_dir, cases)
    for path, row in manifest.items():
        video = data_dir / path
        if video.stat().st_size != row["size"] or sha256(video) != row["sha256"]:
            raise ValueError(f"video checksum mismatch for {path}")
    return manifest


def verify(data_dir):
    cases = load_cases(data_dir)
    load_gold(data_dir, cases)
    manifest = verify_media(data_dir, cases)
    return {
        "questions": len(cases),
        "videos": len(manifest),
        "requests": len(cases) * len(ROUNDS),
    }


def require_local_endpoint(endpoint):
    parsed = urlsplit(endpoint)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname is None
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
        or parsed.path.rstrip("/") != "/v1"
    ):
        raise ValueError("use a local RTP-LLM OpenAI base URL ending in /v1")
    if (
        parsed.hostname != "localhost"
        and not ipaddress.ip_address(parsed.hostname).is_loopback
    ):
        raise ValueError("evaluation inference must target the local RTP-LLM service")
    return endpoint.rstrip("/") + "/chat/completions"


def make_request(case, model, video_url):
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": case["prompt"]},
                    {"type": "video_url", "video_url": {"url": video_url}},
                ],
            }
        ],
        "max_tokens": 65536,
        "temperature": 1,
        "top_p": 0.95,
        "enable_thinking": True,
        "stream": False,
    }


def current_time():
    return datetime.now(timezone.utc).isoformat()


REMOTE_PROCESS_READER = """\
import json
import sys
from pathlib import Path

stats = {}
for pid in sys.argv[1:]:
    try:
        stats[pid] = Path(f"/proc/{int(pid)}/stat").read_text(errors="replace")
    except OSError:
        stats[pid] = None
print(json.dumps(stats))
"""


def read_remote_process_stats(host, connection, pids):
    if not isinstance(connection, dict):
        raise ValueError(f"invalid SSH settings for service host {host}")
    target = connection.get("target")
    identity_file = connection.get("identity_file")
    known_hosts_file = connection.get("known_hosts_file")
    if (
        not isinstance(target, str)
        or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@:-]*", target)
        or any(
            not isinstance(path, str)
            or not Path(path).is_absolute()
            or re.search(r"""[\s"'\\%]""", path)
            for path in (identity_file, known_hosts_file)
        )
    ):
        raise ValueError(f"invalid SSH settings for service host {host}")
    command = [
        "ssh",
        "-F",
        "/dev/null",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "IdentityAgent=none",
        "-o",
        "GlobalKnownHostsFile=/dev/null",
        "-o",
        f"UserKnownHostsFile={known_hosts_file}",
        "-i",
        identity_file,
        "--",
        target,
        shlex.join(["python3", "-", *map(str, pids)]),
    ]
    try:
        result = subprocess.run(
            command,
            input=REMOTE_PROCESS_READER,
            capture_output=True,
            check=True,
            text=True,
            timeout=10,
        )
        stats = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        raise ValueError(
            f"service processes on host {host} are no longer verifiable"
        ) from None
    if not isinstance(stats, dict) or set(stats) != {str(pid) for pid in pids}:
        raise ValueError(f"service processes on host {host} are no longer verifiable")
    return stats


def check_process_stat(pid, host, stat, start_ticks):
    process = str(pid) if host is None else f"{host}:{pid}"
    try:
        fields = stat.rsplit(") ", 1)[1].split()
        current_ticks = int(fields[19])
    except (AttributeError, IndexError, ValueError) as exc:
        raise ValueError(f"service process {process} is no longer verifiable") from exc
    if current_ticks != start_ticks or fields[0] in {"Z", "X", "x"}:
        raise ValueError(f"service process {process} changed or exited")


def validate_live_identity(identity):
    processes = identity.get("service_processes", [])
    roles = {row.get("role") for row in processes}
    if roles not in (
        {"frontend", "prefill", "decode", "vit"},
        {"frontend", "pdfusion", "vit"},
    ):
        raise ValueError(
            "runtime identity must bind one topology: frontend, vit, and either "
            "prefill plus decode or pdfusion"
        )
    remote_hosts = identity.get("remote_process_hosts", {})
    if not isinstance(remote_hosts, dict):
        raise ValueError("remote_process_hosts must be a host map")
    by_host = {}
    for row in processes:
        host = row.get("host")
        if host is not None and (not isinstance(host, str) or host not in remote_hosts):
            raise ValueError("unknown service process host")
        pids = by_host.setdefault(host, {})
        pid = row.get("pid")
        start_ticks = row.get("start_time_ticks")
        if (
            type(pid) is not int
            or pid <= 0
            or pid in pids
            or type(start_ticks) is not int
        ):
            raise ValueError("invalid or duplicate service process identity")
        pids[pid] = start_ticks
    for host, pids in by_host.items():
        if host is not None:
            stats = read_remote_process_stats(host, remote_hosts[host], pids)
            for pid, start_ticks in pids.items():
                check_process_stat(pid, host, stats[str(pid)], start_ticks)
        else:
            for pid, start_ticks in pids.items():
                try:
                    stat = Path(f"/proc/{pid}/stat").read_text(errors="replace")
                except OSError as exc:
                    raise ValueError(
                        f"service process {pid} is no longer verifiable"
                    ) from exc
                check_process_stat(pid, None, stat, start_ticks)


def runtime_identity_sha256(path, check_live=False, expected_endpoint=None):
    data = path.read_bytes()
    identity = json.loads(data)
    for key, length in IDENTITY_FIELDS.items():
        value = identity.get(key)
        if (
            not isinstance(value, str)
            or re.fullmatch(rf"[a-f0-9]{{{length}}}", value) is None
        ):
            raise ValueError(
                f"runtime identity requires a {length}-digit hex field {key}"
            )
    if check_live:
        validate_live_identity(identity)
    if expected_endpoint is not None:
        frontend = identity.get("frontend_endpoint")
        if (
            not isinstance(frontend, str)
            or require_local_endpoint(frontend) != expected_endpoint
        ):
            raise ValueError(
                "request endpoint differs from the attested frontend listener"
            )
    return hashlib.sha256(data).hexdigest()


def replay_identity(data_dir, runtime_identity):
    request_contract = make_request(
        {"prompt": "<archived prompt>"}, "<served model>", "<local video>"
    )
    return {
        "evaluate_id": 166212,
        "source_sha256": sha256(data_dir / "source-mcq.json"),
        "runtime_identity_sha256": runtime_identity_sha256(runtime_identity),
        "runner_sha256": sha256(Path(__file__)),
        "request_contract_sha256": hashlib.sha256(
            json_bytes(request_contract)
        ).hexdigest(),
    }


def record_response(record, stream):
    record["http_status"] = stream.code
    record["content_type"] = stream.headers.get("Content-Type")
    incomplete = None
    try:
        body = stream.read()
    except IncompleteRead as exc:
        body = exc.partial
        incomplete = exc
        record["response_truncated"] = True
        record["response_missing_bytes"] = exc.expected
    record["response_body_sha256"] = hashlib.sha256(body).hexdigest()
    try:
        record["response_body"] = body.decode("utf-8")
    except UnicodeDecodeError:
        record["response_body_base64"] = base64.b64encode(body).decode("ascii")
    if incomplete is not None:
        raise incomplete


def read_completion(attempt):
    body = attempt["response_body"]
    if (
        hashlib.sha256(body.encode("utf-8")).hexdigest()
        != attempt["response_body_sha256"]
    ):
        raise ValueError("raw completion response checksum changed")
    reply = json.loads(body)
    (choice,) = reply["choices"]
    message = choice["message"]
    if not isinstance(message, dict):
        raise ValueError("model returned a non-object message")
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise ValueError("model returned non-text content")
    finish_reason = choice.get("finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise ValueError("model returned invalid finish reason")
    return content or "", finish_reason


def complete_attempt(endpoint, request_body, timeout, attempt):
    opener = build_opener(ProxyHandler({}), NoRedirect)
    req = Request(
        endpoint,
        data=request_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener.open(req, timeout=timeout) as stream:
            record_response(attempt, stream)
        read_completion(attempt)
    except HTTPError as exc:
        attempt["http_status"] = exc.code
        attempt["error"] = "HTTP error"
        try:
            with exc:
                record_response(attempt, exc)
        except (OSError, HTTPException) as read_error:
            attempt["response_read_error"] = type(read_error).__name__
    except URLError as exc:
        attempt["error"] = (
            "timeout" if isinstance(exc.reason, TimeoutError) else "connection error"
        )
    except TimeoutError:
        attempt["error"] = "timeout"
    except (OSError, HTTPException) as exc:
        attempt["error"] = type(exc).__name__
    except (KeyError, TypeError, ValueError):
        attempt["error"] = "malformed completion response"
    attempt["status"] = "error" if "error" in attempt else "succeeded"
    attempt["ended_at"] = current_time()


def output_path(run_dir, round_number, case_id):
    return run_dir / f"round-{round_number}" / f"{case_id}.json"


def request_path(run_dir, round_number, case_id):
    return run_dir / "requests" / f"round-{round_number}" / f"{case_id}.json"


def load_prediction(run_dir, round_number, case_id, run_sha):
    row = read_json(output_path(run_dir, round_number, case_id))
    if (
        row["round"] != round_number
        or row["id"] != case_id
        or row["run_sha256"] != run_sha
    ):
        raise ValueError(
            f"invalid persisted prediction for round {round_number} {case_id}"
        )
    request = request_path(run_dir, round_number, case_id)
    if sha256(request) != row["request_sha256"]:
        raise ValueError(
            f"invalid persisted request for round {round_number} {case_id}"
        )
    return row


def run_case(
    case,
    round_number,
    run_dir,
    run_sha,
    config,
    data_dir,
    video_sha,
    retry_failed,
    runtime_identity,
):
    case_id = case["id"]
    output = output_path(run_dir, round_number, case_id)
    request = request_path(run_dir, round_number, case_id)
    if output.exists():
        row = load_prediction(run_dir, round_number, case_id, run_sha)
        attempt = row["attempts"][-1]
        if attempt["status"] == "succeeded":
            read_completion(attempt)
            return
        if not retry_failed:
            raise RuntimeError(
                f"round {round_number} {case_id} has an unresolved attempt"
            )
        if attempt["status"] == "pending":
            attempt["status"] = "interrupted"
    else:
        rel = case["video_path"]
        video = (data_dir / rel).read_bytes()
        if hashlib.sha256(video).hexdigest() != video_sha:
            raise ValueError(f"video checksum changed for {rel}")
        video_url = "data:video/mp4;base64," + base64.b64encode(video).decode("ascii")
        atomic_write(
            request, json_bytes(make_request(case, config["model"], video_url))
        )
        row = {
            "round": round_number,
            "id": case_id,
            "run_sha256": run_sha,
            "request_sha256": sha256(request),
            "attempts": [],
        }
    if (
        runtime_identity_sha256(
            runtime_identity, check_live=True, expected_endpoint=config["endpoint"]
        )
        != config["runtime_identity_sha256"]
    ):
        raise ValueError("live deployment identity changed during inference")
    attempt = {"status": "pending", "started_at": current_time()}
    row["attempts"].append(attempt)
    write_json(output, row)
    complete_attempt(
        config["endpoint"], request.read_bytes(), config["request_timeout"], attempt
    )
    try:
        identity_matches = (
            runtime_identity_sha256(
                runtime_identity, check_live=True, expected_endpoint=config["endpoint"]
            )
            == config["runtime_identity_sha256"]
        )
        if not identity_matches:
            raise ValueError("runtime identity changed")
    except (ValueError, OSError):
        # Keep the received body for diagnosis, but never score a response
        # spanning a service restart or a change of checkpoint/runtime.
        attempt["status"] = "error"
        attempt["error"] = "deployment identity changed during request"
    write_json(output, row)
    if attempt["status"] != "succeeded":
        raise RuntimeError(f"round {round_number} {case_id}: {attempt['error']}")


def inference(
    data_dir, run_dir, runtime_identity, base_url, model, workers, timeout, retry_failed
):
    cases = load_cases(data_dir)
    endpoint = require_local_endpoint(base_url)
    runtime_identity_sha256(
        runtime_identity, check_live=True, expected_endpoint=endpoint
    )
    manifest = verify_media(data_dir, cases)
    provenance = {
        **replay_identity(data_dir, runtime_identity),
        "model": model,
        "endpoint": endpoint,
        "request_timeout": timeout,
        "workers": workers,
    }
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (run_dir / "run.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_file = run_dir / "run.json"
        if config_file.exists():
            existing = read_json(config_file)
            nonce = existing.get("run_nonce")
            if (
                not isinstance(nonce, str)
                or re.fullmatch(r"[a-f0-9]{32}", nonce) is None
            ):
                raise ValueError("saved run has no valid independent run identity")
            provenance["run_nonce"] = nonce
            if existing != provenance:
                raise ValueError(
                    "resume configuration, code, runtime, or source hashes changed"
                )
        else:
            provenance["run_nonce"] = uuid.uuid4().hex
            write_json(config_file, provenance)
        run_sha = sha256(config_file)
        for round_number in ROUNDS:
            (run_dir / f"round-{round_number}").mkdir(mode=0o700, exist_ok=True)
            (run_dir / "requests" / f"round-{round_number}").mkdir(
                mode=0o700, parents=True, exist_ok=True
            )

            def one(case):
                run_case(
                    case,
                    round_number,
                    run_dir,
                    run_sha,
                    provenance,
                    data_dir,
                    manifest[case["video_path"]]["sha256"],
                    retry_failed,
                    runtime_identity,
                )

            with ThreadPoolExecutor(max_workers=workers) as pool:
                remaining = iter(cases)
                pending = {pool.submit(one, next(remaining)) for _ in range(workers)}
                completed = 0
                while pending:
                    ready, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for result in ready:
                        result.result()
                        completed += 1
                        if completed % 25 == 0:
                            print(
                                f"round {round_number}: {completed}/{len(cases)}",
                                flush=True,
                            )
                        case = next(remaining, None)
                        if case is not None:
                            pending.add(pool.submit(one, case))


def extract_choice(content):
    choices = CHOICE.findall(content)
    if choices:
        return choices[-1].upper()
    lines = content.strip().splitlines()
    if not lines:
        return None
    last_line = lines[-1].replace("*", "").strip()
    answer = ANSWER_LINE.fullmatch(last_line)
    return answer.group(1).upper() if answer else None


def score(data_dir, run_dir, runtime_identity):
    with (run_dir / "run.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _score_locked(data_dir, run_dir, runtime_identity)


def _score_locked(data_dir, run_dir, runtime_identity):
    cases = load_cases(data_dir)
    gold = load_gold(data_dir, cases)
    config = run_dir / "run.json"
    run_sha = sha256(config)
    source = read_json(config)
    identity = replay_identity(data_dir, runtime_identity)
    if any(source.get(key) != value for key, value in identity.items()):
        raise ValueError(
            "prediction run does not match dataset, runtime, runner, or request provenance"
        )
    report = []
    details = []
    for round_number in ROUNDS:
        paths = set((run_dir / f"round-{round_number}").glob("*.json"))
        expected = {output_path(run_dir, round_number, case_id) for case_id in gold}
        if paths - expected:
            raise ValueError(f"round {round_number} contains extra prediction IDs")
        counts = Counter(
            correct=0,
            total=NUM_CHOICES,
            unparsed=0,
            empty_responses=0,
            length=0,
            api_errors=0,
            unresolved=0,
            missing=len(expected - paths),
            attempts=0,
            retries=0,
        )
        finish = Counter()
        for case_id, target in gold.items():
            detail = {
                "round": round_number,
                "id": case_id,
                "reference_option": target["ground_truth"],
                "extracted_option": None,
                "correct": False,
                "finish_reason": None,
                "status": "missing",
                "attempts": 0,
            }
            details.append(detail)
            output = output_path(run_dir, round_number, case_id)
            if output not in paths:
                continue
            row = load_prediction(run_dir, round_number, case_id, run_sha)
            attempts = row["attempts"]
            counts["attempts"] += len(attempts)
            counts["retries"] += len(attempts) - 1
            attempt = attempts[-1]
            detail.update(status=attempt["status"], attempts=len(attempts))
            if attempt["status"] == "error":
                counts["api_errors"] += 1
                detail["error"] = attempt["error"]
                continue
            if attempt["status"] != "succeeded":
                counts["unresolved"] += 1
                continue
            content, finish_reason = read_completion(attempt)
            finish[finish_reason or "missing"] += 1
            choice = extract_choice(content)
            correct = choice == target["ground_truth"]
            empty_response = not content.strip()
            detail.update(
                extracted_option=choice,
                correct=correct,
                finish_reason=finish_reason,
                empty_response=empty_response,
            )
            counts["empty_responses"] += int(empty_response)
            counts["length"] += int(finish_reason == "length")
            counts["unparsed"] += int(choice is None)
            counts["correct"] += int(correct)
        report.append({"round": round_number, **counts, "finish_reasons": dict(finish)})
    details_path = run_dir / "score-details.jsonl"
    atomic_write(details_path, b"".join(json_bytes(row) + b"\n" for row in details))
    correct = sum(row["correct"] for row in report)
    total = len(ROUNDS) * NUM_CHOICES
    complete = not any(
        row["missing"] or row["unresolved"] or row["api_errors"] for row in report
    )
    return {
        "evaluate_id": 166212,
        "subset": "MMVU multiple-choice",
        "rounds": report,
        "details_path": str(details_path),
        "correct": correct,
        "total": total,
        "score_percent": 100 * correct / total,
        "baseline_correct": BASELINE_CORRECT,
        "baseline_percent": 100 * BASELINE_CORRECT / total,
        "complete": complete,
        "pass": complete and correct >= BASELINE_CORRECT,
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "verify", help="validate every archived case and local video hash"
    )
    infer = commands.add_parser(
        "infer", help="run the three rounds against local RTP-LLM"
    )
    infer.add_argument("--run-dir", type=Path, required=True)
    infer.add_argument("--runtime-identity", type=Path, required=True)
    infer.add_argument("--request-timeout", type=int, default=1800, metavar="SECONDS")
    infer.add_argument(
        "--retry-failed",
        action="store_true",
        help="dispatch a new attempt for a saved error or potentially still-running request",
    )
    infer.add_argument("--base-url", required=True)
    infer.add_argument("--model", required=True)
    infer.add_argument("--workers", type=int, default=1, choices=range(1, 33))
    scoring = commands.add_parser("score", help="score all 1,875 predictions locally")
    scoring.add_argument("--run-dir", type=Path, required=True)
    scoring.add_argument("--runtime-identity", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "verify":
        print(json.dumps(verify(args.data_dir), indent=2))
    elif args.command == "infer":
        if args.request_timeout <= 0:
            parser.error("--request-timeout must be positive")
        inference(
            args.data_dir,
            args.run_dir,
            args.runtime_identity,
            args.base_url,
            args.model,
            args.workers,
            args.request_timeout,
            args.retry_failed,
        )
    else:
        report = score(args.data_dir, args.run_dir, args.runtime_identity)
        print(json.dumps(report, indent=2))
        return int(not report["pass"])


if __name__ == "__main__":
    raise SystemExit(main())
