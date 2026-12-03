"""Measure real-request prefill rounds with verified cache geometry.

Use the shared prefill validator. Raw production inputs/results stay outside Git.
Each measurement consumes a distinct request to avoid accidental full-cache hits.
"""

import argparse
import hashlib
import json
import statistics
import time
import threading
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rtp_llm.test.perf_test.prefill.runner import PrefillRunner


def request(endpoint, row, phase, output, timeout, barrier=None, allow_seed_reuse=False):
    prompt = row["prefix"] if phase == "seed" else row["prompt"]
    body = {
        "prompt": prompt,
        "generate_config": {
            "max_new_tokens": 1,
            "min_new_tokens": 1,
            "can_use_pd_separation": False,
            "reuse_cache": True,
            "force_sp_accept": False,
            "top_k": 1,
        },
    }
    raw_request = json.dumps(body, ensure_ascii=False).encode()
    stem = output / (row["id"] + "-" + phase)
    stem.with_suffix(".request.json").write_bytes(raw_request)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        endpoint, data=raw_request, headers={"Content-Type": "application/json"}
    )
    if barrier is not None:
        barrier.wait(timeout=60)
    start = time.monotonic()
    with opener.open(req, timeout=timeout) as reply:
        raw_response = reply.read()
    end = time.monotonic()
    elapsed = end - start
    stem.with_suffix(".response.json").write_bytes(raw_response)
    result = json.loads(raw_response)
    aux = result.get("aux_info") or {}
    if result.get("finished") is not True:
        raise ValueError("request did not complete: " + str(stem))
    expected_input = (
        row["warmup_input_tokens"] if phase == "seed" else row["input_tokens"]
    )
    measured = {
        "success": True,
        "input_len": aux.get("input_len"),
        "output_len": aux.get("output_len"),
        "reuse_len": aux.get("reuse_len"),
        "latency_ms": aux.get("first_token_cost_time"),
        "wait_time_ms": aux.get("wait_time"),
    }
    expected_reuse = 0 if phase == "seed" else row["prefix_tokens"]
    if phase == "seed" and allow_seed_reuse:
        reused = measured["reuse_len"]
        if type(reused) is not int or not 0 <= reused < expected_input:
            raise ValueError("invalid resumed seed reuse counter")
        expected_reuse = reused
    invalid = PrefillRunner._validate(
        measured, input_len=expected_input, expected_reuse=expected_reuse
    )
    if invalid:
        raise ValueError(str(stem) + ": " + str(invalid))
    record = {
        "id": row["id"],
        "phase": phase,
        "allow_seed_reuse": allow_seed_reuse,
        "client_seconds": elapsed,
        "http_start_monotonic": start,
        "http_end_monotonic": end,
        "metrics": measured,
        "request_sha256": hashlib.sha256(raw_request).hexdigest(),
        "response_sha256": hashlib.sha256(raw_response).hexdigest(),
    }
    stem.with_suffix(".metrics.json").write_text(json.dumps(record, indent=2))
    return record


def start_profile(endpoint, name, output):
    """Arm one step after prefix preparation; keep profiled results separate."""
    config = dict(gen_timeline=True, trace_name=name, start_step=0,
                  num_steps=1, enable_all_rank=False)
    raw = json.dumps(config).encode()
    (output / "profile.request.json").write_bytes(raw)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(endpoint.rstrip("/") + "/start_profile",
                                 data=raw, headers={"Content-Type": "application/json"})
    try:
        with opener.open(req, timeout=60) as response:
            reply = response.read()
            status = response.status
    except urllib.error.HTTPError as error:
        reply = error.read()
        status = error.code
    (output / "profile.response.json").write_bytes(reply)
    (output / "profile.http.json").write_text(json.dumps({"status": status}))
    if status != 200:
        raise RuntimeError("profiler HTTP status " + str(status))
    if json.loads(reply).get("status") != "ok":
        raise RuntimeError("profiler did not acknowledge start")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--endpoint", required=True)
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-sizes", default="1,2,4,8")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--start-index", type=int, default=1)
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--allow-seed-reuse", action="store_true", help="Resume prefix preparation; measured requests still require exact planned reuse.")
    p.add_argument("--profile-name", help="Capture one step in a separate single-request diagnostic run.")
    args = p.parse_args()
    batches = [int(v) for v in args.batch_sizes.split(",")]
    if not batches or min(batches) < 1 or args.rounds < 1 or args.start_index < 0:
        p.error("require positive batches/rounds and nonnegative start-index")
    if args.profile_name and (batches != [1] or args.rounds != 1):
        p.error("profile diagnostics require --batch-sizes 1 --rounds 1")
    raw = (args.workload / "requests.jsonl").read_bytes()
    manifest = json.loads((args.workload / "manifest.json").read_text())
    if hashlib.sha256(raw).hexdigest() != manifest["requests_sha256"]:
        raise ValueError("workload hash mismatch")
    rows = [json.loads(line) for line in raw.split(b"\n") if line.strip()]
    count = args.rounds * sum(batches)
    selected = rows[args.start_index : args.start_index + count]
    if len(selected) != count or len({r["id"] for r in selected}) != count:
        raise ValueError("not enough distinct workload requests")
    if any(
        r["input_tokens"] != manifest["input_tokens"]
        or r["prefix_tokens"] != manifest["prefix_tokens"]
        for r in selected
    ):
        raise ValueError("workload geometry mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "plan.json").write_text(
        json.dumps(
            {
                "endpoint": args.endpoint,
                "workload_manifest": manifest,
                "batches": batches,
                "rounds": args.rounds,
                "start_index": args.start_index,
                "request_ids": [r["id"] for r in selected],
                "profiling": bool(args.profile_name),
                "profile_name": args.profile_name,
                "timeout_seconds": args.timeout,
                "allow_seed_reuse": args.allow_seed_reuse,
            },
            indent=2,
        )
    )
    summaries, index = [], 0
    for batch in batches:
        for round_index in range(args.rounds):
            members = selected[index : index + batch]
            index += batch
            # Warm only the planned prefixes. These requests do not enter TPS.
            with ThreadPoolExecutor(max_workers=batch) as pool:
                list(
                    pool.map(
                        lambda row: request(
                            args.endpoint, row, "seed", args.output, args.timeout, allow_seed_reuse=args.allow_seed_reuse
                        ),
                        members,
                    )
                )
            if args.profile_name:
                start_profile(args.endpoint, args.profile_name, args.output)
            barrier = threading.Barrier(batch)
            with ThreadPoolExecutor(max_workers=batch) as pool:
                measured = list(
                    pool.map(
                        lambda row: request(
                            args.endpoint,
                            row,
                            "measure",
                            args.output,
                            args.timeout,
                            barrier,
                        ),
                        members,
                    )
                )
            elapsed = max(r["http_end_monotonic"] for r in measured) - min(
                r["http_start_monotonic"] for r in measured
            )
            logical = sum(r["input_tokens"] for r in members)
            computed = sum(r["input_tokens"] - r["prefix_tokens"] for r in members)
            summary = {
                "profiling": bool(args.profile_name),
                "batch": batch,
                "round": round_index,
                "elapsed_seconds": elapsed,
                "logical_input_tokens": logical,
                "computed_input_tokens": computed,
                "logical_input_tps": logical / elapsed,
                "computed_input_tps": computed / elapsed,
                "server_ttft_ms_median": statistics.median(
                    r["metrics"]["latency_ms"] for r in measured
                ),
                "client_e2e_ms_median": statistics.median(
                    r["client_seconds"] * 1000 for r in measured
                ),
                "observed_reuse_ratio": 1 - computed / logical,
                "requests": measured,
            }
            summaries.append(summary)
            (args.output / "results.json").write_text(json.dumps(summaries, indent=2))
            print(
                json.dumps({k: v for k, v in summary.items() if k != "requests"}),
                flush=True,
            )
    (args.output / "complete.json").write_text(
        json.dumps({"rounds": len(summaries), "requests": count})
    )


if __name__ == "__main__":
    main()
