"""Measure real-request streaming decode with fixed-width, unforced MTP.

Reports observed client decode-window throughput, not an assumed scheduler batch.
The caller must verify the deployed fixed MTP width and GPU count in its identity.
"""

import argparse
import hashlib
import json
import math
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def measure_events(events, *, input_tokens, output_tokens, draft_steps):
    if not events or events[-1][1].get("finished") is not True:
        raise ValueError("missing completed response")
    previous = 0
    first = last = None
    first_count = 0
    for timestamp, event in events:
        if not isinstance(event, dict) or not isinstance(event.get("aux_info"), dict):
            raise ValueError("missing response auxiliary metrics")
        count = event["aux_info"].get("output_len")
        if type(count) is not int or count < previous:
            raise ValueError("invalid or decreasing output token counter")
        if count > previous:
            if first is None:
                first, first_count = timestamp, count
            last = timestamp
        previous = count
    aux = events[-1][1]["aux_info"]
    if aux.get("input_len") != input_tokens or previous != output_tokens:
        raise ValueError("request input/output shape mismatch")
    if first is None or last is None or last <= first or output_tokens <= first_count:
        raise ValueError("insufficient streamed decode interval")
    if (
        type(aux.get("reuse_len")) is not int
        or aux["reuse_len"] != 0
        or aux.get("pd_sep") is not False
    ):
        raise ValueError("expected zero reuse and no PD handoff")
    rounds = aux.get("speculative_draft_rounds")
    accepted = aux.get("speculative_accepted_tokens_per_pos")
    if (
        type(rounds) is not int
        or rounds <= 0
        or type(draft_steps) is not int
        or draft_steps <= 0
    ):
        raise ValueError("missing active fixed-width MTP")
    if not isinstance(accepted, list) or len(accepted) != draft_steps:
        raise ValueError("MTP counter width differs from verified deployment")
    if any(type(v) is not int or v < 0 or v > rounds for v in accepted):
        raise ValueError("invalid MTP acceptance counters")
    if any(a < b for a, b in zip(accepted, accepted[1:])):
        raise ValueError("MTP accepted-prefix counts are not monotone")
    ttft, cost = aux.get("first_token_cost_time"), aux.get("cost_time")
    if (
        any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            for v in (ttft, cost)
        )
        or not 0 < ttft < cost
    ):
        raise ValueError("invalid server timing")
    return dict(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        first_output_monotonic=first,
        last_output_monotonic=last,
        first_output_tokens=first_count,
        streamed_decode_tokens=output_tokens - first_count,
        client_decode_tpot_ms=(last - first) * 1000 / (output_tokens - first_count),
        server_ttft_ms=ttft,
        server_decode_tpot_ms=(cost - ttft) / (output_tokens - 1),
        draft_rounds=rounds,
        accepted_draft_tokens=sum(accepted),
        proposed_draft_tokens=rounds * draft_steps,
        accepted_tokens_per_position=accepted,
        draft_acceptance_rate=sum(accepted) / (rounds * draft_steps),
        accepted_tokens_per_verify=1 + sum(accepted) / rounds,
    )


def run_request(endpoint, row, output, output_tokens, draft_steps, timeout, barrier):
    body = dict(
        prompt=row["prompt"],
        yield_generator=True,
        generate_config=dict(
            max_new_tokens=output_tokens,
            min_new_tokens=output_tokens,
            force_sp_accept=False,
            top_k=1,
            reuse_cache=False,
            can_use_pd_separation=False,
            aux_info=True,
        ),
    )
    raw = json.dumps(body, ensure_ascii=False).encode()
    stem = output / row["id"]
    stem.with_suffix(".request.json").write_bytes(raw)
    request = urllib.request.Request(
        endpoint, data=raw, headers={"Content-Type": "application/json"}
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    events, wire, data = [], [], []
    done = False
    barrier.wait(timeout=60)
    started = time.monotonic()
    try:
        with opener.open(request, timeout=timeout) as response:
            for line in response:
                wire.append(line)
                stripped = line.rstrip(b"\r\n")
                if stripped.startswith(b"data:"):
                    data.append(stripped[5:].lstrip(b" "))
                elif not stripped and data:
                    payload = b"\n".join(data)
                    data = []
                    if payload.lower() == b"[done]":
                        done = True
                        break
                    event = json.loads(payload)
                    if (
                        not isinstance(event, dict)
                        or "error" in event
                        or "error_code" in event
                    ):
                        raise ValueError(
                            "server returned an error or malformed SSE event"
                        )
                    events.append((time.monotonic(), event))
    except urllib.error.HTTPError as error:
        stem.with_suffix(".http-error.body").write_bytes(error.read())
        stem.with_suffix(".http-error.json").write_text(
            json.dumps({"status": error.code})
        )
        raise
    finally:
        stem.with_suffix(".response.sse").write_bytes(b"".join(wire))
        stem.with_suffix(".events.json").write_text(json.dumps(events))
    if not done:
        raise ValueError("SSE ended without terminal marker")
    metrics = measure_events(
        events,
        input_tokens=row["input_tokens"],
        output_tokens=output_tokens,
        draft_steps=draft_steps,
    )
    metrics.update(
        id=row["id"],
        client_ttft_ms=(metrics["first_output_monotonic"] - started) * 1000,
        request_sha256=hashlib.sha256(raw).hexdigest(),
        response_sha256=hashlib.sha256(b"".join(wire)).hexdigest(),
    )
    stem.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--endpoint", required=True)
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-sizes", default="10,12,16,20")
    p.add_argument("--output-tokens", type=int, default=512)
    p.add_argument("--fixed-draft-steps", type=int, required=True)
    p.add_argument("--gpu-count", type=int, required=True)
    p.add_argument("--timeout", type=float, default=3600)
    args = p.parse_args()
    batches = [int(x) for x in args.batch_sizes.split(",")]
    if (
        min(batches) < 1
        or args.output_tokens < 2
        or args.fixed_draft_steps < 1
        or args.gpu_count < 1
    ):
        p.error("positive counts and at least two output tokens required")
    raw = (args.workload / "requests.jsonl").read_bytes()
    manifest = json.loads((args.workload / "manifest.json").read_text())
    if hashlib.sha256(raw).hexdigest() != manifest["requests_sha256"]:
        raise ValueError("workload hash mismatch")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()][
        : sum(batches)
    ]
    if len(rows) != sum(batches) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("not enough unique workload requests")
    if any(r["input_tokens"] != manifest["input_tokens"] for r in rows):
        raise ValueError("workload geometry mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "plan.json").write_text(
        json.dumps(
            dict(
                workload_manifest=manifest,
                batch_sizes=batches,
                output_tokens=args.output_tokens,
                fixed_draft_steps=args.fixed_draft_steps,
                gpu_count=args.gpu_count,
                force_sp_accept=False,
                profiling=False,
                reuse_cache=False,
            ),
            indent=2,
        )
    )
    results, offset = [], 0
    for batch in batches:
        members = rows[offset : offset + batch]
        offset += batch
        barrier = threading.Barrier(batch)
        with ThreadPoolExecutor(max_workers=batch) as pool:
            records = list(
                pool.map(
                    lambda row: run_request(
                        args.endpoint,
                        row,
                        args.output,
                        args.output_tokens,
                        args.fixed_draft_steps,
                        args.timeout,
                        barrier,
                    ),
                    members,
                )
            )
        start = min(r["first_output_monotonic"] for r in records)
        end = max(r["last_output_monotonic"] for r in records)
        tokens = sum(r["streamed_decode_tokens"] for r in records)
        accepted = sum(r["accepted_draft_tokens"] for r in records)
        proposed = sum(r["proposed_draft_tokens"] for r in records)
        result = dict(
            client_concurrency=batch,
            observed_decode_window_seconds=end - start,
            observed_decode_tps=tokens / (end - start),
            observed_decode_tps_per_gpu=tokens / (end - start) / args.gpu_count,
            server_tpot_ms_median=statistics.median(
                r["server_decode_tpot_ms"] for r in records
            ),
            draft_acceptance_rate=accepted / proposed,
            requests=records,
        )
        results.append(result)
        (args.output / "results.json").write_text(json.dumps(results, indent=2))
        print(
            json.dumps({k: v for k, v in result.items() if k != "requests"}), flush=True
        )
    (args.output / "complete.json").write_text(json.dumps(dict(requests=len(rows))))


if __name__ == "__main__":
    main()
