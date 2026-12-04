"""Replay the hash-checked offline fixture via a CPU frontend and a Decode entry."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import http.client
import json
import os
from pathlib import Path
import time
import uuid
from urllib.request import urlopen

import grpc
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import WorkerStatusPB

import replay_common as common


def wait_ready(base, frontend_port):
    deadline = time.monotonic() + 900
    for offset, service, role in (
        (1, "MultimodalRpcService", "VIT"), (101, "MultimodalRpcService", "VIT"),
        (201, "MultimodalRpcService", "VIT"), (301, "RpcService", "PREFILL"),
        (401, "RpcService", "DECODE"),
    ):
        port = base + offset
        with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
            status = channel.unary_unary(f"/{service}/GetWorkerStatus", response_deserializer=WorkerStatusPB.FromString)
            while time.monotonic() < deadline:
                try:
                    result = status(b"", timeout=2)
                    if result.alive and role in result.role:
                        print(f"Ready {role} {port}", flush=True)
                        break
                except grpc.RpcError:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f"{role} {port} did not reach readiness")
    while time.monotonic() < deadline:
        try:
            with urlopen(f"http://127.0.0.1:{frontend_port}/health", timeout=3):
                return
        except OSError:
            time.sleep(1)
    raise RuntimeError("Dedicated frontend did not reach readiness")


def measure(row, port, max_tokens):
    body = json.dumps({
        "model": "default", "messages": row["messages"], "max_tokens": max_tokens, "temperature": 0,
        "stream": True, "stream_options": {"include_usage": True},
    }, ensure_ascii=False).encode()
    result = {"row": row["i"], "source_id": row["id"], "images": len(common.image_refs(row)), "events": []}
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=720)
    trace_id = uuid.uuid4().hex
    parent_id = uuid.uuid4().hex[:16]
    result["trace_id"] = trace_id
    before = time.time_ns()
    start = time.monotonic_ns()
    after = time.time_ns()
    result["start_epoch_ns"] = (before + after) // 2
    result["clock_anchor_uncertainty_ns"] = after - before
    chunks = []
    usage = {}
    finish = None
    handoff = False
    try:
        connection.request("POST", "/v1/chat/completions", body, {
            "Content-Type": "application/json", "traceparent": f"00-{trace_id}-{parent_id}-01",
        })
        response = connection.getresponse()
        result["http_status"] = response.status
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}: {response.read(512)!r}")
        for line in response:
            stamp = time.monotonic_ns()
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                result["events"].append([stamp, "[DONE]"])
                break
            event = json.loads(raw)
            result["events"].append([stamp, event])
            if event.get("error") or event.get("error_code") or event.get("error_code_str"):
                raise ValueError(f"SSE error: {str(event)[:512]}")
            usage = event.get("usage") or usage
            aux = event.get("aux_info") or {}
            handoff |= aux.get("pd_sep") is True
            if aux.get("role_addrs"):
                result["role_addrs"] = aux["role_addrs"]
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                if any(delta.get(field) for field in ("content", "reasoning_content", "tool_calls", "function_call")):
                    chunks.append(stamp)
        output_tokens = usage.get("completion_tokens")
        if not (chunks and finish and output_tokens and 1 <= output_tokens <= max_tokens):
            raise ValueError("Incomplete streaming response")
        if not handoff:
            raise ValueError("Missing actual P-to-D handoff (aux_info.pd_sep)")
        result.update(ok=True, ttft_ms=(chunks[0] - start) / 1e6, first_event="delta")
        if output_tokens > 1 and len(chunks) > 1:
            result["tpot_ms"] = (chunks[-1] - chunks[0]) / (output_tokens - 1) / 1e6
    except Exception as error:
        result.update(ok=False, error=f"{type(error).__name__}: {error}")
    finally:
        end = time.monotonic_ns()
        connection.close()
    result.update(start_ns=start, end_ns=end, latency_ms=(end - start) / 1e6, pd_sep=handoff,
                  input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                  finish_reason=finish, output_chunks=len(chunks))
    return result


def main():
    result_dir = Path("/results")
    output = result_dir / "performance"
    output.mkdir()
    rows, dataset = common.load_fixture(Path("/offline/mm-only.gz"))
    common.save_json(output / "dataset.json", dataset)
    base = int(os.environ["PORT_BASE"])
    port = base + 500
    concurrency = int(os.environ["BENCH_CONCURRENCY"])
    max_tokens = int(os.environ["BENCH_MAX_TOKENS"])
    wait_ready(base, port)
    common.save_json(output / "native-evidence.json", common.verify_native(
        result_dir, int(os.environ["E_PREPROCESS_WORKERS"]), int(os.environ["E_VIT_STREAMS"]),
    ))
    with (output / "warmup.jsonl").open("w", buffering=1) as stream:
        for row in rows[:2]:
            result = measure(row, port, max_tokens)
            common.save_row(stream, result)
            if not result["ok"]:
                raise RuntimeError(f"Warmup row {row['i']} failed: {result['error']}")
            print(f"Warmup {row['i']} TTFT {result['ttft_ms']:.1f} ms, pd_sep=true", flush=True)
    measured = []
    with (output / "requests.jsonl").open("w", buffering=1) as stream, ThreadPoolExecutor(concurrency) as pool:
        start = time.monotonic_ns()
        pending = [pool.submit(measure, row, port, max_tokens) for row in rows]
        for completed in as_completed(pending):
            result = completed.result()
            measured.append(result)
            common.save_row(stream, result)
            if len(measured) % 20 == 0 or not result["ok"]:
                print(f"{len(measured)}/{len(rows)} row={result['row']} "
                      f"ttft_ms={result.get('ttft_ms')} {result.get('error', '')}", flush=True)
        end = time.monotonic_ns()

    summary = common.summarize(
        {"start_ns": start, "end_ns": end, "seconds": (end - start) / 1e9,
         "concurrency": concurrency, "max_tokens": max_tokens, "measurement_port": port,
         "vit_gpus": os.environ["E_GPUS"], "prefill_gpus": os.environ["P_GPUS"],
         "decode_gpus": os.environ["D_GPUS"]},
        measured, result_dir, output,
    )
    summary["verified_pd_requests"] = sum(row["pd_sep"] and row["ok"] for row in measured)
    summary["tpot_ms"] = common.distribution(row["tpot_ms"] for row in measured if row["ok"] and "tpot_ms" in row)
    # FE TTFT is reported on request finish, which can follow the last SSE frame.
    deadline = time.monotonic() + 1
    while True:
        frontend = common.frontend_metrics(result_dir / "frontend.metrics.jsonl", start, end)
        if all(stats["n"] >= summary["success"] for stats in frontend.values()) or time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    summary["frontend_metrics_ms"] = frontend
    common.save_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if summary["failures"]:
        raise SystemExit("One or more replay requests failed. See requests.jsonl.")
    if not all(item["n"] for item in summary["vit_metrics_ms"].values()):
        raise SystemExit("Missing ViT metrics. See the worker metrics and logs.")
    if any(item["n"] != summary["success"] for item in frontend.values()):
        raise SystemExit("Frontend metric counts do not match successful replay requests.")


if __name__ == "__main__":
    main()
