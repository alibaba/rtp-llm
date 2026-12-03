"""Offline dataset integrity checks and ViT metric summaries."""
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


VIT_METRICS = (
    "py_rtp_vit_preprocess_rt",
    "py_rtp_vit_embedding_rt",
    "py_rtp_vit_embedding_queue_wait_rt",
    "py_rtp_vit_embedding_forward_rt",
)
FRONTEND_METRICS = ("py_rtp_response_first_token_rt", "py_rtp_frontend_ttft_ms")


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def save_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def image_refs(row):
    return [
        part["image_url"]
        for message in row["messages"] if isinstance(message["content"], list)
        for part in message["content"] if part.get("type") == "image_url"
    ]


def load_fixture(fixture):
    with gzip.open(fixture, "rt") as source:
        rows = list(map(json.loads, source))
    dataset = json.loads(fixture.with_name("summary.json").read_text())
    manifest = json.loads(fixture.with_name("manifest.json").read_text())
    digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
    if digest != dataset["replay_sha256"]:
        raise ValueError("Fixture SHA256 does not match the offline dataset summary")
    keys = set()
    count = 0
    for row in rows:
        refs = image_refs(row)
        if not refs:
            raise ValueError(f"No images in row {row['i']}")
        for ref in refs:
            key = Path(ref["url"]).name
            if len(key) != 64 or any(char not in "0123456789abcdef" for char in key):
                raise ValueError(f"Image in row {row['i']} does not identify a local cache file")
            ref["url"] = str(fixture.parent / "images" / key)
            keys.add(key)
            count += 1
    for key in sorted(keys):
        image = (fixture.parent / "images" / key).read_bytes()
        if manifest[key] != {"size": len(image), "sha256": hashlib.sha256(image).hexdigest()}:
            raise ValueError(f"Local image failed integrity check: {key}")
    if (len(rows), count, len(keys)) != (
        dataset["offline_rows"], dataset["offline_image_refs"], dataset["unique_offline_files"]
    ) or len({row["i"] for row in rows}) != len(rows):
        raise ValueError("Fixture coverage does not match the offline dataset summary")
    return rows, dataset


def verify_native(service_results, preprocess_workers, vit_streams):
    markers = (
        "Selected release ViT bundle qwen38_flash_next_mi308x",
        "Loaded Qwen4 compiled ViT",
        f"Native Qwen4 image preprocessing enabled with {preprocess_workers} C++ workers",
        f"ViT graph dispatch uses {vit_streams} native HIP lanes",
    )
    evidence = {}
    for role in ("vision0", "vision1"):
        lines = [line for path in (service_results / role / "logs").glob("main*.log")
                 for line in path.read_text(errors="replace").splitlines()]
        evidence[role] = {}
        for marker in markers:
            hits = [line for line in lines if marker in line]
            if not hits:
                raise RuntimeError(f"Cannot verify {role} native startup marker {marker!r}")
            evidence[role][marker] = hits
    return evidence


def distribution(samples):
    samples = sorted(samples)
    if not samples:
        return {"n": 0}
    stats = {"n": len(samples), "min": samples[0], "max": samples[-1], "mean": mean(samples)}
    for percentile in (50, 95, 99):
        index = percentile * (len(samples) - 1) / 100
        lower, upper = math.floor(index), math.ceil(index)
        stats[f"p{percentile}"] = samples[lower] + (samples[upper] - samples[lower]) * (index - lower)
    return stats


def frontend_metrics(path, start_ns, end_ns):
    samples = {name: [] for name in FRONTEND_METRICS}
    if path.is_file():
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                stamp, _, metric, value, _ = json.loads(line)
                if metric in samples and start_ns <= stamp <= end_ns + 1_000_000_000:
                    samples[metric].append(value)
    return {metric: distribution(values) for metric, values in samples.items()}


def summarize(run, rows, source, out):
    counts = {}
    metrics = {name: [] for name in VIT_METRICS}
    per_worker = {}
    for role in ("vision0", "vision1"):
        counts[role] = Counter()
        worker = {name: [] for name in VIT_METRICS}
        with (source / f"{role}.metrics.jsonl").open() as stream, (out / f"{role}.measured.metrics.jsonl").open("x") as measured:
            for line in stream:
                stamp, _, metric, value, _ = json.loads(line)
                if run["start_ns"] <= stamp <= run["end_ns"]:
                    measured.write(line)
                    counts[role][metric] += 1
                    if metric in worker:
                        worker[metric].append(value)
                        metrics[metric].append(value)
        per_worker[role] = {metric: distribution(values) for metric, values in worker.items()}
    success = [row for row in rows if row["ok"]]
    input_tokens = sum(row["input_tokens"] or 0 for row in success)
    output_tokens = sum(row["output_tokens"] for row in success)
    seconds = run["seconds"]
    return {
        **run, "requests": len(rows), "success": len(success), "failures": len(rows) - len(success),
        "image_refs": sum(row["images"] for row in rows), "requests_per_second": len(success) / seconds,
        "input_tokens": input_tokens, "input_tokens_per_second": input_tokens / seconds,
        "output_tokens": output_tokens, "output_tokens_per_second": output_tokens / seconds,
        "first_event_counts": Counter(row["first_event"] for row in success),
        "errors": Counter(row["error"] for row in rows if not row["ok"]),
        "ttft_ms": distribution(row["ttft_ms"] for row in success),
        "latency_ms": distribution(row["latency_ms"] for row in success),
        "vit_metrics_ms": {metric: distribution(values) for metric, values in metrics.items()},
        "vit_metrics_ms_by_worker": per_worker,
        "all_measured_vit_metric_counts": counts,
    }
