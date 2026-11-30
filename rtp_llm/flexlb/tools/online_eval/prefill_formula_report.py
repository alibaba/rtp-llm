#!/usr/bin/env python3
"""Combine prefill prediction KMonitor gauges from an isolated run's engine logs.

Select snapshot timestamps in [start_ms, end_ms). Include the first flush after
the measured traffic drains. Each observation is one executed prefill batch.
Bias is actual minus predicted. WAPE uses total actual execution time.
"""

import argparse
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

SERIES = ("predicted", "actual", "predict_abs_gap")
RECORD = re.compile(
    r"(?<!\S)(?P<prefix>\S*?)rtp_llm_prefill_"
    r"(?P<metric>predicted|actual|predict_abs_gap)_ms\s+"
    r"(?P<time>\d+)\s+(?P<value>\S+)(?P<tags>[^\r\n]*)"
)
ALOG_PROCESS = re.compile(r"\[(\d+):\d+\]")


@dataclass
class Total:
    count: int = 0
    value: float = 0.0


def parse_gauge(raw, metric):
    # KMonitor's MinMaxCalculator prints avg_sum_max_min_count with %.10g.
    fields = raw.split("_")
    if len(fields) != 5:
        raise ValueError(f"expected avg_sum_max_min_count, got {raw!r}")
    avg, total, maximum, minimum = map(float, fields[:4])
    count = int(fields[4])
    if count <= 0 or not all(map(math.isfinite, (avg, total, maximum, minimum))):
        raise ValueError(f"invalid count or non-finite gauge {raw!r}")
    if not minimum <= avg <= maximum or not math.isclose(
        avg, total / count, rel_tol=2e-9
    ):
        raise ValueError(f"inconsistent range, average or sum in {raw!r}")
    if minimum < 0 or (metric == "actual" and minimum == 0):
        raise ValueError(f"invalid {metric} duration in {raw!r}")
    return count, total


def report(paths, start_ms, end_ms):
    if start_ms < 0 or end_ms <= start_ms:
        raise ValueError("require 0 <= start-ms < end-ms")
    files = set()
    snapshots = set()
    producers = defaultdict(lambda: defaultdict(Total))
    for path in paths:
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if identity in files:
            raise ValueError(f"duplicate input file: {path}")
        files.add(identity)
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line_no, line in enumerate(stream, 1):
                if "rtp_llm_prefill_" not in line:
                    continue
                match = RECORD.search(line)
                if not match:
                    continue
                timestamp = int(match["time"])
                if not start_ms <= timestamp < end_ms:
                    continue
                metric = match["metric"]
                # Log rotations retain the ALOG pid and KMonitor tags. Include
                # both so a copied log is detected and distinct ranks stay separate.
                pid = ALOG_PROCESS.search(line, 0, match.start())
                producer = (
                    pid[1] if pid else "",
                    match["prefix"],
                    match["tags"].strip(),
                )
                key = (producer, timestamp, metric)
                if key in snapshots:
                    raise ValueError(
                        f"{path}:{line_no}: duplicate or indistinguishable snapshot {key}"
                    )
                snapshots.add(key)
                try:
                    count, total = parse_gauge(match["value"], metric)
                except ValueError as error:
                    raise ValueError(f"{path}:{line_no}: {error}") from error
                bucket = producers[producer][metric]
                bucket.count += count
                bucket.value += total

    if not producers:
        raise ValueError("no prefill formula samples in the selected interval")
    for producer, series in producers.items():
        # Snapshotting can interleave with successive reports. Check the
        # drained interval for each producer, not counts of individual flushes.
        counts = {name: series[name].count for name in SERIES}
        if len(set(counts.values())) != 1:
            raise ValueError(f"unpaired metric counts for {producer}: {counts}")
        predicted, actual, abs_gap = (series[name].value for name in SERIES)
        tolerance = 2e-9 * max(actual, predicted, abs_gap)
        if (
            abs(actual - predicted) > abs_gap + tolerance
            or abs_gap > actual + predicted + tolerance
        ):
            raise ValueError(
                f"inconsistent elapsed-time and gap totals for {producer}: {dict(series)}"
            )

    n = sum(series["actual"].count for series in producers.values())
    predicted, actual, abs_gap = (
        math.fsum(series[name].value for series in producers.values())
        for name in SERIES
    )
    return {
        "n_batches": n,
        "mean_predicted_ms": predicted / n,
        "mean_actual_ms": actual / n,
        "bias_ms": (actual - predicted) / n,
        "mae_ms": abs_gap / n,
        "wape_pct": 100 * (abs_gap / actual),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--start-ms", type=int, required=True, help="inclusive epoch milliseconds"
    )
    parser.add_argument(
        "--end-ms", type=int, required=True, help="exclusive epoch milliseconds"
    )
    parser.add_argument(
        "logs", type=Path, nargs="+", help="prefill engine log files from this run"
    )
    args = parser.parse_args()
    try:
        print(
            json.dumps(report(args.logs, args.start_ms, args.end_ms), allow_nan=False)
        )
    except (ValueError, OSError, OverflowError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
