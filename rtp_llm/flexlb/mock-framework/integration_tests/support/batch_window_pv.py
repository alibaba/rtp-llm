"""Inspect the server-side decision for the underfilled batch observed by pytest."""

import argparse
import json
from pathlib import Path


def read_queue_wait(pv_log, request_id, batch_id):
    waits = []
    with pv_log.open(encoding="utf-8") as records:
        for line_number, line in enumerate(records, 1):
            _, marker, payload = line.partition("pvLogger - ")
            if not marker:
                continue
            try:
                record = json.loads(payload)
                if not isinstance(record, dict):
                    raise TypeError("expected a JSON object")
                # Worker status events can share both IDs with the scheduling PV.
                if "event" in record:
                    continue
                if (
                    str(record["requestId"]) != request_id
                    or record["batchId"] != batch_id
                ):
                    continue
                wait = record["decisionGroup"]["requestWaitMs"]
                if type(wait) is not int or wait < 0:
                    raise ValueError("invalid decisionGroup.requestWaitMs")
                waits.append(wait)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{pv_log}:{line_number}: {error}") from error
    if len(waits) != 1:
        raise ValueError(
            f"expected one pvLogger decision for request {request_id}, batch {batch_id}, found {len(waits)}"
        )
    return waits[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pv_log", type=Path)
    parser.add_argument("--batch-id", required=True, type=int)
    parser.add_argument("--request-id", required=True)
    parser.add_argument("--minimum-wait-ms", required=True, type=int)
    args = parser.parse_args()
    try:
        wait = read_queue_wait(args.pv_log, args.request_id, args.batch_id)
    except (OSError, ValueError) as error:
        parser.exit(2, f"PV evidence unavailable: {error}\n")
    print(
        f"request {args.request_id}, batch {args.batch_id}: requestWaitMs={wait}, minimum={args.minimum_wait_ms}"
    )
    return int(wait < args.minimum_wait_ms)


if __name__ == "__main__":
    raise SystemExit(main())
