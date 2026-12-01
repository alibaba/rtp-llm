"""Smoke checks for cache timings and prefill batch measurements."""

import json
import math
import time

CACHE_TIMING_FIELDS = (
    "local_cache_match_us",
    "memory_cache_load_us",
    "disk_cache_load_us",
    "remote_cache_match_us",
    "remote_cache_read_us",
    "cache_load_wait_us",
    "cache_join_wait_us",
    "memory_cache_load_blocks",
    "remote_cache_load_blocks",
)


def _check_nonnegative_int(value, path):
    if type(value) is not int or value < 0:
        raise AssertionError(f"{path}: expected non-negative integer, got {value!r}")


def check_required_aux_info(actual, required, path="aux_info"):
    """Match the fields named by a smoke case against the client's JSON."""
    for name, expected in required.items():
        field = f"{path}.{name}"
        if not isinstance(actual, dict) or name not in actual:
            raise AssertionError(f"{field}: missing from the response")
        value = actual[name]
        if isinstance(expected, dict):
            if expected.keys() != {"min"}:
                check_required_aux_info(value, expected, field)
                continue
            minimum = expected["min"]
            if type(value) not in (int, float) or not value >= minimum:
                raise AssertionError(f"{field}: expected >= {minimum}, got {value!r}")
        elif value != expected:
            raise AssertionError(f"{field}: expected {expected!r}, got {value!r}")


def check_cache_timing(aux, *, expect_decode: bool):
    if not isinstance(aux, dict):
        raise AssertionError(f"aux_info: expected an object, got {aux!r}")
    snapshots = (
        ("cache_timing", "decode_cache_timing") if expect_decode else ("cache_timing",)
    )
    for name in snapshots:
        timing = aux.get(name)
        if not isinstance(timing, dict):
            raise AssertionError(f"aux_info.{name}: expected an object, got {timing!r}")
        for field in CACHE_TIMING_FIELDS:
            _check_nonnegative_int(timing.get(field), f"aux_info.{name}.{field}")
    if expect_decode:
        if aux.get("pd_sep") is not True:
            raise AssertionError("aux_info.pd_sep: expected a PD response")
        _check_nonnegative_int(
            aux.get("pd_cache_load_time_us"), "aux_info.pd_cache_load_time_us"
        )
    else:
        for name in ("decode_cache_timing", "pd_cache_load_time_us"):
            if aux.get(name) is not None:
                raise AssertionError(
                    f"aux_info.{name}: expected no decode measurement yet"
                )


def check_prefill_batch(aux, *, single_request=False):
    batch = aux.get("prefill_batch") if isinstance(aux, dict) else None
    if not isinstance(batch, dict):
        raise AssertionError("aux_info.prefill_batch: expected a batch snapshot")
    for field in (
        "batch_id",
        "batch_size",
        "input_tokens",
        "hit_tokens",
        "compute_tokens",
    ):
        value = batch.get(field)
        minimum = 1 if field in ("batch_id", "batch_size") else 0
        if type(value) is not int or value < minimum:
            raise AssertionError(f"prefill_batch.{field}: invalid count {value!r}")
    if batch["input_tokens"] - batch["hit_tokens"] != batch["compute_tokens"]:
        raise AssertionError(
            "prefill_batch.compute_tokens: expected input_tokens - hit_tokens"
        )
    if single_request and batch["batch_size"] != 1:
        raise AssertionError(
            f"prefill_batch.batch_size: expected 1, got {batch['batch_size']}"
        )
    if single_request and batch["input_tokens"] != aux.get("input_len"):
        raise AssertionError(
            "prefill_batch.input_tokens: expected this single request's input length"
        )
    actual = batch.get("actual_ms")
    predicted = batch.get("predicted_ms")
    gap = batch.get("gap_ms")
    for field, value in (
        ("actual_ms", actual),
        ("predicted_ms", predicted),
        ("gap_ms", gap),
    ):
        if field != "actual_ms" and value is None:
            continue
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or (field != "gap_ms" and value < 0)
        ):
            raise AssertionError(f"prefill_batch.{field}: invalid duration {value!r}")
    if (gap is None) != (predicted is None):
        raise AssertionError(
            "prefill_batch.gap_ms and predicted_ms must be reported together"
        )
    if predicted is not None and not math.isclose(
        actual - predicted, gap, abs_tol=1e-7
    ):
        raise AssertionError("prefill_batch.gap_ms: expected actual_ms - predicted_ms")


def _check_decode_aux_info(aux):
    check_cache_timing(aux, expect_decode=True)
    if aux.get("prefill_batch") is not None:
        raise AssertionError(
            "aux_info.prefill_batch: unexpected batch on a decode frame"
        )


def check_dash_sc_access_aux_info(log_dir, request_id, *, timeout=10):
    """Wait for the asynchronous frontend completion log for this RPC."""
    deadline = time.monotonic() + timeout
    while True:
        for path in log_dir.glob("dash_sc_grpc_access_r*_s*.log"):
            with path.open(encoding="utf-8") as records:
                for line in records:
                    if request_id not in line or not line.endswith("\n"):
                        continue
                    record = json.loads(line)
                    if (
                        record.get("request_id") == request_id
                        and record.get("event") == "rpc_completed"
                        and record.get("component_role") == "frontend"
                    ):
                        aux = record.get("aux_info")
                        _check_decode_aux_info(aux)
                        check_prefill_batch(record)
                        if record.get("cache_timing") != aux["cache_timing"]:
                            raise AssertionError(
                                "rpc_completed.cache_timing differs from the prefill timing"
                            )
                        return
        if time.monotonic() >= deadline:
            raise AssertionError(f"missing frontend rpc_completed in {log_dir}")
        time.sleep(0.1)


def check_pd_cache_timing_stream(frames, *, full=True, single_request=False):
    """The multi-token probe must include prefill and a completed decode."""
    if len(frames) < 2 or frames[-1].get("finished") is not True:
        raise AssertionError(
            "expected a prefill frame followed by a completed decode stream"
        )
    previous_len = 0
    for i, frame in enumerate(frames):
        aux = frame.get("aux_info")
        try:
            check_cache_timing(aux, expect_decode=full and i > 0)
            if i == 0:
                check_prefill_batch(aux, single_request=single_request)
            elif aux.get("prefill_batch") is not None:
                raise AssertionError(
                    "aux_info.prefill_batch: unexpected batch on a decode frame"
                )
            if aux["cache_timing"] != frames[0]["aux_info"]["cache_timing"]:
                raise AssertionError(
                    "aux_info.cache_timing: prefill snapshot changed during decode"
                )
            if full:
                if (
                    i > 1
                    and aux["pd_cache_load_time_us"]
                    != frames[1]["aux_info"]["pd_cache_load_time_us"]
                ):
                    raise AssertionError(
                        "aux_info.pd_cache_load_time_us: completed transfer time changed"
                    )
            else:
                fields = {
                    "input_len",
                    "output_len",
                    "step_output_len",
                    "reuse_len",
                    "cache_timing",
                }
                if i == 0:
                    fields.add("prefill_batch")
                if aux.keys() != fields:
                    raise AssertionError(
                        f"unexpected compact aux_info fields: {aux.keys() ^ fields}"
                    )
                if aux["output_len"] - previous_len != aux["step_output_len"]:
                    raise AssertionError(
                        "aux_info.step_output_len: inconsistent with output_len"
                    )
                previous_len = aux["output_len"]
        except AssertionError as error:
            raise AssertionError(f"frame {i}: {error}") from error
