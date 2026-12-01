"""Build metric queries and check sampling coverage for a Case."""

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Annotated, Literal

from ..config.validation import duration
from . import ExecutionError
from .step.step_registry import Targets


@dataclass(frozen=True)
class MetricTime:
    timestamp: str
    offset: str = "0s"

    def __post_init__(self):
        millis = duration(self.offset, negative=True) * 1000
        if millis != int(millis):
            raise ValueError("Metric time offset must contain integral milliseconds")

    def milliseconds(self):
        return round(epoch(self.timestamp) * 1000) + int(
            duration(self.offset, negative=True) * 1000
        )


@dataclass(frozen=True)
class MetricArgs(Targets):
    range: Annotated[list[str], "range"] = field(default_factory=lambda: ["-60s", "0s"])
    mode: Literal["interval", "series"] = "interval"
    start_at: MetricTime | None = None
    end_at: MetricTime | None = None
    window: Annotated[str, "duration"] | None = None
    step: Annotated[str, "duration"] | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.mode != "series" and (self.window is not None or self.step is not None):
            raise ValueError("window and step require series mode")
        for value in (self.window, self.step):
            if value is not None:
                millis = duration(value, positive=True) * 1000
                if millis < 1 or millis != int(millis):
                    raise ValueError(
                        "window and step must contain integral milliseconds"
                    )


@dataclass(frozen=True)
class LatencyArgs(MetricArgs):
    statistic: Literal["mean", "p95", "p99"] = "mean"


def epoch(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ExecutionError("Query time requires timezone")
    return parsed.timestamp()


async def query_instant(ctx, expression, at):
    monitor = ctx.runtime.monitoring
    if monitor is None:
        raise ExecutionError("This Case needs a runner-managed Prometheus")
    try:
        result = await monitor.query(expression, at, ctx.timeout)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ExecutionError(f"Prometheus query failed: {error}") from error
    ctx.records.emit(
        event="metric_query", query_time=ctx.query_time, at=at, promql=expression
    )
    return result


def query_window(ctx, args):
    end = epoch(ctx.query_time)
    start, stop = (duration(v, negative=True) for v in args.range)
    if args.start_at is not None or args.end_at is not None:
        # Align explicit timestamps to Prometheus' millisecond precision.
        now = round(end * 1000)
        fallback_start, fallback_end = (now + int(v * 1000) for v in (start, stop))
        start_ms = args.start_at.milliseconds() if args.start_at else fallback_start
        end_ms = args.end_at.milliseconds() if args.end_at else fallback_end
        if not start_ms < end_ms <= now:
            raise ExecutionError("Metric window must satisfy start < end <= query time")
        return end_ms / 1000, end_ms - start_ms
    millis = (stop - start) * 1000
    if millis < 1 or millis != int(millis):
        raise ExecutionError("Metric window must contain integral milliseconds")
    return end + float(stop), int(millis)


def select_metric_targets(ctx, args, role):
    available = {
        item["rpc"] for item in ctx.runtime.topology.list_active_endpoints(role)
    }
    targets = sorted(available) if args.targets is None else args.targets
    if not targets or set(targets) - available:
        raise ExecutionError(f"No known {role} metric targets or unknown address")
    expression = "|".join(re.escape(address) for address in targets)
    return f"role={json.dumps(role)},instance=~{json.dumps(expression)}", targets


def history_range(ctx, name, labels, millis):
    if labels is not None:
        return f"{name}{{{labels}}}[{millis}ms]"
    # A derived worker gauge: sum priority at each scrape before averaging over time.
    step = max(1, round(ctx.runtime.monitoring.interval * 1000))
    return f"({name})[{millis}ms:{step}ms]"


def _check_history(name, targets, series):
    labels = [samples[0].labels for samples in series]
    if {label.get("instance") for label in labels} != set(targets) or any(
        sample.value < 2 for samples in series for sample in samples
    ):
        raise ExecutionError("Incomplete metric coverage for selected instances")
    if name.endswith("_bucket"):
        buckets = {label.get("le") for label in labels}
        pairs = {(label.get("instance"), label.get("le")) for label in labels}
        # Frontend instances export the same histogram. Each must cover every observed bound.
        if (
            None in buckets
            or "+Inf" not in buckets
            or len(buckets) < 2
            or len(labels) != len(targets) * len(buckets)
            or len(pairs) != len(labels)
        ):
            raise ExecutionError(
                "Incomplete histogram bucket coverage for selected instances"
            )
    elif len(labels) != len(targets):
        raise ExecutionError("Incomplete metric coverage for selected instances")


async def query_counter(
    ctx, args, role, numerator, denominator=None, *, kind=None, unit_divisor=1
):
    millis = counter_window_ms(ctx, args)
    labels, targets = select_metric_targets(ctx, args, role)
    numerator_labels = labels + (f",kind={json.dumps(kind)}" if kind else "")
    histories = [(numerator, numerator_labels, targets)]

    def aggregate(name, selector):
        return f"sum(increase({name}{{{selector}}}[{millis}ms]))"

    expression = aggregate(numerator, numerator_labels)
    if denominator:
        histories.append((denominator, labels, targets))
        expression += " / " + aggregate(denominator, labels)
    else:
        expression += " / " + str(Decimal(millis) / 1000)
    if unit_divisor != 1:
        expression += f" / {unit_divisor}"
    return await query_metric_window(ctx, args, expression, histories)


def sample_period(ctx):
    # Like Grafana's minimum rate interval: enough scrapes for a stable counter delta.
    monitor = ctx.runtime.monitoring
    if monitor is None:
        raise ExecutionError("This Case needs a runner-managed Prometheus")
    return max(0.001, monitor.interval) * 4


def counter_window_ms(ctx, args):
    _, millis = query_window(ctx, args)
    if args.mode == "series":
        if args.window is not None:
            return int(duration(args.window) * 1000)
        return max(1, round(sample_period(ctx) * 1000))
    return millis


async def series_query(ctx, expression, start, end, step):
    monitor = ctx.runtime.monitoring
    if monitor is None:
        raise ExecutionError("This Case needs a runner-managed Prometheus")
    try:
        values = await monitor.query_range(expression, start, end, step, ctx.timeout)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ExecutionError(f"Prometheus range query failed: {error}") from error
    expected = int(round((end - start) / step)) + 1
    for samples in values:
        if len(samples) != expected or any(
            abs(sample.sample_time - (start + i * step)) > 0.001
            for i, sample in enumerate(samples)
        ):
            raise ExecutionError("Incomplete metric range coverage")
    ctx.records.emit(
        event="metric_query",
        query_time=ctx.query_time,
        start=start,
        end=end,
        interval_seconds=step,
        promql=expression,
    )
    return values


async def query_metric_window(ctx, args, expression, histories):
    at, millis = query_window(ctx, args)
    start = at - millis / 1000
    if args.mode == "series":
        step = float(duration(args.step)) if args.step else sample_period(ctx) / 4
        if args.step:
            step_ms = int(duration(args.step) * 1000)
            intervals = millis // step_ms
            count = intervals + 1
            at = (round(start * 1000) + intervals * step_ms) / 1000
        else:
            count = int(millis / 1000 / step)
            start = at - (count - 1) * step
        if not 1 <= count <= 10000:
            raise ExecutionError("series requires 1–10000 sampling points")
    ctx.records.emit(event="metric_window", start=start, end=at)

    if args.mode == "interval":
        for name, labels, targets in histories:
            counts = await query_instant(
                ctx, f"count_over_time({history_range(ctx, name, labels, millis)})", at
            )
            _check_history(name, targets, [[sample] for sample in counts])
        values = await query_instant(ctx, expression, at)
        if len(values) != 1 or not math.isfinite(values[0].value):
            raise ExecutionError("Metric query must return one finite sample")
        return values[0].value
    period_millis = counter_window_ms(ctx, args)
    for name, labels, targets in histories:
        coverage = await series_query(
            ctx,
            f"count_over_time({history_range(ctx, name, labels, period_millis)})",
            start,
            at,
            step,
        )
        _check_history(name, targets, coverage)
    values = await series_query(ctx, expression, start, at, step)
    if len(values) != 1:
        raise ExecutionError("Metric query must return one complete series")
    points = values[0]
    ctx.records.emit(
        event="metric_series",
        samples=[{"time": p.sample_time, "value": p.value} for p in points],
    )
    return [p.value for p in points]


async def query_gauge(ctx, args, role, name):
    if args.window is not None:
        raise ExecutionError(
            "window is only supported for counter and histogram queries"
        )
    _, millis = query_window(ctx, args)
    labels, targets = select_metric_targets(ctx, args, role)
    worker = f"sum by(instance)({name}{{{labels}}})"
    expression = (
        f"sum(avg_over_time({history_range(ctx, worker, None, millis)}))"
        if args.mode == "interval"
        else f"sum({worker})"
    )
    return await query_metric_window(ctx, args, expression, [(worker, None, targets)])


async def query_latency(ctx, args, name):
    millis = counter_window_ms(ctx, args)
    labels, targets = select_metric_targets(ctx, args, "frontend")
    if args.statistic == "mean":
        histories = [(name + suffix, labels, targets) for suffix in ("_sum", "_count")]
        expression = f"sum(increase({name}_sum{{{labels}}}[{millis}ms])) / sum(increase({name}_count{{{labels}}}[{millis}ms]))"
    else:
        histories = [(name + "_bucket", labels, targets)]
        quantile = {"p95": 0.95, "p99": 0.99}[args.statistic]
        expression = f"histogram_quantile({quantile}, sum by(le)(increase({name}_bucket{{{labels}}}[{millis}ms])))"
    return await query_metric_window(ctx, args, expression, histories)
