"""Request-local per-window 3-stage timing for a sampled DashSC response stream.

Uses a telescoping sum so hot loops make ZERO per-frame method calls:
  - model_rpc_client accumulates ``er_tot`` (engine_read) directly in a slot
  - servicer accumulates local ``yr_tot`` (yield_resume) around ``yield resp``
  - at each ``report_interval_iterations`` boundary (default 1,000), ``flush()``
    computes ``frontend_process = window_elapsed - engine_read - yield_resume``
    and emits one ``dash_sc.stream_timing_window`` trace event.
"""

from dataclasses import dataclass
import time
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from rtp_llm.telemetry.tracing import RequestTraceState


DEFAULT_REPORT_INTERVAL_ITERATIONS = 1_000
STREAM_TIMING_EVENT_NAME = "dash_sc.stream_timing_window"


def validate_report_interval_iterations(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("report_interval_iterations must be a positive integer")
    return value


@dataclass(slots=True)
class StreamWindowReport:
    """Fixed-schema timing snapshot emitted once per window."""

    report_interval_iterations: int
    window_index: int
    window_start_iteration: int
    window_end_iteration: int
    window_iterations: int
    total_iterations: int
    window_output_tokens: int
    total_output_tokens: int
    window_elapsed_ms: float
    is_final: bool
    iteration_avg_ms: Optional[float] = None
    first_engine_read_ms: Optional[float] = None
    first_pull_ms: Optional[float] = None
    engine_read_count: int = 0
    engine_read_total_ms: float = 0.0
    engine_read_end_count: int = 0
    engine_read_end_total_ms: float = 0.0
    frontend_process_count: int = 0
    frontend_process_total_ms: float = 0.0
    yield_resume_count: int = 0
    yield_resume_total_ms: float = 0.0

    def to_attributes(self) -> Dict[str, Any]:
        attrs: Dict[str, Any] = {
            "report_interval_iterations": self.report_interval_iterations,
            "window_index": self.window_index,
            "window_start_iteration": self.window_start_iteration,
            "window_end_iteration": self.window_end_iteration,
            "window_iterations": self.window_iterations,
            "total_iterations": self.total_iterations,
            "window_output_tokens": self.window_output_tokens,
            "total_output_tokens": self.total_output_tokens,
            "window_elapsed_ms": self.window_elapsed_ms,
            "is_final": self.is_final,
        }
        if self.iteration_avg_ms is not None:
            attrs["iteration_avg_ms"] = self.iteration_avg_ms
        if self.first_engine_read_ms is not None:
            attrs["first_engine_read_ms"] = self.first_engine_read_ms
        if self.first_pull_ms is not None:
            attrs["first_pull_ms"] = self.first_pull_ms
        if self.engine_read_count:
            attrs["engine_read.count"] = self.engine_read_count
            attrs["engine_read.total_ms"] = self.engine_read_total_ms
            attrs["engine_read.avg_ms"] = (
                self.engine_read_total_ms / self.engine_read_count
            )
        if self.engine_read_end_count:
            attrs["engine_read_end.count"] = self.engine_read_end_count
            attrs["engine_read_end.total_ms"] = self.engine_read_end_total_ms
            attrs["engine_read_end.avg_ms"] = (
                self.engine_read_end_total_ms / self.engine_read_end_count
            )
        if self.frontend_process_count:
            attrs["frontend_process.count"] = self.frontend_process_count
            attrs["frontend_process.total_ms"] = self.frontend_process_total_ms
            attrs["frontend_process.avg_ms"] = (
                self.frontend_process_total_ms / self.frontend_process_count
            )
        if self.yield_resume_count:
            attrs["yield_resume.count"] = self.yield_resume_count
            attrs["yield_resume.total_ms"] = self.yield_resume_total_ms
            attrs["yield_resume.avg_ms"] = (
                self.yield_resume_total_ms / self.yield_resume_count
            )
        return attrs


class StreamTimeline:
    """Zero-per-frame-call 3-stage window accumulator.

    Instantiated once per sampled request (attached to that request's
    ``RequestTraceState`` in ``CURRENT_TRACE_STATE`` ``ContextVar``), so
    concurrent requests never share an instance. Within a single request it is
    driven serially on the request's asyncio coroutine chain (no lock needed).
    """

    __slots__ = (
        "_state",
        "report_interval_iterations",
        "_window_index",
        "_window_start",
        "_last_iterations",
        "_last_tokens",
        "_finished",
        "er_cnt",
        "er_tot",
        "end_cnt",
        "end_tot",
        "first_read_s",
        "_first_pull_s",
        "_first_resp_seen",
        "_first_tok_seen",
        "_reported_tokens",
    )

    def __init__(
        self,
        started_ns: int,
        report_interval_iterations: int = DEFAULT_REPORT_INTERVAL_ITERATIONS,
        *,
        state: Optional["RequestTraceState"] = None,
    ):
        del started_ns
        self._state = state
        self.report_interval_iterations = validate_report_interval_iterations(
            report_interval_iterations
        )
        self._window_index = 0
        self._window_start = time.monotonic()
        self._last_iterations = 0
        self._last_tokens = 0
        self._finished = False
        self.er_cnt = 0
        self.er_tot = 0.0
        self.end_cnt = 0
        self.end_tot = 0.0
        self.first_read_s: Optional[float] = None
        self._first_pull_s: Optional[float] = None
        self._first_resp_seen = False
        self._first_tok_seen = False
        self._reported_tokens = 0

    def record_milestone(
        self,
        timeline: Any,
        token_count: int,
        total_output_tokens: int,
        finished: bool,
        finish_reason: Any,
    ) -> bool:
        """Record first-response, first-token, and finished milestones once.

        Returns True while the first token has not yet been observed.
        """
        has_tokens = token_count > 0
        if has_tokens and not self._first_tok_seen:
            if self._state is not None:
                self._state.record_frontend_output_tokens(token_count)
            self._reported_tokens = total_output_tokens
            self._first_tok_seen = True
        elif finished and self._state is not None:
            pending = total_output_tokens - self._reported_tokens
            if pending > 0:
                self._state.record_frontend_output_tokens(pending)
                self._reported_tokens = total_output_tokens
        if not self._first_resp_seen or has_tokens or finished:
            timeline.response_yielded(
                has_tokens=has_tokens,
                finished=finished,
                finish_reason=finish_reason,
            )
            self._first_resp_seen = True
        return not self._first_tok_seen

    def mark_first_frame(self, ready: float) -> None:
        """Separate frame-1 prefill/TTFT from decode window totals."""
        if self._first_pull_s is None and self.first_read_s is not None:
            self._first_pull_s = max(0.0, ready - self._window_start)
            self._window_start = ready

    def flush(
        self,
        total_iterations: int,
        total_output_tokens: int,
        yr_tot: float = 0.0,
        *,
        now: Optional[float] = None,
        is_final: bool = False,
    ) -> Optional[StreamWindowReport]:
        w_iters = total_iterations - self._last_iterations
        if w_iters <= 0 and self.end_cnt == 0:
            return None
        if now is None:
            now = time.monotonic()
        self._window_index += 1
        elapsed_s = max(0.0, now - self._window_start)
        er_s = max(0.0, self.er_tot)
        end_s = max(0.0, self.end_tot)
        yr_s = max(0.0, yr_tot)
        fp_cnt = (
            w_iters - 1
            if (self._window_index == 1 and self._first_pull_s is not None)
            else w_iters
        )
        fp_s = max(0.0, elapsed_s - er_s - end_s - yr_s) if fp_cnt > 0 else 0.0

        report = StreamWindowReport(
            report_interval_iterations=self.report_interval_iterations,
            window_index=self._window_index,
            window_start_iteration=(
                self._last_iterations + 1 if w_iters > 0 else total_iterations
            ),
            window_end_iteration=total_iterations,
            window_iterations=w_iters,
            total_iterations=total_iterations,
            window_output_tokens=total_output_tokens - self._last_tokens,
            total_output_tokens=total_output_tokens,
            window_elapsed_ms=elapsed_s * 1000.0,
            is_final=is_final,
            iteration_avg_ms=(elapsed_s * 1000.0 / w_iters) if w_iters > 0 else None,
            first_engine_read_ms=(
                self.first_read_s * 1000.0 if self.first_read_s is not None else None
            ),
            first_pull_ms=(
                self._first_pull_s * 1000.0 if self._first_pull_s is not None else None
            ),
            engine_read_count=self.er_cnt,
            engine_read_total_ms=er_s * 1000.0,
            engine_read_end_count=self.end_cnt,
            engine_read_end_total_ms=end_s * 1000.0,
            frontend_process_count=fp_cnt,
            frontend_process_total_ms=fp_s * 1000.0,
            yield_resume_count=w_iters,
            yield_resume_total_ms=yr_s * 1000.0,
        )

        self._window_start = now
        self._last_iterations = total_iterations
        self._last_tokens = total_output_tokens
        self.er_cnt = self.end_cnt = 0
        self.er_tot = self.end_tot = 0.0
        self.first_read_s = self._first_pull_s = None
        if self._state is not None:
            try:
                self._state.add_event(STREAM_TIMING_EVENT_NAME, report.to_attributes())
            except Exception:
                pass
        return report

    def finish(
        self,
        total_iterations: int,
        total_output_tokens: int,
        yr_tot: float = 0.0,
        *,
        now: Optional[float] = None,
    ) -> Optional[StreamWindowReport]:
        if self._finished:
            return None
        self._finished = True
        return self.flush(
            total_iterations, total_output_tokens, yr_tot, now=now, is_final=True
        )

    def close(
        self,
        total_iterations: int = 0,
        total_output_tokens: int = 0,
        yr_tot: float = 0.0,
        pending_yield_start: float = 0.0,
    ) -> None:
        try:
            if pending_yield_start:
                yr_tot += time.monotonic() - pending_yield_start
            if self._first_tok_seen and self._state is not None:
                remaining = total_output_tokens - self._reported_tokens
                if remaining > 0:
                    self._state.record_frontend_output_tokens(remaining)
                    self._reported_tokens = total_output_tokens
            self.finish(total_iterations, total_output_tokens, yr_tot)
        except Exception:
            pass
        finally:
            if self._state is not None and self._state.stream_timing is self:
                self._state.stream_timing = None
