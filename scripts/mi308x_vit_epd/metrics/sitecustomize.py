"""Save serving-time Python KMonitor reports from a benchmark process."""
import json
import os
import time

path = os.environ.get("RTP_BENCH_METRIC_SAMPLES")
if path:
    from rtp_llm.metrics.kmonitor_metric_reporter import MetricReporter, ServiceState

    report = MetricReporter.report
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)

    def capture(self, metric, value=1, tags=None):
        serving = self._state == ServiceState.SERVING
        result = report(self, metric, value, tags)
        if serving:
            sample = [time.monotonic_ns(), os.getpid(), metric.value, value, tags or {}]
            os.write(fd, (json.dumps(sample, default=str) + "\n").encode())
        return result

    MetricReporter.report = capture
