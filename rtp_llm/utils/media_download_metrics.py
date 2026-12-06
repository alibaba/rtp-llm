"""Remote media download observations reported as requests/s and bytes/s.

Set RTP_LLM_MEDIA_METRICS_HOSTS to at most 16 comma-separated host names
to split those final HTTP response hosts into individual series.
"""

import logging
import operator
import os
from threading import Lock
from typing import Optional, Protocol
from urllib.parse import urlsplit


class HttpResponse(Protocol):
    status_code: Optional[int]
    url: Optional[str]


_HTTP_RESPONSES = "py_rtp_media_download_http_response_qps"
_PAYLOAD_BYTES = "py_rtp_media_download_payload_bytes_per_second"
_KNOWN_HOSTS = frozenset(
    host.strip().lower().rstrip(".")
    for host in os.getenv("RTP_LLM_MEDIA_METRICS_HOSTS", "").split(",")[:16]
)

_logger = logging.getLogger(__name__)
_lock = Lock()
_metrics = None


def use_worker_media_metrics() -> None:
    """Enable the existing reporter in a spawned preprocessing worker."""
    from rtp_llm.aios.kmonitor.python_client.kmonitor.report_worker import report_worker

    # This process imports the service reporter but never enters its serving state.
    report_worker.before_report = None


def _initialize_metrics():
    from rtp_llm.aios.kmonitor.python_client.kmonitor.kmonitor import KMonitor

    monitor = KMonitor()
    tags = {} if monitor.default_tags.get("cluster") else {"cluster": "unknown"}
    return {
        _HTTP_RESPONSES: monitor.register_acc_metric(
            _HTTP_RESPONSES, {**tags, "status": "unknown", "storage_domain": "unknown"}
        ),
        _PAYLOAD_BYTES: monitor.register_acc_metric(
            _PAYLOAD_BYTES,
            {**tags, "transport": "unknown", "storage_domain": "unknown"},
        ),
    }


def _get_metrics():
    global _metrics
    if _metrics is not None:
        return _metrics
    with _lock:
        if _metrics is None:
            try:
                _metrics = _initialize_metrics()
            except Exception:
                _logger.warning(
                    "Could not initialize media download metrics", exc_info=True
                )
                _metrics = {}
        return _metrics


def _record(name, domain, label, value) -> None:
    metric = _get_metrics().get(name)
    if metric is not None:
        label_name = "status" if name == _HTTP_RESPONSES else "transport"
        try:
            metric.report(value, {"storage_domain": domain, label_name: label})
        except Exception:
            # Monitoring must not change the result of a download.
            _logger.debug("Could not record media download metrics", exc_info=True)


def _storage_domain(url: Optional[str]) -> str:
    if not url:
        return "unknown"
    try:
        host = (urlsplit(url).hostname or "").rstrip(".")
    except (TypeError, ValueError):
        return "unknown"
    if not host:
        return "unknown"
    return host if host in _KNOWN_HOSTS else "other"


def _status_bucket(status_code: Optional[int]) -> str:
    if status_code is None:
        return "unknown"
    try:
        code = operator.index(status_code)
    except TypeError:
        return "unknown"
    if 100 <= code <= 599:
        return "503" if code == 503 else f"{code // 100}xx"
    return "unknown"


def record_http_response(response: HttpResponse) -> None:
    """Count one final HTTP GET response, including unsuccessful statuses."""
    _record(
        _HTTP_RESPONSES,
        _storage_domain(response.url),
        _status_bucket(response.status_code),
        1,
    )


def record_http_payload(size: int, response: HttpResponse) -> None:
    """Count bytes already consumed from a successful HTTP body."""
    _record(_PAYLOAD_BYTES, _storage_domain(response.url), "http", size)


def record_oss_payload(size: int) -> None:
    """Count bytes already consumed by the OSS SDK."""
    _record(_PAYLOAD_BYTES, "unknown", "oss", size)
