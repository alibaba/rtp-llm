"""
VIT Proxy Server - 主进程代理服务器
负责接收外部请求并分发到工作进程，解决 SO_REUSEPORT 流量打偏问题
"""

import logging
import queue
import threading
import time
import uuid
from collections import defaultdict
from typing import NamedTuple, Optional

import grpc

from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import (
    CacheStatusPB,
    CacheVersionPB,
    EmptyPB,
    MultimodalHashRequestPB,
    MultimodalInputsPB,
    MultimodalOutputPB,
    ReleaseLeasePB,
    StatusVersionPB,
    WorkerStatusPB,
)
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2_grpc import (
    MultimodalRpcServiceServicer,
    MultimodalRpcServiceStub,
    add_MultimodalRpcServiceServicer_to_server,
)
from rtp_llm.metrics import kmonitor
from rtp_llm.metrics.kmonitor_metric_reporter import AccMetrics, GaugeMetrics
from rtp_llm.multimodal.mm_profiler import MMProfiler
from rtp_llm.multimodal.transport.base import RDMA_CLAIM_HEADER
from rtp_llm.multimodal.transport.proxy_router import MMOutputProxyRouter
from rtp_llm.server.request_headers import dashscope_greennet_metadata
from rtp_llm.server.vit_rpc_constants import VIT_ERROR_REPORTED_METADATA_KEY
from rtp_llm.server.vit_rpc_control import create_vit_rpc_server

# Proxy forwarding includes transport and serialization after the worker's
# preprocessing budget. The margin lets the worker return its own timeout error;
# the caller's gRPC deadline remains the hard upper bound. Worker failover shares
# one deadline, so a slow worker cannot restart this budget for every candidate.
VIT_WORKER_RPC_TIMEOUT_MARGIN_SECONDS = 5.0
DEFAULT_PROXY_RPC_TIMEOUT_SECONDS = (
    VitConfig.DEFAULT_MM_TIMEOUT_MS / 1000.0 + VIT_WORKER_RPC_TIMEOUT_MARGIN_SECONDS
)
# CPU scheduling delays are not evidence that a previously healthy child died.
# Retain only a bounded last-success grace on probe deadlines; explicit failures
# still invalidate the child. Load has a shorter lifetime than liveness.
STATUS_CHECK_TIMEOUT_SEC = 1.0
WORKER_RECOVERY_INTERVAL_SEC = 1.0
STATUS_TIMEOUT_GRACE_SEC = 5.0
LOAD_SNAPSHOT_MAX_AGE_SEC = 1.0
# Only UNAVAILABLE triggers worker failover (and marking the worker unhealthy).
# RESOURCE_EXHAUSTED (scheduler queue backpressure) is deliberately NOT here: by
# design it is returned directly to the client (no failover to another worker),
# and — because it is not in this set — the overloaded worker is NOT marked
# unhealthy, so it keeps receiving traffic once it drains. The client decides
# whether to retry or back off.
RETRYABLE_WORKER_RPC_CODES = {
    grpc.StatusCode.UNAVAILABLE,
}


def resolve_min_healthy_workers(worker_count: int, configured_min: int = 0) -> int:
    if type(worker_count) is not int or worker_count <= 0:
        raise ValueError(
            f"VIT worker count must be a positive integer, got {worker_count!r}"
        )
    if type(configured_min) is not int or not 0 <= configured_min <= worker_count:
        raise ValueError(
            "VIT_PROXY_MIN_HEALTHY_WORKERS must be 0 (auto) or in "
            f"1..{worker_count}, got {configured_min!r}"
        )
    # Default 1, not ceil(N/2): FlexLB retires the aggregate VIT endpoint once the
    # gRPC status plane reports it unhealthy, and VitCacheSelector has no fallback
    # — a default majority quorum would un-route a proxy that can still serve
    # with the surviving workers, failing 100% of multimodal requests with
    # NO_VIT_WORKER/ROUTE_ERROR while base kept degraded 1/N service. Majority
    # arbitration stays available as an explicit opt-in via
    # VIT_PROXY_MIN_HEALTHY_WORKERS.
    return 1 if configured_min == 0 else configured_min


def resolve_default_rpc_timeout_seconds(
    configured_timeout_ms: Optional[int],
) -> float:
    if configured_timeout_ms is not None and configured_timeout_ms > 0:
        return configured_timeout_ms / 1000.0 + VIT_WORKER_RPC_TIMEOUT_MARGIN_SECONDS
    return DEFAULT_PROXY_RPC_TIMEOUT_SECONDS


def _resolve_rpc_timeout_seconds(
    request: "MultimodalInputsPB",
    default_timeout_seconds: float = DEFAULT_PROXY_RPC_TIMEOUT_SECONDS,
) -> float:
    """Resolve each input's complete RPC budget, then use the longest one."""
    if request.timeout_ms > 0:
        return min(request.timeout_ms / 1000.0, default_timeout_seconds)
    max_timeout_seconds = 0.0
    for mm_input in request.multimodal_inputs:
        cfg_ms = mm_input.mm_preprocess_config.mm_timeout_ms
        resolved_timeout_seconds = (
            cfg_ms / 1000.0 + VIT_WORKER_RPC_TIMEOUT_MARGIN_SECONDS
            if cfg_ms > 0
            else default_timeout_seconds
        )
        max_timeout_seconds = max(max_timeout_seconds, resolved_timeout_seconds)
    return max_timeout_seconds or default_timeout_seconds


def _now_us() -> int:
    return time.monotonic_ns() // 1000


def _get_context_time_remaining_seconds(context) -> Optional[float]:
    if context is None or not hasattr(context, "time_remaining"):
        return None
    try:
        return context.time_remaining()
    except Exception as e:
        logging.warning("Failed to read gRPC context time remaining: %s", e)
        return None


def _resolve_forwarding_deadline_seconds(timeout_seconds: float, context) -> float:
    context_remaining_s = _get_context_time_remaining_seconds(context)
    if context_remaining_s is not None:
        timeout_seconds = min(timeout_seconds, max(context_remaining_s, 0.0))
    return time.monotonic() + max(timeout_seconds, 0.0)


def _resolve_forwarding_timeout_seconds(
    deadline_seconds: float,
) -> Optional[float]:
    remaining_seconds = deadline_seconds - time.monotonic()
    if remaining_seconds <= 0:
        return None
    return remaining_seconds


def _resolve_status_check_deadline_seconds(context) -> Optional[float]:
    context_remaining_s = _get_context_time_remaining_seconds(context)
    if context_remaining_s is not None and context_remaining_s <= 0:
        return None
    timeout_s = STATUS_CHECK_TIMEOUT_SEC
    if context_remaining_s is not None:
        timeout_s = min(timeout_s, context_remaining_s)
    return time.monotonic() + timeout_s


def _resolve_status_check_timeout_seconds(deadline_s: float) -> Optional[float]:
    remaining_s = deadline_s - time.monotonic()
    if remaining_s <= 0:
        return None
    return remaining_s


def _set_worker_status_role(worker_status: WorkerStatusPB) -> WorkerStatusPB:
    if not worker_status.role:
        worker_status.role = "VIT"
    return worker_status


def _log_worker_status_rpc_error(worker_address: str, error: grpc.RpcError):
    logging.warning(
        "VIT worker %s status check failed: %s - %s",
        worker_address,
        error.code(),
        error.details(),
    )


def _log_worker_status_error(worker_address: str, error: Exception):
    logging.warning(
        "VIT worker %s status check failed: %s",
        worker_address,
        error,
    )


def _get_status_call_result(
    worker_address: str, status_call: grpc.Future
) -> tuple[Optional[WorkerStatusPB], bool]:
    try:
        worker_status = status_call.result(timeout=0)
        if worker_status.alive:
            return _set_worker_status_role(worker_status), False
        logging.warning(
            "VIT worker %s reported not alive during proxy status check",
            worker_address,
        )
    except grpc.RpcError as e:
        _log_worker_status_rpc_error(worker_address, e)
        try:
            return None, e.code() == grpc.StatusCode.DEADLINE_EXCEEDED
        except Exception:
            return None, False
    except Exception as e:
        _log_worker_status_error(worker_address, e)
    return None, False


def _is_retryable_worker_rpc_error(error: grpc.RpcError) -> bool:
    try:
        return error.code() in RETRYABLE_WORKER_RPC_CODES
    except Exception:
        return False


class StatusProbeResult(NamedTuple):
    worker_address: str
    worker_status: Optional[WorkerStatusPB]
    timed_out: bool


class _WorkerStatusProbe:
    """One in-flight worker probe shared by concurrent proxy status requests."""

    def __init__(self, future: grpc.Future, health_version: int):
        self.future = future
        self.health_version = health_version
        self._lock = threading.Lock()
        self._completed = False
        self._result: Optional[StatusProbeResult] = None
        self._waiters: list[queue.Queue] = []

    def subscribe(self, completed_status_calls: queue.Queue):
        result = None
        with self._lock:
            if self._completed:
                result = self._result
            else:
                self._waiters.append(completed_status_calls)
        if result is not None:
            completed_status_calls.put(result)

    def complete(self, result: StatusProbeResult):
        with self._lock:
            if self._completed:
                return
            self._completed = True
            self._result = result
            waiters = self._waiters
            self._waiters = []
        for completed_status_calls in waiters:
            completed_status_calls.put(result)

    def cancel(self):
        if not self.future.done():
            self.future.cancel()


def _worker_already_reported_vit_error(error: Optional[BaseException]) -> bool:
    if error is None:
        return False
    try:
        metadata = error.trailing_metadata()
    except Exception:
        return False
    return any(
        key == VIT_ERROR_REPORTED_METADATA_KEY and value in ("1", b"1")
        for key, value in (metadata or ())
    )


def _forward_worker_error_metadata(context, error: BaseException) -> None:
    """Forward public worker error details without exposing the dedupe marker."""
    if context is None:
        return
    try:
        metadata = error.trailing_metadata()
    except Exception:
        return
    public_metadata = tuple(
        (key, value)
        for key, value in (metadata or ())
        if key != VIT_ERROR_REPORTED_METADATA_KEY
    )
    if public_metadata:
        context.set_trailing_metadata(public_metadata)


def _report_vit_error_qps(error: Optional[BaseException] = None) -> None:
    if _worker_already_reported_vit_error(error):
        return
    try:
        kmonitor.report(AccMetrics.VIT_ERROR_QPS_METRIC, 1)
    except Exception:
        # Telemetry failures must not hide the original RPC failure.
        logging.exception("Failed to report ViT error QPS")


class LoadBalancer:
    """负载均衡器，支持轮询和最少连接算法"""

    def __init__(
        self,
        worker_addresses: list[str],
        strategy: str = "round_robin",
        initially_alive: bool = True,
    ):
        """
        Args:
            worker_addresses: 工作进程地址列表，格式如 ['localhost:9202', 'localhost:9203']
            strategy: 负载均衡策略，'round_robin' 或 'least_connections'
        """
        self.worker_addresses = worker_addresses
        self.strategy = strategy
        self.current_index = 0
        self.connection_counts = defaultdict(int)  # 记录每个工作进程的连接数
        self.worker_alive = {addr: initially_alive for addr in worker_addresses}
        self._health_versions = {addr: 0 for addr in worker_addresses}
        self.lock = threading.Lock()

    def get_worker_address(self) -> str:
        """获取工作进程地址"""
        return self.worker_addresses

    def get_health_version(self, worker_address: str) -> int:
        with self.lock:
            return self._health_versions.get(worker_address, 0)

    def apply_worker_observation(
        self,
        worker_address: str,
        alive: bool,
        expected_version: Optional[int] = None,
    ) -> tuple[bool, bool]:
        """Apply a current observation; return ``(applied, resulting_alive)``.

        ``applied`` is False when the expected version does not match, i.e. a
        newer event already superseded this observation.
        """
        with self.lock:
            if worker_address not in self.worker_alive:
                return False, False
            version = self._health_versions.get(worker_address, 0)
            if expected_version is not None and version != expected_version:
                return False, self.worker_alive[worker_address]
            self.worker_alive[worker_address] = alive
            self._health_versions[worker_address] = version + 1
            return True, alive

    def set_worker_alive(
        self,
        worker_address: str,
        alive: bool,
        expected_version: Optional[int] = None,
    ) -> bool:
        """Apply a current observation and return the resulting alive state."""
        return self.apply_worker_observation(worker_address, alive, expected_version)[1]

    def get_alive_worker_addresses(self) -> list[str]:
        with self.lock:
            return [
                addr
                for addr in self.worker_addresses
                if self.worker_alive.get(addr, True)
            ]

    def _candidate_workers(
        self, excluded_workers: Optional[set[str]] = None
    ) -> list[str]:
        excluded_workers = excluded_workers or set()
        return [
            addr
            for addr in self.worker_addresses
            if self.worker_alive.get(addr, True) and addr not in excluded_workers
        ]

    def get_worker(self, excluded_workers: Optional[set[str]] = None) -> str:
        """获取下一个工作进程地址"""
        with self.lock:
            worker_addresses = self._candidate_workers(excluded_workers)
            if not worker_addresses:
                raise RuntimeError("No healthy worker addresses available")

            if self.strategy == "round_robin":
                worker = worker_addresses[self.current_index % len(worker_addresses)]
                self.current_index += 1
                return worker
            elif self.strategy == "least_connections":
                # 选择连接数最少的工作进程
                min_connections = min(
                    self.connection_counts[addr] for addr in worker_addresses
                )
                candidates = [
                    addr
                    for addr in worker_addresses
                    if self.connection_counts[addr] == min_connections
                ]
                # 如果有多个候选，使用轮询选择。current_index 保持单调递增，
                # 仅在选择时对 candidates 取模，避免候选集合变化时偏向头部。
                worker = candidates[self.current_index % len(candidates)]
                self.current_index += 1
                return worker
            else:
                raise ValueError(f"Unknown strategy: {self.strategy}")

    def increment_connections(self, worker_address: str):
        """增加工作进程的连接计数"""
        with self.lock:
            self.connection_counts[worker_address] += 1

    def decrement_connections(self, worker_address: str):
        """减少工作进程的连接计数"""
        with self.lock:
            if worker_address in self.connection_counts:
                self.connection_counts[worker_address] = max(
                    0, self.connection_counts[worker_address] - 1
                )


class WorkerConnectionPool:
    """工作进程连接池，管理到各个工作进程的 gRPC 连接"""

    def __init__(self, worker_addresses: list[str]):
        self.worker_addresses = worker_addresses
        self.channels: dict[str, grpc.Channel] = {}
        self.stubs: dict[str, MultimodalRpcServiceStub] = {}
        self.lock = threading.Lock()

    def get_stub(self, worker_address: str) -> MultimodalRpcServiceStub:
        """获取工作进程的 stub，如果不存在则创建"""
        with self.lock:
            if worker_address not in self.channels:
                channel = grpc.insecure_channel(
                    worker_address,
                    options=[
                        ("grpc.max_send_message_length", 1024 * 1024 * 1024),
                        ("grpc.max_receive_message_length", 1024 * 1024 * 1024),
                    ],
                )
                from rtp_llm.telemetry.vit_rpc import VitClientTraceInterceptor

                channel = grpc.intercept_channel(
                    channel, VitClientTraceInterceptor(worker_address)
                )
                stub = MultimodalRpcServiceStub(channel)
                self.channels[worker_address] = channel
                self.stubs[worker_address] = stub
                logging.info(f"Created connection to worker: {worker_address}")
            return self.stubs[worker_address]

    def close_all(self):
        """关闭所有连接"""
        with self.lock:
            for address, channel in self.channels.items():
                try:
                    channel.close()
                    logging.info(f"Closed connection to worker: {address}")
                except Exception as e:
                    logging.warning(f"Error closing connection to {address}: {e}")
            self.channels.clear()
            self.stubs.clear()


class VitProxyRpcServer(MultimodalRpcServiceServicer):
    """VIT 代理 RPC 服务器，将请求转发到工作进程"""

    def __init__(
        self,
        load_balancer: LoadBalancer,
        connection_pool: WorkerConnectionPool,
        default_rpc_timeout_seconds: float = DEFAULT_PROXY_RPC_TIMEOUT_SECONDS,
        transport_config=None,
        min_healthy_workers: int = 0,
    ):
        self.min_healthy_workers = resolve_min_healthy_workers(
            len(load_balancer.worker_addresses), min_healthy_workers
        )
        self.load_balancer = load_balancer
        self.connection_pool = connection_pool
        self.default_rpc_timeout_seconds = default_rpc_timeout_seconds
        self._hash_worker_instance = uuid.uuid4().hex
        self.profiler = MMProfiler()
        self._transport_router = MMOutputProxyRouter(
            connection_pool, transport_config, load_balancer.worker_addresses
        )
        kmonitor.init()
        self._status_probes: dict[str, _WorkerStatusProbe] = {}
        self._status_probes_lock = threading.Lock()
        self._status_probes_stopped = False
        self._last_worker_status: dict[str, tuple[float, WorkerStatusPB]] = {}
        self._worker_count_metric_lock = threading.Lock()

    @staticmethod
    def _abort_unavailable(context, details: str):
        abort = getattr(context, "abort", None) if context is not None else None
        if abort is not None:
            abort(grpc.StatusCode.UNAVAILABLE, details)
        if context is not None:
            context.set_code(grpc.StatusCode.UNAVAILABLE)
            context.set_details(details)
        raise RuntimeError(details)

    @staticmethod
    def _abort_deadline_exceeded(context, details: str):
        abort = getattr(context, "abort", None) if context is not None else None
        if abort is not None:
            abort(grpc.StatusCode.DEADLINE_EXCEEDED, details)
        if context is not None:
            context.set_code(grpc.StatusCode.DEADLINE_EXCEEDED)
            context.set_details(details)
        raise RuntimeError(details)

    @staticmethod
    def _abort_with_worker_status(context, error: grpc.RpcError):
        """Propagate a worker's non-retryable status (e.g. RESOURCE_EXHAUSTED
        overload) to the proxy's caller verbatim. A bare re-raise of the
        client-side RpcError would surface as UNKNOWN. Mirrors _abort_unavailable
        so both real and test contexts carry the exact code/details."""
        code = error.code()
        details = error.details()
        _forward_worker_error_metadata(context, error)
        abort = getattr(context, "abort", None) if context is not None else None
        if abort is not None:
            abort(code, details)
        if context is not None:
            context.set_code(code)
            context.set_details(details)
        raise error

    def GetMultimodalHashes(self, request: MultimodalHashRequestPB, context):
        """Acquire routing hashes through the same worker pool as embeddings."""
        deadline = _resolve_forwarding_deadline_seconds(
            (request.timeout_ms or 120000) / 1000.0, context
        )
        attempted = set()
        while len(attempted) < len(self.load_balancer.worker_addresses):
            timeout = _resolve_forwarding_timeout_seconds(deadline)
            if timeout is None:
                self._abort_deadline_exceeded(context, "ViT hash forwarding timeout")
            try:
                worker = self.load_balancer.get_worker(attempted)
            except RuntimeError:
                break
            attempted.add(worker)
            self.load_balancer.increment_connections(worker)
            try:
                stub = self.connection_pool.get_stub(worker)
                call = stub.GetMultimodalHashes.future(
                    request,
                    timeout=timeout,
                    metadata=dashscope_greennet_metadata(
                        dict(context.invocation_metadata() or ())
                    ),
                )
                if not context.add_callback(call.cancel):
                    call.cancel()
                response = call.result()
                # The endpoint represents this worker pool. Probe and fill may
                # reach different children; their UUIDs are not endpoint restarts.
                response.worker_instance = self._hash_worker_instance
                self.load_balancer.set_worker_alive(worker, True)
                return response
            except grpc.RpcError as error:
                if not _is_retryable_worker_rpc_error(error):
                    self._abort_with_worker_status(context, error)
                self.load_balancer.set_worker_alive(worker, False)
            finally:
                self.load_balancer.decrement_connections(worker)
        self._abort_unavailable(context, "No healthy ViT worker for hash acquisition")

    def RemoteMultimodalEmbedding(
        self, request: MultimodalInputsPB, context
    ) -> MultimodalOutputPB:
        """将请求转发到工作进程"""
        tags = {"source": "vit_proxy"}
        rpc_start_us = _now_us()
        lifecycle_reported = False

        def _report_lifecycle():
            nonlocal lifecycle_reported
            if lifecycle_reported:
                return
            lifecycle_reported = True
            kmonitor.report(
                GaugeMetrics.VIT_RPC_PROXY_LIFECYCLE_RT_US_METRIC,
                _now_us() - rpc_start_us,
                tags,
            )

        callback_added = False
        if hasattr(context, "add_callback"):
            callback_added = context.add_callback(_report_lifecycle)

        kmonitor.report(AccMetrics.VIT_QPS_METRIC, 1, tags)
        kmonitor.report(
            GaugeMetrics.VIT_RPC_REQUEST_BYTES_METRIC, request.ByteSize(), tags
        )

        attempted_workers: set[str] = set()
        last_error: Optional[Exception] = None
        exhausted_workers = False
        try:
            request_timeout_s = _resolve_rpc_timeout_seconds(
                request, self.default_rpc_timeout_seconds
            )
            forwarding_deadline_s = _resolve_forwarding_deadline_seconds(
                request_timeout_s, context
            )
            timeout_exhausted = False
            while len(attempted_workers) < len(self.load_balancer.worker_addresses):
                attempt_timeout_s = _resolve_forwarding_timeout_seconds(
                    forwarding_deadline_s
                )
                if attempt_timeout_s is None:
                    timeout_exhausted = True
                    break
                worker_address = None
                try:
                    worker_address = self.load_balancer.get_worker(attempted_workers)
                except RuntimeError as e:
                    last_error = e
                    break

                attempted_workers.add(worker_address)
                self.load_balancer.increment_connections(worker_address)
                try:
                    try:
                        stub = self.connection_pool.get_stub(worker_address)
                    except Exception as e:
                        last_error = e
                        logging.error(
                            "Error getting stub for worker %s: %s",
                            worker_address,
                            e,
                        )
                        kmonitor.report(
                            AccMetrics.VIT_RPC_PROXY_ERROR_QPS_METRIC,
                            1,
                            {
                                "source": "vit_proxy",
                                "reason": "exception",
                                "worker": worker_address,
                            },
                        )
                        self.load_balancer.set_worker_alive(worker_address, False)
                        continue

                    logging.debug(
                        f"Forwarding request to worker {worker_address}, "
                        "connections: "
                        f"{self.load_balancer.connection_counts[worker_address]}, "
                        f"timeout: {attempt_timeout_s}s"
                    )
                    worker_rpc_start_us = _now_us()
                    metadata = dict(context.invocation_metadata() or ())
                    worker_metadata = list(dashscope_greennet_metadata(metadata))
                    if metadata.get(RDMA_CLAIM_HEADER) == "1":
                        worker_metadata.append((RDMA_CLAIM_HEADER, "1"))
                    worker_call = stub.RemoteMultimodalEmbedding.future(
                        request,
                        timeout=attempt_timeout_s,
                        metadata=tuple(worker_metadata),
                    )
                    if not context.add_callback(worker_call.cancel):
                        worker_call.cancel()
                    response = worker_call.result()
                    self.load_balancer.set_worker_alive(worker_address, True)
                    self._transport_router.record_receipt(worker_address, response)
                    kmonitor.report(
                        GaugeMetrics.VIT_RPC_PROXY_TO_WORKER_RT_US_METRIC,
                        _now_us() - worker_rpc_start_us,
                        {"source": "vit_proxy", "worker": worker_address},
                    )
                    kmonitor.report(
                        GaugeMetrics.VIT_RPC_RESPONSE_BYTES_METRIC,
                        response.ByteSize(),
                        tags,
                    )

                    kmonitor.report(AccMetrics.VIT_SUCCESS_QPS_METRIC, 1)
                    self.profiler.on_request_complete()

                    return response
                except grpc.RpcError as e:
                    last_error = e
                    logging.error(
                        "RPC error when forwarding to worker %s: %s - %s",
                        worker_address,
                        e.code(),
                        e.details(),
                    )
                    kmonitor.report(
                        AccMetrics.VIT_RPC_PROXY_ERROR_QPS_METRIC,
                        1,
                        {
                            "source": "vit_proxy",
                            "reason": "grpc_error",
                            "grpc_code": str(e.code()),
                            "worker": worker_address or "unknown",
                        },
                    )
                    if worker_address and _is_retryable_worker_rpc_error(e):
                        self.load_balancer.set_worker_alive(worker_address, False)
                        continue
                    # Non-retryable (e.g. RESOURCE_EXHAUSTED overload): propagate the
                    # worker's exact status to our caller instead of a bare re-raise
                    # (which the framework downgrades to UNKNOWN). Do NOT retry
                    # another worker or mark this one unhealthy.
                    self._abort_with_worker_status(context, e)
                except Exception as e:
                    logging.error(
                        "Error forwarding request to worker %s: %s",
                        worker_address,
                        e,
                    )
                    kmonitor.report(
                        AccMetrics.VIT_RPC_PROXY_ERROR_QPS_METRIC,
                        1,
                        {
                            "source": "vit_proxy",
                            "reason": "exception",
                            "worker": worker_address or "unknown",
                        },
                    )
                    raise
                finally:
                    if worker_address:
                        self.load_balancer.decrement_connections(worker_address)

            if timeout_exhausted:
                self._abort_deadline_exceeded(
                    context, "VIT proxy forwarding timeout exhausted"
                )

            exhausted_workers = True
            if isinstance(last_error, grpc.RpcError):
                self._abort_with_worker_status(context, last_error)
            details = "No healthy VIT worker behind proxy"
            if last_error:
                details += f": {last_error}"
            self._abort_unavailable(context, details)
        except grpc.RpcError as e:
            _report_vit_error_qps(last_error)
            raise
        except Exception as e:
            logging.error("Error forwarding request after proxy retries: %s", e)
            _report_vit_error_qps(last_error)
            if exhausted_workers:
                kmonitor.report(
                    AccMetrics.VIT_RPC_PROXY_ERROR_QPS_METRIC,
                    1,
                    {"source": "vit_proxy", "reason": "all_workers_unavailable"},
                )
            raise
        finally:
            if not callback_added:
                _report_lifecycle()

    def _report_worker_counts(self):
        with self._worker_count_metric_lock:
            healthy_worker_count = len(self.load_balancer.get_alive_worker_addresses())
            total_worker_count = len(self.load_balancer.worker_addresses)
        tags = {"source": "vit_proxy"}
        kmonitor.report(
            GaugeMetrics.VIT_RPC_PROXY_HEALTHY_WORKER_COUNT_METRIC,
            healthy_worker_count,
            tags,
        )
        kmonitor.report(
            GaugeMetrics.VIT_RPC_PROXY_TOTAL_WORKER_COUNT_METRIC,
            total_worker_count,
            tags,
        )

    def _remember_worker_status_locked(self, worker_address, worker_status, timed_out):
        # Caller owns _status_probes_lock. Only an actual successful probe may
        # refresh a sample; transport errors invalidate it immediately.
        now = time.monotonic()
        if worker_status is not None:
            self._last_worker_status[worker_address] = (now, worker_status)
        elif timed_out:
            previous = self._last_worker_status.get(worker_address)
            if previous and now - previous[0] <= STATUS_TIMEOUT_GRACE_SEC:
                worker_status = previous[1]
        else:
            self._last_worker_status.pop(worker_address, None)
        return worker_status

    def _complete_status_probe(
        self,
        worker_address: str,
        probe: _WorkerStatusProbe,
        status_call: grpc.Future,
    ):
        worker_status, worker_timed_out = _get_status_call_result(
            worker_address, status_call
        )
        with self._status_probes_lock:
            active = (
                not self._status_probes_stopped
                and self._status_probes.get(worker_address) is probe
            )
            current_alive = False
            if active:
                worker_status = self._remember_worker_status_locked(
                    worker_address, worker_status, worker_timed_out
                )
                _, current_alive = self.load_balancer.apply_worker_observation(
                    worker_address,
                    worker_status is not None,
                    expected_version=probe.health_version,
                )
                if not current_alive:
                    self._last_worker_status.pop(worker_address, None)
                self._status_probes.pop(worker_address, None)
        # A probe result only reaches subscribers when it agrees with the load
        # balancer's state. Voiding on a lost version CAS alone is wrong: every
        # forwarding completion advances the health version, so under
        # continuous real traffic every probe would lose its CAS and real
        # healthy tickets would be systematically voided, flapping the gRPC
        # quorum below min_healthy_workers until FlexLB retires the endpoint
        # after three consecutive failures. Mirroring the refresh_worker_health
        # fallback, an advanced version with the worker still alive is fresh
        # evidence, so a healthy response that agrees with the load balancer is
        # delivered. The result is voided only when it contradicts a newer
        # observation — a late alive probe after a fresh forwarding failure,
        # or a late dead probe after a fresh success (which arrives here as a
        # None status and stays None) — the cases the version CAS was
        # introduced to prevent.
        if worker_status is not None and not current_alive:
            worker_status = None
        probe.complete(
            StatusProbeResult(worker_address, worker_status, worker_timed_out)
        )
        self._report_worker_counts()

    def _aggregate_worker_status(self, first_alive: WorkerStatusPB) -> WorkerStatusPB:
        """Do not mistake the first live child's load for the whole node's load.

        Probes for the other children complete in the background. Until every
        child has a fresh load report, publish unknown (field absent), not zero
        or a misleading partial sum. A deadline grace never refreshes load age.
        """
        result = WorkerStatusPB()
        result.CopyFrom(first_alive)
        result.ClearField("mm_inflight_inputs")
        now = time.monotonic()
        with self._status_probes_lock:
            samples = [
                self._last_worker_status.get(address)
                for address in self.load_balancer.worker_addresses
            ]
            if samples and all(
                sample is not None
                and now - sample[0] <= LOAD_SNAPSHOT_MAX_AGE_SEC
                and sample[1].alive
                and sample[1].HasField("mm_inflight_inputs")
                and sample[1].mm_inflight_inputs.value >= 0
                for sample in samples
            ):
                result.mm_inflight_inputs.value = sum(
                    sample[1].mm_inflight_inputs.value for sample in samples
                )
        return result

    def _fail_status_probe_subscription(
        self,
        worker_address: str,
        probe: Optional[_WorkerStatusProbe],
        new_probe: bool,
        subscribed: bool,
        completed_status_calls: queue.Queue,
        worker_timed_out: bool,
        health_version: int,
    ):
        with self._status_probes_lock:
            worker_status = self._remember_worker_status_locked(
                worker_address, None, worker_timed_out
            )
            current_alive = (
                not self._status_probes_stopped
                and self.load_balancer.set_worker_alive(
                    worker_address,
                    worker_status is not None,
                    expected_version=health_version,
                )
            )
            if not current_alive:
                self._last_worker_status.pop(worker_address, None)
                worker_status = None
        result = StatusProbeResult(worker_address, worker_status, worker_timed_out)
        if new_probe and probe is not None:
            with self._status_probes_lock:
                if self._status_probes.get(worker_address) is probe:
                    self._status_probes.pop(worker_address, None)

            # A callback registration failure can happen after other requests
            # subscribed to this probe. Complete them all before cancellation.
            if not subscribed:
                completed_status_calls.put(result)
            probe.complete(result)
            probe.cancel()
            return

        # Failures before creating a probe, or while subscribing to an existing
        # probe, apply only to the current status request.
        completed_status_calls.put(result)

    def _subscribe_status_probe(
        self,
        worker_address: str,
        request: StatusVersionPB,
        timeout_s: float,
        completed_status_calls: queue.Queue,
    ):
        probe: Optional[_WorkerStatusProbe] = None
        new_probe = False
        subscribed = False
        # Note: this version read and the probe creation below are not atomic.
        # A forwarding failure landing in between bumps the version, so this
        # probe's result may be discarded as stale in _complete_status_probe.
        # Recovery is bounded by the background recovery loop
        # (WORKER_RECOVERY_INTERVAL_SEC), so the extra window is acceptable.
        health_version = self.load_balancer.get_health_version(worker_address)
        try:
            with self._status_probes_lock:
                if self._status_probes_stopped:
                    completed_status_calls.put(
                        StatusProbeResult(worker_address, None, False)
                    )
                    return
                # GetWorkerStatus currently ignores StatusVersionPB fields, so an
                # in-flight probe is reusable across callers and cache versions.
                # If worker responses become request-dependent, include a request
                # fingerprint in this key instead of reusing by address alone.
                probe = self._status_probes.get(worker_address)
                if probe is None:
                    health_version = self.load_balancer.get_health_version(
                        worker_address
                    )
                    stub = self.connection_pool.get_stub(worker_address)
                    status_call = stub.GetWorkerStatus.future(
                        request, timeout=timeout_s
                    )
                    probe = _WorkerStatusProbe(status_call, health_version)
                    self._status_probes[worker_address] = probe
                    new_probe = True
                probe.subscribe(completed_status_calls)
                subscribed = True

            if new_probe:
                probe.future.add_done_callback(
                    lambda done_call: self._complete_status_probe(
                        worker_address, probe, done_call
                    )
                )
        except grpc.RpcError as e:
            _log_worker_status_rpc_error(worker_address, e)
            try:
                worker_timed_out = e.code() == grpc.StatusCode.DEADLINE_EXCEEDED
            except Exception:
                worker_timed_out = False
            self._fail_status_probe_subscription(
                worker_address,
                probe,
                new_probe,
                subscribed,
                completed_status_calls,
                worker_timed_out,
                health_version,
            )
            self._report_worker_counts()
        except Exception as e:
            _log_worker_status_error(worker_address, e)
            self._fail_status_probe_subscription(
                worker_address,
                probe,
                new_probe,
                subscribed,
                completed_status_calls,
                False,
                health_version,
            )
            self._report_worker_counts()

    def refresh_worker_health(
        self,
        *,
        only_unhealthy: bool = False,
        timeout_s: float = STATUS_CHECK_TIMEOUT_SEC,
    ) -> dict[str, bool]:
        workers = list(self.load_balancer.worker_addresses)
        if only_unhealthy:
            alive = set(self.load_balancer.get_alive_worker_addresses())
            workers = [addr for addr in workers if addr not in alive]
        results = dict.fromkeys(workers, False)
        # A worker is healthy only with fresh evidence from this refresh
        # window: a probe answered within the window, or any observation that
        # advanced its health version meanwhile. The pre-window state alone
        # (including the constructor's initially-alive default) must never
        # vouch for a worker whose probe never answered.
        start_versions = {
            addr: self.load_balancer.get_health_version(addr) for addr in workers
        }
        completed = queue.Queue()
        deadline = time.monotonic() + timeout_s
        request = StatusVersionPB()
        pending = 0
        for addr in workers:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self._subscribe_status_probe(addr, request, remaining, completed)
            pending += 1
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                result = completed.get(timeout=remaining)
            except queue.Empty:
                break
            results[result.worker_address] = result.worker_status is not None
            pending -= 1
        # The load balancer holds the versioned, latest observation of every
        # worker (probe callbacks apply theirs through apply_worker_observation).
        # Reporting the stale per-probe result instead would under-report health
        # when a forwarding success superseded a late dead probe. Fresh evidence
        # from this window is still required, so a worker untouched since before
        # the window is reported by its last window-internal observation only.
        alive = set(self.load_balancer.get_alive_worker_addresses())
        return {
            addr: addr in alive
            and (
                results[addr]
                or self.load_balancer.get_health_version(addr) != start_versions[addr]
            )
            for addr in results
        }

    def cancel_status_probes(self):
        with self._status_probes_lock:
            self._status_probes_stopped = True
            probes = list(self._status_probes.items())
            self._status_probes.clear()
        for worker_address, probe in probes:
            # Wake subscribers even if transport cancellation does not invoke
            # its callback immediately. Late callbacks cannot change LB state.
            probe.complete(StatusProbeResult(worker_address, None, False))
            probe.cancel()

    def WaitGreenNetVerdict(self, request: MultimodalInputsPB, context) -> EmptyPB:
        """Forward the prefill-side GreenNet gate to one VIT worker.

        This RPC is part of the multimodal service contract. Leaving the
        generated UNIMPLEMENTED fallback in the proxy turns a valid GreenNet
        rejection or worker failure into an unobserved proxy error.
        """
        worker_address = None
        try:
            worker_address = self.load_balancer.get_worker()
            self.load_balancer.increment_connections(worker_address)
            stub = self.connection_pool.get_stub(worker_address)
            timeout_s = _resolve_rpc_timeout_seconds(
                request, self.default_rpc_timeout_seconds
            )
            worker_call = stub.WaitGreenNetVerdict.future(
                request,
                timeout=timeout_s,
                metadata=dashscope_greennet_metadata(
                    dict(context.invocation_metadata() or ())
                ),
            )
            if not context.add_callback(worker_call.cancel):
                worker_call.cancel()
            return worker_call.result()
        except grpc.RpcError as error:
            logging.error(
                "RPC error when forwarding GreenNet verdict to worker %s: " "%s - %s",
                worker_address,
                error.code(),
                error.details(),
            )
            _report_vit_error_qps(error)
            _forward_worker_error_metadata(context, error)
            context.abort(error.code(), error.details())
        except Exception as error:
            logging.error(
                "Error forwarding GreenNet verdict to worker %s: %s",
                worker_address,
                error,
            )
            _report_vit_error_qps(error)
            raise
        finally:
            (
                self.load_balancer.decrement_connections(worker_address)
                if worker_address
                else None
            )

    def AsyncSubmitEmbedding(self, request: MultimodalInputsPB, context) -> EmptyPB:
        worker_address = None
        try:
            worker_address = self.load_balancer.get_worker()
            self.load_balancer.increment_connections(worker_address)
            stub = self.connection_pool.get_stub(worker_address)
            return stub.AsyncSubmitEmbedding(
                request,
                timeout=5.0,
                metadata=dashscope_greennet_metadata(
                    dict(context.invocation_metadata() or ())
                ),
            )
        except grpc.RpcError as e:
            logging.error(
                f"RPC error when forwarding AsyncSubmit to worker {worker_address}: {e.code()} - {e.details()}"
            )
            _report_vit_error_qps(e)
            _forward_worker_error_metadata(context, e)
            context.abort(e.code(), e.details())
        except Exception as e:
            logging.error(
                f"Error forwarding AsyncSubmit to worker {worker_address}: {e}"
            )
            _report_vit_error_qps(e)
            raise
        finally:
            (
                self.load_balancer.decrement_connections(worker_address)
                if worker_address
                else None
            )

    def ClaimRdmaLease(self, request: ReleaseLeasePB, context) -> EmptyPB:
        self._transport_router.claim(request, context)
        return EmptyPB()

    def ReleaseRdmaLease(self, request: ReleaseLeasePB, context) -> EmptyPB:
        self._transport_router.release(request, context)
        return EmptyPB()

    def _get_alive_worker_status(
        self, request: StatusVersionPB, context=None
    ) -> tuple[Optional[WorkerStatusPB], bool]:
        deadline_s = _resolve_status_check_deadline_seconds(context)
        if deadline_s is None:
            logging.warning(
                "VIT proxy status check stopped before probing workers: no "
                "status-check deadline remains"
            )
            return None, True

        completed_status_calls = queue.Queue()
        subscribed_status_call_count = 0
        status_check_timed_out = False
        for worker_address in list(self.load_balancer.worker_addresses):
            self._subscribe_status_probe(
                worker_address,
                request,
                STATUS_CHECK_TIMEOUT_SEC,
                completed_status_calls,
            )
            subscribed_status_call_count += 1

        pending_status_call_count = subscribed_status_call_count
        healthy_statuses: dict[str, WorkerStatusPB] = {}
        while pending_status_call_count > 0:
            timeout_s = _resolve_status_check_timeout_seconds(deadline_s)
            if timeout_s is None:
                status_check_timed_out = True
                break
            try:
                worker_address, worker_status, worker_timed_out = (
                    completed_status_calls.get(timeout=timeout_s)
                )
            except queue.Empty:
                status_check_timed_out = True
                break

            pending_status_call_count -= 1
            status_check_timed_out |= worker_timed_out
            if worker_status:
                healthy_statuses[worker_address] = worker_status
            alive = set(self.load_balancer.get_alive_worker_addresses())
            healthy_statuses = {
                addr: status
                for addr, status in healthy_statuses.items()
                if addr in alive
            }
            if len(healthy_statuses) >= self.min_healthy_workers:
                return next(iter(healthy_statuses.values())), status_check_timed_out

        if pending_status_call_count > 0:
            logging.warning(
                "VIT proxy status check timed out waiting for %s/%s workers; "
                "in-flight probes will continue in the background",
                pending_status_call_count,
                subscribed_status_call_count,
            )
            status_check_timed_out = True
        return None, status_check_timed_out

    def _set_insufficient_worker_status(self, context):
        context.set_code(grpc.StatusCode.UNAVAILABLE)
        context.set_details(
            "Insufficient healthy VIT workers behind proxy: "
            f"required={self.min_healthy_workers}/{len(self.load_balancer.worker_addresses)}"
        )

    @staticmethod
    def _set_status_check_timeout(context):
        context.set_code(grpc.StatusCode.DEADLINE_EXCEEDED)
        context.set_details("VIT proxy status check timed out")

    def GetWorkerStatus(self, request: StatusVersionPB, context) -> WorkerStatusPB:
        worker_status, status_check_timed_out = self._get_alive_worker_status(
            request, context
        )
        if worker_status is None and status_check_timed_out:
            # The caller's deadline may win the race with the probe callback.
            # Only a bounded, real prior success can bridge that scheduling gap.
            now = time.monotonic()
            with self._status_probes_lock:
                worker_status = next(
                    (
                        status
                        for received, status in self._last_worker_status.values()
                        if now - received <= STATUS_TIMEOUT_GRACE_SEC
                    ),
                    None,
                )
        if worker_status:
            return self._aggregate_worker_status(worker_status)
        if status_check_timed_out:
            self._set_status_check_timeout(context)
        else:
            self._set_insufficient_worker_status(context)
        return WorkerStatusPB(role="VIT", alive=False)

    def GetCacheStatus(self, request: CacheVersionPB, context) -> CacheStatusPB:
        status_request = StatusVersionPB(
            latest_cache_version=request.latest_cache_version
        )
        worker_status, status_check_timed_out = self._get_alive_worker_status(
            status_request, context
        )
        if worker_status:
            return CacheStatusPB()
        if status_check_timed_out:
            self._set_status_check_timeout(context)
        else:
            self._set_insufficient_worker_status(context)
        return CacheStatusPB()


class VitProxyServer:
    """VIT 代理服务器主类"""

    def __init__(
        self,
        worker_addresses: list[str],
        external_grpc_port: int,
        load_balance_strategy: str = "round_robin",
        default_rpc_timeout_seconds: float = DEFAULT_PROXY_RPC_TIMEOUT_SECONDS,
        transport_config=None,
        min_healthy_workers: int = 0,
    ):
        """
        Args:
            worker_addresses: 工作进程地址列表，格式如 ['localhost:9202', 'localhost:9203']
            external_grpc_port: 外部 gRPC 端口，代理服务器监听此端口
            load_balance_strategy: 负载均衡策略，'round_robin' 或 'least_connections'
            default_rpc_timeout_seconds: 请求未指定超时时间时的默认值
            transport_config: ViT 输出通信配置
        """
        self.worker_addresses = worker_addresses
        self.external_grpc_port = external_grpc_port
        self.min_healthy_workers = resolve_min_healthy_workers(
            len(worker_addresses), min_healthy_workers
        )
        self.load_balancer = LoadBalancer(
            worker_addresses, load_balance_strategy, initially_alive=False
        )
        self.connection_pool = WorkerConnectionPool(worker_addresses)
        self.default_rpc_timeout_seconds = default_rpc_timeout_seconds
        self.transport_config = transport_config
        self.rpc_server = None
        self.proxy_servicer: Optional[VitProxyRpcServer] = None
        self._recovery_stop = threading.Event()
        self._recovery_thread: Optional[threading.Thread] = None

    def start(self):
        """启动代理服务器"""
        from rtp_llm.telemetry import init_telemetry

        init_telemetry(role="vit_proxy")
        self.rpc_server = create_vit_rpc_server()

        self.proxy_servicer = VitProxyRpcServer(
            self.load_balancer,
            self.connection_pool,
            self.default_rpc_timeout_seconds,
            self.transport_config,
            min_healthy_workers=self.min_healthy_workers,
        )
        add_MultimodalRpcServiceServicer_to_server(self.proxy_servicer, self.rpc_server)

        address = f"0.0.0.0:{self.external_grpc_port}"
        if self.rpc_server.add_insecure_port(address) == 0:
            raise RuntimeError(f"Failed to bind VIT proxy gRPC server: {address}")
        self.rpc_server.start()
        kmonitor.start_serving_when_ready()
        self._recovery_stop.clear()
        self._recovery_thread = threading.Thread(
            target=self._recover_unhealthy_workers,
            name="vit-worker-recovery",
            daemon=True,
        )
        self._recovery_thread.start()

        logging.info(
            f"VIT Proxy Server started on gRPC port {self.external_grpc_port}, "
            f"forwarding to {len(self.worker_addresses)} workers: {self.worker_addresses}"
        )

    def _recover_unhealthy_workers(self):
        while not self._recovery_stop.is_set():
            try:
                self.proxy_servicer.refresh_worker_health(only_unhealthy=True)
            except Exception:
                logging.exception("VIT worker recovery probe failed")
            if self._recovery_stop.wait(WORKER_RECOVERY_INTERVAL_SEC):
                break

    def stop(self):
        """停止代理服务器"""
        kmonitor.set_serving(False)
        self._recovery_stop.set()
        if self.proxy_servicer:
            self.proxy_servicer.cancel_status_probes()
        if self._recovery_thread and self._recovery_thread.ident is not None:
            self._recovery_thread.join(timeout=STATUS_CHECK_TIMEOUT_SEC + 1.0)
        if self.rpc_server:
            self.rpc_server.stop(grace=None).wait(timeout=2.0)
            logging.info("VIT Proxy Server stopped")
        self.connection_pool.close_all()
        from rtp_llm.telemetry import shutdown_telemetry

        shutdown_telemetry()

    def wait_for_termination(self):
        """等待服务器终止"""
        if self.rpc_server:
            self.rpc_server.wait_for_termination()
