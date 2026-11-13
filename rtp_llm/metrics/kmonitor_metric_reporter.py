import logging
import os
import threading
import time
from enum import Enum
from typing import Any, Dict, Optional, Union

# Auto-TPM QoS priority header conveyed by the DashScope gateway; the same
# value the engine forwards to FlexLB as ``Schedule.priority``.
QOS_PRIORITY_HEADER = "x-dashscope-inner-qos-level"
SERVICE_STATUS_TAG = "is_serving"
SERVICE_STATUS_METRIC = "rtp_llm_service_status"
STARTUP_WARMUP_HEALTH_GATE_FILE_ENV = "RTP_LLM_STARTUP_WARMUP_HEALTH_GATE_FILE"


def qos_priority_tag(qos_level: Any) -> str:
    """Normalize an ``x-dashscope-inner-qos-level`` value into the kmonitor
    ``priority`` tag value.

    Returns the raw 1-100 integer as a string, or ``"0"`` when the request
    carries no (or an unparseable) priority — same convention as the FlexLB
    ``auto_tpm.*`` metric family ("0" = legacy request without a budget).
    """
    if qos_level is None:
        return "0"
    try:
        value = int(str(qos_level).strip())
        return str(value) if 1 <= value <= 100 else "0"
    except (TypeError, ValueError):
        return "0"


class AccMetrics(Enum):
    VIT_CUDA_GRAPH_CAPTURE_QPS_METRIC = "py_rtp_vit_cuda_graph_capture_qps"
    VIT_CUDA_GRAPH_FALLBACK_QPS_METRIC = "py_rtp_vit_cuda_graph_fallback_qps"
    VIT_CUDA_GRAPH_HIT_QPS_METRIC = "py_rtp_vit_cuda_graph_hit_qps"
    VIT_CUDA_GRAPH_MISS_QPS_METRIC = "py_rtp_vit_cuda_graph_miss_qps"
    VIT_GRAPH_EVENT_QPS_METRIC = "vit_graph_event_qps"
    VIT_PREPROCESS_METRIC_DROPPED_QPS_METRIC = (
        "py_rtp_vit_preprocess_metric_dropped_qps"
    )
    CANCEL_QPS_METRIC = "py_rtp_cancal_qps_metric"
    SUCCESS_QPS_METRIC = "py_rtp_success_qps_metric"
    QPS_METRIC = "py_rtp_framework_qps"
    ERROR_QPS_METRIC = "py_rtp_framework_error_qps"
    CONFLICT_QPS_METRIC = "py_rtp_framework_concurrency_exception_qps"
    ITER_QPS_METRIC = "py_rtp_response_iterate_qps"
    UPDATE_QPS_METRIC = "py_rtp_update_qps_metric"
    ERROR_UPDATE_QPS_METRIC = "py_rtp_error_update_target_qps"

    # worker_status
    WORKER_STATUS_QPS_METRIC = "py_rtp_worker_status_qps"
    CACHE_STATUS_QPS_METRIC = "py_rtp_cache_status_qps"
    # route:
    ROUTE_QPS_METRIC = "py_rtp_route_qps"
    MASTER_ROUTE_QPS_METRIC = "py_rtp_master_route_qps"
    DOMAIN_ROUTE_QPS_METRIC = "py_rtp_domain_route_qps"
    MASTER_ROUTE_ERROR_QPS_METRIC = "py_rtp_master_route_error_qps"
    MASTER_QUEUE_REJECT_QPS_METRIC = "py_rtp_master_queue_reject_qps"
    RECENT_CACHE_KEY_HIT_COUNT_METRIC = "py_rtp_recent_cache_key_hit_count"
    RECENT_CACHE_KEY_TOTAL_COUNT_METRIC = "py_rtp_recent_cache_key_total_count"
    RECENT_CACHE_KEY_REQUEST_COUNT_METRIC = "py_rtp_recent_cache_key_request_count"
    RECENT_CACHE_KEY_EMPTY_REQUEST_COUNT_METRIC = (
        "py_rtp_recent_cache_key_empty_request_count"
    )
    FRONTEND_RECENT_CACHE_KEY_HIT_COUNT_METRIC = (
        "py_rtp_frontend_recent_cache_key_hit_count"
    )
    FRONTEND_RECENT_CACHE_KEY_TOTAL_COUNT_METRIC = (
        "py_rtp_frontend_recent_cache_key_total_count"
    )
    FRONTEND_RECENT_CACHE_KEY_REQUEST_COUNT_METRIC = (
        "py_rtp_frontend_recent_cache_key_request_count"
    )
    FRONTEND_RECENT_CACHE_KEY_EMPTY_REQUEST_COUNT_METRIC = (
        "py_rtp_frontend_recent_cache_key_empty_request_count"
    )

    # igraph
    IGRAPH_QPS_METRIC = "py_rtp_igraph_qps"
    IGRAPH_ERROR_QPS_METRIC = "py_rtp_igraph_error_qps"
    IGRAPH_EMPTY_QPS_METRIC = "py_rtp_igraph_empty_qps"

    VIT_QPS_METRIC = "py_rtp_vit_qps"
    VIT_ERROR_QPS_METRIC = "py_rtp_vit_error_qps"
    VIT_SUCCESS_QPS_METRIC = "py_rtp_vit_success_qps"
    # Incremented when a submission is rejected because the scheduler's waiting
    # queue is full (overload / stalled forward backpressure).
    VIT_EMBEDDING_OVERLOAD_QPS_METRIC = "py_rtp_vit_embedding_overload_qps"
    VIT_PROCESS_POOL_RESTART_QPS_METRIC = "py_rtp_vit_process_pool_restart_qps"
    VIT_RPC_CLIENT_ERROR_QPS_METRIC = "rtp_llm_vit_rpc_client_error_qps"
    VIT_RPC_SERVER_ERROR_QPS_METRIC = "rtp_llm_vit_rpc_server_error_qps"
    VIT_RPC_PROXY_ERROR_QPS_METRIC = "rtp_llm_vit_rpc_proxy_error_qps"

    # dash_sc DSV4 phase-2: incremented once per request that enters phase-2
    # via the terminate-token-id (token 1) abort path in the think phase.
    # One increment per request — guarded by ``phase2_triggered`` so the
    # rate matches "requests with a think-abort", not "abort tokens seen".
    DASH_SC_DSV4_PHASE2_QPS_METRIC = "py_rtp_dash_sc_dsv4_phase2_qps"

    # Repetition metrics are reported once per request by the frontend gRPC
    # access-log interceptor; tags intentionally avoid request_id.
    TOOL_CALL_LOOP_QPS_METRIC = "py_rtp_tool_call_loop_qps"
    OUTPUT_REPETITION_QPS_METRIC = "py_rtp_output_repetition_qps"
    SAME_TOKEN_RUN_QPS_METRIC = "py_rtp_same_token_run_qps"

    VIT_EMBEDDING_CACHE_HIT_QPS_METRIC = "py_rtp_vit_embedding_cache_hit_qps"
    VIT_EMBEDDING_CACHE_MISS_QPS_METRIC = "py_rtp_vit_embedding_cache_miss_qps"
    VIT_EMBEDDING_CACHE_INFLIGHT_QPS_METRIC = "py_rtp_vit_embedding_cache_inflight_qps"
    VIT_EMBEDDING_CACHE_EVICTION_QPS_METRIC = "py_rtp_vit_embedding_cache_eviction_qps"


class GaugeMetrics(Enum):
    SERVICE_STATUS_METRIC = SERVICE_STATUS_METRIC
    VIT_CUDA_GRAPH_PADDING_RATIO_METRIC = "py_rtp_vit_cuda_graph_padding_ratio"
    VIT_VIDEO_FRAME_COUNT_METRIC = "py_rtp_vit_video_frame_count"
    RESPONSE_FIRST_TOKEN_RT_METRIC = "py_rtp_response_first_token_rt"
    RESPONSE_ITER_RT_METRIC = "py_rtp_response_iterate_rt"
    RESPONSE_ITERATE_COUNT = "py_rtp_response_iterate_count"
    LANTENCY_METRIC = "py_rtp_framework_rt"

    FT_ITERATE_COUNT_METRIC = "ft_iterate_count"
    INPUT_TOKEN_SIZE_METRIC = "ft_input_token_length"
    OUTPUT_TOKEN_SIZE_METRIC = "ft_output_token_length"
    PRE_PIPELINE_RT_METRIC = "ft_pre_pipeline_rt"
    POST_PIPELINE_RT_METRIC = "ft_post_pipeline_rt"
    NUM_BEAMS_METRIC = "ft_num_beams"

    UPDATE_LANTENCY_METRIC = "py_rtp_update_framework_rt"

    # worker_status
    WORKER_STATUS_QPS_LANTENCY_METRIC = "py_rtp_worker_status_rt"
    CACHE_STATUS_QPS_LATENCY_METRIC = "py_rtp_cache_status_rt"

    # route:
    ROUTE_RT_METRIC = "py_rtp_route_rt"
    MASTER_ROUTE_RT_METRIC = "py_rtp_master_route_rt"
    DOMAIN_ROUTE_RT_METRIC = "py_rtp_domain_route_rt"
    MASTER_QUEUE_LENGTH_METRIC = "py_rtp_master_queue_length"
    MASTER_HOST_METRIC = "py_rtp_master_host"
    RECENT_CACHE_KEY_HIT_RATIO_METRIC = "py_rtp_recent_cache_key_hit_ratio"
    FRONTEND_RECENT_CACHE_KEY_HIT_RATIO_METRIC = (
        "py_rtp_frontend_recent_cache_key_hit_ratio"
    )

    # igraph
    IGRAPH_RT_METRIC = "py_rtp_igraph_rt"
    PARSE_IGRAPH_RESPONSE_RT_METRIC = "py_rtp_parse_igraph_response_rt"

    # vit preprocess
    VIT_PREPROCESS_RT_METRIC = "py_rtp_vit_preprocess_rt"
    # Per-request embedding latency = wait + forward, sampled once per request in
    # submit_and_wait. Preserves the historical meaning (pre-scheduler this timed
    # the forward under the embedding lock, i.e. lock-wait + forward per request)
    # so existing dashboards/alerts are unchanged.
    VIT_EMBEDDING_RT_METRIC = "py_rtp_vit_embedding_rt"
    VIT_RPC_SERVER_HANDLER_RT_US_METRIC = "rtp_llm_vit_rpc_server_handler_rt_us"
    VIT_RPC_SERVER_LIFECYCLE_RT_US_METRIC = "rtp_llm_vit_rpc_server_lifecycle_rt_us"
    VIT_RPC_PROXY_LIFECYCLE_RT_US_METRIC = "rtp_llm_vit_rpc_proxy_lifecycle_rt_us"
    VIT_RPC_PROXY_TO_WORKER_RT_US_METRIC = "rtp_llm_vit_rpc_proxy_to_worker_rt_us"
    VIT_RPC_PROXY_HEALTHY_WORKER_COUNT_METRIC = (
        "rtp_llm_vit_rpc_proxy_healthy_worker_count"
    )
    VIT_RPC_PROXY_TOTAL_WORKER_COUNT_METRIC = "rtp_llm_vit_rpc_proxy_total_worker_count"
    VIT_RPC_REQUEST_BYTES_METRIC = "rtp_llm_vit_rpc_request_bytes"
    VIT_RPC_RESPONSE_BYTES_METRIC = "rtp_llm_vit_rpc_response_bytes"
    VIT_RESPONSE_EMBEDDING_BYTES_METRIC = "rtp_llm_vit_response_embedding_bytes"
    VIT_RESPONSE_DEEPSTACK_BYTES_METRIC = "rtp_llm_vit_response_deepstack_bytes"
    VIT_RESPONSE_POS_BYTES_METRIC = "rtp_llm_vit_response_pos_bytes"
    VIT_OUTPUT_TOKEN_COUNT_METRIC = "rtp_llm_vit_output_token_count"
    VIT_INPUT_IMAGE_COUNT_METRIC = "rtp_llm_vit_input_image_count"
    VIT_IMAGE_FETCH_RT_US_METRIC = "rtp_llm_vit_image_fetch_rt_us"
    VIT_IMAGE_DECODE_RT_US_METRIC = "rtp_llm_vit_image_decode_rt_us"
    VIT_IMAGE_RESIZE_RT_US_METRIC = "rtp_llm_vit_image_resize_rt_us"
    VIT_IMAGE_PROCESSOR_RT_US_METRIC = "rtp_llm_vit_image_processor_rt_us"
    VIT_RESIZED_PIXEL_COUNT_METRIC = "rtp_llm_vit_resized_pixel_count"
    # Forward-only latency of one GPU embedding forward (no wait), sampled once
    # per merged batch in _run_embedding. A NEW name so it doesn't redefine the
    # historical per-request VIT_EMBEDDING_RT.
    VIT_EMBEDDING_FORWARD_RT_METRIC = "py_rtp_vit_embedding_forward_rt"
    # Number of requests merged into one GPU forward by the MMScheduler. 1 on the
    # serial path (gpu_max_batch_size == 1); > 1 means cross-request batching kicked in.
    VIT_EMBEDDING_BATCH_SIZE_METRIC = "py_rtp_vit_embedding_batch_size"

    TOOL_CALL_LOOP_REPEAT_COUNT_METRIC = "py_rtp_tool_call_loop_repeat_count"
    TOOL_CALL_LOOP_CURRENT_SPAN_TOKENS_METRIC = (
        "py_rtp_tool_call_loop_current_span_tokens"
    )
    TOOL_CALL_LOOP_CHECK_RT_METRIC = "py_rtp_tool_call_loop_check_rt"
    OUTPUT_REPETITION_CHECK_RT_METRIC = "py_rtp_output_repetition_check_rt"
    OUTPUT_REPETITION_PERIOD_METRIC = "py_rtp_output_repetition_period"
    OUTPUT_REPETITION_REPEAT_COUNT_METRIC = "py_rtp_output_repetition_repeat_count"
    OUTPUT_REPETITION_DUPLICATE_TOKENS_METRIC = (
        "py_rtp_output_repetition_duplicate_tokens"
    )

    VIT_DOWNLOAD_RT_METRIC = "py_rtp_vit_download_rt"
    VIT_PREPROCESS_OTHER_RT_METRIC = "py_rtp_vit_preprocess_other_rt"
    VIT_PREPROCESS_QUEUE_SIZE_METRIC = "py_rtp_vit_preprocess_queue_size"
    VIT_EMBEDDING_LENGTH_METRIC = "py_rtp_vit_embedding_length"
    VIT_IMAGE_COUNT_METRIC = "py_rtp_vit_image_count"
    VIT_EMBEDDING_QUEUE_SIZE_METRIC = "py_rtp_vit_embedding_queue_size"
    VIT_EMBEDDING_QUEUE_WAIT_RT_METRIC = "py_rtp_vit_embedding_queue_wait_rt"
    VIT_EMBEDDING_CACHE_TOKENS_METRIC = "py_rtp_vit_embedding_cache_tokens"
    VIT_EMBEDDING_CACHE_BYTES_METRIC = "py_rtp_vit_embedding_cache_bytes"

    # Request-lifecycle metrics emitted by the Python frontend after rendering.
    FRONTEND_INPUT_LENGTH_METRIC = "py_rtp_frontend_input_length"
    FRONTEND_OUTPUT_LENGTH_METRIC = "py_rtp_frontend_output_length"
    FRONTEND_CACHED_TOKEN_LENGTH_METRIC = "py_rtp_frontend_cached_token_length"
    FRONTEND_CACHE_HIT_RATIO_METRIC = "py_rtp_frontend_cache_hit_ratio"
    FRONTEND_CONCURRENCY_METRIC = "py_rtp_frontend_concurrency"
    FRONTEND_TTFT_MS_METRIC = "py_rtp_frontend_ttft_ms"
    FRONTEND_TPOT_MS_METRIC = "py_rtp_frontend_tpot_ms"
    FRONTEND_REQUEST_RT_MS_METRIC = "py_rtp_frontend_request_rt_ms"
    FRONTEND_SPECULATIVE_ACCEPT_RATE_METRIC = "py_rtp_frontend_speculative_accept_rate"
    FRONTEND_SPECULATIVE_AVG_ACCEPT_LENGTH_METRIC = (
        "py_rtp_frontend_speculative_avg_accept_length"
    )
    FRONTEND_STREAM_FIRST_OUTPUT_TOKEN_LENGTH_METRIC = (
        "py_rtp_frontend_stream_first_output_token_length"
    )
    # Frontend token throughput. Input TPS is normalized by backend execution
    # time; output TPS is normalized by the elapsed reporting-window time.
    FRONTEND_INPUT_TOKEN_TPS_METRIC = "py_rtp_frontend_input_token_tps"
    FRONTEND_OUTPUT_TOKEN_TPS_METRIC = "py_rtp_frontend_output_token_tps"
    FRONTEND_NONCACHE_INPUT_TOKEN_TPS_METRIC = (
        "py_rtp_frontend_noncache_input_token_tps"
    )
    FRONTEND_NONCACHE_OUTPUT_TOKEN_TPS_METRIC = (
        "py_rtp_frontend_noncache_output_token_tps"
    )


class ServiceState(Enum):
    STARTING = "starting"
    WAITING_FOR_WARMUP = "waiting_for_warmup"
    SERVING = "serving"
    DRAINING = "draining"
    STOPPED = "stopped"


class MetricReporter(object):
    def __init__(self, kmonitor: Any):
        self._kmon = kmonitor
        self._matic_map: Dict[str, Any] = {}
        self._inited = False
        self._state_lock = threading.RLock()
        self._state = ServiceState.STARTING
        self._gate_file = ""
        self._reporting_start_time: Optional[float] = None
        self._service_draining = None
        self._kmon.report_worker.before_report = self._report_service_status

    def bind_service_draining(self, event) -> None:
        self._service_draining = event

    def report(
        self,
        metric: Union[AccMetrics, GaugeMetrics],
        value: float = 1,
        tags: Optional[Dict[str, Any]] = None,
    ):
        with self._state_lock:
            if self._state not in (ServiceState.SERVING, ServiceState.DRAINING):
                return
            kmon_metric = self._matic_map.get(metric.value)
            if kmon_metric is None:
                logging.warning(f"no metric named {metric.name}")
                return
            kmon_metric.report(value, dict(tags or {}))

    def flush(self) -> None:
        try:
            self._kmon.flush()
        except Exception:
            # Monitoring transport failures must not abort startup or draining.
            logging.exception("kmonitor flush failed")

    def init(self):
        with self._state_lock:
            if self._inited:
                return
            for metric in AccMetrics:
                self._matic_map[metric.value] = self._kmon.register_acc_metric(
                    metric.value
                )
            for metric in GaugeMetrics:
                self._matic_map[metric.value] = self._kmon.register_gauge_metric(
                    metric.value
                )
            self._inited = True

    def start_serving_when_ready(self) -> None:
        with self._state_lock:
            if not self._inited or self._state != ServiceState.STARTING:
                return
            self._gate_file = os.environ.get(
                STARTUP_WARMUP_HEALTH_GATE_FILE_ENV, ""
            ).strip()
            self._state = ServiceState.WAITING_FOR_WARMUP
        self.flush()

    def set_serving(self, serving: bool) -> None:
        if serving:
            self.start_serving_when_ready()
            return
        if self._service_draining is not None:
            self._service_draining.set()
        with self._state_lock:
            # Shutdown is terminal, including when it precedes init/readiness.
            if self._state in (ServiceState.DRAINING, ServiceState.STOPPED):
                return
            self._state = (
                ServiceState.DRAINING
                if self._state == ServiceState.SERVING
                else ServiceState.STOPPED
            )
        # This path is also reached from Python signal handlers. Never flush
        # here: a signal may have interrupted the same thread inside a metric
        # lock. The next worker cycle publishes the new state within one second.

    def _report_service_status(self) -> Optional[Dict[str, str]]:
        # Reuse the worker's reporting cycle for both readiness and heartbeat.
        # Checking the gate and committing readiness share the shutdown lock.
        with self._state_lock:
            if self._service_draining is not None and self._service_draining.is_set():
                if self._state not in (ServiceState.DRAINING, ServiceState.STOPPED):
                    self._state = (
                        ServiceState.DRAINING
                        if self._state == ServiceState.SERVING
                        else ServiceState.STOPPED
                    )
            if self._state == ServiceState.WAITING_FOR_WARMUP and (
                not self._gate_file or os.path.exists(self._gate_file)
            ):
                # Reset accumulator clocks before accepting the first real sample.
                self._kmon.report_worker.get_report_events()
                self._reporting_start_time = time.monotonic()
                self._state = ServiceState.SERVING
            if self._state not in (ServiceState.SERVING, ServiceState.DRAINING):
                return None
            self.report(GaugeMetrics.SERVICE_STATUS_METRIC, float(self.is_serving))
            return {SERVICE_STATUS_TAG: str(self.is_serving).lower()}

    @property
    def is_serving(self) -> bool:
        with self._state_lock:
            return self._state == ServiceState.SERVING

    @property
    def is_reporting_enabled(self) -> bool:
        with self._state_lock:
            return self._state in (ServiceState.SERVING, ServiceState.DRAINING)

    @property
    def reporting_start_time(self) -> Optional[float]:
        """Monotonic seconds when warmup ended; None until reporting is enabled."""
        with self._state_lock:
            return self._reporting_start_time
