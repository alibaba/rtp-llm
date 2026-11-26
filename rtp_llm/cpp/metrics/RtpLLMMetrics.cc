#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "autil/EnvUtil.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "kmonitor/client/KMonitorFactory.h"
#include "rtp_llm/cpp/metrics/KmonParam.h"
#include <string_view>
#include <mutex>

namespace rtp_llm {

AUTIL_LOG_SETUP(rtp_llm, RpcMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMGrpcConnectFailureMetrics);
AUTIL_LOG_SETUP(rtp_llm, RpcWorkerStatusMetrics);
AUTIL_LOG_SETUP(rtp_llm, PrefillRecentCacheKeyMetrics);
AUTIL_LOG_SETUP(rtp_llm, RpcCacheStatusMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMStreamMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpEmbeddingGlobalMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpEmbeddingStreamMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMSchedulerMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMCacheMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMCacheEventDropMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMCacheOperationMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMCachePoolMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMCacheTransferMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMCacheEvictionMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMCacheInsertMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMCacheLockMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMCacheReuseMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMExecutorMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMTokenPSMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMWallClockTokenPSMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMEngineMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMGrammarMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMHiddenStateCaptureMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMSpeculativeEngineMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLmEplbMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMCacheStoreMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMRemoteCacheMatchMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMRemoteCacheReadMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMRemoteCacheWriteMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMRemoteCacheSDKMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMRemoteCachePayloadMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMRemoteCacheQuarantineMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMDecodePublicationMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMRemoteCacheOutcomeMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMRemoteCacheControlMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMDecodeCacheTokenMetrics);
AUTIL_LOG_SETUP(rtp_llm, RtpLLMRemoteRestoreLatencyMetrics);

bool RtpLLMGrpcConnectFailureMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(connect_failed_qps_metric, "rtp_llm_rank_broadcast_grpc_connect_failed_qps");
    return true;
}

void RtpLLMGrpcConnectFailureMetrics::report(const kmonitor::MetricsTags*              tags,
                                             RtpLLMGrpcConnectFailureMetricsCollector* collector) {
    kmonitor::MetricsTags failure_tags = tags ? *tags : kmonitor::MetricsTags{};
    failure_tags.AddTag("direction", collector->direction);
    connect_failed_qps_metric->Report(&failure_tags, 1);
}

#define REPORT_QPS(name)                                                                                               \
    if (collector->name) {                                                                                             \
        REPORT_MUTABLE_QPS(name##_metric);                                                                             \
    }

#define REPORT_GAUGE(name)                                                                                             \
    if (collector->name) {                                                                                             \
        REPORT_MUTABLE_METRIC(name##_metric, collector->name);                                                         \
    }

bool RpcMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(qps_metric, "rtp_llm_rpc_qps");
    REGISTER_QPS_MUTABLE_METRIC(error_qps_metric, "rtp_llm_rpc_error_qps");
    REGISTER_QPS_MUTABLE_METRIC(cancel_qps_metric, "rtp_llm_rpc_cancel_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(onflight_request_metric, "rtp_llm_rpc_onflight_request");
    REGISTER_GAUGE_MUTABLE_METRIC(total_rt_us_metric, "rtp_llm_rpc_total_rt_us");

    REGISTER_GAUGE_MUTABLE_METRIC(retry_times_metric, "rtp_llm_rpc_retry_times");
    REGISTER_GAUGE_MUTABLE_METRIC(retry_cost_time_ms_metric, "rtp_llm_rpc_retry_cost_time_ms");
    REGISTER_GAUGE_MUTABLE_METRIC(loading_cache_request_metric, "rtp_llm_rpc_loading_cache_request");

    REGISTER_GAUGE_MUTABLE_METRIC(get_rpc_connection_rt_us_metric, "rtp_llm_rpc_get_rpc_connection_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(multimodal_process_rt_us_metric, "rtp_llm_rpc_multimodal_process_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_allocate_resource_rt_us_metric, "rtp_llm_rpc_remote_allocate_resource_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(enqueue_request_rt_us_metric, "rtp_llm_rpc_enqueue_request_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_load_cache_start_rt_us_metric, "rtp_llm_rpc_remote_load_cache_start_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_load_cache_wait_stream_rt_us_metric,
                                  "rtp_llm_rpc_remote_load_cache_wait_stream_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_load_cache_write_request_rt_us_metric,
                                  "rtp_llm_rpc_remote_load_cache_write_request_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(poll_local_output_rt_us_metric, "rtp_llm_rpc_poll_local_output_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_load_cache_end_rt_us_metric, "rtp_llm_rpc_remote_load_cache_end_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_generate_rt_us_metric, "rtp_llm_rpc_remote_generate_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(poll_remote_output_rt_us_metric, "rtp_llm_rpc_poll_remote_output_rt_us");

    REGISTER_GAUGE_MUTABLE_METRIC(prepare_generate_context_rt_us_metric, "rtp_llm_rpc_prepare_generate_context_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(allocate_resource_rt_us_metric, "rtp_llm_rpc_allocate_resource_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(load_cache_from_prefill_rt_us_metric, "rtp_llm_rpc_load_cache_from_prefill_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(local_generate_rt_us_metric, "rtp_llm_rpc_local_generate_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(load_cache_min_rt_us_metric, "rtp_llm_rpc_load_cache_min_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(load_cache_max_rt_us_metric, "rtp_llm_rpc_load_cache_max_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(load_cache_polling_cost_us_metric, "rtp_llm_rpc_load_cache_polling_cost_us");

    REGISTER_GAUGE_MUTABLE_METRIC(notify_store_cache_rt_us_metric, "rtp_llm_rpc_notify_store_cache_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(generate_first_token_rt_us_metric, "rtp_llm_rpc_generate_first_token_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(wait_store_cache_rt_us_metric, "rtp_llm_rpc_wait_store_cache_rt_us");
    REGISTER_GAUGE_MUTABLE_METRIC(min_response_done_time_us_metric, "rtp_llm_rpc_min_response_done_time_us");
    REGISTER_GAUGE_MUTABLE_METRIC(max_response_done_time_us_metric, "rtp_llm_rpc_max_response_done_time_us");

    return true;
}

bool RpcCacheStatusMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(qps_metric, "rtp_llm_rpc_cache_status_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(total_rt_us_metric, "rtp_llm_rpc_cache_status_total_rt_us");
    return true;
}

void RpcCacheStatusMetrics::report(const kmonitor::MetricsTags* tags, RpcCacheStatusMetricsCollector* collector) {
    REPORT_QPS(qps);
    REPORT_GAUGE(total_rt_us);
}

bool RpcWorkerStatusMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(qps_metric, "rtp_llm_rpc_worker_status_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(total_rt_us_metric, "rtp_llm_rpc_worker_status_total_rt_us");
    return true;
}
void RpcWorkerStatusMetrics::report(const kmonitor::MetricsTags* tags, RpcWorkerStatusMetricsCollector* collector) {
    REPORT_QPS(qps);
    REPORT_GAUGE(total_rt_us);
}

bool PrefillRecentCacheKeyMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(request_count_metric, "rtp_llm_prefill_worker_recent_cache_key_request_count");
    REGISTER_QPS_MUTABLE_METRIC(empty_request_count_metric,
                                "rtp_llm_prefill_worker_recent_cache_key_empty_request_count");
    REGISTER_GAUGE_MUTABLE_METRIC(hit_count_metric, "rtp_llm_prefill_worker_recent_cache_key_hit_count");
    REGISTER_GAUGE_MUTABLE_METRIC(total_count_metric, "rtp_llm_prefill_worker_recent_cache_key_total_count");
    REGISTER_GAUGE_MUTABLE_METRIC(hit_ratio_metric, "rtp_llm_prefill_worker_recent_cache_key_hit_ratio");
    REGISTER_GAUGE_MUTABLE_METRIC(retained_occurrences_metric,
                                  "rtp_llm_prefill_worker_recent_cache_key_retained_occurrences");
    REGISTER_GAUGE_MUTABLE_METRIC(retained_unique_cache_keys_metric,
                                  "rtp_llm_prefill_worker_recent_cache_key_retained_unique_cache_keys");
    REGISTER_GAUGE_MUTABLE_METRIC(time_window_ms_metric, "rtp_llm_prefill_worker_recent_cache_key_time_window_ms");
    REGISTER_GAUGE_MUTABLE_METRIC(theory_all_hit_count_metric, "rtp_llm_prefill_worker_theory_cache_all_hit_tokens");
    REGISTER_GAUGE_MUTABLE_METRIC(theory_all_total_count_metric,
                                  "rtp_llm_prefill_worker_theory_cache_all_input_tokens");
    REGISTER_GAUGE_MUTABLE_METRIC(theory_all_hit_ratio_metric, "rtp_llm_prefill_worker_theory_cache_all_hit_ratio");
    return true;
}

void PrefillRecentCacheKeyMetrics::report(const kmonitor::MetricsTags*           tags,
                                          PrefillRecentCacheKeyMetricsCollector* collector) {
    if (collector->request_count) {
        REPORT_MUTABLE_QPS(request_count_metric);
    }
    if (collector->empty_request_count) {
        REPORT_MUTABLE_QPS(empty_request_count_metric);
    }
    if (!collector->has_value) {
        return;
    }
    REPORT_MUTABLE_METRIC(hit_count_metric, collector->hit_count);
    REPORT_MUTABLE_METRIC(total_count_metric, collector->total_count);
    REPORT_MUTABLE_METRIC(hit_ratio_metric, collector->hit_ratio);
    REPORT_MUTABLE_METRIC(retained_occurrences_metric, collector->retained_occurrences);
    REPORT_MUTABLE_METRIC(retained_unique_cache_keys_metric, collector->retained_unique_cache_keys);
    REPORT_MUTABLE_METRIC(time_window_ms_metric, collector->time_window_ms);
    if (!collector->theory_has_value) {
        return;
    }
    REPORT_MUTABLE_METRIC(theory_all_hit_count_metric, collector->theory_all_hit_count);
    REPORT_MUTABLE_METRIC(theory_all_total_count_metric, collector->theory_all_total_count);
    REPORT_MUTABLE_METRIC(theory_all_hit_ratio_metric, collector->theory_all_hit_ratio);
}

void RpcMetrics::report(const kmonitor::MetricsTags* tags, RpcMetricsCollector* collector) {
    REPORT_QPS(qps);
    REPORT_QPS(cancel_qps);
    if (collector->error_qps) {
        auto error_tags = tags ? kmonitor::MetricsTags(*tags) : kmonitor::MetricsTags();
        error_tags.AddTag("error_code", std::to_string(static_cast<int>(collector->error_code)));
        error_tags.AddTag("error_code_name", ErrorCodeToString(collector->error_code));
        error_qps_metric->Report(&error_tags, 1);
    }
    REPORT_GAUGE(onflight_request);
    REPORT_GAUGE(total_rt_us);

    REPORT_GAUGE(retry_times);
    REPORT_GAUGE(retry_cost_time_ms);
    REPORT_GAUGE(loading_cache_request);

    REPORT_GAUGE(get_rpc_connection_rt_us);
    REPORT_GAUGE(multimodal_process_rt_us);
    REPORT_GAUGE(remote_allocate_resource_rt_us);
    REPORT_GAUGE(enqueue_request_rt_us);
    REPORT_GAUGE(remote_load_cache_start_rt_us);
    REPORT_GAUGE(remote_load_cache_wait_stream_rt_us);
    REPORT_GAUGE(remote_load_cache_write_request_rt_us);
    REPORT_GAUGE(poll_local_output_rt_us);
    REPORT_GAUGE(remote_load_cache_end_rt_us);
    REPORT_GAUGE(remote_generate_rt_us);
    REPORT_GAUGE(poll_remote_output_rt_us);

    REPORT_GAUGE(prepare_generate_context_rt_us);
    REPORT_GAUGE(allocate_resource_rt_us);
    REPORT_GAUGE(load_cache_from_prefill_rt_us);
    REPORT_GAUGE(local_generate_rt_us);
    REPORT_GAUGE(load_cache_min_rt_us);
    REPORT_GAUGE(load_cache_max_rt_us);
    REPORT_GAUGE(load_cache_polling_cost_us);

    REPORT_GAUGE(notify_store_cache_rt_us);
    REPORT_GAUGE(generate_first_token_rt_us);
    REPORT_GAUGE(wait_store_cache_rt_us);
    REPORT_GAUGE(min_response_done_time_us);
    REPORT_GAUGE(max_response_done_time_us);
}

bool RtpLLMStreamMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(qps_metric, "rtp_llm_framework_qps");
    REGISTER_QPS_MUTABLE_METRIC(error_qps_metric, "rtp_llm_framework_error_qps");
    REGISTER_QPS_MUTABLE_METRIC(cancel_qps_metric, "rtp_llm_cancel_qps");
    REGISTER_QPS_MUTABLE_METRIC(is_streaming_qps_metric, "rtp_llm_is_streaming_qps");
    REGISTER_QPS_MUTABLE_METRIC(not_streaming_qps_metric, "rtp_llm_not_streaming_qps");
    REGISTER_QPS_MUTABLE_METRIC(kv_cache_malloc_failed_qps_metric, "rtp_llm_kv_cache_malloc_failed_qps");

    REGISTER_GAUGE_MUTABLE_METRIC(total_latency_us_metric, "rtp_llm_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(first_token_latency_us_metric, "rtp_llm_first_token_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(wait_latency_us_metric, "rtp_llm_wait_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(enqueue_to_canrun_us_metric, "rtp_llm_stream_enqueue_to_canrun_us");
    REGISTER_GAUGE_MUTABLE_METRIC(canrun_to_running_us_metric, "rtp_llm_stream_canrun_to_running_us");
    REGISTER_GAUGE_MUTABLE_METRIC(loading_cache_latency_us_metric, "rtp_llm_stream_loading_cache_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(load_done_to_running_us_metric, "rtp_llm_stream_load_done_to_running_us");
    REGISTER_GAUGE_MUTABLE_METRIC(pause_latency_us_metric, "rtp_llm_pause_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(iterate_count_metric, "rtp_llm_iterate_count");
    REGISTER_GAUGE_MUTABLE_METRIC(reuse_length_metric, "rtp_llm_reuse_length");
    REGISTER_GAUGE_MUTABLE_METRIC(effective_context_length_metric, "rtp_llm_effective_context_length");
    REGISTER_GAUGE_MUTABLE_METRIC(input_token_length_metric, "rtp_llm_input_token_length");
    REGISTER_GAUGE_MUTABLE_METRIC(output_token_length_metric, "rtp_llm_output_token_length");
    REGISTER_GAUGE_MUTABLE_METRIC(timeout_latency_us_metric, "rtp_llm_timeout_lantency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(query_batch_size_metric, "rtp_llm_query_batch_size");

    REGISTER_GAUGE_MUTABLE_METRIC(batch_with_prefill_times_metric, "rtp_llm_batch_with_prefill_times");
    REGISTER_GAUGE_MUTABLE_METRIC(batch_with_prefill_len_metric, "rtp_llm_batch_with_prefill_len");

    REGISTER_GAUGE_MUTABLE_METRIC(malloc_failed_times_metric, "rtp_llm_malloc_failed_times");

    return true;
}

void RtpLLMStreamMetrics::report(const kmonitor::MetricsTags* tags, RtpLLMStreamMetricsCollector* collector) {
    REPORT_QPS(qps);
    REPORT_QPS(cancel_qps);
    REPORT_QPS(error_qps);
    REPORT_QPS(is_streaming_qps);
    REPORT_QPS(not_streaming_qps);
    REPORT_QPS(kv_cache_malloc_failed_qps);

    REPORT_GAUGE(total_latency_us);
    REPORT_GAUGE(first_token_latency_us);
    REPORT_GAUGE(wait_latency_us);
    REPORT_GAUGE(enqueue_to_canrun_us);
    REPORT_GAUGE(canrun_to_running_us);
    REPORT_GAUGE(loading_cache_latency_us);
    REPORT_GAUGE(load_done_to_running_us);
    REPORT_GAUGE(pause_latency_us);
    REPORT_GAUGE(iterate_count);
    REPORT_GAUGE(reuse_length);
    REPORT_GAUGE(effective_context_length);
    REPORT_GAUGE(input_token_length);
    REPORT_GAUGE(output_token_length);
    REPORT_GAUGE(timeout_latency_us);
    REPORT_GAUGE(query_batch_size);

    REPORT_GAUGE(batch_with_prefill_times);
    REPORT_GAUGE(batch_with_prefill_len);

    REPORT_GAUGE(malloc_failed_times);
}

// for rpc request
bool RtpEmbeddingGlobalMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_GAUGE_MUTABLE_METRIC(total_latency_us_metric, "py_rtp_framework_rt");
    REGISTER_QPS_MUTABLE_METRIC(error_qps_metric, "py_rtp_framework_error_qps");
    REGISTER_QPS_MUTABLE_METRIC(qps_metric, "py_rtp_framework_qps");
    REGISTER_QPS_MUTABLE_METRIC(success_qps_metric, "py_rtp_success_qps_metric");
    return true;
}

void RtpEmbeddingGlobalMetrics::report(const kmonitor::MetricsTags*        tags,
                                       RtpEmbeddingGlobalMetricsCollector* collector) {
    // Embedding path has no qos priority semantics; tag all reports with priority="0".
    kmonitor::MetricsTags priority_tags;
    if (tags) {
        priority_tags = *tags;
    }
    priority_tags.AddTag("priority", "0");
    tags = &priority_tags;
    REPORT_MUTABLE_QPS(qps_metric);
    if (collector->error) {
        REPORT_MUTABLE_QPS(error_qps_metric);
    } else {
        REPORT_MUTABLE_QPS(success_qps_metric);
        REPORT_GAUGE(total_latency_us);
    }
}

bool RtpEmbeddingStreamMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_GAUGE_MUTABLE_METRIC(total_latency_us_metric, "rtp_llm_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(wait_latency_us_metric, "rtp_llm_wait_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(input_token_length_metric, "rtp_llm_input_token_length");
    return true;
}

void RtpEmbeddingStreamMetrics::report(const kmonitor::MetricsTags*        tags,
                                       RtpEmbeddingStreamMetricsCollector* collector) {
    REPORT_GAUGE(total_latency_us);
    REPORT_GAUGE(wait_latency_us);
    REPORT_GAUGE(input_token_length);
}

bool RtpLLMSchedulerMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_GAUGE_MUTABLE_METRIC(wait_stream_size_metric, "rtp_llm_wait_stream_size");
    REGISTER_GAUGE_MUTABLE_METRIC(running_stream_size_metric, "rtp_llm_running_stream_size");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_running_stream_size_metric, "rtp_llm_remote_running_stream_size");
    REGISTER_GAUGE_MUTABLE_METRIC(loading_cache_stream_size_metric, "rtp_llm_loading_cache_stream_size");
    REGISTER_GAUGE_MUTABLE_METRIC(pending_decode_stream_size_metric, "rtp_llm_pending_decode_stream_size");
    REGISTER_GAUGE_MUTABLE_METRIC(decode_since_prefill_metric, "rtp_llm_decode_since_prefill");
    REGISTER_GAUGE_MUTABLE_METRIC(admitted_context_batch_size_metric, "rtp_llm_scheduler_admitted_context_batch_size");
    REGISTER_GAUGE_MUTABLE_METRIC(admitted_context_token_size_metric, "rtp_llm_scheduler_admitted_context_token_size");
    REGISTER_GAUGE_MUTABLE_METRIC(waiting_oldest_age_us_metric, "rtp_llm_scheduler_waiting_oldest_age_us");
    REGISTER_MUTABLE_METRIC_BASE(
        group_fallback_acc_metric, "rtp_llm_scheduler_group_fallback_acc", kmonitor::COUNTER, kmonitor::NORMAL);
    REGISTER_GAUGE_MUTABLE_METRIC(cache_exposed_wait_us_metric, "rtp_llm_scheduler_cache_exposed_wait_us");
    REGISTER_MUTABLE_METRIC_BASE(cache_exposed_wait_event_acc_metric,
                                 "rtp_llm_scheduler_cache_exposed_wait_event_acc",
                                 kmonitor::COUNTER,
                                 kmonitor::NORMAL);
    return true;
}

void RtpLLMSchedulerMetrics::report(const kmonitor::MetricsTags* tags, RtpLLMSchedulerMetricsCollector* collector) {
    REPORT_MUTABLE_METRIC(wait_stream_size_metric, collector->wait_stream_size);
    REPORT_MUTABLE_METRIC(running_stream_size_metric, collector->running_stream_size);
    REPORT_MUTABLE_METRIC(remote_running_stream_size_metric, collector->remote_running_stream_size);
    REPORT_MUTABLE_METRIC(loading_cache_stream_size_metric, collector->loading_cache_stream_size);
    REPORT_MUTABLE_METRIC(pending_decode_stream_size_metric, collector->pending_decode_stream_size);
    REPORT_MUTABLE_METRIC(decode_since_prefill_metric, collector->decode_since_prefill);
    REPORT_MUTABLE_METRIC(admitted_context_batch_size_metric, collector->admitted_context_batch_size);
    REPORT_MUTABLE_METRIC(admitted_context_token_size_metric, collector->admitted_context_token_size);
    REPORT_MUTABLE_METRIC(waiting_oldest_age_us_metric, collector->waiting_oldest_age_us);
    if (collector->group_fallback_count > 0) {
        REPORT_MUTABLE_METRIC(group_fallback_acc_metric, collector->group_fallback_count);
    }
}

void RtpLLMSchedulerMetrics::report(const kmonitor::MetricsTags*               tags,
                                    RtpLLMSchedulerCacheStallMetricsCollector* collector) {
    REPORT_MUTABLE_METRIC(cache_exposed_wait_us_metric, collector->cache_exposed_wait_us);
    REPORT_MUTABLE_METRIC(cache_exposed_wait_event_acc_metric, 1);
}

bool RtpLLMEngineMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_GAUGE_MUTABLE_METRIC(step_latency_us_metric, "rtp_llm_step_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(step_interval_us_metric, "rtp_llm_step_interval_us");
    REGISTER_GAUGE_MUTABLE_METRIC(step_gap_us_metric, "rtp_llm_step_gap_us");
    REGISTER_GAUGE_MUTABLE_METRIC(prefill_refill_ready_wait_us_metric, "rtp_llm_prefill_refill_ready_wait_us");
    return true;
}

void RtpLLMEngineMetrics::report(const kmonitor::MetricsTags* tags, RtpLLMEngineMetricsCollector* collector) {
    REPORT_GAUGE(step_latency_us);
    REPORT_GAUGE(step_interval_us);
    if (collector->step_gap_us >= 0) {
        REPORT_MUTABLE_METRIC(step_gap_us_metric, collector->step_gap_us);
    }
    if (collector->prefill_refill_ready_wait_us >= 0) {
        REPORT_MUTABLE_METRIC(prefill_refill_ready_wait_us_metric, collector->prefill_refill_ready_wait_us);
    }
}

bool RtpLLMGrammarMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(update_timeout_qps_metric, "rtp_llm_grammar_update_timeout_qps");
    REGISTER_QPS_MUTABLE_METRIC(compile_qps_metric, "rtp_llm_grammar_compile_qps");
    REGISTER_QPS_MUTABLE_METRIC(compile_invalid_qps_metric, "rtp_llm_grammar_compile_invalid_qps");
    REGISTER_QPS_MUTABLE_METRIC(cache_hit_qps_metric, "rtp_llm_grammar_cache_hit_qps");
    REGISTER_QPS_MUTABLE_METRIC(overload_qps_metric, "rtp_llm_grammar_overload_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(compile_latency_us_metric, "rtp_llm_grammar_compile_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(compile_inflight_metric, "rtp_llm_grammar_compile_inflight");
    REGISTER_GAUGE_MUTABLE_METRIC(verdict_cache_bytes_metric, "rtp_llm_grammar_verdict_cache_bytes");
    REGISTER_GAUGE_MUTABLE_METRIC(total_cache_budget_bytes_metric, "rtp_llm_grammar_total_cache_budget_bytes");
    REGISTER_GAUGE_MUTABLE_METRIC(compiler_cache_budget_bytes_metric, "rtp_llm_grammar_compiler_cache_budget_bytes");
    REGISTER_GAUGE_MUTABLE_METRIC(verdict_cache_budget_bytes_metric, "rtp_llm_grammar_verdict_cache_budget_bytes");
    return true;
}

void RtpLLMGrammarMetrics::report(const kmonitor::MetricsTags* tags, RtpLLMGrammarUpdateMetricsCollector* collector) {
    REPORT_QPS(update_timeout_qps);
}

void RtpLLMGrammarMetrics::report(const kmonitor::MetricsTags* tags, RtpLLMGrammarMetricsCollector* collector) {
    REPORT_QPS(compile_qps);
    REPORT_QPS(compile_invalid_qps);
    REPORT_QPS(cache_hit_qps);
    REPORT_QPS(overload_qps);
    REPORT_GAUGE(compile_latency_us);
    // These are live state/configuration gauges, so zero is meaningful and must be emitted.
    REPORT_MUTABLE_METRIC(compile_inflight_metric, collector->compile_inflight);
    REPORT_MUTABLE_METRIC(verdict_cache_bytes_metric, collector->verdict_cache_bytes);
    REPORT_MUTABLE_METRIC(total_cache_budget_bytes_metric, collector->total_cache_budget_bytes);
    REPORT_MUTABLE_METRIC(compiler_cache_budget_bytes_metric, collector->compiler_cache_budget_bytes);
    REPORT_MUTABLE_METRIC(verdict_cache_budget_bytes_metric, collector->verdict_cache_budget_bytes);
}

bool RtpLLMHiddenStateCaptureMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(batch_qps_metric, "rtp_llm_hidden_state_capture_batch_qps");
    REGISTER_QPS_MUTABLE_METRIC(publish_success_qps_metric, "rtp_llm_hidden_state_capture_publish_success_qps");
    REGISTER_QPS_MUTABLE_METRIC(failure_qps_metric, "rtp_llm_hidden_state_capture_failure_qps");
    REGISTER_QPS_MUTABLE_METRIC(initialization_failure_qps_metric,
                                "rtp_llm_hidden_state_capture_initialization_failure_qps");
    REGISTER_QPS_MUTABLE_METRIC(layout_failure_qps_metric, "rtp_llm_hidden_state_capture_layout_failure_qps");
    REGISTER_QPS_MUTABLE_METRIC(prepare_failure_qps_metric, "rtp_llm_hidden_state_capture_prepare_failure_qps");
    REGISTER_QPS_MUTABLE_METRIC(quantize_failure_qps_metric, "rtp_llm_hidden_state_capture_quantize_failure_qps");
    REGISTER_QPS_MUTABLE_METRIC(store_failure_qps_metric, "rtp_llm_hidden_state_capture_store_failure_qps");
    REGISTER_QPS_MUTABLE_METRIC(shutdown_failure_qps_metric, "rtp_llm_hidden_state_capture_shutdown_failure_qps");
    REGISTER_QPS_MUTABLE_METRIC(hard_contract_failure_qps_metric,
                                "rtp_llm_hidden_state_capture_hard_contract_failure_qps");
    REGISTER_QPS_MUTABLE_METRIC(request_error_failure_qps_metric,
                                "rtp_llm_hidden_state_capture_request_error_failure_qps");
    REGISTER_QPS_MUTABLE_METRIC(operational_failure_qps_metric, "rtp_llm_hidden_state_capture_operational_failure_qps");
    REGISTER_QPS_MUTABLE_METRIC(duplicate_request_id_qps_metric,
                                "rtp_llm_hidden_state_capture_duplicate_request_id_qps");
    REGISTER_QPS_MUTABLE_METRIC(broken_rejection_qps_metric, "rtp_llm_hidden_state_capture_broken_rejection_qps");
    REGISTER_QPS_MUTABLE_METRIC(bf16_publish_qps_metric, "rtp_llm_hidden_state_capture_bf16_publish_qps");
    REGISTER_QPS_MUTABLE_METRIC(fp8_publish_qps_metric, "rtp_llm_hidden_state_capture_fp8_publish_qps");

    REGISTER_GAUGE_MUTABLE_METRIC(publish_latency_us_metric, "rtp_llm_hidden_state_capture_publish_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(quantize_latency_us_metric, "rtp_llm_hidden_state_capture_quantize_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(store_put_latency_us_metric, "rtp_llm_hidden_state_capture_store_put_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(publish_request_count_metric, "rtp_llm_hidden_state_capture_publish_request_count");
    REGISTER_GAUGE_MUTABLE_METRIC(publish_token_count_metric, "rtp_llm_hidden_state_capture_publish_token_count");
    REGISTER_GAUGE_MUTABLE_METRIC(publish_payload_bytes_metric, "rtp_llm_hidden_state_capture_publish_payload_bytes");
    REGISTER_GAUGE_MUTABLE_METRIC(publish_input_ids_bytes_metric,
                                  "rtp_llm_hidden_state_capture_publish_input_ids_bytes");
    REGISTER_GAUGE_MUTABLE_METRIC(publish_aux_hidden_bytes_metric,
                                  "rtp_llm_hidden_state_capture_publish_aux_hidden_bytes");
    REGISTER_GAUGE_MUTABLE_METRIC(publish_last_hidden_bytes_metric,
                                  "rtp_llm_hidden_state_capture_publish_last_hidden_bytes");
    REGISTER_GAUGE_MUTABLE_METRIC(publish_scale_bytes_metric, "rtp_llm_hidden_state_capture_publish_scale_bytes");
    REGISTER_STATUS_MUTABLE_METRIC(capture_enabled_metric, "rtp_llm_hidden_state_capture_enabled");
    REGISTER_STATUS_MUTABLE_METRIC(capture_broken_metric, "rtp_llm_hidden_state_capture_broken");
    return true;
}

void RtpLLMHiddenStateCaptureMetrics::report(const kmonitor::MetricsTags*              tags,
                                             RtpLLMHiddenStateCaptureMetricsCollector* collector) {
    REPORT_QPS(batch_qps);
    REPORT_QPS(publish_success_qps);
    REPORT_QPS(failure_qps);
    REPORT_QPS(initialization_failure_qps);
    REPORT_QPS(layout_failure_qps);
    REPORT_QPS(prepare_failure_qps);
    REPORT_QPS(quantize_failure_qps);
    REPORT_QPS(store_failure_qps);
    REPORT_QPS(shutdown_failure_qps);
    REPORT_QPS(hard_contract_failure_qps);
    REPORT_QPS(request_error_failure_qps);
    REPORT_QPS(operational_failure_qps);
    REPORT_QPS(duplicate_request_id_qps);
    REPORT_QPS(broken_rejection_qps);
    REPORT_QPS(bf16_publish_qps);
    REPORT_QPS(fp8_publish_qps);

    if (collector->has_publish_latency) {
        REPORT_MUTABLE_METRIC(publish_latency_us_metric, collector->publish_latency_us);
    }
    if (collector->has_quantize_latency) {
        REPORT_MUTABLE_METRIC(quantize_latency_us_metric, collector->quantize_latency_us);
    }
    if (collector->has_store_put_latency) {
        REPORT_MUTABLE_METRIC(store_put_latency_us_metric, collector->store_put_latency_us);
    }
    if (collector->has_publish_payload) {
        REPORT_MUTABLE_METRIC(publish_request_count_metric, collector->publish_request_count);
        REPORT_MUTABLE_METRIC(publish_token_count_metric, collector->publish_token_count);
        REPORT_MUTABLE_METRIC(publish_payload_bytes_metric, collector->publish_payload_bytes);
        REPORT_MUTABLE_METRIC(publish_input_ids_bytes_metric, collector->publish_input_ids_bytes);
        REPORT_MUTABLE_METRIC(publish_aux_hidden_bytes_metric, collector->publish_aux_hidden_bytes);
        REPORT_MUTABLE_METRIC(publish_last_hidden_bytes_metric, collector->publish_last_hidden_bytes);
        REPORT_MUTABLE_METRIC(publish_scale_bytes_metric, collector->publish_scale_bytes);
    }
    if (collector->has_capture_status) {
        REPORT_MUTABLE_METRIC(capture_enabled_metric, collector->capture_enabled);
        REPORT_MUTABLE_METRIC(capture_broken_metric, collector->capture_broken);
    }
}

bool RtpLLMExecutorMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_GAUGE_MUTABLE_METRIC(context_batch_size_metric, "rtp_llm_context_batch_size");
    REGISTER_GAUGE_MUTABLE_METRIC(generate_batch_size_metric, "rtp_llm_generate_batch_size");
    REGISTER_GAUGE_MUTABLE_METRIC(context_batch_size_when_has_context_metric,
                                  "rtp_llm_context_batch_size_when_has_context");
    REGISTER_GAUGE_MUTABLE_METRIC(generate_batch_size_when_has_context_metric,
                                  "rtp_llm_generate_batch_size_when_has_context");
    REGISTER_GAUGE_MUTABLE_METRIC(execute_token_size_when_has_context_metric,
                                  "rtp_llm_execute_token_size_when_has_context");
    REGISTER_GAUGE_MUTABLE_METRIC(max_seq_len_when_has_context_metric, "rtp_llm_max_seq_len_when_has_context");
    REGISTER_GAUGE_MUTABLE_METRIC(execute_token_size_metric, "rtp_llm_execute_token_size");
    REGISTER_GAUGE_MUTABLE_METRIC(max_seq_len_metric, "rtp_llm_max_seq_len");

    REGISTER_GAUGE_MUTABLE_METRIC(gather_model_input_us_metric, "rtp_llm_gather_model_input_us");
    REGISTER_GAUGE_MUTABLE_METRIC(tp_sync_input_us_metric, "rtp_llm_tp_sync_input_us");
    REGISTER_GAUGE_MUTABLE_METRIC(model_forward_us_metric, "rtp_llm_model_forward_us");
    REGISTER_GAUGE_MUTABLE_METRIC(sample_input_us_metric, "rtp_llm_sample_input_us");
    REGISTER_GAUGE_MUTABLE_METRIC(dispatch_output_us_metric, "rtp_llm_dispatch_output_us_metric");

    return true;
}

void RtpLLMExecutorMetrics::report(const kmonitor::MetricsTags* tags, RtpLLMExecutorMetricsCollector* collector) {
    REPORT_GAUGE(context_batch_size);
    REPORT_GAUGE(generate_batch_size);
    if (collector->context_batch_size != 0) {
        REPORT_GAUGE(context_batch_size_when_has_context);
        REPORT_GAUGE(generate_batch_size_when_has_context);
        REPORT_GAUGE(execute_token_size_when_has_context);
        REPORT_GAUGE(max_seq_len_when_has_context);
    }
    REPORT_GAUGE(execute_token_size);
    REPORT_GAUGE(max_seq_len);

    REPORT_GAUGE(gather_model_input_us);
    REPORT_GAUGE(tp_sync_input_us);
    REPORT_GAUGE(model_forward_us);
    REPORT_GAUGE(sample_input_us);
    REPORT_GAUGE(dispatch_output_us);
}

bool RtpLLMSpeculativeEngineMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_GAUGE_MUTABLE_METRIC(step_latency_us_metric, "rtp_llm_sp_step_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(propose_step_latency_us_metric, "rtp_llm_sp_propose_step_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(score_step_latency_us_metric, "rtp_llm_sp_score_step_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(speculative_sampler_latency_us_metric, "rtp_llm_sp_speculative_sampler_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(total_propose_token_num_metric, "rtp_llm_sp_total_propose_token_num");
    REGISTER_GAUGE_MUTABLE_METRIC(total_accepted_token_num_metric, "rtp_llm_sp_total_accepted_token_num");
    REGISTER_GAUGE_MUTABLE_METRIC(sp_avg_accept_token_num_metric, "rtp_llm_sp_avg_accept_token_num");
    REGISTER_GAUGE_MUTABLE_METRIC(sp_avg_accept_rate_metric, "rtp_llm_sp_avg_accept_rate");
    REGISTER_GAUGE_MUTABLE_METRIC(sp_avg_fix_accept_rate_metric, "rtp_llm_sp_avg_fix_accept_rate");
    REGISTER_GAUGE_MUTABLE_METRIC(sp_estimate_tpot_us_metric, "rtp_llm_sp_estimate_tpot_us");
    REGISTER_GAUGE_MUTABLE_METRIC(verify_budget_metric, "rtp_llm_sp_verify_budget");
    REGISTER_GAUGE_MUTABLE_METRIC(decided_draft_token_num_metric, "rtp_llm_sp_decided_draft_token_num");
    REGISTER_GAUGE_MUTABLE_METRIC(total_verify_draft_token_num_metric, "rtp_llm_sp_total_verify_draft_token_num");
    REGISTER_GAUGE_MUTABLE_METRIC(acceptance_metrics_dropped_metric, "rtp_llm_sp_acceptance_metrics_dropped");
    REGISTER_GAUGE_MUTABLE_METRIC(main_thread_wait_bookkeeping_us_metric,
                                  "rtp_llm_mtp_main_thread_wait_bookkeeping_us");
    REGISTER_GAUGE_MUTABLE_METRIC(main_thread_wait_spec_verify_us_metric,
                                  "rtp_llm_mtp_main_thread_wait_spec_verify_us");
    return true;
}

void RtpLLMSpeculativeEngineMetrics::report(const kmonitor::MetricsTags*             tags,
                                            RtpLLMSpeculativeEngineMetricsCollector* collector) {
    REPORT_MUTABLE_METRIC(step_latency_us_metric, collector->step_latency_us);
    REPORT_MUTABLE_METRIC(propose_step_latency_us_metric, collector->propose_step_latency_us);
    REPORT_MUTABLE_METRIC(score_step_latency_us_metric, collector->score_step_latency_us);
    REPORT_MUTABLE_METRIC(speculative_sampler_latency_us_metric, collector->speculative_sampler_latency_us);

    if (collector->main_thread_wait_bookkeeping_us >= 0) {
        REPORT_MUTABLE_METRIC(main_thread_wait_bookkeeping_us_metric, collector->main_thread_wait_bookkeeping_us);
    }
    if (collector->main_thread_wait_spec_verify_us >= 0) {
        REPORT_MUTABLE_METRIC(main_thread_wait_spec_verify_us_metric, collector->main_thread_wait_spec_verify_us);
    }

    // Decisions are host metadata for the current round. Acceptance arrives
    // asynchronously, so its denominator must use the completed round's budget.
    if (collector->verify_budget >= 0) {
        REPORT_MUTABLE_METRIC(verify_budget_metric, collector->verify_budget);
        if (collector->decided_draft_token_num >= 0) {
            REPORT_MUTABLE_METRIC(decided_draft_token_num_metric, collector->decided_draft_token_num);
        }
        REPORT_MUTABLE_METRIC(acceptance_metrics_dropped_metric, collector->acceptance_metrics_dropped);
    }

    double verify_draft_token_num = static_cast<double>(collector->total_verify_draft_token_num);
    if (collector->total_verify_draft_token_num == -1) {
        verify_draft_token_num = static_cast<double>(collector->total_stream_num) * collector->spec_steps;
    }
    if (collector->total_stream_num > 0 && verify_draft_token_num >= 0) {
        REPORT_MUTABLE_METRIC(total_propose_token_num_metric, collector->total_propose_token_num);
        REPORT_MUTABLE_METRIC(total_accepted_token_num_metric, collector->total_accepted_token_num);
        if (collector->total_verify_draft_token_num >= 0) {
            REPORT_MUTABLE_METRIC(total_verify_draft_token_num_metric, collector->total_verify_draft_token_num);
        }
        const double accepted_token_num = static_cast<double>(collector->total_accepted_token_num);
        const double avg_accept_num     = accepted_token_num / collector->total_stream_num;
        REPORT_MUTABLE_METRIC(sp_avg_accept_token_num_metric, avg_accept_num);
        REPORT_MUTABLE_METRIC(sp_avg_accept_rate_metric,
                              accepted_token_num / (verify_draft_token_num + collector->total_stream_num));
        if (verify_draft_token_num > 0) {
            REPORT_MUTABLE_METRIC(sp_avg_fix_accept_rate_metric,
                                  (accepted_token_num - collector->total_stream_num) / verify_draft_token_num);
        }
        if (avg_accept_num > 0) {
            REPORT_MUTABLE_METRIC(sp_estimate_tpot_us_metric, (double)collector->step_latency_us / avg_accept_num);
        }
    }
}

bool RtpLLMTokenPSMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_GAUGE_MUTABLE_METRIC(context_tokens_metric, "rtp_llm_context_tokens");
    REGISTER_GAUGE_MUTABLE_METRIC(context_tokens_with_cache_metric, "rtp_llm_context_tokens_with_cache");
    REGISTER_GAUGE_MUTABLE_METRIC(context_tps_metric, "rtp_llm_context_tps");
    REGISTER_GAUGE_MUTABLE_METRIC(context_tps_with_cache_metric, "rtp_llm_context_tps_with_cache");
    REGISTER_GAUGE_MUTABLE_METRIC(generate_tps_metric, "rtp_llm_generate_tps");
    REGISTER_GAUGE_MUTABLE_METRIC(total_tps_metric, "rtp_llm_total_tps");
    return true;
}

void RtpLLMTokenPSMetrics::report(const kmonitor::MetricsTags* tags, RtpLLMTokenPSMetricsCollector* collector) {
    if (collector->reportZeroTPS()) {
        REPORT_MUTABLE_METRIC(context_tokens_metric, 0.0);
        REPORT_MUTABLE_METRIC(context_tokens_with_cache_metric, 0.0);
        REPORT_MUTABLE_METRIC(context_tps_metric, 0.0);
        REPORT_MUTABLE_METRIC(context_tps_with_cache_metric, 0.0);
        REPORT_MUTABLE_METRIC(generate_tps_metric, 0.0);
        REPORT_MUTABLE_METRIC(total_tps_metric, 0.0);
        return;
    }
    if (collector->hasContextTPS()) {
        REPORT_MUTABLE_METRIC(context_tokens_metric, collector->contextTokens());
        REPORT_MUTABLE_METRIC(context_tps_metric, collector->contextTPS());
    }
    if (collector->hasContextTPSWithCache()) {
        REPORT_MUTABLE_METRIC(context_tokens_with_cache_metric, collector->contextTokensWithCache());
        REPORT_MUTABLE_METRIC(context_tps_with_cache_metric, collector->contextTPSWithCache());
    }
    if (collector->hasGenerateTPS()) {
        REPORT_MUTABLE_METRIC(generate_tps_metric, collector->generateTPS());
    }
    if (collector->hasTotalTPS()) {
        REPORT_MUTABLE_METRIC(total_tps_metric, collector->totalTPS());
    }
}

bool RtpLLMWallClockTokenPSMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_GAUGE_MUTABLE_METRIC(context_wall_tps_metric, "rtp_llm_context_wall_tps");
    REGISTER_GAUGE_MUTABLE_METRIC(context_wall_tps_with_cache_metric, "rtp_llm_context_wall_tps_with_cache");
    REGISTER_GAUGE_MUTABLE_METRIC(wall_tps_report_interval_us_metric, "rtp_llm_wall_tps_report_interval_us");
    return true;
}

void RtpLLMWallClockTokenPSMetrics::report(const kmonitor::MetricsTags*   tags,
                                           RtpLLMTokenPSMetricsCollector* collector) {
    REPORT_MUTABLE_METRIC(wall_tps_report_interval_us_metric, collector->reportWindowUs());
    if (collector->reportZeroTPS()) {
        REPORT_MUTABLE_METRIC(context_wall_tps_metric, 0.0);
        REPORT_MUTABLE_METRIC(context_wall_tps_with_cache_metric, 0.0);
        return;
    }
    REPORT_MUTABLE_METRIC(context_wall_tps_metric, collector->contextWallTPS());
    REPORT_MUTABLE_METRIC(context_wall_tps_with_cache_metric, collector->contextWallTPSWithCache());
}

bool RtpLLMCacheMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_GAUGE_MUTABLE_METRIC(kv_cache_item_num_metric, "rtp_llm_kv_cache_item_num");
    REGISTER_GAUGE_MUTABLE_METRIC(kv_cache_left_seq_metric, "rtp_llm_kv_cache_left_seq");
    REGISTER_GAUGE_MUTABLE_METRIC(mr_cost_time_ms_metric, "rtp_llm_mr_cost_time_ms");

    return true;
}

void RtpLLMCacheMetrics::report(const kmonitor::MetricsTags* tags, RtpLLMCacheMetricsCollector* collector) {
    REPORT_MUTABLE_METRIC(kv_cache_item_num_metric, collector->kv_cache_item_num);
    REPORT_MUTABLE_METRIC(kv_cache_left_seq_metric, collector->kv_cache_left_seq);
    REPORT_MUTABLE_METRIC(mr_cost_time_ms_metric, collector->mr_cost_time_ms);
}

bool RtpLLMCacheEventDropMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(drop_qps_metric, "rtp_llm_kv_cache_event_drop_qps");
    return true;
}

void RtpLLMCacheEventDropMetrics::report(const kmonitor::MetricsTags*          tags,
                                         RtpLLMCacheEventDropMetricsCollector* collector) {
    kmonitor::MetricsTags queue_tags = tags ? *tags : kmonitor::MetricsTags{};
    queue_tags.AddTag("reason", "queue_full");
    drop_qps_metric->Report(&queue_tags, collector->queue_full_count);
    kmonitor::MetricsTags report_tags = tags ? *tags : kmonitor::MetricsTags{};
    report_tags.AddTag("reason", "report_failed");
    drop_qps_metric->Report(&report_tags, collector->report_failed_count);
}

bool RtpLLMCacheOperationMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(malloc_retry_qps_metric, "rtp_llm_kv_cache_malloc_retry_qps");
    REGISTER_QPS_MUTABLE_METRIC(malloc_qps_metric, "rtp_llm_kv_cache_malloc_qps");
    REGISTER_QPS_MUTABLE_METRIC(insert_qps_metric, "rtp_llm_kv_cache_insert_qps");
    REGISTER_QPS_MUTABLE_METRIC(free_qps_metric, "rtp_llm_kv_cache_free_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(malloc_latency_us_metric, "rtp_llm_kv_cache_malloc_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(insert_latency_us_metric, "rtp_llm_kv_cache_insert_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(free_latency_us_metric, "rtp_llm_kv_cache_free_latency_us");
    return true;
}

void RtpLLMCacheOperationMetrics::report(const kmonitor::MetricsTags*          tags,
                                         RtpLLMCacheOperationMetricsCollector* collector) {
    if (collector->operation_type == RtpLLMCacheOperationMetricsCollector::OpType::MALLOC) {
        malloc_qps_metric->Report(tags, 1);
        REPORT_MUTABLE_METRIC(malloc_latency_us_metric, collector->latency_us);
    } else if (collector->operation_type == RtpLLMCacheOperationMetricsCollector::OpType::MALLOC_RETRY) {
        malloc_retry_qps_metric->Report(tags, 1);
    } else if (collector->operation_type == RtpLLMCacheOperationMetricsCollector::OpType::INSERT) {
        insert_qps_metric->Report(tags, 1);
        REPORT_MUTABLE_METRIC(insert_latency_us_metric, collector->latency_us);
    } else if (collector->operation_type == RtpLLMCacheOperationMetricsCollector::OpType::FREE) {
        free_qps_metric->Report(tags, 1);
        REPORT_MUTABLE_METRIC(free_latency_us_metric, collector->latency_us);
    }
}

bool RtpLLMCachePoolMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_GAUGE_MUTABLE_METRIC(block_size_bytes_metric, "rtp_llm_kv_cache_block_size_bytes");
    REGISTER_GAUGE_MUTABLE_METRIC(free_blocks_metric, "rtp_llm_kv_cache_free_blocks");
    REGISTER_GAUGE_MUTABLE_METRIC(used_blocks_metric, "rtp_llm_kv_cache_used_blocks");
    REGISTER_GAUGE_MUTABLE_METRIC(available_blocks_metric, "rtp_llm_kv_cache_available_blocks");
    REGISTER_GAUGE_MUTABLE_METRIC(active_blocks_metric, "rtp_llm_kv_cache_active_blocks");
    REGISTER_GAUGE_MUTABLE_METRIC(total_blocks_metric, "rtp_llm_kv_cache_total_blocks");
    REGISTER_GAUGE_MUTABLE_METRIC(reserve_blocks_metric, "rtp_llm_kv_cache_reserve_blocks");
    REGISTER_GAUGE_MUTABLE_METRIC(request_ref_blocks_metric, "rtp_llm_kv_cache_request_ref_blocks");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_connector_ref_blocks_metric, "rtp_llm_kv_cache_remote_connector_ref_blocks");
    REGISTER_GAUGE_MUTABLE_METRIC(pd_connector_ref_blocks_metric, "rtp_llm_kv_cache_pd_connector_ref_blocks");
    REGISTER_GAUGE_MUTABLE_METRIC(block_cache_ref_blocks_metric, "rtp_llm_kv_cache_block_cache_ref_blocks");
    REGISTER_GAUGE_MUTABLE_METRIC(load_ref_blocks_metric, "rtp_llm_kv_cache_load_ref_blocks");
    REGISTER_GAUGE_MUTABLE_METRIC(eviction_target_ref_blocks_metric, "rtp_llm_kv_cache_eviction_target_ref_blocks");
    REGISTER_GAUGE_MUTABLE_METRIC(eviction_ref_blocks_compat_metric, "rtp_llm_kv_cache_eviction_ref_blocks");
    REGISTER_GAUGE_MUTABLE_METRIC(frozen_ref_blocks_metric, "rtp_llm_kv_cache_frozen_ref_blocks");
    REGISTER_GAUGE_MUTABLE_METRIC(used_ratio_metric, "rtp_llm_kv_cache_used_ratio");
    REGISTER_GAUGE_MUTABLE_METRIC(read_bytes_metric, "rtp_llm_kv_cache_disk_cache_read_bytes");
    REGISTER_GAUGE_MUTABLE_METRIC(write_bytes_metric, "rtp_llm_kv_cache_disk_cache_write_bytes");
    REGISTER_GAUGE_MUTABLE_METRIC(read_bandwidth_bytes_per_sec_metric,
                                  "rtp_llm_kv_cache_disk_cache_read_bandwidth_bytes_per_sec");
    REGISTER_GAUGE_MUTABLE_METRIC(write_bandwidth_bytes_per_sec_metric,
                                  "rtp_llm_kv_cache_disk_cache_write_bandwidth_bytes_per_sec");
    return true;
}

void RtpLLMCachePoolMetrics::report(const kmonitor::MetricsTags* tags, RtpLLMCachePoolMetricsCollector* collector) {
    REPORT_MUTABLE_METRIC(block_size_bytes_metric, collector->block_size_bytes);
    REPORT_MUTABLE_METRIC(free_blocks_metric, collector->free_blocks);
    REPORT_MUTABLE_METRIC(used_blocks_metric, collector->used_blocks);
    REPORT_MUTABLE_METRIC(available_blocks_metric, collector->available_blocks);
    REPORT_MUTABLE_METRIC(active_blocks_metric, collector->active_blocks);
    REPORT_MUTABLE_METRIC(total_blocks_metric, collector->total_blocks);
    REPORT_MUTABLE_METRIC(reserve_blocks_metric, collector->reserve_blocks);
    REPORT_MUTABLE_METRIC(request_ref_blocks_metric, collector->request_ref_blocks);
    REPORT_MUTABLE_METRIC(remote_connector_ref_blocks_metric, collector->remote_connector_ref_blocks);
    REPORT_MUTABLE_METRIC(pd_connector_ref_blocks_metric, collector->pd_connector_ref_blocks);
    REPORT_MUTABLE_METRIC(block_cache_ref_blocks_metric, collector->block_cache_ref_blocks);
    REPORT_MUTABLE_METRIC(load_ref_blocks_metric, collector->load_ref_blocks);
    if (collector->report_eviction_target_ref_blocks) {
        REPORT_MUTABLE_METRIC(eviction_target_ref_blocks_metric, collector->eviction_target_ref_blocks);
        REPORT_MUTABLE_METRIC(eviction_ref_blocks_compat_metric, collector->eviction_target_ref_blocks);
    }
    if (collector->report_frozen_ref_blocks) {
        REPORT_MUTABLE_METRIC(frozen_ref_blocks_metric, collector->frozen_ref_blocks);
    }
    REPORT_MUTABLE_METRIC(used_ratio_metric, collector->used_ratio);
    if (collector->read_bytes.has_value()) {
        REPORT_MUTABLE_METRIC(read_bytes_metric, *collector->read_bytes);
    }
    if (collector->write_bytes.has_value()) {
        REPORT_MUTABLE_METRIC(write_bytes_metric, *collector->write_bytes);
    }
    if (collector->read_bandwidth_bytes_per_sec.has_value()) {
        REPORT_MUTABLE_METRIC(read_bandwidth_bytes_per_sec_metric, *collector->read_bandwidth_bytes_per_sec);
    }
    if (collector->write_bandwidth_bytes_per_sec.has_value()) {
        REPORT_MUTABLE_METRIC(write_bandwidth_bytes_per_sec_metric, *collector->write_bandwidth_bytes_per_sec);
    }
}

bool RtpLLMCacheTransferMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(transfer_qps_metric, "rtp_llm_kv_cache_transfer_qps");
    REGISTER_QPS_MUTABLE_METRIC(transfer_failed_qps_metric, "rtp_llm_kv_cache_transfer_failed_qps");
    REGISTER_QPS_MUTABLE_METRIC(host_cache_copy_error_qps_metric, "rtp_llm_kv_cache_memory_cache_copy_error_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(descriptors_per_transfer_metric, "rtp_llm_kv_cache_descriptors_per_transfer");
    REGISTER_GAUGE_MUTABLE_METRIC(transfer_descriptor_count_compat_metric,
                                  "rtp_llm_kv_cache_transfer_descriptor_count");
    REGISTER_GAUGE_MUTABLE_METRIC(transfer_latency_us_metric, "rtp_llm_kv_cache_transfer_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(transfer_stage_latency_us_metric, "rtp_llm_kv_cache_transfer_stage_latency_us");
    REGISTER_QPS_MUTABLE_METRIC(transfer_stage_qps_metric, "rtp_llm_kv_cache_transfer_stage_qps");
    REGISTER_QPS_MUTABLE_METRIC(transfer_stage_latency_sum_us_metric, "rtp_llm_kv_cache_transfer_stage_latency_sum_us");
    REGISTER_QPS_MUTABLE_METRIC(transfer_stage_dropped_qps_metric, "rtp_llm_kv_cache_transfer_stage_dropped_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(transfer_task_queue_wait_latency_us_metric,
                                  "rtp_llm_kv_cache_transfer_task_queue_wait_latency_us");
    REGISTER_QPS_MUTABLE_METRIC(task_queue_waiting_tasks_metric, "rtp_llm_kv_cache_task_queue_waiting_tasks");
    REGISTER_QPS_MUTABLE_METRIC(callback_queue_waiting_tasks_metric, "rtp_llm_kv_cache_callback_queue_waiting_tasks");
    REGISTER_GAUGE_MUTABLE_METRIC(callback_queue_wait_latency_us_metric,
                                  "rtp_llm_kv_cache_callback_queue_wait_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(task_queue_backlog_metric, "rtp_llm_kv_cache_task_queue_backlog");
    REGISTER_GAUGE_MUTABLE_METRIC(transfer_in_flight_metric, "rtp_llm_kv_cache_transfer_in_flight");
    REGISTER_QPS_MUTABLE_METRIC(transfer_bytes_metric, "rtp_llm_kv_cache_transfer_bytes");
    return true;
}

void RtpLLMCacheTransferMetrics::report(const kmonitor::MetricsTags*              tags,
                                        RtpLLMCacheTransferStageMetricsCollector* collector) {
    if (collector->dropped_count)
        transfer_stage_dropped_qps_metric->Report(tags, collector->dropped_count);
    if (collector->sample_count == 0)
        return;
    if (collector->tags_prepared) {
        transfer_stage_latency_us_metric->Report(tags, collector->latency_us);
        transfer_stage_latency_sum_us_metric->Report(tags, collector->latency_sum_us);
        transfer_stage_qps_metric->Report(tags, collector->sample_count);
        return;
    }
    kmonitor::MetricsTags stage_tags = tags ? *tags : kmonitor::MetricsTags{};
    stage_tags.AddTag("operation", collector->operation);
    stage_tags.AddTag("source_tier", collector->source_tier);
    stage_tags.AddTag("target_tier", collector->target_tier);
    stage_tags.AddTag("stage", collector->stage);
    stage_tags.AddTag("scope", collector->scope);
    stage_tags.AddTag("success", collector->success ? "true" : "false");
    if (collector->rank >= 0) {
        stage_tags.AddTag("transfer_rank", std::to_string(collector->rank));
    }
    transfer_stage_latency_us_metric->Report(&stage_tags, collector->latency_us);
    transfer_stage_qps_metric->Report(&stage_tags, collector->sample_count);
}

void RtpLLMCacheTransferMetrics::report(const kmonitor::MetricsTags*          tags,
                                        RtpLLMCacheCopyErrorMetricsCollector* collector) {
    kmonitor::MetricsTags copy_tags = tags ? *tags : kmonitor::MetricsTags{};
    copy_tags.AddTag("copy_direction", collector->copy_direction);
    copy_tags.AddTag("error_type", collector->error_type);
    host_cache_copy_error_qps_metric->Report(&copy_tags, 1);
}

void RtpLLMCacheTransferMetrics::report(const kmonitor::MetricsTags*         tags,
                                        RtpLLMCacheTransferMetricsCollector* collector) {
    if (collector->report_queue_backlog) {
        kmonitor::MetricsTags pool_tags("pool_type", collector->pool_type);
        auto                  report_backlog = [&](const char* queue_type, int64_t backlog) {
            kmonitor::MetricsTags queue_tags = pool_tags;
            queue_tags.AddTag("queue_type", queue_type);
            task_queue_backlog_metric->Report(&queue_tags, backlog);
        };
        report_backlog("load", collector->load_queue_backlog);
        report_backlog("background", collector->background_queue_backlog);
        report_backlog("completion", collector->completion_queue_backlog);
    }
    if (collector->report_task_queue || collector->report_callback_queue) {
        kmonitor::MetricsTags queue_tags("pool_type", collector->pool_type);
        if (!collector->operation.empty()) {
            queue_tags.AddTag("operation", collector->operation);
        }
        if (!collector->source_tier.empty()) {
            queue_tags.AddTag("source_tier", collector->source_tier);
            queue_tags.AddTag("target_tier", collector->target_tier);
        }
        auto* waiting_metric =
            collector->report_task_queue ? task_queue_waiting_tasks_metric : callback_queue_waiting_tasks_metric;
        waiting_metric->Report(&queue_tags, collector->queue_waiting_tasks);
        if (collector->report_queue_wait_latency) {
            auto* latency_metric = collector->report_task_queue ? transfer_task_queue_wait_latency_us_metric :
                                                                  callback_queue_wait_latency_us_metric;
            latency_metric->Report(&queue_tags, collector->queue_wait_latency_us);
        }
    }
    if (!collector->report_transfer) {
        return;
    }
    kmonitor::MetricsTags transfer_tags("operation", collector->operation);
    transfer_tags.AddTag("source_tier", collector->source_tier);
    transfer_tags.AddTag("target_tier", collector->target_tier);
    if (collector->transfer_completed) {
        transfer_qps_metric->Report(&transfer_tags, 1);
        transfer_failed_qps_metric->Report(&transfer_tags, collector->success ? 0 : 1);
        descriptors_per_transfer_metric->Report(&transfer_tags, collector->descriptors_per_transfer);
        transfer_descriptor_count_compat_metric->Report(&transfer_tags, collector->descriptors_per_transfer);
        transfer_latency_us_metric->Report(&transfer_tags, collector->latency_us);
        for (const RtpLLMCacheTransferMetricsCollector::TransferBytesEntry& entry : collector->transfer_bytes) {
            kmonitor::MetricsTags bytes_tags("operation", collector->operation);
            bytes_tags.AddTag("source_tier", collector->source_tier);
            bytes_tags.AddTag("target_tier", collector->target_tier);
            bytes_tags.AddTag("pool_name", entry.pool_name);
            bytes_tags.AddTag("group_type", entry.group_type);
            transfer_bytes_metric->Report(&bytes_tags, entry.transfer_bytes);
        }
    }
    transfer_in_flight_metric->Report(&transfer_tags, collector->in_flight);
}

bool RtpLLMCacheEvictionMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_GAUGE_MUTABLE_METRIC(evictable_candidate_count_metric, "rtp_llm_kv_cache_evictable_candidate_count");
    REGISTER_QPS_MUTABLE_METRIC(eviction_trigger_qps_metric, "rtp_llm_kv_cache_eviction_trigger_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(eviction_blocks_count_metric, "rtp_llm_kv_cache_eviction_blocks_count");
    REGISTER_QPS_MUTABLE_METRIC(eviction_blocks_qps_metric, "rtp_llm_kv_cache_eviction_blocks_qps");
    REGISTER_QPS_MUTABLE_METRIC(eviction_blocks_fail_qps_metric, "rtp_llm_kv_cache_eviction_blocks_fail_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(evicted_block_lifetime_ms_metric, "rtp_llm_kv_cache_evicted_block_lifetime_ms");
    REGISTER_GAUGE_MUTABLE_METRIC(evicted_block_idletime_ms_metric, "rtp_llm_kv_cache_evicted_block_idletime_ms");
    REGISTER_QPS_MUTABLE_METRIC(choose_victim_qps_metric, "rtp_llm_kv_cache_choose_victim_qps");
    REGISTER_QPS_MUTABLE_METRIC(choose_victim_latency_sum_us_metric, "rtp_llm_kv_cache_choose_victim_latency_sum_us");
    REGISTER_QPS_MUTABLE_METRIC(choose_victim_scanned_candidates_qps_metric,
                                "rtp_llm_kv_cache_choose_victim_scanned_candidates_qps");
    REGISTER_QPS_MUTABLE_METRIC(choose_victim_skip_qps_metric, "rtp_llm_kv_cache_choose_victim_skip_qps");
    return true;
}

void RtpLLMCacheEvictionMetrics::report(const kmonitor::MetricsTags*         tags,
                                        RtpLLMCacheEvictionMetricsCollector* collector) {
    if (collector->report_evictable) {
        kmonitor::MetricsTags evictable_tags("tier", collector->source_tier);
        evictable_tags.AddTag("group_type", collector->group_type);
        evictable_candidate_count_metric->Report(&evictable_tags, collector->evictable_candidate_count);
    }
    if (collector->report_eviction_trigger) {
        kmonitor::MetricsTags trigger_tags("trigger_type", collector->trigger_type);
        trigger_tags.AddTag("tier", collector->source_tier);
        trigger_tags.AddTag("group_type", collector->group_type);
        eviction_trigger_qps_metric->Report(&trigger_tags, collector->eviction_trigger_count);
    }
    if (collector->report_eviction_blocks) {
        kmonitor::MetricsTags required_tags("trigger_type", collector->trigger_type);
        required_tags.AddTag("block_type", "required");
        required_tags.AddTag("tier", collector->source_tier);
        required_tags.AddTag("group_type", collector->group_type);
        eviction_blocks_count_metric->Report(&required_tags, collector->eviction_required_blocks);

        kmonitor::MetricsTags scheduled_tags("trigger_type", collector->trigger_type);
        scheduled_tags.AddTag("block_type", "scheduled");
        scheduled_tags.AddTag("tier", collector->source_tier);
        scheduled_tags.AddTag("group_type", collector->group_type);
        eviction_blocks_count_metric->Report(&scheduled_tags, collector->eviction_scheduled_blocks);
    }
    if (collector->eviction_blocks != 0) {
        kmonitor::MetricsTags eviction_tags("tier", collector->source_tier);
        eviction_tags.AddTag("trigger_type", collector->trigger_type);
        eviction_tags.AddTag("group_type", collector->group_type);
        eviction_blocks_qps_metric->Report(&eviction_tags, collector->eviction_blocks);
        eviction_blocks_fail_qps_metric->Report(&eviction_tags,
                                                collector->eviction_success ? 0 : collector->eviction_blocks);
        for (size_t i = 0; i < collector->block_times_count; ++i) {
            const auto& [lifetime_ms, idletime_ms] = collector->block_times_ms[i];
            evicted_block_lifetime_ms_metric->Report(&eviction_tags, lifetime_ms);
            evicted_block_idletime_ms_metric->Report(&eviction_tags, idletime_ms);
        }
    }
}

void RtpLLMCacheEvictionMetrics::report(const kmonitor::MetricsTags*               tags,
                                        RtpLLMCacheEvictionVictimMetricsCollector* collector) {
    kmonitor::MetricsTags selection_tags = tags ? *tags : kmonitor::MetricsTags{};
    if (collector->skip_reason != nullptr) {
        selection_tags.AddTag("reason", collector->skip_reason);
        choose_victim_skip_qps_metric->Report(&selection_tags, collector->skipped);
        return;
    }
    if (collector->calls > 0) {
        evictable_candidate_count_metric->Report(&selection_tags,
                                                 static_cast<double>(collector->candidates_sum) / collector->calls);
    }
    choose_victim_latency_sum_us_metric->Report(&selection_tags, collector->latency_sum_us);
    choose_victim_scanned_candidates_qps_metric->Report(&selection_tags, collector->scanned_candidates);
    // AddTag inserts without replacing an existing key. Keep the result tag sets separate.
    auto selected_tags = selection_tags;
    selected_tags.AddTag("selected", "true");
    choose_victim_qps_metric->Report(&selected_tags, collector->selected);
    auto not_selected_tags = selection_tags;
    not_selected_tags.AddTag("selected", "false");
    choose_victim_qps_metric->Report(&not_selected_tags, collector->calls - collector->selected);
}

bool RtpLLMCacheLockMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_GAUGE_MUTABLE_METRIC(total_latency_us_metric, "rtp_llm_kv_cache_lock_total_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(wait_latency_us_metric, "rtp_llm_kv_cache_lock_wait_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(hold_latency_us_metric, "rtp_llm_kv_cache_lock_hold_latency_us");
    return true;
}

void RtpLLMCacheLockMetrics::report(const kmonitor::MetricsTags* tags, RtpLLMCacheLockMetricsCollector* collector) {
    total_latency_us_metric->Report(tags, collector->total_latency_us);
    wait_latency_us_metric->Report(tags, collector->wait_latency_us);
    hold_latency_us_metric->Report(tags, collector->hold_latency_us);
}

bool RtpLLMCacheInsertMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(insert_hard_stop_qps_metric, "rtp_llm_kv_cache_insert_hard_stop_qps");
    return true;
}

void RtpLLMCacheInsertMetrics::report(const kmonitor::MetricsTags* tags, RtpLLMCacheInsertMetricsCollector* collector) {
    kmonitor::MetricsTags hard_stop_tags = tags ? *tags : kmonitor::MetricsTags{};
    hard_stop_tags.AddTag("tier", collector->tier);
    hard_stop_tags.AddTag("operation", collector->operation);
    insert_hard_stop_qps_metric->Report(&hard_stop_tags, 1);
}

bool RtpLLMDecodePublicationMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_GAUGE_MUTABLE_METRIC(pending_bytes_metric, "rtp_llm_decode_publish_pending_charge_bytes");
    REGISTER_GAUGE_MUTABLE_METRIC(pending_jobs_metric, "rtp_llm_decode_publish_pending_jobs");
    REGISTER_GAUGE_MUTABLE_METRIC(queued_jobs_metric, "rtp_llm_decode_publish_queued_jobs");
    REGISTER_GAUGE_MUTABLE_METRIC(running_jobs_metric, "rtp_llm_decode_publish_running_jobs");
    REGISTER_GAUGE_MUTABLE_METRIC(quarantined_jobs_metric, "rtp_llm_decode_publish_quarantined_jobs");
    REGISTER_GAUGE_MUTABLE_METRIC(byte_limit_metric, "rtp_llm_decode_publish_pending_bytes_limit");
    REGISTER_GAUGE_MUTABLE_METRIC(job_limit_metric, "rtp_llm_decode_publish_pending_jobs_limit");
    REGISTER_GAUGE_MUTABLE_METRIC(oldest_age_us_metric, "rtp_llm_decode_publish_oldest_pending_age_us");
    REGISTER_QPS_MUTABLE_METRIC(outcome_qps_metric, "rtp_llm_decode_publish_outcome_qps");
    REGISTER_QPS_MUTABLE_METRIC(budget_skip_qps_metric, "rtp_llm_decode_publish_budget_skip_qps");
    REGISTER_QPS_MUTABLE_METRIC(eos_latency_bucket_qps_metric, "rtp_llm_decode_publish_eos_latency_bucket_qps");
    REGISTER_QPS_MUTABLE_METRIC(eos_latency_sum_us_qps_metric, "rtp_llm_decode_publish_eos_latency_sum_us_qps");
    return true;
}

void RtpLLMDecodePublicationMetrics::report(const kmonitor::MetricsTags*                  tags,
                                            RtpLLMDecodePublicationStateMetricsCollector* collector) {
    REPORT_MUTABLE_METRIC(pending_bytes_metric, collector->pending_bytes);
    REPORT_MUTABLE_METRIC(pending_jobs_metric, collector->pending_jobs);
    REPORT_MUTABLE_METRIC(queued_jobs_metric, collector->queued_jobs);
    REPORT_MUTABLE_METRIC(running_jobs_metric, collector->running_jobs);
    REPORT_MUTABLE_METRIC(quarantined_jobs_metric, collector->quarantined_jobs);
    REPORT_MUTABLE_METRIC(byte_limit_metric, collector->byte_limit);
    REPORT_MUTABLE_METRIC(job_limit_metric, collector->job_limit);
    REPORT_MUTABLE_METRIC(oldest_age_us_metric, collector->oldest_age_us);
}

void RtpLLMDecodePublicationMetrics::report(const kmonitor::MetricsTags*                  tags,
                                            RtpLLMDecodePublicationEventMetricsCollector* collector) {
    if (std::string_view(collector->outcome) == "budget_skipped") {
        budget_skip_qps_metric->Report(tags, 1);
        return;
    }
    kmonitor::MetricsTags outcome_tags = tags ? *tags : kmonitor::MetricsTags{};
    outcome_tags.AddTag("outcome", collector->outcome);
    outcome_qps_metric->Report(&outcome_tags, 1);
    if (!collector->eos_to_commit_us)
        return;
    const int64_t latency = *collector->eos_to_commit_us;
    // Fixed cumulative buckets support approximate quantiles; a GAUGE average
    // alone cannot supply P50/P95. +Inf is the observation denominator.
    static const int64_t bounds[] = {100,
                                     500,
                                     1000,
                                     5000,
                                     10000,
                                     20000,
                                     50000,
                                     100000,
                                     250000,
                                     500000,
                                     1000000,
                                     2000000,
                                     5000000,
                                     10000000,
                                     60000000};
    for (const auto upper : bounds) {
        kmonitor::MetricsTags bucket_tags = tags ? *tags : kmonitor::MetricsTags{};
        bucket_tags.AddTag("le_us", std::to_string(upper));
        eos_latency_bucket_qps_metric->Report(&bucket_tags, latency <= upper ? 1 : 0);
    }
    kmonitor::MetricsTags all_tags = tags ? *tags : kmonitor::MetricsTags{};
    all_tags.AddTag("le_us", "+Inf");
    eos_latency_bucket_qps_metric->Report(&all_tags, 1);
    eos_latency_sum_us_qps_metric->Report(tags, latency);
}

bool RtpLLMRemoteRestoreLatencyMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(latency_bucket_qps_metric, "rtp_llm_remote_restore_latency_bucket_qps");
    REGISTER_QPS_MUTABLE_METRIC(latency_sum_us_qps_metric, "rtp_llm_remote_restore_latency_sum_us_qps");
    return true;
}

void RtpLLMRemoteRestoreLatencyMetrics::report(const kmonitor::MetricsTags*                tags,
                                               RtpLLMRemoteRestoreLatencyMetricsCollector* collector) {
    kmonitor::MetricsTags mode_tags = tags ? *tags : kmonitor::MetricsTags{};
    mode_tags.AddTag("mode", collector->mode);
    static const int64_t bounds[] = {100,
                                     500,
                                     1000,
                                     5000,
                                     10000,
                                     20000,
                                     50000,
                                     100000,
                                     250000,
                                     500000,
                                     1000000,
                                     2000000,
                                     5000000,
                                     10000000,
                                     60000000};
    for (const auto upper : bounds) {
        auto bucket_tags = mode_tags;
        bucket_tags.AddTag("le_us", std::to_string(upper));
        latency_bucket_qps_metric->Report(&bucket_tags, collector->latency_us <= upper ? 1 : 0);
    }
    auto all_tags = mode_tags;
    all_tags.AddTag("le_us", "+Inf");
    latency_bucket_qps_metric->Report(&all_tags, 1);
    latency_sum_us_qps_metric->Report(&mode_tags, collector->latency_us);
}

bool RtpLLMRemoteCacheControlMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_GAUGE_MUTABLE_METRIC(enabled_metric, "rtp_llm_remote_cache_enabled");
    return true;
}

void RtpLLMRemoteCacheControlMetrics::report(const kmonitor::MetricsTags*              tags,
                                             RtpLLMRemoteCacheControlMetricsCollector* collector) {
    REPORT_MUTABLE_METRIC(enabled_metric, collector->enabled ? 1 : 0);
}

bool RtpLLMRemoteCacheOutcomeMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(outcome_qps_metric, "rtp_llm_remote_cache_outcome_qps");
    return true;
}

bool RtpLLMDecodeCacheTokenMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(logical_tokens_qps_metric, "rtp_llm_decode_cache_logical_tokens_qps");
    return true;
}

void RtpLLMDecodeCacheTokenMetrics::report(const kmonitor::MetricsTags*            tags,
                                           RtpLLMDecodeCacheTokenMetricsCollector* collector) {
    kmonitor::MetricsTags source_tags = tags ? *tags : kmonitor::MetricsTags{};
    source_tags.AddTag("stage", collector->stage);
    source_tags.AddTag("tier", collector->tier);
    logical_tokens_qps_metric->Report(&source_tags, collector->logical_tokens);
}

void RtpLLMRemoteCacheOutcomeMetrics::report(const kmonitor::MetricsTags*              tags,
                                             RtpLLMRemoteCacheOutcomeMetricsCollector* collector) {
    kmonitor::MetricsTags event_tags = tags ? *tags : kmonitor::MetricsTags{};
    event_tags.AddTag("stage", collector->stage);
    event_tags.AddTag("outcome", collector->outcome);
    outcome_qps_metric->Report(&event_tags, 1);
}

bool RtpLLMRemoteCacheMatchMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(remote_match_qps_metric, "rtp_llm_remote_match_qps");
    REGISTER_QPS_MUTABLE_METRIC(remote_match_fail_qps_metric, "rtp_llm_remote_match_fail_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_valid_hit_ratio_metric, "rtp_llm_remote_valid_hit_ratio");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_match_reuse_block_num_metric, "rtp_llm_remote_match_reuse_block_num");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_match_time_us_metric, "rtp_llm_remote_match_time_us");
    return true;
}

void RtpLLMRemoteCacheMatchMetrics::report(const kmonitor::MetricsTags*            tags,
                                           RtpLLMRemoteCacheMatchMetricsCollector* collector) {
    REPORT_QPS(remote_match_qps);
    REPORT_QPS(remote_match_fail_qps);
    if (collector->remote_valid_hit_ratio > 0) {
        REPORT_MUTABLE_METRIC(remote_valid_hit_ratio_metric, collector->remote_valid_hit_ratio);
    }
    REPORT_MUTABLE_METRIC(remote_match_reuse_block_num_metric, collector->remote_match_reuse_block_num);
    REPORT_MUTABLE_METRIC(remote_match_time_us_metric, collector->remote_match_time_us);
}

bool RtpLLMRemoteCacheReadMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(remote_read_qps_metric, "rtp_llm_remote_read_qps");
    REGISTER_QPS_MUTABLE_METRIC(remote_read_fail_qps_metric, "rtp_llm_remote_read_fail_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_read_task_cost_time_us_metric, "rtp_llm_remote_read_task_cost_time_us");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_read_token_num_metric, "rtp_llm_remote_read_token_num");
    return true;
}

void RtpLLMRemoteCacheReadMetrics::report(const kmonitor::MetricsTags*           tags,
                                          RtpLLMRemoteCacheReadMetricsCollector* collector) {
    REPORT_QPS(remote_read_qps);
    REPORT_QPS(remote_read_fail_qps);
    REPORT_MUTABLE_METRIC(remote_read_task_cost_time_us_metric, collector->remote_read_task_cost_time_us);
    REPORT_MUTABLE_METRIC(remote_read_token_num_metric, collector->remote_read_token_num);
}

bool RtpLLMRemoteCacheWriteMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(remote_write_qps_metric, "rtp_llm_remote_write_qps");
    REGISTER_QPS_MUTABLE_METRIC(remote_write_fail_qps_metric, "rtp_llm_remote_write_fail_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_write_cache_block_num_metric, "rtp_llm_remote_write_cache_block_num");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_write_task_cost_time_us_metric, "rtp_llm_remote_write_task_cost_time_us");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_get_write_location_time_us_metric,
                                  "rtp_llm_remote_get_write_location_time_us");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_write_broadcast_time_us_metric, "rtp_llm_remote_write_broadcast_time_us");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_finish_write_time_us_metric, "rtp_llm_remote_finish_write_time_us");
    return true;
}

void RtpLLMRemoteCacheWriteMetrics::report(const kmonitor::MetricsTags*            tags,
                                           RtpLLMRemoteCacheWriteMetricsCollector* collector) {
    REPORT_QPS(remote_write_qps);
    REPORT_QPS(remote_write_fail_qps);
    REPORT_MUTABLE_METRIC(remote_write_cache_block_num_metric, collector->remote_write_cache_block_num);
    REPORT_MUTABLE_METRIC(remote_write_task_cost_time_us_metric, collector->remote_write_task_cost_time_us);
    REPORT_MUTABLE_METRIC(remote_get_write_location_time_us_metric, collector->remote_get_write_location_time_us);
    REPORT_MUTABLE_METRIC(remote_write_broadcast_time_us_metric, collector->remote_write_broadcast_time_us);
    REPORT_MUTABLE_METRIC(remote_finish_write_time_us_metric, collector->remote_finish_write_time_us);
}

bool RtpLLMRemoteCachePayloadMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(completed_payload_bytes_qps_metric, "rtp_llm_remote_completed_payload_bytes_qps");
    REGISTER_QPS_MUTABLE_METRIC(completion_unknown_qps_metric, "rtp_llm_remote_payload_completion_unknown_qps");
    return true;
}

void RtpLLMRemoteCachePayloadMetrics::report(const kmonitor::MetricsTags*              tags,
                                             RtpLLMRemoteCachePayloadMetricsCollector* collector) {
    REPORT_MUTABLE_METRIC(completed_payload_bytes_qps_metric, collector->completed_payload_bytes);
    if (collector->completion_unknown)
        completion_unknown_qps_metric->Report(tags, 1);
}

bool RtpLLMRemoteCacheSDKMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(remote_sdk_fail_qps_metric, "rtp_llm_remote_sdk_fail_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_sdk_block_num_metric, "rtp_llm_remote_sdk_block_num");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_sdk_cost_time_us_metric, "rtp_llm_remote_sdk_cost_time_us");
    return true;
}

void RtpLLMRemoteCacheSDKMetrics::report(const kmonitor::MetricsTags*          tags,
                                         RtpLLMRemoteCacheSDKMetricsCollector* collector) {
    REPORT_QPS(remote_sdk_fail_qps);
    if (collector->report_details) {
        REPORT_MUTABLE_METRIC(remote_sdk_block_num_metric, collector->remote_sdk_block_num);
        REPORT_MUTABLE_METRIC(remote_sdk_cost_time_us_metric, collector->remote_sdk_cost_time_us);
    }
}

bool RtpLLMRemoteCacheQuarantineMetrics::init(kmonitor::MetricsGroupManager* manager) {
    // Stocks are updated only on transitions; STATUS retains them across collection periods.
    REGISTER_STATUS_MUTABLE_METRIC(quarantined_lease_count_metric, "rtp_llm_remote_cache_quarantined_lease_count");
    REGISTER_STATUS_MUTABLE_METRIC(quarantined_block_count_metric, "rtp_llm_remote_cache_quarantined_block_count");
    REGISTER_STATUS_MUTABLE_METRIC(quarantined_block_ratio_metric, "rtp_llm_remote_cache_quarantined_block_ratio");
    REGISTER_QPS_MUTABLE_METRIC(quarantine_qps_metric, "rtp_llm_remote_cache_quarantine_qps");
    REGISTER_QPS_MUTABLE_METRIC(quarantine_block_qps_metric, "rtp_llm_remote_cache_quarantine_block_qps");
    return true;
}

void RtpLLMRemoteCacheQuarantineMetrics::report(const kmonitor::MetricsTags*                 tags,
                                                RtpLLMRemoteCacheQuarantineMetricsCollector* collector) {
    REPORT_MUTABLE_METRIC(quarantined_lease_count_metric, collector->quarantined_lease_count);
    REPORT_MUTABLE_METRIC(quarantined_block_count_metric, collector->quarantined_block_count);
    REPORT_MUTABLE_METRIC(quarantined_block_ratio_metric, collector->quarantined_block_ratio);
}

void RtpLLMRemoteCacheQuarantineMetrics::report(const kmonitor::MetricsTags*                      tags,
                                                RtpLLMRemoteCacheQuarantineEventMetricsCollector* collector) {
    kmonitor::MetricsTags event_tags = tags ? *tags : kmonitor::MetricsTags{};
    event_tags.AddTag("op", collector->op);
    event_tags.AddTag("reason", collector->reason);
    quarantine_qps_metric->Report(&event_tags, 1);
    quarantine_block_qps_metric->Report(&event_tags, collector->block_count);
}

bool RtpLLMCacheReuseMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_GAUGE_MUTABLE_METRIC(device_input_length_metric, "rtp_llm_device_input_length");
    REGISTER_GAUGE_MUTABLE_METRIC(kv_cache_reuse_length_metric, "rtp_llm_kv_cache_reuse_length");
    REGISTER_GAUGE_MUTABLE_METRIC(stream_cache_device_reuse_length_metric, "rtp_llm_stream_cache_device_reuse_length");
    REGISTER_GAUGE_MUTABLE_METRIC(stream_cache_memory_reuse_length_metric, "rtp_llm_stream_cache_memory_reuse_length");
    REGISTER_GAUGE_MUTABLE_METRIC(stream_cache_disk_reuse_length_metric, "rtp_llm_stream_cache_disk_reuse_length");
    REGISTER_GAUGE_MUTABLE_METRIC(stream_cache_remote_reuse_length_metric, "rtp_llm_stream_cache_remote_reuse_length");
    REGISTER_GAUGE_MUTABLE_METRIC(reuse_block_first_hit_idletime_ms_metric,
                                  "rtp_llm_kv_cache_reuse_block_first_hit_idletime_ms");
    REGISTER_GAUGE_MUTABLE_METRIC(reuse_block_hit_idletime_ms_metric, "rtp_llm_kv_cache_reuse_block_hit_idletime_ms");
    REGISTER_GAUGE_MUTABLE_METRIC(match_cost_time_us_metric, "rtp_llm_match_cost_time_us");
    REGISTER_QPS_MUTABLE_METRIC(load_qps_metric, "rtp_llm_kv_cache_load_qps");
    REGISTER_QPS_MUTABLE_METRIC(load_fail_qps_metric, "rtp_llm_kv_cache_load_fail_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(load_prepare_latency_us_metric, "rtp_llm_kv_cache_load_prepare_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(load_wait_latency_us_metric, "rtp_llm_kv_cache_load_wait_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(match_to_ready_latency_us_metric, "rtp_llm_kv_cache_match_to_ready_latency_us");
    REGISTER_QPS_MUTABLE_METRIC(load_joined_request_qps_metric, "rtp_llm_kv_cache_load_joined_request_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(load_join_dependency_count_metric, "rtp_llm_kv_cache_load_join_dependency_count");
    REGISTER_GAUGE_MUTABLE_METRIC(load_join_wait_latency_us_metric, "rtp_llm_kv_cache_load_join_wait_latency_us");
    return true;
}

void RtpLLMCacheReuseMetrics::report(const kmonitor::MetricsTags* tags, RtpLLMCacheReuseMetricsCollector* collector) {
    if (collector->report_reuse_metrics) {
        REPORT_MUTABLE_METRIC(device_input_length_metric, collector->device_input_length);
        REPORT_MUTABLE_METRIC(kv_cache_reuse_length_metric, collector->kv_cache_reuse_length);
        REPORT_MUTABLE_METRIC(stream_cache_device_reuse_length_metric, collector->stream_cache_device_reuse_length);
        REPORT_MUTABLE_METRIC(stream_cache_memory_reuse_length_metric, collector->stream_cache_memory_reuse_length);
        REPORT_MUTABLE_METRIC(stream_cache_disk_reuse_length_metric, collector->stream_cache_disk_reuse_length);
        REPORT_MUTABLE_METRIC(stream_cache_remote_reuse_length_metric, collector->stream_cache_remote_reuse_length);
        if (collector->report_match_cost_time) {
            REPORT_MUTABLE_METRIC(match_cost_time_us_metric, collector->match_cost_time_us);
        }
    }
    if (collector->report_reuse_time_metrics) {
        if (collector->reuse_block_first_hit_idletime_ms.has_value()) {
            REPORT_MUTABLE_METRIC(reuse_block_first_hit_idletime_ms_metric,
                                  *collector->reuse_block_first_hit_idletime_ms);
        }
        REPORT_MUTABLE_METRIC(reuse_block_hit_idletime_ms_metric, collector->reuse_block_hit_idletime_ms);
    }
    if (collector->report_load_metrics) {
        load_qps_metric->Report(tags, 1);
        load_fail_qps_metric->Report(tags, collector->load_success ? 0 : 1);
        REPORT_MUTABLE_METRIC(load_prepare_latency_us_metric, collector->load_prepare_latency_us);
        if (collector->report_load_wait_latency) {
            REPORT_MUTABLE_METRIC(load_wait_latency_us_metric, collector->load_wait_latency_us);
        }
    }
    if (collector->report_load_join) {
        load_joined_request_qps_metric->Report(tags, 1);
        load_join_dependency_count_metric->Report(tags, collector->join_dependency_count);
    }
    if (collector->report_load_join_wait) {
        load_join_wait_latency_us_metric->Report(tags, collector->join_wait_latency_us);
    }
    if (collector->report_match_to_ready_latency) {
        kmonitor::MetricsTags match_to_ready_tags = tags ? kmonitor::MetricsTags(*tags) : kmonitor::MetricsTags();
        match_to_ready_tags.AddTag("load_attempted", collector->load_attempted ? "true" : "false");
        match_to_ready_latency_us_metric->Report(&match_to_ready_tags, collector->match_to_ready_latency_us);
    }
}

bool RtpLLmEplbMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_GAUGE_MUTABLE_METRIC(step_latency_us_metric, "rtp_llm_eplb_step_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(moe_lb_metric, "rtp_llm_moe_lb");
    return true;
}

void RtpLLmEplbMetrics::report(const kmonitor::MetricsTags* tags, RtpLLmEplbMetricsCollector* collector) {
    if (collector->step_latency_us >= 0) {
        REPORT_MUTABLE_METRIC(step_latency_us_metric, collector->step_latency_us);
    }
    if (collector->moe_lb >= 0) {
        REPORT_MUTABLE_METRIC(moe_lb_metric, collector->moe_lb);
    }
}

bool RtpLLMCacheStoreMetrics::init(kmonitor::MetricsGroupManager* manager) {
    REGISTER_QPS_MUTABLE_METRIC(load_client_qps_metric, "rtp_llm.cache_store.load.client.qps");
    REGISTER_QPS_MUTABLE_METRIC(load_client_error_qps_metric, "rtp_llm.cache_store.load.client.error_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(load_client_block_count_metric, "rtp_llm.cache_store.load.client.block_count");
    REGISTER_GAUGE_MUTABLE_METRIC(load_client_total_block_size_metric,
                                  "rtp_llm.cache_store.load.client.total_block_size");
    REGISTER_GAUGE_MUTABLE_METRIC(load_client_latency_us_metric, "rtp_llm.cache_store.load.client.latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(load_client_wait_task_run_latency_us_metric,
                                  "rtp_llm.cache_store.load.client.wait_task_run_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(load_client_prepare_call_latency_us_metric,
                                  "rtp_llm.cache_store.load.client.prepare_call_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(load_client_server_call_latency_us_metric,
                                  "rtp_llm.cache_store.load.client.server_call_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(load_client_response_send_cost_us_metric,
                                  "rtp_llm.cache_store.load.client.response_send_cost_us");

    REGISTER_QPS_MUTABLE_METRIC(load_server_qps_metric, "rtp_llm.cache_store.load.server.qps");
    REGISTER_QPS_MUTABLE_METRIC(load_server_error_qps_metric, "rtp_llm.cache_store.load.server.error_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(load_server_block_count_metric, "rtp_llm.cache_store.load.server.block_count");
    REGISTER_GAUGE_MUTABLE_METRIC(load_server_total_block_size_metric,
                                  "rtp_llm.cache_store.load.server.total_block_size");
    REGISTER_GAUGE_MUTABLE_METRIC(load_server_latency_us_metric, "rtp_llm.cache_store.load.server.latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(load_server_request_send_cost_us_metric,
                                  "rtp_llm.cache_store.load.server.request_send_cost_us");
    REGISTER_GAUGE_MUTABLE_METRIC(load_server_first_block_ready_latency_us_metric,
                                  "rtp_llm.cache_store.load.server.first_block_ready_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(load_server_all_block_ready_latency_us_metric,
                                  "rtp_llm.cache_store.load.server.all_block_ready_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(load_server_transfer_gap_latency_us_metric,
                                  "rtp_llm.cache_store.load.server.transfer_gap_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(load_server_write_block_count_metric,
                                  "rtp_llm.cache_store.load.server.write.block_count");
    REGISTER_GAUGE_MUTABLE_METRIC(load_server_write_total_block_size,
                                  "rtp_llm.cache_store.load.server.write.total_block_size");
    REGISTER_GAUGE_MUTABLE_METRIC(load_server_write_latency_us_metric,
                                  "rtp_llm.cache_store.load.server.write.latency_us");

    REGISTER_QPS_MUTABLE_METRIC(store_qps_metric, "rtp_llm.cache_store.store.qps");
    REGISTER_QPS_MUTABLE_METRIC(store_error_qps_metric, "rtp_llm.cache_store.store.error_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(store_block_count_metric, "rtp_llm.cache_store.store.block_count");
    REGISTER_GAUGE_MUTABLE_METRIC(store_total_block_size_metric, "rtp_llm.cache_store.store.total_block_size");
    REGISTER_GAUGE_MUTABLE_METRIC(store_latency_us_metric, "rtp_llm.cache_store.store.latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(store_wait_task_run_latency_us_metric,
                                  "rtp_llm.cache_store.store.wait_task_run_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(store_wait_event_sync_latency_us_metric,
                                  "rtp_llm.cache_store.store.wait_event_sync_latency_us");

    REGISTER_QPS_MUTABLE_METRIC(remote_store_qps_metric, "rtp_llm.cache_store.remote_store.qps");
    REGISTER_QPS_MUTABLE_METRIC(remote_store_error_qps_metric, "rtp_llm.cache_store.remote_store.error_qps");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_store_block_count_metric, "rtp_llm.cache_store.remote_store.block_count");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_store_total_block_size_metric,
                                  "rtp_llm.cache_store.remote_store.total_block_size");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_store_latency_us_metric, "rtp_llm.cache_store.remote_store.latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_store_first_block_ready_latency_us_metric,
                                  "rtp_llm.cache_store.remote_store.first_block_ready_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_store_all_block_ready_latency_us_metric,
                                  "rtp_llm.cache_store.remote_store.all_block_ready_latency_us");
    REGISTER_GAUGE_MUTABLE_METRIC(remote_store_transfer_gap_latency_us_metric,
                                  "rtp_llm.cache_store.remote_store.transfer_gap_latency_us");

    REGISTER_GAUGE_MUTABLE_METRIC(transfer_qps_metric, "rtp_llm.cache_store.transfer.qps");
    REGISTER_GAUGE_MUTABLE_METRIC(transfer_block_count_metric, "rtp_llm.cache_store.transfer.block_count");
    REGISTER_GAUGE_MUTABLE_METRIC(transfer_total_block_size_metric, "rtp_llm.cache_store.transfer.total_block_size");
    REGISTER_GAUGE_MUTABLE_METRIC(transfer_latency_us_metric, "rtp_llm.cache_store.transfer.latency_us");

    return true;
}

#define REPORT_NON_ZERO_MUTABLE_METRIC(metric_name, value)                                                             \
    if (value > 0) {                                                                                                   \
        REPORT_MUTABLE_METRIC(metric_name, value);                                                                     \
    }

void RtpLLMCacheStoreMetrics::report(const kmonitor::MetricsTags*                tags,
                                     RtpLLMCacheStoreLoadClientMetricsCollector* collector) {
    REPORT_MUTABLE_QPS(load_client_qps_metric);
    if (!collector->success) {
        REPORT_MUTABLE_QPS(load_client_error_qps_metric);
    }
    REPORT_NON_ZERO_MUTABLE_METRIC(load_client_block_count_metric, collector->block_count);
    REPORT_NON_ZERO_MUTABLE_METRIC(load_client_total_block_size_metric, collector->total_block_size);
    REPORT_NON_ZERO_MUTABLE_METRIC(load_client_latency_us_metric, collector->latency_us);
    REPORT_NON_ZERO_MUTABLE_METRIC(load_client_wait_task_run_latency_us_metric, collector->wait_task_run_latency_us);
    REPORT_NON_ZERO_MUTABLE_METRIC(load_client_prepare_call_latency_us_metric, collector->prepare_call_latency_us);
    REPORT_NON_ZERO_MUTABLE_METRIC(load_client_server_call_latency_us_metric, collector->server_call_latency_us);
    REPORT_NON_ZERO_MUTABLE_METRIC(load_client_response_send_cost_us_metric, collector->response_send_cost_us);
}

void RtpLLMCacheStoreMetrics::report(const kmonitor::MetricsTags*                tags,
                                     RtpLLMCacheStoreLoadServerMetricsCollector* collector) {
    REPORT_MUTABLE_QPS(load_server_qps_metric);
    if (!collector->success) {
        REPORT_MUTABLE_QPS(load_server_error_qps_metric);
    }
    REPORT_NON_ZERO_MUTABLE_METRIC(load_server_block_count_metric, collector->block_count);
    REPORT_NON_ZERO_MUTABLE_METRIC(load_server_total_block_size_metric, collector->total_block_size);
    REPORT_NON_ZERO_MUTABLE_METRIC(load_server_latency_us_metric, collector->latency_us);
    REPORT_NON_ZERO_MUTABLE_METRIC(load_server_request_send_cost_us_metric, collector->request_send_cost_us);
    REPORT_NON_ZERO_MUTABLE_METRIC(load_server_all_block_ready_latency_us_metric,
                                   collector->all_block_ready_latency_us);
    REPORT_NON_ZERO_MUTABLE_METRIC(load_server_transfer_gap_latency_us_metric, collector->transfer_gap_latency_us);
    for (int i = 0; i < collector->write_block_count.size(); ++i) {
        REPORT_NON_ZERO_MUTABLE_METRIC(load_server_write_block_count_metric, collector->write_block_count[i]);
        REPORT_NON_ZERO_MUTABLE_METRIC(load_server_write_total_block_size, collector->write_total_block_size[i]);
        REPORT_NON_ZERO_MUTABLE_METRIC(load_server_write_latency_us_metric, collector->write_latency_us[i]);
    }
}

void RtpLLMCacheStoreMetrics::report(const kmonitor::MetricsTags*           tags,
                                     RtpLLMCacheStoreStoreMetricsCollector* collector) {
    REPORT_MUTABLE_QPS(store_qps_metric);
    if (!collector->success) {
        REPORT_MUTABLE_QPS(store_error_qps_metric);
    }
    REPORT_NON_ZERO_MUTABLE_METRIC(store_block_count_metric, collector->block_count);
    REPORT_NON_ZERO_MUTABLE_METRIC(store_total_block_size_metric, collector->total_block_size);
    REPORT_NON_ZERO_MUTABLE_METRIC(store_latency_us_metric, collector->latency_us);
    REPORT_NON_ZERO_MUTABLE_METRIC(store_wait_task_run_latency_us_metric, collector->wait_task_run_latency_us);
    REPORT_NON_ZERO_MUTABLE_METRIC(store_wait_event_sync_latency_us_metric, collector->wait_event_sync_latency_us);
}

void RtpLLMCacheStoreMetrics::report(const kmonitor::MetricsTags*                 tags,
                                     RtpLLMCacheStoreRemoteStoreMetricsCollector* collector) {
    REPORT_MUTABLE_QPS(remote_store_qps_metric);
    if (!collector->success) {
        REPORT_MUTABLE_QPS(remote_store_error_qps_metric);
    }
    REPORT_NON_ZERO_MUTABLE_METRIC(remote_store_block_count_metric, collector->block_count);
    REPORT_NON_ZERO_MUTABLE_METRIC(remote_store_total_block_size_metric, collector->total_block_size);
    REPORT_NON_ZERO_MUTABLE_METRIC(remote_store_latency_us_metric, collector->latency_us);
    REPORT_NON_ZERO_MUTABLE_METRIC(remote_store_first_block_ready_latency_us_metric,
                                   collector->first_block_ready_latency_us);
    REPORT_NON_ZERO_MUTABLE_METRIC(remote_store_all_block_ready_latency_us_metric,
                                   collector->all_block_ready_latency_us);
    REPORT_NON_ZERO_MUTABLE_METRIC(remote_store_transfer_gap_latency_us_metric, collector->transfer_gap_latency_us);
}

void RtpLLMCacheStoreMetrics::report(const kmonitor::MetricsTags*              tags,
                                     RtpLLMCacheStoreTransferMetricsCollector* collector) {
    REPORT_MUTABLE_QPS(transfer_qps_metric);
    REPORT_NON_ZERO_MUTABLE_METRIC(transfer_block_count_metric, collector->block_count);
    REPORT_NON_ZERO_MUTABLE_METRIC(transfer_total_block_size_metric, collector->total_block_size);
    REPORT_NON_ZERO_MUTABLE_METRIC(transfer_latency_us_metric, collector->latency_us);
}

#undef REPORT_NON_ZERO_MUTABLE_METRIC
#undef REPORT_QPS
#undef REPORT_GAUGE

namespace {
// The process owner stops the factory only after all backends/reporters drain.
// Backends share it; no backend owns global factory shutdown.
std::mutex kmonitor_factory_mutex;

bool initKmonitorFactoryLocked(bool with_builtin_metrics) {
    if (kmonitor::KMonitorFactory::GetConfig()->inited()) {
        // Init overwrites the global config, including tags/sinks. Reuse an
        // already configured factory, even if it has not been started yet.
        if (with_builtin_metrics && !kmonitor::KMonitorFactory::GetKMonitorMap()->count("buildinmetric")) {
            KmonParam param;
            param.init();
            kmonitor::KMonitorFactory::registerBuildInMetrics(nullptr, param.kmonitorMetricsPrefix);
        }
        if (!kmonitor::KMonitorFactory::IsStarted()) {
            kmonitor::KMonitorFactory::Start();
        }
        return kmonitor::KMonitorFactory::IsStarted();
    }
    KmonParam param;
    param.init();
    if (!param.kmonitorMetricsReporterCacheLimit.empty()) {
        size_t limit = 0;
        if (autil::StringUtil::fromString<size_t>(param.kmonitorMetricsReporterCacheLimit, limit) || limit > 0) {
            kmonitor::MetricsReporter::setMetricsReporterCacheLimit(limit);
            RTP_LLM_LOG_INFO("set metrics reporter cache limit [%lu].", limit);
        }
    }

    if (param.kmonitorNormalSamplePeriod > 0) {
        RTP_LLM_LOG_INFO("set kmonitor normal sample period [%d] seconds.", param.kmonitorNormalSamplePeriod);
        kmonitor::MetricLevelConfig config;
        config.period[kmonitor::FATAL] = (unsigned int)param.kmonitorNormalSamplePeriod;
        kmonitor::MetricLevelManager::SetGlobalLevelConfig(config);
    }

    kmonitor::MetricsConfig metricsConfig;
    metricsConfig.set_tenant_name(param.kmonitorTenant);
    metricsConfig.set_service_name(param.kmonitorServiceName);
    std::string sink_address = param.kmonitorSinkAddress;
    if (!param.kmonitorPort.empty()) {
        sink_address += ":" + param.kmonitorPort;
    }
    metricsConfig.set_sink_address(sink_address.c_str());
    metricsConfig.set_enable_log_file_sink(param.kmonitorEnableLogFileSink);
    // metricsConfig.set_enable_prometheus_sink(param.kmonitorEnablePrometheusSink);
    metricsConfig.set_manually_mode(param.kmonitorManuallyMode);
    metricsConfig.set_inited(true);
    metricsConfig.AddGlobalTag("hippo_slave_ip", param.hippoSlaveIp);
    for (auto& pair : param.kmonitorTags) {
        metricsConfig.AddGlobalTag(pair.first, pair.second);
    }
    setHippoTags(metricsConfig);
    if (!kmonitor::KMonitorFactory::Init(metricsConfig)) {
        RTP_LLM_LOG_ERROR("init kmonitor factory failed with");
        return false;
    }

    if (with_builtin_metrics) {
        kmonitor::KMonitorFactory::registerBuildInMetrics(nullptr, param.kmonitorMetricsPrefix);
        RTP_LLM_LOG_INFO("KMonitorFactory::registerBuildInMetrics() finished");
    }

    kmonitor::KMonitorFactory::Start();
    RTP_LLM_LOG_INFO("KMonitorFactory::Start() finished");
    return kmonitor::KMonitorFactory::IsStarted();
}
}  // namespace

bool initKmonitorFactory() {
    std::lock_guard<std::mutex> lock(kmonitor_factory_mutex);
    return initKmonitorFactoryLocked(/*with_builtin_metrics=*/true);
}

kmonitor::MetricsReporterPtr
remoteCachePayloadReporter(bool enabled, int64_t tp_rank, const kmonitor::MetricsReporterPtr& existing_reporter) {
    // In particular, GetConfig/GetWorker instantiate a factory: do not call
    // them (or construct tags/reporters) when the feature is disabled.
    if (!enabled) {
        return nullptr;
    }
    if (existing_reporter) {
        return existing_reporter;
    }
    if (tp_rank <= 0) {
        return nullptr;
    }
    try {
        std::lock_guard<std::mutex> lock(kmonitor_factory_mutex);
        if (!initKmonitorFactoryLocked(/*with_builtin_metrics=*/false)) {
            RTP_LLM_LOG_WARNING("KVCM payload metrics factory unavailable, tp_rank=%ld", tp_rank);
            return nullptr;
        }
        // This reporter is captured only by the SDK observer. Never put it in
        // EngineInitParams or enable unrelated per-rank metrics/samplers.
        return std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    } catch (const std::exception& error) {
        RTP_LLM_LOG_WARNING("KVCM payload metrics unavailable, tp_rank=%ld: %s", tp_rank, error.what());
        return nullptr;
    }
}

void stopKmonitorFactory() {
    std::lock_guard<std::mutex> lock(kmonitor_factory_mutex);
    kmonitor::KMonitorFactory::Shutdown();
}

void setHippoTags(kmonitor::MetricsConfig& config) {
    if (std::getenv("HIPPO_ROLE")) {
        auto host_ip = autil::EnvUtil::getEnv("HIPPO_SLAVE_IP", "");
        config.AddGlobalTag("host_ip", host_ip);
        config.AddGlobalTag("container_ip", autil::EnvUtil::getEnv("RequestedIP", host_ip));
        config.AddGlobalTag("hippo_role", autil::EnvUtil::getEnv("HIPPO_ROLE", ""));
        config.AddGlobalTag("hippo_app", autil::EnvUtil::getEnv("HIPPO_APP", ""));
        config.AddGlobalTag("hippo_group", autil::EnvUtil::getEnv("HIPPO_SERVICE_NAME", ""));
    }
}

}  // namespace rtp_llm
