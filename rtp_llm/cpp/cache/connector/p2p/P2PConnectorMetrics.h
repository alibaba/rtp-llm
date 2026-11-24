#pragma once

#include <limits>

#include "kmonitor/client/MetricsReporter.h"
#include "rtp_llm/cpp/metrics/ServiceStatus.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include <atomic>

namespace rtp_llm {

class WriteSchedulerMetricsCollector {
public:
    bool        prefill{false};
    bool        submitted{false};
    bool        no_transfer{false};
    const char* skip_reason{nullptr};
    ErrorInfo   error;
    int64_t     total_cost_time_us{0};
    int64_t     hold_time_us{0};
    int64_t     planned_bytes{0};
    int64_t     committed_token_count{-1};
    int64_t     drain_time_us{-1};
};

class WritebackStatusMetricsCollector {
public:
    bool    prefill{false};
    int64_t inflight_context_count{0};
    int64_t oldest_inflight_ms{0};
    int64_t retained_context_count{0};
    int64_t retained_kv_bytes{0};
    double  retained_kv_percent{0};
    int64_t oldest_kv_hold_ms{0};
};

class WritebackStageMetricsCollector {
public:
    bool        prefill{false};
    const char* stage{nullptr};
    ErrorInfo   error;
    int64_t     cost_time_us{0};
    int64_t     transferred_bytes{-1};
};

/// @brief P2P connector 的指标采集器，与 P2PConnectorMetrics 一一对应。
///
/// 与 RtpLLMMetrics 中的各 collector 一致，本结构体是纯数据载体：一次 report 只填写
/// 一个使用场景的字段，其余字段保持哨兵默认值（时间类为 -1），report() 依据各场景的
/// 触发字段判断该场景是否需要上报指标与 QPS。
/// 字段名与指标名对齐，便于按指标反查上报点。
class P2PConnectorMetricsCollector final {
public:
    P2PConnectorMetricsCollector()  = default;
    ~P2PConnectorMetricsCollector() = default;

public:
    // ---- decode schedule：每次 asyncRead 一份采样，终态且 lease 释放后上报一次 ----
    std::atomic<bool>    decode_schedule_success{true};
    int64_t              decode_schedule_start_time_us = 0;
    std::atomic<int64_t> decode_schedule_server_call_cost_time_us{-1};
    // Cross-machine wall-clock deltas can be negative, including -1 us.
    static constexpr int64_t kMissingHandoffDelta = std::numeric_limits<int64_t>::min();
    std::atomic<int64_t> prefill_first_token_to_decode_receive_us{kMissingHandoffDelta};
    std::atomic<int64_t> prefill_first_token_to_decode_kv_complete_us{kMissingHandoffDelta};
    int64_t decode_handoff_ready_to_second_token_output_us = kMissingHandoffDelta;
    int64_t decode_handoff_ready_to_running_us = kMissingHandoffDelta;
    int64_t decode_first_to_second_token_output_us = kMissingHandoffDelta;
    std::atomic<int64_t> decode_schedule_tp_sync_cost_time_us{-1};
    std::atomic<int64_t> decode_schedule_total_cost_time_us{-1};
    std::atomic<int64_t> decode_schedule_plan_cost_time_us{-1};
    std::atomic<int64_t> decode_schedule_kickoff_queue_time_us{-1};
    std::atomic<int64_t> decode_schedule_server_submit_time_us{-1};
    std::atomic<int64_t> decode_schedule_broadcast_submit_time_us{-1};
    std::atomic<int64_t> decode_schedule_lease_query_time_us{-1};
    std::atomic<int64_t> decode_schedule_lease_hold_time_us{-1};

    // ---- decode worker：请求级采样与单 recv task 采样 ----
    bool    decode_worker_success                  = true;
    int64_t decode_worker_total_block_count        = 0;
    int64_t decode_worker_first_layer_wait_time_us = -1;
    int64_t decode_worker_total_cost_time_us       = -1;
    int64_t decode_worker_prepare_time_us          = -1;
    int64_t decode_worker_recv_wait_time_us        = -1;
    int64_t decode_worker_recv_task_time_us        = -1;

    // ---- decode scheduler status：checker 周期采样 ----
    int64_t decode_scheduler_check_once_cost_time_us = -1;
    int64_t decode_scheduler_inflight_context_count  = -1;
    int64_t decode_scheduler_retained_kv_bytes       = -1;
    double  decode_scheduler_retained_kv_percent     = -1;
    int64_t decode_scheduler_retained_context_count  = -1;
    int64_t decode_scheduler_oldest_kv_hold_ms       = -1;
    bool    decode_scheduler_forced_kv_release      = false;

    // ---- stream store：资源数量周期采样与单次等待采样 ----
    int64_t stream_store_stream_count        = -1;
    bool    stream_store_timeout             = false;
    bool    stream_store_cancelled           = false;
    int64_t stream_store_stream_wait_time_us = -1;

    // ---- prefill scheduler：sendKVCache / registerResource / processRead 采样 ----
    bool    prefill_scheduler_success                   = true;
    int64_t prefill_scheduler_total_cost_time_us        = -1;
    int64_t prefill_scheduler_plan_cost_time_us         = -1;
    int64_t prefill_scheduler_broadcast_submit_time_us  = -1;
    int64_t prefill_scheduler_broadcast_wait_time_us    = -1;
    int64_t prefill_scheduler_process_read_time_us      = -1;
    int64_t prefill_scheduler_resource_register_time_us = -1;
    int64_t prefill_scheduler_check_plan_time_us        = -1;
    int64_t prefill_scheduler_resource_wait_time_us     = -1;
    int64_t prefill_scheduler_side_channel_wait_time_us = -1;
    int64_t prefill_scheduler_side_channel_fill_time_us = -1;

    // ---- prefill worker store：单个 store 等待上下文采样 ----
    bool    prefill_worker_store_success                 = true;
    int64_t prefill_worker_store_start_time_us           = -1;
    int64_t prefill_worker_store_total_block_count       = 0;
    int64_t prefill_worker_store_store_wait_done_time_us = 0;

    // ---- prefill worker status：checker 周期采样 ----
    int64_t prefill_worker_wait_store_event_count = -1;
    int64_t prefill_worker_task_count             = -1;
    int64_t prefill_worker_computed_request_count = -1;

    // ---- prefill worker write：请求级采样与单 (layer, tag, route) 采样 ----
    bool    prefill_worker_write_success                  = true;
    int64_t prefill_worker_write_first_layer_wait_time_us = -1;
    int64_t prefill_worker_write_last_layer_wait_time_us  = -1;
    int64_t prefill_worker_write_total_cost_time_us       = -1;
    int64_t prefill_worker_write_add_buffer_time_us       = -1;
    int64_t prefill_worker_write_dispatch_time_us         = -1;
    int64_t prefill_worker_write_callback_wait_time_us    = -1;
    int64_t prefill_worker_write_sender_queue_time_us     = -1;
    int64_t prefill_worker_write_send_submit_time_us      = -1;
    int64_t prefill_worker_write_send_complete_time_us    = -1;
};

/// @brief P2P connector 指标上报，聚合 Decode/Prefill 两侧的调度和传输指标
class P2PConnectorMetrics: public kmonitor::MetricsGroup {
public:
    P2PConnectorMetrics()  = default;
    ~P2PConnectorMetrics() = default;

public:
    bool init(kmonitor::MetricsGroupManager* manager) override;
    void report(const kmonitor::MetricsTags* tags, P2PConnectorMetricsCollector* collector);
    void report(const kmonitor::MetricsTags* tags, WriteSchedulerMetricsCollector* collector);
    void report(const kmonitor::MetricsTags* tags, WritebackStatusMetricsCollector* collector);
    void report(const kmonitor::MetricsTags* tags, WritebackStageMetricsCollector* collector);

private:
    kmonitor::MutableMetric* writeback_success_qps_metric            = nullptr;
    kmonitor::MutableMetric* writeback_rejected_qps_metric           = nullptr;
    kmonitor::MutableMetric* writeback_skipped_qps_metric            = nullptr;
    kmonitor::MutableMetric* writeback_failed_qps_metric             = nullptr;
    kmonitor::MutableMetric* writeback_no_transfer_qps_metric        = nullptr;
    kmonitor::MutableMetric* writeback_cost_time_us_metric           = nullptr;
    kmonitor::MutableMetric* writeback_hold_time_us_metric           = nullptr;
    kmonitor::MutableMetric* writeback_planned_bytes_metric          = nullptr;
    kmonitor::MutableMetric* writeback_committed_token_count_metric  = nullptr;
    kmonitor::MutableMetric* writeback_drain_time_us_metric          = nullptr;
    kmonitor::MutableMetric* writeback_inflight_context_count_metric = nullptr;
    kmonitor::MutableMetric* writeback_oldest_inflight_ms_metric     = nullptr;
    kmonitor::MutableMetric* writeback_retained_context_count_metric = nullptr;
    kmonitor::MutableMetric* writeback_retained_kv_bytes_metric      = nullptr;
    kmonitor::MutableMetric* writeback_retained_kv_percent_metric    = nullptr;
    kmonitor::MutableMetric* writeback_oldest_kv_hold_ms_metric      = nullptr;
    kmonitor::MutableMetric* writeback_stage_cost_time_us_metric     = nullptr;
    kmonitor::MutableMetric* writeback_transferred_bytes_metric      = nullptr;

    kmonitor::MutableMetric* decode_schedule_server_call_cost_time_us_metric    = nullptr;
    kmonitor::MutableMetric* prefill_first_token_to_decode_receive_us_metric = nullptr;
    kmonitor::MutableMetric* prefill_first_token_to_decode_kv_complete_us_metric = nullptr;
    kmonitor::MutableMetric* decode_handoff_ready_to_second_token_output_us_metric = nullptr;
    kmonitor::MutableMetric* decode_handoff_ready_to_running_us_metric = nullptr;
    kmonitor::MutableMetric* decode_first_to_second_token_output_us_metric = nullptr;
    kmonitor::MutableMetric* decode_schedule_tp_sync_cost_time_us_metric        = nullptr;
    kmonitor::MutableMetric* decode_schedule_plan_cost_time_us_metric           = nullptr;
    kmonitor::MutableMetric* decode_schedule_kickoff_queue_time_us_metric       = nullptr;
    kmonitor::MutableMetric* decode_schedule_server_submit_time_us_metric       = nullptr;
    kmonitor::MutableMetric* decode_schedule_broadcast_submit_time_us_metric    = nullptr;
    kmonitor::MutableMetric* decode_schedule_lease_query_time_us_metric         = nullptr;
    kmonitor::MutableMetric* decode_schedule_lease_hold_time_us_metric          = nullptr;
    kmonitor::MutableMetric* decode_worker_prepare_time_us_metric               = nullptr;
    kmonitor::MutableMetric* decode_worker_recv_wait_time_us_metric             = nullptr;
    kmonitor::MutableMetric* decode_worker_recv_task_time_us_metric             = nullptr;
    kmonitor::MutableMetric* prefill_scheduler_plan_cost_time_us_metric         = nullptr;
    kmonitor::MutableMetric* prefill_scheduler_broadcast_submit_time_us_metric  = nullptr;
    kmonitor::MutableMetric* prefill_scheduler_broadcast_wait_time_us_metric    = nullptr;
    kmonitor::MutableMetric* prefill_scheduler_process_read_time_us_metric      = nullptr;
    kmonitor::MutableMetric* prefill_scheduler_resource_wait_time_us_metric     = nullptr;
    kmonitor::MutableMetric* prefill_scheduler_side_channel_wait_time_us_metric = nullptr;
    kmonitor::MutableMetric* prefill_scheduler_side_channel_fill_time_us_metric = nullptr;
    kmonitor::MutableMetric* prefill_worker_write_add_buffer_time_us_metric     = nullptr;
    kmonitor::MutableMetric* prefill_worker_write_dispatch_time_us_metric       = nullptr;
    kmonitor::MutableMetric* prefill_worker_write_callback_wait_time_us_metric  = nullptr;
    kmonitor::MutableMetric* prefill_worker_write_sender_queue_time_us_metric   = nullptr;
    kmonitor::MutableMetric* prefill_worker_write_send_submit_time_us_metric    = nullptr;
    kmonitor::MutableMetric* prefill_worker_write_send_complete_time_us_metric  = nullptr;

    kmonitor::MutableMetric* prefill_scheduler_resource_register_time_us_metric = nullptr;

    kmonitor::MutableMetric* prefill_scheduler_check_plan_time_us_metric = nullptr;

    // decode schedule metrics
    kmonitor::MutableMetric* decode_schedule_qps_metric          = nullptr;
    kmonitor::MutableMetric* decode_schedule_failed_qps_metric   = nullptr;
    kmonitor::MutableMetric* decode_schedule_cost_time_us_metric = nullptr;

    // decode worker metrics
    kmonitor::MutableMetric* decode_worker_qps_metric                      = nullptr;
    kmonitor::MutableMetric* decode_worker_failed_qps_metric               = nullptr;
    kmonitor::MutableMetric* decode_worker_total_block_count_metric        = nullptr;
    kmonitor::MutableMetric* decode_worker_first_layer_wait_time_us_metric = nullptr;
    kmonitor::MutableMetric* decode_worker_total_cost_time_us_metric       = nullptr;

    // decode scheduler status metrics
    kmonitor::MutableMetric* decode_scheduler_check_once_cost_time_us_metric = nullptr;
    kmonitor::MutableMetric* decode_scheduler_inflight_context_count_metric  = nullptr;
    kmonitor::MutableMetric* decode_scheduler_retained_kv_bytes_metric       = nullptr;
    kmonitor::MutableMetric* decode_scheduler_retained_kv_percent_metric     = nullptr;
    kmonitor::MutableMetric* decode_scheduler_retained_context_count_metric  = nullptr;
    kmonitor::MutableMetric* decode_scheduler_oldest_kv_hold_ms_metric        = nullptr;
    kmonitor::MutableMetric* decode_scheduler_forced_kv_release_count_metric = nullptr;

    // stream store metrics
    kmonitor::MutableMetric* stream_store_stream_count_metric        = nullptr;
    kmonitor::MutableMetric* stream_store_qps_metric                 = nullptr;
    kmonitor::MutableMetric* stream_store_timeout_qps_metric         = nullptr;
    kmonitor::MutableMetric* stream_store_cancel_qps_metric          = nullptr;
    kmonitor::MutableMetric* stream_store_stream_wait_time_us_metric = nullptr;

    // prefill scheduler metrics
    kmonitor::MutableMetric* prefill_scheduler_qps_metric                = nullptr;
    kmonitor::MutableMetric* prefill_scheduler_failed_qps_metric         = nullptr;
    kmonitor::MutableMetric* prefill_scheduler_total_cost_time_us_metric = nullptr;

    // prefill worker metrics
    kmonitor::MutableMetric* prefill_worker_store_qps_metric                     = nullptr;
    kmonitor::MutableMetric* prefill_worker_store_failed_qps_metric              = nullptr;
    kmonitor::MutableMetric* prefill_worker_store_total_block_count_metric       = nullptr;
    kmonitor::MutableMetric* prefill_worker_store_store_wait_done_time_us_metric = nullptr;

    // prefill worker write metrics
    kmonitor::MutableMetric* prefill_worker_write_qps_metric                      = nullptr;
    kmonitor::MutableMetric* prefill_worker_write_failed_qps_metric               = nullptr;
    kmonitor::MutableMetric* prefill_worker_write_first_layer_wait_time_us_metric = nullptr;
    kmonitor::MutableMetric* prefill_worker_write_last_layer_wait_time_us_metric  = nullptr;
    kmonitor::MutableMetric* prefill_worker_write_total_cost_time_us_metric       = nullptr;

    // prefill worker status metrics
    kmonitor::MutableMetric* prefill_worker_wait_store_event_count_metric = nullptr;
    kmonitor::MutableMetric* prefill_worker_task_count_metric             = nullptr;
    kmonitor::MutableMetric* prefill_worker_computed_request_count_metric = nullptr;
};

template<typename Collector>
void reportWritebackMetrics(const kmonitor::MetricsReporterPtr& reporter, Collector& collector) noexcept {
    if (!reporter) {
        return;
    }
    try {
        reporter->report<P2PConnectorMetrics, Collector>(nullptr, &collector);
    } catch (...) {
        RTP_LLM_LOG_WARNING("writeback metrics reporting failed");
    }
}

}  // namespace rtp_llm
