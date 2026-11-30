#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorPrefill.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorMetrics.h"

#include <set>
#include <limits>
#include <optional>

#include "rtp_llm/cpp/cache/connector/Meta.h"
#include "rtp_llm/cpp/cache/connector/p2p/LayerCacheBuffer.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PBroadcastClient.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorAsyncContext.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorBackend.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PConnectorResourceStore.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PSchedulerPrefillRead.h"
#include "rtp_llm/cpp/cache/connector/p2p/P2PWorkerPrefillRead.h"
#include "rtp_llm/cpp/cache/connector/p2p/plan/RouteCodec.h"
#include "rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/CudaIpcKVCacheSender.h"
#include "rtp_llm/cpp/metrics/RpcFailureMetrics.h"
#include "rtp_llm/cpp/model_rpc/RpcErrorCode.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include <algorithm>
#include <chrono>
#include <utility>

namespace rtp_llm {

namespace {
bool validPublicationDeadline(int64_t deadline_ms, int64_t clock_offset_ms) {
    const auto max_ms = std::numeric_limits<int64_t>::max();
    return deadline_ms > 0 && deadline_ms < max_ms && (clock_offset_ms <= 0 || deadline_ms < max_ms - clock_offset_ms)
           && clock_offset_ms > -deadline_ms;
}
}  // namespace

P2PConnectorPrefill::P2PConnectorPrefill(P2PConnectorConfig                          config,
                                         const std::shared_ptr<LayerBlockConverter>& layer_block_converter,
                                         const kmonitor::MetricsReporterPtr&         metrics_reporter):
    config_(std::move(config)),
    layer_block_converter_(layer_block_converter),
    metrics_reporter_(metrics_reporter) {}

P2PConnectorPrefill::~P2PConnectorPrefill() = default;

void P2PConnectorPrefill::stop() {
    if (worker_) {
        worker_->stop();
    }
}

bool P2PConnectorPrefill::init() {
    if (config_.tp_rank == 0) {
        tp_broadcast_client_ = std::make_shared<P2PBroadcastClient>(
            config_.scheduler_config.worker_grpc_addrs,
            config_.scheduler_config.p2p_cancel_broadcast_timeout_ms,
            makeConnectFailureReporter(metrics_reporter_));
        if (!tp_broadcast_client_->init()) {
            RTP_LLM_LOG_ERROR("prefill connector init failed: tp_broadcast_client init failed");
            return false;
        }
        scheduler_ = std::make_unique<P2PSchedulerPrefillRead>(
            config_.scheduler_config, metrics_reporter_, tp_broadcast_client_);
    }

    auto sender = p2p_internal::createAndRegisterTransferBackend(
        config_.worker_config, layer_block_converter_, transfer::TransferBackendRole::kSender, metrics_reporter_).sender;
    if (!sender) {
        RTP_LLM_LOG_ERROR("prefill connector init failed: transfer backend init failed");
        return false;
    }
    worker_ = std::make_shared<P2PWorkerPrefillRead>(
        config_.worker_config, layer_block_converter_, metrics_reporter_, sender);
    if (!worker_->init()) {
        RTP_LLM_LOG_ERROR("prefill connector init failed: worker init failed");
        return false;
    }

    if (config_.tp_rank == 0) {
        stream_store_ = std::make_shared<P2PConnectorResourceStore>(metrics_reporter_);
        stream_store_->setOnRequestReleased(
            [computed_buffers = worker_->getComputedBuffersStore()](int64_t request_id, int64_t request_deadline_ms) {
                if (computed_buffers) {
                    computed_buffers->removeBuffer(request_id, request_deadline_ms);
                }
            });
        if (!stream_store_->init()) {
            RTP_LLM_LOG_ERROR("prefill connector init failed: stream_store init failed");
            return false;
        }
        if (auto* ipc_sender = dynamic_cast<transfer::cuda_ipc::CudaIpcKVCacheSender*>(sender.get())) {
            const auto                       exported = ipc_sender->exportPoolHandles();
            std::vector<P2PCudaIpcPoolHandle> store_handles;
            store_handles.reserve(exported.size());
            for (const auto& h : exported) {
                P2PCudaIpcPoolHandle item;
                item.region_id      = h.region_id;
                item.base_addr      = h.base_addr;
                item.region_size    = h.region_size;
                item.device_index   = h.device_index;
                item.ipc_handle     = h.ipc_handle;
                item.has_ipc_handle = h.has_ipc_handle;
                item.host_id        = h.host_id;
                item.pid            = h.pid;
                store_handles.push_back(std::move(item));
            }
            stream_store_->setLocalIpcPoolHandles(std::move(store_handles));
        }
    }
    return true;
}

std::shared_ptr<AsyncContext> P2PConnectorPrefill::registerResource(const KVCacheResourcePtr&    resource,
                                                                    const std::shared_ptr<Meta>& meta) {
    if (config_.tp_rank != 0 || !stream_store_) {
        RTP_LLM_LOG_WARNING("asyncRead failed, resource registration is only available on prefill tp_rank 0");
        return nullptr;
    }
    if (!meta || !resource || (!meta->generateStream() && !meta->p2pRouting())) {
        RTP_LLM_LOG_WARNING("asyncRead failed, meta, resource, or routing/generate_stream is null");
        return nullptr;
    }
    const auto register_start_us = currentTimeUs();
    const bool registered        = stream_store_->addResource(meta, resource);
    if (metrics_reporter_) {
        P2PConnectorMetricsCollector collector;
        collector.prefill_scheduler_resource_register_time_us = currentTimeUs() - register_start_us;
        metrics_reporter_->report<P2PConnectorMetrics, P2PConnectorMetricsCollector>(nullptr, &collector);
    }
    if (!registered) {
        RTP_LLM_LOG_WARNING("asyncRead failed, stream_store add resource failed");
        return nullptr;
    }
    return std::make_shared<CompletedAsyncContext>(ErrorInfo::OkStatus());
}

std::shared_ptr<AsyncContext> P2PConnectorPrefill::publishCachedResource(
    const KVCacheResourcePtr&          resource,
    const std::shared_ptr<Meta>&       meta,
    const std::shared_ptr<c10::Event>& ready_event) {
    if (!meta || !resource || !meta->p2pRouting()) {
        RTP_LLM_LOG_WARNING("publishCachedResource failed, meta, resource, or p2pRouting is null");
        return nullptr;
    }
    const auto routing = *meta->p2pRouting();
    if (config_.tp_rank == 0) {
        auto reg_ctx = registerResource(resource, meta);
        if (!reg_ctx || !reg_ctx->success()) {
            return reg_ctx;
        }
    }
    if (!config_.scheduler_config.topology) {
        RTP_LLM_LOG_WARNING("publishCachedResource failed: topology is null, request_id=%ld", routing.request_id);
        return std::make_shared<CompletedAsyncContext>(
            ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED, "topology is null"));
    }
    for (const auto& group : config_.scheduler_config.topology->groups()) {
        for (int layer_id : config_.scheduler_config.topology->layerIdsForGroup(group.tag)) {
            if (!writeCachedLayerTag(
                    layer_id, group.tag, resource, routing.request_id, ready_event, routing.deadline_ms, 0)) {
                RTP_LLM_LOG_WARNING("publishCachedResource writeCachedLayerTag failed, layer=%d tag=%s req=%ld",
                                    layer_id,
                                    group.tag.c_str(),
                                    routing.request_id);
                return std::make_shared<CompletedAsyncContext>(ErrorInfo(
                    ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED,
                    "writeCachedLayerTag failed for layer=" + std::to_string(layer_id) + " tag=" + group.tag));
            }
        }
    }
    finishP2PPublication(routing.request_id, routing.deadline_ms, 0);
    if (config_.tp_rank == 0 && stream_store_) {
        if (!stream_store_->markRequestRegistered(routing.unique_key, routing.deadline_ms)) {
            RTP_LLM_LOG_WARNING("publishCachedResource markRequestRegistered failed, key=%s req=%ld",
                                routing.unique_key.c_str(),
                                routing.request_id);
            return std::make_shared<CompletedAsyncContext>(
                ErrorInfo(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED,
                          "markRequestRegistered failed"));
        }
    }
    return std::make_shared<CompletedAsyncContext>(ErrorInfo::OkStatus());
}

void P2PConnectorPrefill::finishP2PPublication(int64_t request_id, int64_t deadline_ms, int64_t clock_offset_ms) {
    if (!worker_ || !validPublicationDeadline(deadline_ms, clock_offset_ms)) {
        return;
    }
    if (worker_->getComputedBuffersStore()->registerRequestHorizon(
            request_id, deadline_ms + clock_offset_ms, deadline_ms)) {
        worker_->finishPublication(request_id, deadline_ms);
    }
}

bool P2PConnectorPrefill::rejectLayer(int64_t          request_id,
                                      int64_t          deadline_ms,
                                      int64_t          clock_offset_ms,
                                      const ErrorInfo& error) {
    if (!worker_ || !validPublicationDeadline(deadline_ms, clock_offset_ms)) {
        return false;
    }
    if (!worker_->getComputedBuffersStore()->registerRequestHorizon(
            request_id, deadline_ms + clock_offset_ms, deadline_ms)) {
        return true;
    }
    return worker_->rejectLayer(request_id, deadline_ms, error);
}

bool P2PConnectorPrefill::writeByLayerTag(int                                layer_id,
                                          const std::string&                 tag,
                                          const KVCacheResourcePtr&          resource,
                                          int64_t                            request_id,
                                          const std::shared_ptr<c10::Event>& event,
                                          int64_t                            deadline_ms,
                                          int64_t                            deadline_clock_offset_ms,
                                          int                                  chunk_id) {
    if (!worker_ || !resource) {
        RTP_LLM_LOG_WARNING("writeByLayerTag failed, worker or resource is null, request_id=%ld layer_id=%d tag=%s",
                            request_id,
                            layer_id,
                            tag.c_str());
        return false;
    }
    // The source timestamp remains the buffer/tombstone identity. Reanchor only
    // the acceptance horizon, including when layers arrive before StartLoad.
    if (!validPublicationDeadline(deadline_ms, deadline_clock_offset_ms)) {
        return false;
    }
    const auto local_deadline_ms = deadline_ms + deadline_clock_offset_ms;
    if (!worker_->getComputedBuffersStore()->registerRequestHorizon(request_id, local_deadline_ms, deadline_ms)) {
        // Expiration or a terminal tombstone is a request outcome, not dispatch failure.
        return true;
    }
    return worker_->writeByLayerTag(layer_id, tag, resource, request_id, event, deadline_ms, chunk_id);
}

bool P2PConnectorPrefill::writeCachedLayerTag(int                                layer_id,
                                              const std::string&                 tag,
                                              const KVCacheResourcePtr&          resource,
                                              int64_t                            request_id,
                                              const std::shared_ptr<c10::Event>& event,
                                              int64_t                            deadline_ms,
                                              int64_t                            deadline_clock_offset_ms,
                                              int                                  chunk_id) {
    if (!worker_ || !resource) {
        RTP_LLM_LOG_WARNING("writeCachedLayerTag failed, worker or resource is null, request_id=%ld layer_id=%d tag=%s",
                            request_id,
                            layer_id,
                            tag.c_str());
        return false;
    }
    if (!validPublicationDeadline(deadline_ms, deadline_clock_offset_ms)) {
        return false;
    }
    const auto local_deadline_ms = deadline_ms + deadline_clock_offset_ms;
    if (!worker_->getComputedBuffersStore()->registerRequestHorizon(request_id, local_deadline_ms, deadline_ms)) {
        return true;
    }
    return worker_->writeCachedLayerTag(layer_id, tag, resource, request_id, event, deadline_ms, chunk_id);
}

void P2PConnectorPrefill::processRead(const P2PConnectorStartLoadRequestPB& request,
                                      P2PConnectorStartLoadResponsePB&      response,
                                      std::function<bool()>                 is_cancelled) {
    const int64_t                process_start_us = currentTimeUs();
    P2PConnectorMetricsCollector collector;
    auto                         report_process_metrics = [&] {
        collector.prefill_scheduler_process_read_time_us = currentTimeUs() - process_start_us;
        if (metrics_reporter_) {
            metrics_reporter_->report<P2PConnectorMetrics, P2PConnectorMetricsCollector>(nullptr, &collector);
        }
    };
    if (scheduler_ == nullptr) {
        RTP_LLM_LOG_WARNING("handleRead failed, scheduler not initialized (only tp_rank 0 has scheduler)");
        response.set_error_code(transErrorCodeToRPC(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED));
        response.set_error_message("scheduler not initialized");
        report_process_metrics();
        return;
    }

    const std::string& unique_key = request.unique_key();
    const int64_t      now_ms     = currentTimeMs();
    if (unique_key.empty() || request.timeout_ms() <= 0 || request.timeout_ms() > std::numeric_limits<int32_t>::max()) {
        response.set_error_code(transErrorCodeToRPC(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED));
        response.set_error_message("invalid StartLoad unique_key or load timeout");
        report_process_metrics();
        return;
    }
    // Only the active StartLoad may consume the resource or finish the handoff.
    bool accepted;
    {
        std::lock_guard<std::mutex> lock(active_loads_mutex_);
        accepted = active_loads_.insert(unique_key).second;
    }
    if (!accepted) {
        response.set_error_code(transErrorCodeToRPC(ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED));
        response.set_error_message("StartLoad already in progress for this key");
        report_process_metrics();
        return;
    }
    struct ActiveLoadGuard {
        std::mutex&                      mutex;
        std::unordered_set<std::string>& loads;
        const std::string&               key;

        ~ActiveLoadGuard() {
            std::lock_guard<std::mutex> lock(mutex);
            loads.erase(key);
        }
    } active_load{active_loads_mutex_, active_loads_, unique_key};

    const auto handoff_timeout_ms = request.handoff_timeout_ms();
    const auto communication_timeout_ms = handoff_timeout_ms > 0 ? request.timeout_ms() : 0;
    // Older clients send a single timeout for the whole operation.
    const auto wait_timeout_ms = handoff_timeout_ms > 0 ? handoff_timeout_ms : request.timeout_ms();
    int64_t transfer_deadline_ms = now_ms + std::min(wait_timeout_ms, std::numeric_limits<int64_t>::max() - now_ms);
    const auto handle_read_start_us = currentTimeUs();

    std::vector<std::pair<std::string, uint32_t>> decode_transfer_servers;
    for (const auto& worker : request.workers()) {
        decode_transfer_servers.emplace_back(worker.ip(), worker.cache_store_port());
    }
    // Older Decode peers did not send their TP width.
    const int decode_tp_size = request.decode_tp_size() == 0 ? request.workers_size() : request.decode_tp_size();
    std::optional<P2PSchedulerPrefillRead::PreparedPlan> prepared_plan;
    if (!request.no_transfer()) {
        const auto check_plan_start_us = currentTimeUs();
        auto       plan                                = scheduler_->preparePlan(decode_tp_size,
                                            request.plan_digest(),
                                            unique_key,
                                            decode_transfer_servers.size(),
                                                                                 {request.active_route_ids().begin(), request.active_route_ids().end()},
                                            request.decode_pipeline_layout(),
                                            request.prefill_route_keys());
        collector.prefill_scheduler_check_plan_time_us = currentTimeUs() - check_plan_start_us;
        if (!plan.ok()) {
            const auto& plan_error = plan.status();
            RTP_LLM_LOG_WARNING("handleRead rejected StartLoad, unique_key=%s, error=%s",
                                unique_key.c_str(),
                                plan_error.ToString().c_str());
            stream_store_->markTerminal(unique_key, 0, P2PConnectorResourceStore::TerminalReason::FAILED);
            stream_store_->clearPrefillPayload(unique_key);
            response.set_error_code(transErrorCodeToRPC(plan_error.code()));
            response.set_error_message(plan_error.ToString());
            report_process_metrics();
            return;
        }
        prepared_plan.emplace(std::move(plan.value()));
    }

    const int64_t request_deadline_ms =
        stream_store_->waitForRequestDeadline(unique_key, transfer_deadline_ms, is_cancelled);
    const bool cancelled = is_cancelled && is_cancelled();
    if (request_deadline_ms > 0) {
        transfer_deadline_ms = std::min(transfer_deadline_ms, request_deadline_ms);
    }
    if (cancelled || request_deadline_ms <= 0 || currentTimeMs() >= transfer_deadline_ms) {
        stream_store_->markTerminal(unique_key,
                                    request_deadline_ms,
                                    cancelled ? P2PConnectorResourceStore::TerminalReason::CANCELLED :
                                                P2PConnectorResourceStore::TerminalReason::TIMED_OUT);
        response.set_error_code(transErrorCodeToRPC(cancelled ? ErrorCode::CANCELLED : ErrorCode::GENERATE_TIMEOUT));
        response.set_error_message(cancelled ? "request registration wait cancelled" :
                                               "request registration or load deadline expired");
        report_process_metrics();
        return;
    }

    RTP_LLM_LOG_DEBUG("[PD-DIAG] handleRead start, unique_key=%s, deadline_ms=%ld, timestamp_us=%ld",
                     unique_key.c_str(),
                     transfer_deadline_ms,
                     handle_read_start_us);

    std::shared_ptr<P2PConnectorResourceEntry> resource_entry = nullptr;
    const int64_t                              resource_wait_start_us = currentTimeUs();
    grpc::Status wait_status = waitForResourceEntry(
        unique_key, request_deadline_ms, transfer_deadline_ms, is_cancelled, resource_entry);
    auto wait_resource_cost_us                        = currentTimeUs() - resource_wait_start_us;
    collector.prefill_scheduler_resource_wait_time_us = wait_resource_cost_us;
    if (!wait_status.ok()) {
        RTP_LLM_LOG_WARNING("[PD-DIAG] handleRead waitForResourceEntry failed, unique_key=%s, cost_us=%ld, status=%s",
                            unique_key.c_str(),
                            wait_resource_cost_us,
                            wait_status.error_message().c_str());
        ErrorCode error_code = ErrorCode::P2P_CONNECTOR_SCHEDULER_STREAM_RESOURCE_FAILED;
        if (wait_status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED) {
            error_code = ErrorCode::GENERATE_TIMEOUT;
        } else if (wait_status.error_code() == grpc::StatusCode::CANCELLED) {
            error_code = ErrorCode::CANCELLED;
        }
        response.set_error_code(transErrorCodeToRPC(error_code));
        response.set_error_message("waitForResourceEntry failed: " + wait_status.error_message());
        report_process_metrics();
        return;
    }

    transfer_deadline_ms = resource_entry->deadline_ms;
    int64_t request_id = resource_entry->request_id;
    // Downgrade noisy entry log: total_cost_us in the "handleRead complete" log
    // below already accounts for wait_resource_cost_us; keep this as DEBUG for
    // ad-hoc tracing without dominating the log file (~1150 entries per 4h).
    RTP_LLM_LOG_DEBUG("[PD-DIAG] handleRead resource ready, unique_key=%s, request_id=%ld, wait_cost_us=%ld",
                      unique_key.c_str(),
                      request_id,
                      wait_resource_cost_us);
    // A failed Prefill stream must interrupt the worker broadcast as promptly
    // as a disconnected Decode client, including while no layers are published.
    // Stop the local worker here; the scheduler broadcasts cancellation to peers.
    auto direct_cancel = [is_cancelled,
                          worker = worker_,
                          store  = stream_store_,
                          request_id,
                          unique_key,
                          transfer_deadline_ms,
                          request_deadline_ms]() -> bool {
        if ((is_cancelled && is_cancelled()) || store->isMarkedCancelled(unique_key)) {
            worker->cancelRequest(request_id, unique_key, transfer_deadline_ms, request_deadline_ms);
            return true;
        }
        return false;
    };
    auto      send_start_us = currentTimeUs();
    ErrorInfo error_info    = scheduler_->sendKVCache(unique_key,
                                                     request_id,
                                                     decode_transfer_servers,
                                                     transfer_deadline_ms,
                                                     prepared_plan ? &*prepared_plan : nullptr,
                                                     direct_cancel,
                                                     request_deadline_ms,
                                                     communication_timeout_ms);
    auto send_cost_us = currentTimeUs() - send_start_us;
    if (error_info.hasError()) {
        RTP_LLM_LOG_ERROR("[PD-DIAG] handleRead sendKVCache failed, unique_key=%s, send_cost_us=%ld, error=%s",
                          unique_key.c_str(),
                          send_cost_us,
                          error_info.ToString().c_str());
        // Seal the consumed request before clearing its side-channel entry.
        // Otherwise a late first-token notification can recreate the entry
        // with the request-level deadline after this handler returns.
        stream_store_->markTerminal(unique_key, request_deadline_ms, P2PConnectorResourceStore::TerminalReason::FAILED);
        stream_store_->clearPrefillPayload(unique_key);
        response.set_error_code(transErrorCodeToRPC(error_info.code()));
        response.set_error_message(error_info.ToString());
        report_process_metrics();
        return;
    }

    // send_cost_us is already implied by total_cost_us - wait_resource_cost_us
    // in the complete log; demote to DEBUG to reduce log volume.
    RTP_LLM_LOG_DEBUG(
        "[PD-DIAG] handleRead sendKVCache done, unique_key=%s, send_cost_us=%ld", unique_key.c_str(), send_cost_us);
    waitPrefillPayloadAndFillResponse(
        resource_entry, response, is_cancelled, collector, request.allow_missing_first_token());
    // waitPrefillPayloadAndFillResponse clears the currently visible payload. Mark terminal
    // and clear once more to close the race with a notification arriving
    // between its final clear and this handler returning.
    stream_store_->markTerminal(unique_key, request_deadline_ms, P2PConnectorResourceStore::TerminalReason::COMPLETED);
    stream_store_->clearPrefillPayload(unique_key);
    RTP_LLM_LOG_DEBUG("[PD-DIAG] handleRead complete, unique_key=%s, request_id=%ld, "
                     "total_cost_us=%ld, wait_resource_us=%ld, send_us=%ld",
                     unique_key.c_str(),
                     request_id,
                     currentTimeUs() - handle_read_start_us,
                     wait_resource_cost_us,
                     send_cost_us);
    report_process_metrics();
}

void P2PConnectorPrefill::waitPrefillPayloadAndFillResponse(
    const std::shared_ptr<P2PConnectorResourceEntry>& resource_entry,
    P2PConnectorStartLoadResponsePB&                  response,
    std::function<bool()>                             is_cancelled,
    P2PConnectorMetricsCollector&                     collector,
    bool                                              allow_missing_first_token) {
    const auto local_handles = stream_store_->getLocalIpcPoolHandles();
    for (const auto& h : local_handles) {
        auto* pb = response.add_ipc_pool_handles();
        pb->set_region_id(h.region_id);
        pb->set_base_addr(h.base_addr);
        pb->set_region_size(h.region_size);
        pb->set_device_index(h.device_index);
        pb->set_has_ipc_handle(h.has_ipc_handle);
        if (h.has_ipc_handle) {
            pb->set_ipc_handle(h.ipc_handle.data(), h.ipc_handle.size());
        }
        pb->set_host_id(h.host_id);
        pb->set_pid(h.pid);
    }

    const auto& unique_key    = resource_entry->unique_key;
    const auto  wait_start_us = currentTimeUs();
    if (allow_missing_first_token) {
        collector.prefill_scheduler_side_channel_wait_time_us = currentTimeUs() - wait_start_us;
        PrefillResultStore::SideChannelData data;
        if (stream_store_->takePrefillPayload(unique_key, data)) {
            const auto   fill_start_us = currentTimeUs();
            grpc::Status fill_status   = PrefillResultStore::fillStartLoadResponsePayload(data, response);
            collector.prefill_scheduler_side_channel_fill_time_us = currentTimeUs() - fill_start_us;
            if (!fill_status.ok()) {
                stream_store_->clearPrefillPayload(unique_key);
                response.set_error_code(transErrorCodeToRPC(ErrorCode::P2P_CONNECTOR_SCHEDULER_FILL_RESPONSE_FAILED));
                response.set_error_message("fillStartLoadResponsePayload failed: " + fill_status.error_message());
                return;
            }
        }
        stream_store_->clearPrefillPayload(unique_key);
        response.set_error_code(ErrorCodePB::NONE_ERROR);
        return;
    }

    const bool ready = stream_store_->waitPrefillPayloadReady(unique_key, resource_entry->deadline_ms, is_cancelled);
    collector.prefill_scheduler_side_channel_wait_time_us = currentTimeUs() - wait_start_us;
    PrefillResultStore::SideChannelData data;
    if (!ready || !stream_store_->takePrefillPayload(unique_key, data)) {
        stream_store_->clearPrefillPayload(unique_key);
        response.set_error_code(transErrorCodeToRPC(
            is_cancelled && is_cancelled() ? ErrorCode::CANCELLED : ErrorCode::GENERATE_TIMEOUT));
        response.set_error_message("side-channel wait cancelled or expired");
        return;
    }
    const auto   fill_start_us                            = currentTimeUs();
    grpc::Status fill_status = PrefillResultStore::fillStartLoadResponsePayload(data, response);
    collector.prefill_scheduler_side_channel_fill_time_us = currentTimeUs() - fill_start_us;
    if (!fill_status.ok()) {
        RTP_LLM_LOG_WARNING("waitPrefillPayloadAndFillResponse failed, unique_key: %s, error: %s",
                            resource_entry->unique_key.c_str(),
                            fill_status.error_message().c_str());
        stream_store_->clearPrefillPayload(unique_key);
        response.set_error_code(transErrorCodeToRPC(ErrorCode::P2P_CONNECTOR_SCHEDULER_FILL_RESPONSE_FAILED));
        response.set_error_message("fillStartLoadResponsePayload failed: " + fill_status.error_message());
        return;
    }

    stream_store_->clearPrefillPayload(unique_key);
    response.set_error_code(ErrorCodePB::NONE_ERROR);
}

namespace {

void setP2PResponse(FunctionResponsePB& response, const ErrorInfo& error_info) {
    auto* p2p_response = response.mutable_p2p_response();
    if (error_info.hasError()) {
        p2p_response->set_error_code(transErrorCodeToRPC(error_info.code()));
        p2p_response->set_error_message(error_info.ToString());
    } else {
        p2p_response->set_error_code(ErrorCodePB::NONE_ERROR);
        p2p_response->set_error_message("");
    }
}

void setP2PResponseOk(FunctionResponsePB& response) {
    auto* p2p_response = response.mutable_p2p_response();
    p2p_response->set_error_code(ErrorCodePB::NONE_ERROR);
    p2p_response->set_error_message("");
}

}  // namespace

bool P2PConnectorPrefill::processReadPerRank(int64_t                                 request_id,
                                             const std::string&                      unique_key,
                                             int64_t                                 deadline_ms,
                                             const P2PConnectorBroadcastTpRequestPB& p2p_request,
                                             FunctionResponsePB&                     response) {
    std::vector<std::pair<std::string, uint32_t>> decode_transfer_servers;
    for (const auto& peer_worker : p2p_request.peer_workers()) {
        decode_transfer_servers.emplace_back(peer_worker.ip(), peer_worker.cache_store_port());
    }
    // 解出本 prefill worker 自己那份 route。peer_index 在此解析成具体端点，worker 不再自选目标。
    P2PWorkerRoutePlan worker_plan;
    worker_plan.plan_digest = p2p_request.plan_digest();
    for (const auto& route_pb : p2p_request.routes()) {
        const auto     local = RouteCodec::decode(route_pb);
        P2PWorkerRoute worker_route;
        worker_route.route_id  = local.route_id;
        worker_route.cache_tag = local.cache_tag;
        worker_route.partition = local.partition;
        worker_route.slice     = local.slice;
        worker_route.slice_payload_bytes = route_pb.slice_payload_bytes();
        worker_route.linear_qkv_segments = local.linear_qkv_segments;
        worker_route.prefill_cache_keys.insert(route_pb.prefill_cache_keys().begin(),
                                               route_pb.prefill_cache_keys().end());
        for (auto layer_id : route_pb.prefill_layer_ids()) {
            if (!config_.worker_config.topology || layer_id >= config_.worker_config.topology->layers().size()
                || !worker_route.prefill_layer_ids.insert(layer_id).second) {
                const ErrorInfo error(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED,
                                      "HANDLE_READ route contains an invalid or duplicate Prefill layer");
                worker_->cancelRequest(request_id, unique_key, deadline_ms, p2p_request.request_deadline_ms());
                setP2PResponse(response, error);
                return false;
            }
            const auto& tags = config_.worker_config.topology->layer(layer_id).group_tags;
            if (std::find(tags.begin(), tags.end(), local.cache_tag) == tags.end()) {
                const ErrorInfo error(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED,
                                      "HANDLE_READ route cache tag is not owned by its Prefill layer");
                worker_->cancelRequest(request_id, unique_key, deadline_ms, p2p_request.request_deadline_ms());
                setP2PResponse(response, error);
                return false;
            }
        }
        if (local.peer_index < 0 || static_cast<size_t>(local.peer_index) >= decode_transfer_servers.size()) {
            ErrorInfo error_info(ErrorCode::P2P_CONNECTOR_SCHEDULER_CALL_WORKER_FAILED,
                                 "HANDLE_READ route peer_index out of range: " + std::to_string(local.peer_index));
            RTP_LLM_LOG_WARNING("executeHandleRead rejected: %s", error_info.ToString().c_str());
            worker_->cancelRequest(
                request_id, unique_key, deadline_ms, p2p_request.request_deadline_ms());
            setP2PResponse(response, error_info);
            return false;
        }
        worker_route.dst_ip   = decode_transfer_servers[local.peer_index].first;
        worker_route.dst_port = decode_transfer_servers[local.peer_index].second;
        worker_plan.routes.push_back(std::move(worker_route));
    }

    ErrorInfo error_info = worker_->sendKVCache(
        request_id,
        unique_key,
        deadline_ms,
        worker_plan,
        p2p_request.request_deadline_ms(),
        p2p_request.communication_timeout_ms());
    if (error_info.hasError()) {
        RTP_LLM_LOG_WARNING("executeHandleRead failed, request_id: %ld, unique_key: %s, error: %s",
                            request_id,
                            unique_key.c_str(),
                            error_info.ToString().c_str());
    }
    setP2PResponse(response, error_info);
    return error_info.ok();
}

bool P2PConnectorPrefill::processNoTransferPerRank(int64_t request_id,
                                                   const std::string& /* unique_key */,
                                                   int64_t                                 deadline_ms,
                                                   const P2PConnectorBroadcastTpRequestPB& p2p_request,
                                                   FunctionResponsePB&                     response) {
    worker_->completeNoTransfer(request_id, deadline_ms, p2p_request.request_deadline_ms());
    setP2PResponseOk(response);
    return true;
}

bool P2PConnectorPrefill::cancelProcessReadPerRank(int64_t             request_id,
                                                   const std::string& unique_key,
                                                   int64_t             deadline_ms,
                                                   int64_t             request_deadline_ms,
                                                   FunctionResponsePB& response) {
    bool ret = worker_->cancelRequest(request_id, unique_key, deadline_ms, request_deadline_ms);
    setP2PResponseOk(response);
    return ret;
}

grpc::Status P2PConnectorPrefill::waitForResourceEntry(
    const std::string&                          unique_key,
    int64_t                                     request_deadline_ms,
    int64_t                                     transfer_deadline_ms,
    std::function<bool()>                       is_cancelled,
    std::shared_ptr<P2PConnectorResourceEntry>& resource_entry) {
    if (currentTimeMs() >= request_deadline_ms) {
        RTP_LLM_LOG_WARNING("waiting for resource deadline exceeded, unique_key: %s", unique_key.c_str());
        return grpc::Status(grpc::StatusCode::DEADLINE_EXCEEDED, "resource wait deadline exceeded");
    }
    resource_entry = stream_store_->waitAndStealResource(unique_key, transfer_deadline_ms, request_deadline_ms, is_cancelled);
    if (resource_entry) {
        return grpc::Status::OK;
    }
    if (is_cancelled && is_cancelled()) {
        // The decode-side gRPC was cancelled while we were waiting for the resource.
        // The resource may not be in the store yet (prefill is still computing), or it
        // may arrive shortly after this handler exits. Mark the key as cancelled so that
        // addResource() rejects it immediately on arrival instead of pinning KV blocks
        // until the next checkTimeout() cycle (avoiding LACK MEM under sustained overload).
        stream_store_->markCancelled(unique_key, request_deadline_ms);
        RTP_LLM_LOG_WARNING("waiting for resource cancelled, unique_key: %s", unique_key.c_str());
        return grpc::Status(grpc::StatusCode::CANCELLED, "request cancelled");
    }
    RTP_LLM_LOG_WARNING("resource not found, unique_key: %s", unique_key.c_str());
    if (stream_store_->isMarkedCancelled(unique_key)) {
        return grpc::Status(grpc::StatusCode::DEADLINE_EXCEEDED, "resource phase expired or terminal");
    }
    // The transfer wait window ended before the resource arrived. This
    // StartLoad attempt is terminal; retain that state for one hour so
    // duplicate or delayed calls cannot wait again.
    stream_store_->markTerminal(unique_key, request_deadline_ms, P2PConnectorResourceStore::TerminalReason::TIMED_OUT);
    return grpc::Status(grpc::StatusCode::DEADLINE_EXCEEDED, "resource wait transfer deadline exceeded");
}

}  // namespace rtp_llm
