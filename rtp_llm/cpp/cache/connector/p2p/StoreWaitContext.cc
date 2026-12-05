#include "rtp_llm/cpp/cache/connector/p2p/StoreWaitContext.h"

#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include <algorithm>
#include <cstdlib>
#include <exception>
#include <functional>

namespace rtp_llm {

namespace {

bool tracePrefillPublication() {
    static const bool enabled = [] {
        const char* value = std::getenv("RTP_LLM_TRACE_PREFILL_PUBLICATION");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

}  // namespace

StoreWaitContextChecker::StoreWaitContextChecker(
    const kmonitor::MetricsReporterPtr&                   metrics_reporter,
    const std::shared_ptr<ComputedLayerCacheBufferStore>& computed_buffers):
    metrics_reporter_(metrics_reporter), computed_buffers_(computed_buffers) {}

StoreWaitContextChecker::~StoreWaitContextChecker() {}

void StoreWaitContextChecker::addContext(StoreWaitContext context) {
    if (tracePrefillPublication()) {
        RTP_LLM_LOG_INFO("M4_PREFILL_PUBLICATION phase=registered request_id=%ld buffer=%s chunk=%d now_us=%ld",
                         context.request_id, context.layer_cache_buffer->bufferKey().c_str(),
                         context.layer_cache_buffer->chunkId(), currentTimeUs());
    }
    std::lock_guard<std::mutex> lock(contexts_mutex_);
    // The model writer normally synchronizes this event before publishing the
    // layer. Publish already-ready data now instead of waiting for the next tick.
    if (!checkContext(context)) {
        contexts_.push_back(std::move(context));
        computed_buffers_->notification()->notify();
    }
}

void StoreWaitContextChecker::finishPublication(int64_t request_id, int64_t request_deadline_ms) {
    std::lock_guard<std::mutex> lock(contexts_mutex_);
    pending_seals_.emplace(request_id, request_deadline_ms);
    sealReadyPublications();
}

void StoreWaitContextChecker::sealReadyPublications() {
    for (auto seal = pending_seals_.begin(); seal != pending_seals_.end();) {
        const auto [request_id, deadline_ms] = *seal;
        const bool pending = std::any_of(contexts_.begin(), contexts_.end(), [&](const StoreWaitContext& context) {
            return context.request_id == request_id && context.request_deadline_ms == deadline_ms;
        });
        if (pending) {
            ++seal;
            continue;
        }
        if (auto buffer = computed_buffers_->addBuffer(request_id, nullptr, deadline_ms)) {
            buffer->seal();
            if (tracePrefillPublication()) {
                RTP_LLM_LOG_INFO("M4_PREFILL_PUBLICATION phase=sealed request_id=%ld now_us=%ld",
                                 request_id, currentTimeUs());
            }
        }
        seal = pending_seals_.erase(seal);
    }
}

size_t StoreWaitContextChecker::getContextCount() const {
    std::lock_guard<std::mutex> lock(contexts_mutex_);
    return contexts_.size();
}

void StoreWaitContextChecker::checkOnce() {
    std::lock_guard<std::mutex> lock(contexts_mutex_);
    auto                        iter = contexts_.begin();
    while (iter != contexts_.end()) {
        if (checkContext(*iter)) {
            iter = contexts_.erase(iter);
        } else {
            ++iter;
        }
    }
    sealReadyPublications();
}

bool StoreWaitContextChecker::checkContext(StoreWaitContext& context) {
    // Read the current phase on every check; removed requests cannot be revived.
    const auto deadline = computed_buffers_->requestHorizon(context.request_id, context.request_deadline_ms);
    if (!deadline) {
        return true;
    }
    context.deadline_ms = *deadline;

    // check timeout
    if (currentTimeMs() >= context.deadline_ms) {
        RTP_LLM_LOG_WARNING("StoreWaitContextChecker: wait timeout, request_id: %ld, deadline_ms: %ld",
                            context.request_id,
                            context.deadline_ms);
        if (computed_buffers_) {
            computed_buffers_->removeBuffer(context.request_id, context.request_deadline_ms);
        }
        if (context.collector) {
            context.collector->prefill_worker_store_success = false;
            context.collector->prefill_worker_store_store_wait_done_time_us =
                currentTimeUs() - context.collector->prefill_worker_store_start_time_us;
        }
        if (metrics_reporter_ && context.collector) {
            metrics_reporter_->report<P2PConnectorMetrics, P2PConnectorMetricsCollector>(nullptr,
                                                                                         context.collector.get());
        }
        return true;
    }

    bool event_ready = !context.event;
    if (context.event) {
        try {
            event_ready = context.event->query();
        } catch (const std::exception& e) {
            RTP_LLM_LOG_ERROR(
                "StoreWaitContextChecker: event query failed, request_id=%ld, error=%s", context.request_id, e.what());
            if (computed_buffers_) {
                computed_buffers_->removeBuffer(context.request_id, context.request_deadline_ms);
            }
            if (context.collector) {
                context.collector->prefill_worker_store_success = false;
                context.collector->prefill_worker_store_store_wait_done_time_us =
                    currentTimeUs() - context.collector->prefill_worker_store_start_time_us;
                if (metrics_reporter_) {
                    metrics_reporter_->report<P2PConnectorMetrics, P2PConnectorMetricsCollector>(
                        nullptr, context.collector.get());
                }
            }
            return true;
        } catch (...) {
            RTP_LLM_LOG_ERROR("StoreWaitContextChecker: event query failed, request_id=%ld, unknown error",
                              context.request_id);
            if (computed_buffers_) {
                computed_buffers_->removeBuffer(context.request_id, context.request_deadline_ms);
            }
            if (context.collector) {
                context.collector->prefill_worker_store_success = false;
                context.collector->prefill_worker_store_store_wait_done_time_us =
                    currentTimeUs() - context.collector->prefill_worker_store_start_time_us;
                if (metrics_reporter_) {
                    metrics_reporter_->report<P2PConnectorMetrics, P2PConnectorMetricsCollector>(
                        nullptr, context.collector.get());
                }
            }
            return true;
        }
    }

    // check event readiness
    if (event_ready) {
        if (computed_buffers_) {
            computed_buffers_->addBuffer(context.request_id, context.layer_cache_buffer, context.request_deadline_ms);
            if (tracePrefillPublication()) {
                RTP_LLM_LOG_INFO("M4_PREFILL_PUBLICATION phase=event_ready request_id=%ld buffer=%s chunk=%d now_us=%ld",
                                 context.request_id, context.layer_cache_buffer->bufferKey().c_str(),
                                 context.layer_cache_buffer->chunkId(), currentTimeUs());
            }
        }
        if (context.collector) {
            context.collector->prefill_worker_store_store_wait_done_time_us =
                currentTimeUs() - context.collector->prefill_worker_store_start_time_us;
        }
        if (metrics_reporter_ && context.collector) {
            metrics_reporter_->report<P2PConnectorMetrics, P2PConnectorMetricsCollector>(nullptr,
                                                                                         context.collector.get());
        }
        return true;
    }
    return false;
}

}  // namespace rtp_llm
