#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include "absl/status/status.h"
#include "rtp_llm/cpp/embedding_engine/EmbeddingExecutor.h"
#include "rtp_llm/cpp/engine_base/EngineInitParams.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/engine_base/TorchProfiler.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/embedding_engine/EmbeddingStream.h"
#include "rtp_llm/cpp/embedding_engine/EmbeddingScheduler.h"
#include "rtp_llm/cpp/engine_base/stream/StreamCacheResource.h"

namespace rtp_llm {

struct EmbeddingWorkerStatusSnapshot {
    bool    alive                       = false;
    int32_t waiting_query_len           = 0;
    int32_t running_query_len           = 0;
    double  step_latency_ms             = 0.0;
    int64_t iterate_count               = 0;
    int32_t dp_size                     = 1;
    int32_t tp_size                     = 1;
    int32_t dp_rank                     = 0;
    int64_t max_seq_len                 = 0;
    int64_t last_step_request_count     = 0;
    int64_t last_step_total_tokens      = 0;
    int64_t last_step_completed_time_ms = 0;
};

class EmbeddingEngine {
public:
    EmbeddingEngine(const EngineInitParams& params, py::object handler);
    ~EmbeddingEngine();

    absl::Status                     enqueue(EmbeddingStreamPtr stream);
    std::shared_ptr<EmbeddingOutput> decode(th::Tensor                       token_ids,
                                            th::Tensor                       token_type_ids,
                                            th::Tensor                       input_lengths,
                                            int64_t                          request_id,
                                            std::optional<MultimodalFeature> multimodal_features = std::nullopt,
                                            std::optional<th::Tensor>        input_embeddings    = std::nullopt,
                                            EmbeddingProfileConfig           profile_config      = {});
    std::shared_ptr<EmbeddingOutput> decode(std::shared_ptr<EmbeddingInput> input,
                                            EmbeddingProfileConfig          profile_config = {});

    // absl::Status update_streams(std::list<EmbeddingStreamPtr>& streams);
    absl::Status stop();

    absl::Status step();
    absl::Status startLoop();

public:
    const ResourceContext& resourceContext() const {
        return resource_context_;
    }

    const ModelConfig& modelConfig() const {
        return model_config_;
    }

    void startTimelineProfiling(const std::string& trace_name,
                                int                start_step,
                                int                num_steps,
                                bool               enable_all_rank = false,
                                bool               profile_light   = false);

    bool                          isRunning() const { return running_.load(std::memory_order_relaxed); }
    EmbeddingWorkerStatusSnapshot getWorkerStatusSnapshot() const;

private:
    absl::Status trySaveStepError() const;
    void         loop();

private:
    ModelConfig                         model_config_;
    ParallelismConfig                   parallelism_config;
    ConcurrencyConfig                   concurrency_config;
    std::thread                         loop_thread_;
    std::atomic<bool>                   running_{false};
    std::unique_ptr<EmbeddingExecutor>  executor_;
    std::unique_ptr<EmbeddingScheduler> scheduler_;
    ResourceContext                     resource_context_;
    kmonitor::MetricsReporterPtr        metrics_reporter_ = nullptr;
    StepWindowProfiler                  step_profiler_;

    mutable std::mutex   step_stats_mutex_;
    std::atomic<int32_t> running_query_len_{0};
    double               last_step_latency_ms_        = 0.0;
    int64_t              iterate_count_               = 0;
    int64_t              last_step_request_count_     = 0;
    int64_t              last_step_total_tokens_      = 0;
    int64_t              last_step_completed_time_ms_ = 0;
};

}  // namespace rtp_llm
