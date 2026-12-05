#include "rtp_llm/cpp/embedding_engine/EmbeddingEngine.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/models_py/bindings/NoBlockCopy.h"
#include "rtp_llm/cpp/utils/StatusUtil.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include <c10/core/InferenceMode.h>
#include <c10/util/ScopeExit.h>
#include <exception>
#include <utility>

using namespace std;
namespace rtp_llm {

EmbeddingEngine::EmbeddingEngine(const EngineInitParams& params, py::object handler):
    model_config_(params.model_config_),
    parallelism_config(params.parallelism_config),
    concurrency_config(params.concurrency_config),
    metrics_reporter_(params.metrics_reporter),
    step_profiler_(params.profiling_debug_logging_config.torch_cuda_profiler_dir,
                   params.parallelism_config.world_rank) {
    {
        size_t device_id = params.parallelism_config.world_rank % params.parallelism_config.local_world_size;
        rtp_llm::initRuntime(device_id);
    }
    warmupNoBlockCopy();
    executor_.reset(new EmbeddingExecutor(params, handler));
    scheduler_.reset(
        new EmbeddingScheduler(model_config_, concurrency_config, params.runtime_config, metrics_reporter_));
    step_profiler_.configureFromConfig(params.profiling_debug_logging_config);

    (void)startLoop();
}

EmbeddingEngine::~EmbeddingEngine() {
    RTP_LLM_LOG_INFO("destory embedding engine");
    (void)stop();
}

void EmbeddingEngine::startTimelineProfiling(
    const std::string& trace_name, int start_step, int num_steps, bool enable_all_rank, bool profile_light) {
    if (enable_all_rank && parallelism_config.tp_size > 1) {
        throw std::invalid_argument("embedding profiling does not support broadcasting to all TP ranks");
    }
    step_profiler_.configure(true, trace_name, start_step, num_steps, profile_light);
}

absl::Status EmbeddingEngine::startLoop() {
    RTP_LLM_LOG_INFO("start embedding engine");
    running_     = true;
    loop_thread_ = std::thread(&EmbeddingEngine::loop, this);
    return absl::OkStatus();
}

absl::Status EmbeddingEngine::stop() {
    RTP_LLM_LOG_INFO("stop embedding engine");
    running_ = false;
    RETURN_IF_STATUS_ERROR(scheduler_->stop());
    if (loop_thread_.joinable()) {
        loop_thread_.join();
    }
    return absl::OkStatus();
}

void EmbeddingEngine::loop() {
    RTP_LLM_PROFILE_FUNCTION();
    RTP_LLM_LOG_INFO("loop begin");
    c10::InferenceMode inference_guard(true);
    auto               stop_profiler = c10::make_scope_exit([this] { step_profiler_.stop(); });
    while (running_) {
        auto status = step();
        if (!status.ok()) {
            RTP_LLM_LOG_ERROR("step running error: %s", status.ToString().c_str());
            THROW_IF_STATUS_ERROR(trySaveStepError());
        }
    }
}

std::shared_ptr<EmbeddingOutput> EmbeddingEngine::decode(th::Tensor                       token_ids,
                                                         th::Tensor                       token_type_ids,
                                                         th::Tensor                       input_lengths,
                                                         int64_t                          request_id,
                                                         std::optional<MultimodalFeature> multimodal_features,
                                                         std::optional<th::Tensor>        input_embeddings,
                                                         EmbeddingProfileConfig           profile_config) {
    auto input = std::make_shared<EmbeddingInput>(
        token_ids, token_type_ids, input_lengths, request_id, multimodal_features, input_embeddings);
    return decode(input, std::move(profile_config));
}

std::shared_ptr<EmbeddingOutput> EmbeddingEngine::decode(std::shared_ptr<EmbeddingInput> input,
                                                         EmbeddingProfileConfig          profile_config) {
    auto embedding_stream = std::make_shared<EmbeddingStream>(input, std::move(profile_config));
    embedding_stream->setMetricReporter(metrics_reporter_);
    THROW_IF_STATUS_ERROR(enqueue(embedding_stream));
    embedding_stream->waitFinish();
    return embedding_stream->embeddingOutput();
}

absl::Status EmbeddingEngine::trySaveStepError() const {
    return absl::UnimplementedError("can not save yet!");
}

absl::Status EmbeddingEngine::enqueue(EmbeddingStreamPtr streams) {
    return scheduler_->enqueue(streams);
}

absl::Status EmbeddingEngine::step() {
    cudaSyncAndCheck();
    RTP_LLM_LOG_DEBUG(__PRETTY_FUNCTION__);
    CHECK_AND_RETURN_REF(streams, scheduler_->scheduleNew());
    if (streams.empty()) {
        RTP_LLM_LOG_INFO("no query run and sleep");
        return absl::OkStatus();
    }
    if (!step_profiler_.enabled()) {
        for (const auto& stream : streams) {
            if (stream && stream->genTimeline()) {
                const auto& cfg       = stream->profileConfig();
                const int   num_steps = cfg.profile_step > 0 ? cfg.profile_step : 1;
                step_profiler_.configure(true, cfg.profile_trace_name, 0, num_steps, cfg.profile_light);
                break;
            }
        }
    }

    int64_t step_total_tokens = 0;
    for (const auto& stream : streams) {
        if (stream) {
            step_total_tokens += stream->inputLength();
        }
    }
    const int64_t step_request_count = static_cast<int64_t>(streams.size());
    running_query_len_.store(static_cast<int32_t>(step_request_count), std::memory_order_relaxed);
    struct RunningLenGuard {
        std::atomic<int32_t>& counter;
        ~RunningLenGuard() {
            counter.store(0, std::memory_order_relaxed);
        }
    } running_len_guard{running_query_len_};

    const auto step_start_tp = std::chrono::steady_clock::now();
    bool       step_ok       = false;
    {
        [[maybe_unused]] auto profile_step = step_profiler_.stepScope();
        try {
            auto status = executor_->process(streams);
            if (!status.ok()) {
                for (auto& stream : streams) {
                    stream->setError(status.ToString());
                    RTP_LLM_LOG_WARNING("error_stream_info: length: %d, exception: %s",
                                        stream->inputLength(),
                                        status.ToString().c_str());
                }
            } else {
                step_ok = true;
            }
        } catch (const exception& e) {
            std::string error_msg = e.what();
            RTP_LLM_LOG_WARNING("run engine failed, stream size: %d, error: %s", streams.size(), error_msg.c_str());
            for (auto& stream : streams) {
                stream->setError(error_msg);
                RTP_LLM_LOG_WARNING("error_stream_info: length: %d", stream->inputLength());
            }
            if (error_msg.find("CUDA Driver error") != string::npos || error_msg.find("CUDA error") != string::npos) {
                RTP_LLM_LOG_ERROR("detect CUDA error, do abort");
                abort();
            }
        }
        cudaSyncAndCheck();
    }
    if (step_ok) {
        const auto   step_end_tp = std::chrono::steady_clock::now();
        const double step_ms =
            std::chrono::duration<double, std::milli>(step_end_tp - step_start_tp).count();
        const int64_t completed_ms = currentTimeMs();
        std::lock_guard<std::mutex> lock(step_stats_mutex_);
        last_step_latency_ms_        = step_ms;
        iterate_count_              += 1;
        last_step_request_count_     = step_request_count;
        last_step_total_tokens_      = step_total_tokens;
        last_step_completed_time_ms_ = completed_ms;
    }
    return absl::OkStatus();
}

EmbeddingWorkerStatusSnapshot EmbeddingEngine::getWorkerStatusSnapshot() const {
    EmbeddingWorkerStatusSnapshot snapshot;
    snapshot.alive             = running_.load(std::memory_order_relaxed);
    snapshot.running_query_len = running_query_len_.load(std::memory_order_relaxed);
    snapshot.waiting_query_len = scheduler_ ? scheduler_->waitingStreamsSize() : 0;
    snapshot.dp_size           = parallelism_config.dp_size;
    snapshot.tp_size           = parallelism_config.tp_size;
    snapshot.dp_rank           = parallelism_config.dp_rank;
    snapshot.max_seq_len       = model_config_.max_seq_len;
    {
        std::lock_guard<std::mutex> lock(step_stats_mutex_);
        snapshot.step_latency_ms             = last_step_latency_ms_;
        snapshot.iterate_count               = iterate_count_;
        snapshot.last_step_request_count     = last_step_request_count_;
        snapshot.last_step_total_tokens      = last_step_total_tokens_;
        snapshot.last_step_completed_time_ms = last_step_completed_time_ms_;
    }
    return snapshot;
}

}  // namespace rtp_llm
