#include "rtp_llm/cpp/embedding_engine/EmbeddingEngine.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/models_py/bindings/NoBlockCopy.h"
#include "rtp_llm/cpp/utils/StatusUtil.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include <c10/core/DeviceGuard.h>
#include <c10/core/InferenceMode.h>
#include <c10/util/ScopeExit.h>
#include <exception>
#include <algorithm>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <set>
#include <utility>

using namespace std;
namespace rtp_llm {

EmbeddingEngine::EmbeddingEngine(const EngineInitParams& params, py::object handler):
    model_config_(params.model_config_),
    parallelism_config(params.parallelism_config),
    device_index_(params.parallelism_config.world_rank % params.parallelism_config.local_world_size),
    concurrency_config(params.concurrency_config),
    metrics_reporter_(params.metrics_reporter),
    step_profiler_(params.profiling_debug_logging_config.torch_cuda_profiler_dir,
                   params.parallelism_config.world_rank) {
    rtp_llm::initRuntime(device_index_);
#if USING_CUDA || USING_ROCM
    const c10::DeviceGuard device_guard(torch::Device(torch::kCUDA, device_index_));
#endif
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
        executor_->drainTensorOutput();
    }
    return absl::OkStatus();
}

void EmbeddingEngine::loop() {
    RTP_LLM_PROFILE_FUNCTION();
    RTP_LLM_LOG_INFO("loop begin");
#if USING_CUDA || USING_ROCM
    // The caller that initialized the runtime and this worker have separate current devices.
    const c10::DeviceGuard device_guard(torch::Device(torch::kCUDA, device_index_));
#endif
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
                                                         EmbeddingProfileConfig           profile_config,
                                                         bool                             inputs_on_current_stream) {
    auto input = std::make_shared<EmbeddingInput>(
        token_ids, token_type_ids, input_lengths, request_id, multimodal_features, input_embeddings);
#if USING_CUDA || USING_ROCM
    if (inputs_on_current_stream) {
        input->allow_stream_overlap = executor_->canOverlapTensorOutput();
        std::set<c10::DeviceIndex> producer_devices;
        if (input_embeddings && input_embeddings->is_cuda()) {
            producer_devices.insert(input_embeddings->get_device());
        }
        if (multimodal_features) {
            for (const auto& feature : multimodal_features->features) {
                if (feature.defined() && feature.is_cuda()) {
                    producer_devices.insert(feature.get_device());
                }
            }
        }
        for (const auto device : producer_devices) {
            const c10::DeviceGuard guard(torch::Device(torch::kCUDA, device));
            auto                   event = runtimeCreateEvent();
            if (device == device_index_) {
                input->producer_ready = std::move(event);
            } else {
                // A peer copy may read on the remote source device's own stream.
                event->synchronize();
            }
        }
    }
#endif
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
    RTP_LLM_LOG_DEBUG(__PRETTY_FUNCTION__);
    CHECK_AND_RETURN_REF(streams, scheduler_->scheduleNew());
    if (streams.empty()) {
        RTP_LLM_LOG_INFO("no query run and sleep");
        return absl::OkStatus();
    }
    const bool overlap = std::all_of(streams.begin(), streams.end(), [](const auto& stream) {
        return stream->embeddingInput()->allow_stream_overlap;
    });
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

    {
        [[maybe_unused]] auto profile_step = step_profiler_.stepScope();
        try {
            if (overlap) {
                for (const auto& stream : streams) {
                    const auto& event = stream->embeddingInput()->producer_ready;
                    if (event) {
                        c10::impl::VirtualGuardImpl guard(event->device_type());
                        event->block(guard.getStream(guard.getDevice()));
                    }
                }
            } else {
                // A legacy caller can enqueue tensors from any stream on the model device.
                // This also waits for opted-in producers when both kinds share a batch.
                cudaSyncAndCheck();
            }
            auto status = executor_->process(streams, overlap);
            if (!status.ok()) {
                // A failed batch can still have queued reads of RPC-owned inputs.
                cudaSyncAndCheck();
                for (auto& stream : streams) {
                    stream->setError(status.ToString());
                    RTP_LLM_LOG_WARNING("error_stream_info: length: %d, exception: %s",
                                        stream->inputLength(),
                                        status.ToString().c_str());
                }
            }
        } catch (const exception& e) {
            cudaSyncAndCheck();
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
        cudaCheckLastError();
    }
    return absl::OkStatus();
}

}  // namespace rtp_llm
