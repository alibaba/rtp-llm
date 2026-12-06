#include "rtp_llm/cpp/embedding_engine/EmbeddingEngine.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/models_py/bindings/NoBlockCopy.h"
#include "rtp_llm/cpp/utils/StatusUtil.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/utils/TorchCudaOom.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <c10/core/InferenceMode.h>
#include <c10/util/Exception.h>
#include <c10/util/ScopeExit.h>
#include <exception>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <utility>

#if defined(USING_CUDA) && USING_CUDA
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#elif defined(USING_ROCM) && USING_ROCM
#include <hip/hip_runtime.h>
#endif

using namespace std;
namespace rtp_llm {

namespace {

std::string toLowerCase(const std::string& input) {
    std::string lower = input;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return lower;
}

bool containsAnyMarker(const std::string& haystack, const char* const* markers, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (haystack.find(markers[i]) != std::string::npos) {
            return true;
        }
    }
    return false;
}

bool isRecoverableGpuOomMessage(const std::string& error_msg) {
    static constexpr std::array<const char*, 10> kOomMarkers = {
        "cuda out of memory",
        "cuda error: out of memory",
        "cuda runtime error: out of memory",
        "cudaerrormemoryallocation",
        "cublas_status_alloc_failed",
        "hip out of memory",
        "hip error: out of memory",
        "hip runtime error: out of memory",
        "hiperroroutofmemory",
        "trackerallocator failed to allocate",
    };
    return containsAnyMarker(toLowerCase(error_msg), kOomMarkers.data(), kOomMarkers.size());
}

bool isRecoverableGpuOomException(const std::exception& e) {
    return isTorchCudaOom(e) || isRecoverableGpuOomMessage(e.what() ? e.what() : "");
}

bool isFatalGpuRuntimeError(const std::string& error_msg) {
    static constexpr std::array<const char*, 5> kFatalMarkers = {
        "cuda driver error",
        "cuda error",
        "cuda runtime error",
        "hip error",
        "hip runtime error",
    };
    return containsAnyMarker(toLowerCase(error_msg), kFatalMarkers.data(), kFatalMarkers.size());
}

#if (defined(USING_CUDA) && USING_CUDA) || (defined(USING_ROCM) && USING_ROCM)
template<typename ErrorT, typename GetLastErrorFn, typename SyncFn, typename ErrStrFn>
void drainAndSyncStickyGpuOom(const char*    backend_name,
                              ErrorT         ok_code,
                              ErrorT         oom_code,
                              GetLastErrorFn get_last_error,
                              SyncFn         device_sync,
                              ErrStrFn       get_error_str) {
    constexpr int kMaxStickyErrorsToDrain = 16;
    for (int i = 0; i < kMaxStickyErrorsToDrain; ++i) {
        const ErrorT err = get_last_error();
        if (err == ok_code) {
            break;
        }
        if (err != oom_code) {
            RTP_LLM_LOG_ERROR("detect non-OOM sticky %s error after OOM (%d: %s), do abort",
                              backend_name,
                              static_cast<int>(err),
                              get_error_str(err));
            abort();
        }
    }
    const ErrorT sync_err = device_sync();
    if (sync_err == oom_code) {
        (void)get_last_error();
    } else if (sync_err != ok_code) {
        RTP_LLM_LOG_ERROR("%sDeviceSynchronize failed after OOM (%d: %s), do abort",
                          backend_name,
                          static_cast<int>(sync_err),
                          get_error_str(sync_err));
        abort();
    }
}
#endif

void clearStickyGpuOomState() {
#if defined(USING_CUDA) && USING_CUDA
    drainAndSyncStickyGpuOom(
        "CUDA", cudaSuccess, cudaErrorMemoryAllocation, cudaGetLastError, cudaDeviceSynchronize, cudaGetErrorString);
    try {
        c10::cuda::CUDACachingAllocator::emptyCache();
    } catch (const std::exception& cache_err) {
        RTP_LLM_LOG_WARNING("CUDACachingAllocator::emptyCache failed after OOM: %s", cache_err.what());
    }
#elif defined(USING_ROCM) && USING_ROCM
    drainAndSyncStickyGpuOom(
        "HIP", hipSuccess, hipErrorOutOfMemory, hipGetLastError, hipDeviceSynchronize, hipGetErrorString);
#endif
}

bool handleStepFailure(const std::list<EmbeddingStreamPtr>& streams,
                       const std::string&                   error_msg,
                       bool                                 recoverable_oom,
                       bool                                 overlap,
                       bool                                 sync_before_notify) {
    if (recoverable_oom) {
        RTP_LLM_LOG_WARNING(
            "detect recoverable GPU OOM in embedding step, isolating failed batch and resetting runtime state");
        // Drains sticky OOM and runs deviceSynchronize() so any overlapped reads
        // of RPC-owned inputs complete before setError() wakes the caller.
        clearStickyGpuOomState();
    } else {
        if (isFatalGpuRuntimeError(error_msg)) {
            RTP_LLM_LOG_ERROR("detect fatal GPU runtime error, do abort: %s", error_msg.c_str());
            abort();
        }
        if (overlap && sync_before_notify) {
            cudaSyncAndCheck();
        }
    }
    RTP_LLM_LOG_WARNING("run engine failed, stream size: %zu, error: %s", streams.size(), error_msg.c_str());
    for (const auto& stream : streams) {
        stream->setError(error_msg);
        RTP_LLM_LOG_WARNING("error_stream_info: length: %d", stream->inputLength());
    }
    return recoverable_oom;
}

}  // namespace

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
    scheduler_.reset(new EmbeddingScheduler(
        model_config_, concurrency_config, params.runtime_config, metrics_reporter_, params.fmha_config));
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
    if (inputs_on_current_stream && executor_->canOverlapTensorOutput()) {
        input->allow_stream_overlap = true;
        if ((multimodal_features && !multimodal_features->features.empty())
            || (input_embeddings && input_embeddings->is_cuda())) {
            input->producer_ready = runtimeCreateEvent();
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
    if (overlap) {
        for (const auto& stream : streams) {
            const auto& event = stream->embeddingInput()->producer_ready;
            if (event) {
                c10::impl::VirtualGuardImpl guard(event->device_type());
                event->block(guard.getStream(guard.getDevice()));
            }
        }
    } else {
        cudaSyncAndCheck();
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

    {
        [[maybe_unused]] auto profile_step = step_profiler_.stepScope();
        try {
            auto status = executor_->process(streams, overlap);
            if (!status.ok()) {
                const std::string error_msg = status.ToString();
                if (handleStepFailure(
                        streams, error_msg, isRecoverableGpuOomMessage(error_msg), overlap, /*sync_before_notify=*/true)) {
                    return absl::OkStatus();
                }
            }
        } catch (const exception& e) {
            const std::string error_msg = e.what() ? e.what() : "";
            if (handleStepFailure(
                    streams, error_msg, isRecoverableGpuOomException(e), overlap, /*sync_before_notify=*/true)) {
                return absl::OkStatus();
            }
        }
        if (overlap) {
            cudaCheckLastError();
        } else {
            cudaSyncAndCheck();
        }
    }
    return absl::OkStatus();
}

}  // namespace rtp_llm
