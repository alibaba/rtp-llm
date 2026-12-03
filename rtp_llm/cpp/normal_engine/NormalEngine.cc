#include "rtp_llm/cpp/distribute/CpuTpBroadcaster.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/engine_base/EngineBase.h"
#include "rtp_llm/cpp/normal_engine/NormalExecutor.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/normal_engine/NormalEngine.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPExecutor.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPTransport.h"
#include "rtp_llm/cpp/normal_engine/accuracy/AccuracyChecker.h"
#include "rtp_llm/cpp/normal_engine/accuracy/AttentionAccuracyCheckResourceRelease.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/utils/StatusUtil.h"
#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/PPScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/PDFusionCoordinatedScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/PDFusionRatioScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/BatchDecodeScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/telemetry/TelemetryRuntime.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/PPTopologyValidator.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheFactory.h"
#include "rtp_llm/cpp/engine_base/system_prompt/SystemPromptConstructor.h"
#include "rtp_llm/cpp/models/GenerationPrefillCudaGraphEligibility.h"
#include "rtp_llm/cpp/models/prefill_progress/PrefillProgress.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorFactory.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/DevicePin.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/utils/TorchCudaOom.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"
#include "autil/TimeUtility.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#include <c10/core/InferenceMode.h>
#include <c10/util/ScopeExit.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <list>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <thread>
#include <random>
#include <stdexcept>

#if USING_CUDA
#include "c10/cuda/CUDACachingAllocator.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"

#include "c10/cuda/CUDAGuard.h"
#endif

#ifdef __linux__
#include <malloc.h>
#endif

using namespace std;
namespace rtp_llm {

namespace {
// 释放glibc缓存的host内存，将其归还给操作系统
// 在模型加载完成后调用，可以显著减少常驻内存占用
void releaseHostMemoryCache() {
#ifdef __linux__
    // malloc_trim(0) 会释放所有可以释放的内存回操作系统
    // 这对于checkpoint加载后释放临时分配的大量CPU内存很重要
    int result = malloc_trim(0);
    RTP_LLM_LOG_INFO("Released host memory cache to OS (malloc_trim returned %d)", result);
#else
    RTP_LLM_LOG_DEBUG("malloc_trim not available on this platform");
#endif
}

bool shouldUseDeviceMallocKVCacheBacking(const PDSepConfig&      pd_sep_config,
                                         const CacheStoreConfig& cache_store_config,
                                         const KVCacheConfig&    kv_cache_config) {
    const bool remote_cache_gdr = kv_cache_config.enable_remote_cache;
    // Raw device allocation is required by PD cache-store RDMA and by the
    // KVCM RemoteCache GDR backend. Keep the PyTorch allocator for deployments
    // where neither registered-memory path is active.
    const bool pd_role = pd_sep_config.role_type == RoleType::PREFILL || pd_sep_config.role_type == RoleType::DECODE;
    const bool has_cache_store_server = pd_sep_config.cache_store_listen_port > 0
                                        || pd_sep_config.cache_store_rdma_listen_port > 0
                                        || pd_sep_config.remote_rpc_server_port > 0;
    const bool cache_store_rdma = pd_role && pd_sep_config.cache_store_rdma_mode
                                  && (cache_store_config.cache_store_rdma_mode || has_cache_store_server);
    return cache_store_rdma || remote_cache_gdr;
}

// Must keep the same parsing semantics as NormalExecutor::useDeviceInput()
// (RTP_LLM_DEVICE_INPUT == "1"); the guard below rejects combinations that
// the executor's device-input path cannot handle.
bool deviceInputEnabled() {
    const char* env = std::getenv("RTP_LLM_DEVICE_INPUT");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

#if USING_CUDA
size_t positiveDelta(size_t larger, size_t smaller) {
    return larger > smaller ? larger - smaller : 0;
}

class ScopedWarmUpCacheManagerBinding {
public:
    ScopedWarmUpCacheManagerBinding(ResourceContext& resource_context, std::shared_ptr<KVCacheManager> cache_manager):
        resource_context_(resource_context), previous_cache_manager_(resource_context.cache_manager) {
        resource_context_.cache_manager = std::move(cache_manager);
    }

    ~ScopedWarmUpCacheManagerBinding() {
        resource_context_.cache_manager = std::move(previous_cache_manager_);
    }

    ScopedWarmUpCacheManagerBinding(const ScopedWarmUpCacheManagerBinding&)            = delete;
    ScopedWarmUpCacheManagerBinding& operator=(const ScopedWarmUpCacheManagerBinding&) = delete;

private:
    ResourceContext&                resource_context_;
    std::shared_ptr<KVCacheManager> previous_cache_manager_;
};

std::shared_ptr<KVCacheManager> createGenerationPrefillCudaGraphWarmUpCacheManager(const EngineInitParams& params) {
    auto cache_config = CacheConfigCreator::createWarmupConfig(
        params.model_config_, params.parallelism_config, params.kv_cache_config, /*gen_num_per_cycle=*/0);

    RTP_LLM_CHECK_WITH_INFO(cache_config.seq_size_per_block > 0,
                            "generation prefill CUDA graph warmup requires a positive KV block size");

    // This temporary pool only supplies the KV tensor bound into the captured
    // model. The warmup config publishes complete per-group capacities before
    // KVCacheManager allocates the reserved block 0, as in decode warmup.
    auto cache_manager = std::make_shared<KVCacheManager>(cache_config, /*warmup=*/true);
    RTP_LLM_CHECK_WITH_INFO(cache_manager->init(), "init generation prefill CUDA graph warmup KV cache manager failed");
    return cache_manager;
}

std::mutex warmup_memory_tracker_mutex;

class WarmupMemoryTracker {
public:
    WarmupMemoryTracker(): lock_(warmup_memory_tracker_mutex), device_(at::cuda::current_device()) {
        baseline_free_bytes_ = getGpuExecStatus().device_memory_status.free_bytes;
        const auto stats     = c10::cuda::CUDACachingAllocator::getDeviceStats(device_);
        baseline_allocated_  = stats.allocated_bytes[0].current;
        baseline_reserved_   = stats.reserved_bytes[0].current;
        c10::cuda::CUDACachingAllocator::resetPeakStats(device_);
    }

    size_t maxConsumedBytes() const {
        at::cuda::CUDAGuard device_guard(device_);
        const size_t        current_free_bytes = getGpuExecStatus().device_memory_status.free_bytes;
        const auto          stats              = c10::cuda::CUDACachingAllocator::getDeviceStats(device_);

        const auto positive_delta = [](int64_t peak, int64_t baseline) -> size_t {
            return peak > baseline ? static_cast<size_t>(peak - baseline) : 0;
        };
        const size_t driver_consumed = baseline_free_bytes_ - std::min(baseline_free_bytes_, current_free_bytes);
        const size_t allocated_peak  = positive_delta(stats.allocated_bytes[0].peak, baseline_allocated_);
        const size_t reserved_peak   = positive_delta(stats.reserved_bytes[0].peak, baseline_reserved_);
        return std::max({driver_consumed, allocated_peak, reserved_peak});
    }

private:
    // PyTorch peak stats are device-global. Serialize the new startup-warmup trackers so one
    // engine cannot reset another engine's in-flight measurement.
    std::unique_lock<std::mutex> lock_;
    c10::DeviceIndex             device_;
    size_t                       baseline_free_bytes_ = 0;
    int64_t                      baseline_allocated_  = 0;
    int64_t                      baseline_reserved_   = 0;
};
#endif
#if USING_CUDA
constexpr size_t kMiB = 1024 * 1024;

void preallocateTorchCudaPoolForPrefill(RoleType role_type, int device_id, const RuntimeConfig& config) {
    if (role_type != RoleType::PREFILL) {
        return;
    }

    const int64_t max_mb    = config.torch_cuda_pool_prealloc_mb;
    const int64_t safety_mb = config.torch_cuda_pool_prealloc_safety_mb;
    RTP_LLM_CHECK_WITH_INFO(max_mb >= -1 && safety_mb >= 0, "invalid Torch CUDA pool preallocation config");
    if (max_mb == 0) {
        return;
    }

    c10::cuda::CUDAGuard device_guard(device_id);
    const size_t cuda_free = getGpuExecStatus().device_memory_status.free_bytes;

    // Match large_segment_size_mb=1024: never let allocator rounding consume the safety margin.
    constexpr int64_t allocation_granularity_mb = 1024;
    int64_t target_mb = std::max<int64_t>(0, static_cast<int64_t>(cuda_free / kMiB) - safety_mb);
    if (max_mb > 0) {
        target_mb = std::min(target_mb, max_mb);
    }
    target_mb = target_mb / allocation_granularity_mb * allocation_granularity_mb;
    if (target_mb == 0) {
        RTP_LLM_LOG_WARNING("skip Torch CUDA pool preallocation: free=%zu MiB safety=%ld MiB",
                            cuda_free / kMiB,
                            safety_mb);
        return;
    }

    const int64_t target_bytes = target_mb * static_cast<int64_t>(kMiB);
    {
        auto buffer = torch::empty(
            {target_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device_id));
    }

    const auto stats        = c10::cuda::CUDACachingAllocator::getDeviceStats(device_id);
    const auto cached_bytes = stats.reserved_bytes[0].current - stats.allocated_bytes[0].current;
    RTP_LLM_CHECK_WITH_INFO(cached_bytes >= target_bytes,
                            "Torch CUDA pool preallocation failed: target=%ld MiB cached=%ld MiB",
                            target_mb,
                            cached_bytes / static_cast<int64_t>(kMiB));
    RTP_LLM_LOG_INFO("Torch CUDA pool ready: device=%d target=%ld MiB cached=%ld MiB free_before=%zu MiB "
                     "safety=%ld MiB",
                     device_id,
                     target_mb,
                     cached_bytes / static_cast<int64_t>(kMiB),
                     cuda_free / kMiB,
                     safety_mb);
}
#endif
}  // anonymous namespace

int NormalEngine::calculateReserveStep(const EngineInitParams& params) {
    const auto main_reserve = params.sp_config.speculativeReserveStep();
    if (params.sp_config.type == SP_TYPE_NONE || params.parallelism_config.pp_size <= 1) {
        return static_cast<int>(main_reserve);
    }
    /** PP verifies the current proposals, commits accepted tokens, then proposes again
     * from the new anchor in the same round. Cover both windows without adding them
     * to main's existing reserve (including DSpARK's 3 * gamma). PP rejects stream-async;
     * enabling it would require accounting for stale host length separately. */
    const int64_t pp_reserve = 2 * params.sp_config.gen_num_per_cycle + 1;
    RTP_LLM_CHECK_WITH_INFO(pp_reserve <= std::numeric_limits<int>::max(),
                            "PP speculative reserve exceeds int range: %lld",
                            static_cast<long long>(pp_reserve));
    return static_cast<int>(std::max(main_reserve, static_cast<size_t>(pp_reserve)));
}

NormalEngine::NormalEngine(const EngineInitParams&                       params,
                           std::unique_ptr<ProposeModelEngineInitParams> propose_params):
    EngineBase(params),
    model_config_(params.model_config_),
    parallelism_config(params.parallelism_config),
    runtime_config(params.runtime_config),
    eplb_config(params.eplb_config),
    pd_sep_config(params.pd_sep_config),
    profiling_debug_logging_config(params.profiling_debug_logging_config),
    kv_cache_config(params.kv_cache_config),
    cache_store_config(params.cache_store_config),
    sp_config(params.sp_config),
    metrics_reporter_(params.metrics_reporter),
    propose_params_(std::move(propose_params)),
    step_profiler_(params.profiling_debug_logging_config.torch_cuda_profiler_dir,
                   params.parallelism_config.world_rank) {
    RTP_LLM_LOG_INFO(__PRETTY_FUNCTION__);
    PrefillProgressScope::initialize(runtime_config.prefill_progress_slot.c_str());
    // As in PyWrappedModel, failed construction must release Python references under the GIL.
    auto cleanup_on_failure = [](NormalEngine* engine) noexcept {
        if (engine->custom_output_selector_) {
            py::gil_scoped_acquire gil;
            engine->custom_output_selector_ = py::object();
        }
    };
    std::unique_ptr<NormalEngine, decltype(cleanup_on_failure)> construction_guard(this, cleanup_on_failure);
    resource_context_.defer_grammar_to_pp_tail = parallelism_config.pp_size > 1 && parallelism_config.pp_rank == 0;
    if (params.py_model && !params.py_model.is_none()) {
        py::gil_scoped_acquire gil;
        if (py::hasattr(params.py_model, "custom_output_handler")) {
            custom_output_selector_ = params.py_model.attr("custom_output_handler").attr("select_token_position");
        }
    }
    // Reject an explicitly requested generation-prefill/speculative combination
    // on PDFUSION before warmup or runner creation. The shared request predicate
    // excludes roles that ignore this feature. Do not gate on full runner
    // ownership, which also excludes speculative wrappers and would hide a
    // PDFUSION conflict. Python defers this execution-mode check to C++.
    if (isGenerationPrefillCudaGraphRequested(params.hw_kernel_config, parallelism_config.role_type)) {
        RTP_LLM_CHECK_WITH_INFO(
            supportsGenerationPrefillCudaGraphExecutionMode(sp_config.type, propose_params_ != nullptr),
            "GENERATION_PREFILL_CAPTURE_CONFIG does not support speculative execution in the first version; "
            "remove the generation-prefill configuration when using speculative execution on PDFUSION (type=%s)",
            SpeculativeExecutionConfig::to_string(sp_config.type).c_str());
    }
    if (!model_config_.output_vocab_ids.empty()) {
        RTP_LLM_CHECK_WITH_INFO(sp_config.type == SP_TYPE_NONE,
                                "output vocabulary pruning does not support speculative, MTP, or EAGLE engines");
        RTP_LLM_CHECK_WITH_INFO(!runtime_config.warm_up_with_loss,
                                "output vocabulary pruning does not support warm_up_with_loss");
        // forwardPostLayersLastHidden (prefill CP) is a second lm_head exit that does not
        // narrow P-wide logits down to the output vocabulary width, so padded zero columns
        // would reach sampling. Reject the combination until that path narrows as well.
        RTP_LLM_CHECK_WITH_INFO(!parallelism_config.prefill_cp_config.is_enabled(),
                                "output vocabulary pruning does not support prefill context parallelism");
        // publishNormalDeviceState stores sampler token ids as the next step's device
        // input without restoration; under pruning those are compact ids, which would
        // be fed to the embedding lookup as-is. Reject until that path restores them.
        RTP_LLM_CHECK_WITH_INFO(!deviceInputEnabled(),
                                "output vocabulary pruning does not support device-input mode (RTP_LLM_DEVICE_INPUT)");
        const auto& output_vocab_ids = model_config_.output_vocab_ids;
        RTP_LLM_CHECK_WITH_INFO(std::is_sorted(output_vocab_ids.begin(), output_vocab_ids.end())
                                    && std::adjacent_find(output_vocab_ids.begin(), output_vocab_ids.end())
                                           == output_vocab_ids.end(),
                                "output_vocab_ids must be strictly ascending and deduplicated");
        RTP_LLM_CHECK_WITH_INFO(output_vocab_ids.front() >= 0 && output_vocab_ids.back() < model_config_.vocab_size,
                                "output_vocab_ids must be within [0, vocab_size)");
        RTP_LLM_CHECK_WITH_INFO(model_config_.output_vocab_padded_size >= static_cast<int64_t>(output_vocab_ids.size()),
                                "output_vocab_padded_size must be >= output_vocab_ids.size()");
    }
    if (propose_params_) {
        RTP_LLM_CHECK_WITH_INFO(sp_config.type == propose_params_->sp_type,
                                "speculative type mismatch: config=%s proposal=%s",
                                SpeculativeExecutionConfig::to_string(sp_config.type).c_str(),
                                SpeculativeExecutionConfig::to_string(propose_params_->sp_type).c_str());
        RTP_LLM_CHECK_WITH_INFO(sp_config.gen_num_per_cycle >= 0,
                                "speculative gen_num_per_cycle must be non-negative: %lld",
                                static_cast<long long>(sp_config.gen_num_per_cycle));
        RTP_LLM_CHECK_WITH_INFO(static_cast<uint64_t>(sp_config.gen_num_per_cycle)
                                    == propose_params_->gen_num_per_circle,
                                "speculative gamma mismatch: config=%lld proposal=%zu",
                                static_cast<long long>(sp_config.gen_num_per_cycle),
                                propose_params_->gen_num_per_circle);
    }
    reserve_step_ = calculateReserveStep(params);
    RTP_LLM_LOG_INFO("normal engine speculative reserve_step is %d", reserve_step_);
#if !USING_CUDA
    // On ROCm, this constructor runs on a gRPC handler thread that defaults to
    // GPU 0. Set the correct device so all GPU allocations (KV cache, etc.) go
    // to the right device.  The guard is scoped to the constructor body.
    c10::DeviceGuard ctor_device_guard(
        c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(parallelism_config.local_rank)));
    RTP_LLM_LOG_INFO("ROCm NormalEngine ctor: set device to %d", parallelism_config.local_rank);
#endif

    std::optional<WarmUpResult> warm_up_result = std::nullopt;
#if USING_CUDA
    if (runtime_config.warm_up && (!model_config_.mm_model_config.is_multimodal)) {
        // warm up
        RTP_LLM_LOG_INFO("warm up (max_context_batch_size %d, max_seq_len %d calculate_loss %d) query begin",
                         runtime_config.fifo_scheduler_config.max_context_batch_size,
                         model_config_.max_seq_len,
                         int(runtime_config.warm_up_with_loss));
        ScopedKmonMetricsSuppression suppress_warmup_metrics;
        warm_up_result = warmUp(params);
        RTP_LLM_LOG_INFO(
            "warm up done, max runtime used memory: %ld bytes (%ld MiB), device reserved memory: %ld bytes (%ld MiB)",
            warm_up_result->max_used_memory,
            warm_up_result->max_used_memory / 1024 / 1024,
            warm_up_result->device_reserved_bytes,
            warm_up_result->device_reserved_bytes / 1024 / 1024);
    } else {
        RTP_LLM_LOG_INFO("skip warm up.");
    }
#else
    RTP_LLM_LOG_INFO("skip warm up on non-CUDA platform.");
#endif
    if (params.hw_kernel_config.enable_dynamic_decode_backend) {
        auto gate_result = runAttentionAccuracyCheck(params);
        if (!gate_result.ok()) {
            RTP_LLM_FAIL("dynamic decode precision gate failed: %s", gate_result.status().ToString().c_str());
        }
        dynamic_decode_gate_enabled_ = gate_result.value();
    }
    initCacheManager(warm_up_result);
    RTP_LLM_LOG_INFO("create cache manager done");

    initExecutor(params);

    RTP_LLM_LOG_INFO("create normal executor done");

    // 释放模型加载过程中使用的临时host内存
    // 此时checkpoint已加载完成，可以将glibc缓存的内存归还给操作系统
    releaseHostMemoryCache();

    initScheduler();
    (void)construction_guard.release();
}

void NormalEngine::initExecutor(const EngineInitParams& params) {
    if (parallelism_config.pp_size > 1) {
        executor_.reset(new PPExecutor(
            params,
            resource_context_.cache_manager,
            false,
            [this]() { step_profiler_.startStep(); },
            [this]() { step_profiler_.finishStep(); },
            propose_params_.get()));
    } else if (sp_config.type != SP_TYPE_NONE) {
        auto mtp_executor = std::make_unique<MtpExecutor>(
            params, propose_params_, resource_context_.cache_manager, kv_cache_group_num_);
        mtp_executor->setModelForwardCallbacks([this]() { step_profiler_.startStep(); },
                                               [this]() { step_profiler_.finishStep(); });
        executor_ = std::move(mtp_executor);
    } else {
        executor_.reset(new NormalExecutor(
            params,
            resource_context_.cache_manager,
            false,
            false,
            0,
            [this]() { step_profiler_.startStep(); },
            [this]() { step_profiler_.finishStep(); },
            true,
            false,
            dynamic_decode_gate_enabled_));
    }
    serving_device_health_ = executor_->servingDeviceHealth();
}

void NormalEngine::initScheduler() {
    const auto& fifo           = runtime_config.fifo_scheduler_config;
    const auto  cadence_config = PDFusionCadenceConfig::fromEnv();
    if (cadence_config.usesCoordinator(fifo.pdfusion_coord_mode, fifo.pdfusion_scheduler_mode)) {
        const bool decode_async = PDFusionCadenceConfig::decodeAsyncFromEnv();
        RTP_LLM_CHECK_WITH_INFO(
            pd_sep_config.role_type == RoleType::PDFUSION && parallelism_config.tp_size == 1
                && (parallelism_config.dp_size == 2 || parallelism_config.dp_size == 4 || parallelism_config.dp_size == 8)
                && parallelism_config.ep_size == parallelism_config.dp_size && parallelism_config.pp_size == 1
                && parallelism_config.world_size == parallelism_config.dp_size
                && parallelism_config.local_world_size == parallelism_config.dp_size
                && !parallelism_config.prefill_cp_config.is_enabled()
                && (!propose_params_ || sp_config.type == SP_TYPE_MTP || sp_config.type == SP_TYPE_DSPARK)
                && !runtime_config.use_batch_decode_scheduler && fifo.prefill_chunk_size == 0
                && (!deviceInputEnabled() || decode_async),
            "global cadence requires single-host synchronous TP1/DP2/EP2, TP1/DP4/EP4, or TP1/DP8/EP8 PDFUSION without chunked prefill");
        auto* normal = dynamic_cast<NormalExecutor*>(executor_.get());
        auto* mtp    = dynamic_cast<MtpExecutor*>(executor_.get());
        RTP_LLM_CHECK_WITH_INFO(
            (normal && normal->supportsCoordinatedSchedule(decode_async))
                || (mtp && mtp->supportsCoordinatedSchedule(decode_async)),
            "global cadence requires synchronous host dispatch; MTP supports 1..4 and dense DSpARK supports 1..8 draft tokens");
        RTP_LLM_CHECK_WITH_INFO(!fifo.pdfusion_coord_group_id.empty(),
                                "global cadence requires an internally initialized control group");
        coordinated_decode_async_           = decode_async;
        coordinated_async_decode_in_flight_ = false;
        scheduler_.reset(new PDFusionCoordinatedScheduler(
            runtime_config,
            model_config_,
            pd_sep_config,
            parallelism_config,
            resource_context_.cache_manager,
            metrics_reporter_,
            propose_params_ ? static_cast<int>(sp_config.gen_num_per_cycle) : 0,
            cadence_config,
            !propose_params_ ? PDFusionSpecMode::NONE :
                               (sp_config.type == SP_TYPE_DSPARK ? PDFusionSpecMode::DSPARK : PDFusionSpecMode::MTP),
            decode_async));
        RTP_LLM_LOG_INFO("create global PDFUSION cadence scheduler, group=%s", fifo.pdfusion_coord_group_id.c_str());
        return;
    }
    const auto pdfusion_scheduler_mode =
        parsePDFusionSchedulerMode(runtime_config.fifo_scheduler_config.pdfusion_scheduler_mode);
    if (pdfusion_scheduler_mode == PDFusionSchedulerMode::UNKNOWN) {
        RTP_LLM_LOG_WARNING("unknown pdfusion_scheduler_mode [%s], expected '' or 'ratio'; mode will be ignored",
                            runtime_config.fifo_scheduler_config.pdfusion_scheduler_mode.c_str());
    }
    if (parallelism_config.pp_size > 1) {
        if (pdfusion_scheduler_mode == PDFusionSchedulerMode::RATIO) {
            RTP_LLM_LOG_WARNING(
                "pdfusion_scheduler_mode [ratio] is ignored because pipeline parallelism uses PPScheduler");
        }
        scheduler_.reset(new PPScheduler(runtime_config,
                                         model_config_,
                                         pd_sep_config,
                                         parallelism_config,
                                         sp_config,
                                         resource_context_.cache_manager,
                                         metrics_reporter_));
        RTP_LLM_LOG_INFO("create pipeline parallel scheduler done");
    } else if (runtime_config.use_batch_decode_scheduler && pd_sep_config.role_type != RoleType::DECODE) {
        scheduler_.reset(new BatchDecodeScheduler(
            runtime_config, resource_context_.cache_manager, metrics_reporter_, parallelism_config.dp_rank));
        RTP_LLM_LOG_INFO("create batch decode scheduler done");
    } else if (pdfusion_scheduler_mode == PDFusionSchedulerMode::RATIO
               && pd_sep_config.role_type == RoleType::PDFUSION) {
        scheduler_.reset(new PDFusionRatioScheduler(runtime_config,
                                                    model_config_,
                                                    pd_sep_config,
                                                    parallelism_config,
                                                    resource_context_.cache_manager,
                                                    metrics_reporter_));
        RTP_LLM_LOG_INFO("create pdfusion ratio scheduler done");
    } else {
        if (pdfusion_scheduler_mode == PDFusionSchedulerMode::RATIO) {
            RTP_LLM_LOG_WARNING("pdfusion_scheduler_mode [ratio] is ignored because role_type [%d] is not PDFUSION",
                                static_cast<int>(pd_sep_config.role_type));
        }
        scheduler_.reset(new FIFOScheduler(runtime_config,
                                           model_config_,
                                           pd_sep_config,
                                           parallelism_config,
                                           resource_context_.cache_manager,
                                           metrics_reporter_));
        RTP_LLM_LOG_INFO("create fifo scheduler done");
    }
}

NormalEngine::~NormalEngine() {
    RTP_LLM_LOG_INFO("destory normal engine");
    (void)stop();
    if (custom_output_selector_) {
        py::gil_scoped_acquire gil;
        custom_output_selector_ = py::object();
    }
}

size_t NormalEngine::warmUpReservedBlockCount(size_t seq_len, size_t reserve_tokens, size_t tokens_per_block) {
    RTP_LLM_CHECK_WITH_INFO(tokens_per_block > 0, "decode warmup tokens_per_block must be positive");
    RTP_LLM_CHECK_WITH_INFO(reserve_tokens <= std::numeric_limits<size_t>::max() - seq_len,
                            "decode warmup token count overflow: seq_len=%zu reserve_tokens=%zu",
                            seq_len,
                            reserve_tokens);
    const size_t reserved_tokens = seq_len + reserve_tokens;
    return reserved_tokens / tokens_per_block + (reserved_tokens % tokens_per_block != 0);
}

absl::StatusOr<GenerateStreamPtr> NormalEngine::preRun(const std::shared_ptr<GenerateInput>& generate_input,
                                                       preRunMode                            mode) {
    c10::InferenceMode inference_guard(true);

    // Chunked activation warmup is handled by runPrefillWarmupShape(). All preRun callers
    // require whole-segment semantics.
    RuntimeConfig stream_runtime_config                            = runtime_config;
    stream_runtime_config.fifo_scheduler_config.prefill_chunk_size = 0;

    auto       stream       = std::make_shared<NormalGenerateStream>(generate_input,
                                                         model_config_,
                                                         stream_runtime_config,
                                                         resource_context_,
                                                         nullptr,
                                                         0,
                                                         mode == preRunMode::prefill_warm_up);
    const auto reserve_step = reserveStepForStream(stream->generateConfig()->isPrefillOnly());
    stream->setReserveStep(reserve_step);
    if (mode == preRunMode::decode_warm_up) {
        stream->setIsContextStream(false);
        const size_t seq_size_per_block = model_config_.attn_config.tokens_per_block;
        const size_t reserved_blocks = warmUpReservedBlockCount(stream->seqLength(), reserve_step, seq_size_per_block);
        stream->fakeInitKVBlock(reserved_blocks);
    } else if (mode == preRunMode::prefill_warm_up && resource_context_.cache_manager) {
        // Generation-prefill CUDA Graph capture needs a temporary real KV pool, while the
        // framework warmup stream deliberately does not allocate request KV
        // blocks. Keep the model-level KV tensor and per-request block table
        // paired by routing every logical warmup block to reserved block zero.
        // This preserves the max-length eager warmup used for memory sizing
        // without consuming or publishing any real cache block.
        const size_t seq_size_per_block = resource_context_.cache_manager->cacheConfig().seq_size_per_block;
        RTP_LLM_CHECK_WITH_INFO(seq_size_per_block > 0,
                                "generation prefill CUDA graph warmup requires a positive KV block size");
        const size_t reserved_blocks = (stream->seqLength() + seq_size_per_block - 1) / seq_size_per_block;
        stream->fakeInitKVBlock(reserved_blocks);
    } else if (mode == preRunMode::build_system_prompt) {
        THROW_IF_STATUS_ERROR(stream->initKVBlock());
        THROW_IF_STATUS_ERROR(stream->streamCacheResource().waitForAllocatorLoad());
    }
    ScheduleOutput schedule_output{{stream}};
    if (parallelism_config.pp_size > 1) {
        auto* pp_executor = static_cast<PPExecutor*>(executor_.get());
        if (mode == preRunMode::build_system_prompt) {
            /** This direct execution bypasses PPScheduler, so it owns the corresponding PP inflight reference. */
            stream->setPPInflight();
        }
        THROW_IF_STATUS_ERROR(pp_executor->process(schedule_output));
        if (mode == preRunMode::build_system_prompt) {
            pp_executor->drainPendingResults();

            /** Retire tail state before reusing the request ID. Control-only cleanup runs no model and returns no
             * result. */
            ScheduleOutput cleanup_output{{}, {stream->streamId()}};
            THROW_IF_STATUS_ERROR(pp_executor->process(cleanup_output));
            if (stream->hasError()) {
                RTP_LLM_FAIL("build system prompt failed: %s", stream->stopReason().c_str());
            }
        }
    } else {
        THROW_IF_STATUS_ERROR(executor_->process(schedule_output));
    }
#if USING_CUDA
    if (mode == preRunMode::build_system_prompt) {
        // Keep the stream and its execution buffers alive until the resident KV writes finish.
        cudaDeviceSynchronize();
    }
#endif
    return stream;
}

absl::StatusOr<GenerateStreamPtr>
NormalEngine::runPrefillWarmupShape(const std::shared_ptr<GenerateInput>& generate_input,
                                    const ResourceContext&                resource_context,
                                    int                                   reuse_length,
                                    int64_t                               token_budget) {
    c10::InferenceMode inference_guard(true);

    const int block_size = model_config_.attn_config.tokens_per_block;
    if (block_size <= 0) {
        return absl::InvalidArgumentError("prefill warmup requires a positive KV block size");
    }

    RuntimeConfig stream_runtime_config                            = runtime_config;
    stream_runtime_config.fifo_scheduler_config.prefill_chunk_size = token_budget;
    auto stream                                                    = std::make_shared<NormalGenerateStream>(
        generate_input, model_config_, stream_runtime_config, resource_context, nullptr, 0, true);
    stream->setIsFakeStream(true);
    if (token_budget > 0 && !stream->chunkedPrefillEnabled()) {
        return absl::FailedPreconditionError("chunked prefill warmup stream is not chunk-enabled");
    }
    if (reuse_length < 0 || reuse_length >= stream->seqLength() || reuse_length % block_size != 0) {
        return absl::InvalidArgumentError("prefill warmup reuse length is invalid or not block-aligned");
    }

    stream->setReuseLength(reuse_length);
    // Each temporary pool has two physical blocks. Alias the logical prompt table to
    // block 1 so readers such as QSA can exercise paged attention with a valid block ID.
    const size_t reserved_blocks = (static_cast<size_t>(stream->seqLength()) + block_size - 1) / block_size;
    stream->fakeInitKVBlock(reserved_blocks, 1);

    std::list<GenerateStreamPtr> streams{stream};
    if (token_budget <= 0) {
        RETURN_IF_STATUS_ERROR(executor_->process(ScheduleOutput{streams}));
        return stream;
    }

    stream->enableWarmupChunkWindow();
    while (true) {
        const int64_t remaining = static_cast<int64_t>(stream->seqLength()) - stream->reuseLength();
        const int64_t grant     = computeChunkGrant(token_budget, stream->currentBatchSize(), remaining, block_size);
        if (grant <= 0) {
            return absl::InvalidArgumentError(
                "chunked prefill warmup shape cannot make progress within the global token budget");
        }
        stream->setChunkSize(static_cast<int>(grant));

        RETURN_IF_STATUS_ERROR(executor_->process(ScheduleOutput{streams}));
        if (stream->isLastChunk()) {
            return stream;
        }
        stream->advanceChunk();
        if (stream->hasError()) {
            return absl::InternalError(stream->stopReason());
        }
    }
}

std::shared_ptr<KVCacheManager> NormalEngine::createWarmupCacheManager() {
    const int cache_gen_num_per_cycle =
        sp_config.type != SP_TYPE_NONE ? static_cast<int>(sp_config.gen_num_per_cycle) : 0;
    // Use the same cache geometry as real inference, including independent
    // pools and kernel page overrides. The warmup helper assigns the small
    // temporary capacity needed by fake streams.
    auto cache_config = CacheConfigCreator::createWarmupConfig(
        model_config_, parallelism_config, kv_cache_config, cache_gen_num_per_cycle);
    ParallelismConfig temp_parallelism_config;
    RuntimeConfig     temp_runtime_config;
    auto              cache_manager = make_shared<KVCacheManager>(
        cache_config, true, nullptr, KVCacheConfig{}, temp_parallelism_config, temp_runtime_config);
    if (!cache_manager->init()) {
        RTP_LLM_FAIL("init warmup kv cache manager failed");
    }
    return cache_manager;
}

int64_t NormalEngine::getLastScheduleTime() {
    return scheduler_->lastScheduleTime();
}

WarmUpResult NormalEngine::warmUp(const EngineInitParams& params) {
    if (runtime_config.use_batch_decode_scheduler) {
        RTP_LLM_CHECK_WITH_INFO(parallelism_config.pp_size == 1,
                                "batch decode scheduler warmup does not support pipeline parallelism");
        if (runtime_config.batch_decode_scheduler_config.batch_decode_scheduler_warmup_type == 0) {
            return decodeWarmUp(params);
        } else {
            return prefillWarmUp(params);
        }
    }
    if (pd_sep_config.role_type == RoleType::PDFUSION || pd_sep_config.role_type == RoleType::PREFILL) {
        return prefillWarmUp(params);
    } else if (pd_sep_config.role_type == RoleType::DECODE) {
        return decodeWarmUp(params);
    } else {
        RTP_LLM_CHECK_WITH_INFO(false, "invalid role type");
        return {};
    }
}

std::shared_ptr<GenerateInput> NormalEngine::makeFakeInput(size_t seq_len) {
    std::shared_ptr<GenerateInput> fake_input = make_shared<GenerateInput>();
    fake_input->generate_config               = make_shared<GenerateConfig>();
    size_t token_size                         = model_config_.embedding_size ?
                                                    std::min(model_config_.embedding_size, model_config_.vocab_size) :
                                                    model_config_.vocab_size;
    fake_input->input_ids              = torch::randint(0, (int64_t)token_size, {(int64_t)seq_len}, torch::kInt32);
    fake_input->begin_time_us          = autil::TimeUtility::currentTimeInMicroSeconds();
    fake_input->generate_config->top_k = 1;

    return fake_input;
}

size_t NormalEngine::getWarmUpInputLength() const {
    const auto max_seq_len  = static_cast<size_t>(model_config_.max_seq_len);
    const auto reserve_step = reserve_step_ > 0 ? static_cast<size_t>(reserve_step_) : 0;
    const auto input_len    = warmUpInputLength(max_seq_len, reserve_step);
    if (reserve_step > 0) {
        RTP_LLM_LOG_INFO("framework warm up input len adjusted by speculative reserve_step, "
                         "max_seq_len=%zu, reserve_step=%zu, input_len=%zu",
                         max_seq_len,
                         reserve_step,
                         input_len);
    }
    return input_len;
}

WarmUpResult NormalEngine::prefillWarmUp(const EngineInitParams& params) {
#if !USING_CUDA
    RTP_LLM_FAIL("prefillWarmUp is not supported on non-CUDA platforms");
    return {};
#else
    const int64_t token_budget = runtime_config.fifo_scheduler_config.prefill_chunk_size;
    const bool    use_global_budget_warmup =
        token_budget > 0 && !runtime_config.warm_up_with_loss;
    const int64_t token_heavy_seq_len = std::max<int64_t>(1, static_cast<int64_t>(getWarmUpInputLength()));
    const int64_t max_batch_tokens    = runtime_config.fifo_scheduler_config.max_batch_tokens_size;
    int64_t       warmup_batch_size   = runtime_config.fifo_scheduler_config.max_context_batch_size;
    if (max_batch_tokens > 0 && warmup_batch_size > 1) {
        warmup_batch_size =
            std::max<int64_t>(1, std::min<int64_t>(warmup_batch_size, max_batch_tokens / token_heavy_seq_len));
    }

    auto fake_input                                   = makeFakeInput(static_cast<size_t>(token_heavy_seq_len));
    fake_input->generate_config->num_return_sequences = use_global_budget_warmup ? 1 : warmup_batch_size;
    fake_input->generate_config->calculate_loss = int(runtime_config.warm_up_with_loss);
    if (!use_global_budget_warmup) {
        const bool generation_prefill_cuda_graph_requested =
            shouldCreateGenerationPrefillCudaGraph(params.hw_kernel_config,
                                                   /*allow_cuda_graph=*/parallelism_config.pp_size == 1,
                                                   /*primary_graph_is_prefill=*/false,
                                                   params.parallelism_config.role_type,
                                                   params.sp_config.type);
        // Sparse MLA CP eager warmup also plans and gathers paged KV.
        const bool cp_sparse_warmup = params.parallelism_config.prefill_cp_config.is_enabled()
                                      && params.model_config_.attn_config.is_sparse
                                      && params.model_config_.attn_config.use_mla;
        if (!generation_prefill_cuda_graph_requested && !cp_sparse_warmup) {
            if (parallelism_config.pp_size > 1) {
                executor_.reset(new PPExecutor(params, nullptr, true));
            } else {
                executor_.reset(new NormalExecutor(params, nullptr, true, false, 0));
            }
            THROW_IF_STATUSOR_ERROR(preRun(fake_input, preRunMode::prefill_warm_up));
            const auto max_consumed = getGpuExecStatus().device_memory_status.max_consumed_bytes;
            (void)executor_.reset(nullptr);
            cudaDeviceSynchronize();
            c10::cuda::CUDACachingAllocator::emptyCache();
            const auto device_status = getGpuExecStatus();
            return WarmUpResult({device_status.device_memory_status.available_bytes, max_consumed});
        }

        // A normal prefill warmup historically has no CacheManager. Generation
        // prefill CUDA Graph, however, needs a real KV layout and reserved dummy
        // block 0 during construction. Capture against a minimal temporary pool so
        // graph-owned tensors and graph-pool reservations are included in the
        // runtime budget before the production KV pool consumes the remaining
        // memory. Speculative/MTP models stay on their independent warmup path.
        auto warmup_cache_manager = createGenerationPrefillCudaGraphWarmUpCacheManager(params);

        const auto baseline_status    = getGpuExecStatus().device_memory_status;
        const auto baseline_allocated = cuda_graph::graphAllocatedBytes();
        const auto baseline_reserved  = cuda_graph::graphReservedBytes();

        executor_.reset(new NormalExecutor(params, warmup_cache_manager, true, false, 0));
        {
            // NormalGenerateStream snapshots ResourceContext at construction. Bind
            // the same temporary manager used by NormalExecutor so fakeInitKVBlock
            // observes the captured cache topology; restore it before production
            // cache initialization, including when preRun throws.
            ScopedWarmUpCacheManagerBinding cache_binding(resource_context_, warmup_cache_manager);
            THROW_IF_STATUSOR_ERROR(preRun(fake_input, preRunMode::prefill_warm_up));
        }
        cudaDeviceSynchronize();

        const auto measured_status    = getGpuExecStatus().device_memory_status;
        const auto measured_allocated = cuda_graph::graphAllocatedBytes();
        const auto measured_reserved  = cuda_graph::graphReservedBytes();
        // cudaMemGetInfo catches non-PyTorch allocations, allocated_bytes catches
        // graph tensors that reuse an existing allocator pool, and reserved_bytes
        // catches graph-pool rounding/fragmentation. The baseline is taken after
        // the temporary KV pool is initialized, so that pool is not double-counted.
        const auto measured_runtime_bytes =
            std::max({positiveDelta(baseline_status.available_bytes, measured_status.available_bytes),
                      positiveDelta(measured_allocated, baseline_allocated),
                      positiveDelta(measured_reserved, baseline_reserved),
                      measured_status.max_consumed_bytes});
        RTP_LLM_LOG_INFO("prefill warmup runtime reservation: measured=%zu MiB allocated_delta=%zu MiB "
                         "reserved_delta=%zu MiB free_delta=%zu MiB",
                         measured_runtime_bytes / 1024 / 1024,
                         positiveDelta(measured_allocated, baseline_allocated) / 1024 / 1024,
                         positiveDelta(measured_reserved, baseline_reserved) / 1024 / 1024,
                         positiveDelta(baseline_status.available_bytes, measured_status.available_bytes) / 1024 / 1024);

        (void)executor_.reset(nullptr);
        warmup_cache_manager.reset();
        cudaDeviceSynchronize();
        c10::cuda::CUDACachingAllocator::emptyCache();
        const auto device_status = getGpuExecStatus();
        return WarmUpResult({device_status.device_memory_status.available_bytes, measured_runtime_bytes});
    }

    size_t max_consumed = 0;
    {
        auto            warmup_cache_manager    = createWarmupCacheManager();
        ResourceContext warmup_resource_context = resource_context_;
        warmup_resource_context.cache_manager   = warmup_cache_manager;
        // The temporary paged cache is warmup infrastructure, not runtime activation memory.
        // Create it before tracing and destroy it before sampling production cache capacity.
        auto memory_tracker = std::make_unique<WarmupMemoryTracker>();
        if (parallelism_config.pp_size > 1) {
            executor_.reset(new PPExecutor(params, warmup_cache_manager, true));
        } else {
            executor_.reset(new NormalExecutor(params, warmup_cache_manager, true, false, 0));
        }
        auto token_heavy_result = runPrefillWarmupShape(fake_input, warmup_resource_context, 0, token_budget);
        THROW_IF_STATUSOR_ERROR(token_heavy_result);
        max_consumed = memory_tracker->maxConsumedBytes();
        token_heavy_result.value().reset();

        const int64_t block_size = model_config_.attn_config.tokens_per_block;
        const int64_t row_count  = std::min(token_budget, runtime_config.fifo_scheduler_config.max_context_batch_size);
        RTP_LLM_CHECK_WITH_INFO(row_count > 0, "chunked prefill warmup requires max_context_batch_size > 0");
        const int64_t row_heavy_tokens = std::min(token_budget / row_count, token_heavy_seq_len);
        const int64_t row_heavy_reuse  = (token_heavy_seq_len - row_heavy_tokens) / block_size * block_size;
        auto          row_heavy_input  = makeFakeInput(static_cast<size_t>(row_heavy_reuse + row_heavy_tokens));
        row_heavy_input->generate_config->num_return_sequences = static_cast<int>(row_count);

        // Warm up multiple rows with a long prefix while sharing the scheduler's token budget.
        auto row_heavy_result = runPrefillWarmupShape(
            row_heavy_input, warmup_resource_context, static_cast<int>(row_heavy_reuse), token_budget);
        THROW_IF_STATUSOR_ERROR(row_heavy_result);
        max_consumed = std::max(max_consumed, memory_tracker->maxConsumedBytes());
        row_heavy_result.value().reset();

        const auto longest_system_prompt =
            std::max_element(kv_cache_config.multi_task_prompt_tokens.begin(),
                             kv_cache_config.multi_task_prompt_tokens.end(),
                             [](const auto& lhs, const auto& rhs) { return lhs.second.size() < rhs.second.size(); });
        if (longest_system_prompt != kv_cache_config.multi_task_prompt_tokens.end()
            && !longest_system_prompt->second.empty()) {
            auto system_prompt_input  = makeFakeInput(longest_system_prompt->second.size());
            auto system_prompt_result = runPrefillWarmupShape(system_prompt_input, warmup_resource_context, 0, 0);
            THROW_IF_STATUSOR_ERROR(system_prompt_result);
            max_consumed = std::max(max_consumed, memory_tracker->maxConsumedBytes());
        }

        if (!params.py_model.is_none()) {
            // PyWrappedModel initializes the shared Python model in place, so destroying the
            // wrapper alone does not clear Python's references to the temporary KV tensors.
            pybind11::gil_scoped_acquire gil;
            params.py_model.attr("initialize")(torch_ext::PyModelInitResources{});
        }
        (void)executor_.reset(nullptr);
    }
    cudaDeviceSynchronize();
    c10::cuda::CUDACachingAllocator::emptyCache();
    return WarmUpResult({getGpuExecStatus().device_memory_status.available_bytes, max_consumed});
#endif
}

WarmUpResult NormalEngine::decodeWarmUp(const EngineInitParams& params) {
#if !USING_CUDA
    RTP_LLM_FAIL("decodeWarmUp is not supported on non-CUDA platforms");
    return {};
#else
    auto fake_input                                   = makeFakeInput(getWarmUpInputLength());
    fake_input->generate_config->num_return_sequences = runtime_config.max_generate_batch_size;
    fake_input->generate_config->calculate_loss       = int(runtime_config.warm_up_with_loss);

    auto cache_manager = createWarmupCacheManager();
    if (parallelism_config.pp_size > 1) {
        executor_.reset(new PPExecutor(params, cache_manager, true));
    } else {
        executor_.reset(new NormalExecutor(params, cache_manager, true, false, 0));
    }
    // preRun creates its stream through resource_context_; expose the same
    // finalized warmup topology that the temporary executor owns.
    {
        ScopedWarmUpCacheManagerBinding cache_binding(resource_context_, cache_manager);
        THROW_IF_STATUSOR_ERROR(preRun(fake_input, preRunMode::decode_warm_up));
    }
    const auto max_consumed = getGpuExecStatus().device_memory_status.max_consumed_bytes;
    (void)executor_.reset(nullptr);
    cudaDeviceSynchronize();
    c10::cuda::CUDACachingAllocator::emptyCache();
    const auto device_status = getGpuExecStatus();
    return WarmUpResult({device_status.device_memory_status.available_bytes, max_consumed});
#endif
}

std::shared_ptr<GenerateStream> NormalEngine::createMinFakeStream(int32_t max_new_tokens, bool prefill) {
    RTP_LLM_LOG_DEBUG("create min fake query");
    auto fake_input                             = makeFakeInput(1);
    fake_input->generate_config->max_new_tokens = max_new_tokens;
    fake_input->fake_query                      = true;
    auto stream                                 = makeStream(fake_input);
    stream->setIsFakeStream(true);
    stream->setMetricsReporter(nullptr);
    stream->fakeInitKVBlock();
    if (!prefill && (pd_sep_config.role_type == RoleType::PDFUSION || pd_sep_config.role_type == RoleType::DECODE)) {
        auto new_tokens = torch::zeros({1, 1}, torch::kInt32);

        StreamUpdateInfo update_info{new_tokens,
                                     1,
                                     torch::Tensor(),
                                     torch::Tensor(),
                                     torch::Tensor(),
                                     torch::Tensor(),
                                     torch::Tensor(),
                                     torch::Tensor(),
                                     torch::Tensor(),
                                     torch::Tensor(),
                                     false};
        stream->update(update_info);
        const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        stream->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
            .epoch                 = 0,
            .last_sample_token_gpu = torch::zeros({1}, cuda_i32),
            .next_seq_len_gpu      = torch::full({1}, static_cast<int64_t>(stream->seqLength()), cuda_i32),
            .last_real_seq_len     = stream->seqLength(),
            .next_real_seq_len     = stream->seqLength(),
        });
    }
    return stream;
}

void NormalEngine::normalizeSystemPromptCacheConfig() {
    if (kv_cache_config.multi_task_prompt_tokens.empty()) {
        return;
    }
    if (!kv_cache_config.reuse_cache || !kv_cache_config.enable_device_cache) {
        RTP_LLM_LOG_INFO("system prompt enabled; forcing reuse_cache and enable_device_cache on");
    }
    kv_cache_config.reuse_cache         = true;
    kv_cache_config.enable_device_cache = true;
}

void NormalEngine::initializeAndPublishCacheManager(ResourceContext&                            resource_context,
                                                    int&                                        kv_cache_group_num,
                                                    RoleType                                    role_type,
                                                    std::shared_ptr<KVCacheManager>             cache_manager,
                                                    const std::function<bool(KVCacheManager&)>& initializer) {
    RTP_LLM_CHECK_WITH_INFO(cache_manager != nullptr, "cache manager candidate must not be null");
    RTP_LLM_CHECK_WITH_INFO(initializer != nullptr, "cache manager initializer must not be null");
    if (!initializer(*cache_manager)) {
        RTP_LLM_FAIL("init kv cache manager failed");
    }
    const auto& cache_config = cache_manager->cacheConfig();
    RTP_LLM_LOG_INFO("cache manager initialized with config %s", cache_config.debugString().c_str());

    // Publish the allocations only after the selected preparation has succeeded.
    kv_cache_group_num             = cache_config.groupNums();
    resource_context.cache_manager = std::move(cache_manager);
    resource_context.role_type     = role_type;
}

#if USING_CUDA
std::vector<AccuracyScenario> NormalEngine::accuracyScenariosForStartup(const ModelConfig& model_config,
                                                                      const RuntimeConfig& runtime_config,
                                                                      const KVCacheConfig& cache_config,
                                                                      size_t block_size,
                                                                      size_t temporary_block_num) {
    const auto executable = [&](const AccuracyScenario& scenario) {
        size_t max_plain = 0, max_seq = 0;
        for (const auto& seq : scenario.seqs) {
            max_plain = std::max(max_plain, seq.prefix_len + seq.chunk_len);
            max_seq = std::max(max_seq, seq.prefix_len + seq.chunk_len + seq.decode_steps);
        }
        // Match runCheck(), including its strict token-budget comparison.
        const auto token_budget = runtime_config.fifo_scheduler_config.max_batch_tokens_size;
        return !scenario.seqs.empty()
               && scenario.seqs.size() <= static_cast<size_t>(runtime_config.max_generate_batch_size)
               && (token_budget == 0 || max_plain * scenario.seqs.size() < static_cast<size_t>(token_budget))
               && max_seq <= static_cast<size_t>(model_config.max_seq_len) && max_seq <= 65536
               && AccuracyChecker::computeTemporaryBlockNum(block_size, cache_config, {scenario}) <= temporary_block_num;
    };
    std::vector<AccuracyScenario> scenarios;
    bool has_decode = false;
    for (const auto& scenario : AccuracyChecker::defaultScenarios()) {
        if (executable(scenario)) {
            scenarios.push_back(scenario);
            has_decode |= std::any_of(scenario.seqs.begin(), scenario.seqs.end(),
                                      [](const auto& seq) { return seq.decode_steps > 0; });
        }
    }
    if (!has_decode) {
        AccuracyScenario minimal{{{0, 1, 1}}};
        RTP_LLM_CHECK_WITH_INFO(executable(minimal),
                               "accuracy check requires capacity for batch 1, one prompt token and one decode step");
        scenarios.push_back(std::move(minimal));
    }
    return scenarios;
}
#endif

absl::StatusOr<bool> NormalEngine::runAttentionAccuracyCheck(const EngineInitParams& params) {
#if !USING_CUDA
    RTP_LLM_LOG_WARNING("dynamic decode disabled, falling back to static path: attention accuracy check requires CUDA");
    return false;
#else
    if (params.moe_config.use_deepep_moe && params.moe_config.use_deepep_low_latency) {
        RTP_LLM_LOG_WARNING("dynamic decode disabled, falling back to static path: "
                            "attention accuracy check does not support DeepEP low-latency");
        return false;
    }
    if (params.py_model.is_none() || propose_params_ || sp_config.type != SP_TYPE_NONE
        || model_config_.mm_model_config.is_multimodal || model_config_.attn_config.use_mla
        || model_config_.data_type != DataType::TYPE_BF16 || parallelism_config.pp_size != 1
        || parallelism_config.prefill_cp_config.is_enabled()
        || parallelism_config.prefill_cp_config.is_prefill_enabled() || !params.hw_kernel_config.enable_cuda_graph) {
        RTP_LLM_LOG_WARNING("dynamic decode disabled, falling back to static path: "
                            "attention accuracy check requires a Python BF16 MHA model without speculation, "
                            "multimodal or CP/PP, with CUDA Graph enabled");
        return false;
    }
    {
        py::gil_scoped_acquire gil;
        if (!py::getattr(params.py_model.attr("config"), "headwise_config", py::none()).is_none()) {
            RTP_LLM_LOG_WARNING("dynamic decode disabled, falling back to static path: "
                                "attention accuracy check does not qualify headwise attention");
            return false;
        }
    }
    auto check_config                = kv_cache_config;
    check_config.reuse_cache         = false;
    check_config.enable_device_cache = false;
    check_config.enable_memory_cache = false;
    check_config.enable_disk_cache   = false;
    check_config.enable_remote_cache = false;
    auto cache_config = CacheConfigCreator::createConfig(model_config_, parallelism_config, check_config);
    if (cache_config.groupNums() != 1
        || cache_config.topology().groups().front().policy.group_type != CacheGroupType::FULL) {
        RTP_LLM_LOG_WARNING("dynamic decode disabled, falling back to static path: "
                            "attention accuracy check requires one FULL KV cache group");
        return false;
    }
    auto accuracy_scenarios = accuracyScenariosForStartup(
        model_config_, runtime_config, check_config, cache_config.seq_size_per_block, std::numeric_limits<size_t>::max());
    cache_config.finalizeBlockNums(
        AccuracyChecker::computeTemporaryBlockNum(cache_config.seq_size_per_block, check_config, accuracy_scenarios),
        runtime_config);
    accuracy_scenarios = accuracyScenariosForStartup(
        model_config_, runtime_config, check_config, cache_config.seq_size_per_block,
        cache_config.topology().groups().front().block_num);
    ResourceContext check_context;
    check_context.initCacheConfig(check_config);
    check_context.role_type  = pd_sep_config.role_type;
    absl::Status status      = absl::OkStatus();
    bool         cache_ready = false;
    try {
        check_context.cache_manager = std::make_shared<KVCacheManager>(
            cache_config, false, nullptr, check_config, parallelism_config, runtime_config);
        cache_ready = check_context.cache_manager->init();
        cudaSyncAndCheck();
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR("accuracy temporary cache setup failed: %s", e.what());
    } catch (...) {
        RTP_LLM_LOG_ERROR("accuracy temporary cache setup failed: unknown");
    }
    if (parallelism_config.world_size > 1) {
        auto ready  = torch::tensor({cache_ready ? 1 : 0}, torch::dtype(torch::kInt32).device(torch::kCUDA));
        ready       = execAllReduce({ready, ReduceOp::Min, ParallelMode::WORLD}).buffer;
        cache_ready = ready.item<int>() != 0;
    }
    if (!cache_ready) {
        return absl::InternalError("accuracy temporary cache setup failed on at least one rank");
    }
    std::unique_ptr<NormalExecutor> check_executor;
    bool                            executor_ready = true;
    try {
        check_executor = std::make_unique<NormalExecutor>(
            params, check_context.cache_manager, false, false, 0, nullptr, nullptr, false, true);
    } catch (const std::exception& e) {
        executor_ready = false;
        RTP_LLM_LOG_ERROR("accuracy check executor construction failed: %s", e.what());
    } catch (...) {
        executor_ready = false;
        RTP_LLM_LOG_ERROR("accuracy check executor construction failed: unknown");
    }
    if (parallelism_config.world_size > 1) {
        auto ready     = torch::tensor({executor_ready ? 1 : 0}, torch::dtype(torch::kInt32).device(torch::kCUDA));
        ready          = execAllReduce({ready, ReduceOp::Min, ParallelMode::WORLD}).buffer;
        executor_ready = ready.item<int>() != 0;
    }
    if (!executor_ready) {
        status = absl::InternalError("accuracy check executor construction failed on at least one rank");
    } else {
        try {
            auto check_runtime                                     = runtime_config;
            check_runtime.fifo_scheduler_config.prefill_chunk_size = 0;
            AccuracyChecker checker(model_config_, check_runtime, parallelism_config);
            status = checker.runAll(check_executor.get(), check_context, accuracy_scenarios);
        } catch (const std::exception& e) {
            status = absl::InternalError(e.what());
        } catch (...) {
            status = absl::InternalError("attention accuracy check failed with an unknown exception");
        }
    }
    bool reset_ready = true;
    {
        py::gil_scoped_acquire gil;
        try {
            params.py_model.attr("initialize")(torch_ext::PyModelInitResources{});
        } catch (const std::exception& e) {
            RTP_LLM_LOG_ERROR("accuracy check empty-model initialize failed: %s", e.what());
            reset_ready = false;
        } catch (...) {
            RTP_LLM_LOG_ERROR("accuracy check empty-model initialize failed: unknown");
            reset_ready = false;
        }
    }
    if (parallelism_config.world_size > 1) {
        auto ready  = torch::tensor({reset_ready ? 1 : 0}, torch::dtype(torch::kInt32).device(torch::kCUDA));
        ready       = execAllReduce({ready, ReduceOp::Min, ParallelMode::WORLD}).buffer;
        reset_ready = ready.item<int>() != 0;
    }
    if (!reset_ready) {
        status = absl::InternalError("accuracy check empty-model initialize failed on at least one rank");
    }
    attention_accuracy_check::releaseResources(
        check_executor,
        check_context.cache_manager,
        []() { cudaSyncAndCheck(); },
        []() { c10::cuda::CUDACachingAllocator::emptyCache(); });
    if (!status.ok()) {
        return status;
    }
    return true;
#endif
}

void NormalEngine::initCacheManager(std::optional<WarmUpResult> warm_up_result) {
    normalizeSystemPromptCacheConfig();
    const bool use_device_malloc_block_pool =
        shouldUseDeviceMallocKVCacheBacking(pd_sep_config, cache_store_config, kv_cache_config);
    const ModelConfig* draft_model_config   = propose_params_ && propose_params_->draftModel() ?
                                                  &propose_params_->getEngineInitParams().model_config_ :
                                                  nullptr;
    auto               config               = CacheConfigCreator::createConfig(
        model_config_, parallelism_config, kv_cache_config, sp_config, draft_model_config, isMTPEagle(), isEagle());
    CacheConfigCreator::configureLinearReplay(
        config, model_config_, parallelism_config, runtime_config, sp_config, isMTPEagle());
    auto block_tree_layout = planBlockTreeCacheLayout(config, kv_cache_config);
    RTP_LLM_CHECK_WITH_INFO(block_tree_layout != nullptr, "failed to plan BlockTreeCache layout");
    const auto local_block_num     = CacheConfigCreator::computeLocalBlockNum(config,
                                                                          model_config_,
                                                                          runtime_config,
                                                                          kv_cache_config,
                                                                          parallelism_config,
                                                                          warm_up_result,
                                                                          sp_config,
                                                                          &block_tree_layout->crc_workspaces);
    const auto confirmed_block_num = CacheConfigCreator::synchronizeBlockNum(local_block_num, parallelism_config, config);
    if (parallelism_config.pp_size > 1) {
        PPCacheCapacityNegotiator negotiator(parallelism_config.pp_size);
        const auto                capacity =
            negotiator.negotiate(config, confirmed_block_num, block_tree_layout->sizing, runtime_config);
        config.finalizeBlockNums(capacity.paged_block_num, runtime_config, &capacity.block_num_overrides);
        block_tree_layout->block_nums = capacity.block_tree;
        block_tree_layout->eviction_block_bytes = capacity.eviction_block_bytes;
    } else {
        config.finalizeBlockNums(confirmed_block_num, runtime_config);
    }
    auto cache_manager = make_shared<KVCacheManager>(config,
                                                     false,
                                                     metrics_reporter_,
                                                     kv_cache_config,
                                                     parallelism_config,
                                                     runtime_config,
                                                     draft_model_config ? sp_config : SpeculativeExecutionConfig{},
                                                     pd_sep_config,
                                                     cache_store_config,
                                                     use_device_malloc_block_pool,
                                                     std::move(block_tree_layout));
    initializeAndPublishCacheManager(resource_context_,
                                     kv_cache_group_num_,
                                     pd_sep_config.role_type,
                                     std::move(cache_manager),
                                     [](KVCacheManager& manager) { return manager.prepare(); });
}

absl::Status NormalEngine::initSystemPrompt() {
    resource_context_.initCacheConfig(kv_cache_config);

    if (parallelism_config.pp_rank == 0 && !kv_cache_config.multi_task_prompt_tokens.empty()) {
        RTP_LLM_LOG_INFO("start system prompt build");
        CHECK_AND_RETURN_REF(
            system_prompt_param,
            SystemPromptConstructor::construct(
                kv_cache_config, this, resource_context_.cache_manager.get(), parallelism_config.tp_rank == 0));
        resource_context_.system_prompt.reset(new SystemPrompt(system_prompt_param));
        RTP_LLM_LOG_INFO("system prompt build done");
    }

    return absl::OkStatus();
}

KVCacheInfo NormalEngine::getCacheStatusInfo(int64_t latest_version, bool need_cache_keys) {
    return resource_context_.cache_manager->getKVCacheInfo(latest_version, need_cache_keys);
}

absl::Status NormalEngine::startLoop() {
    if (!executor_) {
        return absl::FailedPreconditionError("cannot start engine loop without an executor");
    }
    if (loop_thread_) {
        return absl::OkStatus();
    }
#if !USING_CUDA
    // Deferred RPC startup runs outside the constructor's device guard.
    c10::DeviceGuard startup_device_guard(
        c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(parallelism_config.local_rank)));
#endif
    if (!resource_context_.cache_manager->startServices()) {
        return absl::InternalError("failed to start KV cache services");
    }
    if (parallelism_config.tp_rank == 0) {
        THROW_IF_STATUS_ERROR(initSystemPrompt());
    }
    // System prompts run on the constructor thread; keep Kineto on the engine loop.
    step_profiler_.configureFromConfig(profiling_debug_logging_config);
#if USING_CUDA
    // Run after KV cache, executor, scheduler and system-prompt initialization,
    // but before the engine loop can accept work. The temporary torch::Tensor is
    // released into the same CUDACachingAllocator used by Prefill model forwards.
    preallocateTorchCudaPoolForPrefill(pd_sep_config.role_type, getDeviceId(), runtime_config);
#endif
    RTP_LLM_LOG_INFO("start normal engine loop");
    running_     = true;
    loop_thread_ = autil::Thread::createThread(std::bind(&NormalEngine::loop, this), "normal_engine_loop");
    return absl::OkStatus();
}

absl::Status NormalEngine::stop() {
    /** RPC shutdown releases the executor; the destructor can call stop again. */
    if (!executor_) {
        return absl::OkStatus();
    }
    RTP_LLM_LOG_INFO("stop normal engine");
    running_                    = false;
    const auto scheduler_status = scheduler_->requestStop();
    if (loop_thread_) {
        // Ask rank 0 to stop at a step boundary. Receivers must finish all model
        // collectives for inputs that rank 0 has already published before exiting.
        CpuTpBroadcaster::instance().requestStop();
        loop_thread_->join();
        loop_thread_.reset();
    }
    absl::Status drain_status = absl::OkStatus();
    if (std::exchange(coordinated_async_decode_in_flight_, false)) {
        setCurrentThreadDevice(getDeviceId());
        try {
            executor_->drainAsyncBookkeeping();
        } catch (const std::exception& error) {
            drain_status = absl::InternalError(error.what());
        }
    }
    // The loop has stopped using FIFO resources. Batch Decode releases its
    // streams later in finalizeStop(), after the executor has drained.
    const auto release_status = scheduler_->stop();
    if (auto* coordinated = dynamic_cast<PDFusionCoordinatedScheduler*>(scheduler_.get())) {
        coordinated->releaseStoppedStreams();
    }
    scheduler_->finalizeCancelledStreams();
    // An aborted template has never scheduled a step or admitted an async
    // output. PP finish would enter collectives that require serving peers.
    // On startup failure the launcher tears down the rank processes together.
    std::unique_ptr<Executor> executor;
    {
        std::lock_guard<std::mutex> lock(capture_admission_mutex_);
        executor = std::move(executor_);
    }
    // Destruction joins async workers and may acquire the GIL. Keep it on the
    // stop thread, outside the admission lock, with subsequent admissions disabled.
    executor.reset();
    const auto finalize_status = scheduler_->finalizeStop();
    if (!finalize_status.ok()) {
        RTP_LLM_LOG_ERROR("scheduler stop finalization failed: %s", finalize_status.ToString().c_str());
    }
    resource_context_.cache_manager->stopP2PConnector();
    resource_context_.cache_manager->stopMetricsReporter();
    if (!scheduler_status.ok()) {
        return scheduler_status;
    }
    if (!drain_status.ok()) {
        return drain_status;
    }
    return release_status.ok() ? finalize_status : release_status;
}

void NormalEngine::loop() try {
    auto stop_profiler = c10::make_scope_exit([this] { step_profiler_.stop(); });
    RTP_LLM_PROFILE_FUNCTION();
    RTP_LLM_LOG_INFO("loop begin");
    c10::InferenceMode inference_guard(true);
    setCurrentThreadDevice(getDeviceId());
    auto& tp_broadcaster = CpuTpBroadcaster::instance();
    while (parallelism_config.pp_size > 1 ? running_.load() : !tp_broadcaster.shouldStop(!running_)) {
        try {
            auto status = parallelism_config.pp_size > 1 ? pp_step() : step();
            if (!status.ok()) {
                if (!running_.load()) {
                    RTP_LLM_LOG_INFO("engine step exited during shutdown: %s", status.ToString().c_str());
                    break;
                }
                RTP_LLM_LOG_ERROR("step running error: %s", status.ToString().c_str());
                THROW_IF_STATUS_ERROR(trySaveStepError());
            }
        } catch (const CpuTpBroadcastStopped& e) {
            running_ = false;
            RTP_LLM_LOG_INFO("normal engine TP loop stopped: %s", e.what());
            break;
        }
    }
    running_ = false;
    // Publish only after the last complete step, while sockets remain alive
    // for the receivers and subsequent model teardown collectives.
    THROW_IF_STATUS_ERROR(executor_->finish());
    tp_broadcaster.finish();
} catch (const CpuTpPeerClosed& error) {
    if (running_) {
        throw;
    }
    RTP_LLM_LOG_INFO("CPU TP peer closed during engine shutdown: %s", error.what());
}

absl::Status NormalEngine::trySaveStepError() const {
    return absl::UnimplementedError("can not save yet!");
}

ErrorInfo NormalEngine::checkHealth() const {
    if (serving_device_health_ && !serving_device_health_->healthy()) {
        return {ErrorCode::EXECUTION_EXCEPTION, "local serving device context is unavailable"};
    }
    return ErrorInfo::OkStatus();
}

bool NormalEngine::validateStreamForScheduling(const GenerateStreamPtr& stream) const {
    if (stream->hasError()) {
        return false;
    }
    const auto health = checkHealth();
    if (!health.ok()) {
        stream->reportError(health.code(), health.ToString());
        return false;
    }
    if (parallelism_config.pp_size > 1 && stream->generateConfig()->return_logprobs) {
        stream->reportError(ErrorCode::INVALID_PARAMS, "compact logprobs is unsupported with pipeline parallelism");
        return false;
    }
    if (parallelism_config.pp_size <= 1 && sp_config.type != SP_TYPE_NONE && !stream->generateInput()->fake_query
        && stream->maxBatchSize() > 1) {
        stream->reportError(ErrorCode::INVALID_PARAMS,
                            "speculative decoding does not support num_return_sequences > 1 or num_beams > 1");
        return false;
    }
    if (parallelism_config.pp_size <= 1 && sp_config.type != SP_TYPE_NONE && !stream->generateInput()->fake_query
        && !stream->generateConfig()->isPrefillOnly()) {
        if (auto error = LogitsProcessorFactory::validateMtpCompatibility(stream->getAllLogitsProcessorPtr());
            error.has_value()) {
            stream->reportError(error->code(), error->ToString());
            return false;
        }
    }
    if (pd_sep_config.role_type != RoleType::DECODE || !stream->generateConfig()->isPrefillOnly()) {
        return true;
    }
    stream->reportError(ErrorCode::INVALID_PARAMS, kDecodeRolePrefillOnlyError);
    return false;
}

std::shared_ptr<GenerateStream> NormalEngine::createStream(const std::shared_ptr<GenerateInput>& input) {
    const auto health = checkHealth();
    if (!health.ok()) {
        // Build an error-only response without invoking custom output, capture
        // admission, grammar setup or a request-seeded CUDA generator.
        auto safe_input             = std::make_shared<GenerateInput>(*input);
        safe_input->generate_config = std::make_shared<GenerateConfig>();
        safe_input->generate_config->max_new_tokens = 1;
        auto stream = std::make_shared<NormalGenerateStream>(
            safe_input, model_config_, runtime_config, resource_context_, metrics_reporter_);
        stream->reportError(health.code(), health.ToString());
        return stream;
    }

    try {
        input->generate_config->validatePrefillOnly();
    } catch (const std::invalid_argument& error) {
        // Keep invalid request handling on the stream error path instead of exposing
        // validation exceptions to direct engine callers or RPC adapters.
        auto safe_input             = std::make_shared<GenerateInput>(*input);
        auto safe_config            = std::make_shared<GenerateConfig>(*input->generate_config);
        safe_config->max_new_tokens = 1;
        safe_input->generate_config = std::move(safe_config);
        auto stream                 = std::make_shared<NormalGenerateStream>(
            safe_input, model_config_, runtime_config, resource_context_, metrics_reporter_);
        stream->reportError(ErrorCode::INVALID_PARAMS, error.what());
        return stream;
    }

    ErrorInfo selection_error;
    // Target-only prefill does not request generation custom output or its prompt constraints.
    if (custom_output_selector_ && !input->fake_query && !input->generate_config->isPrefillOnly()) {
        py::gil_scoped_acquire gil;
        try {
            // Select once in the model process, after RPC/multimodal expansion and before system-prefix insertion.
            // Decode iterations reuse this stream; the selected position is not an RPC input.
            const int position = custom_output_selector_(input->input_ids, input->text_tokens_mask).cast<int>();
            if (position < -1 || position >= input->inputLength()) {
                selection_error = ErrorInfo(ErrorCode::INVALID_PARAMS, "custom output position outside prompt");
            } else {
                input->custom_output_token_position = position;
            }
        } catch (const py::error_already_set& error) {
            // ValueError is the selector's input-rejection contract; other Python errors are execution failures.
            selection_error =
                ErrorInfo(error.matches(PyExc_ValueError) ? ErrorCode::INVALID_PARAMS : ErrorCode::EXECUTION_EXCEPTION,
                          error.what());
        } catch (const std::exception& error) {
            selection_error = ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, error.what());
        }
    }
    std::shared_ptr<GenerateStream> stream = std::make_shared<NormalGenerateStream>(
        input, model_config_, runtime_config, resource_context_, metrics_reporter_);
    if (selection_error.hasError()) {
        stream->reportError(selection_error.code(), selection_error.ToString());
    }

    // Only zero-token explicit opt-in requires admission. Ordinary generation
    // and legacy bare-zero prefill keep their best-effort serving contract.
    const auto& config = *stream->generateConfig();
    const auto  reject_required = [&](ErrorCode code, const std::string& message) {
        if (config.requiresHiddenStateCaptureAdmission()) {
            stream->reportError(code, message);
        }
    };
    if (stream->hasError() || (!config.capture_hidden_states && !config.isPrefillOnly())) {
        return stream;
    }
    if (pd_sep_config.role_type != RoleType::PREFILL && pd_sep_config.role_type != RoleType::PDFUSION) {
        reject_required(ErrorCode::INVALID_PARAMS, "required hidden-state capture needs a target prefill role");
        return stream;
    }
    if (model_config_.hidden_state_capture_layer_ids.empty()) {
        reject_required(ErrorCode::EXECUTION_EXCEPTION, "required hidden-state capture is not configured");
        return stream;
    }
    // Warmup constructs streams directly in preRun, not here. Exclude fake traffic
    // too; runtime_config.warm_up is a startup option, not a per-request flag.
    // Publisher rejections are counted there, never again by this caller.
    const auto record_eligibility_skip = [&](RtpLLMHiddenStateCaptureMetricsCollector::SkipReason reason) {
        if (parallelism_config.tp_rank == 0 && !input->fake_query && !stream->isFakeStream() && metrics_reporter_) {
            RtpLLMHiddenStateCaptureMetricsCollector collector;
            collector.eligibility_skip_qps = true;
            collector.skip_reason          = reason;
            metrics_reporter_->report<RtpLLMHiddenStateCaptureMetrics, RtpLLMHiddenStateCaptureMetricsCollector>(
                nullptr, &collector);
        }
    };
    if (config.capture_hidden_states && config.reuse_cache) {
        record_eligibility_skip(RtpLLMHiddenStateCaptureMetricsCollector::SkipReason::CONFIG);
        reject_required(ErrorCode::INVALID_PARAMS, "required hidden-state capture conflicts with reuse_cache");
        return stream;
    }
    if (!stream->isHiddenStateCaptureCandidate()) {
        record_eligibility_skip(RtpLLMHiddenStateCaptureMetricsCollector::SkipReason::CONFIG);
        reject_required(ErrorCode::INVALID_PARAMS,
                        stream->chunkedPrefillEnabled() ? "required hidden-state capture needs PREFILL_CHUNK_SIZE=0" :
                                                          "request is ineligible for required full-context hidden-state capture");
        return stream;
    }
    const int64_t request_id = stream->streamId();
    // Only the scheduling rank owns quota and allocates P-side KV. TP peers
    // use a gather marker and receive the owner's capture bit and block table via TP sync.
    const bool owns_admission = parallelism_config.tp_rank == 0 && parallelism_config.pp_rank == 0;
    HiddenStateCaptureReservationPtr reservation;
    try {
        if (!owns_admission) {
            reservation = std::make_shared<HiddenStateCaptureReservation>([]() noexcept {});
        } else {
            std::lock_guard<std::mutex> lock(capture_admission_mutex_);
            if (executor_) {
                auto admission = executor_->tryReserveHiddenStateCapture(request_id, stream->inputLength());
                if (!admission.ok()) {
                    reject_required(admission.status().code(), admission.status().ToString());
                } else {
                    reservation = std::move(admission.value());
                    if (!reservation || !reservation->active()) {
                        reject_required(ErrorCode::EXECUTION_EXCEPTION,
                                        "hidden-state capture admission returned no active reservation");
                    }
                }
            } else {
                record_eligibility_skip(RtpLLMHiddenStateCaptureMetricsCollector::SkipReason::UNAVAILABLE);
                reject_required(ErrorCode::CANCELLED, "hidden-state capture executor has stopped");
            }
        }
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& error) {
        if (isTorchCudaOom(error)) {
            throw;
        }
        RTP_LLM_LOG_WARNING("skip hidden-state capture admission for request %ld: %s", request_id, error.what());
        reject_required(ErrorCode::EXECUTION_EXCEPTION, error.what());
    }
    stream->setHiddenStateCaptureReservation(std::move(reservation), owns_admission);
    return stream;
}

std::shared_ptr<GenerateStream> NormalEngine::makeStream(const std::shared_ptr<GenerateInput>& input) {
    auto stream = createStream(input);
    stream->setReserveStep(reserveStepForStream(stream->generateConfig()->isPrefillOnly()));
    if (!validateStreamForScheduling(stream)) {
        stream->cancelHiddenStateCapture();
    }
    return stream;
}

void NormalEngine::enqueue(std::shared_ptr<GenerateStream>& stream) {
    stream->setReserveStep(reserveStepForStream(stream->generateConfig()->isPrefillOnly()));
    if (!validateStreamForScheduling(stream)) {
        stream->cancelHiddenStateCapture();
        stream->finishWithoutGenerate();
        return;
    }
    const auto status = scheduler_->enqueue(stream);
    if (!status.ok()) {
        stream->reportError(ErrorCode::EXECUTION_EXCEPTION, status.ToString());
        stream->cancelHiddenStateCapture();
        stream->finishWithoutGenerate();
    }
}

std::shared_ptr<GenerateStream> NormalEngine::enqueue(const std::shared_ptr<GenerateInput>& input) {
    auto stream = makeStream(input);
    enqueue(stream);
    return stream;
}

std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
NormalEngine::enqueueMultiple(const std::vector<std::shared_ptr<GenerateInput>>& inputs) {
    std::vector<GenerateStreamPtr> streams;
    streams.reserve(inputs.size());
    for (auto& inp : inputs) {
        auto stream = createStream(inp);
        stream->setReserveStep(reserveStepForStream(stream->generateConfig()->isPrefillOnly()));
        streams.push_back(stream);
    }
    return enqueuePreparedGroup(std::move(streams));
}

std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
NormalEngine::enqueuePreparedGroup(std::vector<GenerateStreamPtr> streams) {
    std::vector<GenerateStreamPtr> schedulable_streams;
    std::vector<size_t>            schedulable_indexes;
    schedulable_streams.reserve(streams.size());
    schedulable_indexes.reserve(streams.size());
    std::vector<GenerateStreamPtr> streams_for_mode_check;
    streams_for_mode_check.reserve(streams.size());
    for (const auto& stream : streams) {
        if (!stream->hasError()) {
            streams_for_mode_check.push_back(stream);
        }
    }

    if (hasMixedExecutionModes(streams_for_mode_check)) {
        for (const auto& stream : streams) {
            if (!stream->hasError()) {
                stream->reportError(ErrorCode::INVALID_PARAMS, kMixedForceBatchGroupError);
            }
            stream->cancelHiddenStateCapture();
            stream->finishWithoutGenerate();
        }
        return {std::vector<bool>(streams.size(), false), std::move(streams)};
    }

    for (size_t i = 0; i < streams.size(); ++i) {
        if (validateStreamForScheduling(streams[i])) {
            schedulable_indexes.push_back(i);
            schedulable_streams.push_back(streams[i]);
        } else {
            streams[i]->cancelHiddenStateCapture();
            streams[i]->finishWithoutGenerate();
        }
    }

    auto              schedulable_result = scheduler_->enqueueGroup(schedulable_streams);
    std::vector<bool> enqueue_successes(streams.size(), false);
    for (size_t i = 0; i < schedulable_indexes.size(); ++i) {
        enqueue_successes[schedulable_indexes[i]] = schedulable_result.first[i];
        if (!schedulable_result.first[i]) {
            schedulable_streams[i]->cancelHiddenStateCapture();
            schedulable_streams[i]->finishWithoutGenerate();
        }
    }
    return {std::move(enqueue_successes), std::move(streams)};
}

std::vector<GenerateStreamPtr> NormalEngine::batchEnqueue(const std::vector<GenerateStreamPtr>& streams) {
    for (const auto& stream : streams) {
        // Strict target-only prefill needs no decode slots except for PP/DP draft alignment.
        // Other prepared streams retain the batch API's configured reserve.
        stream->setReserveStep(stream->generateConfig()->requiresHiddenStateCaptureAdmission() ?
                                   reserveStepForStream(true) : reserve_step_);
    }
    return enqueuePreparedGroup(streams).second;
}

absl::Status NormalEngine::step() try {
    RTP_LLM_PROFILE_SCOPE("engine.normal.step_work");
    auto* coordinated = dynamic_cast<PDFusionCoordinatedScheduler*>(scheduler_.get());
    if (pause_ && std::exchange(coordinated_async_decode_in_flight_, false)) {
        executor_->drainAsyncBookkeeping();
    }
    if (coordinated) {
        coordinated->setPaused(pause_.load());
    } else {
        while (pause_) {
            // wait 50ms if system paused.
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }

    const bool  schedule_trace = runtime_config.fifo_scheduler_config.pdfusion_schedule_trace;
    const auto& fifo           = runtime_config.fifo_scheduler_config;
    const auto& trace_run_id =
        coordinated && (fifo.pdfusion_trace_run_id.empty() || fifo.pdfusion_trace_run_id == "unset") ?
            fifo.pdfusion_coord_group_id :
            fifo.pdfusion_trace_run_id;
    int64_t                 control_epoch        = schedule_trace && !coordinated ? ++trace_control_epoch_ : 0;
    int64_t        tps_schedule_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
    ScheduleOutput schedule_output;
    auto&          streams = schedule_output.streams;
    if (parallelism_config.tp_rank == 0) {
        {
            RTP_LLM_PROFILE_SCOPE_DYNAMIC("engine.normal.schedule(reserve_step=%d)", reserve_step_);
            auto scheduled = scheduler_->schedule();
            if (!scheduled.ok()) {
                if (coordinated && std::exchange(coordinated_async_decode_in_flight_, false)) {
                    try {
                        executor_->drainAsyncBookkeeping();
                    } catch (...) {
                    }
                }
                return scheduled.status();
            }
            schedule_output = std::move(scheduled.value());
        }
        if (coordinated) {
            control_epoch = coordinated->controlEpoch();
            if (coordinated_async_decode_in_flight_
                && (coordinated->globalIdle() || coordinated->plan() == PDFusionPlan::PREFILL)) {
                coordinated_async_decode_in_flight_ = false;
                try {
                    executor_->drainAsyncBookkeeping();
                } catch (...) {
                    coordinated->abortCoordinator();
                    throw;
                }
            }
            if (coordinated->globalIdle()) {
                return absl::OkStatus();
            }
        }
        if (parallelism_config.dp_size > 1) {
            RTP_LLM_PROFILE_SCOPE("engine.normal.may_add_fake_stream_work");
            const bool global_prefill = coordinated && coordinated->plan() == PDFusionPlan::PREFILL;
            mayAddFakeStream(streams, global_prefill, coordinated != nullptr);
        }
        // TP collectives require empty batches to enter process().
        if (shouldEarlyReturnEmptyBatch(streams.empty(), parallelism_config.tp_size)) {
            return absl::OkStatus();
        }
    }

    if (telemetry::TelemetryRuntime::isActive()) {
        const auto dispatch_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        for (const auto& stream : streams) {
            if (stream->isContextStream()) {
                stream->recordPrefillDispatchTime(dispatch_time_us);
                stream->recordPrefillPreviousReleaseTime(previous_execution_release_us_);
            }
        }
    }

    RTP_LLM_LOG_DEBUG(__PRETTY_FUNCTION__);
    const bool   report_metrics = isKmonMetricReportingEnabled();
    std::vector<std::pair<GenerateStreamPtr, int>> measurement_lengths;
    int     measurement_prefill = 0, measurement_decode = 0, measurement_fake = 0;
    int64_t measurement_input_tokens = 0;
    if (schedule_trace) {
        for (const auto& stream : streams) {
            if (stream->isFakeStream()) {
                ++measurement_fake;
                continue;
            }
            measurement_lengths.emplace_back(stream, stream->seqLength());
            if (stream->isContextStream()) {
                ++measurement_prefill;
                measurement_input_tokens += stream->inputLength();
            } else {
                ++measurement_decode;
            }
        }
    }
    int64_t       step_begin_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
    absl::Status  status             = absl::OkStatus();
    const int64_t model_step_id      = schedule_trace ? ++trace_model_step_id_ : 0;
    if (schedule_trace) {
        const auto observation = scheduler_->lastScheduleObservation();
        RTP_LLM_LOG_INFO("SCHEDULE_TRACE v=1 event=begin run=%s rank=%d control_epoch=%ld model_step_id=%ld "
                         "epoch_scope=%s global_plan=%s start_us=%ld execute_start_us=%ld "
                         "snapshot_valid=%d intent=%s waiting=%ld loading=%ld running=%ld pending=%ld "
                         "kv_available=%ld kv_reserved=%ld reject_batch=%ld reject_tokens=%ld reject_kv=%ld "
                         "committed_prefill=%ld committed_decode=%ld committed_input_tokens=%ld "
                         "waiting_after=%ld loading_after=%ld oldest_waiting_us=%ld "
                         "prefill=%d decode=%d fake=%d input_tokens=%ld graph_batch=-1 "
                         "ready_prefill=%ld ready_decode=%ld oldest_ready_us=%ld decode_unserved_us=%ld "
                         "ready_mask=%ld commit_mask=%ld prepare_us=%ld control_us=%ld commit_us=%ld "
                         "cadence_adaptive=%ld cadence_reason=%s decode_peak=%ld low_decode_mask=%ld "
                         "decode_window=%ld low_water_pct=%ld prefill_max_wait_ms=%ld "
                         "min_decode_share_pct=%ld prefill_admit_allowed=%d last_model_us=%ld decode_debt_us=%ld "
                         "debt_before_scaled=%ld debt_after_scaled=%ld charged_plan=%ld admit_before=%ld "
                         "admit_credit_before_scaled=%ld admit_credit_after_scaled=%ld "
                         "local_draining=%ld drain_mask=%ld max_context_batch_size=%ld",
                         trace_run_id.c_str(),
                         parallelism_config.dp_rank,
                         control_epoch,
                         model_step_id,
                         coordinated ? "global_control" : "local_model_order",
                         coordinated ? (coordinated->plan() == PDFusionPlan::PREFILL ? "prefill" : "decode") : "local",
                         tps_schedule_time_us,
                         step_begin_time_us,
                         static_cast<int>(observation.valid),
                         observation.valid ? (observation.intent_prefill ? "prefill" : "decode") : "unknown",
                         observation.waiting,
                         observation.loading,
                         observation.running,
                         observation.pending,
                         observation.kv_available,
                         observation.kv_reserved,
                         observation.rejected_batch,
                         observation.rejected_tokens,
                         observation.rejected_kv,
                         observation.committed_prefill,
                         observation.committed_decode,
                         observation.committed_input_tokens,
                         observation.waiting_after,
                         observation.loading_after,
                         observation.oldest_waiting_us,
                         measurement_prefill,
                         measurement_decode,
                         measurement_fake,
                         measurement_input_tokens,
                         coordinated ? coordinated->lastPrepared().ready_prefill : -1L,
                         coordinated ? coordinated->lastPrepared().ready_decode : -1L,
                         coordinated ? coordinated->lastPrepared().oldest_ready_us : -1L,
                         coordinated ? coordinated->lastPrepared().decode_unserved_us : -1L,
                         coordinated ? coordinated->preparedMask() : 0L,
                         coordinated ? coordinated->committedMask() : 0L,
                         coordinated ? coordinated->prepareUs() : 0L,
                         coordinated ? coordinated->controlUs() : 0L,
                         coordinated ? coordinated->commitUs() : 0L,
                         coordinated ? coordinated->cadenceConfig().adaptive : 0L,
                         coordinated ? coordinated->cadenceDecision().reason : "local",
                         coordinated ? coordinated->cadenceDecision().decode_peak[parallelism_config.dp_rank] : 0L,
                         coordinated ? coordinated->cadenceDecision().low_decode_mask : 0L,
                         coordinated ? coordinated->cadenceConfig().decode_window : 64L,
                         coordinated ? coordinated->cadenceConfig().low_water_pct : 50L,
                         coordinated ? coordinated->cadenceConfig().prefill_max_wait_ms : 0L,
                         coordinated ? coordinated->cadenceConfig().min_decode_share_pct : 25L,
                         coordinated ? static_cast<int>(coordinated->prefillAdmissionAllowed()) : 1,
                         coordinated ? coordinated->lastPrepared().last_model_us : 0L,
                         coordinated ? coordinated->cadenceDecision().decode_debt_us : 0L,
                         coordinated ? coordinated->cadenceDecision().debt_before_scaled : 0L,
                         coordinated ? coordinated->cadenceDecision().debt_after_scaled : 0L,
                         coordinated ? coordinated->cadenceDecision().charged_plan : 0L,
                         coordinated ? coordinated->cadenceDecision().admit_before : 1L,
                         coordinated ? coordinated->cadenceDecision().admit_credit_before_scaled : 0L,
                         coordinated ? coordinated->cadenceDecision().admit_credit_after_scaled : 0L,
                         coordinated ? coordinated->lastPrepared().draining : 0L,
                         coordinated ? coordinated->cadenceDecision().drain_mask : 0L,
                         runtime_config.fifo_scheduler_config.max_context_batch_size);
    }

    // Per-request timeline: if any stream requested gen_timeline and no session is
    // active yet, configure the profiler so the executor-driven step window
    // captures THIS step.
    if (!step_profiler_.enabled()) {
        for (const auto& stream : streams) {
            if (stream && stream->genTimeline()) {
                const auto& cfg = stream->generateConfig();
                step_profiler_.configure(true, cfg->profile_trace_name, 0, cfg->profile_step, cfg->profile_light);
                break;
            }
        }
    }

    int64_t execute_elapsed_us = -1;
    {
        // Both executors drive profiling from actual model-work callbacks,
        // after TP input synchronization has rejected idle steps.
        RTP_LLM_PROFILE_SCOPE_DYNAMIC("engine.normal.execute(stream_size=%zu)", streams.size());
        const auto execute_begin = std::chrono::steady_clock::now();
        try {
            status = executor_->process(schedule_output, tps_schedule_time_us);
        } catch (...) {
            if (coordinated && (coordinated_async_decode_in_flight_ || coordinated_decode_async_)) {
                try {
                    executor_->drainAsyncBookkeeping();
                } catch (...) {
                }
                coordinated_async_decode_in_flight_ = false;
            }
            throw;
        }
        execute_elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                 std::chrono::steady_clock::now() - execute_begin)
                                 .count();
        if (coordinated && !status.ok() && (coordinated_async_decode_in_flight_ || coordinated_decode_async_)) {
            try {
                executor_->drainAsyncBookkeeping();
            } catch (...) {
            }
            coordinated_async_decode_in_flight_ = false;
        } else if (coordinated && status.ok() && coordinated->plan() == PDFusionPlan::DECODE) {
            coordinated_async_decode_in_flight_ = coordinated_decode_async_;
        }
    }
    if (coordinated && status.ok()) {
        coordinated->completeModelStep(execute_elapsed_us);
    }

    if (schedule_trace) {
        int64_t emitted = 0;
        for (const auto& item : measurement_lengths) {
            emitted += std::max(0, item.first->seqLength() - item.second);
        }
        const auto completed_us = autil::TimeUtility::currentTimeInMicroSeconds();
        RTP_LLM_LOG_INFO("SCHEDULE_TRACE v=1 event=end run=%s rank=%d control_epoch=%ld model_step_id=%ld "
                         "end_us=%ld output_tokens=%ld ok=%d timing=host_executor_wall",
                         trace_run_id.c_str(),
                         parallelism_config.dp_rank,
                         control_epoch,
                         model_step_id,
                         completed_us,
                         emitted,
                         static_cast<int>(status.ok()));
    }

    if (!streams.empty()) {
        previous_execution_release_us_ = autil::TimeUtility::currentTimeInMicroSeconds();
    }

    // report step metrics
    // loop() is a no-sleep tight loop and with TP>1 every iteration enters
    // process() to drive the collective tpSync even with empty streams —
    // without this gate the gauge gets diluted to ~0 by idle iterations.
    if (parallelism_config.tp_rank == 0 && !streams.empty() && report_metrics) {
        RTP_LLM_PROFILE_SCOPE("engine.normal.report_metrics_work");
        auto step_latency = autil::TimeUtility::currentTimeInMicroSeconds() - step_begin_time_us;
        reportMetrics({step_latency});
    }

    return status;
} catch (const std::exception& exception) {
    if (std::exchange(coordinated_async_decode_in_flight_, false)) {
        try {
            executor_->drainAsyncBookkeeping();
        } catch (...) {
        }
    }
    if (isTorchCudaOom(exception)) {
        dumpFatalTorchCudaOomDiagnostics(parallelism_config.local_rank, exception);
    }
    throw;
}

absl::Status NormalEngine::pp_step() {
    RTP_LLM_PROFILE_SCOPE("engine.normal.pp_step_work");

    const bool     need_schedule    = parallelism_config.pp_rank == 0 && parallelism_config.tp_rank == 0;
    int64_t        schedule_time_us = 0;
    ScheduleOutput schedule_output;
    auto&          streams = schedule_output.streams;
    if (need_schedule) {
        if (pause_) {
            /** Complete submitted results before allowing scheduling to resume. */
            static_cast<PPExecutor*>(executor_.get())->drainPendingResults();
            while (pause_) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
        schedule_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        {
            RTP_LLM_PROFILE_SCOPE_DYNAMIC("engine.normal.pp_schedule(reserve_step=%d)", reserve_step_);
            CHECK_AND_ASSIGN(schedule_output, scheduler_->schedule());
        }

        PPExecutor::validateAndFilterStreams(streams, sp_config.type);
        if (parallelism_config.dp_size > 1) {
            RTP_LLM_PROFILE_SCOPE("engine.normal.may_add_fake_stream_work");
            mayAddFakeStream(streams);
        }
    }

    if (!step_profiler_.enabled()) {
        for (const auto& stream : streams) {
            if (stream && stream->genTimeline()) {
                const auto& cfg = stream->generateConfig();
                step_profiler_.configure(true, cfg->profile_trace_name, 0, cfg->profile_step, cfg->profile_light);
                break;
            }
        }
    }

    RTP_LLM_LOG_DEBUG(__PRETTY_FUNCTION__);
    const int64_t step_begin_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
    absl::Status  status             = absl::OkStatus();

    /** Every rank must advance the PP protocol; an empty batch can still carry request cleanup. */
    {
        RTP_LLM_PROFILE_SCOPE_DYNAMIC("engine.normal.pp_execute(stream_size=%zu)", streams.size());
        status = executor_->process(schedule_output, schedule_time_us);
    }

    if (!streams.empty()) {
        RTP_LLM_PROFILE_SCOPE("engine.normal.report_metrics_work");
        auto step_latency = autil::TimeUtility::currentTimeInMicroSeconds() - step_begin_time_us;
        reportMetrics({step_latency});
    }

    return status;
}



void NormalEngine::startTimelineProfiling(const std::string& trace_name, int start_step, int num_steps, bool profile_light) {
    step_profiler_.configure(true, trace_name, start_step, num_steps, profile_light);
}

bool NormalEngine::isMTPEagle() {
    // These queries describe the configured algorithm, independently of local
    // draft ownership (EngineBase contract): a PP decode instance admits
    // requests on its first stage, where no local draft model exists, so they
    // must read the global sp_config instead of propose_params_.
    return sp_config.type == SP_TYPE_MTP || sp_config.type == SP_TYPE_EAGLE || isBlockDraftType(sp_config.type);
}

bool NormalEngine::isEagle() {
    return sp_config.type == SP_TYPE_EAGLE;
}

bool NormalEngine::isDSpark() {
    return isBlockDraftType(sp_config.type);
}

size_t NormalEngine::reserveStepForStream(bool is_prefill_only) const {
    /** PP keeps draft work in this round for DP alignment, including prefill-only requests. */
    const bool needs_draft_alignment =
        parallelism_config.pp_size > 1 && parallelism_config.dp_size > 1 && sp_config.type != SP_TYPE_NONE;
    return is_prefill_only && !needs_draft_alignment ? 0 : reserve_step_;
}

bool NormalEngine::shouldEarlyReturnEmptyBatch(bool streams_empty, int64_t tp_size) {
    return streams_empty && tp_size == 1;
}

bool NormalEngine::shouldAddMtpFakePrefill(bool has_prefill, bool use_batch_decode_scheduler, int64_t dp_size) {
    return !has_prefill && (!use_batch_decode_scheduler || dp_size > 1);
}

void NormalEngine::mayAddFakeStream(std::list<GenerateStreamPtr>& streams, bool global_prefill, bool coordinated) {
    if (parallelism_config.pp_size > 1) {
        /** PP executes one scheduled phase, so only an empty batch needs a placeholder. */
        if (!streams.empty()) {
            return;
        }
        if (pd_sep_config.role_type == RoleType::DECODE) {
            streams.emplace_back(
                PPExecutor::createMinFakeDecodeStream(model_config_, runtime_config, resource_context_, sp_config));
        } else {
            streams.emplace_back(PPExecutor::createMinFakePrefillStream(
                model_config_, runtime_config, resource_context_, sp_config, pd_sep_config.role_type));
        }
    } else if (!isMTPEagle()) {
        if (streams.empty()) {
            streams.emplace_back(createMinFakeStream(1, global_prefill));
        }
    } else {
        bool need_prefill = false;
        bool need_decode  = false;
        switch (pd_sep_config.role_type) {
            case RoleType::PREFILL:
                need_prefill = streams.empty();
                break;
            case RoleType::DECODE:
                need_decode = streams.empty();
                break;
            case RoleType::PDFUSION: {
                bool has_prefill = false;
                bool has_decode  = false;
                for (const auto& stream : streams) {
                    if (stream->isContextStream()) {
                        has_prefill = true;
                    } else {
                        has_decode = true;
                    }
                }
                if (coordinated) {
                    RTP_LLM_CHECK_WITH_INFO(!(global_prefill ? has_decode : has_prefill),
                                            "MTP real streams violate the coordinated phase");
                    need_prefill = global_prefill && !has_prefill;
                    need_decode  = !global_prefill && !has_decode;
                    break;
                }
                need_prefill = shouldAddMtpFakePrefill(
                    has_prefill, runtime_config.use_batch_decode_scheduler, parallelism_config.dp_size);
                need_decode = !has_decode;
                break;
            }
            default:
                RTP_LLM_CHECK_WITH_INFO(false, "invalid role type");
                break;
        }

        if (need_prefill) {
            streams.emplace_back(
                MtpExecutor::createMinFakePrefillStream(1, model_config_, runtime_config, resource_context_));
        }
        if (need_decode) {
            const int mtp_vocab_size = propose_params_->getEngineInitParams().model_config_.vocab_size;
            streams.emplace_back(MtpExecutor::createMinFakeDecodeStream(sp_config.gen_num_per_cycle,
                                                                        model_config_,
                                                                        runtime_config,
                                                                        resource_context_,
                                                                        mtp_vocab_size,
                                                                        isDSpark()));
        }
    }
}

}  // namespace rtp_llm
