#include "rtp_llm/cpp/distribute/CpuTpBroadcaster.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/engine_base/EngineBase.h"
#include "rtp_llm/cpp/normal_engine/NormalExecutor.h"
#include "rtp_llm/cpp/normal_engine/NormalEngine.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPExecutor.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPTransport.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/utils/StatusUtil.h"
#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/PPScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/PDFusionCoordinatedScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/PDFusionRatioScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/BatchDecodeScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/PPTopologyValidator.h"
#include "rtp_llm/cpp/cache/block_tree_cache/BlockTreeCacheFactory.h"
#include "rtp_llm/cpp/engine_base/system_prompt/SystemPromptConstructor.h"
#include "rtp_llm/cpp/models/GenerationPrefillCudaGraphEligibility.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/DevicePin.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/utils/TorchCudaOom.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"
#include "autil/TimeUtility.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <list>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <random>
#include <stdexcept>

#if USING_CUDA
#include "c10/cuda/CUDACachingAllocator.h"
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

bool shouldUseDeviceMallocKVCacheBacking(const PDSepConfig& pd_sep_config, const CacheStoreConfig& cache_store_config) {
    // Only PD cache-store RDMA registers KV cache as user MR.  Keep the
    // raw device allocation backing out of direct KVCacheManager users and non-RDMA
    // paths so PyTorch allocator behavior is unchanged elsewhere.
    const bool pd_role = pd_sep_config.role_type == RoleType::PREFILL || pd_sep_config.role_type == RoleType::DECODE;
    const bool has_cache_store_server = pd_sep_config.cache_store_listen_port > 0
                                        || pd_sep_config.cache_store_rdma_listen_port > 0
                                        || pd_sep_config.remote_rpc_server_port > 0;
    return pd_role && pd_sep_config.cache_store_rdma_mode
           && (cache_store_config.cache_store_rdma_mode || has_cache_store_server);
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
    initRlMode(params);
    // As in PyWrappedModel, failed construction must release Python references under the GIL.
    auto cleanup_on_failure = [](NormalEngine* engine) noexcept {
        if (engine->custom_output_selector_) {
            py::gil_scoped_acquire gil;
            engine->custom_output_selector_ = py::object();
        }
    };
    std::unique_ptr<NormalEngine, decltype(cleanup_on_failure)> construction_guard(this, cleanup_on_failure);
    resource_context_.defer_grammar_to_pp_tail = parallelism_config.pp_size > 1 && parallelism_config.pp_rank == 0;
    resource_context_.batch_invariant          = params.hw_kernel_config.batch_invariant;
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
    initCacheManager(warm_up_result);
    RTP_LLM_LOG_INFO("create cache manager done");

    initExecutor(params);

    RTP_LLM_LOG_INFO("create normal executor done");

    // 释放模型加载过程中使用的临时host内存
    // 此时checkpoint已加载完成，可以将glibc缓存的内存归还给操作系统
    releaseHostMemoryCache();

    initScheduler();
    (void)startLoop();
    (void)construction_guard.release();
}

void NormalEngine::initRlMode(const EngineInitParams& params) {
    rl_.enabled = params.runtime_config.rl_mode;
    if (rl_.enabled) {
        const std::string& run_id = params.runtime_config.rl_run_id;
        RTP_LLM_CHECK_WITH_INFO(!run_id.empty(), "RL mode requires non-empty rl_run_id (--rl_run_id / RTP_LLM_RL_RUN_ID)");
        RTP_LLM_CHECK_WITH_INFO(model_config_.data_type == DataType::TYPE_BF16 && !model_config_.quant_algo.isQuant(),
                                "RL mode requires an unquantized BF16 model (got model_type=%s)",
                                model_config_.model_type.c_str());
        RTP_LLM_CHECK_WITH_INFO(parallelism_config.pp_size == 1
                                    && parallelism_config.world_size
                                           == parallelism_config.tp_size * parallelism_config.dp_size
                                    && parallelism_config.ep_size >= 1
                                    && parallelism_config.world_size % parallelism_config.ep_size == 0,
                                "RL mode requires single-PP topology with world_size=tp*dp and ep dividing world_size");
        rl_.world_vote = parallelism_config.dp_size > 1 || parallelism_config.ep_size > parallelism_config.tp_size;
        RTP_LLM_CHECK_WITH_INFO(!propose_params_ && sp_config.type == SP_TYPE_NONE,
                                "RL mode does not support speculative execution");
        RTP_LLM_CHECK_WITH_INFO(kv_cache_config.multi_task_prompt_tokens.empty()
                                    && !kv_cache_config.enable_remote_cache,
                                "RL mode requires resident system prompts and remote cache to be disabled");
        rl_.model_version = run_id + ":0";
        rl_.global_step   = 0;
        rl_.kv_ready      = true;
    }

    if (params.moe_config.enable_return_routed_experts) {
        bool model_supports_r3 = false;
        if (params.py_model && !params.py_model.is_none()) {
            py::gil_scoped_acquire gil;
            model_supports_r3 = py::hasattr(params.py_model, "supports_return_routed_experts")
                                && params.py_model.attr("supports_return_routed_experts").cast<bool>();
        }
        RTP_LLM_CHECK_WITH_INFO(
            rl_.enabled && model_supports_r3 && parallelism_config.pp_size == 1
                && parallelism_config.world_size == parallelism_config.tp_size * parallelism_config.dp_size
                && pd_sep_config.role_type == RoleType::PDFUSION,
            "routed expert capture requires a colocated BF16 RL model declaring supports_return_routed_experts=True "
            "with pp_size=1");
        resource_context_.capture_routed_experts = parallelism_config.tp_rank == 0;
    }
}

void NormalEngine::initExecutor(const EngineInitParams& params) {
    resource_context_.linear_chunk_writers = params.linear_chunk_writers;
    if (model_config_.model_type == "qwen4_exp") {
        for (const auto& group : resource_context_.cache_manager->cacheConfig().groups()) {
            if (group.policy.supportsPrivateLinearChunks()) {
                resource_context_.linear_chunk_writers.try_emplace(
                    group.tag, [tag = group.tag](GptModelInputs& input, size_t row, const LinearChunkState::Write&) {
                        const auto found = input.linear_work_banks.find(tag);
                        return found != input.linear_work_banks.end() && static_cast<int64_t>(row) < found->second.size(0)
                            ? absl::OkStatus() : absl::FailedPreconditionError("Qwen GDN work bank was not installed");
                    });
            }
        }
    }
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
            [this]() { step_profiler_.finishStep(); }));
    }
}

void NormalEngine::initScheduler() {
    const auto& fifo           = runtime_config.fifo_scheduler_config;
    const auto  cadence_config = PDFusionCadenceConfig::fromEnv();
    if (cadence_config.usesCoordinator(fifo.pdfusion_coord_mode, fifo.pdfusion_scheduler_mode)) {
        const char* allow_coord_async_env = std::getenv("PDFUSION_COORD_ALLOW_ASYNC");
        const bool  allow_coord_async     = allow_coord_async_env && allow_coord_async_env[0] == '1';
        if (allow_coord_async) {
            const char*       coord_backend_env = std::getenv("PDFUSION_COORD_BACKEND");
            const bool        multi_host        = parallelism_config.local_world_size < parallelism_config.world_size;
            const std::string coord_backend     = coord_backend_env
                                                      ? std::string(coord_backend_env)
                                                      : (multi_host ? std::string("nccl") : std::string("socket"));
            RTP_LLM_CHECK_WITH_INFO(
                coord_backend != "nccl",
                "PDFUSION_COORD_ALLOW_ASYNC=1 is incompatible with PDFUSION_COORD_BACKEND=nccl "
                "(side-stream NCCL AllGather deadlocks against full-SM persistent kernels); "
                "set PDFUSION_COORD_BACKEND=gloo or disable PDFUSION_COORD_ALLOW_ASYNC");
        }
        RTP_LLM_CHECK_WITH_INFO(
            pd_sep_config.role_type == RoleType::PDFUSION && parallelism_config.tp_size == 1
                && isPDFusionCadenceRankCount(parallelism_config.dp_size)
                && parallelism_config.ep_size == parallelism_config.dp_size && parallelism_config.pp_size == 1
                && parallelism_config.world_size == parallelism_config.dp_size
                && !parallelism_config.prefill_cp_config.is_enabled()
                && (!propose_params_ || (isMTPEagle() && !isDSpark()))
                && !runtime_config.use_batch_decode_scheduler && fifo.prefill_chunk_size == 0
                && (!deviceInputEnabled() || allow_coord_async),
            "global cadence requires synchronous TP1/PP1 PDFUSION with DP=EP in {2,4,8,16,32} and no chunked prefill");
        auto* normal = dynamic_cast<NormalExecutor*>(executor_.get());
        auto* mtp    = dynamic_cast<MtpExecutor*>(executor_.get());
        RTP_LLM_CHECK_WITH_INFO(
            (normal && normal->supportsCoordinatedSchedule()) || (mtp && mtp->supportsCoordinatedSchedule()),
            "global cadence requires synchronous host dispatch; MTP supports one through four draft tokens");
        RTP_LLM_CHECK_WITH_INFO(!fifo.pdfusion_coord_group_id.empty(),
                                "global cadence requires an internally initialized control group");
        scheduler_.reset(
            new PDFusionCoordinatedScheduler(runtime_config,
                                             model_config_,
                                             pd_sep_config,
                                             parallelism_config,
                                             resource_context_.cache_manager,
                                             metrics_reporter_,
                                             propose_params_ ? static_cast<int>(sp_config.gen_num_per_cycle) : 0,
                                             cadence_config));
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
    } else if (runtime_config.use_batch_decode_scheduler) {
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
    // The temporary manager owns valid physical block 0. Alias the logical prompt table to that
    // block so the warmup shapes exercise the production paged-attention path without reserving
    // a production-sized KV cache before capacity is sampled.
    stream->fakeInitKVBlock((static_cast<size_t>(stream->seqLength()) + static_cast<size_t>(block_size) - 1)
                            / block_size);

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
        token_budget > 0 && !runtime_config.warm_up_with_loss && parallelism_config.pp_size == 1;
    const bool use_paged_warmup =
        use_global_budget_warmup || (parallelism_config.pp_size == 1 && params.hw_kernel_config.batch_invariant);
    const int64_t token_heavy_seq_len = std::max<int64_t>(1, static_cast<int64_t>(getWarmUpInputLength()));

    auto fake_input = makeFakeInput(static_cast<size_t>(token_heavy_seq_len));
    fake_input->generate_config->num_return_sequences =
        use_global_budget_warmup ? 1 : runtime_config.fifo_scheduler_config.max_context_batch_size;
    fake_input->generate_config->calculate_loss = int(runtime_config.warm_up_with_loss);
    if (!use_paged_warmup) {
        const bool generation_prefill_cuda_graph_requested =
            shouldCreateGenerationPrefillCudaGraph(params.hw_kernel_config,
                                                   /*allow_cuda_graph=*/parallelism_config.pp_size == 1,
                                                   /*primary_graph_is_prefill=*/false,
                                                   params.parallelism_config.role_type,
                                                   params.sp_config.type);
        if (!generation_prefill_cuda_graph_requested) {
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
        executor_.reset(new NormalExecutor(params, warmup_cache_manager, true, false, 0));
        auto token_heavy_result =
            runPrefillWarmupShape(fake_input, warmup_resource_context, 0, use_global_budget_warmup ? token_budget : 0);
        THROW_IF_STATUSOR_ERROR(token_heavy_result);
        max_consumed = memory_tracker->maxConsumedBytes();
        token_heavy_result.value().reset();

        if (use_global_budget_warmup) {
            const int64_t block_size = model_config_.attn_config.tokens_per_block;
            const int64_t row_count =
                std::min(token_budget, runtime_config.fifo_scheduler_config.max_context_batch_size);
            const int64_t row_heavy_tokens = std::min(token_budget, token_heavy_seq_len);
            const int64_t row_heavy_reuse  = (token_heavy_seq_len - row_heavy_tokens) / block_size * block_size;
            auto          row_heavy_input  = makeFakeInput(static_cast<size_t>(row_heavy_reuse + row_heavy_tokens));
            row_heavy_input->generate_config->num_return_sequences = static_cast<int>(row_count);

            // Conservatively combine multiple rows with a full chunk per row and a long prefix.
            // Run once without splitting by the scheduler's global token budget.
            auto row_heavy_result =
                runPrefillWarmupShape(row_heavy_input, warmup_resource_context, static_cast<int>(row_heavy_reuse), 0);
            THROW_IF_STATUSOR_ERROR(row_heavy_result);
            max_consumed = std::max(max_consumed, memory_tracker->maxConsumedBytes());
        }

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
    if (!params.py_model.is_none()) {
        // PyWrappedModel initializes the shared Python model in place, so destroying
        // the warmup executor alone does not release Python-owned persistent caches.
        pybind11::gil_scoped_acquire gil;
        params.py_model.attr("initialize")(torch_ext::PyModelInitResources{});
    }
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

    // Publish the cache state only after allocation, BlockTree/backend setup,
    // and callback registration have all completed successfully.
    kv_cache_group_num             = cache_config.groupNums();
    resource_context.cache_manager = std::move(cache_manager);
    resource_context.role_type     = role_type;
}

void NormalEngine::initCacheManager(std::optional<WarmUpResult> warm_up_result) {
    normalizeSystemPromptCacheConfig();
    const bool use_device_malloc_block_pool = shouldUseDeviceMallocKVCacheBacking(pd_sep_config, cache_store_config);
    const ModelConfig* draft_model_config   = propose_params_ && propose_params_->draftModel() ?
                                                  &propose_params_->getEngineInitParams().model_config_ :
                                                  nullptr;
    auto               config               = CacheConfigCreator::createConfig(
        model_config_, parallelism_config, kv_cache_config, sp_config, draft_model_config, isMTPEagle(), isEagle());
    config.enable_rl_vmm_sleep    = kv_cache_config.enable_rl_vmm_sleep;
    config.require_routed_experts = resource_context_.capture_routed_experts;
    RTP_LLM_CHECK_WITH_INFO(!config.enable_rl_vmm_sleep
                                || (rl_.enabled && pd_sep_config.role_type == RoleType::PDFUSION
                                    && !use_device_malloc_block_pool),
                            "RL VMM sleep requires a local BF16 PDFUSION RL rollout without RDMA registration");
    auto block_tree_layout = planBlockTreeCacheLayout(config, kv_cache_config);
    RTP_LLM_CHECK_WITH_INFO(block_tree_layout != nullptr, "failed to plan BlockTreeCache layout");
    const auto local_block_num = CacheConfigCreator::computeLocalBlockNum(
        config, model_config_, runtime_config, kv_cache_config, parallelism_config, warm_up_result, sp_config);
    const auto confirmed_block_num = CacheConfigCreator::synchronizeBlockNum(local_block_num, parallelism_config);
    if (parallelism_config.pp_size > 1) {
        PPCacheCapacityNegotiator negotiator(parallelism_config.pp_size);
        const auto                capacity =
            negotiator.negotiate(config, confirmed_block_num, block_tree_layout->sizing, runtime_config);
        config.finalizeBlockNums(capacity.paged_block_num, runtime_config, &capacity.block_num_overrides);
        block_tree_layout->block_nums = capacity.block_tree;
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
                                     [](KVCacheManager& manager) { return manager.init(); });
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
    std::unique_lock<std::mutex> lock(rl_.mutex, std::defer_lock);
    if (rl_.enabled) {
        lock.lock();
        if (!rl_.kv_ready || rl_.failed) {
            return KVCacheInfo{};
        }
    }
    return resource_context_.cache_manager->getKVCacheInfo(latest_version, need_cache_keys);
}

absl::Status NormalEngine::startLoop() {
    if (parallelism_config.tp_rank == 0) {
        THROW_IF_STATUS_ERROR(initSystemPrompt());
    }
    // System prompts run on the constructor thread; keep Kineto on the engine loop.
    step_profiler_.configureFromConfig(profiling_debug_logging_config);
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
    running_ = false;
    if (rl_.enabled) {
        std::lock_guard<std::mutex> lock(rl_.mutex);
        rl_.cv.notify_all();
    }
    const auto scheduler_status = scheduler_->stop();
    // Ask rank 0 to stop at a step boundary. Receivers must finish all model
    // collectives for inputs that rank 0 has already published before exiting.
    CpuTpBroadcaster::instance().requestStop();
    loop_thread_->join();
    if (auto* coordinated = dynamic_cast<PDFusionCoordinatedScheduler*>(scheduler_.get())) {
        coordinated->releaseStoppedStreams();
    }
    // Join the async dispatch runner and release the dispatcher-owned worker pool.
    executor_.reset();
    resource_context_.cache_manager->stopMetricsReporter();
    return scheduler_status;
}

void NormalEngine::loop() {
    RTP_LLM_PROFILE_FUNCTION();
    RTP_LLM_LOG_INFO("loop begin");
    c10::InferenceMode inference_guard(true);
    setCurrentThreadDevice(getDeviceId());
    auto& tp_broadcaster = CpuTpBroadcaster::instance();
    while (parallelism_config.pp_size > 1 ? running_.load() : !tp_broadcaster.shouldStop(!running_)) {
        try {
            auto status = parallelism_config.pp_size > 1 ? pp_step() : step();
            if (!status.ok()) {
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
}

absl::Status NormalEngine::trySaveStepError() const {
    return absl::UnimplementedError("can not save yet!");
}

bool NormalEngine::validateStreamForScheduling(const GenerateStreamPtr& stream) const {
    if (stream->hasError()) {
        return false;
    }
    const auto& config = *stream->generateConfig();
    if (config.return_routed_experts && !resource_context_.capture_routed_experts) {
        stream->reportError(ErrorCode::INVALID_PARAMS, "enable_return_routed_experts is required on this replica");
        return false;
    }
    if (resource_context_.capture_routed_experts &&
        (config.num_beams != 1 || !config.variable_num_beams.empty() || config.num_return_sequences != 1
         || (config.return_routed_experts && (config.isPrefillOnly() || !config.aux_info)))) {
        stream->reportError(ErrorCode::INVALID_PARAMS, "routed expert capture requires a single generating sequence");
        return false;
    }
    if (pd_sep_config.role_type != RoleType::DECODE || !stream->generateConfig()->isPrefillOnly()) {
        return true;
    }
    stream->reportError(ErrorCode::INVALID_PARAMS, kDecodeRolePrefillOnlyError);
    return false;
}

std::shared_ptr<GenerateStream> NormalEngine::createStream(const std::shared_ptr<GenerateInput>& input) {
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
    return stream;
}

std::shared_ptr<GenerateStream> NormalEngine::makeStream(const std::shared_ptr<GenerateInput>& input) {
    auto stream = createStream(input);
    // DecodeRpcServer allocates the destination KV table before enqueue/P-D handoff.
    stream->setReserveStep(reserveStepForStream(stream->generateConfig()->isPrefillOnly()));
    (void)validateStreamForScheduling(stream);
    return stream;
}

bool NormalEngine::rlAdmitStreamLocked(const GenerateStreamPtr& stream) {
    if (rl_.pause_requested || rl_.paused || rl_.failed || !rl_.kv_ready || !rl_.weights_initialized) {
        stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "RL engine admission is closed");
        return false;
    }
    const auto& config = stream->generateConfig();
    if (config && config->enable_remote_cache) {
        stream->reportError(ErrorCode::INVALID_PARAMS, "RL mode does not allow remote cache reuse yet");
        return false;
    }
    stream->generateInput()->rl_model_version = rl_.model_version;
    stream->generateInput()->rl_global_step   = rl_.global_step;
    return true;
}

void NormalEngine::enqueue(std::shared_ptr<GenerateStream>& stream) {
    stream->setReserveStep(reserveStepForStream(stream->generateConfig()->isPrefillOnly()));
    if (!validateStreamForScheduling(stream)) {
        return;
    }
    if (rl_.enabled) {
        std::lock_guard<std::mutex> lock(rl_.mutex);
        if (!rlAdmitStreamLocked(stream)) {
            return;
        }
        (void)scheduler_->enqueue(stream);
        return;
    }
    (void)scheduler_->enqueue(stream);
}

std::shared_ptr<GenerateStream> NormalEngine::enqueue(const std::shared_ptr<GenerateInput>& input) {
    auto stream = makeStream(input);
    enqueue(stream);
    return stream;
}

std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
NormalEngine::enqueueMultiple(const std::vector<std::shared_ptr<GenerateInput>>& inputs) {
    std::vector<GenerateStreamPtr> streams;
    std::vector<GenerateStreamPtr> schedulable_streams;
    std::vector<size_t>            schedulable_indexes;
    streams.reserve(inputs.size());
    schedulable_streams.reserve(inputs.size());
    schedulable_indexes.reserve(inputs.size());
    for (auto& inp : inputs) {
        auto stream = createStream(inp);
        stream->setReserveStep(reserveStepForStream(stream->generateConfig()->isPrefillOnly()));
        streams.push_back(stream);
    }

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
        }
        return {std::vector<bool>(streams.size(), false), std::move(streams)};
    }

    for (size_t i = 0; i < streams.size(); ++i) {
        if (validateStreamForScheduling(streams[i])) {
            schedulable_indexes.push_back(i);
            schedulable_streams.push_back(streams[i]);
        }
    }

    if (rl_.enabled) {
        std::lock_guard<std::mutex>    lock(rl_.mutex);
        std::vector<GenerateStreamPtr> admitted_streams;
        std::vector<size_t>            admitted_indexes;
        admitted_streams.reserve(schedulable_streams.size());
        admitted_indexes.reserve(schedulable_indexes.size());
        for (size_t i = 0; i < schedulable_streams.size(); ++i) {
            if (rlAdmitStreamLocked(schedulable_streams[i])) {
                admitted_indexes.push_back(schedulable_indexes[i]);
                admitted_streams.push_back(schedulable_streams[i]);
            }
        }
        auto              admitted_result = scheduler_->enqueueGroup(admitted_streams);
        std::vector<bool> enqueue_successes(streams.size(), false);
        for (size_t i = 0; i < admitted_indexes.size(); ++i) {
            enqueue_successes[admitted_indexes[i]] = admitted_result.first[i];
        }
        return {std::move(enqueue_successes), std::move(streams)};
    }

    auto              schedulable_result = scheduler_->enqueueGroup(schedulable_streams);
    std::vector<bool> enqueue_successes(streams.size(), false);
    for (size_t i = 0; i < schedulable_indexes.size(); ++i) {
        enqueue_successes[schedulable_indexes[i]] = schedulable_result.first[i];
    }
    return {std::move(enqueue_successes), std::move(streams)};
}

absl::Status NormalEngine::step() try {
    RTP_LLM_PROFILE_SCOPE("engine.normal.step_work");
    auto*       coordinated = dynamic_cast<PDFusionCoordinatedScheduler*>(scheduler_.get());
    const bool  fused_rl_vote =
        rl_.enabled && rl_.world_vote && coordinated != nullptr && parallelism_config.tp_size == 1
        && parallelism_config.pp_size == 1;
    if (rl_.enabled && !fused_rl_vote) {
        RETURN_IF_STATUS_ERROR(rlCheckpoint());
        if (!running_) {
            return absl::OkStatus();
        }
    }
    while (pause_) {
        // wait 50ms if system paused.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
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
        if (fused_rl_vote) {
            std::lock_guard<std::mutex> lock(rl_.mutex);
            coordinated->setLocalRlPauseRequested(rl_.pause_requested);
        }
        {
            RTP_LLM_PROFILE_SCOPE_DYNAMIC("engine.normal.schedule(reserve_step=%d)", reserve_step_);
            CHECK_AND_ASSIGN(schedule_output, scheduler_->schedule());
        }
        if (fused_rl_vote && coordinated->allRlPauseReady()) {
            RETURN_IF_STATUS_ERROR(rlEnterPausedState());
            return absl::OkStatus();
        }
        if (coordinated) {
            control_epoch = coordinated->controlEpoch();
            if (coordinated->globalIdle()) {
                return absl::OkStatus();
            }
        }
        if (parallelism_config.dp_size > 1) {
            RTP_LLM_PROFILE_SCOPE("engine.normal.may_add_fake_stream_work");
            bool              global_prefill = coordinated && coordinated->plan() == PDFusionPlan::PREFILL;
            static const bool mtp_profile    = [] {
                const auto* flag = std::getenv("RTP_LLM_TEST_MTP_DECODE_ONLY");
                return flag && std::strcmp(flag, "1") == 0;
            }();
            if (mtp_profile) {
                // The perf driver submits one equal-length request to every rank.
                // Start with real prefill on all ranks, then use decode collectives only.
                if (!mtp_profile_prefill_started_) {
                    if (streams.empty()) {
                        return absl::OkStatus();
                    }
                    RTP_LLM_CHECK_WITH_INFO(!coordinated && sp_config.type == SP_TYPE_MTP
                                                && pd_sep_config.role_type == RoleType::PDFUSION
                                                && parallelism_config.tp_size == 1 && parallelism_config.pp_size == 1
                                                && parallelism_config.dp_size == 8 && parallelism_config.ep_size == 8
                                                && streams.size() == 1 && streams.front()->isContextStream(),
                                            "MTP timeline requires one real prefill per DP8/EP8 rank");
                    mtp_profile_prefill_started_ = true;
                    global_prefill               = true;
                }
                schedule_output.coordinated = true;
            }
            mayAddFakeStream(streams, global_prefill, coordinated != nullptr || mtp_profile);
        }
        // TP collectives require empty batches to enter process().
        if (shouldEarlyReturnEmptyBatch(streams.empty(), parallelism_config.tp_size)) {
            return absl::OkStatus();
        }
    }

    RTP_LLM_LOG_DEBUG(__PRETTY_FUNCTION__);
    std::vector<std::pair<GenerateStreamPtr, int>> measurement_lengths;
    int     measurement_prefill = 0, measurement_decode = 0, measurement_fake = 0;
    int64_t measurement_input_tokens = 0, measurement_uncached_input_tokens = 0;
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
                measurement_uncached_input_tokens += std::max<int64_t>(0, stream->contextLength());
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
        const auto linear_blocks = resource_context_.cache_manager
                                       ? resource_context_.cache_manager->linearBlocksSummary()
                                       : std::pair<size_t, size_t>{0, 0};
        RTP_LLM_LOG_INFO("SCHEDULE_TRACE v=1 event=begin run=%s rank=%d control_epoch=%ld model_step_id=%ld "
                         "epoch_scope=%s global_plan=%s start_us=%ld execute_start_us=%ld "
                         "snapshot_valid=%d intent=%s waiting=%ld loading=%ld running=%ld pending=%ld "
                         "kv_available=%ld kv_reserved=%ld reject_batch=%ld reject_tokens=%ld reject_kv=%ld "
                         "committed_prefill=%ld committed_decode=%ld committed_input_tokens=%ld "
                         "waiting_after=%ld loading_after=%ld oldest_waiting_us=%ld "
                         "prefill=%d decode=%d fake=%d input_tokens=%ld uncached_input_tokens=%ld "
                         "linear_available=%ld linear_total=%ld graph_batch=-1 "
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
                         measurement_uncached_input_tokens,
                         static_cast<int64_t>(linear_blocks.first),
                         static_cast<int64_t>(linear_blocks.second),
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
                step_profiler_.configure(true, cfg->profile_trace_name, 0, cfg->profile_step);
                break;
            }
        }
    }

    {
        // Both executors drive profiling from actual model-work callbacks,
        // after TP input synchronization has rejected idle steps.
        RTP_LLM_PROFILE_SCOPE_DYNAMIC("engine.normal.execute(stream_size=%zu)", streams.size());
        status = executor_->process(schedule_output, tps_schedule_time_us);
    }
    if (coordinated && status.ok()) {
        coordinated->completeModelStep();
    }

    if (schedule_trace) {
        int64_t emitted = 0;
        for (const auto& item : measurement_lengths) {
            emitted += std::max(0, item.first->seqLength() - item.second);
        }
        const auto completed_us = autil::TimeUtility::currentTimeInMicroSeconds();
        RTP_LLM_LOG_INFO("SCHEDULE_TRACE v=1 event=end run=%s rank=%d control_epoch=%ld model_step_id=%ld "
                         "end_us=%ld output_tokens=%ld graph_batch=%d ok=%d timing=host_executor_wall",
                         trace_run_id.c_str(),
                         parallelism_config.dp_rank,
                         control_epoch,
                         model_step_id,
                         completed_us,
                         emitted,
                         executor_->lastExecutedGraphBatch(),
                         static_cast<int>(status.ok()));
    }

    // report step metrics
    // loop() is a no-sleep tight loop and with TP>1 every iteration enters
    // process() to drive the collective tpSync even with empty streams —
    // without this gate the gauge gets diluted to ~0 by idle iterations.
    if (parallelism_config.tp_rank == 0 && !streams.empty()) {
        RTP_LLM_PROFILE_SCOPE("engine.normal.report_metrics_work");
        auto step_latency = autil::TimeUtility::currentTimeInMicroSeconds() - step_begin_time_us;
        reportMetrics({step_latency});
    }

    return status;
} catch (const std::exception& exception) {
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
                step_profiler_.configure(true, cfg->profile_trace_name, 0, cfg->profile_step);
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

bool NormalEngine::updateEplbConfig(const EPLBConfig& config) {
    if (executor_) {
        return executor_->updateEplbConfig(config);
    }
    return true;
}

void NormalEngine::startTimelineProfiling(const std::string& trace_name, int start_step, int num_steps) {
    step_profiler_.configure(true, trace_name, start_step, num_steps);
}

bool NormalEngine::rlEnabled() const {
    return rl_.enabled;
}

bool NormalEngine::rlPaused() const {
    std::lock_guard<std::mutex> lock(rl_.mutex);
    return rl_.paused && !rl_.failed;
}

std::string NormalEngine::rlModelVersion() const {
    std::lock_guard<std::mutex> lock(rl_.mutex);
    return rl_.model_version;
}

bool NormalEngine::rlWeightsMapped() const {
    std::lock_guard<std::mutex> lock(rl_.mutex);
    return rl_.weights_mapped;
}

bool NormalEngine::rlWeightsReady() const {
    std::lock_guard<std::mutex> lock(rl_.mutex);
    return rl_.weights_mapped && rl_.weights_initialized && !rl_.failed;
}

void NormalEngine::rlSetWeightsMapped(bool mapped) {
    std::lock_guard<std::mutex> lock(rl_.mutex);
    RTP_LLM_CHECK(rl_.enabled && rl_.paused && !rl_.failed);
    if (mapped != rl_.weights_mapped) {
        rl_.weights_mapped = mapped;
        // Remapping restores addresses, but only a complete refit restores the policy.
        rl_.weights_initialized = false;
    }
}

size_t NormalEngine::rlSetKVMapping(bool mapped) {
    std::lock_guard<std::mutex> lock(rl_.mutex);
    RTP_LLM_CHECK(rl_.enabled && rl_.paused && !rl_.failed && resource_context_.cache_manager);
    if (rl_.kv_ready == mapped) {
        return 0;
    }
    try {
        const auto released = resource_context_.cache_manager->setPhysicalResidency(mapped);
#if USING_CUDA
        if (mapped) {
            RTP_LLM_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        }
#endif
        rl_.kv_ready = mapped;
        return released;
    } catch (...) {
        rl_.failed = true;
        throw;
    }
}

bool NormalEngine::rlKVCacheReady() const {
    std::lock_guard<std::mutex> lock(rl_.mutex);
    return rl_.kv_ready && !rl_.failed;
}

size_t NormalEngine::rlKVCacheBytes() const {
    std::lock_guard<std::mutex> lock(rl_.mutex);
    return (rl_.kv_ready && resource_context_.cache_manager) ? resource_context_.cache_manager->backingBytes() : 0;
}

absl::Status NormalEngine::rlPause(int64_t timeout_ms) {
    if (!rl_.enabled || timeout_ms <= 0) {
        return absl::FailedPreconditionError("RL mode and a positive timeout are required");
    }
    std::unique_lock<std::mutex> lock(rl_.mutex);
    if (rl_.failed) {
        return absl::FailedPreconditionError("RL engine failed; restart the entire replica");
    }
    rl_.pause_requested = true;
    auto* fifo          = dynamic_cast<FIFOSchedulerBase*>(scheduler_.get());
    RTP_LLM_CHECK_WITH_INFO(fifo != nullptr, "RL mode requires a FIFO-family scheduler");
    fifo->wakeForControl();
    if (!rl_.cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this] { return rl_.paused || !running_; })
        || !rl_.paused) {
        rl_.failed = true;
        return absl::DeadlineExceededError("RL drain timed out; restart the entire replica");
    }
    return absl::OkStatus();
}

absl::Status NormalEngine::rlResume(int64_t timeout_ms) {
    std::unique_lock<std::mutex> lock(rl_.mutex);
    if (!rl_.enabled || !rl_.paused || rl_.failed || !rl_.kv_ready || !rl_.weights_initialized) {
        return absl::FailedPreconditionError(
            "RL engine requires a safely paused initialized policy with resident KV cache");
    }
    rl_.pause_requested = false;
    rl_.cv.notify_all();
    if (!rl_.cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this] { return !rl_.paused || !running_; })
        || !running_) {
        rl_.failed          = true;
        rl_.pause_requested = true;
        return absl::DeadlineExceededError("RL resume timed out; restart the entire replica");
    }
    return absl::OkStatus();
}

absl::Status NormalEngine::rlClearCache() {
    std::lock_guard<std::mutex> lock(rl_.mutex);
    if (!rl_.enabled || !rl_.paused || rl_.failed) {
        return absl::FailedPreconditionError("RL cache invalidation requires a safely paused engine");
    }
    if (!resource_context_.cache_manager) {
        return absl::OkStatus();
    }
    if (!rl_.kv_ready) {
        // SLEEP cleared the tree before unmap; admission remains fenced through the refit.
        auto tree = resource_context_.cache_manager->blockTreeCache();
        if (tree && tree->getStats().tree_node_count != 0) {
            rl_.failed = true;
            return absl::InternalError("KV metadata was repopulated while its backing was unmapped");
        }
        return absl::OkStatus();
    }
    const auto status = resource_context_.cache_manager->clearAllCachedBlocks();
    if (!status.ok()) {
        rl_.failed = true;
        return status;
    }
    return absl::OkStatus();
}

absl::Status NormalEngine::rlSetModelVersion(const std::string& version, int64_t global_step) {
    std::lock_guard<std::mutex> lock(rl_.mutex);
    if (!rl_.enabled || !rl_.paused || rl_.failed || !rl_.weights_mapped || version.empty()
        || global_step < rl_.global_step) {
        return absl::FailedPreconditionError("model version may only advance while safely paused");
    }
    rl_.model_version       = version;
    rl_.global_step         = global_step;
    rl_.weights_initialized = true;
    return absl::OkStatus();
}

absl::Status NormalEngine::rlCheckpoint() {
    auto decision = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    if (parallelism_config.tp_rank == 0) {
        std::lock_guard<std::mutex> lock(rl_.mutex);
        decision.data_ptr<int64_t>()[0] = rl_.pause_requested && scheduler_->empty();
    }
    if (parallelism_config.tp_size > 1) {
        execBroadcastCpu({{decision}, 0});
    }
    if (rl_.world_vote) {
        auto vote = decision.to(torch::Device(torch::kCUDA, parallelism_config.local_rank));
        vote      = execAllReduce({vote, ReduceOp::Min, ParallelMode::WORLD}).buffer;
        decision  = vote.to(torch::kCPU);
    }
    if (!decision.item<int64_t>()) {
        return absl::OkStatus();
    }
    return rlEnterPausedState();
}

absl::Status NormalEngine::rlEnterPausedState() {
    RETURN_IF_STATUS_ERROR(executor_->quiesce());
    std::unique_lock<std::mutex> lock(rl_.mutex);
    rl_.pause_requested = true;
    rl_.paused          = true;
    rl_.cv.notify_all();
    rl_.cv.wait(lock, [this] { return (!rl_.pause_requested && !rl_.failed) || !running_; });
    rl_.paused = false;
    rl_.cv.notify_all();
    return absl::OkStatus();
}

bool NormalEngine::isMTPEagle() {
    return sp_config.type == SP_TYPE_MTP || sp_config.type == SP_TYPE_EAGLE || sp_config.type == SP_TYPE_DSPARK;
}

bool NormalEngine::isEagle() {
    return sp_config.type == SP_TYPE_EAGLE;
}

bool NormalEngine::isDSpark() {
    return sp_config.type == SP_TYPE_DSPARK;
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
