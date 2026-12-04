#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/engine_base/EngineBase.h"
#include "rtp_llm/cpp/distribute/CpuTpBroadcaster.h"
#include "rtp_llm/cpp/normal_engine/NormalExecutor.h"
#include "rtp_llm/cpp/normal_engine/NormalEngine.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/utils/StatusUtil.h"
#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/PDFusionRatioScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/BatchDecodeScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/telemetry/TelemetryRuntime.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/engine_base/system_prompt/SystemPromptConstructor.h"
#include "rtp_llm/cpp/models/GenerationPrefillCudaGraphEligibility.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/DevicePin.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/utils/RemoteCacheConfig.h"
#include "rtp_llm/cpp/utils/TorchCudaOom.h"
#include "autil/TimeUtility.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#include <c10/core/InferenceMode.h>
#include <c10/util/ScopeExit.h>
#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <new>
#include <thread>
#include <utility>
#include <random>
#include <stdexcept>

#if USING_CUDA
#include "c10/cuda/CUDACachingAllocator.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#endif

#ifdef __linux__
#include <malloc.h>
#endif

using namespace std;
namespace rtp_llm {

namespace {
// This terminal protocol covers one intra-node TP group only. Preserve the old
// path for cross-node/NCCL, DP/PP collectives and FFN-disaggregate coordination.
bool shouldCoordinateCpuTpShutdown(const ParallelismConfig& parallelism, const FfnDisAggregateConfig& ffn) {
    return parallelism.tp_size > 1 && parallelism.dp_size == 1 && parallelism.pp_size == 1
           && !ffn.enable_ffn_disaggregate && !ffn.is_ffn_service() && CpuTpBroadcaster::instance().isInitialized();
}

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
    const bool remote_cache_gdr = kv_cache_config.enable_remote_cache && remoteCacheGdrEnabled();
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
#endif
}  // anonymous namespace

NormalEngine::NormalEngine(const EngineInitParams&                       params,
                           std::unique_ptr<ProposeModelEngineInitParams> propose_params,
                           bool                                          start_loop):
    EngineBase(params),
    model_config_(params.model_config_),
    parallelism_config(params.parallelism_config),
    runtime_config(params.runtime_config),
    eplb_config(params.eplb_config),
    pd_sep_config(params.pd_sep_config),
    profiling_debug_logging_config(params.profiling_debug_logging_config),
    kv_cache_config(params.kv_cache_config),
    cache_store_config(params.cache_store_config),
    ffn_disaggregate_config(params.ffn_disaggregate_config),
    model_specific_config(params.model_specific_config),
    sp_config(params.sp_config),
    metrics_reporter_(params.metrics_reporter),
    propose_params_(std::move(propose_params)),
    step_profiler_(params.profiling_debug_logging_config.torch_cuda_profiler_dir,
                   params.parallelism_config.dp_rank * params.parallelism_config.tp_size
                       + params.parallelism_config.tp_rank) {
    RTP_LLM_LOG_INFO(__PRETTY_FUNCTION__);
    // Reject unsupported ownership/capture combinations before warmup, KV
    // allocation or executor creation. OFF keeps the existing configuration path.
    if (runtime_config.fifo_scheduler_config.prefill_async_scheduling) {
        RTP_LLM_CHECK_WITH_INFO(pd_sep_config.role_type == RoleType::PREFILL && parallelism_config.dp_size == 1
                                    && parallelism_config.pp_size == 1
                                    && !ffn_disaggregate_config.enable_ffn_disaggregate
                                    && !runtime_config.use_batch_decode_scheduler
                                    && (!propose_params_ || propose_params_->sp_type == SP_TYPE_DSPARK),
                                "Prefill async scheduling requires text PREFILL/FIFO, DP1/PP1, "
                                "no FFN disaggregation, and Normal or DSpark execution");
        RTP_LLM_CHECK_WITH_INFO(
            !params.hw_kernel_config.enable_cuda_graph
                || (params.hw_kernel_config.prefill_capture_seq_lens.empty()
                    && !isGenerationPrefillCudaGraphRequested(params.hw_kernel_config, pd_sep_config.role_type)),
            "Prefill async scheduling does not support Prefill CUDA graph capture");
        for (const char* name :
             {"RTP_LLM_MTP_ASYNC_PREPARE", "RTP_LLM_MTP_ASYNC_DEVICE_STATE", "RTP_LLM_DROP_BROAD_SYNC"}) {
            const char* value = std::getenv(name);
            RTP_LLM_CHECK_WITH_INFO(value == nullptr || std::strcmp(value, "1") != 0,
                                    "Prefill async scheduling does not support %s=1",
                                    name);
        }
    }
    // Claim before warmup/initExecutor can consume this shared CPU TP channel.
    // A deferred start_loop=false engine owns the session during preparation too.
    if (shouldCoordinateCpuTpShutdown(parallelism_config, ffn_disaggregate_config)) {
        CpuTpBroadcaster::instance().claimEngineSession(parallelism_config.tp_rank, parallelism_config.tp_size);
        cpu_tp_shutdown_ = true;
    }
    // As in PyWrappedModel, failed construction must release Python references under the GIL.
    auto cleanup_on_failure = [](NormalEngine* engine) noexcept {
        if (engine->custom_output_selector_) {
            py::gil_scoped_acquire gil;
            engine->custom_output_selector_ = py::object();
        }
    };
    std::unique_ptr<NormalEngine, decltype(cleanup_on_failure)> construction_guard(this, cleanup_on_failure);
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
        RTP_LLM_CHECK_WITH_INFO(sp_config.type == SP_TYPE_NONE && !propose_params_,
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
    RTP_LLM_CHECK_WITH_INFO(sp_config.sp_dspark_ngram_mode != "tail_extend"
                                || (propose_params_ && propose_params_->sp_type == SP_TYPE_DSPARK),
                            "DSpARK ngram tail requires a DSpARK proposal model");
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
        reserve_step_ = static_cast<int>(sp_config.speculativeReserveStep());
    } else {
        reserve_step_ = 0;
    }
    RTP_LLM_LOG_INFO("normal engine speculative reserve_step is %d", reserve_step_);
#if !USING_CUDA
    // On ROCm, this constructor runs on a gRPC handler thread that defaults to
    // GPU 0. Set the correct device so all GPU allocations (KV cache, etc.) go
    // to the right device.  The guard is scoped to the constructor body.
    c10::DeviceGuard ctor_device_guard(
        c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(parallelism_config.local_rank)));
    RTP_LLM_LOG_INFO("ROCm NormalEngine ctor: set device to %d", parallelism_config.local_rank);
#endif

    // Hold the decode history pool while warmup measures free memory and sizes the KV cache.
    auto                        ngram_pool     = MtpExecutor::createDSparkNgramPool(params);
    std::optional<WarmUpResult> warm_up_result = std::nullopt;
#if USING_CUDA
    if (runtime_config.warm_up && (!model_config_.mm_model_config.is_multimodal)
        && !ffn_disaggregate_config.enable_ffn_disaggregate) {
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

    initExecutor(params, propose_params_, std::move(ngram_pool));

    RTP_LLM_LOG_INFO("create normal executor done");

    // 释放模型加载过程中使用的临时host内存
    // 此时checkpoint已加载完成，可以将glibc缓存的内存归还给操作系统
    releaseHostMemoryCache();

    initScheduler(isDSpark() ? fractionalDSparkBatchLimit(params) : std::nullopt);
    step_profiler_.configureFromConfig(profiling_debug_logging_config);
    if (start_loop) {
        THROW_IF_STATUS_ERROR(startLoop());
    }
    (void)construction_guard.release();
}

void NormalEngine::initExecutor(const EngineInitParams&                        params,
                                std::unique_ptr<ProposeModelEngineInitParams>& propose_params,
                                std::shared_ptr<DSparkNgramPool>               ngram_pool) {
    if (propose_params_) {
        executor_.reset(new MtpExecutor(params,
                                        propose_params,
                                        resource_context_.cache_manager,
                                        mla_ops_type_,
                                        kv_cache_group_num_,
                                        std::move(ngram_pool)));
    } else {
        executor_.reset(new NormalExecutor(
            params,
            resource_context_.cache_manager,
            false,
            false,
            0,
            mla_ops_type_,
            [this]() { step_profiler_.startStep(); },
            [this]() { step_profiler_.finishStep(); }));
    }
}

std::optional<int64_t> NormalEngine::fractionalDSparkBatchLimit(const EngineInitParams& params) {
    const auto& spec = params.sp_config;
    const auto  role = params.pd_sep_config.role_type;
    if (spec.type != SP_TYPE_DSPARK || role == RoleType::PREFILL || spec.sp_dspark_draft_rows_by_batch.empty()) {
        return std::nullopt;
    }
    const int64_t table_limit = spec.sp_dspark_draft_rows_by_batch.size() - 1;
    // The model sizes persistent decode buffers for max_generate_batch_size even in eager mode.
    auto model_limit = std::min<int64_t>(table_limit, params.runtime_config.max_generate_batch_size);
    if (spec.sp_dspark_ngram_mode == "tail_extend") {
        model_limit = std::min<int64_t>(model_limit, SpeculativeExecutionConfig::kNgramMaxDecodeBatch);
    }
    if (role == RoleType::DECODE && spec.sp_dspark_verify_mode == "packed"
        && params.hw_kernel_config.enable_cuda_graph) {
        // Packed target and commit replay require a captured decode bucket for every admitted batch.
        const auto& buckets     = params.hw_kernel_config.decode_capture_batch_sizes;
        const int   graph_limit = buckets.empty() ? params.concurrency_config.concurrency_limit :
                                                    *std::max_element(buckets.begin(), buckets.end());
        return std::min<int64_t>(model_limit, graph_limit);
    }
    return model_limit;
}

void NormalEngine::initScheduler(std::optional<int64_t> fractional_limit) {
    auto scheduler_config = runtime_config;
    if (fractional_limit) {
        scheduler_config.max_generate_batch_size = *fractional_limit;
    }
    const auto pdfusion_scheduler_mode =
        parsePDFusionSchedulerMode(runtime_config.fifo_scheduler_config.pdfusion_scheduler_mode);
    if (pdfusion_scheduler_mode == PDFusionSchedulerMode::UNKNOWN) {
        RTP_LLM_LOG_WARNING("unknown pdfusion_scheduler_mode [%s], expected '' or 'ratio'; mode will be ignored",
                            runtime_config.fifo_scheduler_config.pdfusion_scheduler_mode.c_str());
    }
    if (runtime_config.use_batch_decode_scheduler) {
        scheduler_.reset(new BatchDecodeScheduler(scheduler_config,
                                                  resource_context_.cache_manager,
                                                  metrics_reporter_,
                                                  parallelism_config.dp_rank,
                                                  pd_sep_config.role_type,
                                                  fractional_limit));
        RTP_LLM_LOG_INFO("create batch decode scheduler done");
    } else if (pdfusion_scheduler_mode == PDFusionSchedulerMode::RATIO
               && pd_sep_config.role_type == RoleType::PDFUSION) {
        scheduler_.reset(new PDFusionRatioScheduler(scheduler_config,
                                                    model_config_,
                                                    pd_sep_config,
                                                    parallelism_config,
                                                    model_specific_config,
                                                    resource_context_.cache_manager,
                                                    metrics_reporter_));
        RTP_LLM_LOG_INFO("create pdfusion ratio scheduler done");
    } else {
        if (pdfusion_scheduler_mode == PDFusionSchedulerMode::RATIO) {
            RTP_LLM_LOG_WARNING("pdfusion_scheduler_mode [ratio] is ignored because role_type [%d] is not PDFUSION",
                                static_cast<int>(pd_sep_config.role_type));
        }
        scheduler_.reset(new FIFOScheduler(scheduler_config,
                                           model_config_,
                                           pd_sep_config,
                                           parallelism_config,
                                           model_specific_config,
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

    auto       stream       = std::make_shared<NormalGenerateStream>(generate_input,
                                                         model_config_,
                                                         runtime_config,
                                                         resource_context_,
                                                         nullptr,
                                                         0,
                                                         mode == preRunMode::prefill_warm_up);
    const auto reserve_step = reserveStepForStream(reserve_step_, stream->generateConfig()->isPrefillOnly());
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
    };
    std::list<GenerateStreamPtr> streams{stream};
    THROW_IF_STATUS_ERROR(executor_->process(streams));
#if USING_CUDA
    if (mode == preRunMode::build_system_prompt) {
        // Keep the stream and its execution buffers alive until the resident KV writes finish.
        cudaDeviceSynchronize();
    }
#endif
    return stream;
}

int64_t NormalEngine::getLastScheduleTime() {
    return scheduler_->lastScheduleTime();
}

WarmUpResult NormalEngine::warmUp(const EngineInitParams& params) {
    if (runtime_config.use_batch_decode_scheduler) {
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
    auto fake_input                                   = makeFakeInput(getWarmUpInputLength());
    fake_input->generate_config->num_return_sequences = runtime_config.fifo_scheduler_config.max_context_batch_size;
    fake_input->generate_config->calculate_loss       = int(runtime_config.warm_up_with_loss);

    const bool generation_prefill_cuda_graph_requested =
        shouldCreateGenerationPrefillCudaGraph(params.hw_kernel_config,
                                               /*allow_cuda_graph=*/true,
                                               /*primary_graph_is_prefill=*/false,
                                               params.parallelism_config.role_type,
                                               params.sp_config.type);
    if (!generation_prefill_cuda_graph_requested) {
        rtp_llm::setTraceMemory(true);
        executor_.reset(new NormalExecutor(params, nullptr, true, false, 0, mla_ops_type_));
        THROW_IF_STATUSOR_ERROR(preRun(fake_input, preRunMode::prefill_warm_up));
        const auto max_consumed = getGpuExecStatus().device_memory_status.max_consumed_bytes;
        rtp_llm::setTraceMemory(false);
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

    rtp_llm::setTraceMemory(true);
    executor_.reset(new NormalExecutor(params, warmup_cache_manager, true, false, 0, mla_ops_type_));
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

    rtp_llm::setTraceMemory(false);
    (void)executor_.reset(nullptr);
    warmup_cache_manager.reset();
    cudaDeviceSynchronize();
    c10::cuda::CUDACachingAllocator::emptyCache();
    const auto device_status = getGpuExecStatus();
    return WarmUpResult({device_status.device_memory_status.available_bytes, measured_runtime_bytes});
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
    rtp_llm::setTraceMemory(true);

    const int cache_gen_num_per_cycle =
        sp_config.type != SP_TYPE_NONE ? static_cast<int>(sp_config.verifyDraftWidth()) : 0;
    auto cache_config = CacheConfigCreator::createWarmupConfig(
        model_config_, parallelism_config, kv_cache_config, cache_gen_num_per_cycle);
    ParallelismConfig temp_parallelism_config;
    RuntimeConfig     temp_runtime_config;
    auto              cache_manager = make_shared<KVCacheManager>(
        cache_config, true, nullptr, KVCacheConfig{}, temp_parallelism_config, temp_runtime_config);
    if (!cache_manager->init()) {
        RTP_LLM_FAIL("init kv cache manager failed in decodeWarmUp");
    }
    executor_.reset(new NormalExecutor(params, cache_manager, true, false, 0, mla_ops_type_));
    // preRun creates its stream through resource_context_; expose the same
    // finalized warmup topology that the temporary executor owns.
    {
        ScopedWarmUpCacheManagerBinding cache_binding(resource_context_, cache_manager);
        THROW_IF_STATUSOR_ERROR(preRun(fake_input, preRunMode::decode_warm_up));
    }
    const auto max_consumed = getGpuExecStatus().device_memory_status.max_consumed_bytes;
    rtp_llm::setTraceMemory(false);
    (void)executor_.reset(nullptr);
    cudaDeviceSynchronize();
    c10::cuda::CUDACachingAllocator::emptyCache();
    const auto device_status = getGpuExecStatus();
    return WarmUpResult({device_status.device_memory_status.available_bytes, max_consumed});
#endif
}

std::shared_ptr<GenerateStream> NormalEngine::createMinFakeStream(int32_t max_new_tokens) {
    RTP_LLM_LOG_DEBUG("create min fake query");
    auto fake_input                             = makeFakeInput(1);
    fake_input->generate_config->max_new_tokens = max_new_tokens;
    fake_input->fake_query                      = true;
    auto stream                                 = makeStream(fake_input);
    stream->setIsFakeStream(true);
    stream->setMetricsReporter(nullptr);
    stream->fakeInitKVBlock();
    if (pd_sep_config.role_type == RoleType::PDFUSION || pd_sep_config.role_type == RoleType::DECODE) {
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
    const bool use_device_malloc_block_pool =
        shouldUseDeviceMallocKVCacheBacking(pd_sep_config, cache_store_config, kv_cache_config);
    const ModelConfig* draft_model_config = propose_params_ && propose_params_->draftModel() ?
                                                &propose_params_->getEngineInitParams().model_config_ :
                                                nullptr;
    auto               config             = CacheConfigCreator::createConfig(
        model_config_, parallelism_config, kv_cache_config, sp_config, draft_model_config, isMTPEagle(), isEagle());
    const auto local_block_num = CacheConfigCreator::computeLocalBlockNum(
        config, model_config_, runtime_config, kv_cache_config, parallelism_config, warm_up_result, sp_config);
    const auto confirmed_block_num = CacheConfigCreator::synchronizeBlockNum(local_block_num, parallelism_config);
    config.finalizeBlockNums(confirmed_block_num, runtime_config);
    auto cache_manager = make_shared<KVCacheManager>(config,
                                                     false,
                                                     metrics_reporter_,
                                                     kv_cache_config,
                                                     parallelism_config,
                                                     runtime_config,
                                                     draft_model_config ? sp_config : SpeculativeExecutionConfig{},
                                                     pd_sep_config,
                                                     cache_store_config,
                                                     use_device_malloc_block_pool);
    initializeAndPublishCacheManager(resource_context_,
                                     kv_cache_group_num_,
                                     pd_sep_config.role_type,
                                     std::move(cache_manager),
                                     [](KVCacheManager& manager) { return manager.init(); });
}

absl::Status NormalEngine::initSystemPrompt() {
    resource_context_.initCacheConfig(kv_cache_config);

    if (!kv_cache_config.multi_task_prompt_tokens.empty()) {
        CHECK_AND_RETURN_REF(
            system_prompt_param,
            SystemPromptConstructor::construct(
                kv_cache_config, this, resource_context_.cache_manager.get(), parallelism_config.tp_rank == 0));
        resource_context_.system_prompt.reset(new SystemPrompt(system_prompt_param));
    }

    return absl::OkStatus();
}

KVCacheInfo NormalEngine::getCacheStatusInfo(int64_t latest_version, bool need_cache_keys) {
    return resource_context_.cache_manager->getKVCacheInfo(latest_version, need_cache_keys);
}

absl::Status NormalEngine::startLoop() {
    if (!cpu_tp_shutdown_ && shouldCoordinateCpuTpShutdown(parallelism_config, ffn_disaggregate_config)) {
        CpuTpBroadcaster::instance().claimEngineSession(parallelism_config.tp_rank, parallelism_config.tp_size);
        cpu_tp_shutdown_ = true;
    }
#if !USING_CUDA
    // Deferred RPC startup runs outside the constructor's device guard.
    c10::DeviceGuard startup_device_guard(
        c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(parallelism_config.local_rank)));
#endif
    if (parallelism_config.tp_rank == 0) {
        RTP_LLM_LOG_INFO("start init system prompt");
        THROW_IF_STATUS_ERROR(initSystemPrompt());
        RTP_LLM_LOG_INFO("init system prompt done");
    }
    RTP_LLM_LOG_INFO("start normal engine loop");
    const auto& fifo_config = runtime_config.fifo_scheduler_config;
    const bool run_prefill_pipeline = fifo_config.prefill_async_scheduling && parallelism_config.tp_rank == 0;
    if (run_prefill_pipeline) {
        prefill_pipeline_scheduler_ = dynamic_cast<FIFOScheduler*>(scheduler_.get());
        if (!prefill_pipeline_scheduler_) {
            return absl::FailedPreconditionError("Prefill async scheduling requires a FIFO scheduler");
        }
    }
    running_ = true;
    if (auto* fifo_scheduler = prefill_pipeline_scheduler_) {
        try {
            fifo_scheduler->subscribePrefillCapacityChanges();
        } catch (const std::bad_alloc&) {
            RTP_LLM_LOG_WARNING("Prefill capacity subscription allocation failed; using polling");
        }
        try {
            prefill_load_thread_ = autil::Thread::createThread([this, fifo_scheduler] {
                c10::InferenceMode inference_guard;
                setCurrentThreadDevice(getDeviceId());
                fifo_scheduler->runPrefillLoad();
            }, "prefill_load");
            prefill_scheduler_thread_ = autil::Thread::createThread([this, fifo_scheduler] {
                c10::InferenceMode inference_guard;
                setCurrentThreadDevice(getDeviceId());
                fifo_scheduler->runPrefillScheduling();
            }, "prefill_sched");
        } catch (const std::bad_alloc&) {
            (void)stop();
            return absl::UnavailableError("Prefill pipeline worker allocation failed");
        }
        if (!prefill_load_thread_ || !prefill_scheduler_thread_) {
            (void)stop();
            return absl::UnavailableError("Prefill pipeline worker startup failed");
        }
        RTP_LLM_LOG_INFO("Prefill async scheduling enabled: one queued batch");
    }
    try {
        loop_thread_ = autil::Thread::createThread(std::bind(&NormalEngine::loop, this), "normal_engine_loop");
    } catch (const std::bad_alloc&) {
        if (fifo_config.prefill_async_scheduling) {
            (void)stop();
        }
        throw;
    }
    if (!loop_thread_ && (fifo_config.prefill_async_scheduling)) {
        (void)stop();
        return absl::UnavailableError("Engine loop startup failed");
    }
    return absl::OkStatus();
}

absl::Status NormalEngine::stop() {
    RTP_LLM_LOG_INFO("stop normal engine");
    running_                    = false;
    const auto scheduler_status = scheduler_->stop();
    if (!scheduler_status.ok()) {
        RTP_LLM_LOG_ERROR("scheduler stop failed: %s", scheduler_status.ToString().c_str());
    }
    // A scheduler error must not permit executor destruction before its thread exits.
    if (loop_thread_) {
        loop_thread_->join();
        loop_thread_.reset();
    }
    if (prefill_scheduler_thread_) {
        prefill_scheduler_thread_->join();
        prefill_scheduler_thread_.reset();
    }
    if (prefill_load_thread_) {
        prefill_load_thread_->join();
        prefill_load_thread_.reset();
    }
    prefill_pipeline_scheduler_ = nullptr;
    // Join the async dispatch runner and release the dispatcher-owned worker pool.
    executor_.reset();
    const auto finalize_status = scheduler_->finalizeStop();
    if (!finalize_status.ok()) {
        RTP_LLM_LOG_ERROR("scheduler stop finalization failed: %s", finalize_status.ToString().c_str());
    }
    resource_context_.cache_manager->stopMetricsReporter();
    return scheduler_status.ok() ? finalize_status : scheduler_status;
}

void NormalEngine::loop() {
    RTP_LLM_PROFILE_FUNCTION();
    RTP_LLM_LOG_INFO("loop begin");
    c10::InferenceMode inference_guard(true);
    auto               stop_profiler = c10::make_scope_exit([this] { step_profiler_.stop(); });
    setCurrentThreadDevice(getDeviceId());
    const bool follow_root = cpu_tp_shutdown_ && parallelism_config.tp_rank != 0;
    // A local signal cannot skip a peer's in-flight step or its next input frame.
    // Only root chooses the terminal boundary after a complete step() returns.
    while (running_ || follow_root) {
        try {
            auto status = step();
            if (!status.ok()) {
                RTP_LLM_LOG_ERROR("step running error: %s", status.ToString().c_str());
                THROW_IF_STATUS_ERROR(trySaveStepError());
            }
        } catch (const CpuTpShutdown&) {
            RTP_LLM_CHECK_WITH_INFO(follow_root, "unexpected CPU TP shutdown outside a coordinated follower");
            running_ = false;
            RTP_LLM_LOG_INFO("normal engine follower received ordered CPU TP shutdown");
            break;
        }
    }
    if (cpu_tp_shutdown_ && parallelism_config.tp_rank == 0) {
        CpuTpBroadcaster::instance().sendShutdown();
    }
}

absl::Status NormalEngine::trySaveStepError() const {
    return absl::UnimplementedError("can not save yet!");
}

bool NormalEngine::validateStreamForScheduling(const GenerateStreamPtr& stream) const {
    if (stream->hasError()) {
        return false;
    }
    if (sp_config.sp_dspark_ngram_mode == "tail_extend" && !stream->generateConfig()->isPrefillOnly()
        && static_cast<size_t>(stream->inputLength()) >= stream->maxTokenNum()) {
        stream->reportError(ErrorCode::LONG_PROMPT_ERROR,
                            "DSpARK prompt leaves no room for the first output token and the "
                                + std::to_string(stream->reserveStep()) + "-token verification reserve");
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
    stream->setReserveStep(reserveStepForStream(reserve_step_, stream->generateConfig()->isPrefillOnly()));
    (void)validateStreamForScheduling(stream);
    return stream;
}

void NormalEngine::stageDSparkNgramPrompt(const std::shared_ptr<GenerateStream>& stream) {
    if (pd_sep_config.role_type == RoleType::DECODE && sp_config.sp_dspark_ngram_mode == "tail_extend") {
        static_cast<MtpExecutor&>(*executor_).stageDSparkNgramPrompt(stream);
    }
}

bool NormalEngine::prepareStreamForEnqueue(const GenerateStreamPtr& stream) const {
    if (!validateStreamForScheduling(stream)) {
        return false;
    }
    if (pd_sep_config.role_type == RoleType::DECODE && sp_config.sp_dspark_ngram_mode == "tail_extend") {
        static_cast<MtpExecutor&>(*executor_).admitDSparkNgramHistory(stream);
    }
    return true;
}

void NormalEngine::enqueue(std::shared_ptr<GenerateStream>& stream) {
    stream->setReserveStep(reserveStepForStream(reserve_step_, stream->generateConfig()->isPrefillOnly()));
    if (!prepareStreamForEnqueue(stream)) {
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
        stream->setReserveStep(reserveStepForStream(reserve_step_, stream->generateConfig()->isPrefillOnly()));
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
        if (prepareStreamForEnqueue(streams[i])) {
            schedulable_indexes.push_back(i);
            schedulable_streams.push_back(streams[i]);
        }
    }

    auto              schedulable_result = scheduler_->enqueueGroup(schedulable_streams);
    std::vector<bool> enqueue_successes(streams.size(), false);
    for (size_t i = 0; i < schedulable_indexes.size(); ++i) {
        enqueue_successes[schedulable_indexes[i]] = schedulable_result.first[i];
    }
    return {std::move(enqueue_successes), std::move(streams)};
}

int64_t NormalEngine::recordExecutorTime(int64_t begin_us, int64_t end_us, bool empty_batch) {
    if (pending_idle_us_ >= 0) {
        pending_idle_us_ += begin_us - previous_executor_end_us_;
    }
    previous_executor_end_us_ = end_us;
    return empty_batch ? -1 : std::exchange(pending_idle_us_, 0);
}

absl::Status NormalEngine::step() try {
    RTP_LLM_PROFILE_SCOPE("engine.normal.step_work");
    while (pause_ && running_) {
        // Stop must reach the existing step boundary even if the engine is paused.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    // Keep throughput intervals disjoint: background preparation may start during the preceding batch.
    int64_t                 tps_schedule_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
    list<GenerateStreamPtr> streams;
    std::optional<FIFOScheduler::QueuedPrefillBatch> prefill_batch;
    if (parallelism_config.tp_rank == 0 && !ffn_disaggregate_config.is_ffn_service()) {
        {
            RTP_LLM_PROFILE_SCOPE_DYNAMIC("engine.normal.schedule(reserve_step=%d)", reserve_step_);
            if (auto* fifo_scheduler = prefill_pipeline_scheduler_) {
                {
                    RTP_LLM_PROFILE_SCOPE("engine.prefill.claim_batch");
                    prefill_batch = fifo_scheduler->claimQueuedPrefill();
                }
                if (prefill_batch) {
                    for (const auto& stream : prefill_batch->streams) {
                        if (prefill_batch->leased || !stream->checkTimeoutAndHasError()) {
                            streams.push_back(stream);
                        }
                    }
                    if (streams.empty()) {
                        previous_execution_release_us_ = fifo_scheduler->completeQueuedPrefill(std::move(*prefill_batch));
                        prefill_batch.reset();
                    }
                }
            } else {
                CHECK_AND_ASSIGN(streams, scheduler_->schedule());
            }
        }
        if (parallelism_config.dp_size > 1) {
            RTP_LLM_PROFILE_SCOPE("engine.normal.may_add_fake_stream_work");
            mayAddFakeStream(streams);
        }
        // TP collectives and FFN-disaggregate alignment both require empty batches to enter process().
        if (shouldEarlyReturnEmptyBatch(
                streams.empty(), parallelism_config.tp_size, ffn_disaggregate_config.enable_ffn_disaggregate)) {
            return absl::OkStatus();
        }
    }

    if (telemetry::TelemetryRuntime::isActive()) {
        const auto dispatch_time_us = prefill_batch ? prefill_batch->claim_time_us :
                                                       autil::TimeUtility::currentTimeInMicroSeconds();
        for (const auto& stream : streams) {
            if (stream->isContextStream()) {
                stream->recordPrefillDispatchTime(dispatch_time_us);
                stream->recordPrefillPreviousReleaseTime(previous_execution_release_us_);
            }
        }
    }

    RTP_LLM_LOG_DEBUG(__PRETTY_FUNCTION__);
    const auto   step_begin_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
    int64_t      step_idle_us       = -1;
    absl::Status status             = absl::OkStatus();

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

    {
        // NormalExecutor drives startStep/finishStep via callbacks; MtpExecutor
        // has no callbacks yet, so bracket the propose path here on the engine
        // loop thread (Kineto requires enable/disable on the same thread).
        if (propose_params_) {
            step_profiler_.startStep();
        }
        ++execute_step_;
        RTP_LLM_PROFILE_SCOPE_DYNAMIC(
            "engine.normal.execute(step=%" PRId64 ",stream_size=%zu)", execute_step_, streams.size());
        const auto begin_us = autil::TimeUtility::monotonicTimeUs();
        status              = executor_->process(streams, tps_schedule_time_us);
        if (parallelism_config.tp_rank == 0) {
            step_idle_us = recordExecutorTime(begin_us, autil::TimeUtility::monotonicTimeUs(), streams.empty());
        }
        if (propose_params_) {
            step_profiler_.finishStep();
        }
    }

    if (prefill_batch) {
        previous_execution_release_us_ = prefill_pipeline_scheduler_->completeQueuedPrefill(std::move(*prefill_batch));
    } else if (!streams.empty()) {
        previous_execution_release_us_ = autil::TimeUtility::currentTimeInMicroSeconds();
    }

    if (parallelism_config.tp_rank == 0 && !streams.empty()) {
        RTP_LLM_PROFILE_SCOPE("engine.normal.report_metrics_work");
        const auto step_latency = autil::TimeUtility::currentTimeInMicroSeconds() - step_begin_time_us;
        reportMetrics({step_latency, step_idle_us});
    }

    return status;
} catch (const std::exception& exception) {
    if (isTorchCudaOom(exception)) {
        dumpFatalTorchCudaOomDiagnostics(parallelism_config.local_rank, exception);
    }
    throw;
}

void NormalEngine::startTimelineProfiling(const std::string& trace_name,
                                          int                start_step,
                                          int                num_steps,
                                          bool               profile_light) {
    step_profiler_.configure(true, trace_name, start_step, num_steps, profile_light);
}

bool NormalEngine::isMTPEagle() {
    if (propose_params_) {
        return propose_params_->sp_type == SP_TYPE_MTP || propose_params_->sp_type == SP_TYPE_EAGLE
               || propose_params_->sp_type == SP_TYPE_DSPARK;
    }
    return false;
}

bool NormalEngine::isEagle() {
    if (propose_params_) {
        return propose_params_->sp_type == SP_TYPE_EAGLE;
    }
    return false;
}

bool NormalEngine::isDSpark() {
    return propose_params_ && propose_params_->sp_type == SP_TYPE_DSPARK;
}

size_t NormalEngine::reserveStepForStream(size_t configured_reserve_step, bool is_prefill_only) {
    return is_prefill_only ? 0 : configured_reserve_step;
}

bool NormalEngine::shouldEarlyReturnEmptyBatch(bool streams_empty, int64_t tp_size, bool enable_ffn_disaggregate) {
    return streams_empty && tp_size == 1 && !enable_ffn_disaggregate;
}

bool NormalEngine::shouldAddMtpFakePrefill(bool has_prefill, bool use_batch_decode_scheduler, int64_t dp_size) {
    return !has_prefill && (!use_batch_decode_scheduler || dp_size > 1);
}

void NormalEngine::mayAddFakeStream(std::list<GenerateStreamPtr>& streams) {
    if (isMTPEagle()) {
        int        propose_step   = sp_config.verifyDraftWidth();
        int        mtp_vocab_size = propose_params_->getEngineInitParams().model_config_.vocab_size;
        const bool is_dspark      = propose_params_->sp_type == SP_TYPE_DSPARK;
        switch (pd_sep_config.role_type) {
            case RoleType::PREFILL:
                if (streams.empty()) {
                    streams.emplace_back(
                        MtpExecutor::createMinFakePrefillStream(1, model_config_, runtime_config, resource_context_));
                }
                break;
            case RoleType::DECODE:
                if (streams.empty()) {
                    streams.emplace_back(MtpExecutor::createMinFakeDecodeStream(
                        propose_step, model_config_, runtime_config, resource_context_, mtp_vocab_size, is_dspark));
                }
                break;
            case RoleType::PDFUSION: {
                bool has_prefill = false;
                bool has_decode  = false;
                for (auto& stream : streams) {
                    if (stream->isContextStream()) {
                        has_prefill = true;
                    } else {
                        has_decode = true;
                    }
                }
                if (shouldAddMtpFakePrefill(
                        has_prefill, runtime_config.use_batch_decode_scheduler, parallelism_config.dp_size)) {
                    streams.emplace_back(
                        MtpExecutor::createMinFakePrefillStream(1, model_config_, runtime_config, resource_context_));
                }
                if (!has_decode) {
                    streams.emplace_back(MtpExecutor::createMinFakeDecodeStream(
                        propose_step, model_config_, runtime_config, resource_context_, mtp_vocab_size, is_dspark));
                }
                break;
            }
            default:
                RTP_LLM_CHECK_WITH_INFO(false, "invalid role type");
                break;
        }
    } else {
        if (streams.empty()) {
            streams.emplace_back(createMinFakeStream(1));
        }
    }
}

}  // namespace rtp_llm
