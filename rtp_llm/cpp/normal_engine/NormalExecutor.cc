#include "rtp_llm/cpp/normal_engine/LinearForwardCache.h"
#include "rtp_llm/cpp/observability/ExecutionRecorder.h"
#include "rtp_llm/cpp/normal_engine/NormalExecutor.h"
#include "rtp_llm/cpp/normal_engine/ForwardCacheCompletion.h"
#include "rtp_llm/cpp/normal_engine/QsaRowSettlement.h"
#include "rtp_llm/cpp/normal_engine/HiddenStateCapturePolicy.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <limits>
#include <memory>
#include <string>
#include "rtp_llm/cpp/utils/StatusUtil.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/models/ModelInputsLogger.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/models/Sampler.h"
#include "rtp_llm/cpp/config/ModelConfig.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorFactory.h"

using namespace std;

namespace rtp_llm {

namespace {

int64_t monotonicTimeUs() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

bool readEnvFlagOnce(const char* env_name, const char* log_tag, const char* label) {
    const char* env = std::getenv(env_name);
    const bool  on  = (env != nullptr && std::string(env) == "1");
    RTP_LLM_LOG_INFO("[%s] %s=%s -> %s=%d", log_tag, env_name, env ? env : "(unset)", label, static_cast<int>(on));
    return on;
}

void holdSamplerInputHostBuffers(TensorHolder& holder, const SamplerInputs& inputs) {
    holder.hold_host(inputs.token_ids);
    holder.hold_host(inputs.input_lengths);
    holder.hold_host(inputs.sequence_lengths);
    holder.hold_host(inputs.num_beams_in);
    holder.hold_host(inputs.num_beams_out);
    holder.hold_host(inputs.top_k);
    holder.hold_host(inputs.top_p);
    holder.hold_host(inputs.temperature);
    holder.hold_host(inputs.repetition_penalty);
    holder.hold_host(inputs.presence_penalty);
    holder.hold_host(inputs.frequency_penalty);
    holder.hold_host(inputs.no_repeat_ngram_size);
    holder.hold_host(inputs.do_sample);
    holder.hold_host(inputs.finished_mask);
    holder.hold_host(inputs.cum_log_probs);
}

// Failed CUDA fences cannot return forward pages to active pools. Retain
// them across executor teardown unless device quiescence can be established.
ForwardCacheQuarantine failed_forward_cache_pages;

// Keep cache blocks live across the handoff from the preceding dispatch to
// the dispatch that owns the newly submitted step.
struct NormalDecodeLookaheadLease {
    std::vector<GenerateStreamPtr> streams;
    bool                           forward_started = false;

    ~NormalDecodeLookaheadLease() {
        if (forward_started) {
            // An error prevented handing ownership to dispatchOutputAsync.
            try {
                cuda_graph::graphGetCurrentStream().synchronize();
            } catch (const std::exception& error) {
                RTP_LLM_LOG_ERROR("failed to drain decode lookahead: %s", error.what());
            }
        }
        release();
    }

    void release() {
        for (const auto& stream : streams) {
            stream->decPendingAsyncBookkeepingAndMaybeRelease();
        }
        streams.clear();
    }
};

}  // namespace

NormalExecutor::ModelFactory NormalExecutor::test_model_factory = nullptr;

NormalExecutor::~NormalExecutor() {
    cudaProfilerEnd();
}

NormalExecutor::NormalExecutor(const EngineInitParams&                params,
                               const std::shared_ptr<KVCacheManager>& cache_manager,
                               bool                                   warm_up,
                               bool                                   is_propose,
                               int                                    propose_model_index,
                               std::function<void()>                  profile_step_start,
                               std::function<void()>                  profile_step_finish):
    Executor(),
    cache_manager_(cache_manager),
    warm_up_(warm_up),
    metrics_reporter_(params.metrics_reporter),
    tps_reporter_(MetricsLoopReporter<RtpLLMTokenPSMetrics, RtpLLMTokenPSMetricsCollector>(
        params.parallelism_config.tp_rank == 0 && !warm_up ? metrics_reporter_ : nullptr)),
    wall_tps_reporter_(WallClockMetricsLoopReporter<RtpLLMWallClockTokenPSMetrics, RtpLLMTokenPSMetricsCollector>(
        params.parallelism_config.tp_rank == 0 && !warm_up ? metrics_reporter_ : nullptr)),
    is_propose_(is_propose),
    propose_model_index_(propose_model_index),
    profile_step_start_(std::move(profile_step_start)),
    profile_step_finish_(std::move(profile_step_finish)),
    dispatch_runner_(cuda_graph::graphGetStreamFromPool(true)) {
    has_host_main_     = hasHostMainGroup(cache_manager_);
    has_engram_        = !params.model_config_.attn_config.v41_kv_source_layer_ids.empty();
    enable_detail_log_ = params.profiling_debug_logging_config.enable_detail_log;
    // Defensively clamp values arriving outside the arg parser (direct C++
    // construction or older pickles use the config default).
    record_decode_sample_rate_ = std::clamp(params.profiling_debug_logging_config.record_decode_sample_rate, 0.0, 1.0);
    tp_rank_                   = params.parallelism_config.tp_rank;
    parallelism_config_        = params.parallelism_config;
    role_type_                 = params.pd_sep_config.role_type;
    record_aligned_dp_forwards_ =
        !warm_up_ && !is_propose_
        && (params.moe_config.moe_strategy == "mega_moe" || params.moe_config.moe_strategy == "bf16_mega_moe")
        && parallelism_config_.tp_size == 1
        && parallelism_config_.pp_size == 1 && parallelism_config_.dp_size > 1
        && parallelism_config_.dp_size == parallelism_config_.ep_size
        && parallelism_config_.world_size == parallelism_config_.local_world_size;
#if USING_CUDA
    qwen4_decode_lookahead_ =
        params.model_config_.model_type == "qwen4_exp" && params.hw_kernel_config.enable_cuda_graph
        && !params.hw_kernel_config.enable_cuda_graph_debug_mode && parallelism_config_.tp_size == 1
        && parallelism_config_.pp_size == 1 && role_type_ == RoleType::PDFUSION && !warm_up_ && !is_propose_
        && useStreamAsync() && useDeviceInput() && useDropBroadSync();
#endif
    // First instance() call may carry the arg+env resolved engine config; a
    // null/disabled config leaves the recorder Disabled.
    auto& recorder = ExecutionRecorder::instance(&params.profiling_debug_logging_config);
    if (!warm_up_ && !is_propose_ && recorder.needsConfiguration()) {
        ExecutionRecorder::Json metadata{{"tp_size", parallelism_config_.tp_size},
                                         {"dp_size", parallelism_config_.dp_size},
                                         {"world_size", parallelism_config_.world_size},
                                         {"num_layers", params.model_config_.num_layers},
                                         {"vocab_size", params.model_config_.vocab_size},
                                         {"max_seq_len", params.model_config_.max_seq_len},
                                         {"model_config", params.model_config_.to_string()},
                                         {"record_decode_sample_rate", record_decode_sample_rate_},
                                         {"decode_filter_policy", std::string("decode_step_sampling")},
                                         {"model_fingerprint", ExecutionRecorder::JsonValue()},
                                         {"scope", std::string("normal_executor")}};
        // Cache details are optional metadata; recording also supports executors without a cache manager.
        if (cache_manager_) {
            const auto& cache_config       = cache_manager_->cacheConfig();
            metadata["cache_block_tokens"] = cache_config.seq_size_per_block;
            metadata["cache_groups"]       = cache_config.groupNums();
            metadata["cache_config"]       = cache_config.debugString();
        }
        const bool configured =
            recorder.configure(parallelism_config_.world_rank, parallelism_config_.dp_rank, std::move(metadata));
        if (!configured) {
            RTP_LLM_LOG_WARNING("batch recorder initialization failed; configuration was not published");
        }
    }
    RTP_LLM_LOG_INFO("enable_detail_log_ = %d, tp_rank_ = %d", enable_detail_log_, tp_rank_);
    if (params.profiling_debug_logging_config.enable_model_inputs_log) {
        model_inputs_logger_ =
            std::make_shared<ModelInputsLogger>(params.parallelism_config.world_rank,
                                                params.profiling_debug_logging_config.log_file_backup_count,
                                                metrics_reporter_);
    }

    if (params.eplb_config.enable_eplb() && params.model_config_.moe_style != 0) {
        // use first moe layer weight as moe weight type
        int         first_moe_layer = params.model_config_.moe_layer_index.front();
        const auto& moe_kernel      = params.gpt_weights.layers[first_moe_layer].ffn_weights.moe_gate_weight->kernel;
        auto        moe_weight_type = torchDTypeToDataType(moe_kernel.dtype());
        bool        is_gated_activation = params.model_config_.isGatedActivation();
        auto        moe_inter_size      = is_gated_activation ? moe_kernel.size(1) / 2 : moe_kernel.size(1);

        expert_balancer_ = make_shared<ExpertBalancer>(params.model_config_.expert_num,
                                                       params.eplb_config.phy_exp_num(params.model_config_.expert_num),
                                                       params.model_config_.num_layers,
                                                       moe_inter_size,
                                                       params.model_config_.hidden_size,
                                                       params.parallelism_config,
                                                       std::pair<int64_t, int64_t>{0, params.model_config_.num_layers},
                                                       params.py_eplb,
                                                       moe_weight_type,
                                                       params.model_config_.quant_algo,
                                                       metrics_reporter_,
                                                       params.eplb_config);
    }

    // Scheduler limits the number of streams, but a stream may fan out into more sampler rows
    // through num_return_sequences or variable beams. Preallocate the common case and grow safely.
    const auto initial_sampler_batch_size =
        static_cast<size_t>(std::max<int64_t>(1, params.runtime_config.max_generate_batch_size));
    sampler_.reset(new Sampler(SamplerInitParams{initial_sampler_batch_size, false}));

    GptModelInitParams model_init_params(
        {params.gpt_weights,
         genModelDescription(params.model_config_, params.parallelism_config, params.eplb_config, params.moe_config),
         cache_manager ?
             std::make_optional(is_propose_ ? cache_manager->getMTPModuleGroupedCacheLayerLayout(propose_model_index_) :
                                              cache_manager->getMainModelGroupedCacheLayerLayout()) :
             std::nullopt,
         params.model_id,
         params.parallelism_config,
         params.hw_kernel_config,
         params.profiling_debug_logging_config,
         params.runtime_config,
         params.concurrency_config,
         params.sp_config,
         params.model_config_.max_seq_len,
         params.model_config_.hidden_size,
         cache_manager,
         is_propose_ ? std::make_optional(propose_model_index_) : std::nullopt,
         params.model_config_.hc_mult});
    model_init_params.owns_py_model                  = !warm_up_;
    model_init_params.metrics_reporter               = metrics_reporter_;
    model_init_params.hidden_state_capture_layer_ids = selectHiddenStateCaptureLayerIds(
        is_propose_ ? HiddenStateCaptureModelRole::DRAFT : HiddenStateCaptureModelRole::TARGET,
        role_type_,
        warm_up_,
        params.model_config_.hidden_state_capture_layer_ids);
    model_init_params.hidden_state_capture_dtype = params.model_config_.hidden_state_capture_dtype;
#if USING_CUDA || USING_ROCM
    if (params.hw_kernel_config.enable_cuda_graph && model_init_params.kv_cache_layer_layout.has_value()) {
        const auto& model_cache_config =
            is_propose_ ? cache_manager->getMTPModuleCacheConfig(propose_model_index_) : cache_manager->cacheConfig();
        const size_t runtime_tokens_per_block = model_cache_config.seq_size_per_block;
        const size_t max_reserved_step        = params.sp_config.speculativeReserveStep();
        const auto&  topology                 = model_init_params.kv_cache_layer_layout->topology();
        RTP_LLM_CHECK_WITH_INFO(params.model_config_.max_seq_len > 0,
                                "CUDA graph max sequence length must be positive");
        const size_t max_seq_len = static_cast<size_t>(params.model_config_.max_seq_len);
        const size_t real_width =
            CudaGraphRunner::captureKernelBlockTableWidth(topology, max_seq_len, max_reserved_step);

        // Fake callers use one uniform physical count for every group: decode
        // warmup reserves seq+reserve with model pages, generation-prefill
        // warmup reserves the same fake input length with cache pages, and idle batches use one.
        const size_t warmup_span = params.model_config_.attn_config.tokens_per_block;
        RTP_LLM_CHECK_WITH_INFO(warmup_span > 0 && runtime_tokens_per_block > 0,
                                "CUDA graph fake block spans must be positive");
        const size_t warmup_len           = warmUpInputLength(max_seq_len, max_reserved_step);
        const size_t decode_tokens        = warmup_len + max_reserved_step;
        const size_t decode_warmup_blocks = decode_tokens / warmup_span + (decode_tokens % warmup_span != 0);
        const size_t prefill_warmup_blocks =
            warmup_len / runtime_tokens_per_block + (warmup_len % runtime_tokens_per_block != 0);
        const size_t fake_count = std::max<size_t>({1, decode_warmup_blocks, prefill_warmup_blocks});
        const size_t fake_width = CudaGraphRunner::captureKernelBlockTableWidth(topology, fake_count);
        RTP_LLM_CHECK_WITH_INFO(std::max(real_width, fake_width) <= std::numeric_limits<int64_t>::max(),
                                "CUDA graph kernel block table width exceeds int64 range");
        model_init_params.kernel_block_table_width = std::max(real_width, fake_width);
    }
#endif

    if (!params.py_model.is_none()) {
        RTP_LLM_LOG_INFO("init executor with python model");
        model_.reset(new PyWrappedModel(model_init_params, params.py_model));
    } else if (test_model_factory) {
        RTP_LLM_LOG_INFO("init executor with test model factory");
        model_ = test_model_factory(model_init_params);
    } else {
        RTP_LLM_LOG_WARNING("py_model is None — model will not be initialized (test mode)");
    }

    // when warmup, cache manager maybe nullptr
    const auto& cache_config = cache_manager ?
                                   (is_propose_ ? cache_manager->getMTPModuleCacheConfig(propose_model_index_) :
                                                  cache_manager->cacheConfig()) :
                                   CacheConfig();

    const int async_worker_count =
        tp_rank_ > 0 || warm_up_ || is_propose_ ? 0 : params.runtime_config.output_dispatcher_worker_count;
    batch_stream_processor_.reset(new NormalBatchStreamProcessor(params.model_config_,
                                                                 params.pd_sep_config,
                                                                 params.profiling_debug_logging_config,
                                                                 cache_config,
                                                                 warm_up_,
                                                                 async_worker_count,
                                                                 params.hw_kernel_config.batch_invariant));
    LogitsProcessorFactory::init(params.model_config_,
                                 params.grammar_config,
                                 params.sp_config.tree_decode_config,
                                 params.parallelism_config.tp_rank == 0 && !warm_up_ ? metrics_reporter_ : nullptr);
    cudaProfilerBegin();
}

absl::Status NormalExecutor::process(const ScheduleOutput& schedule_output, int64_t schedule_time_us) {
    const auto&   streams               = schedule_output.streams;
    const int64_t process_start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
    if (schedule_time_us <= 0) {
        schedule_time_us = process_start_time_us;
    }
    RtpLLMExecutorMetricsCollector executor_collector;
    RtpLLMTokenPSMetricsCollector  tps_collector;
    auto                           tps_active_guard =
        tps_reporter_.makeActiveGuard(metrics_reporter_ && tp_rank_ == 0 && !warm_up_ && !streams.empty());
    auto wall_tps_active_guard =
        wall_tps_reporter_.makeActiveGuard(metrics_reporter_ && tp_rank_ == 0 && !warm_up_ && !streams.empty());
    GptModelInputs  model_input;
    last_executed_graph_batch_ = -1;
    GptModelOutputs model_output;
    bool qsa_forward_failed = false;
    SamplerOutput   sampler_output;
    RTP_LLM_PROFILE_FUNCTION();
    // Cap outstanding stream-async bookkeeping to one step unless DROP_BROAD_SYNC is on.
    // Still sync when gatherModelInput lacks NormalAsyncDeviceState; host
    // token/seq_len fallbacks race the previous worker.
    NormalDecodeLookaheadLease lookahead_lease;
    if (qwen4_decode_lookahead_ && !streams.empty()) {
        lookahead_lease.streams.reserve(streams.size());
        for (const auto& stream : streams) {
            if (!stream->tryAcquireNormalDecodeLookahead()) {
                lookahead_lease.release();
                break;
            }
            lookahead_lease.streams.push_back(stream);
        }
    }
    const bool lookahead     = !lookahead_lease.streams.empty();
    bool       worker_synced = false;
    if (useStreamAsync() && (!useDropBroadSync() || (qwen4_decode_lookahead_ && !lookahead))) {
        RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.wait_prev_dispatch(stream_count=%zu)", streams.size());
        dispatch_runner_.sync(cuda_graph::graphGetCurrentStream());
        worker_synced = true;
    }

    StreamGroups stream_groups(streams, lookahead);
    prepareGrpcNormalDeviceState(stream_groups);

    if (useStreamAsync() && useDropBroadSync() && !worker_synced && !lookahead
        && !gatherCanUseDeviceState(stream_groups)) {
        RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.wait_prev_dispatch(stream_count=%zu)", streams.size());
        dispatch_runner_.sync(cuda_graph::graphGetCurrentStream());
        worker_synced = true;
        // Rebuild StreamGroups after waiting: cached maxSeqLen/batch sizes can
        // be stale while the previous worker mutates GenerateStream host state.
        stream_groups = StreamGroups(streams);
        prepareGrpcNormalDeviceState(stream_groups);
    }

    auto&      execution_recorder = ExecutionRecorder::instance();
    const bool record_owner       = execution_recorder.enabled() && !warm_up_ && !is_propose_ && tp_rank_ == 0;
    // dp>1 idle steps fill batches with fake streams (mayAddFakeStream); a
    // fake-only batch carries no request slots and would drain the recorder's
    // total-bytes budget with is_fake lines, exactly like an idle alignment
    // round. Mixed real+fake batches keep recording (rows carry is_fake).
    const bool has_request_stream =
        std::any_of(streams.begin(), streams.end(), [](const GenerateStreamPtr& s) { return !s->isFakeStream(); });
    // Filter before CPU snapshot allocation/JSON work. Never emit a partial
    // mixed batch that could be mistaken for a replayable model input, and
    // skip idle alignment rounds: empty batches still enter process() under
    // FFN disaggregation and TP collectives, carry no request slots, and
    // would drain the recorder's total-bytes budget with requests:[] lines.
    // Decode-containing batches are thinned by record_decode_sample_rate_
    // (Bresenham-style credit): a step that fails sampling is skipped whole
    // (rate 0.0 records no decode step at all), so a mixed batch may lose its
    // prefill rows to a failed decode sample. sampleDecodeStep() sits last in
    // the short-circuit chain: warmup/propose/non-tp0 or batch-less steps
    // never spend credit.
    const bool    decode_batch = stream_groups.totalDecodeBatchSize() > 0;
    const int64_t record_id = shouldRecordBatch(record_owner, has_request_stream, stream_groups.totalModelBatchSize())
                                      && (!decode_batch || sampleDecodeStep()) ?
                                  execution_recorder.nextId() :
                                  0;
    {
        RTP_LLM_PROFILE_SCOPE("executor.gather_model_input");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        auto    model_input_status =
            batch_stream_processor_->gatherModelInput(stream_groups, buffer_holder_, record_id != 0);
        RETURN_IF_STATUS_OR_ERROR(model_input_status);
        model_input                              = std::move(model_input_status.value());
        model_input.record_execution_id          = record_id;
        executor_collector.gather_model_input_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }
    {
        RTP_LLM_PROFILE_SCOPE("executor.tp_sync_input");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        model_input.skip_run  = streams.empty();

        // Move metadata to CUDA before tpSyncModelInputs so broadcasts use the
        // GPU packed-buffer path instead of CPU execBroadcastCpu/unpack loops.
        if (!lookahead) {
            ensureModelInputsOnCuda(model_input, "process.before_tp_sync");
        }

        tpSyncModelInputs(model_input, parallelism_config_);
        if (model_input.skip_run) {
            return absl::OkStatus();
        }

        // Post-sync guard for fields not covered by the root device bitmap
        // (notably sequence_lengths_plus_1) before model_->forward.
        if (!lookahead) {
            ensureModelInputsOnCuda(model_input, "process.after_tp_sync");
        }

        executor_collector.tp_sync_input_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    if (profile_step_start_) {
        profile_step_start_();
    }

    std::shared_ptr<RecordedBatch> recorded_batch;
    if (tp_rank_ == 0 && model_input.record_execution_id) {
        try {
            recorded_batch = recordBatchInputs(model_input, stream_groups);
        } catch (const std::exception& e) {
            execution_recorder.reportSnapshotError(e.what());
        }
    }

    // make sure last model input is released before forward
    // TensorHolder release point (NormalExecutor): after current TP sync has
    // consumed model-input H2D staging, advance the one-extra-round hold window
    // for model-input sources and previous sampler-input host tensors.
    buffer_holder_.release();
    // PyWrappedModel TensorHolder release point for the previous model forward.
    model_->releaseBuffers();

    {
        // update kv cache
        if (model_input.kv_cache_update_mapping.defined() && model_input.kv_cache_update_mapping.numel() > 0) {
            RTP_LLM_PROFILE_SCOPE("executor.kv_cache_update");
            RTP_LLM_CHECK_WITH_INFO(static_cast<bool>(cache_manager_), "cache update mapping requires a cache manager");
            cache_manager_->blockBatchCopyForForward(model_input.kv_cache_update_mapping,
                                                     model_input.kv_cache_group_tags,
                                                     model_input.kv_cache_copy_token_lengths);
        }
    }
    {
        bool force = tp_rank_ == 0 && enable_detail_log_;
        if (force) {
            RTP_LLM_LOG_INFO("model_input: %s", model_input.debugString(force).c_str());
        } else {
            RTP_LLM_LOG_TRACE("model_input: %s", model_input.debugString(force).c_str());
        }
        RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.model_forward(ctx_batch=%zu,gen_batch=%zu,tokens=%zu,max_seq=%zu)",
                                      stream_groups.totalContextBatchSize(),
                                      stream_groups.totalDecodeBatchSize(),
                                      stream_groups.modelExecuteTokenSize(),
                                      stream_groups.maxSeqLen());
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        if (model_inputs_logger_) {
            const auto role = is_propose_ ? ModelInputsModelRole::DRAFT : ModelInputsModelRole::NORMAL;
            model_inputs_logger_->log(model_input, role, model_->model_id_);
        }
        // Single-host DP/EP ranks enter the same MegaMoE collectives. Count fake-only and
        // unsampled forwards too, so real batches on different ranks share a step number.
        if (record_owner && record_aligned_dp_forwards_) {
            ++dp_forward_step_;
        }
        const bool    record_forward   = recorded_batch && record_aligned_dp_forwards_;
        const int64_t forward_start_us = record_forward ? monotonicTimeUs() : 0;
        ForwardCacheCompletion cache_completion(model_input.serving_prefixes,
            [] { cuda_graph::graphGetCurrentStream().synchronize(); }, failed_forward_cache_pages);
        // Settle HiSparse per request. Record the model batch row range the
        // gatherer assigned every stream: decode rows first, then one block of
        // rows per context stream. Default-OFF skips all of it: no row map, no
        // staging, no verdict bookkeeping.
        const bool hisparse = hasHostMain();
        std::vector<std::pair<GenerateStreamPtr, QsaRequestRows>> request_rows;
        std::vector<std::pair<size_t, int>>                       host_write_windows;
        size_t                                                    model_rows = 0;
        const auto& decode_streams = stream_groups.decodeStreams();
        if (hisparse) {
            torch::Tensor  lengths;
            const int32_t* tokens = nullptr;
            if (std::any_of(decode_streams.begin(), decode_streams.end(), [](const auto& stream) {
                    return stream->streamCacheResource().hasHostWriteReservation();
                })) {
                lengths = model_input.sequence_lengths.to(torch::kCPU, torch::kInt32).contiguous();
                tokens  = lengths.const_data_ptr<int32_t>();
                (void)cache_completion.owners();
            }
            for (const auto& stream : decode_streams) {
                const auto rows = static_cast<size_t>(lookahead ? 1 : stream->currentBatchSize());
                if (tokens != nullptr && stream->streamCacheResource().hasHostWriteReservation()) {
                    RTP_LLM_CHECK(
                        std::all_of(tokens, tokens + rows, [&](int32_t value) { return value == *tokens; }));
                    host_write_windows.emplace_back(request_rows.size(), *tokens + 1);
                }
                if (tokens != nullptr) {
                    tokens += rows;
                }
                request_rows.emplace_back(stream, QsaRequestRows{model_rows, rows});
                model_rows += rows;
            }
            for (const auto& stream : stream_groups.contextStreams()) {
                const auto rows = static_cast<size_t>(stream->currentBatchSize());
                if (stream->streamCacheResource().usesHostWriteWindow()
                    && stream->streamCacheResource().hasHostWriteReservation()) {
                    host_write_windows.emplace_back(request_rows.size(),
                                                    stream->prefixLength() + stream->currentChunkLen());
                    (void)cache_completion.owners();
                }
                request_rows.emplace_back(stream, QsaRequestRows{model_rows, rows});
                model_rows += rows;
            }
        }
        std::vector<TaggedBlockIdPair> linear_copies;
        RETURN_IF_STATUS_ERROR(prepareLinearPrefill(model_input, stream_groups, parallelism_config_,
                                                   *cache_manager_, cache_completion, linear_copies));
        lookahead_lease.forward_started = lookahead;
        model_output               = std::move(model_->forward(model_input));
        last_executed_graph_batch_ = model_output.executed_graph_batch;
        if (!hisparse) {
            if (!linear_copies.empty()) {
                cache_manager_->blockBatchCopyByGroup(linear_copies);
            }
            cache_completion.finish(true);
        } else {
            // The model already all-reduced these verdicts with Max over TP, so
            // every rank settles the same requests without another collective.
            QsaRowSettlement settlement(model_rows);
            const auto&      errors = model_output.qsa_host_row_errors;
            if (errors.defined()) {
                const auto host_errors = errors.to(torch::kCPU, torch::kInt32).contiguous().reshape({-1});
                settlement.absorb(host_errors.const_data_ptr<int32_t>(), static_cast<size_t>(host_errors.numel()));
                for (const auto& [stream, rows] : request_rows) {
                    if (!settlement.requestClean(rows)) {
                        stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "Invalid QSA Host row in forward");
                    }
                }
            }
            // Enqueue the private LINEAR checkpoint copies first. They only
            // touch this request's own checkpoint and decode-handoff pages, and
            // a throwing workspace allocation or copy must land before any Main
            // snapshot is published, not after.
            if (!linear_copies.empty()) {
                cache_manager_->blockBatchCopyByGroup(linear_copies);
            }
            // Then fence the producer stream, so the staged D2H reads settled
            // pages and a lost fence quarantines the owners and throws here,
            // leaving every Main snapshot unpublished.
            cache_completion.fence();
            // Stage every seal before publishing any of them: a request whose
            // copy or validation fails must not leave a sibling's Main snapshot
            // published and its old Device pages released.
            std::vector<std::shared_ptr<HostSealStage>> staged(host_write_windows.size());
            for (size_t index = 0; index < host_write_windows.size(); ++index) {
                const auto& [request, end] = host_write_windows[index];
                if (!settlement.requestClean(request_rows[request].second)) {
                    continue;
                }
                staged[index] = request_rows[request].first->streamCacheResource().stageHostWriteWindow(end);
                if (!staged[index]) {
                    settlement.failRequest(request_rows[request].second);
                }
            }
            for (size_t index = 0; index < host_write_windows.size(); ++index) {
                const auto request = host_write_windows[index].first;
                auto&      stream  = request_rows[request].first;
                if (!settlement.requestClean(request_rows[request].second)) {
                    // Dropping the stage rolls this request's seal back: it
                    // keeps its Device pages and its Host prefix length.
                    staged[index].reset();
                } else if (staged[index] != nullptr
                           && stream->streamCacheResource().commitStagedHostWriteWindow(staged[index])) {
                    continue;
                } else {
                    settlement.failRequest(request_rows[request].second);
                }
                if (!stream->hasError()) {
                    stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "Main Host write window could not be sealed");
                }
            }
            // Publish each row's LINEAR frontier on its own verdict; a failed
            // sibling rolls back only its own bank and ticket.
            cache_completion.finishRows([&](size_t row) { return settlement.rowCommitted(row); });
            qsa_forward_failed = !request_rows.empty()
                                 && std::none_of(request_rows.begin(), request_rows.end(), [&](const auto& entry) {
                                        return settlement.requestClean(entry.second);
                                    });
        }
        if (record_forward) {
            recorded_batch->setDpForward(
                parallelism_config_.dp_rank, dp_forward_step_, forward_start_us, monotonicTimeUs());
        }
        executor_collector.model_forward_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }
    if (expert_balancer_) {
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        expert_balancer_->stepForward(*model_, executor_collector);
        executor_collector.eplb_step_latency_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    if (auto capture_error = model_->takeDeferredHiddenStateCaptureError(); capture_error.has_value()) {
        cudaSyncAndCheck();
        model_->releaseBuffers();
        for (const auto& stream : streams) {
            stream->reportError(ErrorCode::EXECUTION_EXCEPTION, *capture_error);
        }
        if (profile_step_finish_) {
            profile_step_finish_();
        }
        return absl::OkStatus();
    }

    // Every request failed, so there is nothing left for the sampler. A batch
    // with surviving requests continues: gather and dispatch already skip the
    // errored streams, which keeps valid siblings on the all-valid path.
    if (qsa_forward_failed) {
        cudaSyncAndCheck();
        model_->releaseBuffers();
        for (const auto& stream : streams) {
            if (!stream->hasError()) {
                stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "Invalid QSA Host row in forward");
            }
        }
        if (profile_step_finish_) {
            profile_step_finish_();
        }
        return absl::OkStatus();
    }

    if (tp_rank_ > 0 || warm_up_ || streams.size() == 0) {
        cudaSyncAndCheck();
        model_->releaseBuffers();
        if (profile_step_finish_) {
            profile_step_finish_();
        }
        return absl::OkStatus();
    }

    if (model_output.routed_experts.defined()) {
        const auto& device_rows = model_output.routed_experts;
        RTP_LLM_CHECK_WITH_INFO(device_rows.dim() == 3 && device_rows.size(0) == static_cast<int64_t>(stream_groups.modelExecuteTokenSize()),
                                "router must provide one row per executed input token");
        auto cpu_rows = torch::empty(device_rows.sizes(), torch::TensorOptions().dtype(torch::kInt16).pinned_memory(true));
        // Enqueue before the sampler event, on the producer stream. An overlapping dispatch
        // reads this batch's pinned storage, never the workspace reused by the next graph.
        cpu_rows.copy_(device_rows, /*non_blocking=*/true);
        model_output.routed_experts = std::move(cpu_rows);
    }
    // Gather selects the execution mode from non-errored streams in model order.
    // Use that same decision: streams.front() may already have failed or be reordered.
    const bool zero_token_batch = model_input.skip_lm_head;
    if (!zero_token_batch) {
        RTP_LLM_PROFILE_SCOPE("executor.sampler_forward");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();

        // Sampler input still reads CPU stream state mutated by the previous
        // worker. DROP_BROAD_SYNC therefore needs this narrow sync unless an
        // earlier host-fallback gather already waited.
        if (useStreamAsync() && useDropBroadSync() && !worker_synced) {
            RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.wait_prev_dispatch_pre_sampler(stream_count=%zu)", streams.size());
            dispatch_runner_.sync(cuda_graph::graphGetCurrentStream());
            worker_synced = true;
            // Rebuild after waiting so sampler buffers use the current seqLength
            // instead of appending one column behind.
            stream_groups = StreamGroups(streams);
        }
        if (lookahead) {
            for (const auto& stream : lookahead_lease.streams) {
                stream->step();
            }
        }

        CHECK_AND_RETURN_REF(sampler_input,
                             batch_stream_processor_->gatherSamplerInput(stream_groups, model_input, model_output));
        holdSamplerInputHostBuffers(buffer_holder_, sampler_input);
        sampler_output = std::move(sampler_->forward(sampler_input));
        RTP_LLM_LOG_DEBUG("sampler forward done");
        executor_collector.sample_input_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    // Stream-async dispatch is opt-in and only useful for decode-only batches:
    // the next iteration can overlap forward prep with worker D2H/update work.
    // Prefill gets no overlap benefit and would only add worker startup cost.
    const bool is_decode_only = stream_groups.totalContextBatchSize() == 0 && stream_groups.totalDecodeBatchSize() > 0;
    // Beam fanout changes host batch sizes and KV ownership. The scheduler and
    // StreamGroups must observe that bookkeeping before starting another step;
    // NormalAsyncDeviceState only mirrors single-sequence decode today.
    const bool single_sequence_streams = std::none_of(streams.begin(), streams.end(), [](const auto& stream) {
        return stream->hasNumBeams() || stream->numReturnSequences() > 1;
    });
    StreamGroups::TokenCountsByPriority token_counts_by_priority;
    if (metrics_reporter_ && tp_rank_ == 0) {
        token_counts_by_priority = stream_groups.tokenCountsByPriority();
    }
    if (recorded_batch) {
        recorded_batch->setStepDurationUs(autil::TimeUtility::currentTimeInMicroSeconds() - process_start_time_us);
    }
    if (useStreamAsync() && is_decode_only && single_sequence_streams && !zero_token_batch) {
        RTP_LLM_PROFILE_SCOPE("executor.dispatch_output(stream_async)");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();

        // Record as soon as sampler outputs are valid so the worker waits with
        // cudaStreamWaitEvent before pinned D2H staging.
        auto sampler_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        sampler_event->record(cuda_graph::graphGetCurrentStream());

        // Metrics and KV release stay on the main thread; dispatch_output_us
        // now measures launch cost, while worker time is in async_runner.thread.
        executor_collector.dispatch_output_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
        int64_t tps_execute_time_us           = autil::TimeUtility::currentTimeInMicroSeconds() - schedule_time_us;
        if (tps_execute_time_us <= 0) {
            tps_execute_time_us = autil::TimeUtility::currentTimeInMicroSeconds() - process_start_time_us;
        }
        reportMetrics(stream_groups, executor_collector, tps_collector, tps_execute_time_us, token_counts_by_priority);

        auto status                     = dispatchOutputAsync(stream_groups,
                                          std::move(model_output),
                                          std::move(sampler_output),
                                          std::move(sampler_event),
                                          profile_step_finish_,
                                          std::move(recorded_batch));
        lookahead_lease.forward_started = false;
        return status;
    }

    {
        RTP_LLM_PROFILE_SCOPE("executor.dispatch_output");
        int64_t      start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        absl::Status result;
        if (zero_token_batch) {
            cudaSyncAndCheck();
            result = batch_stream_processor_->dispatchPrefillOnly(stream_groups,
                                                                  model_output.generation_prefill_cuda_graph_status,
                                                                  model_output.routed_experts);
        } else {
            MergedOutput merge_outputs{std::move(model_output), std::move(sampler_output), std::move(recorded_batch)};
            if (useDeviceInput()) {
                publishNormalDeviceState(stream_groups, merge_outputs.sampler_output);
            }
            result = batch_stream_processor_->dispatch(stream_groups, merge_outputs);
        }
        executor_collector.dispatch_output_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
        int64_t tps_execute_time_us           = autil::TimeUtility::currentTimeInMicroSeconds() - schedule_time_us;
        if (tps_execute_time_us <= 0) {
            tps_execute_time_us = autil::TimeUtility::currentTimeInMicroSeconds() - process_start_time_us;
        }
        reportMetrics(stream_groups, executor_collector, tps_collector, tps_execute_time_us, token_counts_by_priority);

        if (profile_step_finish_) {
            profile_step_finish_();
        }
        return result;
    }
}

void NormalExecutor::reportMetrics(const StreamGroups&                        stream_groups,
                                   RtpLLMExecutorMetricsCollector&            executor_collector,
                                   RtpLLMTokenPSMetricsCollector&             tps_collector,
                                   int64_t                                    tps_execute_time_us,
                                   const StreamGroups::TokenCountsByPriority& token_counts_by_priority) {
    if (tp_rank_ > 0) {
        return;
    }
    if (metrics_reporter_) {
        executor_collector.context_batch_size  = stream_groups.totalContextBatchSize();
        executor_collector.generate_batch_size = stream_groups.totalDecodeBatchSize();
        executor_collector.execute_token_size  = stream_groups.modelExecuteTokenSize();
        executor_collector.max_seq_len         = stream_groups.maxSeqLen();
        if (executor_collector.context_batch_size != 0) {
            executor_collector.context_batch_size_when_has_context  = executor_collector.context_batch_size;
            executor_collector.generate_batch_size_when_has_context = executor_collector.generate_batch_size;
            executor_collector.execute_token_size_when_has_context  = executor_collector.execute_token_size;
            executor_collector.max_seq_len_when_has_context         = executor_collector.max_seq_len;
        }
        metrics_reporter_->report<RtpLLMExecutorMetrics, RtpLLMExecutorMetricsCollector>(nullptr, &executor_collector);

        tps_collector.addTokenSize(stream_groups.contextExecuteTokenSize(),
                                   stream_groups.contextExecuteTokenSizeWithCache(),
                                   stream_groups.totalDecodeBatchSize(),
                                   stream_groups.modelExecuteTokenSize(),
                                   tps_execute_time_us);
        tps_collector.addTokenSizeByPriority(token_counts_by_priority, tps_execute_time_us);
        tps_reporter_.report(&tps_collector);
        wall_tps_reporter_.report(&tps_collector);
    }
}

bool NormalExecutor::updateEplbConfig(const EPLBConfig& config) {
    if (expert_balancer_) {
        return expert_balancer_->updateEplbConfig(config);
    }
    return true;
}

bool NormalExecutor::useStreamAsync() const {
    static const bool enabled = []() {
        return readEnvFlagOnce("RTP_LLM_STREAM_ASYNC", "normal-stream-async", "useStreamAsync");
    }();
    return enabled;
}

bool NormalExecutor::useDropBroadSync() const {
    static const bool enabled = []() {
        return readEnvFlagOnce("RTP_LLM_DROP_BROAD_SYNC", "normal-drop-broad-sync", "enabled");
    }();
    return enabled;
}

bool NormalExecutor::useDeviceInput() const {
    static const bool enabled = []() {
        return readEnvFlagOnce("RTP_LLM_DEVICE_INPUT", "normal-device-input", "enabled");
    }();
    return enabled;
}

bool NormalExecutor::checkDeviceInput() const {
    static const bool enabled = []() {
        return readEnvFlagOnce("RTP_LLM_DEVICE_INPUT_CHECK", "normal-device-input", "enabled");
    }();
    return enabled;
}

void NormalExecutor::ensureModelInputsOnCuda(GptModelInputs& model_input, const char* tag) {
    if (!useDeviceInput()) {
        return;
    }

    auto to_cuda = [this, tag](torch::Tensor& tensor, const char* name) {
        if (!tensor.defined() || tensor.is_cuda()) {
            return;
        }
        if (tensor.numel() == 0) {
            tensor = torch::empty(tensor.sizes(), torch::TensorOptions(tensor.dtype()).device(torch::kCUDA));
            return;
        }
        if (!tensor.is_pinned()) {
            // Non-pinned CPU H2D forces a synchronous copy, defeating the
            // whole point of pre-staging tensors to CUDA. Fall back rather
            // than abort, but warn loudly so we can fix the producer.
            RTP_LLM_LOG_WARNING(
                "[normal-device-input] %s.%s is CPU but not pinned; H2D falls back to blocking copy", tag, name);
            tensor = tensor.to(torch::kCUDA);
            return;
        }
        // non_blocking=true requires the source tensor to outlive the copy;
        // the holder keeps a reference until the next process() iteration
        // releases it (after the broadcast has consumed the tensor).
        buffer_holder_.hold_host(tensor);
        tensor = tensor.to(torch::kCUDA, /*non_blocking=*/true);
    };

    to_cuda(model_input.combo_tokens, "combo_tokens");
    to_cuda(model_input.input_lengths, "input_lengths");
    to_cuda(model_input.sequence_lengths, "sequence_lengths");
    to_cuda(model_input.prefix_lengths, "prefix_lengths");
    to_cuda(model_input.sequence_lengths_plus_1, "sequence_lengths_plus_1");
    to_cuda(model_input.lm_output_indexes, "lm_output_indexes");
    to_cuda(model_input.custom_output_indexes, "custom_output_indexes");
    checkModelInputsOnCuda(model_input, tag);
}

void NormalExecutor::checkModelInputsOnCuda(const GptModelInputs& model_input, const char* tag) const {
    if (!checkDeviceInput()) {
        return;
    }
    auto check = [tag](const torch::Tensor& tensor, const char* name) {
        if (!tensor.defined()) {
            return;
        }
        RTP_LLM_CHECK_WITH_INFO(tensor.is_cuda(),
                                "[normal-device-input] %s.%s expected CUDA tensor, got device=%s numel=%ld",
                                tag,
                                name,
                                tensor.device().str().c_str(),
                                tensor.numel());
    };
    check(model_input.combo_tokens, "combo_tokens");
    check(model_input.input_lengths, "input_lengths");
    check(model_input.sequence_lengths, "sequence_lengths");
    check(model_input.prefix_lengths, "prefix_lengths");
    check(model_input.sequence_lengths_plus_1, "sequence_lengths_plus_1");
    check(model_input.lm_output_indexes, "lm_output_indexes");
    check(model_input.custom_output_indexes, "custom_output_indexes");
}

bool NormalExecutor::gatherCanUseDeviceState(const StreamGroups& stream_groups) const {
    // Decode-only batch is the only shape the device-state path supports.
    if (stream_groups.totalContextBatchSize() != 0 || stream_groups.totalDecodeBatchSize() == 0) {
        return false;
    }
    for (const auto& stream : stream_groups.decodeStreams()) {
        // Use config-only proxies for the batch-1 check. currentBatchSize() reads
        // outputTokenLen() → seqLength() which itself races with the worker we're
        // trying to decide whether to skip syncing.
        if (stream->hasNumBeams() || stream->numReturnSequences() > 1) {
            return false;
        }
        bool has_blocking_stateful_processor = false;
        for (const auto& processor : stream->getAllLogitsProcessorPtr()) {
            if (processor != nullptr && processor->isStateful() && !processor->supportsNormalAsyncDeviceState()) {
                has_blocking_stateful_processor = true;
                break;
            }
        }
        // NormalAsyncDeviceState mirrors token ids and sequence length. Stateful
        // processors that cannot publish their own device-side next-step state
        // still need the old wait before the next sampler consumes logits.
        if (has_blocking_stateful_processor && stream->hasPendingAsyncBookkeeping()) {
            return false;
        }
        const auto& state = stream->getNormalAsyncDeviceState();
        if (!state.last_sample_token_gpu.defined() || !state.last_sample_token_gpu.is_cuda()
            || !state.next_seq_len_gpu.defined() || !state.next_seq_len_gpu.is_cuda()) {
            return false;
        }
    }
    return true;
}

void NormalExecutor::prepareGrpcNormalDeviceState(const StreamGroups& stream_groups) {
    // publishNormalDeviceState (the per-step refresher) is gated on
    // useDeviceInput(); without the same gate here the published snapshot goes
    // stale and GenerateStateMachine overrides incrKVBlock with an old seq_len,
    // skipping block-boundary allocation on PD decode.
    if (!useDeviceInput()) {
        return;
    }
    if (role_type_ != RoleType::DECODE || stream_groups.totalContextBatchSize() != 0
        || stream_groups.totalDecodeBatchSize() == 0) {
        return;
    }

    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    for (const auto& stream : stream_groups.decodeStreams()) {
        if (!stream->consumeGrpcNormalDeviceStatePending()) {
            continue;
        }
        const auto& state = stream->getNormalAsyncDeviceState();
        if (state.last_sample_token_gpu.defined() && state.last_sample_token_gpu.is_cuda()
            && state.next_seq_len_gpu.defined() && state.next_seq_len_gpu.is_cuda()) {
            continue;
        }
        if (stream->outputTokenLen() != 1) {
            continue;
        }
        const auto current_batch_size = stream->currentBatchSize();
        if (current_batch_size != 1) {
            RTP_LLM_LOG_WARNING("[normal-device-state] skip grpc publish: stream=%ld cur_bs=%d",
                                stream->streamId(),
                                current_batch_size);
            continue;
        }

        auto current_tokens = stream->currentExecuteTokens(0);
        if (current_tokens.size() != 1) {
            RTP_LLM_LOG_WARNING("[normal-device-state] skip grpc publish: stream=%ld token_count=%zu",
                                stream->streamId(),
                                current_tokens.size());
            continue;
        }

        const auto seq_length = stream->seqLength();
        stream->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
            .epoch                 = 0,
            .last_sample_token_gpu = torch::full({1}, static_cast<int64_t>(current_tokens[0]), cuda_i32),
            .next_seq_len_gpu      = torch::full({1}, static_cast<int64_t>(seq_length), cuda_i32),
            .last_real_seq_len     = seq_length,
            .next_real_seq_len     = seq_length,
        });
    }
}

void NormalExecutor::publishNormalDeviceState(const StreamGroups& stream_groups, const SamplerOutput& sampler_output) {
    RTP_LLM_PROFILE_SCOPE("executor.publish_normal_device_state");

    auto all_streams = stream_groups.allStreams();
    if (all_streams.empty()) {
        return;
    }

    auto clear_states = [&all_streams]() {
        for (auto& stream : all_streams) {
            stream->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{});
        }
    };

    const auto& token_ids = sampler_output.token_ids;
    if (!token_ids.defined() || token_ids.numel() == 0 || token_ids.dim() < 1) {
        RTP_LLM_LOG_WARNING("[normal-device-state] skip publish: token_ids undefined/empty");
        clear_states();
        return;
    }

    for (const auto& stream : all_streams) {
        if (stream->currentBatchSize() != 1 || stream->nextBatchSize() != 1) {
            RTP_LLM_LOG_WARNING(
                "[normal-device-state] skip publish: only batch-1 decode is supported, stream=%ld cur_bs=%d next_bs=%d",
                stream->streamId(),
                stream->currentBatchSize(),
                stream->nextBatchSize());
            clear_states();
            return;
        }
    }

    const auto    cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    torch::Tensor token_ids_gpu =
        (token_ids.is_cuda() && token_ids.scalar_type() == torch::kInt32) ? token_ids : token_ids.to(cuda_i32);
    const int64_t token_rows = token_ids_gpu.size(0);
    if (token_rows < static_cast<int64_t>(all_streams.size())) {
        RTP_LLM_LOG_WARNING(
            "[normal-device-state] skip publish: token_ids rows=%ld stream_count=%zu", token_rows, all_streams.size());
        clear_states();
        return;
    }

    int64_t batch_idx_out = 0;
    for (auto& stream : all_streams) {
        // Middle chunks do not commit a token or advance logits processor state.
        if (stream->isMiddleChunk()) {
            batch_idx_out += 1;
            continue;
        }
        torch::Tensor last_sample_token_gpu;
        if (token_ids_gpu.dim() == 1) {
            last_sample_token_gpu = token_ids_gpu.narrow(0, batch_idx_out, 1).to(torch::kInt32);
        } else {
            const int64_t last_col = token_ids_gpu.size(-1) - 1;
            last_sample_token_gpu =
                token_ids_gpu.narrow(0, batch_idx_out, 1).select(-1, last_col).reshape({1}).to(torch::kInt32);
        }

        // Mirror next_seq_len_gpu on host for the next iter's scheduler.
        // Fall back to live seqLength only on first publish (no prior worker).
        const auto& prev_state = stream->getNormalAsyncDeviceState();
        const int   cur_real_seq_len =
            prev_state.next_real_seq_len > 0 ? prev_state.next_real_seq_len : stream->seqLength();

        torch::Tensor cur_seq_len_gpu;
        const auto&   prev_next_seq_len = prev_state.next_seq_len_gpu;
        if (prev_next_seq_len.defined() && prev_next_seq_len.is_cuda()) {
            cur_seq_len_gpu = prev_next_seq_len;
        } else {
            cur_seq_len_gpu = torch::full({1}, static_cast<int64_t>(cur_real_seq_len), cuda_i32);
        }

        for (const auto& processor : stream->getAllLogitsProcessorPtr()) {
            if (processor != nullptr && processor->supportsNormalAsyncDeviceState()) {
                processor->prepareNormalAsyncUpdate(last_sample_token_gpu, 1);
            }
        }

        GenerateStream::NormalAsyncDeviceState state;
        state.last_sample_token_gpu = std::move(last_sample_token_gpu);
        state.next_seq_len_gpu      = (cur_seq_len_gpu + 1).to(torch::kInt32);
        if (has_engram_) {
            torch::Tensor previous = prev_state.engram_token_window_gpu;
            if (!previous.defined()) {
                // The first publication (including PD admission) owns stable
                // host history. Later rounds use the immutable GPU tail.
                auto                 history = stream->completeTokenIdsVec(0);
                std::vector<int32_t> tail(3, -1);
                for (int lag = 0; lag < 3 && lag < static_cast<int>(history.size()); ++lag) {
                    tail[lag] = history[history.size() - 1 - lag];
                }
                previous = torch::tensor(tail, cuda_i32).reshape({1, 3});
            }
            state.engram_token_window_gpu =
                torch::cat({state.last_sample_token_gpu.reshape({1, 1}), previous.narrow(1, 0, 3)}, 1);
        }
        state.last_real_seq_len = cur_real_seq_len;
        state.next_real_seq_len = cur_real_seq_len + 1;
        if (qwen4_decode_lookahead_ && stream_groups.totalContextBatchSize() == 0) {
            state.decode_lookahead = stream->canLookAheadNormalDecode(state.next_real_seq_len);
        }
        stream->setNormalAsyncDeviceState(std::move(state));
        batch_idx_out += 1;
    }
}

absl::Status NormalExecutor::dispatchOutputAsync(const StreamGroups&            stream_groups,
                                                 GptModelOutputs                model_output,
                                                 SamplerOutput                  sampler_output,
                                                 std::shared_ptr<torch::Event>  sampler_event,
                                                 std::function<void()>          profile_step_finish,
                                                 std::shared_ptr<RecordedBatch> recorded_batch) {
    RTP_LLM_PROFILE_SCOPE("executor.dispatch_output_async");

    if (useDeviceInput()) {
        publishNormalDeviceState(stream_groups, sampler_output);
    }

    auto* processor           = batch_stream_processor_.get();
    auto  stream_groups_copy  = stream_groups;
    auto  model_output_copy   = std::move(model_output);
    auto  sampler_output_copy = std::move(sampler_output);

    // Claim each stream's KV resource before handing work to the runner so
    // releaseResource defers while the worker reads/updates those blocks.
    auto streams_for_inc = stream_groups_copy.allStreams();
    std::vector<std::shared_ptr<void>> previous_decode_pages;
    for (auto& s : streams_for_inc) {
        s->incPendingAsyncBookkeeping();
        if (qwen4_decode_lookahead_ && sampler_event) {
            s->reserveNormalDecodeBlocks(previous_decode_pages);
        }
    }

    dispatch_runner_.launch([processor,
                             stream_groups_copy  = std::move(stream_groups_copy),
                             model_output_copy   = std::move(model_output_copy),
                             sampler_output_copy = std::move(sampler_output_copy),
                             sampler_event,
                             previous_decode_pages = std::move(previous_decode_pages),
                             recorded_batch        = std::move(recorded_batch)]() mutable {
        RTP_LLM_PROFILE_SCOPE("executor.dispatch_output_worker");

        // Local ownership submits on normal return and on worker exceptions,
        // without retaining the snapshot in AsyncRunner's stored callback.
        auto batch_record   = std::move(recorded_batch);
        auto worker_streams = stream_groups_copy.allStreams();

        // RAII: every captured stream is decremented exactly once, and the
        // value capture keeps GenerateStreamPtr alive until after dec runs.
        auto dec_guard = std::shared_ptr<void>(nullptr, [worker_streams](void*) {
            for (auto& s : worker_streams) {
                s->decPendingAsyncBookkeepingAndMaybeRelease();
            }
        });

        if (!previous_decode_pages.empty()) {
            // The next page table can retire pages that this replay still
            // owns. Release those references once this replay has finished.
            sampler_event->synchronize();
            previous_decode_pages.clear();
        }

        // Queue a stream wait, then do pinned D2H on the worker stream while
        // the main thread continues to the next gather.
        if (sampler_event) {
            sampler_event->block(cuda_graph::graphGetCurrentStream());
        }

        auto status = processor->dispatch(stream_groups_copy,
                                          {std::move(model_output_copy), std::move(sampler_output_copy), batch_record});
        if (!status.ok()) {
            RTP_LLM_LOG_ERROR("[normal-stream-async] dispatch (worker) failed: %s", status.ToString().c_str());
        }
        // dec_guard destructs here, dec'ing each stream's pending count.
    });

    // Kineto requires profiler enable/disable on the same thread. Keep finish
    // on the engine loop thread even when output dispatch runs asynchronously.
    if (profile_step_finish) {
        profile_step_finish();
    }

    return absl::OkStatus();
}

absl::Status NormalExecutor::quiesce() {
    dispatch_runner_.sync(cuda_graph::graphGetCurrentStream());
    cuda_graph::graphDeviceSynchronize();
    // Drop staging references after the last asynchronous dispatcher has joined.
    buffer_holder_.release();
    buffer_holder_.release();
    if (model_) {
        model_->releaseBuffers();
        model_->releaseBuffers();
    }
    return absl::OkStatus();
}

}  // namespace rtp_llm
