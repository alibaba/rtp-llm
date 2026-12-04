
#pragma once
#include <algorithm>
#include <cstdint>
#include <c10/core/InferenceMode.h>
#include "rtp_llm/cpp/models/HiddenStateCapturePublisher.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/models/GenerationPrefillCudaGraphEligibility.h"
#include "rtp_llm/cpp/models/eplb/ExpertBalancer.h"

#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/config/ModelConfig.h"
#include "rtp_llm/models_py/bindings/core/torch_utils/TypeConvert.h"
#include <limits>
#include <optional>
#include <string>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <utility>
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/models_py/bindings/core/DeviceData.h"
#include <pybind11/pybind11.h>
#include <pybind11/embed.h>
#include <pybind11/stl.h>
#include "rtp_llm/models_py/bindings/OpDefsUtils.h"
// cuda_graph_base.h is platform-agnostic (only defines GraphParams/CudaGraphState structs),
// safe to include unconditionally. cuda_graph_runner.h requires CUDA/ROCm runtime.
#include "rtp_llm/cpp/cuda_graph/cuda_graph_base.h"
#if USING_CUDA || USING_ROCM
#include "rtp_llm/cpp/cuda_graph/cuda_graph_runner.h"
#endif
#if USING_CUDA
#include "rtp_llm/models_py/bindings/cuda/cuda_host_utils.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/attention_input_metadata.h"
#endif
#include "rtp_llm/cpp/models/context_parallel/ContextParallelProcessorBase.h"
#include "rtp_llm/models_py/bindings/core/DeviceData.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/models_py/bindings/core/CacheStoreAsyncWriter.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"

namespace py = pybind11;

namespace rtp_llm {

namespace test {
struct PyWrappedModelTestPeer;
}

inline void syncCudaGraphCaptureRanks(const ParallelismConfig& parallelism_config, const char* phase) {
    if (parallelism_config.world_size <= 1) {
        return;
    }

    py::gil_scoped_acquire gil;
    try {
        auto collective = py::module_::import("rtp_llm.models_py.distributed.collective_torch");
        auto group      = collective.attr("Group").attr("STAGE");
        collective.attr("barrier")(group);
    } catch (const py::error_already_set& e) {
        RTP_LLM_LOG_ERROR("CUDA graph capture rank sync failed at %s:\n%s", phase, e.what());
        throw;
    }
}

class KVCacheManager;  // Forward declaration

// Fixed construction-time role of a DSpARK Python-model wrapper. This is not
// per-call phase metadata: propose and commit own different model wrappers and
// different CUDA-graph input widths for the lifetime of the executor.
enum class DSparkModelRole : uint8_t {
    NONE,
    PROPOSE,
    COMMIT,
};

class PyWrappedModel: public ModelBase {
public:
    // py_instance is `py_model` indeedly.
    PyWrappedModel(const GptModelInitParams& params,
                   const py::object&         py_instance,
                   bool                      is_prefill_cuda_graph_mode   = false,
                   bool                      use_spec_decoding            = false,
                   DSparkModelRole           dspark_model_role            = DSparkModelRole::NONE,
                   bool                      allow_cuda_graph             = true,
                   bool                      track_cache_store_completion = false,
                   bool                      enable_cache_store           = true,
                   MtpIndexerRole            mtp_indexer_role             = MtpIndexerRole::NORMAL);
    ~PyWrappedModel();

    bool usePooledEmbeddingForward(const py::object& handler) {
        // Graph replay produces full token rows. Its scorer must use the full-output contract.
        if (enable_cuda_graph_ || !py::hasattr(handler, "score_pooled_rows")
            || !py::hasattr(py_model_, "get_pooled_embedding_forward")) {
            return false;
        }
        auto forward = py_model_.attr("get_pooled_embedding_forward")(handler);
        if (forward.is_none()) {
            return false;
        }
        // A pooled encoder may build its own ragged attention plan from CPU lengths.
        pooled_host_attention_lengths_ =
            py::getattr(forward, "uses_host_attention_lengths", py::bool_(false)).cast<bool>();
        py_forward_method_ = std::move(forward);
        return true;
    }

    GptModelOutputs      forward(const GptModelInputs& inputs) override;
    const torch::Tensor& proposalLogitsBuffer() const {
        return proposal_logits_buffer_;
    }
    void releaseBuffers() override {
        releaseBuffers(std::nullopt);
    }
    void                                  releaseBuffers(std::optional<torch::Stream> consumer_stream) override;
    std::optional<DSparkCapturedCapacity> capturedDSparkCapacity(int64_t batch) const override;
    torch::Tensor                         getMtpTargetHiddenStates(int64_t num_tokens) override;
    torch::Tensor                         getMtpLastHiddenStates(int64_t num_tokens) override;
    bool                                  hasMtpTargetHiddenBuffer() const override;
    void                                  prepareAttentionInputs(const GptModelInputs& inputs) override;
    void                                  prepareAttentionInputs(const GptModelInputs& inputs,
                                                                 bool                  skip_forward_event_sync,
                                                                 const GptModelInputs* cache_store_host_inputs = nullptr,
                                                                 bool                  defer_graph_prepare = false);
    void                                  discardPreparedAttentionInputs() noexcept override {
        prepared_attention_inputs_.store(false, std::memory_order_release);
    }
    void                  updateKVCacheKernelBlockId(const GptModelInputs& inputs) override;
    std::string           waitCacheStorePublication() override;
    PPIntermediateTensors makePPWarmUpInputTensors(const GptModelInputs& inputs, bool enable_cp) override;
    py::object&           getPyModel() {
        return py_model_;
    }
    bool                              hasSpeculativeTargetCommitHooks() const override;
    bool                              supportsDeviceSpeculativeHandoff() const override;
    bool                              supportsAsyncSpeculativeTargetVerdict() const override;
    bool                              supportsFastGreedyMtpSampling() const override;
    std::string                       prepareSpeculativeTargetCommit(const torch::Tensor& accept_len) override;
    std::string                       prepareSpeculativeTargetCommit(const torch::Tensor& accept_len,
                                                                     bool                 defer_verdict) override;
    std::string                       finishSpeculativeTargetCommit(bool commit) override;
    std::string                       finalizeSpeculativeTargetCommit() override;
    std::string                       settleSpeculativeTargetVerdict() override;
    std::optional<bool>               reduceSpeculativeTargetPrepareStatus(bool local_ok) override;
    std::optional<bool>               reduceSpeculativeTargetVerdictStatus(bool local_ok) override;
    void                              loadMtpIndexerTopk(const torch::Tensor& topk) override;
    torch::Tensor                     snapshotMtpIndexerTopk(int64_t batch_size) override;
    HiddenStateCaptureAdmissionResult tryReserveHiddenStateCapture(int64_t request_id, int64_t valid_tokens) override;
    ServingDeviceHealthPtr            servingDeviceHealth() const override;

private:
    torch::Tensor sampleDraftGraphTokens(const PyModelInputs& inputs, const PyModelOutputs& outputs);
    friend struct test::PyWrappedModelTestPeer;

    std::optional<PyCacheStoreInputs> prepareWriteCacheParams(const GptModelInputs& inputs);

private:
    // Helper functions to reduce code duplication
    torch_ext::PyAttentionInputs    buildPyAttentionInputs(const GptModelInputs& inputs,
                                                           bool                  defer_device_metadata = false);
    torch_ext::PyEmbeddingInputs    buildPyEmbeddingInputs(const GptModelInputs& inputs);
    torch_ext::PyMultimodalInputs   buildPyMultimodalInputs(const GptModelInputs& inputs);
    torch_ext::BertEmbeddingInputs  buildBertEmbeddingInputs(const GptModelInputs& inputs,
                                                             const torch::Tensor&  prepared_position_ids,
                                                             const torch::Tensor&  prepared_type_ids);
    torch_ext::AttentionInputsByTag setupKVCacheForAttentionInputs(torch_ext::PyAttentionInputs& py_attn_inputs,
                                                                   const GptModelInputs&         inputs);
    GptModelOutputs                 callForwardPostLayers(torch::Tensor         hidden_states,
                                                          const GptModelInputs& inputs,
                                                          bool                  skip_final_layernorm,
                                                          size_t                num_valid_tokens = -1);
    // Compact context rows prepared once by input gathering.
    torch::Tensor customOutputIndexes(const GptModelInputs& inputs);
    void          initializeCustomOutput();
    torch::Tensor runCustomOutput(const torch::Tensor& rows);
    torch::Tensor tensorHoldHostAndToCuda(const torch::Tensor& tensor);
    bool          initializeHiddenStateCapturePlan(const GptModelInitParams& params);
    bool          shouldCaptureHiddenStates(const GptModelInputs& inputs);
    ErrorInfo     discardHiddenStateCapture(const GptModelInputs& inputs, const std::string& reason);

    // Methods absorbed from GptModel
    torch::Tensor   computeLogits(const torch::Tensor& hidden, const torch::Tensor& output = {});
    torch::Tensor   tpSyncEmbeddingOrLogits(const torch::Tensor& input, bool fp32_logits = false);
    GptModelOutputs forwardPostLayers(torch::Tensor         hidden,
                                      const bool            has_context_request,
                                      const bool            need_all_logits,
                                      const torch::Tensor&  lm_output_indexes,
                                      size_t                token_num,
                                      const GptModelInputs& inputs,
                                      torch::Tensor         merged_eagle3_hidden,
                                      bool                  skip_final_layernorm = false);
    // CP gather-last-hidden exit: `hidden` is already the lm_output_indexes-selected,
    // post-final-layernorm rows produced by handleOutputsLastHidden, so this runs
    // lm_head directly (no index_select, no final layernorm — matching the existing
    // CP path's skip_final_layernorm=true) and returns the small [num_lm, hidden]
    // both as hidden_states and all_hidden_states.
    GptModelOutputs forwardPostLayersLastHidden(torch::Tensor hidden, const GptModelInputs& inputs);
    void            holdInputsHostBuffers(const GptModelInputs& inputs);
    GraphBase*      selectGraphRunner(const torch_ext::PyAttentionInputs& attention_inputs) const;
    CudaGraphState& selectGraphState(const torch_ext::PyAttentionInputs& attention_inputs);
    std::optional<size_t> selectDSparkGraphIndex(const torch_ext::PyAttentionInputs& attention_inputs) const;
    void                  cleanupAfterConstructionFailure() noexcept;

    // Member variables (formerly inherited from GptModel)
    const rtp_llm::ExecProperties                   device_props_;
    const bool                                      enable_prefill_cp_;
    const MtpIndexerRole                            mtp_indexer_role_;
    const DSparkModelRole                           dspark_model_role_;
    const bool                                      track_cache_store_completion_;
    const bool                                      owns_py_model_;
    const size_t                                    layer_num_;
    const int64_t                                   pp_size_;
    const int64_t                                   hidden_size_;
    const GptModelDescription                       description_;
    std::optional<rtp_llm::GroupedCacheLayerLayout> kv_cache_layer_layout_;
    mutable std::vector<std::string>                cached_kv_cache_group_tags_;
    mutable std::vector<int64_t>                    cached_kv_cache_payload_rows_;
    mutable torch::Tensor                           cached_decode_zeros_device_;
    mutable torch::Tensor                           cached_decode_arange_device_;
    bool                                            deferred_context_total_kv_length_{false};
    std::shared_ptr<KVCacheManager>                 cache_manager_;  // For cache_store access
    torch::Tensor                                   cp_mtp_last_hidden_states_;
    bool                                            has_py_mtp_last_hidden_getter_ = false;
    torch::Tensor                                   residual_scale_fp32_;
    torch::Tensor                                   residual_scale_;
    TensorHolder                                    buffer_holder_;
    torch::Tensor                                   proposal_logits_buffer_;

    ExpertBalancer             expert_balancer_;
    std::unique_ptr<GraphBase> graph_runner_;
    std::unique_ptr<GraphBase> generation_prefill_graph_runner_;
    // Each budget owns its buffers, graph pool, preparation flag and events.
    // Target and commit are separate wrappers; proposal never enters this bank.
    struct DSparkBudgetGraph {
        std::unique_ptr<GraphBase> runner;
        CudaGraphState             state;
    };
    int                                dspark_capacity_query_width_{0};
    std::vector<DSparkCudaGraphBudget> dspark_graph_budgets_;
    std::vector<DSparkBudgetGraph>     dspark_budget_graphs_;
    py::object                 py_model_;
    py::object                 py_forward_method_;
    bool                       pooled_host_attention_lengths_ = false;
    bool                       prepare_attention_in_forward_  = false;
    bool                       use_host_multimodal_locs_      = false;
    py::object                 held_attn_pyobj_;
    // Per-wrapper ownership, not the process-wide configuration request. Only
    // the normal main-generation wrapper can own this secondary runner.
    const bool                       owns_generation_prefill_cuda_graph_{false};
    bool                             enable_cuda_graph_{false};
    bool                             is_prefill_cuda_graph_mode_{false};
    GenerationPrefillCudaGraphStatus generation_prefill_cuda_graph_init_status_{
        GenerationPrefillCudaGraphStatus::NOT_REQUESTED};
    bool use_spec_decoding_{false};
    bool has_mtp_hidden_buffer_{false};
    bool supports_device_only_attention_metadata_{false};
    bool supports_micro_batch_{false};
    bool synchronize_moe_forward_{false};
    bool moe_forward_allows_graph_{true};
    bool has_speculative_target_commit_hooks_{false};
    bool has_speculative_target_status_reducer_{false};
    bool supports_device_speculative_handoff_{false};
    bool has_speculative_target_verdict_status_reducer_{false};
    bool supports_async_speculative_target_verdict_{false};
    bool supports_fast_greedy_mtp_sampling_{false};
    bool has_activate_draft_lm_head_graph_{false};
    bool has_fp8_lm_head_{false};
    bool has_try_gather_fp8_lm_head_for_tp_{false};
    bool has_try_argmax_fp8_lm_head_for_tp_{false};
    bool has_try_target_argmax_fp8_lm_head_for_tp_{false};
    bool check_nan_{false};

    kmonitor::MetricsReporterPtr hidden_state_capture_metrics_reporter_;
    std::unique_ptr<HiddenStateCapturePublisher> hidden_state_capture_publisher_;
    std::string hidden_state_capture_initialization_error_;
    torch::Tensor capture_layout_status_;  // Reused by both MINs; no status allocation after a failed clone.
    std::vector<torch::Tensor> capture_submit_status_;  // Preallocate the CPU frame before an owner allocation can fail.

    std::unique_ptr<IContextParallelProcessor> context_parallel_processor_{nullptr};
    std::shared_ptr<CacheStoreAsyncWriter>     cache_store_async_writer_;
    bool                                       custom_output_enabled_ = false;

    // Accumulated H2D copies from tensorHoldHostAndToCuda(); flushed as one kernel per forward.
    FusedD2DCopyParams d2d_copies_;

    // is_pinned() is expensive on CPU; only assert during first N forwards as a sanity check.
    static constexpr int kPinnedCheckForwardCount = 3;
    int                  pinned_check_remaining_{kPinnedCheckForwardCount};

    std::atomic<bool> prepared_attention_inputs_{false};
#if USING_CUDA
    AttentionInputMetadataParams pending_attention_metadata_;
#endif
    torch_ext::PyAttentionInputs    attention_inputs_;
    torch_ext::AttentionInputsByTag attention_inputs_by_tag_;
    CudaGraphState                  graph_state_;
    CudaGraphState                  generation_prefill_cuda_graph_state_;
};

// NOTE(wangyin): constructor can not be compiled correctly when placed in cc file.
inline PyWrappedModel::PyWrappedModel(const GptModelInitParams& params,
                                      const py::object&         py_instance,
                                      bool                      is_prefill_cuda_graph_mode,
                                      bool                      use_spec_decoding,
                                      DSparkModelRole           dspark_model_role,
                                      bool                      allow_cuda_graph,
                                      bool                      track_cache_store_completion,
                                      bool                      enable_cache_store,
                                      MtpIndexerRole            mtp_indexer_role):
    device_props_(buildExecProperties(params.parallelism_config)),
    // Every prefill-shaped forward of a CP-enabled model goes through the
    // standard split/gather path — including the DSpARK draft commit, whose
    // incremental-prefill geometry CP-splits like any prompt while its
    // already-rank-local hidden rows pass through untouched. The fixed-width
    // non-causal propose block never reaches a CP-enabled model: proposals
    // run only on decode roles, where prefill CP is off (colocated CP is
    // rejected at executor construction).
    enable_prefill_cp_(device_props_.enable_prefill_cp),
    mtp_indexer_role_(mtp_indexer_role),
    dspark_model_role_(dspark_model_role),
    track_cache_store_completion_(track_cache_store_completion),
    owns_py_model_(params.owns_py_model),
    layer_num_(params.weights.layers.size()),
    pp_size_(params.parallelism_config.pp_size),
    hidden_size_(params.hidden_size),
    description_(params.description),
    cache_manager_(params.cache_manager),
    expert_balancer_(description_.ffn_conf.moe_configs, params),
    owns_generation_prefill_cuda_graph_(shouldCreateGenerationPrefillCudaGraph(params.hw_kernel_config,
                                                                               allow_cuda_graph,
                                                                               is_prefill_cuda_graph_mode,
                                                                               params.parallelism_config.role_type,
                                                                               params.sp_config.type)),
    enable_cuda_graph_(params.hw_kernel_config.enable_cuda_graph && allow_cuda_graph && pp_size_ == 1),
    is_prefill_cuda_graph_mode_(is_prefill_cuda_graph_mode),
    generation_prefill_cuda_graph_init_status_(owns_generation_prefill_cuda_graph_ ?
                                                   GenerationPrefillCudaGraphStatus::CAPTURE_UNAVAILABLE :
                                                   GenerationPrefillCudaGraphStatus::NOT_REQUESTED),
    use_spec_decoding_(use_spec_decoding),
    check_nan_(params.profile_debug_logging_config.check_nan) {

    c10::InferenceMode inference_guard(true);

    const auto& generation_prefill_cuda_graph_buckets =
        params.hw_kernel_config.generation_prefill_capture_token_buckets;
    const int generation_prefill_graph_request_capacity =
        params.hw_kernel_config.generation_prefill_cuda_graph_max_requests;
    if (owns_generation_prefill_cuda_graph_) {
        const auto& parallelism = params.parallelism_config;
        RTP_LLM_CHECK_WITH_INFO(isSingleDeviceGenerationPrefillCudaGraphConfig(parallelism),
                                "Generation prefill CUDA graph currently supports only single-device execution: "
                                "world_size=%ld tp_size=%ld dp_size=%ld ep_size=%ld pp_size=%ld "
                                "ffn_tp_size=%ld prefill_cp=%d",
                                parallelism.world_size,
                                parallelism.tp_size,
                                parallelism.dp_size,
                                parallelism.ep_size,
                                parallelism.pp_size,
                                parallelism.ffn_tp_size,
                                static_cast<int>(parallelism.prefill_cp_config.is_enabled()
                                                 || parallelism.prefill_cp_config.is_prefill_enabled()));
        const auto& buckets = generation_prefill_cuda_graph_buckets;
        RTP_LLM_CHECK_WITH_INFO(!buckets.empty(), "GENERATION_PREFILL_CAPTURE_CONFIG must not be empty");
        RTP_LLM_CHECK_WITH_INFO(
            buckets.size() <= static_cast<size_t>(HWKernelConfig::kGenerationPrefillCudaGraphMaxCaptureBuckets),
            "GENERATION_PREFILL_CAPTURE_CONFIG must not exceed %d buckets, got %zu",
            HWKernelConfig::kGenerationPrefillCudaGraphMaxCaptureBuckets,
            buckets.size());
        RTP_LLM_CHECK_WITH_INFO(generation_prefill_graph_request_capacity > 0,
                                "GENERATION_PREFILL_CUDA_GRAPH_MAX_REQUESTS must be positive, got %d",
                                generation_prefill_graph_request_capacity);
        RTP_LLM_CHECK_WITH_INFO(
            generation_prefill_graph_request_capacity <= HWKernelConfig::kGenerationPrefillCudaGraphMaxRequests,
            "GENERATION_PREFILL_CUDA_GRAPH_MAX_REQUESTS must not exceed the backend limit %d, got %d",
            HWKernelConfig::kGenerationPrefillCudaGraphMaxRequests,
            generation_prefill_graph_request_capacity);
        const int64_t reachable_request_capacity = generationPrefillCudaGraphReachableRequestCapacity(
            params.runtime_config.fifo_scheduler_config.max_context_batch_size,
            params.concurrency_config.concurrency_limit);
        RTP_LLM_CHECK_WITH_INFO(
            generationPrefillCudaGraphMaxRequestsFitsCapacity(
                generation_prefill_graph_request_capacity,
                params.runtime_config.fifo_scheduler_config.max_context_batch_size,
                params.concurrency_config.concurrency_limit),
            "GENERATION_PREFILL_CUDA_GRAPH_MAX_REQUESTS=%d must not exceed the reachable context batch capacity "
            "min(MAX_CONTEXT_BATCH_SIZE=%ld, CONCURRENCY_LIMIT=%d)=%ld",
            generation_prefill_graph_request_capacity,
            params.runtime_config.fifo_scheduler_config.max_context_batch_size,
            params.concurrency_config.concurrency_limit,
            reachable_request_capacity);
        const auto invalid_bucket = std::find_if(buckets.begin(), buckets.end(), [&](int bucket) {
            // Buckets count all requests' tokens, while params.max_seq_len is
            // still the admission bound for each real request. Divide instead
            // of multiplying user-provided limits to keep this check overflow-safe.
            const int64_t requests = generation_prefill_graph_request_capacity;
            return bucket <= 0 || bucket > HWKernelConfig::kGenerationPrefillCudaGraphMaxCaptureTokens
                   || (static_cast<int64_t>(bucket) + requests - 1) / requests > params.max_seq_len;
        });
        RTP_LLM_CHECK_WITH_INFO(invalid_bucket == buckets.end(),
                                "Generation prefill CUDA graph buckets must be in "
                                "[1, min(max_seq_len=%ld * max_requests=%d, limit=%d)], got %d",
                                params.max_seq_len,
                                generation_prefill_graph_request_capacity,
                                HWKernelConfig::kGenerationPrefillCudaGraphMaxCaptureTokens,
                                invalid_bucket == buckets.end() ? 0 : *invalid_bucket);
        const int64_t max_bucket = *std::max_element(buckets.begin(), buckets.end());
        RTP_LLM_CHECK_WITH_INFO(
            generation_prefill_graph_request_capacity < std::numeric_limits<int>::max()
                && generationPrefillCudaGraphPaddedTokenIndexFitsInt32(generation_prefill_graph_request_capacity,
                                                                       max_bucket),
            "Generation prefill CUDA graph padded token index exceeds int32 capacity: max_requests=%d "
            "max_bucket=%ld",
            generation_prefill_graph_request_capacity,
            max_bucket);
    }

    weights_               = params.weights;
    model_id_              = params.model_id;
    kv_cache_layer_layout_ = params.kv_cache_layer_layout;
    if (abs(description_.residual_scalar - 1.0) > 1e-6) {
        auto residual_tensor = torch::tensor({(float)description_.residual_scalar}, torch::kFloat32).cuda();
#if USING_CUDA
        c10::cuda::getCurrentCUDAStream().synchronize();
#endif
        residual_scale_fp32_ = residual_tensor;
        residual_scale_      = residual_tensor.to(dataTypeToTorchType(description_.data_type));
    }
    if (setenv("PYTHONUNBUFFERED", "TRUE", 1) != 0) {
        RTP_LLM_LOG_WARNING("Failed to set PYTHONUNBUFFERED environment variable on POSIX.");
    } else {
        RTP_LLM_LOG_INFO("Set PYTHONUNBUFFERED=TRUE for Python interpreter.");
    }

    py::gil_scoped_acquire gil;
    // A failed C++ constructor does not call ~PyWrappedModel(). Keep a local
    // guard active until every late Python cast, writer allocation, attribute
    // probe, and CP processor construction has completed.
    auto cleanup_on_failure = [](PyWrappedModel* model) noexcept { model->cleanupAfterConstructionFailure(); };
    std::unique_ptr<PyWrappedModel, decltype(cleanup_on_failure)> construction_guard(this, cleanup_on_failure);
    torch_ext::PyModelInitResources                               init_resources;

    if (params.kv_cache_layer_layout.has_value()) {
        // The layout carries the published per-group specs, including page geometry.
        init_resources.kv_cache.emplace(params.kv_cache_layer_layout.value());
        if (cache_manager_ && !params.mtp_cache_config_index.has_value()) {
            init_resources.kv_cache->setLinearReplayByTag(cache_manager_->linearReplayByTag());
        }
    }
    init_resources.is_speculative         = (params.sp_config.type != SP_TYPE_NONE);
    init_resources.is_decode_role         = (params.parallelism_config.role_type == RoleType::DECODE);
    init_resources.max_context_batch_size = params.runtime_config.fifo_scheduler_config.max_context_batch_size;

    py::object py_init_result;
    // Always initialize py_model_ so it can be used as fallback when CUDA graph cannot run
    py_model_ = py_instance;
    // MtpExecutor passes use_spec_decoding only to its target wrapper. The
    // normal and draft wrappers may share the same Python class, but must not
    // activate target transactions.
    if (use_spec_decoding_) {
        const bool has_prepare_speculative_target_commit = py::hasattr(py_model_, "prepare_speculative_target_commit");
        const bool has_finish_speculative_target_commit  = py::hasattr(py_model_, "finish_speculative_target_commit");
        const bool has_finalize_speculative_target_commit =
            py::hasattr(py_model_, "finalize_speculative_target_commit");
        RTP_LLM_CHECK_WITH_INFO(has_prepare_speculative_target_commit == has_finish_speculative_target_commit
                                    && has_prepare_speculative_target_commit == has_finalize_speculative_target_commit,
                                "Python speculative target model must implement prepare_speculative_target_commit and "
                                "finish_speculative_target_commit as a pair, together with "
                                "finalize_speculative_target_commit");
        has_speculative_target_commit_hooks_ =
            has_prepare_speculative_target_commit
            && (!py::hasattr(py_model_, "requires_speculative_target_commit")
                || py_model_.attr("requires_speculative_target_commit")().cast<bool>());
        if (has_speculative_target_commit_hooks_ && py::hasattr(py_model_, "has_speculative_target_status_reducer")) {
            has_speculative_target_status_reducer_ =
                py_model_.attr("has_speculative_target_status_reducer")().cast<bool>();
            RTP_LLM_CHECK_WITH_INFO(!has_speculative_target_status_reducer_
                                        || py::hasattr(py_model_, "reduce_speculative_target_prepare_status"),
                                    "Python target status reducer capability requires its reduce hook");
        }
        if (has_speculative_target_commit_hooks_
            && py::hasattr(py_model_, "has_speculative_target_verdict_status_reducer")) {
            has_speculative_target_verdict_status_reducer_ =
                py_model_.attr("has_speculative_target_verdict_status_reducer")().cast<bool>();
            RTP_LLM_CHECK_WITH_INFO(!has_speculative_target_verdict_status_reducer_
                                        || py::hasattr(py_model_, "reduce_speculative_target_verdict_status"),
                                    "Python target verdict status reducer capability requires its reduce hook");
        }
        if ((!has_speculative_target_commit_hooks_ || params.parallelism_config.tp_size == 1
             || has_speculative_target_status_reducer_)
            && py::hasattr(py_model_, "supports_device_speculative_handoff")) {
            supports_device_speculative_handoff_ = py_model_.attr("supports_device_speculative_handoff")().cast<bool>();
        }
        if (has_speculative_target_commit_hooks_ && supports_device_speculative_handoff_
            && (params.parallelism_config.tp_size == 1 || has_speculative_target_verdict_status_reducer_)
            && py::hasattr(py_model_, "supports_async_speculative_target_verdict")
            && py::hasattr(py_model_, "settle_speculative_target_verdict")) {
            supports_async_speculative_target_verdict_ =
                py_model_.attr("supports_async_speculative_target_verdict")().cast<bool>();
        }
        if (has_speculative_target_commit_hooks_ && enable_cuda_graph_) {
            RTP_LLM_CHECK_WITH_INFO(py::hasattr(py_model_, "on_cuda_graph_warmup")
                                        && py::hasattr(py_model_, "on_cuda_graph_capture")
                                        && py::hasattr(py_model_, "on_cuda_graph_replay"),
                                    "speculative target CUDA Graph requires capture, save and replay transaction "
                                    "hooks to preserve side-state across graph instances");
        }
        RTP_LLM_CHECK_WITH_INFO(!has_speculative_target_commit_hooks_ || params.parallelism_config.tp_size <= 1
                                    || has_speculative_target_status_reducer_,
                                "speculative target transactions require a CPU TP status reducer");
        if (py::hasattr(py_model_, "supports_fast_greedy_mtp_sampling")) {
            supports_fast_greedy_mtp_sampling_ =
                py_model_.attr("supports_fast_greedy_mtp_sampling")().cast<bool>();
        }
    }
    supports_micro_batch_ = py::hasattr(py_model_, "forward_micro_batch");
    has_activate_draft_lm_head_graph_         = py::hasattr(py_model_, "activate_draft_lm_head_graph");
    has_fp8_lm_head_                          = py::hasattr(py_model_, "_fp8_lm_head");
    has_try_gather_fp8_lm_head_for_tp_        = py::hasattr(py_model_, "try_gather_fp8_lm_head_for_tp");
    has_try_argmax_fp8_lm_head_for_tp_        = py::hasattr(py_model_, "try_argmax_fp8_lm_head_for_tp");
    has_try_target_argmax_fp8_lm_head_for_tp_ = py::hasattr(py_model_, "try_target_argmax_fp8_lm_head_for_tp");
    synchronize_moe_forward_ =
        params.sp_config.type == SP_TYPE_NONE && params.parallelism_config.role_type == RoleType::PDFUSION
        && params.parallelism_config.dp_size > 1 && py::hasattr(py_model_, "prepare_moe_forward");
    if (mtp_indexer_role_ != MtpIndexerRole::NORMAL) {
        RTP_LLM_CHECK_WITH_INFO(enable_cuda_graph_ && dspark_model_role_ == DSparkModelRole::NONE,
                                "MTP index sharing requires a fixed ordinary CUDA graph wrapper");
        RTP_LLM_CHECK(py::hasattr(py_model_, "set_mtp_indexer_role"));
        py_model_.attr("set_mtp_indexer_role")(static_cast<int>(mtp_indexer_role_));
    }
    auto py_initialize_method = py_model_.attr("initialize");
    try {
        py_init_result = py_initialize_method(init_resources);
    } catch (const py::error_already_set& e) {
        RTP_LLM_LOG_ERROR("Python model initialize failed:\n%s", e.what());
        throw;
    }
    expert_balancer_.initialize(py_model_);
    // Registration enables the handler; only batches with selected prefill rows invoke it.
    if (py::hasattr(py_model_, "custom_output_handler")) {
        initializeCustomOutput();
    }
    const char* forward_method = dspark_model_role_ == DSparkModelRole::PROPOSE ? "forward_propose" :
                                 dspark_model_role_ == DSparkModelRole::COMMIT  ? "forward_commit" :
                                                                                  "forward";
    py_forward_method_         = py_model_.attr(forward_method);
    prepare_attention_in_forward_ =
        py::getattr(py_model_, "prepare_attention_in_forward", py::bool_(false)).cast<bool>();
    use_host_multimodal_locs_ = py::getattr(py_model_, "use_host_multimodal_locs", py::bool_(false)).cast<bool>();

    // NormalExecutor's cache-backed decode warmup does not set
    // use_spec_decoding, so identify target verification from the model too.
    const bool is_target_verify_decode = params.sp_config.type != SP_TYPE_NONE && params.sp_config.gen_num_per_cycle > 0
                                         && !params.model_id && !is_prefill_cuda_graph_mode;
    const bool use_dspark_budget_graphs =
        params.parallelism_config.role_type == RoleType::DECODE && params.sp_config.type == SP_TYPE_DSPARK
        && params.sp_config.sp_dspark_verify_mode == "packed" && params.sp_config.sp_dspark_confidence_mode == "bounded"
        && (dspark_model_role_ == DSparkModelRole::COMMIT
            || (dspark_model_role_ == DSparkModelRole::NONE && is_target_verify_decode));
    if (enable_cuda_graph_ && !params.kv_cache_layer_layout.has_value()) {
        // Synthetic no-cache memory warmup explicitly opts out of graphs at
        // construction. A served budget-graph model must not silently turn the
        // feature off and thereby bypass its runtime graph-miss checks.
        RTP_LLM_CHECK_WITH_INFO(!use_dspark_budget_graphs,
                                "DSpARK %s CUDA graph requires a published KV-cache topology; "
                                "cannot initialize bounded packed Decode with eager fallback",
                                dspark_model_role_ == DSparkModelRole::COMMIT ? "commit" : "target");
        // No published topology means there is no trustworthy model geometry
        // for any graph role (including prefill warmup). Keep the eager path.
        RTP_LLM_LOG_WARNING(
            "CUDA graph enabled but kv_cache_layer_layout not available; skipping graph capture and using eager path");
        enable_cuda_graph_ = false;
        if (owns_generation_prefill_cuda_graph_) {
            generation_prefill_cuda_graph_init_status_ = GenerationPrefillCudaGraphStatus::CAPTURE_UNAVAILABLE;
        }
    }
    if (enable_cuda_graph_) {
#if USING_CUDA || USING_ROCM
        c10::ScalarType dtype = dataTypeToTorchType(description_.data_type);

        // Create GraphParams from individual config fields
        GraphParams graph_params;
        graph_params.expert_token_counts          = expert_balancer_.stable_expert_token_counts();
        graph_params.enable_cuda_graph            = params.hw_kernel_config.enable_cuda_graph;
        graph_params.enable_cuda_graph_debug_mode = params.hw_kernel_config.enable_cuda_graph_debug_mode;
        graph_params.is_prefill_cuda_graph_mode   = is_prefill_cuda_graph_mode;
        graph_params.max_seq_len                  = params.max_seq_len;
        graph_params.hidden_size                  = params.hidden_size;
        graph_params.uses_glm5_buckets            = description_.uses_glm5_buckets;
        // Match eager MTP's hyper-connection input width.
        graph_params.input_hidden_size =
            static_cast<size_t>(resolveMtpInputHiddenSize(params.hidden_size, params.hc_mult));
        graph_params.input_embedding_scalar = description_.input_embedding_scalar;
        if (weights_.position_encoding) {
            graph_params.position_encoding = weights_.position_encoding->kernel.cuda();
        }
        if (weights_.token_type_embedding) {
            graph_params.token_type_embedding = weights_.token_type_embedding->kernel.cuda();
        }
        // DSpARK consumes len(target_layer_ids) * hidden_size instead, which
        // only the Python model knows.
        if (dspark_model_role_ != DSparkModelRole::NONE) {
            auto width = py_instance.attr("cuda_graph_input_hidden_size")().cast<int64_t>();
            RTP_LLM_CHECK_WITH_INFO(width > 0, "DSpARK CUDA graph input hidden width must be positive, got %ld", width);
            graph_params.input_hidden_size = static_cast<size_t>(width);
        }
        graph_params.model_data_type = dtype;
        // Keep capture within both frontend concurrency and engine capacity.
        // DSpARK budget graphs validate scheduler coverage below before capture.
        // Decode-role DSV4 models size their MoE
        // per-rank capacity from the (smaller) override, so capturing buckets
        // at the raw concurrency limit makes the eager probe forward exceed
        // max_tokens_per_rank and abort engine startup.
        graph_params.max_context_batch_size     = std::min<size_t>(
            static_cast<size_t>(std::max(params.concurrency_config.concurrency_limit, 1)),
            static_cast<size_t>(std::max(params.runtime_config.max_generate_batch_size, int64_t(1))));
        graph_params.prefill_capture_seq_lens   = params.hw_kernel_config.prefill_capture_seq_lens;
        graph_params.decode_capture_batch_sizes = params.hw_kernel_config.decode_capture_batch_sizes;
        if (params.kv_cache_layer_layout.has_value()) {
            RTP_LLM_CHECK_WITH_INFO(cache_manager_ != nullptr, "cache-backed CUDA graph requires a cache manager");
            graph_params.kv_cache_group_tags = params.kv_cache_layer_layout->topology().groupTags();
        }
        if (cache_manager_ && cache_manager_->cacheConfig().linear_replay.enabled()) {
            graph_params.linear_replay_group_count = static_cast<int>(graph_params.kv_cache_group_tags.size());
            RTP_LLM_CHECK_WITH_INFO(graph_params.linear_replay_group_count > 0,
                                    "LINEAR replay CUDA graph requires cache group tags");
        }
        // Most models transport explicit positions only for MRoPE. A model
        // that consumes those positions with Base RoPE (Qwen4 MTP's indexer)
        // declares the same capture-buffer factor through an explicit hook.
        graph_params.position_id_len_factor = (description_.attention_conf.rope_config.style == RopeStyle::Mrope) ?
                                                  description_.attention_conf.rope_config.index_factor :
                                                  0;
        if (py::hasattr(py_instance, "cuda_graph_position_id_len_factor")) {
            const int factor = py_instance.attr("cuda_graph_position_id_len_factor")().cast<int>();
            RTP_LLM_CHECK_WITH_INFO(factor > 0 && factor == description_.attention_conf.rope_config.index_factor,
                                    "CUDA graph position factor %d disagrees with model rope index factor %d",
                                    factor,
                                    description_.attention_conf.rope_config.index_factor);
            graph_params.position_id_len_factor = factor;
        }

        // clang-format off
        // Decision table for num_tokens_per_bs:
        // +---------------------------+--------------------------+----------------+----------+-------------------------+
        // | Model Type                | is_prefill_cuda_graph    | sp_config.type | model_id | num_tokens_per_bs       |
        // +---------------------------+--------------------------+----------------+----------+-------------------------+
        // | Embedding Model (prefill) | true                     | SP_TYPE_NONE   | -        | max_seq_len             |
        // | DSpARK proposal (decode)  | false                    | DSpARK         | 1        | gen_num_per_cycle + optional anchor |
        // | DSpARK commit (decode)    | false                    | DSpARK         | 1        | gen_num_per_cycle + 1   |
        // | Draft commit (prefill)    | true                     | != SP_TYPE_NONE| 1        | gen_num_per_cycle + 1   |
        // | Normal Model (decode)     | false                    | SP_TYPE_NONE   | -        | 1 (default)             |
        // | Target Model (verify)     | false                    | != SP_TYPE_NONE| 0        | gen_num_per_cycle + 1   |
        // | Draft Model (decode)      | false                    | != SP_TYPE_NONE| 1        | 1 (default)             |
        // +---------------------------+--------------------------+----------------+----------+-------------------------+
        // clang-format on

        if (dspark_model_role_ == DSparkModelRole::PROPOSE) {
            graph_params.num_tokens_per_bs =
                params.sp_config.gen_num_per_cycle + static_cast<int>(!params.sp_config.sp_dspark_sample_from_anchor);
        } else if (dspark_model_role_ == DSparkModelRole::COMMIT) {
            graph_params.num_tokens_per_bs = params.sp_config.gen_num_per_cycle + 1;
        } else if (is_prefill_cuda_graph_mode && params.sp_config.type == SP_TYPE_NONE) {
            // for embedding model
            graph_params.num_tokens_per_bs = params.max_seq_len;
        } else if (params.sp_config.type != SP_TYPE_NONE && params.sp_config.gen_num_per_cycle > 0
                   && (!params.model_id || is_prefill_cuda_graph_mode)) {
            // for target model verify and draft model prefill
            graph_params.num_tokens_per_bs = params.sp_config.gen_num_per_cycle + 1;
        } else {
            graph_params.num_tokens_per_bs = 1;
        }
        graph_params.is_target_verify =
            dspark_model_role_ != DSparkModelRole::NONE || use_spec_decoding || is_target_verify_decode;
        graph_params.is_packed_target_verify =
            params.parallelism_config.role_type == RoleType::DECODE
            && params.sp_config.sp_dspark_verify_mode == "packed"
            && params.sp_config.sp_dspark_confidence_mode == "bounded" && params.sp_config.sp_dspark_verify_budget >= 0
            && params.sp_config.sp_dspark_verify_budget < params.sp_config.gen_num_per_cycle
            && (dspark_model_role_ == DSparkModelRole::COMMIT || is_target_verify_decode);
        if (graph_params.is_packed_target_verify) {
            // Total query capacity is (k+1)*B; each request's live query
            // length may still range from 1 to gamma+1.
            graph_params.num_tokens_per_bs = params.sp_config.sp_dspark_verify_budget + 1;
        }
        graph_params.role =
            graph_params.is_target_verify ? CudaGraphRole::TARGET_VERIFY :
            is_prefill_cuda_graph_mode    ? (params.sp_config.type == SP_TYPE_NONE ? CudaGraphRole::EMBEDDING_PREFILL :
                                                                                     CudaGraphRole::MTP_DRAFT_PREFILL) :
                                            CudaGraphRole::DECODE;
        graph_params.kernel_block_table_width = params.kernel_block_table_width;
        RTP_LLM_CHECK_WITH_INFO(graph_params.kernel_block_table_width > 0,
                                "CUDA graph requires Executor to provide a positive kernel block table width");

        if (use_dspark_budget_graphs) {
            // Scheduler admission uses max_generate_batch_size, independently
            // of frontend concurrency. Reject uncovered batches before capture.
            RTP_LLM_CHECK_WITH_INFO(
                params.runtime_config.max_generate_batch_size <= params.concurrency_config.concurrency_limit,
                "DSpARK budget CUDA graphs require max_generate_batch_size (%ld) <= concurrency_limit (%d)",
                params.runtime_config.max_generate_batch_size,
                params.concurrency_config.concurrency_limit);
            if (!graph_params.decode_capture_batch_sizes.empty()) {
                const auto& buckets    = graph_params.decode_capture_batch_sizes;
                const int   max_bucket = *std::max_element(buckets.begin(), buckets.end());
                RTP_LLM_CHECK_WITH_INFO(
                    max_bucket > 0 && static_cast<size_t>(max_bucket) >= graph_params.max_context_batch_size,
                    "DSpARK budget CUDA graph decode buckets must cover configured request capacity");
            }
            dspark_graph_budgets_ =
                makeDSparkCudaGraphBudgets(params.sp_config.gen_num_per_cycle,
                                           params.sp_config.sp_dspark_verify_budget,
                                           params.sp_config.sp_dspark_verify_budget_mode == "adaptive");
            dspark_budget_graphs_.reserve(dspark_graph_budgets_.size());
#if USING_CUDA
            dspark_capacity_query_width_ =
                params.parallelism_config.tp_size == 1 && params.sp_config.model_type == "deepseek_v41_dspark"
                        && params.sp_config.sp_dspark_verify_budget_mode == "fixed" && dspark_graph_budgets_.size() == 1
                        && dspark_graph_budgets_[0].packed && dspark_graph_budgets_[0].budget >= 0
                        && dspark_graph_budgets_[0].budget < params.sp_config.gen_num_per_cycle ?
                    static_cast<int>(params.sp_config.gen_num_per_cycle + 1) :
                    0;
#endif
            RTP_LLM_LOG_INFO("[dspark-graph] role=%s mode=%s budgets=%zu gamma=%ld",
                             dspark_model_role_ == DSparkModelRole::COMMIT ? "commit" : "target",
                             params.sp_config.sp_dspark_verify_budget_mode.c_str(),
                             dspark_graph_budgets_.size(),
                             params.sp_config.gen_num_per_cycle);
        }
        {
            void* nccl_comm = cuda_graph::getGraphCaptureTpNcclComm();
            cuda_graph::register_graph_capture_nccl_comm(nccl_comm,
                                                         static_cast<int>(params.parallelism_config.tp_size),
                                                         static_cast<int>(params.parallelism_config.tp_rank));
        }
        auto py_initialize_method = py_instance.attr("initialize");
        try {
            py_init_result = py_initialize_method(init_resources);
            // Python initialization/JIT can take a different amount of time on
            // each EP/TP rank. Synchronize immediately before capture so every
            // rank enters graph-held collectives in the same order.
            syncCudaGraphCaptureRanks(params.parallelism_config, "after_initialize_before_initCapture");
            if (mtp_indexer_role_ != MtpIndexerRole::NORMAL) {
                py_model_.attr("set_mtp_indexer_role")(static_cast<int>(mtp_indexer_role_));
            }
            if (use_dspark_budget_graphs) {
                for (const auto& budget : dspark_graph_budgets_) {
                    auto budget_params                        = graph_params;
                    budget_params.num_tokens_per_bs           = budget.tokensPerBatch();
                    budget_params.dspark_capacity_query_width = dspark_capacity_query_width_;
                    budget_params.is_packed_target_verify     = budget.packed;
                    RTP_LLM_LOG_INFO("[dspark-graph] capture role=%s budget=%d packed=%d tokens_per_batch=%d",
                                     dspark_model_role_ == DSparkModelRole::COMMIT ? "commit" : "target",
                                     budget.budget,
                                     budget.packed,
                                     budget.tokensPerBatch());
                    // No rank can enter the next candidate while another rank
                    // is still warming up graph-held EP/TP collectives.
                    syncCudaGraphCaptureRanks(params.parallelism_config, "before_dspark_budget_capture");
                    DSparkBudgetGraph graph;
                    graph.runner.reset(CudaGraphRunner::initializeCapture(std::make_unique<CudaGraphRunner>(
                        budget_params, py_instance, forward_method, params.metrics_reporter)));
                    dspark_budget_graphs_.push_back(std::move(graph));
                }
                syncCudaGraphCaptureRanks(params.parallelism_config, "after_dspark_budget_capture");
            } else {
                auto graph_runner = std::make_unique<CudaGraphRunner>(
                    graph_params, py_instance, forward_method, params.metrics_reporter);
#if USING_CUDA && ((TORCH_VERSION_MAJOR > 2) || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 8))
                if (params.mtp_cache_config_index.has_value() && graph_params.role == CudaGraphRole::DECODE
                    && params.sp_config.gen_num_per_cycle > 1 && !check_nan_
                    && py::hasattr(py_instance, "supports_cuda_graph_draft_loop")
                    && py_instance.attr("supports_cuda_graph_draft_loop")().cast<bool>()) {
                    graph_runner->configureDraftLoop(
                        params.sp_config.gen_num_per_cycle - 1,
                        [this](const PyModelInputs& inputs, const PyModelOutputs& outputs) {
                            return sampleDraftGraphTokens(inputs, outputs);
                        });
                }
#endif
                graph_runner_.reset(CudaGraphRunner::initializeCapture(std::move(graph_runner)));
            }
        } catch (const DirtyCudaGraphCaptureError& e) {
            // initializeCapture retains the failed runner. Other candidates
            // also own CUDA resources and must not drain or destroy them while
            // device capture/allocator state may be dirty. Startup fails and
            // the process owns reclamation of all these retained runners.
            for (auto& graph : dspark_budget_graphs_) {
                (void)graph.runner.release();
            }
            RTP_LLM_LOG_ERROR("DSpARK CUDA graph capture failed with dirty device state; retaining captured budgets "
                              "until process exit: %s",
                              e.what());
            throw;
        } catch (const py::error_already_set& e) {
            RTP_LLM_LOG_ERROR("Python model initialize failed (cuda_graph branch):\n%s", e.what());
            throw;
        }

        if (owns_generation_prefill_cuda_graph_) {
            bool masked_moe_backend_supported = false;
#if USING_CUDA
            masked_moe_backend_supported =
                supportsGenerationPrefillCudaGraphMaskedMoeBackend(getComputeCapabilityMajor());
#endif
            const bool supported_moe_config = supportsGenerationPrefillCudaGraphMoe(
                description_, params.parallelism_config, description_.moe_runtime_config, masked_moe_backend_supported);
            const bool model_supported = params.sp_config.type == SP_TYPE_NONE
                                         && description_.data_type == DataType::TYPE_BF16
                                         && !description_.attention_conf.use_mla && supported_moe_config;
            if (!model_supported) {
                generation_prefill_cuda_graph_init_status_ =
                    !supported_moe_config && description_.ffn_conf.moe_configs.has_value() ?
                        GenerationPrefillCudaGraphStatus::MOE_CONFIG_NOT_SUPPORTED :
                        GenerationPrefillCudaGraphStatus::MODEL_NOT_SUPPORTED;
                const char* reason = !supported_moe_config ? "unsupported_moe_config" : "unsupported_model";
                if (!supported_moe_config && description_.ffn_conf.moe_configs.has_value()) {
                    RTP_LLM_LOG_WARNING("generation prefill CUDA graph disabled reason=%s moe_strategy=%s "
                                        "use_all_gather=%d "
                                        "tp_size=%ld ep_size=%ld dp_size=%ld pp_size=%ld",
                                        reason,
                                        description_.moe_runtime_config.moe_strategy.c_str(),
                                        static_cast<int>(description_.moe_runtime_config.use_all_gather),
                                        params.parallelism_config.tp_size,
                                        params.parallelism_config.ep_size,
                                        params.parallelism_config.dp_size,
                                        params.parallelism_config.pp_size);
                } else {
                    RTP_LLM_LOG_WARNING("generation prefill CUDA graph disabled reason=%s", reason);
                }
            } else if (params.cache_manager == nullptr) {
                generation_prefill_cuda_graph_init_status_ = GenerationPrefillCudaGraphStatus::CAPTURE_UNAVAILABLE;
                RTP_LLM_LOG_WARNING("generation prefill CUDA graph disabled reason=kv_cache_unavailable");
            } else if (!supportsGenerationPrefillCudaGraphCacheTopology(
                           params.cache_manager->cacheConfig().topology().groups())) {
                generation_prefill_cuda_graph_init_status_ = GenerationPrefillCudaGraphStatus::MODEL_NOT_SUPPORTED;
                RTP_LLM_LOG_WARNING("generation prefill CUDA graph disabled reason=unsupported_cache_topology; "
                                    "the first version requires "
                                    "exactly one FULL cache group");
            } else {
                GraphParams generation_prefill_cuda_graph_params                = graph_params;
                generation_prefill_cuda_graph_params.role                       = CudaGraphRole::GENERATION_PREFILL;
                generation_prefill_cuda_graph_params.is_prefill_cuda_graph_mode = true;
                generation_prefill_cuda_graph_params.is_target_verify           = false;
                generation_prefill_cuda_graph_params.num_tokens_per_bs          = 1;
                generation_prefill_cuda_graph_params.request_max_seq_len        = params.max_seq_len;
                generation_prefill_cuda_graph_params.max_seq_len =
                    std::max<int64_t>(params.max_seq_len,
                                      *std::max_element(generation_prefill_cuda_graph_buckets.begin(),
                                                        generation_prefill_cuda_graph_buckets.end()));
                // Capture puts the total token bucket into the scratch slot.
                // Real request and decode tables retain their original width.
                generation_prefill_cuda_graph_params.kernel_block_table_width = std::max<int64_t>(
                    params.kernel_block_table_width,
                    CudaGraphRunner::captureKernelBlockTableWidth(params.cache_manager->cacheConfig().topology(),
                                                                  generation_prefill_cuda_graph_params.max_seq_len,
                                                                  /*max_reserved_step=*/0));
                generation_prefill_cuda_graph_params.prefill_capture_seq_lens = generation_prefill_cuda_graph_buckets;
                generation_prefill_cuda_graph_params.max_context_batch_size =
                    static_cast<size_t>(generation_prefill_graph_request_capacity + 1);
                generation_prefill_cuda_graph_params.generation_prefill_cuda_graph_max_requests =
                    generation_prefill_graph_request_capacity;
                generation_prefill_cuda_graph_params.generation_prefill_cuda_graph_pad_token_id = 0;
                try {
                    generation_prefill_graph_runner_.reset(CudaGraphRunner::initializeCapture(
                        std::make_unique<CudaGraphRunner>(generation_prefill_cuda_graph_params, py_instance)));
                    generation_prefill_cuda_graph_init_status_ = GenerationPrefillCudaGraphStatus::NOT_REQUESTED;
                    RTP_LLM_LOG_INFO("generation prefill CUDA graph enabled: max_requests=%d moe_strategy=%s",
                                     generation_prefill_graph_request_capacity,
                                     description_.ffn_conf.moe_configs.has_value() ?
                                         description_.moe_runtime_config.moe_strategy.c_str() :
                                         "dense");
                } catch (const DirtyCudaGraphCaptureError& e) {
                    RTP_LLM_LOG_ERROR("generation prefill CUDA graph initialization failed after capture began; eager "
                                      "fallback is unsafe and model initialization will fail: %s",
                                      e.what());
                    // initializeCapture intentionally retains the failed
                    // prefill runner. The same dirty device capture state also
                    // makes teardown of the already-captured decode runner
                    // unsafe (ROCm aborts while draining it). Retain both until
                    // fail-fast process exit; neither owns a KV-cache request.
                    (void)graph_runner_.release();
                    throw;
                } catch (const GenerationPrefillCudaGraphUnsupportedBackendError& e) {
                    generation_prefill_cuda_graph_init_status_ =
                        GenerationPrefillCudaGraphStatus::ATTENTION_BACKEND_UNSUPPORTED;
                    RTP_LLM_LOG_ERROR(
                        "generation prefill CUDA graph initialization failed reason=unsupported_backend error=%s",
                        e.what());
                    throw;
                } catch (const std::exception& e) {
                    generation_prefill_cuda_graph_init_status_ = GenerationPrefillCudaGraphStatus::CAPTURE_UNAVAILABLE;
                    RTP_LLM_LOG_ERROR(
                        "generation prefill CUDA graph initialization failed reason=capture_unavailable error=%s",
                        e.what());
                    throw;
                } catch (...) {
                    generation_prefill_cuda_graph_init_status_ = GenerationPrefillCudaGraphStatus::CAPTURE_UNAVAILABLE;
                    RTP_LLM_LOG_ERROR("generation prefill CUDA graph initialization failed reason=unknown_exception");
                    throw;
                }
            }
        }
#else
        RTP_LLM_CHECK_WITH_INFO(false, "CUDA/HIP Graph is only supported on CUDA/ROCm platform");
#endif
    }

    auto py_init_success = py_init_result.cast<bool>();
    if (!py_init_success) {
        throw std::runtime_error("PyWrappedModel constructor: Python model initialization failed.");
    }

    // Opt in once at initialization. Generic attention implementations can still
    // require an exact host context_total_kv_length (e.g. fused RoPE/KV cache).
    supports_device_only_attention_metadata_ =
        py::hasattr(py_model_, "supports_device_only_attention_metadata")
        && py_model_.attr("supports_device_only_attention_metadata").cast<bool>();

    if (enable_cache_store) {
        cache_store_async_writer_ =
            std::make_shared<CacheStoreAsyncWriter>(static_cast<int>(params.parallelism_config.local_rank),
                                                    cache_manager_,
                                                    model_id_,
                                                    params.mtp_cache_config_index);
    }

    if (py::hasattr(py_model_, "has_mtp_hidden_buffer")) {
        has_mtp_hidden_buffer_ = py_model_.attr("has_mtp_hidden_buffer")().cast<bool>();
    }

    has_py_mtp_last_hidden_getter_ = py::hasattr(py_model_, "get_mtp_last_hidden_states");

    // Speculative prefill CP needs every target rank to retain the complete
    // rank-local hidden sequence for the following draft prefill. The normal
    // CP output contains only the selected last-token rows, so reject the
    // configuration while initializing the target model if that hand-off is
    // unavailable.
    if (device_props_.enable_prefill_cp && use_spec_decoding_ && !hasMtpTargetHiddenBuffer()) {
        RTP_LLM_LOG_ERROR("speculative prefill CP target is missing rank-local MTP hidden handoff");
        throw std::runtime_error(
            "speculative prefill CP requires the target model to provide a rank-local MTP hidden buffer");
    }

    if (device_props_.enable_prefill_cp) {
        // Every prefill-shaped forward of a CP-enabled model goes through the
        // standard split/gather path — including the DSpARK draft commit, whose
        // incremental-prefill geometry CP-splits like any prompt while its
        // already-rank-local hidden rows pass through untouched. The fixed-width
        // non-causal propose block never reaches a CP-enabled model: proposals
        // run only on decode roles, where prefill CP is off (colocated CP is
        // rejected at executor construction).
        //
        // Row count identifies global versus rank-local hidden input. The
        // model capability only resolves the small-input case where those
        // counts happen to be equal.
        context_parallel_processor_ = ContextParallelProcessorFactory::create(
            ProcessorType::ZIG_ZAG, params.parallelism_config, has_mtp_hidden_buffer_);
        RTP_LLM_LOG_INFO("Context parallel processor initialized with ZIG_ZAG strategy, prefer_local_hidden_states=%d.",
                         static_cast<int>(has_mtp_hidden_buffer_));
    }

    hidden_state_capture_metrics_reporter_ = params.parallelism_config.tp_rank == 0 ? params.metrics_reporter : nullptr;
    // A failed accuracy-check peer may already be in the WORLD executor-ready reduction.
    // Only the group-wide check mode can bypass TP consensus, not a locally empty plan.
    if (!params.accuracy_check_mode && initializeHiddenStateCapturePlan(params)) {
        if (device_props_.tp_size > 1) {
            // Forward and its collective callbacks may update these persistent frames outside InferenceMode.
            c10::InferenceMode normal_status_buffers(false);
            capture_layout_status_ = torch::empty({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
            capture_submit_status_.push_back(torch::empty({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU)));
        }
        hidden_state_capture_publisher_ = std::make_unique<HiddenStateCapturePublisher>(
            static_cast<int64_t>(params.hidden_state_capture_layer_ids.size()),
            params.hidden_size,
            params.hidden_state_capture_dtype,
            dataTypeToTorchType(description_.data_type),
            params.parallelism_config.tp_rank == 0,
            params.parallelism_config.local_rank,
            params.metrics_reporter,
            HiddenStateCaptureLimits{params.hidden_state_capture_max_inflight_samples,
                                     params.hidden_state_capture_max_inflight_bytes,
                                     params.hidden_state_capture_max_inflight_tokens,
                                     params.hidden_state_capture_max_pending_batches,
                                     params.hidden_state_capture_poll_interval_ms},
            params.hidden_state_capture_layer_ids);
    }

    // Graph initialization calls Python directly and may leave warmup counts.
    expert_balancer_.step(true);
#if USING_CUDA
    if (dspark_model_role_ == DSparkModelRole::PROPOSE && enable_cuda_graph_ && device_props_.tp_size == 1
        && weights_.lm_head && weights_.lm_head->kernel.scalar_type() == torch::kBFloat16) {
        const int64_t rows =
            static_cast<int64_t>(params.concurrency_config.concurrency_limit) * params.sp_config.gen_num_per_cycle;
        try {
            proposal_logits_buffer_ = torch::zeros({rows, weights_.lm_head->kernel.size(0)},
                                                   weights_.lm_head->kernel.options().dtype(torch::kFloat32));
        } catch (const c10::OutOfMemoryError& error) {
            RTP_LLM_LOG_WARNING("Proposal logits buffer unavailable; retaining eager sampling: %s", error.what());
        }
    }
#endif
    RTP_LLM_LOG_INFO("PyWrappedModel initialized done.");
    (void)construction_guard.release();
}

}  // namespace rtp_llm
