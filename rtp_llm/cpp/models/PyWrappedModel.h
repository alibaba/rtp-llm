
#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <c10/core/InferenceMode.h>
#include "rtp_llm/cpp/models/HiddenStateCapturePublisher.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/models/GenerationPrefillCudaGraphEligibility.h"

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

inline void syncCudaGraphCaptureRanks(size_t world_size, const char* phase) {
    if (world_size <= 1) {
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

inline void syncCudaGraphCaptureRanks(const ParallelismConfig& parallelism_config, const char* phase) {
    syncCudaGraphCaptureRanks(parallelism_config.world_size, phase);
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
                   py::object                py_instance,
                   bool                      is_prefill_cuda_graph_mode   = false,
                   bool                      use_spec_decoding            = false,
                   DSparkModelRole           dspark_model_role            = DSparkModelRole::NONE,
                   bool                      allow_cuda_graph             = true,
                   bool                      track_cache_store_completion = false,
                   bool                      enable_cache_store           = true,
                   MtpIndexerRole            mtp_indexer_role             = MtpIndexerRole::NORMAL);
    ~PyWrappedModel();

    GptModelOutputs       forward(const GptModelInputs& inputs) override;
    GptModelOutputs       forwardDecodeContinuation(const GptModelInputs& inputs) override;
    bool                  supportsDirectTargetVerifyReplay(size_t batch_size, size_t tokens_per_bs) const override;
    bool                  supportsDirectDraftPrefillReplay(size_t batch_size, size_t tokens_per_bs) const override;
    bool                  supportsTargetVerifyCudaGraph(size_t batch_size, size_t tokens_per_bs) const override;
    bool                  supportsDraftPrefillCudaGraph(size_t batch_size, size_t tokens_per_bs) const override;
    void                  setBorrowDirectDecodeHiddenOutputs(bool allow) {
        borrow_direct_decode_hidden_outputs_ = allow;
    }
    bool borrowDirectDecodeHiddenOutputs() const {
        return borrow_direct_decode_hidden_outputs_;
    }
    bool checkNanEnabled() const {
        return check_nan_;
    }
#if USING_CUDA || USING_ROCM
    void initMultiStepDraftDecodeGraphs(
        const std::function<std::vector<int>(int /*prev_graph_bs*/, int /*real_graph_bs*/)>& select_k_steps_fn,
        const torch::Tensor&                                                               d2t_map   = {},
        CudaGraphRunner::MultiStepSampleFn                                                 sample_fn = {});
    void initMultiStepDraftDecodeGraphs(const std::vector<int>&            k_steps_list,
                                        const torch::Tensor&               d2t_map   = {},
                                        CudaGraphRunner::MultiStepSampleFn sample_fn = {});
#endif
    bool supportsDirectMultiStepDraftDecode(int batch_size, int k_steps) const;
    bool tryForwardMultiStepDraftDecode(const GptModelInputs& inputs, int k_steps, torch::Tensor& out_tokens);
#if USING_CUDA
    bool tryPrepareDirectTargetVerifyMerged(
        const GptModelInputs&                                  inputs,
        mtp_device_kernels::DirectMultiTokenGraphInputsParams& out_kernel_params,
        CudaGraphRunner::DirectMultiTokenGraphDescriptor&      out_desc,
        at::Device&                                            out_device);
    bool tryPrepareDirectDraftPrefillMerged(
        const GptModelInputs&                                  inputs,
        int                                                    tokens_per_bs,
        mtp_device_kernels::DirectMultiTokenGraphInputsParams& out_kernel_params,
        CudaGraphRunner::DirectMultiTokenGraphDescriptor&      out_desc,
        at::Device&                                            out_device);
#endif
    PPIntermediateTensors makePPWarmUpInputTensors(const GptModelInputs& inputs, bool enable_cp) override;
    void                  releaseBuffers() override;
    py::object&           getPyModel() {
        return py_model_;
    }
    torch::Tensor              getMtpTargetHiddenStates(int64_t num_tokens) override;
    torch::Tensor              getMtpLastHiddenStates(int64_t num_tokens) override;
    bool                       hasMtpTargetHiddenBuffer() const override;
    void                       prepareAttentionInputs(const GptModelInputs& inputs) override;
    void                       prepareAttentionInputs(const GptModelInputs& inputs, bool skip_forward_event_sync);
    void                       updateKVCacheKernelBlockId(const GptModelInputs& inputs) override;
    std::string                waitCacheStorePublication() override;
    HiddenStateCaptureStats    hiddenStateCaptureStats() const;
    std::optional<std::string> takeDeferredHiddenStateCaptureError() override;
    bool                       hasSpeculativeTargetCommitHooks() const override;
    std::string                prepareSpeculativeTargetCommit(const torch::Tensor& accept_len) override;
    std::string                finishSpeculativeTargetCommit(bool commit) override;
    std::string                finalizeSpeculativeTargetCommit() override;
    std::optional<bool>        reduceSpeculativeTargetPrepareStatus(bool local_ok) override;
    void                       loadMtpIndexerTopk(const torch::Tensor& topk) override;
    torch::Tensor              snapshotMtpIndexerTopk(int64_t batch_size) override;

private:
    friend struct test::PyWrappedModelTestPeer;

    std::optional<PyCacheStoreInputs> prepareWriteCacheParams(const GptModelInputs& inputs);

private:
    // Helper functions to reduce code duplication
    torch_ext::PyAttentionInputs  buildPyAttentionInputs(const GptModelInputs& inputs);
    torch_ext::PyEmbeddingInputs  buildPyEmbeddingInputs(const GptModelInputs& inputs);
    torch_ext::PyMultimodalInputs buildPyMultimodalInputs(const GptModelInputs& inputs);
    torch_ext::BertEmbeddingInputs
                                    buildBertEmbeddingInputs(const GptModelInputs& inputs,
                                                             const torch::Tensor&  prepared_position_ids = torch::Tensor());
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
    bool          shouldCaptureHiddenStates(const GptModelInputs& inputs);

    // Methods absorbed from GptModel
    bool            supportsDistributedArgmax() const;
    bool            shouldUseDistributedArgmax(const GptModelInputs& inputs) const;
    torch::Tensor   computeDistributedArgmaxFromLogits(const torch::Tensor& local_logits) const;
    torch::Tensor   gatherLocalLogitsToFullVocab(const torch::Tensor& local_logits);
    void            initDraftW4a8LmHead(const GptModelInitParams& params);
    torch::Tensor   computeLogits(const torch::Tensor& hidden);
    torch::Tensor   tpSyncEmbeddingOrLogits(const torch::Tensor& input);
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
    bool            checkCommonDirectGraphReplay(const GptModelInputs& inputs) const;
    bool            buildDirectBlockTablesByTag(const GptModelInputs&                               inputs,
                                                int                                                 batch_size,
                                                std::vector<std::pair<std::string, torch::Tensor>>& out_tables) const;
    bool            tryForwardDirectDecodeStep0(const GptModelInputs& inputs, GptModelOutputs& out_outputs);
    bool            prepareDirectDecodeInputsForRunner(const GptModelInputs&                              inputs,
                                                       int                                                pos_factor,
                                                       int&                                               out_batch_size,
                                                       bool&                                              out_has_hiddens,
                                                       torch::Tensor&                                     out_token_ids,
                                                       torch::Tensor&                                     out_seq_lens,
                                                       torch::Tensor&                                     out_input_hiddens,
                                                       torch::Tensor&                                     out_combo_pos_ids,
                                                       std::vector<std::pair<std::string, torch::Tensor>>& out_block_tables) const;
    bool            tryForwardDirectTargetVerify(const GptModelInputs& inputs, GptModelOutputs& out_outputs);
    bool            tryForwardDirectDraftPrefill(const GptModelInputs& inputs, GptModelOutputs& out_outputs);
    GptModelOutputs finalizeDirectDecodeOutputs(const GptModelInputs& inputs,
                                                PyModelOutputs&       py_model_outputs,
                                                const torch::Tensor&  out_logits,
                                                const char*           caller_name,
                                                const torch::Tensor&  selected_hidden = torch::Tensor(),
                                                bool                  is_draft_prefill = false,
                                                const torch::Tensor&  out_token_ids = torch::Tensor());
    void            holdInputsHostBuffers(const GptModelInputs& inputs);
    GraphBase*      selectDirectGraphRunner(size_t batch_size,
                                            bool   is_prefill,
                                            bool   is_target_verify,
                                            bool   is_draft_extend,
                                            size_t tokens_per_bs = 0) const;
    GraphBase*      selectGraphRunner(const torch_ext::PyAttentionInputs& attention_inputs) const;
    CudaGraphState& selectGraphState(const torch_ext::PyAttentionInputs& attention_inputs);
    void            cleanupAfterConstructionFailure() noexcept;

    // Member variables (formerly inherited from GptModel)
    const rtp_llm::ExecProperties                   device_props_;
    const bool                                      enable_prefill_cp_;
    const MtpIndexerRole                            mtp_indexer_role_;
    const DSparkModelRole                           dspark_model_role_;
    const bool                                      track_cache_store_completion_;
    const bool                                      owns_py_model_;
    const bool                                      emit_bf16_logits_{false};
    const bool                                      distributed_argmax_enabled_{true};
    const size_t                                    layer_num_;
    const int64_t                                   pp_size_;
    const size_t                                    world_size_;
    const int64_t                                   hidden_size_;
    const GptModelDescription                       description_;
    std::optional<rtp_llm::GroupedCacheLayerLayout> kv_cache_layer_layout_;
    std::shared_ptr<KVCacheManager>                 cache_manager_;  // For cache_store access
    torch::Tensor                                   cp_mtp_last_hidden_states_;
    bool                                            has_py_mtp_target_hidden_getter_ = false;
    bool                                            has_py_mtp_last_hidden_getter_   = false;
    torch::Tensor                                   residual_scale_fp32_;
    torch::Tensor                                   residual_scale_;
    TensorHolder                                    buffer_holder_;

    struct VariantGraphRunner {
        size_t                     min_bs            = 1;
        size_t                     max_bs            = 1;
        int                        num_tokens_per_bs = 1;
        std::unique_ptr<GraphBase> runner;
        CudaGraphState             state;
    };

    std::unique_ptr<GraphBase>      graph_runner_;
    std::unique_ptr<GraphBase>      generation_prefill_graph_runner_;
    std::vector<VariantGraphRunner> variant_graph_runners_;
    SpeculativeExecutionConfig      sp_config_;
    size_t                          primary_min_bs_{1};
    size_t                          primary_max_bs_{1};
    int                             primary_num_tokens_per_bs_{1};
    py::object                      py_model_;
    py::object                 py_forward_method_;
    py::object                 held_attn_pyobj_;
    py::object                 draft_w4a8_linear_;
    py::object                 draft_w4a8_forward_;
    py::object                 fp8_deepgemm_linear_;
    py::object                 fp8_deepgemm_forward_;
    torch::Tensor              fp8_quant_scratch_;
    torch::Tensor              fp8_scale_scratch_;
    mutable torch::Tensor      dist_argmax_local_buf_;
    mutable torch::Tensor      dist_argmax_gathered_buf_;
    mutable torch::Tensor      dist_argmax_ws_buf_;
    mutable torch::Tensor      dist_argmax_out_buf_;
    // Per-wrapper ownership, not the process-wide configuration request. Only
    // the normal main-generation wrapper can own this secondary runner.
    const bool                       owns_generation_prefill_cuda_graph_{false};
    bool                             enable_cuda_graph_{false};
    bool                             is_prefill_cuda_graph_mode_{false};
    bool                             has_in_graph_draft_prefill_lm_head_{false};
    GenerationPrefillCudaGraphStatus generation_prefill_cuda_graph_init_status_{
        GenerationPrefillCudaGraphStatus::NOT_REQUESTED};
    bool use_spec_decoding_{false};
    bool has_mtp_hidden_buffer_{false};
    bool has_speculative_target_commit_hooks_{false};
    bool has_speculative_target_status_reducer_{false};
    bool supports_micro_batch_{false};
    bool synchronize_moe_forward_{false};
    bool moe_forward_allows_graph_{true};
    bool dynamic_decode_enabled_{false};
    bool check_nan_{false};
    bool borrow_direct_decode_hidden_outputs_{false};

    std::unique_ptr<HiddenStateCapturePublisher> hidden_state_capture_publisher_;

    std::unique_ptr<IContextParallelProcessor> context_parallel_processor_{nullptr};
    std::shared_ptr<CacheStoreAsyncWriter>     cache_store_async_writer_;
    bool                                       custom_output_enabled_ = false;

    // Accumulated H2D copies from tensorHoldHostAndToCuda(); flushed as one kernel per forward.
    FusedD2DCopyParams d2d_copies_;

    // is_pinned() is expensive on CPU; only assert during first N forwards as a sanity check.
    static constexpr int kPinnedCheckForwardCount = 3;
    int                  pinned_check_remaining_{kPinnedCheckForwardCount};

    std::atomic<bool>               prepared_attention_inputs_{false};
    torch_ext::PyAttentionInputs    attention_inputs_;
    torch_ext::AttentionInputsByTag attention_inputs_by_tag_;
    CudaGraphState                  graph_state_;
    CudaGraphState                  generation_prefill_cuda_graph_state_;

    struct DecodeContinuationState {
        bool          valid             = false;
        int64_t       graph_key         = -1;
        int           batch_size        = 0;
        int           seq_len_headroom  = 0;
        bool          has_input_hiddens = false;
        torch::Tensor kv_cache_kernel_block_id;
    };
    DecodeContinuationState decode_continuation_;
};

// NOTE(wangyin): constructor can not be compiled correctly when placed in cc file.
inline PyWrappedModel::PyWrappedModel(const GptModelInitParams& params,
                                      py::object                py_instance,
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
    emit_bf16_logits_(params.emit_bf16_logits),
    distributed_argmax_enabled_(params.enable_distributed_argmax),
    layer_num_(params.weights.layers.size()),
    pp_size_(params.parallelism_config.pp_size),
    world_size_(params.parallelism_config.world_size),
    hidden_size_(params.hidden_size),
    description_(params.description),
    cache_manager_(params.cache_manager),
    sp_config_(params.sp_config),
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
    if (params.description.ffn_conf.moe_configs.has_value()) {
        auto moe_conf         = params.description.ffn_conf.moe_configs.value();
        overall_expert_stats_ = execCreateMoeExpertStates(
            {layer_num_, moe_conf.ep_size, moe_conf.expert_num, moe_conf.expert_num + moe_conf.extra_expert_num});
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
    }

    supports_micro_batch_ = py::hasattr(py_model_, "forward_micro_batch");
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
    // Registration enables the handler; only batches with selected prefill rows invoke it.
    if (py::hasattr(py_model_, "custom_output_handler")) {
        initializeCustomOutput();
    }
    const char* forward_method = dspark_model_role_ == DSparkModelRole::PROPOSE ? "forward_propose" :
                                 dspark_model_role_ == DSparkModelRole::COMMIT  ? "forward_commit" :
                                                                                  "forward";
    py_forward_method_         = py_model_.attr(forward_method);
    if (enable_cuda_graph_ && !params.kv_cache_layer_layout.has_value()) {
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
        graph_params.enable_cuda_graph            = params.hw_kernel_config.enable_cuda_graph;
        graph_params.enable_cuda_graph_debug_mode = params.hw_kernel_config.enable_cuda_graph_debug_mode;
        graph_params.enable_merged_verify_draft_graph = params.sp_config.enable_merged_verify_draft_graph;
        graph_params.is_prefill_cuda_graph_mode   = is_prefill_cuda_graph_mode;
        graph_params.max_seq_len                  = params.max_seq_len;
        graph_params.hidden_size                  = params.hidden_size;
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
        // The decode scheduler caps decode batches at
        // min(concurrency_limit, max_generate_batch_size); converge the capture
        // side to the same bound. Decode-role DSV4 models size their MoE
        // per-rank capacity from the (smaller) override, so capturing buckets
        // at the raw concurrency limit makes the eager probe forward exceed
        // max_tokens_per_rank and abort engine startup.
        graph_params.max_context_batch_size     = std::min<size_t>(
            static_cast<size_t>(std::max(params.concurrency_config.concurrency_limit, 1)),
            static_cast<size_t>(std::max(params.runtime_config.max_generate_batch_size, int64_t(1))));
        graph_params.prefill_capture_seq_lens       = params.hw_kernel_config.prefill_capture_seq_lens;
        graph_params.decode_capture_batch_sizes     = params.hw_kernel_config.decode_capture_batch_sizes;
        graph_params.decode_capture_seq_len_buckets = params.hw_kernel_config.decode_capture_seq_len_buckets;
        graph_params.decode_capture_buckets         = params.decode_capture_buckets;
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
        // Target-model decode with SP enabled is the multi-token verify path.
        // NormalExecutor::decodeWarmUp does not set use_spec_decoding, so infer
        // this graph role from the model/config identity as well; otherwise the
        // Python model sees is_prefill=true and incorrectly enters prefill.
        const bool is_target_verify_decode = params.sp_config.type != SP_TYPE_NONE
                                             && params.sp_config.gen_num_per_cycle > 0 && !params.model_id
                                             && !is_prefill_cuda_graph_mode;
        graph_params.is_target_verify =
            dspark_model_role_ != DSparkModelRole::NONE || use_spec_decoding || is_target_verify_decode;
        graph_params.role =
            graph_params.is_target_verify ? CudaGraphRole::TARGET_VERIFY :
            is_prefill_cuda_graph_mode    ? (params.sp_config.type == SP_TYPE_NONE ? CudaGraphRole::EMBEDDING_PREFILL :
                                                                                     CudaGraphRole::MTP_DRAFT_PREFILL) :
                                            CudaGraphRole::DECODE;
        graph_params.kernel_block_table_width = params.kernel_block_table_width;
        graph_params.world_size               = world_size_;
        RTP_LLM_CHECK_WITH_INFO(graph_params.kernel_block_table_width > 0,
                                "CUDA graph requires Executor to provide a positive kernel block table width");

#if USING_CUDA
        const bool lm_head_eligible =
            dspark_model_role_ == DSparkModelRole::NONE && params.hidden_state_capture_layer_ids.empty()
            && weights_.lm_head != nullptr && weights_.lm_head->kernel.defined()
            && weights_.lm_head->kernel.is_cuda() && !custom_output_enabled_;
        const bool is_spec_active = params.sp_config.type != SP_TYPE_NONE && params.sp_config.gen_num_per_cycle > 0;
        const bool is_draft_decode_graph =
            lm_head_eligible && is_spec_active && params.model_id > 0 && !is_prefill_cuda_graph_mode;
        const bool is_target_decode_graph = lm_head_eligible && !params.model_id && !is_prefill_cuda_graph_mode;
        const bool is_draft_prefill_graph =
            lm_head_eligible && graph_params.role == CudaGraphRole::MTP_DRAFT_PREFILL && is_spec_active
            && params.model_id > 0 && is_prefill_cuda_graph_mode;

        const bool enable_dist_argmax = supportsDistributedArgmax();
        auto make_in_graph_project_fn = [this, &params, enable_dist_argmax]() {
            const size_t gather_world_size = description_.lm_head_replicated ?
                                                 size_t{1} :
                                                 std::max<size_t>(1, static_cast<size_t>(device_props_.tp_size));
            size_t expected_local_rows = 0;
            if (description_.output_vocab_size > 0) {
                RTP_LLM_CHECK_WITH_INFO(description_.output_vocab_padded_size >= description_.output_vocab_size,
                                        "invalid output vocabulary layout: K=%zu, P=%zu",
                                        description_.output_vocab_size,
                                        description_.output_vocab_padded_size);
                RTP_LLM_CHECK_WITH_INFO(description_.output_vocab_padded_size % gather_world_size == 0,
                                        "output vocabulary padded size %zu is not divisible by gather world size %zu",
                                        description_.output_vocab_padded_size,
                                        gather_world_size);
                expected_local_rows = description_.output_vocab_padded_size / gather_world_size;
                RTP_LLM_CHECK_WITH_INFO(weights_.lm_head->kernel.dim() == 2
                                            && static_cast<size_t>(weights_.lm_head->kernel.size(0))
                                                   == expected_local_rows,
                                        "output vocabulary LM head rows mismatch: expected %zu, got %ld",
                                        expected_local_rows,
                                        weights_.lm_head->kernel.dim() > 0 ? weights_.lm_head->kernel.size(0) : -1);
            }
            initDraftW4a8LmHead(params);
            return [this, enable_dist_argmax, expected_local_rows](const torch::Tensor& hidden) -> torch::Tensor {
                auto logits = this->computeLogits(hidden);
                if (enable_dist_argmax) {
                    if (description_.output_vocab_size > 0) {
                        RTP_LLM_CHECK_WITH_INFO(
                            logits.dim() == 2 && static_cast<size_t>(logits.size(1)) == expected_local_rows,
                            "output vocabulary local width mismatch: expected %zu, got %ld",
                            expected_local_rows,
                            logits.dim() > 1 ? logits.size(1) : -1);
                    }
                    return logits;
                }
                if (device_props_.tp_size > 1 && !description_.lm_head_replicated) {
                    logits = this->tpSyncEmbeddingOrLogits(logits);
                }
                if (description_.output_vocab_size > 0) {
                    RTP_LLM_CHECK_WITH_INFO(
                        logits.dim() == 2
                            && static_cast<size_t>(logits.size(1)) == description_.output_vocab_padded_size,
                        "output vocabulary gathered width mismatch: expected %zu, got %ld",
                        description_.output_vocab_padded_size,
                        logits.dim() > 1 ? logits.size(1) : -1);
                    if (description_.output_vocab_padded_size > description_.output_vocab_size) {
                        logits = logits.narrow(1, 0, description_.output_vocab_size).contiguous();
                    }
                }
                return logits;
            };
        };

        std::function<at::Tensor(const at::Tensor&)> project_logits_fn;
        auto make_dist_argmax_fn = [this]() {
            return [this](const at::Tensor& local_logits) -> at::Tensor {
                return this->computeDistributedArgmaxFromLogits(local_logits);
            };
        };
        if (is_draft_decode_graph) {
            RTP_LLM_LOG_INFO("Enabled in-graph draft decode lm_head for model_id=%d (dist_argmax=%d)",
                             params.model_id,
                             static_cast<int>(enable_dist_argmax));
            graph_params.post_forward_logits_fn = make_in_graph_project_fn();
            if (enable_dist_argmax) {
                graph_params.post_forward_token_ids_fn = make_dist_argmax_fn();
            }
        } else if (is_target_decode_graph) {
            RTP_LLM_LOG_INFO("Enabled in-graph target decode lm_head for model_id=%d (dist_argmax=%d)",
                             params.model_id,
                             static_cast<int>(enable_dist_argmax));
            graph_params.post_forward_logits_fn = make_in_graph_project_fn();
            if (enable_dist_argmax) {
                graph_params.post_forward_token_ids_fn = make_dist_argmax_fn();
            }
        } else if (is_draft_prefill_graph) {
            RTP_LLM_LOG_INFO("Enabled in-graph draft prefill lm_head for model_id=%d (dist_argmax=%d)",
                             params.model_id,
                             static_cast<int>(enable_dist_argmax));
            has_in_graph_draft_prefill_lm_head_ = true;
            project_logits_fn                   = make_in_graph_project_fn();
        }
#endif

        auto build_uninitialized_runner = [&](const GraphParams& runner_params) {
            auto runner = std::make_unique<CudaGraphRunner>(
                runner_params, py_instance, forward_method, params.metrics_reporter);
#if USING_CUDA
            if (has_in_graph_draft_prefill_lm_head_) {
                CudaGraphRunner* runner_ptr = runner.get();
                runner->setPostForwardLogitsFn(
                    [runner_ptr, project_logits = project_logits_fn](
                        const torch::Tensor& hidden) -> torch::Tensor {
                        const auto& indexes = runner_ptr->activeCaptureLmOutputIndexes();
                        RTP_LLM_CHECK_WITH_INFO(
                            indexes.defined() && indexes.dim() == 1 && indexes.is_cuda(),
                            "draft prefill in-graph lm_head requires active CUDA capture lm_output_indexes");
                        auto selected_hidden = torch::index_select(hidden, 0, indexes.to(torch::kLong));
                        runner_ptr->setActiveCaptureSelectedHidden(selected_hidden);
                        return project_logits(selected_hidden);
                    });
                if (enable_dist_argmax) {
                    runner->setPostForwardTokenIdsFn(make_dist_argmax_fn());
                }
            }
#endif
            return runner;
        };

        const auto dynamic_tiers = params.sp_config.parseDynamicKSchedule();
        const bool enable_dynamic_k_graphs =
            !dynamic_tiers.empty() && dspark_model_role_ == DSparkModelRole::NONE
            && params.sp_config.type != SP_TYPE_NONE && params.sp_config.gen_num_per_cycle > 1
            && (graph_params.role == CudaGraphRole::TARGET_VERIFY
                || graph_params.role == CudaGraphRole::MTP_DRAFT_PREFILL);

        struct TierGraphSpec {
            size_t      min_bs = 1;
            size_t      max_bs = 1;
            GraphParams params;
        };
        std::vector<TierGraphSpec> tier_specs;
        if (enable_dynamic_k_graphs) {
            const size_t conc_limit = std::max<size_t>(1, params.concurrency_config.concurrency_limit);
            size_t       prev_max   = 0;
            for (size_t i = 0; i < dynamic_tiers.size(); ++i) {
                const size_t min_bs = prev_max + 1;
                if (min_bs > conc_limit) {
                    break;
                }
                size_t tier_max = std::min<size_t>(dynamic_tiers[i].max_bs, conc_limit);
                if (i + 1 == dynamic_tiers.size() && tier_max < conc_limit) {
                    tier_max = conc_limit;
                }
                GraphParams tp             = graph_params;
                tp.num_tokens_per_bs       = static_cast<int>(dynamic_tiers[i].k + 1);
                tp.max_context_batch_size  = tier_max;
                if (graph_params.role == CudaGraphRole::MTP_DRAFT_PREFILL) {
                    tp.prefill_capture_seq_lens.clear();
                    for (size_t b = min_bs; b <= tier_max; ++b) {
                        tp.prefill_capture_seq_lens.push_back(static_cast<int>(b) * tp.num_tokens_per_bs);
                    }
                } else {
                    std::vector<int> src_bs = params.hw_kernel_config.decode_capture_batch_sizes;
                    if (src_bs.empty()) {
                        for (int b : {1, 8, 16, 24, 32}) {
                            if (b <= static_cast<int>(conc_limit)) {
                                src_bs.push_back(b);
                            }
                        }
                        for (size_t b = 48; b <= conc_limit; b += 16) {
                            src_bs.push_back(static_cast<int>(b));
                        }
                        src_bs.push_back(static_cast<int>(conc_limit));
                    }
                    std::vector<int> tier_bs;
                    for (int b : src_bs) {
                        if (static_cast<size_t>(b) >= min_bs && static_cast<size_t>(b) <= tier_max) {
                            tier_bs.push_back(b);
                        }
                    }
                    if (std::find(tier_bs.begin(), tier_bs.end(), static_cast<int>(tier_max)) == tier_bs.end()) {
                        tier_bs.push_back(static_cast<int>(tier_max));
                    }
                    std::sort(tier_bs.begin(), tier_bs.end());
                    tier_bs.erase(std::unique(tier_bs.begin(), tier_bs.end()), tier_bs.end());
                    tp.decode_capture_batch_sizes = std::move(tier_bs);
                }
                tier_specs.push_back(TierGraphSpec{min_bs, tier_max, std::move(tp)});
                prev_max = tier_max;
            }
        }
        if (tier_specs.empty()) {
            GraphParams default_params = graph_params;
            if (default_params.role == CudaGraphRole::MTP_DRAFT_PREFILL) {
                default_params.prefill_capture_seq_lens.clear();
            }
            tier_specs.push_back(TierGraphSpec{1, graph_params.max_context_batch_size, std::move(default_params)});
        }

        primary_min_bs_            = tier_specs.front().min_bs;
        primary_max_bs_            = tier_specs.front().max_bs;
        primary_num_tokens_per_bs_ = tier_specs.front().params.num_tokens_per_bs;
        auto graph_runner          = build_uninitialized_runner(tier_specs.front().params);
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
#if USING_CUDA
            if (enable_dist_argmax && weights_.lm_head != nullptr && weights_.lm_head->kernel.defined()
                && weights_.lm_head->kernel.is_cuda()) {
                int64_t max_rows = 1;
                for (const auto& spec : tier_specs) {
                    max_rows = std::max<int64_t>(
                        max_rows,
                        static_cast<int64_t>(std::max(spec.max_bs, spec.params.max_context_batch_size))
                            * std::max<int64_t>(1, spec.params.num_tokens_per_bs));
                    for (int prefill_len : spec.params.prefill_capture_seq_lens) {
                        max_rows = std::max<int64_t>(max_rows, static_cast<int64_t>(prefill_len));
                    }
                }
                const auto    lm_device   = weights_.lm_head->kernel.device();
                const auto    i32_opts    = torch::TensorOptions().dtype(torch::kInt32).device(lm_device);
                const int64_t tp_size     = std::max<int64_t>(1, static_cast<int64_t>(device_props_.tp_size));
                const int64_t local_need  = 2 * max_rows;
                const int64_t gather_need = tp_size * 2 * max_rows;
                const int64_t ws_need     = 2 * max_rows * 64;
                if (!dist_argmax_local_buf_.defined() || dist_argmax_local_buf_.device() != lm_device
                    || dist_argmax_local_buf_.numel() < local_need) {
                    dist_argmax_local_buf_ = torch::empty({local_need}, i32_opts);
                }
                if (!dist_argmax_gathered_buf_.defined() || dist_argmax_gathered_buf_.device() != lm_device
                    || dist_argmax_gathered_buf_.numel() < gather_need) {
                    dist_argmax_gathered_buf_ = torch::empty({gather_need}, i32_opts);
                }
                if (!dist_argmax_ws_buf_.defined() || dist_argmax_ws_buf_.device() != lm_device
                    || dist_argmax_ws_buf_.numel() < ws_need) {
                    dist_argmax_ws_buf_ = torch::empty({ws_need}, i32_opts);
                }
                if (!dist_argmax_out_buf_.defined() || dist_argmax_out_buf_.device() != lm_device
                    || dist_argmax_out_buf_.numel() < max_rows) {
                    dist_argmax_out_buf_ = torch::empty({max_rows}, i32_opts);
                }
            }
#endif
            graph_runner_.reset(CudaGraphRunner::initializeCapture(std::move(graph_runner)));
            for (size_t i = 1; i < tier_specs.size(); ++i) {
                VariantGraphRunner variant;
                variant.min_bs            = tier_specs[i].min_bs;
                variant.max_bs            = tier_specs[i].max_bs;
                variant.num_tokens_per_bs = tier_specs[i].params.num_tokens_per_bs;
                auto variant_runner       = build_uninitialized_runner(tier_specs[i].params);
                variant.runner.reset(CudaGraphRunner::initializeCapture(std::move(variant_runner)));
                variant_graph_runners_.push_back(std::move(variant));
            }
        } catch (const DirtyCudaGraphCaptureError& e) {
            RTP_LLM_LOG_ERROR("CUDA graph initialization failed after capture began: %s", e.what());
            (void)graph_runner_.release();
            for (auto& variant : variant_graph_runners_) {
                (void)variant.runner.release();
            }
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
                generation_prefill_cuda_graph_params.decode_capture_seq_len_buckets.clear();
                generation_prefill_cuda_graph_params.decode_capture_buckets.clear();
                generation_prefill_cuda_graph_params.role                       = CudaGraphRole::GENERATION_PREFILL;
                generation_prefill_cuda_graph_params.is_prefill_cuda_graph_mode = true;
                generation_prefill_cuda_graph_params.is_target_verify           = false;
                generation_prefill_cuda_graph_params.post_forward_logits_fn     = nullptr;
                generation_prefill_cuda_graph_params.post_forward_token_ids_fn  = nullptr;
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

    if (py::hasattr(py_model_, "_dynamic_decode_enabled")) {
        dynamic_decode_enabled_ = py::cast<bool>(py_model_.attr("_dynamic_decode_enabled"));
    }

    has_py_mtp_target_hidden_getter_ = py::hasattr(py_model_, "get_mtp_target_hidden_states");
    has_py_mtp_last_hidden_getter_   = py::hasattr(py_model_, "get_mtp_last_hidden_states");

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

    if (!params.hidden_state_capture_layer_ids.empty()) {
        RTP_LLM_CHECK_WITH_INFO(py::hasattr(py_model_, "supports_hidden_state_capture")
                                    && py_model_.attr("supports_hidden_state_capture").cast<bool>(),
                                "configured Python model does not support hidden-state capture");
        RTP_LLM_CHECK_WITH_INFO(params.hidden_size > 0, "hidden-state capture requires a positive hidden size");
        RTP_LLM_CHECK_WITH_INFO(params.hidden_state_capture_dtype == HiddenStateCaptureDtype::BF16
                                    || params.hidden_state_capture_dtype == HiddenStateCaptureDtype::FP8_E4M3,
                                "unsupported hidden-state capture dtype: %d",
                                static_cast<int>(params.hidden_state_capture_dtype));
#if USING_ROCM
        RTP_LLM_CHECK_WITH_INFO(
            params.hidden_state_capture_dtype != HiddenStateCaptureDtype::FP8_E4M3,
            "TorchSpec hidden-state capture does not support FP8 on ROCm because TorchSpec stores float8_e4m3fn, "
            "while ROCm requires float8_e4m3fnuz");
#endif
        std::unordered_set<int64_t> unique_capture_layer_ids;
        for (const auto layer_id : params.hidden_state_capture_layer_ids) {
            RTP_LLM_CHECK_WITH_INFO(layer_id >= 0 && static_cast<size_t>(layer_id) < layer_num_,
                                    "hidden-state capture layer id %ld is outside [0, %zu)",
                                    layer_id,
                                    layer_num_);
            RTP_LLM_CHECK_WITH_INFO(unique_capture_layer_ids.insert(layer_id).second,
                                    "hidden-state capture layer ids must be unique; duplicate id %ld",
                                    layer_id);
        }
        hidden_state_capture_publisher_ = std::make_unique<HiddenStateCapturePublisher>(
            static_cast<int64_t>(params.hidden_state_capture_layer_ids.size()),
            params.hidden_size,
            params.hidden_state_capture_dtype,
            dataTypeToTorchType(description_.data_type),
            params.parallelism_config.tp_rank == 0,
            params.parallelism_config.local_rank,
            params.metrics_reporter);
    }

    initDraftW4a8LmHead(params);

    RTP_LLM_LOG_INFO("PyWrappedModel initialized done.");
    (void)construction_guard.release();
}

inline void PyWrappedModel::initDraftW4a8LmHead(const GptModelInitParams& params) {
#if USING_CUDA
    const auto& init_lm_head = weights_.lm_head ? weights_.lm_head : params.weights.lm_head;
    if (!init_lm_head || !init_lm_head->kernel.defined() || !init_lm_head->kernel.is_cuda()
        || init_lm_head->kernel.dim() != 2 || !init_lm_head->scales.defined() || !init_lm_head->scales.is_cuda()
        || init_lm_head->scales.dim() != 2
        || (init_lm_head->scales.scalar_type() != torch::kInt32
            && init_lm_head->scales.scalar_type() != torch::kFloat32)
        || !Py_IsInitialized()) {
        return;
    }
    py::gil_scoped_acquire gil;
    if ((draft_w4a8_forward_.ptr() == nullptr || draft_w4a8_forward_.is_none())
        && init_lm_head->kernel.scalar_type() == torch::kInt8
        && init_lm_head->scales.scalar_type() == torch::kInt32) {
        auto w4a8_mod =
            py::module_::import("rtp_llm.models_py.modules.factory.linear.impl.cuda.w4a8_fp4_deepgemm_linear");
        auto       linear_cls = w4a8_mod.attr("CudaW4A8Fp4DeepGEMMLinear");
        py::object bias_obj   = init_lm_head->bias.defined() ? py::cast(init_lm_head->bias) : py::none();
        draft_w4a8_linear_    = linear_cls.attr("from_prepacked")(init_lm_head->kernel, init_lm_head->scales, bias_obj);
        draft_w4a8_forward_   = draft_w4a8_linear_.attr("forward");
    }
#if defined(ENABLE_FP8)
    if ((fp8_deepgemm_forward_.ptr() == nullptr || fp8_deepgemm_forward_.is_none())
        && init_lm_head->kernel.scalar_type() == torch::kFloat8_e4m3fn
        && init_lm_head->scales.scalar_type() == torch::kInt32
        && init_lm_head->scales.size(0) == init_lm_head->kernel.size(0)
        && init_lm_head->scales.size(1) == (init_lm_head->kernel.size(1) + 511) / 512) {
        auto dg_mod =
            py::module_::import("rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_deepgemm_linear");
        auto       linear_cls = dg_mod.attr("CudaFp8DeepGEMMLinear");
        py::object bias_obj   = init_lm_head->bias.defined() ? py::cast(init_lm_head->bias) : py::none();
        fp8_deepgemm_linear_  = linear_cls(init_lm_head->kernel, init_lm_head->scales, py::none(), bias_obj);
        fp8_deepgemm_forward_ = fp8_deepgemm_linear_.attr("forward");
    } else if ((fp8_deepgemm_forward_.ptr() == nullptr || fp8_deepgemm_forward_.is_none())
               && init_lm_head->kernel.scalar_type() == torch::kFloat8_e4m3fn
               && init_lm_head->scales.scalar_type() == torch::kFloat32
               && init_lm_head->kernel.size(0) > 0 && init_lm_head->kernel.size(1) > 0
               && init_lm_head->kernel.size(0) % 128 == 0 && init_lm_head->kernel.size(1) % 128 == 0
               && init_lm_head->scales.size(0) == init_lm_head->kernel.size(0) / 128
               && init_lm_head->scales.size(1) == init_lm_head->kernel.size(1) / 128) {
        const int64_t N      = init_lm_head->kernel.size(0);
        const int64_t K      = init_lm_head->kernel.size(1);
        auto          w_view = init_lm_head->kernel.contiguous().reshape({K, N});
        auto          s_view = init_lm_head->scales.contiguous().reshape({K / 128, N / 128});
        auto          gemm_mod =
            py::module_::import("rtp_llm.models_py.modules.factory.linear.impl.cuda.fp8_gemm_linear");
        auto types_mod  = py::module_::import("types");
        auto builtins   = py::module_::import("builtins");
        auto functools  = py::module_::import("functools");
        auto qcfg_ns    = types_mod.attr("SimpleNamespace")();
        qcfg_ns.attr("get_method") = functools.attr("partial")(builtins.attr("str"), "FP8_PER_BLOCK");
        auto       linear_cls = gemm_mod.attr("CudaFp8GEMMLinear");
        py::object bias_obj   = init_lm_head->bias.defined() ? py::cast(init_lm_head->bias) : py::none();
        fp8_deepgemm_linear_  = linear_cls(w_view, s_view, py::none(), bias_obj, qcfg_ns);
        fp8_deepgemm_forward_ = fp8_deepgemm_linear_.attr("forward");
    }
#endif
#else
    (void)params;
#endif
}

}  // namespace rtp_llm
