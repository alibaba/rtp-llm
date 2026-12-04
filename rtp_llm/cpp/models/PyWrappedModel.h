
#pragma once
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/models_py/bindings/core/torch_utils/TypeConvert.h"
#include <cstdlib>
#include <optional>
#include <string>
#include <atomic>
#include <mutex>
#include <c10/core/DeviceGuard.h>
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/models_py/bindings/core/DeviceData.h"
#include <pybind11/pybind11.h>
#include <pybind11/embed.h>
#include "rtp_llm/models_py/bindings/OpDefsUtils.h"
// cuda_graph_base.h is platform-agnostic (only defines GraphParams/CudaGraphState structs),
// safe to include unconditionally. cuda_graph_runner.h requires CUDA/ROCm runtime.
#include "rtp_llm/cpp/cuda_graph/cuda_graph_base.h"
#include "rtp_llm/cpp/cuda_graph/dspark_cuda_graph_budget.h"
#if USING_CUDA || USING_ROCM
#include "rtp_llm/cpp/cuda_graph/cuda_graph_runner.h"
#endif
#include "rtp_llm/cpp/models/context_parallel/ContextParallelProcessorBase.h"
#include "rtp_llm/models_py/bindings/core/DeviceData.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/models_py/bindings/core/CacheStoreAsyncWriter.h"

namespace py = pybind11;

namespace rtp_llm {

inline const std::string kPythonUnbufferedEnvForLog = []() -> std::string {
    const char* env = std::getenv("PYTHONUNBUFFERED");
    return env != nullptr ? env : "(unset)";
}();

inline void logPythonUnbufferedEnvOnce() {
    static const bool logged = []() {
        RTP_LLM_LOG_INFO("PYTHONUNBUFFERED=%s; skip runtime environment mutation in PyWrappedModel",
                         kPythonUnbufferedEnvForLog.c_str());
        return true;
    }();
    (void)logged;
}

inline void syncCudaGraphCaptureRanks(const ParallelismConfig& parallelism_config, const char* phase) {
    if (parallelism_config.world_size <= 1) {
        return;
    }

    py::gil_scoped_acquire gil;
    try {
        auto collective = py::module_::import("rtp_llm.models_py.distributed.collective_torch");
        auto group      = collective.attr("Group").attr("DP_AND_TP");
        collective.attr("barrier")(group);
    } catch (const py::error_already_set& e) {
        RTP_LLM_LOG_ERROR("CUDA graph capture rank sync failed at %s:\n%s", phase, e.what());
        throw;
    }
}

class KVCacheManager;  // Forward declaration

enum class DSparkModelRole : uint8_t {
    NONE,
    PROPOSE,
    COMMIT
};

class PyWrappedModel: public ModelBase {
public:
    // py_instance is `py_model` indeedly.
    PyWrappedModel(const GptModelInitParams& params,
                   py::object                py_instance,
                   bool                      is_prefill_cuda_graph_mode   = false,
                   bool                      use_spec_decoding            = false,
                   const std::vector<int>&   kv_cache_layer_to_group      = {},
                   MtpIndexerRole            mtp_indexer_role             = MtpIndexerRole::NORMAL,
                   DSparkModelRole           dspark_model_role            = DSparkModelRole::NONE,
                   bool                      track_cache_store_completion = false);
    ~PyWrappedModel();

    GptModelOutputs forward(const GptModelInputs& inputs) override;
    const torch::Tensor& proposalLogitsBuffer() const {
        return proposal_logits_buffer_;
    }
    GptModelOutputs forwardMicroBatched(const GptModelInputs& inputs);
    void            releaseBuffers() override;
    std::optional<DSparkCapturedCapacity> capturedDSparkCapacity(int64_t batch) const override;
    std::string                           waitCacheStorePublication() override;
    torch::Tensor   getMtpTargetHiddenStates(int64_t num_tokens) override;
    torch::Tensor   getMtpLastHiddenStates(int64_t num_tokens) override;
    torch::Tensor   getPythonDebugTensor(const std::string& name, int64_t num_rows);
    torch::Tensor   getPythonDebugKvCache(int64_t layer_idx, int64_t max_blocks);
    void            prepareAttentionInputs(const GptModelInputs& inputs) override;
    void            prepareAttentionInputs(const GptModelInputs& inputs, bool skip_forward_event_sync);
    void            updateKVCacheKernelBlockId(const GptModelInputs& inputs) override;
    bool            cudaGraphEnabled() const override {
        return enable_cuda_graph_;
    }
    bool prefillCudaGraphMode() const override {
        return is_prefill_cuda_graph_mode_;
    }
    void          loadMtpIndexerTopk(const torch::Tensor& topk) override;
    torch::Tensor snapshotMtpIndexerTopk(int64_t batch_size) override;

private:
    std::optional<PyCacheStoreInputs> prepareWriteCacheParams(const GptModelInputs& inputs);

private:
    // Helper functions to reduce code duplication
    torch_ext::PyAttentionInputs   buildPyAttentionInputs(const GptModelInputs& inputs);
    torch_ext::BertEmbeddingInputs buildBertEmbeddingInputs(const GptModelInputs& inputs);
    void setupKVCacheForAttentionInputs(torch_ext::PyAttentionInputs& py_attn_inputs, const GptModelInputs& inputs);
    GptModelOutputs callForwardPostLayers(torch::Tensor         hidden_states,
                                          const GptModelInputs& inputs,
                                          bool                  skip_final_layernorm,
                                          size_t                num_valid_tokens = -1);
    torch::Tensor   tensorHoldHostAndToCuda(const torch::Tensor& tensor);

    // Methods absorbed from GptModel
    torch::Tensor   tpSyncEmbeddingOrLogits(const torch::Tensor& input);
    GptModelOutputs forwardPostLayers(torch::Tensor         hidden,
                                      const bool            has_context_request,
                                      const bool            need_all_logits,
                                      const torch::Tensor&  lm_output_indexes,
                                      bool                  enable_sp,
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
    MicroBatchPlan  planMicroBatches(const GptModelInputs& inputs);
    std::pair<std::vector<GptModelInputs>, std::vector<TokenSliceInfo>>
         splitInputsIntoMicroBatches(const GptModelInputs& inputs, const MicroBatchPlan& micro_batch_plan);
    void holdInputsHostBuffers(const GptModelInputs& inputs);
    std::optional<size_t> selectDSparkGraphIndex(const torch_ext::PyAttentionInputs& inputs) const;
    GraphBase*            selectGraphRunner(const torch_ext::PyAttentionInputs& inputs) const;
    CudaGraphState&       selectGraphState(const torch_ext::PyAttentionInputs& inputs);

    // Member variables (formerly inherited from GptModel)
    const rtp_llm::ExecProperties            device_props_;
    const rtp_llm::MlaOpsType                mla_ops_type_;
    const size_t                             layer_num_;
    const GptModelDescription                description_;
    std::optional<rtp_llm::CacheLayerLayout> kv_cache_layer_layout_;
    std::shared_ptr<KVCacheManager>          cache_manager_;  // For cache_store access
    torch::Tensor                            residual_scale_fp32_;
    torch::Tensor                            residual_scale_;
    TensorHolder                             buffer_holder_;
    torch::Tensor                            proposal_logits_buffer_;

    GraphBase*     graph_runner_{nullptr};
    py::object     py_model_;
    py::object      py_forward_method_;
    DSparkModelRole dspark_model_role_{DSparkModelRole::NONE};
    bool            track_cache_store_completion_{false};
    struct DSparkBudgetGraph {
        std::unique_ptr<GraphBase> runner;
        CudaGraphState             state;
    };
    int                                dspark_capacity_query_width_{0};
    std::vector<DSparkCudaGraphBudget> dspark_graph_budgets_;
    std::vector<DSparkBudgetGraph>     dspark_budget_graphs_;
    py::object     held_attn_pyobj_;
    bool           enable_cuda_graph_{false};
    bool           is_prefill_cuda_graph_mode_{false};
    bool           use_spec_decoding_{false};
    bool           enable_device_perf_{false};
    bool           check_nan_{false};
    MtpIndexerRole mtp_indexer_role_{MtpIndexerRole::NORMAL};

    std::unique_ptr<IContextParallelProcessor> context_parallel_processor_{nullptr};
    std::unique_ptr<CacheStoreAsyncWriter>     cache_store_async_writer_;

    // Accumulated H2D copies from tensorHoldHostAndToCuda(); flushed as one kernel per forward.
    FusedD2DCopyParams d2d_copies_;

    // is_pinned() is expensive on CPU; only assert during first N forwards as a sanity check.
    static constexpr int kPinnedCheckForwardCount = 3;
    int                  pinned_check_remaining_{kPinnedCheckForwardCount};

    std::atomic<bool>            prepared_attention_inputs_{false};
    torch_ext::PyAttentionInputs attention_inputs_;
    CudaGraphState               graph_state_;
};

// NOTE(wangyin): constructor can not be compiled correctly when placed in cc file.
inline PyWrappedModel::PyWrappedModel(const GptModelInitParams& params,
                                      py::object                py_instance,
                                      bool                      is_prefill_cuda_graph_mode,
                                      bool                      use_spec_decoding,
                                      const std::vector<int>&   kv_cache_layer_to_group,
                                      MtpIndexerRole            mtp_indexer_role,
                                      DSparkModelRole           dspark_model_role,
                                      bool                      track_cache_store_completion):
    device_props_(buildExecProperties(params.parallelism_config, params.device_resource_config)),
    mla_ops_type_(params.mla_ops_type),
    layer_num_(params.weights.layers.size()),
    description_(params.description),
    cache_manager_(params.cache_manager),
    enable_cuda_graph_(params.hw_kernel_config.enable_cuda_graph),
    is_prefill_cuda_graph_mode_(is_prefill_cuda_graph_mode),
    use_spec_decoding_(use_spec_decoding),
    enable_device_perf_(params.profile_debug_logging_config.enable_device_perf),
    check_nan_(params.profile_debug_logging_config.check_nan) {
    dspark_model_role_            = dspark_model_role;
    track_cache_store_completion_ = track_cache_store_completion;
    RTP_LLM_CHECK_WITH_INFO(params.sp_config.type != SP_TYPE_DSPARK || !int(device_props_.enable_layer_micro_batch),
                            "DSpARK target feature capture requires enable_layer_micro_batch=0");
    weights_          = params.weights;
    model_id_         = params.model_id;
    mtp_indexer_role_ = int(device_props_.enable_layer_micro_batch) ? MtpIndexerRole::NORMAL : mtp_indexer_role;
    if (mtp_indexer_role != MtpIndexerRole::NORMAL && int(device_props_.enable_layer_micro_batch)) {
        RTP_LLM_LOG_WARNING("MTP indexer share is disabled when layer micro-batching is enabled");
    }
    kv_cache_layer_layout_ = params.kv_cache_layer_layout;
    c10::DeviceGuard runtime_device_guard(getTorchCudaDevice());
    if (abs(description_.residual_scalar - 1.0) > 1e-6) {
        auto residual_tensor =
            torch::tensor({(float)description_.residual_scalar}, torch::kFloat32).to(getTorchCudaDevice());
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

    logPythonUnbufferedEnvOnce();

    py::gil_scoped_acquire          gil;
    torch_ext::PyModelInitResources init_resources;

    if (params.kv_cache_layer_layout.has_value()) {
        torch_ext::KVCache kv_cache;
        // Source these from the top-level GptModelInitParams (filled from
        // cache_manager->cacheConfig() in NormalExecutor/MtpExecutor) rather
        // than the model-static attention_conf — for DSV4 the cache manager
        // promotes seq_size_per_block to a 256-token physical block while
        // attention_conf still reflects the 64-token --seq_size_per_block
        // CLI flag, causing the fused compressor to index state block_table
        // with the wrong stride and trap on unallocated ring slots.
        RTP_LLM_CHECK_WITH_INFO(params.tokens_per_block > 0 && params.kernel_tokens_per_block > 0
                                    && params.tokens_per_block % params.kernel_tokens_per_block == 0,
                                "GptModelInitParams must carry valid tokens_per_block / kernel_tokens_per_block "
                                "from CacheConfig before constructing PyWrappedModel KVCache; got tokens_per_block=%zu "
                                "kernel_tokens_per_block=%zu",
                                params.tokens_per_block,
                                params.kernel_tokens_per_block);
        kv_cache.seq_size_per_block        = params.tokens_per_block;
        kv_cache.kernel_seq_size_per_block = params.kernel_tokens_per_block;
        const auto& layout                 = params.kv_cache_layer_layout.value();
        kv_cache.dsa_mla_resident_tokens = layout.dsa_mla_resident_tokens;
        kv_cache.dsa_mla_hbm_blocks = layout.dsa_mla_hbm_blocks;
        kv_cache.dsa_prefill_staging_tokens = layout.dsa_prefill_staging_tokens;
        kv_cache.dsa_prefill_hbm_layers     = layout.dsa_prefill_hbm_layers;
        kv_cache.dsa_prefill_staging_layers = layout.dsa_prefill_staging_layers;
        kv_cache.mla_hbm_cache_by_layer = layout.mla_hbm_cache_by_layer;
        kv_cache.block_generations = layout.block_generations;
        kv_cache.kv_cache_base_by_layer.reserve(layout.layers_to_kv_buffer_ptrs.size());
        kv_cache.num_kv_heads  = params.description.attention_conf.kv_head_num;
        kv_cache.head_dim      = params.description.attention_conf.size_per_head;
        kv_cache.use_mla       = params.description.attention_conf.use_mla;
        kv_cache.kv_lora_rank  = params.description.attention_conf.kv_lora_rank;
        kv_cache.rope_head_dim = params.description.attention_conf.rope_head_dim;
        for (const auto& t : layout.layers_to_kv_buffer_ptrs) {
            kv_cache.kv_cache_base_by_layer.push_back(t);
        }
        kv_cache.kv_scale_base_by_layer.reserve(layout.layers_to_scale_buffer_ptrs.size());
        for (const auto& t : layout.layers_to_scale_buffer_ptrs) {
            kv_cache.kv_scale_base_by_layer.push_back(t);
        }

        kv_cache.layer_group_types  = layout.layer_group_types;
        kv_cache.group_region_names = layout.group_region_names;
        kv_cache.group_seq_size_per_block.clear();
        kv_cache.group_seq_size_per_block.reserve(layout.group_seq_size_per_block.size());
        for (auto value : layout.group_seq_size_per_block) {
            kv_cache.group_seq_size_per_block.push_back(static_cast<int>(value));
        }
        kv_cache.layer_region_to_group_id      = layout.layer_region_to_group_id;
        kv_cache.kv_cache_base_by_layer_region = layout.layers_to_kv_buffer_ptrs_by_attn;
        kv_cache.kv_scale_base_by_layer_region = layout.layers_to_scale_buffer_ptrs_by_attn;

        // Flatten by_attn into a 1D vector for pybind11 compatibility
        // Layout: [layer_0_type_0, ..., layer_0_type_7, layer_1_type_0, ...]
        {
            const size_t attn_count = static_cast<size_t>(rtp_llm::KVCacheRegionName::REGION_COUNT);
            const size_t num_layers = layout.layers_to_kv_buffer_ptrs_by_attn.size();
            kv_cache.kv_cache_base_by_layer_region_flat.resize(num_layers * attn_count);
            for (size_t l = 0; l < num_layers; ++l) {
                for (size_t a = 0; a < attn_count && a < layout.layers_to_kv_buffer_ptrs_by_attn[l].size(); ++a) {
                    auto& t = layout.layers_to_kv_buffer_ptrs_by_attn[l][a];
                    kv_cache.kv_cache_base_by_layer_region_flat[l * attn_count + a] =
                        t.defined() ? t : torch::empty({0});
                }
            }
        }

        init_resources.kv_cache = kv_cache;
    }
    init_resources.is_speculative         = (params.sp_config.type != SP_TYPE_NONE);
    init_resources.is_decode_role         = (params.parallelism_config.role_type == RoleType::DECODE);
    init_resources.max_context_batch_size = params.runtime_config.fifo_scheduler_config.max_context_batch_size;

    py::object py_init_result;
    // Always initialize py_model_ so it can be used as fallback when CUDA graph cannot run
    py_model_                 = py_instance;
    const char* forward_method         = dspark_model_role_ == DSparkModelRole::PROPOSE ? "forward_propose" :
                                         dspark_model_role_ == DSparkModelRole::COMMIT  ? "forward_commit" :
                                                                                          "forward";
    py_forward_method_                 = py_model_.attr(forward_method);
    const bool is_target_verify_decode = params.sp_config.type != SP_TYPE_NONE && params.sp_config.gen_num_per_cycle > 0
                                         && !params.model_id && !is_prefill_cuda_graph_mode;
    const bool use_dspark_budget_graphs =
        params.parallelism_config.role_type == RoleType::DECODE && params.sp_config.type == SP_TYPE_DSPARK
        && params.sp_config.sp_dspark_verify_mode == "packed" && params.sp_config.sp_dspark_confidence_mode == "bounded"
        && (dspark_model_role_ == DSparkModelRole::COMMIT
            || (dspark_model_role_ == DSparkModelRole::NONE && is_target_verify_decode));
    auto py_initialize_method = py_model_.attr("initialize");
    try {
        py_init_result = py_initialize_method(init_resources);
    } catch (const py::error_already_set& e) {
        RTP_LLM_LOG_ERROR("Python model initialize failed:\n%s", e.what());
        throw;
    }
    const auto py_model_class_name = py::str(py_instance.attr("__class__").attr("__name__")).cast<std::string>();
    if (enable_cuda_graph_ && !params.kv_cache_layer_layout.has_value()
        && (py_model_class_name == "DeepSeekV4Model" || params.sp_config.type == SP_TYPE_DSPARK)) {
        RTP_LLM_CHECK_WITH_INFO(!use_dspark_budget_graphs,
                                "DSpARK bounded graph capture requires published KV-cache topology");
        RTP_LLM_LOG_WARNING(
            "Disable CUDA graph for DeepSeekV4 warmup without kv_cache_layer_layout; real executor can capture after "
            "CacheManager is initialized.");
        enable_cuda_graph_ = false;
    }
    if (enable_cuda_graph_) {
#if USING_CUDA || USING_ROCM
        // CUDA graph capture stamps tokens_per_block / kernel_tokens_per_block
        // into GraphParams below; a 0 here propagates into every captured
        // graph and is impossible to recover from. Mirror the check
        // performed in the kv_cache branch so any warmup path that reaches
        // this branch with invalid values fails fast.
        RTP_LLM_CHECK_WITH_INFO(params.tokens_per_block > 0 && params.kernel_tokens_per_block > 0,
                                "GraphParams requires valid tokens_per_block / kernel_tokens_per_block "
                                "from CacheConfig; got tokens_per_block=%zu kernel_tokens_per_block=%zu",
                                params.tokens_per_block,
                                params.kernel_tokens_per_block);
        c10::ScalarType dtype = dataTypeToTorchType(description_.data_type);

        // Create GraphParams from individual config fields
        GraphParams graph_params;
        graph_params.enable_cuda_graph            = params.hw_kernel_config.enable_cuda_graph;
        graph_params.enable_cuda_graph_debug_mode = params.hw_kernel_config.enable_cuda_graph_debug_mode;
        graph_params.is_prefill_cuda_graph_mode   = is_prefill_cuda_graph_mode;
        graph_params.max_seq_len                  = params.max_seq_len;
        graph_params.tokens_per_block             = params.tokens_per_block;
        graph_params.kernel_tokens_per_block      = params.kernel_tokens_per_block;
        graph_params.hidden_size                  = params.hidden_size;
        graph_params.hc_mult                      = params.hc_mult;
        if (dspark_model_role_ != DSparkModelRole::NONE) {
            const int64_t width = py_instance.attr("cuda_graph_input_hidden_size")().cast<int64_t>();
            RTP_LLM_CHECK_WITH_INFO(width > 0, "DSpARK graph input hidden width must be positive");
            graph_params.input_hidden_size = static_cast<size_t>(width);
        }
        graph_params.model_data_type              = dtype;
        graph_params.max_context_batch_size       = params.concurrency_config.concurrency_limit;
        graph_params.prefill_capture_seq_lens     = params.hw_kernel_config.prefill_capture_seq_lens;
        graph_params.decode_capture_batch_sizes   = params.hw_kernel_config.decode_capture_batch_sizes;
        graph_params.kv_cache_group_num           = params.kv_cache_group_num;

        if (kv_cache_layer_to_group.size() > 0) {
            graph_params.kv_cache_layer_to_group = kv_cache_layer_to_group;
        } else {
            graph_params.kv_cache_layer_to_group = params.kv_cache_layer_to_group;
        }

        // clang-format off
        // Decision table for num_tokens_per_bs:
        // +---------------------------+--------------------------+----------------+----------+-------------------------+
        // | Model Type                | is_prefill_cuda_graph    | sp_config.type | model_id | num_tokens_per_bs       |
        // +---------------------------+--------------------------+----------------+----------+-------------------------+
        // | Embedding Model (prefill) | true                     | SP_TYPE_NONE   | -        | max_seq_len             |
        // | Draft Model (prefill)     | true                     | != SP_TYPE_NONE| 1        | gen_num_per_cycle + 1   |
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
            // Only use multi-token capture when SP is actually enabled;
            // gen_num_per_cycle may be >1 from config even when SP is disabled.
            graph_params.num_tokens_per_bs = params.sp_config.gen_num_per_cycle + 1;
        } else {
            graph_params.num_tokens_per_bs = 1;
        }
        // Target-model decode path with SP enabled (num_tokens_per_bs>1,
        // not prefill-graph, model_id==0) must set is_target_verify so the
        // Python dispatch routes through forward_decode.  NormalExecutor's
        // decodeWarmUp path defaults use_spec_decoding=false but still sees
        // sp_config enabled, so infer the flag from config instead of
        // relying solely on the constructor arg.
        graph_params.is_target_verify =
            dspark_model_role_ != DSparkModelRole::NONE || use_spec_decoding || is_target_verify_decode;
        const char* adaptive_env      = std::getenv("RTP_LLM_ADAPTIVE_VERIFICATION");
        graph_params.adaptive_verification = params.sp_config.type != SP_TYPE_DSPARK && is_target_verify_decode
                                             && adaptive_env && std::string(adaptive_env) == "1";
        graph_params.is_draft_extend  = params.sp_config.type != SP_TYPE_NONE && params.sp_config.gen_num_per_cycle > 0
                                       && params.model_id && is_prefill_cuda_graph_mode;
        if (params.sp_config.type != SP_TYPE_NONE) {
            graph_params.sp_steps = params.sp_config.gen_num_per_cycle;
        }

        if (use_dspark_budget_graphs) {
            RTP_LLM_CHECK_WITH_INFO(params.runtime_config.max_generate_batch_size
                                        <= params.concurrency_config.concurrency_limit,
                                    "DSpARK graph concurrency must cover max_generate_batch_size");
            if (!graph_params.decode_capture_batch_sizes.empty()) {
                const auto& buckets = graph_params.decode_capture_batch_sizes;
                RTP_LLM_CHECK_WITH_INFO(*std::max_element(buckets.begin(), buckets.end())
                                            >= static_cast<int>(graph_params.max_context_batch_size),
                                        "DSpARK graph decode buckets must cover request capacity");
            }
            dspark_graph_budgets_ =
                makeDSparkCudaGraphBudgets(params.sp_config.gen_num_per_cycle,
                                           params.sp_config.sp_dspark_verify_budget,
                                           params.sp_config.sp_dspark_verify_budget_mode == "adaptive");
#if USING_CUDA
            dspark_capacity_query_width_ =
                params.parallelism_config.tp_size == 1
                        && (params.sp_config.model_type == "deepseek_v41_dspark"
                            || params.sp_config.model_type == "glm_53_dspark")
                        && params.sp_config.sp_dspark_verify_budget_mode == "fixed" && dspark_graph_budgets_.size() == 1
                        && dspark_graph_budgets_[0].packed && dspark_graph_budgets_[0].budget >= 0
                        && dspark_graph_budgets_[0].budget < params.sp_config.gen_num_per_cycle ?
                    static_cast<int>(params.sp_config.gen_num_per_cycle + 1) :
                    0;
#endif
            for (const auto& budget : dspark_graph_budgets_) {
                auto budget_params                        = graph_params;
                budget_params.num_tokens_per_bs           = budget.tokensPerBatch();
                budget_params.is_packed_target_verify     = budget.packed;
                budget_params.dspark_capacity_query_width = dspark_capacity_query_width_;
                if (std::floor(budget.budget) != budget.budget) {
                    RTP_LLM_CHECK_WITH_INFO(dspark_capacity_query_width_ > 0
                                                && !params.sp_config.sp_dspark_draft_rows_by_batch.empty(),
                                            "fractional DSpARK graph requires a fixed packed budget table");
                    budget_params.dspark_draft_rows_by_batch = params.sp_config.sp_dspark_draft_rows_by_batch;
                }
                DSparkBudgetGraph graph;
                graph.runner = std::make_unique<CudaGraphRunner>(budget_params, py_instance, forward_method);
                dspark_budget_graphs_.push_back(std::move(graph));
            }
        } else {
            graph_runner_ = new CudaGraphRunner(graph_params, py_instance, forward_method);
        }
        {
            void* nccl_comm = cuda_graph::getGraphCaptureTpNcclComm();
            cuda_graph::register_graph_capture_nccl_comm(nccl_comm,
                                                         static_cast<int>(params.parallelism_config.tp_size),
                                                         static_cast<int>(params.parallelism_config.tp_rank));
        }
#else
        RTP_LLM_CHECK_WITH_INFO(false, "CUDA/HIP Graph is only supported on CUDA/ROCm platform");
#endif
        auto configure_graph = [&](GraphBase* runner) {
            if (weights_.position_encoding) {
                runner->setPositionEncoding(weights_.position_encoding->kernel.to(getTorchCudaDevice()));
            }
            if (weights_.token_type_embedding) {
                runner->setTokenTypeEmbedding(weights_.token_type_embedding->kernel.to(getTorchCudaDevice()));
            }
            runner->setInputEmbeddingScalar(description_.input_embedding_scalar);
        };
        if (graph_runner_) {
            configure_graph(graph_runner_);
        }
        for (auto& graph : dspark_budget_graphs_) {
            configure_graph(graph.runner.get());
        }
        auto py_initialize_method = py_instance.attr("initialize");
        try {
            syncCudaGraphCaptureRanks(params.parallelism_config, "before_initCapture");
            py_init_result = py_initialize_method(init_resources);
            if (mtp_indexer_role_ != MtpIndexerRole::NORMAL && py::hasattr(py_model_, "set_mtp_indexer_role")) {
                py_model_.attr("set_mtp_indexer_role")(static_cast<int>(mtp_indexer_role_));
            }
            if (graph_runner_) {
                graph_runner_->initCapture();
            }
            for (auto& graph : dspark_budget_graphs_) {
                syncCudaGraphCaptureRanks(params.parallelism_config, "before_dspark_budget_capture");
                graph.runner->initCapture();
            }
            if (!dspark_budget_graphs_.empty()) {
                syncCudaGraphCaptureRanks(params.parallelism_config, "after_dspark_budget_capture");
            }
        } catch (const py::error_already_set& e) {
            RTP_LLM_LOG_ERROR("Python model initialize failed (cuda_graph branch):\n%s", e.what());
            throw;
        } catch (...) {
            throw;
        }
    }

    auto py_init_success = py_init_result.cast<bool>();
    if (!py_init_success) {
        throw std::runtime_error("PyWrappedModel constructor: Python model initialization failed.");
    }

    cache_store_async_writer_ = std::make_unique<CacheStoreAsyncWriter>(params.parallelism_config.local_rank);

    if (device_props_.enable_prefill_cp) {
        context_parallel_processor_ =
            ContextParallelProcessorFactory::create(ProcessorType::ZIG_ZAG, params.parallelism_config);
        RTP_LLM_LOG_INFO("Context parallel processor initialized with ZIG_ZAG strategy.");
    }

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
}

}  // namespace rtp_llm
