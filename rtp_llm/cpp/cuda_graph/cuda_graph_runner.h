#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <map>
#include <memory>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <pybind11/embed.h>
#include <pybind11/pybind11.h>
#include <torch/torch.h>
#include "ATen/core/TensorBody.h"
#include "c10/core/DeviceType.h"
#include "c10/core/TensorOptions.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_utils.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_base.h"
#include "rtp_llm/cpp/config/ConfigModules.h"

namespace py = pybind11;

namespace kmonitor {
class MetricsReporter;
}

namespace rtp_llm {

struct CacheTopology;
struct FusedD2DCopyParams;
struct AttentionInputMetadataParams;

class DirtyCudaGraphCaptureError: public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class GenerationPrefillCudaGraphUnsupportedBackendError: public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class CudaGraphRunner: public GraphBase {
public:
    // Stateless capture-side width helpers. They borrow the current model
    // topology but never store page geometry in GraphParams or the runner.
    static int64_t
    captureKernelBlockTableWidth(const CacheTopology& topology, size_t max_seq_len, size_t max_reserved_step);
    static int64_t captureKernelBlockTableWidth(const CacheTopology& topology, size_t fake_physical_block_count);

    std::optional<DSparkCapturedCapacity> capturedDSparkCapacity(int64_t batch) const override;

    CudaGraphRunner(const GraphParams&                         graph_params,
                    py::object                                 py_instance,
                    const char*                                forward_method_name = "forward",
                    std::shared_ptr<kmonitor::MetricsReporter> metrics_reporter    = nullptr):
        GraphBase(std::move(py_instance)),
        enable_cuda_graph_(graph_params.enable_cuda_graph),
        is_prefill_cuda_graph_mode_(graph_params.is_prefill_cuda_graph_mode),
        is_target_verify_(graph_params.is_target_verify),
        is_packed_target_verify_(graph_params.is_packed_target_verify),
        dspark_capacity_query_width_(graph_params.dspark_capacity_query_width),
        role_(graph_params.role),
        capture_stream_(cuda_graph::graphGetStreamFromPool(true)),
        mirror_stream_(cuda_graph::graphGetStreamFromPool(false)),
        enable_cuda_graph_debug_mode_(graph_params.enable_cuda_graph_debug_mode),
        num_tokens_per_bs_(graph_params.num_tokens_per_bs),
        linear_replay_group_count_(graph_params.linear_replay_group_count),
        max_seq_len_(graph_params.max_seq_len),
        request_max_seq_len_(graph_params.request_max_seq_len > 0 ? graph_params.request_max_seq_len :
                                                                    graph_params.max_seq_len),
        hidden_size_(graph_params.hidden_size),
        input_hidden_size_(graph_params.input_hidden_size),
        prefill_capture_seq_lens_(graph_params.prefill_capture_seq_lens),
        decode_capture_batch_sizes_(graph_params.decode_capture_batch_sizes),
        position_encoding_(graph_params.position_encoding),
        token_type_embedding_(graph_params.token_type_embedding),
        input_embedding_scalar_(graph_params.input_embedding_scalar),
        model_data_type_(graph_params.model_data_type),
        kv_cache_group_tags_(graph_params.kv_cache_group_tags),
        position_id_len_factor_(graph_params.position_id_len_factor),
        metrics_reporter_(std::move(metrics_reporter)),
        generation_prefill_cuda_graph_max_requests_(graph_params.generation_prefill_cuda_graph_max_requests),
        generation_prefill_cuda_graph_pad_token_id_(graph_params.generation_prefill_cuda_graph_pad_token_id),
        capture_in_graph_lm_head_(graph_params.capture_in_graph_lm_head),
        in_graph_select_lm_output_(graph_params.in_graph_select_lm_output),
        in_graph_emit_bf16_logits_(graph_params.in_graph_emit_bf16_logits),
        in_graph_use_distributed_argmax_(graph_params.in_graph_use_distributed_argmax),
        stream_async_replay_prep_(graph_params.stream_async_replay_prep),
        multi_step_draft_k_steps_(graph_params.multi_step_draft_k_steps) {
        py::gil_scoped_acquire gil;
        if (!py_instance_ || py_instance_.is_none()) {
            throw std::runtime_error("CudaGraphRunner constructor: Python instance is null or none.");
        }
        RTP_LLM_CHECK_WITH_INFO(graph_params.max_seq_len > 0, "CUDA graph max sequence length must be positive");
        max_kernel_block_table_width_ = graph_params.kernel_block_table_width;
        RTP_LLM_CHECK_WITH_INFO(max_kernel_block_table_width_ > 0,
                                "CUDA graph requires a positive kernel block table width");
        max_bs_ = graph_params.max_context_batch_size;
        if (capture_in_graph_lm_head_) {
            RTP_LLM_CHECK_WITH_INFO(py::hasattr(py_instance_, "forward_with_head"), "capture_in_graph_lm_head requires forward_with_head");
            py_forward_with_head_ = py_instance_.attr("forward_with_head");
        }
        if (py::hasattr(py_instance_, "forward_multi_step_draft")) py_forward_multi_step_draft_ = py_instance_.attr("forward_multi_step_draft");
        if (py::hasattr(py_instance_, "cuda_graph_engram_window_size")) {
            engram_window_size_ = py_instance_.attr("cuda_graph_engram_window_size")().cast<int>();
        }
        if (role_ == CudaGraphRole::AUTO) {
            role_ = is_target_verify_ ? CudaGraphRole::TARGET_VERIFY :
                    is_prefill_cuda_graph_mode_ ?
                                        (num_tokens_per_bs_ == max_seq_len_ ? CudaGraphRole::EMBEDDING_PREFILL :
                                                                              CudaGraphRole::MTP_DRAFT_PREFILL) :
                                        CudaGraphRole::DECODE;
        }
        is_prefill_cuda_graph_mode_ = role_ == CudaGraphRole::EMBEDDING_PREFILL
                                      || role_ == CudaGraphRole::MTP_DRAFT_PREFILL
                                      || role_ == CudaGraphRole::GENERATION_PREFILL;
        is_target_verify_ = role_ == CudaGraphRole::TARGET_VERIFY;
        draft_prefill_uses_request_lanes_ =
            isMtpDraftPrefillCudaGraph() && py::hasattr(py_instance_, "cuda_graph_draft_prefill_uses_request_lanes")
            && py_instance_.attr("cuda_graph_draft_prefill_uses_request_lanes")().cast<bool>();
        if (role_ == CudaGraphRole::GENERATION_PREFILL) {
            RTP_LLM_CHECK_WITH_INFO(
                request_max_seq_len_ > 0 && request_max_seq_len_ <= max_seq_len_,
                "generation prefill request limit must be positive and fit captured scratch capacity");
            RTP_LLM_CHECK_WITH_INFO(generation_prefill_cuda_graph_max_requests_ > 0
                                        && generation_prefill_cuda_graph_max_requests_
                                               <= HWKernelConfig::kGenerationPrefillCudaGraphMaxRequests,
                                    "generation prefill CUDA graph max_requests must be in [1, %d], got %d",
                                    HWKernelConfig::kGenerationPrefillCudaGraphMaxRequests,
                                    generation_prefill_cuda_graph_max_requests_);
            RTP_LLM_CHECK_WITH_INFO(
                max_bs_ == static_cast<size_t>(generation_prefill_cuda_graph_max_requests_ + 1),
                "generation prefill CUDA graph backend batch must include exactly one sentinel row: "
                "max_bs=%zu max_requests=%d",
                max_bs_,
                generation_prefill_cuda_graph_max_requests_);
        }
        for (auto& counter : generation_prefill_cuda_graph_fallback_log_counts_) {
            counter.store(0, std::memory_order_relaxed);
        }
        const auto max_index = static_cast<size_t>(std::numeric_limits<int>::max());
        RTP_LLM_CHECK_WITH_INFO(max_bs_ > 0 && max_bs_ <= max_index && num_tokens_per_bs_ > 0
                                    && max_seq_len_ <= max_index && max_bs_ <= max_index / num_tokens_per_bs_
                                    && (isGenerationPrefillCudaGraph() || max_bs_ <= max_index / max_seq_len_),
                                "CUDA graph capacities exceed int32 token/padding indexing limits");
        py_attn_pyobj_method_ = py_instance_.attr("prepare_fmha_impl");
        py_forward_method_    = py_instance_.attr(forward_method_name);
        // Optional model bookkeeping after eager warmup, capture and replay.
        // These callbacks run outside capture and do not prepare device inputs.
        py_after_warmup_method_  = py::getattr(py_instance_, "on_cuda_graph_warmup", py::none());
        py_after_capture_method_ = py::getattr(py_instance_, "on_cuda_graph_capture", py::none());
        py_after_replay_method_  = py::getattr(py_instance_, "on_cuda_graph_replay", py::none());
        options_cuda_int32_ = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA).requires_grad(false);
        options_cpu_int32_  = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).requires_grad(false);
        capture_mem_hold_.py_model_inputs_.expert_token_counts = graph_params.expert_token_counts;
        options_cuda_float_ = torch::TensorOptions().dtype(model_data_type_).device(torch::kCUDA).requires_grad(false);
        RTP_LLM_LOG_INFO("Initialize CudaGraphRunner with parameters below: \n \
            enable_cuda_graph_: %d, max_bs_: %d, enable_cuda_graph_debug_mode_: %d, max_seq_len_: %d, max_kernel_block_table_width_: %lld, \
            hidden_size_: %d, input_hidden_size_: %zu, num_tokens_per_bs_: %d, role_: %d, is_prefill_cuda_graph_mode_: %d, is_target_verify_: %d",
                         enable_cuda_graph_,
                         max_bs_,
                         enable_cuda_graph_debug_mode_,
                         max_seq_len_,
                         static_cast<long long>(max_kernel_block_table_width_),
                         hidden_size_,
                         input_hidden_size_,
                         num_tokens_per_bs_,
                         static_cast<int>(role_),
                         is_prefill_cuda_graph_mode_,
                         is_target_verify_);
    }

    ~CudaGraphRunner() {
        RTP_LLM_LOG_INFO("Release CudaGraphRunner .....");
        if (capture_session_may_be_dirty_.load(std::memory_order_acquire)) {
            RTP_LLM_LOG_ERROR("Skip CUDA graph runner drain because capture/session cleanup did not complete; "
                              "the caller must fail model initialization instead of continuing eager execution");
        } else if (isGenerationPrefillCudaGraph()) {
            try {
                cuda_graph::GraphStreamGuard stream_guard(capture_stream_);
                cuda_graph::graphDeviceSynchronize();
            } catch (const std::exception& e) {
                RTP_LLM_LOG_WARNING("CUDA graph runner drain failed during teardown: %s", e.what());
            } catch (...) {
                RTP_LLM_LOG_WARNING("CUDA graph runner drain failed during teardown with unknown exception");
            }
        }
        if (Py_IsInitialized()) {
            py::gil_scoped_acquire gil;
            py_forward_with_head_ = py_forward_multi_step_draft_ = py::none();
            py_instance_.release();
        } else {
            py_forward_with_head_.release(); py_forward_multi_step_draft_.release(); py_instance_.release();
        }
        RTP_LLM_LOG_INFO("Release CudaGraphRunner Successfully");
    }
    void captureDecode();
    void capturePrefill();
    void captureDecodeOneBatchSize(int bs);
    void capturePrefillOneSeqLen(int seq_len);
    void prepareInputs(const PyModelInputs&                inputs,
                       CudaGraphState&                     state,
                       const AttentionInputMetadataParams* metadata = nullptr);
    void prepareInputData(const PyModelInputs& inputs, CudaGraphState& state, FusedD2DCopyParams* copies = nullptr);
    void prepareAttentionInputs(const PyModelInputs& inputs,
                                CudaGraphState&      state,
                                bool                 skip_forward_event_sync = false) override;
    void prepareAttentionInputsImpl(const PyModelInputs&                inputs,
                                    CudaGraphState&                     state,
                                    bool                                skip_forward_event_sync,
                                    bool                                copy_input_data,
                                    const AttentionInputMetadataParams* metadata = nullptr);
    void updateKVCacheKernelBlockId(const PyModelInputs& inputs, CudaGraphState& state) override;
    bool skipsHostBlockTableMirrorD2H(const CudaGraphState& state) const override;
    bool canRun(const PyModelInputs& inputs,
                CudaGraphState&      state,
                CudaGraphCheckMode   mode = CudaGraphCheckMode::FORWARD) override;
    void replayGraph(int64_t key);
    bool hasValidDecodeContinuation() const override {
        return decode_continuation_.valid;
    }
    int decodeContinuationHeadroom() const override {
        return decode_continuation_.valid ? std::numeric_limits<int>::max() : 0;
    }
    void    replayDecode(int bs);
    void    replayPrefill(int seq_len);
    int     getCurrentRealGraphSize(const CudaGraphState& state) const;
    int     getCurrentRealGraphSeqLen(const CudaGraphState& state) const;
    int64_t getGraphKey(const CudaGraphState& state) const {
        return is_prefill_cuda_graph_mode_ ? static_cast<int64_t>(state.current_real_graph_seq_len) :
                                             static_cast<int64_t>(state.current_real_graph_bs);
    }
    bool needsHostMirrorsForKey(int64_t graph_key) const;
    bool supportsDirectReplay(size_t batch_size, size_t tokens_per_bs) const override;
    bool tryForwardDirect(const DirectGraphForwardRequest& req, PyModelOutputs& out) override;
    bool tryForwardDirectContinuation(const DirectGraphForwardRequest& req, PyModelOutputs& out) override;
    bool tryForwardMultiStepDraft(const DirectGraphForwardRequest& req, int k_steps, torch::Tensor& out_tokens) override;
    void invalidateDecodeContinuation() override;
    void armDecodeContinuation(const CudaGraphState& state,
                               bool                  has_input_hiddens,
                               const torch::Tensor&  raw_block_table_tensor) override;
    PyModelOutputs forward(const PyModelInputs& inputs, CudaGraphState& state) override;
    PyModelOutputs
         forward(const PyModelInputs& inputs, CudaGraphState& state, const AttentionInputMetadataParams* metadata);
    void initCapture() override;

    bool captureSessionMayBeDirty() const override {
        return capture_session_may_be_dirty_.load(std::memory_order_acquire);
    }

    // Complete capture with one ownership/error path for every graph role. A
    // failed dirty capture intentionally retains the runner until process exit;
    // a clean failure destroys it before propagating the original exception.
    static CudaGraphRunner* initializeCapture(std::unique_ptr<CudaGraphRunner> runner);

private:
    void           captureOneGraphInstance(int64_t key, const char* key_type);
    void           replayAndSyncCheck(int64_t key, const char* key_type);
    void           warmUpCapturedGraphs();
    void           captureMultiStepDraftGraphs(const std::vector<int>& k_steps_list);
    bool           computeRequiresHostMirrors(const py::object& attn_pyobj) const;
    void           initDirectContinuation(CaptureMemoryHold& mem_hold) const;
    void           initDirectMultiToken(CaptureMemoryHold& mem_hold) const;
    const CaptureMemoryHold* lookupReadyGraphHold(int64_t graph_key) const;
    bool           canDoDirectReplayBase() const;
    bool           selectGraphKeyByMinCap(int64_t min_cap, int& out_cap, int64_t& out_key) const;
    bool           hasDirectMultiTokenReady(int batch_size, int tokens_per_bs, bool is_draft_extend) const;
    bool           tryForwardDirectMultiToken(const DirectGraphForwardRequest& req, bool is_draft_extend, PyModelOutputs& out);
    PyModelOutputs invokeCaptureForward(const PyModelInputs& inputs, const py::object& attn_pyobj, const at::Tensor& out_logits);
    static void    populateCapturedOutputs(const CaptureMemoryHold& mem_hold, int64_t token_rows, int64_t logits_rows, PyModelOutputs& out);

    bool isEmbeddingStylePrefillCudaGraph() const {
        return role_ == CudaGraphRole::EMBEDDING_PREFILL;
    }
    bool isMtpDraftPrefillCudaGraph() const {
        return role_ == CudaGraphRole::MTP_DRAFT_PREFILL;
    }
    bool isGenerationPrefillCudaGraph() const {
        return role_ == CudaGraphRole::GENERATION_PREFILL;
    }
    bool usesFixedCapacityMtpDraftPrefillCudaGraph() const {
        // Request lanes describe token layout, independently of hidden-state width.
        return draft_prefill_uses_request_lanes_;
    }
    // Common input preparation logic for capture
    void prepareCaptureInputs(PyModelInputs& inputs, int batch_size, int seq_len_or_tokens);
    // Inputs captured by address must retain their storage and metadata for replay.
    void checkGraphInputStable(const PyModelInputs& inputs, const PyModelInputs& captured_inputs) const;
    // Common memory hold creation logic
    CaptureMemoryHold createCaptureMemoryHold(PyModelInputs& inputs, int tokens_count);
    void              initKernelInternalMemory();
    py::object        prepareFmhaImpl(const PyModelInputs& inputs, bool is_cuda_graph);
    void              logCudaGraphPoolMemory(const char* phase);
    void              setPositionEncoding(torch::Tensor position_encoding) override;
    void              setTokenTypeEmbedding(torch::Tensor token_type_embedding) override;
    void              setInputEmbeddingScalar(float input_embedding_scalar) override;

private:
    std::vector<int> getDecodeBatchSizesToCapture();
    std::vector<int> getPrefillSequenceLengthsToCapture();
    /// Select graph key for decode; false if no captured graph can serve current_batch_size (e.g. lower_bound hit end).
    bool tryGetRealGraphDecodeBatchSize(const PyModelInputs& inputs, CudaGraphState& state, bool observe_fallback);
    /// Select graph key for prefill; false if capture_range_ empty or seq_len above max captured (lower_bound hit end).
    bool tryGetRealGraphPrefillSeqLen(const PyModelInputs& inputs, CudaGraphState& state, bool observe_fallback);
    bool validateComboPositionIds(const PyModelInputs&  inputs,
                                  const CudaGraphState& state,
                                  const torch::Tensor&  captured_position_ids,
                                  size_t&               copy_numel) const;
    bool
    canReplaySelectedGraph(const PyModelInputs& inputs, const CudaGraphState& state, CudaGraphCheckMode mode) const;
    void                    initCaptureAttentionInputs(PyModelInputs& inputs, int max_bs, int num_tokens_per_bs);
    void                    initCaptureBertEmbeddingInputs(PyModelInputs& inputs, int max_bs, int max_num_token);
    void                    initCaptureAttentionInputsPost();
    py::object              py_forward_method_, py_forward_with_head_, py_forward_multi_step_draft_;
    py::object              py_attn_pyobj_method_;
    py::object              py_after_warmup_method_;
    py::object              py_after_capture_method_;
    py::object              py_after_replay_method_;
    bool                    enable_cuda_graph_{false};
    bool                    is_prefill_cuda_graph_mode_{false};
    bool                    is_target_verify_{false};
    bool                    draft_prefill_uses_request_lanes_{false};
    bool                    is_packed_target_verify_{false};
    int                     dspark_capacity_query_width_{0};
    CudaGraphRole           role_{CudaGraphRole::AUTO};
    cuda_graph::GraphStream capture_stream_, mirror_stream_;
    bool                    enable_cuda_graph_debug_mode_{false};
    bool shouldKeepRawCudaGraph() const {
#if USING_CUDA && ((TORCH_VERSION_MAJOR > 2) || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 9))
        return true;
#else
        return enable_cuda_graph_debug_mode_;
#endif
    }
    size_t                  max_bs_{1};
    int                     num_tokens_per_bs_{1};
    int                     linear_replay_group_count_{0};
    int                     max_num_token_{1};
    int64_t                 max_kernel_block_table_width_{0};
    int                     max_seq_len_{0};
    int                     request_max_seq_len_{0};
    int                     hidden_size_{0};
    size_t                  input_hidden_size_{0};
    std::vector<int>                       capture_range_;
    std::vector<int>                       prefill_capture_seq_lens_;    // Pre-configured sequence lengths from Python
    std::vector<int>                       decode_capture_batch_sizes_;  // Pre-configured batch sizes from Python
    // capture seqLen -> GraphInstance (prefill)
    // batch_size -> GraphInstance (decode)
    std::unordered_map<int64_t, GraphInstance> graph_instances_;
    struct MultiStepDraftGraphInstance {
        std::unique_ptr<GraphInstance> graph_instance_;
        at::Tensor                     out_tokens_;
        int                            real_graph_bs_{0}, k_steps_{0};
        bool                           is_captured_{false};
    };
    std::map<std::pair<int64_t, int>, MultiStepDraftGraphInstance> multi_step_draft_graphs_;
    CaptureMemoryHold                      capture_mem_hold_;
    torch::Tensor                          position_encoding_;
    torch::Tensor                          token_type_embedding_;
    float                                  input_embedding_scalar_;
    c10::ScalarType                        model_data_type_;
    at::TensorOptions                      options_cuda_int32_;
    at::TensorOptions                      options_cpu_int32_;
    at::TensorOptions                      options_cuda_float_;
    cuda_graph::GraphPoolHandle            shared_graph_pool_{};

    std::vector<std::string>                   kv_cache_group_tags_;
    int                                        position_id_len_factor_ = 0;  // 0 = model has no combo_position_ids
    std::shared_ptr<kmonitor::MetricsReporter> metrics_reporter_;
    int                                        engram_window_size_{0};
    int                                        generation_prefill_cuda_graph_max_requests_{0};
    int                                        generation_prefill_cuda_graph_pad_token_id_{0};
    torch::Tensor                              generation_prefill_cuda_graph_padding_offset_host_;
    mutable std::atomic<uint64_t>              combo_position_fallback_count_{0};
    static constexpr size_t                    kGenerationPrefillCudaGraphStatusCount =
        static_cast<size_t>(GenerationPrefillCudaGraphStatus::GRAPH_INPUT_SHAPE_MISMATCH) + 1;
    mutable std::array<std::atomic<uint64_t>, kGenerationPrefillCudaGraphStatusCount>
                                  generation_prefill_cuda_graph_fallback_log_counts_;
    mutable std::atomic<uint64_t> generation_prefill_cuda_graph_replay_log_count_{0};

    // event to record forward done
    torch::Event forward_event_ = cuda_graph::makeGraphEvent();
    // Used only by generation-prefill to protect its asynchronous staging copies.
    torch::Event generation_prefill_prepare_event_ = cuda_graph::makeGraphEvent();
    torch::Event mirror_dependency_event_ = cuda_graph::makeGraphEvent(), host_mirror_copy_event_ = cuda_graph::makeGraphEvent();
    std::atomic<bool> prepared_attention_inputs_ = false;
    int64_t           prepared_graph_key_{-1};
    std::atomic<bool> capture_session_may_be_dirty_ = false;
    bool capture_in_graph_lm_head_{false}, in_graph_select_lm_output_{false}, in_graph_emit_bf16_logits_{false},
        in_graph_use_distributed_argmax_{false}, stream_async_replay_prep_{false};
    std::vector<int> multi_step_draft_k_steps_;
    struct DecodeContinuationState {
        bool valid{false}, has_input_hiddens{false};
        int64_t graph_key{0}; int batch_size{0};
        torch::Tensor kv_cache_kernel_block_id;
    } decode_continuation_;
};

}  // namespace rtp_llm
