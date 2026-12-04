#pragma once

#include "ATen/core/TensorBody.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/cuda_graph_prepare.h"
#include <torch/version.h>

#include <string>
#include <vector>

namespace rtp_llm {

// Debug utilities for printing tensor information
void printTensorInfo(const std::string& name, const torch::Tensor& tensor, int max_print_size = 20);
void debugPrintPyModelInputs(const torch_ext::PyModelInputs& inputs);
// Copy common attention metadata to every tag while retaining each tag's block tables.
void refreshTaggedAttentionInputs(torch_ext::PyModelInputs& inputs);
// Returns true if any attention backend in attn_pyobj requires host metadata/block-table mirrors.
bool attnBackendRequiresHostMirrors(const py::object& attn_pyobj);

}  // namespace rtp_llm

class CaptureMemoryHold {
public:
    void setHiddenStates(at::Tensor hidden_states) {
        decoder_layer_hidden_states_ = hidden_states;
    };

    void setMtpTargetHiddenStates(at::Tensor hidden_states) {
        mtp_target_hidden_states_ = hidden_states;
    };

    void setDsparkConfidenceHiddenLogits(at::Tensor hidden_logits) {
        dspark_confidence_hidden_logits_ = hidden_logits;
    };

    void setLmHeadLogits(at::Tensor logits) {
        lm_head_logits_ = logits;
    };

    void setLmHeadTokenIds(at::Tensor token_ids) {
        lm_head_token_ids_ = token_ids;
    };

    void setLmHeadSelectedHidden(at::Tensor hidden_states) {
        lm_head_selected_hidden_ = hidden_states;
    };

    CaptureMemoryHold() {}

    CaptureMemoryHold(at::Tensor hidden_states, torch_ext::PyModelInputs& inputs, bool is_embedding):
        decoder_layer_hidden_states_(hidden_states) {
        py_model_inputs_.attention_inputs.input_lengths         = inputs.attention_inputs.input_lengths;
        py_model_inputs_.attention_inputs.input_lengths_device  = inputs.attention_inputs.input_lengths_device;
        py_model_inputs_.attention_inputs.linear_replay         = inputs.attention_inputs.linear_replay;
        py_model_inputs_.attention_inputs.mtp_indexer_seed_rows = inputs.attention_inputs.mtp_indexer_seed_rows;
        py_model_inputs_.attention_inputs.sequence_lengths      = inputs.attention_inputs.sequence_lengths;
        py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device =
            inputs.attention_inputs.kv_cache_kernel_block_id_device;
        py_model_inputs_.attention_inputs.kv_cache_kernel_block_id = inputs.attention_inputs.kv_cache_kernel_block_id;
        py_model_inputs_.attention_inputs.kv_cache_block_id_device = inputs.attention_inputs.kv_cache_block_id_device;
        py_model_inputs_.attention_inputs.kv_cache_block_id        = inputs.attention_inputs.kv_cache_block_id;
        py_model_inputs_.attention_inputs_by_tag                   = inputs.attention_inputs_by_tag;
        py_model_inputs_.attention_inputs.prefix_lengths           = inputs.attention_inputs.prefix_lengths;
        py_model_inputs_.attention_inputs.prefix_lengths_device    = inputs.attention_inputs.prefix_lengths_device;
        py_model_inputs_.attention_inputs.combo_position_ids       = inputs.attention_inputs.combo_position_ids;
        py_model_inputs_.input_ids                                 = inputs.input_ids;
        py_model_inputs_.engram_token_windows                      = inputs.engram_token_windows;
        py_model_inputs_.expert_token_counts                       = inputs.expert_token_counts;
        py_model_inputs_.combo_position_ids                        = inputs.combo_position_ids;

        // for spec
        py_model_inputs_.input_hiddens                            = inputs.input_hiddens;
        py_model_inputs_.attention_inputs.cu_seqlens_device       = inputs.attention_inputs.cu_seqlens_device;
        py_model_inputs_.attention_inputs.cu_seqlens              = inputs.attention_inputs.cu_seqlens;
        py_model_inputs_.attention_inputs.cu_kv_seqlens_device    = inputs.attention_inputs.cu_kv_seqlens_device;
        py_model_inputs_.attention_inputs.padding_offset          = inputs.attention_inputs.padding_offset;
        py_model_inputs_.attention_inputs.is_prefill              = inputs.attention_inputs.is_prefill;
        py_model_inputs_.attention_inputs.is_target_verify        = inputs.attention_inputs.is_target_verify;
        py_model_inputs_.attention_inputs.is_cuda_graph           = inputs.attention_inputs.is_cuda_graph;
        py_model_inputs_.attention_inputs.is_draft_extend         = inputs.attention_inputs.is_draft_extend;
        py_model_inputs_.attention_inputs.is_packed_target_verify = inputs.attention_inputs.is_packed_target_verify;
        py_model_inputs_.attention_inputs.dtype                   = inputs.attention_inputs.dtype;
        py_model_inputs_.attention_inputs.context_total_kv_length = inputs.attention_inputs.context_total_kv_length;
        py_model_inputs_.attention_inputs.total_tokens            = inputs.attention_inputs.total_tokens;

        py_model_inputs_.attention_inputs.prefill_cuda_graph_copy_params =
            inputs.attention_inputs.prefill_cuda_graph_copy_params;
        py_model_inputs_.bert_embedding_inputs                     = inputs.bert_embedding_inputs;
        py_model_inputs_.attention_inputs.is_s_padded              = inputs.attention_inputs.is_s_padded;
        py_model_inputs_.attention_inputs.decode_cu_seqlens_device = inputs.attention_inputs.decode_cu_seqlens_device;
        py_model_inputs_.attention_inputs.decode_cu_seqlens        = inputs.attention_inputs.decode_cu_seqlens;
        py_model_inputs_.attention_inputs.sequence_lengths_plus_1_device =
            inputs.attention_inputs.sequence_lengths_plus_1_device;
        py_model_inputs_.lm_output_indexes = inputs.lm_output_indexes;
    }

public:
    py::object              attn_pyobj_{py::none()};
    // Opt-in backend contract: prepare/replay do not read host metadata
    // values. Cached at capture so replay does not need a Python lookup.
    bool                    uses_device_metadata_{false};
    bool                    skip_host_block_table_mirror_d2h_{false};
    bool                    requires_host_mirrors_{true}, direct_continuation_ready_{false}, logits_are_sharded_{false};
    std::vector<at::Tensor> direct_fmha_seq_lens_buffers_, direct_rope_seq_lens_buffers_, direct_fmha_kv_offset_buffers_;
    struct DirectStep0SeqTarget {
        int32_t* ptr{nullptr};
        int32_t  cg_n{0};
        bool     is_rope_buf{false};
    };
    struct DirectStep0BlockTableDst {
        std::string tag;
        int32_t*    ptr{nullptr};
        int32_t     rows{0}, cols{0};
    };
    struct DirectStep0KvOffsetTarget {
        int32_t* ptr{nullptr};
        int32_t  block_table_idx{0}, rows{0}, cols{0};
    };
    struct DirectCommonCache {
        bool                                   ready{false}, has_hiddens{false};
        int32_t                                captured_bs{0}, cap_input_ids{0}, cap_pos_ids{0}, cap_seq_plus_1{0};
        int32_t *                              input_ids_ptr{nullptr}, *pos_ids_ptr{nullptr}, *seq_plus_1_ptr{nullptr};
        void*                                  hiddens_ptr{nullptr};
        int64_t                                cap_hiddens_rows{0}, hiddens_cols{0}, cap_hiddens_bytes{0};
        size_t                                 hiddens_elem_size{0};
        c10::ScalarType                        hiddens_dtype{c10::ScalarType::BFloat16};
        c10::Device                            device{c10::DeviceType::CUDA, 0};
        std::vector<DirectStep0SeqTarget>      seq_targets;
        std::vector<DirectStep0BlockTableDst>  block_tables;
        std::vector<DirectStep0KvOffsetTarget> kv_offset_targets;
    };
    struct DirectMultiTokenCache: DirectCommonCache {
        bool     is_draft_extend{false}, has_lm_output_indexes{false}, has_linear_replay{false};
        int32_t  tokens_per_bs{0}, cap_tokens{0}, cap_lm_output_indexes{0}, linear_replay_groups{0};
        int32_t *prefix_lengths_ptr{nullptr}, *input_lengths_ptr{nullptr}, *cu_seqlens_ptr{nullptr};
        int32_t *cu_kv_seqlens_ptr{nullptr}, *lm_output_indexes_ptr{nullptr};
        int32_t *lr_slot_ids_ptr{nullptr}, *lr_prev_accept_lengths_ptr{nullptr}, *lr_history_valid_lengths_ptr{nullptr};
        int32_t *lr_history_log_banks_ptr{nullptr}, *lr_init_kinds_ptr{nullptr}, *lr_anchor_processed_lengths_ptr{nullptr};
        int32_t *lr_active_block_ids_ptr{nullptr}, *lr_state_read_block_ids_ptr{nullptr};
        int32_t  lr_active_dst_row_stride{0}, lr_state_read_dst_row_stride{0};
    };
    DirectCommonCache        direct_step0_cache_;
    DirectMultiTokenCache    direct_multi_token_cache_;
    at::Tensor               decoder_layer_hidden_states_;
    at::Tensor               mtp_target_hidden_states_;
    // V4.1 confidence-head hidden contributions: FP32 [tokens, 1].
    at::Tensor               dspark_confidence_hidden_logits_;
    at::Tensor               lm_head_logits_, lm_head_token_ids_, lm_head_selected_hidden_;
    torch_ext::PyModelInputs py_model_inputs_;
};

class GraphInstance {
public:
#if USING_CUDA && ((TORCH_VERSION_MAJOR > 2) || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 9))
    explicit GraphInstance(bool keep_graph = false): graph_(true) {
        (void)keep_graph;  // Live input nodes require their original graph handles.
    }
#elif (TORCH_VERSION_MAJOR > 2) || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 8)
    explicit GraphInstance(bool keep_graph = false): graph_(keep_graph) {}
#else
    explicit GraphInstance(bool keep_graph = false): graph_() {
        (void)keep_graph;
    }
#endif
    at::cuda::CUDAGraph             graph_;
    CaptureMemoryHold               mem_hold_;
    rtp_llm::CudaGraphPrepareReplay prepare_replay_;
    rtp_llm::CudaGraphPrepareReplay metadata_replay_;
    bool                            is_captured_{false};
};

class CudaGraphStreamLife {
public:
    explicit CudaGraphStreamLife(rtp_llm::cuda_graph::GraphStream capture_stream):
        origin_stream_(rtp_llm::cuda_graph::graphGetCurrentStream()) {
        rtp_llm::cuda_graph::graphSetCurrentStream(capture_stream);
        RTP_LLM_LOG_INFO("Set graph stream for capture. origin_stream=%p, capture_stream=%p",
                         reinterpret_cast<void*>(origin_stream_.stream()),
                         reinterpret_cast<void*>(capture_stream.stream()));
    }
    ~CudaGraphStreamLife() {
        rtp_llm::cuda_graph::graphSetCurrentStream(origin_stream_);
        RTP_LLM_LOG_INFO("Restore graph stream after capture. restored_stream=%p",
                         reinterpret_cast<void*>(origin_stream_.stream()));
    }

    CudaGraphStreamLife(const CudaGraphStreamLife&)            = delete;
    CudaGraphStreamLife& operator=(const CudaGraphStreamLife&) = delete;
    CudaGraphStreamLife(CudaGraphStreamLife&&)                 = delete;
    CudaGraphStreamLife& operator=(CudaGraphStreamLife&&)      = delete;

private:
    rtp_llm::cuda_graph::GraphStream origin_stream_;
};

class CudaGraphCaptureGuard {
public:
    explicit CudaGraphCaptureGuard(rtp_llm::cuda_graph::GraphNcclCaptureContext* ctx = nullptr): ctx_(ctx) {
        rtp_llm::cuda_graph::enter_graph_capture(ctx_);
    }

    ~CudaGraphCaptureGuard() {
        try {
            rtp_llm::cuda_graph::exit_graph_capture(ctx_);
        } catch (const std::exception& e) {
            RTP_LLM_LOG_WARNING("Exception in CudaGraphCaptureGuard destructor: %s", e.what());
        } catch (...) {
            RTP_LLM_LOG_WARNING("Unknown exception in CudaGraphCaptureGuard destructor");
        }
    }

    CudaGraphCaptureGuard(const CudaGraphCaptureGuard&)            = delete;
    CudaGraphCaptureGuard& operator=(const CudaGraphCaptureGuard&) = delete;
    CudaGraphCaptureGuard(CudaGraphCaptureGuard&&)                 = delete;
    CudaGraphCaptureGuard& operator=(CudaGraphCaptureGuard&&)      = delete;

private:
    rtp_llm::cuda_graph::GraphNcclCaptureContext* ctx_{nullptr};
};
