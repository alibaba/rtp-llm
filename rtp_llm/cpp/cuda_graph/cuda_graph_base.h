#pragma once
#include "rtp_llm/cpp/cuda_graph/dspark_cuda_graph_budget.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rtp_llm {

using namespace torch_ext;

// Current state of CUDA graph execution (used when calling canRun/forward with graph runner)
struct CudaGraphState {
    int current_batch_size{1};
    int current_seq_len{1};
    int current_real_graph_bs{1};       // for decode
    int current_real_graph_seq_len{1};  // for prefill
    int seq_len_sum{0};
    int decode_graph_key{0};
    int64_t graph_token_capacity{0};
};

struct GraphParams {
    bool                 is_packed_target_verify     = false;
    int                  dspark_capacity_query_width = 0;
    std::vector<int64_t> dspark_draft_rows_by_batch;
    int64_t              input_hidden_size = 0;

    bool                 enable_cuda_graph            = false;
    bool                 enable_cuda_graph_debug_mode = false;
    bool                 is_prefill_cuda_graph_mode   = false;
    bool                 is_target_verify             = false;
    bool                 adaptive_verification        = false;
    bool                 is_draft_extend              = false;
    int                  max_seq_len                  = 0;
    int                  tokens_per_block             = 0;  // physical kv block size
    int                  kernel_tokens_per_block      = 0;  // must be explicitly configured
    int                  num_tokens_per_bs = 1;  // Number of tokens per batch (1 for decode, max_seq_len for prefill)
    int                  sp_steps          = 0;
    size_t               max_context_batch_size = 128;
    std::size_t          hidden_size            = 0;
    c10::ScalarType      model_data_type        = c10::ScalarType::Float;
    std::vector<int>     prefill_capture_seq_lens;
    std::vector<int>     decode_capture_batch_sizes;
    std::vector<int32_t> kv_cache_layer_to_group;  // layer index -> group id for hybrid kv cache
    int32_t              kv_cache_group_num = 0;   // number of kv cache groups
    // DSv4 head-channel residual multiplier (default 1, no expansion).
    // CudaGraphRunner allocates input_hiddens with hidden_size * hc_mult so
    // the DSv4 MTP draft graph captures with the [T, hc*dim] residual shape
    // produced by the target's getMtpTargetHiddenStates accessor.
    int64_t hc_mult = 1;
};

class GraphBase {
public:
    GraphBase(py::object py_instance): py_instance_(std::move(py_instance)) {}
    virtual ~GraphBase() {}
    virtual void           initCapture()                                                = 0;
    virtual PyModelOutputs forward(const PyModelInputs& inputs, CudaGraphState& state)  = 0;
    virtual void           setPositionEncoding(torch::Tensor position_encoding)         = 0;
    virtual void           setTokenTypeEmbedding(torch::Tensor token_type_embedding)    = 0;
    virtual void           setInputEmbeddingScalar(float input_embedding_scalar)        = 0;
    virtual bool           canRun(const PyModelInputs& inputs, CudaGraphState& state)   = 0;
    virtual void           prepareAttentionInputs(const PyModelInputs& inputs,
                                                  CudaGraphState&      state,
                                                  bool                 skip_forward_event_sync = false) = 0;

    // Refresh only captured kv_cache_kernel_block_id state and FlashInfer plan
    // buffers after page-table changes. Other captured fields stay untouched.
    virtual void updateKVCacheKernelBlockId(const PyModelInputs& inputs, CudaGraphState& state) {}

    virtual std::optional<DSparkCapturedCapacity> capturedDSparkCapacity(int64_t /*batch*/) const {
        return std::nullopt;
    }

    py::object py_instance_;
};
}  // namespace rtp_llm
