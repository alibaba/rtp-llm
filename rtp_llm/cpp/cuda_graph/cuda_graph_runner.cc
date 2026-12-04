#include "rtp_llm/cpp/cuda_graph/cuda_graph_runner.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <ATen/core/grad_mode.h>
#include <c10/core/DeviceGuard.h>
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/utils/MtpFusion.h"
#include "torch/csrc/autograd/generated/variable_factories.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#if USING_CUDA
#include "rtp_llm/models_py/bindings/cuda/kernels/cuda_graph_prepare.h"
#endif
using namespace torch_ext;
namespace rtp_llm {

namespace {

const bool kDebugSyncCudaGraphReplayEnabled = std::getenv("RTP_LLM_DEBUG_SYNC_CUDA_GRAPH_REPLAY") != nullptr;

class ScopedCudaGraphForwardFlag {
public:
    enum class Type {
        Warmup,
        Capture,
    };

    explicit ScopedCudaGraphForwardFlag(Type type): type_(type) {
        if (type_ == Type::Warmup) {
            pushCudaGraphWarmupForwardFlag();
        } else {
            pushCudaGraphCaptureForwardFlag();
        }
    }

    ~ScopedCudaGraphForwardFlag() {
        if (type_ == Type::Warmup) {
            popCudaGraphWarmupForwardFlag();
        } else {
            popCudaGraphCaptureForwardFlag();
        }
    }

private:
    Type type_;
};

bool debugSyncCudaGraphReplayEnabled() {
    return kDebugSyncCudaGraphReplayEnabled;
}

}  // namespace

// clang-format off
// CUDA Graph Mode Configuration Table:
// +--------------------------------+-----------------------------+--------------------------------------+--------------+
// | Model Type                     | is_prefill_cuda_graph_mode_ | num_tokens_per_bs_                   | 是否已经支持   |
// +--------------------------------+-----------------------------+--------------------------------------+--------------+
// | Draft Model (prefill)          | true                        | gen_num_per_cycle + 1                | yes          |
// | Target Model (score, prefill)  | false                       | gen_num_per_cycle + 1                | yes          |
// | Draft Model (decode)           | false                       | 1                                    | yes          |
// | Embedding Model (prefill)      | true                        | max_seq_len                          | yes          |
// | Normal Model (decode)          | false                       | 1                                    | yes          |
// +--------------------------------+-----------------------------+--------------------------------------+--------------+
// Notes:
// - Speculative sampling: model_id == 0 (target), model_id == 1 (draft)
// - Target model with spec sampling processes multiple tokens per batch for verification phase
// clang-format on

// Helper function for optimized tensor copy using async operations with current CUDA stream
void optimizedCopyAsync(const torch::Tensor& src, torch::Tensor& dst, size_t size) {
    if (!src.defined() || !dst.defined() || src.numel() <= 0) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(size <= static_cast<size_t>(src.nbytes()) && size <= static_cast<size_t>(dst.nbytes()),
                            "optimizedCopyAsync overflow: bytes=%zu src_nbytes=%zu dst_nbytes=%zu",
                            size,
                            static_cast<size_t>(src.nbytes()),
                            static_cast<size_t>(dst.nbytes()));

    RTP_LLM_PROFILE_SCOPE("optimizedCopyAsync");

    void* stream = reinterpret_cast<void*>(cuda_graph::graphGetCurrentStream().stream());
    if (src.is_cuda() && dst.is_cuda()) {
        cuda_graph::graphMemcpyAsync(dst.data_ptr(), src.data_ptr(), size, cuda_graph::GraphMemcpyKind::D2D, stream);
    } else if (!src.is_cuda() && !dst.is_cuda()) {
        std::memcpy(dst.data_ptr(), src.data_ptr(), size);
    } else if (src.is_cuda() && !dst.is_cuda()) {
        cuda_graph::graphMemcpyAsync(dst.data_ptr(), src.data_ptr(), size, cuda_graph::GraphMemcpyKind::D2H, stream);
    } else {
        cuda_graph::graphMemcpyAsync(dst.data_ptr(), src.data_ptr(), size, cuda_graph::GraphMemcpyKind::H2D, stream);
    }
}

void fillHostInt32(torch::Tensor& tensor, int64_t start, int64_t end, int32_t value) {
    if (!tensor.defined() || tensor.is_cuda() || end <= start) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(tensor.scalar_type() == torch::kInt32, "fillHostInt32 expects int32 CPU tensor");
    RTP_LLM_CHECK_WITH_INFO(tensor.is_contiguous(), "fillHostInt32 expects contiguous tensor");
    RTP_LLM_CHECK_WITH_INFO(start >= 0 && end <= tensor.numel(),
                            "fillHostInt32 range [%ld, %ld) exceeds tensor numel %ld",
                            start,
                            end,
                            tensor.numel());
    std::fill_n(tensor.data_ptr<int32_t>() + start, end - start, value);
}

void zeroHostInt32(torch::Tensor& tensor) {
    if (!tensor.defined() || tensor.is_cuda() || tensor.numel() <= 0) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(tensor.scalar_type() == torch::kInt32, "zeroHostInt32 expects int32 CPU tensor");
    RTP_LLM_CHECK_WITH_INFO(tensor.is_contiguous(), "zeroHostInt32 expects contiguous tensor");
    std::memset(tensor.data_ptr<int32_t>(), 0, tensor.numel() * tensor.element_size());
}

void zeroHostInt32Rows(torch::Tensor& tensor, int64_t start_row, int64_t end_row) {
    if (!tensor.defined() || tensor.is_cuda() || tensor.numel() <= 0 || end_row <= start_row) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(tensor.scalar_type() == torch::kInt32, "zeroHostInt32Rows expects int32 CPU tensor");
    RTP_LLM_CHECK_WITH_INFO(tensor.is_contiguous(), "zeroHostInt32Rows expects contiguous tensor");
    RTP_LLM_CHECK_WITH_INFO(tensor.dim() >= 2, "zeroHostInt32Rows expects a 2-D or higher tensor");
    RTP_LLM_CHECK_WITH_INFO(start_row >= 0 && end_row <= tensor.size(0),
                            "zeroHostInt32Rows range [%ld, %ld) exceeds rows %ld",
                            start_row,
                            end_row,
                            tensor.size(0));
    const int64_t row_elems = tensor.numel() / tensor.size(0);
    fillHostInt32(tensor, start_row * row_elems, end_row * row_elems, 0);
}

#if USING_CUDA
void addCudaGraphPrepareFillRegion(
    CudaGraphPrepareFillParams& params, torch::Tensor& tensor, int64_t start, int64_t end, int32_t value) {
    if (!tensor.defined() || !tensor.is_cuda() || end <= start) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(tensor.scalar_type() == torch::kInt32, "cuda graph prepare fill expects int32 CUDA tensor");
    RTP_LLM_CHECK_WITH_INFO(tensor.is_contiguous(), "cuda graph prepare fill expects contiguous tensor");
    RTP_LLM_CHECK_WITH_INFO(start >= 0 && end <= tensor.numel(),
                            "cuda graph prepare fill range [%ld, %ld) exceeds tensor numel %ld",
                            start,
                            end,
                            tensor.numel());
    RTP_LLM_CHECK_WITH_INFO(params.region_count < kMaxCudaGraphPrepareFillRegions,
                            "too many cuda graph prepare fill regions: %d",
                            params.region_count);
    auto& region = params.regions[params.region_count++];
    region.ptr   = tensor.data_ptr<int32_t>() + start;
    region.count = end - start;
    region.value = value;
}
#endif

int inferTotalTokensNoSync(const PyModelInputs& inputs) {
    if (inputs.input_ids.defined() && inputs.input_ids.numel() > 0) {
        return static_cast<int>(inputs.input_ids.size(0));
    }
    if (inputs.attention_inputs.total_tokens > 0) {
        return inputs.attention_inputs.total_tokens;
    }
    return 0;
}

void addD2DCopy(FusedD2DCopyParams& copies, const torch::Tensor& src, torch::Tensor& dst, size_t bytes) {
    if (!src.defined() || src.numel() <= 0 || bytes == 0) {
        return;
    }
    if (!dst.defined() || dst.numel() <= 0) {
        RTP_LLM_LOG_WARNING("skip D2D copy: destination tensor is undefined or empty");
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(bytes <= static_cast<size_t>(src.nbytes()) && bytes <= static_cast<size_t>(dst.nbytes()),
                            "D2D copy overflow: bytes=%zu src_nbytes=%zu dst_nbytes=%zu",
                            bytes,
                            static_cast<size_t>(src.nbytes()),
                            static_cast<size_t>(dst.nbytes()));
    copies.add(src.data_ptr(), dst.data_ptr(), bytes);
}

size_t rowElementCount(const torch::Tensor& tensor) {
    if (!tensor.defined() || tensor.numel() <= 0) {
        return 0;
    }
    if (tensor.dim() <= 1) {
        return static_cast<size_t>(tensor.numel());
    }
    return static_cast<size_t>(tensor.numel() / tensor.size(0));
}

void addStridedD2DCopy(FusedStridedCopyParams& strided_copies,
                       FusedD2DCopyParams&     d2d_copies,
                       const torch::Tensor&    src,
                       torch::Tensor&          dst) {
    if (!src.defined() || src.numel() <= 0 || !dst.defined() || dst.numel() <= 0) {
        return;
    }
    if (src.element_size() != dst.element_size()) {
        RTP_LLM_LOG_WARNING(
            "skip strided D2D copy: element size mismatch src=%zu dst=%zu", src.element_size(), dst.element_size());
        return;
    }
    if (src.dim() < 2) {
        const size_t bytes = std::min(src.numel(), dst.numel()) * src.element_size();
        if (bytes > 0) {
            d2d_copies.add(src.data_ptr(), dst.data_ptr(), bytes);
        }
        return;
    }
    if (dst.dim() < 2) {
        RTP_LLM_LOG_WARNING("skip strided D2D copy: dst dim %ld is smaller than src dim %ld", dst.dim(), src.dim());
        return;
    }
    const size_t rows      = std::min(src.size(0), dst.size(0));
    const size_t cols      = std::min(rowElementCount(src), rowElementCount(dst));
    const size_t row_bytes = cols * src.element_size();
    if (rows == 0 || row_bytes == 0) {
        return;
    }
    strided_copies.add(src.data_ptr(),
                       dst.data_ptr(),
                       rows,
                       row_bytes,
                       src.stride(0) * src.element_size(),
                       dst.stride(0) * dst.element_size());
}

void copyStridedHost(const torch::Tensor& src, torch::Tensor& dst) {
    if (!src.defined() || src.numel() <= 0 || !dst.defined() || dst.numel() <= 0) {
        return;
    }
    RTP_LLM_PROFILE_SCOPE("stridedCopyHost");
    if (src.is_cuda() || dst.is_cuda()) {
        RTP_LLM_LOG_WARNING("skip host strided copy: src_cuda=%d dst_cuda=%d", src.is_cuda(), dst.is_cuda());
        return;
    }
    if (src.element_size() != dst.element_size()) {
        RTP_LLM_LOG_WARNING(
            "skip host strided copy: element size mismatch src=%zu dst=%zu", src.element_size(), dst.element_size());
        return;
    }
    if (src.dim() < 2) {
        const size_t bytes = std::min(src.numel(), dst.numel()) * src.element_size();
        if (bytes > 0) {
            std::memcpy(dst.data_ptr(), src.data_ptr(), bytes);
        }
        return;
    }
    if (dst.dim() < 2) {
        RTP_LLM_LOG_WARNING("skip host strided copy: dst dim %ld is smaller than src dim %ld", dst.dim(), src.dim());
        return;
    }
    const size_t nrows      = std::min(src.size(0), dst.size(0));
    const size_t row_bytes  = std::min(rowElementCount(src), rowElementCount(dst)) * src.element_size();
    const size_t src_stride = src.stride(0) * src.element_size();
    const size_t dst_stride = dst.stride(0) * dst.element_size();
    if (nrows == 0 || row_bytes == 0) {
        return;
    }
    const char* src_ptr = reinterpret_cast<const char*>(src.data_ptr());
    char*       dst_ptr = reinterpret_cast<char*>(dst.data_ptr());
    for (size_t r = 0; r < nrows; ++r) {
        std::memcpy(dst_ptr + r * dst_stride, src_ptr + r * src_stride, row_bytes);
    }
}

size_t hybridCacheGroup(const PyModelInputs& src_inputs, const PyModelInputs& dst_inputs, bool require_equal = true) {
    const auto src_group = src_inputs.attention_inputs.kv_cache_kernel_block_id_device_by_group.size();
    const auto dst_group = dst_inputs.attention_inputs.kv_cache_kernel_block_id_device_by_group.size();
    if (src_group == 0 || dst_group == 0) {
        return 0;
    }
    if (require_equal) {
        RTP_LLM_CHECK_WITH_INFO(src_group == dst_group, "kv_cache_kernel_block_id_device_by_group size mismatch");
    }
    return require_equal ? src_group : std::min(src_group, dst_group);
}

void launchFusedD2DCopies(FusedD2DCopyParams& d2d_copies, FusedStridedCopyParams& strided_d2d_copies) {
    fusedCopy(d2d_copies);
    fusedStridedCopy(strided_d2d_copies);
}

void CudaGraphRunner::prepareInputs(const PyModelInputs& inputs, CudaGraphState& state) {
    RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareInputs");
    prepareInputData(inputs, state);
    prepareAttentionInputs(inputs, state, /*skip_forward_event_sync=*/true);
}

void CudaGraphRunner::prepareInputData(const PyModelInputs& inputs, CudaGraphState& state) {
    RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareInputData");
    c10::DeviceGuard graph_device_guard(cuda_graph::graphDevice(device_index_));
    const size_t     graph_idx        = is_prefill_cuda_graph_mode_ ?
                                            state.current_real_graph_seq_len :
                                            (state.decode_graph_key > 0 ? state.decode_graph_key : state.current_real_graph_bs);
    auto& py_model_inputs_ = graph_instances_[graph_idx].mem_hold_.py_model_inputs_;
    int   token_num        = is_prefill_cuda_graph_mode_ ? state.current_seq_len : inputs.input_ids.size(0);

    optimizedCopyAsync(inputs.input_ids, py_model_inputs_.input_ids, token_num * sizeof(int));

#if USING_CUDA
    if (!is_prefill_cuda_graph_mode_ && py_model_inputs_.input_ids.defined()) {
        const int64_t captured_token_capacity = py_model_inputs_.input_ids.numel();
        if (token_num < captured_token_capacity) {
            CudaGraphPrepareFillParams fill_params;
            addCudaGraphPrepareFillRegion(
                fill_params, py_model_inputs_.input_ids, token_num, captured_token_capacity, 0);
            invokeCudaGraphPrepareFill(fill_params, cuda_graph::graphGetCurrentStream().stream());
        }
    }
#endif

    // check size and dtype
    if (inputs.input_hiddens.defined() && inputs.input_hiddens.numel() > 0) {
        RTP_LLM_CHECK_WITH_INFO(inputs.input_hiddens.numel() <= py_model_inputs_.input_hiddens.numel(),
                                "input_hiddens numel mismatch: %zu >= %zu",
                                inputs.input_hiddens.numel(),
                                py_model_inputs_.input_hiddens.numel());
        RTP_LLM_CHECK_WITH_INFO(inputs.input_hiddens.dtype() == py_model_inputs_.input_hiddens.dtype(),
                                "input_hiddens dtype mismatch: %s != %s",
                                inputs.input_hiddens.dtype().name(),
                                py_model_inputs_.input_hiddens.dtype().name());

        optimizedCopyAsync(inputs.input_hiddens,
                           py_model_inputs_.input_hiddens,
                           inputs.input_hiddens.numel() * inputs.input_hiddens.element_size());
        if (input_hidden_size_ > 0 && token_num < py_model_inputs_.input_hiddens.size(0)) {
            py_model_inputs_.input_hiddens.slice(0, token_num).zero_();
        }
    }

    if (is_prefill_cuda_graph_mode_) {
        const auto copy_i32_prefix = [](const torch::Tensor& src, torch::Tensor& dst, int token_num) {
            if (!src.defined() || !dst.defined() || src.numel() <= 0 || dst.numel() <= 0 || token_num <= 0) {
                return;
            }
            RTP_LLM_CHECK_WITH_INFO(src.scalar_type() == torch::kInt32 && dst.scalar_type() == torch::kInt32,
                                    "prefill cuda graph embedding metadata expects int32 tensors");
            const int64_t copy_num = std::min<int64_t>({static_cast<int64_t>(token_num), src.numel(), dst.numel()});
            optimizedCopyAsync(src, dst, copy_num * sizeof(int32_t));
        };
        copy_i32_prefix(inputs.bert_embedding_inputs.combo_position_ids,
                        py_model_inputs_.bert_embedding_inputs.combo_position_ids,
                        token_num);
        copy_i32_prefix(inputs.bert_embedding_inputs.combo_tokens_type_ids,
                        py_model_inputs_.bert_embedding_inputs.combo_tokens_type_ids,
                        token_num);
    }
}

void CudaGraphRunner::prepareAttentionInputs(const PyModelInputs& inputs,
                                             CudaGraphState&      state,
                                             bool                 skip_forward_event_sync) {
    RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs");
    c10::DeviceGuard graph_device_guard(cuda_graph::graphDevice(device_index_));

    // AsyncRunner calls need this cross-stream sync; inline forward() calls are
    // already ordered on the same stream and can skip the CPU-blocking wait.
    if (!skip_forward_event_sync) {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(wait_forward_event)");
        forward_event_.synchronize();
    }
    prepared_attention_inputs_.store(true, std::memory_order_release);

    const size_t graph_idx               = is_prefill_cuda_graph_mode_ ?
                                               state.current_real_graph_seq_len :
                                               (state.decode_graph_key > 0 ? state.decode_graph_key : state.current_real_graph_bs);
    auto&     py_model_inputs_        = graph_instances_[graph_idx].mem_hold_.py_model_inputs_;
    auto      attn_pyobj              = graph_instances_[graph_idx].mem_hold_.attn_pyobj_;
    const int captured_batch_capacity = py_model_inputs_.attention_inputs.input_lengths.defined() ?
                                            static_cast<int>(py_model_inputs_.attention_inputs.input_lengths.size(0)) :
                                            static_cast<int>(max_bs_);
    RTP_LLM_CHECK_WITH_INFO(state.current_batch_size <= captured_batch_capacity,
                            "cuda graph replay batch size %d exceeds captured capacity %d for graph %zu",
                            state.current_batch_size,
                            captured_batch_capacity,
                            graph_idx);

    // Per-launch capacity contract: see fuse_copy_util.h sizing rationale.
    // Worst case here is ~8 contiguous + (1 + group_count) strided copies,
    // batched into one launch each. If new copies are added below — or if the
    // hybrid KV-cache group_count grows materially — re-check MAX_FUSED_*_COPIES.
    FusedD2DCopyParams     d2d_copies;
    FusedStridedCopyParams strided_d2d_copies;

    const size_t hybrid_cache_group = hybridCacheGroup(inputs, py_model_inputs_);
    const bool   has_hybrid_cache   = hybrid_cache_group > 0;

    // Clear stale device ranges before strided D2D copies. All device-side fills
    // are fused into one kernel to avoid a train of tiny aten::fill_ launches.
#if USING_CUDA
    const bool defer_mtp_fill = mtpFusionEnabled()
                                && (inputs.attention_inputs.is_target_verify
                                    || inputs.attention_inputs.is_draft_extend);
    CudaGraphPrepareFillParams fill_params;
    {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(fused_fill)");
        addCudaGraphPrepareFillRegion(fill_params,
                                      py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device,
                                      0,
                                      py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device.numel(),
                                      0);
        addCudaGraphPrepareFillRegion(fill_params,
                                      py_model_inputs_.attention_inputs.kv_cache_block_id_device,
                                      0,
                                      py_model_inputs_.attention_inputs.kv_cache_block_id_device.numel(),
                                      0);
        if (has_hybrid_cache) {
            for (size_t g = 0; g < hybrid_cache_group; ++g) {
                addCudaGraphPrepareFillRegion(
                    fill_params,
                    py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device_by_group[g],
                    0,
                    py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device_by_group[g].numel(),
                    0);
            }
        }
        if (is_prefill_cuda_graph_mode_) {
            if (state.current_batch_size < captured_batch_capacity) {
                addCudaGraphPrepareFillRegion(fill_params,
                                              py_model_inputs_.attention_inputs.prefix_lengths,
                                              state.current_batch_size,
                                              captured_batch_capacity,
                                              0);
                addCudaGraphPrepareFillRegion(fill_params,
                                              py_model_inputs_.attention_inputs.input_lengths,
                                              state.current_batch_size,
                                              captured_batch_capacity,
                                              0);
            }
            const int last_valid = state.current_seq_len;
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.cu_seqlens,
                                          state.current_batch_size + 1,
                                          captured_batch_capacity + 1,
                                          last_valid);
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.cu_kv_seqlens,
                                          state.current_batch_size + 1,
                                          captured_batch_capacity + 1,
                                          last_valid);
        } else if (state.current_batch_size < captured_batch_capacity) {
            const int last_valid =
                state.seq_len_sum > 0 ? state.seq_len_sum : state.current_batch_size * num_tokens_per_bs_;
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.input_lengths,
                                          state.current_batch_size,
                                          captured_batch_capacity,
                                          0);
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.prefix_lengths,
                                          state.current_batch_size,
                                          captured_batch_capacity,
                                          0);
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.sequence_lengths,
                                          state.current_batch_size,
                                          captured_batch_capacity,
                                          0);
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.sequence_lengths_plus_1_d,
                                          state.current_batch_size,
                                          captured_batch_capacity,
                                          0);
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.cu_seqlens,
                                          state.current_batch_size + 1,
                                          captured_batch_capacity + 1,
                                          last_valid);
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.decode_cu_seqlens_d,
                                          state.current_batch_size + 1,
                                          captured_batch_capacity + 1,
                                          last_valid);
        }
        if (state.current_batch_size < captured_batch_capacity) {
            addCudaGraphPrepareFillRegion(fill_params,
                                          py_model_inputs_.attention_inputs.mtp_indexer_seed_rows,
                                          state.current_batch_size,
                                          captured_batch_capacity,
                                          0);
        }
        if (!defer_mtp_fill)
            invokeCudaGraphPrepareFill(fill_params, cuda_graph::graphGetCurrentStream().stream());
    }
#else
    py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device.fill_(0);
#endif

    // Sparse MLA consumes physical page IDs, while dense MHA kernels consume
    // kernel-granularity block IDs. Mirror both tables into the capture buffers.

    // input_ids / input_hiddens are handled by prepareInputData. They MUST NOT be touched here
    // because the async-prepare path (PyWrappedModel::prepareAttentionInputs) calls this with
    // undefined empty tensors for those slots, which would crash on element_size().

    addD2DCopy(d2d_copies,
               inputs.attention_inputs.cu_seqlens,
               py_model_inputs_.attention_inputs.cu_seqlens,
               (state.current_batch_size + 1) * sizeof(int));
    addD2DCopy(d2d_copies,
               inputs.attention_inputs.cu_kv_seqlens,
               py_model_inputs_.attention_inputs.cu_kv_seqlens,
               (state.current_batch_size + 1) * sizeof(int));
    addD2DCopy(d2d_copies,
               inputs.attention_inputs.input_lengths_device.defined() ? inputs.attention_inputs.input_lengths_device :
                                                                        inputs.attention_inputs.input_lengths,
               py_model_inputs_.attention_inputs.input_lengths,
               state.current_batch_size * sizeof(int));
    addD2DCopy(d2d_copies,
               inputs.attention_inputs.mtp_indexer_seed_rows,
               py_model_inputs_.attention_inputs.mtp_indexer_seed_rows,
               state.current_batch_size * sizeof(int));
    addD2DCopy(d2d_copies,
               inputs.attention_inputs.prefix_lengths_device.defined() ? inputs.attention_inputs.prefix_lengths_device :
                                                                         inputs.attention_inputs.prefix_lengths,
               py_model_inputs_.attention_inputs.prefix_lengths,
               state.current_batch_size * sizeof(int));
    // Strided 2D D2D copy for flat kv_cache_block_id
    addStridedD2DCopy(strided_d2d_copies,
                      d2d_copies,
                      inputs.attention_inputs.kv_cache_kernel_block_id_device,
                      py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device);
    addStridedD2DCopy(strided_d2d_copies,
                      d2d_copies,
                      inputs.attention_inputs.kv_cache_block_id_device,
                      py_model_inputs_.attention_inputs.kv_cache_block_id_device);

    if (!is_prefill_cuda_graph_mode_) {
        // D2D copies — collected for single batched kernel launch
        addD2DCopy(d2d_copies,
                   inputs.attention_inputs.sequence_lengths_plus_1_d,
                   py_model_inputs_.attention_inputs.sequence_lengths_plus_1_d,
                   state.current_batch_size * sizeof(int));
        addD2DCopy(d2d_copies,
                   inputs.attention_inputs.decode_cu_seqlens_d,
                   py_model_inputs_.attention_inputs.decode_cu_seqlens_d,
                   (state.current_batch_size + 1) * sizeof(int));
    } else {
        // D2D copy
        if (inputs.bert_embedding_inputs.position_encoding.numel() > 0) {
            addD2DCopy(d2d_copies,
                       inputs.bert_embedding_inputs.combo_position_ids,
                       py_model_inputs_.bert_embedding_inputs.combo_position_ids,
                       state.current_seq_len * sizeof(int));
            addD2DCopy(d2d_copies,
                       inputs.bert_embedding_inputs.combo_tokens_type_ids,
                       py_model_inputs_.bert_embedding_inputs.combo_tokens_type_ids,
                       state.current_seq_len * sizeof(int));
        }
    }

    // Hybrid cache only needs to D2D-mirror live group tables; the captured
    // device-side fill already zeroed group buffers.
    if (has_hybrid_cache) {
        for (size_t g = 0; g < hybrid_cache_group; ++g) {
            addStridedD2DCopy(strided_d2d_copies,
                              d2d_copies,
                              inputs.attention_inputs.kv_cache_kernel_block_id_device_by_group[g],
                              py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device_by_group[g]);
        }
    }

    // Launch ALL D2D copies (contiguous + strided) in two fused kernels
    {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(fused_d2d_copy)");
#if USING_CUDA
        if (defer_mtp_fill) {
            if (tryInvokeMtpGraphCopyFill(d2d_copies, fill_params, cuda_graph::graphGetCurrentStream().stream())) {
                d2d_copies.clear();
            } else {
                invokeCudaGraphPrepareFill(fill_params, cuda_graph::graphGetCurrentStream().stream());
            }
        }
#endif
        launchFusedD2DCopies(d2d_copies, strided_d2d_copies);
    }

    // NOTE: we do H2H after D2D copies to let GPU finish the D2D copies as soon as possible,
    // so that the GPU can start the kernel launch as soon as possible.

    {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareAttentionInputs(host_mirror_copy)");
        optimizedCopyAsync(inputs.attention_inputs.cu_seqlens_host,
                           py_model_inputs_.attention_inputs.cu_seqlens_host,
                           (state.current_batch_size + 1) * sizeof(int));

        // Common H2H strided copies for kv_cache block tables (both decode & prefill)
        copyStridedHost(inputs.attention_inputs.kv_cache_kernel_block_id_host,
                        py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_host);
        copyStridedHost(inputs.attention_inputs.kv_cache_block_id_host,
                        py_model_inputs_.attention_inputs.kv_cache_block_id_host);
        if (!is_prefill_cuda_graph_mode_ && state.current_batch_size < captured_batch_capacity) {
            zeroHostInt32Rows(py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_host,
                              state.current_batch_size,
                              captured_batch_capacity);
            zeroHostInt32Rows(py_model_inputs_.attention_inputs.kv_cache_block_id_host,
                              state.current_batch_size,
                              captured_batch_capacity);
        }

        optimizedCopyAsync(inputs.attention_inputs.kv_cache_layer_to_group,
                           py_model_inputs_.attention_inputs.kv_cache_layer_to_group,
                           inputs.attention_inputs.kv_cache_layer_to_group.numel() * sizeof(int32_t));

        if (!is_prefill_cuda_graph_mode_) {
            optimizedCopyAsync(inputs.attention_inputs.sequence_lengths,
                               py_model_inputs_.attention_inputs.sequence_lengths,
                               state.current_batch_size * sizeof(int));
        } else {
            optimizedCopyAsync(inputs.attention_inputs.padding_offset,
                               py_model_inputs_.attention_inputs.padding_offset,
                               state.current_seq_len * sizeof(int));

            if (py_model_inputs_.attention_inputs.prefill_cuda_graph_copy_params) {
                auto* batch_size_ptr = py_model_inputs_.attention_inputs.prefill_cuda_graph_copy_params
                                           ->cuda_graph_prefill_batch_size.data_ptr<int>();
                *batch_size_ptr = state.current_batch_size;
            }
        }

        // Hybrid cache no longer has per-group host mirrors; singular host
        // block id remains group 0 for legacy CPU consumers.

        // Reset unused host-side batch portions to prevent stale data (prefill only).
        // prefix_lengths/input_lengths are CUDA tensors and are reset by the fused
        // prepare-fill kernel above.
        if (is_prefill_cuda_graph_mode_) {
            int last_valid = state.current_seq_len;
            fillHostInt32(py_model_inputs_.attention_inputs.cu_seqlens_host,
                          state.current_batch_size + 1,
                          captured_batch_capacity + 1,
                          last_valid);
        } else if (state.current_batch_size < captured_batch_capacity) {
            const int last_valid =
                state.seq_len_sum > 0 ? state.seq_len_sum : state.current_batch_size * num_tokens_per_bs_;
            fillHostInt32(py_model_inputs_.attention_inputs.cu_seqlens_host,
                          state.current_batch_size + 1,
                          captured_batch_capacity + 1,
                          last_valid);
        }
    }

    if (dspark_capacity_query_width_ > 0 && state.current_batch_size < captured_batch_capacity) {
        const int64_t dummy_tokens = py_model_inputs_.input_ids.numel() - state.seq_len_sum;
        RTP_LLM_CHECK_WITH_INFO(dummy_tokens >= 0, "DSpark graph capacity is smaller than live rows");
        auto lengths = torch::empty({captured_batch_capacity - state.current_batch_size}, options_cpu_int32_);
        auto offsets = torch::empty({captured_batch_capacity - state.current_batch_size}, options_cpu_int32_);
        int  offset  = state.seq_len_sum;
        for (int row = state.current_batch_size; row < captured_batch_capacity; ++row) {
            const int count =
                dsparkDummyQueryLength(0, dummy_tokens, row - state.current_batch_size, num_tokens_per_bs_);
            lengths.data_ptr<int32_t>()[row - state.current_batch_size] = count;
            offset += count;
            offsets.data_ptr<int32_t>()[row - state.current_batch_size] = offset;
        }
        RTP_LLM_CHECK_WITH_INFO(offset == py_model_inputs_.input_ids.numel(),
                                "DSpark dummy rows do not fill graph capacity");
        auto& attn = py_model_inputs_.attention_inputs;
        attn.input_lengths.slice(0, state.current_batch_size).copy_(lengths);
        attn.cu_seqlens.slice(0, state.current_batch_size + 1).copy_(offsets);
        attn.cu_seqlens_host.slice(0, state.current_batch_size + 1).copy_(offsets);
        attn.decode_cu_seqlens_d.slice(0, state.current_batch_size + 1).copy_(offsets);
        // Prefix-free dummy requests own only reserved page 0. Keep cumulative
        // KV and query totals aligned without reading live device lengths.
        const auto dummy_offsets = offsets.to(attn.cu_kv_seqlens.device()) - state.seq_len_sum;
        const auto live_kv       = attn.cu_kv_seqlens.select(0, state.current_batch_size).clone();
        attn.cu_kv_seqlens.slice(0, state.current_batch_size + 1).copy_(dummy_offsets + live_kv);
        attn.sequence_lengths_plus_1_d.slice(0, state.current_batch_size).copy_(lengths);
    }

    // launch prepare_cuda_graph when attention inputs are ready.
    // GIL is required: this function may be invoked from an AsyncRunner worker thread
    // (MtpExecutor::decodeStep) and from the engine main thread (PyWrappedModel::forward),
    // neither of which holds the GIL on entry. pybind11's attr() and call operator construct
    // a Python args tuple via PyTuple_New, which segfaults without the GIL.
    {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.prepareInputs(prepare_cuda_graph)");
        py::gil_scoped_acquire gil;
        attn_pyobj.attr("prepare_cuda_graph")(py_model_inputs_.attention_inputs);
    }
}

void CudaGraphRunner::updateKVCacheKernelBlockId(const PyModelInputs& inputs, CudaGraphState& state) {
    RTP_LLM_PROFILE_SCOPE("cuda_graph.updateKVCacheKernelBlockId");
    c10::DeviceGuard graph_device_guard(cuda_graph::graphDevice(device_index_));
    const size_t     graph_idx        = is_prefill_cuda_graph_mode_ ?
                                            state.current_real_graph_seq_len :
                                            (state.decode_graph_key > 0 ? state.decode_graph_key : state.current_real_graph_bs);
    auto& py_model_inputs_ = graph_instances_[graph_idx].mem_hold_.py_model_inputs_;
    auto  attn_pyobj       = graph_instances_[graph_idx].mem_hold_.attn_pyobj_;

    // Re-mirror KV block-id device buffers. Dense kernels consume the
    // kernel-granularity table; sparse MLA/indexer consume the physical page
    // table, so both must stay fresh when a caller updates cache metadata after
    // prepareAttentionInputs.
    FusedD2DCopyParams     d2d_copies;
    FusedStridedCopyParams strided_d2d_copies;

    addStridedD2DCopy(strided_d2d_copies,
                      d2d_copies,
                      inputs.attention_inputs.kv_cache_kernel_block_id_device,
                      py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device);
    addStridedD2DCopy(strided_d2d_copies,
                      d2d_copies,
                      inputs.attention_inputs.kv_cache_block_id_device,
                      py_model_inputs_.attention_inputs.kv_cache_block_id_device);

    const size_t hybrid_cache_group = hybridCacheGroup(inputs, py_model_inputs_, /*require_equal=*/false);
    if (hybrid_cache_group > 0) {
        for (size_t g = 0; g < hybrid_cache_group; ++g) {
            addStridedD2DCopy(strided_d2d_copies,
                              d2d_copies,
                              inputs.attention_inputs.kv_cache_kernel_block_id_device_by_group[g],
                              py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device_by_group[g]);
        }
    }

    {
        RTP_LLM_PROFILE_SCOPE("cuda_graph.updateKVCacheKernelBlockId(fused_d2d_copy)");
        launchFusedD2DCopies(d2d_copies, strided_d2d_copies);
    }
}

PyModelOutputs CudaGraphRunner::forward(const PyModelInputs& inputs, CudaGraphState& state) {
    c10::DeviceGuard graph_device_guard(cuda_graph::graphDevice(device_index_));
    PyModelOutputs   outputs;

    // RAII guard: ensure prepared_attention_inputs_ is always reset to false on scope exit,
    // even if forward() throws after async prepareAttentionInputs set it to true.
    struct PreparedFlagGuard {
        std::atomic<bool>& flag;
        ~PreparedFlagGuard() {
            flag.store(false, std::memory_order_release);
        }
    } flag_guard{prepared_attention_inputs_};

    // decode or embedding model only
    RTP_LLM_LOG_DEBUG("Replay Start");

    if (!prepared_attention_inputs_.load(std::memory_order_acquire)) {
        prepareInputs(inputs, state);
    } else {
        prepareInputData(inputs, state);
    }

    if (is_prefill_cuda_graph_mode_) {
        static std::atomic<int> prefill_replay_log_budget{64};
        if (prefill_replay_log_budget.fetch_sub(1, std::memory_order_relaxed) > 0) {
            const auto input_ids_rows = inputs.input_ids.defined() ? inputs.input_ids.size(0) : -1;
            const auto input_hidden_rows =
                inputs.input_hiddens.defined() && inputs.input_hiddens.dim() > 0 ? inputs.input_hiddens.size(0) : -1;
            const auto input_lengths_rows =
                inputs.attention_inputs.input_lengths.defined() ? inputs.attention_inputs.input_lengths.size(0) : -1;
            const auto prefix_lengths_rows =
                inputs.attention_inputs.prefix_lengths.defined() ? inputs.attention_inputs.prefix_lengths.size(0) : -1;
            RTP_LLM_LOG_INFO("[CudaGraphRunner] prefill replay key=%d seq_len=%d batch=%d "
                             "input_ids_rows=%ld input_hidden_rows=%ld input_lengths_rows=%ld "
                             "prefix_lengths_rows=%ld",
                             state.current_real_graph_seq_len,
                             state.current_seq_len,
                             state.current_batch_size,
                             input_ids_rows,
                             input_hidden_rows,
                             input_lengths_rows,
                             prefix_lengths_rows);
        }
        {
            RTP_LLM_PROFILE_SCOPE("cuda_graph.forward(replayPrefill)");
            replayPrefill(state.current_real_graph_seq_len);
            if (debugSyncCudaGraphReplayEnabled()) {
                RTP_LLM_LOG_INFO("[CudaGraphRunner] debug sync after prefill replay key=%d seq_len=%d",
                                 state.current_real_graph_seq_len,
                                 state.current_seq_len);
                cuda_graph::graphDeviceSynchronize();
            }
        }
        outputs.hidden_states =
            graph_instances_[state.current_real_graph_seq_len].mem_hold_.decoder_layer_hidden_states_.slice(
                0, 0, state.current_seq_len);
    } else {
        {
            RTP_LLM_PROFILE_SCOPE("cuda_graph.forward(replayDecode)");
            replayDecode(state.decode_graph_key > 0 ? state.decode_graph_key : state.current_real_graph_bs);
            if (debugSyncCudaGraphReplayEnabled()) {
                RTP_LLM_LOG_INFO("[CudaGraphRunner] debug sync after decode replay key=%d seq_len_sum=%d",
                                 state.current_real_graph_bs,
                                 state.seq_len_sum);
                cuda_graph::graphDeviceSynchronize();
            }
        }
        outputs.hidden_states =
            graph_instances_[state.decode_graph_key > 0 ? state.decode_graph_key : state.current_real_graph_bs]
                .mem_hold_.decoder_layer_hidden_states_.slice(0, 0, state.seq_len_sum);
    }
    const int   output_key  = is_prefill_cuda_graph_mode_ ?
                                  state.current_real_graph_seq_len :
                                  (state.decode_graph_key > 0 ? state.decode_graph_key : state.current_real_graph_bs);
    const int   output_rows = is_prefill_cuda_graph_mode_ ? state.current_seq_len : state.seq_len_sum;
    const auto& hold        = graph_instances_[output_key].mem_hold_;
    if (hold.mtp_target_hidden_states_.defined()) {
        outputs.mtp_target_hidden_states = hold.mtp_target_hidden_states_.slice(0, 0, output_rows);
    }
    if (hold.dspark_confidence_hidden_logits_.defined()) {
        outputs.dspark_confidence_hidden_logits = hold.dspark_confidence_hidden_logits_.slice(0, 0, output_rows);
    }
    // record forward done event
    forward_event_.record(cuda_graph::graphGetCurrentStream());
    RTP_LLM_LOG_DEBUG("Replay End");
    return outputs;
}

bool CudaGraphRunner::tryGetRealGraphPrefillSeqLen(const PyModelInputs& inputs, CudaGraphState& state) {
    state.current_batch_size = inputs.attention_inputs.input_lengths.size(0);
    state.current_seq_len    = inferTotalTokensNoSync(inputs);
    if (state.current_seq_len <= 0) {
        RTP_LLM_CHECK_WITH_INFO(false, "prefill cuda graph: cannot infer total tokens without CPU sync");
        return false;
    }
    if (capture_range_.empty()) {
        RTP_LLM_CHECK_WITH_INFO(false, "prefill cuda graph: capture_range_ is empty, cannot run");
        return false;
    }
    auto it = std::lower_bound(capture_range_.begin(), capture_range_.end(), state.current_seq_len);
    // No captured graph for seq_len >= current (all captures smaller than requested)
    RTP_LLM_CHECK_WITH_INFO(it != capture_range_.end(),
                            "prefill seq_len %d exceeds max captured %d "
                            "(extend prefill_capture_seq_lens or reduce seq_len)",
                            state.current_seq_len,
                            capture_range_.back());
    state.current_real_graph_seq_len = *it;
    return true;
}

std::optional<DSparkCapturedCapacity> CudaGraphRunner::capturedDSparkCapacity(int64_t batch) const {
    if (!dspark_fractional_capacities_.empty()) {
        if (batch <= 0 || static_cast<uint64_t>(batch) >= dspark_fractional_capacities_.size()) {
            return std::nullopt;
        }
        return dspark_fractional_capacities_[batch];
    }
    if (!enable_cuda_graph_ || !is_target_verify_ || !is_packed_target_verify_
        || dspark_capacity_query_width_ <= num_tokens_per_bs_ || num_tokens_per_bs_ <= 0 || batch <= 0
        || batch > std::numeric_limits<int>::max()) {
        return std::nullopt;
    }
    const auto key = std::lower_bound(capture_range_.begin(), capture_range_.end(), batch);
    if (key == capture_range_.end() || graph_instances_.find(*key) == graph_instances_.end()) {
        return std::nullopt;
    }
    const auto& captured = graph_instances_.at(*key).mem_hold_.py_model_inputs_.input_ids;
    if (!captured.defined() || captured.numel() != static_cast<int64_t>(*key) * num_tokens_per_bs_) {
        return std::nullopt;
    }
    return DSparkCapturedCapacity{*key, captured.numel(), num_tokens_per_bs_ - 1};
}

bool CudaGraphRunner::tryGetRealGraphDecodeBatchSize(const PyModelInputs& inputs, CudaGraphState& state) {
    int cuda_graph_bs        = inputs.attention_inputs.input_lengths.size(0);
    state.current_batch_size = cuda_graph_bs;
    RTP_LLM_LOG_DEBUG("canRun judge for batch size: %d", cuda_graph_bs);
    RTP_LLM_CHECK_WITH_INFO(!capture_range_.empty(),
                            "decode cuda graph is enabled but capture_range_ is empty; refusing normal fallback");
    auto it = std::lower_bound(capture_range_.begin(), capture_range_.end(), state.current_batch_size);
    RTP_LLM_CHECK_WITH_INFO(it != capture_range_.end(),
                            "decode cuda graph is enabled but batch size %d exceeds max captured %d; "
                            "extend decode_capture_batch_sizes or reduce batch size",
                            state.current_batch_size,
                            capture_range_.back());
    state.current_real_graph_bs = *it;
    if (!dspark_fractional_capacities_.empty()) {
        if (cuda_graph_bs <= 0 || static_cast<size_t>(cuda_graph_bs) >= dspark_fractional_capacities_.size()) {
            return false;
        }
        state.current_real_graph_bs = dspark_fractional_capacities_[cuda_graph_bs].graph_batch;
        state.graph_token_capacity  = dspark_fractional_capacities_[cuda_graph_bs].token_capacity;
    } else {
        state.graph_token_capacity = static_cast<int64_t>(state.current_real_graph_bs) * num_tokens_per_bs_;
    }
    state.decode_graph_key      = state.current_real_graph_bs;
    RTP_LLM_LOG_DEBUG(
        "batch size used in replay: %d (graph key %d)", state.current_batch_size, state.current_real_graph_bs);

    const bool target_verify_decode = is_target_verify_ || inputs.attention_inputs.is_target_verify;
    if (target_verify_decode) {
        state.seq_len_sum = inferTotalTokensNoSync(inputs);
        if (state.seq_len_sum <= 0) {
            state.seq_len_sum = cuda_graph_bs * num_tokens_per_bs_;
        }
        RTP_LLM_CHECK_WITH_INFO(state.seq_len_sum <= state.graph_token_capacity,
                                "target-verify decode cuda graph token count %d exceeds graph capacity %d "
                                "(batch=%d, graph_batch=%d, num_tokens_per_bs=%d)",
                                state.seq_len_sum,
                                state.current_real_graph_bs * num_tokens_per_bs_,
                                state.current_batch_size,
                                state.current_real_graph_bs,
                                num_tokens_per_bs_);
        if (adaptive_verification_) {
            const int tokens_per_request =
                (state.seq_len_sum + state.current_real_graph_bs - 1) / state.current_real_graph_bs;
            state.decode_graph_key = decodeGraphKey(state.current_real_graph_bs, tokens_per_request);
            RTP_LLM_CHECK_WITH_INFO(graph_instances_.count(state.decode_graph_key) != 0,
                                    "adaptive target graph was not captured: key=%d",
                                    state.decode_graph_key);
        }
    } else if (inputs.attention_inputs.is_prefill) {
        state.seq_len_sum = inferTotalTokensNoSync(inputs);
        RTP_LLM_CHECK_WITH_INFO(
            state.seq_len_sum > 0,
            "decode cuda graph is enabled but cannot infer prefill token count without CPU sync; refusing normal fallback");
    } else {
        state.seq_len_sum = cuda_graph_bs;
    }
    RTP_LLM_LOG_DEBUG("can run cuda graph for decode");
    return true;
}

bool CudaGraphRunner::canRun(const PyModelInputs& inputs, CudaGraphState& state) {
    RTP_LLM_PROFILE_SCOPE("cuda_graph.canRun");
    // Check if this is speculative sampling:
    // 1. prefix_lengths is not empty
    // 2. all values in input_lengths are the same
    // this is for 2.2.1
    if (!enable_cuda_graph_) {
        return false;
    }
    // The fixed target role also serves ordinary prompt prefill. Only the
    // current input flag identifies a decode-time multi-token verify request.
    if (inputs.attention_inputs.is_prefill && !is_prefill_cuda_graph_mode_
        && !inputs.attention_inputs.is_target_verify) {
        return false;
    }

    if (!inputs.attention_inputs.kv_cache_kernel_block_id_device_by_group.empty()) {
        const size_t group = inputs.attention_inputs.kv_cache_kernel_block_id_device_by_group.size();
        RTP_LLM_CHECK_WITH_INFO(kv_cache_group_num_ > 0,
                                "Hybrid kv cache detected (group=%zu) but kv_cache_group_num_ is not set; "
                                "runner was not configured for hybrid cache",
                                group);
        RTP_LLM_CHECK_WITH_INFO(group == static_cast<size_t>(kv_cache_group_num_),
                                "Hybrid kv cache group size mismatch: inputs=%zu, captured=%d",
                                group,
                                kv_cache_group_num_);
    }

    if (is_prefill_cuda_graph_mode_) {
        if (!tryGetRealGraphPrefillSeqLen(inputs, state)) {
            return false;
        }
        // current_real_graph_seq_len is always *it from lower_bound within capture_range_
        RTP_LLM_LOG_DEBUG("prefill cuda graph replay seq_len key %d", state.current_real_graph_seq_len);
    } else {
        if (!tryGetRealGraphDecodeBatchSize(inputs, state)) {
            return false;
        }
    }
    if (inputs.attention_inputs.is_packed_target_verify != is_packed_target_verify_) {
        return false;
    }
    if (dspark_capacity_query_width_ > 0) {
        const auto geometry = capturedDSparkCapacity(state.current_batch_size);
        const auto plan =
            geometry ? makeDSparkCapacityPlan(*geometry, state.current_batch_size, dspark_capacity_query_width_ - 1) :
                       std::nullopt;
        if (!plan || !isDSparkCapacityShape(*plan, state.seq_len_sum)
            || state.current_real_graph_bs != geometry->graph_batch) {
            return false;
        }
    }
    return true;
}

void CudaGraphRunner::initKernelInternalMemory() {
    c10::DeviceGuard graph_device_guard(cuda_graph::graphDevice(device_index_));
    torch::Tensor    cu_seqlens =
        torch::zeros({int(max_bs_ + 1)}, torch::TensorOptions(torch::kInt32).device(torch::kCPU)).pin_memory();
    torch::Tensor cu_kv_seqlens =
        torch::zeros({int(max_bs_ + 1)}, torch::TensorOptions(torch::kInt32).device(torch::kCPU).pinned_memory(true));
    auto input_lengths            = capture_mem_hold_.py_model_inputs_.attention_inputs.input_lengths;
    input_lengths                 = input_lengths.is_cuda() ? input_lengths.cpu() : input_lengths;
    auto       prefix_lengths     = capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths;
    const bool has_prefix_lengths = prefix_lengths.defined() && prefix_lengths.numel() > 0;
    prefix_lengths = has_prefix_lengths && prefix_lengths.is_cuda() ? prefix_lengths.cpu() : prefix_lengths;

    cu_seqlens.slice(0, 1, max_bs_ + 1) = input_lengths.cumsum(0);
    if (has_prefix_lengths) {
        cu_kv_seqlens.slice(0, 1, max_bs_ + 1) = input_lengths.add(prefix_lengths).cumsum(0);
    }
    capture_mem_hold_.py_model_inputs_.attention_inputs.cu_seqlens_host = cu_seqlens;
    capture_mem_hold_.py_model_inputs_.attention_inputs.cu_seqlens      = cu_seqlens.cuda();
    capture_mem_hold_.py_model_inputs_.attention_inputs.cu_kv_seqlens   = cu_kv_seqlens.cuda();
}

int CudaGraphRunner::getCurrentRealGraphBs(const CudaGraphState& state) const {
    return state.current_real_graph_bs;
}

void CudaGraphRunner::initCaptureAttentionInputs(PyModelInputs& inputs, int max_bs, int num_tokens_per_bs) {
    c10::DeviceGuard graph_device_guard(cuda_graph::graphDevice(device_index_));
    inputs.attention_inputs.is_target_verify = is_target_verify_;
    inputs.attention_inputs.is_packed_target_verify = is_packed_target_verify_;
    inputs.attention_inputs.is_draft_extend  = is_draft_extend_;
    inputs.attention_inputs.is_prefill       = is_prefill_cuda_graph_mode_ || num_tokens_per_bs_ > 1;

    // input_ids [tokens_nums] = [batch_size * num_tokens_per_bs]
    inputs.input_ids = torch::zeros({max_num_token_}, options_cuda_int32_);
    // input_lengths [batch_size, int32] (decode only)
    inputs.attention_inputs.input_lengths = torch::full({int(max_bs_)}, num_tokens_per_bs_, options_cuda_int32_);
    inputs.attention_inputs.mtp_indexer_seed_rows = torch::zeros({int(max_bs_)}, options_cuda_int32_);
    // sequence_lengths [batch_size, int32] (decode only) — CUDA buffer; kernels read it on-device.
    inputs.attention_inputs.sequence_lengths =
        torch::full({int(max_bs_)}, max_seq_len_ - num_tokens_per_bs - 1, options_cuda_int32_);

    const int64_t max_kv_blocks =
        static_cast<int64_t>(((max_seq_len_ + seq_size_per_block_ - 1) / seq_size_per_block_) + sp_steps_);
    const int64_t max_blocks = max_kv_blocks * seq_size_per_block_ / kernel_seq_size_per_block_;
    // kv_cache_kernel_block_id_device [batch_size, block_num]
    inputs.attention_inputs.kv_cache_kernel_block_id_device =
        torch::zeros({int(max_bs_), max_blocks}, options_cuda_int32_);

    inputs.attention_inputs.kv_cache_kernel_block_id_host =
        torch::zeros({int(max_bs_), max_blocks}, options_cpu_int32_).pin_memory();

    inputs.attention_inputs.kv_cache_block_id_device = torch::zeros({int(max_bs_), max_kv_blocks}, options_cuda_int32_);
    inputs.attention_inputs.kv_cache_block_id_host =
        torch::zeros({int(max_bs_), max_kv_blocks}, options_cpu_int32_).pin_memory();

    auto layer_num = kv_cache_layer_to_group_.size();
    if (layer_num > 0) {
        auto kv_cache_layer_to_group_capture_ =
            torch::empty({static_cast<int64_t>(layer_num)}, options_cpu_int32_).pin_memory();
        auto* dst = kv_cache_layer_to_group_capture_.data_ptr<int32_t>();
        for (size_t i = 0; i < layer_num; ++i) {
            dst[i] = static_cast<int32_t>(kv_cache_layer_to_group_[i]);
        }

        // [layer_num] int32, pinned host tensor. Keep empty when not provided.
        inputs.attention_inputs.kv_cache_layer_to_group = kv_cache_layer_to_group_capture_;
    }

    // Hybrid cache: per-group device block tables (host counterpart removed).
    inputs.attention_inputs.kv_cache_kernel_block_id_device_by_group.clear();
    if (kv_cache_group_num_ > 1) {
        inputs.attention_inputs.kv_cache_kernel_block_id_device_by_group.reserve(kv_cache_group_num_);
        for (int g = 0; g < kv_cache_group_num_; ++g) {
            inputs.attention_inputs.kv_cache_kernel_block_id_device_by_group.push_back(
                torch::zeros({int(max_bs_), max_blocks}, options_cuda_int32_));
        }
    }

    // prefix_lengths [batch_size, int32] is only meaningful for prefill and target-verify.
    // Plain decode must leave it undefined.
    //
    // Draft prefill must use the same prefix length capturePrefill() will set
    // (max_seq_len_ - num_tokens_per_bs_); the initCapture warmup forward that
    // follows is what creates the attn_pyobj used for output-dtype/probe and
    // primes the Python plan caches.  If we leave prefix=0 here, that warmup
    // sees cu_kv_seqlens.max() == num_tokens_per_bs * batch (tiny), so
    // get_mla_impl() picks the dense fast path while every subsequent capture
    // (which has prefix == max_seq_len - num_tokens_per_bs) picks the sparse
    // path — the warmup wires up the wrong fmha_impl and exercises a kernel
    // that capture never runs (FlashInfer ragged dense BatchPrefill at
    // head_dim=256, seen crashing on Blackwell).
    //
    // Embedding prefill (num_tokens_per_bs == max_seq_len) has no KV cache, so
    // its capture path also uses prefix=0 — keep that.
    if (is_target_verify_) {
        inputs.attention_inputs.prefix_lengths =
            torch::full({int(max_bs_)}, max_seq_len_ - num_tokens_per_bs_, options_cuda_int32_);
    } else if (is_prefill_cuda_graph_mode_) {
        const bool is_draft_prefill = num_tokens_per_bs_ != max_seq_len_ && max_seq_len_ > num_tokens_per_bs_;
        const int  prefix_len       = is_draft_prefill ? (max_seq_len_ - num_tokens_per_bs_) : 0;
        inputs.attention_inputs.prefix_lengths = torch::full({int(max_bs_)}, prefix_len, options_cuda_int32_);
    }
    // padding_offset [max_num_token_, int32] (for attention padding)
    inputs.attention_inputs.padding_offset            = torch::zeros({int(max_seq_len_ * max_bs_)}, options_cpu_int32_);
    inputs.attention_inputs.padding_offset            = inputs.attention_inputs.padding_offset.pin_memory();
    inputs.attention_inputs.dtype                     = model_data_type_;
    inputs.attention_inputs.is_s_padded               = true;
    inputs.attention_inputs.sequence_lengths_plus_1_d = torch::zeros({int(max_bs_)}, options_cuda_int32_);
    inputs.attention_inputs.decode_cu_seqlens_d       = torch::arange(0, max_bs_ + 1, 1, options_cuda_int32_);
    inputs.attention_inputs.input_lengths_device      = inputs.attention_inputs.input_lengths;
    inputs.attention_inputs.prefix_lengths_device     = inputs.attention_inputs.prefix_lengths;
}

void CudaGraphRunner::initCaptureAttentionInputsPost() {
    auto&         inputs                        = capture_mem_hold_.py_model_inputs_;
    torch::Tensor cuda_graph_prefill_batch_size = torch::zeros({1}, options_cpu_int32_).pin_memory();
    // as one batch to capture
    cuda_graph_prefill_batch_size.fill_(1);
    RTP_LLM_CHECK_WITH_INFO(cuda_graph_prefill_batch_size.is_pinned(),
                            "capture_mem_hold_ cuda_graph_prefill_batch_size is not pinned memory");

    // draft model prefill but not embedding model
    if (num_tokens_per_bs_ > 1 && num_tokens_per_bs_ != max_seq_len_) {
        inputs.attention_inputs.prefill_cuda_graph_copy_params =
            PyPrefillCudaGaphCopyParams{cuda_graph_prefill_batch_size, num_tokens_per_bs_, int(max_bs_)};
    } else {
        inputs.attention_inputs.prefill_cuda_graph_copy_params =
            PyPrefillCudaGaphCopyParams{cuda_graph_prefill_batch_size, max_seq_len_, int(max_bs_)};
    }
}

void CudaGraphRunner::setPositionEncoding(torch::Tensor position_encoding) {
    position_encoding_ = position_encoding;
}

void CudaGraphRunner::setTokenTypeEmbedding(torch::Tensor token_type_embedding) {
    token_type_embedding_ = token_type_embedding;
}

void CudaGraphRunner::setInputEmbeddingScalar(float input_embedding_scalar) {
    input_embedding_scalar_ = input_embedding_scalar;
}

void CudaGraphRunner::initCaptureBertEmbeddingInputs(PyModelInputs& inputs, int max_bs, int max_num_token) {
    c10::DeviceGuard graph_device_guard(cuda_graph::graphDevice(device_index_));
    if (!position_encoding_.defined() && !token_type_embedding_.defined()) {
        return;
    }
    auto options_cuda_int32 = options_cuda_int32_;
    // Initialize BertEmbeddingInputs for capture
    // combo_position_ids: empty tensor for capture (will be filled during actual forward)
    inputs.bert_embedding_inputs.combo_position_ids = torch::zeros({max_seq_len_ * max_bs}, options_cuda_int32);

    // position_encoding: from weights
    inputs.bert_embedding_inputs.position_encoding = position_encoding_;

    // combo_tokens_type_ids: empty tensor for capture (will be filled during actual forward)
    inputs.bert_embedding_inputs.combo_tokens_type_ids = torch::zeros({max_seq_len_ * max_bs}, options_cuda_int32);

    // token_type_embedding: from weights
    inputs.bert_embedding_inputs.token_type_embedding = token_type_embedding_;

    // input_embedding_scalar: fixed value
    inputs.bert_embedding_inputs.input_embedding_scalar = input_embedding_scalar_;
}

void CudaGraphRunner::logCudaGraphPoolMemory(const char* phase) {
    c10::DeviceGuard graph_device_guard(cuda_graph::graphDevice(device_index_));
    size_t           free_bytes  = 0;
    size_t           total_bytes = 0;
    cuda_graph::graphMemGetInfo(&free_bytes, &total_bytes);
    const size_t used_bytes        = total_bytes - free_bytes;
    const size_t pytorch_allocated = cuda_graph::graphAllocatedBytes();
    const size_t pytorch_reserved  = cuda_graph::graphReservedBytes();
    const size_t pool_overhead     = pytorch_reserved > pytorch_allocated ? pytorch_reserved - pytorch_allocated : 0;

    RTP_LLM_LOG_INFO("[CudaGraph Memory][%s] cudaMemGetInfo: used=%zu MiB, free=%zu MiB, total=%zu MiB | "
                     "PyTorch: allocated=%zu MiB, reserved=%zu MiB, pool_overhead=%zu MiB",
                     phase,
                     used_bytes / 1024 / 1024,
                     free_bytes / 1024 / 1024,
                     total_bytes / 1024 / 1024,
                     pytorch_allocated / 1024 / 1024,
                     pytorch_reserved / 1024 / 1024,
                     pool_overhead / 1024 / 1024);
}

void CudaGraphRunner::initCapture() {
    // Service startup threads do not inherit Python no_grad. Only force inference
    // capture when one of the GLM5 decode optimizations is enabled; with both
    // switches off, preserve the caller's original baseline grad mode.
    const auto default_on = [](const char* name) {
        const char* value = std::getenv(name);
        return value == nullptr || std::strcmp(value, "1") == 0;
    };
    const bool optimized_capture = default_on("RTP_LLM_GLM5_EH_FUSION")
                                   || default_on("RTP_LLM_GLM5_CMP_MOE_DUAL_STREAM");
    at::AutoGradMode grad_mode(optimized_capture ? false : at::GradMode::is_enabled());
    c10::DeviceGuard graph_device_guard(cuda_graph::graphDevice(device_index_));
    if (enable_cuda_graph_) {
        RTP_LLM_LOG_INFO("CUDA graph capture is enabled");
        shared_graph_pool_ = cuda_graph::graphPoolHandle();
        if (is_prefill_cuda_graph_mode_) {
            RTP_LLM_LOG_INFO("CUDA graph capture for prefill, num_tokens_per_bs_: %d", num_tokens_per_bs_);
        }
        max_num_token_ = max_bs_ * num_tokens_per_bs_;
        if (is_prefill_cuda_graph_mode_) {
            capture_range_ = getPrefillSequenceLengthsToCapture();
        } else {
            capture_range_ = getDecodeBatchSizesToCapture();
        }

        if (!dspark_draft_rows_by_batch_.empty()) {
            RTP_LLM_CHECK_WITH_INFO(is_target_verify_ && is_packed_target_verify_ && dspark_capacity_query_width_ > 0
                                        && !adaptive_verification_,
                                    "fractional DSpark graphs require a fixed packed verification bank");
            dspark_fractional_capacities_ =
                makeDSparkFractionalCapacityTable(capture_range_, dspark_draft_rows_by_batch_);
            max_bs_        = capture_range_.back();
            max_num_token_ = dspark_fractional_capacities_.back().token_capacity;
        }

        PyModelInputs inputs;
        // input_ids [tokens_nums] = [batch_size * num_tokens_per_bs]
        inputs.input_ids = torch::zeros({max_num_token_}, options_cuda_int32_);
        // DSv4 MTP draft consumes the target's pre-hc residual ([T, hc*dim])
        // as input_hiddens; for everyone else hc_mult_ == 1 so this matches
        // the post-reduce hidden size. The output tensor below stays at
        // hidden_size_ (post-reduce) regardless.
        inputs.input_hiddens =
            torch::zeros({max_num_token_, input_hidden_size_ > 0 ? input_hidden_size_ : hidden_size_ * hc_mult_},
                         options_cuda_float_);
        // Setup attention inputs using the extracted function
        initCaptureAttentionInputs(inputs, max_bs_, num_tokens_per_bs_);

        // Setup BertEmbedding inputs using the extracted function
        initCaptureBertEmbeddingInputs(inputs, max_bs_, max_num_token_);

        torch::Tensor output;
        capture_mem_hold_ = CaptureMemoryHold(output, inputs, is_prefill_cuda_graph_mode_);
        initKernelInternalMemory();

        if (is_prefill_cuda_graph_mode_) {
            // Prefill keeps the existing probe because its follow-up check
            // depends on the initialized sparse/dense attention plan.
            auto attn_pyobj = py_attn_pyobj_method_(capture_mem_hold_.py_model_inputs_, true);
            RTP_LLM_LOG_INFO("initCapture forward for output datatype start");
            {
                ScopedCudaGraphForwardFlag cuda_graph_warmup(ScopedCudaGraphForwardFlag::Type::Warmup);
                py_forward_method_(capture_mem_hold_.py_model_inputs_, attn_pyobj);
            }
            RTP_LLM_LOG_INFO("initCapture forward for output datatype end");
        } else {
            // Decode graph instances create their own attention object and run
            // two warmups before capture. The standalone forward returned no
            // data used here, so it only duplicated a full-model execution.
            RTP_LLM_LOG_INFO("initCapture skips standalone output datatype forward for decode");
        }
        output = torch::zeros({max_num_token_, hidden_size_}, options_cuda_float_);
        capture_mem_hold_.setHiddenStates(output);
        initCaptureAttentionInputsPost();
        logCudaGraphPoolMemory("before_capture");

        if (is_prefill_cuda_graph_mode_) {
            RTP_LLM_LOG_INFO("initCapture forward post check start for prefill");
            // cu_kv_seqlens must include prefix so this post-check forward sees the
            // same per-request KV length capturePrefill() will see. Otherwise
            // get_mla_impl() chooses use_fast_path=True (dense) here while every
            // captured graph picks sparse — same kind of mismatch as the warmup
            // (see initCaptureAttentionInputs note). This probe collapses all
            // max_bs_ requests into one request with max_num_token_ input tokens,
            // so its prefix must shrink by max_num_token_, not num_tokens_per_bs_.
            // Keeping the per-request prefix here makes prefix + input exceed
            // max_seq_len_ whenever max_bs_ > 1. Keep prefix=0 path (embedding
            // prefill) unchanged.
            const bool is_draft_prefill_post = num_tokens_per_bs_ != max_seq_len_ && max_seq_len_ > num_tokens_per_bs_;
            const int  post_prefix_len       = is_draft_prefill_post ? (max_seq_len_ - max_num_token_) : 0;
            capture_mem_hold_.py_model_inputs_.attention_inputs.cu_seqlens_host[1] = max_num_token_;
            capture_mem_hold_.py_model_inputs_.attention_inputs.cu_seqlens[1]      = max_num_token_;
            capture_mem_hold_.py_model_inputs_.attention_inputs.cu_kv_seqlens[1]   = max_num_token_ + post_prefix_len;
            capture_mem_hold_.py_model_inputs_.attention_inputs.input_lengths[0]   = max_num_token_;
            if (capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths.defined()
                && capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths.numel() > 0) {
                capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths[0] = post_prefix_len;
            }

            PyModelInputs inputs = capture_mem_hold_.py_model_inputs_;
            inputs.attention_inputs.cu_seqlens_host =
                capture_mem_hold_.py_model_inputs_.attention_inputs.cu_seqlens_host.slice(0, 0, 2);
            inputs.attention_inputs.cu_seqlens =
                capture_mem_hold_.py_model_inputs_.attention_inputs.cu_seqlens.slice(0, 0, 2);
            inputs.attention_inputs.cu_kv_seqlens =
                capture_mem_hold_.py_model_inputs_.attention_inputs.cu_kv_seqlens.slice(0, 0, 2);
            inputs.attention_inputs.input_lengths =
                capture_mem_hold_.py_model_inputs_.attention_inputs.input_lengths.slice(0, 0, 1);
            // ``prefix_lengths`` must mirror the per-request batch size of
            // the sliced post-check forward; downstream (e.g. DSv4 indexer)
            // asserts ``prefix_lengths.numel() == batch_size`` and aborts on
            // the unsliced ``[max_bs_]`` view.
            if (capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths.defined()
                && capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths.numel() > 0) {
                inputs.attention_inputs.prefix_lengths =
                    capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths.slice(0, 0, 1);
            }
            inputs.attention_inputs.input_lengths_device  = inputs.attention_inputs.input_lengths;
            inputs.attention_inputs.prefix_lengths_device = inputs.attention_inputs.prefix_lengths;
            inputs.attention_inputs.kv_cache_kernel_block_id_device =
                capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device.slice(0, 0, 1);
            inputs.attention_inputs.kv_cache_kernel_block_id_host =
                capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_host.slice(0, 0, 1);
            if (capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_block_id_device.defined()
                && capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_block_id_device.numel() > 0) {
                inputs.attention_inputs.kv_cache_block_id_device =
                    capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_block_id_device.slice(0, 0, 1);
            }
            if (capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_block_id_host.defined()
                && capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_block_id_host.numel() > 0) {
                inputs.attention_inputs.kv_cache_block_id_host =
                    capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_block_id_host.slice(0, 0, 1);
            }
            try {
                ScopedCudaGraphForwardFlag cuda_graph_warmup(ScopedCudaGraphForwardFlag::Type::Warmup);
                py_forward_method_(inputs);
            } catch (const py::error_already_set& e) {
                RTP_LLM_LOG_ERROR("initCapture prefill post-check forward failed: %s", e.what());
                throw;
            }
            RTP_LLM_LOG_INFO("initCapture forward post check end for prefill");
            capturePrefill();
        } else {
            captureDecode();
        }
        logCudaGraphPoolMemory("after_capture");
    } else {
        initKernelInternalMemory();
        RTP_LLM_LOG_INFO("CUDA graph capture is not enabled, skipping initialization");
    }
}

void CudaGraphRunner::replayGraph(int key) {
    c10::DeviceGuard graph_device_guard(cuda_graph::graphDevice(device_index_));
    graph_instances_[key].graph_.replay();
}

void CudaGraphRunner::captureOneGraphInstance(int key, const char* key_type, bool needs_distributed_warmup) {
    c10::DeviceGuard graph_device_guard(cuda_graph::graphDevice(device_index_));
    auto             inputs = graph_instances_[key].mem_hold_.py_model_inputs_;

    size_t pre_capture_reserved = cuda_graph::graphReservedBytes();

    // WarmUp twice (params already prepared in attn impl __init__/create_params when instance was created)
    RTP_LLM_LOG_INFO("WarmUp for %s %d start.", key_type, key);
    auto attn_pyobj = graph_instances_[key].mem_hold_.attn_pyobj_;
    try {
        if (needs_distributed_warmup) {
            RTP_LLM_LOG_INFO("Distributed WarmUp for %s %d start.", key_type, key);
            ScopedCudaGraphForwardFlag cuda_graph_warmup(ScopedCudaGraphForwardFlag::Type::Warmup);
            py_forward_method_(inputs, attn_pyobj);
            RTP_LLM_LOG_INFO("Distributed WarmUp for %s %d successfully.", key_type, key);
        } else {
            ScopedCudaGraphForwardFlag cuda_graph_capture_forward(ScopedCudaGraphForwardFlag::Type::Capture);
            py_forward_method_(inputs, attn_pyobj);
        }
        {
            ScopedCudaGraphForwardFlag cuda_graph_capture_forward(ScopedCudaGraphForwardFlag::Type::Capture);
            auto                       warmup_outputs = py_forward_method_(inputs, attn_pyobj).cast<PyModelOutputs>();
            auto&                      hold           = graph_instances_[key].mem_hold_;
            if (warmup_outputs.mtp_target_hidden_states.defined()) {
                hold.setMtpTargetHiddenStates(torch::empty_like(warmup_outputs.mtp_target_hidden_states));
            }
            if (warmup_outputs.dspark_confidence_hidden_logits.defined()) {
                hold.setDSparkConfidenceHiddenLogits(torch::empty_like(warmup_outputs.dspark_confidence_hidden_logits));
            }
        }
    } catch (const py::error_already_set& e) {
        RTP_LLM_LOG_ERROR("WarmUp forward failed for %s %d: %s", key_type, key, e.what());
        throw;
    }
    RTP_LLM_LOG_INFO("WarmUp for %s %d successfully.", key_type, key);

    {
        // sync before capture
        cuda_graph::graphDeviceSynchronize();
        // Captured allocations use a private graph pool and cannot reuse free blocks
        // retained by the default caching allocator. Release those inactive blocks
        // after warmup so memory-constrained captures do not OOM despite having a
        // large reserved-but-unallocated default pool.
        cuda_graph::graphEmptyCache();

        CudaGraphStreamLife stream_life(capture_stream_);
        auto&               graph               = graph_instances_[key].graph_;
        std::string         output_dot_filename = "";
        if (enable_cuda_graph_debug_mode_) {
            graph.enable_debug_mode();
            std::string key_type_str = std::string(key_type);
            std::replace(key_type_str.begin(), key_type_str.end(), ' ', '_');
            output_dot_filename = "cuda_graph_tokens" + std::to_string(num_tokens_per_bs_) + "_" + key_type_str + "_"
                                  + std::to_string(key) + "_visualization.dot";
            RTP_LLM_LOG_INFO("CUDA Graph debug mode enabled, output file: %s", output_dot_filename.c_str());
        }
        RTP_LLM_LOG_INFO("Capture for %s %d begin.", key_type, key);
        PyModelOutputs outputs;
        {
            cuda_graph::graphCaptureBegin(graph, shared_graph_pool_);
            CudaGraphCaptureGuard capture_guard;
            try {
                ScopedCudaGraphForwardFlag cuda_graph_capture_forward(ScopedCudaGraphForwardFlag::Type::Capture);
                auto                       py_outputs_obj = py_forward_method_(inputs, attn_pyobj);
                outputs                                   = py_outputs_obj.cast<PyModelOutputs>();
            } catch (const py::error_already_set& e) {
                RTP_LLM_LOG_ERROR("Capture forward failed for %s %d: %s", key_type, key, e.what());
                try {
                    graph.capture_end();
                } catch (...) {
                    RTP_LLM_LOG_WARNING("capture_end() also failed for %s %d during cleanup", key_type, key);
                }
                throw;
            }
            auto& hold = graph_instances_[key].mem_hold_;
            hold.decoder_layer_hidden_states_.copy_(outputs.hidden_states);
            const auto copy_output = [](torch::Tensor& dst, const torch::Tensor& src) {
                RTP_LLM_CHECK_WITH_INFO(dst.defined() == src.defined(), "DSpark graph output presence changed");
                if (src.defined()) {
                    RTP_LLM_CHECK_WITH_INFO(dst.sizes() == src.sizes() && dst.dtype() == src.dtype(),
                                            "DSpark graph output shape or dtype changed");
                    dst.copy_(src);
                }
            };
            copy_output(hold.mtp_target_hidden_states_, outputs.mtp_target_hidden_states);
            copy_output(hold.dspark_confidence_hidden_logits_, outputs.dspark_confidence_hidden_logits);
            graph.capture_end();
        }

        if (enable_cuda_graph_debug_mode_) {
            RTP_LLM_LOG_INFO("Calling debug_dump to generate: %s", output_dot_filename.c_str());
            graph.debug_dump(output_dot_filename.c_str());
            RTP_LLM_LOG_INFO("debug_dump completed for: %s", output_dot_filename.c_str());
        }

        size_t post_capture_reserved = cuda_graph::graphReservedBytes();
        size_t graph_pool_delta =
            post_capture_reserved > pre_capture_reserved ? post_capture_reserved - pre_capture_reserved : 0;
        RTP_LLM_LOG_INFO("[CudaGraph Memory] captured %s %d: pool_delta=%zu MiB, total_reserved=%zu MiB",
                         key_type,
                         key,
                         graph_pool_delta / 1024 / 1024,
                         post_capture_reserved / 1024 / 1024);
    }
}

void CudaGraphRunner::replayAndSyncCheck(int key, const char* key_type) {
    c10::DeviceGuard graph_device_guard(cuda_graph::graphDevice(device_index_));
    RTP_LLM_LOG_INFO("replay start check for %s %d", key_type, key);
    replayGraph(key);
    cuda_graph::graphDeviceSynchronize();
    RTP_LLM_LOG_INFO("replay end check for %s %d", key_type, key);
}

void CudaGraphRunner::prepareCaptureInputs(PyModelInputs& inputs, int batch_size, int seq_len_or_tokens) {
    c10::DeviceGuard graph_device_guard(cuda_graph::graphDevice(device_index_));
    // Common slice operations for input_ids and padding_offset
    inputs.attention_inputs.is_prefill       = is_prefill_cuda_graph_mode_ || num_tokens_per_bs_ > 1;
    inputs.attention_inputs.is_target_verify = is_target_verify_;
    inputs.attention_inputs.is_packed_target_verify = is_packed_target_verify_;
    inputs.attention_inputs.is_draft_extend  = is_draft_extend_;
    // Draft prefill cudagraph has two shapes:
    // * DSv4 MTP (hc_mult_ > 1) consumes pre-HC hidden as [B*q_len, hc*dim]
    //   and routes through decode-style hidden preparation, so capture keeps
    //   full capacity.
    // * GLM5 GenericMoeMTP (hc_mult_ == 1) is flat token prefill; FlashInfer
    //   ragged prefill requires q.shape[0] == qo_indptr[-1] == seq_len.
    // Embedding prefill (num_tokens_per_bs_ == max_seq_len_) also slices to
    // seq_len because it goes through forward_prefill.
    const bool draft_prefill_graph_mode    = is_prefill_cuda_graph_mode_ && num_tokens_per_bs_ != max_seq_len_;
    const bool draft_prefill_full_capacity = draft_prefill_graph_mode && hc_mult_ > 1;
    const int  token_slice_len = draft_prefill_full_capacity ? max_bs_ * num_tokens_per_bs_ : seq_len_or_tokens;
    inputs.input_ids           = capture_mem_hold_.py_model_inputs_.input_ids.slice(0, 0, token_slice_len);
    inputs.input_hiddens       = capture_mem_hold_.py_model_inputs_.input_hiddens.slice(0, 0, token_slice_len);
    inputs.attention_inputs.input_lengths =
        capture_mem_hold_.py_model_inputs_.attention_inputs.input_lengths.slice(0, 0, batch_size);
    inputs.attention_inputs.mtp_indexer_seed_rows =
        capture_mem_hold_.py_model_inputs_.attention_inputs.mtp_indexer_seed_rows.slice(0, 0, batch_size);
    inputs.attention_inputs.padding_offset =
        capture_mem_hold_.py_model_inputs_.attention_inputs.padding_offset.slice(0, 0, seq_len_or_tokens);

    // Common slice operations for attention inputs
    if (capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths.defined()
        && capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths.numel() > 0) {
        inputs.attention_inputs.prefix_lengths =
            capture_mem_hold_.py_model_inputs_.attention_inputs.prefix_lengths.slice(0, 0, batch_size);
    }
    inputs.attention_inputs.sequence_lengths =
        capture_mem_hold_.py_model_inputs_.attention_inputs.sequence_lengths.slice(0, 0, batch_size);

    inputs.attention_inputs.kv_cache_kernel_block_id_device =
        capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_device.slice(0, 0, batch_size);
    inputs.attention_inputs.kv_cache_kernel_block_id_host =
        capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_kernel_block_id_host.slice(0, 0, batch_size);
    inputs.attention_inputs.kv_cache_block_id_device =
        capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_block_id_device.defined() ?
            capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_block_id_device.slice(0, 0, batch_size) :
            torch::Tensor();
    inputs.attention_inputs.kv_cache_block_id_host =
        capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_block_id_host.defined() ?
            capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_block_id_host.slice(0, 0, batch_size) :
            torch::Tensor();
    inputs.attention_inputs.cu_seqlens_host =
        capture_mem_hold_.py_model_inputs_.attention_inputs.cu_seqlens_host.slice(0, 0, batch_size + 1);
    inputs.attention_inputs.cu_seqlens =
        capture_mem_hold_.py_model_inputs_.attention_inputs.cu_seqlens.slice(0, 0, batch_size + 1);
    inputs.attention_inputs.cu_kv_seqlens =
        capture_mem_hold_.py_model_inputs_.attention_inputs.cu_kv_seqlens.slice(0, 0, batch_size + 1);
    inputs.attention_inputs.decode_cu_seqlens_d =
        capture_mem_hold_.py_model_inputs_.attention_inputs.decode_cu_seqlens_d.slice(0, 0, batch_size + 1);
    inputs.attention_inputs.sequence_lengths_plus_1_d =
        capture_mem_hold_.py_model_inputs_.attention_inputs.sequence_lengths_plus_1_d.slice(0, 0, batch_size);

    const auto& cap_attn = capture_mem_hold_.py_model_inputs_.attention_inputs;
    inputs.attention_inputs.kv_cache_kernel_block_id_device_by_group.clear();
    if (!cap_attn.kv_cache_kernel_block_id_device_by_group.empty()) {
        const size_t group = cap_attn.kv_cache_kernel_block_id_device_by_group.size();
        inputs.attention_inputs.kv_cache_kernel_block_id_device_by_group.reserve(group);
        for (size_t g = 0; g < group; ++g) {
            inputs.attention_inputs.kv_cache_kernel_block_id_device_by_group.push_back(
                cap_attn.kv_cache_kernel_block_id_device_by_group[g].slice(0, 0, batch_size));
        }
    }

    // Common direct assignments (no slice needed)
    inputs.attention_inputs.dtype = capture_mem_hold_.py_model_inputs_.attention_inputs.dtype;
    inputs.attention_inputs.kv_cache_layer_to_group =
        capture_mem_hold_.py_model_inputs_.attention_inputs.kv_cache_layer_to_group;
    inputs.bert_embedding_inputs        = capture_mem_hold_.py_model_inputs_.bert_embedding_inputs;
    inputs.attention_inputs.is_s_padded = true;
    inputs.attention_inputs.input_lengths_device  = inputs.attention_inputs.input_lengths;
    inputs.attention_inputs.prefix_lengths_device = inputs.attention_inputs.prefix_lengths;
    if (!dspark_fractional_capacities_.empty()) {
        auto lengths = torch::empty({batch_size}, options_cpu_int32_);
        auto prefix  = torch::full({batch_size}, max_seq_len_ - num_tokens_per_bs_, options_cpu_int32_);
        auto q       = torch::zeros({batch_size + 1}, options_cpu_int32_);
        auto kv      = torch::zeros({batch_size + 1}, options_cpu_int32_);
        for (int b = 1; b <= batch_size; ++b) {
            lengths.data_ptr<int32_t>()[b - 1] =
                dspark_draft_rows_by_batch_[b] - dspark_draft_rows_by_batch_[b - 1] + 1;
            q.data_ptr<int32_t>()[b]  = b + dspark_draft_rows_by_batch_[b];
            kv.data_ptr<int32_t>()[b] = q.data_ptr<int32_t>()[b] + b * (max_seq_len_ - num_tokens_per_bs_);
        }
        RTP_LLM_CHECK_WITH_INFO(q.data_ptr<int32_t>()[batch_size] == seq_len_or_tokens,
                                "fractional DSpark capture token count differs from frozen budget");
        inputs.attention_inputs.input_lengths.copy_(lengths);
        inputs.attention_inputs.prefix_lengths.copy_(prefix);
        inputs.attention_inputs.cu_seqlens_host.copy_(q);
        inputs.attention_inputs.cu_seqlens.copy_(q);
        inputs.attention_inputs.cu_kv_seqlens.copy_(kv);
    }
}

CaptureMemoryHold CudaGraphRunner::createCaptureMemoryHold(PyModelInputs& inputs, int tokens_count) {
    // only when prefill or target model score phase, the num_tokens_per_bs_ > 1
    return CaptureMemoryHold(capture_mem_hold_.decoder_layer_hidden_states_.slice(0, 0, tokens_count),
                             inputs,
                             is_prefill_cuda_graph_mode_ || num_tokens_per_bs_ > 1);
}

CudaGraphRunner* CudaGraphRunner::createForPrefill(py::object py_instance, GraphParams params) {
    params.enable_cuda_graph = true;
    if (params.num_tokens_per_bs == 0) {
        params.num_tokens_per_bs = params.max_seq_len;
    }
    CudaGraphRunner* runner = new CudaGraphRunner(params, std::move(py_instance));
    runner->initCapture();
    return runner;
}

CudaGraphRunner* CudaGraphRunner::createForDecode(py::object py_instance, GraphParams params) {
    params.enable_cuda_graph = true;
    if (params.num_tokens_per_bs == 0) {
        params.num_tokens_per_bs = 1;
    }
    CudaGraphRunner* runner = new CudaGraphRunner(params, std::move(py_instance));
    runner->initCapture();
    return runner;
}

}  // namespace rtp_llm
