#include "rtp_llm/cpp/cuda_graph/cuda_graph_runner.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include <limits>

namespace rtp_llm {
void CudaGraphRunner::replayDecode(int bs) {
    replayGraph(bs);
}

std::vector<int> CudaGraphRunner::getDecodeBatchSizesToCapture() {
    // Also validate direct C++ callers before allocating or slicing capture buffers.
    RTP_LLM_CHECK_WITH_INFO(max_bs_ > 0 && max_bs_ < std::numeric_limits<int>::max(),
                            "Decode CUDA Graph capacity must be positive and below INT_MAX");
    // If decode_capture_batch_sizes_ is provided from Python, use it directly
    if (!decode_capture_batch_sizes_.empty()) {
        for (int bucket : decode_capture_batch_sizes_) {
            RTP_LLM_CHECK_WITH_INFO(bucket > 0 && static_cast<size_t>(bucket) <= max_bs_,
                                    "DECODE_CAPTURE_CONFIG bucket %d exceeds Decode CUDA Graph capacity %zu "
                                    "or is non-positive",
                                    bucket,
                                    max_bs_);
        }
        RTP_LLM_LOG_INFO("Using decode capture batch sizes from Python: %zu sizes", decode_capture_batch_sizes_.size());
        // Sort in ascending order (from small to large)
        std::sort(decode_capture_batch_sizes_.begin(), decode_capture_batch_sizes_.end());
        decode_capture_batch_sizes_.erase(
            std::unique(decode_capture_batch_sizes_.begin(), decode_capture_batch_sizes_.end()),
            decode_capture_batch_sizes_.end());
        return decode_capture_batch_sizes_;
    }

    // Otherwise, use default logic
    std::vector<int> capture_bs;
    int              max_generate_batch_size = max_bs_;
    RTP_LLM_LOG_INFO("max_generate_batch_size for cuda graph: %d", max_generate_batch_size);
    // Add key batch sizes up to 32
    capture_bs.push_back(1);
    if (uses_glm5_buckets_) {
        for (int i = 2; i < 8 && i <= max_generate_batch_size; ++i) {
            capture_bs.push_back(i);
        }
    }
    for (int i : {8, 16, 24, 32}) {
        if (i <= max_generate_batch_size) {
            capture_bs.push_back(i);
        }
    }
    // Add range from 48 to max_generate_batch_size, stepping by 16
    for (int64_t i = 48; i <= max_generate_batch_size; i += 16) {
        capture_bs.push_back(static_cast<int>(i));
    }
    if (capture_bs[capture_bs.size() - 1] != max_generate_batch_size) {
        capture_bs.push_back(max_generate_batch_size);
    }
    return capture_bs;
}

void CudaGraphRunner::captureDecodeOneBatchSize(int bs) {
    captureOneGraphInstance(bs, "batch size");
}

void CudaGraphRunner::captureDecode() {
    RTP_LLM_LOG_INFO("Capture Decode Start");
    // Pre-initialize all graph instances with keep_graph based on debug mode
    for (int bs : capture_range_) {
        graph_instances_.try_emplace(bs, enable_cuda_graph_debug_mode_);
    }
    int capture_range_size = capture_range_.size();
    for (int i = capture_range_size - 1; i >= 0; i--) {
        int           bs = capture_range_[i];
        PyModelInputs inputs;
        // Prepare common inputs using shared function
        const int rows = dspark_fractional_capacities_.empty() ? bs * num_tokens_per_bs_ :
                                                                 dspark_fractional_capacities_[bs].token_capacity;
        prepareCaptureInputs(inputs, bs, rows);
        if (!dspark_fractional_capacities_.empty()) {
            RTP_LLM_CHECK_WITH_INFO(inputs.input_ids.numel() == rows && inputs.input_hiddens.size(0) == rows
                                        && inputs.attention_inputs.cu_seqlens.data_ptr<int32_t>()[bs] == rows,
                                    "fractional DSpARK capture buffers/lengths must match the frozen catalog");
        }

        // calculate context_total_kv_length
        int max_input_len  = inputs.attention_inputs.input_lengths.max().item<int>();
        int max_prefix_len = 0;
        if (inputs.attention_inputs.prefix_lengths.defined() && inputs.attention_inputs.prefix_lengths.numel() > 0) {
            max_prefix_len = inputs.attention_inputs.prefix_lengths.max().item<int>();
        }
        inputs.attention_inputs.context_total_kv_length =
            dspark_fractional_capacities_.empty() ? bs * (max_input_len + max_prefix_len) : bs * max_prefix_len + rows;
        // capture-specific metadata above was written after prepareCaptureInputs synchronized the tag map.
        refreshTaggedAttentionInputs(inputs);

        auto& graph     = graph_instances_[bs];
        graph.mem_hold_ = createCaptureMemoryHold(inputs, rows);
        graph.mem_hold_.attn_pyobj_ =
            prepareFmhaImpl(graph.mem_hold_.py_model_inputs_,
                            true,
                            is_target_verify_ ? &graph.requires_uniform_verify_lengths : nullptr);
        graph.mem_hold_.skip_host_block_table_mirror_d2h_ =
            shouldSkipHostBlockTableMirrorD2H(graph.mem_hold_.attn_pyobj_);
        captureDecodeOneBatchSize(bs);
        cuda_graph::finish_capture_session();
        replayAndSyncCheck(bs, "batch size");
        // Retain graph-owned buffers until the first replay is known complete.
        // A launch/synchronization failure must take the same fail-closed path
        // as a partially captured graph instead of deleting in-flight storage.
        capture_session_may_be_dirty_.store(false, std::memory_order_release);
        RTP_LLM_LOG_INFO("capture success for batch size: %d", bs);
    }
    RTP_LLM_LOG_INFO("Capture Decode End");
}
}  // namespace rtp_llm
