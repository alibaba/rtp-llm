#include "rtp_llm/cpp/cuda_graph/cuda_graph_runner.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include <limits>

namespace rtp_llm {
void CudaGraphRunner::replayDecode(int bs) {
    replayGraph(static_cast<int64_t>(bs));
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
    for (int i : {1, 8, 16, 24, 32}) {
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
    captureOneGraphInstance(static_cast<int64_t>(bs), "batch size");
}

void CudaGraphRunner::captureDecode() {
    RTP_LLM_LOG_INFO("Capture Decode Start");
    // Pre-initialize all graph instances with keep_graph based on debug mode
    for (int bs : capture_range_) {
        graph_instances_.try_emplace(static_cast<int64_t>(bs), shouldKeepRawCudaGraph());
    }
    int capture_range_size = capture_range_.size();
    for (int i = capture_range_size - 1; i >= 0; i--) {
        int           bs  = capture_range_[i];
        const int64_t key = static_cast<int64_t>(bs);
        PyModelInputs inputs;
        // Prepare common inputs using shared function
        prepareCaptureInputs(inputs, bs, bs * num_tokens_per_bs_);

        // calculate context_total_kv_length
        int max_input_len  = inputs.attention_inputs.input_lengths.max().item<int>();
        int max_prefix_len = 0;
        if (inputs.attention_inputs.prefix_lengths.defined()
            && inputs.attention_inputs.prefix_lengths.numel() > 0) {
            max_prefix_len = inputs.attention_inputs.prefix_lengths.max().item<int>();
        }
        inputs.attention_inputs.context_total_kv_length = bs * (max_input_len + max_prefix_len);
        // capture-specific metadata above was written after prepareCaptureInputs synchronized the tag map.
        refreshTaggedAttentionInputs(inputs);

        graph_instances_[key].mem_hold_ = createCaptureMemoryHold(inputs, bs * num_tokens_per_bs_);
        graph_instances_[key].mem_hold_.attn_pyobj_ =
            prepareFmhaImpl(graph_instances_[key].mem_hold_.py_model_inputs_, true);
        graph_instances_[key].mem_hold_.requires_host_mirrors_ =
            computeRequiresHostMirrors(graph_instances_[key].mem_hold_.attn_pyobj_);
        captureDecodeOneBatchSize(bs);
        cuda_graph::finish_capture_session();
        replayAndSyncCheck(key, "batch size");
        initDirectContinuation(graph_instances_[key].mem_hold_);
        initDirectMultiToken(graph_instances_[key].mem_hold_);
        // Retain graph-owned buffers until the first replay is known complete.
        // A launch/synchronization failure must take the same fail-closed path
        // as a partially captured graph instead of deleting in-flight storage.
        capture_session_may_be_dirty_.store(false, std::memory_order_release);
        RTP_LLM_LOG_INFO("capture success for batch size: %d", bs);
    }
    if (!multi_step_draft_k_steps_.empty() && capture_in_graph_lm_head_) {
        captureMultiStepDraftGraphs(multi_step_draft_k_steps_);
    }
    RTP_LLM_LOG_INFO("Capture Decode End");
}
}  // namespace rtp_llm
