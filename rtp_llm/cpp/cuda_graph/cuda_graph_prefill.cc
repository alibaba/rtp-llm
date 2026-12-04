#include "rtp_llm/cpp/cuda_graph/cuda_graph_runner.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include <optional>

namespace rtp_llm {
void CudaGraphRunner::capturePrefill() {
    RTP_LLM_LOG_INFO("Capture Prefill Start");
    // Pre-initialize all graph instances with keep_graph based on debug/merged-graph mode
    for (int seq_len : capture_range_) {
        graph_instances_.try_emplace(seq_len, shouldKeepRawCudaGraph());
    }
    int capture_range_size = capture_range_.size();
    for (int i = capture_range_size - 1; i >= 0; i--) {
        int seq_len = capture_range_[i];
        RTP_LLM_LOG_INFO("capture range for seq len: %d", seq_len);
        PyModelInputs inputs;
        // for attention, it always run the max_bs, so when we run `forward`, the real batch size is not sure
        // we will transfer a `batch size tensor(int)` for `copy kernel`.
        // Prepare common inputs using shared function
        const int capture_batch_size =
            usesFixedCapacityMtpDraftPrefillCudaGraph() ? seq_len / num_tokens_per_bs_ : static_cast<int>(max_bs_);
        prepareCaptureInputs(inputs, capture_batch_size, seq_len);
        // Generation prefill uses Bmax real slots plus one fixed sentinel slot.
        // Capture the conservative layout [0, ..., 0, Tg] so FMHA/RoPE fix
        // batch size and max_q_len at their profile capacity. All sentinel KV
        // writes alias allocator-reserved block 0; its output is discarded.
        if (isGenerationPrefillCudaGraph()) {
            RTP_LLM_CHECK_WITH_INFO(max_bs_ == static_cast<size_t>(generation_prefill_cuda_graph_max_requests_ + 1),
                                    "generation prefill CUDA graph backend capacity mismatch: max_bs=%zu Bmax=%d",
                                    max_bs_,
                                    generation_prefill_cuda_graph_max_requests_);
            inputs.attention_inputs.input_lengths.zero_();
            inputs.attention_inputs.input_lengths[generation_prefill_cuda_graph_max_requests_] = seq_len;
            inputs.attention_inputs.prefix_lengths.zero_();
            inputs.attention_inputs.cu_seqlens.zero_();
            inputs.attention_inputs.cu_seqlens[max_bs_] = seq_len;
            inputs.attention_inputs.padding_offset.fill_(generation_prefill_cuda_graph_max_requests_ * seq_len);
            inputs.attention_inputs.input_lengths_device.copy_(inputs.attention_inputs.input_lengths, false);
            inputs.attention_inputs.prefix_lengths_device.zero_();
            inputs.attention_inputs.cu_seqlens_device.copy_(inputs.attention_inputs.cu_seqlens, false);
            inputs.attention_inputs.cu_kv_seqlens_device.copy_(inputs.attention_inputs.cu_seqlens, false);

            auto install_dummy_rows = [](PyAttentionInputs& attn_inputs) {
                attn_inputs.kv_cache_kernel_block_id.zero_();
                attn_inputs.kv_cache_kernel_block_id_device.zero_();
            };
            if (inputs.attention_inputs_by_tag.empty()) {
                install_dummy_rows(inputs.attention_inputs);
            } else {
                for (const auto& tag : kv_cache_group_tags_) {
                    install_dummy_rows(inputs.attention_inputs_by_tag.at(tag));
                }
            }
            // Prefill-specific settings, one the first seq is valid, the post ones are all empty
        } else if (isEmbeddingStylePrefillCudaGraph()) {
            // embedding model, without kv cache
            inputs.attention_inputs.prefix_lengths.fill_(0);
            inputs.attention_inputs.prefix_lengths_device.fill_(0);
            // Must set cu_seqlens/cu_kv_seqlens/input_lengths to match actual seq_len,
            // otherwise FlashInfer plans for max_seq_len tokens but q/k/v only have seq_len tokens
            inputs.attention_inputs.input_lengths.fill_(0);
            inputs.attention_inputs.input_lengths[0] = seq_len;
            inputs.attention_inputs.input_lengths_device.copy_(inputs.attention_inputs.input_lengths, false);
            inputs.attention_inputs.cu_seqlens.fill_(seq_len);
            inputs.attention_inputs.cu_seqlens[0] = 0;
            inputs.attention_inputs.cu_seqlens_device.copy_(inputs.attention_inputs.cu_seqlens, false);
            inputs.attention_inputs.cu_kv_seqlens_device.copy_(inputs.attention_inputs.cu_seqlens, false);
        } else {
            // Draft model prefill: distribute seq_len tokens across batches (max num_tokens_per_bs_ each).
            // All max_bs_ batches get the largest legal prefix so
            // prefix_len + q_len never exceeds max_seq_len_.
            int active_bs  = (seq_len + num_tokens_per_bs_ - 1) / num_tokens_per_bs_;
            int prefix_len = max_seq_len_ > num_tokens_per_bs_ ? max_seq_len_ - num_tokens_per_bs_ : 0;

            // All batches get prefix_len to maximize buffer allocation during capture.
            // Active batches get real input tokens, inactive batches get 0 input tokens.
            inputs.attention_inputs.input_lengths.fill_(0);
            inputs.attention_inputs.prefix_lengths.fill_(prefix_len);
            auto& input_lengths = inputs.attention_inputs.input_lengths;
            for (int b = 0; b < active_bs; b++) {
                int tokens       = (b < active_bs - 1) ? num_tokens_per_bs_ : (seq_len - b * num_tokens_per_bs_);
                input_lengths[b] = tokens;
            }

            // Build cu_seqlens and cu_kv_seqlens as cumulative sums
            auto cu_seqlens_host    = inputs.attention_inputs.cu_seqlens;
            auto cu_kv_seqlens_host = inputs.attention_inputs.cu_kv_seqlens_device.cpu();
            auto prefix_lengths     = inputs.attention_inputs.prefix_lengths;

            cu_seqlens_host[0]    = 0;
            cu_kv_seqlens_host[0] = 0;
            for (int b = 0; b < capture_batch_size; b++) {
                cu_seqlens_host[b + 1] = cu_seqlens_host[b].item<int>() + input_lengths[b].item<int>();
                cu_kv_seqlens_host[b + 1] =
                    cu_kv_seqlens_host[b].item<int>() + input_lengths[b].item<int>() + prefix_lengths[b].item<int>();
            }

            inputs.attention_inputs.cu_seqlens_device.copy_(cu_seqlens_host);
            inputs.attention_inputs.cu_kv_seqlens_device.copy_(cu_kv_seqlens_host);
            inputs.attention_inputs.input_lengths_device.copy_(input_lengths);
            inputs.attention_inputs.prefix_lengths_device.copy_(prefix_lengths);
        }

        inputs.attention_inputs.context_total_kv_length = seq_len;
        inputs.attention_inputs.prefill_cuda_graph_copy_params =
            capture_mem_hold_.py_model_inputs_.attention_inputs.prefill_cuda_graph_copy_params;
        if (inputs.attention_inputs.prefill_cuda_graph_copy_params.has_value()) {
            inputs.attention_inputs.prefill_cuda_graph_copy_params->max_batch_size = capture_batch_size;
        }
        if (isGenerationPrefillCudaGraph()) {
            if (inputs.bert_embedding_inputs.combo_position_ids.defined()) {
                inputs.bert_embedding_inputs.combo_position_ids =
                    inputs.bert_embedding_inputs.combo_position_ids.slice(0, 0, seq_len);
            }
            if (inputs.bert_embedding_inputs.combo_tokens_type_ids.defined()) {
                inputs.bert_embedding_inputs.combo_tokens_type_ids =
                    inputs.bert_embedding_inputs.combo_tokens_type_ids.slice(0, 0, seq_len);
            }
        } else if (inputs.bert_embedding_inputs.position_encoding.numel() > 0) {
            inputs.bert_embedding_inputs.combo_position_ids =
                inputs.bert_embedding_inputs.combo_position_ids.slice(0, 0, seq_len);
            inputs.bert_embedding_inputs.combo_tokens_type_ids =
                inputs.bert_embedding_inputs.combo_tokens_type_ids.slice(0, 0, seq_len);
        }
        // Prefill reshapes common metadata after prepareCaptureInputs synchronized the tag map.
        refreshTaggedAttentionInputs(inputs);
        const int output_capacity = isGenerationPrefillCudaGraph() ? seq_len : capture_batch_size * num_tokens_per_bs_;
        graph_instances_[seq_len].mem_hold_ = createCaptureMemoryHold(inputs, output_capacity);
        graph_instances_[seq_len].mem_hold_.attn_pyobj_ =
            prepareFmhaImpl(graph_instances_[seq_len].mem_hold_.py_model_inputs_, true);
        graph_instances_[seq_len].mem_hold_.requires_host_mirrors_ =
            computeRequiresHostMirrors(graph_instances_[seq_len].mem_hold_.attn_pyobj_);
        // Fixed-lane MTP draft prefill keeps its output at fixed graph capacity.
        // Other paths produce the real flattened seq_len and must keep their
        // metadata shapes aligned.
        if (!usesFixedCapacityMtpDraftPrefillCudaGraph()) {
            graph_instances_[seq_len].mem_hold_.decoder_layer_hidden_states_ =
                graph_instances_[seq_len].mem_hold_.decoder_layer_hidden_states_.slice(0, 0, seq_len);
        }
        capturePrefillOneSeqLen(seq_len);
        cuda_graph::finish_capture_session();
        replayAndSyncCheck(seq_len, "seq len");
        initDirectMultiToken(graph_instances_[seq_len].mem_hold_);
        // Generation-prefill capture uses a discarded sentinel sequence whose
        // logical KV pages intentionally alias reserved block 0. For prompts
        // longer than one block, concurrent writes make that dummy output an
        // invalid numerical oracle. Capture/replay exceptions still fail fast;
        // real-request graph numerics and KV writes are covered by GPU tests.
        // A captured graph is not safe to destroy until its first launch has
        // completed. Keep the dirty guard armed across replay/synchronization;
        // the factory will fail closed and retain graph-owned storage if this
        // phase throws. Once the stream is drained, normal cleanup is safe.
        capture_session_may_be_dirty_.store(false, std::memory_order_release);
        RTP_LLM_LOG_INFO("capture success for seq_len: %d", seq_len);
    }
    RTP_LLM_LOG_INFO("Capture Prefill End");
}

std::vector<int> CudaGraphRunner::getPrefillSequenceLengthsToCapture() {
    // MTP draft prefill: use pre-configured tier sequence lengths when explicitly overridden
    // (filtering to valid positive multiples of num_tokens_per_bs_ within [1, max_bs_ * num_tokens_per_bs_]),
    // otherwise capture every multiple 1..max_bs_ of num_tokens_per_bs_.
    // Python CLI --prefill_capture_config defaults to "160:1" ([1..160]) for embedding prefill;
    // ignore that generic unit-step default so MTP draft prefill neither crashes when
    // max_bs_ * num_tokens_per_bs_ < 160 nor captures redundant/unaligned lengths.
    if (isMtpDraftPrefillCudaGraph()) {
        const int max_tokens = static_cast<int>(max_bs_) * num_tokens_per_bs_;
        auto      is_default = [](const std::vector<int>& lens) {
            if (lens.size() != 160) {
                return false;
            }
            for (size_t i = 0; i < lens.size(); ++i) {
                if (lens[i] != static_cast<int>(i + 1)) {
                    return false;
                }
            }
            return true;
        };
        std::vector<int> result;
        if (!prefill_capture_seq_lens_.empty() && !is_default(prefill_capture_seq_lens_)) {
            for (int seq_len : prefill_capture_seq_lens_) {
                if (seq_len > 0 && seq_len <= max_tokens && (seq_len % num_tokens_per_bs_) == 0) {
                    result.push_back(seq_len);
                }
            }
            std::sort(result.begin(), result.end());
            result.erase(std::unique(result.begin(), result.end()), result.end());
        }
        if (result.empty()) {
            for (int i = 1; i <= max_bs_; ++i) {
                result.push_back(i * num_tokens_per_bs_);
            }
        }
        RTP_LLM_LOG_INFO("Draft model prefill: capture %zu seq_lens (max_bs=%zu, tokens_per_bs=%d)",
                         result.size(),
                         max_bs_,
                         num_tokens_per_bs_);
        return result;
    }

    // Embedding model prefill: use Python-provided capture seq_lens
    RTP_LLM_CHECK_WITH_INFO(!prefill_capture_seq_lens_.empty(),
                            "prefill_capture_seq_lens_ must be provided from Python and cannot be empty");

    RTP_LLM_LOG_INFO("Using prefill capture sequence lengths from Python: %zu lengths",
                     prefill_capture_seq_lens_.size());

    // Sort and remove duplicates
    std::vector<int> result = prefill_capture_seq_lens_;
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    if (isGenerationPrefillCudaGraph()) {
        // Generation-prefill buckets describe total token capacity. Do not
        // impose this new limit on legacy embedding/MTP capture configurations.
        RTP_LLM_CHECK_WITH_INFO(result.front() > 0 && result.back() <= max_seq_len_,
                                "generation prefill CUDA graph buckets must be in [1, max_seq_len=%d], "
                                "got min=%d max=%d",
                                max_seq_len_,
                                result.front(),
                                result.back());
    }

    RTP_LLM_LOG_INFO(
        "Total sequence lengths to capture: %zu (min: %d, max: %d)", result.size(), result.front(), result.back());
    return result;
}

void CudaGraphRunner::capturePrefillOneSeqLen(int seq_len) {
    try {
        captureOneGraphInstance(seq_len, "seq len");
    } catch (const std::exception& e) {
        RTP_LLM_LOG_ERROR("Exception in capturePrefillOneSeqLen for seq_len %d: %s", seq_len, e.what());
        throw;
    } catch (...) {
        RTP_LLM_LOG_ERROR("Unknown exception in capturePrefillOneSeqLen for seq_len %d", seq_len);
        throw;
    }
}

void CudaGraphRunner::replayPrefill(int seq_len) {
    replayGraph(seq_len);
}
}  // namespace rtp_llm
