#include "rtp_llm/cpp/observability/ExecutionRecorder.h"
#include "rtp_llm/cpp/normal_engine/NormalOutputDispatcher.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"
#include <ATen/ThreadLocalState.h>
#include <c10/core/InferenceMode.h>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include "rtp_llm/cpp/utils/TensorDebugUtils.h"
#if USING_CUDA
#include "rtp_llm/models_py/bindings/cuda/ops/StandaloneOps.h"
#endif

namespace rtp_llm {
namespace {

bool asyncDebugEnabled() {
    const char* env = std::getenv("RTP_LLM_ASYNC_DEBUG");
    return env != nullptr && std::string(env) == "1";
}

torch::Tensor rowLogSumExp(const torch::Tensor& logits, bool batch_invariant) {
#if USING_CUDA
    if (batch_invariant && logits.is_cuda()) {
        return cudaRowLogSumExp(logits);
    }
#endif
    (void)batch_invariant;
    return logits.logsumexp(-1, /*keepdim=*/true);
}

torch::Tensor copyToPinnedCpuAsync(const torch::Tensor& tensor, bool& need_sync) {
    if (!tensor.defined() || !tensor.is_cuda()) {
        return tensor;
    }

    auto cpu_tensor = torch::empty(
        tensor.sizes(), torch::TensorOptions().dtype(tensor.scalar_type()).device(torch::kCPU).pinned_memory(true));
    cpu_tensor.copy_(tensor, /*non_blocking=*/true);
    need_sync = true;
    return cpu_tensor;
}

void syncPinnedCpuCopies(bool need_sync) {
    if (!need_sync) {
        return;
    }
    // Keep D2H waiting explicit here instead of hiding it inside Tensor::cpu().
    // The copy launch returns quickly; only this worker thread blocks on its
    // stream while the main engine thread can continue issuing CUDA work.
    cuda_graph::graphGetCurrentStream().synchronize();
}

}  // namespace

NormalOutputDispatcher::NormalOutputDispatcher(std::vector<int64_t> output_vocab_ids,
                                               int                  async_worker_count,
                                               bool                 batch_invariant):
    output_vocab_ids_(std::move(output_vocab_ids)), batch_invariant_(batch_invariant) {
    if (async_worker_count < 0) {
        throw std::invalid_argument("output_dispatcher_worker_count must be non-negative");
    }
    if (async_worker_count > 0) {
        thread_pool_ = std::make_unique<autil::LockFreeThreadPool>(
            async_worker_count, 2 * async_worker_count, nullptr, "OutputDispatcher");
        if (!thread_pool_->start()) {
            RTP_LLM_LOG_WARNING("failed to start output dispatcher thread pool; falling back to serial dispatch");
            thread_pool_.reset();
        } else {
            RTP_LLM_LOG_INFO("created output dispatcher thread pool with %d workers", async_worker_count);
        }
    } else {
        RTP_LLM_LOG_INFO("output dispatcher worker count is 0; using serial dispatch");
    }
}

NormalOutputDispatcher::~NormalOutputDispatcher() {
    if (thread_pool_) {
        thread_pool_->stop();
        thread_pool_->waitFinish();
    }
}

std::optional<PromptLogitsOutput> makePromptLogitsOutput(const torch::Tensor& request_logits,
                                                         const torch::Tensor& request_tokens,
                                                         int                  top_k,
                                                         int                  start,
                                                         int                  end,
                                                         bool                 return_target_logprob,
                                                         bool                 batch_invariant) {
    const int token_size = static_cast<int>(request_logits.size(0));
    const int start_pos  = std::clamp(start >= 0 ? start : 0, 0, token_size);
    const int end_pos    = std::clamp(end >= 0 ? end : token_size, start_pos, token_size);
    const int slice_len  = end_pos - start_pos;
    if (slice_len == 0) {
        return std::nullopt;
    }

    top_k              = std::min(top_k, static_cast<int>(request_logits.size(1)));
    auto sliced_logits = request_logits.narrow(0, start_pos, slice_len).to(torch::kFloat32);

    /** Ranking raw logits preserves log-probability order. One log-normalizer reduction avoids
     * materializing the full [slice_len, vocab_size] probability tensor. */
    auto [topk_values_raw, topk_indices] = sliced_logits.topk(top_k, -1);
    auto log_sum_exp                     = rowLogSumExp(sliced_logits, batch_invariant);
    auto topk_logprobs                   = topk_values_raw - log_sum_exp;

    torch::Tensor target_logprobs;
    if (return_target_logprob) {
        /** Row i scores token[start_pos+i+1] at position start_pos+i. The last prompt position
         * has no next-token label, so the output has slice_len-1 rows when end_pos reaches the end
         * of request_tokens, and slice_len rows when the requested range ends earlier. */
        const int label_start = start_pos + 1;
        const int label_end   = std::min(end_pos + 1, static_cast<int>(request_tokens.size(0)));
        const int logprob_len = label_end - label_start;
        if (logprob_len > 0) {
            auto labels = request_tokens.narrow(0, label_start, logprob_len)
                              .to(sliced_logits.device(), torch::kLong)
                              .unsqueeze(1);
            auto target_raw = sliced_logits.narrow(0, 0, logprob_len).gather(1, labels).squeeze(1);
            target_logprobs =
                (target_raw - log_sum_exp.narrow(0, 0, logprob_len).squeeze(1)).to(torch::kCPU).contiguous();
        }
    }

    return PromptLogitsOutput{topk_logprobs.to(torch::kCPU).contiguous(),
                              topk_indices.to(torch::kCPU, torch::kInt32).contiguous(),
                              std::move(target_logprobs),
                              start_pos,
                              end_pos};
}

std::optional<ErrorInfo> collectStreamSamplerError(const std::vector<std::optional<ErrorInfo>>& processor_errors,
                                                   const torch::Tensor&                         success_cpu,
                                                   int                                          batch_idx_in,
                                                   int                                          cur_batch_size) {
    std::optional<ErrorInfo> error_info;
    const auto               set_first_error = [&error_info](const ErrorInfo& error) {
        if (!error_info.has_value()) {
            error_info = error;
        }
    };

    // Processor errors and sampling success both use sampler-input coordinates;
    // output coordinates can diverge when beam search changes the batch size.
    for (int i = 0; i < cur_batch_size; ++i) {
        const size_t error_idx = static_cast<size_t>(batch_idx_in + i);
        if (error_idx < processor_errors.size() && processor_errors[error_idx].has_value()) {
            set_first_error(processor_errors[error_idx].value());
        }
    }

    if (success_cpu.defined()) {
        const auto* success = success_cpu.data_ptr<bool>();
        for (int i = 0; i < cur_batch_size; ++i) {
            if (!success[batch_idx_in + i]) {
                set_first_error(ErrorInfo(ErrorCode::UNKNOWN_ERROR, "sampler generate token id failed"));
            }
        }
    }

    return error_info;
}

bool NormalOutputDispatcher::restoreCurrentTokenIds(const GenerateStreamPtr& stream,
                                                    torch::Tensor&           batch_token_ids,
                                                    torch::Tensor&           current_token_ids,
                                                    size_t                   token_position) const {
    if (output_vocab_ids_.empty()) {
        return true;
    }

    RTP_LLM_CHECK(batch_token_ids.device().is_cpu() && current_token_ids.device().is_cpu());
    RTP_LLM_CHECK(batch_token_ids.scalar_type() == torch::kInt32 && current_token_ids.scalar_type() == torch::kInt32);
    RTP_LLM_CHECK(batch_token_ids.dim() == 2 && current_token_ids.dim() == 2);
    RTP_LLM_CHECK(batch_token_ids.is_contiguous() && current_token_ids.is_contiguous());
    RTP_LLM_CHECK(batch_token_ids.size(0) == current_token_ids.size(0));
    RTP_LLM_CHECK(current_token_ids.size(1) == 1);
    RTP_LLM_CHECK(token_position < static_cast<size_t>(batch_token_ids.size(1)));

    const auto token_stride = static_cast<size_t>(batch_token_ids.size(1));
    auto*      batch_data   = batch_token_ids.data_ptr<int32_t>();
    auto*      current_data = current_token_ids.data_ptr<int32_t>();
    for (int64_t row = 0; row < current_token_ids.size(0); ++row) {
        const auto compact_id = current_data[row];
        if (compact_id < 0 || static_cast<size_t>(compact_id) >= output_vocab_ids_.size()) {
            stream->reportError(ErrorCode::OUT_OF_VOCAB_RANGE,
                                "compact output token id " + std::to_string(compact_id)
                                    + " is outside configured output vocabulary size "
                                    + std::to_string(output_vocab_ids_.size()));
            return false;
        }
        const auto canonical_id                         = static_cast<int32_t>(output_vocab_ids_[compact_id]);
        current_data[row]                               = canonical_id;
        batch_data[row * token_stride + token_position] = canonical_id;
    }
    return true;
}

absl::Status NormalOutputDispatcher::dispatch(const StreamGroups& stream_groups,
                                              const MergedOutput& merge_outputs) const {
    RTP_LLM_LOG_DEBUG(__PRETTY_FUNCTION__);
    const auto&  sampler_output       = merge_outputs.sampler_output;
    const size_t total_batch_size_out = stream_groups.totalSamplerBatchSizeOut();
    RTP_LLM_CHECK(total_batch_size_out == (size_t)sampler_output.token_ids.size(0));
    // token_ids and success may be CUDA tensors. Keep the non-beam token copy
    // narrow, then stage D2H through pinned CPU buffers and synchronize once.
    bool any_beam_search = false;
    if (sampler_output.token_ids.defined() && sampler_output.token_ids.size(1) > 1) {
        for (auto& stream : stream_groups.allStreams()) {
            if (stream->currentNumBeams() > 1 || stream->nextNumBeams() > 1) {
                any_beam_search = true;
                break;
            }
        }
    }
    torch::Tensor token_ids_for_copy;
    if (sampler_output.token_ids.defined()) {
        if (any_beam_search) {
            token_ids_for_copy = sampler_output.token_ids;
        } else {
            // Slice the last column on-device so the D2H is only [B, 1] int32.
            const int64_t last_col = sampler_output.token_ids.size(1) - 1;
            token_ids_for_copy     = sampler_output.token_ids.narrow(1, last_col, 1).contiguous();
        }
    }
    bool                need_d2h_sync = merge_outputs.model_output.routed_experts.defined();
    const torch::Tensor token_ids_cpu = copyToPinnedCpuAsync(token_ids_for_copy, need_d2h_sync);
    const torch::Tensor success_cpu   = copyToPinnedCpuAsync(sampler_output.success, need_d2h_sync);
    const torch::Tensor custom_output_cpu =
        copyToPinnedCpuAsync(merge_outputs.model_output.custom_output, need_d2h_sync);
    bool any_softmax_probs = false;
    bool direct_rows       = stream_groups.totalSamplerBatchSizeIn() == total_batch_size_out;
    for (const auto& stream : stream_groups.allStreams()) {
        any_softmax_probs |= stream->calculateSoftmaxProbs();
        direct_rows &=
            !stream->usesBeamSearchTokenLayoutForCurrentStep() && stream->currentBatchSize() == stream->nextBatchSize();
    }
    torch::Tensor selected_probs_cpu;
    torch::Tensor selected_logprobs_cpu;
    if (any_softmax_probs && direct_rows) {
        const auto& logits = merge_outputs.model_output.logits;
        RTP_LLM_CHECK(logits.defined() && logits.dim() == 2
                      && logits.size(0) >= static_cast<int64_t>(total_batch_size_out) && logits.size(1) > 0);
        auto raw_logits   = logits.narrow(0, 0, total_batch_size_out).to(torch::kFloat32);
        auto selected_ids = token_ids_for_copy.to(raw_logits.device(), torch::kLong).clamp(0, raw_logits.size(1) - 1);
        auto selected     = raw_logits.gather(1, selected_ids) - rowLogSumExp(raw_logits, batch_invariant_);
        selected_logprobs_cpu = copyToPinnedCpuAsync(selected, need_d2h_sync);
        selected_probs_cpu    = copyToPinnedCpuAsync(selected.exp(), need_d2h_sync);
    }
    syncPinnedCpuCopies(need_d2h_sync);
    RTP_LLM_LOG_DEBUG("new_all_token_ids = [%s]", tensorDebugStringWithData<int32_t>(token_ids_cpu).c_str());
    int  batch_idx_in     = 0;
    int  batch_idx_out    = 0;
    int  token_offset     = 0;
    bool return_all_probs = stream_groups.needReturnAllProbs() != ReturnAllProbsMode::NONE;
    auto new_tokens_all   = torch::empty({(int64_t)total_batch_size_out, 1}, torch::kInt32);

    std::vector<autil::ThreadPoolBase::Future<void>> futures;
    if (thread_pool_) {
        futures.reserve(stream_groups.size());
    }
    const auto                          dispatch_stream  = cuda_graph::graphGetCurrentStream();
    const bool                          record_functions = at::isRecordFunctionEnabled();
    std::optional<at::ThreadLocalState> profiling_state;
    if (thread_pool_ && record_functions && at::hasCallbacks()) {
        // Synchronous dispatch drains every worker before returning, so the
        // caller's profiling session outlives these callbacks. AsyncRunner
        // disables recording: never copy its profiler state into the pool.
        profiling_state.emplace();
    }

    int custom_output_offset = 0;
    for (auto& stream : stream_groups.allStreams()) {
        auto cur_batch_size  = stream->currentBatchSize();
        auto next_batch_size = stream->nextBatchSize();
        auto token_size      = stream->currentExecuteTokenSize();
        // Assign compact rows in gather order before handing streams to workers.
        const bool has_custom_output =
            stream->isContextStream()
            && stream->generateInput()->custom_output_token_position >= stream->prefixLength();

        auto task = [&,
                     stream,
                     batch_idx_in,
                     batch_idx_out,
                     token_offset,
                     dispatch_stream,
                     custom_output_batch_idx = has_custom_output ? custom_output_offset : -1]() {
            std::optional<at::ThreadLocalStateGuard> profiling_guard;
            if (profiling_state) {
                profiling_guard.emplace(*profiling_state);
            }
            // Also preserve AsyncRunner's disable guard for global callbacks.
            at::RecordFunctionGuard      record_function_guard(record_functions);
            c10::InferenceMode           inference_guard(true);
            cuda_graph::GraphStreamGuard stream_guard(dispatch_stream);
            dispatchSingleStream(stream,
                                 merge_outputs,
                                 batch_idx_in,
                                 batch_idx_out,
                                 token_offset,
                                 return_all_probs,
                                 new_tokens_all,
                                 token_ids_cpu,
                                 success_cpu,
                                 selected_probs_cpu,
                                 selected_logprobs_cpu,
                                 custom_output_cpu,
                                 custom_output_batch_idx);
        };

        if (thread_pool_) {
            futures.emplace_back(thread_pool_->async(std::move(task)));
        } else {
            task();
        }

        if (has_custom_output) {
            custom_output_offset += cur_batch_size;
        }
        batch_idx_in += cur_batch_size;
        batch_idx_out += next_batch_size;
        token_offset += token_size;
    }

    // Tasks reference local tensors and merge_outputs. Drain every task before
    // get() can propagate a worker exception and unwind this stack frame.
    for (auto& future : futures) {
        future.wait();
    }
    for (auto& future : futures) {
        future.get();
    }

    RTP_LLM_LOG_DEBUG("dispatch done");
    return absl::OkStatus();
}

void NormalOutputDispatcher::dispatchSingleStream(GenerateStreamPtr    stream,
                                                  const MergedOutput&  merge_outputs,
                                                  int                  batch_idx_in,
                                                  int                  batch_idx_out,
                                                  int                  token_offset,
                                                  bool                 return_all_probs,
                                                  const torch::Tensor& new_tokens_all,
                                                  const torch::Tensor& token_ids_cpu,
                                                  const torch::Tensor& success_cpu,
                                                  const torch::Tensor& selected_probs_cpu,
                                                  const torch::Tensor& selected_logprobs_cpu,
                                                  const torch::Tensor& custom_output_cpu,
                                                  int                  custom_output_batch_idx) const {

    const auto&  model_output      = merge_outputs.model_output;
    const auto&  sampler_output    = merge_outputs.sampler_output;
    const auto&  new_all_token_ids = token_ids_cpu;
    const size_t token_stride      = new_all_token_ids.size(1);

    auto cur_batch_size  = stream->currentBatchSize();
    auto next_batch_size = stream->nextBatchSize();
    auto token_size      = stream->currentExecuteTokenSize();

    // Only uncached selected tokens occupy rows in the custom output batch.
    torch::Tensor batch_custom_output;
    if (custom_output_cpu.defined() && custom_output_batch_idx >= 0) {
        if (custom_output_batch_idx + cur_batch_size > custom_output_cpu.size(0)) {
            stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "custom output row count mismatch");
            return;
        }
        batch_custom_output = custom_output_cpu.narrow(0, custom_output_batch_idx, cur_batch_size);
    }
    auto batch_new_all_token_ids = new_all_token_ids.narrow(0, batch_idx_out, next_batch_size);

    bool has_beam_search = stream->usesBeamSearchTokenLayoutForCurrentStep();
    bool has_var_batch   = stream->currentBatchSize() != stream->nextBatchSize();

    // construct mapping from output batches to input batches
    torch::Tensor src_batch_indices;
    if (has_beam_search) {
        // beam search
        if (!sampler_output.beam_index.defined() || sampler_output.beam_index.dim() != 1
            || batch_idx_out + next_batch_size > sampler_output.beam_index.numel()) {
            stream->reportError(ErrorCode::UNKNOWN_ERROR, "sampler returned an invalid parent index tensor");
            return;
        }
        src_batch_indices = sampler_output.beam_index.narrow(0, batch_idx_out, next_batch_size);
    } else if (has_var_batch) {
        // from context stream to decode straem, there might be other cases in future
        src_batch_indices = torch::zeros({(int64_t)next_batch_size}, torch::kInt32);
    }
    if (src_batch_indices.defined()) {
        src_batch_indices = src_batch_indices.to(torch::kCPU, torch::kInt32).contiguous();
        if (src_batch_indices.dim() != 1 || src_batch_indices.numel() != next_batch_size) {
            stream->reportError(ErrorCode::UNKNOWN_ERROR, "sampler returned an invalid parent index tensor");
            return;
        }
        const auto* parent_data = src_batch_indices.data_ptr<int32_t>();
        for (int32_t row = 0; row < next_batch_size; ++row) {
            if (parent_data[row] < 0 || parent_data[row] >= cur_batch_size) {
                stream->reportError(ErrorCode::UNKNOWN_ERROR,
                                    "sampler parent index " + std::to_string(parent_data[row])
                                        + " is outside the previous batch size " + std::to_string(cur_batch_size));
                return;
            }
        }
    }
    const auto get_src_idx = [&](int32_t dst_idx) {
        return src_batch_indices.defined() ? src_batch_indices.data_ptr<int32_t>()[dst_idx] : dst_idx;
    };

    // construct update info
    torch::Tensor batch_hidden_states;
    if (stream->generateConfig()->return_hidden_states) {
        auto raw_hidden_states = model_output.hidden_states.narrow(0, batch_idx_in, cur_batch_size);
        if (has_beam_search && src_batch_indices.defined()) {
            auto src_indices_device = src_batch_indices.to(raw_hidden_states.device(), torch::kLong);
            batch_hidden_states     = raw_hidden_states.index_select(0, src_indices_device);
        } else {
            batch_hidden_states = raw_hidden_states;
        }
    }

    torch::Tensor raw_logits;
    torch::Tensor batch_logits;
    if (stream->returnLogits() || stream->calculateSoftmaxProbs()) {
        raw_logits = model_output.logits.narrow(0, batch_idx_in, cur_batch_size);
        if (stream->returnLogits()) {
            if (has_beam_search && src_batch_indices.defined()) {
                auto src_indices_device = src_batch_indices.to(raw_logits.device(), torch::kLong);
                batch_logits            = raw_logits.index_select(0, src_indices_device);
            } else {
                batch_logits = raw_logits;
            }
        }
    }

    torch::Tensor all_probs;
    if (return_all_probs) {
        all_probs = sampler_output.all_probs.narrow(0, batch_idx_out, next_batch_size);
    };

    torch::Tensor batch_cum_log_probs;
    if (sampler_output.cum_log_probs.defined()) {
        batch_cum_log_probs = sampler_output.cum_log_probs.narrow(0, batch_idx_out, next_batch_size);
    }

    torch::Tensor loss;
    if (stream->calculateLoss()) {
        auto all_logits_tensor = model_output.all_logits.narrow(0, token_offset, token_size - 1);
        auto tokens            = stream->currentExecuteTokens(0);
        auto label_tensor =
            torch::from_blob(const_cast<int*>(tokens.data() + 1), {(int64_t)(tokens.size() - 1)}, torch::kInt32)
                .to(torch::kCUDA);
        auto labels_int64 = label_tensor.toType(torch::kInt64);
        loss = torch::cross_entropy_loss(all_logits_tensor, labels_int64, torch::nullopt, at::Reduction::None)
                   .to(torch::kFloat32);
    }

    std::optional<PromptLogitsOutput> prompt_logits_output;
    const bool                        return_prompt_logits = stream->returnPromptLogits();
    if (return_prompt_logits && !model_output.all_logits.defined()) {
        RTP_LLM_LOG_WARNING("stream [%ld] prompt_logits requested but all_logits not produced", stream->streamId());
    }
    if (return_prompt_logits && model_output.all_logits.defined()) {
        const auto config   = stream->generateConfig();
        auto       tokens   = stream->currentExecuteTokens(0);
        auto request_tokens = torch::from_blob(tokens.data(), {static_cast<int64_t>(tokens.size())}, torch::kInt32);
        auto request_logits = model_output.all_logits.narrow(0, token_offset, token_size);
        auto output         = makePromptLogitsOutput(request_logits,
                                             request_tokens,
                                             config->prompt_logits_top_k,
                                             config->prompt_logits_start,
                                             config->prompt_logits_end,
                                             config->return_target_logprob,
                                             batch_invariant_);
        if (output.has_value()) {
            prompt_logits_output = std::move(output.value());
        }
    }

    torch::Tensor all_hidden_states;
    if (stream->needReturnHiddenStates()) {
        all_hidden_states = model_output.all_hidden_states.narrow(0, token_offset, token_size);
    }

    auto         new_tokens     = new_tokens_all.narrow(0, batch_idx_out, next_batch_size);
    const size_t token_position = has_beam_search ? stream->seqLength() : token_stride - 1;
    RTP_LLM_CHECK(token_position < token_stride);
    for (size_t i = 0; i < next_batch_size; ++i) {
        new_tokens.data_ptr<int32_t>()[i] =
            new_all_token_ids.data_ptr<int32_t>()[(batch_idx_out + i) * token_stride + token_position];
    }

    if (!output_vocab_ids_.empty()) {
        for (int i = 0; i < cur_batch_size; ++i) {
            if (success_cpu.defined() && !success_cpu.data_ptr<bool>()[batch_idx_in + i]) {
                stream->reportError(ErrorCode::UNKNOWN_ERROR, "sampler generate token id failed");
                return;
            }
        }
        for (int i = 0; i < next_batch_size; ++i) {
            const auto compact_id = new_tokens.data_ptr<int32_t>()[i];
            if (compact_id < 0 || static_cast<size_t>(compact_id) >= output_vocab_ids_.size()) {
                stream->reportError(ErrorCode::OUT_OF_VOCAB_RANGE,
                                    "compact output token id " + std::to_string(compact_id)
                                        + " is outside configured output vocabulary size "
                                        + std::to_string(output_vocab_ids_.size()));
                return;
            }
        }
    }

    torch::Tensor current_softmax_result;
    if (stream->calculateSoftmaxProbs()) {
        if (selected_probs_cpu.defined()) {
            current_softmax_result = selected_probs_cpu.narrow(0, batch_idx_out, next_batch_size);
        } else {
#if USING_CUDA
            // The in-place kernel must not overwrite model logits or the views returned to streams.
            auto batch_softmax_input =
                raw_logits.to(torch::kFloat32, /*non_blocking=*/false, /*copy=*/true).contiguous();
            cudaSoftmaxInplace(batch_softmax_input, at::cuda::getCurrentCUDAStream().stream());
#else
            auto batch_softmax_input = torch::softmax(raw_logits.to(torch::kFloat32).contiguous(), -1);
#endif
            auto batch_softmax_tensor = batch_softmax_input.cpu();
            current_softmax_result    = torch::empty({(int64_t)next_batch_size, 1}, torch::kFloat32);
            for (int i = 0; i < next_batch_size; ++i) {
                current_softmax_result[i][0] = batch_softmax_tensor[get_src_idx(i)][new_tokens.data_ptr<int32_t>()[i]];
            }
        }
    }

    auto error_info =
        collectStreamSamplerError(sampler_output.processor_errors, success_cpu, batch_idx_in, cur_batch_size);
    if (custom_output_batch_idx >= 0 && !model_output.custom_output_error.empty() && !error_info.has_value()) {
        error_info = ErrorInfo(ErrorCode::EXECUTION_EXCEPTION,
                               "custom output processor failed: " + model_output.custom_output_error);
    }
    if (asyncDebugEnabled() && success_cpu.defined()) {
        for (int i = 0; i < cur_batch_size; ++i) {
            if (!(success_cpu.data_ptr<bool>()[batch_idx_in + i])) {
                const auto& state = stream->getNormalAsyncDeviceState();
                RTP_LLM_LOG_ERROR("[async-debug] sampler success=false: stream=%ld pd_sep=%d status=%s "
                                  "pending=%d seq_len=%d state_next_real=%d batch_idx_in=%d token_stride=%zu",
                                  stream->streamId(),
                                  stream->queryPdSep(),
                                  StreamStateToString(stream->getStatus()).c_str(),
                                  stream->hasPendingAsyncBookkeeping(),
                                  stream->seqLength(),
                                  state.next_real_seq_len,
                                  batch_idx_in + i,
                                  token_stride);
            }
        }
    }

    if (!restoreCurrentTokenIds(stream, batch_new_all_token_ids, new_tokens, token_position)) {
        return;
    }

    RTP_LLM_LOG_DEBUG("stream [%ld], new_tokens size = [%ld]", stream->streamId(), new_tokens.numel());

    RecordedTokenTiming* recorded_timings =
        merge_outputs.recorded_batch ? merge_outputs.recorded_batch->sliceTimings(batch_idx_in, cur_batch_size) :
                                       nullptr;
    StreamUpdateInfo update_info{has_beam_search ? batch_new_all_token_ids : new_tokens,
                                 1,
                                 batch_hidden_states,
                                 batch_logits,
                                 current_softmax_result,
                                 batch_cum_log_probs,
                                 all_probs,
                                 loss,
                                 src_batch_indices,
                                 all_hidden_states,
                                 /*update_remote_generate=*/true,
                                 /*force_update_info=*/false,
                                 std::move(prompt_logits_output),
                                 std::move(error_info),
                                 stream->isContextStream() ? model_output.generation_prefill_cuda_graph_status :
                                                             GenerationPrefillCudaGraphStatus::NOT_REQUESTED,
                                 batch_custom_output};
    if (model_output.routed_experts.defined()) {
        update_info.routed_experts = model_output.routed_experts.narrow(0, token_offset, token_size);
    }
    if (stream->calculateSoftmaxProbs() && selected_logprobs_cpu.defined()) {
        update_info.raw_logprobs = selected_logprobs_cpu.narrow(0, batch_idx_out, next_batch_size);
    }
    stream->update(update_info, true, recorded_timings, cur_batch_size);
}

}  // namespace rtp_llm
