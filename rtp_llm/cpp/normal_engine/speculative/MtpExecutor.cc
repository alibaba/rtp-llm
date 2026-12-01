#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#include "rtp_llm/cpp/normal_engine/NormalExecutor.h"
#include "rtp_llm/cpp/normal_engine/HiddenStateCapturePolicy.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/engine_base/EngineBase.h"
#include "rtp_llm/cpp/engine_base/stream/StreamGroups.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/cpp/utils/StatusUtil.h"
#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/BatchDecodeScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/engine_base/system_prompt/SystemPromptConstructor.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/LinearBlocksUtil.h"
#include "rtp_llm/cpp/utils/StringUtil.h"
#include "rtp_llm/cpp/models/ModelInputsLogger.h"
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorFactory.h"
#include "rtp_llm/cpp/models/logits_processor/TreeLogitsProcessor.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <sstream>
#if USING_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"
#endif
#include "autil/TimeUtility.h"
#include <cmath>
#include <exception>
#include <limits>
#include <cstdlib>
#include <memory>
#include <random>
#include <thread>
#include <string>
#include <vector>

namespace rtp_llm {

bool MtpExecutor::dsparkPrefillCPRoleIsValid(const PrefillCPConfig& prefill_cp_config, RoleType role_type) {
    return !prefill_cp_config.is_enabled() || role_type == RoleType::PREFILL;
}

bool MtpExecutor::dsparkDraftGraphAllowed(bool is_dspark, RoleType role_type) {
    // A DSpARK PREFILL worker never runs the fixed-width decode proposal or
    // tail commit, so capturing their graphs would only waste graph-pool
    // memory (and can OOM CP-RR startup). Every other configuration keeps
    // graph capture available.
    return !(is_dspark && role_type == RoleType::PREFILL);
}

int MtpExecutor::selectMtpPreviousSeqLenUpperBound(bool pending, int previous_next_bound, int host_seq_len) {
    return pending && previous_next_bound > 0 ? previous_next_bound : host_seq_len;
}

GptModelOutputs MtpExecutor::forwardModel(ModelBase* model, const GptModelInputs& inputs, ModelInputsModelRole role,
                                          const std::function<void()>& before_replay) {
    RTP_LLM_CHECK_WITH_INFO(model != nullptr, "model is null before forward");
    if (model_inputs_logger_) {
        model_inputs_logger_->log(inputs, role, model->model_id_);
    }
#if USE_PPU
    if (before_replay) {
        RTP_LLM_CHECK(role == ModelInputsModelRole::TARGET);
        return dynamic_cast<PyWrappedModel&>(*model).forwardVerifyAfterProposal(inputs, before_replay);
    }
#endif
    if (is_dspark_ && role != ModelInputsModelRole::TARGET && inputs.engram_token_windows.defined()) {
        auto draft_inputs                 = inputs;
        draft_inputs.engram_token_windows = torch::Tensor();
        return model->forward(draft_inputs);
    }
    return model->forward(inputs);
}

namespace {

#if USE_PPU
bool isFixedGreedyProposal(const StreamGroups& stream_groups);
#endif

struct AttentionPrepareGuard {
    PyWrappedModel* model = nullptr;
    void discard() {
        if (model) {
            std::exchange(model, nullptr)->discardPreparedAttentionInputs();
        }
    }
    ~AttentionPrepareGuard() {
        discard();
    }
};

bool readEnvFlagOnce(const char* env_name, const char* log_tag, const char* label) {
    const char* env = std::getenv(env_name);
    const bool  on  = (env != nullptr && std::string(env) == "1");
    RTP_LLM_LOG_INFO("[%s] %s=%s -> %s=%d", log_tag, env_name, env ? env : "(unset)", label, static_cast<int>(on));
    return on;
}

bool usePpuDirectDraftKVCommit() {
#if USE_PPU
    // Keep direct commit opt-in. TODO: Debug the PPU Decode hang observed with A40 FlashMLA when direct commit and
    // RTP_V41_PPU_VERIFY_SHARED_MLA_SCHEDULE=1 are both enabled.
    static const bool enabled = readEnvFlagOnce(
        "RTP_V41_PPU_DSPARK_DIRECT_DRAFT_KV_COMMIT", "ppu-dspark-commit", "direct");
    return enabled;
#else
    return false;
#endif
}

bool debugTargetVerifyInputEnabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("RTP_LLM_DEBUG_TARGET_VERIFY_INPUT");
        const bool  on  = env != nullptr && std::string(env) != "0";
        if (on) {
            RTP_LLM_LOG_WARNING("[debug-target-verify] enabled; this performs D2H copies and serializes the hot path");
        }
        return on;
    }();
    return enabled;
}

void holdSamplerInputHostBuffers(TensorHolder& holder, const SamplerInputs& inputs) {
    holder.hold_host(inputs.token_ids);
    holder.hold_host(inputs.input_lengths);
    holder.hold_host(inputs.sequence_lengths);
    holder.hold_host(inputs.num_beams_in);
    holder.hold_host(inputs.num_beams_out);
    holder.hold_host(inputs.top_k);
    holder.hold_host(inputs.top_p);
    holder.hold_host(inputs.temperature);
    holder.hold_host(inputs.repetition_penalty);
    holder.hold_host(inputs.presence_penalty);
    holder.hold_host(inputs.frequency_penalty);
    holder.hold_host(inputs.no_repeat_ngram_size);
    holder.hold_host(inputs.do_sample);
    holder.hold_host(inputs.finished_mask);
    holder.hold_host(inputs.cum_log_probs);
}

bool hasSpecLogitsProcessor(const std::list<GenerateStreamPtr>& streams) {
    for (const auto& stream : streams) {
        for (const auto& processor : stream->getAllLogitsProcessorPtr()) {
            if (processor && processor->mtpCapability().mode == MtpProcessorMode::SPEC_VERIFY) {
                return true;
            }
        }
    }
    return false;
}

bool hasLinearCacheSnapshotCapacity(const std::list<GenerateStreamPtr>& streams,
                                    int64_t                             table_width,
                                    int                                 max_accept_length,
                                    int                                 seq_size_per_block) {
    if (table_width <= 0 || max_accept_length <= 0 || seq_size_per_block <= 0) {
        return false;
    }

    const auto in_range = [table_width](int index) { return index >= 0 && index < table_width; };
    for (const auto& stream : streams) {
        // Snapshot publication normally happens after the narrow sampler join,
        // so seqLength is exact here. If another commit is unexpectedly still
        // pending, its upper bound does not identify the exact block offset;
        // validating only that endpoint would miss a wrap-around swap for a
        // shorter accepted length. Decline the optimization and let the next
        // scheduler iteration join/regather instead.
        if (stream->hasPendingAsyncBookkeeping()) {
            return false;
        }
        const int previous_length = stream->seqLength();
        if (previous_length <= 0) {
            return false;
        }

        const int  current_cached = previous_length - 1;
        const int  next_cached    = current_cached + max_accept_length;
        const auto cached_swap    = getCachedTokenBlockSwapIdx(current_cached, next_cached, seq_size_per_block);
        const auto final_swap     = getFinalTokenBlockSwapIdx(current_cached, next_cached, seq_size_per_block);
        if (!in_range(cached_swap.first) || !in_range(cached_swap.second) || !in_range(final_swap.first)
            || !in_range(final_swap.second)) {
            return false;
        }
    }
    return true;
}

std::optional<ErrorInfo> validateMtpCompatibility(const std::vector<BaseLogitsProcessorPtr>& processors) {
    for (size_t i = 0; i < processors.size(); ++i) {
        const auto capability = processors[i]->mtpCapability();
        if (capability.mode == MtpProcessorMode::UNSUPPORTED) {
            return ErrorInfo(ErrorCode::INVALID_PARAMS,
                             "MTP decode is incompatible with logits processor: processor_index=" + std::to_string(i)
                                 + ", mode=unsupported, reason=" + std::string(capability.reason));
        }
    }
    return std::nullopt;
}

void recordSpecTensorUseOnCurrentStream(const torch::Tensor& tensor) {
#if USING_CUDA
    if (tensor.defined() && tensor.is_cuda()) {
        c10::cuda::CUDACachingAllocator::recordStream(tensor.storage().data_ptr(),
                                                      at::cuda::getCurrentCUDAStream(tensor.device().index()));
    }
#else
    (void)tensor;
#endif
}

torch::Tensor toCudaWithHostHold(const torch::Tensor& tensor, TensorHolder& holder) {
    if (!tensor.defined() || tensor.is_cuda()) {
        return tensor;
    }
    if (tensor.numel() == 0) {
        return torch::empty(tensor.sizes(), torch::TensorOptions(tensor.dtype()).device(torch::kCUDA));
    }
    holder.hold_host(tensor);
    return tensor.to(torch::kCUDA, /*non_blocking=*/true);
}

torch::Tensor toCudaInt32WithHostHold(const torch::Tensor& tensor, TensorHolder& holder) {
    if (!tensor.defined()) {
        return tensor;
    }
    auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    if (tensor.is_cuda() && tensor.scalar_type() == torch::kInt32) {
        return tensor;
    }
    if (tensor.numel() == 0) {
        return torch::empty(tensor.sizes(), cuda_i32);
    }
    holder.hold_host(tensor);
    return tensor.to(cuda_i32, /*non_blocking=*/true);
}

void applySpecLogitsAcceptLenCap(const SpecLogitsVerifyRunner::LaunchResult& verify_result,
                                 const SamplerOutput&                        target_sampler_output,
                                 speculative::SpeculativeSamplerOutput&      output,
                                 int64_t                                     batch_size,
                                 int64_t                                     propose_step) {
    output.processor_errors = verify_result.processor_errors;
    torch::Tensor cap_src   = verify_result.spec_cap_gpu;
    if (!cap_src.defined() && verify_result.spec_cap_cpu.defined()) {
        // Non-CUDA builds get no device mirror from the runner; upload the CPU
        // cap so accept-len capping still applies (main parity).
        cap_src = verify_result.spec_cap_cpu.to(output.accept_len.device());
    }
    if (!cap_src.defined()) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(output.accept_len.defined() && output.accept_len.is_cuda(),
                            "spec logits cap requires CUDA accept_len");

    if (verify_result.ready_event) {
        verify_result.ready_event->block(cuda_graph::graphGetCurrentStream());
    }
    recordSpecTensorUseOnCurrentStream(cap_src);
    auto cap_gpu      = cap_src.to(output.accept_len.options());
    auto cap_plus_one = cap_gpu + 1;
    output.accept_len = torch::minimum(output.accept_len, cap_plus_one);

    RTP_LLM_CHECK_WITH_INFO(output.accept_tokens.defined() && output.accept_tokens.is_cuda(),
                            "spec logits cap requires CUDA accept_tokens");
    RTP_LLM_CHECK_WITH_INFO(target_sampler_output.token_ids.defined(),
                            "spec logits cap requires target sampler token_ids");
    auto target_token_ids = target_sampler_output.token_ids;
    if (!target_token_ids.is_cuda()) {
        target_token_ids = target_token_ids.to(output.accept_tokens.device(), /*non_blocking=*/true);
    }
    const int64_t token_stride  = target_token_ids.size(1);
    auto          target_tokens = target_token_ids.reshape({batch_size, propose_step + 1, token_stride})
                             .select(2, token_stride - 1)
                             .to(output.accept_tokens.options());
    auto cap_index   = cap_src.to(torch::TensorOptions().device(output.accept_tokens.device()).dtype(torch::kLong));
    auto replacement = target_tokens.gather(1, cap_index.unsqueeze(1));

    auto cols = torch::arange(propose_step + 1,
                              torch::TensorOptions().device(output.accept_tokens.device()).dtype(torch::kLong))
                    .unsqueeze(0)
                    .expand({batch_size, propose_step + 1});
    auto replace_mask = (cap_gpu < propose_step).unsqueeze(1) & (output.accept_len > cap_gpu).unsqueeze(1)
                        & (cols == cap_index.unsqueeze(1));
    output.accept_tokens =
        torch::where(replace_mask, replacement.expand({batch_size, propose_step + 1}), output.accept_tokens);

    output.accept_tokens_cpu = output.accept_tokens.to(torch::kCPU, /*non_blocking=*/true);
    output.accept_len_cpu    = output.accept_len.to(torch::kCPU, /*non_blocking=*/true);
    output.transfer_done_event->record(cuda_graph::graphGetCurrentStream());
    // The spec artifact is read by logits masking before sampling and by cap
    // application here. Recording after cap keeps future artifact pools from
    // reusing mask/cap storage before the sampler stream has consumed both.
    if (verify_result.consumed_event) {
        verify_result.consumed_event->record(cuda_graph::graphGetCurrentStream());
    }
}

std::vector<int64_t>
collectMtpPrefillLogprobRows(const StreamGroups& stream_groups, int64_t positions_per_batch, int64_t logits_rows) {
    RTP_LLM_CHECK(positions_per_batch > 0);
    std::vector<int64_t> requested_rows;
    requested_rows.reserve(logits_rows);

    int64_t row_offset = 0;
    for (const auto& stream : stream_groups.allStreams()) {
        const int64_t row_count = static_cast<int64_t>(stream->nextBatchSize()) * positions_per_batch;
        if (stream->shouldComputeLogprobs()) {
            for (int64_t row = 0; row < row_count; ++row) {
                requested_rows.push_back(row_offset + row);
            }
        }
        row_offset += row_count;
    }
    RTP_LLM_CHECK_WITH_INFO(row_offset == logits_rows,
                            "MTP logprob row layout mismatch: streams describe %ld rows, logits have %ld",
                            row_offset,
                            logits_rows);

    // Unlike captureMtpTargetLogprobs's empty identity sentinel, this helper's
    // empty result means that no prefill row belongs to content.  The caller
    // skips target-logprob capture entirely in that case.
    return requested_rows;
}

void validateMtpTargetLogprobRows(const MtpTargetLogprobs&    target_logprobs,
                                  const std::vector<int64_t>& source_row_indices) {
    RTP_LLM_CHECK(target_logprobs.raw_logits.defined());
    const int64_t requested_row_count = static_cast<int64_t>(source_row_indices.size());
    RTP_LLM_CHECK_WITH_INFO(requested_row_count <= target_logprobs.raw_logits.size(0),
                            "requested MTP logprob rows %ld exceed captured logits rows %ld",
                            requested_row_count,
                            target_logprobs.raw_logits.size(0));
    for (const int64_t row : source_row_indices) {
        RTP_LLM_CHECK_WITH_INFO(row >= 0 && row < target_logprobs.raw_logits.size(0),
                                "requested MTP logprob row %ld is outside [0, %ld)",
                                row,
                                target_logprobs.raw_logits.size(0));
    }
}

bool isIdentityMtpTargetLogprobRows(const std::vector<int64_t>& source_row_indices, int64_t row_count) {
    if (static_cast<int64_t>(source_row_indices.size()) != row_count) {
        return false;
    }
    for (int64_t row = 0; row < row_count; ++row) {
        if (source_row_indices[row] != row) {
            return false;
        }
    }
    return true;
}

torch::Tensor materializeMtpTargetLogprobRowIndices(MtpTargetLogprobs&          target_logprobs,
                                                    const std::vector<int64_t>& source_row_indices) {
    validateMtpTargetLogprobRows(target_logprobs, source_row_indices);
    const int64_t requested_row_count = static_cast<int64_t>(source_row_indices.size());
    if (target_logprobs.raw_logits.is_cuda()) {
        target_logprobs.source_row_indices_cpu_owner = torch::empty(
            {requested_row_count}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true));
        std::copy(source_row_indices.begin(),
                  source_row_indices.end(),
                  target_logprobs.source_row_indices_cpu_owner.data_ptr<int64_t>());
        target_logprobs.source_row_indices = target_logprobs.source_row_indices_cpu_owner.to(
            target_logprobs.raw_logits.device(), torch::kInt64, /*non_blocking=*/true, /*copy=*/true);
    } else {
        target_logprobs.source_row_indices =
            torch::tensor(source_row_indices, torch::TensorOptions().dtype(torch::kInt64));
    }
    return target_logprobs.source_row_indices;
}

void selectMtpTargetLogprobRows(MtpTargetLogprobs& target_logprobs, const std::vector<int64_t>& source_row_indices) {
    if (source_row_indices.empty()) {
        return;
    }
    validateMtpTargetLogprobRows(target_logprobs, source_row_indices);

    if (isIdentityMtpTargetLogprobRows(source_row_indices, target_logprobs.raw_logits.size(0))) {
        return;
    }

    materializeMtpTargetLogprobRowIndices(target_logprobs, source_row_indices);
    target_logprobs.raw_logits =
        target_logprobs.raw_logits.index_select(/*dim=*/0, target_logprobs.source_row_indices).detach();
    target_logprobs.retains_full_lm_head_storage = false;
}

std::vector<int64_t> mapDenseMtpLogprobRowsToCapturedRows(const MtpTargetLogprobs&    target_logprobs,
                                                          const std::vector<int64_t>& selected_dense_row_indices) {
    RTP_LLM_CHECK_WITH_INFO(target_logprobs.dense_row_count > 0, "MTP target logprobs have no dense capture row count");

    if (target_logprobs.captured_dense_row_indices.empty()) {
        std::vector<int64_t> compact_rows;
        compact_rows.reserve(selected_dense_row_indices.size());
        for (const int64_t dense_row : selected_dense_row_indices) {
            RTP_LLM_CHECK_WITH_INFO(dense_row >= 0 && dense_row < target_logprobs.dense_row_count,
                                    "selected dense MTP logprob row %ld is outside [0, %ld)",
                                    dense_row,
                                    target_logprobs.dense_row_count);
            compact_rows.push_back(dense_row);
        }
        return compact_rows;
    }

    RTP_LLM_CHECK_WITH_INFO(static_cast<int64_t>(target_logprobs.captured_dense_row_indices.size())
                                == target_logprobs.raw_logits.size(0),
                            "captured MTP dense-row map has %ld entries for %ld compact logits rows",
                            static_cast<int64_t>(target_logprobs.captured_dense_row_indices.size()),
                            target_logprobs.raw_logits.size(0));
    std::vector<int64_t> dense_to_compact(target_logprobs.dense_row_count, -1);
    for (int64_t compact_row = 0; compact_row < target_logprobs.raw_logits.size(0); ++compact_row) {
        const int64_t dense_row = target_logprobs.captured_dense_row_indices[compact_row];
        RTP_LLM_CHECK_WITH_INFO(dense_row >= 0 && dense_row < target_logprobs.dense_row_count,
                                "captured dense MTP logprob row %ld is outside [0, %ld)",
                                dense_row,
                                target_logprobs.dense_row_count);
        RTP_LLM_CHECK_WITH_INFO(
            dense_to_compact[dense_row] < 0, "captured dense MTP logprob row %ld appears more than once", dense_row);
        dense_to_compact[dense_row] = compact_row;
    }

    std::vector<int64_t> compact_rows;
    compact_rows.reserve(selected_dense_row_indices.size());
    for (const int64_t dense_row : selected_dense_row_indices) {
        RTP_LLM_CHECK_WITH_INFO(dense_row >= 0 && dense_row < target_logprobs.dense_row_count,
                                "selected dense MTP logprob row %ld is outside [0, %ld)",
                                dense_row,
                                target_logprobs.dense_row_count);
        RTP_LLM_CHECK_WITH_INFO(
            dense_to_compact[dense_row] >= 0, "selected dense MTP logprob row %ld was not captured", dense_row);
        compact_rows.push_back(dense_to_compact[dense_row]);
    }
    return compact_rows;
}

torch::Tensor alignMtpEmittedTokenIdsToCapturedRows(MtpTargetLogprobs&   target_logprobs,
                                                    const torch::Tensor& emitted_token_ids) {
    auto flattened_ids = emitted_token_ids.reshape({-1}).contiguous();
    RTP_LLM_CHECK_WITH_INFO(flattened_ids.numel() == target_logprobs.dense_row_count,
                            "MTP emitted token rows %ld do not match dense capture rows %ld",
                            flattened_ids.numel(),
                            target_logprobs.dense_row_count);
    RTP_LLM_CHECK_WITH_INFO(flattened_ids.device() == target_logprobs.raw_logits.device(),
                            "MTP target logits and emitted token IDs must share a device");
    if (target_logprobs.captured_dense_row_indices.empty()) {
        return flattened_ids;
    }

    RTP_LLM_CHECK_WITH_INFO(target_logprobs.source_row_indices.defined(),
                            "compact MTP capture is missing its dense-row index tensor");
    RTP_LLM_CHECK_WITH_INFO(target_logprobs.source_row_indices.numel() == target_logprobs.raw_logits.size(0),
                            "compact MTP capture index count %ld does not match logits rows %ld",
                            target_logprobs.source_row_indices.numel(),
                            target_logprobs.raw_logits.size(0));
    recordSpecTensorUseOnCurrentStream(flattened_ids);
    recordSpecTensorUseOnCurrentStream(target_logprobs.source_row_indices);
    return flattened_ids.index_select(/*dim=*/0, target_logprobs.source_row_indices);
}

void computeMtpTargetLogprobRowStatistics(MtpTargetLogprobs& target_logprobs) {
    RTP_LLM_CHECK(target_logprobs.raw_logits.defined());
    RTP_LLM_CHECK(target_logprobs.raw_logits.dim() == 2);
    RTP_LLM_CHECK_WITH_INFO(target_logprobs.raw_logits.size(0) > 0,
                            "MTP target logprobs require at least one emitted row");
    RTP_LLM_CHECK(!target_logprobs.row_max.defined());
    RTP_LLM_CHECK(!target_logprobs.row_shifted_logsumexp.defined());
    RTP_LLM_CHECK(!target_logprobs.top_logits.defined());
    RTP_LLM_CHECK(!target_logprobs.top_logprob_token_ids.defined());

    target_logprobs.row_max =
        torch::empty({target_logprobs.raw_logits.size(0)},
                     target_logprobs.raw_logits.options().dtype(torch::kFloat32).requires_grad(false));
    target_logprobs.row_shifted_logsumexp = torch::empty_like(target_logprobs.row_max);
#if USING_CUDA
    if (target_logprobs.raw_logits.is_cuda()) {
        invokeMtpRowLogSoftmaxStats(target_logprobs.raw_logits,
                                    target_logprobs.row_max,
                                    target_logprobs.row_shifted_logsumexp,
                                    target_logprobs.raw_logits.size(1),
                                    cuda_graph::graphGetCurrentStream().stream());
    } else
#endif
    {
        auto fp32_logits        = target_logprobs.raw_logits.to(torch::kFloat32);
        target_logprobs.row_max = std::get<0>(fp32_logits.max(/*dim=*/-1));
        target_logprobs.row_shifted_logsumexp =
            torch::logsumexp(fp32_logits - target_logprobs.row_max.unsqueeze(1), /*dim=*/-1);
    }

    const int64_t top_k = std::min<int64_t>(target_logprobs.requested_top_logprobs, target_logprobs.raw_logits.size(1));
    if (top_k > 0) {
        auto topk_result                      = target_logprobs.raw_logits.topk(top_k, -1, true, true);
        target_logprobs.top_logits            = std::get<0>(topk_result);
        target_logprobs.top_logprob_token_ids = std::get<1>(topk_result).to(torch::kInt32);
    } else {
        target_logprobs.top_logits =
            torch::empty({target_logprobs.raw_logits.size(0), 0}, target_logprobs.raw_logits.options());
        target_logprobs.top_logprob_token_ids = torch::empty({target_logprobs.raw_logits.size(0), 0},
                                                             target_logprobs.raw_logits.options().dtype(torch::kInt32));
    }
}

// `Tensor::narrow` is a composite: it dispatches through narrow -> slice ->
// as_strided, so each per-stream view costs three dispatcher hops. The
// dispatch-output loop builds one view per stream per device tensor, and at
// bs32 the profile shows 162 views per step taking 474 us across those three
// ops. Building the same view with a single as_strided dispatch preserves
// sizes, strides, storage offset and aliasing exactly (checked against narrow
// for 1-D, 2-D, 3-D, variable-length and non-contiguous bases) at a third of
// the cost.
torch::Tensor narrowView(const torch::Tensor& tensor, int64_t dim, int64_t start, int64_t length) {
    auto sizes = tensor.sizes().vec();
    sizes[dim] = length;
    return tensor.as_strided(sizes, tensor.strides(), tensor.storage_offset() + start * tensor.stride(dim));
}

}  // namespace

MtpTargetLogprobs captureMtpTargetLogprobs(const torch::Tensor&        logits,
                                           int64_t                     max_top_logprobs,
                                           int64_t                     real_vocab_size,
                                           const std::vector<int64_t>& captured_dense_row_indices) {
    RTP_LLM_CHECK(logits.defined());
    RTP_LLM_CHECK(logits.dim() == 2);
    RTP_LLM_CHECK_WITH_INFO(real_vocab_size > 0 && real_vocab_size <= logits.size(1),
                            "real vocab size %ld must be in [1, logits width %ld]",
                            real_vocab_size,
                            logits.size(1));

    MtpTargetLogprobs result;
    result.raw_logits                   = logits.narrow(/*dim=*/1, /*start=*/0, real_vocab_size);
    result.dense_row_count              = logits.size(0);
    result.retains_full_lm_head_storage = true;
    result.requested_top_logprobs       = std::min<int64_t>(std::max<int64_t>(max_top_logprobs, 0), real_vocab_size);

    // An explicit full identity has the same zero-copy semantics as the empty
    // sentinel returned when every stream asks for logprobs.
    if (!captured_dense_row_indices.empty()
        && !isIdentityMtpTargetLogprobRows(captured_dense_row_indices, result.dense_row_count)) {
        result.captured_dense_row_indices = captured_dense_row_indices;
        selectMtpTargetLogprobRows(result, captured_dense_row_indices);
    }
    return result;
}

MtpTargetLogprobs
captureMtpDecodeTargetLogprobs(const torch::Tensor& logits, int64_t max_top_logprobs, int64_t real_vocab_size) {
    // Acceptance is the first point where decode knows both which streams
    // requested logprobs and which of their P+1 rows were emitted. Deferring
    // selection avoids a pre-acceptance [R,V] index_select for dense mixed
    // batches while preserving the original LM-head storage as an O(1) view.
    return captureMtpTargetLogprobs(logits, max_top_logprobs, real_vocab_size);
}

MtpTargetLogprobs computeMtpTargetLogprobs(const torch::Tensor&        logits,
                                           int64_t                     max_top_logprobs,
                                           int64_t                     real_vocab_size,
                                           const std::vector<int64_t>& source_row_indices) {
    auto result = captureMtpTargetLogprobs(logits, max_top_logprobs, real_vocab_size, source_row_indices);
    computeMtpTargetLogprobRowStatistics(result);
    return result;
}

void finalizeMtpTargetLogprobs(MtpTargetLogprobs&   target_logprobs,
                               const torch::Tensor& emitted_token_ids,
                               const torch::Tensor& raw_logits_override) {
    RTP_LLM_CHECK_WITH_INFO(target_logprobs.defined(), "cannot finalize undefined MTP target logprobs");
    RTP_LLM_CHECK_WITH_INFO(!target_logprobs.finalized(), "MTP target logprobs were finalized more than once");
    RTP_LLM_CHECK(target_logprobs.raw_logits.defined());
    RTP_LLM_CHECK(target_logprobs.row_max.defined());
    RTP_LLM_CHECK(target_logprobs.row_shifted_logsumexp.defined());
    RTP_LLM_CHECK(target_logprobs.top_logits.defined());
    RTP_LLM_CHECK(target_logprobs.top_logprob_token_ids.defined());
    RTP_LLM_CHECK(emitted_token_ids.defined());

    auto flattened_ids = emitted_token_ids.reshape({-1});
    if (target_logprobs.source_row_indices.defined()) {
        RTP_LLM_CHECK(target_logprobs.source_row_indices.device() == target_logprobs.raw_logits.device());
        flattened_ids = flattened_ids.to(target_logprobs.raw_logits.device(), torch::kLong, false, false)
                            .index_select(/*dim=*/0, target_logprobs.source_row_indices);
    } else {
        RTP_LLM_CHECK_WITH_INFO(flattened_ids.numel() == target_logprobs.raw_logits.size(0),
                                "MTP emitted token rows %ld do not match target rows %ld",
                                flattened_ids.numel(),
                                target_logprobs.raw_logits.size(0));
        flattened_ids = flattened_ids.to(target_logprobs.raw_logits.device(), torch::kLong, false, false);
    }
    RTP_LLM_CHECK(flattened_ids.numel() == target_logprobs.raw_logits.size(0));

    const auto& raw_logits = raw_logits_override.defined() ? raw_logits_override : target_logprobs.raw_logits;
    if (raw_logits_override.defined()) {
        RTP_LLM_CHECK_WITH_INFO(raw_logits_override.dim() == 2,
                                "MTP raw logits override must be 2-D, got dim=%ld",
                                raw_logits_override.dim());
        RTP_LLM_CHECK_WITH_INFO(raw_logits_override.sizes() == target_logprobs.raw_logits.sizes(),
                                "MTP raw logits override shape must match captured rows");
        RTP_LLM_CHECK_WITH_INFO(raw_logits_override.device() == target_logprobs.raw_logits.device(),
                                "MTP raw logits override device must match captured rows");
        RTP_LLM_CHECK_WITH_INFO(raw_logits_override.scalar_type() == target_logprobs.raw_logits.scalar_type(),
                                "MTP raw logits override dtype must match captured rows");
    }

    // A failed sampler row or an unused speculative tail slot may contain -1
    // or an otherwise uninitialized token ID. Gather must still remain device
    // safe; downstream success/accept-length handling retains the original IDs
    // and decides whether the row is emitted or reported as an error.
    auto safe_flattened_ids = flattened_ids.clamp(/*min=*/0, /*max=*/raw_logits.size(1) - 1);
    auto selected_logits    = raw_logits.gather(/*dim=*/1, safe_flattened_ids.unsqueeze(1)).squeeze(1);
    target_logprobs.token_logprobs =
        (selected_logits.to(torch::kFloat32) - target_logprobs.row_max) - target_logprobs.row_shifted_logsumexp;
    target_logprobs.top_logprobs =
        (target_logprobs.top_logits.to(torch::kFloat32) - target_logprobs.row_max.unsqueeze(1))
        - target_logprobs.row_shifted_logsumexp.unsqueeze(1);

    // Do not let async bookkeeping extend the lifetime of the full LM-head
    // output. From this point onward the payload is O(requested_rows * K).
    target_logprobs.raw_logits                   = torch::Tensor();
    target_logprobs.row_max                      = torch::Tensor();
    target_logprobs.row_shifted_logsumexp        = torch::Tensor();
    target_logprobs.top_logits                   = torch::Tensor();
    target_logprobs.source_row_indices           = torch::Tensor();
    target_logprobs.retains_full_lm_head_storage = false;
    RTP_LLM_CHECK(target_logprobs.finalized());
}

void finalizeSelectedMtpTargetLogprobs(MtpTargetLogprobs&          target_logprobs,
                                       const torch::Tensor&        emitted_token_ids,
                                       const std::vector<int64_t>& selected_dense_row_indices) {
    RTP_LLM_CHECK_WITH_INFO(target_logprobs.defined(), "cannot finalize undefined MTP target logprobs");
    RTP_LLM_CHECK_WITH_INFO(!target_logprobs.finalized(), "MTP target logprobs were finalized more than once");
    RTP_LLM_CHECK(target_logprobs.raw_logits.defined());
    RTP_LLM_CHECK(!target_logprobs.row_max.defined());
    RTP_LLM_CHECK(!target_logprobs.row_shifted_logsumexp.defined());
    RTP_LLM_CHECK(!target_logprobs.top_logits.defined());
    RTP_LLM_CHECK(!target_logprobs.top_logprob_token_ids.defined());
    RTP_LLM_CHECK(emitted_token_ids.defined());

    // A decode packet may contain only reasoning tokens.  Treat that as a
    // successfully finalized empty payload: no logsumexp/top-k kernel is
    // launched and, crucially, the zero-copy raw LM-head owner is released as
    // soon as rejection sampling has finished with it.
    if (selected_dense_row_indices.empty()) {
        const int64_t top_k            = target_logprobs.requested_top_logprobs;
        auto          fp32_options     = target_logprobs.raw_logits.options().dtype(torch::kFloat32);
        target_logprobs.token_logprobs = torch::empty({0}, fp32_options);
        target_logprobs.top_logprob_token_ids =
            torch::empty({0, top_k}, target_logprobs.raw_logits.options().dtype(torch::kInt32));
        target_logprobs.top_logprobs                 = torch::empty({0, top_k}, fp32_options);
        target_logprobs.raw_logits                   = torch::Tensor();
        target_logprobs.source_row_indices           = torch::Tensor();
        target_logprobs.retains_full_lm_head_storage = false;
        RTP_LLM_CHECK(target_logprobs.finalized());
        return;
    }

    // raw_logits may already contain only the requesting streams. Align the
    // dense emitted-token matrix to that compact capture first, then translate
    // final accepted dense rows to compact raw rows. The fused CUDA kernel can
    // continue indexing both tensors with one compact-row vector.
    auto compact_emitted_token_ids  = alignMtpEmittedTokenIdsToCapturedRows(target_logprobs, emitted_token_ids);
    auto compact_source_row_indices = mapDenseMtpLogprobRowsToCapturedRows(target_logprobs, selected_dense_row_indices);

#if USING_CUDA
    if (target_logprobs.raw_logits.is_cuda()) {
        auto row_indices = materializeMtpTargetLogprobRowIndices(target_logprobs, compact_source_row_indices);
        RTP_LLM_CHECK_WITH_INFO(compact_emitted_token_ids.is_cuda(),
                                "CUDA MTP target logits require CUDA emitted token IDs");

        const int64_t selected_rows    = row_indices.numel();
        const int64_t top_k            = target_logprobs.requested_top_logprobs;
        auto          fp32_options     = target_logprobs.raw_logits.options().dtype(torch::kFloat32);
        target_logprobs.token_logprobs = torch::empty({selected_rows}, fp32_options);
        target_logprobs.top_logprob_token_ids =
            torch::empty({selected_rows, top_k}, target_logprobs.raw_logits.options().dtype(torch::kInt32));
        target_logprobs.top_logprobs = torch::empty({selected_rows, top_k}, fp32_options);

        // These tensors were produced on the main compute stream and are read
        // by the bookkeeping stream. Record that use before dropping the raw
        // owner so the caching allocator cannot recycle either input early.
        recordSpecTensorUseOnCurrentStream(target_logprobs.raw_logits);
        recordSpecTensorUseOnCurrentStream(compact_emitted_token_ids);
        invokeMtpSelectedRowLogProbs(target_logprobs.raw_logits,
                                     row_indices,
                                     compact_emitted_token_ids,
                                     target_logprobs.token_logprobs,
                                     target_logprobs.top_logprob_token_ids,
                                     target_logprobs.top_logprobs,
                                     top_k,
                                     cuda_graph::graphGetCurrentStream().stream());

        // The fused kernel reads selected source rows directly. No [R,V]
        // index_select or full-vocabulary probability tensor is materialized.
        target_logprobs.raw_logits                   = torch::Tensor();
        target_logprobs.source_row_indices           = torch::Tensor();
        target_logprobs.retains_full_lm_head_storage = false;
        RTP_LLM_CHECK(target_logprobs.finalized());
        return;
    }
#endif

    // CPU-only tests/non-CUDA builds use the simple reference implementation;
    // production CUDA decode takes the indexed fused path above.
    const bool selected_every_captured_row =
        isIdentityMtpTargetLogprobRows(compact_source_row_indices, target_logprobs.raw_logits.size(0));
    selectMtpTargetLogprobRows(target_logprobs, compact_source_row_indices);
    computeMtpTargetLogprobRowStatistics(target_logprobs);
    if (selected_every_captured_row) {
        // selectMtpTargetLogprobRows intentionally preserves the capture-time
        // mapping on an identity selection. The token IDs are already aligned
        // to compact raw rows, so finalization must consume them directly.
        target_logprobs.source_row_indices = torch::Tensor();
    }
    finalizeMtpTargetLogprobs(target_logprobs, compact_emitted_token_ids);
}

torch::Tensor reshapeMtpTargetAllProbs(const torch::Tensor& all_probs,
                                       int64_t              batch_size,
                                       int64_t              positions_per_batch,
                                       int64_t              logits_width) {
    RTP_LLM_CHECK(all_probs.defined());
    RTP_LLM_CHECK(batch_size > 0);
    RTP_LLM_CHECK(positions_per_batch > 0);
    RTP_LLM_CHECK(logits_width > 0);
    RTP_LLM_CHECK_WITH_INFO(all_probs.numel() == batch_size * positions_per_batch * logits_width,
                            "MTP target all_probs layout mismatch: numel=%ld, batch=%ld, positions=%ld, width=%ld",
                            all_probs.numel(),
                            batch_size,
                            positions_per_batch,
                            logits_width);
    return all_probs.reshape({batch_size, positions_per_batch, logits_width});
}

torch::Tensor MtpExecutor::snapshotMutableHostInput(const torch::Tensor& tensor, TensorHolder& holder) {
    if (!tensor.defined() || tensor.is_cuda()) {
        return tensor;
    }
    auto snapshot = tensor.clone().pin_memory();
    holder.hold_host(snapshot);
    return snapshot;
}

bool MtpExecutor::isTpRank0() const {
    return tp_rank_ == 0;
}

bool MtpExecutor::reduceDSparkCacheStoreStatus(bool local_ok) {
    if (dspark_cache_store_status_reducer_for_test_) {
        return dspark_cache_store_status_reducer_for_test_(local_ok);
    }
    if (parallelism_config_.tp_size <= 1) {
        return local_ok;
    }

    RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(dspark_cache_store_tp_sync)");
    cuda_graph::GraphStreamGuard stream_guard(cuda_graph::toGraphStream(dspark_cache_store_sync_stream_));
    RTP_LLM_CHECK_WITH_INFO(dspark_cache_store_status_.defined(),
                            "DSpARK cache-store TP status buffer is not initialized");
    dspark_cache_store_status_.fill_(local_ok ? 1 : 0);
    auto global_status = execAllReduce({dspark_cache_store_status_, ReduceOp::Min, false, ParallelMode::TP}).buffer;
    return global_status.item<int32_t>() != 0;
}

bool MtpExecutor::finishDSparkPrefillCachePublication(bool                                pd_separation,
                                                      const std::list<GenerateStreamPtr>& streams,
                                                      const std::function<void()>&        target_finish,
                                                      const std::function<void()>&        draft_finish) {
    if (!is_dspark_ || !pd_separation) {
        return true;
    }

    RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(dspark_cache_store_publication)");
    auto wait_for_publication = [this](ModelBase*                  model,
                                      const std::function<void()>& finish,
                                      const char*                 role) {
        if (model == nullptr) {
            return std::string(role) + " cache-store publication model is unavailable";
        }
        try {
            if (finish) {
                finish();
                return std::string();
            }
            return model->waitCacheStorePublication();
        } catch (const std::exception& e) {
            RTP_LLM_LOG_ERROR(
                "DSpARK %s cache-store publication wait threw on TP rank %d: %s", role, tp_rank_, e.what());
            return std::string("wait threw: ") + e.what();
        } catch (...) {
            RTP_LLM_LOG_ERROR(
                "DSpARK %s cache-store publication wait threw on TP rank %d: unknown exception", role, tp_rank_);
            return std::string("wait threw an unknown exception");
        }
    };

    // Both waits are attempted independently. No local exception may skip the
    // one status reduction that every TP rank must enter for this prefill step.
    const std::string target_error = wait_for_publication(model_.get(), target_finish, "target");
    const std::string draft_error  = wait_for_publication(sp_prefill_draft_model_.get(), draft_finish, "draft");
    const bool        local_ok     = target_error.empty() && draft_error.empty();
    if (!local_ok) {
        RTP_LLM_LOG_ERROR("DSpARK cache-store publication failed on TP rank %d: target=[%s], draft=[%s]",
                          tp_rank_,
                          target_error.c_str(),
                          draft_error.c_str());
    }

    const bool global_ok = reduceDSparkCacheStoreStatus(local_ok);
    if (!global_ok && isTpRank0()) {
        std::string error_message = "DSpARK cache-store publication failed before decode dispatch";
        if (!target_error.empty()) {
            error_message += "; target: " + target_error;
        }
        if (!draft_error.empty()) {
            error_message += "; draft: " + draft_error;
        }
        for (const auto& stream : streams) {
            if (stream->isActive()) {
                stream->reportError(ErrorCode::CACHE_STORE_STORE_FAILED, error_message);
            }
        }
    }
    return global_ok;
}

void MtpExecutor::maybeOverrideLastHiddenWithMtpBuffer(GptModelInputs& model_input,
                                                       ModelBase&      source,
                                                       bool            request_actual_rows) {
    if (!model_input.combo_tokens.defined() || model_input.combo_tokens.numel() == 0) {
        return;
    }
    const auto rows   = request_actual_rows ? -1 : model_input.combo_tokens.numel();
    auto       pre_hc = source.getMtpTargetHiddenStates(rows);
    if (pre_hc.defined() && pre_hc.numel() > 0) {
        model_input.last_hidden_states = pre_hc;
    }
}

void MtpExecutor::maybeOverrideLastHiddenWithMtpBuffer(GptModelOutputs& model_output,
                                                       ModelBase&       source,
                                                       int64_t          hidden_rows) {
    if (model_output.mtp_target_hidden_states.defined()) {
        RTP_LLM_CHECK_WITH_INFO(hidden_rows < 0 || model_output.mtp_target_hidden_states.size(0) == hidden_rows,
                                "MTP target hidden output rows mismatch: got %ld, expected %ld",
                                model_output.mtp_target_hidden_states.size(0),
                                hidden_rows);
        model_output.all_hidden_states = model_output.mtp_target_hidden_states;
        return;
    }
    if (hidden_rows == 0) {
        if (!model_output.all_hidden_states.defined() || model_output.all_hidden_states.size(0) == 0) {
            return;
        }
        hidden_rows = model_output.all_hidden_states.size(0);
    }
    auto pre_hc = source.getMtpTargetHiddenStates(hidden_rows);
    if (pre_hc.defined() && pre_hc.numel() > 0) {
        model_output.all_hidden_states = pre_hc;
    }
}

bool MtpExecutor::useDeviceInput() const {
    static const bool enabled = []() {
        return readEnvFlagOnce("RTP_LLM_DEVICE_INPUT", "mtp-device-input", "enabled");
    }();
    return enabled;
}

bool MtpExecutor::checkDeviceInput() const {
    static const bool enabled = []() {
        return readEnvFlagOnce("RTP_LLM_DEVICE_INPUT_CHECK", "mtp-device-input", "enabled");
    }();
    return enabled;
}

void MtpExecutor::ensureModelInputsOnCuda(GptModelInputs& model_input, const char* tag) {
    if (!useDeviceInput()) {
        return;
    }

    auto to_cuda = [this, tag](torch::Tensor& tensor, const char* name) {
        if (!tensor.defined() || tensor.is_cuda()) {
            return;
        }
        if (tensor.numel() == 0) {
            tensor = torch::empty(tensor.sizes(), torch::TensorOptions(tensor.dtype()).device(torch::kCUDA));
            return;
        }
        if (!tensor.is_pinned()) {
            RTP_LLM_LOG_WARNING(
                "[mtp-device-input] %s.%s is CPU but not pinned; H2D falls back to blocking copy", tag, name);
            tensor = tensor.to(torch::kCUDA);
            return;
        }
        buffer_holder_.hold_host(tensor);
        tensor = tensor.to(torch::kCUDA, /*non_blocking=*/true);
    };

    to_cuda(model_input.combo_tokens, "combo_tokens");
    to_cuda(model_input.input_lengths, "input_lengths");
    to_cuda(model_input.sequence_lengths, "sequence_lengths");
    to_cuda(model_input.prefix_lengths, "prefix_lengths");
    to_cuda(model_input.sequence_lengths_plus_1, "sequence_lengths_plus_1");
    to_cuda(model_input.lm_output_indexes, "lm_output_indexes");
    // Keep the physical and kernel-granularity page tables on the same
    // device.  Hybrid models consume them as one cache-mapping snapshot, and
    // async MTP derives the next immutable snapshot from this pair after the
    // round.  Publishing both here also lets TP synchronization preserve one
    // residency contract on every rank from the first decode round onward.
    to_cuda(model_input.kv_cache_block_id, "kv_cache_block_id");
    to_cuda(model_input.kv_cache_kernel_block_id, "kv_cache_kernel_block_id");
    checkModelInputsOnCuda(model_input, tag);
}

void MtpExecutor::checkModelInputsOnCuda(const GptModelInputs& model_input, const char* tag) const {
    if (!checkDeviceInput()) {
        return;
    }
    auto check = [tag](const torch::Tensor& tensor, const char* name) {
        if (!tensor.defined()) {
            return;
        }
        RTP_LLM_CHECK_WITH_INFO(tensor.is_cuda(),
                                "[mtp-device-input] %s.%s expected CUDA tensor, got device=%s numel=%ld",
                                tag,
                                name,
                                tensor.device().str().c_str(),
                                tensor.numel());
    };
    check(model_input.combo_tokens, "combo_tokens");
    check(model_input.input_lengths, "input_lengths");
    check(model_input.sequence_lengths, "sequence_lengths");
    check(model_input.prefix_lengths, "prefix_lengths");
    check(model_input.sequence_lengths_plus_1, "sequence_lengths_plus_1");
    check(model_input.kv_cache_block_id, "kv_cache_block_id");
    check(model_input.kv_cache_kernel_block_id, "kv_cache_kernel_block_id");
    check(model_input.lm_output_indexes, "lm_output_indexes");
    RTP_LLM_LOG_DEBUG("[mtp-device-input] %s metadata tensors are CUDA", tag);
}

MtpExecutor::AcceptLenMetricsSnapshot MtpExecutor::consumePendingAcceptLenMetrics() {
    AcceptLenMetricsSnapshot snapshot;
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(consume_accept_len_metrics)");
    while (!pending_accept_len_metrics_.empty()) {
        auto& pending = pending_accept_len_metrics_.front();
        // Never wait on metrics from the host. Retain the entire round until
        // its pinned payload is ready, including the budget frozen before proposal.
        if (pending.ready_event && !pending.ready_event->query()) {
            break;
        }
        if (pending.accept_len_sum_cpu.defined()) {
            snapshot.total_accept_len += pending.accept_len_sum_cpu.item<int64_t>();
        }
        snapshot.total_stream_num += pending.total_stream_num;
        snapshot.total_propose_token_num += pending.total_propose_token_num;
        snapshot.total_verify_draft_token_num += pending.total_verify_draft_token_num;
        if (pending.confidence_cpu.defined() && Logger::getEngineLogger().isLevelEnabled(alog::LOG_LEVEL_DEBUG)) {
            const auto stats     = pending.confidence_cpu.accessor<float, 2>();
            double     attempted = 0.0;
            double     accepted  = 0.0;
            for (int64_t step = 0; step < pending.confidence_cpu.size(0); ++step) {
                const double count = stats[step][0];
                attempted += count + stats[step][5];
                accepted += stats[step][1];
                RTP_LLM_LOG_DEBUG("[dspark-confidence] position=%ld attempted=%g accepted=%g mean_prediction=%g "
                                  "mae=%g brier=%g invalid=%g",
                                  step,
                                  count,
                                  static_cast<double>(stats[step][1]),
                                  count ? stats[step][2] / count : 0.0,
                                  count ? stats[step][3] / count : 0.0,
                                  count ? stats[step][4] / count : 0.0,
                                  static_cast<double>(stats[step][5]));
            }
            if (pending.confidence_lengths_cpu.defined()) {
                const auto*          lengths = pending.confidence_lengths_cpu.data_ptr<int32_t>();
                std::vector<int64_t> histogram(propose_step_ + 1, 0);
                int64_t              capped_budget = 0;
                for (int64_t row = 0; row < pending.confidence_lengths_cpu.numel(); ++row) {
                    const auto length = std::clamp<int64_t>(lengths[row], 0, propose_step_);
                    ++histogram[length];
                    capped_budget += length;
                }
                std::ostringstream counts;
                for (size_t length = 0; length < histogram.size(); ++length) {
                    counts << (length ? "," : "") << length << ":" << histogram[length];
                }
                RTP_LLM_LOG_DEBUG("[dspark-confidence] generated=%ld capped_draft_budget=%ld attempted=%g "
                                  "accepted_with_valid_prediction=%g valid_length_counts=%s",
                                  pending.total_propose_token_num,
                                  capped_budget,
                                  attempted,
                                  accepted,
                                  counts.str().c_str());
            }
        }
        const auto collect_rows = [&](const auto* rows, int64_t num_rows) {
            // Rebuild priority buckets from the staged per-stream rows. Every row is
            // attributed to a bucket, so the bucket sums always equal the scalar
            // total_accept_len computed from the same tensor.
            for (int64_t i = 0; i < num_rows; ++i) {
                int32_t priority = 0;
                if (i < static_cast<int64_t>(pending.row_priorities.size())) {
                    priority = pending.row_priorities[i];
                } else if (!pending.row_priorities.empty()) {
                    priority = pending.row_priorities.back();
                }
                snapshot.accept_len_by_priority[priority] += rows[i];
            }
        };
        if (pending.accept_len_sum_cpu.defined()) {
            if (pending.accept_len_rows_cpu.defined() && pending.accept_len_rows_cpu.numel() > 0) {
                collect_rows(pending.accept_len_rows_cpu.data_ptr<int64_t>(), pending.accept_len_rows_cpu.numel());
            }
        } else {
            collect_rows(pending.accept_len_host_counts.data(), pending.accept_len_host_counts.size());
            for (int32_t count : pending.accept_len_host_counts) {
                snapshot.total_accept_len += count;
            }
        }
        snapshot.valid = true;
        pending_accept_len_metrics_.pop_front();
    }
    return snapshot;
}

void MtpExecutor::collectPendingDecodeMetrics(MtpMetricsCollector& metrics_collector) {
    const auto snapshot = consumePendingAcceptLenMetrics();
    if (!snapshot.valid) {
        return;
    }
    auto& sp = metrics_collector.sp_engine_collector;
    sp.total_accepted_token_num += snapshot.total_accept_len;
    sp.total_stream_num += snapshot.total_stream_num;
    sp.total_propose_token_num += snapshot.total_propose_token_num;
    sp.total_verify_draft_token_num =
        std::max<int64_t>(sp.total_verify_draft_token_num, 0) + snapshot.total_verify_draft_token_num;
    sp.spec_steps = propose_step_;
    metrics_collector.executor_collector.execute_token_size += snapshot.total_accept_len;
    for (const auto& [priority, count] : snapshot.accept_len_by_priority) {
        metrics_collector.accepted_token_num_by_priority[priority] += count;
    }
}

bool MtpExecutor::stageAcceptLenMetrics(const torch::Tensor& accept_len,
                                        torch::Event&        accept_len_ready_event,
                                        size_t               stream_count,
                                        std::vector<int32_t> row_priorities,
                                        int64_t              verify_draft_token_num) {
    if (!accept_len.defined() || stream_count == 0
        || pending_accept_len_metrics_.size() >= kMaxPendingAcceptLenMetrics) {
        return false;
    }
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(stage_accept_len_metrics)");
    auto& pending                   = pending_accept_len_metrics_.emplace_back();
    pending.total_stream_num        = static_cast<int64_t>(stream_count);
    pending.total_propose_token_num = static_cast<int64_t>(stream_count * propose_step_);
    pending.total_verify_draft_token_num =
        verify_draft_token_num >= 0 ? verify_draft_token_num : pending.total_propose_token_num;
    pending.row_priorities = std::move(row_priorities);

    if (!accept_len.is_cuda()) {
        static const bool zero_overhead = readEnvFlagOnce(
            "RTP_V41_PPU_ZERO_OVERHEAD_SCHEDULER", "ppu-dspark-scheduler", "zero_overhead");
        if (zero_overhead && accept_len.device().is_cpu() && accept_len.scalar_type() == torch::kInt32
            && accept_len.is_contiguous() && accept_len.numel() > 0) {
            // The caller has already established readiness of the sampler packet.
            // Snapshot its rows without creating intermediate Torch tensors.
            const auto* rows = accept_len.data_ptr<int32_t>();
            pending.accept_len_host_counts.assign(rows, rows + accept_len.numel());
            return true;
        }
        const auto accept_len_i64   = accept_len.to(torch::kInt64);
        pending.accept_len_sum_cpu  = accept_len_i64.sum().reshape({1});
        pending.accept_len_rows_cpu = accept_len_i64.flatten().clone();
        return true;
    }

    cuda_graph::GraphStreamGuard stream_guard(cuda_graph::toGraphStream(collect_metrics_stream_));
    accept_len_ready_event.block(collect_metrics_stream_);
    recordSpecTensorUseOnCurrentStream(accept_len);
    const auto accept_len_i64  = accept_len.to(torch::kInt64);
    pending.accept_len_sum_gpu = accept_len_i64.sum().reshape({1});
    pending.accept_len_sum_cpu =
        torch::empty({1}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true));
    pending.accept_len_sum_cpu.copy_(pending.accept_len_sum_gpu, /*non_blocking=*/true);
    // Per-stream rows use the same completion event as the sum and budget.
    pending.accept_len_rows_gpu = accept_len_i64.flatten().contiguous();
    pending.accept_len_rows_cpu =
        torch::empty({pending.accept_len_rows_gpu.numel()},
                     torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true));
    pending.accept_len_rows_cpu.copy_(pending.accept_len_rows_gpu, /*non_blocking=*/true);
    pending.ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    pending.ready_event->record(collect_metrics_stream_);
    return true;
}
void MtpExecutor::maybePrintModelInput(const GptModelInputs& model_input, const std::string& prefix) const {
    bool force = tp_rank_ == 0 && enable_detail_log_;
    if (force) {
        RTP_LLM_LOG_INFO("%s model_input: %s", prefix.c_str(), model_input.debugString(force).c_str());
    } else {
        RTP_LLM_LOG_DEBUG("%s model_input: %s", prefix.c_str(), model_input.debugString(force).c_str());
    }
}

static void applyCacheStrideToModelInput(GptModelInputs& model_input, const CacheConfig& cache_config) {
    model_input.kv_block_stride_bytes = 0;
    model_input.kv_scale_stride_bytes = 0;
    if (cache_config.groupNums() == 1) {
        const auto& group                 = cache_config.topology().groups().front();
        model_input.kv_block_stride_bytes = group.kvBlockStrideBytes();
        model_input.kv_scale_stride_bytes = group.kvScaleStrideBytes();
    }
}

bool MtpExecutor::canEarlyReturnTargetOnlyPrefill(int64_t dp_size, bool enable_ffn_disaggregate) {
    return dp_size == 1 && !enable_ffn_disaggregate;
}

bool MtpExecutor::shouldSkipEmptyDecode(bool streams_empty, bool enable_ffn_disaggregate) {
    return streams_empty && !enable_ffn_disaggregate;
}

bool MtpExecutor::shouldSyncDecodeInputOnRank0(bool alignment_only) {
    return !alignment_only;
}

static std::shared_ptr<NormalGenerateStream> makeFakeStream(int                    max_new_tokens,
                                                            size_t                 reserved_blocks,
                                                            const ModelConfig&     model_config,
                                                            const RuntimeConfig&   runtime_config,
                                                            const ResourceContext& resource_context) {
    std::shared_ptr<GenerateInput> fake_input   = std::make_shared<GenerateInput>();
    fake_input->input_ids                       = torch::zeros({1}, torch::kInt32);
    fake_input->generate_config                 = std::make_shared<GenerateConfig>();
    fake_input->generate_config->max_new_tokens = max_new_tokens;
    fake_input->generate_config->top_k          = 1;
    fake_input->begin_time_us                   = autil::TimeUtility::currentTimeInMicroSeconds();
    fake_input->fake_query                      = true;

    auto fake_stream = std::make_shared<NormalGenerateStream>(
        fake_input, model_config, runtime_config, resource_context, nullptr, max_new_tokens);
    fake_stream->setIsFakeStream(true);
    fake_stream->setMetricsReporter(nullptr);
    fake_stream->fakeInitKVBlock(reserved_blocks);

    return fake_stream;
}

static SpeculativeExecutorStreamOutputPtr
makeFakeSPOutputBuffer(DataType data_type, size_t hidden_size, size_t vocab_size, size_t propose_step, bool is_dspark) {
    auto sp_buffer = std::make_shared<SpeculativeExecutorStreamOutput>();

    sp_buffer->propose_step = propose_step;
    if (is_dspark) {
        // A DSpARK decode round starts without a persisted proposal. The fake
        // stream mirrors that contract: only the current target-token slot is
        // present; proposal/probability/hidden tensors are produced (or bound)
        // inside the round itself.
        sp_buffer->tokens = torch::zeros({1, 1}, torch::kInt32);
        return sp_buffer;
    }

    auto fake_hidden_states = torch::zeros(
        {1, (int64_t)hidden_size}, torch::TensorOptions().dtype(dataTypeToTorchType(data_type)).device(torch::kCUDA));
    auto fake_probs =
        torch::zeros({1, (int64_t)vocab_size}, torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA));
    sp_buffer->all_probs     = fake_probs;
    sp_buffer->tokens        = torch::zeros({1, 2}, torch::kInt32);
    sp_buffer->hidden_states = fake_hidden_states;

    return sp_buffer;
}

GenerateStreamPtr MtpExecutor::createMinFakePrefillStream(int                    max_new_tokens,
                                                          const ModelConfig&     model_config,
                                                          const RuntimeConfig&   runtime_config,
                                                          const ResourceContext& resource_context) {
    return makeFakeStream(max_new_tokens, 1, model_config, runtime_config, resource_context);
}

GenerateStreamPtr MtpExecutor::createMinFakeDecodeStream(int                    max_new_tokens,
                                                         const ModelConfig&     model_config,
                                                         const RuntimeConfig&   runtime_config,
                                                         const ResourceContext& resource_context,
                                                         int                    vocab_size,
                                                         bool                   is_dspark) {
    auto fake_stream =
        makeFakeStream(max_new_tokens, 1 + max_new_tokens, model_config, runtime_config, resource_context);

    // Non-dspark: the fake SP buffer's hidden_states stands in for the
    // target's pre-output residual that the draft consumes
    // ([T, hc_mult*hidden_size]). DSpARK gets only the single target-token
    // slot; the hidden/vocab arguments are unused on that branch.
    auto sp_buffer = makeFakeSPOutputBuffer(
        model_config.data_type, model_config.hidden_size * model_config.hc_mult, vocab_size, max_new_tokens, is_dspark);

    auto new_tokens = torch::zeros({1, 1}, torch::kInt32);

    StreamUpdateInfo update_info{new_tokens,
                                 1,
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 false};

    fake_stream->update(update_info);
    fake_stream->setSPOutputBuffer(sp_buffer);
    auto seq_len = fake_stream->seqLength();

    // set device state
    auto int32_gpu          = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto accept_len_gpu     = torch::ones({1}, int32_gpu);
    auto accept_tokens_gpu  = torch::zeros({1, max_new_tokens + 1}, int32_gpu);
    auto next_seq_len_gpu   = torch::ones({1}, int32_gpu) + 1;
    auto propose_tokens_gpu = is_dspark ? torch::Tensor() : torch::zeros({1, 1}, int32_gpu);

    fake_stream->setMtpAsyncDeviceState(GenerateStream::MtpAsyncDeviceState{
        .epoch                        = 0,
        .accept_len_gpu               = std::move(accept_len_gpu),
        .accept_tokens_gpu            = std::move(accept_tokens_gpu),
        .next_seq_len_gpu             = std::move(next_seq_len_gpu),
        .propose_tokens_gpu           = std::move(propose_tokens_gpu),
        .last_hidden_states_gpu       = is_dspark ? torch::Tensor() : sp_buffer->hidden_states,
        .draft_all_probs_gpu          = is_dspark ? torch::Tensor() : sp_buffer->all_probs,
        .previous_seq_len_upper_bound = seq_len,
        .next_seq_len_upper_bound     = seq_len,
    });

    return fake_stream;
}

MtpExecutor::MtpExecutor(const EngineInitParams&                        params,
                         std::unique_ptr<ProposeModelEngineInitParams>& propose_params,
                         const std::shared_ptr<KVCacheManager>&         cache_manager,
                         MlaOpsType                                     mla_ops_type,
                         int32_t                                        kv_cache_group_num):
    Executor(),
    cache_manager_(cache_manager),
    metrics_reporter_(params.metrics_reporter),
    tps_reporter_(MetricsLoopReporter<RtpLLMTokenPSMetrics, RtpLLMTokenPSMetricsCollector>(
        params.parallelism_config.tp_rank == 0 ? metrics_reporter_ : nullptr)),
    wall_tps_reporter_(WallClockMetricsLoopReporter<RtpLLMWallClockTokenPSMetrics, RtpLLMTokenPSMetricsCollector>(
        params.parallelism_config.tp_rank == 0 ? metrics_reporter_ : nullptr)),
    role_type_(params.pd_sep_config.role_type),
    collect_metrics_stream_(cuda_graph::graphGetStreamFromPool(true)),
    target_verify_prepare_runner_(cuda_graph::graphGetStreamFromPool(true)),
    draft_prefill_prepare_runner_(cuda_graph::graphGetStreamFromPool(false)),
    spec_logits_verify_runner_(std::make_unique<SpecLogitsVerifyRunner>()),
    spec_logits_verify_async_runner_(cuda_graph::graphGetStreamFromPool(true)),
    dspark_cache_store_sync_stream_(cuda_graph::graphGetStreamFromPool(true)),
    spec_bookkeeping_runner_(cuda_graph::graphGetStreamFromPool(true)) {
    data_type_    = params.model_config_.data_type;
    hidden_size_  = params.model_config_.hidden_size * params.model_config_.hc_mult;
    propose_step_ = propose_params->gen_num_per_circle;
    RTP_LLM_CHECK_WITH_INFO(
        propose_step_ > 0, "speculative proposal width/gen_num_per_cycle must be positive, got %zu", propose_step_);
    vocab_size_                    = params.model_config_.vocab_size;
    draft_vocab_size_              = propose_params->getEngineInitParams().model_config_.vocab_size;
    is_dspark_                     = propose_params->sp_type == SP_TYPE_DSPARK;
    dspark_prefill_commit_only_    = is_dspark_ && role_type_ == RoleType::PREFILL;
    const bool dspark_prefill_fifo = dspark_prefill_commit_only_ && !params.runtime_config.use_batch_decode_scheduler
                                    && params.model_config_.model_type == "deepseek_v41";
#if USE_PPU
    const char* prefill_overlap = std::getenv("RTP_V41_PPU_PREFILL_OVERLAP");
    const auto& topology = params.parallelism_config;
    ppu_prefill_cache_store_overlap_ =
        dspark_prefill_fifo && (prefill_overlap == nullptr || std::strcmp(prefill_overlap, "1") == 0)
        && topology.tp_size == 1 && topology.dp_size == 8 && topology.ep_size == 8;
    if (ppu_prefill_cache_store_overlap_) {
        RTP_LLM_LOG_INFO("DSpARK Prefill CacheStore overlap enabled for TP1/DP8/EP8");
    }
#endif
    ppu_prefill_cross_round_overlap_ =
        dspark_prefill_fifo && (ppu_prefill_cache_store_overlap_ || usePpuCrossRoundOverlap());
    dspark_confidence_mode_        = params.sp_config.sp_dspark_confidence_mode;
    dspark_confidence_temperature_ = params.sp_config.sp_dspark_confidence_temperature;
    dspark_verify_budget_          = params.sp_config.sp_dspark_verify_budget;
    RTP_LLM_CHECK_WITH_INFO(params.sp_config.sp_dspark_verify_mode == "dense"
                                || params.sp_config.sp_dspark_verify_mode == "packed",
                            "DSpARK verify mode must be dense or packed");
    dspark_packed_verify_ = params.sp_config.sp_dspark_verify_mode == "packed";
    RTP_LLM_CHECK_WITH_INFO(dspark_confidence_mode_ == "off" || dspark_confidence_mode_ == "observe"
                                || dspark_confidence_mode_ == "bounded",
                            "Invalid DSpARK confidence mode");
    RTP_LLM_CHECK_WITH_INFO(dspark_confidence_mode_ == "off"
                                || (is_dspark_ && params.model_config_.model_type == "deepseek_v41"),
                            "DSpARK confidence requires the DeepSeek V4.1 target model");
    RTP_LLM_CHECK_WITH_INFO(dspark_confidence_mode_ == "off" || params.sp_config.sp_dspark_sample_from_anchor,
                            "DeepSeek V4.1 confidence requires sampling from anchor");
    RTP_LLM_CHECK_WITH_INFO(std::isfinite(dspark_confidence_temperature_) && dspark_confidence_temperature_ > 0,
                            "DSpARK confidence temperature must be positive and finite");
    RTP_LLM_CHECK_WITH_INFO(dspark_verify_budget_ >= -1 && dspark_verify_budget_ <= static_cast<int64_t>(propose_step_),
                            "DSpARK verify budget must be -1 or between 0 and gamma");
    RTP_LLM_CHECK_WITH_INFO(dspark_confidence_mode_ == "bounded" || dspark_verify_budget_ == -1,
                            "DSpARK verify budget requires bounded confidence mode");
    RTP_LLM_CHECK_WITH_INFO(!dspark_packed_verify_
                                || (is_dspark_ && params.model_config_.model_type == "deepseek_v41"
                                    && role_type_ == RoleType::DECODE && params.parallelism_config.tp_size == 1
                                    && dspark_confidence_mode_ == "bounded" && dspark_verify_budget_ >= 0),
                            "Packed DSpARK verification requires DeepSeek V4.1 bounded decode, TP=1, "
                            "and an explicit nonnegative verification budget");
    RTP_LLM_CHECK_WITH_INFO(params.sp_config.sp_dspark_verify_budget_mode == "fixed"
                                || params.sp_config.sp_dspark_verify_budget_mode == "adaptive",
                            "DSpARK verification budget mode must be fixed or adaptive");
    if (params.sp_config.sp_dspark_verify_budget_mode == "adaptive") {
        RTP_LLM_CHECK_WITH_INFO(dspark_packed_verify_ && dspark_confidence_mode_ == "bounded"
                                    && dspark_verify_budget_ >= 0,
                                "Adaptive DSpARK budgets require bounded packed verification and a nonnegative "
                                "cold-start budget");
        dspark_adaptive_budget_ =
            std::make_unique<speculative::DSparkAdaptiveBudget>(static_cast<int>(propose_step_), dspark_verify_budget_);
    }

    RTP_LLM_LOG_INFO("[speculative decoding] vocab_size_ = %d, draft_vocab_size_ = %d", vocab_size_, draft_vocab_size_);

    if (is_dspark_) {
        RTP_LLM_CHECK_WITH_INFO(params.parallelism_config.role_type == role_type_,
                                "DSpARK role mismatch between parallelism config (%d) and PD separation config (%d)",
                                static_cast<int>(params.parallelism_config.role_type),
                                static_cast<int>(role_type_));
        // DSpARK commit handles both replicated and byte-sharded prefill-CP
        // cache layouts after gathering the rank-local target features.
        RTP_LLM_CHECK_WITH_INFO(params.device_resource_config.enable_layer_micro_batch == 0,
                                "dspark fixed-gamma v1 does not support layer micro-batching");
        RTP_LLM_CHECK_WITH_INFO(params.sp_config.sp_dspark_mask_token_id >= 0,
                                "dspark requires sp_dspark_mask_token_id, got %ld",
                                params.sp_config.sp_dspark_mask_token_id);
        // The draft rides the standard prefill-CP split for its commit calls.
        // Its fixed-width decode-phase blocks (propose, tail commit) must stay
        // unsplit, so an enabled split is only legal on a pure prefill role:
        // colocated engines would CP-split the decode-phase blocks (and a
        // sharded-CP ring would flip geometry between commit and propose),
        // and a decode role with an enabled split method is a misconfiguration
        // (decode roles describe imported CP layout via PREFILL_CP, which is
        // not an enabled split).
        RTP_LLM_CHECK_WITH_INFO(dsparkPrefillCPRoleIsValid(params.parallelism_config.prefill_cp_config, role_type_),
                                "dspark with an enabled prefill-CP split requires the PREFILL role");
    }

    enable_detail_log_  = params.profiling_debug_logging_config.enable_detail_log;
    tp_rank_            = params.parallelism_config.tp_rank;
    parallelism_config_ = params.parallelism_config;
    if (is_dspark_ && parallelism_config_.tp_size > 1) {
        dspark_cache_store_status_ =
            torch::empty({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    }
    RTP_LLM_LOG_INFO("enable_detail_log_ = %d, tp_rank_ = %d", enable_detail_log_, tp_rank_);
    if (params.profiling_debug_logging_config.enable_model_inputs_log) {
        model_inputs_logger_ =
            std::make_shared<ModelInputsLogger>(params.parallelism_config.world_rank,
                                                params.profiling_debug_logging_config.log_file_backup_count,
                                                metrics_reporter_);
    }

    const auto initial_sampler_batch_size =
        (propose_params->gen_num_per_circle + 1)
        * static_cast<size_t>(std::max(1, params.concurrency_config.concurrency_limit));
    // Speculative decoding preallocates the expected fanout, but request-level return sequences or
    // variable beams may still increase sampler rows. Keep the safe dynamic growth path enabled.
    sampler_.reset(new Sampler(SamplerInitParams{initial_sampler_batch_size, false}));

    // Optional per-layer cache buffers from KVCacheManager::allLayerCacheBase().
    std::optional<GroupedCacheLayerLayout> kv_cache_layer_layout = std::nullopt;
    if (cache_manager && cache_manager->cacheConfig().groupNums() > 1) {
        kv_cache_layer_layout = cache_manager->allLayerCacheBase();
    }

    // Cache-backed target and draft geometry comes from their own resolved configs.
    GroupedCacheLayerLayout target_cache_layer_layout;
    GroupedCacheLayerLayout draft_cache_layer_layout;
    if (cache_manager) {
        target_cache_layer_layout = cache_manager->getMainModelGroupedCacheLayerLayout();
        draft_cache_layer_layout  = cache_manager->getMTPModuleGroupedCacheLayerLayout(0);
    }

    GptModelInitParams model_init_params(
        {params.gpt_weights,
         genModelDescription(params.model_config_, params.parallelism_config, params.eplb_config, params.moe_config),
         cache_manager ? std::make_optional(target_cache_layer_layout) : std::nullopt,
         params.model_id,
         params.parallelism_config,
         params.hw_kernel_config,
         params.profiling_debug_logging_config,
         params.runtime_config,
         params.concurrency_config,
         params.sp_config,
         params.device_resource_config,
         mla_ops_type,
         params.model_config_.max_seq_len,
         params.model_config_.hidden_size,
         cache_manager,
         std::nullopt,
         params.model_config_.hc_mult});
    model_init_params.metrics_reporter               = metrics_reporter_;
    model_init_params.quant_algo                     = params.model_config_.quant_algo;
    model_init_params.eplb_config                    = params.eplb_config;
    model_init_params.hidden_state_capture_layer_ids = selectHiddenStateCaptureLayerIds(
        HiddenStateCaptureModelRole::TARGET, role_type_, false, params.model_config_.hidden_state_capture_layer_ids);
    model_init_params.hidden_state_capture_dtype = params.model_config_.hidden_state_capture_dtype;
#if USING_CUDA || USING_ROCM
    const size_t max_reserved_step = params.sp_config.speculativeReserveStep();
    if (params.hw_kernel_config.enable_cuda_graph && model_init_params.kv_cache_layer_layout.has_value()) {
        const auto& topology = model_init_params.kv_cache_layer_layout->topology();
        RTP_LLM_CHECK_WITH_INFO(params.model_config_.max_seq_len > 0,
                                "CUDA graph max sequence length must be positive");
        const size_t max_seq_len = static_cast<size_t>(params.model_config_.max_seq_len);
        const size_t real_width =
            CudaGraphRunner::captureKernelBlockTableWidth(topology, max_seq_len, max_reserved_step);
        // MTP prefill uses one fake physical block; idle decode uses
        // 1 + max_new_tokens. Keep the conservative decode bound for target
        // verify because both roles can execute in an MTP round.
        RTP_LLM_CHECK_WITH_INFO(params.sp_config.gen_num_per_cycle >= 0,
                                "CUDA graph speculative cycle count must be non-negative");
        const size_t fake_count = std::max<size_t>(1, size_t{1} + params.sp_config.gen_num_per_cycle);
        const size_t fake_width = CudaGraphRunner::captureKernelBlockTableWidth(topology, fake_count);
        model_init_params.kernel_block_table_width = std::max(real_width, fake_width);
    }
#endif

    if (params.ffn_disaggregate_config.enable_ffn_disaggregate) {
        RTP_LLM_LOG_INFO("using ffn as service");
        enable_ffn_disaggregate_ = true;
    }

    if (!params.py_model.is_none()) {
        RTP_LLM_LOG_INFO("init executor with python model");
        model_.reset(new PyWrappedModel(
            model_init_params, params.py_model, false, true, DSparkModelRole::NONE, true, dspark_prefill_commit_only_));
    }

    const auto& cache_config = cache_manager ? cache_manager->cacheConfig() : CacheConfig();
    is_linear_attention_model_ =
        cache_config.groupNums() > 0
        && std::any_of(cache_config.topology().groups().begin(),
                       cache_config.topology().groups().end(),
                       [](const GroupBase& group) { return group.policy.group_type == CacheGroupType::LINEAR; });
    v41_async_cache_reservation_ = v41AsyncCacheReservationAllowed(
        params.model_config_.model_type, role_type_, params.parallelism_config.tp_size, is_linear_attention_model_);
    batch_stream_processor_.reset(new MtpBatchStreamProcessor(params.model_config_,
                                                              params.pd_sep_config,
                                                              params.profiling_debug_logging_config,
                                                              cache_config,
                                                              params.sp_config,
                                                              false));

    LogitsProcessorFactory::init(params.model_config_,
                                 params.grammar_config,
                                 params.sp_config.tree_decode_config,
                                 params.parallelism_config.tp_rank == 0 ? metrics_reporter_ : nullptr);
    cudaProfilerBegin();

    for (auto& mtp_params : *propose_params->mtp_model_params_) {
        auto model_params =
            GptModelInitParams({mtp_params->gpt_weights,
                                Executor::genModelDescription(mtp_params->model_config_,
                                                              mtp_params->parallelism_config,
                                                              mtp_params->eplb_config,
                                                              mtp_params->moe_config),
                                cache_manager ? std::make_optional(draft_cache_layer_layout) : std::nullopt,
                                mtp_params->model_id,
                                mtp_params->parallelism_config,
                                params.hw_kernel_config,
                                params.profiling_debug_logging_config,
                                params.runtime_config,
                                params.concurrency_config,
                                params.sp_config,
                                params.device_resource_config,
                                mla_ops_type,
                                mtp_params->model_config_.max_seq_len,
                                mtp_params->model_config_.hidden_size,
                                cache_manager,
                                std::make_optional(0),
                                mtp_params->model_config_.hc_mult});
        // Keep EPLB disabled for every draft wrapper; only the target records expert load.
        model_params.metrics_reporter = metrics_reporter_;
        model_params.quant_algo       = mtp_params->model_config_.quant_algo;
        model_params.hidden_state_capture_layer_ids =
            selectHiddenStateCaptureLayerIds(HiddenStateCaptureModelRole::DRAFT,
                                             role_type_,
                                             false,
                                             mtp_params->model_config_.hidden_state_capture_layer_ids);
        model_params.hidden_state_capture_dtype = mtp_params->model_config_.hidden_state_capture_dtype;
#if USING_CUDA || USING_ROCM
        if (params.hw_kernel_config.enable_cuda_graph && model_params.kv_cache_layer_layout.has_value()) {
            const auto& topology = model_params.kv_cache_layer_layout->topology();
            RTP_LLM_CHECK_WITH_INFO(mtp_params->model_config_.max_seq_len > 0,
                                    "draft CUDA graph max sequence length must be positive");
            const size_t max_seq_len = static_cast<size_t>(mtp_params->model_config_.max_seq_len);
            const size_t real_width =
                CudaGraphRunner::captureKernelBlockTableWidth(topology, max_seq_len, max_reserved_step);
            // Draft prefill uses one block; draft decode uses 1 + gamma.
            RTP_LLM_CHECK_WITH_INFO(params.sp_config.gen_num_per_cycle >= 0,
                                    "draft CUDA graph speculative cycle count must be non-negative");
            const size_t fake_count               = std::max<size_t>(1, size_t{1} + params.sp_config.gen_num_per_cycle);
            const size_t fake_width               = CudaGraphRunner::captureKernelBlockTableWidth(topology, fake_count);
            model_params.kernel_block_table_width = std::max(real_width, fake_width);
        }
#endif

        if (!params.py_sp_model.is_none()) {
            RTP_LLM_LOG_INFO("[speculative decoding] using py model");
            const bool enable_cuda_graph = params.hw_kernel_config.enable_cuda_graph;
            // A DSpARK PREFILL worker only seeds the draft feature KV through
            // the ordinary CP-capable prefill path and never runs the
            // fixed-width decode proposal or tail commit. Capturing those
            // graphs there only consumes graph-pool memory and can turn CP-RR
            // startup into an avoidable OOM.
            const bool draft_graph_allowed = dsparkDraftGraphAllowed(is_dspark_, role_type_);
            // PREFILL descriptors omit every proposal-only tensor, so do not
            // instantiate a PROPOSE wrapper for that graph.
            if (!dspark_prefill_commit_only_) {
                DSparkProposalGraphSampler proposal_sampler;
#if USE_PPU && USING_CUDA
                static const bool fold_proposal_sampler = readEnvFlagOnce(
                    "RTP_V41_PPU_DSPARK_FOLD_PROPOSAL_SAMPLER", "ppu-dspark-propose", "fold_sampler");
                const auto& weights = model_params.weights;
                const auto& w1 = weights.dspark_markov_w1;
                const auto& w2 = weights.dspark_markov_w2;
                if (fold_proposal_sampler && is_dspark_ && role_type_ == RoleType::DECODE
                    && enable_cuda_graph && parallelism_config_.tp_size == 1 && propose_step_ == 3
                    && params.sp_config.sp_dspark_sample_from_anchor && dspark_confidence_mode_ == "off"
                    && !weights.d2t_map.defined() && draft_vocab_size_ == vocab_size_
                    && draft_vocab_size_ < (1U << 24) && w1.defined() && w2.defined()
                    && w1.is_cuda() && w2.device() == w1.device()
                    && w1.scalar_type() == torch::kBFloat16 && w2.scalar_type() == torch::kBFloat16
                    && w1.dim() == 2 && w2.dim() == 2 && w1.size(1) == w2.size(1)
                    && w1.size(0) >= static_cast<int64_t>(draft_vocab_size_)
                    && w2.size(0) >= static_cast<int64_t>(draft_vocab_size_)) {
                    auto sampler = std::make_shared<speculative::SpeculativeSampler>(torch::Tensor(), propose_step_);
                    auto temperature = torch::full(
                        {model_params.concurrency_config.concurrency_limit}, 1.0e-6, w1.options().dtype(torch::kFloat32));
                    auto vocabulary = draft_vocab_size_;
                    proposal_sampler = [sampler, temperature, vocabulary, w1,
                                        w2 = w2.narrow(0, 0, vocabulary)](
                                           const torch::Tensor& token_ids, const torch::Tensor& logits) -> torch::Tensor {
                        constexpr int64_t query_width = 3;
                        const auto        rows        = token_ids.numel();
                        const auto        batch       = rows / query_width;
                        if (rows == 0 || rows % query_width != 0 || batch > temperature.size(0)
                            || !logits.defined() || logits.dim() != 2
                            || logits.size(0) != rows || !logits.is_contiguous()
                            || logits.scalar_type() != torch::kFloat32 || logits.device() != temperature.device()
                            || token_ids.device() != logits.device()
                            || logits.size(1) < static_cast<int64_t>(vocabulary)) {
                            return {};
                        }
                        auto anchors = token_ids.reshape({batch, query_width}).select(1, 0).contiguous();
                        return sampler->sampleDSparkDraft(
                            logits, anchors, temperature.narrow(0, 0, batch), {}, {}, w1, w2, vocabulary,
                            /*batch_all_greedy=*/true, /*force_topk=*/0, /*joint_max_top_k=*/0,
                            /*copy_token_ids=*/false).token_ids;
                    };
                }
#endif
                draft_model_.reset(new PyWrappedModel(model_params,
                                                      params.py_sp_model,
                                                      false,
                                                      false,
                                                      is_dspark_ ? DSparkModelRole::PROPOSE : DSparkModelRole::NONE,
                                                      draft_graph_allowed,
                                                      /*track_cache_store_completion=*/false,
                                                      std::move(proposal_sampler)));
            }
            // dspark use DSparkModelRole to call commit func, and token_per_bs is different
            // so another model is required
            if (enable_cuda_graph || is_dspark_) {
                RTP_LLM_LOG_INFO("[speculative decoding] creating draft prefill model");
                // Ordinary MTP captures a prefill graph. DSpARK uses a decode-graph
                // commit wrapper: gamma+1 rows per request for dense verification,
                // or budget+1 rows on average for packed verification.
                sp_prefill_draft_model_.reset(
                    new PyWrappedModel(model_params,
                                       params.py_sp_model,
                                       !is_dspark_,
                                       false,
                                       is_dspark_ ? DSparkModelRole::COMMIT : DSparkModelRole::NONE,
                                       draft_graph_allowed
                                           && !(is_dspark_ && role_type_ == RoleType::DECODE
                                                && usePpuDirectDraftKVCommit()),
                                       dspark_prefill_commit_only_));
            }
        }
        break;  // NOTE: only support one mtp model now
    }
    const auto& draft_weights = propose_params->getEngineInitParams().gpt_weights;
    d2t_map_                  = draft_model_ ? draft_model_->weights_.d2t_map : draft_weights.d2t_map;
    if (is_dspark_ && !dspark_prefill_commit_only_) {
        dspark_markov_w1_ = draft_weights.dspark_markov_w1;
        dspark_markov_w2_ = draft_weights.dspark_markov_w2;
        RTP_LLM_CHECK_WITH_INFO(dspark_markov_w1_.defined() && dspark_markov_w2_.defined(),
                                "DSpARK requires markov_w1 and markov_w2 weights");
        const int64_t padded_draft_vocab_size = (static_cast<int64_t>(draft_vocab_size_) + 127) / 128 * 128;
        RTP_LLM_CHECK_WITH_INFO(dspark_markov_w1_.is_cuda() && dspark_markov_w2_.is_cuda()
                                    && dspark_markov_w1_.dim() == 2 && dspark_markov_w2_.dim() == 2
                                    && dspark_markov_w1_.size(1) == dspark_markov_w2_.size(1)
                                    && dspark_markov_w1_.size(0) >= static_cast<int64_t>(vocab_size_)
                                    && dspark_markov_w2_.size(0) >= static_cast<int64_t>(draft_vocab_size_)
                                    && dspark_markov_w2_.size(0) <= padded_draft_vocab_size
                                    && dspark_markov_w1_.scalar_type() == dspark_markov_w2_.scalar_type(),
                                "DSpARK Markov weights must be CUDA [target_vocab,rank] and "
                                "[draft_vocab,rank] tensors with matching rank and dtype");
        dspark_markov_w2_ = dspark_markov_w2_.narrow(0, 0, static_cast<int64_t>(draft_vocab_size_));
        if (draft_vocab_size_ != vocab_size_) {
            RTP_LLM_CHECK_WITH_INFO(d2t_map_.defined() && d2t_map_.is_cuda() && d2t_map_.dim() == 1
                                        && d2t_map_.scalar_type() == torch::kInt64
                                        && d2t_map_.numel() == static_cast<int64_t>(draft_vocab_size_),
                                    "reduced-vocabulary DSpARK requires a CUDA int64 d2t map with one entry per "
                                    "draft token");
            const auto d2t_min = d2t_map_.min().item<int64_t>();
            const auto d2t_max = d2t_map_.max().item<int64_t>();
            RTP_LLM_CHECK_WITH_INFO(d2t_min >= 0 && d2t_max < static_cast<int64_t>(vocab_size_),
                                    "DSpARK d2t target ids must be in [0,%zu), got range [%ld,%ld]",
                                    vocab_size_,
                                    d2t_min,
                                    d2t_max);
        }
        if (dspark_confidence_mode_ != "off") {
            dspark_confidence_head_ = draft_weights.dspark_confidence_head;
            const int64_t expected_dim =
                static_cast<int64_t>(params.model_config_.hidden_size) + dspark_markov_w1_.size(1);
            RTP_LLM_CHECK_WITH_INFO(dspark_confidence_head_.defined() && dspark_confidence_head_.is_cuda()
                                        && dspark_confidence_head_.dim() == 2 && dspark_confidence_head_.size(0) == 1
                                        && dspark_confidence_head_.size(1) == expected_dim,
                                    "DeepSeek V4.1 confidence requires weight [1, hidden+markov_rank=%ld]",
                                    expected_dim);
            RTP_LLM_CHECK_WITH_INFO(dspark_confidence_head_.scalar_type() == torch::kBFloat16
                                        || dspark_confidence_head_.scalar_type() == torch::kFloat32,
                                    "DSpARK confidence head weight must be BF16 or FP32");
            dspark_confidence_head_ = dspark_confidence_head_.to(torch::kFloat32).contiguous();
        }
    } else if (dspark_prefill_commit_only_) {
        RTP_LLM_LOG_INFO("[speculative decoding] DSpARK PREFILL commit-only worker: skipping proposal/Markov weights");
    }
    speculative_sampler_.reset(new speculative::SpeculativeSampler(d2t_map_, propose_step_));
#if USING_CUDA
    if (is_dspark_ && draft_model_) {
        if (auto* model = dynamic_cast<PyWrappedModel*>(draft_model_.get())) {
            speculative_sampler_->prepareDSparkDraftGraphs(model->proposalLogitsBuffer(),
                                                           dspark_markov_w1_,
                                                           dspark_markov_w2_,
                                                           draft_vocab_size_,
                                                           params.hw_kernel_config.decode_capture_batch_sizes);
            if (model->proposalLogitsBuffer().defined()) {
                auto sizes = params.hw_kernel_config.decode_capture_batch_sizes;
                if (sizes.empty())
                    sizes.push_back(model->proposalLogitsBuffer().size(0) / propose_step_);
                speculative_sampler_->prepareRejectionGraphs(
                    model->proposalLogitsBuffer().device(), vocab_size_, sizes);
            }
        }
    }
#endif
    if (!is_dspark_) {
        fast_topk_sampler_.reset(new speculative::FastTopKSampler(d2t_map_));
    }

    RTP_LLM_LOG_INFO("[speculative decoding] d2t_map size: %ld", d2t_map_.defined() ? d2t_map_.numel() : 0);
}

void MtpExecutor::collectPrefillMetrics(const StreamGroups&  stream_groups,
                                        MtpMetricsCollector& metrics_collector,
                                        int64_t              schedule_time_us,
                                        int64_t              model_forward_us) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(collect_metrics)");
    auto& executor_collector = metrics_collector.executor_collector;
    auto& tps_collector      = metrics_collector.tps_collector;

    executor_collector.context_batch_size = stream_groups.totalContextBatchSize();
    executor_collector.execute_token_size = stream_groups.modelExecuteTokenSize();
    executor_collector.max_seq_len        = stream_groups.maxSeqLen();

    executor_collector.context_batch_size_when_has_context = executor_collector.context_batch_size;
    executor_collector.execute_token_size_when_has_context = executor_collector.execute_token_size;
    executor_collector.max_seq_len_when_has_context        = executor_collector.max_seq_len;
    executor_collector.model_forward_us += model_forward_us;

    int64_t tps_execute_time_us = autil::TimeUtility::currentTimeInMicroSeconds() - schedule_time_us;
    if (tps_execute_time_us <= 0) {
        tps_execute_time_us = model_forward_us;
    }

    tps_collector.addTokenSize(stream_groups.contextExecuteTokenSize(),
                               stream_groups.contextExecuteTokenSizeWithCache(),
                               0,
                               stream_groups.modelExecuteTokenSize(),
                               tps_execute_time_us);
    tps_collector.addTokenSizeByPriority(stream_groups.tokenCountsByPriority(), tps_execute_time_us);
}

/*
 * @brief mtp prefill step:
 *
 * +-----------------------------+
 * |     gather model input      |
 * +-----------------------------+
 *              |
 *              v
 * +-----------------------------+
 * |    target model forward     |
 * +-----------------------------+
 *              |
 *              v
 * +-----------------------------+
 * |     target model sample     |
 * +-----------------------------+
 *              |
 *              v
 * +-----------------------------+
 * |     update model input      |
 * +-----------------------------+
 *              |
 *              v
 * +-----------------------------+
 * |     draft model forward     |
 * +-----------------------------+
 *              |
 *              v
 * +-----------------------------+
 * |     draft model sample      |
 * +-----------------------------+
 *              |
 *              v
 * +-----------------------------+
 * |  dispatch output to streams |
 * +-----------------------------+
 *
 * @param streams
 * @return absl::Status
 */
absl::Status MtpExecutor::prefillStep(const std::list<GenerateStreamPtr>& streams,
                                      MtpMetricsCollector&                metrics_collector,
                                      int64_t                             schedule_time_us) {
    size_t total_prefix_length  = 0;
    size_t total_execute_length = 0;
    size_t total_length         = 0;
    if (at::hasCallbacks()) {
        for (const auto& stream : streams) {
            total_prefix_length += static_cast<size_t>(stream->prefixLength());
            total_execute_length += static_cast<size_t>(stream->contextLength());
            total_length += static_cast<size_t>(stream->seqLength());
        }
    }
    RTP_LLM_PROFILE_SCOPE_DYNAMIC(
        "executor.mtp.prefill_step(prefill_stream_size=%zu,total_prefix_length=%zu,total_execute_length=%zu,"
        "total_length=%zu)",
        streams.size(),
        total_prefix_length,
        total_execute_length,
        total_length);

    RtpLLMExecutorMetricsCollector& executor_collector = metrics_collector.executor_collector;

    StreamGroups      stream_groups(streams);
    GptModelInputs    model_input;
    GptModelOutputs   model_output;
    SamplerOutput     sampler_output;
    GptModelOutputs   draft_model_output;
    SamplerOutput     draft_sampler_output;
    torch::Tensor     draft_last_hidden_states;
    const bool        cp_enabled     = parallelism_config_.prefill_cp_config.is_enabled();
    const bool        alignment_only = enable_ffn_disaggregate_ && streams.empty();
    MtpTargetLogprobs target_logprobs;

    // placeholder for some tensors
    torch::Tensor                      draft_probs;
    torch::Tensor                      draft_token_ids;
    speculative::FastTopKSamplerOutput fast_topk_sampler_output;
    int64_t                            model_forward_us = 0;
    bool                               target_only      = false;

    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(gather_model_input)");
        int64_t start_time_us      = autil::TimeUtility::currentTimeInMicroSeconds();
        auto    model_input_status = batch_stream_processor_->gatherModelInput(stream_groups, buffer_holder_);
        RETURN_IF_STATUS_OR_ERROR(model_input_status);
        model_input                              = std::move(model_input_status.value());
        executor_collector.gather_model_input_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(tp_sync_input)");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        model_input.skip_run  = streams.empty() && !enable_ffn_disaggregate_;
        model_input.stop_run  = stop_requested_ && stop_requested_();
        model_input.skip_run  = model_input.skip_run || model_input.stop_run;
        tpSyncModelInputs(model_input, parallelism_config_);
        // Every CP rank acknowledges the root's ordered input frame before
        // leaving the engine loop. No model or CacheStore work follows it.
        if (model_input.stop_run) {
            flushDeferredPpuOutput();
            if (stop_observed_) {
                stop_observed_();
            }
            return absl::OkStatus();
        }
        target_only = model_input.skip_lm_head;
        if (model_input.skip_run) {
            flushDeferredPpuOutput();
            return absl::OkStatus();
        }
        executor_collector.tp_sync_input_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    metrics_collector.not_skip = true;

    const bool can_defer_prefill_output =
        ppu_prefill_cross_round_overlap_ && model_input.pd_separation && !model_input.is_fake_stream
        && std::all_of(streams.begin(), streams.end(), [](const auto& stream) {
               const auto& config = *stream->generateConfig();
               return stream->isContextStream() && stream->queryPdSep() && !config.return_logprobs
                      && !stream->isPerfTest() && !stream->hasNumBeams() && stream->currentBatchSize() == 1
                      && stream->nextBatchSize() == 1 && stream->getAllLogitsProcessorPtr().empty();
           });
    const bool defer_cache_store =
        ppu_prefill_cache_store_overlap_ && can_defer_prefill_output && !streams.empty() && !enable_ffn_disaggregate_
        && !target_only && !model_input.warmup && !model_input.capture_hidden_states
        && model_->supportsDeferredPrefillCacheStore() && sp_prefill_draft_model_
        && sp_prefill_draft_model_->supportsDeferredPrefillCacheStore();
    model_input.defer_prefill_cache_store = defer_cache_store;
    const auto retire_prefill_cache_store = [this] {
        if (std::exchange(prefill_cache_store_inflight_, false)) {
            spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
        }
    };
    if (!defer_cache_store) {
        // The fallback may use the legacy writer also held by the previous forward.
        retire_prefill_cache_store();
    }

    // Any return or exception after DSpark PD work becomes possible must drain
    // local publication state. The normal path performs the TP-wide check below
    // and disarms this fallback; unwinding deliberately avoids collectives.
    struct DSparkCacheStoreDrainGuard {
        bool       armed;
        ModelBase* target;
        ModelBase* draft;

        ~DSparkCacheStoreDrainGuard() {
            if (!armed) {
                return;
            }
            auto drain = [](ModelBase* model, const char* name) {
                if (model == nullptr) {
                    return;
                }
                try {
                    const auto error = model->waitCacheStorePublication();
                    if (!error.empty()) {
                        RTP_LLM_LOG_ERROR(
                            "DSpARK local %s cache-store drain on prefill exit failed: %s", name, error.c_str());
                    }
                } catch (const std::exception& e) {
                    RTP_LLM_LOG_ERROR("DSpARK local %s cache-store drain threw on prefill exit: %s", name, e.what());
                } catch (...) {
                    RTP_LLM_LOG_ERROR("DSpARK local %s cache-store drain threw an unknown exception on prefill exit",
                                      name);
                }
            };
            drain(target, "target");
            drain(draft, "draft");
        }

        void disarm() {
            armed = false;
        }
    } cache_store_drain_guard{is_dspark_ && model_input.pd_separation && !defer_cache_store,
                              model_.get(),
                              sp_prefill_draft_model_.get()};

    // release model input before forward
    releaseAllModelBuffers();

    // CP mutates the target input to a rank-local layout. Preserve the full
    // input so rank-local optional fields do not survive into the draft pass.
    GptModelInputs global_model_input{};
    if (cp_enabled) {
        global_model_input = model_input;
    }
    if (cp_enabled && isTpRank0() && !alignment_only) {
        global_model_input.combo_tokens  = snapshotMutableHostInput(model_input.combo_tokens, buffer_holder_);
        global_model_input.input_lengths = snapshotMutableHostInput(model_input.input_lengths, buffer_holder_);
    }

    // target model prefill
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(target_model_forward)");
        maybePrintModelInput(model_input, "prefill target model");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        model_output          = std::move(forwardModel(model_.get(), model_input, ModelInputsModelRole::TARGET));
        if (is_dspark_ && model_input.is_fake_stream) {
            // The alignment token has no draft KV to seed. The auxiliary buffer
            // may still be empty at startup or contain rows from an earlier request.
            model_output.all_hidden_states = torch::Tensor();
        } else {
            maybeOverrideLastHiddenWithMtpBuffer(
                model_output, *model_, cp_enabled ? -1 : model_input.combo_tokens.numel());
        }
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    if (target_only && !is_dspark_
        && canEarlyReturnTargetOnlyPrefill(parallelism_config_.dp_size, enable_ffn_disaggregate_)) {
        if (metrics_reporter_) {
            collectPrefillMetrics(stream_groups, metrics_collector, schedule_time_us, model_forward_us);
        }
        cudaSyncAndCheck();
        releaseAllModelBuffers();
        if (auto deferred_capture_error = model_->takeDeferredHiddenStateCaptureError();
            deferred_capture_error.has_value()) {
            for (const auto& stream : streams) {
                if (!stream->hasError()) {
                    stream->reportError(ErrorCode::EXECUTION_EXCEPTION, *deferred_capture_error);
                }
            }
            return absl::OkStatus();
        }
        if (isTpRank0()) {
            return batch_stream_processor_->dispatchPrefillOnly(stream_groups);
        }
        return absl::OkStatus();
    }

    // Prepare the draft prefill input on each TP root. Target-only MTP uses a
    // dummy sampled token solely to preserve the ordinary shifted draft shape;
    // DSpARK keeps its commit-only prompt geometry and never consumes it.
    if (isTpRank0() && !alignment_only) {
        bool update_draft_input = target_only && !is_dspark_;
        if (target_only) {
            if (!is_dspark_) {
                const auto batch_size = model_input.input_lengths.size(0);
                sampler_output.token_ids =
                    torch::zeros({batch_size, 1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));
            }
        } else {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(target_model_sample)");
            if (!model_input.is_fake_stream) {
                const auto prefill_logprob_rows = stream_groups.needReturnLogProbs() ?
                                                      collectMtpPrefillLogprobRows(stream_groups,
                                                                                   /*positions_per_batch=*/1,
                                                                                   model_output.logits.size(0)) :
                                                      std::vector<int64_t>{};
                if (!prefill_logprob_rows.empty()) {
                    // captureMtpTargetLogprobs uses an empty row vector as its
                    // identity sentinel.  Preserve that fast path only when every
                    // model row is content; an actually empty content selection
                    // is handled above by skipping capture altogether.
                    const bool every_row_is_content =
                        static_cast<int64_t>(prefill_logprob_rows.size()) == model_output.logits.size(0);
                    target_logprobs =
                        computeMtpTargetLogprobs(model_output.logits,
                                                 maxMtpActiveContentTopLogprobs(stream_groups),
                                                 static_cast<int64_t>(vocab_size_),
                                                 every_row_is_content ? std::vector<int64_t>{} : prefill_logprob_rows);
                }
                CHECK_AND_RETURN_REF(
                    sampler_input,
                    batch_stream_processor_->gatherSamplerInput(stream_groups, model_input, model_output));
                holdSamplerInputHostBuffers(buffer_holder_, sampler_input);
                sampler_output = std::move(sampler_->forward(sampler_input));
                if (target_logprobs.defined()) {
                    RTP_LLM_CHECK(sampler_output.token_ids.defined() && sampler_output.token_ids.dim() == 2);
                    RTP_LLM_CHECK_WITH_INFO(
                        sampler_output.raw_logprobs_logits.defined(),
                        "MTP prefill logprobs require the sampler's pre-processing raw logits snapshot");
                    // Sparse content capture owns an immutable [content_rows,V]
                    // copy already.  The sampler snapshot is batch-compacted by
                    // return_logprobs rather than by content phase, so it is only
                    // shape-aligned with the identity/all-content path.
                    const bool identity_capture = target_logprobs.captured_dense_row_indices.empty();
                    finalizeMtpTargetLogprobs(
                        target_logprobs,
                        sampler_output.token_ids.select(/*dim=*/1, sampler_output.token_ids.size(1) - 1),
                        identity_capture ? sampler_output.raw_logprobs_logits : torch::Tensor());
                }
                update_draft_input = !is_dspark_;
            }
        }

        // Restore all fields, including optional CP buffers, before shifting
        // the draft input and republishing the global view to every TP rank.
        if (cp_enabled) {
            model_input = std::move(global_model_input);
        }
        if (!is_dspark_ && model_input.is_fake_stream && !target_only) {
            model_input.last_hidden_states = model_output.all_hidden_states;
        }
        if (update_draft_input) {
            batch_stream_processor_->updatePrefillPostDraftModelInput(
                stream_groups, model_input, model_output, sampler_output, buffer_holder_);
        }
    }

    if (cp_enabled && (!isTpRank0() || alignment_only)) {
        model_input = std::move(global_model_input);
    }

    // draft model prefill
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(draft_model_forward)");
        // CP and DSpARK target hidden states are rank-local. Do not broadcast
        // rank 0's copy; after syncing the remaining inputs, every rank binds
        // the normalized output produced by its own target forward.
        if (cp_enabled || is_dspark_) {
            model_input.last_hidden_states = torch::Tensor();
        }
        // Hidden-state capture belongs to the target prefill only. Clear it
        // before the existing sync republishes the draft input to all TP ranks.
        model_input.capture_hidden_states = false;
        tpSyncModelInputs(model_input, parallelism_config_);
        maybePrintModelInput(model_input, "prefill post draft model");
        int64_t     start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        const auto& mtp_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
        applyCacheStrideToModelInput(model_input, mtp_cache_cfg);
        if (cp_enabled || is_dspark_) {
            model_input.last_hidden_states = model_output.all_hidden_states;
        }
        if (is_dspark_) {
            batch_stream_processor_->validatePrefillDSparkCommitInput(model_input);
            // Seeding = commit only: prompt-suffix feature rows into the
            // draft feature KV (the call keeps the target's own
            // incremental-prefill geometry; output intentionally unused).
            // Proposals are produced exclusively at the decode round head and
            // are not persisted in stream or PD state.
            RTP_LLM_CHECK_WITH_INFO(sp_prefill_draft_model_ != nullptr,
                                    "DSpARK prefill requires a draft prefill model");
            auto commit_output =
                forwardModel(sp_prefill_draft_model_.get(), model_input, ModelInputsModelRole::DRAFT_PREFILL);
            draft_model_output.finish_prefill_cache_store = std::move(commit_output.finish_prefill_cache_store);
        } else {
            draft_model_output = std::move(forwardModel(draft_model_.get(), model_input, ModelInputsModelRole::DRAFT));
        }
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    if (ppu_prefill_cross_round_overlap_ && deferred_ppu_output_) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(submit_previous_output_after_forward)");
        flushDeferredPpuOutput();
    }

    // Both next forwards now have their own writer cycles. Join the previous
    // output before reusing either writer or releasing its host staging buffers.
    retire_prefill_cache_store();
    const auto finish_cache_store = [&] {
        return finishDSparkPrefillCachePublication(model_input.pd_separation,
                                                    streams,
                                                    model_output.finish_prefill_cache_store,
                                                    draft_model_output.finish_prefill_cache_store);
    };
    const bool dspark_cache_store_ok = defer_cache_store || finish_cache_store();
    cache_store_drain_guard.disarm();
    if (!dspark_cache_store_ok || alignment_only) {
        cudaSyncAndCheck();
        releaseAllModelBuffers();
        return absl::OkStatus();
    }

    // Do not consume the target publisher error until every required draft/FFN/DP
    // alignment forward has completed. If alignment itself fails, the publisher's
    // sticky fail-closed state preserves the capture error for the next request.
    if (auto deferred_capture_error = model_->takeDeferredHiddenStateCaptureError();
        deferred_capture_error.has_value()) {
        if (defer_cache_store) {
            finish_cache_store();
        }
        if (metrics_reporter_) {
            collectPrefillMetrics(stream_groups, metrics_collector, schedule_time_us, model_forward_us);
        }
        cudaSyncAndCheck();
        releaseAllModelBuffers();
        for (const auto& stream : streams) {
            if (!stream->hasError()) {
                stream->reportError(ErrorCode::EXECUTION_EXCEPTION, *deferred_capture_error);
            }
        }
        return absl::OkStatus();
    }

    if (target_only) {
        if (metrics_reporter_) {
            collectPrefillMetrics(stream_groups, metrics_collector, schedule_time_us, model_forward_us);
        }
        cudaSyncAndCheck();
        releaseAllModelBuffers();
        if (isTpRank0()) {
            if (ppu_prefill_cross_round_overlap_ && !model_input.is_fake_stream) {
                deferPpuPrefillOutput(stream_groups, [this, stream_groups] {
                    return batch_stream_processor_->dispatchPrefillOnly(stream_groups);
                });
                return absl::OkStatus();
            }
            return batch_stream_processor_->dispatchPrefillOnly(stream_groups);
        }
        return absl::OkStatus();
    }

    if (!isTpRank0() || streams.size() == 0 || model_input.is_fake_stream) {
        fenceModelBufferRelease();
        releaseAllModelBuffers();
        return absl::OkStatus();
    }

    if (cp_enabled && !is_dspark_) {
        draft_last_hidden_states = draft_model_->getMtpLastHiddenStates(stream_groups.totalSamplerBatchSizeOut());
        RTP_LLM_CHECK_WITH_INFO(draft_last_hidden_states.defined() && draft_last_hidden_states.numel() > 0,
                                "CP MTP draft last-hidden buffer must contain per-request rows");
    } else if (!is_dspark_) {
        maybeOverrideLastHiddenWithMtpBuffer(draft_model_output, *draft_model_);
    }

    // draft model sample
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(draft_model_sample)");
        if (is_dspark_) {
            // Seeding is commit-only: there is no proposal to sample. The
            // decode worker produces the first proposal at its round head.
        } else {
            fast_topk_sampler_output       = fast_topk_sampler_->forward(draft_model_output.logits);
            draft_sampler_output.all_probs = fast_topk_sampler_output.all_probs;
            draft_sampler_output.token_ids = fast_topk_sampler_output.token_ids;
        }
    }

    // collect metrics
    if (metrics_reporter_) {
        collectPrefillMetrics(stream_groups, metrics_collector, schedule_time_us, model_forward_us);
    }

    // DSpARK Prefill seeds the draft cache and returns a single target token
    // for PD handoff. The next prompt batch needs neither token nor CPU state.
    if (can_defer_prefill_output && !target_logprobs.defined()
        && std::none_of(sampler_output.processor_errors.begin(),
                        sampler_output.processor_errors.end(),
                        [](const auto& error) { return error.has_value(); })) {
        SamplerOutput output;
        output.token_ids = sampler_output.token_ids.select(1, sampler_output.token_ids.size(1) - 1).unsqueeze(1);
        output.success = sampler_output.success;
        auto copy_done = stagePpuOutputCopy({&output.token_ids, &output.success});
        deferPpuPrefillOutput(stream_groups, [this,
                                             stream_groups,
                                             output = std::move(output),
                                             copy_done,
                                             defer_cache_store,
                                             target_finish = std::move(model_output.finish_prefill_cache_store),
                                             draft_finish = std::move(draft_model_output.finish_prefill_cache_store)] {
            copy_done->synchronize();
            if (defer_cache_store
                && !finishDSparkPrefillCachePublication(true, stream_groups.allStreams(), target_finish, draft_finish)) {
                return absl::OkStatus();
            }
            return batch_stream_processor_->dispatchPrefill(stream_groups, {{}, output}, {});
        });
        if (defer_cache_store) {
            flushDeferredPpuOutput();
            prefill_cache_store_inflight_ = true;
        }
        releaseAllModelBuffers();
        return absl::OkStatus();
    }

    // dispatch
    {
        if (defer_cache_store && !finish_cache_store()) {
            cudaSyncAndCheck();
            releaseAllModelBuffers();
            return absl::OkStatus();
        }
        RTP_LLM_PROFILE_SCOPE("executor.mtp.prefill_step(dispatch_output)");
        auto result =
            batch_stream_processor_->dispatchPrefill(stream_groups,
                                                     {std::move(model_output), std::move(sampler_output)},
                                                     {std::move(draft_model_output), std::move(draft_sampler_output)},
                                                     draft_last_hidden_states,
                                                     target_logprobs);
        RTP_LLM_LOG_DEBUG("dispatch done");

        releaseAllModelBuffers();

        return result;
    }
}

/*
+-------------------------------+
|       gather model input      |
+-------------------------------+
        |
        v
+-------------------------------+
|     draft model forward       |<------------------+
+-------------------------------+                   |
        |                                           |
        v                              +------------------------+
+-------------------------------+      |    update model input  |
|     draft model sample        |      +------------------------+
+-------------------------------+                   |
        |                                           |
        |                                           |
        +---[if steps < propose_step-1] ------------+
        |
        |
        v
+-------------------------------+
|     update model input        |
+-------------------------------+
        |
        v
+-------------------------------+
|    target model forward       |
+-------------------------------+
        |
        v
+-------------------------------+
|     target model sample       |
+-------------------------------+
        |
        v
+-------------------------------+
|      rejection sample         |
+-------------------------------+
        |
        v
+-------------------------------+
|     update model input        |
+-------------------------------+
        |
        v
+-------------------------------+
|     draft model forward       |
+-------------------------------+
        |
        v
+-------------------------------+
|      draft model sample       |
+-------------------------------+
        |
        v
+-------------------------------+
|   dispatch output to streams  |
+-------------------------------+
*/

bool MtpExecutor::PreparedDSparkRound::matches(const StreamGroups& streams) const {
    if (!inputs.sequence_lengths.defined() || epochs.size() != static_cast<size_t>(streams.size())) {
        return false;
    }
    const auto rows = streams.allStreams();
    return std::equal(rows.begin(), rows.end(), epochs.begin(), [](const auto& stream, const auto& cached) {
        return stream == cached.first.lock() && stream->getMtpAsyncDeviceState().epoch == cached.second;
    });
}

#if USE_PPU
bool MtpExecutor::PreparedDSparkVerify::matchesHistory(const torch::Tensor& history) const {
    return proposals.defined() && ((!history.defined() && !anchor_history.defined())
        || (history.defined() && anchor_history.defined() && history.device() == anchor_history.device()
            && history.scalar_type() == anchor_history.scalar_type() && history.sizes() == anchor_history.sizes()
            && history.strides() == anchor_history.strides() && history.data_ptr() == anchor_history.data_ptr()));
}

void MtpExecutor::PreparedDSparkVerify::apply(GptModelInputs& target, torch::Tensor& proposal_tokens) {
    target.combo_tokens = std::move(input.combo_tokens);
    target.combo_position_ids = std::move(input.combo_position_ids);
    target.input_lengths = std::move(input.input_lengths);
    target.sequence_lengths = std::move(input.sequence_lengths);
    target.prefix_lengths = std::move(input.prefix_lengths);
    target.lm_output_indexes = std::move(input.lm_output_indexes);
    target.last_hidden_states = torch::Tensor();
    target.engram_token_windows = std::move(input.engram_token_windows);
    target.is_target_verify = true;
    proposal_tokens = std::move(proposals);
}

static bool sameSnapshotView(const torch::Tensor& left, const torch::Tensor& right) {
    return left.defined() && right.defined() && left.device() == right.device()
           && left.scalar_type() == right.scalar_type() && left.sizes() == right.sizes()
           && left.strides() == right.strides() && left.data_ptr() == right.data_ptr();
}

bool MtpExecutor::GuardedDSparkProposal::matchesPages(const StreamGroups& streams) const {
    if (!physical.defined() || !kernel.defined() || physical.size(1) != static_cast<int64_t>(streams.size())) {
        return false;
    }
    int64_t row = 0;
    for (const auto& stream : streams.allStreams()) {
        const auto device_state = stream->getMtpAsyncDeviceState();
        if (!sameSnapshotView(device_state.next_kv_cache_block_id_gpu, physical.narrow(1, row, 1))
            || !sameSnapshotView(device_state.next_kv_cache_kernel_block_id_gpu, kernel.narrow(1, row, 1))) {
            return false;
        }
        ++row;
    }
    return true;
}

bool MtpExecutor::GuardedDSparkProposal::matchesGatheredInput(const StreamGroups& streams) const {
    if (!gathered_input || streams.isFakeStream() || streams.totalContextBatchSize() != 0
        || streams.totalBlockUpdateCopyNum() != 0 || !matchesPages(streams)) {
        return false;
    }
    const auto& history = gathered_input->engram_token_windows;
    int64_t row = 0;
    for (const auto& stream : streams.decodeStreams()) {
        const auto state = stream->getMtpAsyncDeviceState();
        if (state.cache_snapshot_upload_pending || stream->hasError() || stream->generateConfig()->isPrefillOnly()
            || stream->calculateLoss() || stream->needReturnHiddenStates()
            || (history.defined() ?
                    !sameSnapshotView(state.engram_token_window_gpu, history.narrow(0, row, 1)) :
                    state.engram_token_window_gpu.defined())) {
            return false;
        }
        ++row;
    }
    return true;
}

static torch::Tensor joinLookaheadPageRows(std::vector<torch::Tensor>& rows) {
    int64_t width = 0;
    for (const auto& row : rows) {
        width = std::max(width, row.size(2));
    }
    for (auto& row : rows) {
        if (row.size(2) < width) {
            row = at::constant_pad_nd(row, {0, width - row.size(2)}, 0);
        }
    }
    return torch::cat(rows, 1);
}

static bool growLookaheadPageTables(const StreamGroups& streams, GptModelInputs& inputs, int advance) {
    const auto& requests = streams.allStreams();
    const auto count = static_cast<int64_t>(requests.size());
    if (inputs.kv_cache_block_id.size(1) != count || inputs.kv_cache_kernel_block_id.size(1) != count
        || std::any_of(requests.begin(), requests.end(), [](const auto& stream) {
               return stream->maxBatchSize() != 1 || stream->hasNumBeams();
           })) {
        return false;
    }
    std::vector<torch::Tensor> physical, kernel;
    bool grown = false;
    for (const auto& stream : requests) {
        const auto row = static_cast<int64_t>(physical.size());
        physical.emplace_back(inputs.kv_cache_block_id.narrow(1, row, 1));
        kernel.emplace_back(inputs.kv_cache_kernel_block_id.narrow(1, row, 1));
        if (stream->tryGrowLookaheadCacheRow(advance, physical.back(), kernel.back())) {
            grown = true;
        }
    }
    if (grown) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(assemble_grown_lookahead_pages)");
        inputs.kv_cache_block_id = joinLookaheadPageRows(physical);
        inputs.kv_cache_kernel_block_id = joinLookaheadPageRows(kernel);
    }
    return grown;
}
#endif

absl::Status MtpExecutor::decodeStep(const std::list<GenerateStreamPtr>& streams,
                                     MtpMetricsCollector&                metrics_collector) {
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.decode_step(decode_stream_size=%zu)", streams.size());

    RtpLLMExecutorMetricsCollector& executor_collector = metrics_collector.executor_collector;

    GptModelInputs  model_input;
    GptModelOutputs model_output;
    GptModelOutputs draft_prefill_model_output;

    SamplerOutput                            draft_sampler_output;
    speculative::SpeculativeSamplerOutput    speculative_sampler_output;
    torch::Tensor                            next_history;
    torch::Tensor                            next_physical_pages, next_kernel_pages;
    MtpBatchStreamProcessor::DSparkRoundState prepared_next_round;
    bool                                     accept_packet_ready = false;
    const auto has_output_counts_for_metrics = [&] {
        return metrics_reporter_ && dspark_confidence_mode_ == "off"
               && !draft_sampler_output.confidence_rates.defined()
               && speculative_sampler_output.accept_len_cpu.defined()
               && speculative_sampler_output.accept_len_cpu.device().is_cpu();
    };
    MtpTargetLogprobs                        target_logprobs;
    std::shared_ptr<MtpTargetLogprobs>         early_target_logprobs_finalize_state;

    // Placeholders shared across draftModelDecode and the post-rejection update.
    torch::Tensor              draft_token_probs_d_t;
    torch::Tensor              hidden_states_d_t;
    torch::Tensor              draft_token_ids_t;
    torch::Tensor              spec_token_ids_t;
    std::vector<torch::Tensor> draft_probs_list;
    torch::Event               accept_len_ready_event = cuda_graph::makeGraphEvent();
    auto                       spec_logits_result     = std::make_shared<SpecLogitsVerifyRunner::LaunchResult>();
    int64_t                    model_forward_us       = 0;

    // Stream-async events are recorded on the main stream as soon as tensors
    // become valid. rejection_event guards accept_len/tokens D2H; draft_event
    // guards all_probs cloning. They stay null when stream-async is off.
    std::shared_ptr<torch::Event> rejection_event;
    std::shared_ptr<torch::Event> draft_event;
    std::shared_ptr<torch::Event> device_kv_ready;
    std::function<std::shared_ptr<torch::Event>()> deferred_verify;
    std::function<void()> before_target_replay;
    int simulated_count = 0;
    bool                          prev_bookkeeping_synced_for_spec_logits = false;
    bool                          spec_logits_async_launched              = false;
    bool                          spec_logits_processor_present           = false;
    const bool                    alignment_only                          = enable_ffn_disaggregate_ && streams.empty();
#if USE_PPU
    const bool direct_draft_commit =
        is_dspark_ && role_type_ == RoleType::DECODE && usePpuDirectDraftKVCommit();
    torch::Tensor direct_draft_accepted_rows;
    static const bool zero_overhead = readEnvFlagOnce(
        "RTP_V41_PPU_ZERO_OVERHEAD_SCHEDULER", "ppu-dspark-scheduler", "zero_overhead");
    int64_t lookahead_eos = -1;
    const bool dp_ep_span_world = CudaGraphRunner::dpAndEpSpanWorld(parallelism_config_);
    const bool guard_this_role = zero_overhead && usePpuCrossRoundOverlap() && usePpuOverlapScheduler()
                                 && useDeviceInput() && useStreamAsync() && v41_async_cache_reservation_
                                 && role_type_ == RoleType::DECODE && parallelism_config_.tp_size == 1
                                 && dp_ep_span_world && parallelism_config_.pp_size == 1
                                 && !enable_ffn_disaggregate_ && is_dspark_
                                 && propose_step_ == 3 && !dspark_packed_verify_ && !is_linear_attention_model_
                                 && dspark_confidence_mode_ == "off";
    auto* proposal_vote_model = guard_this_role ? dynamic_cast<PyWrappedModel*>(model_.get()) : nullptr;
    RTP_LLM_CHECK(!guard_this_role || proposal_vote_model);
    std::optional<GptModelInputs> next_proposal_base;
    std::optional<GptModelInputs> next_gathered_input;
    AttentionPrepareGuard prepared_target;
    bool exact_gathered_input = false;
    bool local_snapshot_matches = false;
    bool common_proposal_bucket = true;
#else
    constexpr bool guard_this_role = false;
#endif
    bool target_buffers_released = false;

    // StreamGroups snapshots scheduling metadata. Wait for any mutable
    // bookkeeping/KV-swap state that has not yet reached a safe snapshot.
    waitPreviousBookkeepingBeforeStreamPreparation(streams);
    StreamGroups stream_groups(streams);

    struct OverlapForwardLease {
        std::list<GenerateStreamPtr> streams;
        bool dispatched_async = false;

        ~OverlapForwardLease() {
            if (!streams.empty() && !dispatched_async) {
                // The synchronous fallback has no worker to own the current
                // round's final KV users. Drain them before recycling pages.
                try {
                    cuda_graph::graphGetCurrentStream().synchronize();
                } catch (const std::exception& error) {
                    RTP_LLM_LOG_ERROR("DSpARK Decode KV drain failed: %s", error.what());
                }
            }
            for (const auto& stream : streams) {
                stream->decPendingAsyncBookkeepingAndMaybeRelease();
            }
        }
    } forward_lease;
#if USE_PPU
    if (proposal_vote_model && ppu_verify_ready_ && deferred_ppu_output_
        && prepared_dspark_round_.matches(stream_groups) && guarded_dspark_proposal_.matchesGatheredInput(stream_groups)) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(reuse_guarded_gathered_input)");
        exact_gathered_input = true;
        // These placeholders were gathered for the same snapshot-only batch.
        // The predecessor's deferred output holds its pages and has not started.
        model_input = std::move(*guarded_dspark_proposal_.gathered_input);
        guarded_dspark_proposal_.gathered_input.reset();
        for (const auto& stream : stream_groups.decodeStreams()) {
            stream->step();
        }
    } else
#endif
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(gather_model_input)");
        int64_t start_time_us      = autil::TimeUtility::currentTimeInMicroSeconds();
        auto    model_input_status = alignment_only ?
                                         batch_stream_processor_->gatherModelInput(stream_groups, buffer_holder_) :
                                         batch_stream_processor_->gatherDecodeModelInput(stream_groups, buffer_holder_);
        RETURN_IF_STATUS_OR_ERROR(model_input_status);
        model_input = std::move(model_input_status.value());
        executor_collector.gather_model_input_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }
    // Engram gathers can join previous bookkeeping when a stream has no device
    // snapshot yet. Pin this round only after that join, before replay or
    // dispatch of a deferred output can hand the KV pages to another request.
    if (usePpuCrossRoundOverlap() && (deferred_ppu_output_ || guard_this_role)) {
        forward_lease.streams = streams;
        for (const auto& stream : forward_lease.streams) {
            stream->incPendingAsyncBookkeeping();
        }
    }
#if USE_PPU
    if (is_dspark_) {
        // D's verify/commit is local continuation, never a new P publication.
        // request_id below is for transaction identity, not CacheStore work.
        model_input.pd_separation = false;
    }
    struct PpuVerifyAbortGuard {
        ModelBase* model;
        ~PpuVerifyAbortGuard() {
            if (model) {
                try {
                    model->abortSpeculativeForward();
                } catch (const std::exception& error) {
                    RTP_LLM_LOG_ERROR("PPU speculative abort failed: %s", error.what());
                } catch (...) {
                    RTP_LLM_LOG_ERROR("PPU speculative abort failed with unknown exception");
                }
            }
        }
    } ppu_verify_abort_guard{nullptr};
#endif
    const auto engram_anchor_windows = model_input.engram_token_windows;

    auto wait_for_previous_publication = [&] {
        auto ready = std::exchange(ppu_verify_ready_, {});
        if (ppu_verify_publication_.valid()) {
            // Input assembly can use immutable snapshots. Model execution and
            // its abort guard need exclusive access to the Verify transaction.
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(wait_previous_verify_publication)");
            if (deferred_ppu_publication_) {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(publish_verify_on_engine)");
                std::exchange(deferred_ppu_publication_, {})();
            }
            auto publication = std::exchange(ppu_verify_publication_, {});
            ready = publication.get();
        }
        if (ready) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(wait_published_kv_event)");
            ready->block(cuda_graph::graphGetCurrentStream());
        }
    };

    if (isTpRank0() && shouldSyncDecodeInputOnRank0(alignment_only)) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(tp_sync_input_rank0)");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        // Only rank 0 owns real streams. Publish the empty-step decision through
        // tpSyncModelInputs so every TP rank enters and leaves the same collective.
        model_input.skip_run = shouldSkipEmptyDecode(streams.empty(), enable_ffn_disaggregate_);
        if (model_input.skip_run) {
            flushDeferredPpuOutput();
            tpSyncModelInputs(model_input, parallelism_config_);
            return absl::OkStatus();
        }
        executor_collector.tp_sync_input_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    metrics_collector.not_skip = true;

    if (alignment_only) {
        flushDeferredPpuOutput();
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(alignment_only_tp_sync)");
        tpSyncModelInputs(model_input, parallelism_config_);
        if (model_input.skip_run) {
            return absl::OkStatus();
        }
        wait_for_previous_publication();
#if USE_PPU
        ppu_verify_abort_guard.model = is_dspark_ ? model_.get() : nullptr;
#endif
        releaseAllModelBuffers();
        return runDecodeAlignmentOnly(model_input);
    }

    // TODO(yinzhi): consider beam search & lora

    MtpBatchStreamProcessor::DSparkRoundState         dspark_round_state;
    MtpBatchStreamProcessor::DSparkPackedTargetLayout packed_target_layout;
    DSparkVerifyPlan                                  dspark_verify_plan;
    size_t                                            batch_size = 0;

    if (is_dspark_) {
        // Proposal and target verification are two model phases with different
        // token widths and cache roles. Keep the target gather output intact;
        // both inputs are derived from one immutable round state on rank 0.
        // TP synchronization broadcasts numeric payloads in canonical tag
        // order; every rank must retain its configured group identities.
        GptModelInputs proposal_input = model_input;
        std::optional<GptModelOutputs> queued_proposal;
#if USE_PPU
        PreparedDSparkVerify queued_verify;
#endif
        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_dspark_proposal_and_tp_sync)");
            if (isTpRank0()) {
                auto prepared = std::exchange(prepared_dspark_round_, {});
                const bool same_round = prepared.matches(stream_groups);
#if USE_PPU
                if (proposal_vote_model) {
                    auto previous = std::exchange(guarded_dspark_proposal_, {});
                    // Every EP rank votes once, including idle ranks. A matching prepared round is
                    // published only after this rank read a successful paired KV receipt. Unanimous
                    // reuse therefore also proves the preceding device MAX was zero, without
                    // transferring its result to the host or waiting for a second device event.
                    const bool reuse = same_round
                                       && (previous.output.logits.defined() || previous.output.dspark_draft_tokens.defined())
                                       && (!previous.output.dspark_draft_tokens.defined() || isFixedGreedyProposal(stream_groups))
                                       && previous.matchesPages(stream_groups);
                    const int64_t rows = model_input.is_fake_stream ? 0 : stream_groups.size();
                    const bool can_use_staged_attention = reuse && exact_gathered_input
                        && previous.verify.install_attention
                        && previous.verify.matchesHistory(model_input.engram_token_windows);
                    bool vote_published = false;
                    if (exact_gathered_input && reuse && !useAsyncPrepare()
                        && previous.output.dspark_draft_tokens.defined()
                        && previous.verify.matchesHistory(model_input.engram_token_windows)) {
                        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(publish_schedule_for_verify)");
                        vote_published = proposal_vote_model->tryPublishLookaheadSchedule(reuse, rows);
                    }
                    if (vote_published && !can_use_staged_attention) {
                        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_verify_during_schedule_vote)");
                        // The retained snapshot fixes this rank's Verify metadata. No graph replay
                        // or KV write happens until the schedule exchange has completed.
                        try {
                            proposal_vote_model->releaseBuffers();
                            target_buffers_released = true;
                            auto inputs = model_input;
                            auto verify = previous.verify;
                            torch::Tensor proposals;
                            verify.apply(inputs, proposals);
                            ensureModelInputsOnCuda(inputs, "decode.prepare_verify_during_schedule_vote");
                            applyCacheStrideToModelInput(inputs, cache_manager_->cacheConfig());
                            prepared_target.model = proposal_vote_model;
                            proposal_vote_model->prepareAttentionInputs(
                                inputs, /*skip_forward_event_sync=*/true, nullptr, /*defer_graph_prepare=*/true);
                        } catch (const std::exception& error) {
                            prepared_target.discard();
                            RTP_LLM_LOG_WARNING("Early DSpARK Verify attention preparation failed: %s", error.what());
                        }
                    }
                    const auto [reuse_agreed, common_bucket] = [&] {
                        if (vote_published) {
                            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(collect_schedule_for_verify)");
                            return proposal_vote_model->collectLookaheadSchedule();
                        }
                        return proposal_vote_model->agreeLookaheadSchedule(reuse, rows);
                    }();
                    if (!reuse_agreed || !common_bucket) {
                        prepared_target.discard();
                    } else if (can_use_staged_attention) {
                        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(use_staged_verify_attention)");
                        std::exchange(previous.verify.install_attention, {})();
                        prepared_target.model = proposal_vote_model;
                    }
                    common_proposal_bucket = common_bucket;
                    local_snapshot_matches = reuse_agreed;
                    if (previous.physical.defined()) {
                        auto* draft = dynamic_cast<PyWrappedModel*>(draft_model_.get());
                        RTP_LLM_CHECK(draft);
                        if (reuse_agreed && previous.output.dspark_draft_tokens.defined()) {
                            before_target_replay = [draft] {
                                draft->joinGuardedProposalSubmission(/*require_replay=*/true);
                                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(consume_guarded_draft_for_verify)");
                            };
                        } else {
                            draft->joinGuardedProposalSubmission(reuse_agreed);
                        }
                    }
                    if (reuse_agreed) {
                        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(reuse_guarded_draft_graph)");
                        queued_proposal = std::move(previous.output);
                        queued_verify = std::move(previous.verify);
                    }
                }
#endif
                if (same_round) {
                    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(reuse_prepared_draft_round)");
                    dspark_round_state = std::move(prepared.inputs);
                    dspark_round_state.engram_windows = model_input.engram_token_windows;
                } else {
                    dspark_round_state =
                        batch_stream_processor_->buildDSparkRoundState(stream_groups, model_input, buffer_holder_);
                }
                batch_stream_processor_->prepareDSparkProposeModelInput(
                    dspark_round_state, proposal_input, buffer_holder_);
                ensureModelInputsOnCuda(proposal_input, "decode.prepare_dspark_proposal");
            }
            tpSyncModelInputs(proposal_input, parallelism_config_);
            if (proposal_input.skip_run) {
                flushDeferredPpuOutput();
                return absl::OkStatus();
            }
            ensureModelInputsOnCuda(proposal_input, "decode.dspark_proposal_after_tp_sync");
        }
        batch_size = proposal_input.input_lengths.size(0);
#if USE_PPU
        if (guard_this_role && common_proposal_bucket && CudaGraphRunner::isGuardedProposalBucket(batch_size)
            && !proposal_input.is_fake_stream && !proposal_input.warmup
            && !proposal_input.pd_separation && !proposal_input.capture_hidden_states
            && !proposal_input.need_all_hidden_states
            && (!proposal_input.multimodal_features || proposal_input.multimodal_features->empty())
            && (!proposal_input.kv_cache_update_mapping.defined() || !proposal_input.kv_cache_update_mapping.numel())
            && proposal_input.kv_cache_block_id.defined() && proposal_input.kv_cache_block_id.is_cuda()
            && proposal_input.kv_cache_block_id.dim() == 3
            && proposal_input.kv_cache_block_id.size(1) == static_cast<int64_t>(batch_size)
            && proposal_input.kv_cache_kernel_block_id.defined() && proposal_input.kv_cache_kernel_block_id.is_cuda()
            && proposal_input.kv_cache_kernel_block_id.dim() == 3
            && proposal_input.kv_cache_kernel_block_id.size(1) == static_cast<int64_t>(batch_size)) {
            next_proposal_base = proposal_input;
            if (local_snapshot_matches && stream_groups.totalContextBatchSize() == 0
                && stream_groups.totalBlockUpdateCopyNum() == 0 && !model_input.need_all_logits
                && !model_input.need_all_hidden_states && !model_input.skip_lm_head) {
                next_gathered_input = model_input;
            }
        }
#endif

        AttentionPrepareGuard prepared_proposal;
#if USE_PPU
        static const bool prepare_proposal_during_publication = readEnvFlagOnce(
            "RTP_V41_PPU_DSPARK_PREPARE_PROPOSAL_DURING_PUBLICATION", "ppu-dspark-propose", "early_metadata");
        if (!queued_proposal && prepare_proposal_during_publication && (ppu_verify_publication_.valid() || ppu_verify_ready_)
            && role_type_ == RoleType::DECODE && parallelism_config_.tp_size == 1 && !useAsyncPrepare()
            && !proposal_input.warmup && !proposal_input.is_fake_stream && !proposal_input.pd_separation) {
            if (auto* proposal_model = dynamic_cast<PyWrappedModel*>(draft_model_.get())) {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_proposal_during_publication)");
                // The separate Proposal wrapper builds metadata from the new
                // input snapshot. It reads KV payload only when forward replays
                // its Graph, which remains ordered behind the publication event.
                proposal_model->releaseBuffers();
                proposal_input.is_target_verify = true;
                applyCacheStrideToModelInput(proposal_input, cache_manager_->getMTPModuleCacheConfig(0));
                prepared_proposal.model = proposal_model;
                proposal_model->prepareAttentionInputs(
                    proposal_input, /*skip_forward_event_sync=*/true, nullptr, /*defer_graph_prepare=*/true);
            }
        }
#endif
        const auto enter_proposal = [&] {
            wait_for_previous_publication();
#if USE_PPU
            ppu_verify_abort_guard.model = model_.get();
#endif
            releaseAllModelBuffers(prepared_proposal.model, target_buffers_released);
        };
        std::function<void()> wait_for_proposal_kv;
#if USE_PPU
        static const bool prepare_graph_before_publication = readEnvFlagOnce(
            "RTP_V41_PPU_DSPARK_PREPARE_GRAPH_BEFORE_PUBLICATION", "ppu-dspark-propose", "early_graph_inputs");
        if (prepare_graph_before_publication && prepared_proposal.model
            && batch_size > 0 && propose_step_ == 3 && !dspark_packed_verify_) {
            wait_for_proposal_kv = [&] {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(proposal_kv_fence_after_graph_prepare)");
                enter_proposal();
            };
        }
#endif
        if (!wait_for_proposal_kv) {
            enter_proposal();
        }

        // Packed lengths are produced by this round's proposal. Preparing
        // fixed-width metadata before they exist would bind the wrong request
        // boundaries. The late KV fence only runs with async target preparation off.
        if (!dspark_packed_verify_ && !wait_for_proposal_kv) {
            launchTargetVerifyPrepareAsync(proposal_input, batch_size);
        }
        dspark_verify_plan = runDSparkProposal(
            proposal_input, stream_groups, dspark_round_state, draft_sampler_output, model_forward_us,
            wait_for_proposal_kv, queued_proposal ? &*queued_proposal : nullptr);

        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_dspark_target_and_tp_sync)");
            if (isTpRank0()) {
                if (dspark_packed_verify_ && dspark_verify_plan.draft_budget >= 0
                    && !draft_sampler_output.valid_draft_lengths.defined()) {
                    packed_target_layout = batch_stream_processor_->prepareDSparkBoundedTargetVerifyModelInput(
                        dspark_round_state,
                        model_input,
                        draft_sampler_output.token_ids,
                        draft_sampler_output.confidence_rates,
                        dspark_verify_plan.stable_order,
                        dspark_verify_plan.draft_budget,
                        buffer_holder_,
                        draft_sampler_output.valid_draft_lengths,
                        &draft_sampler_output.token_ids);
                } else if (dspark_packed_verify_ && draft_sampler_output.valid_draft_lengths.defined()) {
                    packed_target_layout = batch_stream_processor_->prepareDSparkPackedTargetVerifyModelInput(
                        dspark_round_state,
                        model_input,
                        draft_sampler_output.token_ids,
                        draft_sampler_output.valid_draft_lengths,
                        dspark_verify_plan.draft_budget,
                        buffer_holder_,
                        &draft_sampler_output.token_ids);
                }
#if USE_PPU
                else if (queued_verify.matchesHistory(dspark_round_state.engram_windows)) {
                    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(reuse_lookahead_verify_input)");
                    queued_verify.apply(model_input, draft_sampler_output.token_ids);
                }
#endif
                else {
                    batch_stream_processor_->prepareDSparkTargetVerifyModelInput(dspark_round_state,
                                                                                 model_input,
                                                                                 draft_sampler_output.token_ids,
                                                                                 buffer_holder_,
                                                                                 &draft_sampler_output.token_ids);
                }
                model_input.is_packed_target_verify = packed_target_layout.packed_to_dense.defined();
                // Logits processors and rejection sampling retain the physical
                // gamma stride. Only the model/feature-commit rows are packed.
                draft_token_ids_t = packed_target_layout.dense_tokens.defined() ?
                                        packed_target_layout.dense_tokens :
                                        model_input.combo_tokens.reshape({static_cast<int64_t>(batch_size),
                                                                          static_cast<int64_t>(propose_step_ + 1)});
                ensureModelInputsOnCuda(model_input, "decode.prepare_dspark_target_verify");
            }
            applyCacheStrideToModelInput(model_input, cache_manager_->cacheConfig());
            tpSyncModelInputs(model_input, parallelism_config_);
            ensureModelInputsOnCuda(model_input, "decode.dspark_target_verify_after_tp_sync");
        }
#if USE_PPU
        if (role_type_ == RoleType::DECODE && parallelism_config_.tp_size == 1 && parallelism_config_.dp_size > 1
            && !dspark_packed_verify_ && !proposal_input.warmup && !useAsyncPrepare()) {
            static const bool early_verify_vote = readEnvFlagOnce(
                "RTP_V41_PPU_DSPARK_EARLY_VERIFY_VOTE", "ppu-dspark-verify", "early_verify_vote");
            if (early_verify_vote) {
                if (auto* target = dynamic_cast<PyWrappedModel*>(model_.get())) {
                    // Proposal and Verify input kernels are already queued.
                    // Vote while they run and include collective-only ranks.
                    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(start_verify_host_vote)");
                    target->startDSparkVerifyHostVote(
                        proposal_input.is_fake_stream ? 0 : proposal_input.combo_tokens.numel());
                }
            }
        }
#endif
        if (dspark_packed_verify_) {
            // The proposal has now fixed the live request lengths. Preserve
            // that immutable geometry while preparing on the auxiliary stream.
            launchTargetVerifyPrepareAsync(model_input, batch_size, /*geometry_ready=*/true);
        }
    } else {
        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_decode_input_and_tp_sync)");
            model_input.is_target_verify = false;
            if (isTpRank0()) {
                if (propose_step_ == 1) {
                    batch_stream_processor_->prepareOneStepSpecDecodeModelInput(
                        stream_groups, model_input, buffer_holder_);
                } else {
                    batch_stream_processor_->prepareDecodeDraftModelInput(stream_groups, model_input, buffer_holder_);
                }
                ensureModelInputsOnCuda(model_input, "decode.prepare_decode_input");
            }
            tpSyncModelInputs(model_input, parallelism_config_);
            if (model_input.skip_run) {
                return absl::OkStatus();
            }
            ensureModelInputsOnCuda(model_input, "decode.after_tp_sync");
        }
        batch_size = model_input.input_lengths.size(0);

        releaseAllModelBuffers();
        launchTargetVerifyPrepareAsync(model_input, batch_size);
        if (propose_step_ > 1) {
            RTP_LLM_LOG_DEBUG("[MTP decode] draftModelDecode start");
            draftModelDecode(model_input, stream_groups, draft_probs_list, draft_token_ids_t, model_forward_us);
            RTP_LLM_LOG_DEBUG("[MTP decode] draftModelDecode end");
        }
    }

    spec_logits_processor_present = isTpRank0() && !model_input.is_fake_stream && hasSpecLogitsProcessor(streams);

    auto&      sp_metrics        = metrics_collector.sp_engine_collector;
    const bool measure_main_wait = useStreamAsync() && isTpRank0() && !model_input.is_fake_stream;
    if (measure_main_wait) {
        sp_metrics.main_thread_wait_bookkeeping_us = 0;
        sp_metrics.main_thread_wait_spec_verify_us = 0;
    }
    // These joins run on normal_engine_loop. Measure only its remaining host
    // wait, not the worker's full task duration or CUDA stream completion.
    auto sync_previous_bookkeeping = [&] {
        const auto start = std::chrono::steady_clock::now();
        spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
        if (measure_main_wait) {
            sp_metrics.main_thread_wait_bookkeeping_us +=
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
        }
    };

    auto draft_tokens_ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    draft_tokens_ready_event->record(cuda_graph::graphGetCurrentStream());

    auto launch_spec_logits_verify_async = [&](torch::Tensor                 draft_tokens,
                                               std::shared_ptr<torch::Event> tokens_ready_event) {
        if (useStreamAsync() && useDropBroadSync()) {
            RTP_LLM_PROFILE_SCOPE_DYNAMIC(
                "executor.mtp.decode_step(wait_prev_bookkeeping_pre_spec_logits,stream_count=%zu)", streams.size());
            sync_previous_bookkeeping();
            stream_groups                           = StreamGroups(streams);
            prev_bookkeeping_synced_for_spec_logits = true;
        }

        auto spec_streams = streams;
        spec_logits_verify_async_runner_.launch([this,
                                                 spec_streams       = std::move(spec_streams),
                                                 draft_tokens       = std::move(draft_tokens),
                                                 tokens_ready_event = std::move(tokens_ready_event),
                                                 spec_logits_result]() mutable {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(spec_logits_verify_async_worker)");
            try {
                *spec_logits_result =
                    buildSpecLogitsVerifyInline(spec_streams, draft_tokens, std::move(tokens_ready_event));
            } catch (const std::exception& e) {
                RTP_LLM_LOG_ERROR("spec logits async worker failed: %s", e.what());
                throw;
            } catch (...) {
                RTP_LLM_LOG_ERROR("spec logits async worker failed with unknown exception");
                throw;
            }
        });
        spec_logits_async_launched = true;
    };

    // Launch draft-prefill prepare BEFORE target verify forward so it overlaps
    // with target verify GPU work instead of running serially after it. Sync
    // on this prepare happens just before draft_model_forward below.
    // DSpARK commit reuses the verify token/length geometry verbatim. Only its
    // rank-local feature tensor is bound after target forward, so attention
    // preparation can overlap target verification just like ordinary MTP.
    launchDraftPrefillPrepareAsync(model_input);

    {
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        if (is_dspark_ && isTpRank0()) {
            // The owner freezes this round's total before proposal. A full-width
            // fallback still verifies gamma drafts per request; tensor sizes are
            // host metadata, so tracing never reads device lengths or waits on GPU.
            const int64_t total_draft_budget = dspark_verify_plan.draft_budget >= 0 ?
                                                   dspark_verify_plan.draft_budget :
                                                   static_cast<int64_t>(batch_size * propose_step_);
            RTP_LLM_PROFILE_SCOPE_DYNAMIC(
                "executor.mtp.dspark_target_verify_budget(confidence_mode=%s,budget_mode=%s,"
                "avg_draft_budget_per_request=%ld,total_draft_budget=%ld,batch=%zu,query_rows=%ld,packed=%d,fake=%d)",
                dspark_confidence_mode_.c_str(),
                dspark_adaptive_budget_ ? "adaptive" : "fixed",
                batch_size ? total_draft_budget / static_cast<int64_t>(batch_size) : 0,
                total_draft_budget,
                batch_size,
                model_input.combo_tokens.numel(),
                model_input.is_packed_target_verify,
                model_input.is_fake_stream);
            model_output = runTargetVerifyForward(model_input, stream_groups, before_target_replay);
        } else {
            model_output = runTargetVerifyForward(model_input, stream_groups);
        }
        maybeOverrideLastHiddenWithMtpBuffer(model_output, *model_, model_input.combo_tokens.numel());
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    if (usePpuCrossRoundOverlap() && deferred_ppu_output_) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(submit_previous_output_after_verify)");
        flushDeferredPpuOutput();
    }

#if USE_PPU
    struct PrivateDraftCommitGuard {
        PyWrappedModel*              model = nullptr;
        std::shared_ptr<torch::Event> ready;
        std::optional<GptModelInputs> inputs;
        bool                         staged = false;

        void join() {
            if (ready) {
                ready->block(cuda_graph::graphGetCurrentStream());
                ready.reset();
            }
        }

        ~PrivateDraftCommitGuard() {
            if (model != nullptr) {
                try {
                    join();
                    model->abortPrivateDraftCommit();
                } catch (const std::exception& e) {
                    RTP_LLM_LOG_ERROR("DSpARK private draft cleanup failed: %s", e.what());
                } catch (...) {
                    RTP_LLM_LOG_ERROR("DSpARK private draft cleanup failed");
                }
            }
        }
    } private_draft_commit;
    struct DraftAttentionPrepareGuard {
        PyWrappedModel* model = nullptr;
        ~DraftAttentionPrepareGuard() {
            if (model != nullptr) {
                model->discardPreparedAttentionInputs();
            }
        }
    } draft_attention_prepare;
    if (is_dspark_ && role_type_ == RoleType::DECODE && parallelism_config_.tp_size == 1
        && sp_prefill_draft_model_ && !useAsyncPrepare() && !model_input.warmup && !model_input.is_fake_stream
        && !model_input.is_packed_target_verify && !model_input.pd_separation) {
        auto* draft = dynamic_cast<PyWrappedModel*>(sp_prefill_draft_model_.get());
        static const bool use_private_draft_kv = readEnvFlagOnce(
            "RTP_V41_PPU_DSPARK_PRIVATE_DRAFT_KV", "ppu-dspark-commit", "private_draft_kv");
        if (use_private_draft_kv && draft != nullptr && (!useStreamAsync() || usePpuOverlapScheduler())
            && !useAsyncDeviceState()
            && batch_size > 0 && propose_step_ == 3
            && model_input.combo_tokens.numel() == static_cast<int64_t>(batch_size) * 4
            && model_input.request_id.defined() && model_input.request_id.numel() == static_cast<int64_t>(batch_size)) {
            auto main_stream  = cuda_graph::graphGetCurrentStream();
            auto draft_stream = draft_prefill_prepare_runner_.stream();
            if (draft_stream != static_cast<torch::Stream>(main_stream)) {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(draft_model_forward)");
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(stage_private_draft_kv)");
                auto& commit_input = private_draft_commit.inputs.emplace(model_input);
                batch_stream_processor_->updateDecodePostDSparkCommitInput(
                    commit_input, model_output.all_hidden_states, batch_size);
                applyCacheStrideToModelInput(commit_input, cache_manager_->getMTPModuleCacheConfig(0));
                ensureModelInputsOnCuda(commit_input, "decode.stage_private_draft_kv");
                auto input_ready = cuda_graph::makeGraphEvent();
                input_ready.record(main_stream);
                auto stage_ready = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
                private_draft_commit.model = draft;
                {
                    cuda_graph::GraphStreamGuard guard(cuda_graph::toGraphStream(draft_stream));
                    input_ready.block(draft_stream);
                    try {
                        private_draft_commit.staged = direct_draft_commit ?
                            draft->directDraftKVCommit(commit_input, propose_step_ + 1) :
                            draft->tryStagePrivateDraftCommit(commit_input);
                    } catch (...) {
                        stage_ready->record(draft_stream);
                        private_draft_commit.ready = stage_ready;
                        throw;
                    }
                    stage_ready->record(draft_stream);
                }
                private_draft_commit.ready = stage_ready;
                if (!private_draft_commit.staged) {
                    private_draft_commit.join();
                    draft->abortPrivateDraftCommit();
                    private_draft_commit.model = nullptr;
                }
            }
        }
        static const bool prepare_early = readEnvFlagOnce(
            "RTP_V41_PPU_DSPARK_EARLY_DRAFT_COMMIT_PREPARE", "ppu-dspark-commit", "early_prepare");
        if (prepare_early && !direct_draft_commit && !private_draft_commit.staged && draft != nullptr) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_dspark_draft_commit)");
            // Dense Commit shares this round's verified geometry. Bind
            // the Draft's own cache tables now and leave the replay and
            // feature binding until after the acceptance transaction.
            auto commit_input = model_input;
            commit_input.is_target_verify = true;
            applyCacheStrideToModelInput(commit_input, cache_manager_->getMTPModuleCacheConfig(0));
            ensureModelInputsOnCuda(commit_input, "decode.early_dspark_draft_commit_prepare");
            draft_attention_prepare.model = draft;
            draft->prepareAttentionInputs(
                commit_input, /*skip_forward_event_sync=*/true, nullptr, /*defer_graph_prepare=*/true);
        }
    }
#endif

    // Submit target verify before waiting for previous bookkeeping in the launch
    // helper. The earlier token-ready event lets spec-logits D2H/CPU work still
    // overlap target GPU work that remains in flight.
    if (spec_logits_processor_present && propose_step_ > 1 && draft_token_ids_t.defined()) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(launch_spec_logits_verify_async)");
        const int64_t expected_verify_tokens =
            static_cast<int64_t>(batch_size) * static_cast<int64_t>(propose_step_ + 1);
        const int64_t actual_verify_tokens = draft_token_ids_t.numel();
        RTP_LLM_CHECK_WITH_INFO(actual_verify_tokens == expected_verify_tokens,
                                "spec logits verify tokens mismatch: got %ld, expected %ld",
                                actual_verify_tokens,
                                expected_verify_tokens);
        launch_spec_logits_verify_async(draft_token_ids_t, draft_tokens_ready_event);
    }

    // trick: update draft sampler output after spec decode to avoid kernel launch overhead
    if (isTpRank0()) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(update_draft_sampler_output)");
        if (!model_input.is_fake_stream) {
            if (is_dspark_) {
                // Round-head propose already populated draft_sampler_output, post process is not needed.
            } else if (propose_step_ == 1) {
                batch_stream_processor_->updateOneStepDraftSamplerOutput(
                    stream_groups, draft_sampler_output, draft_token_probs_d_t, buffer_holder_);
            } else {
                batch_stream_processor_->updateMultiStepDraftSamplerOutput(stream_groups,
                                                                           draft_sampler_output,
                                                                           draft_token_ids_t,
                                                                           spec_token_ids_t,
                                                                           draft_token_probs_d_t,
                                                                           draft_probs_list);
            }
        }
    }

    if (spec_logits_processor_present && !spec_logits_async_launched) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(spec_logits_verify_inline)");
        if (useStreamAsync() && useDropBroadSync()) {
            RTP_LLM_PROFILE_SCOPE_DYNAMIC(
                "executor.mtp.decode_step(wait_prev_bookkeeping_pre_spec_logits,stream_count=%zu)", streams.size());
            sync_previous_bookkeeping();
            stream_groups                           = StreamGroups(streams);
            prev_bookkeeping_synced_for_spec_logits = true;
        }
        std::shared_ptr<torch::Event> draft_tokens_ready_event;
        if (draft_sampler_output.token_ids.defined() && draft_sampler_output.token_ids.is_cuda()) {
            draft_tokens_ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            draft_tokens_ready_event->record(cuda_graph::graphGetCurrentStream());
        }
        *spec_logits_result =
            buildSpecLogitsVerifyInline(streams, draft_sampler_output.token_ids, std::move(draft_tokens_ready_event));
    }

    if (spec_logits_async_launched) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(wait_spec_logits_verify_async)");
        const auto start = std::chrono::steady_clock::now();
        spec_logits_verify_async_runner_.sync(cuda_graph::graphGetCurrentStream());
        if (measure_main_wait) {
            sp_metrics.main_thread_wait_spec_verify_us =
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
        }
    }
    if (spec_logits_processor_present && !spec_logits_result->has_active_processor) {
        return absl::InternalError("MTP async spec logits processor is present but no verify artifact was produced; "
                                   "disable MTP/async or implement spec verify for this processor");
    }

    SamplerOutput sampler_output;
    bool use_device_acceptance = false;
    if (isTpRank0()) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(rejection_sampling)");

        if (model_input.is_fake_stream) {
            speculative_sampler_output.accept_len =
                draft_sampler_output.valid_draft_lengths.defined() ?
                    draft_sampler_output.valid_draft_lengths + 1 :
                    torch::full({static_cast<int64_t>(batch_size)},
                                static_cast<int64_t>(propose_step_ + 1),
                                torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
            speculative_sampler_output.accept_tokens =
                torch::zeros({static_cast<int64_t>(batch_size), static_cast<int64_t>(propose_step_ + 1)},
                             torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        } else {
            // gatherSpecSamplerInput reads host stream state updated by the previous
            // bookkeeping worker. DROP_BROAD_SYNC therefore needs this narrow sync
            // unless an earlier spec-logits narrow sync already waited.
            if (useStreamAsync() && useDropBroadSync() && !prev_bookkeeping_synced_for_spec_logits) {
                RTP_LLM_PROFILE_SCOPE_DYNAMIC(
                    "executor.mtp.decode_step(wait_prev_bookkeeping_pre_sampler,stream_count=%zu)", streams.size());
                sync_previous_bookkeeping();
                // Rebuild after waiting so cached maxSeqLen/batch sizes reflect
                // the host stream state that sampler input is about to read.
                stream_groups = StreamGroups(streams);
            }

#if USE_PPU
            const bool cross_round = usePpuCrossRoundOverlap() && usePpuOverlapScheduler()
                                     && private_draft_commit.staged && dspark_confidence_mode_ == "off"
                                     && !spec_logits_processor_present && !d2t_map_.defined();
            if (cross_round) {
                use_device_acceptance = std::all_of(streams.begin(), streams.end(), [&](const auto& stream) {
                    const auto& config = *stream->generateConfig();
                    const auto next_seq_length = stream->seqLength() + static_cast<int64_t>(propose_step_) + 1;
                    // The stream checks the minimum on the whole packet before scanning EOS and stop words.
                    const bool stop_scan_unreachable =
                        next_seq_length < static_cast<int64_t>(stream->inputLength()) + config.min_new_tokens;
                    bool device_stop_safe = stop_scan_unreachable || (config.ignore_eos && config.stop_words_list.empty());
                    if (!device_stop_safe && zero_overhead) {
                        // The validation kernel vetoes the whole pair on an accepted EOS.
                        // Host preview then applies the exact stop/min-length rules before either KV pool is written.
                        const auto eos = stream->specialTokens().eos_token_id;
                        device_stop_safe = eos >= 0 && (lookahead_eos < 0 || lookahead_eos == eos)
                                           && std::all_of(config.stop_words_list.begin(), config.stop_words_list.end(),
                                                          [eos](const auto& stop) { return stop.size() == 1 && stop[0] == eos; });
                        if (device_stop_safe) {
                            lookahead_eos = eos;
                        }
                    }
                    return stream->isActive() && !stream->isPerfTest()
                           && device_stop_safe
                           && !config.return_logprobs && !stream->hasNumBeams()
                           && stream->currentBatchSize() == 1 && stream->nextBatchSize() == 1
                           && stream->getAllLogitsProcessorPtr().empty()
                           && static_cast<size_t>(next_seq_length) < stream->maxTokenNum();
                });
            }
            static const bool simulate_acceptance = [] {
                const auto* env = std::getenv("RTP_V41_PPU_DSPARK_SIMULATED_ACCEPT_LEN");
                return env && std::strcmp(env, "3.25") == 0;
            }();
            if (simulate_acceptance && usePpuOverlapScheduler() && private_draft_commit.staged
                && dspark_confidence_mode_ == "off" && !spec_logits_processor_present && !d2t_map_.defined()
                && batch_size == 8 && propose_step_ == 3 && model_output.logits.defined() && model_output.logits.is_cuda()
                && model_output.logits.dim() == 2 && model_output.logits.size(0) == 32
                && model_output.logits.size(1) >= static_cast<int64_t>(vocab_size_)
                && std::all_of(streams.begin(), streams.end(), [](const auto& stream) {
                       const auto& config = *stream->generateConfig();
                       return stream->isActive() && !stream->isPerfTest() && config.ignore_eos
                              && config.stop_words_list.empty() && !config.return_logprobs
                              && !config.stochastic()
                              && static_cast<size_t>(stream->seqLength() + 4) < stream->maxTokenNum();
                   })) {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(simulated_accept_3_25)");
                // Draw one shared length per batch, as in match-expected.
                static thread_local std::mt19937 rng(1729);
                simulated_count = 3 + std::bernoulli_distribution(0.25)(rng);
                const auto& draft_tokens = draft_sampler_output.token_ids;
                auto logits = model_output.logits.reshape({8, 4, model_output.logits.size(1)});
                auto bonus = logits.select(1, simulated_count - 1).narrow(1, 0, vocab_size_).argmax(1);
                auto& output = speculative_sampler_output;
                const auto ints = draft_tokens.options().dtype(torch::kInt32);
                const auto host = ints.device(torch::kCPU).pinned_memory(true);
                // These acceptance lengths are immutable across all consumers of each packet.
                static thread_local const std::array<torch::Tensor, 2> counts_gpu{
                    torch::full({8}, 3, ints), torch::full({8}, 4, ints)};
                static thread_local const std::array<torch::Tensor, 2> counts_cpu{
                    torch::full({8}, 3, host), torch::full({8}, 4, host)};
                output.accept_len = counts_gpu[simulated_count - 3];
                output.accept_tokens = torch::zeros({8, 4}, ints);
                output.accept_tokens.narrow(1, 0, simulated_count - 1)
                    .copy_(draft_tokens.narrow(1, 0, simulated_count - 1));
                output.accept_tokens.select(1, simulated_count - 1).copy_(bonus);

                output.accept_len_cpu = counts_cpu[simulated_count - 3];
                output.accept_tokens_cpu = torch::empty({8, 4}, host);
                auto sampled = cuda_graph::makeGraphEvent();
                sampled.record(cuda_graph::graphGetCurrentStream());
                {
                    cuda_graph::GraphStreamGuard copy_guard(cuda_graph::toGraphStream(collect_metrics_stream_));
                    sampled.block(collect_metrics_stream_);
                    output.accept_tokens_cpu.copy_(output.accept_tokens, /*non_blocking=*/true);
                    recordSpecTensorUseOnCurrentStream(output.accept_tokens);
                    output.transfer_done_event->record(collect_metrics_stream_);
                }
                accept_packet_ready = true;
            }
#endif
            if (!simulated_count) {
                // Keep the existing sampler shape and RNG reservation. Unverified
                // dense tail rows are never read by rejection sampling; finite
                // zeros keep its dense sampling pass well-defined.
                auto sampler_model_output = model_output;
                if (packed_target_layout.packed_to_dense.defined()) {
                    RTP_LLM_CHECK_WITH_INFO(model_output.logits.dim() == 2
                                                && model_output.logits.size(0)
                                                       == packed_target_layout.packed_to_dense.numel(),
                                            "Packed DSpARK target logits do not match packed query rows");
                    sampler_model_output.logits =
                        torch::zeros({static_cast<int64_t>(batch_size * (propose_step_ + 1)), model_output.logits.size(1)},
                                     model_output.logits.options());
                    sampler_model_output.logits.index_copy_(0, packed_target_layout.packed_to_dense, model_output.logits);
                }
                if (stream_groups.needReturnLogProbs()) {
                    // Logprob dispatch uses dense (request, position) row indices.
                    // Reuse the same restored logits as sampling, before penalties
                    // or filtering; target/commit auxiliary hidden stays packed.
                    // This remains an O(1) view of the existing dense scratch, and
                    // acceptance later selects only emitted content rows.
                    target_logprobs = captureMtpDecodeTargetLogprobs(
                        sampler_model_output.logits, stream_groups.maxTopLogProbs(), static_cast<int64_t>(vocab_size_));
                }
                // target model sample
                CHECK_AND_RETURN_REF(
                    sampler_input,
                    // DSpARK produces draft_sampler_output before this event, so the
                    // copy-stream expansion can be ordered against it and overlap the
                    // target-verify forward. The non-DSpARK MTP path assigns its draft
                    // tokens after the forward and passes no event.
                    batch_stream_processor_->gatherSpecSamplerInput(stream_groups,
                                                                    sampler_model_output,
                                                                    *spec_logits_result,
                                                                    draft_sampler_output.token_ids,
                                                                    is_dspark_ ? draft_tokens_ready_event : nullptr,
                                                                    d2t_map_.defined()));
                holdSamplerInputHostBuffers(buffer_holder_, sampler_input);
                sampler_output           = std::move(sampler_->forward(sampler_input));
                sampler_output.all_probs = reshapeMtpTargetAllProbs(sampler_output.all_probs,
                                                                    static_cast<int64_t>(batch_size),
                                                                    static_cast<int64_t>(propose_step_ + 1),
                                                                    sampler_output.all_probs.size(1));
                if (sampler_output.all_probs_indices.defined()) {
                    sampler_output.all_probs_indices =
                        sampler_output.all_probs_indices.reshape(sampler_output.all_probs.sizes());
                    if (d2t_map_.defined()) {
                        // The legacy draft-to-target map may be non-injective.
                        // Keep its existing dense probability contract.
                        auto dense = torch::zeros({static_cast<int64_t>(batch_size),
                                                   static_cast<int64_t>(propose_step_ + 1),
                                                   sampler_input.logits.size(1)},
                                                  sampler_output.all_probs.options());
                        dense.scatter_(2, sampler_output.all_probs_indices.to(torch::kLong), sampler_output.all_probs);
                        sampler_output.all_probs         = std::move(dense);
                        sampler_output.all_probs_indices = torch::Tensor();
                    }
                }

                // rejection sampling
                speculative_sampler_output = use_device_acceptance ?
                    speculative_sampler_->forward(streams, draft_sampler_output, sampler_output, false) :
                    speculative_sampler_->forward(streams, draft_sampler_output, sampler_output);
                applySpecLogitsAcceptLenCap(
                    *spec_logits_result, sampler_output, speculative_sampler_output, batch_size, propose_step_);
                if (use_device_acceptance && !speculative_sampler_output.accept_len_cpu.defined()) {
                    auto& output = speculative_sampler_output;
                    output.accept_len_cpu = output.accept_len;
                    output.accept_tokens_cpu = output.accept_tokens;
                    output.transfer_done_event = stagePpuOutputCopy({&output.accept_len_cpu, &output.accept_tokens_cpu});
                }
            }
        }
        if (is_dspark_) {
            // Target verify wrote its aux features into the shared MTP hidden
            // buffer inside the (possibly graphed) forward; replay does not
            // advance the Python-side row count, so pass the explicit verify
            // geometry.
#if USE_PPU
            static const bool use_joint_kv_publish = readEnvFlagOnce(
                "RTP_V41_PPU_DSPARK_JOINT_KV_PUBLISH", "ppu-dspark-commit", "joint_kv_publish");
            static const bool overlap_verify_epilogue = readEnvFlagOnce(
                "RTP_V41_PPU_DSPARK_OVERLAP_VERIFY_EPILOGUE", "ppu-dspark-commit", "overlap_verify_epilogue");
            const bool overlap_epilogue = private_draft_commit.staged && use_joint_kv_publish && overlap_verify_epilogue;
            // The simulated sampler also produces the device acceptance packet consumed by lookahead.
            const bool can_publish_device_acceptance = use_device_acceptance && overlap_epilogue
                                                       && (!simulated_count || guard_this_role)
                                                       && speculative_sampler_output.processor_errors.empty();
            if (zero_overhead && can_publish_device_acceptance && dp_ep_span_world && !is_linear_attention_model_
                && model_input.kv_cache_block_id.defined() && model_input.kv_cache_block_id.is_cuda()
                && model_input.kv_cache_kernel_block_id.defined() && model_input.kv_cache_kernel_block_id.is_cuda()) {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_next_draft_round)");
                // These allocations are private. Their contents become usable
                // only after the device acceptance and paired KV checks pass.
                prepared_next_round = batch_stream_processor_->prepareNextDSparkRound(
                    dspark_round_state,
                    speculative_sampler_output.accept_len,
                    speculative_sampler_output.accept_tokens,
                    model_input.combo_position_ids);
            }
            const auto prepare_history = [&] {
                // This computes a new buffer. Only publish it to the streams
                // after the same successful dispatch as in the regular tail.
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_next_engram_window)");
                next_history = MtpBatchStreamProcessor::advanceEngramTokenWindows(
                    engram_anchor_windows, speculative_sampler_output.accept_tokens, speculative_sampler_output.accept_len);
            };
            if (!simulated_count && overlap_epilogue && engram_anchor_windows.defined()
                && !prepared_next_round.sequence_lengths.defined()) {
                prepare_history();
            }
            static const bool deferred_verify_stage =
                readEnvFlagOnce("RTP_V41_PPU_VERIFY_DEFERRED_STAGE", "ppu-dspark-verify", "deferred_stage");
            const auto prepare = [overlap_epilogue](ModelBase* target,
                                                   PrivateDraftCommitGuard& draft,
                                                   const torch::Tensor& prefixes) {
                if (deferred_verify_stage) {
                    auto* model = dynamic_cast<PyWrappedModel*>(target);
                    if (!model) {
                        return;
                    }
                    // Both GPU phases are queued. Consume the earlier Verify
                    // receipt while target sampling and its D2H can still run.
                    static const bool prepare_joint_publication = readEnvFlagOnce(
                        "RTP_V41_PPU_DSPARK_PREPARE_JOINT_PUBLICATION", "ppu-dspark-commit", "prepare_joint_publication");
                    if (!(overlap_epilogue && prepare_joint_publication
                          && model->prepareSpeculativeForwardCompletionWithPrivateDraft(
                              *draft.model, prefixes))) {
                        model->prepareSpeculativeForwardCompletion();
                    }
                }
            };
            AttentionPrepareGuard next_proposal;
            if (zero_overhead && next_proposal_base && prepared_next_round.sequence_lengths.defined()) {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_lookahead_before_publication)");
                // This phase only stages inputs. Reads of live KV and all Draft
                // collectives remain inside the device-guarded replay.
                next_proposal.model = dynamic_cast<PyWrappedModel*>(draft_model_.get());
                RTP_LLM_CHECK(next_proposal.model);
                auto& inputs = *next_proposal_base;
                if (growLookaheadPageTables(stream_groups, inputs, static_cast<int>(propose_step_ + 1))) {
                    // The current Verify owns its original immutable tables. Publish the new rows
                    // through normal dispatch even if another EP rank vetoes this guarded Draft.
                    next_physical_pages = inputs.kv_cache_block_id;
                    next_kernel_pages = inputs.kv_cache_kernel_block_id;
                }
                next_proposal.model->releaseBuffers();
                batch_stream_processor_->prepareDSparkProposeModelInput(prepared_next_round, inputs, buffer_holder_);
                applyCacheStrideToModelInput(inputs, cache_manager_->getMTPModuleCacheConfig(0));
                next_proposal.model->prepareAttentionInputs(inputs, true, nullptr, true);
            }
            if (!simulated_count || can_publish_device_acceptance) {
                prepare(model_.get(), private_draft_commit, model_input.prefix_lengths);
            }
            bool proposal_vote_queued = false;
            const auto enqueue_next_proposal = [&](const torch::Tensor& local_status,
                                                   const std::function<void()>& publish_kv = {}) {
                if (!proposal_vote_model) {
                    return;
                }
                if (local_status.defined() && next_proposal_base && prepared_next_round.sequence_lengths.defined()) {
                    auto& inputs = *next_proposal_base;
                    bool has_pages = true;
                    int64_t row = 0;
                    for (const auto& stream : stream_groups.allStreams()) {
                        GenerateStream::MtpAsyncDeviceState cache;
                        cache.next_kv_cache_block_id_gpu = inputs.kv_cache_block_id.narrow(1, row, 1);
                        cache.next_kv_cache_kernel_block_id_gpu = inputs.kv_cache_kernel_block_id.narrow(1, row, 1);
                        cache.max_mtp_advance = static_cast<int>(propose_step_ + 1);
                        cache.next_seq_len_upper_bound = stream->seqLength() + cache.max_mtp_advance;
                        cache.allow_async_cache_reservation = true;
                        if (!stream->canReserveMtpCacheWithoutBookkeepingJoin(cache)
                            || stream->streamCacheResource().singleBatchNeedBlocks(
                                   cache.next_seq_len_upper_bound, static_cast<int>(stream->reserveStep())) != 0) {
                            has_pages = false;
                            break;
                        }
                        ++row;
                    }
                    if (has_pages) {
                        auto* proposal_model = dynamic_cast<PyWrappedModel*>(draft_model_.get());
                        RTP_LLM_CHECK(proposal_model);
                        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(submit_guarded_draft_graph)");
                        if (!next_proposal.model) {
                            proposal_model->releaseBuffers();
                            batch_stream_processor_->prepareDSparkProposeModelInput(prepared_next_round, inputs, buffer_holder_);
                            applyCacheStrideToModelInput(inputs, cache_manager_->getMTPModuleCacheConfig(0));
                        }
                        GuardedDSparkProposal pending;
                        pending.physical = inputs.kv_cache_block_id;
                        pending.kernel = inputs.kv_cache_kernel_block_id;
                        const bool fold_sampler = isFixedGreedyProposal(stream_groups);
                        pending.output = proposal_model->tryForwardGuardedProposal(inputs, [&] {
                            auto voted = proposal_vote_model->queueGuardedProposalVote(local_status);
                            proposal_vote_queued = true;
                            return voted;
                        }, fold_sampler, publish_kv);
                        if (proposal_vote_queued) {
                            if (fold_sampler && pending.output.dspark_draft_tokens.defined()) {
                                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_lookahead_verify_input)");
                                // The caller stream waits for the guarded graph. Stage token-dependent
                                // data into fresh storage; only consume it after the ordinary next-round
                                // epoch, page, EP and Engram history checks.
                                pending.verify.anchor_history = prepared_next_round.engram_windows;
                                batch_stream_processor_->prepareDSparkTargetVerifyModelInput(
                                    prepared_next_round, pending.verify.input, pending.output.dspark_draft_tokens,
                                    buffer_holder_, &pending.verify.proposals);
                                if (next_gathered_input
                                    && next_gathered_input->kv_cache_block_id.sizes() == pending.physical.sizes()
                                    && next_gathered_input->kv_cache_kernel_block_id.sizes() == pending.kernel.sizes()) {
                                    next_gathered_input->kv_cache_block_id = pending.physical;
                                    next_gathered_input->kv_cache_kernel_block_id = pending.kernel;
                                    next_gathered_input->engram_token_windows = prepared_next_round.engram_windows;
                                    pending.gathered_input = std::move(next_gathered_input);
                                    if (!useAsyncPrepare()) {
                                        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(stage_next_verify_attention)");
                                        try {
                                            auto verify_input = *pending.gathered_input;
                                            auto prepared_verify = pending.verify;
                                            torch::Tensor proposals;
                                            prepared_verify.apply(verify_input, proposals);
                                            ensureModelInputsOnCuda(verify_input, "decode.stage_next_verify_attention");
                                            applyCacheStrideToModelInput(verify_input, cache_manager_->cacheConfig());
                                            pending.verify.install_attention =
                                                proposal_vote_model->stageGuardedVerifyAttention(verify_input);
                                        } catch (const std::exception& error) {
                                            proposal_vote_model->discardPreparedAttentionInputs();
                                            RTP_LLM_LOG_WARNING("Staging the next DSpARK Verify attention failed: %s",
                                                                error.what());
                                        }
                                    }
                                }
                            }
                            guarded_dspark_proposal_ = std::move(pending);
                        }
                    }
                }
                if (!proposal_vote_queued) {
                    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(skip_guarded_draft_graph)");
                    proposal_vote_model->queueGuardedProposalVote({});
                    proposal_vote_queued = true;
                }
            };
            if (can_publish_device_acceptance) {
                if (auto* target = dynamic_cast<PyWrappedModel*>(model_.get())) {
                    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(publish_device_acceptance_kv)");
                    private_draft_commit.join();
                    const bool fence_counts = zero_overhead && guard_this_role && has_output_counts_for_metrics();
                    if (fence_counts) {
                        // The validated KV receipt can also prove that the sampler's separate
                        // D2H copy is complete. Order the copy before publishing the receipt.
                        speculative_sampler_output.transfer_done_event->block(cuda_graph::graphGetCurrentStream());
                    }
                    std::shared_ptr<torch::Event> publication_ready;
                    const auto record_publication = [&publication_ready] {
                        publication_ready = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
                        publication_ready->record(cuda_graph::graphGetCurrentStream());
                    };
                    std::function<void(const torch::Tensor&)> on_publication_enqueued;
                    PyWrappedModel::ValidatedPublicationHook on_validated;
                    const auto submit = [&](const torch::Tensor& status, const std::function<void()>& publish_kv) {
                        enqueue_next_proposal(status, publish_kv);
                        // The graph path queues both KV copies before recording its input-ready event.
                        // A rejected shape or missing reservation still owes this round its ordinary publication.
                        if (publish_kv) {
                            publish_kv();
                        }
                        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(record_device_publication_before_status)");
                        record_publication();
                    };
                    if (prepared_next_round.sequence_lengths.defined() || proposal_vote_model) {
                        if (proposal_vote_model) {
                            on_validated = submit;
                        } else {
                            on_publication_enqueued = [&](const torch::Tensor& status) { submit(status, {}); };
                        }
                    }
                    if (target->tryFinishSpeculativeForwardWithPrivateDraft(*private_draft_commit.model,
                                                                           model_input.request_id,
                                                                           model_input.prefix_lengths,
                                                                           speculative_sampler_output.accept_len,
                                                                           speculative_sampler_output.accept_tokens,
                                                                           vocab_size_,
                                                                           on_publication_enqueued,
                                                                           lookahead_eos,
                                                                           on_validated)) {
                        accept_packet_ready |= fence_counts;
                        private_draft_commit.model = nullptr;
                        if (!publication_ready) {
                            record_publication();
                        }
                        device_kv_ready = std::move(publication_ready);
                    }
                }
            }
            if (proposal_vote_model && !proposal_vote_queued) {
                enqueue_next_proposal({});
            }
            if (prepared_next_round.sequence_lengths.defined()) {
                if (device_kv_ready) {
                    next_history = prepared_next_round.engram_windows;
                } else {
                    prepared_next_round = {};
                    if (engram_anchor_windows.defined()) {
                        prepare_history();
                    }
                }
            }
            auto accepted = speculative_sampler_output.accept_len_cpu;
            auto emitted  = speculative_sampler_output.accept_tokens_cpu;
            bool defer_commit = false;
            if (!simulated_count && !device_kv_ready) {
                const bool host_accept_packet = accepted.defined() && emitted.defined();
                defer_commit = usePpuOverlapScheduler() && overlap_epilogue && host_accept_packet
                                              && dspark_confidence_mode_ == "off" && !spec_logits_processor_present
                                              && !target_logprobs.defined()
                                              && speculative_sampler_output.processor_errors.empty();
                if (host_accept_packet) {
                    // The CUDA sampler has already staged the packet used by
                    // bookkeeping. Wait for that transfer before previewing it.
                    speculative_sampler_output.transfer_done_event->synchronize();
                    accept_packet_ready = overlap_epilogue;
                } else {
                    // Fake Verify creates its acceptance tensors without a sampler.
                    accepted = speculative_sampler_output.accept_len.cpu();
                    emitted  = speculative_sampler_output.accept_tokens.cpu();
                }
                // Preview clamps counts for KV publication. Keep the sampler's
                // original result available for dispatch and metrics.
                const auto sampler_counts = accepted.to(torch::kInt32).contiguous();
                accepted = sampler_counts.clone();
                emitted  = emitted.to(torch::kInt32).contiguous();
                int64_t row = 0;
                for (const auto& stream : stream_groups.allStreams()) {
                    auto& count = accepted.data_ptr<int32_t>()[row];
                    StreamSpecUpdateInfo update_info{
                        emitted.narrow(0, row, 1), count, -1, torch::Tensor(), torch::Tensor()};
                    if (row < static_cast<int64_t>(speculative_sampler_output.processor_errors.size())) {
                        update_info.error_info = speculative_sampler_output.processor_errors[row];
                    }
                    count = stream->previewSpeculativeCommitRows(update_info);
                    if (defer_commit) {
                        const auto& config = *stream->generateConfig();
                        defer_commit = count > 0 && count == sampler_counts.data_ptr<int32_t>()[row]
                                       && config.stop_words_list.empty() && !config.return_logprobs
                                       && static_cast<size_t>(stream->seqLength() + count) < stream->maxTokenNum();
                        if (defer_commit && !config.ignore_eos) {
                            const auto* tokens = emitted.data_ptr<int32_t>() + row * emitted.stride(0);
                            defer_commit = std::find(tokens, tokens + count, stream->specialTokens().eos_token_id)
                                           == tokens + count;
                        }
                    }
                    ++row;
                }
            }
            const auto publish = [joint = use_joint_kv_publish](ModelBase&                model,
                                                               PrivateDraftCommitGuard& draft,
                                                               const torch::Tensor&     ids,
                                                               const torch::Tensor&     prefixes,
                                                               const torch::Tensor&     counts) {
                if (draft.staged && joint) {
                    if (auto* target = dynamic_cast<PyWrappedModel*>(&model)) {
                        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(publish_joint_verify_draft_kv)");
                        draft.join();
                        if (target->tryFinishSpeculativeForwardWithPrivateDraft(*draft.model, ids, prefixes, counts)) {
                            draft.model = nullptr;
                            return;
                        }
                    }
                }
                model.finishSpeculativeForward(ids, prefixes, counts);
                if (draft.staged) {
                    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(publish_private_draft_kv)");
                    draft.join();
                    draft.model->publishPrivateDraftCommit(ids, prefixes, counts);
                    draft.model = nullptr;
                }
            };
            if (direct_draft_commit && !private_draft_commit.staged && !model_input.is_fake_stream) {
                direct_draft_accepted_rows = accepted;
            }
            if (!device_kv_ready && ((!direct_draft_commit && simulated_count) || defer_commit)) {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(defer_verify_publication)");
                auto draft = std::make_shared<PrivateDraftCommitGuard>();
                draft->model = std::exchange(private_draft_commit.model, nullptr);
                draft->ready = std::move(private_draft_commit.ready);
                draft->inputs = std::move(private_draft_commit.inputs);
                draft->staged = true;
                auto target = std::make_shared<PpuVerifyAbortGuard>();
                target->model = std::exchange(ppu_verify_abort_guard.model, nullptr);
                deferred_verify = [publish, target, draft, ids = model_input.request_id,
                                   prefixes = model_input.prefix_lengths, accepted,
                                   stream = cuda_graph::graphGetCurrentStream()] {
                    cuda_graph::GraphStreamGuard guard(stream);
                    PpuVerifyAbortGuard cleanup{std::exchange(target->model, nullptr)};
                    PrivateDraftCommitGuard draft_cleanup;
                    draft_cleanup.model = std::exchange(draft->model, nullptr);
                    draft_cleanup.ready = std::move(draft->ready);
                    draft_cleanup.inputs = std::move(draft->inputs);
                    draft_cleanup.staged = true;
                    publish(*cleanup.model, draft_cleanup, ids, prefixes, accepted);
                    auto published = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
                    published->record(stream);
                    return published;
                };
            } else if (!device_kv_ready) {
                publish(*model_, private_draft_commit, model_input.request_id, model_input.prefix_lengths, accepted);
            }
#endif
            batch_stream_processor_->updateDecodePostDSparkCommitInput(
                model_input, model_output.all_hidden_states, batch_size);
        } else {
            batch_stream_processor_->updateDecodePostDraftModelInput(
                model_input, model_output, speculative_sampler_output, batch_size, hidden_states_d_t, buffer_holder_);
        }
        // Plain metrics can reuse a completed output packet. A pending copy
        // keeps the existing asynchronous metrics path.
        const bool use_ready_output_counts = device_kv_ready && has_output_counts_for_metrics()
                                             && (accept_packet_ready || speculative_sampler_output.transfer_done_event->query());
        accept_packet_ready = accept_packet_ready || use_ready_output_counts;
        if ((metrics_reporter_ || dspark_confidence_mode_ != "off") && !use_ready_output_counts) {
            accept_len_ready_event.record(cuda_graph::graphGetCurrentStream());
        }
    } else {
        if (is_dspark_) {
            RTP_LLM_CHECK_WITH_INFO(model_output.all_hidden_states.defined(),
                                    "dspark target TP rank did not bind the MTP hidden buffer");
            batch_stream_processor_->updateDecodePostDSparkCommitInput(
                model_input, model_output.all_hidden_states, batch_size);
        } else {
            model_input.is_target_verify   = false;
            const auto cuda_i32            = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
            model_input.lm_output_indexes  = torch::empty({(int64_t)batch_size}, cuda_i32);
            model_input.last_hidden_states = model_output.all_hidden_states;
        }
    }

    // Record before broadcast/draft work so the worker waits only for
    // accept_len/accept_tokens, not the queue tail.
    if (useStreamAsync() && !deferred_verify && !device_kv_ready) {
        rejection_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        rejection_event->record(cuda_graph::graphGetCurrentStream());
    }

    // DSpARK commit input was bound from the explicit target-forward output
    // above. Re-reading mutable Python model state here is both redundant and
    // invalid for CUDA graph replay, where Python is not executed.
    bool preserve_compacted_hidden = false;
#if USE_PPU
    // PPU host rejection selects rows from the normalized target output.
    // Reading the raw buffer's prefix again would undo that selection.
    preserve_compacted_hidden = model_input.last_hidden_states.defined()
                                && model_output.all_hidden_states.defined()
                                && model_input.last_hidden_states.dim() == 2
                                && model_output.all_hidden_states.dim() == 2
                                && model_input.last_hidden_states.size(0) < model_output.all_hidden_states.size(0);
#endif
    if (!is_dspark_ && !preserve_compacted_hidden) {
        maybeOverrideLastHiddenWithMtpBuffer(model_input, *model_);
    }
    broadcastPostRejectionInputs(model_input);

    draft_prefill_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());

    {
        if (shouldFinalizeMtpTargetLogprobsEarly(useStreamAsync(), target_logprobs)) {
            early_target_logprobs_finalize_state = launchEarlyMtpTargetLogprobsFinalize(
                stream_groups, speculative_sampler_output, std::move(target_logprobs), rejection_event);
            RTP_LLM_CHECK(early_target_logprobs_finalize_state != nullptr);

            // Rejection sampling and updateDecodePostDraftModelInput have
            // consumed the target logits. The early payload now owns the view
            // needed by its worker, so drop this second owner before draft
            // forward. Once the worker finishes its recorded-stream use, the
            // allocator can recycle the complete LM-head block for draft work.
            model_output.logits = torch::Tensor();
            RTP_LLM_CHECK(!model_output.logits.defined());
        }

        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        // DSpARK tail = commit only: dense verify rows into the draft
        // feature KV (incremental-prefill shape; output unused). The next
        // round's proposal is produced at the next round head, from this
        // freshly committed ring.
        try {
#if USE_PPU
            if (direct_draft_commit && !private_draft_commit.staged && !model_input.is_fake_stream) {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(direct_draft_kv_commit)");
                const auto options = torch::TensorOptions().dtype(torch::kInt32).device(model_input.last_hidden_states.device());
                if (isTpRank0()) {
                    RTP_LLM_CHECK_WITH_INFO(direct_draft_accepted_rows.defined(),
                                            "DSpARK direct Draft commit requires finalized acceptance");
                    direct_draft_accepted_rows = direct_draft_accepted_rows.to(options).contiguous();
                } else {
                    direct_draft_accepted_rows = torch::empty({static_cast<int64_t>(batch_size)}, options);
                }
                if (parallelism_config_.tp_size > 1) {
                    execBroadcast({{direct_draft_accepted_rows}, 0});
                }
                auto* draft = dynamic_cast<PyWrappedModel*>(sp_prefill_draft_model_.get());
                RTP_LLM_CHECK(draft != nullptr);
                draft->directDraftKVCommit(model_input, propose_step_ + 1, direct_draft_accepted_rows);
            } else if (!private_draft_commit.staged)
#endif
            {
                draft_prefill_model_output = runDraftPrefillForward(model_input);
            }
        } catch (...) {
            auto forward_exception = std::current_exception();
            try {
                finishEarlyMtpTargetLogprobsFinalize(early_target_logprobs_finalize_state, target_logprobs);
            } catch (const std::exception& e) {
                RTP_LLM_LOG_ERROR("early MTP target-logprob finalize also failed while unwinding draft-prefill "
                                  "forward: %s",
                                  e.what());
            } catch (...) {
                RTP_LLM_LOG_ERROR(
                    "early MTP target-logprob finalize also failed with an unknown exception while unwinding "
                    "draft-prefill forward");
            }
            std::rethrow_exception(forward_exception);
        }
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    std::shared_ptr<torch::Event> dspark_budget_finish;
    if (dspark_verify_plan.start_event) {
        // Device elapsed time includes proposal, packed target, sampling and
        // feature commit, including their stream dependencies and launch gaps.
        // Do not optimize using host enqueue time or target-only timings.
        dspark_budget_finish = std::make_shared<torch::Event>(GRAPH_DEVICE_TYPE, c10::EventFlag::BACKEND_DEFAULT);
        dspark_budget_finish->record(cuda_graph::graphGetCurrentStream());
    }

    if (!isTpRank0() || streams.size() == 0 || model_input.is_fake_stream) {
        fenceModelBufferRelease();
        finishEarlyMtpTargetLogprobsFinalize(early_target_logprobs_finalize_state, target_logprobs);
        releaseAllModelBuffers();
        return absl::OkStatus();
    }

    // draft model sample
    SamplerOutput draft_prefill_sampler_output;
    try {
        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(draft_model_sample)");
            if (is_dspark_) {
                // Tail is commit-only; the proposal lives and dies inside one
                // round, so no bookkeeping/PD channel carries it anymore.
            } else {
                auto fast_topk_sampler_output          = fast_topk_sampler_->forward(draft_prefill_model_output.logits);
                draft_prefill_sampler_output.all_probs = fast_topk_sampler_output.all_probs;
                draft_prefill_sampler_output.token_ids = fast_topk_sampler_output.token_ids;
            }
        }

        // Record after draft_model_sample so worker all_probs/token_ids reads wait
        // on the earliest valid point, not metrics or dispatch slicing.
        if (useStreamAsync() && !deferred_verify && !device_kv_ready) {
            draft_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            // Include asynchronous sampling results in the worker's final KV-use fence.
            if (speculative_sampler_output.graph_buffers) {
                speculative_sampler_output.transfer_done_event->block(cuda_graph::graphGetCurrentStream());
            }
            draft_event->record(cuda_graph::graphGetCurrentStream());
        }
    } catch (...) {
        auto draft_exception = std::current_exception();
        try {
            finishEarlyMtpTargetLogprobsFinalize(early_target_logprobs_finalize_state, target_logprobs);
        } catch (const std::exception& e) {
            RTP_LLM_LOG_ERROR("early MTP target-logprob finalize also failed while unwinding draft sampling: %s",
                              e.what());
        } catch (...) {
            RTP_LLM_LOG_ERROR(
                "early MTP target-logprob finalize also failed with an unknown exception while unwinding draft sampling");
        }
        std::rethrow_exception(draft_exception);
    }

    // The early worker has overlapped both draft-prefill forward and its top-k.
    // Recover the compact payload before the regular bookkeeping worker uses
    // the same single-slot runner.
    finishEarlyMtpTargetLogprobsFinalize(early_target_logprobs_finalize_state, target_logprobs);

    if (metrics_reporter_ || dspark_confidence_mode_ != "off") {
        torch::Tensor confidence_valid_lengths = draft_sampler_output.valid_draft_lengths;
        if (draft_sampler_output.confidence_rates.defined() && spec_logits_result) {
            confidence_valid_lengths = snapshotConfidenceValidLengths(confidence_valid_lengths,
                                                                      *spec_logits_result,
                                                                      draft_sampler_output.confidence_rates.device(),
                                                                      accept_len_ready_event);
        }
        collectDecodeMetrics(stream_groups,
                             accept_len_ready_event,
                             speculative_sampler_output,
                             metrics_collector,
                             model_forward_us,
                             draft_sampler_output.confidence_rates,
                             confidence_valid_lengths,
                             dspark_verify_plan.draft_budget,
                             accept_packet_ready);
    }

    auto dispatch_position_ids = packed_target_layout.packed_to_dense.defined() ?
                                     packed_target_layout.dense_position_ids : model_input.combo_position_ids;
    const bool async_dispatch = useStreamAsync() && (!usePpuOverlapScheduler() || deferred_verify || device_kv_ready);
    auto          dispatch_result =
        dispatchDecodeOutput(stream_groups,
                             streams,
                             speculative_sampler_output,
                             std::move(target_logprobs),
                             dispatch_position_ids,
                             next_physical_pages.defined() ? next_physical_pages : model_input.kv_cache_block_id,
                             next_kernel_pages.defined() ? next_kernel_pages : model_input.kv_cache_kernel_block_id,
                             std::move(draft_prefill_model_output),
                             std::move(draft_prefill_sampler_output),
                             std::move(rejection_event),
                             std::move(draft_event),
                             engram_anchor_windows,
                             next_history,
                             std::move(deferred_verify),
                             simulated_count,
                             std::move(device_kv_ready),
                             std::move(prepared_next_round));
    forward_lease.dispatched_async = async_dispatch && dispatch_result.ok();
    if (dispatch_result.ok() && dspark_budget_finish
        && std::none_of(speculative_sampler_output.processor_errors.begin(),
                        speculative_sampler_output.processor_errors.end(),
                        [](const auto& error) { return error.has_value(); })) {
        stageDSparkBudgetObservation(
            dspark_verify_plan, draft_sampler_output.confidence_rates, std::move(dspark_budget_finish));
    }
    if (dispatch_result.ok() && engram_anchor_windows.defined()) {
        if (!next_history.defined()) {
            next_history = MtpBatchStreamProcessor::advanceEngramTokenWindows(
                engram_anchor_windows, speculative_sampler_output.accept_tokens, speculative_sampler_output.accept_len);
        }
        int64_t row = 0;
        for (const auto& stream : stream_groups.allStreams()) {
            stream->setEngramTokenWindowGpu(next_history.narrow(0, row++, 1));
        }
    }
    return dispatch_result;
}

void MtpExecutor::waitPreviousBookkeepingBeforeStreamPreparation(const std::list<GenerateStreamPtr>& streams) {
    bool cache_snapshot_ready = true;
    for (const auto& stream : streams) {
        if (stream->hasPendingAsyncBookkeeping() && (!useDeviceInput() || !stream->hasMtpCacheSnapshot())) {
            cache_snapshot_ready = false;
            break;
        }
    }
    if (!(usePpuOverlapScheduler() && !cache_snapshot_ready)
        && !mustWaitBeforeStreamPreparation(
            useStreamAsync(), useDropBroadSync(), is_linear_attention_model_, cache_snapshot_ready)) {
        return;
    }

    // Async bookkeeping mutates GenerateStream host state. Linear-attention
    // models additionally swap the logical-to-kernel cache mapping every
    // round. Both are inputs to prepareStreams/StreamGroups, so a CUDA event
    // observed later in decodeStep cannot make an earlier host snapshot safe.
    // Join the existing runner at the ownership boundary instead. Non-linear
    // DROP_BROAD_SYNC keeps its device-state overlap unchanged.
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.wait_prev_bookkeeping(stream_count=%zu)", streams.size());
    flushDeferredPpuOutput();
    spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
}

bool MtpExecutor::v41AsyncCacheReservationAllowed(const std::string& model_type,
                                                  RoleType           role_type,
                                                  int                tp_size,
                                                  bool               linear_attention) {
    return model_type == "deepseek_v41" && role_type == RoleType::DECODE && tp_size == 1 && !linear_attention;
}

std::shared_ptr<torch::Event> MtpExecutor::bookkeepingReadyEvent(bool v41_async_reservation,
                                                                 const std::shared_ptr<torch::Event>& transfer_event,
                                                                 const std::shared_ptr<torch::Event>& draft_event) {
    // The existing draft event is recorded on the same engine stream after
    // accept D2H and the last KV-consuming commit. Reuse that later fence for
    // the worker's existing single wait: publishing completion can then release
    // a finished/cancelled stream without racing its final draft KV accesses.
    RTP_LLM_CHECK_WITH_INFO(!v41_async_reservation || draft_event != nullptr,
                            "V4.1 async cache reservation requires the final draft KV-use event");
    return v41_async_reservation ? draft_event : transfer_event;
}

bool MtpExecutor::mustWaitBeforeStreamPreparation(bool stream_async,
                                                  bool drop_broad_sync,
                                                  bool linear_attention,
                                                  bool cache_snapshot_ready) {
    return stream_async && (!drop_broad_sync || (linear_attention && !cache_snapshot_ready));
}

void MtpExecutor::launchTargetVerifyPrepareAsync(const GptModelInputs& model_input,
                                                 size_t                batch_size,
                                                 bool                  geometry_ready) {
    if (!useAsyncPrepare()) {
        return;
    }
    const auto& cache_cfg = cache_manager_->cacheConfig();
    // NOTE: combo_tokens never used in prepare stage, so it is safe to use shallow copy
    auto model_input_copy = model_input;
    applyCacheStrideToModelInput(model_input_copy, cache_cfg);
    if (is_dspark_ && !geometry_ready) {
        batch_stream_processor_->expandDSparkTargetVerifyPositionIdsFromProposal(model_input_copy);
    }
    if (!geometry_ready) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_target_verify_input)");
        const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        // Async prepare only needs the token count for metadata/cudagraph sizing.
        // The actual target-verify token ids are produced by the draft decode
        // path below.
        model_input_copy.combo_tokens =
            torch::empty({static_cast<int64_t>(batch_size * (propose_step_ + 1))}, cuda_i32);
        // Shifted draft KV and target verification resume at the same cache
        // position. Prefer the explicit target prefix; callers without one
        // supply that position in sequence_lengths.
        torch::Tensor target_prefix_lengths_for_prepare = model_input.prefix_lengths;
        if ((!target_prefix_lengths_for_prepare.defined()
             || target_prefix_lengths_for_prepare.numel() < static_cast<int64_t>(batch_size))
            && model_input.sequence_lengths.defined()) {
            target_prefix_lengths_for_prepare = model_input.sequence_lengths;
        }
#if USING_CUDA
        const bool can_fuse_target_prepare =
            target_prefix_lengths_for_prepare.defined() && target_prefix_lengths_for_prepare.is_cuda()
            && target_prefix_lengths_for_prepare.scalar_type() == torch::kInt32
            && target_prefix_lengths_for_prepare.is_contiguous()
            && target_prefix_lengths_for_prepare.numel() >= static_cast<int64_t>(batch_size);
        if (can_fuse_target_prepare) {
            model_input_copy.input_lengths           = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
            model_input_copy.prefix_lengths          = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
            model_input_copy.sequence_lengths_plus_1 = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
            model_input_copy.lm_output_indexes       = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_target_verify_input_fused)");
            invokeMtpTargetVerifyPrepare(target_prefix_lengths_for_prepare,
                                         model_input_copy.input_lengths,
                                         model_input_copy.prefix_lengths,
                                         model_input_copy.sequence_lengths_plus_1,
                                         model_input_copy.lm_output_indexes,
                                         static_cast<int32_t>(propose_step_ + 1),
                                         cuda_graph::graphGetCurrentStream().stream());
        } else
#endif
        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_target_verify_input_fallback)");
            model_input_copy.input_lengths =
                torch::full({static_cast<int64_t>(batch_size)}, static_cast<int64_t>(propose_step_ + 1), cuda_i32);
            model_input_copy.lm_output_indexes       = torch::arange(0,
                                                               static_cast<int64_t>(batch_size * (propose_step_ + 1)),
                                                               static_cast<int64_t>(propose_step_ + 1),
                                                               cuda_i32);
            const auto& target_prefix_lengths        = target_prefix_lengths_for_prepare.defined() ?
                                                           target_prefix_lengths_for_prepare :
                                                           model_input.prefix_lengths;
            model_input_copy.prefix_lengths          = toCudaInt32WithHostHold(target_prefix_lengths, buffer_holder_);
            model_input_copy.sequence_lengths_plus_1 = model_input_copy.prefix_lengths + 1;
        }
    }
    model_input_copy.last_hidden_states = torch::Tensor();
    model_input_copy.sequence_lengths =
        torch::empty({0}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    model_input_copy.is_target_verify = true;
    ensureModelInputsOnCuda(model_input_copy, "decode.target_prepare");

    // Device-first inputs are produced on the main stream; the async prepare
    // stream must wait before it materializes CPU mirrors.
    auto input_ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    input_ready_event->record(cuda_graph::graphGetCurrentStream());
    target_verify_prepare_runner_.launch(
        [this, input_ready_event, model_input_copy = std::move(model_input_copy)]() mutable {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_verify_prepare_attention_inputs)");
            {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_verify_prepare_wait_input)");
                input_ready_event->block(cuda_graph::graphGetCurrentStream());
            }
            checkModelInputsOnCuda(model_input_copy, "decode.target_prepare.forwarded");
            {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_verify_prepare_model_inputs)");
                model_->prepareAttentionInputs(model_input_copy);
            }
        });
}

void MtpExecutor::launchDraftPrefillPrepareAsync(const GptModelInputs& model_input) {
    if (!useAsyncPrepare()) {
        return;
    }
    const auto& mtp_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
    // AsyncRunner value-captures model_input on its own stream/thread, so later
    // main-stream mutations cannot affect draft prefill prepare.
    auto* draft_prefill_model = sp_prefill_draft_model_ ? sp_prefill_draft_model_.get() : draft_model_.get();
    auto  model_input_copy    = model_input;
    applyCacheStrideToModelInput(model_input_copy, mtp_cache_cfg);
    ensureModelInputsOnCuda(model_input_copy, "decode.draft_prefill_prepare");
    auto input_ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    input_ready_event->record(cuda_graph::graphGetCurrentStream());
    draft_prefill_prepare_runner_.launch(
        [this, draft_prefill_model, input_ready_event, model_input_copy = std::move(model_input_copy)]() mutable {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(prepare_draft_prefill_input)");
            input_ready_event->block(cuda_graph::graphGetCurrentStream());
            checkModelInputsOnCuda(model_input_copy, "decode.draft_prefill_prepare.forwarded");
            draft_prefill_model->prepareAttentionInputs(model_input_copy);
        });
}

GptModelOutputs MtpExecutor::runTargetVerifyForward(GptModelInputs& model_input, const StreamGroups& stream_groups,
                                                     const std::function<void()>& before_replay) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(target_model_verify)");
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.target_geometry(packed=%d,batch=%ld,query_rows=%ld,fake=%d)",
                                  model_input.is_packed_target_verify,
                                  model_input.input_lengths.numel(),
                                  model_input.combo_tokens.numel(),
                                  model_input.is_fake_stream);
    maybePrintModelInput(model_input, "decode target model");
    model_input.is_target_verify = true;
#if USE_PPU
    if (is_dspark_) {
        std::vector<int64_t> identities;
        for (const auto& stream : stream_groups.allStreams()) {
            identities.push_back(stream->streamId());
        }
        model_input.request_id = torch::tensor(identities, torch::TensorOptions().dtype(torch::kLong));
    }
#endif
    RTP_LLM_LOG_DEBUG(
        "[MTP decode] target model verify forward start, input_lengths_size=%ld, prefix_lengths_size=%ld, seq_lengths_size=%ld",
        model_input.input_lengths.size(0),
        model_input.prefix_lengths.size(0),
        model_input.sequence_lengths.size(0));
    target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());

    // Linear-attention page tables are gathered once at the round boundary.
    // Pending host swaps are represented by an immutable device snapshot, so
    // proposal and verify share one coherent table without joining the worker.
    if (is_linear_attention_model_) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(update_kv_cache_kernel_block_id)");
        // Focused refresh of device block tables and graph-held buffers,
        // skipping unrelated prepareAttentionInputs work.
        model_->updateKVCacheKernelBlockId(model_input);

        // Optional pre-kernel safety check. It performs D2H and can hide the
        // async race being diagnosed, so keep it out of the default hot path.
        if (debugTargetVerifyInputEnabled()) {
            debugCheckLinearBlockMapAtKernelRead(model_input, stream_groups);
        }
    }

    ensureModelInputsOnCuda(model_input, "decode.target_verify_forward");
    GptModelOutputs model_output = forwardModel(model_.get(), model_input, ModelInputsModelRole::TARGET, before_replay);
    RTP_LLM_LOG_DEBUG("[MTP decode] target model verify forward end");
    model_input.is_target_verify = false;
    return model_output;
}

absl::Status MtpExecutor::runDecodeAlignmentOnly(GptModelInputs& model_input) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(alignment_only)");
    RTP_LLM_CHECK_WITH_INFO(cache_manager_ != nullptr, "decode alignment requires cache manager");

    const size_t proposal_forward_count = is_dspark_ ? 1 : propose_step_ - 1;
    const auto&  draft_cache_config     = cache_manager_->getMTPModuleCacheConfig(0);

    applyCacheStrideToModelInput(model_input, draft_cache_config);
    model_input.is_target_verify = is_dspark_;
    for (size_t i = 0; i < proposal_forward_count; ++i) {
        ensureModelInputsOnCuda(model_input, "decode.alignment_propose");
        if (is_dspark_) {
            maybePrintModelInput(model_input, "decode dspark propose model");
            draft_model_->forward(model_input);
        } else {
            forwardModel(draft_model_.get(), model_input, ModelInputsModelRole::DRAFT);
        }
    }

    applyCacheStrideToModelInput(model_input, cache_manager_->cacheConfig());
    model_input.is_target_verify = true;
    ensureModelInputsOnCuda(model_input, "decode.alignment_target_verify");
    forwardModel(model_.get(), model_input, ModelInputsModelRole::TARGET);

    applyCacheStrideToModelInput(model_input, draft_cache_config);
    runDraftPrefillForward(model_input);

    cudaSyncAndCheck();
    releaseAllModelBuffers();
    return absl::OkStatus();
}

SpecLogitsVerifyRunner::LaunchResult
MtpExecutor::buildSpecLogitsVerifyInline(const std::list<GenerateStreamPtr>& streams,
                                         const torch::Tensor&                draft_tokens,
                                         std::shared_ptr<torch::Event>       draft_tokens_ready_event) {
    SpecLogitsVerifyRunner::LaunchTask task;
    task.total_streams            = streams.size();
    task.propose_step             = static_cast<int>(propose_step_);
    task.vocab_size               = vocab_size_;
    task.draft_tokens             = draft_tokens;
    task.draft_tokens_ready_event = std::move(draft_tokens_ready_event);

    size_t stream_idx = 0;
    for (const auto& stream : streams) {
        for (const auto& processor : stream->getAllLogitsProcessorPtr()) {
            if (processor && processor->mtpCapability().mode == MtpProcessorMode::SPEC_VERIFY) {
                task.active.push_back({processor, stream_idx});
            }
        }
        ++stream_idx;
    }

    if (task.active.empty()) {
        return {};
    }
    return spec_logits_verify_runner_->run(task);
}

void MtpExecutor::debugCheckLinearBlockMapAtKernelRead(const GptModelInputs& model_input,
                                                       const StreamGroups&   stream_groups) const {
    // Diagnose causal_conv1d_update IMA: it reads block_map[(seq_len - 2) / SBP].
    // Host-check before forward captures NULL slots without GPU coredumps.
    static const bool always_print = debugTargetVerifyInputEnabled();

    if (!model_input.kv_cache_kernel_block_id.defined() || !model_input.sequence_lengths.defined()) {
        return;
    }
    if (cache_manager_ == nullptr) {
        return;
    }
    const int sbp = static_cast<int>(cache_manager_->cacheConfig().seq_size_per_block);
    if (sbp <= 0) {
        return;
    }

    auto seq_len_cpu  = model_input.sequence_lengths.to(torch::kCPU);
    auto block_id_cpu = model_input.kv_cache_kernel_block_id.to(torch::kCPU);
    if (seq_len_cpu.scalar_type() != torch::kInt32 || block_id_cpu.scalar_type() != torch::kInt32) {
        return;
    }
    if (block_id_cpu.dim() != 3) {
        return;
    }

    const auto    all_streams = stream_groups.allStreams();
    const int64_t group_dim   = block_id_cpu.size(0);
    const int64_t batch_dim   = block_id_cpu.size(1);
    const int64_t max_blocks  = block_id_cpu.size(2);
    const int     batch       = static_cast<int>(seq_len_cpu.numel());

    auto dump_row = [&](int64_t g, int64_t b) {
        std::ostringstream oss;
        oss << "[";
        auto row = block_id_cpu.select(0, g).select(0, b);
        for (int64_t i = 0; i < row.size(0); ++i) {
            oss << row[i].item<int32_t>();
            if (i + 1 < row.size(0))
                oss << ",";
        }
        oss << "]";
        return oss.str();
    };

    const auto*        sl         = seq_len_cpu.data_ptr<int32_t>();
    bool               found_null = false;
    std::ostringstream summary;
    summary << "[debug-target-verify] batch=" << batch << " sbp=" << sbp << " group_dim=" << group_dim
            << " batch_dim=" << batch_dim << " max_blocks=" << max_blocks;
    auto stream_it = all_streams.begin();
    for (int b = 0; b < batch && b < batch_dim; ++b) {
        const int seq_len   = sl[b];
        const int read_off  = (seq_len - 2) / sbp;
        int64_t   stream_id = -1;
        if (stream_it != all_streams.end()) {
            if (*stream_it) {
                stream_id = (*stream_it)->streamId();
            }
            ++stream_it;
        }
        for (int64_t g = 0; g < group_dim; ++g) {
            std::string row_dump;
            if (always_print || (read_off >= 0 && read_off < max_blocks)) {
                row_dump = dump_row(g, b);
            }
            if (read_off < 0 || read_off >= max_blocks) {
                RTP_LLM_LOG_ERROR(
                    "[debug-target-verify] OOB read_off batch=%d stream=%ld group=%ld seq_len=%d read_off=%d max_blocks=%ld row=%s",
                    b,
                    stream_id,
                    g,
                    seq_len,
                    read_off,
                    max_blocks,
                    dump_row(g, b).c_str());
                found_null = true;
                continue;
            }
            const int32_t bid = block_id_cpu.select(0, g).select(0, b).index({read_off}).item<int32_t>();
            if (always_print) {
                summary << "\n  batch=" << b << " stream=" << stream_id << " group=" << g << " seq_len=" << seq_len
                        << " read_off=" << read_off << " bid=" << bid << " row=" << row_dump;
            }
            if (bid == -1) {
                RTP_LLM_LOG_ERROR(
                    "[debug-target-verify] NULL block_id at kernel read batch=%d stream=%ld group=%ld seq_len=%d read_off=%d row=%s",
                    b,
                    stream_id,
                    g,
                    seq_len,
                    read_off,
                    row_dump.c_str());
                found_null = true;
            }
        }
    }
    if (always_print) {
        RTP_LLM_LOG_INFO("%s", summary.str().c_str());
    }
    RTP_LLM_CHECK_WITH_INFO(!found_null,
                            "linear cache NULL at kernel read position — see [debug-target-verify] log lines above");
}

void MtpExecutor::broadcastPostRejectionInputs(GptModelInputs& model_input) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(tp_sync_post_rejection)");
    const auto& mtp_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
    // DSpARK carries its proposal through the model-owned state buffers rather
    // than the post-rejection model input, so there is nothing to re-broadcast.
    if (parallelism_config_.tp_size > 1 && !is_dspark_) {
        if (useStreamAsync() || useAsyncDeviceState()) {
            // Device-state pipeline keeps the dense (propose_step + 1) layout on
            // every rank, so only the rejection-updated tensors need a
            // broadcast. They are all device-resident, so this stays NCCL-only
            // and rank 0's rejection-sampled view replaces non-root local
            // target-verify outputs.
            execBroadcast({{model_input.combo_tokens}, 0});
            execBroadcast({{model_input.last_hidden_states}, 0});
            execBroadcast({{model_input.lm_output_indexes}, 0});
        } else {
            // Default host pipeline: updateDecodePostDraftModelInput compacts
            // combo_tokens/input_lengths/hidden states down to accept_len on
            // rank 0, so tensor shapes differ from the non-root ranks' dense
            // target-verify layout and raw NCCL broadcasts would mismatch
            // element counts (hang/corruption). Use the shape-hinted full sync,
            // matching main's post-rejection tpSyncModelInputs.
            tpSyncModelInputs(model_input, parallelism_config_);
        }
    }
    applyCacheStrideToModelInput(model_input, mtp_cache_cfg);
}

GptModelOutputs MtpExecutor::runDSparkProposeForward(GptModelInputs&              model_input,
                                                     const std::function<void()>& wait_for_kv,
                                                     bool                         use_captured_sampler) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dspark_propose_forward)");
    maybePrintModelInput(model_input, "decode dspark propose model");
    model_input.is_target_verify = true;
    ensureModelInputsOnCuda(model_input, "decode.dspark_propose_forward");
#if USE_PPU
    if (wait_for_kv) {
        auto* proposal_model = dynamic_cast<PyWrappedModel*>(draft_model_.get());
        RTP_LLM_CHECK(proposal_model != nullptr);
        static const bool use_identity_lm_rows = readEnvFlagOnce(
            "RTP_V41_PPU_DSPARK_PROPOSAL_IDENTITY_POST_LAYERS", "ppu-dspark-propose", "identity_lm_rows");
        // The batch processor generates the full iota for sample-from-anchor.
        // Without the anchor it selects only gamma of each gamma+1 input rows.
        const bool identity_lm_rows = use_identity_lm_rows
                                      && model_input.lm_output_indexes.numel() == model_input.combo_tokens.numel();
        return proposal_model->forwardProposalAfterInputPreparation(
            model_input, wait_for_kv, identity_lm_rows, use_captured_sampler);
    }
#else
    (void)wait_for_kv;
    (void)use_captured_sampler;
#endif
    return draft_model_->forward(model_input);
}

#if USE_PPU
namespace {
bool isFixedGreedyProposal(const StreamGroups& stream_groups) {
    const auto streams = stream_groups.allStreams();
    return std::all_of(streams.begin(), streams.end(), [](const auto& stream) {
        const auto config = stream->generateConfig();
        return stream->maxBatchSize() == 1 && !stream->hasNumBeams() && !config->stochastic()
               && config->top_k == 1 && config->top_p == 1.0f && std::isfinite(config->temperature)
               && config->temperature >= 0.0f;
    });
}
}  // namespace
#endif

SamplerOutput MtpExecutor::sampleDSparkDraft(const StreamGroups&  stream_groups,
                                             const torch::Tensor& base_logits,
                                             const torch::Tensor& anchors,
                                             const torch::Tensor& confidence_hidden_logits) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dspark_draft_sample)");
    const auto batch_size = static_cast<int64_t>(stream_groups.size());
    constexpr float kMinDraftTemperature = 1.0e-6f;
#if USE_PPU
    static const bool reuse_greedy_temperatures = readEnvFlagOnce(
        "RTP_V41_PPU_DSPARK_REUSE_GREEDY_TEMPERATURE", "ppu-dspark-propose", "greedy_temperature_reuse");
    if (reuse_greedy_temperatures && usePpuOverlapScheduler() && batch_size > 0
        && draft_vocab_size_ < (1U << 24) && base_logits.defined() && base_logits.is_cuda()
        && !confidence_hidden_logits.defined() && !d2t_map_.defined()) {
        if (isFixedGreedyProposal(stream_groups)) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dspark_fixed_greedy_temperature)");
            const auto stream = cuda_graph::graphGetCurrentStream();
            // The fused point-mass sampler ignores top-k/p filter tensors.
            // Keep the same temperature and reuse it on its producing stream.
            static thread_local std::optional<cuda_graph::GraphStream> temperature_stream;
            static thread_local torch::Tensor temperatures;
            if (!temperature_stream || *temperature_stream != stream || temperatures.device() != base_logits.device()
                || temperatures.size(0) < batch_size) {
                temperatures = torch::full({batch_size}, kMinDraftTemperature, base_logits.options().dtype(torch::kFloat32));
                temperature_stream = stream;
            }
            return speculative_sampler_->sampleDSparkDraft(base_logits,
                                                            anchors,
                                                            temperatures.narrow(0, 0, batch_size),
                                                            {},
                                                            {},
                                                            dspark_markov_w1_,
                                                            dspark_markov_w2_,
                                                            draft_vocab_size_,
                                                            /*batch_all_greedy=*/true,
                                                            /*force_topk=*/0,
                                                            /*joint_max_top_k=*/0,
                                                            /*copy_token_ids=*/false);
        }
    }
#endif
    auto       temperature_cpu =
        torch::empty({batch_size}, torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(true));
    auto    top_k_cpu = torch::empty({batch_size}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
    auto    top_p_cpu = torch::empty({batch_size}, torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(true));
    auto*   temperatures                 = temperature_cpu.data_ptr<float>();
    auto*   top_ks                       = top_k_cpu.data_ptr<int32_t>();
    auto*   top_ps                       = top_p_cpu.data_ptr<float>();
    int64_t row                          = 0;
    bool    batch_all_greedy             = true;
    bool    has_top_k                    = false;
    bool    has_top_p                    = false;
    int     joint_max_top_k              = 0;
    bool    all_small_explicit_top_k     = true;
    for (const auto& stream : stream_groups.allStreams()) {
        // DSpARK admission is configuration-defined. needTilingForSampling()
        // consults mutable output-token history and must not be called while
        // the prior asynchronous commit owns that history.
        RTP_LLM_CHECK_WITH_INFO(stream->maxBatchSize() == 1 && !stream->hasNumBeams(),
                                "DSpARK does not support tiled or beam sampling");
        const auto config = stream->generateConfig();
        if (!std::isfinite(config->temperature) || config->temperature < 0.0f) {
            RTP_LLM_LOG_WARNING("DSpARK received invalid sampling temperature=%g for stream=%ld; using 1.0",
                                config->temperature,
                                stream->streamId());
            config->temperature = 1.0f;
        }
        // Greedy requests (do_sample=false or top_k=1) take the target's argmax
        // and the rejection rule accepts a draft token only on exact match, so
        // concentrate draft q near its maxima to improve acceptance. Tiny
        // temperature can retain ties; all-greedy batches use first argmax.
        // Only stochastic requests use the request temperature.
        const bool stochastic = config->stochastic();
        temperatures[row]     = stochastic ? std::max(config->temperature, kMinDraftTemperature) : kMinDraftTemperature;
        top_ks[row]           = config->top_k > 0 ? config->top_k : 1 << 30;
        top_ps[row]           = std::abs(config->top_p) < 1e-7f ? 1.0f : config->top_p;
        has_top_k             = has_top_k || config->top_k > 0;
        has_top_p             = has_top_p || std::abs(top_ps[row] - 1.0f) >= 1e-7f;
        all_small_explicit_top_k = all_small_explicit_top_k && config->top_k >= 2 && config->top_k <= 512;
        joint_max_top_k          = std::max(joint_max_top_k, config->top_k);
        ++row;
        batch_all_greedy = batch_all_greedy && !stochastic;
    }
    buffer_holder_.hold_host(temperature_cpu);
    buffer_holder_.hold_host(top_k_cpu);
    buffer_holder_.hold_host(top_p_cpu);
    int        force_topk     = speculative::dsparkForceTopK();
    const bool mixed_sampling = speculative::dsparkHasMixedSamplingParams(stream_groups.allStreams());
    // Mixed requests use the fixed candidate cap, including explicit top-k
    // above that cap. Pure explicit top-k keeps the full-vocabulary path.
    const bool compact_pure_path  = !has_top_k && has_top_p;
    const bool compact_mixed_path = mixed_sampling;
    if (force_topk <= 0 || force_topk > 4096 || force_topk >= static_cast<int>(draft_vocab_size_) || d2t_map_.defined()
        || (!compact_mixed_path && !compact_pure_path)) {
        force_topk = 0;
    }
    if (force_topk > 0 && compact_mixed_path) {
        for (int64_t i = 0; i < batch_size; ++i) {
            top_ks[i] = std::min(top_ks[i], force_topk);
        }
    }
    bool exact_joint_device = false;
#if USING_CUDA
    if (force_topk == 0 && has_top_k && has_top_p && all_small_explicit_top_k) {
        const auto* properties = at::cuda::getDeviceProperties(base_logits.get_device());
        exact_joint_device     = properties->major == 10 && (properties->minor == 0 || properties->minor == 3);
    }
#endif
    auto temperature = temperature_cpu.to(base_logits.device(), /*non_blocking=*/true);
    auto top_k       = has_top_k ? top_k_cpu.to(base_logits.device(), /*non_blocking=*/true) : torch::Tensor();
    auto top_p       = has_top_p ? top_p_cpu.to(base_logits.device(), /*non_blocking=*/true) : torch::Tensor();
    return speculative_sampler_->sampleDSparkDraft(
        base_logits,
        anchors,
        temperature,
        top_k,
        top_p,
        dspark_markov_w1_,
        dspark_markov_w2_,
        draft_vocab_size_,
        batch_all_greedy,
        force_topk,
        force_topk == 0 && exact_joint_device && draft_vocab_size_ >= 512 && draft_vocab_size_ % 256 == 0 ?
            joint_max_top_k :
            0,
        /*copy_token_ids=*/false,
        confidence_hidden_logits,
        confidence_hidden_logits.defined() ? dspark_confidence_head_ : torch::Tensor(),
        dspark_confidence_temperature_);
}

MtpExecutor::DSparkVerifyPlan MtpExecutor::prepareDSparkVerifyPlan(const StreamGroups& stream_groups) {
    DSparkVerifyPlan plan;
    if (dspark_confidence_mode_ != "bounded" || dspark_verify_budget_ < 0
        || (!dspark_adaptive_budget_ && dspark_verify_budget_ == static_cast<int64_t>(propose_step_))
        || stream_groups.size() == 0) {
        return plan;
    }
    consumeDSparkBudgetObservations();
    // Freeze the budget and identity order before any proposal draw.
    //
    // A seeded stream takes the same bounded budget as every other stream. The
    // seed pins sampling, not the verification width: acceptance draws are
    // keyed by (seed, absolute position) in SpeculativeSampler, so the budget
    // cannot move a draw to a different position. Forcing such a batch to full
    // width used to be the only way to keep a seed stable, and it also meant a
    // single seeded request aborted the whole batch whenever the fixed budget
    // bank had no full-width graph to replay.
    std::vector<std::pair<int64_t, int64_t>> identities;
    identities.reserve(stream_groups.size());
    for (const auto& stream : stream_groups.allStreams()) {
        identities.emplace_back(stream->streamId(), static_cast<int64_t>(identities.size()));
        plan.request_ids.push_back(stream->streamId());
    }
    std::sort(identities.begin(), identities.end());
    for (size_t i = 0; i < identities.size(); ++i) {
        RTP_LLM_CHECK_WITH_INFO(i == 0 || identities[i - 1].first != identities[i].first,
                                "bounded DSpARK requires unique active request identities");
        plan.stable_order.push_back(identities[i].second);
    }
    RTP_LLM_CHECK_WITH_INFO(dspark_verify_budget_ <= static_cast<int64_t>(propose_step_),
                            "DSpARK draft budget exceeds proposal width");
    RTP_LLM_CHECK_WITH_INFO(static_cast<size_t>(stream_groups.size())
                                <= static_cast<size_t>(std::numeric_limits<int64_t>::max()) / propose_step_,
                            "DSpARK batch draft budget overflow");
    plan.budget_per_request = static_cast<int>(dspark_verify_budget_);
    if (dspark_adaptive_budget_) {
        const auto decision     = dspark_adaptive_budget_->choose(plan.request_ids);
        plan.budget_per_request = decision.budget_per_request;
        if (dspark_last_budget_batch_ != static_cast<int64_t>(stream_groups.size())
            || dspark_last_budget_ != plan.budget_per_request) {
            RTP_LLM_LOG_INFO("[dspark-budget] batch=%zu gamma=%zu budget=%d draft_rows=%ld query_rows=%ld "
                             "exploring=%d expected_tokens=%.4f estimated_round_ms=%.4f capture_budget=%ld",
                             stream_groups.size(),
                             propose_step_,
                             plan.budget_per_request,
                             decision.total_draft_budget,
                             static_cast<int64_t>(stream_groups.size()) + decision.total_draft_budget,
                             decision.exploring,
                             decision.expected_tokens,
                             decision.estimated_ms,
                             dspark_verify_budget_);
            dspark_last_budget_batch_ = stream_groups.size();
            dspark_last_budget_       = plan.budget_per_request;
        }
    }
    // Full-width decisions retain the original dense sampler/model path.
    plan.draft_budget = plan.budget_per_request == static_cast<int64_t>(propose_step_) ?
                            -1 :
                            static_cast<int64_t>(stream_groups.size()) * plan.budget_per_request;
    return plan;
}

MtpExecutor::DSparkVerifyPlan
MtpExecutor::runDSparkProposal(GptModelInputs&                                  proposal_input,
                               const StreamGroups&                              stream_groups,
                               const MtpBatchStreamProcessor::DSparkRoundState& round_state,
                               SamplerOutput&                                   draft_sampler_output,
                               int64_t&                                         model_forward_us,
                               const std::function<void()>&                     wait_for_kv,
                               GptModelOutputs*                                 queued_proposal) {
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.dspark_model_decode(batch_size=%zu)",
                                  proposal_input.input_lengths.size(0));

    auto verify_plan =
        isTpRank0() && !proposal_input.is_fake_stream ? prepareDSparkVerifyPlan(stream_groups) : DSparkVerifyPlan{};
    // An idle DP rank still participates in proposal/target/commit collectives.
    // Give only a purely fake decode batch the captured packed geometry. Its
    // lengths are fixed before proposal and do not depend on fake confidence;
    // real requests keep their planner, including seeded ones.
    const int64_t fake_draft_budget = [&]() -> int64_t {
        if (!isTpRank0() || !dspark_packed_verify_ || dspark_confidence_mode_ != "bounded"
            || role_type_ != RoleType::DECODE || !proposal_input.is_fake_stream || dspark_verify_budget_ < 0
            || dspark_verify_budget_ >= static_cast<int64_t>(propose_step_)) {
            return -1;
        }
        const auto streams = stream_groups.allStreams();
        return !streams.empty()
                       && std::all_of(
                           streams.begin(), streams.end(), [](const auto& stream) { return stream->isFakeStream(); }) ?
                   dspark_verify_budget_ :
                   -1;
    }();

    const auto& draft_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
    applyCacheStrideToModelInput(proposal_input, draft_cache_cfg);
    // Only real, unseeded adaptive rounds produce observations. Bound pending
    // pinned buffers and use query() later instead of synchronizing this path.
    if (dspark_adaptive_budget_ && verify_plan.budget_per_request >= 0 && dspark_budget_observations_.size() < 8) {
        verify_plan.start_event = std::make_shared<torch::Event>(GRAPH_DEVICE_TYPE, c10::EventFlag::BACKEND_DEFAULT);
        verify_plan.start_event->record(cuda_graph::graphGetCurrentStream());
    }
    int64_t start_time_us  = autil::TimeUtility::currentTimeInMicroSeconds();
    bool use_captured_sampler = false;
#if USE_PPU
    static const bool fold_proposal_sampler = readEnvFlagOnce(
        "RTP_V41_PPU_DSPARK_FOLD_PROPOSAL_SAMPLER", "ppu-dspark-propose", "fold_sampler");
    use_captured_sampler = fold_proposal_sampler && wait_for_kv && isTpRank0()
                           && dspark_confidence_mode_ == "off" && !d2t_map_.defined()
                           && isFixedGreedyProposal(stream_groups);
#endif
    auto propose_output = queued_proposal ? std::move(*queued_proposal) :
                                             runDSparkProposeForward(proposal_input, wait_for_kv, use_captured_sampler);
    bool submit_output_after_sampling = false;
#if USE_PPU
    static const bool delay_output_during_sampling = readEnvFlagOnce(
        "RTP_V41_PPU_DSPARK_DEFER_OUTPUT_THROUGH_PROPOSAL_SAMPLING", "ppu-dspark-propose", "late_output");
    submit_output_after_sampling = delay_output_during_sampling && wait_for_kv && isTpRank0();
#endif
    const bool submit_output_after_verify = usePpuCrossRoundOverlap() && deferred_ppu_output_;
    if (!submit_output_after_sampling && !submit_output_after_verify) {
        flushDeferredPpuOutput();
    }
    model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;

    if (isTpRank0()) {
        try {
            if (propose_output.dspark_draft_tokens.defined()) {
                draft_sampler_output.token_ids = propose_output.dspark_draft_tokens;
                draft_sampler_output.token_ids_are_point_mass = true;
#if USE_PPU
                static const bool check_captured_sampler = readEnvFlagOnce(
                    "RTP_V41_PPU_DSPARK_CHECK_FOLDED_PROPOSAL_SAMPLER", "ppu-dspark-propose", "check_folded_sampler");
                static thread_local std::vector<int64_t> checked_proposal_batches;
                const auto batch = proposal_input.input_lengths.numel();
                if (check_captured_sampler
                    && std::find(checked_proposal_batches.begin(), checked_proposal_batches.end(), batch)
                           == checked_proposal_batches.end()) {
                    auto expected = sampleDSparkDraft(stream_groups, propose_output.logits, round_state.anchors);
                    RTP_LLM_CHECK_WITH_INFO(torch::equal(expected.token_ids, draft_sampler_output.token_ids),
                                            "captured Proposal sampler disagrees with the eager sampler");
                    checked_proposal_batches.push_back(batch);
                    RTP_LLM_LOG_INFO("[ppu-dspark-propose] folded sampler matches eager on batch %ld", batch);
                }
#endif
            } else {
                RTP_LLM_CHECK_WITH_INFO(dspark_confidence_mode_ == "off"
                                            || propose_output.dspark_confidence_hidden_logits.defined(),
                                        "enabled DSpark confidence requires proposal hidden logits");
                draft_sampler_output = sampleDSparkDraft(
                    stream_groups,
                    propose_output.logits,
                    round_state.anchors,
                    dspark_confidence_mode_ != "off" ? propose_output.dspark_confidence_hidden_logits : torch::Tensor());
            }
        } catch (...) {
            if (submit_output_after_sampling && !submit_output_after_verify) {
                flushDeferredPpuOutput();
            }
            throw;
        }
        if (submit_output_after_sampling && !submit_output_after_verify) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(submit_previous_output_after_proposal_sampling)");
            flushDeferredPpuOutput();
        }
        if (fake_draft_budget >= 0) {
            verify_plan.draft_budget                 = proposal_input.input_lengths.size(0) * fake_draft_budget;
            draft_sampler_output.valid_draft_lengths = torch::full({proposal_input.input_lengths.size(0)},
                                                                   fake_draft_budget,
                                                                   round_state.anchors.options().dtype(torch::kInt32));
        } else if (verify_plan.draft_budget >= 0 && !dspark_packed_verify_) {
            // Packed verification plans prefixes together with its final
            // inputs in prepareDSparkBoundedTargetVerifyModelInput. The host
            // budget and identity order were already frozen before sampling.
            auto order_cpu = torch::tensor(verify_plan.stable_order, torch::kInt64).pin_memory();
            buffer_holder_.hold_host(order_cpu);
            auto order = order_cpu.to(draft_sampler_output.confidence_rates.device(), /*non_blocking=*/true);
            draft_sampler_output.valid_draft_lengths = speculative::SpeculativeSampler::buildValidDraftLengths(
                draft_sampler_output.confidence_rates, order, verify_plan.draft_budget);
        }
    }
    return verify_plan;
}

void MtpExecutor::consumeDSparkBudgetObservations() {
    if (!dspark_adaptive_budget_) {
        return;
    }
    while (!dspark_budget_observations_.empty()) {
        auto& observation = dspark_budget_observations_.front();
        if (!observation.ready_event->query()) {
            break;
        }
        const double elapsed_ms = observation.start_event->elapsedTime(*observation.finish_event);
        dspark_adaptive_budget_->observeCost(
            observation.request_ids.size(), observation.budget_per_request, elapsed_ms);
        std::vector<std::vector<float>> rates(observation.request_ids.size(), std::vector<float>(propose_step_));
        const auto*                     values = observation.confidence_cpu.data_ptr<float>();
        for (size_t row = 0; row < rates.size(); ++row) {
            std::copy_n(values + row * propose_step_, propose_step_, rates[row].begin());
        }
        dspark_adaptive_budget_->observeConfidence(observation.request_ids, rates);
        RTP_LLM_LOG_DEBUG("[dspark-budget] observed batch=%zu budget=%d round_ms=%.4f",
                          observation.request_ids.size(),
                          observation.budget_per_request,
                          elapsed_ms);
        dspark_budget_observations_.pop_front();
    }
}

void MtpExecutor::stageDSparkBudgetObservation(const DSparkVerifyPlan&       plan,
                                               const torch::Tensor&          confidence_rates,
                                               std::shared_ptr<torch::Event> finish_event) {
    RTP_LLM_CHECK_WITH_INFO(confidence_rates.defined() && confidence_rates.dim() == 2
                                && confidence_rates.size(0) == static_cast<int64_t>(plan.request_ids.size())
                                && confidence_rates.size(1) == static_cast<int64_t>(propose_step_)
                                && confidence_rates.scalar_type() == torch::kFloat32,
                            "Adaptive DSpARK observation requires per-request FP32 confidence rates");
    cuda_graph::GraphStreamGuard stream_guard(cuda_graph::toGraphStream(collect_metrics_stream_));
    finish_event->block(collect_metrics_stream_);
    recordSpecTensorUseOnCurrentStream(confidence_rates);
    auto cpu =
        torch::empty(confidence_rates.sizes(), confidence_rates.options().device(torch::kCPU).pinned_memory(true));
    cpu.copy_(confidence_rates, /*non_blocking=*/true);
    auto ready = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    ready->record(collect_metrics_stream_);
    dspark_budget_observations_.push_back({plan.request_ids,
                                           plan.budget_per_request,
                                           std::move(cpu),
                                           plan.start_event,
                                           std::move(finish_event),
                                           std::move(ready)});
}

GptModelOutputs MtpExecutor::runDraftPrefillForward(GptModelInputs& model_input) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(draft_model_forward)");
    maybePrintModelInput(model_input, "decode post draft model");
    model_input.is_target_verify = is_dspark_;
    ensureModelInputsOnCuda(model_input, "decode.draft_prefill_forward");
    // Use sp_prefill_draft_model_ if CUDA graph is enabled, otherwise use draft_model_.
    auto* draft_prefill_model = sp_prefill_draft_model_ ? sp_prefill_draft_model_.get() : draft_model_.get();
    RTP_LLM_CHECK_WITH_INFO(draft_prefill_model != nullptr, "commit model is null before forward");
    auto draft_prefill_model_output = draft_prefill_model->forward(model_input);
    // Ordinary MTP chains this output into the next autoregressive draft step.
    maybeOverrideLastHiddenWithMtpBuffer(draft_prefill_model_output, *draft_prefill_model);
    return draft_prefill_model_output;
}

torch::Tensor MtpExecutor::snapshotConfidenceValidLengths(const torch::Tensor&                        draft_lengths,
                                                          const SpecLogitsVerifyRunner::LaunchResult& verify_result,
                                                          const c10::Device&                          device,
                                                          torch::Event&                               ready_event) {
    auto cap = verify_result.spec_cap_gpu.defined() ? verify_result.spec_cap_gpu : verify_result.spec_cap_cpu;
    if (!cap.defined()) {
        return draft_lengths;
    }
    if (verify_result.ready_event) {
        verify_result.ready_event->block(cuda_graph::graphGetCurrentStream());
    }
    // The verifier reuses cap storage next round. Metrics run on a separate
    // stream, so allocator recordStream alone cannot protect this pooled data.
    // Own a round-local snapshot and extend the verifier's consumption event
    // through the copy before allowing its scratch buffers to be overwritten.
    if (cap.is_cuda()) {
        recordSpecTensorUseOnCurrentStream(cap);
        cap = cap.clone();
    } else {
        cap = snapshotMutableHostInput(cap, buffer_holder_).to(device, /*non_blocking=*/true);
    }
    if (verify_result.consumed_event) {
        verify_result.consumed_event->record(cuda_graph::graphGetCurrentStream());
    }
    auto lengths = draft_lengths.defined() ? torch::minimum(draft_lengths, cap) : cap;
    ready_event.record(cuda_graph::graphGetCurrentStream());
    return lengths;
}

void MtpExecutor::collectDecodeMetrics(const StreamGroups&                          stream_groups,
                                       torch::Event&                                accept_len_ready_event,
                                       const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                       MtpMetricsCollector&                         metrics_collector,
                                       int64_t                                      model_forward_us,
                                       const torch::Tensor&                         confidence_rates,
                                       const torch::Tensor&                         confidence_valid_lengths,
                                       int64_t                                      verify_draft_token_num,
                                       bool                                         accept_packet_ready) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(collect_metrics)");
    auto& executor_collector  = metrics_collector.executor_collector;
    auto& sp_engine_collector = metrics_collector.sp_engine_collector;

    collectPendingDecodeMetrics(metrics_collector);
    // Capture per-stream priorities in batch order so the staged accept_len
    // rows can be bucketed by priority when they are consumed next step.
    std::vector<int32_t> accept_len_row_priorities;
    accept_len_row_priorities.reserve(stream_groups.size());
    for (const auto& stream : stream_groups.allStreams()) {
        accept_len_row_priorities.push_back(stream->priority());
    }
    // Plain metrics can consume sampler counts once the host packet is ready.
    // Confidence statistics use the existing GPU pipeline.
    const auto& accept_len_for_metrics = accept_packet_ready && !confidence_rates.defined()
                                             ? speculative_sampler_output.accept_len_cpu
                                             : speculative_sampler_output.accept_len;
    const bool staged = stageAcceptLenMetrics(accept_len_for_metrics,
                                              accept_len_ready_event,
                                              stream_groups.size(),
                                              std::move(accept_len_row_priorities),
                                              verify_draft_token_num);
    if (stream_groups.size() > 0) {
        const int64_t budget                           = verify_draft_token_num >= 0 ? verify_draft_token_num :
                                                                                       static_cast<int64_t>(stream_groups.size() * propose_step_);
        sp_engine_collector.verify_budget              = budget / static_cast<int64_t>(stream_groups.size());
        sp_engine_collector.decided_draft_token_num    = budget;
        sp_engine_collector.acceptance_metrics_dropped = !staged && speculative_sampler_output.accept_len.defined();
    }
    if (staged && confidence_rates.defined() && pending_accept_len_metrics_.back().ready_event) {
        auto& pending = pending_accept_len_metrics_.back();
        // Aggregate on the existing metrics stream. The next iteration reads
        // this small pinned buffer after the same accept-length event; no
        // blocking copy or .item() is added to the current decode path.
        cuda_graph::GraphStreamGuard stream_guard(cuda_graph::toGraphStream(collect_metrics_stream_));
        auto                         eligible_cpu = torch::empty({static_cast<int64_t>(stream_groups.size())},
                                         torch::TensorOptions().dtype(torch::kBool).pinned_memory(true));
        size_t                       row          = 0;
        for (const auto& stream : stream_groups.allStreams()) {
            const bool error = row < speculative_sampler_output.processor_errors.size()
                               && speculative_sampler_output.processor_errors[row].has_value();
            eligible_cpu.data_ptr<bool>()[row++] = !stream->forceSpAccept() && !error;
        }
        pending.host_inputs.push_back(eligible_cpu);
        auto eligible      = eligible_cpu.to(confidence_rates.device(), /*non_blocking=*/true);
        auto valid_lengths = confidence_valid_lengths;
        if (valid_lengths.defined() && !valid_lengths.is_cuda()) {
            auto lengths_cpu =
                torch::empty(valid_lengths.sizes(), valid_lengths.options().dtype(torch::kInt32).pinned_memory(true));
            lengths_cpu.copy_(valid_lengths);
            pending.host_inputs.push_back(lengths_cpu);
            valid_lengths = lengths_cpu.to(confidence_rates.device(), /*non_blocking=*/true);
        }
        if (!valid_lengths.defined()) {
            valid_lengths = torch::full(
                {confidence_rates.size(0)}, confidence_rates.size(1), confidence_rates.options().dtype(torch::kInt32));
        }
        recordSpecTensorUseOnCurrentStream(valid_lengths);
        valid_lengths = valid_lengths.to(torch::kInt32);
        recordSpecTensorUseOnCurrentStream(confidence_rates);
        recordSpecTensorUseOnCurrentStream(speculative_sampler_output.accept_len);
        recordSpecTensorUseOnCurrentStream(valid_lengths);
        pending.confidence_gpu = speculative::SpeculativeSampler::buildConfidenceStats(
            confidence_rates, speculative_sampler_output.accept_len, valid_lengths, eligible);
        pending.confidence_cpu = torch::empty(pending.confidence_gpu.sizes(),
                                              pending.confidence_gpu.options().device(torch::kCPU).pinned_memory(true));
        pending.confidence_cpu.copy_(pending.confidence_gpu, /*non_blocking=*/true);
        pending.confidence_lengths_cpu =
            torch::empty(valid_lengths.sizes(), valid_lengths.options().device(torch::kCPU).pinned_memory(true));
        pending.confidence_lengths_cpu.copy_(valid_lengths, /*non_blocking=*/true);
        pending.ready_event->record(collect_metrics_stream_);
    }
    executor_collector.generate_batch_size = stream_groups.totalModelBatchSize();
    executor_collector.max_seq_len         = stream_groups.maxSeqLen();
    executor_collector.model_forward_us += model_forward_us;

    executor_collector.context_batch_size_when_has_context = executor_collector.context_batch_size;
    executor_collector.execute_token_size_when_has_context = executor_collector.execute_token_size;
    executor_collector.max_seq_len_when_has_context        = executor_collector.max_seq_len;
}

std::shared_ptr<MtpTargetLogprobs> MtpExecutor::launchEarlyMtpTargetLogprobsFinalize(
    const StreamGroups&                          stream_groups,
    const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
    MtpTargetLogprobs                            target_logprobs,
    std::shared_ptr<torch::Event>                rejection_event) {
    RTP_LLM_CHECK(target_logprobs.retainsFullLmHeadStorage());

    auto  state              = std::make_shared<MtpTargetLogprobs>(std::move(target_logprobs));
    auto* processor          = batch_stream_processor_.get();
    auto  stream_groups_copy = stream_groups;
    auto  spec_decode_copy   = speculative_sampler_output;

    spec_bookkeeping_runner_.launch([processor,
                                     state,
                                     stream_groups_copy = std::move(stream_groups_copy),
                                     spec_decode_copy   = std::move(spec_decode_copy),
                                     rejection_event    = std::move(rejection_event)]() mutable {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(early_target_logprobs_finalize_worker)");
        if (rejection_event) {
            rejection_event->block(cuda_graph::graphGetCurrentStream());
        }
        processor->finalizeDecodeTargetLogprobs(stream_groups_copy, spec_decode_copy, *state);

        // Clearing raw_logits after enqueue is storage-safe via recordStream,
        // but the caching allocator cannot reuse that full block until the
        // recorded worker-stream use completes. Make completion part of this
        // front task while the main thread executes draft-prefill forward.
        cuda_graph::graphGetCurrentStream().synchronize();
        RTP_LLM_CHECK(state->finalized());
        RTP_LLM_CHECK(!state->retainsFullLmHeadStorage());
    });
    return state;
}

void MtpExecutor::finishEarlyMtpTargetLogprobsFinalize(std::shared_ptr<MtpTargetLogprobs>& early_finalize_state,
                                                       MtpTargetLogprobs&                  target_logprobs) {
    if (!early_finalize_state) {
        return;
    }

    try {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(wait_early_target_logprobs_finalize)");
        spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
        RTP_LLM_CHECK(early_finalize_state->finalized());
        RTP_LLM_CHECK(!early_finalize_state->retainsFullLmHeadStorage());
        target_logprobs = std::move(*early_finalize_state);
        early_finalize_state.reset();
    } catch (...) {
        // Do not let an exception leave the complete LM-head owner attached to
        // a state object that outlives this decode step.
        early_finalize_state.reset();
        throw;
    }
}

absl::Status MtpExecutor::dispatchDecodeOutput(const StreamGroups&                          stream_groups,
                                               const std::list<GenerateStreamPtr>&          streams,
                                               const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                               MtpTargetLogprobs                            target_logprobs,
                                               const torch::Tensor&                         verify_position_ids,
                                               const torch::Tensor&                         kv_cache_block_id,
                                               const torch::Tensor&                         kv_cache_kernel_block_id,
                                               GptModelOutputs                              draft_prefill_model_output,
                                               SamplerOutput                 draft_prefill_sampler_output,
                                               std::shared_ptr<torch::Event> rejection_event,
                                               std::shared_ptr<torch::Event> draft_event,
                                               const torch::Tensor&          engram_anchor,
                                               torch::Tensor&                engram_output,
                                               std::function<std::shared_ptr<torch::Event>()> deferred_verify,
                                               int simulated_accept_len,
                                               std::shared_ptr<torch::Event> device_kv_ready,
                                               MtpBatchStreamProcessor::DSparkRoundState next_round) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dispatch_output)");
    absl::Status result;
    if (useStreamAsync() && (!usePpuOverlapScheduler() || deferred_verify || device_kv_ready)) {
        // Hand off to a worker that waits on main-stream rejection/draft events
        // via cudaStreamWaitEvent; the main thread returns immediately.
        result = dispatchDecodeAsync(stream_groups,
                                     speculative_sampler_output,
                                     std::move(target_logprobs),
                                     verify_position_ids,
                                     kv_cache_block_id,
                                     kv_cache_kernel_block_id,
                                     {std::move(draft_prefill_model_output), std::move(draft_prefill_sampler_output)},
                                     std::move(rejection_event),
                                     std::move(draft_event),
                                     engram_anchor,
                                     engram_output,
                                     std::move(deferred_verify),
                                     simulated_accept_len,
                                     std::move(device_kv_ready),
                                     std::move(next_round));
    } else {
        MergedOutput draft_prefill_output{std::move(draft_prefill_model_output),
                                          std::move(draft_prefill_sampler_output)};
        result = batch_stream_processor_->dispatchDecode(
            stream_groups, speculative_sampler_output, draft_prefill_output, std::move(target_logprobs));
        if (usePpuOverlapScheduler()) {
            for (const auto& stream : stream_groups.allStreams()) {
                stream->clearMtpAsyncDeviceState(stream->getMtpAsyncDeviceState().epoch);
            }
        }
        if (result.ok() && useAsyncDeviceState()) {
            publishSyncMtpDeviceState(
                stream_groups, speculative_sampler_output, verify_position_ids, draft_prefill_output);
        }
    }
    return result;
}

void MtpExecutor::releaseAllModelBuffers(const ModelBase* prepared_proposal, bool target_buffers_released) {
    // TensorHolder release point (MtpExecutor phase boundary): after the current
    // TP sync/model-input preparation has consumed staged H2D sources, advance
    // the hold window for executor-owned model/sampler staging tensors.
    buffer_holder_.release();
    // PyWrappedModel TensorHolder release points for target/draft model-internal
    // staging buffers.
    if (!target_buffers_released) {
        model_->releaseBuffers();
    }
    if (draft_model_ && draft_model_.get() != prepared_proposal) {
        draft_model_->releaseBuffers();
    }
    if (sp_prefill_draft_model_) {
        sp_prefill_draft_model_->releaseBuffers();
    }
}

void MtpExecutor::fenceModelBufferRelease() {
    // Serving: only the previous forward can still be reading the staging
    // buffers that releaseAllModelBuffers() is about to advance. Wait on its
    // event instead of the whole device, then record this step's forward so the
    // next early-return step has something to wait on.
    if (last_forward_event_) {
        last_forward_event_->synchronize();
    }
    last_forward_event_ = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    last_forward_event_->record(cuda_graph::graphGetCurrentStream());
}

void MtpExecutor::prepareStreams(const std::list<GenerateStreamPtr>& streams,
                                 std::list<GenerateStreamPtr>&       prefill_streams,
                                 std::list<GenerateStreamPtr>&       decode_streams) {
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.prepare_streams(stream_size=%zu)", streams.size());

    for (auto& stream : streams) {
        if (isPrefillOnly(stream)) {
            if (role_type_ == RoleType::DECODE) {
                if (!stream->hasError()) {
                    stream->reportError(ErrorCode::INVALID_PARAMS, kDecodeRolePrefillOnlyError);
                }
            } else {
                prefill_streams.push_back(stream);
            }
            // Prefill-only performs no sampling, so logits-processor compatibility
            // does not apply to this execution mode.
            continue;
        }

        // Capability compatibility is a stream admission property: reject the
        // single stream instead of failing the whole engine step (main #1006).
        if (auto error = validateMtpCompatibility(stream->getAllLogitsProcessorPtr()); error.has_value()) {
            stream->reportError(error->code(), error->ToString());
            continue;
        }

        // A steady decode stream may overlap this main-thread preparation
        // with the previous bookkeeping worker. Its score/probability mode and
        // speculative buffer were initialized before the first async round;
        // repeated writes here would race the worker's specUpdate reads/writes.
        const bool use_mtp_snapshot = stream->hasMtpCacheSnapshot();
        const bool is_context       = use_mtp_snapshot ? false : stream->isContextStream();

        // split streams into prefill and decode
        if (is_context) {
            prefill_streams.push_back(stream);
        } else {
            if (!use_mtp_snapshot) {
                stream->setScoreLen(propose_step_ + 1);
            }
            if (!use_mtp_snapshot && stream->getSPOutputBuffer() == nullptr && stream->isPerfTest()) {
                auto sp_output_buffer =
                    makeFakeSPOutputBuffer(data_type_, hidden_size_, draft_vocab_size_, propose_step_, is_dspark_);
                stream->setSPOutputBuffer(sp_output_buffer);
            }
            decode_streams.push_back(stream);
        }

        // set base properties
        if (!use_mtp_snapshot) {
            stream->setReturnAllProbs(ReturnAllProbsMode::DEFAULT);
        }
        if (!use_mtp_snapshot && stream->getSPOutputBuffer() == nullptr) {
            auto sp_output_buffer    = std::make_shared<SpeculativeExecutorStreamOutput>();
            sp_output_buffer->tokens = torch::zeros({1, static_cast<int64_t>(is_dspark_ ? 1 : 2)}, torch::kInt32);

            stream->setSPOutputBuffer(sp_output_buffer);
        }

        // set propose_step
        if (!use_mtp_snapshot) {
            auto sp_output_buffer          = stream->getSPOutputBuffer();
            sp_output_buffer->propose_step = propose_step_;
        }
    }

    const auto reject_mixed_execution_modes = [](std::list<GenerateStreamPtr>& execution_batch) {
        if (!hasMixedExecutionModes(execution_batch)) {
            return;
        }
        for (const auto& stream : execution_batch) {
            if (!stream->hasError()) {
                stream->reportError(ErrorCode::INVALID_PARAMS, kMixedExecutionModeBatchError);
            }
        }
        // process() still enters the role-required empty prefill/decode steps, which
        // preserves TP/FFN alignment instead of returning before a collective.
        execution_batch.clear();
    };
    reject_mixed_execution_modes(prefill_streams);
    reject_mixed_execution_modes(decode_streams);
}

absl::Status MtpExecutor::process(const std::list<GenerateStreamPtr>& streams, int64_t schedule_time_us) {
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.process(stream_size=%zu,mtp_step=%zu)", streams.size(), propose_step_);

    const int64_t process_start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
    if (schedule_time_us <= 0) {
        schedule_time_us = process_start_time_us;
    }
    MtpMetricsCollector metrics_collector;
    auto tps_active_guard = tps_reporter_.makeActiveGuard(metrics_reporter_ && isTpRank0() && !streams.empty());
    auto wall_tps_active_guard =
        wall_tps_reporter_.makeActiveGuard(metrics_reporter_ && isTpRank0() && !streams.empty());

    std::list<GenerateStreamPtr> prefill_streams;
    std::list<GenerateStreamPtr> decode_streams;

    waitPreviousBookkeepingBeforeStreamPreparation(streams);

    // prepare streams
    // The previous prepare task is joined before commit. Its existing stream
    // can upload the next snapshot while the main stream finishes that round.
    auto upload_stream = draft_prefill_prepare_runner_.stream();
    if (upload_stream == static_cast<torch::Stream>(cuda_graph::graphGetCurrentStream())) {
        upload_stream = target_verify_prepare_runner_.stream();
    }
    GenerateStream::flushMtpCacheSnapshotUploads(streams, upload_stream);
    prepareStreams(streams, prefill_streams, decode_streams);

    // step forward
    int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();

    try {
        if (role_type_ == RoleType::PREFILL || role_type_ == RoleType::PDFUSION) {
            THROW_IF_STATUS_ERROR(prefillStep(prefill_streams, metrics_collector, schedule_time_us));
        }
        if (role_type_ == RoleType::DECODE || role_type_ == RoleType::PDFUSION) {
            THROW_IF_STATUS_ERROR(decodeStep(decode_streams, metrics_collector));
        }
    } catch (...) {
        if (usePpuCrossRoundOverlap()) {
            try {
                flushDeferredPpuOutput();
            } catch (const std::exception& error) {
                RTP_LLM_LOG_ERROR("DSpARK output drain failed after a forward error: %s", error.what());
            }
        }
        throw;
    }

    metrics_collector.sp_engine_collector.step_latency_us =
        autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;

    // report metrics
    if (isTpRank0() && metrics_reporter_ && metrics_collector.not_skip) {
        // decode metrics
        auto& tps_collector       = metrics_collector.tps_collector;
        auto& sp_engine_collector = metrics_collector.sp_engine_collector;
        auto  decode_time         = autil::TimeUtility::currentTimeInMicroSeconds() - schedule_time_us;
        if (sp_engine_collector.total_accepted_token_num) {
            tps_collector.addTokenSize(0,
                                       0,
                                       sp_engine_collector.total_accepted_token_num,
                                       sp_engine_collector.total_accepted_token_num,
                                       decode_time);
            // Bucket the same accepted tokens by priority; bucket sums equal
            // total_accepted_token_num since both come from the staged rows.
            StreamGroups::TokenCountsByPriority accepted_counts_by_priority;
            for (const auto& [priority, accepted_token_num] : metrics_collector.accepted_token_num_by_priority) {
                if (accepted_token_num <= 0) {
                    continue;
                }
                auto& counts    = accepted_counts_by_priority[priority];
                counts.generate = accepted_token_num;
                counts.total    = accepted_token_num;
            }
            tps_collector.addTokenSizeByPriority(accepted_counts_by_priority, decode_time);
        }

        RTP_LLM_PROFILE_SCOPE("executor.mtp.process(report_metrics)");
        metrics_reporter_->report<RtpLLMExecutorMetrics, RtpLLMExecutorMetricsCollector>(
            nullptr, &metrics_collector.executor_collector);
        tps_reporter_.report(&metrics_collector.tps_collector);
        wall_tps_reporter_.report(&metrics_collector.tps_collector);
        metrics_reporter_->report<RtpLLMSpeculativeEngineMetrics, RtpLLMSpeculativeEngineMetricsCollector>(
            nullptr, &metrics_collector.sp_engine_collector);
    }

    return absl::OkStatus();
}

void MtpExecutor::draftModelDecode(GptModelInputs&             model_input,
                                   const StreamGroups&         stream_groups,
                                   std::vector<torch::Tensor>& draft_probs_list,
                                   torch::Tensor&              draft_token_ids_t,
                                   int64_t&                    model_forward_us) {
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.draft_model_decode(batch_size=%zu)", model_input.combo_tokens.size(0));

    const auto& mtp_cache_cfg = cache_manager_->getMTPModuleCacheConfig(0);
    applyCacheStrideToModelInput(model_input, mtp_cache_cfg);

    GptModelOutputs            draft_decode_model_output;
    std::vector<torch::Tensor> draft_token_columns;
    torch::Tensor              spec_prefix_lengths;

    // update TP > 0 batch_size
    size_t     batch_size       = model_input.combo_tokens.size(0);
    const auto cuda_i32         = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto       to_cuda_i32_flat = [this, batch_size](const torch::Tensor& tensor) -> torch::Tensor {
        auto tensor_d = toCudaInt32WithHostHold(tensor, buffer_holder_);
        tensor_d      = tensor_d.reshape({static_cast<int64_t>(batch_size)});
        return tensor_d.is_contiguous() ? tensor_d : tensor_d.contiguous();
    };
    spec_prefix_lengths = model_input.prefix_lengths.defined() && model_input.prefix_lengths.numel() > 0 ?
                              toCudaInt32WithHostHold(model_input.prefix_lengths, buffer_holder_) :
                              (model_input.sequence_lengths.defined() ?
                                   toCudaInt32WithHostHold(model_input.sequence_lengths, buffer_holder_) :
                                   torch::Tensor());
    // prefix_lengths belongs to the eventual target verify input. Draft decode
    // attention metadata must be driven only by sequence_lengths.
    model_input.prefix_lengths = torch::empty({0}, cuda_i32);

    torch::Tensor pre_propose_token_t_raw;
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(pre_propose_token)");
        // Keep the original propose token tensor alive without cloning; later
        // model_input.combo_tokens assignments do not mutate this storage.
        pre_propose_token_t_raw = to_cuda_i32_flat(model_input.combo_tokens);
    }
    const auto all_streams = stream_groups.allStreams();

    torch::Tensor pre_target_token_t;
    // Prefer device state published before the bookkeeping worker launches.
    // Batch gather: pre_target_token[i] = accept_tokens[i, accept_len[i]-1]
    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(pre_target_device_gather)");
        bool all_device_state = (useStreamAsync() || useAsyncDeviceState()) && !all_streams.empty();
        if (all_device_state) {
            // Check all streams have device state and collect batch tensors
            std::vector<torch::Tensor> accept_tokens_slices;
            std::vector<torch::Tensor> accept_len_slices;
            accept_tokens_slices.reserve(batch_size);
            accept_len_slices.reserve(batch_size);
            for (const auto& stream : all_streams) {
                const auto  state         = stream->getMtpAsyncDeviceState();
                const auto& accept_tokens = state.accept_tokens_gpu;
                const auto& accept_len    = state.accept_len_gpu;
                if (!accept_tokens.defined() || !accept_tokens.is_cuda() || !accept_len.defined()
                    || !accept_len.is_cuda()) {
                    all_device_state = false;
                    break;
                }
                accept_tokens_slices.push_back(accept_tokens.reshape({1, -1}));
                accept_len_slices.push_back(accept_len.reshape({1}));
            }
            if (all_device_state) {
                // Batch gather: [batch, propose_step+1] -> pick column [accept_len-1] per row
                auto accept_tokens_2d = torch::cat(accept_tokens_slices, 0);  // [batch, cols]
                auto accept_len_batch = torch::cat(accept_len_slices, 0);     // [batch]
                auto idx_long         = (accept_len_batch.to(torch::kInt64) - 1).reshape({(int64_t)batch_size, 1});
                pre_target_token_t =
                    accept_tokens_2d.gather(1, idx_long).reshape({(int64_t)batch_size}).to(torch::kInt32);
            }
        }
        if (!all_device_state && all_streams.empty()) {
            pre_target_token_t =
                torch::empty({(int64_t)batch_size}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        }
    }

    if (!pre_target_token_t.defined()) {
        // Legacy fallback for streams without MtpAsyncDeviceState, such as old
        // PD-disaggregate init paths. Unsafe while a previous worker is in
        // flight with DROP_BROAD_SYNC=1.
        RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(pre_target_host_fallback)");
        auto pre_target_token =
            torch::empty({(int64_t)batch_size}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
        int batch_idx = 0;
        for (const auto& stream : all_streams) {
            int* propose_tokens                         = stream->getSPOutputBuffer()->tokens.data_ptr<int>();
            pre_target_token.data_ptr<int>()[batch_idx] = propose_tokens[0];
            batch_idx++;
        }
        pre_target_token_t = toCudaWithHostHold(pre_target_token, buffer_holder_);
    }
    draft_token_columns.push_back(to_cuda_i32_flat(pre_target_token_t));
    draft_token_columns.push_back(pre_propose_token_t_raw);

    // n-1 steps draft model decode
    for (size_t i = 0; i < propose_step_ - 1; i++) {
        RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.mtp.draft_model_decode(loop_iter=%zu)", i);
        RTP_LLM_LOG_DEBUG(
            "[MTP draftDecode] loop step %zu/%zu start, batch_size %zu", i, propose_step_ - 1, batch_size);
        ensureModelInputsOnCuda(model_input, "draft_decode.loop_forward");
        int64_t start_time_us     = autil::TimeUtility::currentTimeInMicroSeconds();
        draft_decode_model_output = forwardModel(draft_model_.get(), model_input, ModelInputsModelRole::DRAFT);
        model_forward_us += autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
        maybeOverrideLastHiddenWithMtpBuffer(draft_decode_model_output, *draft_model_);
        RTP_LLM_LOG_DEBUG("[MTP draftDecode] loop step %zu forward done", i);

        // sample
        auto fast_topk_sampler_output = fast_topk_sampler_->forward(draft_decode_model_output.logits, 1);
        auto draft_probs              = fast_topk_sampler_output.all_probs;
        auto draft_probs_reshape      = draft_probs.reshape({(int)batch_size, 1, -1});
        auto draft_token_ids          = fast_topk_sampler_output.token_ids;

        if (model_input.is_fake_stream) {
            draft_token_ids.zero_();
            draft_decode_model_output.all_hidden_states.zero_();
        }

        draft_token_ids = to_cuda_i32_flat(draft_token_ids);
        draft_token_columns.push_back(draft_token_ids);
        draft_probs_list.push_back(draft_probs_reshape);

        // update model input
        if (i != propose_step_ - 2) {
            batch_stream_processor_->updateDecodeDraftModelInput(
                model_input, draft_decode_model_output, draft_token_ids, buffer_holder_);
        }
    }

    {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_decode_input)");
        // prepare spec decode input
        const auto tokens_per_batch = static_cast<int32_t>(propose_step_ + 1);
        (void)tokens_per_batch;  // consumed only by the USING_CUDA fused path
        torch::Tensor input_lengths;
#if USING_CUDA
        if (tokens_per_batch <= 8) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_tokens_metadata_fused)");
            draft_token_ids_t =
                torch::empty({static_cast<int64_t>(batch_size), static_cast<int64_t>(tokens_per_batch)}, cuda_i32);
            input_lengths = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
            model_input.lm_output_indexes =
                torch::empty({static_cast<int64_t>(batch_size * tokens_per_batch)}, cuda_i32);
            invokeMtpSpecDecodeTokensMetadataPrepare(draft_token_columns,
                                                     draft_token_ids_t,
                                                     input_lengths,
                                                     model_input.lm_output_indexes,
                                                     tokens_per_batch,
                                                     at::cuda::getCurrentCUDAStream().stream());
        } else {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_cat_tokens)");
            draft_token_ids_t = torch::stack(draft_token_columns, 1).contiguous();
            {
                RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_metadata_fused)");
                input_lengths = torch::empty({static_cast<int64_t>(batch_size)}, cuda_i32);
                model_input.lm_output_indexes =
                    torch::empty({static_cast<int64_t>(batch_size * tokens_per_batch)}, cuda_i32);
                invokeMtpSpecDecodeMetadataPrepare(input_lengths,
                                                   model_input.lm_output_indexes,
                                                   tokens_per_batch,
                                                   at::cuda::getCurrentCUDAStream().stream());
            }
        }
#else
        {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_lengths_indexes)");
            draft_token_ids_t = torch::stack(draft_token_columns, 1).contiguous();
            input_lengths     = torch::full({(int64_t)batch_size}, static_cast<int64_t>(propose_step_ + 1), cuda_i32);
            model_input.lm_output_indexes =
                torch::arange(0, static_cast<int64_t>(batch_size * (propose_step_ + 1)), cuda_i32);
        }
#endif

        model_input.input_lengths  = std::move(input_lengths);
        model_input.prefix_lengths = spec_prefix_lengths;
        model_input.combo_tokens   = draft_token_ids_t.reshape({(int64_t)(batch_size * (propose_step_ + 1))});
        batch_stream_processor_->expandTargetVerifyPositionIds(stream_groups, model_input);
        model_input.sequence_lengths =
            torch::empty({0}, torch::TensorOptions(torch::kInt32).device(torch::kCPU).pinned_memory(true));
        model_input.last_hidden_states = torch::Tensor();
        ensureModelInputsOnCuda(model_input, "draft_decode.build_spec_decode_input");

        // Since other tp ranks don't have streams, its combo_tokens' first token is not correct.
        // Thus, we need to broadcast the combo_tokens to other tp ranks.
        if (parallelism_config_.tp_size > 1) {
            RTP_LLM_PROFILE_SCOPE("executor.mtp.draft_model_decode(build_spec_tp_broadcast)");
            std::vector<torch::Tensor> broadcast_tensors{model_input.combo_tokens};
            if (model_input.combo_position_ids.defined()) {
                broadcast_tensors.push_back(model_input.combo_position_ids);
            }
            execBroadcast({broadcast_tensors, 0});
        }

        applyCacheStrideToModelInput(model_input, cache_manager_->cacheConfig());
    }
}

bool MtpExecutor::useStreamAsync() const {
    static const bool enabled = []() {
        return readEnvFlagOnce("RTP_LLM_STREAM_ASYNC", "stream-async", "useStreamAsync");
    }();
    return enabled;
}

bool MtpExecutor::usePpuOverlapScheduler() const {
#if USE_PPU
    static const bool enabled = readEnvFlagOnce(
        "RTP_V41_PPU_DSPARK_OVERLAP_SCHEDULER", "ppu-dspark-scheduler", "overlap");
    return enabled && is_dspark_ && v41_async_cache_reservation_ && useStreamAsync() && useDropBroadSync()
           && useDeviceInput() && !useAsyncPrepare() && !useAsyncDeviceState() && !dspark_packed_verify_;
#else
    return false;
#endif
}

bool MtpExecutor::usePpuCrossRoundOverlap() const {
#if USE_PPU
    static const bool enabled = readEnvFlagOnce(
        "RTP_V41_PPU_DSPARK_CROSS_ROUND_OVERLAP", "ppu-dspark-scheduler", "cross_round_overlap");
    return enabled && is_dspark_;
#else
    return false;
#endif
}

std::shared_ptr<torch::Event> MtpExecutor::stagePpuOutputCopy(std::initializer_list<torch::Tensor*> tensors) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.stage_output_copy");
    const auto main_stream = cuda_graph::graphGetCurrentStream();
    while (!ppu_output_copy_stream_ || *ppu_output_copy_stream_ == static_cast<torch::Stream>(main_stream)
           || *ppu_output_copy_stream_ == spec_bookkeeping_runner_.stream()) {
        ppu_output_copy_stream_ = cuda_graph::graphGetStreamFromPool(false);
    }
    // Compact any strided sampler views on their producing stream.
    for (auto* tensor : tensors) {
        if (tensor->defined() && tensor->is_cuda()) {
            *tensor = tensor->contiguous();
        }
    }
    auto produced = cuda_graph::makeGraphEvent();
    produced.record(main_stream);
    const auto stream = cuda_graph::toGraphStream(*ppu_output_copy_stream_);
    cuda_graph::GraphStreamGuard guard(stream);
    produced.block(stream);
    for (auto* tensor : tensors) {
        if (tensor->defined() && tensor->is_cuda()) {
            auto host = torch::empty(tensor->sizes(), tensor->options().device(torch::kCPU).pinned_memory(true));
            host.copy_(*tensor, /*non_blocking=*/true);
            recordSpecTensorUseOnCurrentStream(*tensor);
            *tensor = std::move(host);
        }
    }
    auto copy_done = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    copy_done->record(stream);
    return copy_done;
}

void MtpExecutor::deferPpuPrefillOutput(const StreamGroups& stream_groups, std::function<absl::Status()> dispatch) {
    RTP_LLM_CHECK(!deferred_ppu_output_);
    auto streams = stream_groups.allStreams();
    auto lease_streams = streams;
    for (const auto& stream : streams) {
        stream->incPendingAsyncBookkeeping();
        stream->setDeferredPrefillOutput(true);
    }
    auto lease = std::shared_ptr<void>(nullptr, [streams = std::move(lease_streams)](void*) {
        for (const auto& stream : streams) {
            stream->decPendingAsyncBookkeepingAndMaybeRelease();
            stream->setDeferredPrefillOutput(false);
        }
    });
    deferred_ppu_output_ = [streams = std::move(streams), lease = std::move(lease),
                            dispatch = std::move(dispatch)]() mutable {
        auto output_lease = std::move(lease);
        try {
            THROW_IF_STATUS_ERROR(dispatch());
        } catch (const std::exception& error) {
            for (const auto& stream : streams) {
                stream->reportError(ErrorCode::EXECUTION_EXCEPTION, error.what());
            }
        } catch (...) {
            for (const auto& stream : streams) {
                stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "DSpARK Prefill output dispatch failed");
            }
        }
    };
}

bool MtpExecutor::useAsyncDeviceState() const {
    static const bool enabled = []() {
        return readEnvFlagOnce("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "async-device-state", "enabled");
    }();
    return enabled;
}

bool MtpExecutor::useDropBroadSync() const {
    static const bool enabled = []() {
        return readEnvFlagOnce("RTP_LLM_DROP_BROAD_SYNC", "drop-broad-sync", "enabled");
    }();
    return enabled;
}

bool MtpExecutor::useAsyncPrepare() const {
    static const bool enabled = []() {
        return readEnvFlagOnce("RTP_LLM_MTP_ASYNC_PREPARE", "async-prepare", "enabled");
    }();
    return enabled;
}

torch::Tensor MtpExecutor::advanceDSparkPositionIds(const torch::Tensor& verify_position_ids,
                                                    const torch::Tensor& accept_len,
                                                    int64_t              batch_size,
                                                    int64_t              verify_width) {
    if (!verify_position_ids.defined()) {
        return torch::Tensor();
    }
    RTP_LLM_CHECK_WITH_INFO(batch_size > 0 && verify_width > 0,
                            "DSpARK position advance requires positive batch and verify width");
    RTP_LLM_CHECK_WITH_INFO(verify_position_ids.is_cuda() && accept_len.is_cuda(),
                            "DSpARK position advance requires CUDA tensors");
    RTP_LLM_CHECK_WITH_INFO(verify_position_ids.scalar_type() == torch::kInt32,
                            "DSpARK verify positions must be int32");
    RTP_LLM_CHECK_WITH_INFO(verify_position_ids.numel() % (batch_size * verify_width) == 0,
                            "DSpARK verify position rows mismatch: numel=%ld batch=%ld width=%ld",
                            verify_position_ids.numel(),
                            batch_size,
                            verify_width);
    const int64_t position_factor = verify_position_ids.numel() / (batch_size * verify_width);
    RTP_LLM_CHECK_WITH_INFO(position_factor > 0, "DSpARK verify position factor must be positive");
    auto verify_positions = verify_position_ids.reshape({batch_size, verify_width, position_factor});
    auto accept_offsets   = accept_len.to(torch::kInt32).reshape({batch_size, 1});
    return (verify_positions.select(1, 0) + accept_offsets).to(torch::kInt32).contiguous();
}

void MtpExecutor::publishSyncMtpDeviceState(const StreamGroups&                          stream_groups,
                                            const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                            const torch::Tensor&                         verify_position_ids,
                                            const MergedOutput&                          draft_prefill_output) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(publish_sync_mtp_device_state)");

    auto all_streams = stream_groups.allStreams();
    if (all_streams.empty()) {
        return;
    }

    const auto batch_size  = static_cast<int64_t>(all_streams.size());
    auto       to_cuda_i32 = [this](const torch::Tensor& tensor) -> torch::Tensor {
        return toCudaInt32WithHostHold(tensor, buffer_holder_);
    };

    torch::Tensor accept_len_all     = to_cuda_i32(spec_decode_output.accept_len);
    torch::Tensor accept_tokens_all  = to_cuda_i32(spec_decode_output.accept_tokens);
    torch::Tensor propose_tokens_all = draft_prefill_output.sampler_output.token_ids.defined() ?
                                           to_cuda_i32(draft_prefill_output.sampler_output.token_ids) :
                                           torch::Tensor();
    torch::Tensor draft_all_probs_full =
        draft_prefill_output.sampler_output.all_probs.defined() ?
            toCudaWithHostHold(draft_prefill_output.sampler_output.all_probs, buffer_holder_) :
            torch::Tensor();
    torch::Tensor draft_all_hidden_full =
        draft_prefill_output.model_output.all_hidden_states.defined() ?
            toCudaWithHostHold(draft_prefill_output.model_output.all_hidden_states, buffer_holder_) :
            torch::Tensor();

    if (!accept_len_all.defined() || !accept_tokens_all.defined()) {
        RTP_LLM_LOG_WARNING(
            "[mtp-device-state] skip sync publish: accept_len/accept_tokens undefined, stream_count=%zu",
            all_streams.size());
        return;
    }

    // Batch compute next_seq_len from host seqLength (sync path: host is authoritative)
    const auto pin_i32          = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
    const auto cuda_i32         = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto       next_seq_len_cpu = torch::empty({batch_size}, pin_i32);
    {
        int64_t i = 0;
        for (const auto& stream : all_streams) {
            next_seq_len_cpu.data_ptr<int32_t>()[i] = static_cast<int32_t>(stream->seqLength());
            ++i;
        }
    }
    buffer_holder_.hold_host(next_seq_len_cpu);
    auto next_seq_len_owned = torch::empty({batch_size}, cuda_i32);
    next_seq_len_owned.copy_(next_seq_len_cpu, /*non_blocking=*/true);

    // Batch gather hidden states
    torch::Tensor last_hidden_all;
    const auto    stream_hidden_len = static_cast<int64_t>(propose_step_ + 1);
    if (propose_step_ > 1 && !is_dspark_ && draft_all_hidden_full.defined()) {
        const auto hidden_size = draft_all_hidden_full.size(1);
        auto       hidden_3d   = draft_all_hidden_full.reshape({batch_size, stream_hidden_len, hidden_size});
        auto       accept_i32  = accept_len_all.to(torch::kInt32);
        auto       idx_long =
            (accept_i32.to(torch::kInt64) - 1).reshape({batch_size, 1, 1}).expand({batch_size, 1, hidden_size});
        last_hidden_all = hidden_3d.gather(1, idx_long).squeeze(1);
    }

    // One clone for all probs
    torch::Tensor draft_probs_all;
    if (draft_all_probs_full.defined()) {
        draft_probs_all = draft_all_probs_full.clone();
    }
    auto next_position_ids_all =
        is_dspark_ ? advanceDSparkPositionIds(
                         verify_position_ids, accept_len_all, batch_size, static_cast<int64_t>(propose_step_ + 1)) :
                     torch::Tensor();

    // Assign per-stream views
    int64_t probs_batch_off = 0;
    int64_t idx             = 0;
    for (auto& stream : all_streams) {
        GenerateStream::MtpAsyncDeviceState state;
        state.accept_len_gpu    = accept_len_all.narrow(0, idx, 1);
        state.accept_tokens_gpu = accept_tokens_all.narrow(0, idx, 1);
        state.propose_tokens_gpu =
            propose_tokens_all.defined() ? propose_tokens_all.narrow(0, idx, 1) : torch::Tensor();
        state.next_seq_len_gpu = next_seq_len_owned.narrow(0, idx, 1);
        state.next_position_ids_gpu =
            next_position_ids_all.defined() ? next_position_ids_all.narrow(0, idx, 1) : torch::Tensor();
        state.last_hidden_states_gpu = last_hidden_all.defined() ? last_hidden_all.narrow(0, idx, 1) : torch::Tensor();

        const auto next_batch_size = stream->nextBatchSize();
        if (draft_probs_all.defined() && next_batch_size > 0) {
            state.draft_all_probs_gpu = draft_probs_all.narrow(0, probs_batch_off, next_batch_size);
        }

        state.previous_seq_len_upper_bound = stream->seqLength();
        state.next_seq_len_upper_bound     = state.previous_seq_len_upper_bound;
        stream->setMtpAsyncDeviceState(std::move(state));

        probs_batch_off += next_batch_size;
        ++idx;
    }
}

absl::Status MtpExecutor::dispatchDecodeAsync(const StreamGroups&                          stream_groups,
                                              const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                              MtpTargetLogprobs                            target_logprobs,
                                              const torch::Tensor&                         verify_position_ids,
                                              const torch::Tensor&                         kv_cache_block_id,
                                              const torch::Tensor&                         kv_cache_kernel_block_id,
                                              MergedOutput                                 draft_prefill_output,
                                              std::shared_ptr<torch::Event>                rejection_event,
                                              std::shared_ptr<torch::Event>                draft_event,
                                              const torch::Tensor&                         engram_anchor,
                                              torch::Tensor&                               engram_output,
                                              std::function<std::shared_ptr<torch::Event>()> deferred_verify,
                                              int simulated_accept_len,
                                              std::shared_ptr<torch::Event> device_kv_ready,
                                              MtpBatchStreamProcessor::DSparkRoundState next_round) {
    RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(dispatch_output_async)");

    const auto& accept_len_gpu_all     = spec_decode_output.accept_len;
    const auto& accept_tokens_gpu_all  = spec_decode_output.accept_tokens;
    const auto& propose_tokens_gpu_all = draft_prefill_output.sampler_output.token_ids;
    const auto& draft_all_hidden_full  = draft_prefill_output.model_output.all_hidden_states;
    const auto& draft_all_probs_full   = draft_prefill_output.sampler_output.all_probs;

    auto       all_streams = stream_groups.allStreams();
    const auto batch_size  = static_cast<int64_t>(all_streams.size());

    // --- Batch-level ops ---

    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);

    torch::Tensor prev_seq_len_all;
    torch::Tensor next_seq_len_all;
    torch::Tensor hidden_idx_all;
    const bool use_next_round = device_kv_ready && next_round.sequence_lengths.defined();
    if (use_next_round) {
        // Early preparation is restricted to non-linear caches with a
        // publishable paired snapshot. The linear swap path needs prev/hidden.
        next_seq_len_all = next_round.sequence_lengths;
    } else if (accept_len_gpu_all.defined() && batch_size > 0) {
        auto accept_len_i32 = accept_len_gpu_all.to(torch::kInt32);
        next_seq_len_all    = torch::empty({batch_size}, cuda_i32);
        hidden_idx_all      = torch::empty({batch_size}, cuda_i64);

#if USING_CUDA
        // Pass scalar sources in the launch arguments. This also batches fresh
        // host rows without a separate blocking H2D for every new stream.
        std::vector<MtpSequenceRow> sequence_rows;
        sequence_rows.reserve(batch_size);
        bool can_fuse_rows = accept_len_i32.is_cuda() && accept_len_i32.dim() == 1
                             && accept_len_i32.numel() == batch_size && accept_len_i32.is_contiguous();
        for (const auto& stream : all_streams) {
            if (!can_fuse_rows) {
                break;
            }
            const auto gpu_val = stream->getNextSeqLenGpu();
            if (gpu_val.defined() && gpu_val.is_cuda()) {
                if (gpu_val.scalar_type() != torch::kInt32 || gpu_val.numel() != 1
                    || gpu_val.device() != accept_len_i32.device()) {
                    can_fuse_rows = false;
                    break;
                }
                buffer_holder_.hold(gpu_val);
                recordSpecTensorUseOnCurrentStream(gpu_val);
                sequence_rows.push_back({gpu_val.data_ptr<int32_t>(), 0});
            } else {
                sequence_rows.push_back({nullptr, static_cast<int32_t>(stream->seqLength())});
            }
        }
        if (can_fuse_rows) {
            // Linear cache-table updates below still consume the exact previous
            // lengths, so materialize them in the same kernel as next/hidden.
            prev_seq_len_all = torch::empty({batch_size}, cuda_i32);
            recordSpecTensorUseOnCurrentStream(accept_len_i32);
            auto history_source = torch::Tensor();
            if (!engram_output.defined() && engram_anchor.defined() && engram_anchor.device() == accept_len_i32.device()
                && engram_anchor.scalar_type() == torch::kInt32 && engram_anchor.dim() == 2
                && engram_anchor.size(0) == batch_size && engram_anchor.size(1) == 4 && accept_tokens_gpu_all.defined()
                && accept_tokens_gpu_all.device() == accept_len_i32.device()
                && accept_tokens_gpu_all.scalar_type() == torch::kInt32 && accept_tokens_gpu_all.dim() == 2
                && accept_tokens_gpu_all.size(0) == batch_size) {
                engram_output = torch::empty({batch_size, 4}, engram_anchor.options());
                history_source = engram_anchor;
                recordSpecTensorUseOnCurrentStream(engram_anchor);
                recordSpecTensorUseOnCurrentStream(accept_tokens_gpu_all);
            }
            invokeMtpDispatchStatePrepareRows(sequence_rows,
                                              accept_len_i32,
                                              prev_seq_len_all,
                                              next_seq_len_all,
                                              hidden_idx_all,
                                              at::cuda::getCurrentCUDAStream().stream(),
                                              history_source,
                                              accept_tokens_gpu_all,
                                              history_source.defined() ? engram_output : torch::Tensor());
        } else {
#endif
            // Preserve the generic tensor path for unsupported source layouts or
            // backends. CUDA int32 scalar state uses the fused path above.
            std::vector<torch::Tensor> prev_slices;
            prev_slices.reserve(batch_size);
            for (const auto& stream : all_streams) {
                const auto& gpu_val = stream->getNextSeqLenGpu();
                if (gpu_val.defined() && gpu_val.is_cuda()) {
                    prev_slices.push_back(gpu_val.reshape({1}));
                } else {
                    prev_slices.push_back(torch::tensor({static_cast<int32_t>(stream->seqLength())}, cuda_i32));
                }
            }
            prev_seq_len_all = torch::cat(prev_slices, 0);

#if USING_CUDA
            invokeMtpDispatchStatePrepare(accept_len_i32,
                                          prev_seq_len_all,
                                          next_seq_len_all,
                                          hidden_idx_all,
                                          batch_size,
                                          at::cuda::getCurrentCUDAStream().stream());
        }
#else
        next_seq_len_all = prev_seq_len_all + accept_len_i32;
        hidden_idx_all   = (accept_len_i32.to(torch::kInt64) - 1);
#endif
    }

    // 2. Batch gather hidden states (1 gather op instead of N index_selects)
    torch::Tensor last_hidden_all;
    const auto    stream_hidden_len = static_cast<int64_t>(propose_step_ + 1);
    if (propose_step_ > 1 && !is_dspark_ && draft_all_hidden_full.defined()) {
        const auto hidden_size  = draft_all_hidden_full.size(1);
        auto       hidden_3d    = draft_all_hidden_full.reshape({batch_size, stream_hidden_len, hidden_size});
        auto       idx_expanded = hidden_idx_all.reshape({batch_size, 1, 1}).expand({batch_size, 1, hidden_size});
        last_hidden_all         = hidden_3d.gather(1, idx_expanded).squeeze(1);
    }

    // 3. One clone for all probs
    torch::Tensor draft_probs_all;
    if (draft_all_probs_full.defined()) {
        draft_probs_all = draft_all_probs_full.clone();
    }
    auto next_position_ids_all = next_round.position_bases;
    if (is_dspark_ && !use_next_round) {
        next_position_ids_all = advanceDSparkPositionIds(
            verify_position_ids, accept_len_gpu_all, batch_size, static_cast<int64_t>(propose_step_ + 1));
    }

    torch::Tensor next_kv_cache_block_id;
    torch::Tensor next_kv_cache_kernel_block_id;
    if ((is_linear_attention_model_ || v41_async_cache_reservation_) && useDeviceInput() && kv_cache_block_id.defined()
        && kv_cache_block_id.is_cuda() && kv_cache_kernel_block_id.defined() && kv_cache_kernel_block_id.is_cuda()) {
        RTP_LLM_CHECK_WITH_INFO(kv_cache_block_id.dim() == 3 && kv_cache_block_id.size(1) == batch_size,
                                "MTP physical cache snapshot source must be [group,batch,blocks], batch=%ld",
                                batch_size);
        RTP_LLM_CHECK_WITH_INFO(kv_cache_kernel_block_id.dim() == 3 && kv_cache_kernel_block_id.size(1) == batch_size,
                                "MTP kernel cache snapshot source must be [group,batch,blocks], batch=%ld",
                                batch_size);
        std::vector<CacheGroupType> group_types;
        const auto&                 cache_config = cache_manager_->cacheConfig();
        group_types.reserve(cache_config.topology().groups().size());
        for (const auto& group : cache_config.topology().groups()) {
            group_types.push_back(group.policy.group_type);
        }
        const auto block_size  = static_cast<int>(cache_config.seq_size_per_block);
        const auto table_width = std::min(kv_cache_block_id.size(2), kv_cache_kernel_block_id.size(2));
        // Non-linear groups keep the same page table after acceptance. They
        // also need an immutable snapshot: without one the scheduler must
        // join host bookkeeping before preparing every subsequent round.
        // Linear groups additionally require room for the acceptance swaps.
        // The scheduler either joins at capacity boundaries or, for eligible
        // V4.1 decode, grows and republishes under the stream mutex using the
        // conservative length bound and the allocator's retained SWA tail.
        if ((deferred_verify || device_kv_ready) && !is_linear_attention_model_) {
            // TP1 PPU DSpARK gathers these tables into fresh storage. Verify
            // and the joint publication read them, and allocator growth
            // replaces snapshots instead of editing their storage.
            next_kv_cache_block_id        = kv_cache_block_id;
            next_kv_cache_kernel_block_id = kv_cache_kernel_block_id;
        } else if (!is_linear_attention_model_
                   || hasLinearCacheSnapshotCapacity(
                all_streams, table_width, static_cast<int>(propose_step_ + 1), block_size)) {
            auto       accept_i32 = accept_len_gpu_all.to(torch::kInt32);
            const bool shared_pair =
                std::find(group_types.begin(), group_types.end(), CacheGroupType::LINEAR) == group_types.end()
                && kv_cache_block_id.is_contiguous() && kv_cache_kernel_block_id.is_contiguous()
                && kv_cache_block_id.scalar_type() == torch::kInt32
                && kv_cache_kernel_block_id.scalar_type() == torch::kInt32
                && kv_cache_block_id.device() == kv_cache_kernel_block_id.device()
                && kv_cache_block_id.size(0) == kv_cache_kernel_block_id.size(0)
                && kv_cache_block_id.storage().data_ptr().get() == kv_cache_kernel_block_id.storage().data_ptr().get()
                && kv_cache_kernel_block_id.data_ptr<int32_t>()
                       == kv_cache_block_id.data_ptr<int32_t>() + kv_cache_block_id.numel();
            if (shared_pair) {
                const auto width  = kv_cache_block_id.size(2) + kv_cache_kernel_block_id.size(2);
                auto       joined = kv_cache_block_id.as_strided({kv_cache_block_id.size(0), batch_size, width},
                                                                 {batch_size * width, width, 1});
                auto       copied = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(
                                  joined, prev_seq_len_all, accept_i32, group_types, block_size)
                                  .view({-1});
                next_kv_cache_block_id = copied.narrow(0, 0, kv_cache_block_id.numel()).view(kv_cache_block_id.sizes());
                next_kv_cache_kernel_block_id =
                    copied.narrow(0, kv_cache_block_id.numel(), kv_cache_kernel_block_id.numel())
                        .view(kv_cache_kernel_block_id.sizes());
            } else {
                next_kv_cache_block_id = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(
                    kv_cache_block_id, prev_seq_len_all, accept_i32, group_types, block_size);
                next_kv_cache_kernel_block_id = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(
                    kv_cache_kernel_block_id, prev_seq_len_all, accept_i32, group_types, block_size);
            }
        } else {
            // This should coincide with an allocator boundary. Publishing no
            // snapshot makes the next scheduler iteration join bookkeeping and
            // rebuild both tables from authoritative host state instead of
            // risking an out-of-range CUDA gather.
            RTP_LLM_LOG_DEBUG("MTP cache snapshot capacity exhausted: physical_width=%ld kernel_width=%ld "
                              "batch=%ld; next round will synchronize and regather",
                              kv_cache_block_id.size(2),
                              kv_cache_kernel_block_id.size(2),
                              batch_size);
        }
    }

    // 4. Assign per-stream views (narrow is metadata-only, no kernel launch)
    int64_t probs_batch_off = 0;
    int64_t idx             = 0;
    bool defer_output = deferred_verify || device_kv_ready;
    PreparedDSparkRound prepared;
    if (use_next_round) {
        prepared.epochs.reserve(batch_size);
    }
    for (auto& stream : all_streams) {
        GenerateStream::MtpAsyncDeviceState state;
        state.accept_len_gpu    = narrowView(accept_len_gpu_all, 0, idx, 1);
        state.accept_tokens_gpu = narrowView(accept_tokens_gpu_all, 0, idx, 1);
        state.propose_tokens_gpu =
            propose_tokens_gpu_all.defined() ? narrowView(propose_tokens_gpu_all, 0, idx, 1) : torch::Tensor();
        state.next_seq_len_gpu = narrowView(next_seq_len_all, 0, idx, 1);
        state.next_position_ids_gpu =
            next_position_ids_all.defined() ? narrowView(next_position_ids_all, 0, idx, 1) : torch::Tensor();
        state.next_kv_cache_block_id_gpu =
            next_kv_cache_block_id.defined() ? narrowView(next_kv_cache_block_id, 1, idx, 1) : torch::Tensor();
        state.next_kv_cache_kernel_block_id_gpu = next_kv_cache_kernel_block_id.defined() ?
                                                      narrowView(next_kv_cache_kernel_block_id, 1, idx, 1) :
                                                      torch::Tensor();
        state.last_hidden_states_gpu =
            last_hidden_all.defined() ? narrowView(last_hidden_all, 0, idx, 1) : torch::Tensor();

        const auto next_batch_size = stream->nextBatchSize();
        if (draft_probs_all.defined() && next_batch_size > 0) {
            state.draft_all_probs_gpu = narrowView(draft_probs_all, 0, probs_batch_off, next_batch_size);
        }

        const auto previous_state = stream->getMtpAsyncDeviceState();
        // The DSpARK sampler has already joined the previous CPU update.
        // A forward lease may still hold KV for the current GPU work.
        const bool pending = stream->hasPendingAsyncBookkeeping()
                             && !(usePpuCrossRoundOverlap() && usePpuOverlapScheduler());
        const int  host_seq_len   = pending ? -1 : stream->seqLength();
        state.previous_seq_len_upper_bound =
            selectMtpPreviousSeqLenUpperBound(pending, previous_state.next_seq_len_upper_bound, host_seq_len);
        RTP_LLM_CHECK_WITH_INFO(state.previous_seq_len_upper_bound > 0,
                                "pending MTP bookkeeping requires a published sequence-length upper bound");
        const int advance = simulated_accept_len ? simulated_accept_len : static_cast<int>(propose_step_ + 1);
        state.next_seq_len_upper_bound      = state.previous_seq_len_upper_bound + advance;
        state.allow_async_cache_reservation = v41_async_cache_reservation_ && useDeviceInput();
        state.batch_cache_snapshot_upload   = state.allow_async_cache_reservation;
        state.max_mtp_advance               = static_cast<int>(propose_step_ + 1);
        defer_output = defer_output && stream->canReserveMtpCacheWithoutBookkeepingJoin(state);
        const auto epoch = stream->setMtpAsyncDeviceState(std::move(state));
        if (use_next_round) {
            prepared.epochs.emplace_back(stream, epoch);
        }

        probs_batch_off += next_batch_size;
        ++idx;
    }
    if (use_next_round && defer_output) {
        prepared.inputs = std::move(next_round);
        prepared_dspark_round_ = std::move(prepared);
    }

    // Publish KV before the worker delivers the corresponding tokens.
    auto* processor = batch_stream_processor_.get();
    auto  spec_decode_copy = spec_decode_output;
    std::function<void()> publish_before_output;
    if (device_kv_ready) {
        if (defer_output) {
            ppu_verify_ready_ = device_kv_ready;
        }
    } else if (!deferred_verify) {
        spec_decode_copy.transfer_done_event = bookkeepingReadyEvent(
            v41_async_cache_reservation_ && useDeviceInput(), spec_decode_output.transfer_done_event, draft_event);
    } else {
        auto publish = std::make_shared<std::packaged_task<std::shared_ptr<torch::Event>()>>(std::move(deferred_verify));
        ppu_verify_publication_ = publish->get_future().share();
        if (defer_output) {
            // The next round can gather its immutable inputs while the worker
            // finishes the previous KV publication. Keep host output separate
            // so it cannot delay submission of the next Proposal graph.
            publish_before_output = [publish] { (*publish)(); };
            deferred_verify = [ready = ppu_verify_publication_] { return ready.get(); };
        } else {
            deferred_verify = [publish, ready = ppu_verify_publication_] {
                (*publish)();
                return ready.get();
            };
        }
    }
    auto target_logprobs_copy = std::move(target_logprobs);
    auto draft_prefill_copy   = std::move(draft_prefill_output);
    auto stream_groups_copy   = stream_groups;

    auto worker_streams = stream_groups_copy.allStreams();
    for (auto& s : worker_streams) {
        s->incPendingAsyncBookkeeping();
    }
    auto lease = std::shared_ptr<void>(nullptr, [worker_streams = std::move(worker_streams)](void*) {
        for (const auto& s : worker_streams) {
            s->decPendingAsyncBookkeepingAndMaybeRelease();
        }
    });

    auto dispatch = [processor,
                     stream_groups_copy   = std::move(stream_groups_copy),
                     spec_decode_copy     = std::move(spec_decode_copy),
                     target_logprobs_copy = std::move(target_logprobs_copy),
                     draft_prefill_copy   = std::move(draft_prefill_copy),
                     deferred_verify      = std::move(deferred_verify),
                     device_kv_ready      = std::move(device_kv_ready),
                     lease                = std::move(lease),
                     simulated_accept_len,
                     rejection_event,
                     draft_event]() mutable {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(spec_bookkeeping_worker)");
        auto output_lease = std::move(lease);

        if (rejection_event) {
            rejection_event->block(cuda_graph::graphGetCurrentStream());
        }
        if (draft_event) {
            draft_event->block(cuda_graph::graphGetCurrentStream());
        }
        if (deferred_verify) {
            auto ready = deferred_verify();
            if (simulated_accept_len) {
                spec_decode_copy.transfer_done_event->synchronize();
            }
            spec_decode_copy.transfer_done_event = std::move(ready);
        }

        // Move into dispatch so the worker closure itself does not retain the
        // full target tensor after selected-row statistics have been produced.
        auto dispatch_output = [&] {
            return processor->dispatchDecode(
                stream_groups_copy, spec_decode_copy, draft_prefill_copy, std::move(target_logprobs_copy));
        };
        if (device_kv_ready) {
            try {
                // Cancellation can recycle pages when the output lease ends.
                // dispatchDecode independently waits for the CPU output copy.
                device_kv_ready->synchronize();
                THROW_IF_STATUS_ERROR(dispatch_output());
            } catch (const std::exception& error) {
                for (const auto& stream : stream_groups_copy.allStreams()) {
                    stream->reportError(ErrorCode::EXECUTION_EXCEPTION, error.what());
                }
            }
            return;
        }
        auto status = dispatch_output();
        if (!status.ok()) {
            RTP_LLM_LOG_ERROR("[stream-async] dispatchDecode (worker) failed: %s", status.ToString().c_str());
        }
    };
    if (defer_output) {
        RTP_LLM_CHECK(!deferred_ppu_output_);
        static const bool publish_on_engine = readEnvFlagOnce(
            "RTP_V41_PPU_DSPARK_PUBLISH_ON_ENGINE", "ppu-dspark-verify", "publish_on_engine");
        if (publish_before_output && publish_on_engine) {
            // The next Proposal can still prepare its immutable inputs before
            // publication. Run the commit at that fence to avoid waking the
            // engine through a host future on every cross-rank decode cycle.
            RTP_LLM_CHECK(!deferred_ppu_publication_);
            deferred_ppu_publication_ = std::move(publish_before_output);
        } else if (publish_before_output) {
            spec_bookkeeping_runner_.launch(std::move(publish_before_output));
        }
        deferred_ppu_output_ = std::move(dispatch);
    } else {
        spec_bookkeeping_runner_.launch(std::move(dispatch));
    }

    return absl::OkStatus();
}

void MtpExecutor::flushDeferredPpuOutput() {
    if (deferred_ppu_publication_) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(publish_verify_on_engine)");
        std::exchange(deferred_ppu_publication_, {})();
    }
    if (deferred_ppu_output_) {
        RTP_LLM_PROFILE_SCOPE("executor.mtp.decode_step(submit_previous_output)");
        spec_bookkeeping_runner_.launch(std::exchange(deferred_ppu_output_, {}));
    }
}

void MtpExecutor::configurePpuBookkeepingWorker(std::function<void()> setup) {
    if (usePpuOverlapScheduler()) {
        spec_bookkeeping_runner_.launch(std::move(setup));
        spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
    }
}

}  // namespace rtp_llm
